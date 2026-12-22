#pragma once
#include "prompt_block.cuh"

namespace sm75 {
// Turing integer tensor cores: D[8 weight rows][8 tokens] += A[8][16] * B[16][8].
// Lane (g=lane/4, quad=lane%4) owns A[g][4quad..], B[4quad..][g], D[g][2quad] and D[g][2quad+1].
__device__ __forceinline__ void mma8(int& d0,int& d1,unsigned a,unsigned b){
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 :"+r"(d0),"+r"(d1):"r"(a),"r"(b));
}
// 68 words per staged token: the 32 lanes of one B-fragment load hit 32 distinct banks.
constexpr int staged_stride=272, max_prefix_rows=2048, run_tokens=32;

// Known prefix rows, Q8 weights. One CTA owns 64 output rows x 16*NT tokens;
// the integer sum of every 32-weight block is exact before its two scales apply.
// NT only sets how many token tiles one warp walks: matrices with few rows use
// NT=1 so the work spreads over more CTAs. Per (row, token) sums are the same.
// TALL: the eight warps of a CTA are eight groups of 16 weight rows over the same 8*NT tokens (128 rows x 64
// tokens with NT=8) instead of four groups over two token halves: a weight word is read once per 8*NT tokens
// and a staged token serves twice the rows, so the kernel moves half the bytes.
template<int NT,bool TALL=false>
__global__ void __launch_bounds__(256) prompt_q8_tc(Matrix m,const Q8Input* image,float* dst,size_t stride,int rows){
    constexpr int tile=TALL?8*NT:16*NT;
    __shared__ alignas(16) int8_t codes[tile*staged_stride];
    __shared__ float scales[tile*8];
    const int thread=threadIdx.x,warp=thread/32,lane=thread%32,g=lane/4,quad=lane%4;
    const int first=blockIdx.y*tile,half=TALL?0:(warp&1)*8*NT;
    const int base=TALL?blockIdx.x*128+warp*16:blockIdx.x*64+(warp/2)*16;
    const bool active=base<m.n && first+half<rows;
    const int r0=base+g,r1=r0+8;
    const bool v0=r0<m.n,v1=r1<m.n;
    const int blocks=m.k/32;
    const auto* w0=reinterpret_cast<const unsigned*>(m.codes+size_t(v0?r0:0)*m.k)+quad;
    const auto* w1=reinterpret_cast<const unsigned*>(m.codes+size_t(v1?r1:0)*m.k)+quad;
    const auto* s0=reinterpret_cast<const __half*>(m.meta)+size_t(v0?r0:0)*blocks;
    const auto* s1=reinterpret_cast<const __half*>(m.meta)+size_t(v1?r1:0)*blocks;
    float sum[NT][4]={};
    for(int chunk=0;chunk<m.k/256;++chunk){
        for(int i=thread;i<tile*16;i+=256){
            const int slot=i/16,token=first+slot;
            uint4 v=make_uint4(0,0,0,0);
            if(token<rows)v=reinterpret_cast<const uint4*>(image[token].codes)[chunk*16+i%16];
            *reinterpret_cast<uint4*>(codes+slot*staged_stride+(i%16)*16)=v;
        }
        for(int i=thread;i<tile*8;i+=256){
            const int token=first+i/8;
            scales[i]=token<rows?image[token].scale[chunk*8+i%8]:0.f;
        }
        __syncthreads();
        if(active){
            for(int b=0;b<8;++b){
                int acc[NT][4]={};
                #pragma unroll
                for(int s=0;s<2;++s){
                    const int word=chunk*64+b*8+s*4;
                    const unsigned a0=w0[word],a1=w1[word];
                    #pragma unroll
                    for(int t=0;t<NT;++t){
                        const unsigned x=*reinterpret_cast<const unsigned*>(
                            codes+(half+t*8+g)*staged_stride+b*32+s*16+quad*4);
                        mma8(acc[t][0],acc[t][1],a0,x);mma8(acc[t][2],acc[t][3],a1,x);
                    }
                }
                const float f0=__half2float(s0[chunk*8+b]),f1=__half2float(s1[chunk*8+b]);
                #pragma unroll
                for(int t=0;t<NT;++t){
                    const int slot=half+t*8+quad*2;
                    const float x0=scales[slot*8+b],x1=scales[slot*8+8+b];
                    sum[t][0]=fmaf(float(acc[t][0]),f0*x0,sum[t][0]);sum[t][1]=fmaf(float(acc[t][1]),f0*x1,sum[t][1]);
                    sum[t][2]=fmaf(float(acc[t][2]),f1*x0,sum[t][2]);sum[t][3]=fmaf(float(acc[t][3]),f1*x1,sum[t][3]);
                }
            }
        }
        __syncthreads();
    }
    if(!active)return;
    #pragma unroll
    for(int t=0;t<NT;++t){
        #pragma unroll
        for(int c=0;c<2;++c){
            const int token=first+half+t*8+quad*2+c;
            if(token>=rows)continue;
            float* out=next_row(dst,token*stride);
            if(v0)out[r0]=sum[t][c];
            if(v1)out[r1]=sum[t][2+c];
        }
    }
}

// The drafter's input projection for one draft step, with the values of prompt_q8_tc: exact integer sum of
// every 32-weight block, then the same chain of fmaf in block order. x holds four rows of
// [embedding | stream state]; the embedding half has the same codes and scales in every row, so its part of
// the chain is computed once. One warp per weight row.
__global__ void __launch_bounds__(128) project_eh_q8(Matrix m,const Q8Input* x,float* y){
    __shared__ float term[4][5][64],factor[4][5][64];
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,row=blockIdx.x*4+warp;
    if(row>=m.n)return;
    const int blocks=m.k/32,half=blocks/2;   // 128 and 64
    const auto* codes=reinterpret_cast<const uint4*>(m.codes+size_t(row)*m.k);
    const auto* scales=reinterpret_cast<const __half*>(m.meta)+size_t(row)*blocks;
    auto dot=[](uint4 a0,uint4 a1,uint4 b0,uint4 b1){
        int acc=__dp4a(int(a0.x),int(b0.x),0);acc=__dp4a(int(a0.y),int(b0.y),acc);acc=__dp4a(int(a0.z),int(b0.z),acc);acc=__dp4a(int(a0.w),int(b0.w),acc);
        acc=__dp4a(int(a1.x),int(b1.x),acc);acc=__dp4a(int(a1.y),int(b1.y),acc);acc=__dp4a(int(a1.z),int(b1.z),acc);return __dp4a(int(a1.w),int(b1.w),acc);};
    // All loads of the warp first: weights of its four blocks, then the inputs.
    uint4 wc[2][2],ws[2][2];float fc[2],fs[2];
    #pragma unroll
    for(int j=0;j<2;++j){
        const int b=lane+j*32,c=half+b;
        wc[j][0]=codes[b*2];wc[j][1]=codes[b*2+1];ws[j][0]=codes[c*2];ws[j][1]=codes[c*2+1];
        fc[j]=__half2float(scales[b]);fs[j]=__half2float(scales[c]);
    }
    #pragma unroll
    for(int j=0;j<2;++j){
        const int b=lane+j*32,c=half+b;
        const auto* in=reinterpret_cast<const uint4*>(x[0].codes);
        term[warp][4][b]=float(dot(wc[j][0],wc[j][1],in[b*2],in[b*2+1]));factor[warp][4][b]=fc[j]*x[0].scale[b];
        #pragma unroll
        for(int h=0;h<4;++h){
            const auto* sin=reinterpret_cast<const uint4*>(x[h].codes);
            term[warp][h][b]=float(dot(ws[j][0],ws[j][1],sin[c*2],sin[c*2+1]));factor[warp][h][b]=fs[j]*x[h].scale[c];
        }
    }
    __syncwarp();
    if(lane<4){
        float sum=0.f;
        for(int b=0;b<half;++b)sum=fmaf(term[warp][4][b],factor[warp][4][b],sum);
        for(int b=0;b<half;++b)sum=fmaf(term[warp][lane][b],factor[warp][lane][b],sum);
        y[lane*m.n+row]=sum;
    }
}
// [embedding | stream state] of the four streams, written directly as the Q8 image of project_eh_q8
// (the values pack_q8_input would give for the concatenated row).
__global__ void concatenate_eh_q8(const float* e,const float* h,Q8Input* image){
    const int col=blockIdx.x*128+threadIdx.x,stream=blockIdx.y;
    store_q8(image+stream,col,col<hidden?e[col]:h[stream*hidden+col-hidden]);
}

// All routes of a prefix block, grouped by expert in runs of up to 32 tokens.
struct ExpertRun {int expert,count;short token[run_tokens];signed char rank[run_tokens];};
constexpr int max_runs(int rows){return rows*8/run_tokens+256;}
struct ExpertRuns {int count;ExpertRun run[max_runs(max_prefix_rows)];};


// group_expert_runs on sixteen CTAs: a CTA owns sixteen experts and a thread one sixteenth of the routes of
// one of them, so a thread scans 1/16 of what it scanned alone. Runs of an expert hold the same tokens in the
// same order; only the order of the experts in the list differs, and nothing depends on it.
// out->count must be zero at launch.
__global__ void group_expert_runs_wide(const int* ids,size_t stride,int rows,ExpertRuns* out){
    __shared__ uint8_t choice[max_prefix_rows*8];
    __shared__ int counts[16][16],first_run[16],total_uses[16];
    const int thread=threadIdx.x,local=thread/16,segment=thread%16,e=blockIdx.x*16+local;
    const int total=rows*8,span=(total+15)/16,begin=min(total,segment*span),end=min(total,begin+span);
    for(int i=thread;i<total;i+=256)choice[i]=next_row(ids,(i/8)*stride)[i%8];
    __syncthreads();
    int uses=0;
    for(int i=begin;i<end;++i)uses+=choice[i]==e;
    counts[local][segment]=uses;
    __syncthreads();
    if(!segment){
        int all=0;for(int j=0;j<16;++j)all+=counts[local][j];
        total_uses[local]=all;
        first_run[local]=all?atomicAdd(&out->count,(all+run_tokens-1)/run_tokens):0;
    }
    __syncthreads();
    if(!uses)return;
    int entry=0;for(int j=0;j<segment;++j)entry+=counts[local][j];
    const int first=first_run[local],all=total_uses[local];
    for(int i=begin;i<end;++i){
        if(choice[i]!=e)continue;
        auto& run=out->run[first+entry/run_tokens];
        const int slot=entry%run_tokens;
        if(!slot){run.expert=e;run.count=min(run_tokens,all-entry);}
        run.token[slot]=i/8;run.rank[slot]=i%8;++entry;
    }
}

// The two steps of one lane inside half a K-quant superblock: every A fragment
// of its four 32-weight groups comes from these six words.
template<Type qt> __device__ __forceinline__ void load_half(const uint8_t* codes,int half,int quad,
                                                            unsigned low[2][2],unsigned high[2]){
    #pragma unroll
    for(int s=0;s<2;++s){
        const int word=s*4+quad;
        const uint8_t* plane=qt==Q6?codes+half*64:codes+32+half*64;
        low[s][0]=reinterpret_cast<const unsigned*>(plane)[word];
        low[s][1]=reinterpret_cast<const unsigned*>(plane+32)[word];
        high[s]=reinterpret_cast<const unsigned*>(qt==Q6?codes+128+half*32:codes)[word];
    }
}
template<Type qt> __device__ __forceinline__ unsigned fragment(const unsigned low[2],unsigned high,int group){
    const int j=group%4;
    if constexpr(qt==Q6)
        return __vsub4(((low[j%2]>>(4*(j/2)))&0x0f0f0f0fu)|(((high>>(2*j))&0x03030303u)<<4),0x20202020u);
    return ((low[j/2]>>(4*(j%2)))&0x0f0f0f0fu)|(((high>>group)&0x01010101u)<<4);
}

template<Type qt,bool gu,int tiles>
__device__ __forceinline__ void expert_tc_rows(Matrix a,Matrix b,const ExpertRun& run,const Q8Input* images,
                                               float* dst,size_t stride,int8_t* codes,float* scales,float* sums){
    const int thread=threadIdx.x,lane=thread%32,g=lane/4,quad=lane%4;
    const int row=blockIdx.y*64+(thread/32)*8+g;
    const int count=run.count;
    a=expert_slice(a,run.expert);if constexpr(gu)b=expert_slice(b,run.expert);
    constexpr int code_bytes=qt==Q6?192:160,meta_bytes=qt==Q6?18:16;
    const int chunks=a.k/256;
    float gate[tiles][2]={},up[tiles][2]={};
    for(int chunk=0;chunk<chunks;++chunk){
        for(int i=thread;i<tiles*128;i+=256){
            const int slot=i/16;
            uint4 v=make_uint4(0,0,0,0);
            if(slot<count){
                const int base=gu?0:run.rank[slot]*(a.k/16);
                v=reinterpret_cast<const uint4*>(images[run.token[slot]].codes)[base+chunk*16+i%16];
            }
            *reinterpret_cast<uint4*>(codes+slot*staged_stride+(i%16)*16)=v;
        }
        if(thread<tiles*64){
            const int slot=thread/8;
            float scale=0.f;
            if(slot<count){
                const int base=gu?0:run.rank[slot]*(a.k/32);
                scale=images[run.token[slot]].scale[base+chunk*8+thread%8];
            }
            scales[thread]=scale;
        }
        __syncthreads();
        if constexpr(qt==Q5){
            if(thread<tiles*64){
                const int* word=reinterpret_cast<const int*>(codes+(thread/8)*staged_stride+(thread%8)*32);
                int total=0;
                #pragma unroll
                for(int j=0;j<8;++j)total=__dp4a(word[j],0x01010101,total);
                sums[thread]=scales[thread]*float(total);
            }
            __syncthreads();
        }
        const size_t block=size_t(row*chunks+chunk)*a.block_stride;
        const uint8_t* gc=a.codes+block*code_bytes;
        const uint8_t* gm=a.meta+block*meta_bytes;
        const uint8_t* uc=gu?b.codes+block*code_bytes:gc;
        const uint8_t* um=gu?b.meta+block*meta_bytes:gm;
        #pragma unroll
        for(int half=0;half<2;++half){
            unsigned gl[2][2],gh[2],ul[2][2],uh[2];
            load_half<qt>(gc,half,quad,gl,gh);
            if constexpr(gu)load_half<qt>(uc,half,quad,ul,uh);
            #pragma unroll
            for(int j=0;j<4;++j){
                const int group=half*4+j;
                float xs[tiles][2];
                #pragma unroll
                for(int t=0;t<tiles;++t){
                    xs[t][0]=scales[(t*8+quad*2)*8+group];xs[t][1]=scales[(t*8+quad*2+1)*8+group];
                }
                int gd[tiles][2]={},ud[tiles][2]={};
                #pragma unroll
                for(int s=0;s<2;++s){
                    const unsigned ga=fragment<qt>(gl[s],gh[s],group);
                    const unsigned ua=gu?fragment<qt>(ul[s],uh[s],group):0u;
                    #pragma unroll
                    for(int t=0;t<tiles;++t){
                        const unsigned x=*reinterpret_cast<const unsigned*>(
                            codes+(t*8+g)*staged_stride+group*32+s*16+quad*4);
                        mma8(gd[t][0],gd[t][1],ga,x);
                        if constexpr(gu)mma8(ud[t][0],ud[t][1],ua,x);
                    }
                    if constexpr(qt==Q6){
                        // Q6_K carries one scale for every 16 weights: exactly one fragment.
                        const float gs=half_value(gm+16)*int8_t(gm[group*2+s]);
                        const float us=gu?half_value(um+16)*int8_t(um[group*2+s]):0.f;
                        #pragma unroll
                        for(int t=0;t<tiles;++t){
                            #pragma unroll
                            for(int c=0;c<2;++c){
                                gate[t][c]=fmaf(float(gd[t][c]),gs*xs[t][c],gate[t][c]);gd[t][c]=0;
                                if constexpr(gu){up[t][c]=fmaf(float(ud[t][c]),us*xs[t][c],up[t][c]);ud[t][c]=0;}
                            }
                        }
                    }
                }
                if constexpr(qt==Q5){
                    float gs,gb,us=0.f,ub=0.f;
                    expert_factors<Q5>(gm,group,0,gs,gb);
                    if constexpr(gu)expert_factors<Q5>(um,group,0,us,ub);
                    #pragma unroll
                    for(int t=0;t<tiles;++t){
                        #pragma unroll
                        for(int c=0;c<2;++c){
                            const float offset=sums[(t*8+quad*2+c)*8+group];
                            gate[t][c]=fmaf(float(gd[t][c]),gs*xs[t][c],fmaf(-gb,offset,gate[t][c]));
                            if constexpr(gu)up[t][c]=fmaf(float(ud[t][c]),us*xs[t][c],fmaf(-ub,offset,up[t][c]));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int t=0;t<tiles;++t){
        #pragma unroll
        for(int c=0;c<2;++c){
            const int slot=t*8+quad*2+c;
            if(slot>=count)continue;
            float result=gate[t][c];
            if constexpr(gu)result*=sigmoid(result)*up[t][c];
            next_row(dst,run.token[slot]*stride)[run.rank[slot]*a.n+row]=result;
        }
    }
}

// Expert projections with sixteen weight rows per warp (two row groups for every staged B fragment): a CTA
// owns 128 rows of one run, so a staged token serves twice the rows. Per (row, token) the sums are those of
// expert_tc_rows. Used for the down projection (1.89 -> 1.38 ms per 2048-row block); for gate+up it is
// slower than expert_tc (2.5 -> 2.7 ms: twice the registers per thread) and is not wired.
template<Type qt,bool gu,int tiles>
__device__ __forceinline__ void expert_tc_rows_tall(Matrix a,Matrix b,const ExpertRun& run,const Q8Input* images,
                                                    float* dst,size_t stride,int8_t* codes,float* scales,float* sums){
    const int thread=threadIdx.x,lane=thread%32,g=lane/4,quad=lane%4;
    const int rows[2]={int(blockIdx.y)*128+(thread/32)*16+g,int(blockIdx.y)*128+(thread/32)*16+g+8};
    const int count=run.count;
    a=expert_slice(a,run.expert);if constexpr(gu)b=expert_slice(b,run.expert);
    constexpr int code_bytes=qt==Q6?192:160,meta_bytes=qt==Q6?18:16;
    const int chunks=a.k/256;
    float gate[2][tiles][2]={},up[2][tiles][2]={};
    for(int chunk=0;chunk<chunks;++chunk){
        for(int i=thread;i<tiles*128;i+=256){
            const int slot=i/16;
            uint4 v=make_uint4(0,0,0,0);
            if(slot<count){
                const int base=gu?0:run.rank[slot]*(a.k/16);
                v=reinterpret_cast<const uint4*>(images[run.token[slot]].codes)[base+chunk*16+i%16];
            }
            *reinterpret_cast<uint4*>(codes+slot*staged_stride+(i%16)*16)=v;
        }
        if(thread<tiles*64){
            const int slot=thread/8;
            float scale=0.f;
            if(slot<count){
                const int base=gu?0:run.rank[slot]*(a.k/32);
                scale=images[run.token[slot]].scale[base+chunk*8+thread%8];
            }
            scales[thread]=scale;
        }
        __syncthreads();
        if constexpr(qt==Q5){
            if(thread<tiles*64){
                const int* word=reinterpret_cast<const int*>(codes+(thread/8)*staged_stride+(thread%8)*32);
                int total=0;
                #pragma unroll
                for(int j=0;j<8;++j)total=__dp4a(word[j],0x01010101,total);
                sums[thread]=scales[thread]*float(total);
            }
            __syncthreads();
        }
        const uint8_t *gc[2],*gm[2],*uc[2],*um[2];
        #pragma unroll
        for(int e=0;e<2;++e){
            const size_t block=size_t(rows[e]*chunks+chunk)*a.block_stride;
            gc[e]=a.codes+block*code_bytes;gm[e]=a.meta+block*meta_bytes;
            uc[e]=gu?b.codes+block*code_bytes:gc[e];um[e]=gu?b.meta+block*meta_bytes:gm[e];
        }
        #pragma unroll
        for(int half=0;half<2;++half){
            unsigned gl[2][2][2],gh[2][2],ul[2][2][2],uh[2][2];
            #pragma unroll
            for(int e=0;e<2;++e){
                load_half<qt>(gc[e],half,quad,gl[e],gh[e]);
                if constexpr(gu)load_half<qt>(uc[e],half,quad,ul[e],uh[e]);
            }
            #pragma unroll
            for(int j=0;j<4;++j){
                const int group=half*4+j;
                float xs[tiles][2];
                #pragma unroll
                for(int t=0;t<tiles;++t){
                    xs[t][0]=scales[(t*8+quad*2)*8+group];xs[t][1]=scales[(t*8+quad*2+1)*8+group];
                }
                int gd[2][tiles][2]={},ud[2][tiles][2]={};
                #pragma unroll
                for(int s=0;s<2;++s){
                    unsigned ga[2],ua[2]={0u,0u};
                    #pragma unroll
                    for(int e=0;e<2;++e){ga[e]=fragment<qt>(gl[e][s],gh[e][s],group);
                        if constexpr(gu)ua[e]=fragment<qt>(ul[e][s],uh[e][s],group);}
                    #pragma unroll
                    for(int t=0;t<tiles;++t){
                        const unsigned x=*reinterpret_cast<const unsigned*>(
                            codes+(t*8+g)*staged_stride+group*32+s*16+quad*4);
                        #pragma unroll
                        for(int e=0;e<2;++e){
                            mma8(gd[e][t][0],gd[e][t][1],ga[e],x);
                            if constexpr(gu)mma8(ud[e][t][0],ud[e][t][1],ua[e],x);
                        }
                    }
                    if constexpr(qt==Q6){
                        #pragma unroll
                        for(int e=0;e<2;++e){
                            const float gs=half_value(gm[e]+16)*int8_t(gm[e][group*2+s]);
                            const float us=gu?half_value(um[e]+16)*int8_t(um[e][group*2+s]):0.f;
                            #pragma unroll
                            for(int t=0;t<tiles;++t){
                                #pragma unroll
                                for(int c=0;c<2;++c){
                                    gate[e][t][c]=fmaf(float(gd[e][t][c]),gs*xs[t][c],gate[e][t][c]);gd[e][t][c]=0;
                                    if constexpr(gu){up[e][t][c]=fmaf(float(ud[e][t][c]),us*xs[t][c],up[e][t][c]);ud[e][t][c]=0;}
                                }
                            }
                        }
                    }
                }
                if constexpr(qt==Q5){
                    #pragma unroll
                    for(int e=0;e<2;++e){
                        float gs,gb,us=0.f,ub=0.f;
                        expert_factors<Q5>(gm[e],group,0,gs,gb);
                        if constexpr(gu)expert_factors<Q5>(um[e],group,0,us,ub);
                        #pragma unroll
                        for(int t=0;t<tiles;++t){
                            #pragma unroll
                            for(int c=0;c<2;++c){
                                const float offset=sums[(t*8+quad*2+c)*8+group];
                                gate[e][t][c]=fmaf(float(gd[e][t][c]),gs*xs[t][c],fmaf(-gb,offset,gate[e][t][c]));
                                if constexpr(gu)up[e][t][c]=fmaf(float(ud[e][t][c]),us*xs[t][c],fmaf(-ub,offset,up[e][t][c]));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int t=0;t<tiles;++t){
        #pragma unroll
        for(int c=0;c<2;++c){
            const int slot=t*8+quad*2+c;
            if(slot>=count)continue;
            float* y=next_row(dst,run.token[slot]*stride)+run.rank[slot]*a.n;
            #pragma unroll
            for(int e=0;e<2;++e){
                float result=gate[e][t][c];
                if constexpr(gu)result*=sigmoid(result)*up[e][t][c];
                y[rows[e]]=result;
            }
        }
    }
}
template<Type qt,bool gu>
__global__ void __launch_bounds__(256) expert_tc_tall(Matrix a,Matrix b,const ExpertRuns* plan,const Q8Input* images,float* dst,size_t stride){
    __shared__ alignas(16) int8_t codes[run_tokens*staged_stride];
    __shared__ float scales[run_tokens*8],sums[run_tokens*8];
    if(int(blockIdx.x)>=plan->count)return;
    const ExpertRun& run=plan->run[blockIdx.x];
    switch((run.count+7)/8){
        case 1:expert_tc_rows_tall<qt,gu,1>(a,b,run,images,dst,stride,codes,scales,sums);break;
        case 2:expert_tc_rows_tall<qt,gu,2>(a,b,run,images,dst,stride,codes,scales,sums);break;
        case 3:expert_tc_rows_tall<qt,gu,3>(a,b,run,images,dst,stride,codes,scales,sums);break;
        case 4:expert_tc_rows_tall<qt,gu,4>(a,b,run,images,dst,stride,codes,scales,sums);break;
    }
}
template<bool gu> inline void launch_expert_tall(Matrix a,Matrix b,const ExpertRuns* plan,const Q8Input* image,float* dst,size_t stride,int rows){
    const dim3 grid(max_runs(rows),a.n/128);
    if(a.kind==Q6)expert_tc_tall<Q6,gu><<<grid,256>>>(a,b,plan,image,dst,stride);
    else if(a.kind==Q5)expert_tc_tall<Q5,gu><<<grid,256>>>(a,b,plan,image,dst,stride);
    else throw std::runtime_error("unsupported prompt expert encoding");
}
template<Type qt,bool gu>
__global__ void __launch_bounds__(256) expert_tc(Matrix a,Matrix b,const ExpertRuns* plan,
                                                 const Q8Input* images,float* dst,size_t stride){
    __shared__ alignas(16) int8_t codes[run_tokens*staged_stride];
    __shared__ float scales[run_tokens*8],sums[run_tokens*8];
    if(int(blockIdx.x)>=plan->count)return;
    const ExpertRun& run=plan->run[blockIdx.x];
    switch((run.count+7)/8){
        case 1:expert_tc_rows<qt,gu,1>(a,b,run,images,dst,stride,codes,scales,sums);break;
        case 2:expert_tc_rows<qt,gu,2>(a,b,run,images,dst,stride,codes,scales,sums);break;
        case 3:expert_tc_rows<qt,gu,3>(a,b,run,images,dst,stride,codes,scales,sums);break;
        case 4:expert_tc_rows<qt,gu,4>(a,b,run,images,dst,stride,codes,scales,sums);break;
    }
}
template<bool gu> inline void launch_expert_tc(Matrix a,Matrix b,const ExpertRuns* plan,const Q8Input* image,
                                               float* dst,size_t stride,int rows){
    const dim3 grid(max_runs(rows),a.n/64);
    if(a.kind==Q6)expert_tc<Q6,gu><<<grid,256>>>(a,b,plan,image,dst,stride);
    else if(a.kind==Q5)expert_tc<Q5,gu><<<grid,256>>>(a,b,plan,image,dst,stride);
    else throw std::runtime_error("unsupported prompt expert encoding");
}
}
