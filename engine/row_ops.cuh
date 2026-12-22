#pragma once
#include "q8_dot.cuh"

namespace sm75 {
__global__ void hc_mix_rows(const float* normalized,const float* gate,float* output,size_t stride){
    const int i=blockIdx.x*256+threadIdx.x;const size_t off=blockIdx.y*stride;
    normalized=next_row(normalized,off);gate=next_row(gate,off);
    float value=0.f;
    for(int h=0;h<4;++h)value+=normalized[h*hidden+i]*sigmoid(gate[h*hidden+i]);
    next_row(output,off)[i]=value*0.25f;
}
__global__ void route_prompt_rows(const float* logits,int* ids,float* probabilities,size_t stride,int rows){
    const int row=blockIdx.x*4+threadIdx.x/32;
    if(row>=rows)return;
    select_eight(next_row(logits,row*stride),next_row(ids,row*stride),next_row(probabilities,row*stride),threadIdx.x%32);
}
__global__ void shared_activation_image(const float* gate,const float* up,Q8Input* image,size_t stride){
    const int r=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    const float x=next_row(gate,r*stride)[i];
    store_q8(image+r,i,x*(sigmoid(x)*next_row(up,r*stride)[i]));
}
// Shared expert gate and up rows read the same activation image: one launch,
// SwiGLU applied where the two sums meet.
template<int R>
__global__ void shared_gate_up(Matrix gate,Matrix up,const Q8Input* image,float* out,size_t stride){
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=gate.n)return;
    const int tiles=gate.k/16;
    const int4* gw=reinterpret_cast<const int4*>(gate.codes)+size_t(row)*tiles;
    const int4* uw=reinterpret_cast<const int4*>(up.codes)+size_t(row)*tiles;
    const __half* gs=reinterpret_cast<const __half*>(gate.meta)+size_t(row)*(gate.k/32);
    const __half* us=reinterpret_cast<const __half*>(up.meta)+size_t(row)*(gate.k/32);
    float g[R]={},u[R]={};
    for(int i=lane;i<tiles;i+=32){
        const int4 a=gw[i],b=uw[i];
        const float fa=__half2float(gs[i/2]),fb=__half2float(us[i/2]);
        #pragma unroll
        for(int r=0;r<R;++r){
            const int4 x=reinterpret_cast<const int4*>(image[r].codes)[i];const float xs=image[r].scale[i/2];
            g[r]=fmaf(float(dot16(a,x)),fa*xs,g[r]);u[r]=fmaf(float(dot16(b,x)),fb*xs,u[r]);
        }
    }
    #pragma unroll
    for(int r=0;r<R;++r){
        const float x=warp_sum(g[r]),y=warp_sum(u[r]);
        if(!lane)next_row(out,r*stride)[row]=x*(sigmoid(x)*y);
    }
}
// hc_low_image + hc_up_mix in one launch: every CTA rebuilds the 256-value
// low activation image (same rounding) instead of waiting for a separate kernel.
template<int R>
__global__ void hc_tail(Matrix m,const float* low,const float* norm,float* mixed,Q8Input* out,size_t stride){
    constexpr int count=R;
    __shared__ int4 codes[count][16];
    __shared__ float scale[count][8],gate[count][4][32];
    const int thread=threadIdx.x,h=thread/32,lane=thread%32,col=blockIdx.x*32+lane;
    #pragma unroll
    for(int r=0;r<count;++r){
        #pragma unroll
        for(int j=0;j<2;++j){
            const int at=j*128+thread;
            const float x=next_row(low,r*stride)[at]*0.25f,y=x*sigmoid(x);
            float peak=fabsf(y);
            for(int delta=16;delta;delta/=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,delta));
            const float step=peak/127.f;
            const int code=step>0?__float2int_rn(y/step):0;
            reinterpret_cast<int8_t*>(codes[r])[at]=static_cast<int8_t>(max(-127,min(127,code)));
            if(!lane)scale[r][at/32]=step;
        }
    }
    __syncthreads();
    const size_t row=size_t(h)*hidden+col;
    const int4* weights=reinterpret_cast<const int4*>(m.codes)+row*16;
    const __half* factors=reinterpret_cast<const __half*>(m.meta)+row*8;
    float v[count][16];
    #pragma unroll
    for(int i=0;i<16;++i){
        const int4 weight=weights[i];const float ws=__half2float(factors[i/2]);
        #pragma unroll
        for(int r=0;r<count;++r)
            v[r][i]=__fmul_rn(float(dot16(weight,codes[r][i])),__fmul_rn(ws,scale[r][i/2]));
    }
    #pragma unroll
    for(int r=0;r<count;++r){
        #pragma unroll
        for(int d=8;d;d/=2){
            #pragma unroll
            for(int i=0;i<d;++i)v[r][i]=__fadd_rn(v[r][i],v[r][i+d]);
        }
        gate[r][h][lane]=sigmoid(v[r][0]);
    }
    __syncthreads();
    if(h)return;
    #pragma unroll
    for(int r=0;r<count;++r){
        const float* normalized=next_row(norm,r*stride);
        float value=0.f;
        for(int s=0;s<4;++s)value+=normalized[s*hidden+col]*gate[r][s][lane];
        value*=0.25f;
        next_row(mixed,r*stride)[col]=value;store_q8(out+r,col,value);
    }
}
// Two Q8 matrices over the same activation image in one grid.
template<int R>
__global__ void project_q8_dual(Matrix a,Matrix b,const Q8Input* image,float* ya,float* yb,size_t stride){
    int row=blockIdx.x*4+threadIdx.x/32;const int lane=threadIdx.x%32;
    Matrix m=a;float* out=ya;
    if(row>=a.n){row-=a.n;m=b;out=yb;}
    if(row>=m.n)return;
    const int tiles=m.k/16;
    const int4* weights=reinterpret_cast<const int4*>(m.codes)+size_t(row)*tiles;
    const __half* scales=reinterpret_cast<const __half*>(m.meta)+size_t(row)*(m.k/32);
    float x[R]={};
    for(int i=lane;i<tiles;i+=32){
        const int4 weight=weights[i];const float ws=__half2float(scales[i/2]);
        #pragma unroll
        for(int r=0;r<R;++r)x[r]=fmaf(float(dot16(weight,reinterpret_cast<const int4*>(image[r].codes)[i])),ws*image[r].scale[i/2],x[r]);
    }
    #pragma unroll
    for(int r=0;r<R;++r){const float v=warp_sum(x[r]);if(!lane)next_row(out,r*stride)[row]=v;}
}
// A warp waits for each of its loads, so the short decode kernels are bound by
// the number of serial load rounds per warp, not by bandwidth. These variants
// spread one weight row over many warps: one or two rounds instead of 16-64.
template<int R>
__global__ void __launch_bounds__(512) project_q8_wide(Matrix m,const Q8Input* image,float* out,size_t stride){
    constexpr int count=R;
    __shared__ float product[count][512],factor[count][512];
    const int row=blockIdx.x,lane=threadIdx.x%32,tiles=m.k/16;
    const int4* weights=reinterpret_cast<const int4*>(m.codes)+size_t(row)*tiles;
    const __half* scales=reinterpret_cast<const __half*>(m.meta)+size_t(row)*(m.k/32);
    for(int i=threadIdx.x;i<tiles;i+=512){
        const int4 weight=weights[i];const float ws=__half2float(scales[i/2]);
        #pragma unroll
        for(int r=0;r<count;++r){
            product[r][i]=float(dot16(weight,reinterpret_cast<const int4*>(image[r].codes)[i]));
            factor[r][i]=ws*image[r].scale[i/2];
        }
    }
    __syncthreads();
    if(threadIdx.x>=32)return;
    #pragma unroll
    for(int r=0;r<count;++r){
        float a=0.f;
        for(int i=lane;i<tiles;i+=32)a=fmaf(product[r][i],factor[r][i],a);
        a=warp_sum(a);
        if(!lane)next_row(out,r*stride)[row]=a;
    }
}
static_assert(step_cap*512*2*sizeof(float)<=48*1024,"project_q8_wide: shared memory of one CTA");
template<int R>
__global__ void route_scores_wide(Matrix router,Matrix control,const float* x,float* scores,float* gate,size_t stride){
    __shared__ float4 staged[hidden/4];
    int row=blockIdx.x;const int lane=threadIdx.x%32;
    const float* weights;float* out;
    if(row<router.n){weights=reinterpret_cast<const float*>(router.codes)+size_t(row)*router.k;out=scores+row;}
    else{row-=router.n;weights=reinterpret_cast<const float*>(control.codes)+size_t(row)*control.k;out=gate+row;}
    for(int i=threadIdx.x;i<router.k/4;i+=blockDim.x)staged[i]=reinterpret_cast<const float4*>(weights)[i];
    __syncthreads();
    if(threadIdx.x>=32)return;
    const float* w=reinterpret_cast<const float*>(staged);float a[R]={};
    for(int k=lane;k<router.k;k+=32){const float v=w[k];
        #pragma unroll
        for(int r=0;r<R;++r)a[r]=fmaf(v,next_row(x,r*stride)[k],a[r]);}
    #pragma unroll
    for(int r=0;r<R;++r){const float v=warp_sum(a[r]);if(!lane)*next_row(out,r*stride)=v;}
}
// hc_tail with sixteen lanes per 256-byte weight row: four load rounds per
// warp (one per stream). Same products, same pairwise reduction tree.
template<int R>
__global__ void __launch_bounds__(512) hc_tail_wide(Matrix m,const float* low,const float* norm,float* mixed,Q8Input* out,size_t stride){
    constexpr int count=R;
    __shared__ int4 codes[count][16];
    __shared__ float scale[count][8],result[count][32];
    const int thread=threadIdx.x,warp=thread/32,lane=thread%32,word=lane%16;
    const int local=warp*2+lane/16,col=blockIdx.x*32+local;
    if(thread<256){
        #pragma unroll
        for(int r=0;r<count;++r){
            const float x=next_row(low,r*stride)[thread]*0.25f,y=x*sigmoid(x);
            float peak=fabsf(y);
            for(int delta=16;delta;delta/=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,delta));
            const float step=peak/127.f;
            const int code=step>0?__float2int_rn(y/step):0;
            reinterpret_cast<int8_t*>(codes[r])[thread]=static_cast<int8_t>(max(-127,min(127,code)));
            if(!lane)scale[r][thread/32]=step;
        }
    }
    __syncthreads();
    float value[count]={};
    #pragma unroll
    for(int s=0;s<4;++s){
        const size_t row=size_t(s)*hidden+col;
        const int4 weight=reinterpret_cast<const int4*>(m.codes)[row*16+word];
        const float ws=__half2float(reinterpret_cast<const __half*>(m.meta)[row*8+word/2]);
        #pragma unroll
        for(int r=0;r<count;++r){
            float v=__fmul_rn(float(dot16(weight,codes[r][word])),__fmul_rn(ws,scale[r][word/2]));
            #pragma unroll
            for(int d=8;d;d/=2)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,d));
            value[r]+=next_row(norm,r*stride)[row]*sigmoid(v);
        }
    }
    if(!word){
        #pragma unroll
        for(int r=0;r<count;++r)result[r][local]=value[r]*0.25f;
    }
    __syncthreads();
    if(thread>=32)return;
    #pragma unroll
    for(int r=0;r<count;++r){
        const float v=result[r][lane];
        next_row(mixed,r*stride)[blockIdx.x*32+lane]=v;store_q8(out+r,blockIdx.x*32+lane,v);
    }
}
// ---- Exact arg-max of the Q8 language head at about half the weight traffic.
// Every code is w = 16*hi + lo with hi the signed high nibble and lo in 0..15.
// For one 32-weight block with activation codes x:
//   sum w*x = 16*sum(hi*x) + 7.5*sum(x) + r,  |r| <= 7.5*sum|x|.
// The prepass reads only the nibble plane and the scales and yields, per row,
// an estimate and an upper bound of the logit. A row can hold the maximum only
// if its upper bound reaches the exactly computed logit of the best estimate;
// those rows are recomputed with the arithmetic of project_q8_int.
struct HeadSide {float center[step_cap][hidden/32],spread[step_cap][hidden/32];};
__global__ void head_nibbles(Matrix head,uint2* plane){
    const size_t tile=size_t(blockIdx.x)*256+threadIdx.x;
    if(tile>=size_t(head.n)*(hidden/16))return;
    const uint4 c=reinterpret_cast<const uint4*>(head.codes)[tile];
    plane[tile]=make_uint2(((c.x>>4)&0x0f0f0f0fu)|(c.y&0xf0f0f0f0u),((c.z>>4)&0x0f0f0f0fu)|(c.w&0xf0f0f0f0u));
}
__global__ void head_side(const Q8Input* image,HeadSide* side){
    const int r=blockIdx.x,b=threadIdx.x;
    const int8_t* codes=image[r].codes+b*32;
    int total=0,magnitude=0;
    for(int j=0;j<32;++j){total+=codes[j];magnitude+=abs(int(codes[j]));}
    const float scale=7.5f*image[r].scale[b];
    side->center[r][b]=scale*float(total);side->spread[r][b]=scale*float(magnitude);
}
__device__ __forceinline__ int signed_nibbles(unsigned v){return int(__vsub4(v^0x08080808u,0x08080808u));}
template<int R>
__global__ void head_bounds(Matrix m,const uint2* plane,const Q8Input* image,const HeadSide* side,
                            float* guess,float* upper,size_t stride){
    constexpr int count=R;
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=m.n)return;
    const uint2* nibbles=plane+size_t(row)*(hidden/16);
    const __half* scales=reinterpret_cast<const __half*>(m.meta)+size_t(row)*(hidden/32);
    float estimate[count]={},bound[count]={};
    #pragma unroll
    for(int i=lane;i<hidden/16;i+=32){
        const uint2 n=nibbles[i];const float ws=__half2float(scales[i/2]);
        const int a=signed_nibbles(n.x&0x0f0f0f0fu),b=signed_nibbles((n.x>>4)&0x0f0f0f0fu);
        const int c=signed_nibbles(n.y&0x0f0f0f0fu),d=signed_nibbles((n.y>>4)&0x0f0f0f0fu);
        #pragma unroll
        for(int r=0;r<count;++r){
            const int4 x=reinterpret_cast<const int4*>(image[r].codes)[i];
            int h=__dp4a(a,x.x,0);h=__dp4a(b,x.y,h);h=__dp4a(c,x.z,h);h=__dp4a(d,x.w,h);
            estimate[r]=fmaf(float(16*h),ws*image[r].scale[i/2],estimate[r]);
            if(!(lane&1)){estimate[r]=fmaf(ws,side->center[r][i/2],estimate[r]);
                bound[r]=fmaf(ws,side->spread[r][i/2],bound[r]);}
        }
    }
    #pragma unroll
    for(int r=0;r<count;++r){
        const float e=warp_sum(estimate[r]),b=warp_sum(bound[r]);
        // FP32 rounding of both passes stays below 3e-4 of the bound.
        if(!lane){next_row(guess,r*stride)[row]=e;upper[size_t(r)*m.n+row]=e+b*1.002f+1e-5f*fabsf(e);}
    }
}
__device__ __forceinline__ float head_exact_row(const Matrix& m,int row,const Q8Input& image,int lane){
    const int tiles=m.k/16;
    const int4* weights=reinterpret_cast<const int4*>(m.codes)+size_t(row)*tiles;
    const __half* scales=reinterpret_cast<const __half*>(m.meta)+size_t(row)*(m.k/32);
    float a=0.f;
    for(int i=lane;i<tiles;i+=32){
        const int4 weight=weights[i];
        const float ws=__half2float(scales[i/2]);
        const int first=dot16(weight,reinterpret_cast<const int4*>(image.codes)[i]);
        a=fmaf(float(first),ws*image.scale[i/2],a);
    }
    return warp_sum(a);
}
// For the rows named by `rows` (bit r): the exact logit of the token with the best estimate. No token whose
// upper bound is below it can be the most probable one.
__global__ void head_threshold(Matrix m,const Q8Input* image,const Pick* best,size_t stride,float* threshold,unsigned rows){
    const int r=blockIdx.x,lane=threadIdx.x;
    if(!(rows>>r&1))return;
    const float value=head_exact_row(m,next_row(best,r*stride)->id,image[r],lane);
    if(!lane)threshold[r]=value;
}
// Sampling: the `reach` rows with the best estimates, one from each of the best groups of `pick`, computed
// exactly. They are `reach` distinct rows, so the reach-th largest logit of the head is at least the
// smallest of these values. One warp per candidate, eight candidates per CTA.
__global__ void __launch_bounds__(256) head_top_exact(Matrix m,const Q8Input* image,const Pick* groups,int reach,float* values){
    __shared__ float score[256];__shared__ int ids[256];
    const int t=threadIdx.x,warp=t/32,lane=t%32,c=blockIdx.x*8+warp;
    score[t]=groups[t].score;ids[t]=groups[t].id;
    __syncthreads();
    if(c>=reach)return;
    int found=-1;
    for(int j=0;j<8;++j){
        const int g=lane*8+j;int rank=0;
        for(int i=0;i<256;++i)rank+=score[i]>score[g] || (score[i]==score[g] && i<g);
        if(rank==c)found=ids[g];
    }
    const unsigned mask=__ballot_sync(0xffffffffu,found>=0);
    found=__shfl_sync(0xffffffffu,found,__ffs(mask)-1);
    const float value=head_exact_row(m,found,*image,lane);
    if(!lane)values[c]=value;
}
// The best logit is at least the largest of these values, so `span` below it is also a valid cut.
__global__ void reach_threshold(const float* values,int reach,float span,float minus,float* threshold){
    if(threadIdx.x)return;
    float low=INFINITY,high=-INFINITY;for(int i=0;i<reach;++i){low=fminf(low,values[i]);high=fmaxf(high,values[i]);}
    *threshold=fmaxf(low,high-span)-minus;
}
template<int R>
__global__ void __launch_bounds__(256) head_survivors(Matrix m,const Q8Input* image,const float* upper,
                                                      const float* threshold,float* logits,size_t stride,int* counter){
    const int base=blockIdx.x*256+(threadIdx.x/32)*32,lane=threadIdx.x%32,row=base+lane;
    #pragma unroll
    for(int r=0;r<R;++r){
        const bool live=row<m.n && upper[size_t(r)*m.n+row]>=threshold[r];
        if(row<m.n && !live)next_row(logits,r*stride)[row]=-INFINITY;
        unsigned mask=__ballot_sync(0xffffffffu,live);
        if(mask && !lane)atomicAdd(counter,__popc(mask));
        while(mask){
            const int target=base+__ffs(mask)-1;mask&=mask-1;
            const float value=head_exact_row(m,target,image[r],lane);
            if(!lane)next_row(logits,r*stride)[target]=value;
        }
    }
}
// What the host needs of every row of a step, side by side for one read: the best token and, for the rows
// named by `sampled`, the head of the list of candidates.
struct RowRead {Pick top;int count;float bound;Pick first[64];};
__global__ void collect_rows(const Pick* top,size_t stride,const uint8_t* lists,size_t list_bytes,RowRead* out,unsigned sampled){
    const int r=blockIdx.x,t=threadIdx.x;
    if(!t)out[r].top=*next_row(top,r*stride);
    if(!(sampled>>r&1))return;
    const int* list=reinterpret_cast<const int*>(lists+r*list_bytes);
    if(!t){out[r].count=list[0];out[r].bound=__int_as_float(list[1]);}
    if(t<list[0])out[r].first[t]=reinterpret_cast<const Pick*>(list+2)[t];
}
// Neither the next HC nor the language head consumes a separate FFN output;
// they consume the updated four streams. Reuse the combined column directly.
__global__ void combine_residual(const float* parts,const float* prob,const float* shared,
                                 const float* control,const float* inject,float* residual,size_t stride){
    const size_t off=blockIdx.y*stride;
    const int col=blockIdx.x*256+threadIdx.x;
    parts=next_row(parts,off);prob=next_row(prob,off);residual=next_row(residual,off);inject=next_row(inject,off);
    float result=next_row(shared,off)[col]*sigmoid(*next_row(control,off));
    for(int rank=0;rank<8;++rank)result=fmaf(parts[rank*hidden+col],prob[rank],result);
    for(int h=0;h<4;++h){const int at=h*hidden+col;
        residual[at]=fmaf(result,2.f*sigmoid(inject[h]*0.25f),residual[at]);}
}
}
