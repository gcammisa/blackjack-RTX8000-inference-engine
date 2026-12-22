#pragma once
#include "prefix_rows.cuh"
#include "attention_tile.cuh"

namespace sm75 {
// Long-context attention state. Keys and values are stored as 6-bit codes with
// one FP16 scale per 32 values (832 B per cell and layer instead of 4096).
// The 256 codes of a head take 192 bytes: 128 of low nibbles (value 2n in the
// low half of byte n), then 64 of high bit pairs (value 4m+k at bit 2k of
// byte m). A code is the value divided by its scale, -31..31, stored plus 32.
// Attention reads only the cells a query may see: every cell while at most
// 512 pools are complete, else the 512 selected pools (2048 cells) plus the
// incomplete tail, so its cost does not grow with the context.
constexpr int kv_code_bytes=head_dim*3/4;
struct KvLayer {uint8_t* k;uint8_t* v;__half* ks;__half* vs;};
constexpr int sparse_pools=512, sparse_cells=sparse_pools*4;
__host__ __device__ inline int attention_count(int n){return n/4>sparse_pools?sparse_cells+n%4:n;}

__device__ __forceinline__ int kv_value(unsigned low,unsigned high){return int((low&15u)|((high&3u)<<4))-32;}
// The code of value i of a head (called by the 256 threads of the head); its warp leaves the scale of its 32 values.
__device__ __forceinline__ uint8_t kv_code(__half* scales,float y,int i){
    float peak=fabsf(y);
    for(int delta=16;delta;delta/=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,delta));
    const __half stored=__float2half_rn(peak/31.f);
    const float scale=__half2float(stored);
    const int code=scale>0.f?__float2int_rn(y/scale):0;
    if(!(i&31))scales[i/32]=stored;
    return uint8_t(max(-31,min(31,code))+32);
}
// Thread i writes byte i of the 192 that hold the codes of a head.
__device__ __forceinline__ void pack_kv(uint8_t* dst,const uint8_t* codes,int i){
    if(i<head_dim/2)dst[i]=(codes[2*i]&15)|((codes[2*i+1]&15)<<4);
    else if(i<kv_code_bytes){const uint8_t* c=codes+(i-head_dim/2)*4;
        dst[i]=(c[0]>>4)|((c[1]>>4)<<2)|((c[2]>>4)<<4)|((c[3]>>4)<<6);}
}
// Normalized, rotated key and raw value of every row, appended at its position.
template<class Where>
__global__ void append_kv(const float* key,const float* value,const float* gamma,KvLayer cache,Where where,size_t stride){
    __shared__ float tmp[8];__shared__ uint8_t codes[2][head_dim];
    const int head=blockIdx.x,row=blockIdx.y,i=threadIdx.x,cell=where.at(row);const Rope r=where.rope(row);
    const float* x=next_row(key,row*stride)+head*256;
    const float v=x[i],scale=rsqrtf(block_sum(v*v,tmp)/256.f+1e-6f);
    float y=v*scale*gamma[i];
    if(i<64)y=rotate(y,x[i^32]*scale*gamma[i^32],i,cell,r);
    const size_t at=size_t(where.region(row)+cell)*kv_heads+head;
    codes[0][i]=kv_code(cache.ks+at*8,y,i);
    codes[1][i]=kv_code(cache.vs+at*8,next_row(value,row*stride)[head*256+i],i);
    __syncthreads();
    pack_kv(cache.k+at*kv_code_bytes,codes[0],i);
    pack_kv(cache.v+at*kv_code_bytes,codes[1],i);
}
template<class Where>
__global__ void query_rows_q(const float* qkvz,const float* gamma,float* q,Where where,size_t stride){
    __shared__ float tmp[8];
    const int head=blockIdx.x,row=blockIdx.y,i=threadIdx.x;const Rope r=where.rope(row);
    const float* x=next_row(qkvz,row*stride)+head*512;
    const float v=x[i],scale=rsqrtf(block_sum(v*v,tmp)/256.f+1e-6f);
    float y=v*scale*gamma[i];
    if(i<64)y=rotate(y,x[i^32]*scale*gamma[i^32],i,where.at(row),r);
    next_row(q,row*stride)[head*256+i]=y;
}
// ---- Second version: one thread owns a whole pool (scoring) or cell
// (attention), with the queries in shared memory. No warp reductions in the
// inner loops. Pooled index keys are stored as FP16.
// Members of a pool group before `position` come from the per-layer raw slots.
__global__ void pool_rows_half(const float* temp,const float* raw,const float* gamma,__half* pooled,
                               int position,int first_group,size_t stride,Rope r){
    __shared__ float tmp[4];__shared__ float mean[128];
    const int g=first_group+blockIdx.x,i=threadIdx.x;
    float v=0;
    for(int j=0;j<4;++j){const int q=g*4+j;v+=q<position?raw[j*128+i]:next_row(temp,(q-position)*stride)[i];}
    v*=0.25f;mean[i]=v;
    const float scale=rsqrtf(block_sum(v*v,tmp)/128.f+1e-6f);
    float y=v*scale*gamma[i];
    if(i<64)y=rotate(y,mean[i^32]*scale*gamma[i^32],i,g*4,r);
    pooled[size_t(g)*128+i]=__float2half_rn(y);
}
// R consecutive rows of one conversation per CTA: 8 for prefix blocks, 1 to 4 for the rows of a request in
// a decode step, so no thread sums rows that do not exist.
template<int R>
__global__ void __launch_bounds__(256) index_score_half(const __half* pool,const float* query,float* scores,size_t pitch,
                                                        int position,int rows,size_t stride){
    __shared__ float q[R][512];
    const int first=blockIdx.y*R,t=threadIdx.x,b=blockIdx.x*256+t,live=min(R,rows-first);
    for(int r=0;r<R;++r)for(int i=t;i<512;i+=256)q[r][i]=r<live?next_row(query,(first+r)*stride)[i]:0.f;
    __syncthreads();
    if(b>=(position+rows)/4)return;
    const uint4* source=reinterpret_cast<const uint4*>(pool+size_t(b)*128);
    float acc[R][4]={};
    for(int c=0;c<4;++c){
        float key[32];
        #pragma unroll
        for(int j=0;j<4;++j){
            const uint4 raw=source[c*4+j];const unsigned words[4]={raw.x,raw.y,raw.z,raw.w};
            #pragma unroll
            for(int k=0;k<4;++k){
                key[j*8+k*2]=__half2float(__ushort_as_half(static_cast<unsigned short>(words[k]&0xffffu)));
                key[j*8+k*2+1]=__half2float(__ushort_as_half(static_cast<unsigned short>(words[k]>>16)));
            }
        }
        #pragma unroll
        for(int r=0;r<R;++r){
            #pragma unroll
            for(int h=0;h<4;++h){
                float a=acc[r][h];const float* row=q[r]+h*128+c*32;
                #pragma unroll
                for(int j=0;j<32;++j)a=fmaf(key[j],row[j],a);
                acc[r][h]=a;
            }
        }
    }
    for(int r=0;r<live;++r){
        const int row=first+r,blocks=(position+row+1)/4;
        if(blocks<=sparse_pools || b>=blocks)continue;
        float score=0.f;
        for(int h=0;h<4;++h)score+=fmaxf(acc[r][h],0.f);
        scores[size_t(row)*pitch+b]=score;
    }
}
// Decode step: the indexer key of every row goes to the raw slot of its position in its conversation (four
// slots per layer, by position%4), and a row that completes a group of four leaves the pooled key of the
// group. One CTA per request, its rows in order.
struct StepPools {int first[step_cap],rows[step_cap],position[step_cap];float* raw[step_cap];__half* pooled[step_cap];Rope table[step_cap];};
__global__ void pool_step(const float* temp,const float* gamma,StepPools s,size_t stride){
    __shared__ float tmp[4];__shared__ float mean[128];
    const int g=blockIdx.x,i=threadIdx.x;
    float* raw=s.raw[g];
    for(int r=0;r<s.rows[g];++r){
        const int cell=s.position[g]+r;
        raw[(cell&3)*128+i]=next_row(temp,(s.first[g]+r)*stride)[i];
        if((cell&3)!=3)continue;
        float v=0;
        for(int j=0;j<4;++j)v+=raw[j*128+i];
        v*=0.25f;mean[i]=v;
        const float scale=rsqrtf(block_sum(v*v,tmp)/128.f+1e-6f);
        float y=v*scale*gamma[i];
        if(i<64)y=rotate(y,mean[i^32]*scale*gamma[i^32],i,cell-3,s.table[g]);
        s.pooled[g][size_t(cell/4)*128+i]=__float2half_rn(y);
        __syncthreads();
    }
}
// The four raw key slots of a layer are shared by position%4. With three or more rows in a step, a row that
// is written before its verdict can overwrite the slot of an older cell whose group of four is completed by
// another row of the same step: if that row does not stay, the group is pooled again later and needs the
// older slot. Keep the slots before such writes and put back those of the cells that did not stay.
__global__ void keep_raw(const float* raw,float* kept,size_t layer_stride){
    kept[blockIdx.x*512+threadIdx.x]=raw[blockIdx.x*layer_stride+threadIdx.x];
}
__global__ void restore_raw(float* raw,const float* kept,size_t layer_stride,int first_cell,int cells){
    for(int c=0;c<cells;++c){const int at=((first_cell+c)&3)*128+threadIdx.x;
        raw[blockIdx.x*layer_stride+at]=kept[blockIdx.x*512+at];}
}
constexpr int wide_tile=256;
// Attention of one row over a tile of cells, for the eight heads of a KV group at once.
// The eight heads sit side by side in shared memory, so a thread fetches the eight query values of a
// dimension (and the eight masses of a cell) with two vector loads. In the value pass a thread issues the
// loads of eight cells before it uses them; the sums run in cell order.
template<class Where>
__global__ void __launch_bounds__(256) attention_cells(const float* query,KvLayer cache,const int* lists,Where where,
                                                     size_t stride,AttentionPartial* parts,int tile_cap){
    constexpr int group=heads/kv_heads;
    static_assert(group==8,"written for eight heads per KV group");
    const int kv=blockIdx.y,row=blockIdx.z,start=blockIdx.x*wide_tile;
    const int n=where.at(row)+1,nb=n/4,count=attention_count(n);
    const size_t region=size_t(where.region(row));
    if(start>=count)return;
    const bool sparse=nb>sparse_pools;
    const int t=threadIdx.x,warp=t/32,lane=t%32;
    __shared__ alignas(16) float q[group*head_dim];       // [dimension][head]
    __shared__ alignas(16) float mass[group*wide_tile];   // [cell][head]
    __shared__ int cells[wide_tile];
    __shared__ float reduce[group][8];
    const float* source=next_row(query,row*stride)+kv*group*head_dim;
    #pragma unroll
    for(int h=0;h<group;++h)q[t*group+h]=source[h*head_dim+t];
    {
        const int v=start+t;int cell=-1;
        if(v<count)cell=!sparse?v:v<sparse_cells?next_row(lists,row*stride)[v/4]*4+(v&3):nb*4+(v-sparse_cells);
        cells[t]=cell;
    }
    __syncthreads();
    const int cell=cells[t];
    float score[group];
    #pragma unroll
    for(int h=0;h<group;++h)score[h]=-INFINITY;
    if(cell>=0){
        const size_t at=(region+cell)*kv_heads+kv;
        const uint8_t* packed=cache.k+at*kv_code_bytes;
        const uint4* low=reinterpret_cast<const uint4*>(packed);
        const uint2* high=reinterpret_cast<const uint2*>(packed+head_dim/2);
        float total[group]={};
        for(int block=0;block<8;++block){
            float part[group]={};
            const uint4 nibbles=low[block];const uint2 pairs=high[block];
            const unsigned lw[4]={nibbles.x,nibbles.y,nibbles.z,nibbles.w},hw[2]={pairs.x,pairs.y};
            #pragma unroll
            for(int j=0;j<32;++j){
                const float code=float(kv_value(lw[j/8]>>(4*(j%8)),hw[j/16]>>(2*(j%16))));
                const int d=block*32+j;
                const float4 lo=reinterpret_cast<const float4*>(q)[d*2],hi4=reinterpret_cast<const float4*>(q)[d*2+1];
                part[0]=fmaf(lo.x,code,part[0]);part[1]=fmaf(lo.y,code,part[1]);part[2]=fmaf(lo.z,code,part[2]);part[3]=fmaf(lo.w,code,part[3]);
                part[4]=fmaf(hi4.x,code,part[4]);part[5]=fmaf(hi4.y,code,part[5]);part[6]=fmaf(hi4.z,code,part[6]);part[7]=fmaf(hi4.w,code,part[7]);
            }
            const float scale=__half2float(cache.ks[at*8+block]);
            #pragma unroll
            for(int h=0;h<group;++h)total[h]=fmaf(part[h],scale,total[h]);
        }
        #pragma unroll
        for(int h=0;h<group;++h)score[h]=total[h]*(1.f/16.f);
    }
    float hi[group];
    #pragma unroll
    for(int h=0;h<group;++h){
        float m=score[h];
        for(int delta=16;delta;delta/=2)m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,delta));
        if(!lane)reduce[h][warp]=m;
    }
    __syncthreads();
    #pragma unroll
    for(int h=0;h<group;++h){float m=reduce[h][0];for(int j=1;j<8;++j)m=fmaxf(m,reduce[h][j]);hi[h]=m;}
    __syncthreads();
    #pragma unroll
    for(int h=0;h<group;++h){
        const float e=score[h]==-INFINITY?0.f:expf(score[h]-hi[h]);
        mass[t*group+h]=e;
        const float sum=warp_sum(e);
        if(!lane)reduce[h][warp]=sum;
    }
    __syncthreads();
    if(t<group){
        float sum=0.f;for(int j=0;j<8;++j)sum+=reduce[t][j];
        auto& partial=parts[(size_t(row)*heads+kv*group+t)*tile_cap+blockIdx.x];
        partial.maximum=hi[t];partial.denominator=sum;
    }
    float value[group]={};
    for(int c0=0;c0<wide_tile;c0+=8){
        if(cells[c0]<0)break;
        float loaded[8];
        #pragma unroll
        for(int j=0;j<8;++j){
            const int other=cells[c0+j];
            const size_t at=(region+(other<0?0:other))*kv_heads+kv;
            const uint8_t* packed=cache.v+at*kv_code_bytes;
            loaded[j]=float(kv_value(packed[t/2]>>(4*(t&1)),packed[head_dim/2+t/4]>>(2*(t&3))))*__half2float(cache.vs[at*8+warp]);
        }
        #pragma unroll
        for(int j=0;j<8;++j){
            if(cells[c0+j]>=0){
                const float4 lo=reinterpret_cast<const float4*>(mass)[(c0+j)*2],hi4=reinterpret_cast<const float4*>(mass)[(c0+j)*2+1];
                const float v=loaded[j];
                value[0]=fmaf(lo.x,v,value[0]);value[1]=fmaf(lo.y,v,value[1]);value[2]=fmaf(lo.z,v,value[2]);value[3]=fmaf(lo.w,v,value[3]);
                value[4]=fmaf(hi4.x,v,value[4]);value[5]=fmaf(hi4.y,v,value[5]);value[6]=fmaf(hi4.z,v,value[6]);value[7]=fmaf(hi4.w,v,value[7]);
            }
        }
    }
    #pragma unroll
    for(int h=0;h<group;++h)parts[(size_t(row)*heads+kv*group+h)*tile_cap+blockIdx.x].value[t]=value[h];
}

// The 512 best completed pools of a row in ascending pool order; among equal
// scores the lower pool wins. Three histogram passes find the 512th largest
// score on an order-preserving integer key.
template<class Where>
__global__ void __launch_bounds__(1024) select_list(const float* scores,size_t pitch,int* lists,Where where,size_t stride){
    __shared__ int hist[2048],part[256],above[1024],equal[1024];
    __shared__ unsigned chosen;__shared__ int remaining;
    const int row=blockIdx.x,count=(where.at(row)+1)/4,t=threadIdx.x,threads=blockDim.x;
    if(count<=sparse_pools)return;
    const float* s=scores+size_t(row)*pitch;int* out=next_row(lists,row*stride);
    auto key=[&](int i){const float v=s[i];const unsigned bits=v==0.f?0u:__float_as_uint(v);
        return bits&0x80000000u?~bits:bits|0x80000000u;};
    unsigned prefix=0;int need=sparse_pools;
    for(int pass=0;pass<3;++pass){
        const int width=pass==2?10:11,shift=pass==0?21:pass==1?10:0,bins=1<<width,per=bins/256;
        for(int i=t;i<bins;i+=threads)hist[i]=0;
        __syncthreads();
        for(int i=t;i<count;i+=threads){
            const unsigned k=key(i);
            if(!pass || (k>>(shift+width))==prefix)atomicAdd(&hist[(k>>shift)&(bins-1)],1);
        }
        __syncthreads();
        if(t<256){
            int sum=0;
            for(int j=0;j<per;++j)sum+=hist[t*per+j];
            part[t]=sum;
        }
        __syncthreads();
        if(!t){
            int taken=0,g=255;
            for(;g>0;--g){if(taken+part[g]>=need)break;taken+=part[g];}
            int b=g*per+per-1;
            for(;b>g*per;--b){if(taken+hist[b]>=need)break;taken+=hist[b];}
            chosen=(prefix<<width)|unsigned(b);remaining=need-taken;
        }
        __syncthreads();
        prefix=chosen;need=remaining;
        __syncthreads();
    }
    const int length=(count+threads-1)/threads,lo=t*length,hi=min(count,lo+length);
    int more=0,same=0;
    for(int i=lo;i<hi;++i){const unsigned k=key(i);more+=k>prefix;same+=k==prefix;}
    above[t]=more;equal[t]=same;
    __syncthreads();
    // Exclusive prefix sums over the threads in two levels of 32.
    int before=0,ties=0;
    const int base=t&~31;
    for(int j=base;j<t;++j){before+=above[j];ties+=equal[j];}
    __syncthreads();
    if(!(t&31)){
        int a=0,e=0;
        for(int j=0;j<32 && t+j<threads;++j){a+=above[t+j];e+=equal[t+j];}
        hist[t/32]=a;hist[64+t/32]=e;
    }
    __syncthreads();
    for(int g=0;g<t/32;++g){before+=hist[g];ties+=hist[64+g];}
    int at=before+min(ties,need);
    for(int i=lo;i<hi;++i){
        const unsigned k=key(i);
        bool keep=k>prefix;
        if(k==prefix){keep=ties<need;++ties;}
        if(keep)out[at++]=i;
    }
}
template<class Where>
__global__ void merge_attention_rows(const AttentionPartial* partial,int tile_cap,const float* gates,float* output,
                                     Where where,size_t stride,int tile_cells){
    const int head=blockIdx.x,row=blockIdx.y,d=threadIdx.x;
    const int tiles=(attention_count(where.at(row)+1)+tile_cells-1)/tile_cells;
    const auto* part=partial+(size_t(row)*heads+head)*tile_cap;
    gates=next_row(gates,row*stride);output=next_row(output,row*stride);
    __shared__ float factor[128];
    __shared__ float reduce[8];
    float hi=d<tiles?part[d].maximum:-INFINITY;
    for(int delta=16;delta;delta/=2)hi=fmaxf(hi,__shfl_down_sync(0xffffffffu,hi,delta));
    if(d%32==0)reduce[d/32]=hi;
    __syncthreads();
    if(d<32){
        hi=d<8?reduce[d]:-INFINITY;
        for(int delta=16;delta;delta/=2)hi=fmaxf(hi,__shfl_down_sync(0xffffffffu,hi,delta));
        if(d==0)reduce[0]=hi;
    }
    __syncthreads();hi=reduce[0];__syncthreads();
    float local=0.f;
    if(d<tiles){
        const float f=part[d].denominator>0.f?expf(part[d].maximum-hi):0.f;
        factor[d]=f;local=f*part[d].denominator;
    }
    const float denominator=block_sum(local,reduce);
    float result=0.f;
    for(int t=0;t<tiles;++t)result=fmaf(factor[t],part[t].value[d],result);
    output[head*head_dim+d]=(result/denominator)*sigmoid(gates[(2*head+1)*head_dim+d]);
}
}
