#pragma once
#include "weights.hpp"
#include <cuda_fp16.h>
#include <cmath>

namespace sm75 {
constexpr int hidden=2048, wide=8192, heads=16, kv_heads=2, head_dim=256, vocab=248320;
__device__ float half_value(const uint8_t* p){return __half2float(*reinterpret_cast<const __half*>(p));}
__device__ float sigmoid(float x){return 1.f/(1.f+expf(-x));}
__device__ float warp_sum(float x){for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffffu,x,d);return x;}
__device__ float block_sum(float x,float* scratch){
    const int warp=threadIdx.x/32,lane=threadIdx.x%32;
    x=warp_sum(x);if(!lane)scratch[warp]=x;__syncthreads();
    if(!warp){x=lane<int(blockDim.x/32)?scratch[lane]:0.f;x=warp_sum(x);if(!lane)scratch[0]=x;}
    __syncthreads();x=scratch[0];__syncthreads();return x;
}
__device__ float k_weight(Matrix m,int at,int j){
    at*=m.block_stride;
    const int g=j/32,lane=j%32;
    if(m.kind==Q6){
        const auto* codes=m.codes+size_t(at)*192;const auto* meta=m.meta+size_t(at)*18;
        const int lo=(codes[g/4*64+(g%2)*32+lane]>>(4*((g%4)/2)))&15;
        const int hi=(codes[128+g/4*32+lane]>>(2*(g%4)))&3;
        return half_value(meta+16)*int8_t(meta[j/16])*float((lo+16*hi)-32);
    }
    const auto* codes=m.codes+size_t(at)*160;const auto* meta=m.meta+size_t(at)*16;const auto* s=meta+4;
    const int sc=g<4?(s[g]&63):((s[g+4]&15)|((s[g-4]>>6)<<4));
    const int mn=g<4?(s[g+4]&63):((s[g+4]>>4)|((s[g]>>6)<<4));
    const int lo=(codes[32+(g/2)*32+lane]>>(4*(g%2)))&15;
    const int q=lo+16*((codes[lane]>>g)&1);
    return half_value(meta)*sc*q-half_value(meta+2)*mn;
}
template<Type QT> __device__ float read_element(Matrix m,int row,int i){
    const int at=row*m.k+i;
    if constexpr(QT==Q8)return int8_t(m.codes[at])*half_value(m.meta+2*(at/32));
    if constexpr(QT==F32)return reinterpret_cast<const float*>(m.codes)[at];
    if constexpr(QT==BF16)return __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(m.codes)[at])<<16);
    return k_weight(m,at/256,i%256);
}
// The token embedding is Q6_K in UD-Q6_K and Q8_0 in UD-Q6_K_XL.
__global__ void embed(Matrix m,int id,float* res){
    const int i=blockIdx.x*256+threadIdx.x;
    float x;
    if(m.kind==Q8){const size_t at=size_t(id)*hidden+i;x=int8_t(m.codes[at])*half_value(m.meta+2*(at/32));}
    else x=k_weight(m,id*8+i/256,i%256);
    for(int h=0;h<4;++h)res[h*hidden+i]=x;
}
__global__ void normalize(const float* x,const float* gamma,float* out,int n,int stride,bool l2=false){
    __shared__ float tmp[32];const int h=blockIdx.x;float ss=0.f;
    for(int i=threadIdx.x;i<n;i+=blockDim.x){float v=x[h*stride+i];ss=fmaf(v,v,ss);}
    float sum=block_sum(ss,tmp),scale=rsqrtf((l2?sum:sum/n)+1e-6f);
    for(int i=threadIdx.x;i<n;i+=blockDim.x)out[h*n+i]=x[h*stride+i]*scale*(gamma?gamma[i]:1.f);
}
__global__ void group_norm(const float* x,const float* gamma,float* out){
    __shared__ float tmp[8];int offset=blockIdx.x*hidden;float ss=0.f;
    for(int i=threadIdx.x;i<hidden;i+=blockDim.x){float v=x[offset+i];ss=fmaf(v,v,ss);}
    float scale=rsqrtf(block_sum(ss,tmp)/hidden+1e-6f);
    for(int i=threadIdx.x;i<hidden;i+=blockDim.x)out[offset+i]=x[offset+i]*scale*gamma[offset+i];
}
// Rotation position of a context cell. Text: the cell index minus the positions saved by the
// images before it. Image cells (rows 3*cell of `table`): sequence, row, column, used by the
// rotation pairs in turn (interleaved M-RoPE, sections 11/11/10).
struct Rope {const int* table;int cells;int shift;};
__device__ __forceinline__ int rope_at(Rope r,int cell,int pair){return cell<r.cells?r.table[3*cell+pair%3]:cell-r.shift;}
__global__ void embed_image(const float* row,float* res){
    const int i=blockIdx.x*256+threadIdx.x;const float x=row[i];
    for(int h=0;h<4;++h)res[h*hidden+i]=x;
}
__global__ void ple_unpack(const int8_t* codes,const __half* scales,float* out){int i=blockIdx.x*128+threadIdx.x;out[i]=codes[i]*__half2float(scales[i/32]);}
__global__ void ple_gate(const float* q,const float* k,const float* value,float* out){
    __shared__ float tmp[8];int h=blockIdx.x;float v=0;
    for(int i=threadIdx.x;i<hidden;i+=blockDim.x)v=fmaf(q[h*hidden+i],k[h*hidden+i],v);
    v=block_sum(v,tmp)*rsqrtf(float(hidden));float g=sigmoid(v==0?0:copysignf(sqrtf(fmaxf(fabsf(v),1e-6f)),v));
    for(int i=threadIdx.x;i<hidden;i+=blockDim.x)out[h*hidden+i]=value[i]*g;
}
__global__ void ple_finish(float* res,const float* gated,const float* norm,const __half* weights,float* ring,int pos,float* tentative){
    int i=blockIdx.x*256+threadIdx.x;float v=norm[i]*__half2float(weights[4*i+3]);
    for(int k=0;k<3;++k){int past=pos-(3-k)*3;if(past>=0)v=fmaf(ring[(past%9)*wide+i],__half2float(weights[4*i+k]),v);}
    if(tentative)tentative[i]=norm[i];else ring[(pos%9)*wide+i]=norm[i];res[i]+=gated[i]+v*sigmoid(v);
}
// Q6 checkpoint output.weight is Q8_0, stored as separate signed-code
// and FP16 scale planes. A block copies one complete selected row.
__global__ void gather_head_rows(Matrix head,const int* ids,uint8_t* codes,uint16_t* scales){
    const int row=blockIdx.x, src=ids[row];
    const auto* from=reinterpret_cast<const int4*>(head.codes)+size_t(src)*(hidden/16);
    auto* to=reinterpret_cast<int4*>(codes)+size_t(row)*(hidden/16);
    for(int i=threadIdx.x;i<hidden/16;i+=blockDim.x)to[i]=from[i];
    if(threadIdx.x<hidden/32)scales[size_t(row)*(hidden/32)+threadIdx.x]=
        reinterpret_cast<const uint16_t*>(head.meta)[size_t(src)*(hidden/32)+threadIdx.x];
}
struct Pick {float score;int id;};
__device__ Pick best(Pick a,Pick b){return a.score>b.score || (a.score==b.score && a.id<b.id)?a:b;}
template<bool partial> __global__ void pick(const float* logits,const Pick* parts,Pick* dest,int n){
    __shared__ Pick local[256];int t=threadIdx.x;Pick v{-INFINITY,2147483647};
    for(int i=blockIdx.x*256+t;i<n;i+=gridDim.x*256)v=best(v,partial?parts[i]:Pick{logits[i],i});
    local[t]=v;__syncthreads();for(int d=128;d;d/=2){if(t<d)local[t]=best(local[t],local[t+d]);__syncthreads();}
    if(!t)dest[blockIdx.x]=local[0];
}
// ---- Exact top-k of the language head without computing every logit (used when sampling).
// Every token that can be chosen has an exact logit of at least G: the k-th largest of the 256 group maxima
// (k distinct tokens reach it), or, when that is lower, `span` below the best logit (tokens further down are
// too unlikely to change the choice: the host verifies that, Sampler::complete). `minus`: largest penalty.
__global__ void sample_bound(const Pick* groups,const Pick* top,int k,float span,float minus,Pick* out,float* header){
    __shared__ float v[256];const int t=threadIdx.x;v[t]=groups[t].score;__syncthreads();
    int rank=0;for(int i=0;i<256;++i)rank+=v[i]>v[t] || (v[i]==v[t] && i<t);
    if(rank==k-1){const float g=fmaxf(v[t],top->score-span)-minus;*out=Pick{g,0};*header=g;}
}
// Diagnostic: plain streaming read of `regions` byte ranges (one CTA row per range, `chunks` CTAs each),
// as 16-byte words, with nothing else to do: the read rate this card gives a kernel shaped like ours.
__global__ void stream_read(const uint4* base,size_t region_words,size_t stride_words,int chunks,unsigned* sink){
    const size_t per=region_words/chunks;
    const uint4* p=base+size_t(blockIdx.y)*stride_words+size_t(blockIdx.x)*per;
    unsigned acc=0;
    for(size_t i=threadIdx.x;i<per;i+=blockDim.x){const uint4 v=p[i];acc^=v.x^v.y^v.z^v.w;}
    if(acc==0x9e3779b9u)sink[0]=acc;   // keeps the loads alive without a write per thread
}
// Probability of the best token of a row of logits (softmax), written next to its Pick. One CTA.
__global__ void __launch_bounds__(1024) confidence(const float* logits,const Pick* top,Pick* out,int n){
    __shared__ float tmp[32];
    const float hi=top->score;float sum=0.f;
    for(int i=threadIdx.x;i<n;i+=blockDim.x)sum+=expf(logits[i]-hi);
    sum=block_sum(sum,tmp);
    if(!threadIdx.x)*out=Pick{1.f/sum,top->id};
}
__global__ void set_value(float* at,float value){*at=value;}
// Sampling candidates: every logit within `span` of the best one, in no particular order.
// list = {int count, int unused, Pick[cap]}; the count may exceed cap (the caller then reads all logits).
__global__ void near_best(const float* logits,const Pick* top,float span,int* list,int cap,int n){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const float v=logits[i];
    if(v>=top->score-span){const int at=atomicAdd(list,1);if(at<cap)reinterpret_cast<Pick*>(list+2)[at]=Pick{v,i};}
}
}
