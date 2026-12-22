#pragma once
#include "tensor_core.cuh"
#include <cublas_v2.h>

namespace sm75 {
// Whole-block versions of the per-token prefix operators. Rows are known
// tokens at consecutive positions; causality is a mask, not a launch order.
inline void blas_check(cublasStatus_t rc,const char* op){
    if(rc!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(op)+": cuBLAS status "+std::to_string(rc));
}
__device__ __forceinline__ float rotate(float self,float other,int i,int cell,Rope r){
    float s,c;sincosf(rope_at(r,cell,i&31)*powf(1e7f,-float(2*(i&31))/64.f),&s,&c);
    return i<32?self*c-other*s:other*s+self*c;
}
// Rows of the trailing incomplete group wait in the raw slots.
__global__ void pool_tail_rows(const float* temp,float* raw,int position,int rows,size_t stride){
    const int first=(position+rows)/4*4,i=threadIdx.x;
    for(int q=max(first,position);q<position+rows;++q)raw[(q%4)*128+i]=next_row(temp,(q-position)*stride)[i];
}

// Sparse-attention index for a whole block. Rows whose context has at most
// 512 completed pools attend densely and are skipped.
template<class Where>
__global__ void index_query_rows(float* query,const float* gamma,Where where,size_t stride){
    __shared__ float tmp[4];__shared__ float staged[128];
    const int h=blockIdx.x,row=blockIdx.y,i=threadIdx.x,at=where.at(row);const Rope r=where.rope(row);
    if((at+1)/4<=512)return;
    float* x=next_row(query,row*stride)+h*128;
    const float v=x[i];
    const float scale=rsqrtf(block_sum(fmaf(v,v,0.f),tmp)/128.f+1e-6f);
    staged[i]=v*scale*gamma[i];
    __syncthreads();
    float y=staged[i];
    if(i<64){
        float s,c;sincosf(rope_at(r,at,i&31)*powf(1e7f,-float(2*(i&31))/64.f),&s,&c);
        const float a=staged[i&31],b=staged[(i&31)+32];
        y=i<32?a*c-b*s:a*s+b*c;
    }
    x[i]=y;
}

struct PleRow {int8_t codes[2048];__half scales[64];};
// pitch: bytes from one staged row to the next.
__global__ void ple_unpack_rows(const PleRow* staged,size_t pitch,float* out,size_t stride){
    const int i=blockIdx.x*128+threadIdx.x;const auto& r=*next_row(staged,blockIdx.y*pitch);
    next_row(out,blockIdx.y*stride)[i]=r.codes[i]*__half2float(r.scales[i/32]);
}
__global__ void group_norm_rows(const float* x,const float* gamma,float* out,size_t stride){
    __shared__ float tmp[8];
    const int offset=blockIdx.x*hidden;
    x=next_row(x,blockIdx.y*stride)+offset;out=next_row(out,blockIdx.y*stride)+offset;
    float values[hidden/256],ss=0.f;
    #pragma unroll
    for(int j=0;j<hidden/256;++j){values[j]=x[j*256+threadIdx.x];ss=fmaf(values[j],values[j],ss);}
    const float scale=rsqrtf(block_sum(ss,tmp)/hidden+1e-6f);
    #pragma unroll
    for(int j=0;j<hidden/256;++j){const int i=j*256+threadIdx.x;out[i]=values[j]*scale*gamma[offset+i];}
}
__global__ void ple_gate_rows(const float* q,const float* k,const float* value,float* out,size_t stride){
    __shared__ float tmp[8];
    const int h=blockIdx.x;const size_t off=blockIdx.y*stride;
    q=next_row(q,off)+h*hidden;k=next_row(k,off)+h*hidden;value=next_row(value,off);out=next_row(out,off)+h*hidden;
    float v=0;
    for(int i=threadIdx.x;i<hidden;i+=256)v=fmaf(q[i],k[i],v);
    v=block_sum(v,tmp)*rsqrtf(float(hidden));
    const float g=sigmoid(v==0?0:copysignf(sqrtf(fmaxf(fabsf(v),1e-6f)),v));
    for(int i=threadIdx.x;i<hidden;i+=256)out[i]=value[i]*g;
}
__global__ void ple_finish_rows(float* res,const float* gated,const float* norm,const __half* weights,
                                const float* ring,int position,size_t stride){
    const int i=blockIdx.x*256+threadIdx.x,row=blockIdx.y,at=position+row;
    float v=next_row(norm,row*stride)[i]*__half2float(weights[4*i+3]);
    for(int k=0;k<3;++k){
        const int past=at-(3-k)*3;
        if(past<0)continue;
        const float old=past>=position?next_row(norm,(past-position)*stride)[i]:ring[(past%9)*wide+i];
        v=fmaf(old,__half2float(weights[4*i+k]),v);
    }
    next_row(res,row*stride)[i]+=next_row(gated,row*stride)[i]+v*sigmoid(v);
}
__global__ void ple_ring_rows(const float* norm,float* ring,int position,int rows,size_t stride){
    const int i=blockIdx.x*256+threadIdx.x,row=rows-1-blockIdx.y;
    ring[((position+row)%9)*wide+i]=next_row(norm,row*stride)[i];
}
}
