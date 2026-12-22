#pragma once
#include "ops.cuh"

namespace sm75 {
// Both selectors share the immutable weight tile; the request owns two separate
// activation rows. Byte stride avoids assuming a contiguous scratch layout.
template<class T> __device__ T* next_row(T* ptr,size_t stride){
    using Byte=typename std::conditional<std::is_const<T>::value,const char,char>::type;
    return reinterpret_cast<T*>(reinterpret_cast<Byte*>(ptr)+stride);
}
// A decode step holds the rows of every request that is generating: at most step_rows per request (its last
// token and the drafts that follow it) and step_cap in all.
constexpr int step_rows=4,step_cap=12,expert_uses=4;
// R activation rows against the same rows of a small float matrix: each weight is read once.
template<Type kind,int R> __global__ void project_rows(Matrix m,const float* x,float* y,size_t stride){
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=m.n)return;
    float a[R]={};
    for(int k=lane;k<m.k;k+=32){
        const float v=read_element<kind>(m,row,k);
        #pragma unroll
        for(int r=0;r<R;++r)a[r]=fmaf(v,next_row(x,r*stride)[k],a[r]);
    }
    #pragma unroll
    for(int r=0;r<R;++r){const float sum=warp_sum(a[r]);if(!lane)next_row(y,r*stride)[row]=sum;}
}
// Where the rows of a launch are in their conversations. Consecutive: one conversation, whose region of the
// context pool the cache pointers already address. Scattered: the rows of a decode step, each with its
// position, the offset of its conversation's region and the rotation table of its request.
struct Consecutive {
    int position;Rope table;
    __device__ __forceinline__ int at(int row)const{return position+row;}
    __device__ __forceinline__ int region(int)const{return 0;}
    __device__ __forceinline__ Rope rope(int)const{return table;}
};
struct Scattered {
    int position[step_cap],offset[step_cap];Rope table[step_cap];
    __device__ __forceinline__ int at(int row)const{return position[row];}
    __device__ __forceinline__ int region(int row)const{return offset[row];}
    __device__ __forceinline__ Rope rope(int row)const{return table[row];}
};
// The experts of a step, each read once: for every entry the rows that use it and the rank it has in each
// (rank < 0: unused). In a step of up to expert_uses rows, use t of an entry is row t. In a larger one the
// uses are listed in row order, and an expert wanted by more than expert_uses rows takes another entry.
struct ExpertPlan {int count,ids[8*step_cap],row[8*step_cap][expert_uses],rank[8*step_cap][expert_uses];};
// One warp selects the eight best experts for one token. Every lane owns
// eight scores; ties choose the lowest expert ID, as in the scalar scan.
__device__ __forceinline__ void select_eight(const float* input,int* output,float* weights,int lane){
    float scores[8];
    #pragma unroll
    for (int i=0;i<8;++i) scores[i] = input[i*32+lane];
    float highest = 0.f, normalizer = 0.f;
    for (int k=0;k<8;++k) {
        int id = lane;
        float value = scores[0];
        #pragma unroll
        for (int i=1;i<8;++i) {
            if (scores[i] > value) { value=scores[i]; id=i*32+lane; }
        }
        for (int delta=16;delta;delta/=2) {
            const float other=__shfl_xor_sync(0xffffffffu,value,delta);
            const int oid=__shfl_xor_sync(0xffffffffu,id,delta);
            if (other>value || (other==value && oid<id)) { value=other; id=oid; }
        }
        if ((id&31)==lane) scores[id/32]=-INFINITY;
        if (!lane) {
            if (!k) highest=value;
            output[k]=id;
            const float weight=expf(value-highest);
            weights[k]=weight; normalizer+=weight;
        }
    }
    if (!lane) for(int k=0;k<8;++k) weights[k]/=normalizer;
 }

// One warp per row selects its experts; then thread e stands for rank e%8 of row e/8 and the plan is built.
// An expert enters the plan where it first occurs in row and rank order.
template<int R>
__global__ void __launch_bounds__(32*R) select_and_merge(const float* logits,int* ids,float* probabilities,size_t stride,ExpertPlan* plan){
    __shared__ int chosen[8*R],leads[8*R];
    const int t=threadIdx.x,row=t/32,lane=t%32;
    select_eight(next_row(logits,row*stride),next_row(ids,row*stride),next_row(probabilities,row*stride),lane);
    __syncthreads();
    const bool live=t<8*R;
    if(live)chosen[t]=next_row(ids,(t/8)*stride)[t%8];
    __syncthreads();
    // order: how many earlier choices name the same expert; leader: the choice that opens this one's entry.
    int order=0,leader=t;
    if(live){
        for(int other=0;other<t;++other)if(chosen[other]==chosen[t]){if(order%expert_uses==0)leader=other;++order;}
        if(order%expert_uses==0)leader=t;
        leads[t]=leader==t;
        #pragma unroll
        for(int u=0;u<expert_uses;++u){plan->row[t][u]=0;plan->rank[t][u]=-1;}
    }
    __syncthreads();
    if(!live)return;
    int index=0;
    for(int other=0;other<leader;++other)index+=leads[other];
    if(leader==t)plan->ids[index]=chosen[t];
    const int use=R<=expert_uses?t/8:order%expert_uses;
    plan->row[index][use]=t/8;plan->rank[index][use]=t%8;
    if(!t){int count=0;for(int e=0;e<8*R;++e)count+=leads[e];plan->count=count;}
}
// For the packed routed trunk each expert starts at a byte stride. The Q8
// NextN tensors have separate code and scale planes across the expert axis.
__device__ Matrix expert_slice(Matrix m,int id){
    if(m.expert_stride){m.codes+=size_t(id)*m.expert_stride;m.meta+=size_t(id)*m.expert_stride;}
    else{size_t n=size_t(id)*m.k*m.n;m.codes+=n;m.meta+=n/16;}
    return m;
}
// The drafter's experts (Q8), one row: a warp per weight row, gate and up together.
template<bool gu> __global__ void expert_tile(Matrix a,Matrix b,const ExpertPlan* p,const float* x,float* y){
    const int g=blockIdx.y,row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(g>=p->count || row>=a.n)return;
    const int rank=p->rank[g][0];
    a=expert_slice(a,p->ids[g]);if constexpr(gu)b=expert_slice(b,p->ids[g]);
    if constexpr(!gu)x+=rank*a.k;
    float a0=0,b0=0;
    for(int k=lane;k<a.k;k+=32){
        a0=fmaf(read_element<Q8>(a,row,k),x[k],a0);
        if constexpr(gu)b0=fmaf(read_element<Q8>(b,row,k),x[k],b0);
    }
    a0=warp_sum(a0);
    if constexpr(gu){b0=warp_sum(b0);a0*=sigmoid(a0)*b0;}
    if(!lane)y[rank*a.n+row]=a0;
}

template<bool gu>
inline void launch_expert_tile(Matrix a,Matrix b,const ExpertPlan* plan,const float* x,float* y){
    if(a.kind!=Q8)throw std::runtime_error("unsupported drafter expert format");
    expert_tile<gu><<<dim3(a.n/4,8),128>>>(a,b,plan,x,y);
}
__global__ void concatenate_eh(const float* e,const float* h,float* x){int i=blockIdx.x*256+threadIdx.x;int stream=i/4096,col=i%4096;x[i]=col<hidden?e[col]:h[stream*hidden+col-hidden];}
}
