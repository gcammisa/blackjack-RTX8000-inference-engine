#pragma once
#include "q8_dot.cuh"

namespace sm75 {
// Known prefix tokens only. Neither the decode nor the speculative rollback
// paths use these buffers. Work tiles are independent of token order; combine
// still consumes the original top-eight rank order for every token.
constexpr int prompt_width=32, long_prompt_width=128, projection_tile=8, expert_rows=4;
// Each active expert owns one possibly partial tile; all others are full.
// This upper bound avoids launching a CTA for every single route in a long block.
constexpr int max_expert_tiles(int rows){
    const int entries=8*rows;
    const int active_bound=entries<256?entries:256;
    return (entries+(expert_rows-1)*active_bound)/expert_rows;
}
struct PromptExpertTile { int expert, count, token[expert_rows], rank[expert_rows]; };
struct PromptExpertPlan { int count; PromptExpertTile tile[max_expert_tiles(long_prompt_width)]; };

template<int capacity> __global__ void group_prompt_experts(const int* ids,size_t stride,int rows,PromptExpertPlan* out){
    __shared__ signed char ranks[256][capacity+1];
    __shared__ int cursor;
    const int e=threadIdx.x;
    for(int t=0;t<rows;++t)ranks[e][t]=-1;
    if(!e)cursor=0;
    __syncthreads();
    for(int entry=e;entry<rows*8;entry+=blockDim.x){
        const int t=entry/8,r=entry%8;
        ranks[next_row(ids,t*stride)[r]][t]=r;
    }
    __syncthreads();
    int uses=0;
    for(int t=0;t<rows;++t)uses+=ranks[e][t]>=0;
    if(uses){
        const int first=atomicAdd(&cursor,(uses+expert_rows-1)/expert_rows);
        int entry=0;
        for(int t=0;t<rows;++t){
            if(ranks[e][t]<0)continue;
            auto& tile=out->tile[first+entry/expert_rows];
            const int lane=entry%expert_rows;
            if(!lane){tile.expert=e;tile.count=min(expert_rows,uses-entry);}
            tile.token[lane]=t;tile.rank[lane]=ranks[e][t];++entry;
        }
    }
    __syncthreads();if(!e)out->count=cursor;
}

// Dense images already include the same block scales used in fast decode.
// Each warp reads one Q8 row once for eight prompt positions. The loop and
// reduction order for a token are unchanged from project_q8_int.
__global__ void prompt_q8_projection(Matrix m,const Q8Input* image,float* dst,size_t stride){
    const int n=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(n>=m.n)return;
    const auto* input=image+blockIdx.y*projection_tile;
    const int count=m.k/16;
    const auto* weights=reinterpret_cast<const int4*>(m.codes)+size_t(n)*count;
    const auto* scales=reinterpret_cast<const __half*>(m.meta)+size_t(n)*(m.k/32);
    float sums[projection_tile]={};
    for(int i=lane;i<count;i+=32){
        const int4 weight=weights[i];const float ws=__half2float(scales[i/2]);
        #pragma unroll
        for(int t=0;t<projection_tile;++t){
            const int product=dot16(weight,reinterpret_cast<const int4*>(input[t].codes)[i]);
            sums[t]=fmaf(float(product),ws*input[t].scale[i/2],sums[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<projection_tile;++t){const float result=warp_sum(sums[t]);
        if(!lane)next_row(dst,(blockIdx.y*projection_tile+t)*stride)[n]=result;}
}

template<Type qt,int tile=projection_tile> __global__ void prompt_float_projection(Matrix m,const float* x,float* y,size_t stride){
    const int n=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(n>=m.n)return;
    float sums[tile]={};const int first=blockIdx.y*tile;
    for(int i=lane;i<m.k;i+=32){
        float weight=read_element<qt>(m,n,i);
        #pragma unroll
        for(int t=0;t<tile;++t)sums[t]=fmaf(weight,next_row(x,(first+t)*stride)[i],sums[t]);
    }
    #pragma unroll
    for(int t=0;t<tile;++t){float result=warp_sum(sums[t]);if(!lane)next_row(y,(first+t)*stride)[n]=result;}
}

template<Type qt,bool gu,int fixed>
__device__ __forceinline__ void prompt_expert_dot(Matrix a,Matrix b,const PromptExpertTile& tile,
                                                  const Q8Input* inputs,float* output,size_t stride,int n){
    const int lane=threadIdx.x%32;
    const int count=fixed?fixed:tile.count;
    a=expert_slice(a,tile.expert);if constexpr(gu)b=expert_slice(b,tile.expert);
    constexpr int code_bytes=qt==Q6?192:160,meta_bytes=qt==Q6?18:16;
    constexpr int slots=fixed?fixed:expert_rows;
    const Q8Input* input[slots];int base[slots];
    for(int t=0;t<count;++t){input[t]=inputs+tile.token[t];base[t]=gu?0:tile.rank[t]*(a.k/32);}
    float gate[slots]={},up[slots]={};
    for(int k=0;k<a.k/256;++k){
        const int block=(n*(a.k/256)+k)*a.block_stride;
        #pragma unroll
        for(int h=0;h<2;++h){
            const int group=h*4+lane/8,word=lane%8;
            int gw=expert_word<qt>(a.codes+block*code_bytes,group,word),uw=0;
            float gs,gb,us=0,ub=0;expert_factors<qt>(a.meta+block*meta_bytes,group,word,gs,gb);
            if constexpr(gu){uw=expert_word<qt>(b.codes+block*code_bytes,group,word);
                expert_factors<qt>(b.meta+block*meta_bytes,group,word,us,ub);}
            for(int t=0;t<count;++t){
                const int q=base[t]+k*8+group;
                const int x=reinterpret_cast<const int*>(input[t]->codes)[q*8+word];
                const float scale=input[t]->scale[q];const int sum=qt==Q5?__dp4a(x,0x01010101,0):0;
                gate[t]=fmaf(scale,gs*__dp4a(x,gw,0)-gb*sum,gate[t]);
                if constexpr(gu)up[t]=fmaf(scale,us*__dp4a(x,uw,0)-ub*sum,up[t]);
            }
        }
    }
    for(int t=0;t<count;++t){float result=warp_sum(gate[t]);
        if constexpr(gu){float u=warp_sum(up[t]);result*=sigmoid(result)*u;}
        if(!lane)next_row(output,tile.token[t]*stride)[tile.rank[t]*a.n+n]=result;
    }
}

template<Type qt,bool gu,bool specialized>
__global__ void prompt_expert_projection(Matrix a,Matrix b,const PromptExpertPlan* plan,
                                         const Q8Input* images,float* dst,size_t stride){
    const int group=specialized?blockIdx.x:blockIdx.y;
    const int n=(specialized?blockIdx.y:blockIdx.x)*4+threadIdx.x/32;
    if(group>=plan->count || n>=a.n)return;
    const auto& tile=plan->tile[group];
    if constexpr(specialized){
        switch(tile.count){
            case 1:prompt_expert_dot<qt,gu,1>(a,b,tile,images,dst,stride,n);break;
            case 2:prompt_expert_dot<qt,gu,2>(a,b,tile,images,dst,stride,n);break;
            case 3:prompt_expert_dot<qt,gu,3>(a,b,tile,images,dst,stride,n);break;
            case 4:prompt_expert_dot<qt,gu,4>(a,b,tile,images,dst,stride,n);break;
        }
    }else prompt_expert_dot<qt,gu,0>(a,b,tile,images,dst,stride,n);
}
template<bool gu,bool specialized> inline void prompt_expert(Matrix a,Matrix b,const PromptExpertPlan* plan,
                                            const Q8Input* image,float* dst,size_t stride,int rows){
    const dim3 grid=specialized?dim3(max_expert_tiles(rows),(a.n+3)/4):dim3((a.n+3)/4,max_expert_tiles(rows));
    if(a.kind==Q6)prompt_expert_projection<Q6,gu,specialized><<<grid,128>>>(a,b,plan,image,dst,stride);
    else if(a.kind==Q5)prompt_expert_projection<Q5,gu,specialized><<<grid,128>>>(a,b,plan,image,dst,stride);
    else throw std::runtime_error("unsupported prompt expert encoding");
}
}
