#pragma once
#include "pair.cuh"

namespace sm75 {
// A separate 32-weight scale for each activation row. The two rows are
// contiguous here even when the source activations belong to different slots.
struct alignas(16) Q8Input {
    int8_t codes[wide];
    float scale[wide/32];
};

// Called by every lane of a complete 32-value activation block.
__device__ void store_q8(Q8Input* dst,int col,float x){
    float peak=fabsf(x);
    for(int delta=16;delta;delta/=2)peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,delta));
    const float scale=peak/127.f;
    const int code=scale>0?__float2int_rn(x/scale):0;
    dst->codes[col]=static_cast<int8_t>(max(-127,min(127,code)));
    if(!(col&31))dst->scale[col/32]=scale;
}

__global__ void pack_q8_input(const float* input, size_t stride, int k, Q8Input* image) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= k) return; // all supported K are multiples of a warp
    store_q8(image+row,col,next_row(input, row*stride)[col]);
}

// Preserve the residual update, per-stream RMS and Q8 block scaling,
// but materialize normalized FP32 and packed bytes in the same pass.
template<bool inject>
__global__ void hc_input_image(float* residual,const float* gamma,float* norm,
                               const float* previous,const float* inject_coeff,
                               Q8Input* image,size_t stride){
    __shared__ float shared[8];
    const int row=blockIdx.y, stream=blockIdx.x;
    auto* values=next_row(residual,row*stride)+stream*hidden;
    auto* normalized=next_row(norm,row*stride)+stream*hidden;
    float gate=0.f;
    if constexpr(inject) gate=2.f*sigmoid(next_row(inject_coeff,row*stride)[stream]*0.25f);
    constexpr int cols_per_lane=hidden/256;
    float values_local[cols_per_lane],sum=0.f;
    #pragma unroll
    for(int j=0;j<cols_per_lane;++j){
        const int i=j*256+threadIdx.x;
        float v=values[i];
        if constexpr(inject){v=fmaf(next_row(previous,row*stride)[i],gate,v);values[i]=v;}
        values_local[j]=v;sum=fmaf(v,v,sum);
    }
    const float inv=rsqrtf(block_sum(sum,shared)/hidden+1e-6f);
    #pragma unroll
    for(int j=0;j<cols_per_lane;++j){
        const int i=j*256+threadIdx.x, col=stream*hidden+i;
        const float v=values_local[j]*inv*gamma[col];
        normalized[i]=v;store_q8(image+row,col,v);
    }
}
// Same values with 1024 threads: every load happens once per thread; the
// first 256 threads rebuild the original per-thread sums from shared memory.
template<bool inject>
__global__ void __launch_bounds__(1024) hc_input_wide(float* residual,const float* gamma,float* norm,
                               const float* previous,const float* inject_coeff,
                               Q8Input* image,size_t stride){
    __shared__ float shared[32],staged[hidden];
    const int row=blockIdx.y, stream=blockIdx.x,t=threadIdx.x;
    auto* values=next_row(residual,row*stride)+stream*hidden;
    auto* normalized=next_row(norm,row*stride)+stream*hidden;
    float gate=0.f;
    if constexpr(inject) gate=2.f*sigmoid(next_row(inject_coeff,row*stride)[stream]*0.25f);
    float local[2],weight[2];
    #pragma unroll
    for(int j=0;j<2;++j){
        const int i=j*1024+t;
        float v=values[i];
        if constexpr(inject){v=fmaf(next_row(previous,row*stride)[i],gate,v);values[i]=v;}
        local[j]=v;staged[i]=v;weight[j]=gamma[stream*hidden+i];
    }
    __syncthreads();
    float sum=0.f;
    if(t<256){
        #pragma unroll
        for(int j=0;j<hidden/256;++j){const float v=staged[j*256+t];sum=fmaf(v,v,sum);}
    }
    const float inv=rsqrtf(block_sum(sum,shared)/hidden+1e-6f);
    #pragma unroll
    for(int j=0;j<2;++j){
        const int i=j*1024+t, col=stream*hidden+i;
        const float v=local[j]*inv*weight[j];
        normalized[i]=v;store_q8(image+row,col,v);
    }
}
__global__ void hc_low_image(float* low,Q8Input* image,size_t stride){
    const int row=blockIdx.x,col=threadIdx.x;
    float* lane=next_row(low,row*stride)+col;
    const float x=*lane*0.25f,y=x*sigmoid(x);*lane=y;store_q8(image+row,col,y);
}

__device__ int dot16(int4 weight, int4 activation) {
    int sum = __dp4a(weight.x, activation.x, 0);
    sum = __dp4a(weight.y, activation.y, sum);
    sum = __dp4a(weight.z, activation.z, sum);
    return __dp4a(weight.w, activation.w, sum);
}

// R activation rows against the same weight rows: each weight tile is read once.
template<int R>
__global__ void project_q8_int(Matrix matrix, const Q8Input* image, float* out, size_t stride) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= matrix.n) return;
    const int lane = threadIdx.x % 32;
    const int tiles = matrix.k / 16;
    const int4* weights = reinterpret_cast<const int4*>(matrix.codes) + size_t(row) * tiles;
    const __half* scales = reinterpret_cast<const __half*>(matrix.meta) + size_t(row) * (matrix.k / 32);
    float a[R] = {};
    for (int i = lane; i < tiles; i += 32) {
        const int4 weight = weights[i];
        const float ws = __half2float(scales[i / 2]);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int dot = dot16(weight, reinterpret_cast<const int4*>(image[r].codes)[i]);
            a[r] = fmaf(float(dot), ws * image[r].scale[i / 2], a[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float value = warp_sum(a[r]);
        if (!lane) next_row(out, r * stride)[row] = value;
    }
}
// For each superblock a lane handles four contiguous code bytes. Eight lanes
// cover a 32-element activation scale; four groups cover half a superblock.
// The Q5 affine bias is applied to the sum of these same four activations.
template<Type qt> __device__ int expert_word(const uint8_t* codes, int group,
                                             int word) {
    constexpr unsigned nibbles = 0x0f0f0f0f;
    if constexpr(qt == Q6) {
        const uint8_t* low = codes + (group/4)*64 + (group%2)*32;
        unsigned l = reinterpret_cast<const unsigned*>(low)[word];
        unsigned h = reinterpret_cast<const unsigned*>(codes + 128 + (group/4)*32)[word];
        l = (l >> (4*((group%4)/2))) & nibbles;
        h = ((h >> (2*(group%4))) & 0x03030303u) << 4;
        return __vsub4(l | h, 0x20202020u);
    } else {
        unsigned l = reinterpret_cast<const unsigned*>(codes + 32 + (group/2)*32)[word];
        const unsigned h = reinterpret_cast<const unsigned*>(codes)[word];
        return ((l >> (4*(group%2))) & nibbles) | (((h >> group) & 0x01010101u) << 4);
    }
}

template<Type qt> __device__ void expert_factors(const uint8_t* meta, int group,
                                                 int word, float& scale, float& bias) {
    if constexpr(qt == Q6) {
        scale = half_value(meta+16)*int8_t(meta[group*2+word/4]);
        bias = 0;
    } else {
        const auto* s = meta+4;
        const int sc = group<4 ? s[group]&63 : (s[group+4]&15)|((s[group-4]>>6)<<4);
        const int mn = group<4 ? s[group+4]&63 : (s[group+4]>>4)|((s[group]>>6)<<4);
        scale = half_value(meta)*sc;
        bias = half_value(meta+2)*mn;
    }
}

// One CTA row per entry of the plan: the expert's weights are read once for the rows that use it.
// dense (steps of up to expert_uses rows): use t of an entry is row t. Otherwise the entry lists its rows.
template<Type qt, bool gu, int U, bool dense>
__global__ void project_expert_int(Matrix gate, Matrix up, const ExpertPlan* plan,
                                   const Q8Input* input, float* y, size_t stride) {
    const int g=blockIdx.y, row=blockIdx.x*4 + threadIdx.x/32;
    if(g>=plan->count || row>=gate.n) return;
    const int lane=threadIdx.x%32, word=lane%8, expert=plan->ids[g];
    int rows[U],ranks[U];
    #pragma unroll
    for(int t=0;t<U;++t){rows[t]=dense?t:plan->row[g][t];ranks[t]=plan->rank[g][t];}
    gate=expert_slice(gate,expert);
    if constexpr(gu) up=expert_slice(up,expert);
    float v[U]={},u[U]={};
    constexpr int code_bytes=qt==Q6?192:160, meta_bytes=qt==Q6?18:16;
    for(int k=0;k<gate.k/256;++k){
        const int blk=(row*(gate.k/256)+k)*gate.block_stride;
        #pragma unroll
        for(int half=0;half<2;++half){
            const int group=half*4+lane/8;
            const int a=expert_word<qt>(gate.codes+blk*code_bytes,group,word);
            float as,ab,bs=0,bb=0;
            expert_factors<qt>(gate.meta+blk*meta_bytes,group,word,as,ab);
            int b=0;
            if constexpr(gu){
                b=expert_word<qt>(up.codes+blk*code_bytes,group,word);
                expert_factors<qt>(up.meta+blk*meta_bytes,group,word,bs,bb);
            }
            #pragma unroll
            for(int t=0;t<U;++t){
                if(ranks[t]<0) continue;
                const Q8Input& image=input[dense?t:rows[t]];
                const int offset=gu?0:ranks[t]*gate.k;
                const int qblock=offset/32+k*8+group;
                const int x=reinterpret_cast<const int*>(image.codes)[qblock*8+word];
                const float xs=image.scale[qblock];
                const int sum=qt==Q5?__dp4a(x,0x01010101,0):0;
                v[t]=fmaf(xs,as*__dp4a(x,a,0)-ab*sum,v[t]);
                if constexpr(gu)u[t]=fmaf(xs,bs*__dp4a(x,b,0)-bb*sum,u[t]);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<U;++t){
        float a=warp_sum(v[t]);
        if constexpr(gu){const float b=warp_sum(u[t]);a*=sigmoid(a)*b;}
        if(!lane && ranks[t]>=0)next_row(y,(dense?t:rows[t])*stride)[ranks[t]*gate.n+row]=a;
    }
}

// `rows` rows in the step: at most 8*rows entries.
template<bool gu>
inline void expert_int(Matrix a, Matrix b, const ExpertPlan* plan,const Q8Input* image,
                       float* out,size_t stride,int rows){
    const dim3 grid(a.n/4,8*rows);
    if(a.kind!=Q5 && a.kind!=Q6)throw std::runtime_error("unsupported packed expert type");
    #define EXPERT_CASE(U,dense) if(a.kind==Q5)project_expert_int<Q5,gu,U,dense><<<grid,128>>>(a,b,plan,image,out,stride); \
                                 else project_expert_int<Q6,gu,U,dense><<<grid,128>>>(a,b,plan,image,out,stride)
    switch(rows){
        case 1:EXPERT_CASE(1,true);break;
        case 2:EXPERT_CASE(2,true);break;
        case 3:EXPERT_CASE(3,true);break;
        case 4:EXPERT_CASE(4,true);break;
        default:EXPERT_CASE(expert_uses,false);
    }
    #undef EXPERT_CASE
}

}
