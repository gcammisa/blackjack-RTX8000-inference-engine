#pragma once
#include "q8_dot.cuh"

namespace sm75 {
// The recurrent state of the rows of a decode step, for one layer. The rows of a request follow one another
// from `first`. after[g][0] is its committed state: the step reads it and leaves there the state after the
// request's first row, which always stays. The state after each later row goes to a bank of its own until the
// verdict on that row.
struct StepStates {int first[step_cap],rows[step_cap];float* after[step_cap][step_rows];};
// Causal convolution of a prompt block: every column advances through the rows and leaves its history in `base`.
__global__ void conv_window(const float* x,const float* coeff,float* base,float* out,int rows,size_t stride){
    const int c=blockIdx.x*256+threadIdx.x;
    float h0=base[c],h1=base[8192+c],h2=base[16384+c];
    for(int r=0;r<rows;++r){
        const float input=next_row(x,stride*r)[c];float v=coeff[c*4+3]*input;
        v=fmaf(coeff[c*4],h0,v);v=fmaf(coeff[c*4+1],h1,v);v=fmaf(coeff[c*4+2],h2,v);
        next_row(out,stride*r)[c]=v*sigmoid(v);h0=h1;h1=h2;h2=input;
    }
    base[c]=h0;base[8192+c]=h1;base[16384+c]=h2;
}
// Decode step, one request per CTA plane. One warp owns one column over the time axis.
__global__ void delta_window(const float* qk,const float* values,const float* ba,
                            const float* dt,const float* a,StepStates s,float* out,size_t stride){
    const int col=blockIdx.x*4+threadIdx.x/32,h=blockIdx.y,g=blockIdx.z,lane=threadIdx.x%32;
    const int offset=(h*128+col)*128+lane;
    float reg[4];
    #pragma unroll
    for(int j=0;j<4;++j)reg[j]=s.after[g][0][offset+j*32];
    for(int r=0;r<s.rows[g];++r){
        const size_t at=stride*(s.first[g]+r);
        const float* q=next_row(qk,at)+(h%16)*128;
        const float* k=q+2048;const float* ab=next_row(ba,at);
        const float alpha=ab[32+h]+dt[h];
        const float decay=expf(a[h]*(fmaxf(alpha,0.f)+log1pf(expf(-fabsf(alpha)))));
        float dot=0;
        #pragma unroll
        for(int j=0;j<4;++j)dot=fmaf(k[lane+j*32],reg[j],dot);
        dot=warp_sum(dot);dot=__shfl_sync(0xffffffffu,dot,0);
        const float adjust=(next_row(values,at)[h*128+col]-decay*dot)*sigmoid(ab[h]);
        float result=0;
        #pragma unroll
        for(int j=0;j<4;++j){reg[j]=fmaf(k[lane+32*j],adjust,decay*reg[j]);
            result=fmaf(q[lane+32*j],reg[j],result);}
        result=warp_sum(result);if(!lane)next_row(out,at)[h*128+col]=result*rsqrtf(128.f);
        float* dst=s.after[g][r];
        #pragma unroll
        for(int j=0;j<4;++j)dst[offset+j*32]=reg[j];
    }
}
// Convolution and q/k L2 norm of a decode step: one CTA per 128 channels and request.
__global__ void conv_norm_window(const float* x,const float* coeff,StepStates s,float* out,float* normed,size_t stride){
    __shared__ float scratch[4];
    const int group=blockIdx.x,g=blockIdx.y,c=group*128+threadIdx.x;
    const float* base=s.after[g][0];
    float h0=base[c],h1=base[8192+c],h2=base[16384+c];
    for(int r=0;r<s.rows[g];++r){
        const size_t at=stride*(s.first[g]+r);
        const float input=next_row(x,at)[c];float v=coeff[c*4+3]*input;
        v=fmaf(coeff[c*4],h0,v);v=fmaf(coeff[c*4+1],h1,v);v=fmaf(coeff[c*4+2],h2,v);
        const float y=v*sigmoid(v);
        next_row(out,at)[c]=y;h0=h1;h1=h2;h2=input;
        float* dst=s.after[g][r];
        dst[c]=h0;dst[8192+c]=h1;dst[16384+c]=h2;
        if(group<32){const float power=block_sum(y*y,scratch);
            next_row(normed,at)[c]=y*rsqrtf(power+1e-6f);}
    }
}
template<bool output>
__global__ void gdn_norm_window(const float* input,const float* gamma,const float* z,
                                float* dst,size_t stride,Q8Input* image=nullptr){
    const int r=blockIdx.y,h=blockIdx.x,i=threadIdx.x;
    __shared__ float scratch[4];
    const float v=next_row(input,stride*r)[h*128+i];
    const float power=block_sum(v*v,scratch);
    float result=v*rsqrtf((output?power/128.f:power)+1e-6f);
    if constexpr(output){result*=gamma[i];result*=sigmoid(next_row(z,stride*r)[h*128+i]);
        if(image)store_q8(image+r,h*128+i,result);}
    next_row(dst,stride*r)[h*128+i]=result;
}
// The same recurrence with eight threads per column instead of a warp: a thread holds the sixteen state values
// of four lanes of the warp layout (lanes t, t+8, t+16, t+24), so the first two levels of the warp reduction
// are local additions and only three shuffles remain, and a warp advances four columns per step.
// Every product, fmaf chain and addition is the one of delta_window_staged, in the same order.
template<int W>
__global__ void __launch_bounds__(8*W) delta_window_oct(const float* qk,const float* values,const float* ba,
                                                        const float* dt,const float* a,float* base,
                                                        float* out,int rows,size_t stride){
    constexpr int chunk=16,threads=8*W;
    __shared__ float qs[chunk][128],ks[chunk][128],decays[chunk],gates[chunk],targets[chunk][W];
    const int thread=threadIdx.x,local=thread/8,t=thread%8,lane=thread%32;
    const int col=blockIdx.x*W+local,h=blockIdx.y;
    const int offset=(h*128+col)*128+t;
    float reg[4][4];   // [m][j] = element t+8m+32j of the column's state row
    #pragma unroll
    for(int m=0;m<4;++m){
        #pragma unroll
        for(int j=0;j<4;++j)reg[m][j]=base[offset+8*m+32*j];
    }
    for(int first=0;first<rows;first+=chunk){
        const int count=min(chunk,rows-first);
        for(int i=thread;i<count*128;i+=threads){
            const float* q=next_row(qk,stride*(first+i/128))+(h%16)*128;
            qs[i/128][i%128]=q[i%128];ks[i/128][i%128]=q[2048+i%128];
        }
        if(thread<count){
            const float* ab=next_row(ba,stride*(first+thread));
            const float alpha=ab[32+h]+dt[h];
            decays[thread]=expf(a[h]*(fmaxf(alpha,0.f)+log1pf(expf(-fabsf(alpha)))));
            gates[thread]=sigmoid(ab[h]);
        }
        for(int i=thread;i<count*W;i+=threads)targets[i/W][i%W]=next_row(values,stride*(first+i/W))[h*128+blockIdx.x*W+i%W];
        __syncthreads();
        for(int r=0;r<count;++r){
            const float decay=decays[r];
            float key[4][4],part[4];
            #pragma unroll
            for(int m=0;m<4;++m){
                float x=0;
                #pragma unroll
                for(int j=0;j<4;++j){key[m][j]=ks[r][t+8*m+32*j];x=fmaf(key[m][j],reg[m][j],x);}
                part[m]=x;
            }
            float dot=(part[0]+part[2])+(part[1]+part[3]);
            for(int delta=4;delta;delta>>=1)dot+=__shfl_down_sync(0xffffffffu,dot,delta);
            dot=__shfl_sync(0xffffffffu,dot,lane&~7);
            const float adjust=(targets[r][local]-decay*dot)*gates[r];
            #pragma unroll
            for(int m=0;m<4;++m){
                float x=0;
                #pragma unroll
                for(int j=0;j<4;++j){reg[m][j]=fmaf(key[m][j],adjust,decay*reg[m][j]);
                    x=fmaf(qs[r][t+8*m+32*j],reg[m][j],x);}
                part[m]=x;
            }
            float result=(part[0]+part[2])+(part[1]+part[3]);
            for(int delta=4;delta;delta>>=1)result+=__shfl_down_sync(0xffffffffu,result,delta);
            if(!t)next_row(out,stride*(first+r))[h*128+col]=result*rsqrtf(128.f);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int m=0;m<4;++m){
        #pragma unroll
        for(int j=0;j<4;++j)base[offset+8*m+32*j]=reg[m][j];
    }
}
}
