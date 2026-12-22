// Probe: cost of a phase boundary inside one persistent kernel (global spin
// barrier) against the same phases as separate kernel launches.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

__device__ __forceinline__ void work(float* data,int item,int phase){
    float* p=data+item*256;
    p[threadIdx.x]=p[threadIdx.x]*0.5f+float(phase);
}
__global__ void phase_kernel(float* data,int phase){work(data,blockIdx.x,phase);}
__global__ void persistent(float* data,int phases,int items,volatile int* done){
    const int ctas=gridDim.x;
    for(int phase=0;phase<phases;++phase){
        for(int item=blockIdx.x;item<items;item+=ctas)work(data,item,phase);
        __syncthreads();
        if(!threadIdx.x){
            __threadfence();
            atomicAdd(const_cast<int*>(done),1);
            const int target=(phase+1)*ctas;
            while(*done<target){}
        }
        __syncthreads();
    }
}
int main(int argc,char** argv){
    const int phases=2000;
    float* data;int* done;
    cudaMalloc(&data,4096*256*sizeof(float));cudaMalloc(&done,sizeof(int));
    cudaMemset(data,0,4096*256*sizeof(float));
    for(int items:{8,64,512}){
        for(int rep=0;rep<2;++rep){
            auto a=std::chrono::steady_clock::now();
            for(int p=0;p<phases;++p)phase_kernel<<<items,256>>>(data,p);
            cudaDeviceSynchronize();
            auto b=std::chrono::steady_clock::now();
            if(rep)std::printf("items=%d separate launches: %.2f us/phase\n",items,std::chrono::duration<double,std::micro>(b-a).count()/phases);
        }
        for(int ctas:{72,144,288}){
            for(int rep=0;rep<2;++rep){
                cudaMemset(done,0,sizeof(int));cudaDeviceSynchronize();
                auto a=std::chrono::steady_clock::now();
                persistent<<<ctas,256>>>(data,phases,items,done);
                if(cudaDeviceSynchronize()!=cudaSuccess){std::printf("failed\n");return 1;}
                auto b=std::chrono::steady_clock::now();
                if(rep)std::printf("items=%d persistent ctas=%d: %.2f us/phase\n",items,ctas,std::chrono::duration<double,std::micro>(b-a).count()/phases);
            }
        }
    }
    return 0;
}
