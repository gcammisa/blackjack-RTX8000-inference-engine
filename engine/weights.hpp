#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sm75 {
inline void check(cudaError_t e,const char* what) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
struct Mapping {
    size_t bytes;
    const uint8_t* base;
    explicit Mapping(const std::filesystem::path& path) {
        const int fd=open(path.c_str(),O_RDONLY);
        if(fd<0) throw std::runtime_error("cannot open "+path.string());
        struct stat st{};
        if(fstat(fd,&st) || st.st_size<=0){close(fd);throw std::runtime_error("invalid payload file");}
        bytes=st.st_size;
        void* p=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        if(p==MAP_FAILED)throw std::runtime_error("mmap "+path.string());
        base=static_cast<const uint8_t*>(p);
    }
    ~Mapping(){munmap(const_cast<uint8_t*>(base),bytes);}
    // Materialize the host PLE file pages/PTEs before READY. Do not pin 20 GiB
    // with cudaHostRegister, and do not populate unrelated files or mappings.
    void prefault(const uint8_t* ptr,size_t n) const {
        const size_t offset=ptr-base;
        slice(offset,n);
        const long page=sysconf(_SC_PAGESIZE);
        if(page<=0) throw std::runtime_error("cannot determine host page size");
        const size_t aligned=offset-offset%size_t(page);
#ifdef MADV_POPULATE_READ
        if(madvise(const_cast<uint8_t*>(base+aligned),offset-aligned+n,MADV_POPULATE_READ)==0)return;
        if(errno!=EINVAL && errno!=ENOSYS)throw std::runtime_error("preparing host PLE pages failed");
#endif
        // Compatibility fallback for kernels without MADV_POPULATE_READ.
        const volatile uint8_t* pages=base;
        for(size_t i=aligned;i<offset+n;i+=size_t(page)){(void)pages[i];}
    }
    Mapping(const Mapping&)=delete;
    const uint8_t* slice(size_t off,size_t n)const {
        if(off>bytes || n>bytes-off)throw std::runtime_error("pack extent outside payload");
        return base+off;
    }
};
struct Device {
    uint8_t* p=nullptr;
    void allocate(size_t bytes){check(cudaMalloc(&p,bytes),"allocate native arena");}
    ~Device(){if(p)cudaFree(p);}
    Device()=default; Device(const Device&)=delete;
};
enum Type { F32, F16, BF16, Q8, Q5, Q6 };
inline Type type(const std::string& tag){
    static const std::map<std::string,Type> types{{"F32",F32},{"F16",F16},{"BF16",BF16},{"Q8_0",Q8},{"Q5_K",Q5},{"Q6_K",Q6}};
    return types.at(tag);
}
struct Matrix {
    const uint8_t *codes=nullptr,*meta=nullptr;
    int k=0,n=0,experts=1;
    Type kind=F32;
    // For expert GU each 256-weight code/metadata block alternates gate/up.
    int block_stride=1;
    size_t expert_stride=0;
};
struct Weights {
    Mapping maps, expert_map;
    Device matrix_arena,expert_arena;
    std::map<std::string,Matrix> matrices;
    Matrix routed[40][3]{};
    explicit Weights(const std::filesystem::path& matrix,const std::filesystem::path& experts,const std::filesystem::path& index)
        :maps(matrix),expert_map(experts){
        std::ifstream f(index);std::string magic;size_t mbytes=0,ebytes=0;
        if(!(f>>magic>>mbytes>>ebytes)||magic!="BJN-Q6-1"||mbytes!=maps.bytes||ebytes!=expert_map.bytes)throw std::runtime_error("wrong Q6 pack index or size");
        struct Slice {std::string name;Matrix view;size_t co,cb,mo,mb;bool host;};
        std::vector<Slice> slices;char tag=0;
        size_t bytes=0;
        while(f>>tag && tag=='M'){
            Slice a{};std::string qt;
            if(!(f>>a.name>>qt>>a.view.k>>a.view.n>>a.view.experts>>a.co>>a.cb>>a.mo>>a.mb))throw std::runtime_error("bad matrix index");
            a.view.kind=type(qt);maps.slice(a.co,a.cb);maps.slice(a.mo,a.mb);
            a.host=a.name=="per_layer_token_embd.weight";
            if(!a.host){bytes=(bytes+127)&~size_t(127);bytes+=a.cb;bytes=(bytes+127)&~size_t(127);bytes+=a.mb;}
            slices.push_back(a);
        }
        if(slices.size()!=792 || tag!='E')throw std::runtime_error("incomplete Q6 index");
        matrix_arena.allocate(bytes);expert_arena.allocate(ebytes);
        check(cudaMemcpy(expert_arena.p,expert_map.base,ebytes,cudaMemcpyHostToDevice),"load expert pack");
        size_t at=0;
        for(auto& a:slices){
            auto load=[&](size_t off,size_t n)->const uint8_t*{
                if(!n)return nullptr;
                const auto* src=maps.slice(off,n);if(a.host)return src;
                at=(at+127)&~size_t(127);auto* dst=matrix_arena.p+at;at+=n;
                check(cudaMemcpy(dst,src,n,cudaMemcpyHostToDevice),"load matrix plane");return dst;
            };
            a.view.codes=load(a.co,a.cb);a.view.meta=load(a.mo,a.mb);
            if(!matrices.emplace(a.name,a.view).second)throw std::runtime_error("duplicate matrix");
        }
        for(int l=0;l<40;++l){int ordinal;size_t off,stride,gu,gm,dc,dm;std::string g,u,d;
            if((l && (!(f>>tag)||tag!='E'))||!(f>>ordinal>>off>>stride>>g>>u>>d>>gu>>gm>>dc>>dm)||l!=ordinal)throw std::runtime_error("bad expert index");
            if(g!=u || (g!="Q5_K" && g!="Q6_K") || d!="Q6_K")throw std::runtime_error("unexpected Q6 expert types");
            const int code=g=="Q5_K"?160:192,meta=g=="Q5_K"?16:18;
            if(gu!=0 || gm!=4096ull*2*code || dc!=gm+4096ull*2*meta || dm!=dc+4096ull*192 || stride!=dm+4096ull*18)throw std::runtime_error("expert plane layout mismatch");
            expert_map.slice(off,256*stride);const auto* base=expert_arena.p+off;
            routed[l][0]={base+gu,base+gm,2048,512,256,type(g),2,stride};
            routed[l][1]={base+gu+code,base+gm+meta,2048,512,256,type(u),2,stride};
            routed[l][2]={base+dc,base+dm,512,2048,256,Q6,1,stride};
        }
        std::string extra;if(f>>extra)throw std::runtime_error("trailing pack entries");
    }
    Matrix at(const std::string& name)const{return matrices.at(name);}
};
}
