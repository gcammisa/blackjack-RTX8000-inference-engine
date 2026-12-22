// Image encoder for the native engine: RGB frames in, projector rows (FP32, 2048 per cell) out.
// Scaffolding: it runs the vision tower through llama.cpp's mtmd in a separate process; the
// language model itself never passes through here (the GGUF is opened for its metadata only).
// Protocol: "ENC name width height\n" + width*height*3 bytes + "\n"  ->  "OK nx ny id..." | "ERR why".
#include "llama.h"
#include "mtmd.h"
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main(int argc,char** argv){
    try {
        require(argc==5,"usage: bjn-vision-encode MODEL.gguf MMPROJ.gguf OUT_DIR gpu|cpu");
        llama_backend_init();
        auto mp=llama_model_default_params();mp.vocab_only=true;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        require(bool(model),"model metadata load failed");
        auto vp=mtmd_context_params_default();vp.use_gpu=std::string(argv[4])=="gpu";vp.warmup=false;vp.n_threads=8;vp.image_max_tokens=2048;
        std::unique_ptr<mtmd_context,decltype(&mtmd_free)> mm(mtmd_init_from_file(argv[2],model.get(),vp),mtmd_free);
        require(mm && mtmd_support_vision(mm.get()) && mtmd_decode_use_mrope(mm.get()),"projector is not compatible with this model");
        std::cout<<"READY bjn-vision"<<std::endl;
        std::string line;
        while(std::getline(std::cin,line)){
            std::istringstream in(line);std::string verb,name;unsigned w=0,h=0;
            require(bool(in>>verb>>name>>w>>h) && verb=="ENC" && w && h && w<=4096 && h<=4096 && size_t(w)*h<=4194304,"invalid frame header");
            require(name.size()<=64 && name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::string::npos,"invalid name");
            std::vector<unsigned char> rgb(size_t(w)*h*3);
            require(bool(std::cin.read(reinterpret_cast<char*>(rgb.data()),rgb.size())) && std::cin.get()=='\n',"truncated frame");
            try {
                std::unique_ptr<mtmd_bitmap,decltype(&mtmd_bitmap_free)> bmp(mtmd_bitmap_init(w,h,rgb.data()),mtmd_bitmap_free);
                std::unique_ptr<mtmd_input_chunks,decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),mtmd_input_chunks_free);
                require(bmp && chunks,"allocation failed");
                mtmd_input_part part{nullptr,bmp.get()};const mtmd_input_part* parts=&part;
                require(mtmd_tokenize_from_parts(mm.get(),chunks.get(),&parts,1,false)==0,"image preprocessing failed");
                std::ostringstream text;size_t nx=0,ny=0;int images=0;
                for(size_t k=0;k<mtmd_input_chunks_size(chunks.get());++k){
                    const auto* c=mtmd_input_chunks_get(chunks.get(),k);
                    if(mtmd_input_chunk_get_type(c)==MTMD_INPUT_CHUNK_TYPE_TEXT){
                        size_t n=0;const llama_token* t=mtmd_input_chunk_get_tokens_text(c,&n);
                        for(size_t j=0;j<n;++j)text<<' '<<t[j];
                        continue;
                    }
                    require(mtmd_input_chunk_get_type(c)==MTMD_INPUT_CHUNK_TYPE_IMAGE && ++images==1,"one image expected");
                    const auto* it=mtmd_input_chunk_get_tokens_image(c);
                    nx=mtmd_image_tokens_get_nx(it);ny=mtmd_image_tokens_get_ny(it);
                    const size_t cells=mtmd_input_chunk_get_n_tokens(c);
                    require(nx && ny && nx*ny==cells && cells<=4096,"unexpected image grid");
                    require(mtmd_encode_chunk(mm.get(),c)==0,"image encoding failed");
                    const float* rows=mtmd_get_output_embd(mm.get());
                    const std::string path=std::string(argv[3])+"/"+name;
                    const int fd=open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);require(fd>=0,"output file");
                    const size_t bytes=cells*2048*sizeof(float);size_t done=0;
                    while(done<bytes){const ssize_t n=write(fd,reinterpret_cast<const char*>(rows)+done,bytes-done);if(n<=0)break;done+=size_t(n);}
                    close(fd);require(done==bytes,"output write");
                }
                require(images==1,"no image rows");
                std::cout<<"OK "<<nx<<' '<<ny<<text.str()<<std::endl;
            } catch(const std::exception& e){std::cout<<"ERR "<<e.what()<<std::endl;}
        }
        return 0;
    } catch(const std::exception& e){std::cerr<<"bjn-vision-encode: "<<e.what()<<'\n';return 1;}
}
