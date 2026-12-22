#include "prefix_rows.cuh"
#include "attention_tile.cuh"
#include "recurrent_block.cuh"
#include "row_ops.cuh"
#include "kv_cache.cuh"
#include "conversation.hpp"
#include <map>
#include <tuple>
#include <sys/stat.h>
#include <csignal>
#include <cstdlib>
#include <chrono>
#include <sys/resource.h>
#include <array>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <sstream>

namespace sm75 {
struct Scratch {
    float residual[wide], norm[wide], low[260], gates[wide], mixed[hidden], projection[hidden];
    float qkvz[12288], convolved[8192], normqk[4096], ba[64], recurrent[4096];
    float q[4096], qsa_value[512], idx_query[512], pool_temp[128], pool_scores[2048];uint8_t keep[2048];
    float router[256], probability[8], control, eg[8*512], parts[8*hidden], sg[512], su[512], shared[hidden];
    int ids[8];Pick picks[258]; ExpertPlan plan;float eh[4*4096];int list[sparse_pools];
    int8_t ple_codes[2048];__half ple_scales[64];float embedding[hidden],ple_key[wide],ple_value[hidden],ple_query[wide],ple_gated[wide];
};
struct GdnState {float history[3*8192], carry[32*128*128];};
struct HcWeights {Matrix norm,down,up;};
struct Layer {
    HcWeights attn,ffn;
    Matrix qkvz,ab,dt,a,conv,norm,out;
    Matrix q,k,v,qn,kn,ik,iq,ikn,iqn;
    Matrix router,control,gate,up,down,sg,su,sd;
};
struct PleWeights {Matrix key,value,kn,qn,cn,conv,table;};
const float* fp32(Matrix m){if(m.kind!=F32)throw std::runtime_error("expected FP32");return reinterpret_cast<const float*>(m.codes);}
// These hashes and partition sizes are checkpoint metadata (revision 85a51187), not a tokenizer heuristic.
constexpr uint64_t multipliers[]={23703573157769ull,20109073645365ull,8052911324071ull};
constexpr int buckets[]={10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
struct PleUpload {int8_t codes[2048];uint16_t scales[64];};
static_assert(offsetof(Scratch,ple_scales)-offsetof(Scratch,ple_codes)==2048);
static_assert(sizeof(PleUpload)==2176);
// A switch of the engine: 0 or 1 in the environment, else the default.
static bool enabled(const char* name,bool fallback=false){
    const char* value=std::getenv(name);
    if(!value)return fallback;
    if(value[0]=='1' && value[1]=='\0')return true;
    if(value[0]=='0' && value[1]=='\0')return false;
    throw std::invalid_argument(std::string(name)+" must be 0 or 1");
}
static int prefix_rows(){
    const char* value=std::getenv("BJN_SM75_PREFIX_ROWS");
    const int rows=value?std::atoi(value):2048;
    if(rows<prompt_width || rows>max_prefix_rows || rows%prompt_width)throw std::invalid_argument("BJN_SM75_PREFIX_ROWS must be a multiple of 32 up to 2048");
    return rows;
}
// Kernels of a decode step are compiled for every row count: `call` is written with R as the row count.
#define STEP_CASE(n,...) case n:{constexpr int R=n;__VA_ARGS__;}break;
#define STEP_ROWS(rows,...) do{switch(rows){ \
    STEP_CASE(1,__VA_ARGS__) STEP_CASE(2,__VA_ARGS__) STEP_CASE(3,__VA_ARGS__) STEP_CASE(4,__VA_ARGS__) \
    STEP_CASE(5,__VA_ARGS__) STEP_CASE(6,__VA_ARGS__) STEP_CASE(7,__VA_ARGS__) STEP_CASE(8,__VA_ARGS__) \
    STEP_CASE(9,__VA_ARGS__) STEP_CASE(10,__VA_ARGS__) STEP_CASE(11,__VA_ARGS__) STEP_CASE(12,__VA_ARGS__) \
    default:throw std::logic_error("decode step of "+std::to_string(rows)+" rows at line "+std::to_string(__LINE__));}}while(0)
static_assert(step_cap==12,"STEP_ROWS lists the row counts");
class Session {
    using HostClock=std::chrono::steady_clock;
    const bool ple_ledger=std::getenv("BJN_SM75_LEDGER")!=nullptr;
    HostClock::duration ple_gather_time{},ple_wait_time{};
    Weights weights;
    int capacity,pos=0,prev=248044,prev2=248044;
    Rope rope_map{nullptr,0,0};Images* job_images=nullptr;   // set from the request being run
    std::vector<float> image_host;
    // Drafts per verify cycle (BJN_SM75_DRAFTS, 1..3): the drafter chains them from its own output and the
    // verifier takes the anchor and every draft as rows of one step. Emitted tokens do not depend on it.
    // Default: two, the second only when the drafter is confident (see BJN_SM75_DRAFT_MIN): that is faster
    // than one draft; three or ungated drafts are slower on this card.
    const int drafts=std::getenv("BJN_SM75_DRAFTS")?std::atoi(std::getenv("BJN_SM75_DRAFTS")):2;
    // A further draft is chained only while the drafter gives its own proposals at least this probability
    // (BJN_SM75_DRAFT_MIN, 0 = always): a verify row is worth its time only when it is likely to stay.
    const float draft_min=std::getenv("BJN_SM75_DRAFT_MIN")?std::atof(std::getenv("BJN_SM75_DRAFT_MIN")):0.7f;
    // Inside a decode step the per-row kernels serve its rows, of one request or of several; prompt blocks
    // keep their own kernels.
    bool stepping=false;
    // Diagnostic (BJN_SM75_STEP_PARTS): device time of each part of a decode step, by row count.
    const bool step_parts=std::getenv("BJN_SM75_STEP_PARTS")!=nullptr;
    std::string skip_part;   // diagnostic (ROWCOST): this part of a step is not executed
    std::map<std::string,std::array<double,step_cap+1>> part_ms;std::array<int,step_cap+1> part_steps{};
    // Diagnostic (BJN_SM75_PREFIX_PARTS): device time of each part of the prompt reading, nested by name, per
    // class of unit: context already read (c0 <2048, c1 <16384, c2 <65536, c3 beyond) and rows of the unit
    // (s <256, m <2048, L 2048; p = pairs and single steps). Timed with stream events and no synchronization
    // inside a unit, so the launches queue as usual and a shared card stretches every part alike.
    const bool prefix_parts=std::getenv("BJN_SM75_PREFIX_PARTS")!=nullptr;
    struct PartMark {std::string key;cudaEvent_t begin,end;int rows;};
    std::map<std::string,std::pair<double,long>> prefix_ms;std::string prefix_path,prefix_class="-";
    std::vector<cudaEvent_t> part_events;std::vector<PartMark> part_marks;size_t part_events_used=0;
    cudaEvent_t part_event(){
        if(part_events_used==part_events.size()){cudaEvent_t e;check(cudaEventCreate(&e),"part event");part_events.push_back(e);}
        return part_events[part_events_used++];
    }
    template<class F> void pre(const char* name,int rows,F&& body){
        if(!prefix_parts || stepping){body();return;}
        const size_t keep=prefix_path.size();prefix_path+='/';prefix_path+=name;
        const size_t mark=part_marks.size();
        part_marks.push_back({prefix_class+prefix_path,part_event(),part_event(),rows});
        check(cudaEventRecord(part_marks[mark].begin,cudaStreamPerThread),"part begin");
        body();
        check(cudaEventRecord(part_marks[mark].end,cudaStreamPerThread),"part end");
        prefix_path.resize(keep);
        if(keep)return;
        check(cudaStreamSynchronize(cudaStreamPerThread),"finish prefix unit");
        for(const auto& m:part_marks){float ms=0;check(cudaEventElapsedTime(&ms,m.begin,m.end),"part time");
            auto& slot=prefix_ms[m.key];slot.first+=ms;slot.second+=m.rows;}
        part_marks.clear();part_events_used=0;
    }
    void classify(int rows,bool block){
        if(!prefix_parts)return;
        prefix_class=pos<2048?"c0":pos<16384?"c1":pos<65536?"c2":"c3";prefix_class+=!block?"p":rows<256?"s":rows<2048?"m":"L";
    }
    template<class F> void part(const char* name,int rows,F&& body){
        if(!stepping){pre(name,rows,body);return;}
        if(skip_part.empty()==false && skip_part==name)return;
        if(!step_parts){body();return;}
        check(cudaStreamSynchronize(cudaStreamPerThread),"drain before part");if(side)check(cudaStreamSynchronize(side),"drain side");
        const auto t0=HostClock::now();body();
        check(cudaStreamSynchronize(cudaStreamPerThread),"finish part");if(side)check(cudaStreamSynchronize(side),"finish side");
        part_ms[name][rows]+=std::chrono::duration<double,std::milli>(HostClock::now()-t0).count();
    }
    struct StepScope {bool& flag;bool before;explicit StepScope(bool& f):flag(f),before(f){f=true;}~StepScope(){flag=before;}};
    bool small(int rows)const{return rows<=2 || stepping;}
    Lane* bound=nullptr;   // the lane of the conversation in use
    Sampler* sampler=nullptr;Device sample_lists;static constexpr int sample_cap=4096;static constexpr float sample_span=12.f;
    Device work,cache;
    // Buffers of the conversation in use: they point into its lane.
    View indexer,ple_history,ple_staged,block_residual,kept_residual,draft_extra;
    // Work rows: a decode step uses the first step_cap; the drafter has its own after them, one per draft
    // of a cycle and a spare one.
    static constexpr int spare_row=step_cap+step_rows-1,logit_rows_held=step_cap+step_rows;
    static int draft_row(int k){return step_cap+k;}
    // Prompt blocks: at most block_capacity rows (tensor-core kernels from block_floor rows up).
    const int block_capacity=prefix_rows();
    static constexpr int block_floor=projection_tile;
    Device expert_runs;
    const bool prefix_cache=enabled("BJN_SM75_PREFIX_CACHE",true);
    const int checkpoint_slots=std::getenv("BJN_SM75_CHECKPOINTS")?std::max(1,std::atoi(std::getenv("BJN_SM75_CHECKPOINTS"))):8;
    std::vector<std::unique_ptr<Checkpoint>> checkpoints;
    std::vector<int> history;
    static constexpr int min_reuse=32;
    uint64_t ticks=0;int reused_tokens=0;bool nextn_valid=true;
    const float* last_residual=nullptr;
    cublasHandle_t blas=nullptr;
    static constexpr int attention_chunk=256;
    static constexpr int scratch_pitch=sizeof(Scratch)/sizeof(float);
    static_assert(sizeof(Scratch)%sizeof(float)==0);
    bool batched(int rows)const{return rows>=block_floor;}
    Device prompt_plan,prompt_ple;
    PleUpload* host_prefix=nullptr;
    cudaEvent_t prefix_uploaded{};
    Device attention_parts;
    // Logits exist for the rows of a decode step and of the drafter; prefix rows never reach the head.
    Device logit_rows;
    float* logits_of(const Scratch* r)const{
        const auto i=r-row(0);
        if(i<0 || i>=logit_rows_held)throw std::logic_error("logits exist for the decode and draft rows only");
        return reinterpret_cast<float*>(logit_rows.p)+size_t(i)*vocab;
    }
    // KV cache (6-bit codes with FP16 scales) and FP16 pooled keys of the block index.
    Device pool_score,pool_keys;
    static constexpr int score_chunk=64;
    static constexpr int tile_cells=wide_tile,tile_cap=(sparse_cells+3+tile_cells-1)/tile_cells;
    // Per layer: the raw keys of the four positions of the pool being filled.
    static constexpr size_t index_stride(){return 512;}
    __half* pooled_half(int layer)const{return pooled_at(layer,base);}
    KvLayer kv(int layer)const{return region(layer,base);}
    // Selection, queries, attention and merge for `rows` consecutive rows of the conversation in use, starting at w.
    void attend(const Layer& l,int i,int position,int rows){
        const size_t stride=sizeof(Scratch);
        auto* parts=reinterpret_cast<AttentionPartial*>(attention_parts.p);
        if((position+rows)/4>sparse_pools)pre("a_select",rows,[&]{
            index_query_rows<Consecutive><<<dim3(4,rows),128>>>(w->idx_query,fp32(l.iqn),Consecutive{position,rope_map},stride);
            auto* buffer=reinterpret_cast<float*>(pool_score.p);const size_t pitch=capacity/4+1;
            for(int r0=0;r0<rows;r0+=score_chunk){
                const int cr=std::min(score_chunk,rows-r0),pools=(position+r0+cr)/4;
                if(cr==1)index_score_half<1><<<dim3((pools+255)/256,1),256>>>(pooled_half(i),(w+r0)->idx_query,buffer,pitch,position+r0,cr,stride);
                else if(cr==2)index_score_half<2><<<dim3((pools+255)/256,1),256>>>(pooled_half(i),(w+r0)->idx_query,buffer,pitch,position+r0,cr,stride);
                else if(cr<=4)index_score_half<4><<<dim3((pools+255)/256,1),256>>>(pooled_half(i),(w+r0)->idx_query,buffer,pitch,position+r0,cr,stride);
                else index_score_half<8><<<dim3((pools+255)/256,(cr+7)/8),256>>>(pooled_half(i),(w+r0)->idx_query,buffer,pitch,position+r0,cr,stride);
                pre("list",cr,[&]{select_list<Consecutive><<<cr,1024>>>(buffer,pitch,(w+r0)->list,Consecutive{position+r0,rope_map},stride);});
            }
        });
        query_rows_q<Consecutive><<<dim3(heads,rows),256>>>(w->qkvz,fp32(l.qn),w->q,Consecutive{position,rope_map},stride);
        pre("a_cells",rows,[&]{
        for(int r0=0;r0<rows;r0+=attention_chunk){
            const int cr=std::min(attention_chunk,rows-r0),last=position+r0+cr;
            const int tiles=((last/4>sparse_pools?sparse_cells+3:last)+tile_cells-1)/tile_cells;
            const Consecutive from{position+r0,rope_map};
            attention_cells<Consecutive><<<dim3(tiles,kv_heads,cr),256>>>((w+r0)->q,kv(i),(w+r0)->list,from,stride,parts,tile_cap);
            merge_attention_rows<Consecutive><<<dim3(heads,cr),256>>>(parts,tile_cap,(w+r0)->qkvz,(w+r0)->recurrent,from,stride,tile_cells);
        }});
    }
    // BJN_SM75_DRAFT_CONTEXT: the drafter proposes only tokens of a fixed shortlist, so a name,
    // a path or a number outside it is a lost draft. Tokens already seen in the conversation (prompt and
    // output) are added to what it may propose, up to extra_cap: their head rows are gathered per lane.
    // What the model emits does not depend on it (drafts are only proposals).
    const bool draft_context=enabled("BJN_SM75_DRAFT_CONTEXT",true);
    static constexpr int extra_cap=8192;
    std::vector<uint8_t> in_shortlist,in_extra;std::vector<int> extra;Device extra_ids;
    void note_token(int token){
        if(!draft_context || draft_ids.empty() || token<0 || in_shortlist[token] || in_extra[token] || extra.size()>=size_t(extra_cap))return;
        in_extra[token]=1;extra.push_back(token);
    }
    void clear_extra(){for(int id:extra)in_extra[id]=0;extra.clear();bound->extra_synced=0;}
    void stash_extra(Conversation& c){for(int id:extra)in_extra[id]=0;c.extra=std::move(extra);extra.clear();}
    void fetch_extra(Conversation& c){
        extra=std::move(c.extra);c.extra.clear();
        if(!draft_context || draft_ids.empty()){extra.clear();return;}
        for(int id:extra)in_extra[id]=1;
        if(extra.empty())for(int id:history)note_token(id);   // restored from disk: the history has it all
    }
    // Head rows of the tokens added since the last draft, on the lane in use (it keeps those it already has).
    int sync_extra(){
        const int n=int(extra.size());int& extra_synced=bound->extra_synced;
        if(n>extra_synced){
            check(cudaMemcpy(extra_ids.p+size_t(extra_synced)*4,extra.data()+extra_synced,size_t(n-extra_synced)*4,cudaMemcpyHostToDevice),"draft context IDs");
            gather_head_rows<<<n-extra_synced,128>>>(head,reinterpret_cast<const int*>(extra_ids.p)+extra_synced,draft_extra.p+size_t(extra_synced)*hidden,
                reinterpret_cast<uint16_t*>(draft_extra.p+size_t(extra_cap)*hidden)+size_t(extra_synced)*(hidden/32));
            extra_synced=n;
        }
        return n;
    }
    // When sampling, the draft is drawn from the drafter's distribution and verified by rejection
    // (Sampler::verify): the emitted tokens keep the model's distribution and more drafts stay.
    const bool spec_sampling=enabled("BJN_SM75_SPEC_SAMPLING",true);
    Device head_plane,head_upper,head_side_values,head_state,head_reach,row_reads;
    static constexpr int head_counter=64;   // head_state: a threshold per row, then the count of rows computed exactly
    Device q8_image, routed_image;
    // The recurrent state of the conversation in use: the first bank of its lane.
    GdnState* committed_state()const{return reinterpret_cast<GdnState*>(bound->bank[0].p);}
    Scratch* row(int i)const{return reinterpret_cast<Scratch*>(work.p)+i;}
    Scratch* w=nullptr;PleUpload* host_rows=nullptr;cudaEvent_t staging_done{};Device step_ple;
    Device draft_head_storage;
    Matrix draft_head;
    std::vector<int> draft_ids;
    Matrix emb,head,eh,enorm,hnorm;HcWeights output_hc,mtp_hc;std::array<Layer,41> layers;PleWeights ple;
    // The fused HC tail leaves the Q8 image of w->mixed in the routed image bank.
    // The shared expert only needs the mixed row: run it beside router and routed experts.
    cudaStream_t side{};cudaEvent_t mixed_ready{},shared_done{};
    Scratch* mixed_base=nullptr;int mixed_rows=0;
    bool mixed_cached(int rows)const{return mixed_base && w>=mixed_base && (w-mixed_base)+rows<=mixed_rows;}
    // The Q8 image of an activation row: the one the fused HC tail left for w->mixed, or a fresh one.
    const Q8Input* prepare_q8(const float* x,int k,int rows){
        if(x==w->mixed && k==hidden && mixed_cached(rows))
            return reinterpret_cast<const Q8Input*>(routed_image.p)+(w-mixed_base);
        pack_q8_input<<<dim3((k+127)/128,rows),128>>>(x,sizeof(Scratch),k,reinterpret_cast<Q8Input*>(q8_image.p));
        return reinterpret_cast<const Q8Input*>(q8_image.p);
    }
    // Q8 weights times a Q8 image: tensor cores for a prompt block, integer dot products for decode rows.
    void q8_project(Matrix m,float* y,int rows,const Q8Input* image=nullptr){
        if(!image)image=reinterpret_cast<const Q8Input*>(q8_image.p);
        if(rows>2 && !stepping){
            if(rows>=block_floor){
                const int groups=(m.n+63)/64;
                if(rows<=64 && m.n<=512)prompt_q8_tc<1><<<dim3(groups,(rows+15)/16),256>>>(m,image,y,sizeof(Scratch),rows);
                else if(rows<=64 && m.n<=2048)prompt_q8_tc<2><<<dim3(groups,(rows+31)/32),256>>>(m,image,y,sizeof(Scratch),rows);
                else if(m.n>=1024 && rows>=128)prompt_q8_tc<16,true><<<dim3((m.n+127)/128,(rows+127)/128),256>>>(m,image,y,sizeof(Scratch),rows);
                else if(m.n>=1024)prompt_q8_tc<8,true><<<dim3((m.n+127)/128,(rows+63)/64),256>>>(m,image,y,sizeof(Scratch),rows);
                else prompt_q8_tc<4><<<dim3(groups,(rows+63)/64),256>>>(m,image,y,sizeof(Scratch),rows);
            } else prompt_q8_projection<<<dim3((m.n+3)/4,(rows+projection_tile-1)/projection_tile),128>>>(m,image,y,sizeof(Scratch));
            return;
        }
        STEP_ROWS(rows,project_q8_int<R><<<(m.n+3)/4,128>>>(m,image,y,sizeof(Scratch)));
    }
    void matrix(Matrix m,const float* x,float* y,int rows){
        if(m.kind==Q8)q8_project(m,y,rows,prepare_q8(x,m.k,rows));
        else float_matrix(m,x,y,rows);
    }
    void float_matrix(Matrix m,const float* x,float* y,int rows){
        if(stepping || rows<=2){
            // Decode rows: every row has the same sums whatever the number of rows.
            const int blocks=(m.n+3)/4;
            switch(m.kind){
                case Q8:STEP_ROWS(rows,project_rows<Q8,R><<<blocks,128>>>(m,x,y,sizeof(Scratch)));break;
                case F32:STEP_ROWS(rows,project_rows<F32,R><<<blocks,128>>>(m,x,y,sizeof(Scratch)));break;
                case BF16:STEP_ROWS(rows,project_rows<BF16,R><<<blocks,128>>>(m,x,y,sizeof(Scratch)));break;
                default:throw std::runtime_error("unsupported projection");
            }
            return;
        }
        if(rows>=block_floor && m.kind==F32 && m.n>1){
            const float one=1.f,zero=0.f;
            // cuBLAS picks its summation order from the matrix shape: always the same 256-row chunks.
            for(int r0=0;r0<rows;r0+=attention_chunk)
                blas_check(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,m.n,std::min(attention_chunk,rows-r0),m.k,&one,fp32(m),m.k,
                                       x+size_t(r0)*scratch_pitch,scratch_pitch,&zero,y+size_t(r0)*scratch_pitch,scratch_pitch),"prefix FP32 projection");
            return;
        }
        const dim3 grid((m.n+3)/4,(rows+projection_tile-1)/projection_tile);
        switch(m.kind){
            case Q8:prompt_float_projection<Q8><<<grid,128>>>(m,x,y,sizeof(Scratch));break;
            case F32:prompt_float_projection<F32><<<grid,128>>>(m,x,y,sizeof(Scratch));break;
            case BF16:prompt_float_projection<BF16><<<grid,128>>>(m,x,y,sizeof(Scratch));break;
            default:throw std::runtime_error("unsupported prompt projection");
        }
    }
    // Hyper-connection mixer: norm of the four streams, low-rank projection, gated mean (w->mixed).
    void hc(HcWeights h,int rows=1,bool add_previous=false){
        auto* image=reinterpret_cast<Q8Input*>(q8_image.p);
        const dim3 grid(4,rows);
        const bool spread=small(rows) && h.down.kind==Q8;
        part("h_in",rows,[&]{
        if(spread && add_previous)hc_input_wide<true><<<grid,1024>>>(w->residual,fp32(h.norm),w->norm,
                                    w->projection,w->low+256,image,sizeof(Scratch));
        else if(spread)hc_input_wide<false><<<grid,1024>>>(w->residual,fp32(h.norm),w->norm,
                                    nullptr,nullptr,image,sizeof(Scratch));
        else if(add_previous)hc_input_image<true><<<grid,256>>>(w->residual,fp32(h.norm),w->norm,
                                    w->projection,w->low+256,image,sizeof(Scratch));
        else hc_input_image<false><<<grid,256>>>(w->residual,fp32(h.norm),w->norm,
                                    nullptr,nullptr,image,sizeof(Scratch));
        });
        part("h_down",rows,[&]{
        if(spread)STEP_ROWS(rows,project_q8_wide<R><<<h.down.n,512>>>(h.down,image,w->low,sizeof(Scratch)));
        else q8_project(h.down,w->low,rows);
        });
        // Decode rows: one kernel for the rest, which also leaves the Q8 image of w->mixed.
        if(small(rows) && h.up.kind==Q8 && h.up.k==256 && h.up.n==wide){
            auto* out=reinterpret_cast<Q8Input*>(routed_image.p);
            part("h_tail",rows,[&]{
            if(spread)STEP_ROWS(rows,hc_tail_wide<R><<<hidden/32,512>>>(h.up,w->low,w->norm,w->mixed,out,sizeof(Scratch)));
            else STEP_ROWS(rows,hc_tail<R><<<hidden/32,128>>>(h.up,w->low,w->norm,w->mixed,out,sizeof(Scratch)));
            });
            mixed_base=w;mixed_rows=rows;
            return;
        }
        pre("h_low",rows,[&]{hc_low_image<<<rows,256>>>(w->low,image,sizeof(Scratch));});
        pre("h_up",rows,[&]{q8_project(h.up,w->gates,rows);});
        mixed_base=nullptr;
        pre("h_mix",rows,[&]{hc_mix_rows<<<dim3(8,rows),256>>>(w->norm,w->gates,w->mixed,sizeof(Scratch));});
    }
    // Image cells carry negative IDs: their input row is a projector embedding, and the n-gram
    // tables see the image placeholder token, as the reference does.
    // `position`: where the cell is in the prompt of the request being run.
    void embed_cell(int id,float* dst,int position){
        if(id>=0){embed<<<8,256>>>(emb,id,dst);return;}
        const Images* im=job_images;const int cell=im?im->cell_at(position):-1;
        if(cell<0 || cell<im->base || cell>=im->base+im->held)throw std::logic_error("image cell without its rows");
        embed_image<<<8,256>>>(reinterpret_cast<const float*>(im->rows.p)+size_t(cell-im->base)*hidden,dst);
    }
    // The projector rows of the image cells at prompt positions [from,to) of the request being run must be on
    // the device. They are read from the image files into the window, which then starts at the first of them.
    // The copy is queued after the kernels that still read the window.
    void stage_images(int from,int to){
        Images* im=job_images;
        if(!im)return;
        int lo=image_cells_max,hi=-1;
        for(const ImageSpan& s:im->spans){
            const int a=std::max(from,s.at),b=std::min(to,s.at+s.nx*s.ny);
            if(a<b){lo=std::min(lo,s.first+a-s.at);hi=std::max(hi,s.first+b-s.at);}
        }
        if(hi<0 || (lo>=im->base && hi<=im->base+im->held))return;
        if(!im->rows.p){im->window=std::min(im->total,image_window);im->rows.allocate(size_t(im->window)*hidden*sizeof(float));}
        if(hi-lo>im->window)throw std::logic_error("image window smaller than a prompt block");
        const int held=std::min(im->window,im->total-lo);
        image_host.resize(size_t(held)*hidden);
        for(const ImageSpan& s:im->spans){
            const int a=std::max(lo,s.first),b=std::min(lo+held,s.first+s.nx*s.ny);
            if(a>=b)continue;
            const size_t count=size_t(b-a)*hidden;
            FILE* f=std::fopen((im->dir+"/"+s.file).c_str(),"rb");
            const bool ok=f && !fseeko(f,off_t(a-s.first)*hidden*sizeof(float),SEEK_SET) && std::fread(image_host.data()+size_t(a-lo)*hidden,sizeof(float),count,f)==count;
            if(f)std::fclose(f);
            if(!ok)throw std::runtime_error("image rows unavailable");
        }
        check(cudaStreamSynchronize(cudaStreamPerThread),"finish the rows that read the image window");
        check(cudaMemcpy(im->rows.p,image_host.data(),image_host.size()*sizeof(float),cudaMemcpyHostToDevice),"upload image rows");
        im->base=lo;im->held=held;
    }
    void gather_ple(PleUpload& dst,int token,int last,int penultimate) const {
        if(token<0)token=248056;if(last<0)last=248056;if(penultimate<0)penultimate=248056;
        uint64_t hx=uint64_t(token)*multipliers[0] ^ uint64_t(last)*multipliers[1];int64_t offset=0;
        for(int h=0;h<16;++h){if(h==8)hx^=uint64_t(last==248044?248044:penultimate)*multipliers[2];
            const int64_t row=offset+hx%buckets[h];offset+=buckets[h];
            std::memcpy(dst.codes+h*128,ple.table.codes+row*128,128);
            std::memcpy(dst.scales+h*4,ple.table.meta+row*8,8);
        }
    }
    // N-gram embedding of one committed row of the conversation in use (short prompt blocks).
    void ple_step(int position){
        ple_unpack<<<16,128>>>(w->ple_codes,w->ple_scales,w->embedding);
        float_matrix(ple.key,w->embedding,w->ple_key,1);float_matrix(ple.value,w->embedding,w->ple_value,1);
        group_norm<<<4,256>>>(w->ple_key,fp32(ple.kn),w->norm);
        group_norm<<<4,256>>>(w->residual,fp32(ple.qn),w->ple_query);
        ple_gate<<<4,256>>>(w->ple_query,w->norm,w->ple_value,w->ple_gated);
        group_norm<<<4,256>>>(w->ple_gated,fp32(ple.cn),w->norm);
        ple_finish<<<32,256>>>(w->residual,w->ple_gated,w->norm,reinterpret_cast<const __half*>(ple.conv.codes),reinterpret_cast<float*>(ple_history.p),position,nullptr);
    }
    // The same for the rows of a decode step. A request's first row writes its value into the ring of its
    // conversation; the value of a later row waits for the verdict (commit_rows).
    void ple_step_rows(int rows){
        const size_t stride=sizeof(Scratch);
        ple_unpack_rows<<<dim3(16,rows),128>>>(reinterpret_cast<const PleRow*>(step_ple.p),sizeof(PleUpload),w->embedding,stride);
        float_matrix(ple.key,w->embedding,w->ple_key,rows);float_matrix(ple.value,w->embedding,w->ple_value,rows);
        group_norm_rows<<<dim3(4,rows),256>>>(w->ple_key,fp32(ple.kn),w->norm,stride);
        group_norm_rows<<<dim3(4,rows),256>>>(w->residual,fp32(ple.qn),w->ple_query,stride);
        ple_gate_rows<<<dim3(4,rows),256>>>(w->ple_query,w->norm,w->ple_value,w->ple_gated,stride);
        group_norm_rows<<<dim3(4,rows),256>>>(w->ple_gated,fp32(ple.cn),w->norm,stride);
        // In row order: the fourth row of a request reads the ring value its first row leaves.
        for(const Group& g:groups)for(int t=0;t<g.rows;++t){
            Scratch* r=row(g.first+t);
            ple_finish<<<32,256>>>(r->residual,r->ple_gated,r->norm,reinterpret_cast<const __half*>(ple.conv.codes),reinterpret_cast<float*>(g.lane->ple_history.p),
                                   g.pos+t,t?reinterpret_cast<float*>(g.lane->ple_staged.p)+size_t(t-1)*wide:nullptr);
        }
    }
    // Gated DeltaNet block: the rows of a decode step, or a prompt block of the conversation in use.
    void gdn_step(const Layer& l,int i,int rows){
        const auto* mixed_q8=prepare_q8(w->mixed,l.qkvz.k,rows);
        const size_t stride=sizeof(Scratch);
        if(stepping){
            const int count=int(groups.size());
            part("g_proj",rows,[&]{STEP_ROWS(rows,project_q8_dual<R><<<(l.qkvz.n+l.ab.n+3)/4,128>>>(l.qkvz,l.ab,mixed_q8,w->qkvz,w->ba,stride));});
            part("g_conv",rows,[&]{conv_norm_window<<<dim3(64,count),128>>>(w->qkvz,fp32(l.conv),states(i,false),w->convolved,w->normqk,stride);});
            part("g_delta",rows,[&]{delta_window<<<dim3(32,32,count),128>>>(w->normqk,w->convolved+4096,w->ba,fp32(l.dt),fp32(l.a),states(i,true),w->recurrent,stride);});
        } else {
            auto* base=committed_state()+i;
            pre("g_proj",rows,[&]{q8_project(l.qkvz,w->qkvz,rows,mixed_q8);q8_project(l.ab,w->ba,rows,mixed_q8);});
            pre("g_conv",rows,[&]{
                conv_window<<<32,256>>>(w->qkvz,fp32(l.conv),base->history,w->convolved,rows,stride);
                gdn_norm_window<false><<<dim3(32,rows),128>>>(w->convolved,nullptr,nullptr,w->normqk,stride);});
            pre("g_delta",rows,[&]{delta_window_oct<32><<<dim3(4,32),256>>>(w->normqk,w->convolved+4096,w->ba,fp32(l.dt),fp32(l.a),base->carry,w->recurrent,rows,stride);});
        }
        part("g_norm",rows,[&]{gdn_norm_window<true><<<dim3(32,rows),128>>>(w->recurrent,fp32(l.norm),w->qkvz+8192,w->gates,stride,reinterpret_cast<Q8Input*>(q8_image.p));});
        part("g_out",rows,[&]{q8_project(l.out,w->projection,rows);});
    }
    // Sparse attention block. The rows share the weight reads of their projections, then append their cells
    // and attend, each in its own conversation.
    void attention_projected(const Layer& l,int i,int rows){
        const auto* mixed_q8=prepare_q8(w->mixed,hidden,rows);
        part("a_proj",rows,[&]{
        q8_project(l.q,w->qkvz,rows,mixed_q8);
        q8_project(l.k,w->ple_value,rows,mixed_q8);
        q8_project(l.v,w->qsa_value,rows,mixed_q8);});
        if(stepping){
            part("a_rows",rows,[&]{append_step(l,i,rows);});
            part("a_attend",rows,[&]{attend_step(l,i,rows);});
        } else if(batched(rows))attention_rows(l,i,rows,false);
        else {
            // A short prompt block (3..7 rows): row by row.
            for(int t=0;t<rows;++t){w=row(t);attention(l,i,pos+t,false,true);}
            w=row(0);
        }
        part("a_out",rows,[&]{matrix(l.out,w->recurrent,w->projection,rows);});
    }
    // Decode step: every row leaves its cell, and its indexer key in the raw slots of its conversation; a
    // row that completes a group of four leaves the group's pooled key.
    bool sparse_rows()const{
        for(const Group& g:groups)if((g.pos+g.rows)/4>sparse_pools)return true;
        return false;
    }
    void append_step(const Layer& l,int i,int rows){
        const size_t stride=sizeof(Scratch);
        append_kv<Scattered><<<dim3(2,rows),256>>>(w->ple_value,w->qsa_value,fp32(l.kn),region(i,0),where,stride);
        float_matrix(l.ik,w->mixed,w->pool_temp,rows);
        StepPools pools{};
        for(size_t g=0;g<groups.size();++g){const Group& s=groups[g];
            pools.first[g]=s.first;pools.rows[g]=s.rows;pools.position[g]=s.pos;pools.table[g]=s.rope;
            pools.raw[g]=reinterpret_cast<float*>(s.lane->indexer.p)+size_t(i)*index_stride();pools.pooled[g]=pooled_at(i,s.offset);}
        pool_step<<<int(groups.size()),128>>>(w->pool_temp,fp32(l.ikn),pools,stride);
        if(sparse_rows())float_matrix(l.iq,w->mixed,w->idx_query,rows);
    }
    // Decode step: selection of the pools (conversation by conversation: each has its own index), queries,
    // attention and merge of all the rows.
    void attend_step(const Layer& l,int i,int rows){
        const size_t stride=sizeof(Scratch);
        auto* parts=reinterpret_cast<AttentionPartial*>(attention_parts.p);
        if(sparse_rows()){
            index_query_rows<Scattered><<<dim3(4,rows),128>>>(w->idx_query,fp32(l.iqn),where,stride);
            auto* buffer=reinterpret_cast<float*>(pool_score.p);const size_t pitch=capacity/4+1;
            for(const Group& g:groups){
                const int pools=(g.pos+g.rows)/4;
                if(pools<=sparse_pools)continue;
                const dim3 grid((pools+255)/256,1);
                const __half* keys=pooled_at(i,g.offset);const float* query=row(g.first)->idx_query;float* scores=buffer+size_t(g.first)*pitch;
                if(g.rows==1)index_score_half<1><<<grid,256>>>(keys,query,scores,pitch,g.pos,1,stride);
                else if(g.rows==2)index_score_half<2><<<grid,256>>>(keys,query,scores,pitch,g.pos,2,stride);
                else index_score_half<4><<<grid,256>>>(keys,query,scores,pitch,g.pos,g.rows,stride);
            }
            select_list<Scattered><<<rows,1024>>>(buffer,pitch,w->list,where,stride);
        }
        query_rows_q<Scattered><<<dim3(heads,rows),256>>>(w->qkvz,fp32(l.qn),w->q,where,stride);
        int tiles=0;
        // The cells a row sees shrink where its context turns sparse: an upper bound over the rows of a group.
        for(const Group& g:groups){const int last=g.pos+g.rows;
            tiles=std::max(tiles,((last/4>sparse_pools?sparse_cells+3:last)+tile_cells-1)/tile_cells);}
        attention_cells<Scattered><<<dim3(tiles,kv_heads,rows),256>>>(w->q,region(i,0),w->list,where,stride,parts,tile_cap);
        merge_attention_rows<Scattered><<<dim3(heads,rows),256>>>(parts,tile_cap,w->qkvz,w->recurrent,where,stride,tile_cells);
    }
    // The rows of a prompt block: append their cells and pooled keys, then (unless append_only) attend.
    void attention_rows(const Layer& l,int i,int rows,bool append_only){
        const size_t stride=sizeof(Scratch);
        pre("a_append",rows,[&]{
        append_kv<Consecutive><<<dim3(2,rows),256>>>(w->ple_value,w->qsa_value,fp32(l.kn),kv(i),Consecutive{pos,rope_map},stride);
        float_matrix(l.ik,w->mixed,w->pool_temp,rows);
        float* raw=reinterpret_cast<float*>(raw_slots(i));
        const int groups=(pos+rows)/4-pos/4;
        if(groups)pool_rows_half<<<groups,128>>>(w->pool_temp,raw,fp32(l.ikn),pooled_half(i),pos,pos/4,stride,rope_map);
        if((pos+rows)%4)pool_tail_rows<<<1,128>>>(w->pool_temp,raw,pos,rows,stride);
        });
        if(append_only)return;
        if((pos+rows)/4>sparse_pools)pre("a_iq",rows,[&]{float_matrix(l.iq,w->mixed,w->idx_query,rows);});
        attend(l,i,pos,rows);
    }
    void ple_rows(int rows){
        const size_t stride=sizeof(Scratch);
        ple_unpack_rows<<<dim3(16,rows),128>>>(reinterpret_cast<const PleRow*>(prompt_ple.p),sizeof(PleUpload),w->embedding,stride);
        float_matrix(ple.key,w->embedding,w->ple_key,rows);float_matrix(ple.value,w->embedding,w->ple_value,rows);
        group_norm_rows<<<dim3(4,rows),256>>>(w->ple_key,fp32(ple.kn),w->norm,stride);
        group_norm_rows<<<dim3(4,rows),256>>>(w->residual,fp32(ple.qn),w->ple_query,stride);
        ple_gate_rows<<<dim3(4,rows),256>>>(w->ple_query,w->norm,w->ple_value,w->ple_gated,stride);
        group_norm_rows<<<dim3(4,rows),256>>>(w->ple_gated,fp32(ple.cn),w->norm,stride);
        auto* ring=reinterpret_cast<float*>(ple_history.p);
        ple_finish_rows<<<dim3(32,rows),256>>>(w->residual,w->ple_gated,w->norm,reinterpret_cast<const __half*>(ple.conv.codes),ring,pos,stride);
        ple_ring_rows<<<dim3(32,std::min(rows,9)),256>>>(w->norm,ring,pos,rows,stride);
    }
    // One row of the conversation in use: append its cell (and, every fourth position, a pooled key), then attend.
    // projected: q/k/v are already in the row.
    void attention(const Layer& l,int i,int position,bool append_only=false,bool projected=false){
        float* raw=reinterpret_cast<float*>(raw_slots(i));
        const int n=position+1,nb=n/4;
        if(!projected){
            const auto* mixed_q8=prepare_q8(w->mixed,hidden,1);
            if(!append_only)q8_project(l.q,w->qkvz,1,mixed_q8);
            q8_project(l.k,w->ple_value,1,mixed_q8);
            q8_project(l.v,w->qsa_value,1,mixed_q8);
        }
        append_kv<Consecutive><<<dim3(2,1),256>>>(w->ple_value,w->qsa_value,fp32(l.kn),kv(i),Consecutive{position,rope_map},sizeof(Scratch));
        float_matrix(l.ik,w->mixed,raw+(position%4)*128,1);
        if(n%4==0)pool_rows_half<<<1,128>>>(nullptr,raw,fp32(l.ikn),pooled_half(i),n,nb-1,sizeof(Scratch),rope_map);
        if(append_only)return;
        if(nb>sparse_pools)float_matrix(l.iq,w->mixed,w->idx_query,1);
        attend(l,i,position,1);
        if(!projected)matrix(l.out,w->recurrent,w->projection,1);
    }
    // MoE block: router, the eight routed experts of every row, the shared expert, and the residual update.
    void experts(const Layer& l,int rows){
        // The shared expert only needs the mixed row: on decode rows it runs beside router and routed experts.
        const bool split=small(rows) && mixed_cached(rows) && l.sg.kind==Q8 && l.su.kind==Q8 && l.sd.kind==Q8;
        part("x_shared",rows,[&]{
        if(split){
            const auto* image=reinterpret_cast<const Q8Input*>(routed_image.p)+(w-mixed_base);
            auto* middle=reinterpret_cast<Q8Input*>(q8_image.p);
            check(cudaEventRecord(mixed_ready,cudaStreamPerThread),"mark mixed row");
            check(cudaStreamWaitEvent(side,mixed_ready),"side stream input");
            STEP_ROWS(rows,shared_gate_up<R><<<(l.sg.n+3)/4,128,0,side>>>(l.sg,l.su,image,w->sg,sizeof(Scratch)));
            pack_q8_input<<<dim3(4,rows),128,0,side>>>(w->sg,sizeof(Scratch),512,middle);
            STEP_ROWS(rows,project_q8_int<R><<<(l.sd.n+3)/4,128,0,side>>>(l.sd,middle,w->shared,sizeof(Scratch)));
            check(cudaEventRecord(shared_done,side),"mark shared expert");
        }});
        const bool block=rows>2 && !stepping,tc=block && rows>=block_floor;
        part("x_route",rows,[&]{
        if(small(rows) && l.router.kind==F32 && l.control.kind==F32 && l.router.n%4==0 && l.control.k==l.router.k)
            STEP_ROWS(rows,route_scores_wide<R><<<l.router.n+l.control.n,256>>>(l.router,l.control,w->mixed,w->router,&w->control,sizeof(Scratch)));
        else pre("r_scores",rows,[&]{matrix(l.router,w->mixed,w->router,rows);matrix(l.control,w->mixed,&w->control,rows);});
        if(block){
            pre("r_pick",rows,[&]{route_prompt_rows<<<(rows+3)/4,128>>>(w->router,w->ids,w->probability,sizeof(Scratch),rows);});
            if(tc)pre("r_group",rows,[&]{
                check(cudaMemsetAsync(expert_runs.p,0,sizeof(int),cudaStreamPerThread),"clear run count");
                group_expert_runs_wide<<<16,256>>>(w->ids,sizeof(Scratch),rows,reinterpret_cast<ExpertRuns*>(expert_runs.p));});
            else group_prompt_experts<prompt_width><<<1,256>>>(w->ids,sizeof(Scratch),rows,reinterpret_cast<PromptExpertPlan*>(prompt_plan.p));
        }
        else STEP_ROWS(rows,select_and_merge<R><<<1,32*R>>>(w->router,w->ids,w->probability,sizeof(Scratch),&w->plan));
        });
        if(l.gate.kind==Q8){
            // The drafter's block: its expert matrices are Q8 and it only ever runs one row.
            if(rows!=1)throw std::logic_error("Q8 experts run one row");
            launch_expert_tile<true>(l.gate,l.up,&w->plan,w->mixed,w->eg);
            launch_expert_tile<false>(l.down,{},&w->plan,w->eg,w->parts);
        } else {
            auto* input=reinterpret_cast<Q8Input*>(routed_image.p);
            auto* middle=input+rows;
            if(!(mixed_base==w && rows<=mixed_rows))
                pack_q8_input<<<dim3(hidden/128,rows),128>>>(w->mixed,sizeof(Scratch),hidden,input);
            const auto* runs=reinterpret_cast<const ExpertRuns*>(expert_runs.p);
            auto* plan=reinterpret_cast<PromptExpertPlan*>(prompt_plan.p);
            if(tc)pre("x_gate_up",rows,[&]{launch_expert_tc<true>(l.gate,l.up,runs,input,w->eg,sizeof(Scratch),rows);});
            else if(block)prompt_expert<true,true>(l.gate,l.up,plan,input,w->eg,sizeof(Scratch),rows);
            else part("x_gate_up",rows,[&]{expert_int<true>(l.gate,l.up,&w->plan,input,w->eg,sizeof(Scratch),rows);});
            constexpr int intermediate=8*512;
            pack_q8_input<<<dim3(intermediate/128,rows),128>>>(w->eg,sizeof(Scratch),intermediate,middle);
            if(tc)pre("x_down",rows,[&]{
                if(l.down.n%128==0)launch_expert_tall<false>(l.down,{},runs,middle,w->parts,sizeof(Scratch),rows);
                else launch_expert_tc<false>(l.down,{},runs,middle,w->parts,sizeof(Scratch),rows);});
            else if(block)prompt_expert<false,true>(l.down,{},plan,middle,w->parts,sizeof(Scratch),rows);
            else part("x_down",rows,[&]{expert_int<false>(l.down,{},&w->plan,middle,w->parts,sizeof(Scratch),rows);});
        }
        if(split)check(cudaStreamWaitEvent(cudaStreamPerThread,shared_done),"join shared expert");
        else pre("x_shared",rows,[&]{
            const auto* mixed_q8=prepare_q8(w->mixed,hidden,rows);
            q8_project(l.sg,w->sg,rows,mixed_q8);
            q8_project(l.su,w->su,rows,mixed_q8);
            shared_activation_image<<<dim3(2,rows),256>>>(w->sg,w->su,reinterpret_cast<Q8Input*>(q8_image.p),sizeof(Scratch));
            q8_project(l.sd,w->shared,rows);
        });
        combine_residual<<<dim3(8,rows),256>>>(w->parts,w->probability,w->shared,&w->control,w->low+256,w->residual,sizeof(Scratch));
    }
    // The trunk is run in segments that end before each layer that reads the attention state.
    static int segment_end(int first){
        if(first==0)return 1; // the n-gram embedding precedes layer 1
        if(first==1)return 3;
        return std::min(40, first+4);
    }
    void trunk_segment(int first,int rows){
        for(int l=first;l<segment_end(first);++l){
            const auto& layer=layers[l];
            if(l%4!=3){part("hc_attn",rows,[&]{hc(layer.attn,rows);});part("gdn",rows,[&]{gdn_step(layer,l-l/4,rows);});}
            part("hc_ffn",rows,[&]{hc(layer.ffn,rows,true);});
            part("experts",rows,[&]{experts(layer,rows);});
        }
    }
    // ---- A decode step. Its rows belong to one or more requests: a group is the rows of one of them, its last
    // token (the anchor) at `pos` of its conversation and the drafts that follow it. The rows share the reads of
    // the dense weights; state, context and position are those of each row's conversation. What a row computes
    // does not depend on which other rows are in the step.
    struct Group {
        Lane* lane;Sampler* sampler;const Proposals* proposals;Images* images;Rope rope;
        int first,rows,pos,offset,prev,prev2,ids[step_rows];
    };
    std::vector<Group> groups;Scattered where;
    // Rows of the conversation in use.
    Group here(const int* ids,int rows,const Proposals* proposals=nullptr)const{
        if(rows<1 || rows>step_rows || pos+rows>room)throw std::out_of_range("trunk context");
        Group g{bound,sampler,proposals,job_images,rope_map,0,rows,pos,base,prev,prev2,{}};
        std::copy(ids,ids+rows,g.ids);
        return g;
    }
    // Where the step reads and leaves the recurrent state of a layer (see StepStates).
    StepStates states(int layer,bool carry)const{
        StepStates s{};
        for(size_t g=0;g<groups.size();++g){
            s.first[g]=groups[g].first;s.rows[g]=groups[g].rows;
            for(int r=0;r<groups[g].rows;++r){
                GdnState* bank=reinterpret_cast<GdnState*>(groups[g].lane->bank[r].p)+layer;
                s.after[g][r]=carry?bank->carry:bank->history;
            }
        }
        return s;
    }
    // The trunk for the rows of `groups`. Only the first row of each group is committed; what the other rows
    // leave (recurrent state, n-gram ring value) waits for commit_rows.
    int forward_step(){
        int rows=0;
        for(Group& g:groups){
            if(rows+g.rows>step_cap)throw std::logic_error("decode step too large");
            g.first=rows;
            for(int t=0;t<g.rows;++t,++rows){where.position[rows]=g.pos+t;where.offset[rows]=g.offset;where.table[rows]=g.rope;}
        }
        const StepScope step(stepping);
        const auto before=ple_ledger?HostClock::now():HostClock::time_point{};
        check(cudaEventSynchronize(staging_done),"reuse PLE upload");
        const auto after_wait=ple_ledger?HostClock::now():HostClock::time_point{};
        Images* const images=job_images;
        for(const Group& g:groups){
            job_images=g.images;
            for(int t=0;t<g.rows;++t){
                gather_ple(host_rows[g.first+t],g.ids[t],t?g.ids[t-1]:g.prev,t>1?g.ids[t-2]:(t?g.prev:g.prev2));
                embed_cell(g.ids[t],row(g.first+t)->residual,g.pos+t);
            }
            // Three or more rows of a request: see keep_raw.
            if(g.rows>2)keep_raw<<<10,512>>>(reinterpret_cast<const float*>(g.lane->indexer.p),reinterpret_cast<float*>(g.lane->kept_raw.p),index_stride());
        }
        job_images=images;
        check(cudaMemcpyAsync(step_ple.p,host_rows,rows*sizeof(PleUpload),cudaMemcpyHostToDevice),"upload gathered PLE rows");
        check(cudaEventRecord(staging_done),"protect PLE host buffer");
        if(ple_ledger){ple_wait_time+=after_wait-before;ple_gather_time+=HostClock::now()-after_wait;}
        w=row(0);
        for(int l=0;l<40;l=segment_end(l)){
            if(l==1)part("ngram",rows,[&]{ple_step_rows(rows);});
            if(l%4==3){
                part("hc_attn",rows,[&]{hc(layers[l].attn,rows);});
                part("attention",rows,[&]{attention_projected(layers[l],l/4,rows);});
            }
            trunk_segment(l,rows);
        }
        check(cudaPeekAtLastError(),"native trunk launch");
        if(step_parts)++part_steps[rows];
        return rows;
    }
    // Rows of the conversation in use as a step of their own.
    void forward(const int* ids,int rows){groups.assign(1,here(ids,rows));forward_step();}
    // The first `kept` rows of a group stay (kept >= 1: the anchor always does); its conversation is the one in
    // use. The recurrent state after row r sits in bank r of the lane: the bank of the last kept row becomes
    // the first, by pointer.
    // KV cells and pooled keys written by the rows that do not stay are rewritten, in position order, by the
    // next steps before anything reads them; their raw pooling slots are put back (see keep_raw).
    void commit_rows(const Group& g,int kept){
        if(kept>1){
            for(int r=1;r<kept;++r)check(cudaMemcpyAsync(ple_history.p+size_t((g.pos+r)%9)*wide*4,ple_staged.p+size_t(r-1)*wide*4,wide*4,
                                                         cudaMemcpyDeviceToDevice),"commit n-gram ring rows");
            std::swap(bound->bank[0].p,bound->bank[kept-1].p);
        }
        if(g.rows>2 && kept<g.rows)
            restore_raw<<<10,128>>>(reinterpret_cast<float*>(indexer.p),reinterpret_cast<const float*>(bound->kept_raw.p),index_stride(),g.pos+kept,g.rows-kept);
        for(int r=0;r<kept;++r)advance(g.ids[r]);
    }
    // Advance all committed states in causal order while presenting the
    // independent projections to each layer as a single group of known rows.
    void prefix_block(const int* tokens,int rows,bool speculative){
        pre("gather",rows,[&]{
        check(cudaEventSynchronize(prefix_uploaded),"reuse pinned prefix rows");
        for(int t=0;t<rows;++t){
            gather_ple(host_prefix[t],tokens[t],t?tokens[t-1]:prev,
                       t>1?tokens[t-2]:(t?prev:prev2));
            embed_cell(tokens[t],row(t)->residual,pos+t);
        }
        check(cudaMemcpyAsync(prompt_ple.p,host_prefix,rows*sizeof(PleUpload),cudaMemcpyHostToDevice),"stage prompt PLE");
        check(cudaEventRecord(prefix_uploaded),"protect prompt staging");});
        for(int i=0;i<40;++i){
            const auto& l=layers[i];
            if(i==1)pre("ngram",rows,[&]{
            if(batched(rows)){w=row(0);ple_rows(rows);}
            else for(int t=0;t<rows;++t){
                w=row(t);
                check(cudaMemcpyAsync(w->ple_codes,prompt_ple.p+t*sizeof(PleUpload),sizeof(PleUpload),cudaMemcpyDeviceToDevice),"use prompt PLE row");
                ple_step(pos+t);
            }});
            w=row(0);pre("hc",rows,[&]{hc(l.attn,rows);});
            if(i%4==3)pre("attention",rows,[&]{attention_projected(l,i/4,rows);});
            else pre("gdn",rows,[&]{gdn_step(l,i-i/4,rows);});
            pre("hc",rows,[&]{hc(l.ffn,rows,true);});pre("experts",rows,[&]{experts(l,rows);});
        }
        if(prefix_cache){
            check(cudaMemcpyAsync(block_residual.p,row(rows-1)->residual,wide*sizeof(float),cudaMemcpyDeviceToDevice),"keep block residual");
            last_residual=reinterpret_cast<const float*>(block_residual.p);
        }
        if(speculative)pre("seed",rows,[&]{
            // At every anchor seed NextN with the *next* known token; its
            // attention only appends KV here. No draft query or LM head needed.
            pre("s_rows",rows,[&]{
            group_norm_rows<<<dim3(4,rows),256>>>(w->residual,fp32(hnorm),w->norm,sizeof(Scratch));
            for(int t=0;t<rows;++t){
                auto& v=w[t];embed_cell(tokens[t+1],v.gates,pos+t+1);
                normalize<<<1,256>>>(v.gates,fp32(enorm),v.embedding,hidden,hidden);
                concatenate_eh<<<64,256>>>(v.embedding,v.norm,v.eh);
            }});
            pre("s_eh",rows,[&]{
                // Only the drafter's keys and values come from here: the emitted tokens cannot change.
                // The arithmetic is that of the draft step (project_eh_q8), for short blocks too: a row must
                // leave the drafter the same values however it was read, or a seeded request would depend on it.
                for(int h=0;h<4;++h){
                    auto* image=reinterpret_cast<Q8Input*>(q8_image.p);
                    pack_q8_input<<<dim3(4096/128,rows),128>>>(w->eh+h*4096,sizeof(Scratch),4096,image);
                    if(rows>=64)prompt_q8_tc<4><<<dim3((eh.n+63)/64,(rows+63)/64),256>>>(eh,image,w->residual+h*hidden,sizeof(Scratch),rows);
                    else prompt_q8_tc<1><<<dim3((eh.n+63)/64,(rows+15)/16),256>>>(eh,image,w->residual+h*hidden,sizeof(Scratch),rows);
                }});
            const auto& d=layers[40];pre("s_hc",rows,[&]{hc(d.attn,rows);});const auto* mixed_q8=prepare_q8(w->mixed,hidden,rows);
            pre("s_kv",rows,[&]{q8_project(d.k,w->ple_value,rows,mixed_q8);q8_project(d.v,w->qsa_value,rows,mixed_q8);});
            if(batched(rows))pre("s_append",rows,[&]{attention_rows(d,10,rows,true);});
            else for(int t=0;t<rows;++t){w=row(t);attention(d,10,pos+t,true,true);}
            w=row(0);
        });
        for(int t=0;t<rows;++t)advance(tokens[t]);
        check(cudaPeekAtLastError(),"native prompt block launch");
    }
    void load_draft_head(const char* file){
        // Only the proposal uses this table. The verifier always sees the
        // complete output matrix. No trained values are changed.
        std::ifstream in(file,std::ios::binary|std::ios::ate);
        const auto bytes=in.tellg();
        if(!in || bytes<=0 || bytes%sizeof(int32_t)!=0 ||
           bytes>std::streamoff(vocab*sizeof(int32_t)))throw std::runtime_error("invalid draft shortlist size");
        draft_ids.resize(size_t(bytes)/sizeof(int32_t));
        in.seekg(0);if(!in.read(reinterpret_cast<char*>(draft_ids.data()),bytes))throw std::runtime_error("short draft shortlist read");
        std::sort(draft_ids.begin(),draft_ids.end());
        if(draft_ids.front()<0 || draft_ids.back()>=vocab ||
           std::adjacent_find(draft_ids.begin(),draft_ids.end())!=draft_ids.end())throw std::runtime_error("invalid draft shortlist IDs");
        const size_t n=draft_ids.size(), code_bytes=n*hidden, scale_bytes=code_bytes/16;
        Device ids;ids.allocate(size_t(bytes));
        check(cudaMemcpy(ids.p,draft_ids.data(),size_t(bytes),cudaMemcpyHostToDevice),"upload draft shortlist IDs");
        draft_head_storage.allocate(code_bytes+scale_bytes);
        draft_head=head;draft_head.n=int(n);draft_head.codes=draft_head_storage.p;draft_head.meta=draft_head_storage.p+code_bytes;
        gather_head_rows<<<n,128>>>(head,reinterpret_cast<const int*>(ids.p),draft_head_storage.p,
                                     reinterpret_cast<uint16_t*>(draft_head_storage.p+code_bytes));
        check(cudaStreamSynchronize(cudaStreamPerThread),"gather draft shortlist");
    }
    static constexpr size_t list_bytes=8+size_t(sample_cap)*sizeof(Pick);
    static float span_of(const Sampler& s){return sample_span*std::max(1.f,s.temperature)+s.penalty();}
    // The model's token after every row of the last step. Each row is chosen with the sampler of its request;
    // a row that follows a draft is chosen as if the drafts before it were already generated.
    std::vector<int> predict_step(int rows){
        const StepScope step(stepping);
        w=row(0);
        part("p_hc",rows,[&]{hc(output_hc,rows);});
        const auto part_t0=HostClock::now();
        const size_t pitch=size_t(vocab)*sizeof(float),stride=sizeof(Scratch);
        float* const scores=logits_of(w);
        // Per row: its sampler; whether a token is drawn; how many of the best tokens can be chosen.
        Sampler* owner[step_cap]={};const Proposals* drafts_of[step_cap]={};int ordinal[step_cap]={},reach[step_cap]={};
        bool drawing[step_cap]={},exact[step_cap]={};unsigned drawn_rows=0,greedy_rows=0;
        // Sampling needs the top_k tokens after penalties, not every logit: with a top_k of at most 64 the
        // rows that can be among them are found from the bounds and only those are computed, exactly.
        // The whole row is computed only when asked for (scoring, logit dump) or when sampling reaches too far.
        const bool prunable=!full_logits && head.kind==Q8 && head.k==hidden && !std::getenv("BJN_SM75_DUMP_LOGITS");
        bool any=false;
        for(const Group& g:groups)for(int t=0;t<g.rows;++t){
            const int r=g.first+t;Sampler* s=g.sampler;
            owner[r]=s;drafts_of[r]=g.proposals;ordinal[r]=t;
            drawing[r]=s && s->active();
            reach[r]=drawing[r]?int(std::min<size_t>(s->reach(size_t(head.n)),1u<<20)):1;
            exact[r]=prunable && reach[r]<=64;any|=exact[r];
            if(drawing[r])drawn_rows|=1u<<r;else if(exact[r])greedy_rows|=1u<<r;
        }
        auto penalty=[&](int r){return drawing[r]?owner[r]->penalty():0.f;};
        // Cutting `span` below the best logit needs the host's check, which exists for top_p below 1.
        auto span=[&](int r){const Sampler& s=*owner[r];return s.temperature>0 && s.top_p<1?sample_span*std::max(1.f,s.temperature):INFINITY;};
        if(any){
            const auto* image=prepare_q8(w->mixed,hidden,rows);
            auto* side=reinterpret_cast<HeadSide*>(head_side_values.p);
            auto* upper=reinterpret_cast<float*>(head_upper.p);
            auto* threshold=reinterpret_cast<float*>(head_state.p);auto* counter=reinterpret_cast<int*>(head_state.p+head_counter);
            const auto* plane=reinterpret_cast<const uint2*>(head_plane.p);
            auto* values=reinterpret_cast<float*>(head_reach.p);
            head_side<<<rows,64>>>(image,side);
            STEP_ROWS(rows,head_bounds<R><<<(head.n+3)/4,128>>>(head,plane,image,side,scores,upper,pitch));
            for(int t=0;t<rows;++t){
                if(!exact[t]){set_value<<<1,1>>>(threshold+t,INFINITY);continue;}
                pick<false><<<256,256>>>(scores+size_t(t)*vocab,nullptr,w[t].picks,head.n);
                if(drawing[t]){
                    // `reach` rows computed exactly: the reach-th largest logit is at least their smallest value L,
                    // so after a penalty of at most `penalty` every token that can be chosen has a logit >= L-penalty.
                    head_top_exact<<<(reach[t]+7)/8,256>>>(head,image+t,w[t].picks,reach[t],values+t*64);
                    reach_threshold<<<1,32>>>(values+t*64,reach[t],span(t),penalty(t),threshold+t);
                } else pick<true><<<1,256>>>(nullptr,w[t].picks,w[t].picks+256,256);
            }
            if(greedy_rows)head_threshold<<<rows,32>>>(head,image,w->picks+256,stride,threshold,greedy_rows);
            STEP_ROWS(rows,head_survivors<R><<<(head.n+255)/256,256>>>(head,image,upper,threshold,scores,pitch,counter));
        }
        for(int t=0;t<rows;++t)if(!exact[t]){w=row(t);matrix(head,w->mixed,scores+size_t(t)*vocab,1);}
        w=row(0);
        for(int t=0;t<rows;++t){pick<false><<<256,256>>>(scores+size_t(t)*vocab,nullptr,w[t].picks,head.n);
            pick<true><<<1,256>>>(nullptr,w[t].picks,w[t].picks+256,256);}
        for(int t=0;t<rows;++t){
            if(!drawing[t])continue;
            uint8_t* list=sample_lists.p+t*list_bytes;
            if(exact[t]){
                // The same argument on the exact logits (w[t].picks holds their group maxima): the candidates.
                check(cudaMemsetAsync(list,0,8),"reset sampling candidates");
                sample_bound<<<1,256>>>(w[t].picks,w[t].picks+256,reach[t],span(t),penalty(t),w[t].picks+257,reinterpret_cast<float*>(list+4));
                near_best<<<(head.n+255)/256,256>>>(scores+size_t(t)*vocab,w[t].picks+257,0.f,reinterpret_cast<int*>(list),sample_cap,head.n);
            } else gather_near(scores+size_t(t)*vocab,w[t].picks+256,list,span_of(*owner[t]),head.n);
        }
        auto* device_rows=reinterpret_cast<RowRead*>(row_reads.p);
        collect_rows<<<rows,64>>>(w->picks+256,stride,sample_lists.p,list_bytes,device_rows,drawn_rows);
        if(step_parts){check(cudaStreamSynchronize(cudaStreamPerThread),"part");part_ms["p_head+pick+gather"][rows]+=std::chrono::duration<double,std::milli>(HostClock::now()-part_t0).count();}
        const auto part_t1=HostClock::now();
        RowRead read[step_cap];
        check(cudaMemcpy(read,device_rows,rows*sizeof(RowRead),cudaMemcpyDeviceToHost),"next tokens");
        std::vector<int> ids(rows,-1);
        for(int t=0;t<rows;++t){
            const Pick& top=read[t].top;
            if(top.id<0||top.id>=head.n||!std::isfinite(top.score))throw std::runtime_error("invalid logits");
            ids[t]=top.id;
        }
        for(const Group& g:groups){
            if(!g.sampler || !g.sampler->active())continue;
            Sampler& s=*g.sampler;const Proposals* p=g.proposals;
            const auto mark=s.mark();
            for(int t=0;t<g.rows;++t){
                const int r=g.first+t;
                if(t && p)s.hold(p->ids[t-1]);
                ids[r]=draw(s,p,t,read[r],r,exact[r]);
            }
            if(p)for(int t=g.rows-1;t>0;--t)s.release(p->ids[t-1]);
            s.restore(mark);
        }
        if(step_parts)part_ms["p_readback+draw"][rows]+=std::chrono::duration<double,std::milli>(HostClock::now()-part_t1).count();
        return ids;
    }
    // The drafter's token for the row in w (one row, the conversation in use), as draft `slot` of p.
    // Greedy requests take its most probable token; when sampling it is drawn from the drafter's distribution.
    int propose(Proposals& p,int slot){
        const StepScope step(stepping);
        const bool shortlist=!draft_ids.empty();
        const Matrix output=shortlist?draft_head:head;
        part("d_hc",1,[&]{hc(mtp_hc,1);});
        const auto part_t0=HostClock::now();
        float* scores=logits_of(w);
        matrix(output,w->mixed,scores,1);
        // The shortlist rows, then the rows of this conversation's own tokens.
        const int extra_n=shortlist && draft_context?sync_extra():0;
        if(extra_n){
            Matrix more=draft_head;more.n=extra_n;more.codes=draft_extra.p;more.meta=draft_extra.p+size_t(extra_cap)*hidden;
            matrix(more,w->mixed,scores+output.n,1);
        }
        const int width=output.n+extra_n;
        auto token_of=[&](int i){return !shortlist?i:i<output.n?draft_ids[i]:extra[i-output.n];};
        pick<false><<<256,256>>>(scores,nullptr,w->picks,width);
        pick<true><<<1,256>>>(nullptr,w->picks,w->picks+256,256);
        p.drawn[slot]=false;
        const bool drafting=spec_sampling && sampler && sampler->temperature>0;
        if(drafting && sampler->forced())return Sampler::end_think;   // the reasoning is being closed
        if(drafting){
            // The drafter's candidates, in one read; the proposal is drawn from them on the host.
            uint8_t* list=sample_lists.p+step_cap*list_bytes;
            gather_near(scores,w->picks+256,list,span_of(*sampler),width);
            struct {int count,unused;Scored first[64];} read{};
            check(cudaMemcpy(&read,list,sizeof read,cudaMemcpyDeviceToHost),"draft candidates");
            if(read.count>=1 && read.count<=sample_cap){
                auto& qt=p.tokens[slot];auto& qp=p.probs[slot];
                qt.assign(read.first,read.first+std::min(read.count,64));
                if(read.count>64){qt.resize(read.count);
                    check(cudaMemcpy(qt.data()+64,list+8+64*sizeof(Scored),(read.count-64)*sizeof(Scored),cudaMemcpyDeviceToHost),"draft candidates");}
                for(auto& c:qt)c.id=token_of(c.id);
                sampler->penalize(qt);
                const int drawn=sampler->propose(qt,qp);
                p.drawn[slot]=true;p.confidence=float(qp[0]);
                return drawn;
            }
        }
        const bool rated=drafts>1 && draft_min>0;
        if(rated)confidence<<<1,1024>>>(scores,w->picks+256,w->picks+257,width);
        if(step_parts){check(cudaStreamSynchronize(cudaStreamPerThread),"part");part_ms["d_head+pick"][1]+=std::chrono::duration<double,std::milli>(HostClock::now()-part_t0).count();}
        Pick two[2]{};
        check(cudaMemcpy(two,w->picks+256,rated?sizeof two:sizeof(Pick),cudaMemcpyDeviceToHost),"draft token");
        if(two[0].id<0||two[0].id>=width||!std::isfinite(two[0].score))throw std::runtime_error("invalid logits");
        if(rated)p.confidence=two[1].score;
        return token_of(two[0].id);
    }
    std::vector<Scored> candidates;std::vector<float> all_logits;
    static_assert(sizeof(Scored)==sizeof(Pick));
    void gather_near(const float* logits,const Pick* top,uint8_t* list,float span,int n){
        check(cudaMemsetAsync(list,0,8),"reset sampling candidates");
        near_best<<<(n+255)/256,256>>>(logits,top,span,reinterpret_cast<int*>(list),sample_cap,n);
    }
    // The device lists every logit that can be chosen; the choice is made on the host. Row r of the step, the
    // t-th of its request: a row that follows a drawn draft judges it, any other row draws its own token.
    int draw(Sampler& s,const Proposals* p,int t,const RowRead& read,int r,bool exact){
        if(s.forced())return s.force();
        auto choose=[&]{
            return p && t<p->n && p->drawn[t]?s.verify(candidates,p->ids[t],p->tokens[t],p->probs[t]):s.draw(candidates);
        };
        const int n=head.n;
        float* logits=logits_of(row(r));const uint8_t* list=sample_lists.p+r*list_bytes;
        auto fetch=[&](int count){
            candidates.resize(count);
            std::memcpy(candidates.data(),read.first,size_t(std::min(count,64))*sizeof(Scored));
            if(count>64)check(cudaMemcpy(candidates.data()+64,list+8+64*sizeof(Scored),size_t(count-64)*sizeof(Scored),cudaMemcpyDeviceToHost),"sampling candidates");
        };
        auto whole=[&]{
            ++s.wide;all_logits.resize(n);candidates.resize(n);
            check(cudaMemcpy(all_logits.data(),logits,size_t(n)*sizeof(float),cudaMemcpyDeviceToHost),"all logits");
            s.penalize(all_logits.data(),n);
            for(int i=0;i<n;++i)candidates[i]=Scored{all_logits[i],i};
            return choose();
        };
        if(exact){
            // The list holds every token that can be chosen, with its exact logit.
            if(read.count>=1 && read.count<=sample_cap){
                fetch(read.count);
                s.penalize(candidates);
                if(s.complete(candidates,read.bound,size_t(n)))return choose();
            }
            // Too many rows tie near the threshold: compute this row in full and choose from all of it.
            const StepScope step(stepping);
            Scratch* const first=w;w=row(r);matrix(head,w->mixed,logits,1);w=first;
            return whole();
        }
        const float first_span=span_of(s);
        for(float span=first_span;span<400.f;span*=2){
            int count=read.count;
            if(span!=first_span){
                uint8_t* again=sample_lists.p+r*list_bytes;
                gather_near(logits,row(r)->picks+256,again,span,n);
                check(cudaMemcpy(&count,again,sizeof count,cudaMemcpyDeviceToHost),"sampling candidate count");
            }
            if(count<1)throw std::runtime_error("invalid logits");
            if(count>sample_cap)break;
            if(span==first_span)fetch(count);
            else{candidates.resize(count);
                check(cudaMemcpy(candidates.data(),list+8,count*sizeof(Scored),cudaMemcpyDeviceToHost),"sampling candidates");}
            s.penalize(candidates);
            // Tokens outside the list are below best-span even before their penalty. A peaked row or a
            // penalty can leave too few above that bound: look further down, then at every logit.
            if(s.complete(candidates,read.top.score-span,size_t(n)))return choose();
        }
        return whole();
    }
public:
    Session(const std::filesystem::path& mp,const std::filesystem::path& ep,const std::filesystem::path& index,int ctx)
        :weights(mp,ep,index),capacity(ctx){
        // Above 8192 the argument is the pool shared by all conversations; one conversation is limited to the model's 1,048,576.
        if(ctx<16384||ctx>2097152 || ctx%64)throw std::invalid_argument("context must be a multiple of 64 from 16384 to 2097152");
        auto at=[&](const std::string& s){return weights.at(s);};
        emb=at("token_embd.weight");head=at("output.weight");
        if(const char* shortlist=std::getenv("BJN_SM75_DRAFT_VOCAB"))load_draft_head(shortlist);
        output_hc={at("output_hc_norm.weight"),at("output_hc_down.weight"),at("output_hc_up.weight")};
        for(int i=0;i<41;++i){auto& l=layers[i];const std::string p="blk."+std::to_string(i)+".";
            auto m=[&](const std::string& n){return at(p+n+".weight");};
            auto h=[&](std::string n){return HcWeights{m(n+"norm"),m(n+"down_inject"),m(n+"up")};};
            l.attn=h("hc_attn_");l.ffn=h("hc_ffn_");l.sg=m("ffn_gate_shexp");l.su=m("ffn_up_shexp");l.sd=m("ffn_down_shexp");
            l.router=m("ffn_gate_inp");l.control=m("ffn_gate_inp_shexp");
            if(i<40){l.gate=weights.routed[i][0];l.up=weights.routed[i][1];l.down=weights.routed[i][2];}
            else{l.gate=m("ffn_gate_exps");l.up=m("ffn_up_exps");l.down=m("ffn_down_exps");
                eh=m("nextn.eh_proj");hnorm=m("nextn.hnorm");enorm=m("nextn.enorm");
                mtp_hc={m("nextn.hc_head_norm"),m("nextn.hc_head_down"),m("nextn.hc_head_up")};}
            if(i%4==3 || i==40){l.q=m("attn_q");l.k=m("attn_k");l.v=m("attn_v");l.qn=m("attn_q_norm");l.kn=m("attn_k_norm");l.out=m("attn_output");
                l.ik=m("indexer.k_proj");l.iq=m("indexer.q_proj");l.ikn=m("indexer.k_norm");l.iqn=m("indexer.q_norm");}
            else{l.qkvz=m("attn_qkv_gate");l.ab=m("ssm_beta_alpha");l.dt=at(p+"ssm_dt.bias");l.a=at(p+"ssm_a");l.conv=m("ssm_conv1d");l.norm=m("ssm_norm");l.out=m("ssm_out");}
        }
        ple={at("blk.1.ple_key.weight"),at("blk.1.ple_value.weight"),at("blk.1.ple_norm_key.weight"),at("blk.1.ple_norm_query.weight"),at("blk.1.ple_norm_conv.weight"),at("blk.1.ple_conv1d.weight"),at("per_layer_token_embd.weight")};
        {
            const size_t codes=size_t(ple.table.k)*ple.table.n;
            weights.maps.prefault(ple.table.codes,codes);
            weights.maps.prefault(ple.table.meta,codes/16);
        }
        if(eh.kind!=Q8 || eh.k!=4096 || head.kind!=Q8)throw std::runtime_error("unexpected tensor types: the head and the drafter input are Q8 in the supported checkpoint");
        for(int i=0;i<40;++i)if(i%4!=3){const auto& l=layers[i];
            if(l.qkvz.kind!=Q8 || l.ab.kind!=Q8 || l.out.kind!=Q8 || l.qkvz.n%4 || l.ab.k!=l.qkvz.k)throw std::runtime_error("unexpected tensor types: the recurrent blocks are Q8 in the supported checkpoint");}
        const int max_rows=block_capacity;
        work.allocate((std::max(logit_rows_held,max_rows)+projection_tile)*sizeof(Scratch));w=reinterpret_cast<Scratch*>(work.p);
        cache.allocate(11*size_t(capacity)*cell_bytes);
        // One lane per conversation that can run at the same time.
        if(drafts<1 || drafts>step_rows-1)throw std::invalid_argument("BJN_SM75_DRAFTS must be 1..3");
        const int lane_total=std::getenv("BJN_SM75_LANES")?std::atoi(std::getenv("BJN_SM75_LANES")):4;
        if(lane_total<1 || lane_total>16)throw std::invalid_argument("BJN_SM75_LANES must be 1..16");
        for(int i=0;i<lane_total;++i){
            lanes.emplace_back(new Lane);Lane& lane=*lanes.back();
            for(int r=0;r<=drafts;++r)lane.bank[r].allocate(30*sizeof(GdnState));
            lane.indexer.allocate(11*index_stride()*4);lane.ple_history.allocate(9*wide*4);lane.ple_staged.allocate(size_t(drafts)*wide*4);
            lane.kept.allocate(wide*4);lane.block.allocate(wide*4);lane.kept_raw.allocate(11*2048);
            if(draft_context && !draft_ids.empty())lane.extra.allocate(size_t(extra_cap)*(hidden+2*(hidden/32)));
        }
        in_shortlist.assign(vocab,0);in_extra.assign(vocab,0);for(int id:draft_ids)in_shortlist[id]=1;
        if(draft_context && !draft_ids.empty())extra_ids.allocate(size_t(extra_cap)*4);
        bind(*lanes[0]);
        pool_keys.allocate(11*size_t(capacity/4)*128*sizeof(__half));
        check(cudaEventCreateWithFlags(&staging_done,cudaEventDisableTiming),"PLE staging event");
        check(cudaMallocHost(&host_rows,step_cap*sizeof(PleUpload)),"pinned PLE row buffer");
        step_ple.allocate(step_cap*sizeof(PleUpload));
        q8_image.allocate(std::max(step_cap,max_rows)*sizeof(Q8Input));
        routed_image.allocate(2*std::max(step_cap,max_rows)*sizeof(Q8Input));
        prompt_plan.allocate(sizeof(PromptExpertPlan));expert_runs.allocate(sizeof(ExpertRuns));
        prompt_ple.allocate(max_rows*sizeof(PleUpload));
        check(cudaMallocHost(&host_prefix,max_rows*sizeof(PleUpload)),"pinned prompt staging");
        check(cudaEventCreateWithFlags(&prefix_uploaded,cudaEventDisableTiming),"prompt upload event");
        blas_check(cublasCreate(&blas),"create prefix BLAS");
        blas_check(cublasSetStream(blas,cudaStreamPerThread),"attach prefix BLAS");
        check(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking),"side stream");
        check(cudaEventCreateWithFlags(&mixed_ready,cudaEventDisableTiming),"side event");
        check(cudaEventCreateWithFlags(&shared_done,cudaEventDisableTiming),"side event");
        sample_lists.allocate((step_cap+1)*list_bytes);row_reads.allocate(step_cap*sizeof(RowRead));
        logit_rows.allocate(logit_rows_held*size_t(vocab)*sizeof(float));
        // 4-bit plane of the head for the bounds of the exact arg-max.
        head_plane.allocate(size_t(head.n)*(hidden/16)*sizeof(uint2));head_upper.allocate(step_cap*size_t(head.n)*sizeof(float));
        head_side_values.allocate(sizeof(HeadSide));head_state.allocate(head_counter+16);head_reach.allocate(step_cap*64*sizeof(float));
        check(cudaMemset(head_state.p,0,head_counter+16),"head state");
        head_nibbles<<<(size_t(head.n)*(hidden/16)+255)/256,256>>>(head,reinterpret_cast<uint2*>(head_plane.p));
        check(cudaStreamSynchronize(cudaStreamPerThread),"prepare head prepass plane");
        attention_parts.allocate(size_t(attention_chunk)*heads*tile_cap*sizeof(AttentionPartial));
        pool_score.allocate(size_t(score_chunk)*(capacity/4+1)*sizeof(float));
        open_sessions(index);
        reset();
    }
    ~Session(){close_sessions();cudaDeviceSynchronize();if(blas)cublasDestroy(blas);if(host_prefix)cudaFreeHost(host_prefix);if(prefix_uploaded)cudaEventDestroy(prefix_uploaded);if(host_rows)cudaFreeHost(host_rows);if(staging_done)cudaEventDestroy(staging_done);}
    void reset(){clear_extra();mirrored=0;history.clear();nextn_valid=true;last_residual=nullptr;for(auto& c:checkpoints)c->position=-1;
        ple_wait_time={};ple_gather_time={};pos=0;prev=prev2=248044;check(cudaMemset(committed_state(),0,30*sizeof(GdnState)),"reset recurrent state");}
    void advance(int token){prev2=prev;prev=token;++pos;if(prefix_cache)history.push_back(token);note_token(token);}
    // ---- Prefix cache for multi-turn use. KV, pooled keys and PLE history are
    // indexed by position; the recurrent state is not, so it is snapshotted at
    // block ends, at the end of each prompt and where two requests diverge.
    static constexpr int milestone_ids=131072;
    void checkpoint(const float* residual,bool milestone=false){
        if(!prefix_cache || pos<1 || !residual)return;
        Checkpoint* slot=nullptr;int recent=0;
        for(auto& c:checkpoints){
            if(c->position==pos){c->stamp=++ticks;c->milestone=c->milestone || milestone;return;}
            if(c->position<0)slot=c.get();
            else recent+=!c->milestone;
        }
        if(!slot && (milestone || recent<checkpoint_slots)){
            checkpoints.emplace_back(new Checkpoint);slot=checkpoints.back().get();
            slot->state.allocate(30*sizeof(GdnState));slot->ring.allocate(9*wide*4);
            slot->raw.allocate(11*512*4);slot->residual.allocate(wide*4);
        }
        // The least recently used of those that are not milestones.
        if(!slot)for(auto& c:checkpoints)if(!c->milestone && (!slot || c->stamp<slot->stamp))slot=c.get();
        slot->milestone=milestone;
        slot->position=pos;slot->stamp=++ticks;
        check(cudaMemcpyAsync(slot->state.p,committed_state(),30*sizeof(GdnState),cudaMemcpyDeviceToHost),"checkpoint recurrence");
        check(cudaMemcpyAsync(slot->ring.p,ple_history.p,9*wide*4,cudaMemcpyDeviceToHost),"checkpoint PLE history");
        for(int i=0;i<11;++i)check(cudaMemcpyAsync(slot->raw.p+i*2048,raw_slots(i),2048,cudaMemcpyDeviceToHost),"checkpoint pool slots");
        check(cudaMemcpyAsync(slot->residual.p,residual,wide*4,cudaMemcpyDeviceToHost),"checkpoint hidden state");
    }
    uint8_t* raw_slots(int layer)const{return indexer.p+size_t(layer)*index_stride()*4;}
#include "conversations.inc"
    // Where reading starts for this prompt: the live state, a checkpoint, or the beginning.
    int locate(const std::vector<int>& prompt,bool speculative,int& mark){
        ple_wait_time={};ple_gather_time={};
        const int last=int(prompt.size())-1;
        int common=0,start=0;const float* source=nullptr;
        if(prefix_cache && (!speculative || nextn_valid)){
            const int limit=std::min(int(history.size()),int(prompt.size()));
            while(common<limit && history[common]==prompt[common])++common;
            Checkpoint* from=nullptr;
            if(common>0 && common==int(history.size()) && common<=last){start=common;source=last_residual;}
            else for(auto& c:checkpoints)if(c->position>start && c->position<=std::min(common,last)){start=c->position;from=c.get();}
            if(from){
                from->stamp=++ticks;
                check(cudaMemcpyAsync(committed_state(),from->state.p,30*sizeof(GdnState),cudaMemcpyHostToDevice),"restore recurrence");
                check(cudaMemcpyAsync(ple_history.p,from->ring.p,9*wide*4,cudaMemcpyHostToDevice),"restore PLE history");
                for(int i=0;i<11;++i)check(cudaMemcpyAsync(raw_slots(i),from->raw.p+i*2048,2048,cudaMemcpyHostToDevice),"restore pool slots");
                history.resize(start);pos=start;
                prev=history[start-1];prev2=start>1?history[start-2]:248044;
                check(cudaMemcpyAsync(kept_residual.p,from->residual.p,wide*4,cudaMemcpyHostToDevice),"restore hidden state");
                source=reinterpret_cast<const float*>(kept_residual.p);
            }
        }
        // A short common prefix (a shared BOS) is not worth a different block alignment.
        // No usable snapshot: read the prompt from the start, but if it shares a
        // long prefix with the previous request still cut a checkpoint where they
        // part, so the next request over the same prefix resumes there.
        if(start<min_reuse || !source){start=0;if(common<min_reuse)common=0;reset();}
        else {
            for(auto& c:checkpoints)if(c->position>start)c->position=-1;
            // The drafter's conversation tokens are those of this prompt, in its order: what the session
            // generated before and this prompt no longer holds must not reach a seeded draw.
            clear_extra();for(int i=0;i<start;++i)note_token(prompt[i]);
            // NextN keys of the last cached position depend on the token that follows it.
            if(speculative){stage_images(start,start+1);draft_from(source,prompt[start],start-1,spare_row);}
            last_residual=source;
        }
        // KV beyond the resume point is rewritten, and the NextN cell of the last
        // cached position is only written now, after it may have been copied to host.
        mirrored=std::min(mirrored,std::max(0,start-2));
        if(!speculative)nextn_valid=false;
        reused_tokens=start;
        mark=common>start?common:-1;
        return start;
    }
    int reused()const{return reused_tokens;}
    // ---- Requests as resumable jobs: several conversations advance in turns.
    void admit(Job& j){
        std::string name=j.name;bool fresh=false;
        if(j.routed){
            name=owner_of(j.prompt,&j.elsewhere);
            if(name.empty()){name=next_auto();fresh=true;}
            else j.elsewhere=0;
        }
        select(name,wanted(j));
        if(fresh)++auto_counter;
        j.name=name;
        j.conv=current;
        current->busy=true;current->asked=&j.prompt;
        j.blocked=false;j.since=HostClock::now();
        j.queued_ms=std::chrono::duration<double,std::milli>(j.since-j.arrived).count();
    }
    // ---- Requests that hold more context than the pool has: they take turns in VRAM.
    // A running request leaves VRAM (its conversation goes to host memory, as an idle one would) and comes
    // back later where it stopped. Its answer does not change.
    void suspend(Job& j){
        Conversation& c=*j.conv;
        if(current!=&c){if(current)unload();load(c);}
        park();leave(c);
        j.suspended=true;++j.suspensions;j.since=HostClock::now();
        std::cerr<<"session name="<<c.name<<" suspended ids="<<c.pos<<'\n';
    }
    // What a request asks a region for: its prompt; the region grows while it generates (decode). Without
    // the prefix cache a request cannot leave VRAM and come back, so it takes all it may need at once.
    int wanted(const Job& j)const{return int(j.prompt.size())+(prefix_cache?0:j.limit);}
    // The region a request needs now: `need` is what its last refused admission asked for.
    int region_of(const Job& j)const{return j.conv?region_for(std::max(wanted(j),j.conv->pos)):std::max(j.need,region_for(wanted(j)));}
    int refused_size()const{return asked_size;}
    // False while there is no lane or no room for it.
    bool readmit(Job& j){
        Conversation& c=*j.conv;
        if(current)unload();
        if(!lane_available())return false;
        const auto start=HostClock::now();
        try {ensure_region(c,region_of(j));} catch(const NoRoom&){return false;}
        enter(c);
        // The drafter's cell of the last position is written by the next cycle: the host copy does not have it.
        mirrored=std::max(0,std::min(mirrored,pos-2));
        j.suspended=false;j.since=HostClock::now();
        drain();
        std::cerr<<"session name="<<c.name<<" resumed lane="<<c.slot<<" offset="<<c.offset<<" reserved="<<c.reserved<<" ids="<<pos<<" ms="<<1e3*since(start)<<'\n';
        return true;
    }
    // `head` has waited for context: the running requests that have been in VRAM for at least `turn_s`
    // leave it, the one that entered first before the others, until head fits. Nothing happens unless
    // that makes the room.
    bool make_room(const Job& head,const std::vector<Job*>& admitted,double turn_s){
        if(!prefix_cache)return false;
        if(current)unload();
        const int need=region_of(head);
        int available=capacity-pinned();bool lane=lane_available();
        std::vector<Job*> had;
        for(Job* j:admitted)if(!j->suspended && since(j->since)>=turn_s)had.push_back(j);
        std::sort(had.begin(),had.end(),[](const Job* a,const Job* b){return a->since<b->since;});
        std::vector<Job*> out;
        for(Job* j:had){
            if(available>=need && lane)break;
            out.push_back(j);available+=j->conv->reserved;lane=true;
        }
        if(out.empty() || available<need || !lane)return false;
        for(Job* j:out)suspend(*j);
        return true;
    }
    void resume(Job& j){
        if(!j.conv || current==j.conv)return;
        if(current)unload();
        load(*j.conv);
    }
    void finish(Job& j){
        if(!j.conv)return;
        Conversation& c=*j.conv;
        c.busy=false;c.asked=nullptr;c.used=HostClock::now();
        // The region goes back to what the conversation holds now.
        if(c.offset>=0){
            c.reserved=std::min(c.reserved,region_for(current==&c?pos:c.pos));
            if(current==&c)room=c.reserved;
        }
    }
    size_t lane_count()const{return lanes.size();}
    static double ms_since(HostClock::time_point t){return std::chrono::duration<double,std::milli>(HostClock::now()-t).count();}
    const bool phases=std::getenv("BJN_SM75_PHASES")!=nullptr;
    void phase(Job& j,int which,HostClock::time_point since){
        if(!phases)return;
        check(cudaDeviceSynchronize(),"drain phase");
        j.phase_ms[which]+=std::chrono::duration<double,std::milli>(HostClock::now()-since).count();
    }
    // Make the job's conversation the one in use, with the job's images and sampler.
    void use(Job& j){
        resume(j);
        job_images=j.images.get();
        if(j.images)rope_map={reinterpret_cast<const int*>(j.images->table.p),j.images->cells,j.images->shift};
        else rope_map={nullptr,0,0};
        sampler=&j.sampler;
    }
    // True when the token ends the request.
    static bool emit(Job& j,int id){
        std::cout<<j.tag<<"TOKEN "<<id<<'\n';++j.count;j.sampler.emitted(id);
        return j.count>=j.limit || id==248046 || id==248044;
    }
    // One quantum of a request that is reading its prompt: a piece of it, then the first token.
    // `pieces`: a request is generating and must not wait for a whole block, so prompt blocks are cut into
    // 256-row pieces (the same SGEMM chunks as the whole block). Pieces read slower than whole blocks: with
    // few rows an expert's weights are read for fewer tokens at a time.
    void read(Job& j,bool pieces){
        use(j);
        if(j.phase==Job::Fresh){
            // Generation starts inside the reasoning when the last think marker of the prompt is <think>.
            for(auto it=j.prompt.rbegin();it!=j.prompt.rend();++it)if(*it==248068 || *it==248069){j.sampler.reasoning=*it==248068;break;}
            if(const char* fail=std::getenv("BJN_SM75_TEST_FAIL"))if(j.name==fail)throw std::runtime_error("requested test failure");
            const auto p0=HostClock::now();
            int mark=-1;const int start=locate(j.prompt,j.speculative,mark);
            j.reused=start;j.reading=plan(int(j.prompt.size())-1,start,mark);j.phase=Job::Read;
            phase(j,0,p0);
        }
        Reading& r=j.reading;
        if(r.at<r.plan.size()){
            const auto p0=HostClock::now();
            int units=0;
            do read_unit(r,j.prompt,j.speculative,pieces?attention_chunk:1<<30);
            while(r.at<r.plan.size() && r.plan[r.at].kind!='B' && ++units<32);
            phase(j,1,p0);
            if(r.at<r.plan.size())return;
        }
        auto p0=HostClock::now();
        if(r.i>0){checkpoint(last_residual);phase(j,3,p0);p0=HostClock::now();}
        j.next=first_token(j.prompt,false);j.phase=Job::Decode;
        phase(j,2,p0);
        j.done=emit(j,j.next);std::cout.flush();
    }
    // The rows a generating request gives to the next step: its last token and, when it drafts, the tokens
    // the drafter expects after it. The first draft comes from the model's last hidden state, the others from
    // the drafter's own output. No more drafts than tokens left to emit after the anchor, nor than the context
    // has room for. A request drafts the same way alone and in company: what it draws must not depend on that.
    Group draft_cycle(Job& j){
        int ids[step_rows]={j.next};
        Proposals& p=j.proposals;p.n=0;
        if(!j.speculative)return here(ids,1);
        if(j.limit-j.count==1){
            // No draft for the last token of the budget, but the drafter still gets its cell of the last
            // position: the next turn resumes from this state and rewrites only the cell after it.
            draft_from(last_residual,j.next,pos-1,spare_row);
            return here(ids,1);
        }
        const auto t0=HostClock::now();
        const int most=std::max(1,std::min({drafts,j.limit-j.count-1,room-pos-1}));
        p.ids[0]=draft_from(last_residual,j.next,pos-1,draft_row(0),&p,0);p.n=1;
        if(most>1 && p.confidence>=draft_min){
            // The chained drafts write cells of the draft layer that the kept rows rewrite later.
            auto* raw=reinterpret_cast<float*>(raw_slots(10));auto* kept_slots=reinterpret_cast<float*>(bound->kept_raw.p)+10*512;
            keep_raw<<<1,512>>>(raw,kept_slots,0);
            int chained=0;
            while(p.n<most && p.confidence>=draft_min){
                const int next=draft_from(row(draft_row(p.n-1))->residual,p.ids[p.n-1],pos-1+p.n,draft_row(p.n),&p,p.n);++chained;
                if(p.confidence<draft_min)break;
                p.ids[p.n++]=next;
            }
            restore_raw<<<1,128>>>(raw,kept_slots,0,pos,chained);
        }
        std::copy(p.ids,p.ids+p.n,ids+1);
        j.draft_time+=HostClock::now()-t0;
        return here(ids,p.n+1,&p);
    }
    // After the step: the request keeps its anchor and each draft for as long as the model chose it, and
    // emits them with the model's token after the last kept row.
    void settle(Job& j,const Group& g,const std::vector<int>& ids,HostClock::duration spent){
        use(j);
        const Proposals& p=j.proposals;const int n=g.rows-1;
        // A draft that ends the turn is not kept as a row: it is emitted as the model's token after the last
        // kept row, exactly as when no draft proposed it. The state a turn leaves behind (and so where the
        // next turn resumes and how its new part is cut into blocks) then does not depend on the drafter.
        int kept=1;
        while(kept<=n && ids[g.first+kept-1]==p.ids[kept-1] && p.ids[kept-1]!=248046 && p.ids[kept-1]!=248044)++kept;
        commit_rows(g,kept);
        last_residual=row(g.first+kept-1)->residual;
        if(n){++j.attempts;j.accepts+=kept>1;j.drafted+=n;j.kept+=kept-1;j.verify_time+=spent;}
        // The drafter's cells of the kept rows are rewritten with the model's hidden states (the chained
        // drafts wrote them from its own), even when the request ends here: a following request may resume
        // from this state.
        bool done=false;
        for(int k=1;k<kept;++k){
            done=done || emit(j,p.ids[k-1]);
            draft_from(row(g.first+k-1)->residual,p.ids[k-1],pos-kept+k-1,spare_row);
        }
        j.next=ids[g.first+kept-1];
        j.done=done || emit(j,j.next);
    }
    // The requests whose rows are in the step being prepared or run: if it fails, their state is undefined.
    std::vector<Job*> in_step;
    static constexpr int grow_margin=64;   // IDs left in a region when it is made larger
    // Decode cycles of all the requests that are generating, for `budget_ms` (at least one cycle): every
    // cycle is one step with the rows of all of them. Requests that end are marked done.
    void decode(const std::vector<Job*>& jobs,double budget_ms){
        const auto began=HostClock::now();
        std::vector<Job*>& owners=in_step;
        for(;;){
            // A request about to fill its region gets one more segment, before any row of the step is laid
            // out: regions may move. If the running requests hold the rest of the pool, it leaves VRAM and
            // waits for its turn.
            for(Job* j:jobs){
                if(j->done || j->suspended)continue;
                Conversation& c=*j->conv;
                if((current==&c?room-pos:c.reserved-c.pos)>=grow_margin || c.reserved>=largest_region())continue;
                owners.assign(1,j);use(*j);
                try {grow();}
                catch(const NoRoom&){if(!prefix_cache)throw;suspend(*j);}
                owners.clear();
            }
            if(std::all_of(jobs.begin(),jobs.end(),[](const Job* j){return j->done || j->suspended;}))return;
            int rows=0;groups.clear();owners.clear();
            auto step=[&]{
                const auto t0=HostClock::now();
                const std::vector<int> ids=predict_step(forward_step());
                const auto spent=HostClock::now()-t0;
                // Backwards: the conversation left in use is the first one the next cycle drafts for.
                for(size_t k=groups.size();k--;){settle(*owners[k],groups[k],ids,spent);owners.pop_back();}
                std::cout.flush();
                rows=0;groups.clear();owners.clear();
            };
            for(Job* j:jobs){
                if(j->done || j->suspended)continue;
                if(rows+1+drafts>step_cap)step();   // more lanes than a step holds: the rest in a second step
                owners.push_back(j);use(*j);
                groups.push_back(draft_cycle(*j));rows+=groups.back().rows;
            }
            step();
            if(ms_since(began)>=budget_ms)return;
        }
    }
    // One row of the conversation in use as a step of its own: a prompt token, or the last one with the
    // model's token after it.
    int step(int token,bool output){
        groups.assign(1,here(&token,1));forward_step();
        advance(token);last_residual=row(0)->residual;return output?predict_step(1)[0]:-1;
    }
    // The drafter on one row of the conversation in use (work row `at`): it reads the model's hidden state of
    // `position` and the token that follows it, and leaves its cell of that position. With `p`: its token
    // for what comes next, as draft `slot` of p.
    int draft_from(const float* hidden_state,int token,int position,int at,Proposals* p=nullptr,int slot=0){
        const StepScope step(stepping);
        const auto eh_t0=HostClock::now();
        w=row(at);embed_cell(token,w->residual,position+1);
        normalize<<<1,256>>>(w->residual,fp32(enorm),w->embedding,hidden,hidden);
        group_norm<<<4,256>>>(hidden_state,fp32(hnorm),w->norm);
        {   // Same values as the block read gives a row (pack_q8_input + prompt_q8_tc).
            auto* image=reinterpret_cast<Q8Input*>(q8_image.p);
            concatenate_eh_q8<<<dim3(4096/128,4),128>>>(w->embedding,w->norm,image);
            project_eh_q8<<<(eh.n+3)/4,128>>>(eh,image,w->residual);
        }
        if(step_parts){check(cudaStreamSynchronize(cudaStreamPerThread),"part");part_ms["d_eh"][1]+=std::chrono::duration<double,std::milli>(HostClock::now()-eh_t0).count();}
        auto& l=layers[40];part("d_attn",1,[&]{hc(l.attn);attention(l,10,position,!p);});
        int proposal=-1;
        if(p){part("d_ffn",1,[&]{hc(l.ffn,1,true);experts(l,1);});
            proposal=propose(*p,slot);}
        w=row(0);return proposal;
    }
    // The prompt as work units: the same partition whether it is read at once or in turns.
    Reading plan(int prefix,int start,int mark)const{
        Reading r;r.i=start;int i=start;
        auto block=[&](int rows,bool cut=false){r.plan.push_back({rows,'B',cut});i+=rows;};
        // Resuming exactly at a full-block boundary with nothing to cut: the cold
        // partition below continues unchanged, so the result equals a cold request.
        const bool aligned=start%block_capacity==0 && mark<=0;
        if((start>0 || mark>0) && !aligned){
            // Resumed or branching request: whole blocks from any position, cut
            // where this prompt left the cached one so the next branch starts there.
            auto run=[&](int end){while(end-i>=3)block(std::min(end-i,block_capacity));};
            if(mark-i>=3 && mark<prefix){run(mark);if(i==mark)r.plan.back().mark=true;}
            run(prefix);
        } else {
            while(i+block_capacity<=prefix)block(block_capacity,true);
            if(const int rest=(prefix-i)/block_floor*block_floor)block(rest);
            if(const int rest=prefix-i;rest>2)block(rest);
        }
        // What is left (one or two tokens): a pair, both rows committed, or a single step.
        for(;i+1<prefix;i+=2)r.plan.push_back({2,'P',false});
        for(;i<prefix;++i)r.plan.push_back({1,'S',false});
        return r;
    }
    void read_unit(Reading& r,const std::vector<int>& prompt,bool speculative,int slice){
        const Segment& s=r.plan[r.at];
        const int i=r.i;
        if(s.kind=='B'){
            // A piece never leaves fewer rows than the tensor-core kernels take: the end of a block is read by
            // the same kernels whether the block is cut or not.
            int rows=std::min(s.rows-r.done,slice);
            if(s.rows-r.done-rows<block_floor)rows=s.rows-r.done;
            stage_images(i,i+rows+1);   // the drafter is seeded with the token after each row
            classify(rows,true);
            pre("block",rows,[&]{prefix_block(prompt.data()+i,rows,speculative);});
            r.i+=rows;r.done+=rows;
            if(pos/milestone_ids!=(pos-rows)/milestone_ids)checkpoint(last_residual,true);
            if(r.done==s.rows){if(s.mark)checkpoint(last_residual);r.done=0;++r.at;}
            // Keep the host copy current while reading: leaving VRAM later costs nothing.
            if(current && prefix_cache)pre("mirror",rows,[&]{transfer(*current,mirrored,pos,true);mirrored=pos;});
            return;
        }
        stage_images(i,i+s.rows+1);
        classify(s.rows,false);
        if(s.kind=='P')pre("pair",2,[&]{
            forward(prompt.data()+i,2);commit_rows(groups[0],2);last_residual=row(1)->residual;
            if(speculative){draft_from(row(0)->residual,prompt[i+1],i,spare_row);draft_from(row(1)->residual,prompt[i+2],i+1,spare_row);}
        });
        else pre("single",1,[&]{
            step(prompt[i],false);
            if(speculative)draft_from(row(0)->residual,prompt[i+1],i,spare_row);
        });
        r.i+=s.rows;++r.at;
    }
    int first_token(const std::vector<int>& prompt,bool any){
        if(any)checkpoint(last_residual);
        classify(1,false);int first=0;
        pre("first",1,[&]{first=step(prompt.back(),true);});
        if(const char* file=std::getenv("BJN_SM75_DUMP_LOGITS")){
            std::vector<float> logits(vocab);
            check(cudaMemcpy(logits.data(),logits_of(row(0)),vocab*sizeof(float),cudaMemcpyDeviceToHost),"dump first logits");
            std::ofstream(file,std::ios::binary|std::ios::app).write(reinterpret_cast<const char*>(logits.data()),vocab*sizeof(float));
        }
        return first;
    }
    int read_prompt(const std::vector<int>& prompt,bool speculative,int start=0,int mark=-1){
        Reading r=plan(int(prompt.size())-1,start,mark);
        while(r.at<r.plan.size())read_unit(r,prompt,speculative,1<<30);
        return first_token(prompt,r.i>0);
    }
    std::pair<double,double> ple_times()const{
        using Ms=std::chrono::duration<double,std::milli>;
        return {Ms(ple_wait_time).count(),Ms(ple_gather_time).count()};
    }
    int position()const{return pos;}
    // Diagnostic: time of the trunk and of the head for one step of 1..4 rows of one conversation after a real
    // prompt, and what each part of a two-row step weighs. Steps with the rows of several requests are timed
    // on real requests (BJN_SM75_STEP_PARTS, tools/many_users.py).
    void row_cost(const std::vector<int>& ids,int n_prompt,std::ostream& out){
        sampler=nullptr;job_images=nullptr;rope_map={nullptr,0,0};reset();
        read_prompt(std::vector<int>(ids.begin(),ids.begin()+n_prompt),false);
        size_t at=n_prompt;
        auto timed=[&](const char* name,int rows,int step,int reps,auto&& body){
            check(cudaStreamSynchronize(cudaStreamPerThread),"drain before timing");
            const auto t0=HostClock::now();int done=0;
            for(;done<reps && at+step+1<=ids.size();++done){body(ids.data()+at);at+=step;}
            check(cudaStreamSynchronize(cudaStreamPerThread),"finish timed rows");
            out<<"ROWCOST "<<name<<' '<<rows<<' '<<std::chrono::duration<double,std::milli>(HostClock::now()-t0).count()/std::max(1,done)<<' '<<done<<' '<<pos<<'\n';
        };
        auto known=[&](int rows){return [this,rows](const int* t){forward(t,rows);commit_rows(groups[0],rows);};};
        for(int round=0;round<3;++round)for(int rows=1;rows<=drafts+1;++rows){
            timed("step",rows,rows,40,known(rows));
            timed("head",rows,0,40,[&](const int*){predict_step(rows);});
        }
        // Each part is bracketed by its own reference steps: the step time drifts within a run.
        for(int warm=0;warm<3;++warm)timed("warm",2,2,40,known(2));
        for(const char* name:{"experts","x_gate_up","x_down","x_shared","x_route","gdn","g_proj","g_conv","g_delta","g_norm","g_out",
                              "attention","a_proj","a_rows","a_attend","a_out","hc_attn","hc_ffn","h_in","h_down","h_tail","ngram"}){
            timed((std::string("before-")+name).c_str(),2,2,30,known(2));
            skip_part=name;timed((std::string("skip-")+name).c_str(),2,2,30,known(2));skip_part.clear();
            timed((std::string("after-")+name).c_str(),2,2,30,known(2));
        }
        w=row(0);
        if(step_parts)for(const auto& [name,ms]:part_ms){out<<"PART "<<name;for(int r=1;r<=step_rows;++r)out<<' '<<(part_steps[r]?ms[r]/part_steps[r]:0.);out<<'\n';}
    }
    void dump_parts(std::ostream& out){
        for(const auto& [name,v]:prefix_ms)out<<"prefix-part "<<name<<' '<<v.first<<' '<<v.second<<'\n';
        if(!step_parts)return;
        out<<"parts steps";for(int r=1;r<=step_cap;++r)out<<' '<<part_steps[r];out<<'\n';
        for(const auto& [name,ms]:part_ms){out<<"part "<<name;for(int r=1;r<=step_cap;++r)out<<' '<<ms[r];out<<'\n';}
    }
    // Teacher-forced scoring: read ids[0..n_prompt) as a cold prompt, then feed the remaining ids one by one.
    // For each of them print the negative log probability the model gave it and the model's own arg-max.
    bool full_logits=false;
    void score(const std::vector<int>& ids,int n_prompt,std::ostream& out){
        std::vector<float> logits(vocab);
        auto emit=[&](int target){
            check(cudaMemcpy(logits.data(),logits_of(row(0)),vocab*sizeof(float),cudaMemcpyDeviceToHost),"read scored logits");
            int best=0;
            for(int i=1;i<vocab;++i)if(logits[i]>logits[best])best=i;
            const double hi=logits[best];double total=0;
            for(float v:logits)if(v>hi-40.)total+=std::exp(double(v)-hi);
            const double lse=hi+std::log(total);
            out<<"SCORE "<<lse-double(logits[target])<<' '<<best<<' '<<std::exp(hi-lse)<<'\n';
        };
        full_logits=true;sampler=nullptr;job_images=nullptr;rope_map={nullptr,0,0};
        reset();
        read_prompt(std::vector<int>(ids.begin(),ids.begin()+n_prompt),false);
        emit(ids[n_prompt]);
        for(size_t k=n_prompt;k+1<ids.size();++k){step(ids[k],true);emit(ids[k+1]);}
        full_logits=false;
    }
    int head_survivor_rows(){
        int count=0;check(cudaMemcpy(&count,head_state.p+head_counter,sizeof count,cudaMemcpyDeviceToHost),"head counter");
        check(cudaMemset(head_state.p+head_counter,0,sizeof count),"head counter");return count;
    }
    // Diagnostic (BJN_SM75_SELFTEST): time of the main decode kernels alone, and of plain memory reads shaped
    // like them, to see how far each is from the bandwidth of the card.
    void selftest(){
        using Us=std::chrono::duration<double,std::micro>;
        ExpertPlan plan{};plan.count=16;
        for(int i=0;i<16;++i){plan.ids[i]=i*13+5;plan.rank[i][0]=i<8?i:-1;plan.rank[i][1]=i<8?-1:i-8;}
        check(cudaMemset(work.p,0,4*sizeof(Scratch)),"selftest rows");
        check(cudaMemcpy(&w->plan,&plan,sizeof plan,cudaMemcpyHostToDevice),"selftest plan");
        check(cudaMemset(q8_image.p,0,2*sizeof(Q8Input)),"selftest image");
        check(cudaMemset(routed_image.p,0,4*sizeof(Q8Input)),"selftest image");
        const auto* image=reinterpret_cast<const Q8Input*>(q8_image.p);
        auto* routed=reinterpret_cast<Q8Input*>(routed_image.p);
        const size_t stride=sizeof(Scratch);
        auto timed=[&](const char* name,int count,auto&& launch){
            double best=1e30;
            for(int pass=0;pass<3;++pass){
                check(cudaDeviceSynchronize(),"selftest");
                const auto a=HostClock::now();
                for(int i=0;i<count;++i)launch();
                check(cudaDeviceSynchronize(),"selftest");
                best=std::min(best,Us(HostClock::now()-a).count()/count);
            }
            std::cerr<<' '<<name<<'='<<best;
        };
        std::cerr<<"selftest";
        const auto& a=layers[0];const auto& b=layers[20];
        timed("head",20,[&]{project_q8_int<1><<<(head.n+3)/4,128>>>(head,image,logits_of(w),stride);});
        timed("gu_q5",200,[&]{expert_int<true>(a.gate,a.up,&w->plan,routed,w->eg,stride,2);});
        timed("gu_q6",200,[&]{expert_int<true>(b.gate,b.up,&w->plan,routed,w->eg,stride,2);});
        timed("down",200,[&]{expert_int<false>(b.down,{},&w->plan,routed+2,w->parts,stride,2);});
        timed("qkvz",200,[&]{project_q8_dual<2><<<(a.qkvz.n+a.ab.n+3)/4,128>>>(a.qkvz,a.ab,image,w->qkvz,w->ba,stride);});
        timed("out",400,[&]{project_q8_int<2><<<(a.out.n+3)/4,128>>>(a.out,image,w->projection,stride);});
        timed("sd",400,[&]{project_q8_int<2><<<(a.sd.n+3)/4,128>>>(a.sd,image,w->shared,stride);});
        timed("hc_down",400,[&]{project_q8_int<2><<<(a.attn.down.n+3)/4,128>>>(a.attn.down,image,w->low,stride);});
        timed("hc_in",400,[&]{hc_input_image<true><<<dim3(4,2),256>>>(w->residual,fp32(a.attn.norm),w->norm,w->projection,w->low+256,reinterpret_cast<Q8Input*>(q8_image.p),stride);});
        timed("hc_tail",400,[&]{hc_tail<2><<<hidden/32,128>>>(a.attn.up,w->low,w->norm,w->mixed,routed,stride);});
        timed("route",400,[&]{route_scores_wide<2><<<a.router.n+a.control.n,256>>>(a.router,a.control,w->mixed,w->router,&w->control,stride);});
        timed("launch",20000,[&]{set_value<<<1,1>>>(row(3)->low,0.f);});
        {   // What the memory system gives: bytes and microseconds of plain reads shaped like our kernels.
            auto* sink=reinterpret_cast<unsigned*>(head_state.p);
            const auto* experts=reinterpret_cast<const uint4*>(b.gate.codes);
            const size_t stride=b.gate.expert_stride/16;
            // gate+up planes of one expert: 512 rows x 8 superblocks x 2 x 192 code bytes
            const size_t gu=512ull*8*2*192/16;
            std::cerr<<" | stream";
            for(int regions:{8,16,32})for(int chunks:{32,128,512})for(int threads:{128,256}){
                double best=1e30;
                for(int pass=0;pass<3;++pass){
                    check(cudaDeviceSynchronize(),"selftest");const auto t0=HostClock::now();
                    for(int i=0;i<100;++i)stream_read<<<dim3(chunks,regions),threads>>>(experts,gu,stride*7,chunks,sink);
                    check(cudaDeviceSynchronize(),"selftest");best=std::min(best,Us(HostClock::now()-t0).count()/100);
                }
                std::cerr<<" r"<<regions<<"c"<<chunks<<"t"<<threads<<'='<<best<<"us/"<<regions*gu*16/1e6<<"MB";
            }
            const auto* big=reinterpret_cast<const uint4*>(head.codes);const size_t words=size_t(head.n)*head.k/16;
            for(int chunks:{1024,4096,16384}){
                double best=1e30;
                for(int pass=0;pass<3;++pass){
                    check(cudaDeviceSynchronize(),"selftest");const auto t0=HostClock::now();
                    for(int i=0;i<20;++i)stream_read<<<dim3(chunks,1),256>>>(big,words,0,chunks,sink);
                    check(cudaDeviceSynchronize(),"selftest");best=std::min(best,Us(HostClock::now()-t0).count()/20);
                }
                std::cerr<<" head_c"<<chunks<<'='<<best<<"us/"<<words*16/1e6<<"MB";
            }
        }
        std::cerr<<" work="<<static_cast<void*>(work.p)<<" experts="<<static_cast<const void*>(a.gate.codes)
                 <<" matrices="<<static_cast<const void*>(a.qkvz.codes)<<" state="<<static_cast<void*>(committed_state())<<'\n';
    }
};
int parse_int(const std::string& text){size_t end=0;int n=std::stoi(text,&end);if(end!=text.size())throw std::invalid_argument("invalid integer");return n;}
}
static volatile std::sig_atomic_t stop_requested=0;
static void request_stop(int){stop_requested=1;}
int main(int argc,char** argv) try {
    std::signal(SIGTERM,request_stop);std::signal(SIGINT,request_stop);std::signal(SIGPIPE,SIG_IGN);
    if(argc!=5){std::cerr<<"usage: bjn-sm75 MATRICES.pack EXPERTS.pack PACK.index CONTEXT\nprotocol: GEN|SPEC limit token_id ... | QUIT\n";return 2;}
    // Lazy module loading leaves about half of the processes ~6% slower for
    // their whole life. Must precede CUDA initialization.
    setenv("CUDA_MODULE_LOADING","EAGER",0);
    const int pool=sm75::parse_int(argv[4]);
    const int cap=std::min(pool,1048576);   // one request
    sm75::Session model(argv[1],argv[2],argv[3],pool);
    if(std::getenv("BJN_SM75_SELFTEST"))model.selftest();
    std::cout<<"READY bjn-sm75 context="<<pool<<std::endl;
    sm75::Lines input;
    std::deque<std::unique_ptr<sm75::Job>> waiting;
    std::vector<std::unique_ptr<sm75::Job>> running;
    bool quitting=false;
    const bool ledger=std::getenv("BJN_SM75_LEDGER")!=nullptr;
    // Requests: [S name] GEN|SPEC limit id... ; [S name] SCORE n_prompt id... ;
    // SESSIONS ; PARK|SPILL|DROP name ; QUIT. Responses to "S name" requests
    // carry the prefix "@name ", so several can be answered at the same time.
    auto request=[&](std::string line){
        std::string tag;
        try {
            if(line=="QUIT"){quitting=true;return;}
            std::string name="default";
            bool routed=false;
            if(line.rfind("S ",0)==0 || line.rfind("R ",0)==0){
                // "S name ...": the request belongs to that conversation. "R tag ...": the engine
                // chooses the conversation that already holds most of the prompt; answers carry the tag.
                routed=line[0]=='R';
                const auto cut=line.find(' ',2);
                name=line.substr(2,cut==std::string::npos?cut:cut-2);
                line.erase(0,cut==std::string::npos?line.size():cut+1);
                if(name.empty() || name.size()>64 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)
                    throw sm75::Refused("invalid conversation name");
                if(!routed && name.rfind("auto",0)==0)throw sm75::Refused("names starting with auto are reserved");
                tag="@"+name+" ";
            }
            if(line=="SESSIONS"){const int n=model.report(std::cout);std::cout<<"DONE "<<n<<std::endl;return;}
            if(line.rfind("CANCEL ",0)==0){
                // Ends the request of that conversation at its next quantum boundary; what was emitted stays cached.
                const std::string target=line.substr(7);int found=0;
                for(auto& job:running)if(job->id==target){job->cancelled=true;++found;}
                for(auto it=waiting.begin();it!=waiting.end();){
                    if((*it)->id==target){std::cout<<(*it)->tag<<"DONE 0"<<std::endl;it=waiting.erase(it);++found;}
                    else ++it;
                }
                std::cout<<"DONE "<<found<<std::endl;return;
            }
            if(line.rfind("PARK ",0)==0){const double ms=model.park_now(line.substr(5));std::cout<<"PARKED "<<ms<<"\nDONE 1"<<std::endl;return;}
            if(line.rfind("SPILL ",0)==0){const auto r=model.spill_now(line.substr(6));std::cout<<"SAVED "<<r.first<<' '<<r.second<<"\nDONE 1"<<std::endl;return;}
            if(line.rfind("DROP ",0)==0){model.drop(line.substr(5));std::cout<<"DONE 1"<<std::endl;return;}
            std::istringstream in(line);std::string op,t;int limit;
            if(!(in>>op>>limit)||(op!="GEN" && op!="SPEC" && op!="SCORE" && op!="ROWCOST")||limit<1||limit>cap)throw sm75::Refused("invalid request");
            std::unique_ptr<sm75::Job> job(new sm75::Job);
            auto& prompt=job->prompt;
            // "@file:nx:ny" stands for an image: nx*ny projector rows (FP32, 2048 each) in a file of the
            // service's image directory, whose name identifies the content. Each cell gets a negative ID made
            // of that name, the grid and the cell; the rows are read when the prompt reaches them.
            std::vector<sm75::ImageSpan> spans;int image_cells=0;
            const char* image_dir=std::getenv("BJN_SM75_IMAGE_DIR");
            bool valid=true;while(in>>t){
                if(t[0]=='@'){
                    const auto a=t.find(':'),b=a==std::string::npos?a:t.find(':',a+1);
                    if(!image_dir || b==std::string::npos || op=="SCORE")throw sm75::Refused("invalid image");
                    const std::string file=t.substr(1,a-1);int nx=0,ny=0;
                    try{nx=sm75::parse_int(t.substr(a+1,b-a-1));ny=sm75::parse_int(t.substr(b+1));}catch(const std::exception&){}
                    if(file.empty() || file.size()>64 || file.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos
                       || nx<1 || ny<1 || nx>256 || ny>256 || nx*ny>4096 || image_cells+nx*ny>sm75::image_cells_max)throw sm75::Refused("invalid image");
                    struct stat st{};
                    if(::stat((std::string(image_dir)+"/"+file).c_str(),&st) || st.st_size!=off_t(nx)*ny*sm75::hidden*off_t(sizeof(float)))throw sm75::Refused("invalid image");
                    uint64_t h=1469598103934665603ull^uint64_t(nx)<<32^uint64_t(ny);
                    for(unsigned char ch:file)h=(h^ch)*1099511628211ull;
                    spans.push_back({int(prompt.size()),nx,ny,image_cells,file});
                    for(int k=0;k<nx*ny;++k){
                        uint64_t x=h^uint64_t(k+1)*0x9E3779B97F4A7C15ull;x^=x>>29;x*=0xBF58476D1CE4E5B9ull;x^=x>>32;
                        prompt.push_back(~int(x&0x7FFFFFFF));
                    }
                    image_cells+=nx*ny;
                    continue;
                }
                if(t.size()>2 && t[1]=='=' && prompt.empty()){
                    // Sampling settings before the IDs: t=temperature k=top_k p=top_p s=seed
                    // r=presence penalty l=presence penalty while the reasoning repeats itself (0 = off).
                    auto& sm=job->sampler;
                    try {
                        size_t end=0;const std::string v=t.substr(2);
                        if(t[0]=='t'){sm.temperature=std::stof(v,&end);valid&=sm.temperature>=0 && sm.temperature<=4;}
                        else if(t[0]=='p'){sm.top_p=std::stof(v,&end);valid&=sm.top_p>0 && sm.top_p<=1;}
                        else if(t[0]=='k'){sm.top_k=std::stoi(v,&end);valid&=sm.top_k>=0 && sm.top_k<=sm75::vocab;}
                        else if(t[0]=='s'){sm.state=std::stoull(v,&end);}
                        else if(t[0]=='r'){sm.presence=std::stof(v,&end);valid&=sm.presence>=0 && sm.presence<=2;}
                        else if(t[0]=='l'){sm.loop_penalty=std::stof(v,&end);valid&=sm.loop_penalty>=0 && sm.loop_penalty<=2;}
                        else valid=false;
                        valid&=end==v.size();
                    } catch(const std::exception&){valid=false;}
                    continue;
                }
                try{int id=sm75::parse_int(t);valid&=id>=0 && id<sm75::vocab;prompt.push_back(id);}catch(const std::exception&){valid=false;}}
            if(!spans.empty()){
                if(prompt.back()<0)throw sm75::Refused("a prompt ends with text");
                auto im=std::make_shared<sm75::Images>();std::vector<int> table;int p=0;size_t c=0;
                for(const auto& s:spans){
                    for(;c<size_t(s.at);++c,++p)table.insert(table.end(),{p,p,p});
                    for(int k=0;k<s.nx*s.ny;++k,++c)table.insert(table.end(),{p,p+k/s.nx,p+k%s.nx});
                    p+=std::max(s.nx,s.ny);
                }
                im->cells=int(c);im->shift=int(c)-p;im->total=image_cells;im->dir=image_dir;im->spans=std::move(spans);
                im->table.allocate(table.size()*4);
                sm75::check(cudaMemcpy(im->table.p,table.data(),table.size()*4,cudaMemcpyHostToDevice),"upload image positions");
                job->images=std::move(im);
            }
            if(op=="ROWCOST"){
                if(!valid||prompt.size()<=size_t(limit)||prompt.size()>size_t(cap))throw sm75::Refused("prompt or context");
                if(!running.empty() || !waiting.empty())throw sm75::Refused("ROWCOST needs an idle engine");
                model.select(name,int(prompt.size()));
                model.row_cost(prompt,limit,std::cout);
                std::cout<<tag<<"DONE "<<prompt.size()-limit<<std::endl;return;
            }
            if(op=="SCORE"){
                // The first n_prompt IDs are the prompt, the rest the true continuation. Diagnostic: runs alone.
                if(!valid||prompt.size()<=size_t(limit)||prompt.size()>size_t(cap))throw sm75::Refused("prompt or context");
                if(!running.empty() || !waiting.empty())throw sm75::Refused("SCORE needs an idle engine");
                model.select(name,int(prompt.size()));
                model.score(prompt,limit,std::cout);
                std::cout<<tag<<"DONE "<<prompt.size()-limit<<std::endl;return;
            }
            if(!valid||prompt.empty()||prompt.size()>size_t(cap-limit+1))throw sm75::Refused("prompt or context");
            if(routed && op=="SCORE")throw sm75::Refused("SCORE needs a named conversation");
            job->id=name;job->routed=routed;job->name=routed?std::string():name;
            job->tag=tag;job->op=op;job->limit=limit;job->speculative=op=="SPEC";
            if(ledger)getrusage(RUSAGE_SELF,&job->usage);
            waiting.push_back(std::move(job));
        } catch(const sm75::Refused& refusal){std::cout<<tag<<"ERR "<<refusal.what()<<std::endl;}
          catch(const sm75::Busy& busy){std::cout<<tag<<"ERR "<<busy.what()<<std::endl;}
    };
    using Clock=std::chrono::steady_clock;
    auto seconds_since=[](Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();};
    const size_t lane_total=model.lane_count();
    auto active=[&]{size_t n=0;for(auto& job:running)n+=!job->suspended;return n;};
    // Every request that can run now starts or comes back to VRAM: `first` before the others, then whoever
    // has waited longest (a new request since it arrived, one that left VRAM since it left).
    auto place=[&](sm75::Job* first){
        std::vector<sm75::Job*> order;
        for(auto& job:running)if(job->suspended && !job->cancelled)order.push_back(job.get());
        for(auto& job:waiting)order.push_back(job.get());
        std::stable_sort(order.begin(),order.end(),[&](const sm75::Job* a,const sm75::Job* b){
            return (a==first)!=(b==first)?a==first:a->since<b->since;});
        for(sm75::Job* job:order){
            if(active()>=lane_total)break;
            if(job->suspended){model.readmit(*job);continue;}
            const auto it=std::find_if(waiting.begin(),waiting.end(),[&](const auto& w){return w.get()==job;});
            try {
                model.admit(*job);
                running.push_back(std::move(*it));waiting.erase(it);
            } catch(const sm75::NoRoom&){job->blocked=true;job->need=model.refused_size();}
              catch(const sm75::Busy&){job->blocked=false;}
              catch(const sm75::Refused& refusal){std::cout<<job->tag<<"ERR "<<refusal.what()<<std::endl;waiting.erase(it);}
        }
    };
    // When the running requests hold more context than the pool has, they take turns: the request that has
    // waited longest for context gets it after BJN_SM75_TURN_SECONDS, from those that have had their turn.
    const double turn_s=std::getenv("BJN_SM75_TURN_SECONDS")?std::atof(std::getenv("BJN_SM75_TURN_SECONDS")):10.;
    auto start=[&]{
        place(nullptr);
        sm75::Job* head=nullptr;
        auto longer=[&](sm75::Job* job){if(!head || job->since<head->since)head=job;};
        for(auto& job:running)if(job->suspended && !job->cancelled)longer(job.get());
        for(auto& job:waiting)if(job->blocked)longer(job.get());
        if(!head || seconds_since(head->since)<turn_s)return;
        std::vector<sm75::Job*> admitted;
        for(auto& job:running)if(!job->cancelled)admitted.push_back(job.get());
        if(model.make_room(*head,admitted,turn_s))place(head);
    };
    auto placed=Clock::now();bool changed=true;
    auto kept=std::chrono::steady_clock::now();
    // One request failed. If the device still works, only its conversation is lost.
    auto failed=[&](sm75::Job& job,const std::exception& failure){
        if(cudaDeviceSynchronize()!=cudaSuccess)throw;
        std::cerr<<"request failed name="<<job.name<<" what="<<failure.what()<<'\n';
        std::cout<<job.tag<<"ERR internal"<<std::endl;
        model.abandon(job);
    };
    for(;;){
        if(stop_requested && !quitting){
            // Orderly stop: end what is running at its next boundary, drop what waits.
            quitting=true;
            for(auto& job:running)job->cancelled=true;
            for(auto& job:waiting)std::cout<<job->tag<<"DONE 0"<<std::endl;
            waiting.clear();
        }
        if(!quitting){
            std::string line;
            const bool quiet=running.empty() && waiting.empty();
            const bool got=quiet?input.next(line,[&]{model.idle();},[]{return stop_requested!=0;}):input.try_next(line);
            if(got){request(std::move(line));changed=true;}
            else if(input.finished())quitting=true;
            if(!quiet && std::chrono::steady_clock::now()-kept>std::chrono::seconds(2)){model.idle(false);kept=std::chrono::steady_clock::now();}
        }
        // Placing looks at every conversation: when something changed, else a few times a second.
        bool pending=!waiting.empty();
        for(auto& job:running)pending=pending || job->suspended;
        if(pending && (changed || running.empty() || seconds_since(placed)>0.25)){
            try {start();}
            catch(const std::exception& failure){
                // No host memory for a conversation that had to leave VRAM: it stays where it is; try again later.
                if(cudaDeviceSynchronize()!=cudaSuccess)throw;
                std::cerr<<"placement failed what="<<failure.what()<<'\n';
            }
            placed=Clock::now();
        }
        changed=false;
        if(running.empty()){
            if(!waiting.empty()){std::this_thread::sleep_for(std::chrono::milliseconds(5));continue;}   // a save is finishing
            if(quitting)break;
            continue;
        }
        // A round: every request that is reading its prompt advances by a piece, in turn; then all the
        // requests that are generating advance together, for as long as the longest piece took.
        bool generating=false;
        for(auto& job:running)generating=generating || (job->phase==sm75::Job::Decode && !job->cancelled && !job->done && !job->suspended);
        double read_ms=0;int reading=0;
        std::vector<sm75::Job*> decoding,lost;
        for(auto& entry:running){
            sm75::Job& job=*entry;
            if(job.cancelled || job.done || job.suspended)continue;
            if(job.phase==sm75::Job::Decode){decoding.push_back(&job);continue;}
            ++reading;
            const auto began=std::chrono::steady_clock::now();
            try {model.read(job,generating);}
            catch(const std::exception& failure){failed(job,failure);lost.push_back(&job);continue;}
            read_ms=std::max(read_ms,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-began).count());
        }
        if(!decoding.empty())try {model.decode(decoding,read_ms);}
        catch(const std::exception& failure){
            // Lost: the requests with rows in the step that failed. The others go on.
            const std::vector<sm75::Job*> hit=model.in_step;
            for(sm75::Job* job:hit){failed(*job,failure);lost.push_back(job);}
            model.in_step.clear();
        }
        for(size_t k=0;k<running.size();){
            sm75::Job& job=*running[k];
            if(std::find(lost.begin(),lost.end(),&job)!=lost.end()){running.erase(running.begin()+k);changed=true;continue;}
            if(!job.cancelled && !job.done){++k;continue;}
            if(ledger){
                using Ms=std::chrono::duration<double,std::milli>;
                rusage usage{};getrusage(RUSAGE_SELF,&usage);
                const auto ple_ms=model.ple_times();
                std::cerr<<"ledger mode="<<job.op<<" name="<<job.name<<" id="<<job.id<<" prompt="<<job.prompt.size()<<" reused="<<job.reused<<" elsewhere="<<job.elsewhere<<" emitted="<<job.count
                         <<" attempts="<<job.attempts<<" accepted="<<job.accepts<<" temperature="<<job.sampler.temperature<<" presence="<<job.sampler.presence<<" loop_at="<<job.sampler.boosted_at<<" closed_at="<<job.sampler.closed_at<<" drawn="<<job.sampler.draws<<" wide_draws="<<job.sampler.wide<<" head_exact_rows="<<model.head_survivor_rows()
                         <<" ple_wait_ms="<<ple_ms.first<<" ple_gather_ms="<<ple_ms.second
                         <<" minor_faults="<<usage.ru_minflt-job.usage.ru_minflt<<" major_faults="<<usage.ru_majflt-job.usage.ru_majflt
                         <<" locate_ms="<<job.phase_ms[0]<<" read_ms="<<job.phase_ms[1]<<" first_ms="<<job.phase_ms[2]<<" checkpoint_ms="<<job.phase_ms[3]<<" drafted="<<job.drafted<<" kept="<<job.kept<<" draft_host_ms="<<Ms(job.draft_time).count()<<" verify_host_ms="<<Ms(job.verify_time).count()
                         <<" queued_ms="<<job.queued_ms<<" suspensions="<<job.suspensions<<'\n';
            }
            model.finish(job);
            std::cout<<job.tag<<"DONE "<<job.count<<std::endl;
            running.erase(running.begin()+k);changed=true;
        }
        // Every running request is out of VRAM, or waits: look again in a moment.
        if(decoding.empty() && !reading)std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if(std::getenv("BJN_SM75_SAVE_ON_EXIT")){
        const auto began=std::chrono::steady_clock::now();
        const int saved=model.save_all();
        std::cerr<<"saved on exit conversations="<<saved<<" s="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count()<<'\n';
    }
    model.dump_parts(std::cerr);
    return 0;
} catch(const std::exception& e){std::cerr<<"bjn-sm75: "<<e.what()<<'\n';return 1;}
