#pragma once
#include "sampler.hpp"
#include <memory>
#include "weights.hpp"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <deque>
#include <poll.h>
#include <sys/resource.h>
#include <thread>

namespace sm75 {
// Page-locked host memory: device copies in both directions run at PCIe speed.
struct Pinned {
    uint8_t* p=nullptr;
    void allocate(size_t bytes){check(cudaMallocHost(&p,bytes),"allocate pinned host memory");}
    void release(){if(p){cudaFreeHost(p);p=nullptr;}}
    ~Pinned(){release();}
    Pinned()=default; Pinned(const Pinned&)=delete;
    Pinned(Pinned&& other) noexcept : p(other.p){other.p=nullptr;}
};
// Recurrent state at one position of a conversation, kept in host memory.
// milestone: one of those left every milestone_ids while a prompt is read; they stay as long as the
// conversation holds their position, so a request that branches off far back still resumes near there.
struct Checkpoint {int position=-1;uint64_t stamp=0;bool milestone=false;Pinned state,ring,raw,residual;};
// A request the engine declines without stopping.
struct Refused : std::runtime_error {using std::runtime_error::runtime_error;};
// A request that has to wait for another one to finish.
struct Busy : std::runtime_error {using std::runtime_error::runtime_error;};
// ... because running requests hold the context it needs.
struct NoRoom : Busy {using Busy::Busy;};
// The part of a prompt still to be read, as work units: B = block of known
// rows, P = pair, S = single token. `mark` asks for a checkpoint after it.
struct Segment {int rows;char kind;bool mark;};
struct Reading {std::vector<Segment> plan;size_t at=0;int i=0,done=0;};
// A device buffer owned elsewhere (by a lane).
struct View {uint8_t* p=nullptr;};
struct Conversation;
// Device state of one conversation that can run without a host round trip.
// bank[0]: the recurrent state; the others: where a decode step leaves the state after each draft row until
// the verdict. extra_synced: head rows of the conversation's own tokens already gathered here.
struct Lane {
    Device bank[step_rows],indexer,ple_history,ple_staged,kept,block,extra,kept_raw;
    int extra_synced=0;Conversation* owner=nullptr;
};
// Everything a conversation owns while another one uses the engine buffers.
struct Conversation {
    std::string name;
    int offset=-1,reserved=0;                   // region of the context pool in IDs; offset<0: not in VRAM
    int slot=-1;                                // engine lane holding its recurrent state on the device
    bool busy=false;                            // a request is running on it
    const std::vector<int>* asked=nullptr;      // the prompt of that request: what the conversation is about to hold
    int pos=0,prev=248044,prev2=248044,mirrored=0;
    bool nextn_valid=true,has_residual=false;
    std::vector<int> history;
    std::vector<int> extra;                     // tokens of this conversation the drafter may propose beyond its shortlist
    std::vector<std::unique_ptr<Checkpoint>> checkpoints;
    Pinned state,ring,raw,residual;             // live recurrent state
    std::vector<Pinned> segments;               // host copy of KV and pool index, 16384 IDs each
    std::chrono::steady_clock::time_point used=std::chrono::steady_clock::now();
    std::thread writer;                         // saving to disk
    std::atomic<int> written{0};                // 0 not finished, 1 saved, -1 failed
    size_t file_bytes=0;
};
// One request in progress.
// Images of a request. An image cell of a prompt is a negative ID that identifies the image and the cell, so a
// prompt that repeats an image continues the conversation that holds it. The projector rows of the cells are
// read from the image files when the prompt reaches them, a window at a time: images that the conversation
// already holds are never read.
constexpr int image_cells_max=1<<20,image_window=4096;
struct ImageSpan {int at,nx,ny,first;std::string file;};   // prompt position, grid, ordinal of its first cell
struct Images {
    Device rows,table;              // the window of projector rows; rotation positions of the cells up to the last image
    int cells=0,shift=0;            // prompt cells the table covers, and positions the images save
    std::vector<ImageSpan> spans;std::string dir;
    int total=0;                    // image cells of the request
    int base=0,held=0,window=0;     // the rows on the device are those of cells [base, base+held), at most `window`
    // Ordinal, among the image cells of the request, of the cell at a prompt position.
    int cell_at(int position)const{
        auto it=std::upper_bound(spans.begin(),spans.end(),position,[](int p,const ImageSpan& s){return p<s.at;});
        if(it==spans.begin())return -1;
        --it;
        return position<it->at+it->nx*it->ny?it->first+position-it->at:-1;
    }
};
// The drafts of one decode cycle of a request: the tokens, and for those drawn from the drafter's distribution
// the candidates and probabilities they were drawn from. confidence: probability the drafter gave its last one.
struct Proposals {
    int n=0,ids[step_rows-1]={};bool drawn[step_rows-1]={};float confidence=1.f;
    std::vector<Scored> tokens[step_rows-1];std::vector<double> probs[step_rows-1];
};
struct Job {
    enum Phase {Fresh,Read,Decode};
    std::string name,tag,op,id;   // conversation, answer prefix, request kind, request tag
    bool routed=false;            // the engine chooses the conversation
    Conversation* conv=nullptr;
    std::vector<int> prompt;
    std::shared_ptr<Images> images;
    Sampler sampler;
    Proposals proposals;
    int limit=0;bool speculative=false;
    Phase phase=Fresh;
    Reading reading;
    int next=-1,count=0,reused=0,attempts=0,accepts=0;
    int elsewhere=0;        // routed to a new conversation: IDs of its prompt that another conversation holds
    int drafted=0,kept=0;   // draft tokens proposed and accepted (attempts/accepts count cycles and first drafts)
    bool cancelled=false,done=false;
    // A running request can be out of VRAM for a while (suspended) when the pool cannot hold every running
    // conversation. since: when the request arrived, then when it last entered or left VRAM.
    bool suspended=false,blocked=false;int suspensions=0;   // blocked: it waits for context, not yet started
    std::chrono::steady_clock::time_point arrived=std::chrono::steady_clock::now(),since=arrived;
    double queued_ms=0;int need=0;
    std::chrono::steady_clock::duration draft_time{},verify_time{};
    double phase_ms[4]={};   // diagnostic BJN_SM75_PHASES: locate, read, first token, checkpoint (device drained after each)
    rusage usage{};
};
// Standard input by lines, without blocking the engine while requests run.
struct Lines {
    std::string buffer;size_t scanned=0;bool closed=false;
    bool take(std::string& line){
        const auto end=buffer.find('\n',scanned);
        if(end!=std::string::npos){line.assign(buffer,0,end);buffer.erase(0,end+1);scanned=0;return true;}
        scanned=buffer.size();
        if(closed && !buffer.empty()){line.swap(buffer);buffer.clear();scanned=0;return true;}
        return false;
    }
    // Wait up to `timeout` ms and read what is there. False when nothing arrived.
    bool fill(int timeout){
        if(closed)return false;
        pollfd wait{0,POLLIN,0};
        const int ready=::poll(&wait,1,timeout);
        if(ready<=0){if(ready<0 && errno!=EINTR)closed=true;return false;}
        char chunk[1<<16];const ssize_t n=::read(0,chunk,sizeof chunk);
        if(n>0){buffer.append(chunk,size_t(n));return true;}
        if(n==0 || errno!=EINTR)closed=true;
        return false;
    }
    // Blocks until a line arrives; `idle` runs while nothing does. False at end of input or when `stop` says so.
    template<class Idle,class Stop> bool next(std::string& line,Idle&& idle,Stop&& stop){
        for(int quiet=0;;){
            if(take(line))return true;
            if(closed || stop())return false;
            if(!fill(quiet?1000:50) && !closed){idle();++quiet;}
        }
    }
    bool try_next(std::string& line){
        if(take(line))return true;
        while(fill(0))if(take(line))return true;
        return take(line);
    }
    bool finished()const{return closed && buffer.empty();}
};
}
