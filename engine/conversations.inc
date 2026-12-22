// Members of Session (included inside the class).
//
// The context pool (argv[4] IDs of 6-bit KV and FP16 pool index) is shared by
// all conversations. A conversation in VRAM owns one contiguous region of
// whole segments, so the kernels keep plain pointers. A region is as large as
// what the conversation holds plus a little, and grows while a request
// generates; regions are slid together when the free space is in pieces. Recurrent state, PLE ring and pool tail of a
// conversation live in a lane (a set of device buffers); the engine switches
// between lanes by changing pointers, so several conversations read their
// prompts in turns without copies, and a decode step takes its rows from all
// the lanes that are generating. A conversation without a lane keeps that state in
// pinned host memory with a copy of its KV and returns by a host-to-device copy. Idle conversations are saved to disk. A
// conversation is a cache of a token prefix: a stale copy is still valid.
    std::map<std::string,std::unique_ptr<Conversation>> conversations;
    std::vector<Conversation*> resident;        // by offset
    std::vector<std::unique_ptr<Lane>> lanes;   // device state of the conversations that can run without a host copy
    Conversation* current=nullptr;              // the one whose state is in the Session members
    int base=0,room=0,mirrored=0;               // region and host-copied IDs of the current conversation
    int asked_size=0;                           // the region the last select() asked for
    size_t host_cap=size_t(96)<<30;
    int spare_target=0;
    static constexpr int segment_ids=16384,model_context=1048576;
    static constexpr int headroom=2048;         // IDs a region has beyond what its conversation is about to hold
    static constexpr size_t wait_floor=32768;   // a request waits for the running request it continues when that one's prompt is at least this long
    // Bytes of a cell in one layer: codes of keys and of values (two KV heads each), their scales. A host
    // segment holds, per layer, those four planes and the pooled keys of its cells (256 B per four).
    static constexpr size_t cell_codes=kv_heads*kv_code_bytes,cell_scales=kv_heads*8*sizeof(__half),cell_bytes=2*(cell_codes+cell_scales);
    static constexpr size_t host_k=0,host_v=size_t(segment_ids)*cell_codes,host_ks=2*host_v,host_vs=host_ks+size_t(segment_ids)*cell_scales,
                            host_pool=host_vs+size_t(segment_ids)*cell_scales;
    static constexpr size_t layer_bytes=host_pool+size_t(segment_ids)*64,segment_bytes=11*layer_bytes;
    static constexpr size_t state_bytes=30*sizeof(GdnState),ring_bytes=9*wide*4,raw_bytes=11*2048,residual_bytes=wide*4;
    std::filesystem::path session_dir;
    uint64_t model_tag=0;
    double spill_after=3600,keep_for=7*86400;
    uintmax_t disk_cap=200ull<<30;
    HostClock::time_point swept=HostClock::now();

    KvLayer region(int layer,int offset)const{
        uint8_t* plane=cache.p+size_t(layer)*capacity*cell_bytes;
        return {plane+size_t(offset)*cell_codes,plane+size_t(capacity)*cell_codes+size_t(offset)*cell_codes,
                reinterpret_cast<__half*>(plane+size_t(capacity)*2*cell_codes)+size_t(offset)*16,
                reinterpret_cast<__half*>(plane+size_t(capacity)*(2*cell_codes+cell_scales))+size_t(offset)*16};
    }
    __half* pooled_at(int layer,int offset)const{
        return reinterpret_cast<__half*>(pool_keys.p)+(size_t(layer)*(capacity/4)+offset/4)*128;
    }
    void drain(){check(cudaStreamSynchronize(cudaStreamPerThread),"finish conversation transfer");}
    static double since(HostClock::time_point t){return std::chrono::duration<double>(HostClock::now()-t).count();}

    // KV and completed pool keys of IDs [from,to) between the region and the host copy.
    void transfer(Conversation& c,int from,int to,bool to_host){
        if(to<=from)return;
        auto move=[&](uint8_t* host,void* device,size_t bytes){
            if(!bytes)return;
            check(to_host?cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost)
                         :cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice),"move conversation context");
        };
        for(int s=from/segment_ids;s*segment_ids<to;++s){
            if(!to_host && s>=int(c.segments.size()))throw std::logic_error("conversation has no host copy");
            while(int(c.segments.size())<=s)c.segments.push_back(take_segment());
            const int first=s*segment_ids,lo=std::max(from,first),hi=std::min(to,first+segment_ids),at=lo-first,n=hi-lo;
            const int g0=lo/4,groups=hi/4-g0;
            for(int l=0;l<11;++l){
                uint8_t* h=c.segments[s].p+l*layer_bytes;const KvLayer d=region(l,c.offset);
                move(h+host_k+size_t(at)*cell_codes,d.k+size_t(lo)*cell_codes,size_t(n)*cell_codes);
                move(h+host_v+size_t(at)*cell_codes,d.v+size_t(lo)*cell_codes,size_t(n)*cell_codes);
                move(h+host_ks+size_t(at)*cell_scales,d.ks+size_t(lo)*16,size_t(n)*cell_scales);
                move(h+host_vs+size_t(at)*cell_scales,d.vs+size_t(lo)*16,size_t(n)*cell_scales);
                if(groups>0)move(h+host_pool+size_t(g0-first/4)*256,pooled_at(l,c.offset)+size_t(g0)*128,size_t(groups)*256);
            }
        }
    }
    void bind(Lane& l){
        bound=&l;draft_extra.p=l.extra.p;indexer.p=l.indexer.p;ple_history.p=l.ple_history.p;
        ple_staged.p=l.ple_staged.p;kept_residual.p=l.kept.p;block_residual.p=l.block.p;
    }
    // Another conversation takes the engine: this one keeps its lane (device
    // state stays where it is); only the host-side fields and the hidden state
    // of its last row, which lives in the shared work rows, are put away.
    void unload(){
        Conversation& c=*current;
        if(last_residual && last_residual!=reinterpret_cast<const float*>(kept_residual.p))
            check(cudaMemcpyAsync(kept_residual.p,last_residual,residual_bytes,cudaMemcpyDeviceToDevice),"keep hidden state");
        c.has_residual=last_residual!=nullptr;
        c.pos=pos;c.prev=prev;c.prev2=prev2;c.nextn_valid=nextn_valid;c.mirrored=mirrored;
        c.history=std::move(history);history.clear();
        stash_extra(c);
        c.checkpoints=std::move(checkpoints);checkpoints.clear();
        current=nullptr;last_residual=nullptr;
    }
    void load(Conversation& c){
        bind(*lanes[c.slot]);
        current=&c;base=c.offset;room=c.reserved;
        pos=c.pos;prev=c.prev;prev2=c.prev2;nextn_valid=c.nextn_valid;mirrored=c.mirrored;
        history=std::move(c.history);c.history.clear();
        fetch_extra(c);
        checkpoints=std::move(c.checkpoints);c.checkpoints.clear();
        last_residual=c.has_residual?reinterpret_cast<const float*>(kept_residual.p):nullptr;
    }
    // The current conversation gives up its lane: recurrent state and the part
    // of its context not yet copied go to host memory.
    void park(){
        Conversation& c=*current;
        if(prefix_cache){
            // Host memory first: if it cannot be had, nothing has changed and the conversation stays in use.
            if(!c.state.p){c.state.allocate(state_bytes);c.ring.allocate(ring_bytes);c.raw.allocate(raw_bytes);c.residual.allocate(residual_bytes);}
            while(int(c.segments.size())*segment_ids<pos)c.segments.push_back(take_segment());
        }
        c.pos=pos;c.prev=prev;c.prev2=prev2;c.nextn_valid=nextn_valid;
        c.history=std::move(history);history.clear();
        stash_extra(c);
        c.checkpoints=std::move(checkpoints);checkpoints.clear();
        if(prefix_cache){
            if(!c.state.p){c.state.allocate(state_bytes);c.ring.allocate(ring_bytes);c.raw.allocate(raw_bytes);c.residual.allocate(residual_bytes);}
            check(cudaMemcpyAsync(c.state.p,committed_state(),state_bytes,cudaMemcpyDeviceToHost),"park recurrent state");
            check(cudaMemcpyAsync(c.ring.p,ple_history.p,ring_bytes,cudaMemcpyDeviceToHost),"park PLE history");
            check(cudaMemcpyAsync(c.raw.p,indexer.p,raw_bytes,cudaMemcpyDeviceToHost),"park pool tail");
            c.has_residual=last_residual!=nullptr;
            if(c.has_residual)check(cudaMemcpyAsync(c.residual.p,last_residual,residual_bytes,cudaMemcpyDeviceToHost),"park hidden state");
            transfer(c,mirrored,pos,true);c.mirrored=pos;
            drain();
        } else {c.pos=0;c.mirrored=0;c.has_residual=false;c.history.clear();c.checkpoints.clear();}
        lanes[c.slot]->owner=nullptr;c.slot=-1;
        current=nullptr;last_residual=nullptr;
    }
    // Give c a lane and bring its recurrent state back from host memory.
    void enter(Conversation& c){
        auto vacant=[&]{for(size_t i=0;i<lanes.size();++i)if(!lanes[i]->owner)return int(i);return -1;};
        int slot=vacant();
        if(slot<0){
            Conversation* victim=nullptr;
            for(auto& l:lanes)if(!l->owner->busy && (!victim || l->owner->used<victim->used))victim=l->owner;
            if(!victim)throw Busy("every lane is generating");
            load(*victim);park();
            slot=vacant();
        }
        lanes[slot]->owner=&c;lanes[slot]->extra_synced=0;c.slot=slot;
        bind(*lanes[slot]);
        if(c.pos>0 && c.state.p){
            check(cudaMemcpyAsync(committed_state(),c.state.p,state_bytes,cudaMemcpyHostToDevice),"resume recurrent state");
            check(cudaMemcpyAsync(ple_history.p,c.ring.p,ring_bytes,cudaMemcpyHostToDevice),"resume PLE history");
            check(cudaMemcpyAsync(indexer.p,c.raw.p,raw_bytes,cudaMemcpyHostToDevice),"resume pool tail");
            if(c.has_residual)check(cudaMemcpyAsync(kept_residual.p,c.residual.p,residual_bytes,cudaMemcpyHostToDevice),"resume hidden state");
        }
        load(c);
    }
    // Pinned segments are expensive to create (page locking): reuse them.
    std::vector<Pinned> spare;
    Pinned take_segment(){
        if(!spare.empty()){Pinned s=std::move(spare.back());spare.pop_back();return s;}
        Pinned s;s.allocate(segment_bytes);return s;
    }
    void recycle(Conversation& c){
        for(auto& s:c.segments)if(int(spare.size())<std::max(64,spare_target))spare.push_back(std::move(s));
        c.segments.clear();
    }
    static int up(int n,int unit){return (n+unit-1)/unit*unit;}
    void place(Conversation& c,int offset,int size){
        c.offset=offset;c.reserved=size;
        resident.insert(std::upper_bound(resident.begin(),resident.end(),&c,
            [](const Conversation* a,const Conversation* b){return a->offset<b->offset;}),&c);
    }
    void leave(Conversation& c){
        resident.erase(std::find(resident.begin(),resident.end(),&c));c.offset=-1;c.reserved=0;
    }
    // The region of a conversation that holds, or is about to hold, `ids` IDs.
    int largest_region()const{return std::min(capacity,model_context);}
    int region_for(int ids)const{return std::min(largest_region(),up(ids+headroom,segment_ids));}
    int held()const{int n=0;for(const Conversation* r:resident)n+=r->reserved;return n;}
    // IDs of the pool that cannot be taken now: the regions of the conversations with a request running.
    int pinned(const Conversation* except=nullptr)const{
        int n=0;for(const Conversation* r:resident)if(r!=except && r->busy)n+=r->reserved;return n;
    }
    bool lane_available()const{
        for(const auto& l:lanes)if(!l->owner || !l->owner->busy)return true;
        return false;
    }
    // Move what a resident conversation holds to another offset. Source and target may overlap: offsets are
    // whole segments, so the copy goes by pieces no longer than the distance, in the direction that never
    // reads a cell it has already overwritten.
    void slide(Conversation& c,int to){
        const int from=c.offset,distance=std::abs(to-from),filled=c.pos;
        if(!distance)return;
        auto copy=[&](int at,int n){
            const size_t groups=size_t((at+n)/4-at/4);
            for(int l=0;l<11;++l){
                const KvLayer a=region(l,from),b=region(l,to);
                check(cudaMemcpyAsync(b.k+size_t(at)*cell_codes,a.k+size_t(at)*cell_codes,size_t(n)*cell_codes,cudaMemcpyDeviceToDevice),"move keys");
                check(cudaMemcpyAsync(b.v+size_t(at)*cell_codes,a.v+size_t(at)*cell_codes,size_t(n)*cell_codes,cudaMemcpyDeviceToDevice),"move values");
                check(cudaMemcpyAsync(b.ks+size_t(at)*16,a.ks+size_t(at)*16,size_t(n)*cell_scales,cudaMemcpyDeviceToDevice),"move key scales");
                check(cudaMemcpyAsync(b.vs+size_t(at)*16,a.vs+size_t(at)*16,size_t(n)*cell_scales,cudaMemcpyDeviceToDevice),"move value scales");
                if(groups)check(cudaMemcpyAsync(pooled_at(l,to)+size_t(at/4)*128,pooled_at(l,from)+size_t(at/4)*128,groups*256,cudaMemcpyDeviceToDevice),"move pool keys");
            }
        };
        if(to<from)for(int at=0;at<filled;at+=distance)copy(at,std::min(distance,filled-at));
        else if(filled)for(int at=(filled-1)/distance*distance;at>=0;at-=distance)copy(at,std::min(distance,filled-at));
        c.offset=to;
    }
    // Give c a region of `size` IDs (whole segments). Free space first, wherever it is; then the regions of
    // idle conversations, least recently used first: they go back to host memory. NoRoom when running
    // requests hold the rest. No conversation is in use while regions change.
    const char* ensure_region(Conversation& c,int size){
        if(current)throw std::logic_error("regions change with a conversation in use");
        if(size>largest_region())throw Refused("request larger than the context pool");
        if(c.offset>=0 && size<=c.reserved)return "kept";
        if(size>capacity-pinned(&c))throw NoRoom("context pool in use");
        const int own=c.offset>=0?c.reserved:0;
        bool evicted=false;
        while(capacity-held()+own<size){
            Conversation* victim=nullptr;
            for(Conversation* r:resident)if(r!=&c && !r->busy && (!victim || r->used<victim->used))victim=r;
            if(!victim)throw std::logic_error("context pool accounting");
            if(victim->slot>=0){load(*victim);park();}
            leave(*victim);evicted=true;
        }
        if(c.offset>=0){
            const auto it=std::find(resident.begin(),resident.end(),&c);
            const int end=it+1==resident.end()?capacity:(*(it+1))->offset;
            if(end-c.offset>=size){c.reserved=size;return evicted?"grown after eviction":"grown";}
        }
        // The smallest gap that holds it.
        int start=0,best=-1,width=0;
        auto gap=[&](int from,int to){if(to-from>=size && (best<0 || to-from<width)){best=from;width=to-from;}};
        for(const Conversation* r:resident){gap(start,r->offset);start=r->offset+r->reserved;}
        gap(start,capacity);
        const char* how="";
        if(best<0){
            // Enough free space, but in pieces: slide the regions together towards the start.
            int at=0;
            for(Conversation* r:resident){slide(*r,at);at+=r->reserved;}
            if(c.offset>=0){
                // ... and open the room after c: the regions that follow it move up, the last one first.
                const auto it=std::find(resident.begin(),resident.end(),&c);
                for(auto r=resident.end();r!=it+1;){--r;slide(**r,(*r)->offset+size-c.reserved);}
                c.reserved=size;
                return "grown after compaction";
            }
            best=at;how=" after compaction";
        }
        if(c.offset>=0){
            slide(c,best);
            resident.erase(std::find(resident.begin(),resident.end(),&c));
            place(c,best,size);
            return "moved";
        }
        place(c,best,size);
        if(c.pos>0){
            if(c.mirrored<c.pos)throw std::logic_error("conversation outside VRAM without a complete host copy");
            transfer(c,0,c.pos,false);
            return *how?"loaded after compaction":"loaded";
        }
        return *how?"new after compaction":"new";
    }
    // The request on the conversation in use is about to fill its region: one more segment.
    void grow(){
        Conversation& c=*current;
        const auto start=HostClock::now();
        unload();
        const char* how;
        try {how=ensure_region(c,std::min(largest_region(),c.reserved+segment_ids));}
        catch(...){load(c);throw;}
        load(c);
        {
            if(std::strcmp(how,"grown"))drain();
            std::cerr<<"session name="<<c.name<<" region="<<how<<" lane="<<c.slot<<" offset="<<c.offset<<" reserved="<<c.reserved<<" ids="<<pos<<" ms="<<1e3*since(start)<<'\n';
        }
    }
    // ---- Disk.
    struct FileHeader {char magic[8];uint64_t tag;int32_t pos,prev,prev2,nextn_valid,has_residual,history,checkpoints,segment;};
    std::filesystem::path file_of(const std::string& name)const{return session_dir/(name+".bjs");}
    // Runs on its own thread: reads only the conversation's host memory.
    static void write_conversation(Conversation* c,std::filesystem::path path,uint64_t tag) noexcept {
        bool ok=false;size_t bytes=0;
        const std::string partial=path.string()+".partial";
        if(FILE* f=std::fopen(partial.c_str(),"wb")){
            ::fchmod(fileno(f),0600);
            auto put=[&](const void* p,size_t n){bytes+=n;return n==0 || std::fwrite(p,1,n,f)==n;};
            int32_t saved=0;for(const auto& k:c->checkpoints)saved+=k->position>=0;
            const FileHeader h{{'B','J','N','S','E','S','1',0},tag,c->pos,c->prev,c->prev2,c->nextn_valid,c->has_residual,
                               int32_t(c->history.size()),saved,segment_ids};
            ok=put(&h,sizeof h) && put(c->history.data(),c->history.size()*sizeof(int)) && put(c->state.p,state_bytes)
               && put(c->ring.p,ring_bytes) && put(c->raw.p,raw_bytes) && put(c->residual.p,residual_bytes);
            for(const auto& k:c->checkpoints)if(ok && k->position>=0)
                ok=put(&k->position,sizeof(int)) && put(k->state.p,state_bytes) && put(k->ring.p,ring_bytes)
                   && put(k->raw.p,raw_bytes) && put(k->residual.p,residual_bytes);
            for(int s=0;ok && s*segment_ids<c->pos;++s){
                const size_t n=std::min(segment_ids,c->pos-s*segment_ids);
                const size_t groups=std::max(0,std::min(segment_ids/4,c->pos/4-s*(segment_ids/4)));
                for(int l=0;ok && l<11;++l){
                    const uint8_t* b=c->segments[s].p+l*layer_bytes;
                    ok=put(b+host_k,n*cell_codes) && put(b+host_v,n*cell_codes) && put(b+host_ks,n*cell_scales)
                       && put(b+host_vs,n*cell_scales) && put(b+host_pool,groups*256);
                }
            }
            ok=ok && std::fflush(f)==0 && ::fsync(fileno(f))==0;
            std::fclose(f);
            if(ok)ok=std::rename(partial.c_str(),path.c_str())==0;
            if(!ok)::unlink(partial.c_str());
        }
        c->file_bytes=bytes;c->written=ok?1:-1;
    }
    void forget(Conversation& c){
        c.pos=0;c.prev=c.prev2=248044;c.mirrored=0;c.nextn_valid=true;c.has_residual=false;
        c.history.clear();c.checkpoints.clear();recycle(c);
    }
    bool restore(Conversation& c){
        if(session_dir.empty() || !prefix_cache)return false;
        FILE* f=std::fopen(file_of(c.name).c_str(),"rb");
        if(!f)return false;
        auto get=[&](void* p,size_t n){return n==0 || std::fread(p,1,n,f)==n;};
        FileHeader h{};
        bool ok=get(&h,sizeof h) && !std::memcmp(h.magic,"BJNSES1",8) && h.tag==model_tag && h.segment==segment_ids
                && h.pos>0 && h.pos<=capacity && h.history>=0 && h.history<=capacity && h.checkpoints>=0 && h.checkpoints<=64;
        if(ok){
            c.history.resize(h.history);
            if(!c.state.p){c.state.allocate(state_bytes);c.ring.allocate(ring_bytes);c.raw.allocate(raw_bytes);c.residual.allocate(residual_bytes);}
            ok=get(c.history.data(),c.history.size()*sizeof(int)) && get(c.state.p,state_bytes) && get(c.ring.p,ring_bytes)
               && get(c.raw.p,raw_bytes) && get(c.residual.p,residual_bytes);
        }
        for(int k=0;ok && k<h.checkpoints;++k){
            c.checkpoints.emplace_back(new Checkpoint);Checkpoint& slot=*c.checkpoints.back();
            slot.state.allocate(state_bytes);slot.ring.allocate(ring_bytes);slot.raw.allocate(raw_bytes);slot.residual.allocate(residual_bytes);
            ok=get(&slot.position,sizeof(int)) && get(slot.state.p,state_bytes) && get(slot.ring.p,ring_bytes)
               && get(slot.raw.p,raw_bytes) && get(slot.residual.p,residual_bytes) && slot.position>0 && slot.position<=h.pos;
        }
        for(int s=0;ok && s*segment_ids<h.pos;++s){
            c.segments.push_back(take_segment());
            const size_t n=std::min(segment_ids,h.pos-s*segment_ids);
            const size_t groups=std::max(0,std::min(segment_ids/4,h.pos/4-s*(segment_ids/4)));
            for(int l=0;ok && l<11;++l){
                uint8_t* b=c.segments[s].p+l*layer_bytes;
                ok=get(b+host_k,n*cell_codes) && get(b+host_v,n*cell_codes) && get(b+host_ks,n*cell_scales)
                   && get(b+host_vs,n*cell_scales) && get(b+host_pool,groups*256);
            }
        }
        std::fclose(f);
        if(!ok){forget(c);return false;}
        // The file does not say which checkpoints were milestones: they are the ones taken at the end of
        // the block that crossed a multiple of milestone_ids.
        for(auto& k:c.checkpoints)k->milestone=k->position>=milestone_ids && k->position%milestone_ids<block_capacity;
        c.pos=c.mirrored=h.pos;c.prev=h.prev;c.prev2=h.prev2;c.nextn_valid=h.nextn_valid;c.has_residual=h.has_residual;
        return true;
    }
    // Send a conversation without a lane to disk on a writer thread.
    void save(Conversation& c){
        if(c.offset>=0)leave(c);
        drain();
        c.written=0;
        c.writer=std::thread(write_conversation,&c,file_of(c.name),model_tag);
    }
    // Finished writers: the file now holds the conversation, free its host memory.
    void reap(){
        for(auto it=conversations.begin();it!=conversations.end();){
            Conversation& c=*it->second;
            if(c.writer.joinable() && c.written!=0){
                c.writer.join();
                std::cerr<<"session name="<<c.name<<" saved="<<(c.written==1)<<" bytes="<<c.file_bytes<<'\n';
                if(c.written==1){saved[c.name]=std::move(c.history);recycle(c);it=conversations.erase(it);continue;}
                c.written=0;c.used=HostClock::now();   // stays in host memory; try again after another idle period
            }
            ++it;
        }
    }
    void sweep(){
        std::error_code ec;
        using Stamp=std::filesystem::file_time_type;
        std::vector<std::tuple<Stamp,uintmax_t,std::filesystem::path>> files;
        for(const auto& entry:std::filesystem::directory_iterator(session_dir,ec))
            if(entry.path().extension()==".bjs")files.emplace_back(entry.last_write_time(ec),entry.file_size(ec),entry.path());
        std::sort(files.begin(),files.end(),[](const auto& a,const auto& b){return std::get<0>(a)>std::get<0>(b);});
        const auto now=Stamp::clock::now();uintmax_t total=0;
        for(const auto& [stamp,size,path]:files){
            const double age=std::chrono::duration<double>(now-stamp).count();
            if(age>keep_for || total+size>disk_cap){
                std::filesystem::remove(path,ec);saved.erase(path.stem().string());
                std::cerr<<"session file="<<path.filename().string()<<" deleted age_s="<<age<<'\n';
            } else total+=size;
        }
    }
    size_t host_bytes()const{
        size_t total=0;
        for(const auto& [name,c]:conversations)if(!c->writer.joinable())total+=c->segments.size()*segment_bytes+c->checkpoints.size()*state_bytes;
        return total;
    }
    // Housekeeping. `quiet`: no request is running or waiting; otherwise it runs
    // between quanta every few seconds and skips what would stall them.
    void idle(bool quiet=true){
        if(current)unload();
        if(prefix_cache){
            for(auto& [name,c]:conversations){
                // While a request runs, the NextN cells of its last two positions are still to be written.
                const int upto=c->busy?c->pos-2:c->pos;
                if(c->offset>=0 && c->slot>=0 && c->mirrored<upto){transfer(*c,c->mirrored,upto,true);c->mirrored=upto;}
            }
            drain();
        }
        reap();
        // Page-locking a segment takes ~0.3 s: prepare spares while nothing waits.
        if(quiet && prefix_cache && int(spare.size())<spare_target){Pinned s;s.allocate(segment_bytes);spare.push_back(std::move(s));}
        // Host memory above the cap: the conversation outside VRAM that was used
        // longest ago goes to disk, or is forgotten when there is no disk.
        while(host_bytes()>host_cap){
            Conversation* oldest=nullptr;
            for(auto& [name,c]:conversations)
                if(!c->busy && c->offset<0 && !c->writer.joinable() && !c->segments.empty() && (!oldest || c->used<oldest->used))oldest=c.get();
            if(!oldest)break;
            if(!session_dir.empty() && prefix_cache && oldest->pos>0)save(*oldest);
            else{
                const std::string name=oldest->name;
                std::cerr<<"session name="<<name<<" forgotten host_cap\n";
                if(oldest->slot>=0)lanes[oldest->slot]->owner=nullptr;
                recycle(*oldest);conversations.erase(name);
            }
        }
        if(session_dir.empty())return;
        for(auto it=conversations.begin();it!=conversations.end();){
            Conversation& c=*it->second;
            if(!c.busy && !c.writer.joinable() && since(c.used)>spill_after){
                if(c.slot>=0){load(c);park();}
                if(c.pos>0 && prefix_cache)save(c);
                else{if(c.offset>=0)leave(c);recycle(c);it=conversations.erase(it);continue;}
            }
            ++it;
        }
        if(since(swept)>60){sweep();swept=HostClock::now();}
    }
    // ---- Routing for requests that do not name a conversation ("R tag ...").
    // The conversation that already holds most of the prompt continues, unless
    // that would throw away a large part of another conversation: at least half
    // of the prompt must be cached, and what is discarded must be at most 8192
    // IDs or at most as much as is kept. Otherwise a new conversation starts.
    std::map<std::string,std::vector<int>> saved;   // token history of the conversations on disk
    int auto_counter=0;
    static bool continues(size_t common,size_t prompt,size_t held){
        return common>=size_t(min_reuse) && 2*common>=prompt && held-common<=std::max<size_t>(8192,common);
    }
    static size_t shared(const std::vector<int>& a,const std::vector<int>& b){
        return size_t(std::mismatch(a.begin(),a.begin()+std::min(a.size(),b.size()),b.begin()).first-a.begin());
    }
    // widest: the longest beginning of the prompt that any conversation in memory holds, whether or not it can
    // continue (for the request log: what a new conversation reads again although the engine has it).
    // A prompt that begins with the whole prompt of a request still running (a client that asks again, or
    // sends the next turn early) waits for that request (Busy) when it is long: a second conversation would
    // read it all again. Requests that only share a beginning run side by side, each in its conversation.
    std::string owner_of(const std::vector<int>& prompt,int* widest){
        if(current)unload();
        std::string best;size_t most=0;*widest=0;
        for(const auto& [name,c]:conversations){
            const size_t common=shared(prompt,c->history);
            *widest=std::max(*widest,int(common));
            if(c->busy){
                if(!c->asked)continue;
                const size_t same=shared(prompt,*c->asked);
                *widest=std::max(*widest,int(same));
                if(same>=wait_floor && same+min_reuse>=c->asked->size())throw Busy("conversation busy");
                continue;
            }
            if(common>most && continues(common,prompt.size(),c->history.size())){most=common;best=name;}
        }
        for(const auto& [name,held]:saved){
            if(conversations.count(name))continue;
            const size_t common=shared(prompt,held);
            if(common>most && continues(common,prompt.size(),held.size())){most=common;best=name;}
        }
        return best;
    }
    std::string next_auto()const{
        for(int n=auto_counter+1;;++n){
            const std::string name="auto"+std::to_string(n);
            if(!conversations.count(name) && !saved.count(name))return name;
        }
    }
    void index_saved(){
        std::error_code ec;
        for(const auto& entry:std::filesystem::directory_iterator(session_dir,ec)){
            if(entry.path().extension()!=".bjs")continue;
            FILE* f=std::fopen(entry.path().c_str(),"rb");
            if(!f)continue;
            FileHeader h{};std::vector<int> held;
            if(std::fread(&h,1,sizeof h,f)==sizeof h && !std::memcmp(h.magic,"BJNSES1",8) && h.tag==model_tag && h.history>0 && h.history<=capacity){
                held.resize(h.history);
                if(std::fread(held.data(),sizeof(int),held.size(),f)==held.size())saved[entry.path().stem().string()]=std::move(held);
            }
            std::fclose(f);
        }
    }
    // Make `name` the current conversation, with a region for the `ids` IDs it is about to hold.
    void select(const std::string& name,int ids){
        const auto start=HostClock::now();
        const char* origin="memory";
        auto found=conversations.find(name);
        if(found==conversations.end()){
            std::unique_ptr<Conversation> fresh(new Conversation);fresh->name=name;
            origin=restore(*fresh)?"disk":"new";
            found=conversations.emplace(name,std::move(fresh)).first;
        }
        Conversation& c=*found->second;
        if(c.busy)throw Busy("conversation busy");
        if(c.writer.joinable()){c.writer.join();c.written=0;}   // it returns before its save finished: keep it in memory
        if(current)unload();
        const int size=asked_size=region_for(std::max(ids,c.pos));
        const bool had_lane=c.slot>=0;
        const char* how;
        try {
            if(!had_lane && !lane_available())throw Busy("every lane is generating");
            how=ensure_region(c,size);
            if(had_lane)load(c);else enter(c);
        } catch(...) {
            // It has to wait or was refused: a conversation that holds nothing yet leaves no trace.
            if(c.pos==0 && c.slot<0){if(c.offset>=0)leave(c);conversations.erase(found);}
            throw;
        }
        c.used=HostClock::now();
        if(!had_lane || how[0]!='k'){
            drain();
            std::cerr<<"session name="<<name<<" origin="<<origin<<" region="<<how<<" lane="<<c.slot<<" offset="<<c.offset
                     <<" reserved="<<c.reserved<<" ids="<<pos<<" ms="<<1e3*since(start)<<'\n';
        }
    }
    Conversation& known(const std::string& name){
        const auto it=conversations.find(name);
        if(it==conversations.end())throw Refused("unknown conversation");
        return *it->second;
    }
    // Administrative requests. PARK: out of VRAM, kept in host memory. SPILL: to disk now. DROP: forget.
    Conversation& idle_one(const std::string& name){
        Conversation& c=known(name);
        if(c.busy)throw Refused("conversation busy");
        if(current)unload();
        if(c.slot>=0){load(c);park();}
        return c;
    }
    double park_now(const std::string& name){
        const auto start=HostClock::now();
        Conversation& c=idle_one(name);
        if(c.offset>=0)leave(c);
        return 1e3*since(start);
    }
    std::pair<size_t,double> spill_now(const std::string& name){
        if(session_dir.empty() || !prefix_cache)throw Refused("no session directory");
        const auto start=HostClock::now();
        Conversation& c=idle_one(name);
        if(!c.writer.joinable()){
            if(c.pos<=0)throw Refused("empty conversation");
            save(c);
        }
        c.writer.join();
        const size_t bytes=c.file_bytes;
        if(c.written!=1){c.written=0;throw Refused("saving the conversation failed");}
        saved[name]=std::move(c.history);
        recycle(c);conversations.erase(name);   // the file now holds it
        return {bytes,1e3*since(start)};
    }
    void drop(const std::string& name){
        const auto it=conversations.find(name);
        if(it!=conversations.end()){
            Conversation& c=*it->second;
            if(c.busy)throw Refused("conversation busy");
            if(current)unload();
            if(c.writer.joinable())c.writer.join();
            if(c.slot>=0)lanes[c.slot]->owner=nullptr;
            if(c.offset>=0)leave(c);
            recycle(c);conversations.erase(it);
        }
        if(!session_dir.empty()){std::error_code ec;std::filesystem::remove(file_of(name),ec);}
        saved.erase(name);
    }
    int report(std::ostream& out){
        if(current)unload();
        int count=0;
        for(const auto& [name,c]:conversations){
            out<<"SESSION "<<name<<' '<<(c->writer.joinable()?"saving":c->offset>=0?"vram":"ram")<<" ids="<<c->pos
               <<" offset="<<c->offset<<" reserved="<<c->reserved<<" lane="<<c->slot<<" host_mb="<<c->segments.size()*segment_bytes/1000000
               <<" idle_s="<<since(c->used)<<(c->busy?" busy":"")<<'\n';
            ++count;
        }
        if(!session_dir.empty()){
            std::error_code ec;const auto now=std::filesystem::file_time_type::clock::now();
            for(const auto& entry:std::filesystem::directory_iterator(session_dir,ec)){
                if(entry.path().extension()!=".bjs" || conversations.count(entry.path().stem().string()))continue;
                out<<"SESSION "<<entry.path().stem().string()<<" disk bytes="<<entry.file_size(ec)
                   <<" age_s="<<std::chrono::duration<double>(now-entry.last_write_time(ec)).count()<<'\n';
                ++count;
            }
        }
        return count;
    }
    // Saved conversations are only valid for these weights and this state layout.
    uint64_t fingerprint(const std::filesystem::path& index)const{
        uint64_t h=1469598103934665603ull;
        auto mix=[&](const uint8_t* p,size_t n){for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}};
        std::ifstream f(index,std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
        mix(reinterpret_cast<const uint8_t*>(text.data()),text.size());
        for(const Mapping* m:{&weights.maps,&weights.expert_map})
            for(int i=0;i<64;++i)mix(m->base+(m->bytes-4096)/63*i,4096);
        const uint8_t profile[]={1,1,2 /* layout version */};
        mix(profile,sizeof profile);
        return h;
    }
    void open_sessions(const std::filesystem::path& index){
        room=capacity;
        if(const char* v=std::getenv("BJN_SM75_SPILL_SECONDS"))spill_after=std::atof(v);
        if(const char* v=std::getenv("BJN_SM75_KEEP_SECONDS"))keep_for=std::atof(v);
        if(const char* v=std::getenv("BJN_SM75_DISK_GB"))disk_cap=uintmax_t(std::atof(v)*double(1ull<<30));
        if(const char* v=std::getenv("BJN_SM75_HOST_GB"))host_cap=size_t(std::atof(v)*double(1ull<<30));
        spare_target=std::min(64,capacity/segment_ids+1);
        if(const char* v=std::getenv("BJN_SM75_SPARE_SEGMENTS"))spare_target=std::atoi(v);
        if(const char* dir=std::getenv("BJN_SM75_SESSION_DIR")){
            session_dir=dir;
            std::filesystem::create_directories(session_dir);
            std::filesystem::permissions(session_dir,std::filesystem::perms::owner_all);
            model_tag=fingerprint(index);
            index_saved();
        }
    }
    // Orderly stop: every conversation goes to disk so that a restart keeps the caches.
    int save_all(){
        if(session_dir.empty() || !prefix_cache)return 0;
        if(current)unload();
        int saved=0;
        for(auto& [name,c]:conversations){
            if(c->busy)continue;
            if(c->writer.joinable()){c->writer.join();saved+=c->written==1;continue;}
            if(c->slot>=0){load(*c);park();}
            if(c->pos<=0)continue;
            save(*c);c->writer.join();saved+=c->written==1;
        }
        return saved;
    }
    // The state of a failed request is undefined: forget its conversation.
    void abandon(Job& j){
        if(!j.conv){reset();return;}
        const std::string name=j.conv->name;
        j.conv->busy=false;j.conv=nullptr;
        drop(name);
    }
    void close_sessions(){for(auto& [name,c]:conversations)if(c->writer.joinable())c->writer.join();}
