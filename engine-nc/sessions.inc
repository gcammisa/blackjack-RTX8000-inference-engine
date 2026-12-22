// Members of Engine (included inside the class): host-RAM mirroring, eviction to RAM, turn-taking
// suspension when active requests exceed the pool, and disk persistence (BJN_NC_SESSION_DIR / SAVE_ON_EXIT).
    static constexpr int SEG_PAGES = 64, SEG_IDS = SEG_PAGES * PAGE;        // 16,384 cells per pinned host segment
    static constexpr size_t OFF_KC = 0, OFF_VC = size_t(PAGE) * KV_CODES,
                            OFF_KS = 2 * OFF_VC, OFF_VS = OFF_KS + size_t(PAGE) * 16,
                            OFF_IC = OFF_VS + size_t(PAGE) * 16, OFF_IS = OFF_IC + size_t(PAGE) * ID,
                            PAGE_LAYER_BYTES = OFF_IS + size_t(PAGE) * 4,
                            PAGE_BYTES = DSA_LAYERS * PAGE_LAYER_BYTES,
                            SEG_BYTES = size_t(SEG_PAGES) * PAGE_BYTES;      // 68.5 MiB per pinned segment
    static constexpr size_t STATE_BYTES = LANE_STATE * 4;

    std::vector<Pinned> spare;
    std::map<std::string, std::vector<int>> saved;    // token histories of conversations on disk
    std::filesystem::path session_dir;
    uint64_t model_tag = 0;
    size_t host_cap = size_t(96) << 30;
    uintmax_t disk_cap = 200ull << 30;
    double spill_after = 3600, keep_for = 7 * 86400;
    int spare_target = 0;
    Clock::time_point swept = Clock::now();

    void drain() { check(cudaStreamSynchronize(cudaStreamPerThread), "finish session transfer"); }
    Pinned take_segment() {
        if (!spare.empty()) { Pinned s = std::move(spare.back()); spare.pop_back(); return s; }
        Pinned s; s.allocate(SEG_BYTES); return s;
    }
    void recycle(Conversation& c) {
        for (auto& s : c.segments) if (int(spare.size()) < std::max(32, spare_target)) spare.push_back(std::move(s));
        c.segments.clear();
    }
    size_t host_bytes() const {
        size_t total = host_kv_mem.bytes;
        for (const auto& [name, c] : conversations)
            if (!c->writer.joinable())
                total += c->segments.size() * SEG_BYTES + (c->state.p ? STATE_BYTES : 0) + c->checkpoints.size() * STATE_BYTES;
        return total;
    }
    // Mirror KV + indexer keys for cells [from, to) between resident pages (VRAM/mapped host KV) and pinned host segments.
    void transfer(Conversation& c, int from, int to, bool to_host) {
        if (to <= from) return;
        auto move = [&](void* host, void* dev, size_t bytes) {
            if (!bytes) return;
            check(to_host ? cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread)
                          : cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread),
                  "transfer kv");
        };
        auto move_h2h = [&](void* seg, void* mapped_h, size_t bytes) {
            if (!bytes) return;
            check(to_host ? cudaMemcpyAsync(seg, mapped_h, bytes, cudaMemcpyHostToHost, cudaStreamPerThread)
                          : cudaMemcpyAsync(mapped_h, seg, bytes, cudaMemcpyHostToHost, cudaStreamPerThread),
                  "transfer host kv");
        };
        for (int p = from / PAGE; p * PAGE < to; ++p) {
            const int s = p / SEG_PAGES, slot = p % SEG_PAGES;
            if (to_host) { while (int(c.segments.size()) <= s) c.segments.push_back(take_segment()); }
            else if (s >= int(c.segments.size())) throw std::logic_error("conversation has no host copy");
            const int first = p * PAGE, lo = std::max(from, first), hi = std::min(to, first + PAGE);
            const size_t at = size_t(lo - first), n = size_t(hi - lo);
            const size_t icell0 = size_t(c.pages[p]) * PAGE + at;
            const int kpg = c.kv_pages[p];
            const bool kv_in_vram = kpg >= 0;
            const size_t kcell0 = kv_in_vram ? (size_t(kpg) * PAGE + at) : icell0;
            for (int l = 0; l < DSA_LAYERS; ++l) {
                uint8_t* h = c.segments[s].as<uint8_t>() + (size_t(slot) * DSA_LAYERS + l) * PAGE_LAYER_BYTES;
                const KvLayer& d = kv[l];
                if (kv_in_vram) {
                    move(h + OFF_KC + at * KV_CODES, d.kc + kcell0 * KV_CODES, n * KV_CODES);
                    move(h + OFF_VC + at * KV_CODES, d.vc + kcell0 * KV_CODES, n * KV_CODES);
                    move(h + OFF_KS + at * 16, d.ks + kcell0 * 8, n * 16);
                    move(h + OFF_VS + at * 16, d.vs + kcell0 * 8, n * 16);
                } else {
                    const KvHostLayer& kh = kv_host[l];
                    move_h2h(h + OFF_KC + at * KV_CODES, kh.kc + kcell0 * KV_CODES, n * KV_CODES);
                    move_h2h(h + OFF_VC + at * KV_CODES, kh.vc + kcell0 * KV_CODES, n * KV_CODES);
                    move_h2h(h + OFF_KS + at * 16, kh.ks + kcell0 * 8, n * 16);
                    move_h2h(h + OFF_VS + at * 16, kh.vs + kcell0 * 8, n * 16);
                }
                move(h + OFF_IC + at * ID, d.ic + icell0 * ID, n * ID);
                move(h + OFF_IS + at * 4, d.is + icell0, n * 4);
            }
        }
    }
    void release_all_pages(Conversation& c) {
        free_pages.insert(free_pages.end(), c.pages.begin(), c.pages.end());
        c.pages.clear();
        for (int kp : c.kv_pages) if (kp >= 0) free_vram_kv.push_back(kp);
        c.kv_pages.clear();
        c.vram_kv_count = 0;
    }
    // Demote one VRAM KV page of the LRU idle conversation to zero-copy mapped host RAM, keeping its index in VRAM.
    bool demote_one_vram_kv(const Conversation* keep) {
        Conversation* victim = nullptr;
        for (auto& [name, c] : conversations)
            if (c.get() != keep && !c->busy && c->vram_kv_count > 0 && (!victim || c->used < victim->used)) victim = c.get();
        if (!victim) return false;
        const int P = int(victim->pages.size());
        int k = -1;
        // Prefer demoting middle/older pages after the first 4 sink pages so attention sinks stay hot longest.
        for (int i = std::min(4, P); i < P; ++i) if (victim->kv_pages[i] >= 0) { k = i; break; }
        if (k < 0) for (int i = 0; i < std::min(4, P); ++i) if (victim->kv_pages[i] >= 0) { k = i; break; }
        if (k < 0) return false;
        const int idx_p = victim->pages[k], kv_p = victim->kv_pages[k];
        const int first = k * PAGE, hi = std::min(int(victim->history.size()), first + PAGE);
        const size_t n = hi > first ? size_t(hi - first) : 0;
        if (n > 0) {
            const size_t vcell = size_t(kv_p) * PAGE, hcell = size_t(idx_p) * PAGE;
            for (int l = 0; l < DSA_LAYERS; ++l) {
                const KvLayer& d = kv[l];
                const KvHostLayer& kh = kv_host[l];
                check(cudaMemcpyAsync(kh.kc + hcell * KV_CODES, d.kc + vcell * KV_CODES, n * KV_CODES, cudaMemcpyDeviceToHost, cudaStreamPerThread), "demote kc");
                check(cudaMemcpyAsync(kh.vc + hcell * KV_CODES, d.vc + vcell * KV_CODES, n * KV_CODES, cudaMemcpyDeviceToHost, cudaStreamPerThread), "demote vc");
                check(cudaMemcpyAsync(kh.ks + hcell * 8, d.ks + vcell * 8, n * 16, cudaMemcpyDeviceToHost, cudaStreamPerThread), "demote ks");
                check(cudaMemcpyAsync(kh.vs + hcell * 8, d.vs + vcell * 8, n * 16, cudaMemcpyDeviceToHost, cudaStreamPerThread), "demote vs");
            }
        }
        victim->kv_pages[k] = -1;
        --victim->vram_kv_count;
        if (victim->lane >= 0) lanes[victim->lane]->synced = std::min(lanes[victim->lane]->synced, k);
        free_vram_kv.push_back(kv_p);
        return true;
    }
    // Promote an active conversation's host-RAM KV pages back to VRAM (sinks first, then most recent pages).
    void promote_kv(Conversation& c) {
        if (vram_kv_pages <= 0 || c.vram_kv_count >= int(c.pages.size())) return;
        const int P = int(c.pages.size());
        auto promote_page = [&](int k) -> bool {
            if (c.kv_pages[k] >= 0) return true;
            if (free_vram_kv.empty() && !demote_one_vram_kv(&c)) return false;
            const int kv_p = free_vram_kv.back(); free_vram_kv.pop_back();
            const int idx_p = c.pages[k];
            const int first = k * PAGE, hi = std::min(int(c.history.size()), first + PAGE);
            const size_t n = hi > first ? size_t(hi - first) : 0;
            if (n > 0) {
                const size_t vcell = size_t(kv_p) * PAGE, hcell = size_t(idx_p) * PAGE;
                for (int l = 0; l < DSA_LAYERS; ++l) {
                    const KvLayer& d = kv[l];
                    const KvHostLayer& kh = kv_host[l];
                    check(cudaMemcpyAsync(d.kc + vcell * KV_CODES, kh.kc + hcell * KV_CODES, n * KV_CODES, cudaMemcpyHostToDevice, cudaStreamPerThread), "promote kc");
                    check(cudaMemcpyAsync(d.vc + vcell * KV_CODES, kh.vc + hcell * KV_CODES, n * KV_CODES, cudaMemcpyHostToDevice, cudaStreamPerThread), "promote vc");
                    check(cudaMemcpyAsync(d.ks + vcell * 8, kh.ks + hcell * 8, n * 16, cudaMemcpyHostToDevice, cudaStreamPerThread), "promote ks");
                    check(cudaMemcpyAsync(d.vs + vcell * 8, kh.vs + hcell * 8, n * 16, cudaMemcpyHostToDevice, cudaStreamPerThread), "promote vs");
                }
            }
            c.kv_pages[k] = kv_p;
            ++c.vram_kv_count;
            if (c.lane >= 0) lanes[c.lane]->synced = std::min(lanes[c.lane]->synced, k);
            return true;
        };
        const int sinks = std::min(4, P);
        for (int k = 0; k < sinks; ++k) if (!promote_page(k)) return;
        for (int k = P - 1; k >= sinks; --k) if (!promote_page(k)) return;
    }
    void park(Conversation& c) {
        if (c.lane < 0) return;
        if (!c.state.p) c.state.allocate(STATE_BYTES);
        check(cudaMemcpyAsync(c.state.p, lanes[c.lane]->state.p, STATE_BYTES, cudaMemcpyDeviceToHost, cudaStreamPerThread), "park state");
        lanes[c.lane]->owner = nullptr; lanes[c.lane]->has_h = false; c.lane = -1;
    }
    void leave_vram(Conversation& c) {
        if (c.pages.empty()) return;
        const int pos = int(c.history.size());
        if (c.mirrored < pos) { transfer(c, c.mirrored, pos, true); c.mirrored = pos; }
        if (c.lane >= 0) park(c);
        drain();
        release_all_pages(c);
    }
    // Evict least-recently-used idle resident conversation to host RAM (not forgotten!).
    bool evict(const Conversation* keep) {
        Conversation* victim = nullptr;
        for (auto& [name, c] : conversations)
            if (c.get() != keep && !c->busy && !c->pages.empty() && (!victim || c->used < victim->used)) victim = c.get();
        if (!victim) return false;
        leave_vram(*victim);
        std::cerr << "session name=" << victim->name << " parked_ram ids=" << victim->history.size() << '\n';
        return true;
    }
    int pages_for(int cells) const { return (std::min(cells, context_cap) + PAGE - 1) / PAGE; }
    int pinned_pages(const Conversation* except = nullptr) const {
        int n = 0;
        for (const auto& [name, c] : conversations) if (c.get() != except && c->busy) n += int(c->pages.size());
        return n;
    }
    bool take_pages(Conversation& c, int cells) {
        const int need = pages_for(cells);
        if (int(c.pages.size()) >= need) return true;
        if (need > pages_total - pinned_pages(&c)) return false;
        while (int(c.pages.size()) < need) {
            if (free_pages.empty() && !evict(&c)) return false;
            const int idx_p = free_pages.back(); free_pages.pop_back();
            int kv_p = -1;
            if (vram_kv_pages > 0) {
                if (free_vram_kv.empty()) demote_one_vram_kv(&c);
                if (!free_vram_kv.empty()) { kv_p = free_vram_kv.back(); free_vram_kv.pop_back(); ++c.vram_kv_count; }
            }
            c.pages.push_back(idx_p);
            c.kv_pages.push_back(kv_p);
        }
        return true;
    }
    void forget(Conversation& c) {
        if (c.writer.joinable()) c.writer.join();
        release_all_pages(c);
        if (c.lane >= 0) { lanes[c.lane]->owner = nullptr; lanes[c.lane]->has_h = false; c.lane = -1; }
        recycle(c);
        const std::string name = c.name;
        conversations.erase(name);
    }
    bool lane_available() const {
        for (const auto& l : lanes) if (!l->owner || !l->owner->busy) return true;
        return false;
    }
    void enter(Conversation& c) {
        if (c.lane >= 0) return;
        int slot = -1;
        for (size_t i = 0; i < lanes.size() && slot < 0; ++i) if (!lanes[i]->owner) slot = int(i);
        if (slot < 0) {
            Conversation* victim = nullptr;
            for (auto& l : lanes) if (!l->owner->busy && (!victim || l->owner->used < victim->used)) victim = l->owner;
            if (!victim) throw Busy("every lane is in use");
            slot = victim->lane; park(*victim); drain();
        }
        Lane& l = *lanes[slot];
        l.owner = &c; l.synced = 0; l.has_h = false; c.lane = slot;
        if (!c.history.empty() && c.state.p)
            check(cudaMemcpyAsync(l.state.p, c.state.p, STATE_BYTES, cudaMemcpyHostToDevice, cudaStreamPerThread), "resume state");
    }

    // ---- Disk persistence
    struct FileHeader { char magic[8]; uint64_t tag; int32_t pos, checkpoints, page_cells, reserved; };
    std::filesystem::path file_of(const std::string& name) const { return session_dir / (name + ".bjs"); }
    static void write_conversation(Conversation* c, std::filesystem::path path, uint64_t tag) noexcept {
        bool ok = false; size_t bytes = 0;
        const std::string partial = path.string() + ".partial";
        if (FILE* f = std::fopen(partial.c_str(), "wb")) {
            ::fchmod(fileno(f), 0600);
            auto put = [&](const void* p, size_t n) { bytes += n; return n == 0 || std::fwrite(p, 1, n, f) == n; };
            int32_t saved_ck = 0;
            for (const auto& k : c->checkpoints) saved_ck += k->position >= 0;
            const int32_t pos = int32_t(c->history.size());
            const FileHeader h{{'B','J','N','N','C','0','1',0}, tag, pos, saved_ck, PAGE, 0};
            ok = put(&h, sizeof h) && put(c->history.data(), size_t(pos) * sizeof(int)) && put(c->state.p, STATE_BYTES);
            for (const auto& k : c->checkpoints) if (ok && k->position >= 0) {
                const int32_t m = k->milestone ? 1 : 0;
                ok = put(&k->position, sizeof(int32_t)) && put(&m, sizeof(int32_t)) && put(k->state.p, STATE_BYTES);
            }
            for (int p = 0; ok && p * PAGE < pos; ++p) {
                const size_t n = size_t(std::min(PAGE, pos - p * PAGE));
                const int s = p / SEG_PAGES, slot = p % SEG_PAGES;
                for (int l = 0; ok && l < DSA_LAYERS; ++l) {
                    const uint8_t* b = c->segments[s].as<uint8_t>() + (size_t(slot) * DSA_LAYERS + l) * PAGE_LAYER_BYTES;
                    ok = put(b + OFF_KC, n * KV_CODES) && put(b + OFF_VC, n * KV_CODES)
                      && put(b + OFF_KS, n * 16) && put(b + OFF_VS, n * 16)
                      && put(b + OFF_IC, n * ID) && put(b + OFF_IS, n * 4);
                }
            }
            ok = ok && std::fflush(f) == 0 && ::fsync(fileno(f)) == 0;
            std::fclose(f);
            if (ok) ok = std::rename(partial.c_str(), path.c_str()) == 0;
            if (!ok) ::unlink(partial.c_str());
        }
        c->file_bytes = bytes; c->written = ok ? 1 : -1;
    }
    bool restore(Conversation& c) {
        if (session_dir.empty()) return false;
        FILE* f = std::fopen(file_of(c.name).c_str(), "rb");
        if (!f) return false;
        auto get = [&](void* p, size_t n) { return n == 0 || std::fread(p, 1, n, f) == n; };
        FileHeader h{};
        bool ok = get(&h, sizeof h) && !std::memcmp(h.magic, "BJNNC01", 8) && h.tag == model_tag
               && h.page_cells == PAGE && h.pos > 0 && h.pos <= context_cap && h.checkpoints >= 0 && h.checkpoints <= 64;
        if (ok) {
            c.history.resize(h.pos);
            if (!c.state.p) c.state.allocate(STATE_BYTES);
            ok = get(c.history.data(), size_t(h.pos) * sizeof(int)) && get(c.state.p, STATE_BYTES);
        }
        for (int k = 0; ok && k < h.checkpoints; ++k) {
            c.checkpoints.emplace_back(new Checkpoint);
            Checkpoint& slot = *c.checkpoints.back();
            slot.state.allocate(STATE_BYTES);
            int32_t m = 0;
            ok = get(&slot.position, sizeof(int32_t)) && get(&m, sizeof(int32_t)) && get(slot.state.p, STATE_BYTES)
              && slot.position > 0 && slot.position <= h.pos;
            slot.milestone = m != 0;
        }
        for (int p = 0; ok && p * PAGE < h.pos; ++p) {
            const int s = p / SEG_PAGES, slot = p % SEG_PAGES;
            while (int(c.segments.size()) <= s) c.segments.push_back(take_segment());
            const size_t n = size_t(std::min(PAGE, h.pos - p * PAGE));
            for (int l = 0; ok && l < DSA_LAYERS; ++l) {
                uint8_t* b = c.segments[s].as<uint8_t>() + (size_t(slot) * DSA_LAYERS + l) * PAGE_LAYER_BYTES;
                ok = get(b + OFF_KC, n * KV_CODES) && get(b + OFF_VC, n * KV_CODES)
                  && get(b + OFF_KS, n * 16) && get(b + OFF_VS, n * 16)
                  && get(b + OFF_IC, n * ID) && get(b + OFF_IS, n * 4);
            }
        }
        std::fclose(f);
        if (!ok) { c.history.clear(); c.checkpoints.clear(); c.mirrored = 0; recycle(c); return false; }
        c.mirrored = h.pos;
        return true;
    }
    void save(Conversation& c) {
        leave_vram(c);
        if (!c.state.p) c.state.allocate(STATE_BYTES);
        c.written = 0;
        c.writer = std::thread(write_conversation, &c, file_of(c.name), model_tag);
    }
    void reap() {
        for (auto it = conversations.begin(); it != conversations.end();) {
            Conversation& c = *it->second;
            if (c.writer.joinable() && c.written != 0) {
                c.writer.join();
                std::cerr << "session name=" << c.name << " saved=" << (c.written == 1) << " bytes=" << c.file_bytes << '\n';
                if (c.written == 1) { saved[c.name] = std::move(c.history); recycle(c); it = conversations.erase(it); continue; }
                c.written = 0; c.used = Clock::now();
            }
            ++it;
        }
    }
    void sweep() {
        std::error_code ec;
        using Stamp = std::filesystem::file_time_type;
        std::vector<std::tuple<Stamp, uintmax_t, std::filesystem::path>> files;
        for (const auto& entry : std::filesystem::directory_iterator(session_dir, ec))
            if (entry.path().extension() == ".bjs") files.emplace_back(entry.last_write_time(ec), entry.file_size(ec), entry.path());
        std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
        const auto now = Stamp::clock::now();
        uintmax_t total = 0;
        for (const auto& [stamp, size, path] : files) {
            const double age = std::chrono::duration<double>(now - stamp).count();
            if (age > keep_for || total + size > disk_cap) {
                std::filesystem::remove(path, ec);
                saved.erase(path.stem().string());
                std::cerr << "session file=" << path.filename().string() << " deleted age_s=" << age << '\n';
            } else total += size;
        }
    }
    void index_saved() {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(session_dir, ec)) {
            if (entry.path().extension() != ".bjs") continue;
            FILE* f = std::fopen(entry.path().c_str(), "rb");
            if (!f) continue;
            FileHeader h{}; std::vector<int> held;
            if (std::fread(&h, 1, sizeof h, f) == sizeof h && !std::memcmp(h.magic, "BJNNC01", 8)
                && h.tag == model_tag && h.page_cells == PAGE && h.pos > 0 && h.pos <= context_cap) {
                held.resize(h.pos);
                if (std::fread(held.data(), sizeof(int), held.size(), f) == held.size())
                    saved[entry.path().stem().string()] = std::move(held);
            }
            std::fclose(f);
        }
    }
    void open_sessions() {
        if (const char* v = std::getenv("BJN_NC_SPILL_SECONDS")) spill_after = std::atof(v);
        if (const char* v = std::getenv("BJN_NC_KEEP_SECONDS")) keep_for = std::atof(v);
        if (const char* v = std::getenv("BJN_NC_DISK_GB")) disk_cap = uintmax_t(std::atof(v) * double(1ull << 30));
        if (const char* v = std::getenv("BJN_NC_HOST_GB")) host_cap = size_t(std::atof(v) * double(1ull << 30));
        spare_target = std::min(32, pages_total / SEG_PAGES + 1);
        if (const char* v = std::getenv("BJN_NC_SPARE_SEGMENTS")) spare_target = std::atoi(v);
        model_tag = M.g.fingerprint() ^ 0x4E433031ULL;
        if (const char* dir = std::getenv("BJN_NC_SESSION_DIR")) {
            session_dir = dir;
            std::filesystem::create_directories(session_dir);
            std::filesystem::permissions(session_dir, std::filesystem::perms::owner_all);
            index_saved();
        }
    }
    void idle(bool quiet = true) {
        for (auto& [name, c] : conversations) {
            const int upto = int(c->history.size());
            if (!c->pages.empty() && c->mirrored < upto) { transfer(*c, c->mirrored, upto, true); c->mirrored = upto; }
        }
        drain();
        reap();
        if (quiet && int(spare.size()) < spare_target) { Pinned s; s.allocate(SEG_BYTES); spare.push_back(std::move(s)); }
        while (host_bytes() > host_cap) {
            Conversation* oldest = nullptr;
            for (auto& [name, c] : conversations)
                if (!c->busy && c->pages.empty() && !c->writer.joinable() && !c->segments.empty() && (!oldest || c->used < oldest->used))
                    oldest = c.get();
            if (!oldest) break;
            if (!session_dir.empty() && !oldest->history.empty()) save(*oldest);
            else { std::cerr << "session name=" << oldest->name << " forgotten host_cap\n"; forget(*oldest); }
        }
        if (session_dir.empty()) return;
        for (auto it = conversations.begin(); it != conversations.end();) {
            Conversation& c = *it->second;
            if (!c.busy && !c.writer.joinable() && seconds_since(c.used) > spill_after) {
                if (!c.history.empty()) { save(c); ++it; continue; }
                ++it; forget(c); continue;
            }
            ++it;
        }
        if (seconds_since(swept) > 60) { sweep(); swept = Clock::now(); }
    }
    int save_all() {
        if (session_dir.empty()) return 0;
        int n = 0;
        for (auto& [name, c] : conversations) {
            if (c->busy) continue;
            if (c->writer.joinable()) { c->writer.join(); n += c->written == 1; continue; }
            if (c->history.empty()) continue;
            save(*c); c->writer.join(); n += c->written == 1;
        }
        return n;
    }
    void close_sessions() { for (auto& [name, c] : conversations) if (c->writer.joinable()) c->writer.join(); }

    // ---- Suspension / turn-taking when running requests exceed the VRAM pool
    void suspend(Job& j) {
        Conversation& c = *j.conv;
        leave_vram(c);
        j.suspended = true; ++j.suspensions; j.since = Clock::now();
        std::cerr << "session name=" << c.name << " suspended ids=" << c.history.size() << '\n';
    }
    int pages_needed(const Job& j) const {
        if (j.conv) return pages_for(std::max(int(j.prompt.size()), int(j.conv->history.size()) + 1 + max_drafts) + headroom);
        return std::max(j.need_pages, pages_for(int(j.prompt.size()) + headroom));
    }
    bool readmit(Job& j) {
        Conversation& c = *j.conv;
        if (!lane_available()) return false;
        const auto start = Clock::now();
        const int need = pages_needed(j);
        if (!take_pages(c, need * PAGE)) return false;
        enter(c);
        if (!c.history.empty()) transfer(c, 0, int(c.history.size()), false);
        drain();
        j.suspended = false; j.since = Clock::now();
        std::cerr << "session name=" << c.name << " resumed lane=" << c.lane << " pages=" << c.pages.size()
                  << " kv_vram=" << c.vram_kv_count << " ids=" << c.history.size()
                  << " ms=" << 1e3 * seconds_since(start) << '\n';
        return true;
    }
    bool make_room(const Job& head, const std::vector<Job*>& admitted, double turn_s) {
        const int need = pages_needed(head);
        int avail = pages_total - pinned_pages();
        bool lane = lane_available();
        std::vector<Job*> had;
        for (Job* j : admitted) if (!j->suspended && seconds_since(j->since) >= turn_s) had.push_back(j);
        std::sort(had.begin(), had.end(), [](const Job* a, const Job* b) { return a->since < b->since; });
        std::vector<Job*> out;
        for (Job* j : had) {
            if (avail >= need && lane) break;
            out.push_back(j); avail += int(j->conv->pages.size()); lane = true;
        }
        if (out.empty() || avail < need || !lane) return false;
        for (Job* j : out) suspend(*j);
        return true;
    }

    // ---- Administrative commands (PARK / SPILL / DROP / SESSIONS)
    Conversation& idle_one(const std::string& name) {
        auto it = conversations.find(name);
        if (it == conversations.end()) throw Refused("unknown conversation");
        if (it->second->busy) throw Refused("conversation busy");
        if (it->second->writer.joinable()) { it->second->writer.join(); it->second->written = 0; }
        return *it->second;
    }
    double park_now(const std::string& name) {
        const auto start = Clock::now();
        Conversation& c = idle_one(name);
        leave_vram(c);
        return 1e3 * seconds_since(start);
    }
    std::pair<size_t, double> spill_now(const std::string& name) {
        if (session_dir.empty()) throw Refused("no session directory");
        const auto start = Clock::now();
        Conversation& c = idle_one(name);
        if (c.history.empty()) throw Refused("empty conversation");
        save(c); c.writer.join();
        const size_t bytes = c.file_bytes;
        if (c.written != 1) { c.written = 0; throw Refused("saving the conversation failed"); }
        saved[name] = std::move(c.history);
        recycle(c); conversations.erase(name);
        return {bytes, 1e3 * seconds_since(start)};
    }
    void drop(const std::string& name) {
        auto it = conversations.find(name);
        if (it != conversations.end()) {
            if (it->second->busy) throw Refused("conversation busy");
            forget(*it->second);
        }
        if (!session_dir.empty()) { std::error_code ec; std::filesystem::remove(file_of(name), ec); }
        saved.erase(name);
    }
    int report(std::ostream& out) {
        int n = 0;
        for (const auto& [name, c] : conversations) {
            out << "SESSION " << name << ' ' << (c->writer.joinable() ? "saving" : (!c->pages.empty() ? "vram" : "ram"))
                << " ids=" << c->history.size() << " pages=" << c->pages.size() << " kv_vram=" << c->vram_kv_count
                << " lane=" << c->lane << " host_mb=" << c->segments.size() * SEG_BYTES / 1000000
                << " idle_s=" << seconds_since(c->used) << (c->busy ? " busy" : "") << '\n';
            ++n;
        }
        if (!session_dir.empty()) {
            std::error_code ec;
            const auto now = std::filesystem::file_time_type::clock::now();
            for (const auto& entry : std::filesystem::directory_iterator(session_dir, ec)) {
                if (entry.path().extension() != ".bjs" || conversations.count(entry.path().stem().string())) continue;
                out << "SESSION " << entry.path().stem().string() << " disk bytes=" << entry.file_size(ec)
                    << " age_s=" << std::chrono::duration<double>(now - entry.last_write_time(ec)).count() << '\n';
                ++n;
            }
        }
        out << "POOL free_pages=" << free_pages.size() << " of " << pages_total
            << " free_vram_kv=" << free_vram_kv.size() << " of " << vram_kv_pages << '\n';
        return n;
    }
