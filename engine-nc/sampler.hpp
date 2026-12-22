#pragma once
// Token choice of a request, host side only (no CUDA): testable on its own (sampler_test.cpp).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nc {
struct Scored {float score;int id;};   // a logit and its token: same layout as the device's Pick

// temperature 0: the most probable token. Otherwise keep the top_k most probable (0 = all), scale by
// temperature, drop those below min_p times the best, keep the smallest set reaching top_p, draw from it.
// presence: subtracted from the logit of every token this request has already generated (the model card's
// presence_penalty, range 0-2, "to reduce endless repetition").
// Reasoning that goes in circles: while the request is inside <think>, if at least `loop_share` of the last
// `loop_window` generated tokens only repeat 6-grams already produced in this turn, the presence penalty is
// raised to `loop_penalty`; if a further window still repeats, to 2 (the top of the card's range); if yet
// another window still repeats, the reasoning is closed: the next token is </think> and the model goes on
// to its answer or tool call with everything it reasoned so far. A presence penalty alone cannot always
// break a loop: once the loop's own tokens have all been generated it lowers them together.
// Off unless the request sets loop_penalty. Normal turns are not touched; no error reaches the client.
struct Sampler {
    float temperature=0,top_p=1,min_p=0,presence=0,loop_penalty=0;int top_k=0;uint64_t state=0x9E3779B97F4A7C15ull;
    int draws=0,wide=0;                 // tokens drawn; draws that needed every logit
    bool reasoning=false;               // the next token is inside <think>
    float boost=0;int boosted_at=-1,generated=0;   // loop penalty in force, and after how many tokens it began
    bool closing=false;int closed_at=-1;     // the reasoning is being closed, and after how many tokens
    static constexpr int think=34,end_think=35,gram=6,loop_window=512;
    static constexpr float loop_share=0.5f;

    double uniform(){   // splitmix64
        uint64_t z=(state+=0x9E3779B97F4A7C15ull);z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;z=(z^(z>>27))*0x94D049BB133111EBull;z^=z>>31;
        return double(z>>11)*(1.0/9007199254740992.0);
    }
    float penalty()const{return std::max(presence,boost);}
    bool active()const{return temperature>0 || penalty()>0;}
    // How many of the best tokens can be chosen at all.
    size_t reach(size_t n)const{return temperature>0?std::min(n,top_k>0?size_t(top_k):n):1;}

    // A token became part of the output of this request.
    void emitted(int id){
        ++counts[id];++generated;
        if(!reasoning)return;
        if(id==end_think){reasoning=false;boost=0;closing=false;return;}
        tail[cursor%gram]=id;++cursor;
        bool hit=false;
        if(cursor>=gram){
            uint64_t h=1469598103934665603ull;
            for(int i=0;i<gram;++i)h=(h^uint64_t(uint32_t(tail[(cursor+i)%gram])))*1099511628211ull;
            hit=!grams.insert(h).second;
        }
        const int slot=(cursor-1)%loop_window;
        if(cursor>loop_window)hits-=window[slot];
        window[slot]=hit;hits+=hit;
        if(loop_penalty<=0 || cursor<loop_window || cursor<next_check)return;
        if(hits>=loop_share*loop_window){
            ++stage;
            if(stage==1){boost=loop_penalty;boosted_at=generated;}
            else if(stage==2)boost=std::max(boost,2.f);
            else if(!closing){closing=true;closed_at=generated;}
            next_check=cursor+loop_window;
        }
    }
    // The second row of a verified pair is drawn as if the first row's token were already generated.
    // Rows after the first follow draft tokens: each is drawn as if the drafts before it were generated.
    // mark() before the first hold, restore() after the last release.
    struct Mark {float boost;bool closing;};
    Mark mark()const{return {boost,closing};}
    void restore(Mark m){boost=m.boost;closing=m.closing;}
    void hold(int id){++counts[id];if(id==end_think){boost=0;closing=false;}}
    void release(int id){auto it=counts.find(id);if(--it->second==0)counts.erase(it);}
    // The reasoning is being closed: the next token is </think>, whatever the logits say.
    bool forced()const{return closing && reasoning;}
    int force(){++draws;return end_think;}

    void penalize(std::vector<Scored>& c)const{
        const float p=penalty();
        if(p>0)for(auto& x:c)if(counts.count(x.id))x.score-=p;
    }
    void penalize(float* logits,int n)const{   // the same on a whole row of logits
        const float p=penalty();
        if(p>0)for(const auto& entry:counts)if(entry.first<n)logits[entry.first]-=p;
    }
    // c holds every token whose penalized logit is at least `bound`; anything below it is dropped.
    // True when the choice can be made from c alone: c has all the tokens that can be chosen, or the ones
    // missing from the top_k are too unlikely to change which tokens reach top_p (then the tokens kept and
    // their probabilities are exactly those of the full row). n: size of the vocabulary.
    bool complete(std::vector<Scored>& c,float bound,size_t n)const{
        c.erase(std::remove_if(c.begin(),c.end(),[&](const Scored& x){return !(x.score>=bound);}),c.end());
        const size_t need=reach(n);
        if(c.size()>=need)return true;
        if(c.empty() || !(temperature>0))return false;
        std::sort(c.begin(),c.end(),[](const Scored& a,const Scored& b){return a.score>b.score || (a.score==b.score && a.id<b.id);});
        // min_p: what lies below top + temperature * log(min_p) cannot be chosen.
        if(min_p>0 && double(bound)<=double(c.front().score)+double(temperature)*std::log(double(min_p)))return true;
        if(top_p>=1)return false;
        const double top=c.front().score,inv=1.0/double(temperature);
        double mass=0;for(const auto& x:c)mass+=std::exp((double(x.score)-top)*inv);
        const double most=mass+double(need-c.size())*std::exp((double(bound)-top)*inv);   // largest total the top_k can have
        double kept=0;
        for(const auto& x:c){
            const double before=kept;kept+=std::exp((double(x.score)-top)*inv);
            // Same last token whether the missing ones weigh nothing or as much as they can.
            if(kept>=double(top_p)*most)return before<double(top_p)*mass;
        }
        return false;
    }
    // The tokens that can be chosen, most probable first, with their probabilities.
    // c: penalized logits, holding at least every token that is among the best reach(n).
    void distribution(std::vector<Scored>& c,std::vector<double>& p)const{
        if(c.empty())throw std::runtime_error("invalid logits");
        auto before=[](const Scored& a,const Scored& b){return a.score>b.score || (a.score==b.score && a.id<b.id);};
        const size_t k=reach(c.size());
        if(c.size()>k){std::partial_sort(c.begin(),c.begin()+k,c.end(),before);c.resize(k);}
        else std::sort(c.begin(),c.end(),before);
        if(!std::isfinite(c.front().score))throw std::runtime_error("invalid logits");
        if(!(temperature>0)){c.resize(1);p.assign(1,1.0);return;}
        // Weights relative to the best; tokens too unlikely to matter in double precision end the list.
        const double top=c.front().score,inv=1.0/double(temperature);
        p.clear();double total=0;
        // min_p: tokens less likely than min_p times the best one are dropped (after temperature, before top_p).
        const double low=min_p>0?std::log(double(min_p)):-700.;
        for(const auto& x:c){const double e=(double(x.score)-top)*inv;if(!(e>-700.) || e<low)break;p.push_back(std::exp(e));total+=p.back();}
        double kept=0;size_t last=0;
        for(;last<p.size();++last){kept+=p[last];if(kept>=double(top_p)*total)break;}
        if(last>=p.size())last=p.size()-1;
        c.resize(last+1);p.resize(last+1);
        for(auto& v:p)v/=kept;
    }
    int draw(std::vector<Scored>& c){
        distribution(c,scratch);++draws;
        double target=uniform();
        for(size_t i=0;i<c.size();++i){target-=scratch[i];if(target<0)return c[i].id;}
        return c.back().id;
    }
    // ---- Speculative sampling. The drafter proposes a token drawn from its own distribution q; the model's
    // row accepts it with probability min(1, p(x)/q(x)) and otherwise draws from the positive part of p-q.
    // The token that results is distributed exactly as p, whatever q is; the closer q, the more drafts stay.
    // propose: the draft. c: the drafter's candidates (penalized); on return c and p hold q.
    int propose(std::vector<Scored>& c,std::vector<double>& p){
        distribution(c,p);
        double target=uniform();
        for(size_t i=0;i<c.size();++i){target-=p[i];if(target<0)return c[i].id;}
        return c.back().id;
    }
    // verify: this row's token, given the draft x and the q it was drawn from. c as for draw().
    int verify(std::vector<Scored>& c,int x,const std::vector<Scored>& qt,const std::vector<double>& qp){
        distribution(c,scratch);++draws;
        auto q_of=[&](int id){for(size_t j=0;j<qt.size();++j)if(qt[j].id==id)return qp[j];return 0.0;};
        double px=0;
        for(size_t i=0;i<c.size();++i)if(c[i].id==x){px=scratch[i];break;}
        const double qx=q_of(x);
        if(qx>0 && uniform()*qx<px)return x;
        residual.resize(c.size());double total=0;
        for(size_t i=0;i<c.size();++i){residual[i]=std::max(0.0,scratch[i]-q_of(c[i].id));total+=residual[i];}
        const std::vector<double>& from=total>0?residual:scratch;   // p == q up to rounding: any draw from p
        double target=uniform()*(total>0?total:1.0);size_t last=0;
        for(size_t i=0;i<c.size();++i){if(from[i]>0)last=i;target-=from[i];if(target<0)return c[i].id;}
        return c[last].id;
    }
private:
    std::vector<double> residual;
    std::unordered_map<int,int> counts;
    std::unordered_set<uint64_t> grams;
    std::vector<double> scratch;
    int tail[gram]={};int cursor=0,next_check=0,hits=0,stage=0;
    bool window[loop_window]={};
};
}
