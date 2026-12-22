// Host test of sampler.hpp:  g++ -std=c++17 -O2 -o sampler_test sampler_test.cpp && ./sampler_test
#include "sampler.hpp"
#include <cstdio>
#include <map>
using namespace sm75;
static int failures=0;
#define CHECK(ok,what) do{if(!(ok)){++failures;std::printf("FAIL %s (line %d)\n",what,__LINE__);}}while(0)

static std::vector<Scored> logits(){   // six tokens, ids 10..15, falling scores, in shuffled order
    return {{0.5f,13},{2.0f,10},{-1.0f,14},{1.0f,12},{1.5f,11},{-3.0f,15}};
}
// Frequencies of n draws against the exact probabilities of the tokens the settings allow.
static double chi2(Sampler s,const std::map<int,double>& expected,int n,int* outside){
    std::map<int,int> seen;*outside=0;
    for(int i=0;i<n;++i){auto c=logits();s.penalize(c);++seen[s.draw(c)];}
    double x=0;
    for(auto& [id,count]:seen)if(!expected.count(id))*outside+=count;
    for(auto& [id,p]:expected){const double e=n*p,d=seen[id]-e;x+=d*d/e;}
    return x;
}
static std::map<int,double> exact(std::vector<std::pair<int,double>> scores,double t){
    double z=0;std::map<int,double> p;
    for(auto& [id,v]:scores)z+=std::exp(v/t);
    for(auto& [id,v]:scores)p[id]=std::exp(v/t)/z;
    return p;
}
int main(){
    int outside=0;
    {   // greedy: always the best token, whatever the order of the candidates
        Sampler s;auto c=logits();CHECK(s.draw(c)==10,"greedy");CHECK(!s.active(),"greedy needs no candidates");
    }
    {   // temperature and top_k: the three best, renormalized
        Sampler s;s.temperature=0.7f;s.top_k=3;s.state=7;
        const double x=chi2(s,exact({{10,2.0},{11,1.5},{12,1.0}},0.7),60000,&outside);
        CHECK(outside==0,"top_k support");CHECK(x<13.8,"top_k distribution (chi2, 2 dof, p>0.001)");
    }
    {   // top_p: probabilities at t=1 are .448 .272 .165 .100 .022 .003; top_p 0.8 keeps the first three
        Sampler s;s.temperature=1;s.top_p=0.8f;s.state=11;
        const double x=chi2(s,exact({{10,2.0},{11,1.5},{12,1.0}},1.0),60000,&outside);
        CHECK(outside==0,"top_p support");CHECK(x<13.8,"top_p distribution");
    }
    {   // presence penalty: generated tokens lose exactly `presence` from their logit, once, however often they occurred
        Sampler s;s.temperature=1;s.presence=1.5f;s.state=3;
        s.emitted(10);s.emitted(10);s.emitted(12);
        const double x=chi2(s,exact({{10,0.5},{11,1.5},{12,-0.5},{13,0.5},{14,-1.0},{15,-3.0}},1.0),120000,&outside);
        CHECK(x<20.5,"presence distribution (5 dof)");
        Sampler g;g.presence=1.0f;g.emitted(10);auto c=logits();g.penalize(c);
        CHECK(g.active() && g.draw(c)==11,"presence changes the greedy choice");
    }
    {   // hold/release: a provisional token counts only while it is held
        Sampler s;s.presence=2;s.hold(10);auto c=logits();s.penalize(c);CHECK(s.draw(c)==11,"held token is penalized");
        s.hold(11);c=logits();s.penalize(c);CHECK(s.draw(c)==12,"two held tokens are both penalized");
        s.release(11);s.release(10);c=logits();s.penalize(c);CHECK(s.draw(c)==10,"released tokens are not");
    }
    {   // same seed, same choices
        Sampler a,b;a.temperature=b.temperature=1;a.state=b.state=99;bool same=true;
        for(int i=0;i<200;++i){auto c=logits(),d=logits();same&=a.draw(c)==b.draw(d);}
        CHECK(same,"seeded draws repeat");
    }
    {   // reasoning in circles raises the penalty, then raises it again; the end of the reasoning clears it
        Sampler s;s.reasoning=true;s.loop_penalty=1.5f;
        for(int i=0;i<3000;++i)s.emitted(1000+i);                  // 3000 tokens of new text
        CHECK(s.boost==0,"new text is not a loop");
        int i=0;for(;i<4000 && s.boost==0;++i)s.emitted(5000+i%812);   // a block of 812 tokens repeating
        CHECK(s.boost==1.5f,"loop detected");CHECK(i<812+812,"within one repetition of the block");
        CHECK(s.boosted_at==3000+i,"position recorded");
        for(int k=0;k<600;++k,++i)s.emitted(5000+i%812);
        CHECK(s.boost==2.f && !s.forced(),"still repeating one window later: top of the range");
        for(int k=0;k<600;++k,++i)s.emitted(5000+i%812);
        CHECK(s.forced() && s.force()==Sampler::end_think,"still repeating: the reasoning is closed");
        CHECK(s.closed_at>s.boosted_at+2*Sampler::loop_window-1 && s.closed_at<=s.boosted_at+2*Sampler::loop_window+200,"two windows after the penalty began");
        const auto mark=s.mark();
        s.hold(Sampler::end_think);CHECK(!s.forced() && s.boost==0,"a row after a provisional </think> is an ordinary row");
        s.hold(7);CHECK(!s.forced() && s.boost==0,"and so is the row after it");
        s.release(7);s.release(Sampler::end_think);s.restore(mark);CHECK(s.forced() && s.boost==2.f,"and the state comes back");
        s.emitted(Sampler::end_think);CHECK(s.boost==0 && !s.reasoning && !s.forced(),"cleared when the reasoning ends");
        for(int k=0;k<4000;++k)s.emitted(7);
        CHECK(s.boost==0,"an answer may repeat itself");
    }
    {   // ordinary reasoning reuses phrases: a third of repeated 6-grams must not trigger
        Sampler s;s.reasoning=true;s.loop_penalty=1.5f;int fresh=20000;
        for(int block=0;block<40;++block){
            for(int k=0;k<60;++k)s.emitted(100+k);        // a phrase that keeps coming back (60 of every 160 tokens)
            for(int k=0;k<100;++k)s.emitted(fresh++);
        }
        CHECK(s.boost==0,"repeated phrases inside new text are not a loop");
    }
    {   // switched off
        Sampler s;s.reasoning=true;for(int i=0;i<5000;++i)s.emitted(i%7);CHECK(s.boost==0,"loop penalty is off by default");
    }
    {   // a truncated candidate list, when declared complete, gives exactly the choice of the full row
        uint64_t r=12345;auto rnd=[&]{r=r*6364136223846793005ull+1442695040888963407ull;return double(r>>11)*(1.0/9007199254740992.0);};
        int decided=0,undecided=0,wrong=0;
        for(int trial=0;trial<4000;++trial){
            const int n=3000;std::vector<Scored> full(n);
            const double spread=2+10*rnd();
            for(int i=0;i<n;++i)full[i]={float(-spread*std::log(1e-9+rnd())*(rnd()<0.02?-1:-0.2)),i};   // a few high logits, a long low tail
            Sampler s;s.temperature=float(0.3+1.5*rnd());s.top_k=trial%3==0?0:5+int(40*rnd());s.top_p=trial%5==0?1.f:float(0.5+0.49*rnd());s.presence=trial%2?1.5f:0;
            for(int i=0;i<30;++i)s.emitted(int(n*rnd()));
            auto all=full;s.penalize(all);
            float best=-1e30f;for(const auto& x:full)best=std::max(best,x.score);
            const float bound=best-float(6+14*rnd())-s.penalty();
            std::vector<Scored> part;for(const auto& x:full)if(x.score>=bound)part.push_back(x);
            s.penalize(part);
            if(!s.complete(part,bound,n)){++undecided;continue;}
            ++decided;
            std::vector<double> pa,pb;s.distribution(all,pa);s.distribution(part,pb);
            bool same=all.size()==part.size();
            for(size_t i=0;same && i<all.size();++i)same=all[i].id==part[i].id && std::fabs(pa[i]-pb[i])<1e-12;
            wrong+=!same;
        }
        CHECK(wrong==0,"truncated list equals full row");CHECK(decided>2000 && undecided>100,"both outcomes exercised");
        std::printf("truncated lists: %d decided, %d sent to a wider search, %d wrong\n",decided,undecided,wrong);
    }
    {   // speculative sampling: whatever the draft distribution, the verified token follows the row's own
        uint64_t r=777;auto rnd=[&]{r=r*6364136223846793005ull+1442695040888963407ull;return double(r>>11)*(1.0/9007199254740992.0);};
        double worst=0,kept_sum=0;int cases=0;
        for(int trial=0;trial<12;++trial){
            const int n=40;std::vector<Scored> pl(n),ql(n);
            for(int i=0;i<n;++i){pl[i]={float(6*rnd()),i};ql[i]={pl[i].score+float((trial%3)*2.5*(rnd()-0.5)),i};}
            if(trial%4==3)for(int i=0;i<n;i+=3)ql[i].score-=30;   // the drafter misses a third of the tokens
            Sampler s;s.temperature=float(0.6+0.2*(trial%4));s.top_k=trial%2?20:0;s.top_p=trial%3?0.95f:1.f;s.state=1000+trial;
            auto all=pl;std::vector<double> p;s.distribution(all,p);
            std::map<int,int> seen;const int draws=200000;int kept=0;
            for(int i=0;i<draws;++i){
                auto qc=ql;std::vector<double> qp;const int x=s.propose(qc,qp);
                auto pc=pl;const int y=s.verify(pc,x,qc,qp);kept+=y==x;++seen[y];
            }
            double chi=0;int dof=-1,outside=0;std::map<int,double> expect;
            for(size_t i=0;i<all.size();++i)expect[all[i].id]=p[i];
            for(auto& [id,count]:seen)if(!expect.count(id))outside+=count;
            for(auto& [id,pr]:expect)if(draws*pr>=5){const double d=seen[id]-draws*pr;chi+=d*d/(draws*pr);++dof;}
            CHECK(outside==0,"speculative support");
            worst=std::max(worst,chi/std::max(1,dof));kept_sum+=double(kept)/draws;++cases;
        }
        CHECK(worst<2.2,"speculative distribution (chi2 per degree of freedom)");
        std::printf("speculative sampling: worst chi2/dof %.2f over %d distributions, mean share of drafts kept %.3f\n",worst,cases,kept_sum/cases);
        // greedy rows: the draft stays only if it is the row's own best token
        Sampler g;auto a=logits(),b=logits();std::vector<double> qp;const int x=g.propose(a,qp);auto c=logits();
        CHECK(x==10 && g.verify(c,x,a,qp)==10,"greedy draft accepted");
        b[1].score=-5;std::vector<double> qp2;const int z=g.propose(b,qp2);c=logits();
        CHECK(z!=10 && g.verify(c,z,b,qp2)==10,"wrong greedy draft replaced by the row's token");
    }
    {   // penalties on a whole row equal penalties on candidates
        Sampler s;s.presence=1.25f;s.emitted(3);s.emitted(7);s.emitted(3);
        std::vector<float> row(10,1.f);std::vector<Scored> c;for(int i=0;i<10;++i)c.push_back({1.f,i});
        s.penalize(row.data(),10);s.penalize(c);bool same=true;for(int i=0;i<10;++i)same&=row[i]==c[i].score;
        CHECK(same && row[3]==-0.25f && row[4]==1.f,"dense penalty");
    }
    std::printf(failures?"%d FAILED\n":"sampler ok\n",failures);
    return failures!=0;
}
