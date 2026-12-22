// Host test of engine-nc/sampler.hpp:  g++ -std=c++17 -O2 -o sampler_test sampler_test.cpp && ./sampler_test
#include "sampler.hpp"
#include <cstdio>
#include <map>
using namespace nc;

static int failures = 0;
#define CHECK(ok, what) do { if (!(ok)) { ++failures; std::printf("FAIL %s (line %d)\n", what, __LINE__); } } while (0)

static std::vector<Scored> logits() {
    return {{0.5f, 13}, {2.0f, 10}, {-1.0f, 14}, {1.0f, 12}, {1.5f, 11}, {-3.0f, 15}};
}
static double chi2(Sampler s, const std::map<int, double>& expected, int n, int* outside) {
    std::map<int, int> seen;
    *outside = 0;
    for (int i = 0; i < n; ++i) {
        auto c = logits();
        s.penalize(c);
        ++seen[s.draw(c)];
    }
    double x = 0;
    for (auto& [id, count] : seen) if (!expected.count(id)) *outside += count;
    for (auto& [id, p] : expected) { const double e = n * p, d = seen[id] - e; x += d * d / e; }
    return x;
}

int main() {
    // 1. Greedy & tie breaking (lower id wins)
    {
        Sampler s;
        auto c = logits();
        CHECK(s.draw(c) == 10, "greedy picks top");
        std::vector<Scored> tie = {{1.5f, 20}, {1.5f, 10}, {1.0f, 5}};
        CHECK(s.draw(tie) == 10, "tie picks lower id");
    }
    // 2. min_p filtering (drops tokens with exp((x - top)/T) < min_p)
    {
        Sampler s; s.temperature = 1.0f; s.top_p = 1.0f; s.min_p = 0.25f;   // threshold = 2.0 + log(0.25) = 0.6137 -> keeps 10 (2.0), 11 (1.5), 12 (1.0)
        std::vector<Scored> c = logits();
        std::vector<double> p;
        s.distribution(c, p);
        CHECK(c.size() == 3 && c[0].id == 10 && c[1].id == 11 && c[2].id == 12, "min_p keeps exact set");
        std::map<int, double> exp_p;
        for (size_t i = 0; i < c.size(); ++i) exp_p[c[i].id] = p[i];
        int out = 0;
        const double x2 = chi2(s, exp_p, 20000, &out);
        CHECK(out == 0 && x2 < 25.0, "min_p draw matches distribution");
        // complete() with bound below top + T * log(min_p) must return true even with top_p=1, top_k=0!
        auto sub = std::vector<Scored>{{2.0f, 10}, {1.5f, 11}, {1.0f, 12}};
        CHECK(s.complete(sub, 0.5f, 262144), "min_p complete() accepts sufficient window");
        CHECK(!s.complete(sub, 1.0f, 262144), "min_p complete() rejects too-tight window");
    }
    // 3. Speculative sampling preserves exact target distribution (even when drafter has wrong distribution)
    {
        Sampler s; s.temperature = 0.9f; s.top_p = 0.95f; s.min_p = 0.05f;
        auto base = logits();
        std::vector<double> target_p;
        s.distribution(base, target_p);
        std::map<int, double> expected;
        for (size_t i = 0; i < base.size(); ++i) expected[base[i].id] = target_p[i];
        // Biased drafter distribution (inverted scores + missing token 12)
        std::vector<Scored> draft_logits = {{2.5f, 11}, {1.0f, 10}, {2.0f, 13}};
        Sampler sd = s;
        std::map<int, int> seen;
        int outside = 0;
        const int N = 40000;
        for (int i = 0; i < N; ++i) {
            auto q = draft_logits; std::vector<double> qp;
            const int x = sd.propose(q, qp);
            auto t = logits();
            const int tok = s.verify(t, x, q, qp);
            if (!expected.count(tok)) ++outside;
            else ++seen[tok];
        }
        double x2 = 0;
        for (auto& [id, p] : expected) { const double e = N * p, d = seen[id] - e; x2 += d * d / e; }
        CHECK(outside == 0 && x2 < 25.0, "speculative verify matches target distribution");
    }
    // 4. Tekken reasoning loop breaker (THINK=34, END_THINK=35)
    {
        Sampler s; s.loop_penalty = 1.5f; s.reasoning = true;
        for (int i = 0; i < 600; ++i) s.emitted(1000 + (i % 10));
        CHECK(s.boost >= 1.5f && !s.forced(), "stage 1 loop penalty engaged");
        for (int i = 0; i < 600; ++i) s.emitted(1000 + (i % 10));
        CHECK(s.boost >= 2.0f && !s.forced(), "stage 2 loop penalty raised to 2");
        for (int i = 0; i < 600; ++i) s.emitted(1000 + (i % 10));
        CHECK(s.forced() && s.force() == 35, "stage 3 forces [/THINK] (35)");
        s.emitted(35);
        CHECK(!s.reasoning && !s.forced() && s.boost == 0.f, "END_THINK clears loop state");
    }
    if (failures) { std::printf("%d failures\n", failures); return 1; }
    std::printf("sampler_test: ok\n");
    return 0;
}
