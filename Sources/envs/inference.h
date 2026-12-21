#include <CommonCrypto/CommonDigest.h>
#include <compression.h>
#include <float.h>
#include "text/signals.h"

void oakFork(uint32_t *dst, const uint32_t *src);
int textExhausted(const uint32_t *state);
void textFeedback(uint32_t *state, uint32_t node, uint32_t symbol);
void textPrevious(uint32_t *state, uint32_t node, float *ctrl);
uint32_t textTarget(const uint32_t *extra, const float *shared, uint32_t seed);
void textForecast(uint32_t *extra, const TextChoice *choices, uint32_t byte, double loss);
void textIndex(const float *shared, uint32_t seed, uint32_t *events, uint8_t *bytes);

_Static_assert(TEXT_ARITY <= OAK_ENV_ACT_MAX && TEXT_ARITY*2u > OAK_ENV_ACT_MAX, "");

typedef struct {
    uint32_t *state;
    const float *world;
    int previous, complete;
    size_t bytes;
    uint32_t env, seed, step, last, policy;
    uint64_t received;
    TextChoice held;
    _Alignas(16) float obs[OAK_ENV_OBS_MAX];
} TextPath;

typedef struct {
    TextChoice choice[TEXT_FACTORS];
    double mass, loss;
    float feedback[TEXT_FACTORS];
    uint32_t byte;
} TextScore;

typedef struct {
    double mass[2u*TEXT_SYMBOLS], one[TEXT_SYMBOLS];
    TextChoice choice[TEXT_NODES];
    uint32_t greedy;
} TextTree;

static uint32_t *textMemory(size_t bytes) {
    void *p;
    if (posix_memalign(&p, 128, bytes + 128)) abort();
    return p;
}

static inline TextChoice textNormalize(TextChoice v) {
    double total = 0;
    for (uint32_t i = 0; i < TEXT_ARITY; i++) {
        if (!(v.q[i] >= 0.0 && isfinite(v.q[i]))) abort();
        total += v.q[i];
    }
    if (!(total > 0 && isfinite(total))) abort();
    double sum = 0, scale = 1.0/total;
    for (uint32_t i = 0; i < TEXT_ARITY; i++) {
        v.q[i] *= scale;
        if (!(v.q[i] >= 0 && v.q[i] <= 1)) abort();
        sum += v.q[i];
    }
    if (!(fabs(sum-1.0) <= TEXT_ARITY*DBL_EPSILON)) abort();
    return v;
}

static inline __attribute__((always_inline)) TextChoice textAction(const float *ctrl) {
    TextChoice v;
    double sum = 0.0;
    for (uint32_t i = 0; i < TEXT_ARITY; i++) {
        float a = ctrl[i];
        if (!(a >= -1.0f && a <= 1.0f)) abort();
        sum += (double)a;
    }
    double offset = fabs(sum)/(double)TEXT_ARITY;
    for (uint32_t i = 0; i < TEXT_ARITY; i++)
        v.q[i] = fabs((double)ctrl[i] + 1.0/(double)TEXT_ARITY) + offset;
    return textNormalize(v);
}

static inline TextChoice textPolicy(TextPath *p, const float *obs, float feedback, uint32_t transition) {
    float ctrl[OAK_ENV_ACT_MAX] = {0};
    policy_act(p->policy, p->state, 0u, p->env, p->seed, transition, obs, feedback, 0u, NULL, p->world ? p->state : NULL, ctrl, p->world);
    p->complete = p->world && textExhausted(p->state);
    return textAction(ctrl);
}

static inline TextChoice textNext(TextPath *p, uint32_t depth, uint32_t prefix, float feedback) {
    if (p->previous) {
        float ctrl[OAK_ENV_ACT_MAX] = {0};
        textPrevious(p->state, (1u << (TEXT_SHIFT*depth)) | prefix, ctrl);
        return textAction(ctrl);
    }
    p->obs[CHAR_BIT] = (float)depth;
    p->obs[CHAR_BIT+1u] = (float)(prefix << (CHAR_BIT - TEXT_SHIFT*depth)) * 0x1p-7f;
    return textPolicy(p, p->obs, feedback, (uint32_t)p->received);
}

static uint32_t textStateWords(uint32_t env, uint32_t policy) {
    return policy == POLICY_ORACLE ? env_extraWords(env, TEXT_HORIZON) : policy_stateWords(policy);
}

static TextPath textPath(const Lane *l, uint32_t policy, uint32_t *state, uint32_t *extra, const float *shared, int previous, const TextChoice *held) {
    if (env_obs(l->env) != CHAR_BIT+2u || env_actions(l->env) != TEXT_ARITY || !env_box(l->env)) abort();
    size_t bytes = sizeof(uint32_t) * textStateWords(l->env, policy);
    const float *world = policy == POLICY_ORACLE && !previous ? shared : NULL;
    if (world && !held) memcpy(state, extra, bytes);
    TextPath p = {.world = world, .previous = previous, .state = previous ? extra : state, .bytes = bytes, .env = l->env, .seed = l->seed,
                  .step = l->tally.step, .last = l->words[0], .policy = policy, .received = (uint64_t)TEXT_FACTORS*l->tally.step};
    textHistory(p.obs, p.last, p.step);
    p.held = held ? *held : textNext(&p,0u,0u,0.0f);
    return p;
}

static TextPath textClone(const TextPath *src) {
    TextPath p = *src;
    p.state = textMemory(p.bytes);
    if (p.bytes) memcpy(p.state, src->state, p.bytes);
    return p;
}

static void textClose(TextPath *p) {
    free(p->state);
}

static inline __attribute__((always_inline)) TextChoice textAccept(TextPath *p, uint32_t d, uint32_t prefix, uint32_t symbol, float reward) {
    if (p->received != (uint64_t)p->step*TEXT_FACTORS+d || !isfinite(reward) || reward > 0) abort();
    if (p->previous) textFeedback(p->state, (1u << (TEXT_SHIFT*d)) | prefix, symbol);
    prefix = TEXT_ARITY*prefix + symbol;
    p->received++;
    if (++d == TEXT_FACTORS) {
        p->last = prefix;
        p->step++;
        textHistory(p->obs, p->last, p->step);
        prefix = d = 0;
    }
    return textNext(p, d, prefix, reward);
}

static inline uint32_t textSample(TextChoice choice, uint64_t draw) {
    double u = (double)(draw >> 11)*0x1p-53;
    double sum = 0.0;
    uint32_t last = TEXT_ARITY;
    for (uint32_t i = 0; i < TEXT_ARITY; i++) {
        if (choice.q[i] > 0.0) last = i;
        sum += choice.q[i];
        if (u < sum) return i;
    }
    if (last == TEXT_ARITY) abort();
    return last;
}

static inline double textLog(double prob) {
    if (!(prob > 0.0 && prob <= 1.0)) abort();
    return log2(prob);
}

static inline __attribute__((always_inline)) TextScore textAdvance(TextPath *p, uint32_t source, uint32_t origin, int generate) {
    TextScore s;
    TextChoice choice = p->held;
    double mass = 1.0;
    uint32_t prefix = 0;
    if (p->complete || p->step < origin || p->step == UINT32_MAX) abort();
    u4 r = {0};
    for (uint32_t d = 0u; d < TEXT_FACTORS; d++) {
        s.choice[d] = choice;
        uint32_t symbol;
        if (generate) {
            if (!(d & 1u)) r = philox4x32(p->seed, 0x47454e45u, origin, p->step-origin, d/2u, 0u);
            uint64_t draw = (d & 1u) ? ((uint64_t)r.z << 32) | r.w : ((uint64_t)r.x << 32) | r.y;
            symbol = textSample(choice,draw);
        } else symbol = (source >> (CHAR_BIT-TEXT_SHIFT*(d+1u))) & (TEXT_ARITY-1u);
        double prob = choice.q[symbol];
        mass *= prob;
        s.feedback[d] = (float)textLog(prob);
        choice = textAccept(p,d,prefix,symbol,s.feedback[d]);
        prefix = TEXT_ARITY*prefix + symbol;
    }
    if (!(mass > 0.0 && mass <= 1.0) || prefix != p->last || p->received != (uint64_t)p->step*TEXT_FACTORS) abort();
    p->held = choice;
    s.byte = prefix;
    s.mass = mass;
    s.loss = -textLog(mass);
    return s;
}

static inline __attribute__((always_inline)) TextScore textSource(TextPath *p, Lane *l, uint32_t *extra, const float *shared) {
    TextScore s = textAdvance(p, textTarget(extra, shared, p->seed), 0u, 0);
    textForecast(extra, s.choice, s.byte, s.loss);
    LaneTally *t = &l->tally;
    t->reward = env_step(l->env, l->seed, ++t->step, NULL, l->words, extra, l->obs, &t->done, shared);
    if (t->done || t->reward != (float)-s.loss || l->words[0] != p->last || t->step != p->step) abort();
    t->hash = (t->hash ^ (uint64_t)floatWord(t->reward)) * OAK_HASH_PRIME;
    float adjusted = t->reward - t->compensation, next = t->sum + adjusted;
    t->compensation = (next - t->sum) - adjusted;
    t->sum = next;
    return s;
}

static TextScore textGenerate(TextPath *p, uint32_t origin) {
    return textAdvance(p,0,origin,1);
}

static void textFork(uint32_t policy, uint32_t *dst, const uint32_t *src, size_t bytes) {
    if (policy == POLICY_OAK) oakFork(dst,src);
    else if (bytes) memcpy(dst,src,bytes);
}

static void textSubtree(TextPath *p, TextTree *tree, uint32_t **stack, uint32_t node, uint32_t depth, TextChoice v) {
    tree->choice[node] = v;
    tree->one[node] = textMarginal(v);
    tree->one[node*2u] = textConditional(v,0u);
    tree->one[node*2u+1u] = textConditional(v,2u);
    for (uint32_t symbol = 0; symbol < TEXT_ARITY; symbol++) {
        uint32_t next = node*TEXT_ARITY + symbol;
        tree->mass[next] = tree->mass[node] * v.q[symbol];
        if (next >= TEXT_SYMBOLS || !tree->mass[next]) continue;
        textFork(p->policy,stack[depth],p->state,p->bytes);
        TextChoice child = textAccept(p,depth,node-(1u<<(TEXT_SHIFT*depth)),symbol,(float)textLog(v.q[symbol]));
        textSubtree(p,tree,stack,next,depth+1u,child);
        p->received--;
        textFork(p->policy,p->state,stack[depth],p->bytes);
    }
}

static void textDistribution(const TextPath *src, TextTree *tree) {
    TextPath p = textClone(src);
    uint32_t *stack[TEXT_FACTORS];
    for (uint32_t i = 0; i+1 < TEXT_FACTORS; i++) stack[i] = textMemory(p.bytes);
    memset(tree, 0, sizeof *tree);
    tree->mass[1] = 1.0;
    textSubtree(&p,tree,stack,1u,0u,p.held);
    for (uint32_t i = 0; i+1 < TEXT_FACTORS; i++) free(stack[i]);
    textClose(&p);
    tree->greedy = 0;
    double sum = 0.0;
    for (uint32_t i = 0; i < TEXT_SYMBOLS; i++) {
        double pByte = tree->mass[TEXT_SYMBOLS+i];
        if (!(pByte >= 0.0 && pByte <= 1.0)) abort();
        sum += pByte;
        if (pByte > tree->mass[TEXT_SYMBOLS+tree->greedy]) tree->greedy = i;
    }
    if (!(fabs(sum - 1.0) <= TEXT_SYMBOLS * DBL_EPSILON)) abort();
}

static void checkTree(const TextTree *tree, const TextScore *s) {
    if (s->mass != tree->mass[TEXT_SYMBOLS+s->byte]) abort();
    for (uint32_t d = 0; d < TEXT_FACTORS; d++) {
        uint32_t node = (s->byte | TEXT_SYMBOLS) >> (CHAR_BIT - TEXT_SHIFT*d);
        if (memcmp(&s->choice[d],&tree->choice[node],sizeof(TextChoice))) abort();
    }
}

static __attribute__((noinline)) void textWindow(TextPath *p, Lane *l, uint32_t *extra, const float *shared, uint32_t end) {
    while (p->step < end) textSource(p, l, extra, shared);
}
