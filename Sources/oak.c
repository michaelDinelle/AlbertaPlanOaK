#include "geometry.h"
#include "policy.h"

_Static_assert(OAK_LANES == 1u, "");
_Static_assert(OAK_POLICY_MAX == 6u, "");
_Static_assert(OAK_UNIT_GROUPS == 3u, "");
_Static_assert(OAK_FANIN == 32u && OAK_FANIN_MIN == 16u, "");
_Static_assert(OAK_FEATURE_MAX % 8u == 0u, "");
_Static_assert(OAK_TAP_LEVELS == 7u && OAK_TUPLES_MAX == 23u && OAK_TAPS == 14u, "");
_Static_assert(OAK_OBSERVATION_LIMIT % 4u == 0u, "");
_Static_assert(OAK_FEATURE_TIMESCALE == 512u, "");

#define OAK_INV1(k) (1.0f / (float)(k))
#define OAK_INV4(k) OAK_INV1(k), OAK_INV1((k) + 1u), OAK_INV1((k) + 2u), OAK_INV1((k) + 3u)
#define OAK_INV16(k) OAK_INV4(k), OAK_INV4((k) + 4u), OAK_INV4((k) + 8u), OAK_INV4((k) + 12u)
#define OAK_INV64(k) OAK_INV16(k), OAK_INV16((k) + 16u), OAK_INV16((k) + 32u), OAK_INV16((k) + 48u)
_Static_assert(OAK_FEATURE_MAX <= OAK_FEATURE_STRIDE && (OAK_FEATURE_STRIDE * sizeof(float)) % 128u == 0u, "");
_Static_assert((OAK_UNITS % 8u) == 0u, "");

static const float INV_VISITS[OAK_FEATURE_TIMESCALE + 1u] = {
    0.0f,
    OAK_INV64(1u), OAK_INV64(65u), OAK_INV64(129u), OAK_INV64(193u),
    OAK_INV64(257u), OAK_INV64(321u), OAK_INV64(385u), OAK_INV64(449u)
};

static inline float4 oak_load4(const float *p) { float4 v; __builtin_memcpy(&v, p, sizeof v); return v; }
static inline void oak_store4(float *p, float4 v) { __builtin_memcpy(p, &v, sizeof v); }
static inline lane4 oak_finite4(float4 v) { return (lane4)vcaltq_f32((float32x4_t)v, vdupq_n_f32(INFINITY)); }
static inline float oak_sum4(float4 v) { float32x4_t p = vpaddq_f32((float32x4_t)v, (float32x4_t)v); return vget_lane_f32(vpadd_f32(vget_low_f32(p), vget_low_f32(p)), 0); }
static inline float4 oak_keepFinite4(float4 oldv, float4 newv) { return select4(oak_finite4(newv), newv, oldv); }
static inline float4 oak_finiteOrZero4(float4 v) { return select4(oak_finite4(v), v, splat4(0.0f)); }
static inline float oak_rsqrt_pos_s(float x) { float r = vrsqrtes_f32(x); return r * vrsqrtss_f32(x * r, r); }
static inline float oak_rcp_fast_s(float x) { float r = vrecpes_f32(x); return r * vrecpss_f32(x, r); }
static inline float oak_sqrt_ub_s(float x) { return x > 0.0f ? x * vrsqrtes_f32(x) * OAK_SQRT_UB_SCALE : 0.0f; }
static inline float4 oak_rsqrt4_pos(float4 x) { float32x4_t v = (float32x4_t)x, r = vrsqrteq_f32(v); return (float4)vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(v, r), r)); }
static inline float4 oak_rsqrt4_est(float4 x) { return select4((lane4)(x > splat4(0.0f)), (float4)vrsqrteq_f32((float32x4_t)x), splat4(0.0f)); }
static inline float4 oak_rcp4_fast(float4 x) { float32x4_t v = (float32x4_t)x, r = vrecpeq_f32(v); return (float4)vmulq_f32(r, vrecpsq_f32(v, r)); }
static inline float4 oak_exp4_le0(float4 x) {
    float4 n = __builtin_elementwise_floor(__builtin_elementwise_fma(x, splat4(1.44269504f), splat4(0.5f)));
    float4 f = __builtin_elementwise_fma(-n, splat4(1.428606765330187e-06f), __builtin_elementwise_fma(-n, splat4(0.693145751953125f), x));
    float4 f2 = f * f;
    float4 p0 = __builtin_elementwise_fma(splat4(0.5f), f2, __builtin_elementwise_fma(splat4(1.0f), f, splat4(1.0f)));
    float4 p1 = __builtin_elementwise_fma(splat4(1.0f / 24.0f), f, splat4(1.0f / 6.0f));
    float4 p = __builtin_elementwise_fma(f2 * f, p1, p0);
    float4 pow2 = (float4)vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32((float32x4_t)__builtin_elementwise_max(n, splat4(-149.0f))), vdupq_n_s32(127)), 23));
    return select4((lane4)(x < splat4(-87.33654f)), splat4(0.0f), p * pow2);
}
static inline float4 oak_tanh4(float4 x) {
    float4 x2 = x * x;
    float4 num = x * __builtin_elementwise_fma(x2, __builtin_elementwise_fma(x2, splat4(1.0f), splat4(105.0f)), splat4(945.0f));
    float4 den = __builtin_elementwise_fma(x2, __builtin_elementwise_fma(x2, splat4(15.0f), splat4(420.0f)), splat4(945.0f));
    float4 sat = (float4)vbslq_u32(vdupq_n_u32(0x80000000u), (uint32x4_t)x, (uint32x4_t)splat4(1.0f));
    return select4((lane4)vcagtq_f32((float32x4_t)x, vdupq_n_f32((float)OAK_CH_BINS)), sat, num * oak_rcp4_fast(den));
}

typedef struct { float mean, second, alpha, beta, trace, energy; } Channel;
typedef struct { float m[4], s[4], cm[4], cs[4]; } Trace7;
typedef struct { float4 mean, second, alpha, trace, energy; } ChStat4;
typedef struct { float offset[OAK_CELL_STRIDE], mean, energy, weight; uint32_t owner; } Response;
typedef struct { uint32_t key; float last, act[OAK_POLICY_MAX], tangent[OAK_POLICY_MAX]; } Transition;
typedef struct { uint32_t key; double visits, reward, mean, variance, scatter, cross; } Alignment;
_Static_assert(sizeof(Transition) <= 64u, "");
typedef struct { float sum, energy; uint32_t owner; } Correction;
typedef struct { uint16_t count, owner; } Votes;
typedef struct { uint32_t owner; float count[OAK_POLICY_MAX]; } VoteTotal;
typedef struct { float energy, gain; } Confidence;
typedef struct {
    uint32_t position[OAK_CONTEXT_LEVELS][OAK_POLICY_MAX], orders;
    float vote[OAK_POLICY_MAX], posterior[OAK_POLICY_MAX];
    uint32_t run, distance, suggested, index;
} Assessment;
typedef struct { uint32_t key; float visits, changes; } Landmark;
typedef struct { uint32_t start, path, scope, phase; } Passage;
typedef struct {
    Passage recent[OAK_SPAN];
    uint32_t steps, arrivals, path, head, phase, site, query, matched, familiar, prediction;
    float probability, importance;
} Retrieval;
typedef struct { uint32_t key, cue[OAK_RELATIONS], effect[OAK_RELATIONS], size, path[OAK_JOURNEY], name[OAK_JOURNEY]; } Relation;
typedef struct { uint32_t owner; float correct[OAK_JOURNEY]; } Order;

_Static_assert(sizeof(Votes) == 4u && OAK_CONTEXT_BINS >= (1u << 16u), "");
typedef struct { float q[OAK_POLICY_MAX]; uint32_t owner; uint16_t visits[OAK_POLICY_MAX]; } TableRowHead;
static const uint32_t VISIT_COUNT = UINT16_MAX >> 1u;
typedef struct { TableRowHead h; uint16_t predCell[OAK_DYNA_PREDS], predMeta; uint8_t modelProb[OAK_POLICY_MAX][3], modelTag[OAK_POLICY_MAX][2]; uint16_t modelNext[OAK_POLICY_MAX][2]; float modelReward[OAK_POLICY_MAX]; } ExactRow;
typedef struct { TableRowHead h; uint8_t distance[OAK_POLICY_MAX], pad[18]; } HistRow;

typedef struct { uint16_t cell, link; } PlanNode;
_Static_assert(OAK_PLAN_BUDGET <= (1u << (16u - OAK_CHAIN_BITS)) && OAK_EXACT <= (1u << 16u), "");
_Static_assert(sizeof(ExactRow) == 128u && sizeof(HistRow) == 64u && sizeof(PlanNode) == 4u, "");

_Static_assert(__builtin_offsetof(TableRowHead, visits) + sizeof(((TableRowHead *)0)->visits) >= sizeof(uint16x8_t) && OAK_POLICY_MAX <= sizeof(uint8x8_t), "");
_Static_assert(sizeof(HistRow) - __builtin_offsetof(HistRow, distance) >= sizeof(uint8x8_t), "");

typedef struct { uint32_t visits; float mean, square; } Bandit;

typedef struct {
    OakGeometry g;
    uint32_t direct, observationCount, obsStride, actionCount, box, stepCount, slot, fSlot, hashPower;
    uint32_t activeHead, learner, blockSteps, blockCount, self, action, qUnder, projectionIdle, initAction;
    uint32_t groupOff[OAK_UNIT_GROUPS], liveBlocks4;
    _Alignas(16) union { uint32_t actRng[16]; float boxRng[3][8]; };
    uint32_t qCell[2u * OAK_KEYS], qTag[2u * OAK_KEYS], qTried[OAK_KEYS], qOpen[OAK_KEYS], tapCount[2], tapKey, delayLive;
    uint32_t lastMismatch, psTag[OAK_DYNA_QUEUE], psCount, planGeneration, planAt, planOpenMissGen, planUnderMissGen;
    float psPrio[OAK_DYNA_QUEUE];
    uint8_t bankInit[OAK_HEADS], bankSlot[OAK_HEADS], histValid[2], histReadyOnce, exactReady;
    float invActions, invActionsM1, invQTried[OAK_KEYS];
    float reward, invStep, prevInvStep, initSign, td, tdNormalized, tdInv, advantage, advantageCenter, averageReward, actorStep;
    float4 rewardMoment;
    float aspiration, valTau, featureEnergy, previousValue, priorValue, cellVal, exactHit;
    _Alignas(16) float valGrpAlpha[4], valGrpG[4], valGrpM[4], valPrevDot[4], grpEnergy[4];
    float projBound, valBound, polBound[OAK_HEADS], pTraceBound, cellBound, traceBound, chBound;
    float groupEnergy[3][OAK_UNIT_GROUPS];
    float blockReward, obsCorr;
    Bandit returns[OAK_ARMS];
    float qTrust, qTrustEnergy, qInvNoise, qSupport;
    uint32_t coveredActions, transfer;
    float qSum[OAK_KEYS], qNoise[OAK_KEYS], tableFloor[OAK_KEYS], qInvCount[OAK_TAPS + 1u], tableGrow, tableShrink, qCellValue[OAK_CELL_STRIDE], qCellTaken, qCellGain, qCellNoise, qCellStep, boxSigma[2];
    _Alignas(16) float actionSignal[OAK_ACTION_PARAMS], actorCredit[OAK_CELL_STRIDE], logit[OAK_CELL_STRIDE];
    Channel actorMeta[OAK_HEADS];
    ChStat4 tail;
    _Alignas(16) float projectionStep[OAK_UNITS / 2u], projBias[OAK_UNITS / 2u], projGradSq[OAK_UNITS / 2u];
    uint32_t hashWeight[OAK_OBSERVATION_LIMIT], origin[OAK_TUPLES_MAX];
    uint32x4_t channelEnd;
    float4 rateRatio;
    uint32x2_t taps[2u * OAK_DELAY_LINE];
    float chCorr[OAK_OBSERVATION_LIMIT];
    uint32_t lastValue[OAK_OBSERVATION_LIMIT], component[OAK_CH_CELLS];
    uint32_t reuseIndex;
    int64_t reuse;
    _Alignas(128) ChStat4 chStat[OAK_OBSERVATION_LIMIT / 4u];
    uint16_t cellActive[2u * OAK_CELLS];
    _Alignas(128) Trace7 trace7[OAK_TAP_LEVELS * 2u];
    float4 lagRate[OAK_TAP_LEVELS];
    _Alignas(128) float control[OAK_POLICY_MAX * OAK_OBSERVATION_LIMIT];
    _Alignas(128) float feature[3u * OAK_FEATURE_STRIDE];
    _Alignas(128) float valueWeight[OAK_FEATURE_MAX], valueTrace[OAK_FEATURE_MAX];
    _Alignas(128) float policyTrace[OAK_POLICY_MAX * OAK_FEATURE_MAX];
    _Alignas(128) float projection[(OAK_UNITS / 2u) * OAK_FANIN];
    uint32_t priorResponse, priorKey, responseKey, responseCell;
    uint32_t previousPrecise, previousPreciseKey;
    float localSigma, sampleNoise;
    uint32_t trail[OAK_TAP_LEVELS], priorSequence, sequenceCell;
    uint32_t boxEpoch, voteBits, voteMask, nextWide[OAK_CONTEXT_LEVELS], contextFound[OAK_CONTEXT_LEVELS], contextCell[OAK_CONTEXT_LEVELS], prefix, contextTag[OAK_CONTEXT_LEVELS], contextAt, contextReady;
    uint32_t pastState[OAK_DELAY_LINE], power[OAK_CONTEXT_LEVELS];
    uint32_t transitionIndex;
    Assessment correction;
    uint32_t junction, segment;
    float traffic;
    Retrieval recall;
    Transition pending;
    Alignment alignment[OAK_PAYOFF_ROWS];
    _Alignas(128) float policyBank[OAK_HEADS][OAK_POLICY_MAX * OAK_FEATURE_MAX];
    _Alignas(128) float cell[OAK_CELL_ROWS * OAK_CELL_WORDS];
    _Alignas(128) union {
        struct {
            _Alignas(128) uint64_t written[OAK_EXACT / 64u];
            _Alignas(128) Response response[OAK_EXACT];
            _Alignas(128) Response detail[OAK_EXACT];
            _Alignas(128) uint64_t observed[OAK_HIST/64u];
            _Alignas(128) Transition transition[OAK_HIST];
            _Alignas(128) uint64_t listed[OAK_HIST/64u];
            _Alignas(128) union { Correction sequence[OAK_HIST]; Relation relations[OAK_SLOTS]; };
            _Alignas(128) Votes context[OAK_CONTEXT_LEVELS][OAK_CONTEXT_BINS];
            _Alignas(128) VoteTotal wide[OAK_CONTEXT_LEVELS][OAK_VOTE_ROWS];
            _Alignas(128) uint64_t known[OAK_EXACT / 64u];
            _Alignas(128) Confidence confidence[OAK_CONTEXT_LEVELS][OAK_ORDER_BINS];
            uint32_t stream[OAK_HIST];
            uint16_t latest[OAK_HIST];
            Confidence continuation[OAK_MATCH_BINS];
            _Alignas(128) Order association[OAK_SLOTS];
            Landmark heads[OAK_HIST];
            uint32_t ends[OAK_HIST];
            struct { float hits, visits; uint32_t owner; } hazard[OAK_HIST];
        };
        struct {
            uint64_t activeExact[OAK_EXACT / 64u], activeHistory[OAK_HIST / 64u];
            _Alignas(128) uint32_t exactOwner[OAK_EXACT];
            _Alignas(128) ExactRow exactTable[OAK_EXACT];
            _Alignas(128) HistRow histTable[OAK_HIST];
            PlanNode planQueue[OAK_PLAN_BUDGET];
            uint32_t planStamp[OAK_EXACT];
        };
    };
    _Alignas(128) float cellPolicyBank[OAK_HEADS-1u][OAK_CELL_ROWS * OAK_CELL_STRIDE];
} OakAgent;

enum { HEAD_TD, HEAD_NATURAL, HEAD_TRUST };
enum { TABLE_EXACT, TABLE_HISTORY, TABLE_PLAN, TABLE_FRONTIER, TABLE_CELLQ };
_Static_assert(HEAD_TRUST + 1u == OAK_HEADS && TABLE_CELLQ + 1u == OAK_TABLE_ARMS, "");
static inline int tdScaleActive(const OakAgent *a, uint32_t head) { return head == HEAD_TD || (a->box && head == HEAD_NATURAL); }
static const float TRACE_RATE_7[OAK_TAP_LEVELS] = {
    1.0f / (float)OAK_TAP_LAG(0u), 1.0f / (float)OAK_TAP_LAG(1u), 1.0f / (float)OAK_TAP_LAG(2u),
    1.0f / (float)OAK_TAP_LAG(3u), 1.0f / (float)OAK_TAP_LAG(4u), 1.0f / (float)OAK_TAP_LAG(5u),
    1.0f / (float)OAK_TAP_LAG(6u)
};
static const float TRACE_RATE_2[2] = { 1.0f / (float)OAK_TAP_LAG(0u), 1.0f / (float)OAK_TAP_LAG(4u) };
static inline const float *traceRates(uint32_t levels) { return levels == 7u ? TRACE_RATE_7 : TRACE_RATE_2; }

static inline float *features(OakAgent *a, uint32_t fSlot) { return a->feature + fSlot * OAK_FEATURE_STRIDE; }
static inline uint32_t prevFSlot(uint32_t fSlot) { return fSlot == 0u ? 2u : fSlot - 1u; }
static inline uint32_t prev2FSlot(uint32_t fSlot) { return fSlot == 2u ? 0u : fSlot + 1u; }
static inline uint32_t policyRows(const OakAgent *a) { return a->actionCount - (a->box ? 0u : 1u); }
typedef struct {
    uint32_t row, value, policy, extra, stride, outputs, choices;
} CellLayout;

static inline CellLayout cellLayout(uint32_t box, uint32_t n) {
    uint32_t k = box ? n : n - 1u;
    uint32_t stride = !box && n <= 2u ? 1u : k <= 4u ? 4u : OAK_CELL_STRIDE;
    if (box) {
        if (n <= 3u) return (CellLayout){4,3,0,0,stride,k,0};
        return (CellLayout){8,7,0,4,stride,k,0};
    }
    if (n <= 2u) return (CellLayout){4,2,3,0,stride,1,n};
    if (n == 3u) return (CellLayout){8,3,4,0,stride,n,n};
    if (n == 4u) return (CellLayout){8,7,4,0,stride,k,n};
    return (CellLayout){OAK_CELL_WORDS,7,8,6,stride,k,n};
}

static inline uint32_t cellPolicy(CellLayout c, uint32_t d) {
    return d < 4u ? c.policy + d : c.extra + (d - 4u);
}

static inline TableRowHead *tableRow(OakAgent *a, uint32_t key, uint32_t cell) { return key == 0u ? &a->exactTable[cell].h : &a->histTable[cell].h; }
static inline const TableRowHead *tableRowConst(const OakAgent *a, uint32_t key, uint32_t cell) { return key == 0u ? &a->exactTable[cell].h : &a->histTable[cell].h; }
static inline uint8_t tag8(uint32_t tag) { return (uint8_t)(((tag ^ (tag >> 8u) ^ (tag >> 16u) ^ (tag >> 24u)) & 0xffu) | 1u); }

static inline __attribute__((always_inline)) void projectChunk4(
    float *restrict w, float *restrict bPtr, const float *restrict sigPtr,
    const float32x4_t *vx, const float32x4_t *vp, uint32_t blocks4, int learning, float *restrict outPtr
) {
    float32x4_t sig = (float32x4_t)oak_load4(sigPtr), b = (float32x4_t)oak_load4(bPtr);
    if (learning) { b = vaddq_f32(b, sig); oak_store4(bPtr, (float4)b); }
    float32x4_t acc0 = b, acc1 = vdupq_n_f32(0.0f), acc2 = acc1, acc3 = acc1;
    #pragma clang loop unroll(full)
    for (uint32_t c = 0u; c < blocks4; c++, w += 16u) {
        float32x4_t w0 = (float32x4_t)oak_load4(w), w1 = (float32x4_t)oak_load4(w + 4u);
        float32x4_t w2 = (float32x4_t)oak_load4(w + 8u), w3 = (float32x4_t)oak_load4(w + 12u);
        if (learning) {
            float32x4_t p = vp[c];
            w0 = vfmaq_laneq_f32(w0, sig, p, 0); w1 = vfmaq_laneq_f32(w1, sig, p, 1);
            w2 = vfmaq_laneq_f32(w2, sig, p, 2); w3 = vfmaq_laneq_f32(w3, sig, p, 3);
            oak_store4(w, (float4)w0); oak_store4(w + 4u, (float4)w1);
            oak_store4(w + 8u, (float4)w2); oak_store4(w + 12u, (float4)w3);
        }
        float32x4_t x = vx[c];
        acc0 = vfmaq_laneq_f32(acc0, w0, x, 0); acc1 = vfmaq_laneq_f32(acc1, w1, x, 1);
        acc2 = vfmaq_laneq_f32(acc2, w2, x, 2); acc3 = vfmaq_laneq_f32(acc3, w3, x, 3);
    }
    oak_store4(outPtr, (float4)vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
}

static inline __attribute__((always_inline)) void projectUnitsSpec(
    OakAgent *a, const float *restrict xCur, const float *restrict xPrev2, float *restrict unit, uint32_t fanIn, uint32_t blocks4, int learning, int single
) {
    float32x4_t vx[OAK_FANIN / 4u], vp[OAK_FANIN / 4u];
    uint32_t u = 0u;
    #pragma clang loop unroll(full)
    for (uint32_t grp = 0; grp < OAK_PROJECTION_GROUPS; grp++) {
        if (grp && single) return;
        uint32_t off = grp ? a->groupOff[grp] : 0u;
        if (grp && (blocks4*4u < fanIn || off == a->groupOff[grp - 1u])) {
            a->groupEnergy[a->fSlot][grp] = a->groupEnergy[a->fSlot][grp - 1u];
        } else {
            float32x4_t e0 = vdupq_n_f32(0.0f), e1 = e0;
            #pragma clang loop unroll(full)
            for (uint32_t c = 0u; c < blocks4; c++) {
                float32x4_t v = (float32x4_t)oak_load4(xCur + off + 4u * c);
                vx[c] = v;
                if (c & 1u) e1 = vfmaq_f32(e1, v, v); else e0 = vfmaq_f32(e0, v, v);
                if (learning) vp[c] = (float32x4_t)oak_load4(xPrev2 + off + 4u * c);
            }
            a->groupEnergy[a->fSlot][grp] = 1.0f + oak_sum4((float4)vaddq_f32(e0, e1));
        }
        uint32_t end = single ? 4u : OAK_FIRST_UNITS + 4u * grp;
        for (; u < end; u += 4u)
            projectChunk4(a->projection + u * fanIn, a->projBias + u, a->projectionStep + u, vx, vp, blocks4, learning, unit + u);
    }
}

static __attribute__((noinline, no_stack_protector)) void projectUnits(OakAgent *a, const float *x, const float *history, float *unit, int single, int learning) {
    if (a->g.fanIn == OAK_FANIN_MIN) projectUnitsSpec(a, x, history, unit, OAK_FANIN_MIN, OAK_FANIN_MIN / 4u, learning, single);
    else if (a->liveBlocks4 <= 6u) projectUnitsSpec(a, x, history, unit, OAK_FANIN, 6u, learning, single);
    else projectUnitsSpec(a, x, history, unit, OAK_FANIN, OAK_FANIN / 4u, learning, single);
}

#define OAK_POLICY_ROWS(n, f, ...) do { \
    if ((n) == 1u) f(1u, __VA_ARGS__); \
    else if ((n) == 2u) f(2u, __VA_ARGS__); \
    else if ((n) == 3u) f(3u, __VA_ARGS__); \
    else if ((n) == 4u) f(4u, __VA_ARGS__); \
    else if ((n) == 5u) f(5u, __VA_ARGS__); \
    else f(OAK_POLICY_MAX, __VA_ARGS__); \
} while (0)

static inline __attribute__((always_inline)) void evalLinearSpec(uint32_t rows, const float *restrict vw, const float *restrict policy, const float *restrict x, uint32_t count, float *value, float *logits) {
    uint32_t nv = rows <= 2u || rows == OAK_POLICY_MAX ? 4u : 2u, np = rows <= 2u ? 4u : 2u;
    float4 v[4] = {0}, w[4][OAK_POLICY_MAX] = {0};
    const float *p = (const float *)opaque(policy);
    uint32_t stride = 4u * nv;
    #pragma clang loop unroll(disable)
    for (; count >= stride; count -= stride, x += stride, vw += stride, p += stride * rows) {
        #pragma clang loop unroll(full)
        for (uint32_t j = 0; j < nv; j += 2u) {
            #pragma clang loop unroll(full)
            for (uint32_t l = 0; l < 2u; l++) {
                uint32_t k = j+l;
                float4 z = oak_load4(x + 4u*k);
                v[k] = __builtin_elementwise_fma(oak_load4(vw + 4u*k), z, v[k]);
                #pragma clang loop unroll(full)
                for (uint32_t r = 0; r < rows; r++)
                    w[k % np][r] = __builtin_elementwise_fma(oak_load4(p + (k*rows + r)*4u), z, w[k % np][r]);
            }
        }
    }
    if (nv == 4u && count) {
        #pragma clang loop unroll(full)
        for (uint32_t j = 0; j < 2u; j++) {
            uint32_t a = nv == 4u ? 0u : j, b = np == 4u ? 0u : j;
            float4 z = oak_load4(x + 4u * j);
            v[a] = __builtin_elementwise_fma(oak_load4(vw + 4u * j), z, v[a]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0; r < rows; r++)
                w[b][r] = __builtin_elementwise_fma(oak_load4(p + (j * rows + r) * 4u), z, w[b][r]);
        }
    }
    *value = oak_sum4(nv == 4u ? (v[0] + v[1]) + (v[2] + v[3]) : v[0] + v[1]);
    #pragma clang loop unroll(full)
    for (uint32_t r = 0; r < rows; r++) {
        float4 total = w[0][r] + w[1][r];
        if (np == 4u) total += w[2][r] + w[3][r];
        logits[r] = oak_sum4(total);
    }
}

static inline __attribute__((always_inline)) void metaStep(Channel *c, float signal, float inverseAge, float metaRate, float decay, float alphaFloor) {
    float mg = signal * c->trace, ge = keepFinite(c->energy, c->energy + inverseAge * (mg * mg - c->energy));
    float db = metaRate * (mg * vrsqrtes_f32(fmaxf(ge, 0.0f) + inverseAge));
    float na = keepFinite(c->alpha, fminf(fmaxf(c->alpha * fmaf(db, fmaf(db, 0.5f, 1.0f), 1.0f), alphaFloor), 1.0f));
    float nh = keepFinite(c->trace, (1.0f - decay) * fmaxf(0.0f, 1.0f - c->alpha) * c->trace + c->alpha * signal);
    c->alpha = na; c->trace = nh; c->energy = ge;
}
static inline __attribute__((always_inline)) float4 standardize(
    ChStat4 *c, float4 x, float4 inverseAge, float4 floorRate, float4 metaRate, float4 decay,
    float4 minRate, float4 maxRate, float4 ridge, int guarded, int refine
) {
    float4 zero = splat4(0.0f), one = splat4(1.0f), half = splat4(0.5f);
    float4 sig = x - c->mean, mg = sig * c->trace;
    float4 energy = __builtin_elementwise_fma(inverseAge, __builtin_elementwise_fma(mg, mg, -c->energy), c->energy);
    if (guarded) energy = oak_keepFinite4(c->energy, energy);
    float4 variance = __builtin_elementwise_max(energy, zero) + inverseAge;
    float4 delta = metaRate * mg * (guarded ? oak_rsqrt4_est(variance) : (float4)vrsqrteq_f32((float32x4_t)variance));
    float4 step = __builtin_elementwise_fma(delta, __builtin_elementwise_fma(delta, half, one), one);
    float4 alpha = __builtin_elementwise_min(__builtin_elementwise_max(c->alpha * step, minRate), maxRate);
    float4 keep = one - c->alpha;
    float4 trace = __builtin_elementwise_fma(decay * (guarded ? __builtin_elementwise_max(zero, keep) : keep), c->trace, c->alpha * sig);
    lane4 fin = oak_finite4(x);
    if (guarded) {
        lane4 update = fin & oak_finite4(sig);
        alpha = select4(update, oak_keepFinite4(c->alpha, alpha), c->alpha);
        trace = select4(update, oak_keepFinite4(c->trace, trace), c->trace);
        energy = select4(update, energy, c->energy);
    }
    float4 rate = __builtin_elementwise_max(floorRate, alpha);
    float4 mean = __builtin_elementwise_fma(rate, sig, c->mean);
    float4 second = __builtin_elementwise_fma(rate, __builtin_elementwise_fma(x, x, -c->second), c->second);
    if (guarded) {
        mean = select4(fin, oak_keepFinite4(c->mean, mean), c->mean);
        second = select4(fin, oak_keepFinite4(c->second, second), c->second);
    }
    *c = (ChStat4){mean, second, alpha, trace, energy};
    variance = __builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), zero) + ridge;
    return (x - mean) * (refine ? oak_rsqrt4_pos(variance) : (float4)vrsqrteq_f32((float32x4_t)variance));
}
static inline uint32_t addressHash(uint32_t hash) {
    hash ^= hash >> 15u;
    hash *= 0x2C1B3C6Du;
    return hash ^ (hash >> 12u);
}
static inline uint32_t tableCell(uint32_t hash, uint32_t bits) { return addressHash(hash) >> (32u - bits); }
static inline uint32_t cellCode(float value, uint32_t fine) { return fine ? (uint32_t)oak_clamp(floorf(value + 0.5f * (float)OAK_CH_BINS), 0.0f, (float)(OAK_CH_BINS - 1u)) : (uint32_t)oak_clamp(floorf(value + 0.5f * (float)OAK_COARSE_BINS), 0.0f, (float)(OAK_COARSE_BINS - 1u)); }
static inline lane4 cellCode4(float4 value, uint32_t fine) { return (lane4)vminq_u32(vcvtq_u32_f32((float32x4_t)(value + splat4(fine ? 0.5f * (float)OAK_CH_BINS : 0.5f * (float)OAK_COARSE_BINS))), vdupq_n_u32(fine ? (OAK_CH_BINS - 1u) : (OAK_COARSE_BINS - 1u))); }
static inline uint32x4_t mixHash4(uint32x4_t h) { h = veorq_u32(h, vshrq_n_u32(h, 15)); h = vmulq_n_u32(h, 0x2C1B3C6Du); return vsraq_n_u32(vdupq_n_u32(OAK_CH_CELLS), veorq_u32(h, vshrq_n_u32(h, 12)), 32 - OAK_TABLE_BITS); }
#define OAK_COARSE_OF(f) ((f) <= 2u ? 0u : (f) >= 4u ? 2u : 1u)
_Static_assert(OAK_COARSE_OF(0u) == 0u, "");
static const uint8_t COARSE_CODE[16] = { OAK_COARSE_OF(0u), OAK_COARSE_OF(1u), OAK_COARSE_OF(2u), OAK_COARSE_OF(3u), OAK_COARSE_OF(4u), OAK_COARSE_OF(5u), OAK_COARSE_OF(6u) };
static inline uint32x4_t coarseOf4(uint32x4_t code) { return vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(COARSE_CODE), vreinterpretq_u8_u32(code))); }
static inline uint32x4_t settledCode4(float4 sd, float4 sd2, float4 sq4) {
    uint32x4_t one = vdupq_n_u32(1u), negative = vcltzq_s32(vreinterpretq_s32_f32((float32x4_t)sd));
    return vbslq_u32(negative, vaddq_u32(one, vcgtq_f32((float32x4_t)sd2, (float32x4_t)sq4)), vsubq_u32(one, vcgeq_f32((float32x4_t)sd2, (float32x4_t)sq4)));
}

static __attribute__((noinline, cold)) void rescanTraceBound(OakAgent *a) {
    uint32_t obsN = a->observationCount, obsStride = a->obsStride, width = obsN <= 2u ? obsN : obsStride, levels = a->g.traceLevels; float m = 0.0f;
    const float *traces = features(a, a->fSlot) + a->g.projected;
    for (uint32_t i = 0; i < obsN * levels; i++) m = fmaxf(m, fabsf(traces[i]));
    if (levels > 2u) {
        for (uint32_t lv = 0u; lv < 7u; lv++) {
            const uint32_t start = lv * width;
            for (uint32_t o = 0u; o < obsN; o++) {
                const Trace7 *t7 = a->trace7 + ((start+o) >> 2u); uint32_t l = (start+o) & 3u;
                m = fmaxf(m, fabsf(t7->m[l]));
                m = fmaxf(m, sqrtf(fabsf(t7->s[l])));
                m = fmaxf(m, fmaxf(fabsf(t7->cm[l]), sqrtf(fabsf(t7->cs[l]))));
            }
        }
    }
    for (uint32_t o = 0u; o < obsN; o++) m = fmaxf(m, sqrtf(fabsf(a->chCorr[o])));
    if (!a->box) for (uint32_t d = 0u; d < a->actionCount; d++) {
        const float *cr = a->control + d * obsStride;
        for (uint32_t o = 0u; o < obsN; o++) m = fmaxf(m, fabsf(cr[o]));
    }
    a->traceBound = m;
}
static __attribute__((noinline, cold)) void encodeCtrlSlow(OakAgent *a, const float *restrict x, const float *restrict previous, float rate, float track) {
    float maxCorr = 0.0f;
    uint32_t obsN = a->observationCount, obsStride = a->obsStride, act = a->action;
    for (uint32_t o = 0u; o < obsN; o++) {
        float cc = keepFinite(a->chCorr[o], fmaf(track, x[o] * previous[o] - a->chCorr[o], a->chCorr[o])), ch = x[o] - previous[o];
        a->chCorr[o] = cc; maxCorr = fmaxf(maxCorr, cc);
        if (!a->box && obsN > 1u) {
            float *c = a->control + act * obsStride + o;
            *c = keepFinite(*c, fmaf(rate, fmaf(a->actionSignal[act], ch, -*c), *c));
        }
    }
    a->obsCorr = maxCorr >= 1.0f ? 1.0f : maxCorr * maxCorr; rescanTraceBound(a);
}
static inline float traceInvStd(float rate, float corr, float ridge) {
    float q = (1.0f - rate) * corr;
    float var = (rate / (2.0f - rate)) * ((1.0f + q) / fmaxf(1.0f - q, ridge));
    return oak_rsqrt_pos_s(fminf(var, 1.0f) + ridge);
}
static __attribute__((noinline, cold)) void traceSlow(
    OakAgent *a, float *restrict x, const float *restrict standardized, const float *restrict obs,
    uint32_t obsN, uint32_t obsStride, float momentRate, float settleRate, float ridge,
    uint32_t *restrict fineSum, uint32_t *restrict coarseSum, uint32_t *restrict settledSum
) {
    const uint32_t *restrict weight = a->hashWeight;
    uint32_t width = obsN <= 2u ? obsN : obsStride, levels = a->g.traceLevels;
    const float *rates = traceRates(levels);
    const float *oldTrace = features(a, prevFSlot(a->fSlot)) + a->g.projected;
    if (levels <= 2u) {
        float corr = sqrtf(fmaxf(a->obsCorr, 0.0f));
        for (uint32_t lv = 0u; lv < levels; lv++) {
            float *tr = x + a->g.projected + lv * obsN, invS = traceInvStd(rates[lv], corr, ridge);
            uint32_t fs = 0u, cs = 0u;
            for (uint32_t o = 0u; o < obsN; o++) {
                float st = standardized[o], lvOld = oldTrace[lv * obsN + o];
                float val = isfinite(obs[o]) ? keepFinite(lvOld, fmaf(rates[lv], st - lvOld, lvOld)) : lvOld;
                tr[o] = val;
                uint32_t fc = cellCode(finiteOrZero(val * invS), 1u), w = weight[o];
                fs += fc * w; cs += COARSE_CODE[fc] * w;
            }
            fineSum[lv] = fs; coarseSum[lv] = cs; settledSum[lv] = 0u;
        }
    } else {
        for (uint32_t lv = 0u; lv < 7u; lv++) {
            float *tr = x + a->g.projected + lv * obsN;
            uint32_t start = lv * width;
            uint32_t fs = 0u, cs = 0u, ss = 0u;
            for (uint32_t o = 0u; o < obsN; o++) {
                Trace7 *t7 = a->trace7 + ((start+o) >> 2u); uint32_t l = (start+o) & 3u;
                float st = standardized[o], lvOld = oldTrace[lv * obsN + o];
                float val = isfinite(obs[o]) ? keepFinite(lvOld, fmaf(rates[lv], st - lvOld, lvOld)) : lvOld;
                tr[o] = val;
                float sq = val * val;
                float m = keepFinite(t7->m[l], fmaf(momentRate, val - t7->m[l], t7->m[l])), s = keepFinite(t7->s[l], fmaf(momentRate, sq - t7->s[l], t7->s[l]));
                t7->m[l] = m; t7->s[l] = s;
                uint32_t fc = cellCode(finiteOrZero((val - m) * oak_rsqrt(fmaxf(fmaf(-m, m, s), 0.0f) + ridge)), 1u), w = weight[o];
                fs += fc * w; cs += COARSE_CODE[fc] * w;
                float ct = keepFinite(t7->cm[l], fmaf(settleRate, val - t7->cm[l], t7->cm[l])), sp = keepFinite(t7->cs[l], fmaf(settleRate, sq - t7->cs[l], t7->cs[l]));
                t7->cm[l] = ct; t7->cs[l] = sp;
                float sd = val - ct, sv = fmaxf(fmaf(-ct, ct, sp), 0.0f) + ridge; uint32_t sc = 1u;
                if (isfinite(sd) && isfinite(sv)) { float thr = (OAK_ELIGIBILITY_DECAY * OAK_ELIGIBILITY_DECAY) * sv; if (sd < 0.0f && sd * sd > thr) sc = 0u; else if (sd > 0.0f && sd * sd >= thr) sc = 2u; }
                ss += sc * w;
            }
            fineSum[lv] = fs; coarseSum[lv] = cs; settledSum[lv] = ss;
        }
    }
    rescanTraceBound(a);
}
static inline __attribute__((always_inline)) float4 trace7Chunk(
    Trace7 *restrict t7, float4 oldL, float4 st, uint32x4_t w,
    float4 vRate, float4 vMoment, float4 vSettle, float4 vRidge, float4 vZero, float4 vQuarter,
    uint32x4_t *fAcc, uint32x4_t *cAcc, uint32x4_t *sAcc
) {
    float4 val = __builtin_elementwise_fma(vRate, st - oldL, oldL);
    float4 sq = val * val;
    float4 om = oak_load4(t7->m), os = oak_load4(t7->s);
    float4 mean = __builtin_elementwise_fma(vMoment, val - om, om);
    float4 second = __builtin_elementwise_fma(vMoment, sq - os, os);
    float4 ocm = oak_load4(t7->cm), ocs = oak_load4(t7->cs);
    float4 cm = __builtin_elementwise_fma(vSettle, val - ocm, ocm);
    float4 cs = __builtin_elementwise_fma(vSettle, sq - ocs, ocs);
    oak_store4(t7->m, mean); oak_store4(t7->s, second); oak_store4(t7->cm, cm); oak_store4(t7->cs, cs);
    float4 invStd = oak_rsqrt4_pos(__builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), vZero) + vRidge);
    uint32x4_t fc = (uint32x4_t)cellCode4((val - mean) * invStd, 1u);
    float4 sd = val - cm, sv = __builtin_elementwise_max(__builtin_elementwise_fma(-cm, cm, cs), vZero) + vRidge;
    *fAcc = vmlaq_u32(*fAcc, fc, w);
    *cAcc = vmlaq_u32(*cAcc, coarseOf4(fc), w);
    *sAcc = vmlaq_u32(*sAcc, settledCode4(sd, sd * sd, vQuarter * sv), w);
    return val;
}

#define OAK_FNV 0x01000193u

static inline uint32x4_t bindTaps(uint32x4_t v, uint32_t m) {
    uint32_t t = OAK_TUPLES_MAX + 2u * OAK_OBSERVATION_LIMIT + 1u + m;
    uint32x4_t keys = { t, t + OAK_TAP_LEVELS, t + 1u, t + 1u + OAK_TAP_LEVELS };
    return mixHash4(vmulq_n_u32(veorq_u32(vmulq_n_u32(keys, 0x9E3779B9u), v), OAK_FNV));
}

static inline void storeIndices(uint16_t *p, uint32x4_t idx) { vst1_u16(p, vmovn_u32(idx)); }

static inline void encodeBins(uint16_t *p, uint32_t o, uint32x4_t code) {
    uint32x4_t lanes = vaddq_u32(vdupq_n_u32(o), (uint32x4_t){0, 1, 2, 3});
    storeIndices(p + o, vmlaq_n_u32(code, lanes, OAK_CH_BINS));
}

static inline __attribute__((always_inline)) uint32_t encodeTaps(OakAgent *a, uint32_t key, uint16_t *restrict taps) {
    a->tapKey = key;
    if (!a->delayLive) return 0u;
    _Static_assert(OAK_TAP_LEVELS == 7u, "");
    const uint32x2_t *p = a->taps + (a->stepCount & (OAK_DELAY_LINE - 1u));
    uint32x2_t t[OAK_TAP_LEVELS];
    #pragma clang loop unroll(full)
    for (uint32_t i = 0; i < OAK_TAP_LEVELS; i++) t[i] = p[OAK_DELAY_LINE - OAK_TAP_LAG(i)];
    uint32x4_t x = vcombine_u32(t[0], t[1]), y = vcombine_u32(t[2], t[3]);
    uint32x4_t z = vcombine_u32(t[4], t[5]), w = vcombine_u32(t[5], t[6]);
    if (!vmaxvq_u32(x | y | z | w)) return 0u;
    uint32x4_t s0 = bindTaps(x, 0u), s1 = bindTaps(y, 2u), s2 = bindTaps(z, 4u), s3 = bindTaps(w, 5u);
    if (vminvq_u32(vminq_u32(vminq_u32(x,y), vminq_u32(z,w)))) {
        storeIndices(taps, s0); storeIndices(taps + 4u, s1); storeIndices(taps + 8u, s2); storeIndices(taps + 10u, s3);
        return OAK_TAPS;
    }
    uint32_t live = 0u; uint16_t cells[OAK_TAPS];
    storeIndices(cells, s0); storeIndices(cells + 4u, s1); storeIndices(cells + 8u, s2); storeIndices(cells + 10u, s3);
    #pragma clang loop unroll(full)
    for (uint32_t i = 0; i < OAK_TAP_LEVELS; i++) {
        taps[live] = cells[2u*i]; live += t[i][0] != 0u;
        taps[live] = cells[2u*i + 1u]; live += t[i][1] != 0u;
    }
    return live;
}

static inline __attribute__((always_inline)) void encodeFinish(
    OakAgent *a, const float *restrict x, const uint32_t *restrict fineSum, const uint32_t *restrict coarseSum, const uint32_t *restrict settledSum,
    uint32_t f0, uint32_t c0, uint32_t exactSum, float maxCorr, float rate, int doExact, int doFastCorr
) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, levels = g.traceLevels, tuples = g.tuples;
    uint16_t *cells = a->cellActive + a->slot * OAK_CELLS + obsN;
    if (doFastCorr) {
        a->obsCorr = maxCorr >= 1.0f ? 1.0f : maxCorr * maxCorr;
    } else if (a->stepCount > 0u) {
        encodeCtrlSlow(a, x, features(a, prevFSlot(a->fSlot)), rate, g.trackingRate);
    }
    uint32_t power = a->hashPower;
    if (!doExact) {
        a->responseKey = power + exactSum;
        a->responseCell = tableCell(a->responseKey, OAK_EXACT_BITS);
        __builtin_prefetch(a->response + a->responseCell, 1, 3);
    }
    if (doExact) {
        uint32_t exact = a->origin[0] + exactSum;
        uint32_t exactCell = tableCell(exact, OAK_EXACT_BITS);
        a->qCell[a->slot * OAK_KEYS] = exactCell; a->qTag[a->slot * OAK_KEYS] = exact;
        if (a->exactReady) {
            if (a->stepCount > 0u) __builtin_prefetch(&a->exactTable[a->qCell[(1u - a->slot) * OAK_KEYS]], 1, 3);
            if (a->exactHit >= g.ridgeFloor) {
                __builtin_prefetch(&a->exactTable[exactCell], 0, 3);
                if (a->qTried[0] < OAK_EXACT) {
                    uint32_t history = exact;
                    for (uint32_t lv = 0u; lv < levels; lv++) history = history * power + fineSum[lv];
                    uint32_t histCell = tableCell(history, OAK_HIST_BITS);
                    a->qCell[a->slot * OAK_KEYS + 1u] = histCell; a->qTag[a->slot * OAK_KEYS + 1u] = history;
                    if (a->histReadyOnce) {
                        if (a->stepCount > 0u) __builtin_prefetch(a->histTable + a->qCell[(1u - a->slot) * OAK_KEYS + 1u], 1, 3);
                        __builtin_prefetch(a->histTable + histCell, 0, 3);
                    }
                    a->histValid[a->slot] = 1u;
                } else a->histValid[a->slot] = 0u;
            } else a->histValid[a->slot] = 0u;
        } else {
            if (a->stepCount > 0u) __builtin_prefetch(&a->exactOwner[a->qCell[(1u - a->slot) * OAK_KEYS]], 1, 3);
            __builtin_prefetch(&a->exactOwner[exactCell], 0, 3);
            a->histValid[a->slot] = 0u;
        }
    }
    uint32x2_t start = {c0, f0}, prefix = vmul_n_u32(start, power);
    uint32x2_t first = vadd_u32(vld1_u32(a->origin), start);
    uint32x2_t next = {coarseSum[0], fineSum[0]};
    storeIndices(cells, mixHash4(vcombine_u32(first, vadd_u32(vld1_u32(a->origin + 2), vadd_u32(prefix, next)))));
    if (levels == 2u) {
        uint32x2_t last = {coarseSum[1], fineSum[1]};
        uint32x2_t h = vadd_u32(vld1_u32(a->origin + 4), vadd_u32(prefix, last));
        uint32x4_t codes = mixHash4(vcombine_u32(h, h));
        cells[4] = codes[0]; cells[5] = codes[1];
    } else {
        #pragma clang loop unroll(full)
        for (uint32_t i = 1u; i < OAK_TAP_LEVELS; i += 2u) {
            uint32x2x2_t z = vzip_u32(vld1_u32(coarseSum + i), vld1_u32(fineSum + i));
            uint32x4_t pairs = vcombine_u32(z.val[0], z.val[1]) + vcombine_u32(prefix, prefix);
            uint32_t at = 2u * (i+1u);
            storeIndices(cells + at, mixHash4(vld1q_u32(a->origin + at) + pairs));
        }
        uint32_t at = 2u * (OAK_TAP_LEVELS + 1u);
        storeIndices(cells + at, mixHash4(vld1q_u32(a->origin + at) + vld1q_u32(settledSum)));
        storeIndices(cells + tuples - 4u, mixHash4(vld1q_u32(a->origin + tuples - 4u) + vld1q_u32(settledSum + OAK_TAP_LEVELS - 4u)));
    }
    uint32_t baseF = first[1];
    if (doExact) a->tapCount[a->slot] = encodeTaps(a, baseF, cells + tuples + obsN);

}

static __attribute__((noinline, no_stack_protector, preserve_none)) void encode(
    OakAgent *a, float *restrict x, uint32_t exact, uint32_t *restrict fineSum, uint32_t *restrict coarseSum,
    const uint32_t *restrict settledSum, int traceSafe, float ridge
) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, obsStride = a->obsStride;
    const uint32_t *restrict weight = a->hashWeight;
    uint32x4_t f0Lanes = vdupq_n_u32(0u), c0Lanes = f0Lanes;
    uint16_t *cells = a->cellActive + a->slot * OAK_CELLS + obsN;
    uint16_t *bins = cells - obsN;
    int doExact = !a->box, doFastCorr = a->stepCount > 0u && traceSafe, doCtrl = doFastCorr && doExact && obsN > 1u;
    uint32_t act = a->action;
    const float *restrict previous = features(a, prevFSlot(a->fSlot));
    float *restrict chCorr = a->chCorr;
    float rate = a->prevInvStep, omr = 1.0f - rate, ra = rate * a->actionSignal[act];
    float *restrict crBase = a->control + act * obsStride;
    float4 vTrack = splat4(g.trackingRate), vMaxCorr = splat4(0.0f), vOneMinusRate = splat4(omr), vRa = splat4(ra);
    float4 vZero = splat4(0.0f), vOne = splat4(1.0f), vRidge = splat4(ridge);
    int project = traceSafe && g.traceLevels == 2u;
    const float *prior = previous + g.projected;
    float *tr0 = x + g.projected, *tr1 = tr0 + obsN;
    float4 vI0 = vZero, vI1 = vZero;
    float4 vR0 = splat4(TRACE_RATE_2[0]), vR1 = splat4(TRACE_RATE_2[1]);
    uint32x4_t f0 = vdupq_n_u32(0u), c0 = f0, f1 = f0, c1 = f0;
    if (project) {
        float corr = sqrtf(fmaxf(a->obsCorr, 0.0f));
        float4 vR = { TRACE_RATE_2[0], TRACE_RATE_2[1], TRACE_RATE_2[0], TRACE_RATE_2[0] }, vQ = (vOne - vR) * splat4(corr);
        float4 vVar = a->rateRatio * ((vOne + vQ) * oak_rcp4_fast(__builtin_elementwise_max(vOne - vQ, vRidge)));
        float4 vInv = oak_rsqrt4_pos(__builtin_elementwise_min(vVar, vOne) + vRidge);
        vI0 = splat4(vInv.x); vI1 = splat4(vInv.y);
    }
    for (uint32_t o = obsStride; o;) {
        o -= 4u;
        uint32x4_t w = vld1q_u32(weight + o);
        lane4 active = (lane4)vtstq_u32(w, w);
        float4 st = select4(active, oak_load4(x + o), vZero);
        if (project) {
            float4 l0 = oak_load4(prior + o), l1 = oak_load4(prior + obsN + o);
            float4 u = st;
            float4 v0 = __builtin_elementwise_fma(vR0, u - l0, l0);
            float4 v1 = __builtin_elementwise_fma(vR1, u - l1, l1);
            oak_store4(tr0 + o, v0);
            oak_store4(tr1 + o, select4(active, v1, vZero));
            uint32x4_t fc0 = (uint32x4_t)cellCode4(v0 * vI0, 1u);
            uint32x4_t fc1 = (uint32x4_t)cellCode4(v1 * vI1, 1u);
            f0 = vmlaq_u32(f0, fc0, w); c0 = vmlaq_u32(c0, coarseOf4(fc0), w);
            f1 = vmlaq_u32(f1, fc1, w); c1 = vmlaq_u32(c1, coarseOf4(fc1), w);
        }
        uint32x4_t fc = (uint32x4_t)cellCode4(st, 1u);
        encodeBins(bins, o, fc);
        f0Lanes = vmlaq_u32(f0Lanes, fc, w); c0Lanes = vmlaq_u32(c0Lanes, coarseOf4(fc), w);
        if (doFastCorr) {
            float4 p4 = select4(active, oak_load4(previous + o), vZero), vc = oak_load4(chCorr + o);
            vc = __builtin_elementwise_fma(vTrack, st * p4 - vc, vc);
            oak_store4(chCorr + o, vc); vMaxCorr = __builtin_elementwise_max(vMaxCorr, vc);
            if (doCtrl) oak_store4(crBase + o, __builtin_elementwise_fma(vRa, st - p4, vOneMinusRate * oak_load4(crBase + o)));
        }
    }
    float maxCorr = vmaxvq_f32((float32x4_t)vMaxCorr);
    if (project) {
        fineSum[0] = vaddvq_u32(f0); coarseSum[0] = vaddvq_u32(c0);
        fineSum[1] = vaddvq_u32(f1); coarseSum[1] = vaddvq_u32(c1);
    }
    encodeFinish(a, x, fineSum, coarseSum, settledSum, vaddvq_u32(f0Lanes), vaddvq_u32(c0Lanes), exact, maxCorr, rate, doExact, doFastCorr);
}

static inline __attribute__((always_inline)) float4 channels(
    OakAgent *a, const float *restrict obs, float *restrict x, uint32_t bulk, float4 tail, float4 *peak, int guarded
) {
    OakGeometry g = a->g;
    float4 age = splat4(a->stepCount < OAK_FEATURE_TIMESCALE ? a->invStep : 1.0f / (float)(OAK_FEATURE_TIMESCALE + 1u));
    float4 rate = splat4(a->invStep), decay = splat4(1.0f - g.trackingRate);
    float4 floor = splat4(g.trackingRate * g.trackingRate), ridge = splat4(g.ridgeFloor);
    float4 last = standardize(&a->tail, tail, age, rate, splat4(g.metaRate), decay, floor, splat4(1.0f), ridge, guarded, 1);
    uint32_t rest = a->observationCount - bulk;
    float4 mx = select4((lane4)vcltq_u32((uint32x4_t){0,1,2,3}, vdupq_n_u32(rest)),__builtin_elementwise_abs(last),splat4(0.0f));
    float bound = 0.0f;
    #pragma clang loop unroll_count(2)
    for (uint32_t o = 0; o < bulk; o += 4u) {
        ChStat4 *c = a->chStat + o/4u;
        float4 y = standardize(c, oak_load4(obs+o), age, rate, splat4(g.trackingRate), decay, floor, ridge, ridge, guarded, guarded);
        if (guarded) {
            float4 m = __builtin_elementwise_max(__builtin_elementwise_abs(c->mean),__builtin_elementwise_abs(c->trace));
            bound = fmaxf(bound, vmaxvq_f32((float32x4_t)m));
            bound = fmaxf(bound, sqrtf(fmaxf(vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(c->second)),0.0f)));
        }
        mx = vmaxq_f32(mx,__builtin_elementwise_abs(y));
        oak_store4(x+o,y);
    }
    if (guarded) a->chBound = bound;
    *peak = mx;
    oak_store4(x+bulk,last);
    return last;
}

static inline __attribute__((always_inline)) void updateLags(
    OakAgent *a, const float *restrict x, const float *restrict prior, float *restrict traces, uint32_t chunks, uint32_t pack,
    float4 vMoment, float4 vSettle, float4 vRidge, uint32_t *fineSum, uint32_t *coarseSum, uint32_t *settledSum
) {
    float4 vQuarter = splat4(OAK_ELIGIBILITY_DECAY * OAK_ELIGIBILITY_DECAY), vZero = splat4(0.0f);
    uint32_t obsN = a->observationCount;
    Trace7 *restrict t7 = a->trace7;
    float4 current[2] = {oak_load4(x), oak_load4(x + 4u)};
    uint32x4_t weight[2] = {vld1q_u32(a->hashWeight),vld1q_u32(a->hashWeight+4u)};
    if (pack == 4u) { current[0] = splat4(x[0]); weight[0] = vdupq_n_u32(1u); }
    if (pack == 2u) {
        current[0] = (float4)vcombine_f32(vld1_f32(x),vld1_f32(x));
        weight[0] = vcombine_u32(vld1_u32(a->hashWeight),vld1_u32(a->hashWeight));
    }
    #pragma clang loop unroll_count(2)
    for (uint32_t lv = 0u; lv < OAK_TAP_LEVELS; lv += pack) {
        uint32x4_t fAcc = vdupq_n_u32(0u), cAcc = fAcc, sAcc = fAcc;
        float4 rate = a->lagRate[lv/pack];
        #pragma clang loop unroll(full)
        for (uint32_t d = 0; d < chunks; d++) {
            uint32_t at = lv * obsN + 4u * d;
            uint32x4_t w = weight[d];
            lane4 active = pack == 1u ? (lane4)vtstq_u32(w,w) : (lane4)vcgtzq_f32((float32x4_t)rate);
            float4 oldL = select4(active,oak_load4(prior+at),vZero);
            float4 st = select4(active,current[d],vZero);
            oak_store4(traces+at, trace7Chunk(t7++,oldL,st,w,rate,vMoment,vSettle,vRidge,vZero,vQuarter,&fAcc,&cAcc,&sAcc));
        }
        if (pack == 1u) {
            fineSum[lv] = vaddvq_u32(fAcc);
            coarseSum[lv] = vaddvq_u32(cAcc);
            settledSum[lv] = vaddvq_u32(sAcc);
        } else if (pack == 2u) {
            uint32x4_t fc = vpaddq_u32(fAcc,cAcc); vst1_u32(fineSum + lv, vget_low_u32(fc));
            vst1_u32(coarseSum + lv, vget_high_u32(fc));
            vst1_u32(settledSum + lv, vget_low_u32(vpaddq_u32(sAcc,sAcc)));
        } else {
            vst1q_u32(fineSum + lv, fAcc); vst1q_u32(coarseSum + lv, cAcc); vst1q_u32(settledSum + lv, sAcc);
        }
    }
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void perceive(OakAgent *a, const float *obs) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, actions = a->actionCount;
    __builtin_assume(actions >= 1u && actions <= OAK_POLICY_MAX);
    float *x = features(a, a->fSlot);
    uint32_t bulk = obsN & ~3u, rest = obsN - bulk;
    float4 tail = rest == 0u ? (float4){ a->reward, 0.0f, 0.0f, 0.0f } : rest == 1u ? (float4){ obs[bulk], a->reward, 0.0f, 0.0f } : rest == 2u ? (float4){ obs[bulk], obs[bulk + 1u], a->reward, 0.0f } : (float4){ obs[bulk], obs[bulk + 1u], obs[bulk + 2u], a->reward };
    uint32_t selfBits = 0u;
    int doExact = !a->box;
    if (doExact) __builtin_memcpy(&selfBits, obs+a->self, sizeof selfBits);
    uint32x4_t vSelf = vdupq_n_u32(selfBits), salt = a->channelEnd, exactLanes = vdupq_n_u32(0u);
    uint16_t *bins = a->cellActive + a->slot * OAK_CELLS + obsN + g.tuples;
    float4 obsMax4 = __builtin_elementwise_abs(tail);
    for (uint32_t o=a->obsStride; o;) {
        o -= 4u;
        float4 value = o < bulk ? oak_load4(obs+o) : tail;
        obsMax4 = vmaxq_f32(obsMax4,__builtin_elementwise_abs(value));
        uint32x4_t w = vld1q_u32(a->hashWeight+o);
        uint32x4_t wb = (uint32x4_t)value;
        if (doExact) {
            salt -= vdupq_n_u32(4u * 0x9E3779B9u);
            uint32x4_t h = vmulq_n_u32(veorq_u32(salt, vSelf), 0x01000193u);
            storeIndices(bins + o, mixHash4(vmulq_n_u32(veorq_u32(h, wb), 0x01000193u)));
        } else wb &= vdupq_n_u32(OAK_RESPONSE_MASK);
        uint32x4_t b = veorq_u32(wb, vshrq_n_u32(wb, 16));
        b = vmulq_n_u32(b, 0x85EBCA6Bu); b = veorq_u32(b, vshrq_n_u32(b, 13));
        exactLanes = vmlaq_u32(exactLanes, b, w);
    }
    float obsMax = vmaxvq_f32((float32x4_t)obsMax4);
    float ridge = a->stepCount < 2u * OAK_CAPACITY ? a->invStep : g.ridgeFloor;
    uint32_t fineSum[OAK_TAP_LEVELS+1u], coarseSum[OAK_TAP_LEVELS+1u], settledSum[OAK_TAP_LEVELS+1u], levels = g.traceLevels;
    float4 tailStd, peak;
    int safe = obsMax <= OAK_F32_GUARD_LO && a->chBound <= OAK_F32_GUARD_LO;
    if (__builtin_expect(safe, 1)) {
        a->chBound = fmaxf(a->chBound,obsMax)*(1.0f + OAK_F32_ULP_STEP);
        tailStd = channels(a, obs, x, bulk, tail, &peak, 0);
    } else tailStd = channels(a, obs, x, bulk, tail, &peak, 1);
    float stMax = vmaxvq_f32((float32x4_t)peak);
    int traceSafe = safe && stMax <= OAK_F32_GUARD_LO && a->traceBound <= OAK_F32_GUARD_LO;
    float momentRate = fmaxf(a->invStep, g.trackingRate);
    if (__builtin_expect(traceSafe, 1)) {
        a->traceBound = fmaxf(a->traceBound, stMax) * (1.0f + OAK_F32_ULP_STEP);
        if (levels != 2u) {
            float *traces = x + g.projected;
            float4 moment = splat4(momentRate), settle = splat4(a->invStep), vRidge = splat4(ridge);
            const float *prior = features(a, prevFSlot(a->fSlot)) + g.projected;
            if (obsN > 4u) updateLags(a,x,prior,traces,2u,1u,moment,settle,vRidge,fineSum,coarseSum,settledSum);
            else if (obsN > 2u) updateLags(a,x,prior,traces,1u,1u,moment,settle,vRidge,fineSum,coarseSum,settledSum);
            else if (obsN == 2u) updateLags(a,x,prior,traces,1u,2u,moment,settle,vRidge,fineSum,coarseSum,settledSum);
            else updateLags(a,x,prior,traces,1u,4u,moment,settle,vRidge,fineSum,coarseSum,settledSum);
        }
    } else {
        float raw[OAK_OBSERVATION_LIMIT];
        __builtin_memcpy(raw,x,obsN*sizeof(float));
        for (uint32_t o = 0; o < obsN; o++) x[o] = finiteOrZero(x[o]);
        traceSlow(a, x, raw, obs, obsN, a->obsStride, momentRate, a->invStep, ridge, fineSum, coarseSum, settledSum);
    }
    if (actions == 1u) x[obsN] = finiteOrZero(a->actionSignal[0]);
    else oak_store4(x+obsN,oak_finiteOrZero4(oak_load4(a->actionSignal)));
    if (actions > 4u) vst1_f32(x+obsN+4u, vget_low_f32((float32x4_t)oak_finiteOrZero4(oak_load4(a->actionSignal+4u))));
    x[obsN + actions] = finiteOrZero(tailStd[rest]);
    x[obsN + actions + 1u] = 1.0f;
    encode(a, x, vaddvq_u32(exactLanes), fineSum, coarseSum, settledSum, traceSafe, ridge);
    float *restrict unit = x + g.inputs;
    const float *restrict xPrev2 = features(a, prev2FSlot(a->fSlot));
    int learning = !a->projectionIdle;
    uint32_t half = (g.features - g.inputs) / 2u;
    projectUnits(a, x, xPrev2, unit, half == OAK_UNIT_BLOCK / 2u, learning);
    for (uint32_t k = 0u; k < half; k += 4u) {
        float4 t0 = oak_tanh4(oak_load4(unit + k));
        float4 tRot = (float4)vextq_f32((float32x4_t)t0, (float32x4_t)t0, 1);
        oak_store4(unit + k, t0);
        oak_store4(unit + half + k, t0 * tRot);
    }
}

static inline __attribute__((always_inline)) void evaluateTail(OakAgent *a, OakGeometry g, uint32_t head, uint32_t actions, float currentValue, float previousValue, float4 qLow, float4 qHigh, int useTd) {
    float avgPrev = a->averageReward, delta = finiteOrZero(a->reward - avgPrev + currentValue - previousValue);
    a->td = delta;
    a->averageReward = keepFinite(avgPrev, avgPrev + g.trackingRate * delta);
    float squareRate = fmaxf(a->invStep, g.trackingRate);
    float advPrev = a->advantageCenter, advErr = delta - advPrev;
    float4 old = a->rewardMoment;
    float gap = a->reward - old.w;
    float4 err = { delta, a->reward - avgPrev, gap, gap };
    float4 target = err * err; target.w = a->reward;
    float4 next = oak_keepFinite4(old, old + splat4(squareRate) * (target - old));
    a->rewardMoment = next;
    float tdSq = next.x, rwSq = next.y, rwVar = next.z;
    float rv = fmaxf(rwVar, 0.0f) * squareRate;
    float4 rOut = oak_rsqrt4_pos((float4){ tdSq > 0.0f ? tdSq : 1.0f, rv > 0.0f ? rv : 1.0f, 1.0f, 1.0f });
    float tdScale = tdSq > 0.0f ? finiteOrZero(rOut.x) : 0.0f;
    float rvSqrt = rv > 0.0f ? rv * rOut.y : 0.0f;
    a->tdInv = tdScale; a->tdNormalized = finiteOrZero(delta * tdScale);
    float assured = next.w - rvSqrt;
    float aspPrev = a->stepCount == 0u ? assured : a->aspiration;
    a->aspiration = keepFinite(aspPrev, fmaxf(assured, aspPrev + g.metaRate * (next.w - aspPrev)));
    float shortfall = finiteOrZero(fmaxf(a->aspiration - next.w, 0.0f));
    float trust = 1.0f;
    if (__builtin_expect(head == HEAD_TRUST, 0)) { float inf = rwSq * tdScale * tdScale; trust = inf >= 1.0f ? 1.0f : (inf > 0.0f ? finiteOrZero(inf * oak_rsqrt_pos_s(inf)) : 0.0f); }
    float scale = useTd ? tdScale : 1.0f;
    a->advantage = finiteOrZero((advErr - (head != HEAD_TRUST ? shortfall : 0.0f)) * scale * trust);
    a->advantageCenter = keepFinite(advPrev, advPrev + g.trackingRate * advErr);
    float metaInvAge = a->stepCount < OAK_FEATURE_TIMESCALE ? a->invStep : (1.0f / (float)(OAK_FEATURE_TIMESCALE + 1u));
    Channel *meta = a->actorMeta + head;
    if (!a->box || useTd) metaStep(meta, a->advantage, metaInvAge, g.metaRate, g.trackingRate, g.trackingRate * g.trackingRate);
    a->actorStep = meta->alpha * a->advantage * (1.0f / OAK_ACTOR_ALPHA_DENOM);
    a->qCellStep = 0.0f;
    if (a->box) return;
    if (a->qInvNoise > 0.0f) {
        float4 agreement = __builtin_elementwise_fma(oak_load4(a->actorCredit), oak_load4(a->qCellValue),
            oak_load4(a->actorCredit+4u)*oak_load4(a->qCellValue+4u));
        float sensitivity = oak_sum4(agreement)*a->qInvNoise;
        float gAdvantage = finiteOrZero(sensitivity*a->tdNormalized);
        float power = gAdvantage * gAdvantage;
        a->qSupport = keepFinite(a->qSupport, a->qSupport + gAdvantage);
        a->qTrustEnergy = keepFinite(a->qTrustEnergy, a->qTrustEnergy + power);
        if (a->qTrustEnergy > 0.0f)
            a->qTrust = keepFinite(a->qTrust, a->qTrust + OAK_ACTION_SCALE * gAdvantage * oak_rsqrt_pos_s(a->qTrustEnergy));
    }
    oak_store4(a->qCellValue, qLow); a->qCellValue[4] = qHigh.x; a->qCellValue[5] = qHigh.y;
    float32x4_t none = vdupq_n_f32(-INFINITY);
    uint32x4_t vAct = vdupq_n_u32(actions);
    float32x4_t lo = vbslq_f32(vcltq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vAct), (float32x4_t)qLow, none);
    float32x4_t hi = vbslq_f32(vcltq_u32((uint32x4_t){ 4u, 5u, 6u, 7u }, vAct), (float32x4_t)qHigh, none);
    float qBest = vmaxnmvq_f32(vmaxnmq_f32(lo, hi));
    if (a->stepCount == 0u) return;
    float qDelta = finiteOrZero(a->reward - a->qCellGain + qBest - a->qCellTaken);
    a->qCellGain = keepFinite(a->qCellGain, a->qCellGain + g.trackingRate * qDelta);
    a->qCellNoise = keepFinite(a->qCellNoise, a->qCellNoise + g.trackingRate * (qDelta * qDelta - a->qCellNoise));
    a->qCellStep = finiteOrZero(g.ridgeFloor * qDelta * a->qInvCount[a->tapCount[1u-a->slot]]);
}

typedef struct { float4 low, highValue, qLow, qHigh; } CellRead;
_Static_assert(OAK_POLICY_MAX < 8u, "");
typedef struct { float4 low, high, policy; } CellBlock;
_Static_assert(sizeof(CellBlock) == OAK_CELL_WORDS * sizeof(float), "");

static inline __attribute__((always_inline)) CellBlock readCell(const float *tab, CellLayout c, uint32_t i) {
    CellBlock row = {0};
    __builtin_memcpy(&row, tab + i * c.row, c.row * sizeof(float));
    return row;
}

static inline __attribute__((always_inline)) void accumulate(CellBlock *s, CellBlock x) {
    s->low += x.low;
    s->high += x.high;
    s->policy += x.policy;
}

static inline __attribute__((always_inline)) void accumulatePairs(const float *tab, CellLayout c, const uint16_t *ix, uint32_t n, CellBlock *even, CellBlock *odd) {
    #pragma clang loop unroll_count(4)
    for (uint32_t pairs = n >> 1u; pairs; --pairs, ix += 2u) {
        accumulate(even,readCell(tab,c,ix[0]));
        accumulate(odd,readCell(tab,c,ix[1]));
    }
    if (n & 1u) accumulate(even,readCell(tab,c,*ix));
}

static inline __attribute__((always_inline)) CellRead readCells(
    const OakAgent *a, const uint16_t *bins, const uint16_t *idx, uint32_t base, uint32_t n, CellLayout c
) {
    CellBlock even = {0}, odd = {0};
    uint32_t o = 0, count = a->observationCount;
    if (c.choices) {
        if (count & 1u) accumulatePairs(a->cell, c, bins, count, &even, &odd);
        else { idx = bins; base += count; n += count; }
    } else {
        float cv = 0.0f;
        for (; o < count; o++) cv += a->cell[bins[o]];
        if (c.row > 4u) {
            even.high.w = cv;
            for (uint32_t i = 0u; i < base; i++) accumulate(&even, readCell(a->cell, c, idx[i]));
            return (CellRead){.low = even.low, .highValue = even.high};
        }
        even.low.w = cv;
    }
    accumulatePairs(a->cell, c, idx, base, &even, &odd);
    if (!c.choices) {
        float4 p = even.low + odd.low;
        float value = p.w;
        p.w = 0.0f;
        return (CellRead){.low = p, .highValue = {0,0,0,value}};
    }
    float4 middle = even.high + odd.high;
    float value = c.value < 4u ? even.low[c.value] + odd.low[c.value] : middle.w;
    idx += base;
    uint32_t taps = n-base;
    #pragma clang loop unroll_count(4)
    for (uint32_t pairs = taps >> 1u; pairs; --pairs, idx += 2u) {
        CellBlock x = readCell(a->cell,c,idx[0]), y = readCell(a->cell,c,idx[1]);
        accumulate(&even, x);
        accumulate(&odd, y);
        middle += x.high + y.high;
    }
    if (taps & 1u) {
        CellBlock x = readCell(a->cell, c, *idx);
        accumulate(&even, x);
        middle += x.high;
    }
    float4 q = even.low + odd.low;
    if (c.choices == 2u) return (CellRead){.low = {q.w,-q.w}, .highValue = {0,0,0,value}, .qLow = {q.x,q.y}};
    if (c.choices <= 4u) {
        float4 p = even.high + odd.high;
        if (c.choices == 4u) p.w = -(p.x + p.y + p.z);
        return (CellRead){.low = p, .highValue = {0,0,0,value}, .qLow = q};
    }
    float4 p = even.policy + odd.policy;
    float sum = p.x + p.y + p.z + p.w;
    float4 tail = c.choices == 5u ? (float4){-sum,0,0,value} : (float4){middle.z,-(sum + middle.z),0,value};
    return (CellRead){p, tail, q, middle};
}

static inline __attribute__((always_inline)) void addCell(float *tab, CellLayout c, uint32_t index, CellBlock delta, int guarded) {
    CellBlock x = readCell(tab,c,index), old = x;
    accumulate(&x,delta);
    if (guarded) {
        x.low = oak_keepFinite4(old.low,x.low);
        x.high = oak_keepFinite4(old.high,x.high);
        x.policy = oak_keepFinite4(old.policy,x.policy);
    }
    __builtin_memcpy(tab + index * c.row, &x, c.row * sizeof(float));
}

static inline __attribute__((always_inline)) void writeCells(
    OakAgent *a, const uint16_t *bins, const uint16_t *idx, uint32_t base, uint32_t n, CellLayout c,
    float value, float4 lo, float4 hi, int guarded
) {
    uint32_t act = a->action; float qStep = a->qCellStep;
    CellBlock row = {0};
    if (!c.choices) {
        row.low = lo;
        row.high = hi;
        row.high.z = -0.0f;
        for (uint32_t o = 0u; o < a->observationCount; o++) {
            float old = a->cell[bins[o]];
            a->cell[bins[o]] = guarded ? keepFinite(old,old+value) : old+value;
        }
    } else {
        row.low = select4((lane4)((lane4){0u,1u,2u,3u} == act), splat4(qStep), splat4(-0.0f));
        if (c.choices <= 2u) row.low.w = lo.x;
        else if (c.choices <= 4u) row.high = lo;
        else {
            row.high = (float4){act == 4u ? qStep : -0.0f, act == 5u ? qStep : -0.0f, c.choices > 5u ? hi.x : -0.0f, -0.0f};
            row.policy = lo;
        }
    }
    if (c.value < 4u) row.low[c.value] = value;
    else row.high.w = value;
    if (c.choices) {
        base += a->observationCount;
        n += a->observationCount;
        idx = bins;
    }
    #pragma clang loop unroll_count(4)
    for (uint32_t t = 0u; t < base; t++) addCell(a->cell, c, idx[t], row, guarded);
    if (!c.choices) return;
    if (c.value < 4u) row.low[c.value] = -0.0f;
    else row.high.w = -0.0f;
    #pragma clang loop unroll_count(4)
    for (uint32_t t = base; t < n; t++) addCell(a->cell, c, idx[t], row, guarded);
}

#define OAK_CELLS_FOR(name, box, actions) \
static __attribute__((noinline, no_stack_protector)) CellRead evalCells##name( \
    const OakAgent *a, const uint16_t *bins, const uint16_t *idx, uint32_t base, uint32_t n \
) { return readCells(a, bins, idx, base, n, cellLayout(box, actions)); } \
static __attribute__((noinline, no_stack_protector)) void updateCellRows##name( \
    OakAgent *a, const uint16_t *bins, const uint16_t *idx, uint32_t base, uint32_t n, float value, float4 lo, float4 hi \
) { writeCells(a, bins, idx, base, n, cellLayout(box, actions), value, lo, hi, 0); }

OAK_CELLS_FOR(16, 0u, 2u)
OAK_CELLS_FOR(32, 0u, 3u)
OAK_CELLS_FOR(32A4, 0u, 4u)
OAK_CELLS_FOR(48A5, 0u, 5u)
OAK_CELLS_FOR(48A6, 0u, 6u)
OAK_CELLS_FOR(Box16, 1u, 3u)
OAK_CELLS_FOR(Box32, 1u, 6u)
#undef OAK_CELLS_FOR

#define OAK_APPLY_CELLS(f, a, ...) \
    ((a)->box ? ((a)->actionCount <= 3u ? f##Box16(a, __VA_ARGS__) : f##Box32(a, __VA_ARGS__)) : \
     (a)->actionCount <= 2u ? f##16(a, __VA_ARGS__) : (a)->actionCount == 3u ? f##32(a, __VA_ARGS__) : \
     (a)->actionCount == 4u ? f##32A4(a, __VA_ARGS__) : (a)->actionCount == 5u ? f##48A5(a, __VA_ARGS__) : f##48A6(a, __VA_ARGS__))

static inline float cellSurplus(const OakAgent *a) {
    float bits = (float)(32u - (uint32_t)__builtin_clz(a->stepCount));
    return a->qSupport * a->qSupport - a->qTrustEnergy * bits * 0x1.62e43p-1f;
}

static inline void improvePolicy(OakAgent *a) {
    a->qInvNoise = 0.0f;
    if (!a->coveredActions && !a->transfer) return;
    float noise = a->qCellNoise + a->rewardMoment.x + a->rewardMoment.z;
    a->qInvNoise = noise > 0.0f ? oak_rsqrt_pos_s(noise) : 0.0f;
    float vote = a->qTrust;
    if (!a->coveredActions) {
        float signal = a->qSupport * a->qSupport;
        float excess = cellSurplus(a);
        if (!(excess > 0.0f)) return;
        vote = OAK_ACTION_SCALE * a->qSupport * oak_rsqrt_pos_s(a->qTrustEnergy) * (excess * oak_rcp_fast_s(signal));
    }
    float4 inv = splat4(vote * a->qInvNoise);
    for (uint32_t d = 0; d < OAK_CELL_STRIDE; d += 4u) {
        float4 m = oak_load4(a->logit + d);
        oak_store4(a->logit+d, oak_keepFinite4(m,__builtin_elementwise_fma(inv, oak_load4(a->qCellValue+d),m)));
    }
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void evaluate(OakAgent *a) {
    OakGeometry g = a->g;
    uint32_t count = g.features, actions = a->actionCount, rows = policyRows(a), head = a->learner;
    const uint16_t *curBins = a->cellActive + a->slot * OAK_CELLS;
    uint32_t obsN = a->observationCount, tuples = g.tuples, base = a->box ? tuples : tuples + obsN;
    const float *current = features(a, a->fSlot), *vw = (const float *)opaque(a->valueWeight), *p0 = (const float *)opaque(a->policyBank[a->learner]);
    float currentValue = 0.0f, logits[OAK_POLICY_MAX] = { 0.0f };
    OAK_POLICY_ROWS(rows, evalLinearSpec, vw, p0, current, count, &currentValue, logits);
    float previousValue = a->previousValue;
    CellRead cells;
    uint32_t cellCount = base + a->tapCount[a->slot];
    cells = OAK_APPLY_CELLS(evalCells, a, curBins, curBins + obsN, base, cellCount);
    float4 cellLow = cells.low, cellHigh = cells.highValue, qLow = cells.qLow, qHigh = cells.qHigh;
    float cellVal = cells.highValue.w;
    a->cellVal = cellVal;
    currentValue += cellVal;
    if (a->stepCount > 0u) previousValue = a->priorValue;
    int useTd = tdScaleActive(a, head);
    evaluateTail(a, g, head, actions, currentValue, previousValue, qLow, qHigh, useTd);
    float4 linLo = { logits[0], logits[1], logits[2], logits[3] };
    lane4 rLo = (lane4)vcltq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vdupq_n_u32(rows));
    oak_store4(a->logit, select4(rLo, linLo + cellLow, cellLow));
    if (actions > 4u) {
        a->logit[4] = rows > 4u ? logits[4] + cellHigh.x : cellHigh.x;
        if (actions > 5u) a->logit[5] = rows > 5u ? logits[5] + cellHigh.y : cellHigh.y;
    }
    if (!a->box && a->stepCount) improvePolicy(a);
}

static inline uint32_t cellQAction(const OakAgent *a, const float *policy, float *behaviour) {
    uint32_t actions = a->actionCount, first = 0u;
    for (uint32_t d = 1u; d < actions; d++) if (a->qCellValue[d] > a->qCellValue[first]) first = d;
    float gap = a->qCellValue[first], spread = 0.0f;
    for (uint32_t d = 0u; d < actions; d++) { float w = (d == first ? 1.0f : 0.0f) - policy[d]; gap -= policy[d] * a->qCellValue[d]; spread += w * w; }
    if (gap * gap <= a->qCellNoise * spread) return OAK_POLICY_MAX;
    *behaviour = 1.0f; return first;
}
static const uint16x8_t laneBit16 = { 1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u };

static const uint8x8_t laneIndex8 = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
static inline uint32_t visitedActions(const TableRowHead *row) {
    uint16x8_t v; __builtin_memcpy(&v, (const char *)row + __builtin_offsetof(TableRowHead, visits) + sizeof row->visits - sizeof v, sizeof v);
    return vaddvq_u16(vandq_u16(vtstq_u16(v, v), laneBit16)) >> (sizeof v / sizeof(uint16_t) - OAK_POLICY_MAX);
}
static inline uint32_t untriedActions(const TableRowHead *row, uint32_t actions) { return ~visitedActions(row) & ((1u << actions) - 1u); }

static inline uint32_t knownUntried(const TableRowHead *row, uint32_t tag, uint32_t actions) { return row->owner == tag ? untriedActions(row, actions) : (1u << actions) - 1u; }

static inline float visitedMax(const TableRowHead *row, uint32_t actions) {
    float32x4_t none = vdupq_n_f32(-INFINITY);
    uint32x4_t lo = vmovl_u16(vld1_u16(row->visits));
    float32x4_t q = vbslq_f32(vceqzq_u32(lo), none, vld1q_f32(row->q));
    if (actions > 4u) {
        uint32_t hi;
        __builtin_memcpy(&hi, row->visits + 4u, sizeof hi);
        uint16x4_t v = vreinterpret_u16_u32((uint32x2_t){hi, 0u});
        float32x4_t right = vcombine_f32(vld1_f32(row->q + 4u), vget_low_f32(none));
        q = vmaxnmq_f32(q, vbslq_f32(vceqzq_u32(vmovl_u16(v)), none, right));
    }
    return vmaxnmvq_f32(q);
}
static inline float triedValueDirect(const TableRowHead *row, uint32_t actions) {
    float best = visitedMax(row, actions);
    return best == -INFINITY ? 0.0f : best;
}
static inline uint32_t nearestDistance(const HistRow *row, uint32_t actions) {
    uint8x8_t d; __builtin_memcpy(&d, (const char *)row + __builtin_offsetof(HistRow, distance), sizeof d);
    return vminv_u8(vorr_u8(d, vcge_u8(laneIndex8, vdup_n_u8((uint8_t)actions))));
}
static inline uint32_t underActions(const ExactRow *ex, uint32_t actions) {
    uint16x8_t v;
    __builtin_memcpy(&v, (const char *)&ex->h + __builtin_offsetof(TableRowHead, visits) + sizeof ex->h.visits - sizeof v, sizeof v);
    uint16x8_t counts = vandq_u16(v, vdupq_n_u16(VISIT_COUNT));
    uint32_t u = vaddvq_u16(vandq_u16(vcltq_u16(counts, vdupq_n_u16(OAK_DYNA_QUEUE)), laneBit16)) >> (sizeof v / sizeof(uint16_t) - OAK_POLICY_MAX);
    return u & ((1u << actions) - 1u);
}
static inline void psPush(OakAgent *a, uint32_t tag, float prio) {
    if (!(prio > 0.0f) || !isfinite(prio)) return;
    uint32_t index = a->psCount;
    for (uint32_t i = 0u; i < index; i++) {
        if (a->psTag[i] != tag) continue;
        a->psPrio[i] = fmaxf(prio,a->psPrio[i]);
        return;
    }
    if (index == OAK_DYNA_QUEUE) {
        index = 0u;
        for (uint32_t i=1u; i<OAK_DYNA_QUEUE; i++)
            if (a->psPrio[i] < a->psPrio[index]) index = i;
        if (prio <= a->psPrio[index]) return;
    } else a->psCount++;
    a->psTag[index] = tag;
    a->psPrio[index] = prio;
}
static inline void recordPredecessor(ExactRow *dst, uint32_t prevCell, uint32_t act) {
    uint32_t meta = dst->predMeta, count = (meta >> 12u) & 7u;
    for (uint32_t i = 0u; i < count; i++) if (dst->predCell[i] == prevCell && ((meta >> (3u * i)) & 7u) == act) return;
    if (count < OAK_DYNA_PREDS) { dst->predCell[count] = (uint16_t)prevCell; dst->predMeta = (uint16_t)(((count + 1u) << 12u) | (meta & 0x0fffu) | (act << (3u * count))); }
    else { for (uint32_t i = 0u; i < 3u; i++) dst->predCell[i] = dst->predCell[i + 1u]; dst->predCell[3] = (uint16_t)prevCell; dst->predMeta = (uint16_t)((OAK_DYNA_PREDS << 12u) | ((meta & 0x0fffu) >> 3u) | (act << 9u)); }
}
static inline void retireActions(OakAgent *a, uint32_t key, const float *q, const uint16_t *visits, uint32_t untried, int track) {
    uint32_t live = ((1u << a->actionCount) - 1u) ^ untried;
    if (live) a->qOpen[key] -= (uint32_t)__builtin_popcount(untried);
    a->qTried[key] -= (uint32_t)__builtin_popcount(live);
    for (; live; live &= live - 1u) {
        uint32_t d = (uint32_t)__builtin_ctz(live);
        a->qSum[key] -= q[d];
        if (track && (visits[d] & VISIT_COUNT) < OAK_DYNA_QUEUE && a->qUnder) a->qUnder--;
    }
}

static inline int modelsTransitions(const OakAgent *a) {
    return a->exactHit >= a->g.ridgeFloor && a->qTried[0] < OAK_EXACT;
}
static inline void claimRow(OakAgent *a, uint32_t key, uint32_t cell, TableRowHead *row, uint32_t tag) {
    int track = key == 0u && modelsTransitions(a);
    retireActions(a, key, row->q, row->visits, untriedActions(row, a->actionCount), track);
    if (key == 0u && row->owner) a->exactTable[cell].predMeta = 0u;
    if (track) __builtin_memset(a->exactTable[cell].modelProb, 0, sizeof a->exactTable[cell].modelProb);
    *row = (TableRowHead){.owner=tag};
}

static __attribute__((noinline, no_stack_protector)) void dynaSweep(OakAgent *a) {
    uint32_t actions = a->actionCount, minCov = 255u - (255u / OAK_DYNA_QUEUE);
    float threshSq = a->qNoise[0] * (1.0f / (float)OAK_DYNA_QUEUE);
    for (uint32_t iter = 0u; iter < OAK_DYNA_STEPS && a->psCount > 0u; iter++) {
        uint32_t count = a->psCount, bestIdx = 0u; float bestPrio = a->psPrio[0];
        for (uint32_t i = 1u; i < count; i++) if (a->psPrio[i] > bestPrio) { bestPrio = a->psPrio[i]; bestIdx = i; }
        uint32_t tag = a->psTag[bestIdx], cell = tableCell(tag,OAK_EXACT_BITS);
        a->psCount = --count;
        a->psTag[bestIdx] = a->psTag[count]; a->psPrio[bestIdx] = a->psPrio[count];
        const ExactRow *target = &a->exactTable[cell];
        if (target->h.owner != tag) continue;
        uint8_t targetT8 = tag8(tag); uint32_t meta = target->predMeta, pCount = (meta >> 12u) & 7u;
        __builtin_assume(pCount <= OAK_DYNA_PREDS);
        for (uint32_t i = 0u; i < pCount; i++) __builtin_prefetch(&a->exactTable[target->predCell[i]], 1, 3);
        float targetBest = triedValueDirect(&target->h, actions);
        for (uint32_t i = 0u; i < pCount; i++) {
            uint32_t pCell = target->predCell[i], pAct = (meta >> (3u * i)) & 7u;
            ExactRow *pex = &a->exactTable[pCell]; uint32_t pTag = pex->h.owner;
            if (pTag == 0u || pex->h.visits[pAct] == 0u) continue;
            uint32_t pSelf = pex->modelProb[pAct][2], sumP = pex->modelProb[pAct][0] + pex->modelProb[pAct][1] + pSelf;
            if (sumP < minCov) continue;
            uint32_t matched = 0u, valid = 1u; float boot = 0.0f;
            for (uint32_t b = 0u; b < 2u; b++) {
                uint32_t pb = pex->modelProb[pAct][b]; if (pb == 0u) continue;
                uint32_t nCell = pex->modelNext[pAct][b]; uint8_t nTag = pex->modelTag[pAct][b];
                if (nCell == cell && nTag == targetT8) { matched = 1u; boot += (float)pb * targetBest; }
                else {
                    const ExactRow *nex = &a->exactTable[nCell];
                    if (nex->h.owner == 0u || tag8(nex->h.owner) != nTag) { valid = 0u; break; }
                    boot += (float)pb * triedValueDirect(&nex->h, actions);
                }
            }
            if (!matched || !valid) continue;
            if (pSelf > 0u) boot += (float)pSelf * triedValueDirect(&pex->h, actions);
            boot *= oak_rcp_fast_s((float)sumP);
            float avg = a->qSum[0] * a->invQTried[0], oldQ = pex->h.q[pAct];
            float pDelta = finiteOrZero(pex->modelReward[pAct] - avg + boot - oldQ);
            float newQ = keepFinite(oldQ, oldQ + OAK_ELIGIBILITY_DECAY * pDelta);
            pex->h.q[pAct] = newQ; a->qSum[0] += newQ - oldQ;
            float move = fabsf(newQ - oldQ);
            if (move * move > threshSq && (pex->predMeta >> 12u) != 0u) psPush(a, pTag, move);
        }
    }
}
static inline __attribute__((always_inline)) void learnTableKey(OakAgent *a, uint32_t key, int skipHit) {
    uint32_t actions = a->actionCount, act = a->action;
    uint32_t previous = a->qCell[(1u - a->slot) * OAK_KEYS + key], next = a->qCell[a->slot * OAK_KEYS + key];
    uint32_t previousTag = a->qTag[(1u - a->slot) * OAK_KEYS + key], nextTag = a->qTag[a->slot * OAK_KEYS + key];
    TableRowHead *row = tableRow(a, key, previous);
    uint32_t prevClaimed = row->owner != previousTag;
    if (key == 0u && !skipHit && prevClaimed && a->exactHit < a->g.ridgeFloor) {
        a->exactHit *= 1.0f - a->g.trackingRate;
        if (row->owner == 0u) {
            row->owner = previousTag; row->visits[act] = 1u;
            a->qOpen[0] += actions - 1u; a->qTried[0] += 1u;
            a->invQTried[0] = 1.0f / (float)a->qTried[0];
        } else {
            uint32_t tried = visitedActions(row) & ((1u << actions) - 1u);
            if ((tried & (tried - 1u)) == 0u && tried != 0u) {
                uint32_t d = (uint32_t)__builtin_ctz(tried);
                a->qSum[0] -= row->q[d]; row->q[d] = 0.0f; row->visits[d] = 0u;
                row->owner = previousTag; row->visits[act] = 1u;
            } else {
                claimRow(a, 0u, previous, row, previousTag);
                a->qOpen[0] += actions - 1u; a->qTried[0] += 1u; row->visits[act] = 1u;
                a->invQTried[0] = 1.0f / (float)a->qTried[0];
            }
        }
        uint32_t idx = a->stepCount & (OAK_DELAY_LINE - 1u);
        a->taps[idx] = a->taps[OAK_DELAY_LINE + idx] = vdup_n_u32(0u);
        if (a->delayLive > 0u) a->delayLive--;
        a->qUnder = 0u;
        return;
    }
    TableRowHead *successor = tableRow(a, key, next);
    if (prevClaimed) claimRow(a, key, previous, row, previousTag);
    uint32_t nextTried = 0u;
    float nextBest = 0.0f;
    if (successor->owner == nextTag) {
        float v = visitedMax(successor, actions);
        nextTried = key == 0u ? (uint32_t)(v != -INFINITY) : visitedActions(successor);
        nextBest = v == -INFINITY ? 0.0f : v;
    }
    if (key == 0u) {
        if (!skipHit) {
            uint32_t hit = !prevClaimed || nextTried != 0u;
            a->exactHit = keepFinite(a->exactHit, a->exactHit + a->g.trackingRate * ((hit ? 1.0f : 0.0f) - a->exactHit));
        }
        uint32_t idx = a->stepCount & (OAK_DELAY_LINE - 1u);
        uint32_t cur = nextTried != 0u ? a->tapKey : 0u, prevKey = a->taps[OAK_DELAY_LINE + idx - 1u][0];
        uint32_t pair = cur && prevKey ? (cur ^ prevKey * OAK_FNV) * OAK_FNV : 0u;
        a->taps[idx] = a->taps[OAK_DELAY_LINE + idx] = (uint32x2_t){cur, pair};
        if (cur != 0u) a->delayLive = OAK_DELAY_LINE; else if (a->delayLive > 0u) a->delayLive--;
    }
    uint32_t nextUntried = ~nextTried & ((1u << actions) - 1u);
    uint32_t rawV = row->visits[act], seen = rawV & VISIT_COUNT, firstTry = seen == 0u;
    int trackModel = modelsTransitions(a);
    uint32_t wasUnder = (key == 0u && trackModel && !firstTry && seen < OAK_DYNA_QUEUE) ? 1u : 0u;
    if (firstTry) {
        if (prevClaimed || untriedActions(row, actions) == (1u << actions) - 1u) a->qOpen[key] += actions - 1u; else a->qOpen[key] -= 1u;
        a->qTried[key] += 1u;
        a->invQTried[key] = 1.0f / (float)a->qTried[key];
    }
    uint32_t visitsInt = seen < VISIT_COUNT ? seen + 1u : VISIT_COUNT;
    float old = row->q[act];
    float avg = a->qSum[key] * a->invQTried[key];
    float delta = finiteOrZero(a->reward - avg + nextBest - old);
    uint32_t falling = delta < 0.0f;
    float low = a->tableFloor[key];
    if ((float)seen * low >= 1.0f) {
        a->tableFloor[key] = low = oak_clamp(low * ((rawV >> 15u) == falling ? a->tableGrow : a->tableShrink), a->g.trackingRate, 1.0f / (float)OAK_DYNA_QUEUE);
    }
    float invVisits = visitsInt <= OAK_FEATURE_TIMESCALE ? INV_VISITS[visitsInt] : 0.0f;
    float step = fmaxf(low, invVisits), updated = keepFinite(old, old + step * delta);
    row->visits[act] = (uint16_t)(visitsInt | (falling << 15u));
    row->q[act] = updated; a->qSum[key] += updated - old;
    a->qNoise[key] = keepFinite(a->qNoise[key], a->qNoise[key] + a->g.trackingRate * (delta * delta - a->qNoise[key]));
    if (key != 0u) {
        HistRow *hrow = &a->histTable[previous];
        if (prevClaimed) { uint64_t ff = ~0ull; __builtin_memcpy(hrow->distance, &ff, 8u); }
        uint32_t nd = nextUntried ? 1u : 255u;
        if (!nextUntried && a->qOpen[1]) {
            uint32_t s = nearestDistance(&a->histTable[next], actions);
            if (s < 254u) nd = s + 1u;
        }
        hrow->distance[act] = (uint8_t)nd;
        return;
    }
    if (!trackModel) { a->qUnder = 0u; return; }
    uint32_t newBranch = 0u;
    ExactRow *ex = &a->exactTable[previous];
    float mr = visitsInt >= OAK_DYNA_QUEUE ? (1.0f / (float)OAK_DYNA_QUEUE) : invVisits;
    if (!firstTry && (ex->modelReward[act] != a->reward || (next == previous && previousTag != nextTag)))
        a->lastMismatch = a->stepCount;
    if (firstTry) ex->modelReward[act] = finiteOrZero(a->reward);
    else ex->modelReward[act] = keepFinite(ex->modelReward[act], ex->modelReward[act] + mr * (a->reward - ex->modelReward[act]));
    if (firstTry) {
        if (next == previous) { ex->modelProb[act][2] = 255u; ex->modelProb[act][0] = ex->modelProb[act][1] = 0u; }
        else { ex->modelNext[act][0] = (uint16_t)next; ex->modelTag[act][0] = tag8(nextTag); ex->modelProb[act][0] = 255u; ex->modelProb[act][1] = ex->modelProb[act][2] = 0u; newBranch = 1u; }
    } else if (next == previous && ex->modelProb[act][2] == 255u) {
    } else if (next != previous && ex->modelProb[act][0] == 255u && ex->modelNext[act][0] == next && ex->modelTag[act][0] == tag8(nextTag)) {
    } else {
        if (a->qUnder || ex->modelProb[act][0] == UINT8_MAX || ex->modelProb[act][2] == UINT8_MAX)
            a->lastMismatch = a->stepCount;
        float dec = 1.0f - mr;
        float invU8 = 1.0f / (float)UINT8_MAX;
        float p0 = (float)ex->modelProb[act][0] * invU8 * dec, p1 = (float)ex->modelProb[act][1] * invU8 * dec, pSelf = (float)ex->modelProb[act][2] * invU8 * dec;
        if (next == previous) { if (ex->modelProb[act][2] == 0u) newBranch = 1u; pSelf += mr; }
        else {
            uint8_t nt8 = tag8(nextTag);
            if (ex->modelProb[act][0] > 0u && ex->modelNext[act][0] == next && ex->modelTag[act][0] == nt8) p0 += mr;
            else if (ex->modelProb[act][1] > 0u && ex->modelNext[act][1] == next && ex->modelTag[act][1] == nt8) p1 += mr;
            else if (p0 <= p1) { ex->modelNext[act][0] = (uint16_t)next; ex->modelTag[act][0] = nt8; p0 = mr; newBranch = 1u; }
            else { ex->modelNext[act][1] = (uint16_t)next; ex->modelTag[act][1] = nt8; p1 = mr; newBranch = 1u; }
            if (p1 > p0) {
                uint16_t tn = ex->modelNext[act][0]; uint8_t tt = ex->modelTag[act][0]; float tp = p0;
                ex->modelNext[act][0] = ex->modelNext[act][1]; ex->modelTag[act][0] = ex->modelTag[act][1]; p0 = p1;
                ex->modelNext[act][1] = tn; ex->modelTag[act][1] = tt; p1 = tp;
            }
        }
        ex->modelProb[act][0] = (uint8_t)(p0 * (float)UINT8_MAX + 0.5f); ex->modelProb[act][1] = (uint8_t)(p1 * (float)UINT8_MAX + 0.5f); ex->modelProb[act][2] = (uint8_t)(pSelf * (float)UINT8_MAX + 0.5f);
        a->planOpenMissGen = 0u; a->planUnderMissGen = 0u;
    }
    if (wasUnder && a->qUnder > 0u) a->qUnder -= 1u;
    if (visitsInt < OAK_DYNA_QUEUE) a->qUnder += 1u;
    if (prevClaimed || firstTry || newBranch) { a->planOpenMissGen = 0u; a->planUnderMissGen = 0u; }
    if (previous != next && (newBranch || (a->exactTable[next].predMeta >> 12u) == 0u) && (successor->owner == 0u || successor->owner == nextTag))
        recordPredecessor(&a->exactTable[next], previous, act);
    uint32_t shift = newBranch && !firstTry; float move = fabsf(step * delta);
    if (move * move > a->qNoise[0] * (1.0f / (float)OAK_DYNA_QUEUE) || shift) {
        float prio = move + (shift ? sqrtf(fmaxf(a->qNoise[0], 0.0f)) : 0.0f);
        if ((ex->predMeta >> 12u) != 0u) psPush(a, previousTag, prio);
        if (shift && previous != next && (a->exactTable[next].predMeta >> 12u) != 0u) psPush(a, nextTag, prio);
    }
    if (a->psCount > 0u) dynaSweep(a);
}
static __attribute__((noinline, no_stack_protector, preserve_none)) void learnHistTable(OakAgent *a) {
    a->histReadyOnce = 1u;
    learnTableKey(a, 1u, 0);
}
static inline int firstUse(uint64_t *used, uint32_t cell) {
    uint64_t bit = UINT64_C(1) << (cell & 63u);
    uint64_t *group = used + (cell >> 6u);
    if (*group & bit) return 0;
    *group |= bit;
    return 1;
}
static inline void openExact(OakAgent *a, uint32_t cell) {
    if (__builtin_expect(firstUse(a->activeExact, cell), 0))
        __builtin_memset(a->exactTable + cell, 0, sizeof *a->exactTable);
}
static __attribute__((noinline, cold)) void learnExactWakeup(OakAgent *a) {
    __builtin_memset(a->activeExact, 0, sizeof a->activeExact);
    __builtin_memset(a->activeHistory, 0, sizeof a->activeHistory);
    openExact(a, a->qCell[0]);
    openExact(a, a->qCell[OAK_KEYS]);
    a->exactReady = 1u;
    learnTableKey(a, 0u, 1);
}
static __attribute__((noinline, no_stack_protector, preserve_none)) void learnExactTable(OakAgent *a) {
    learnTableKey(a, 0u, 0);
}
static __attribute__((noinline, no_stack_protector, preserve_none)) void learnExactAndHist(OakAgent *a) {
    openExact(a, a->qCell[a->slot * OAK_KEYS]);
    int histReady = a->histValid[0] && a->histValid[1];
    learnExactTable(a);
    if (histReady) {
        learnHistTable(a);
    }
}
static inline __attribute__((always_inline)) void learnTablesFast(OakAgent *a) {
    if (!a->exactReady) {
        uint32_t previous = a->qCell[(1u - a->slot) * OAK_KEYS], next = a->qCell[a->slot * OAK_KEYS];
        uint32_t previousTag = a->qTag[(1u - a->slot) * OAK_KEYS], nextTag = a->qTag[a->slot * OAK_KEYS];
        uint32_t hit = a->exactOwner[previous] == previousTag || a->exactOwner[next] == nextTag;
        a->exactHit = keepFinite(a->exactHit, a->exactHit + a->g.trackingRate * ((hit ? 1.0f : 0.0f) - a->exactHit));
        a->exactOwner[previous] = previousTag;
        if (__builtin_expect(a->exactHit < a->g.ridgeFloor, 1)) {
            uint32_t idx = a->stepCount & (OAK_DELAY_LINE - 1u);
            a->taps[idx] = a->taps[OAK_DELAY_LINE + idx] = vdup_n_u32(0u);
            if (a->delayLive > 0u) a->delayLive--;
            a->qUnder = 0u;
            return;
        }
        learnExactWakeup(a);
        return;
    }
    learnExactAndHist(a);
}

static inline uint32_t greedyTablePick(const TableRowHead *row, uint32_t actions, const float *policy, float noise, float low) {
    float horizon = 2.0f / low - 1.0f;
    __builtin_assume(actions >= 2u && actions <= OAK_POLICY_MAX);
    uint32_t first = 0u;
    for (uint32_t d = 1u; d < actions; d++) if (row->q[d] > row->q[first]) first = d;
    uint32x4_t vAct = vdupq_n_u32(actions), vFirst = vdupq_n_u32(first), mMask = vdupq_n_u32(VISIT_COUNT);
    float32x4_t vOne = vdupq_n_f32(1.0f), vZero = vdupq_n_f32(0.0f), vHor = vdupq_n_f32(horizon);
    uint16x8_t vis16; __builtin_memcpy(&vis16, (const char *)row + __builtin_offsetof(TableRowHead, visits) + sizeof row->visits - sizeof vis16, sizeof vis16);
    vis16 = vextq_u16(vis16, vis16, 2);
    uint32x4_t liveLo = vcltq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vAct);
    float32x4_t pLo = vld1q_f32(policy), qLo = vld1q_f32(row->q);
    float32x4_t wLo = vsubq_f32(vbslq_f32(vceqq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vFirst), vOne, vZero), pLo);
    float32x4_t denLo = vminq_f32(vcvtq_f32_u32(vandq_u32(vmovl_u16(vget_low_u16(vis16)), mMask)), vHor);
    float32x4_t tLo = vbslq_f32(liveLo, vmulq_f32(vmulq_f32(wLo, wLo), (float32x4_t)oak_rcp4_fast((float4)denLo)), vZero);
    float32x4_t pqLo = vbslq_f32(liveLo, vmulq_f32(pLo, qLo), vZero);
    if (actions > 4u) {
        uint32x4_t liveHi = vcltq_u32((uint32x4_t){ 4u, 5u, 6u, 7u }, vAct);
        float32x4_t pHi = vld1q_f32(policy + 4u), qHi = vcombine_f32(vld1_f32(row->q + 4u), vdup_n_f32(0.0f));
        float32x4_t wHi = vsubq_f32(vbslq_f32(vceqq_u32((uint32x4_t){ 4u, 5u, 6u, 7u }, vFirst), vOne, vZero), pHi);
        float32x4_t denHi = vminq_f32(vcvtq_f32_u32(vandq_u32(vmovl_u16(vget_high_u16(vis16)), mMask)), vHor);
        tLo = vaddq_f32(tLo, vbslq_f32(liveHi, vmulq_f32(vmulq_f32(wHi, wHi), (float32x4_t)oak_rcp4_fast((float4)denHi)), vZero));
        pqLo = vaddq_f32(pqLo, vbslq_f32(liveHi, vmulq_f32(pHi, qHi), vZero));
    }
    float gap = row->q[first] - oak_sum4((float4)pqLo), spread = oak_sum4((float4)tLo);
    return gap * gap > noise * spread ? first : OAK_POLICY_MAX;
}
static __attribute__((noinline, no_stack_protector)) uint32_t loadTieWords(uint32_t seed, uint32_t step, uint32_t mask) {
    uint32_t best = __builtin_ctz(mask);
    mask &= mask-1u;
    if (!mask) return best;
    uint32_t words[8];
    u4 rw = philox4x32(seed, RNG_STREAM_ACT, step, 1u, 0u, 0u);
    u4 rw1 = mask >= 16u ? philox4x32(seed, RNG_STREAM_ACT, step, 2u, 0u, 0u) : rw;
    words[0] = rw.x; words[1] = rw.y; words[2] = rw.z; words[3] = rw.w;
    words[4] = rw1.x; words[5] = rw1.y; words[6] = rw1.z; words[7] = rw1.w;
    for (; mask; mask &= mask-1u) {
        uint32_t i = __builtin_ctz(mask);
        if (words[i] > words[best]) best = i;
    }
    return best;
}
static inline uint32_t bestAction(const TableRowHead *row, uint32_t mask, uint32_t seed, uint32_t step) {
    uint32_t candidates = 0u;
    float best = -INFINITY;
    for (uint32_t pool = mask; pool; pool &= pool-1u) {
        uint32_t d = __builtin_ctz(pool);
        float v = row->q[d];
        if (v > best) { best = v; candidates = 0u; }
        if (v == best) candidates |= 1u << d;
    }
    return candidates ? loadTieWords(seed,step,candidates) : 0u;
}

static inline uint32_t tableAction(const OakAgent *a, uint32_t arm, uint32_t seed, uint32_t step, const float *policy, float *behaviour) {
    uint32_t actions = a->actionCount, key = arm == TABLE_HISTORY || arm == TABLE_FRONTIER;
    if (key == 0u ? !a->exactReady : (!a->histReadyOnce || !a->histValid[a->slot])) return OAK_POLICY_MAX;
    uint32_t cell = a->qCell[a->slot * OAK_KEYS + key], tag = a->qTag[a->slot * OAK_KEYS + key];
    const TableRowHead *row = tableRowConst(a, key, cell);
    uint32_t unknown = knownUntried(row, tag, actions);
    if (arm <= TABLE_HISTORY) {
        if (unknown) return OAK_POLICY_MAX;
        uint32_t pick = greedyTablePick(row, actions, policy, a->qNoise[key], a->tableFloor[key]);
        if (pick < actions) *behaviour = 1.0f;
        return pick;
    }
    if (unknown == (1u << actions) - 1u) return OAK_POLICY_MAX;
    if (unknown) {
        *behaviour = 1.0f / (float)__builtin_popcount(unknown);
        return loadTieWords(seed,step,unknown);
    }
    const HistRow *hrow = &a->histTable[cell];
    uint32_t nearest = a->qOpen[key] ? nearestDistance(hrow, actions) : 255u, frontier = 0u;
    for (uint32_t d = 0u; d < actions && arm == TABLE_FRONTIER; d++) frontier |= (nearest < 255u && hrow->distance[d] == nearest ? 1u : 0u) << d;
    *behaviour = 1.0f;
    return bestAction(row, frontier ? frontier : (1u << actions) - 1u, seed, step);
}
static __attribute__((noinline, no_stack_protector)) uint32_t planAction(OakAgent *a, uint32_t seed, uint32_t step, const float *policy) {
    if (!a->exactReady) return OAK_POLICY_MAX;
    uint32_t actions = a->actionCount, start = a->qCell[a->slot * OAK_KEYS], startTag = a->qTag[a->slot * OAK_KEYS];
    uint32_t startUntried = knownUntried(&a->exactTable[start].h, startTag, actions);
    uint32_t pending = a->planAt;
    a->planAt = 0u;
    if (pending && a->planQueue[pending].cell == start && startUntried != (1u << actions) - 1u) {
        uint32_t link = a->planQueue[pending].link;
        a->planAt = link >> OAK_CHAIN_BITS;
        return link & OAK_CHAIN_MASK;
    }
    if (startUntried == (1u << actions) - 1u) return OAK_POLICY_MAX;
    uint32_t stStamp = a->planGeneration != 0u ? a->planStamp[start] : 0u;
    uint32_t openOk = a->qOpen[0] > 0u && (a->planOpenMissGen == 0u || stStamp != a->planOpenMissGen);
    uint32_t underOk = a->qUnder > 0u && (a->planUnderMissGen == 0u || stStamp != a->planUnderMissGen);
    uint32_t target = OAK_EXACT, targetAction = 0u, mode = modelsTransitions(a) ? (openOk ? 1u : underOk ? 2u : 0u) : 0u;
    if (mode > 0u) {
        if (a->planGeneration == 0u) __builtin_memset(a->planStamp, 0, sizeof a->planStamp);
        uint32_t gen = ++a->planGeneration, head = 0u, tail = 1u, minProb = 255u / (1u + OAK_TAP_LEVELS);
        a->planQueue[0] = (PlanNode){(uint16_t)start,0}; a->planStamp[start] = gen;
        while (head < tail && target == OAK_EXACT) {
            uint32_t cell = a->planQueue[head++].cell; const ExactRow *ex = &a->exactTable[cell];
            uint32_t want = mode == 1u ? untriedActions(&ex->h, actions) : underActions(ex, actions);
            if (want) {
                target = head-1u;
                targetAction = loadTieWords(seed,step,want);
                break;
            }
            if (tail == OAK_PLAN_BUDGET) continue;
            _Static_assert(__builtin_offsetof(ExactRow, modelProb) + 24u <= sizeof(ExactRow), "");
            uint8x8x3_t p = vld3_u8((const uint8_t *)ex + __builtin_offsetof(ExactRow, modelProb));
            uint8x8x2_t pairs = vzip_u8(p.val[0], p.val[1]);
            const uint8x8_t bits = {1u,2u,4u,8u,16u,32u,64u,128u};
            uint8x8_t threshold = vdup_n_u8((uint8_t)minProb);
            uint32_t lo = vaddv_u8(vand_u8(vcge_u8(pairs.val[0],threshold),bits));
            uint32_t hi = vaddv_u8(vand_u8(vcge_u8(pairs.val[1],threshold),bits));
            uint32_t edges = (lo | hi << 8u) & ((1u << (2u * actions)) - 1u);
            while (edges && tail < OAK_PLAN_BUDGET) {
                uint32_t i = (uint32_t)__builtin_ctz(edges), d = i >> 1u, b = i & 1u;
                edges &= edges - 1u;
                uint32_t next = ex->modelNext[d][b];
                if (a->planStamp[next] == gen) continue;
                uint32_t owner = a->exactTable[next].h.owner;
                if (owner && tag8(owner) != ex->modelTag[d][b]) continue;
                a->planStamp[next] = gen;
                a->planQueue[tail++] = (PlanNode){(uint16_t)next, (uint16_t)(((head-1u) << OAK_CHAIN_BITS) | d)};
            }
        }
        if (target == OAK_EXACT && tail < OAK_PLAN_BUDGET) {
            if (mode == 1u) a->planOpenMissGen = gen;
            else a->planUnderMissGen = gen;
        }
    }
    if (target == OAK_EXACT) return greedyTablePick(&a->exactTable[start].h, actions, policy, a->qNoise[0], a->tableFloor[0]);
    while (target) {
        uint32_t parent = a->planQueue[target].link;
        a->planQueue[target].link = (uint16_t)((a->planAt << OAK_CHAIN_BITS) | targetAction);
        a->planAt = target;
        target = parent >> OAK_CHAIN_BITS;
        targetAction = parent & OAK_CHAIN_MASK;
    }
    return targetAction;
}

static __attribute__((noinline, no_stack_protector)) void sampleBoxAction(OakAgent *a, uint32_t seed, uint32_t step, float *ctrl) {
    uint32_t actions = a->actionCount, head = a->learner, j = step & 3u;
    a->sampleNoise = head == HEAD_NATURAL ? a->boxSigma[1] : a->boxSigma[0];
    float sigma = a->sampleNoise * a->localSigma;
    if (__builtin_expect(a->boxEpoch != (step >> 2u) + 1u, 0)) {
        a->boxEpoch = (step >> 2u) + 1u;
        step -= j;
        lane4 st = { step, step + 1u, step + 2u, step + 3u }, z = (lane4)vdupq_n_u32(0u);
        u44 rr0 = philox4(seed, RNG_STREAM_ACT, st, z, z, z);
        vst2q_f32(a->boxRng[0], ((float32x4x2_t){ { normal4(rr0.x, rr0.y), normal4(rr0.z, rr0.w) } }));
        if (actions > 2u) {
            u44 rr1 = philox4(seed, RNG_STREAM_ACT, st, (lane4)vdupq_n_u32(1u), z, z);
            vst2q_f32(a->boxRng[1], ((float32x4x2_t){ { normal4(rr1.x, rr1.y), normal4(rr1.z, rr1.w) } }));
            if (actions > 4u) {
                u44 rr2 = philox4(seed, RNG_STREAM_ACT, st, (lane4)vdupq_n_u32(2u), z, z);
                vst2q_f32(a->boxRng[2], ((float32x4x2_t){ { normal4(rr2.x, rr2.y), normal4(rr2.z, rr2.w) } }));
            }
        }
    }
    float32x2_t xy = vld1_f32(a->boxRng[0] + 2u * j);
    float32x2_t zw = actions > 2u ? vld1_f32(a->boxRng[1] + 2u * j) : xy;
    float4 zLo = (float4)vcombine_f32(xy, zw);
    float4 lgLo = oak_finiteOrZero4(oak_load4(a->logit)), muLo = oak_tanh4(lgLo);
    float4 sLo = oak_finiteOrZero4(__builtin_elementwise_fma(zLo, splat4(sigma), muLo));
    float4 cLo = __builtin_elementwise_max(splat4(-1.0f), __builtin_elementwise_min(splat4(1.0f), sLo));
    float4 crLo = (sLo - muLo) * (splat4(1.0f) - muLo * muLo);
    oak_store4(a->actionSignal, cLo); oak_store4(a->actorCredit, crLo);
    float tmpC[4]; oak_store4(tmpC, cLo);
    uint32_t nLo = actions < 4u ? actions : 4u;
    for (uint32_t d = 0u; d < nLo; d++) ctrl[d] = tmpC[d];
    if (actions > 4u) {
        float32x2_t hi = vld1_f32(a->boxRng[2] + 2u * j);
        float4 zHi = (float4)vcombine_f32(hi,hi);
        float4 lgHi = oak_finiteOrZero4((float4){ a->logit[4], a->logit[5], 0.0f, 0.0f }), muHi = oak_tanh4(lgHi);
        float4 sHi = oak_finiteOrZero4(__builtin_elementwise_fma(zHi, splat4(sigma), muHi));
        float4 cHi = __builtin_elementwise_max(splat4(-1.0f), __builtin_elementwise_min(splat4(1.0f), sHi));
        float4 crHi = (sHi - muHi) * (splat4(1.0f) - muHi * muHi);
        a->actionSignal[4] = ctrl[4] = cHi.x; a->actorCredit[4] = crHi.x;
        if (actions > 5u) { a->actionSignal[5] = ctrl[5] = cHi.y; a->actorCredit[5] = crHi.y; }
    }
}
static __attribute__((noinline, no_stack_protector)) uint32_t sampleTableAction(OakAgent *a, uint32_t seed, uint32_t step, const float *policy, uint32_t sampled, float *behaviour) {
    uint32_t actions = a->actionCount, arm = a->activeHead - OAK_HEADS;
    __builtin_assume(actions >= 2u && actions <= OAK_POLICY_MAX);
    uint32_t chosen;
    if (arm == TABLE_CELLQ) chosen = cellQAction(a, policy, behaviour);
    else if (arm == TABLE_PLAN) { chosen = planAction(a, seed, step, policy); if (chosen < actions) *behaviour = 1.0f; }
    else chosen = tableAction(a, arm, seed, step, policy, behaviour);
    return chosen < actions ? chosen : sampled;
}
static inline __attribute__((always_inline)) void drawAction(OakAgent *a, uint32_t seed, uint32_t step, float *ctrl, uint32_t rWord, uint32_t actions) {
    _Alignas(16) float weight[8];
    float total = 0.0f;
    uint32x4_t vActions = vdupq_n_u32(actions);
    lane4 liveLow = (lane4)vcltq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vActions), liveHigh = (lane4)vcltq_u32((uint32x4_t){ 4u, 5u, 6u, 7u }, vActions);
    float4 logitLow = oak_finiteOrZero4(oak_load4(a->logit)), logitHigh = oak_finiteOrZero4((float4){ a->logit[4], a->logit[5], 0.0f, 0.0f });
    float4 vFloor = splat4(-FLT_MAX);
    float4 vm = splat4(vmaxnmvq_f32(vmaxnmq_f32((float32x4_t)select4(liveLow, logitLow, vFloor), (float32x4_t)select4(liveHigh, logitHigh, vFloor))));
    float4 wLo = select4(liveLow, oak_exp4_le0(select4(liveLow, logitLow, vm) - vm), splat4(0.0f));
    float4 wHi = actions > 4u ? select4(liveHigh, oak_exp4_le0(select4(liveHigh, logitHigh, vm) - vm), splat4(0.0f)) : splat4(0.0f);
    oak_store4(weight, wLo); oak_store4(weight + 4u, wHi);
    float p0 = wLo.x, p1 = p0 + wLo.y, p2 = p1 + wLo.z, p3 = p2 + wLo.w, p4 = p3 + wHi.x;
    total = p4 + wHi.y;
    float invTotal = oak_rcp_fast_s(total), draw = u01(rWord) * total;
    uint32_t sampled = (uint32_t)(!(draw < p0)) + (uint32_t)(actions > 2u && !(draw < p1)) + (uint32_t)(actions > 3u && !(draw < p2)) + (uint32_t)(actions > 4u && !(draw < p3)) + (uint32_t)(actions > 5u && !(draw < p4));
    _Alignas(16) float policy[8];
    float4 pLo = wLo * splat4(invTotal), pHi = wHi * splat4(invTotal);
    oak_store4(policy,pLo); oak_store4(policy+4u,pHi);
    float behaviour = policy[sampled];
    if (a->activeHead >= OAK_HEADS) {
        if (a->activeHead == OAK_HEADS + TABLE_CELLQ || (a->exactReady && a->exactHit >= a->g.ridgeFloor)) {
            sampled = sampleTableAction(a, seed, step, policy, sampled, &behaviour);
        } else if (a->activeHead == OAK_HEADS + TABLE_EXACT) {
            uint32_t best = 0u;
            for (uint32_t d = 1u; d < actions; d++) if (weight[d] > weight[best]) best = d;
            if (weight[best] * 2.0f >= total * (1.0f + a->invActions)) { sampled = best; behaviour = 1.0f; }
        } else if (a->activeHead == OAK_HEADS + TABLE_HISTORY) {
            float s0 = weight[0] * weight[0], s1 = s0 + weight[1] * weight[1], s2 = s1 + weight[2] * weight[2], s3 = s2 + weight[3] * weight[3], s4 = s3 + weight[4] * weight[4], sTot = s4 + weight[5] * weight[5];
            if (sTot > 0.0f) {
                float d2 = u01(rWord) * sTot;
                sampled = (uint32_t)(!(d2 < s0)) + (uint32_t)(actions > 2u && !(d2 < s1)) + (uint32_t)(actions > 3u && !(d2 < s2)) + (uint32_t)(actions > 4u && !(d2 < s3)) + (uint32_t)(actions > 5u && !(d2 < s4));
                behaviour = (weight[sampled] * weight[sampled]) * oak_rcp_fast_s(sTot);
            }
        }
    }
    a->qCellTaken = a->qCellValue[sampled];
    ctrl[0] = (float)sampled;
    a->action = sampled;
    float chosen = policy[sampled], ratio = 1.0f;
    if (a->activeHead >= OAK_HEADS) ratio = (behaviour == 1.0f) ? chosen : ((chosen == behaviour && chosen > 0.0f) ? 1.0f : chosen / behaviour);
    uint32x4_t vAct = vdupq_n_u32(actions), vSam = vdupq_n_u32(sampled);
    uint32x4_t idxLo = { 0u, 1u, 2u, 3u }, idxHi = { 4u, 5u, 6u, 7u };
    lane4 lLo = (lane4)vcltq_u32(idxLo, vAct), lHi = (lane4)vcltq_u32(idxHi, vAct);
    lane4 hitLo = (lane4)vceqq_u32(idxLo, vSam), hitHi = (lane4)vceqq_u32(idxHi, vSam);
    float4 vOne = splat4(1.0f), vZero = splat4(0.0f);
    float4 sigLo = select4(lLo, select4(hitLo, vOne, vZero) - pLo, vZero);
    float4 sigHi = select4(lHi, select4(hitHi, vOne, vZero) - pHi, vZero);
    oak_store4(a->actionSignal, sigLo); a->actionSignal[4] = sigHi.x; a->actionSignal[5] = sigHi.y;
    if (a->learner == HEAD_NATURAL) {
        float natHit = ratio * finiteOrZero((oak_rcp_fast_s(chosen) - 1.0f) * a->invActions);
        float natMiss = -natHit * a->invActionsM1;
        float4 vHit = splat4(natHit), vMiss = splat4(natMiss);
        oak_store4(a->actorCredit, select4(lLo, select4(hitLo, vHit, vMiss), vZero));
        float4 crHi = select4(lHi, select4(hitHi, vHit, vMiss), vZero);
        a->actorCredit[4] = crHi.x; a->actorCredit[5] = crHi.y;
    } else {
        float4 vRat = splat4(ratio);
        oak_store4(a->actorCredit, vRat * sigLo);
        float4 crHi = vRat * sigHi;
        a->actorCredit[4] = crHi.x; a->actorCredit[5] = crHi.y;
    }
}
static __attribute__((noinline, no_stack_protector, preserve_none)) void sampleAction(OakAgent *a, uint32_t seed, uint32_t step, float *ctrl, int direct) {
    if (__builtin_expect(a->box, 0)) { sampleBoxAction(a, seed, step, ctrl); return; }
    uint32_t actions = a->actionCount;
    __builtin_assume(actions >= 2u && actions <= OAK_POLICY_MAX);
    uint32_t rLane = step & 15u;
    if (__builtin_expect(rLane == 0u, 0)) {
        uint32_t b = step >> 2u;
        u44 r = philox4(seed, RNG_STREAM_ACT, (lane4){ b, b + 1u, b + 2u, b + 3u }, (lane4){ 0u, 0u, 0u, 0u }, (lane4){ 0u, 0u, 0u, 0u }, (lane4){ 0u, 0u, 0u, 0u });
        vst1q_u32(a->actRng, (uint32x4_t)r.x);
        vst1q_u32(a->actRng + 4u, (uint32x4_t)r.y);
        vst1q_u32(a->actRng + 8u, (uint32x4_t)r.z);
        vst1q_u32(a->actRng + 12u, (uint32x4_t)r.w);
    }
    uint32_t rWord = a->actRng[rLane];
    if (!direct) {
        drawAction(a, seed, step, ctrl, rWord, actions);
        return;
    }
    const ExactRow *row = a->exactTable + a->qCell[a->slot * OAK_KEYS];
    uint32_t mask = (1u << actions) - 1u;
    uint32_t action = bestAction(&row->h, mask, seed, step);
    if (u01(rWord) < a->g.trackingRate) {
        uint32_t uncertain = 0u;
        for (uint32_t d = 0; d < actions; d++)
            if (row->modelProb[d][2] == UINT8_MAX) uncertain |= 1u << d;
        if (uncertain) action = loadTieWords(seed,step,uncertain);
    }
    a->planAt = 0u;
    a->qCellTaken = a->qCellValue[action];
    a->action = action;
    ctrl[0] = (float)action;
    __builtin_memset(a->actionSignal, 0, sizeof a->actionSignal);
    __builtin_memset(a->actorCredit, 0, sizeof a->actorCredit);
    a->qInvNoise = 0.0f;
}

static __attribute__((noinline, cold)) void addRowSlowGroups(OakAgent *a, float tdEff) {
    uint32_t bounds[4] = { 0u, a->g.projected, a->g.inputs, a->g.features };
    float mx = 0.0f;
    for (uint32_t grp = 0u; grp < 3u; grp++) {
        float sc = a->valGrpAlpha[grp] * tdEff;
        for (uint32_t k = bounds[grp]; k < bounds[grp + 1u]; k++) {
            a->valueWeight[k] = keepFinite(a->valueWeight[k], fmaf(a->valueTrace[k], sc, a->valueWeight[k]));
            mx = fmaxf(mx, fabsf(a->valueWeight[k]));
        }
    }
    a->valBound = mx;
}
static __attribute__((noinline, cold)) void addPolicySlowAll(OakAgent *a, float *restrict policy, const float *restrict pTrace, float scale, uint32_t rows, uint32_t count) {
    float pb = 0.0f;
    uint32_t total = rows * count;
    for (uint32_t k = 0u; k < total; k++) {
        policy[k] = keepFinite(policy[k], fmaf(pTrace[k], scale, policy[k]));
        pb = fmaxf(pb, fabsf(policy[k]));
    }
    a->polBound[a->learner] = pb;
}
typedef struct { float4 value, trace, input; } ValueSums;
typedef struct { float4 energy, square; } ValueMoments;

static inline __attribute__((always_inline)) void valueTile(
    ValueSums *restrict v, const float *restrict x, float *restrict w, float *restrict z, float4 step, int adjust, int reset, uint32_t blocks
) {
    float4 input[2], weight[2], trace[2];
    #pragma clang loop unroll(full)
    for (uint32_t j = 0; j < blocks; ++j) {
        input[j] = oak_load4(x + 4u*j);
        weight[j] = oak_load4(w + 4u*j);
        trace[j] = reset ? input[j] : oak_load4(z + 4u*j);
    }
    #pragma clang loop unroll(full)
    for (uint32_t j = 0; j < blocks; ++j) {
        if (adjust) weight[j] = __builtin_elementwise_fma(trace[j], step, weight[j]);
        v[j].value = __builtin_elementwise_fma(weight[j], input[j], v[j].value);
        if (!reset) {
            trace[j] = __builtin_elementwise_fma(trace[j], splat4(OAK_ELIGIBILITY_DECAY), input[j]);
            v[j].input = __builtin_elementwise_fma(input[j], input[j], v[j].input);
        }
        v[j].trace = __builtin_elementwise_fma(trace[j], trace[j], v[j].trace);
    }
    if (adjust)
        for (uint32_t j = 0; j < blocks; ++j) oak_store4(w + 4u*j, weight[j]);
    for (uint32_t j = 0; j < blocks; ++j) oak_store4(z + 4u*j, trace[j]);
}

static inline __attribute__((always_inline)) ValueMoments valueGroup(
    const float *restrict x, float *restrict w, float *restrict z, uint32_t n, float4 step, ValueSums *v, int adjust, int reset
) {
    v[0].trace = v[1].trace = splat4(0.0f);
    if (adjust) v[0].input = v[1].input = splat4(0.0f);
    #pragma clang loop unroll_count(2)
    for (; n >= 8u; n -= 8u, x += 8u, w += 8u, z += 8u) {
        valueTile(v, x, w, z, step, adjust, reset, 2u);
    }
    if (n) valueTile(v, x, w, z, step, adjust, reset, 1u);
    if (reset) { v[0].input += v[0].trace; v[1].input += v[1].trace; }
    return (ValueMoments){v[0].trace + v[1].trace, v[0].input + v[1].input};
}

static inline float4 groupTotals(float4 x, float4 y, float4 z) {
    return (float4)vpaddq_f32(vpaddq_f32((float32x4_t)x, (float32x4_t)y), vpaddq_f32((float32x4_t)z, vdupq_n_f32(0.0f)));
}

static __attribute__((noinline, no_stack_protector)) void advanceValueFast(OakAgent *a, float tdEff, float tdRaw, float invAge) {
    OakGeometry g = a->g;
    const float *restrict xBase = features(a, a->fSlot);
    float *restrict wBase = (float *)opaque(a->valueWeight), *restrict zBase = (float *)opaque(a->valueTrace);
    ValueSums accum[2] = {0};
    float4 vZero = splat4(0.0f);
    float4 vOne = splat4(1.0f), vHalf = splat4(0.5f), vInvAge = splat4(invAge);
    float4 vMg = oak_finiteOrZero4(splat4(tdRaw) * oak_load4(a->valPrevDot));
    float4 oldM = oak_load4(a->valGrpM), oldG = oak_load4(a->valGrpG), oldA = oak_load4(a->valGrpAlpha);
    float4 gm = oak_keepFinite4(oldM, __builtin_elementwise_fma(splat4(g.gradFloor), vMg - oldM, oldM));
    float4 ge = oak_keepFinite4(oldG, __builtin_elementwise_fma(vInvAge, __builtin_elementwise_fma(vMg, vMg, -oldG), oldG));
    float4 db = splat4(g.metaRate * a->obsCorr * a->obsCorr) * gm * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(ge, vZero) + vInvAge));
    float4 na = oak_keepFinite4(oldA, __builtin_elementwise_min(__builtin_elementwise_max(oldA * __builtin_elementwise_fma(db, __builtin_elementwise_fma(db, vHalf, vOne), vOne), splat4(g.trackingRate)), splat4(1.0f / (float)OAK_ACTION_PARAMS)));
    oak_store4(a->valGrpM, gm); oak_store4(a->valGrpG, ge); oak_store4(a->valGrpAlpha, na);
    float4 st = oldA * splat4(tdEff);
    ValueMoments v = valueGroup(xBase, wBase, zBase, g.projected, splat4(st.x), accum, 1, 0);
    ValueMoments h = valueGroup(xBase + g.projected, wBase + g.projected, zBase + g.projected, g.inputs - g.projected, splat4(st.y), accum, 1, 0);
    ValueMoments u = g.features == g.inputs + OAK_UNIT_BLOCK ?
        valueGroup(xBase+g.inputs,wBase+g.inputs,zBase+g.inputs,OAK_UNIT_BLOCK,splat4(st.z),accum,1,0) :
        valueGroup(xBase+g.inputs,wBase+g.inputs,zBase+g.inputs,OAK_UNITS,splat4(st.z),accum,1,0);
    float4 en = groupTotals(v.energy, h.energy, u.energy), qn = groupTotals(v.square, h.square, u.square);
    float4 prevE = oak_load4(a->grpEnergy);
    float4 dot = oak_finiteOrZero4(st * __builtin_elementwise_fma(splat4(OAK_ELIGIBILITY_DECAY * OAK_ELIGIBILITY_DECAY), prevE, en - qn));
    oak_store4(a->valPrevDot,dot);
    oak_store4(a->grpEnergy,en);
    a->previousValue = oak_sum4(accum[0].value + accum[1].value);
    a->valTau = oak_sum4(na * en);
    a->featureEnergy = qn.x + qn.y + qn.z;
}
static __attribute__((noinline, cold)) void traceValues(OakAgent *a, int reset) {
    OakGeometry g = a->g;
    uint32_t bounds[] = {0u, g.projected, g.inputs, g.features};
    const float *x = features(a, a->fSlot);
    ValueSums v[2] = {0};
    float tau = 0.0f;
    for (uint32_t grp = 0u; grp < OAK_UNIT_GROUPS; grp++) {
        uint32_t lo = bounds[grp], n = bounds[grp + 1u] - lo;
        ValueMoments m = valueGroup(x + lo, a->valueWeight + lo, a->valueTrace + lo, n, splat4(0.0f), v, 0, reset);
        a->grpEnergy[grp] = oak_sum4(m.energy);
        tau = fmaf(a->valGrpAlpha[grp], a->grpEnergy[grp], tau);
    }
    a->previousValue = oak_sum4(v[0].value + v[1].value);
    a->valTau = tau;
    a->featureEnergy = oak_sum4(v[0].input + v[1].input);
    oak_store4(a->valPrevDot, splat4(0.0f));
}
typedef struct { float4 lo, hi; } Credit;

static inline __attribute__((always_inline)) float4 creditLane(Credit c, uint32_t j) {
    return splat4((j < 4u ? c.lo : c.hi)[j & 3u]);
}

static inline __attribute__((always_inline)) void updatePolicyBlocks(uint32_t rows, float *restrict z, float *restrict w, const float *restrict x, uint32_t n,
    float4 decay, float4 step, Credit credit, int adjust) {
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < n; k += 8u, z += 8u * rows) {
        float4 trace[2u*OAK_POLICY_MAX], weight[2u*OAK_POLICY_MAX];
        size_t bytes = 8u * rows * sizeof(float);
        __builtin_memcpy(trace,z,bytes);
        if (adjust) __builtin_memcpy(weight,w,bytes);
        #pragma clang loop unroll(full)
        for (uint32_t j = 0; j < 2u; j++) {
            float4 m = oak_load4(x+k+j*4u);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t i = j*rows+r;
                trace[i] = __builtin_elementwise_fma(trace[i], decay, m * creditLane(credit,r));
                if (adjust) weight[i] = __builtin_elementwise_fma(trace[i], step, weight[i]);
            }
        }
        __builtin_memcpy(z,trace,bytes);
        if (adjust) { __builtin_memcpy(w,weight,bytes); w += 8u * rows; }
    }
}

static inline __attribute__((always_inline)) float4 hiddenCredit(uint32_t rows, const float *restrict policy, Credit credit, uint32_t half,
    const float *restrict vwIn, const float *restrict unit, float *restrict gSq, float *restrict signals,
    float4 vCritic, float4 vActor, float4 vRmsRate, float4 vFloor, float4 track, const float *inverse) {
    float4 peak = splat4(0.0f);
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < half; k += 4u) {
        float4 cB = splat4(0.0f), gB = cB;
        if (vActor.x != 0.0f) {
            #pragma clang loop unroll(full)
            for (uint32_t j = 0; j < rows; j++) {
                float4 g = creditLane(credit,j);
                cB = __builtin_elementwise_fma(g,oak_load4(policy+k*rows+j*4u),cB);
                gB = __builtin_elementwise_fma(g,oak_load4(policy+(k+half)*rows+j*4u),gB);
            }
        }
        uint32_t group = k < OAK_FIRST_UNITS ? 0u : (k-OAK_FIRST_UNITS)/4u+1u;
        float4 scale = track * splat4(inverse[group]);
        float4 vOne = splat4(1.0f), vZero = splat4(0.0f);
        float4 top0 = __builtin_elementwise_fma(vCritic, oak_load4(vwIn + k), vActor * cB);
        float4 top2 = __builtin_elementwise_fma(vCritic, oak_load4(vwIn + half + k), vActor * gB);
        float4 t0 = oak_load4(unit + k);
        float4 tNext = (float4)vextq_f32((float32x4_t)t0, (float32x4_t)t0, 1);
        float4 tPrev = (float4)vextq_f32((float32x4_t)t0, (float32x4_t)t0, 3);
        float4 top2Prev = (float4)vextq_f32((float32x4_t)top2, (float32x4_t)top2, 3);
        float4 gr0 = __builtin_elementwise_fma(top2, tNext, __builtin_elementwise_fma(top2Prev, tPrev, top0)) * (vOne - t0 * t0);
        float4 q0 = oak_keepFinite4(oak_load4(gSq + k), __builtin_elementwise_fma(vRmsRate, __builtin_elementwise_fma(gr0, gr0, -oak_load4(gSq + k)), oak_load4(gSq + k)));
        oak_store4(gSq + k, q0);
        float4 s0 = oak_finiteOrZero4(gr0 * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(q0, vZero) + vFloor)) * scale);
        oak_store4(signals + k, s0);
        peak = __builtin_elementwise_max(peak,__builtin_elementwise_abs(s0));
    }
    return peak;
}

#define OAK_HIDDEN_CREDIT(n, ...) sigMax4 = hiddenCredit(n, __VA_ARGS__)
static __attribute__((noinline, cold)) void rescanPTraceNorm(OakAgent *a, const float *pTrace, uint32_t rows, uint32_t count) {
    float4 square = splat4(0.0f);
    for (uint32_t i = 0; i < rows*count; i += 4u) {
        float4 z = oak_load4(pTrace + i);
        square = __builtin_elementwise_fma(z,z,square);
    }
    float q = oak_sum4(square);
    a->pTraceBound = q <= OAK_F32_GUARD_HI ? sqrtf(q) * OAK_F32_ROUND_WIDE : INFINITY;
}
static __attribute__((noinline, no_stack_protector)) void decayPolicyTraceOnly(OakAgent *a, float *restrict pTrace, const float *restrict x, uint32_t rows, uint32_t count, float pDecS, Credit credit) {
    float4 pDec = splat4(pDecS);
    OAK_POLICY_ROWS(rows, updatePolicyBlocks, pTrace, NULL, x, count, pDec, splat4(0.0f), credit, 0);
    if (__builtin_expect(!(a->pTraceBound <= OAK_F32_GUARD_MID), 0)) rescanPTraceNorm(a,pTrace,rows,count);
}
static __attribute__((noinline, cold)) float projectedStep(
    OakAgent *a, const float *restrict x, uint32_t rows, uint32_t count, uint32_t policyTuples, Credit credit
) {
    float actorStep = a->actorStep, a2 = actorStep * actorStep;
    float4 zero4 = splat4(0.0f);
    float change[OAK_POLICY_MAX], changeSquare = 0.0f;
    float4 h0[OAK_POLICY_MAX], h1[OAK_POLICY_MAX], s[OAK_POLICY_MAX];
    for (uint32_t r = 0u; r < rows; r++) h0[r] = h1[r] = s[r] = zero4;
    const float *restrict zp = a->policyTrace;
    const float *restrict xp = x;
    for (uint32_t k = 0u; k < count; k += 8u, xp += 8u, zp += 8u * rows) {
        float4 x0 = oak_load4(xp), x1 = oak_load4(xp + 4u);
        for (uint32_t r = 0u; r < rows; r++) {
            float4 z0 = oak_load4(zp + r * 4u);
            float4 z1 = oak_load4(zp + (rows+r)*4u);
            h0[r] = __builtin_elementwise_fma(z0, x0, h0[r]);
            h1[r] = __builtin_elementwise_fma(z1, x1, h1[r]);
            s[r] = __builtin_elementwise_fma(z0, z0, __builtin_elementwise_fma(z1, z1, s[r]));
        }
    }
    float4 norm = zero4;
    for (uint32_t r = 0u; r < rows; r++) {
        norm += s[r];
        change[r] = fmaf((float)policyTuples, creditLane(credit,r).x, oak_sum4(h0[r] + h1[r]));
        changeSquare = fmaf(change[r], change[r], changeSquare);
    }
    float q = oak_sum4(norm);
    a->pTraceBound = q <= OAK_F32_GUARD_HI ? sqrtf(q) * OAK_F32_ROUND_WIDE : INFINITY;
    if (rows < a->actionCount) {
        float cSum = 0.0f; for (uint32_t i = 0u; i < rows; i++) cSum += change[i];
        changeSquare = fmaxf(0.0f, changeSquare - (cSum * cSum) / (float)a->actionCount);
    }
    float policyStep = ((fabsf(actorStep) <= 1.0f && changeSquare <= 1.0f) || (a2 >= OAK_F32_GUARD_MIN && a2 * changeSquare <= OAK_F32_UNIT_TIGHT)) ? actorStep : finiteOrZero(actorStep / fmaxf(1.0f, fabsf(actorStep) * sqrtf(changeSquare)));
    return policyStep;
}
static __attribute__((noinline, cold)) void updateProjAllSlow(OakAgent *a, const float *restrict xPrev, const float *restrict signals) {
    static const uint32_t GRP_START[OAK_UNIT_GROUPS] = { 0u, OAK_FIRST_UNITS, OAK_FIRST_UNITS + 4u };
    static const uint32_t GRP_COUNT[OAK_UNIT_GROUPS] = { OAK_FIRST_UNITS, 4u, 4u };
    uint32_t fanIn = a->g.fanIn; float mx = 0.0f;
    for (uint32_t grp = 0u; grp < OAK_PROJECTION_GROUPS; grp++) {
        const float *xp = xPrev + a->groupOff[grp];
        for (uint32_t u = GRP_START[grp]; u < GRP_START[grp] + GRP_COUNT[grp]; u += 4u) {
            float4 sig = oak_load4(signals + u), b = oak_keepFinite4(oak_load4(a->projBias + u), oak_load4(a->projBias + u) + sig);
            oak_store4(a->projBias + u, b); mx = fmaxf(mx, vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(b)));
            float *w = a->projection + u * fanIn;
            for (uint32_t k = 0u; k < fanIn; k++, w += 4u) {
                float4 o = oak_load4(w), nw = oak_keepFinite4(o, __builtin_elementwise_fma(sig, splat4(xp[k]), o));
                oak_store4(w, nw); mx = fmaxf(mx, vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(nw)));
            }
        }
    }
    a->projBound = mx;
}
static __attribute__((noinline, cold)) void rescanCellBound(OakAgent *a) {
    CellLayout c = cellLayout(a->box, a->actionCount);
    float mx = 0.0f;
    if (a->box)
        for (uint32_t i = 0; i < a->observationCount * OAK_CH_BINS; i++)
            mx = fmaxf(mx, fabsf(a->cell[i]));
    for (uint32_t i = a->box ? OAK_CH_CELLS : 0u; i < OAK_CELL_ROWS; i++) {
        const float *tab = a->cell + i*c.row;
        mx = fmaxf(mx, fabsf(tab[c.value]));
        for (uint32_t j = 0; j < c.choices; j++) mx = fmaxf(mx, fabsf(tab[j]));
        for (uint32_t j = 0; j < c.outputs; j++) {
            mx = fmaxf(mx, fabsf(tab[cellPolicy(c, j)]));
            for (uint32_t h = 0; h < OAK_HEADS; h++) {
                if (h == a->learner || !a->bankInit[h]) continue;
                const float *bank = a->cellPolicyBank[a->bankSlot[h]];
                mx = fmaxf(mx, fabsf(bank[i*c.stride + j]));
            }
        }
    }
    a->cellBound = mx <= OAK_F32_GUARD_HI ? mx : INFINITY;
}

static __attribute__((noinline, cold)) void guardedCells(OakAgent *a, const uint16_t *bins, uint32_t base, uint32_t n,
    float value, float step, float4 lo, float4 hi) {
    writeCells(a,bins,bins+a->observationCount,base,n,cellLayout(a->box,a->actionCount),value,lo,hi,1);
    if (isfinite(a->cellBound)) {
        if (fabsf(value) <= OAK_F32_GUARD_HI && fabsf(a->qCellStep) <= OAK_F32_GUARD_HI && fabsf(step) <= OAK_F32_GUARD_HI) rescanCellBound(a);
        else a->cellBound = OAK_F32_GUARD_HI * 2.0f;
    }
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void learn(OakAgent *a) {
    OakGeometry g = a->g;
    uint32_t count = g.features, inputs = g.inputs, actions = a->actionCount, rows = policyRows(a);
    __builtin_assume(actions >= 1u && actions <= OAK_POLICY_MAX);
    __builtin_assume(rows >= 1u && rows <= OAK_POLICY_MAX);
    uint32_t pf = prevFSlot(a->fSlot);
    const float *restrict x = features(a, pf);
    const uint16_t *prevBins = a->cellActive + (1u - a->slot) * OAK_CELLS;
    const uint16_t *prevCells = prevBins + a->observationCount;
    uint32_t obsN = a->observationCount, tuples = g.tuples, base = a->box ? tuples : tuples + obsN;
    uint32_t valueTuples = a->stepCount > 0u ? base : 0u;
    uint32_t prevTuples = a->stepCount > 0u ? base + a->tapCount[1u - a->slot] : 0u;
    uint32_t policyTuples = a->stepCount == 0u ? 0u : a->box ? tuples : prevTuples;
    uint32_t totalValueTuples = a->stepCount > 0u ? base + obsN : 0u;
    uint32_t totalPolicyTuples = a->stepCount == 0u ? 0u : a->box ? tuples : prevTuples + obsN;
    float valTau = a->valTau, xSq = a->featureEnergy, xNorm = oak_sqrt_ub_s(xSq);
    float cAlpha = a->valGrpAlpha[3], eff = oak_rcp_fast_s(1.0f + valTau + cAlpha * (float)totalValueTuples);
    float tdEff = finiteOrZero(a->td * eff);
    float valueDelta = finiteOrZero(cAlpha * tdEff);
    float metaInvAge = a->stepCount < OAK_FEATURE_TIMESCALE ? a->invStep : (1.0f / (float)(OAK_FEATURE_TIMESCALE + 1u));
    int fused = 0;
    if (tdEff != 0.0f) {
        float dVal = fabsf(tdEff) * oak_sqrt_ub_s(valTau);
        if (__builtin_expect(valTau <= OAK_F32_GUARD_HI && dVal <= OAK_F32_GUARD_HI && a->valBound <= OAK_F32_GUARD_HI, 1)) { a->valBound += dVal; fused = 1; }
        else { a->valBound = 0.0f; addRowSlowGroups(a, tdEff); }
    }
    if (fused) advanceValueFast(a, tdEff, a->td, metaInvAge);
    else traceValues(a, 0);
    float *restrict policy = a->policyBank[a->learner], *restrict pTrace = a->policyTrace;
    float pDecS = fmaf(a->obsCorr, (1.0f - TRACE_RATE_7[a->learner]) - OAK_ELIGIBILITY_DECAY, OAK_ELIGIBILITY_DECAY);
    float ref = rows < actions ? a->actorCredit[rows] : 0.0f;
    float4 vZ = splat4(0.0f);
    uint32x4_t idxLo = { 0u, 1u, 2u, 3u }, idxHi = { 4u, 5u, 6u, 7u };
    lane4 actLo = (lane4)vcltq_u32(idxLo, vdupq_n_u32(actions)), actHi = (lane4)vcltq_u32(idxHi, vdupq_n_u32(actions));
    lane4 rowLo = (lane4)vcltq_u32(idxLo, vdupq_n_u32(rows)), rowHi = (lane4)vcltq_u32(idxHi, vdupq_n_u32(rows));
    float4 acLo = oak_load4(a->actorCredit), acHi = oak_load4(a->actorCredit + 4u);
    float cMax = vmaxvq_f32((float32x4_t)__builtin_elementwise_max(select4(actLo, __builtin_elementwise_abs(acLo), vZ), select4(actHi, __builtin_elementwise_abs(acHi), vZ)));
    float4 rcLo = select4(rowLo, acLo - splat4(ref), vZ), rcHi = select4(rowHi, acHi - splat4(ref), vZ);
    Credit credit = { rcLo, rcHi }, actorCredit = { acLo, acHi };
    float rcSq = oak_sum4(__builtin_elementwise_fma(rcLo,rcLo,rcHi*rcHi));
    float rcNorm = oak_sqrt_ub_s(rcSq);
    a->pTraceBound = (xSq <= OAK_F32_GUARD_HI && rcSq <= OAK_F32_GUARD_HI) ?
        fmaf(pDecS,a->pTraceBound,rcNorm*xNorm)*OAK_F32_ROUND_TIGHT : INFINITY;
    float actorStep = a->actorStep, a2 = actorStep * actorStep, qStep = a->qCellStep, policyStep = 0.0f;
    uint32_t head = a->learner;
    float bound = fmaf((float)totalPolicyTuples,rcNorm,a->pTraceBound*xNorm);
    float ubSq = bound*bound;
    if (__builtin_expect(actorStep != 0.0f, 1)) {
        float dPol = fabsf(actorStep) * a->pTraceBound * OAK_F32_ROUND_WIDE;
        int small = (fabsf(actorStep) <= 1.0f) & (ubSq <= OAK_F32_UNIT_WIDE);
        int regular = (a2 >= OAK_F32_GUARD_MIN) & (a2 * ubSq <= OAK_F32_UNIT_WIDE);
        int exactFuse = (small | regular) & (dPol <= OAK_F32_GUARD_HI) & (a->polBound[head] <= OAK_F32_GUARD_HI);
        float4 pDec = splat4(pDecS);
        if (__builtin_expect(exactFuse, 1)) {
            policyStep = actorStep;
            a->polBound[head] += dPol;
            float4 vStep = splat4(actorStep);
            OAK_POLICY_ROWS(rows, updatePolicyBlocks, pTrace, policy, x, count, pDec, vStep, credit, 1);
        } else {
            decayPolicyTraceOnly(a,pTrace,x,rows,count,pDecS,credit);
            policyStep = projectedStep(a,x,rows,count,totalPolicyTuples,credit);
            if (policyStep != 0.0f) addPolicySlowAll(a,policy,pTrace,policyStep,rows,count);
        }
    } else {
        decayPolicyTraceOnly(a, pTrace, x, rows, count, pDecS, credit);
    }
    if (a->groupEnergy[pf][0] != 0.0f) {
        float corrGate = a->obsCorr * a->obsCorr;
        int useTd = tdScaleActive(a, head);
        float actor = finiteOrZero(a->advantage * (!useTd ? fmaf(corrGate, a->tdInv - 1.0f, 1.0f) : 1.0f));
        float critic = a->tdNormalized * a->tdInv;
        float e0 = a->groupEnergy[pf][0], e1 = a->groupEnergy[pf][1], e2 = a->groupEnergy[pf][2];
        float evMax = fmaxf(e0, fmaxf(e1, e2));
        if (actor == 0.0f && !(fabsf(critic) > 0.0f) && (critic == 0.0f || (evMax <= OAK_F32_GUARD_HI && a->projBound <= OAK_F32_GUARD_HI))) {
            __builtin_memset(a->projectionStep, 0, sizeof a->projectionStep);
            a->projectionIdle = 1u;
        } else {
            float4 invE4 = oak_finiteOrZero4(oak_rcp4_fast((float4){ e0, e1, e2, 1.0f }));
            float invE[OAK_UNIT_GROUPS] = { invE4.x, invE4.y, invE4.z };
            const float *restrict unit = x + inputs;
            float *restrict signals = a->projectionStep, *restrict gSq = a->projGradSq; uint32_t half = (count-inputs) / 2u;
            float4 vCritic = splat4(critic), vActor = splat4(actor), vTrack = splat4(fmaf(corrGate, g.hiddenRate - g.trackingRate, g.trackingRate));
            float4 vRmsRate = splat4(g.trackingRate), vFloor = splat4(a->box ? 1.0f : g.gradFloor);
            float4 vZero = splat4(0.0f), sigMax4 = vZero;
            const float *restrict vwIn = a->valueWeight + inputs;
            OAK_POLICY_ROWS(rows, OAK_HIDDEN_CREDIT, policy+inputs*rows, actorCredit, half, vwIn, unit, gSq, signals, vCritic, vActor, vRmsRate, vFloor, vTrack, invE);
            float sigMax = vmaxvq_f32((float32x4_t)sigMax4);
            float dProj = sigMax * oak_sqrt_ub_s(evMax);
            if (__builtin_expect(evMax <= OAK_F32_GUARD_HI && dProj <= OAK_F32_GUARD_HI && a->projBound <= OAK_F32_GUARD_HI, 1)) {
                a->projBound += dProj;
                a->projectionIdle = sigMax == 0.0f;
            } else {
                updateProjAllSlow(a, x, signals);
                __builtin_memset(signals, 0, sizeof a->projectionStep);
                a->projectionIdle = 1u;
            }
        }
    }
    if (prevTuples && (policyStep != 0.0f || valueDelta != 0.0f || qStep != 0.0f)) {
        float dCell = fmaxf(fmaxf(fabsf(valueDelta), fabsf(qStep)), fabsf(policyStep)*cMax) * OAK_F32_ROUND_WIDE;
        float4 lo = policyStep != 0.0f ? acLo * policyStep : splat4(-0.0f);
        float4 hi = policyStep != 0.0f ? (float4){ acHi.x, acHi.y, 0.0f, 0.0f } * policyStep : splat4(-0.0f);
        if (__builtin_expect(dCell <= OAK_F32_GUARD_HI && a->cellBound <= OAK_F32_GUARD_HI, 1)) {
            a->cellBound += dCell;
            OAK_APPLY_CELLS(updateCellRows, a, prevBins, prevCells, valueTuples, policyTuples, valueDelta, lo, hi);
        } else guardedCells(a,prevBins,valueTuples,policyTuples,valueDelta,policyStep,lo,hi);
    }
    float pv = a->previousValue + a->cellVal;
    if (__builtin_expect(a->stepCount > 0u && valueDelta != 0.0f, 1)) {
        const uint16_t *cur = a->cellActive + a->slot * OAK_CELLS;
        uint16x8_t matches = vdupq_n_u16(0u);
        uint32_t stop = obsN + base, i = 0;
        for (; i + 8u <= stop; i += 8u)
            matches = vsubq_u16(matches, vceqq_u16(vld1q_u16(cur + i), vld1q_u16(prevBins + i)));
        if (i < stop) {
            uint16x8_t valid = vcltq_u16((uint16x8_t){0,1,2,3,4,5,6,7}, vdupq_n_u16(stop - i));
            uint16x8_t hit = vceqq_u16(vld1q_u16(cur + i), vld1q_u16(prevBins + i));
            matches = vsubq_u16(matches, vandq_u16(hit, valid));
        }
        uint32_t match = vaddvq_u16(matches);
        float cellMove = valueDelta * (float)match;
        pv += cellMove;
        a->valPrevDot[3] = finiteOrZero(cellMove);
    } else a->valPrevDot[3] = 0.0f;
    a->priorValue = pv;
}

uint32_t oak_stateWords(void) { return (uint32_t)(sizeof(OakAgent) / sizeof(uint32_t)); }

static inline void initPolicyHead(OakAgent *a, float *headRows) {
    uint32_t rows = policyRows(a), action = a->initAction;
    float s = a->initSign * (1.0f / (float)OAK_ACTION_PARAMS);
    if (action == rows && rows < a->actionCount) for (uint32_t d = 0u; d < rows; d++) headRows[d * 4u] = -s;
    else if (action < rows) headRows[action * 4u] = s;
}

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)lane; (void)obs;
    OakAgent *a = (OakAgent *)state;
    uint32_t obsN = env_obs(env), actions = env_actions(env), box = env_box(env);
    __builtin_memset(a, 0, __builtin_offsetof(OakAgent, alignment));
    __builtin_memset(a->cell, 0, (size_t)OAK_CELL_ROWS * cellLayout(box,actions).row * sizeof(float));
    if (box) {
        __builtin_memset(a->alignment, 0, sizeof a->alignment);
        __builtin_memset(a->written, 0, sizeof a->written);
        __builtin_memset(a->known, 0, sizeof a->known);
        if (actions > 1u) {
            __builtin_memset(a->stream, 0, sizeof a->stream);
            __builtin_memset(a->latest, 0, sizeof a->latest);
            __builtin_memset(a->relations, 0, sizeof a->relations);
            __builtin_memset(a->association, 0, sizeof a->association);
            __builtin_memset(a->heads, 0, sizeof a->heads);
            __builtin_memset(a->ends, 0, sizeof a->ends);
            __builtin_memset(a->hazard, 0, sizeof a->hazard);
        }
        a->voteBits = OAK_VOTE_BITS / actions;
        a->voteMask = (1u << a->voteBits) - 1u;
        for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) {
            a->power[j] = 1u;
            for (uint32_t z = 0u; z < OAK_CONTEXT_ORDER(j); z++) a->power[j] *= 0x9E3779B9u;
        }
        __builtin_memset(a->observed, 0, sizeof a->observed);
        __builtin_memset(a->listed, 0, sizeof a->listed);
        a->localSigma = 1.0f;
    }
    if (!box) __builtin_memset(a->exactOwner, 0, sizeof a->exactOwner);
    OakGeometry g = oak_geometry(obsN, actions);
    a->g = g;
    a->tableGrow = oak_exp(g.trackingRate); a->tableShrink = oak_exp(-g.trackingRate);
    for (uint32_t k = 0u; k < OAK_KEYS; k++) a->tableFloor[k] = 1.0f / (float)OAK_DYNA_QUEUE;
    for (uint32_t t = 0u; t <= OAK_TAPS; t++)
        a->qInvCount[t] = oak_rcp_fast_s(1.0f + g.ridgeFloor * (float)(g.tuples + 2u * obsN + t));
    a->hashPower = 1u;
    for (uint32_t o = obsN; o-- > 0u;) { a->hashWeight[o] = a->hashPower; a->hashPower *= OAK_FNV; }
    for (uint32_t i = 0u; i < OAK_TUPLES_MAX; i++)
        a->origin[i] = (i + 1u) * 0x9E3779B9u * a->hashPower * (i < 2u ? 1u : a->hashPower);
    a->observationCount = obsN; a->obsStride = (obsN + 3u) & ~3u; a->actionCount = actions; a->box = box;
    if (g.traceLevels == OAK_TAP_LEVELS) {
        uint32_t width = obsN <= 2u ? obsN : 4u;
        for (uint32_t lv = 0u; lv < OAK_TAP_LEVELS; lv++)
            for (uint32_t j = 0u; j < width; j++)
                a->lagRate[lv*width/4u][lv*width%4u+j] = TRACE_RATE_7[lv];
    }
    a->channelEnd = (vdupq_n_u32(OAK_TUPLES_MAX + OAK_OBSERVATION_LIMIT + 1u + a->obsStride) + (uint32x4_t){0,1,2,3}) * 0x9E3779B9u;
    float4 rates = { TRACE_RATE_2[0], TRACE_RATE_2[1], TRACE_RATE_2[0], TRACE_RATE_2[0] };
    a->rateRatio = rates * oak_rcp4_fast(splat4(2.0f) - rates);
    a->invActions = 1.0f / (float)actions; a->invActionsM1 = actions > 1u ? 1.0f / (float)(actions - 1u) : 0.0f;
    a->boxSigma[0] = OAK_ACTION_SCALE;
    a->boxSigma[1] = oak_rsqrt((float)(actions * OAK_ACTION_PARAMS));
    uint32_t live = g.projected + g.traceLevels * obsN;
    a->liveBlocks4 = (live + 3u) >> 2u;
    uint32_t span = live > g.fanIn ? live - g.fanIn : 0u, maxOff = g.inputs - g.fanIn;
    a->groupOff[0] = 0u;
    uint32_t g1 = (g.projected > g.fanIn ? g.fanIn : (span / 2u)) & ~3u;
    if (OAK_PROJECTION_GROUPS > 2u) a->groupOff[1] = g1 <= maxOff ? g1 : maxOff;
    uint32_t g2 = (span + 3u) & ~3u;
    if (OAK_PROJECTION_GROUPS > 1u) a->groupOff[OAK_PROJECTION_GROUPS - 1u] = g2 <= maxOff ? g2 : maxOff;
    for (uint32_t s = 0u; s < 3u; s++) for (uint32_t grp = 0u; grp < OAK_UNIT_GROUPS; grp++) a->groupEnergy[s][grp] = 1.0f;
    float fanInScale = oak_rsqrt((float)(g.fanIn + 1u)), pMax = 0.0f;
    uint32_t projN = (OAK_UNITS / 2u) * g.fanIn;
    for (uint32_t n = 0u; n < projN; n += 4u) {
        float4 w = normalFrom4(philox4x32(seed, RNG_STREAM_ACT, n, 8u, 0u, 0u), philox4x32(seed, RNG_STREAM_ACT, n, 9u, 0u, 0u)) * fanInScale;
        oak_store4(a->projection + n, w); pMax = fmaxf(pMax, vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(w)));
    }
    a->qTrust = 1.0f;
    a->projBound = pMax; a->projectionIdle = 1u;
    uint32_t hash = seed * 2654435761u + 977u;
    a->initAction = hash % actions;
    a->initSign = ((hash >> 16u) & 1u) == 0u ? 1.0f : -1.0f;
    for (uint32_t h = 1u; h < OAK_HEADS; ++h) a->bankSlot[h] = h - 1u;
    __builtin_memset(a->policyBank[0], 0, sizeof a->policyBank[0]);
    initPolicyHead(a, a->policyBank[0]);
    for (uint32_t h = 0u; h < OAK_HEADS; h++) a->polBound[h] = 1.0f;
    for (uint32_t o = 0u; o < (obsN >> 2u); o++) a->chStat[o].alpha = splat4(g.trackingRate);
    a->tail.alpha = splat4(g.ridgeFloor);
    a->exactHit = 0.0f;
    for (uint32_t grp = 0u; grp < 4u; grp++) a->valGrpAlpha[grp] = g.ridgeFloor;
    for (uint32_t h = 0u; h < OAK_HEADS; h++) a->actorMeta[h].alpha = 1.0f;
}



static inline __attribute__((always_inline)) void exchangePolicy(OakAgent *a, uint32_t next, CellLayout c) {
    uint32_t start = c.choices ? 0u : OAK_CH_CELLS;
    uint32_t stride = c.stride, count = OAK_CELL_ROWS-start;
    float *restrict tab = a->cell + start*c.row;
    uint32_t slot = a->bankSlot[next];
    a->bankSlot[a->learner] = slot;
    float *restrict bank = a->cellPolicyBank[slot] + start*stride;
    int load = a->bankInit[next];
    #pragma clang loop unroll_count(4)
    for (uint32_t i = 0u; i < count; i++, tab += c.row, bank += stride) {
        float *p = tab + c.policy;
        if (c.stride == 1u) {
            float w = p[0];
            p[0] = load ? bank[0] : 0.0f;
            bank[0] = w;
        } else {
            float4 prior = oak_load4(p);
            float4 next = load ? oak_load4(bank) : splat4(0.0f);
            if (c.value == c.policy + 3u) next.w = prior.w;
            oak_store4(bank, prior);
            oak_store4(p, next);
            for (uint32_t j = 4u; j < c.outputs; j++) {
                float *extra = tab + cellPolicy(c, j);
                float w = *extra;
                *extra = load ? bank[j] : 0.0f;
                bank[j] = w;
            }
        }
    }
}

static inline float spread(const Bandit *b) {
    return fmaxf(b->square - b->mean*b->mean,0.0f);
}

static uint32_t allocate(Bandit *stats, uint32_t used, float reward, uint32_t refresh, uint32_t mask,
    uint32_t arms, uint32_t round, uint32_t seed, uint32_t step, uint32_t stream
) {
    Bandit *s = stats+used;
    float rate = 1.0f/(float)++s->visits;
    s->mean = keepFinite(s->mean,s->mean+rate*(reward-s->mean));
    s->square = keepFinite(s->square,s->square+rate*(reward*reward-s->square));
    if (!(round & (round-1u)))
        for (uint32_t h = 0; h < arms; h++)
            if (h != used && (refresh & (1u<<h)) && stats[h].visits >= 2u) stats[h] = (Bandit){0};
    float pooled = 0.0f, weight = 0.0f;
    for (uint32_t h = 0; h < arms; h++) if (mask & (1u<<h)) {
        if (stats[h].visits < 2u) return h;
        pooled += (float)stats[h].visits * spread(stats+h);
        weight += (float)stats[h].visits;
    }
    pooled /= weight;
    float draw[OAK_ARMS];
    _Static_assert(OAK_ARMS == 8u, "");
    for (uint32_t i = 0; i < arms; i += 4u) {
        uint32_t first = stream + i/2u;
        oak_store4(draw+i,normalFrom4(philox4x32(seed,RNG_STREAM_ACT,step,first,0u,0u),
                                     philox4x32(seed,RNG_STREAM_ACT,step,first+1u,0u,0u)));
    }
    uint32_t next = used;
    float best = -INFINITY;
    for (uint32_t h = 0; h < arms; h++) if (mask & (1u<<h)) {
        float n = (float)stats[h].visits;
        float var = (n*spread(stats+h)+pooled)/((n+1.0f)*n);
        float sample = stats[h].mean + draw[h]*(var > 0.0f ? sqrtf(var) : OAK_F32_ULP_STEP);
        if (sample > best) { best = sample; next = h; }
    }
    return next;
}



static __attribute__((noinline, no_stack_protector)) void rotate(OakAgent *a, uint32_t seed, uint32_t step) {
    uint32_t head = a->activeHead;
    float blockMean = a->blockReward / (float)OAK_BLOCK;
    ++a->blockCount;
    a->blockReward = 0.0f;
    a->blockSteps = 0u;
    uint32_t obsN = a->observationCount, obsStride = a->obsStride, actions = a->actionCount;
    __builtin_assume(actions >= 1u && actions <= OAK_POLICY_MAX);
    if (!a->box && obsN > 1u) {
        float strongest = -1.0f;
        for (uint32_t o = 0u; o < obsN; o++) {
            float m = 0.0f, s = 0.0f;
            for (uint32_t d = 0u; d < actions; d++) m += a->control[d * obsStride + o];
            m *= a->invActions;
            for (uint32_t d = 0u; d < actions; d++) s += fabsf(a->control[d * obsStride + o] - m);
            if (s > strongest) { strongest = s; a->self = o; }
        }
    }
    uint32_t arms = a->box ? OAK_HEADS : OAK_ARMS;
    uint32_t tabLive = !a->box && a->exactReady && a->exactHit >= a->g.ridgeFloor;
    uint32_t armMask = a->box ? ((1u << OAK_HEADS) - 1u) : (tabLive ? ((1u << OAK_ARMS) - 1u) : (((1u << OAK_ARMS) - 1u) & ~((1u << (OAK_HEADS + TABLE_PLAN)) | (1u << (OAK_HEADS + TABLE_FRONTIER)))));
    uint32_t refresh = ~((1u << OAK_HEADS)-1u) | (1u << a->learner);
    uint32_t next = allocate(a->returns,head,blockMean,refresh,armMask,arms,a->blockCount,seed,step,4u);
    if (next < OAK_HEADS && next != a->learner) {
        uint32_t count = a->g.inputs + OAK_UNITS, rows = policyRows(a);
        size_t polBytes = (size_t)(rows * count) * sizeof(float);
        traceValues(a, 1);
        __builtin_memset(a->policyTrace, 0, polBytes);
        int loadNext = a->bankInit[next];
        if (!loadNext) {
            __builtin_memset(a->policyBank[next], 0, polBytes);
            initPolicyHead(a, a->policyBank[next]);
        }
        exchangePolicy(a, next, cellLayout(a->box, actions));
        a->bankInit[a->learner] = 1u; a->pTraceBound = 0.0f; a->learner = next;
    }
    a->activeHead = next;
    uint32_t inputs = a->g.inputs;
    uint32_t covered = a->qTried[0], open = a->qOpen[0];
    int scarce = open > OAK_PLAN_BUDGET, full = covered >= OAK_EXACT;
    int local = a->exactHit >= 1.0f - a->g.ridgeFloor;
    int available = covered > open && covered + open <= OAK_PLAN_BUDGET;
    int recombined = a->reuse > 0;
    a->coveredActions = a->box ? a->exactHit >= 1.0f - a->exactHit :
        (available && a->qOpen[1] > a->qTried[1]) || (local && a->qTried[1] > a->qOpen[1]);
    a->transfer = recombined && (full || scarce);
    int compact = a->coveredActions || (a->transfer && (a->exactHit < 1.0f - a->exactHit || covered > open));
    uint32_t count = inputs + (compact ? OAK_UNIT_BLOCK : OAK_UNITS);
    if (a->g.features != count) {
        if (!a->projectionIdle) updateProjAllSlow(a, features(a, prevFSlot(a->fSlot)), a->projectionStep);
        a->projectionIdle = 1u;
        __builtin_memset(a->valueTrace + inputs, 0, sizeof(float) * OAK_UNITS);
        uint32_t rows = policyRows(a);
        __builtin_memset(a->policyTrace + rows * inputs, 0, sizeof(float) * rows * OAK_UNITS);
        __builtin_memset(features(a, a->fSlot) + inputs, 0, sizeof(float) * OAK_UNITS);
        uint32_t k = inputs + OAK_UNIT_BLOCK / 2u, z = inputs + OAK_UNITS / 2u;
        float4 v = oak_load4(a->valueWeight + k);
        oak_store4(a->valueWeight + k, oak_load4(a->valueWeight + z));
        oak_store4(a->valueWeight + z, v);
        for (uint32_t h = 0; h < OAK_HEADS; h++) {
            if (h != a->learner && !a->bankInit[h]) continue;
            float *w = a->policyBank[h];
            for (uint32_t r = 0; r < rows; r++) {
                float *x = w + k * rows + r*4u, *y = w + z * rows + r*4u;
                float4 b = oak_load4(x);
                oak_store4(x, oak_load4(y));
                oak_store4(y, b);
            }
        }
        __builtin_memset(a->projectionStep, 0, sizeof a->projectionStep);
        a->groupEnergy[a->fSlot][0] = 0.0f;
        a->g.features = count;
    }
}

static inline __attribute__((always_inline)) void learnResponse(Response *rows, uint64_t *written, uint32_t cell, uint32_t key, float signal, float invActions, float4 lo, float4 hi) {
    float power = oak_sum4(lo * lo + hi * hi);
    Response *r = rows + cell;
    uint64_t *group = written + (cell >> 6u);
    uint64_t bit = UINT64_C(1) << (cell & 63u);
    if (!(*group & bit) || r->owner != key) {
        *group |= bit;
        *r = (Response){ .owner = key };
    }
    if (!(power > 0.0f && isfinite(power))) return;
    float diff = signal - r->mean;
    float n = r->weight + power;
    if (r->weight > 0.0f) {
        r->mean = keepFinite(r->mean, r->mean + diff * (power * oak_rcp_fast_s(n)));
        r->energy = keepFinite(r->energy, r->energy + power * invActions * diff * diff);
        if (r->energy > 0.0f) {
            float4 step = splat4(OAK_ACTION_SCALE * diff * oak_rsqrt_pos_s(r->energy));
            float4 w0 = oak_load4(r->offset), w1 = oak_load4(r->offset + 4u);
            oak_store4(r->offset, oak_keepFinite4(w0, w0 + step * lo));
            oak_store4(r->offset + 4u, oak_keepFinite4(w1, w1 + step * hi));
        }
    } else r->mean = signal;
    r->weight = keepFinite(r->weight, n);
}

static inline int responseHit(const Response *rows, const uint64_t *used, uint32_t index, uint32_t key) {
    return (used[index >> 6u] & (UINT64_C(1) << (index & 63u))) && rows[index].owner == key;
}

static inline uint32_t preciseKey(const OakAgent *a, const float *obs) {
    uint32x4_t bins = vdupq_n_u32(0);
    uint32_t n = a->observationCount, i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t w = vreinterpretq_u32_f32(vld1q_f32(obs + i));
        w = vmulq_n_u32(veorq_u32(w, vshrq_n_u32(w, 16)), 0x85ebca6bu);
        bins = vmlaq_u32(bins, veorq_u32(w, vshrq_n_u32(w, 13)), vld1q_u32(a->hashWeight + i));
    }
    uint32_t key = a->hashPower + vaddvq_u32(bins);
    for (; i < n; i++) {
        uint32_t w;
        __builtin_memcpy(&w, obs + i, sizeof w);
        w ^= w >> 16u; w *= 0x85EBCA6Bu; w ^= w >> 13u;
        key += w * a->hashWeight[i];
    }
    return key;
}

static inline void unpackVotes(const OakAgent *a, uint32_t bits, float *counts) {
    for (uint32_t i = 0; i < a->actionCount; i++, bits >>= a->voteBits)
        counts[i] = (float)(bits & a->voteMask);
}

static inline uint32_t recentContext(const OakAgent *a, uint32_t j) {
    _Static_assert(OAK_CONTEXT_SPAN < OAK_DELAY_LINE, "");
    uint32_t tail = (a->contextAt - OAK_CONTEXT_ORDER(j)) & (OAK_DELAY_LINE - 1u);
    return addressHash(a->prefix - a->power[j] * a->pastState[tail]);
}

static inline uint32_t contextBase(uint32_t key) {
    return (key >> (32u - (uint32_t)__builtin_ctz(OAK_CONTEXT_BINS / OAK_CONTEXT_WAYS))) * OAK_CONTEXT_WAYS;
}

static inline void fetchDirections(OakAgent *a) {
    for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) {
        uint32_t tag = recentContext(a, j);
        uint32_t home = contextBase(tag);
        a->contextTag[j] = tag;
        a->contextCell[j] = home;
        __builtin_prefetch(&a->context[j][home], 0, 3);
    }
}

static inline void locateDirections(OakAgent *a, uint32_t j) {
    uint32_t base = a->contextCell[j], key = a->contextTag[j];
    const Votes *v = &a->context[j][base];
    uint32x4_t packed;
    __builtin_memcpy(&packed, v, sizeof packed);
    uint32x4_t owner = vshrq_n_u32(packed, OAK_VOTE_BITS);
    uint32x4_t tags = vandq_u32(owner, vdupq_n_u32(OAK_EXTENDED - 1u));
    uint32x4_t live = vtstq_u32(packed,packed);
    uint32x4_t same = vandq_u32(live,vceqq_u32(tags,vdupq_n_u32(key & (OAK_EXTENDED - 1u))));
    uint32x4_t bit = {1u,2u,4u,8u};
    uint32_t match = vaddvq_u32(vandq_u32(same,bit)), slot;
    if (match) slot = __builtin_ctz(match);
    else {
        uint32x4_t raw = vandq_u32(packed, vdupq_n_u32(OAK_VOTE_ROWS - 1u));
        uint32x4_t score = vdupq_n_u32(0u), mask = vdupq_n_u32(a->voteMask);
        for (uint32_t k = 0u; k < a->actionCount; k++) {
            uint32x4_t weight = vandq_u32(raw,mask);
            score += weight;
            raw = vshlq_u32(raw,vdupq_n_s32(-(int32_t)a->voteBits));
        }
        score |= vcgeq_u32(owner, vdupq_n_u32(OAK_EXTENDED));
        uint32x4_t tied = vceqq_u32(score, vdupq_n_u32(vminvq_u32(score)));
        slot = __builtin_ctz(vaddvq_u32(vandq_u32(tied,bit)));
    }
    if (match && (v[slot].owner & OAK_EXTENDED) && a->wide[j][v[slot].count].owner != key) match = 0u;
    a->contextCell[j] = base + slot;
    a->contextFound[j] = match;
}

static inline void lookupDirections(OakAgent *a) {
    for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) locateDirections(a, j);
    a->contextReady = 1u;
}

static __attribute__((noinline, no_stack_protector)) void recoverDirections(OakAgent *a) {
    if (__builtin_expect(a->traffic == 0.0f, 0)) {
        __builtin_memset(a->context, 0, sizeof a->context);
        __builtin_memset(a->confidence, 0, sizeof a->confidence);
        __builtin_memset(a->continuation, 0, sizeof a->continuation);
    }
    fetchDirections(a);
    lookupDirections(a);
}

static inline int countDirection(OakAgent *a, uint32_t j, uint32_t chosen) {
    uint32_t key = a->contextTag[j], index = a->contextCell[j];
    Votes *c = &a->context[j][index];
    if (!a->contextFound[j]) *c = (Votes){.owner = key & (OAK_EXTENDED - 1u)};
    if (!(c->owner & OAK_EXTENDED)) {
        uint32_t shift = chosen * a->voteBits;
        uint32_t hits = (c->count >> shift) & a->voteMask;
        if (hits != a->voteMask) {
            c->count += 1u << shift;
            return hits == 0u;
        }
        uint16_t index = (uint16_t)a->nextWide[j]++;
        VoteTotal *v = &a->wide[j][index];
        v->owner = key;
        unpackVotes(a, c->count, v->count);
        c->count = index;
        c->owner |= OAK_EXTENDED;
    }
    VoteTotal *v = &a->wide[j][c->count];
    int novel = v->count[chosen] == 0.0f;
    v->count[chosen] += 1.0f;
    return novel;
}

static inline uint32_t evidenceOrder(float n) {
    return 31u - (uint32_t)__builtin_clz((uint32_t)n + 1u);
}

static inline void updateOdds(Confidence *v, float prob, int chosen) {
    float gradient = (float)chosen - prob;
    v->energy += prob * (1.0f - prob);
    v->gain += gradient / (v->energy + (float)OAK_CONTEXT_LEVELS);
}

static inline void linkSequence(OakAgent *a, uint32_t chosen) {
    Assessment *w = &a->correction;
    uint32_t i = (a->stepCount - 1u) & (OAK_HIST - 1u);
    uint32_t key = a->contextReady ? a->contextTag[0u] : recentContext(a, 0u);
    a->stream[i] = (key & ~OAK_CHAIN_MASK) | (chosen + 1u);
    a->latest[key & (OAK_HIST - 1u)] = (uint16_t)i;
    if (w->run && chosen != UINT32_MAX)
        updateOdds(a->continuation + w->index, w->posterior[w->suggested], w->suggested == chosen);
    if (w->suggested != chosen) w->run = 0;
}

static inline void matchSequence(OakAgent *a) {
    Assessment *w = &a->correction;
    uint32_t slot = a->stepCount & (OAK_HIST - 1u);
    uint32_t key = a->contextTag[0u], mask = key & ~OAK_CHAIN_MASK;
    uint32_t index = (slot - w->distance) & (OAK_HIST - 1u);
    if (!w->run || (a->stream[index] & ~OAK_CHAIN_MASK) != mask) {
        w->run = 0;
        index = a->latest[key & (OAK_HIST - 1u)];
        if ((a->stream[index] & ~OAK_CHAIN_MASK) != mask) return;
        w->distance = (slot - index - 1u) & (OAK_HIST - 1u);
        w->distance++;
    }
    w->suggested = (a->stream[index] & OAK_CHAIN_MASK) - 1u;
    if (w->suggested >= a->actionCount) { w->run = 0; return; }
    w->run++;
    w->index = (w->orders * (OAK_HIST_BITS + 1u) + evidenceOrder(w->distance)) * OAK_CALIBRATION_BITS + evidenceOrder(w->run);
    w->vote[w->suggested] += a->continuation[w->index].gain;
}

static inline void scoreProbabilities(OakAgent *a, uint32_t chosen) {
    Assessment *w = &a->correction;
    for (uint32_t j = 0; j < w->orders; j++) {
        Confidence *p = a->confidence[j];
        for (uint32_t i = 0; i < a->actionCount; i++) {
            updateOdds(p + w->position[j][i], w->posterior[i], i == chosen);
        }
    }
}

static inline void compareOdds(OakAgent *a, const float *count, uint32_t used, float total) {
    Assessment *w = &a->correction;
    uint32_t k = w->orders++;
    uint32_t common = (evidenceOrder(total) * OAK_POLICY_MAX + used - 1u) * OAK_CALIBRATION_BITS;
    for (uint32_t i = 0u; i < a->actionCount; i++) {
        uint32_t index = common + evidenceOrder(count[i]);
        w->position[k][i] = index;
        w->vote[i] += a->confidence[k][index].gain;
    }
}

static inline void resolveOdds(OakAgent *a, float *ctrl) {
    Assessment *w = &a->correction;
    float peak = w->vote[0], total = 0.0f;
    for (uint32_t i = 1; i < a->actionCount; i++) peak = fmaxf(peak, w->vote[i]);
    for (uint32_t i = 0; i < a->actionCount; i++) {
        float v = ctrl[i] * oak_exp(w->vote[i] - peak);
        w->posterior[i] = v;
        total += v;
    }
    float inv = 1.0f / total;
    for (uint32_t i = 0; i < a->actionCount; i++) {
        w->posterior[i] *= inv;
        ctrl[i] = w->posterior[i] - a->invActions;
    }
}

static inline void readDirections(OakAgent *a, uint32_t j, float *ctrl) {
    uint32_t index = a->contextCell[j];
    const Votes *c = &a->context[j][index];
    if (!a->contextFound[j]) return;
    float count[OAK_POLICY_MAX];
    if (c->owner & OAK_EXTENDED) {
        const VoteTotal *v = &a->wide[j][c->count];
        for (uint32_t i = 0; i < a->actionCount; i++) count[i] = v->count[i];
    } else unpackVotes(a, c->count, count);
    float total = 0.0f;
    uint32_t used = 0u;
    for (uint32_t i = 0; i < a->actionCount; i++) {
        total += count[i];
        used += count[i] > 0.0f;
    }
    compareOdds(a, count, used, total);
    float discount = 0.5f;
    float strength = 1.0f;
    float back = (float)used * discount;
    float inv = 1.0f / (total + strength);
    for (uint32_t i = 0; i < a->actionCount; i++)
        ctrl[i] = (count[i] - (count[i] > 0.0f ? discount : 0.0f) + (strength + back) * ctrl[i]) * inv;
}

static inline uint32_t relationSlot(uint32_t key) {
    return addressHash(key) & (OAK_SLOTS - 1u);
}

static inline int salient(const OakAgent *a, uint32_t key) {
    const Landmark *v = a->heads + (key & (OAK_HIST - 1u));
    return v->key == key && v->changes * (float)OAK_TAP_LEVELS > v->visits + 1.0f;
}

static inline void updateRelation(OakAgent *a) {
    Retrieval *r = &a->recall;
    uint32_t scope = r->recent[0].scope;
    Relation *x = a->relations + relationSlot(scope);
    if (r->matched) {
        uint32_t k = 0;
        while (k < x->size && x->name[k] != r->head) k++;
        uint32_t h = r->phase & (OAK_HIST - 1u);
        a->hazard[h].hits += k < x->size;
        a->hazard[h].visits += 1.0f;
        if (k < x->size) {
            Order *v = a->association + (r->query & (OAK_SLOTS - 1u));
            if (v->owner != r->query) *v = (Order){.owner = r->query};
            v->correct[k] += 1.0f;
        }
    }
    if (r->steps < OAK_HEAD_ORDER || !salient(a, r->head)) return;
    uint32_t i = 0;
    while (i < OAK_SPAN && r->recent[i].scope == scope && r->recent[i].phase != r->site) i++;
    if (i == OAK_SPAN || r->recent[i].scope != scope || r->recent[i].start == r->head) return;
    uint32_t j = 0;
    const Passage *left = r->recent + i + 1u;
    while (j < i && i + j + 1u < OAK_SPAN && left[j].start == r->recent[j].start) j++;
    if (j == i || i + j + 1u == OAK_SPAN || left[j].scope != scope) return;
    if (x->key != scope) *x = (Relation){.key = scope};
    x->cue[0] = r->recent[j].start;
    x->cue[1] = left[j].start;
    x->effect[0] = r->head;
    x->effect[1] = r->recent[i].start;
    Relation next = *x;
    next.size = 0;
    uint32_t end = i, paired = 0u;
    while (i + 1u < OAK_SPAN && r->recent[i + 1u].scope == scope) i++;
    for (; i > end && next.size < OAK_JOURNEY; i--) {
        Passage p = r->recent[i];
        for (uint32_t j = i; !paired && --j > end;) paired |= r->recent[j].start == p.start;
        if (p.path) {
            next.name[next.size] = p.start;
            next.path[next.size++] = p.path;
        }
    }
    if (paired) *x = next;
}

static inline void retrieveRelation(OakAgent *a) {
    Retrieval *r = &a->recall;
    uint32_t scope = r->recent[0].scope;
    const Relation *x = a->relations + relationSlot(scope);
    if (x->key != scope || !x->size) return;
    for (uint32_t i = 0; i < r->arrivals; i++) {
        Passage p = r->recent[i];
        if (p.scope != scope) return;
        uint32_t anchor = 0;
        while (anchor < x->size && x->name[anchor] != p.start) anchor++;
        if (anchor == x->size) continue;
        uint32_t j = anchor + 1u;
        while (j < x->size && x->name[j] != p.start) j++;
        if (j < x->size) continue;
        uint32_t h = r->phase & (OAK_HIST - 1u);
        r->probability = (a->hazard[h].hits + 0.5f) / (a->hazard[h].visits + 1.0f);
        for (++i; i < r->arrivals; i++) {
            if (r->recent[i].scope != scope) break;
            uint32_t cue = r->recent[i].start;
            if (cue != x->cue[0] && cue != x->cue[1]) continue;
            uint32_t state = x->effect[cue == x->cue[1]];
            r->query = addressHash(state * OAK_FNV + anchor);
            r->matched = 1u;
            const Order *v = a->association + (r->query & (OAK_SLOTS - 1u));
            if (v->owner != r->query) return;
            float valid = 0.0f, highest = 0.0f;
            for (uint32_t k = 0u; k < x->size; k++) {
                float hits = v->correct[k];
                if (!hits || !salient(a, x->name[k])) continue;
                valid += hits;
                if (hits > highest) {
                    r->prediction = x->path[k];
                    highest = hits;
                }
            }
            r->importance = highest / (1.0f + valid - highest);
            return;
        }
        return;
    }
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void closeRoute(OakAgent *a) {
    Retrieval *r = &a->recall;
    uint32_t key = addressHash(a->segment), index = key & (OAK_HIST - 1u);
    Landmark *start = a->heads + (r->head & (OAK_HIST - 1u));
    int known = start->key == r->head && start->visits > 0.0f;
    int novel = a->ends[index] != key;
    int complete = r->steps >= OAK_HEAD_ORDER;
    int branch = r->familiar && known && novel && complete && r->path;
    if (!known) *start = (Landmark){.key = r->head};
    a->ends[index] = key;
    start->visits += 1.0f;
    start->changes += (float)branch;
    updateRelation(a);
    uint32_t scope = r->recent[0].scope, suffix = a->contextTag[OAK_SCOPE_LEVEL];
    const Relation *x = a->relations + relationSlot(suffix);
    if (r->steps >= OAK_CONTEXT_SPAN + OAK_CHAIN_ACTIONS && (novel || (x->key == suffix && x->size))) scope = suffix;
    __builtin_memmove(r->recent + 1u, r->recent, (OAK_SPAN - 1u) * sizeof(Passage));
    r->recent[0] = (Passage){r->head, r->path, scope, r->site};
    if (r->arrivals < OAK_JOURNEY) r->arrivals++;
    r->matched = r->path = r->steps = r->head = 0u;
    r->importance = 0.0f;
    r->phase = a->contextTag[OAK_CONTEXT_LEVELS - 1u];
    uint32_t h = r->phase & (OAK_HIST - 1u);
    r->familiar = a->hazard[h].owner == r->phase;
    if (!r->familiar) {
        a->hazard[h].owner = r->phase;
        a->hazard[h].hits = a->hazard[h].visits = 0.0f;
    }
    r->site = a->contextTag[OAK_SITE_LEVEL];
    retrieveRelation(a);
}

static inline void followRoute(OakAgent *a, uint32_t chosen) {
    Retrieval *r = &a->recall;
    if (r->steps < OAK_CHAIN_ACTIONS && chosen != UINT32_MAX)
        r->path |= (chosen + 1u) << (r->steps * OAK_CHAIN_BITS);
    r->steps++;
}

static inline void useRoutes(OakAgent *a, float *ctrl) {
    Retrieval *r = &a->recall;
    if (r->importance <= 0.0f || r->steps >= OAK_CHAIN_ACTIONS) return;
    uint32_t width = r->steps * OAK_CHAIN_BITS;
    if ((r->prediction & ((1u << width) - 1u)) != r->path) return;
    uint32_t predicted = ((r->prediction >> width) & OAK_CHAIN_MASK) - 1u;
    if (predicted >= a->actionCount) return;
    ctrl[predicted] += r->importance * r->probability / (1.0f + r->importance * (1.0f - r->probability));
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void reinforceDirections(OakAgent *a, Response *detail, float4 gx, float4 gy, float4 low, float4 high, int reliable) {
    float h[OAK_CELL_STRIDE];
    oak_store4(h, gx);
    oak_store4(h + 4u, gy);
    float delta[OAK_CELL_STRIDE];
    oak_store4(delta, low);
    oak_store4(delta + 4u, high);
    uint32_t best = 0u;
    if (reliable) for (uint32_t i = 1; i < a->actionCount; i++)
        if (h[i] > h[best] || (h[i] == h[best] && delta[i] > delta[best])) best = i;
    uint32_t bin;
    __builtin_memcpy(&bin, &a->reward, sizeof bin);
    bin >>= OAK_PAYOFF_SHIFT;
    Alignment *m = a->alignment + (bin & (OAK_PAYOFF_ROWS - 1u));
    uint32_t chosen = reliable ? best : UINT32_MAX;
    if (reliable && h[best] > (float)a->actionCount) {
        if (m->key != bin) *m = (Alignment){.key = bin};
        double x = (double)a->reward, y = (double)a->actionSignal[best];
        double dx = x - m->reward, dy = y - m->mean;
        double step = 1.0 / ++m->visits;
        m->reward += dx * step;
        m->mean += dy * step;
        m->scatter += dx * (x - m->reward);
        m->cross += dx * (y - m->mean);
        m->variance += dy * (y - m->mean);
    } else if (m->key == bin && m->visits > a->actionCount) {
        double slope = m->scatter > 0.0 ? m->cross / m->scatter : 0.0;
        float prediction = (float)(m->mean + slope * ((double)a->reward - m->reward));
        float min = INFINITY, next = INFINITY;
        uint32_t at = 0;
        for (uint32_t i = 0; i < a->actionCount; i++) {
            float e = fabsf(a->actionSignal[i] - prediction);
            if (e < min) { next = min; min = e; at = i; }
            else next = fminf(next, e);
        }
        float gap = next - min;
        if ((double)gap * (double)gap * m->visits > m->variance - m->cross * slope) chosen = at;
    }
    linkSequence(a, chosen);
    if (chosen == UINT32_MAX) { followRoute(a, UINT32_MAX); return; }
    best = chosen;
    if (!a->contextReady) recoverDirections(a);
    detail->energy += 1.0f;
    detail->offset[best] += 1.0f;
    scoreProbabilities(a, best);
    followRoute(a, best);
    if (detail->energy > a->traffic) {
        a->traffic = detail->energy;
        a->junction = detail->owner;
    }
    for (uint32_t j = OAK_CONTEXT_LEVELS; j; j--) if (!countDirection(a, j - 1u, best)) break;
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void learnTransition(OakAgent *a, uint32_t key, uint32x4_t n, float4 lo, float4 hi) {
    uint32_t previous = a->previousPrecise;
    uint32_t tag = a->actionCount > 1u ? key : (__builtin_rotateleft32(a->previousPreciseKey * 0x9E3779B9u, 13) ^ key);
    uint32_t ix = tableCell(tag, OAK_HIST_BITS);
    __builtin_prefetch(a->transition + ix, 0, 3);
    Transition *r = &a->pending;
    if (a->stepCount > 1u) {
        uint32_t last = a->transitionIndex;
        a->transition[last] = *r;
        uint64_t m = UINT64_C(1) << (last & 63u);
        a->observed[last >> 6u] |= m;
    }
    a->transitionIndex = ix;
    float4 act0 = select4((lane4)vcltq_u32((uint32x4_t){0, 1, 2, 3}, n), oak_load4(a->actionSignal), splat4(0.0f));
    float4 act1 = select4((lane4)vcltq_u32((uint32x4_t){4, 5, 6, 7}, n), oak_load4(a->actionSignal + 4u), splat4(0.0f));
    float4 gx = splat4(0.0f), gy = gx, low = gx, high = gx;
    if (!(a->observed[ix >> 6u] & (UINT64_C(1) << (ix & 63u))) || a->transition[ix].key != tag) {
        *r = (Transition){ .key = tag };
    } else {
        *r = a->transition[ix];
        float4 v0 = oak_load4(r->tangent), v1 = (float4){r->tangent[4], r->tangent[5], 0.0f, 0.0f};
        float4 step0 = act0 - oak_load4(r->act), step1 = act1 - (float4){r->act[4], r->act[5], 0.0f, 0.0f};
        if (a->actionCount > 1u) {
            float4 diff = splat4(a->reward - r->last);
            float4 zero = splat4(0.0f);
            low = diff * step0;
            high = diff * step1;
            v0 += (float4)vcvtq_f32_s32((int32x4_t)(low < zero) - (int32x4_t)(low > zero));
            v1 += (float4)vcvtq_f32_s32((int32x4_t)(high < zero) - (int32x4_t)(high > zero));
            gx = v0;
            gy = v1;
        } else {
            float dd = oak_sum4(step0 * step0 + step1 * step1);
            float scale = a->sampleNoise;
            float error = (a->reward - r->last) - oak_sum4(v0 * step0 + v1 * step1);
            float sensitivity = dd > 0.0f ? oak_rcp_fast_s(dd) : 0.0f;
            float4 gainDirect = splat4(finiteOrZero(error * sensitivity));
            v0 = oak_keepFinite4(v0, v0 + gainDirect * step0);
            v1 = oak_keepFinite4(v1, v1 + gainDirect * step1);
            float4 weight = splat4(scale * scale);
            gx = (splat4(1.0f) - act0 * act0) * v0 * weight;
            gy = (splat4(1.0f) - act1 * act1) * v1 * weight;
        }
        oak_store4(r->tangent, v0); r->tangent[4] = v1.x; r->tangent[5] = v1.y;
    }
    r->last = a->reward;
    oak_store4(r->act, act0); r->act[4] = act1.x; r->act[5] = act1.y;
    Response *detail = a->detail + previous;
    if (!responseHit(a->detail, a->known, previous, a->previousPreciseKey)) {
        a->known[previous >> 6u] |= UINT64_C(1) << (previous & 63u);
        *detail = (Response){ .owner = a->previousPreciseKey };
    }
    if (!a->direct) {
        float4 gain = splat4(oak_rcp_fast_s(a->localSigma));
        float4 dx = lo * gain, dy = hi * gain;
        detail->weight = keepFinite(detail->weight, detail->weight + oak_sum4(dx * dx + dy * dy));
    }
    float sq = oak_sum4(gx * gx + gy * gy);
    if (a->actionCount > 1u) {
        reinforceDirections(a, detail, gx, gy, low, high, sq > 0.0f && isfinite(sq));
        return;
    }
    detail->energy = keepFinite(detail->energy, detail->energy + sq * a->invActions);
    if (detail->energy > 0.0f) {
        float4 step = splat4(OAK_ACTION_SCALE * oak_rsqrt_pos_s(detail->energy));
        float4 v = oak_load4(detail->offset);
        oak_store4(detail->offset, oak_keepFinite4(v, v + gx * step));
    }
    if (!(sq > 0.0f) || !isfinite(sq)) return;
    uint32_t k = a->sequenceCell;
    Correction *t = a->sequence + k;
    uint64_t mask = UINT64_C(1) << (k & 63u);
    uint64_t *active = a->listed + (k >> 6u);
    if (!(*active & mask) || t->owner != a->priorSequence) {
        *active |= mask;
        *t = (Correction){ .owner = a->priorSequence };
    }
    t->energy = keepFinite(t->energy, t->energy + sq);
    t->sum = keepFinite(t->sum, t->sum + gx.x);
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void combineDirections(OakAgent *a, float *ctrl, const Response *r, float evidence) {
    __builtin_memset(a->correction.vote, 0, sizeof a->correction.vote);
    lookupDirections(a);
    float w = 1.0f / ((float)a->actionCount + evidence);
    for (uint32_t i = 0; i < a->actionCount; i++) ctrl[i] = (r->offset[i] + 1.0f) * w;
    for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) readDirections(a, j, ctrl);
    matchSequence(a);
    useRoutes(a, ctrl);
    resolveOdds(a, ctrl);
    float certainty = evidence / (1.0f + evidence);
    for (uint32_t i = 0; i < a->actionCount; i++)
        a->actionSignal[i] = ctrl[i] = ctrl[i] * certainty;
}

static inline void evaluateState(OakAgent *a, const float *obs, int local) {
    if (local) {
        evaluateTail(a, a->g, a->learner, a->actionCount, 0.0f, a->priorValue, splat4(0.0f), splat4(0.0f), tdScaleActive(a, a->learner));
    } else {
        if (a->stepCount) a->fSlot = a->fSlot == 2u ? 0u : a->fSlot + 1u;
        perceive(a, obs);
        evaluate(a);
        if (a->histValid[a->slot]) {
            uint32_t cell = a->qCell[a->slot * OAK_KEYS + 1u];
            if (__builtin_expect(firstUse(a->activeHistory, cell), 0)) {
                __builtin_memset(a->histTable + cell, 0, sizeof *a->histTable);
            }
        }
    }
}

static __attribute__((noinline, no_stack_protector, preserve_none)) int applyResponse(OakAgent *a, const float *obs, float *ctrl) {
    uint32_t key = preciseKey(a, obs);
    uint32_t cell = tableCell(key, OAK_EXACT_BITS);
    __builtin_prefetch(a->detail + cell, 0, 3);
    uint32_t seq = 0u, leafIndex = 0u;
    if (a->actionCount == 1u) {
        uint32_t slot = a->stepCount % OAK_TAP_LEVELS;
        uint32_t power = 1u;
        for (uint32_t j = 0; j < OAK_TAP_LEVELS; j++) power *= 0x9E3779B9u;
        seq = key + a->priorSequence * 0x9E3779B9u - power * a->trail[slot];
        a->trail[slot] = key;
        leafIndex = tableCell(seq, OAK_HIST_BITS);
        __builtin_prefetch(a->sequence + leafIndex, 0, 3);
    }
    uint32x4_t n = vdupq_n_u32(a->actionCount);
    float4 lo = select4((lane4)vcltq_u32((uint32x4_t){0, 1, 2, 3}, n), oak_load4(a->actorCredit), splat4(0.0f));
    float4 hi = select4((lane4)vcltq_u32((uint32x4_t){4, 5, 6, 7}, n), oak_load4(a->actorCredit + 4u), splat4(0.0f));
    if (a->stepCount) learnTransition(a, key, n, lo, hi);
    if (a->actionCount > 1u) {
        if (key == a->junction && a->traffic > 0.0f) {
            if (!a->contextReady) recoverDirections(a);
            closeRoute(a);
            a->segment = 0u;
        } else {
            a->segment = a->segment * OAK_FNV + key;
            if (a->recall.steps <= OAK_HEAD_ORDER) a->recall.head = addressHash(a->segment);
        }
        uint32_t next = a->stepCount & (OAK_DELAY_LINE - 1u);
        a->prefix = key + a->prefix * 0x9E3779B9u;
        a->contextAt = next;
        a->contextReady = 0u;
        a->pastState[next] = a->prefix;
    }
    a->priorSequence = seq;
    a->sequenceCell = leafIndex;
    a->previousPrecise = cell;
    a->previousPreciseKey = key;
    const Response *detail = a->detail + cell;
    int observed = responseHit(a->detail, a->known, cell, key);
    int direct = a->actionCount > 1u && observed && detail->energy > 0.0f;
    if (direct) fetchDirections(a);
    evaluateState(a, obs, direct && a->direct);
    if (!a->direct && a->stepCount) {
        learnResponse(a->response, a->written, a->priorResponse, a->priorKey, a->td, a->invActions, lo, hi);
    }
    a->correction.orders = 0u;
    if (direct) {
        combineDirections(a, ctrl, detail, detail->energy);
        return 1;
    }
    a->correction.run = 0u;
    a->priorResponse = a->responseCell;
    a->priorKey = a->responseKey;
    int hit = responseHit(a->response, a->written, a->responseCell, a->responseKey);
    a->exactHit = keepFinite(a->exactHit, a->exactHit + a->g.trackingRate * ((float)hit - a->exactHit));
    if (hit) {
        const Response *r = a->response + a->responseCell;
        for (uint32_t d = 0; d < OAK_CELL_STRIDE; d += 4u) {
            float4 m = oak_load4(a->logit + d);
            oak_store4(a->logit + d, oak_keepFinite4(m, m + oak_load4(r->offset + d)));
        }
    }
    a->localSigma = 1.0f;
    if (observed) {
        const Response *r = detail;
        float effort = 1.0f + r->weight * a->invActions;
        a->localSigma = oak_rsqrt_pos_s(effort);
        float4 prior = splat4(oak_rcp_fast_s(effort));
        float4 global = (splat4(2.0f) - prior) * prior;
        for (uint32_t d = 0; d < OAK_CELL_STRIDE; d += 4u) {
            float4 m = oak_load4(a->logit + d);
            float4 pred = global * m;
            if (a->actionCount == 1u) pred += (splat4(1.0f)-prior)*oak_load4(r->offset+d);
            oak_store4(a->logit + d, oak_keepFinite4(m, pred));
        }
    }
    if (a->actionCount > 1u) return 0;
    const Correction *t = a->sequence + leafIndex;
    if ((a->listed[leafIndex >> 6u] & (UINT64_C(1) << (leafIndex & 63u))) && t->owner == seq) {
        float evidence = t->sum * t->sum;
        float agreement = evidence > 0.0f ? evidence * oak_rcp_fast_s(evidence + t->energy) : 0.0f;
        float gain = t->energy > 0.0f ? agreement * OAK_ACTION_SCALE * oak_rsqrt_pos_s(t->energy * a->invActions) : 0.0f;
        a->logit[0] = keepFinite(a->logit[0], fmaf(gain, t->sum, a->logit[0]));
    }
    return 0;
}

static inline int resolveState(const OakAgent *a) {
    uint32_t support = a->qTried[0], k = a->slot * OAK_KEYS;
    return a->exactReady && support && !a->qOpen[0] && support < OAK_EXACT &&
        a->exactHit >= 1.0f - a->g.ridgeFloor && a->stepCount - a->lastMismatch > a->lastMismatch &&
        a->stepCount >= support * OAK_DYNA_QUEUE &&
        !knownUntried(&a->exactTable[a->qCell[k]].h, a->qTag[k], a->actionCount);
}

static inline int applyChoice(OakAgent *a, const float *obs) {
    if (a->direct) {
        uint32_t key = preciseKey(a, obs) - a->hashPower + a->origin[0];
        a->qTag[a->slot * OAK_KEYS] = key;
        a->qCell[a->slot * OAK_KEYS] = tableCell(key, OAK_EXACT_BITS);
        a->histValid[a->slot] = 0u;
        a->tapKey = a->tapCount[a->slot] = 0u;
    } else evaluateState(a, obs, 0);
    if (!a->stepCount) return 0;
    uint32_t o = a->reuseIndex;
    a->reuseIndex = o + 1u < a->observationCount ? o + 1u : 0u;
    uint32_t value;
    __builtin_memcpy(&value, obs + o, sizeof value);
    if (a->lastValue[o] != value) {
        uint32_t cell = o * OAK_CH_BINS + addressHash(value) % OAK_CH_BINS;
        a->reuse += a->component[cell] == ~value ? 1 : -1;
        a->component[cell] = ~value;
        a->lastValue[o] = value;
    }
    learnTablesFast(a);
    int direct = resolveState(a);
    if (a->direct) evaluateState(a, obs, direct);
    return direct;
}

__attribute__((noinline)) void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step, const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane; (void)env; (void)done;
    OakAgent *a = (OakAgent *)state;
    a->blockReward += finiteOrZero(reward);
    if (++a->blockSteps == OAK_BLOCK) rotate(a, seed, step);
    a->reward = reward; a->stepCount = step; a->slot = step & 1u;
    a->prevInvStep = a->invStep; a->invStep = step < OAK_FEATURE_TIMESCALE ? INV_VISITS[step + 1u] : 1.0f / ((float)step + 1.0f);
    int direct = a->box ? applyResponse(a, obs, ctrl) : applyChoice(a, obs);
    if (!a->direct) learn(a);
    else if (!direct) {
        traceValues(a, 1);
        a->priorValue = a->previousValue + a->cellVal;
        __builtin_memset(a->policyTrace, 0, sizeof a->policyTrace);
        a->pTraceBound = 0.0f;
        a->projectionIdle = 1u;
    } else a->priorValue = 0.0f;
    if (!direct || !a->box) sampleAction(a, seed, step, ctrl, direct);
    a->direct = direct;
    a->stepCount = step + 1u;
}

#define OAK_FORK_ACTIVE
static inline int oakForkActive(uint32_t *dst, const uint32_t *src) {
    const OakAgent *a = (const OakAgent *)src;
    OakAgent *b = (OakAgent *)dst;
    if (a->box && a->actionCount > 3u && a->blockSteps + 1u < OAK_BLOCK) {
        __builtin_memcpy(b, a, __builtin_offsetof(OakAgent, policyBank));
        uint32_t index;
        uint64_t group;
        if (!a->direct) {
            __builtin_memcpy(b->policyBank[a->learner], a->policyBank[a->learner], sizeof a->policyBank[0]);
            __builtin_memcpy(b->cell, a->cell, OAK_CH_CELLS * sizeof(float));
            const uint16_t *active = a->cellActive + a->slot * OAK_CELLS + a->observationCount;
            CellLayout layout = cellLayout(a->box, a->actionCount);
            for (uint32_t i = 0; i < a->g.tuples; i++) {
                uint32_t first = active[i] * layout.row;
                __builtin_memcpy(b->cell + first, a->cell + first, layout.row * sizeof(float));
            }
            index = a->priorResponse;
            group = a->written[index >> 6u];
            b->written[index >> 6u] = group;
            if (group & (UINT64_C(1) << (index & 63u))) b->response[index] = a->response[index];
        }
        index = a->previousPrecise;
        group = a->known[index >> 6u];
        b->known[index >> 6u] = group;
        if (group & (UINT64_C(1) << (index & 63u))) b->detail[index] = a->detail[index];
        if (a->traffic > 0.0f) for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) {
            index = a->contextReady ? a->contextCell[j] : contextBase(recentContext(a, j));
            uint32_t limit = index + (a->contextReady ? 1u : OAK_CONTEXT_WAYS);
            for (; index < limit; index++) {
                b->context[j][index] = a->context[j][index];
                uint16_t row = (a->context[j][index].owner & OAK_EXTENDED) ? a->context[j][index].count : (uint16_t)a->nextWide[j];
                __builtin_memcpy(&b->wide[j][row], &a->wide[j][row], sizeof(VoteTotal));
            }
        }
        index = relationSlot(a->recall.recent[0].scope);
        b->relations[index] = a->relations[index];
        if (a->recall.matched) {
            index = a->recall.query & (OAK_SLOTS - 1u);
            b->association[index] = a->association[index];
            index = a->recall.phase & (OAK_HIST - 1u);
            b->hazard[index] = a->hazard[index];
        }
        index = a->recall.head & (OAK_HIST - 1u);
        b->heads[index] = a->heads[index];
        index = addressHash(a->segment) & (OAK_HIST - 1u);
        b->ends[index] = a->ends[index];
        index = (a->contextReady ? a->contextTag[OAK_CONTEXT_LEVELS - 1u] : recentContext(a, OAK_CONTEXT_LEVELS - 1u)) & (OAK_HIST - 1u);
        b->hazard[index] = a->hazard[index];
        for (uint32_t j = 0; j < a->correction.orders; j++) {
            for (uint32_t i = 0u; i < a->actionCount; i++) {
                index = a->correction.position[j][i];
                b->confidence[j][index] = a->confidence[j][index];
            }
        }
        index = (a->stepCount - 1u) & (OAK_HIST - 1u);
        b->stream[index] = a->stream[index];
        index = (a->contextReady ? a->contextTag[0u] : recentContext(a, 0u)) & (OAK_HIST - 1u);
        b->latest[index] = a->latest[index];
        if (a->correction.run) {
            index = a->correction.index;
            b->continuation[index] = a->continuation[index];
        }
        index = a->transitionIndex;
        group = a->observed[index >> 6u];
        b->observed[index >> 6u] = group;
        if (group & (UINT64_C(1) << (index & 63u))) b->transition[index] = a->transition[index];
        return 1;
    }
    return 0;
}
