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
#define OAK_FEATURE_STRIDE 320u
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
typedef struct { float l[4], m[4], s[4], cm[4], cs[4]; } Trace7;
typedef struct { float l[2][4]; } Trace2;
typedef struct { float m[4], s[4], a[4], t[4], e[4]; } ChStat4;
typedef struct { float q[OAK_POLICY_MAX], p4, value, policy[4], pad[4]; } CellRow;
typedef struct { float q[2], value, policy; } CellRow16;
typedef struct { float q[3], value, policy[4]; } CellRow32;
typedef struct { float q[4], policy[3], value; } CellRow32A4;
typedef struct { float policy[3], value; } BoxCellRow16;
typedef struct { float policy[6], pad, value; } BoxCellRow32;
typedef struct { float offset[OAK_CELL_STRIDE], mean, energy, weight; uint32_t owner; } Response;
typedef struct { uint32_t key; float last, act[OAK_POLICY_MAX]; } Transition;
typedef struct { float tangent[OAK_POLICY_MAX]; } Direction;
_Static_assert(sizeof(Transition) == 32u, "");
typedef struct { float sum[OAK_POLICY_MAX], energy; uint32_t owner; } Correction;
typedef struct { uint8_t count[OAK_POLICY_MAX]; uint16_t owner; } Votes;
typedef struct { uint32_t owner; float count[OAK_POLICY_MAX]; } VoteTotal;
typedef struct { float energy, gain; } Confidence;
typedef struct {
    uint32_t position[OAK_CONTEXT_LEVELS][OAK_POLICY_MAX], orders;
    float vote[OAK_POLICY_MAX], posterior[OAK_POLICY_MAX];
} Assessment;
typedef struct { uint32_t key, path, scope; } Binding;
typedef struct { uint32_t key, familiar; float visits, changes; } Landmark;
typedef struct { float gain, misses, energy, hits; } Influence;
typedef struct { float hits, misses; } Reliability;
typedef struct { uint32_t key, start, path, scope; float salience; } Passage;
typedef struct { uint32_t cue, path, local; } Recall;
typedef struct {
    Passage recent[OAK_JOURNEY];
    Recall hit[OAK_JOURNEY];
    uint32_t queries[OAK_JOURNEY], staged[2u * OAK_JOURNEY], scan[OAK_SENSORS];
    uint32_t steps, arrivals, matches, path, head, phase, plans, selected, familiar;
    uint32_t pairs, forward, reverse, scope, witness, scans, bound;
    Reliability accuracy[OAK_RELATIONS];
    float probability;
} Retrieval;

_Static_assert(sizeof(Votes) == 8u && OAK_CONTEXT_BINS >= (1u << 16u), "");
_Static_assert(sizeof(Correction) == 32u, "");
typedef struct { float q[OAK_POLICY_MAX]; uint32_t owner; uint16_t visits[OAK_POLICY_MAX]; } TableRowHead;
static const uint32_t VISIT_COUNT = UINT16_MAX >> 1u;
typedef struct { TableRowHead h; uint16_t predCell[OAK_DYNA_PREDS], predMeta; uint8_t modelProb[OAK_POLICY_MAX][3], modelTag[OAK_POLICY_MAX][2]; uint16_t modelNext[OAK_POLICY_MAX][2]; float modelReward[OAK_POLICY_MAX]; } ExactRow;
typedef struct { TableRowHead h; uint8_t distance[OAK_POLICY_MAX], pad[18]; } HistRow;
typedef struct { float q[4]; uint32_t owner; uint16_t visits[4]; uint8_t distance[4]; } HistRow32;
typedef struct { uint32_t stamp; uint16_t parent; uint8_t action, pad; } PlanNode;
_Static_assert(sizeof(CellRow16) == 16u && sizeof(CellRow32) == 32u && sizeof(CellRow32A4) == 32u && sizeof(CellRow) == 64u && sizeof(BoxCellRow16) == 16u && sizeof(BoxCellRow32) == 32u && sizeof(ExactRow) == 128u && sizeof(HistRow) == 64u && sizeof(HistRow32) == 32u && sizeof(PlanNode) == 8u, "");
_Static_assert(__builtin_offsetof(HistRow32, visits) == 20u && __builtin_offsetof(HistRow32, distance) == 28u, "");
_Static_assert(__builtin_offsetof(TableRowHead, visits) + sizeof(((TableRowHead *)0)->visits) >= sizeof(uint16x8_t) && OAK_POLICY_MAX <= sizeof(uint8x8_t), "");
_Static_assert(sizeof(HistRow) - __builtin_offsetof(HistRow, distance) >= sizeof(uint8x8_t), "");

typedef struct {
    OakGeometry g;
    uint32_t observationCount, obsStride, actionCount, box, stepCount, slot, fSlot, hashPower;
    uint32_t activeHead, learner, blockSteps, blockCount, self, action, qCellAct, qUnder, projectionIdle, initAction;
    uint32_t groupOff[OAK_UNIT_GROUPS], liveBlocks4;
    _Alignas(16) union { uint32_t actRng[16]; float boxRng[3][8]; };
    uint32_t qCell[2u * OAK_KEYS], qTag[2u * OAK_KEYS], qTried[OAK_KEYS], qOpen[OAK_KEYS], tapCount[2], tapKey, delayLive;
    uint32_t psTag[OAK_DYNA_QUEUE], psCount, planGeneration, planLength, planOpenMissGen, planUnderMissGen;
    float psPrio[OAK_DYNA_QUEUE];
    uint16_t psCell[OAK_DYNA_QUEUE];
    uint8_t bankInit[OAK_HEADS], histValid[2], histReadyOnce, exactReady;
    float invActions, invActionsM1, invQTried[OAK_KEYS];
    float reward, invStep, prevInvStep, initSign, td, tdNormalized, tdInv, tdSquare, advantage, advantageCenter, averageReward, actorStep, betaFloor;
    float rewardMean, rewardVariance, aspiration, rewardSquare, valTau, grpEnergy[3], featureEnergy, previousValue, priorValue, cellVal, exactHit;
    _Alignas(16) float valGrpAlpha[4], valGrpG[4], valGrpM[4], valPrevDot[4];
    float projBound, valBound, polBound[OAK_HEADS], pTraceBound, cellBound, traceBound, chBound, featBound[3];
    float groupEnergy[3][OAK_UNIT_GROUPS];
    float blockReward, obsCorr, prevCorr, headMean[OAK_ARMS], headSquare[OAK_ARMS], headWeight[OAK_ARMS];
    uint32_t headBlocks[OAK_ARMS];
    float qTrust, qTrustEnergy, qInvNoise, qSupport;
    uint32_t coveredActions, transfer;
    float qSum[OAK_KEYS], qNoise[OAK_KEYS], tableFloor[OAK_KEYS], tableHorizon[OAK_KEYS], tableGrow, tableShrink, qCellValue[OAK_CELL_STRIDE], qCellTaken, qCellGain, qCellNoise, qCellStep, boxSigma[2];
    _Alignas(16) float actionSignal[OAK_ACTION_PARAMS], actorCredit[OAK_CELL_STRIDE], rowCredit[OAK_CELL_STRIDE], actorCreditStaging[OAK_CELL_STRIDE], logit[OAK_CELL_STRIDE], pTraceNorm[OAK_CELL_STRIDE];
    Channel actorMeta[OAK_HEADS];
    float4 tailMean, tailSecond, tailAlpha, tailTrace, tailEnergy;
    _Alignas(16) float projectionStep[OAK_UNITS / 2u], projBias[OAK_UNITS / 2u], projGradSq[OAK_UNITS / 2u];
    uint32_t hashWeight[OAK_OBSERVATION_LIMIT];
    uint32x2_t taps[2u * OAK_DELAY_LINE];
    float chCorr[OAK_OBSERVATION_LIMIT];
    uint32_t lastValue[OAK_OBSERVATION_LIMIT], component[OAK_CH_CELLS];
    uint32_t reuseIndex;
    int64_t reuse;
    uint8_t obsBin[2u * OAK_OBSERVATION_LIMIT];
    _Alignas(128) ChStat4 chStat[OAK_OBSERVATION_LIMIT / 4u];
    uint32_t cellActive[2u * OAK_CELLS];
    _Alignas(128) Trace2 trace2[OAK_OBSERVATION_LIMIT / 4u];
    _Alignas(128) Trace7 trace7[OAK_TAP_LEVELS * 2u];
    _Alignas(128) float control[OAK_POLICY_MAX * OAK_OBSERVATION_LIMIT];
    _Alignas(128) float feature[3u * OAK_FEATURE_STRIDE];
    _Alignas(128) float valueWeight[OAK_FEATURE_MAX], valueTrace[OAK_FEATURE_MAX];
    _Alignas(128) float policy[OAK_POLICY_MAX * OAK_FEATURE_MAX], policyTrace[OAK_POLICY_MAX * OAK_FEATURE_MAX];
    _Alignas(128) float projection[(OAK_UNITS / 2u) * OAK_FANIN];
    uint32_t priorResponse, priorKey, responseKey, responseCell;
    uint32_t previousPrecise, previousPreciseKey;
    float localSigma, sampleNoise;
    uint32_t trail[OAK_TAP_LEVELS], priorSequence, sequenceCell;
    uint32_t contextFound[OAK_CONTEXT_LEVELS], contextCell[OAK_CONTEXT_LEVELS], prefix, contextTag[OAK_CONTEXT_LEVELS], contextAt, contextReady;
    uint32_t pastState[OAK_DELAY_LINE], power[OAK_CONTEXT_LEVELS];
    uint32_t transitionIndex;
    Assessment correction;
    uint32_t junction, segment;
    float traffic;
    Retrieval recall;
    Transition pending;
    Direction change;
    uint32_t mixed;
    _Alignas(128) union {
        CellRow chCell[OAK_CH_CELLS];
        CellRow32 chCell32[OAK_CH_CELLS];
        CellRow32A4 chCell32a4[OAK_CH_CELLS];
        CellRow16 chCell16[OAK_CH_CELLS];
        float chVal[OAK_CH_CELLS];
    };
    _Alignas(128) union {
        CellRow cell[OAK_TABLE];
        CellRow32 cell32[OAK_TABLE];
        CellRow32A4 cell32a4[OAK_TABLE];
        CellRow16 cell16[OAK_TABLE];
        BoxCellRow32 boxCell32[OAK_TABLE];
        BoxCellRow16 boxCell16[OAK_TABLE];
    };
    _Alignas(128) union {
        struct {
            _Alignas(128) uint64_t written[OAK_EXACT / 64u];
            _Alignas(128) Response response[OAK_EXACT];
            _Alignas(128) Response detail[OAK_EXACT];
            _Alignas(128) uint64_t observed[OAK_HIST/64u];
            _Alignas(128) Transition transition[OAK_HIST];
            _Alignas(128) Direction learned[OAK_HIST];
            _Alignas(128) uint64_t revised[OAK_HIST/64u];
            _Alignas(128) uint64_t listed[OAK_HIST/64u];
            _Alignas(128) Correction sequence[OAK_HIST];
            _Alignas(128) Votes context[OAK_CONTEXT_LEVELS][OAK_CONTEXT_BINS];
            _Alignas(128) VoteTotal wide[OAK_CONTEXT_LEVELS][OAK_HIST];
            _Alignas(128) uint64_t contextValid[OAK_CONTEXT_LEVELS][OAK_CONTEXT_BINS/64u];
            _Alignas(128) uint64_t known[OAK_EXACT / 64u];
            _Alignas(128) Confidence confidence[OAK_CONTEXT_LEVELS][OAK_ORDER_BINS];
            _Alignas(128) uint64_t bound[OAK_CONTEXT_BINS / 64u];
            _Alignas(128) Binding cueBook[OAK_CONTEXT_BINS];
            Landmark heads[OAK_HIST];
            uint32_t ends[OAK_HIST];
            Confidence hazard[OAK_HIST];
            Influence trust[OAK_HIST];
            VoteTotal endings[OAK_HIST];
        };
        struct {
            uint64_t activeExact[OAK_EXACT / 64u], activeHistory[OAK_HIST / 64u];
            _Alignas(128) uint32_t exactOwner[OAK_EXACT];
            _Alignas(128) ExactRow exactTable[OAK_EXACT];
            _Alignas(128) union {
                HistRow histTable[OAK_HIST];
                HistRow32 histTable32[OAK_HIST];
            };
            uint16_t planQueue[OAK_PLAN_BUDGET], planCells[OAK_PLAN_BUDGET];
            uint8_t planActions[OAK_PLAN_BUDGET];
            PlanNode planNode[OAK_EXACT];
        };
    };
    _Alignas(128) float policyBank[OAK_HEADS][OAK_POLICY_MAX * OAK_FEATURE_MAX];
    _Alignas(128) float chCellPolicyBank[OAK_HEADS][OAK_CH_CELLS][OAK_CELL_STRIDE];
    _Alignas(128) float cellPolicyBank[OAK_HEADS][OAK_TABLE][OAK_CELL_STRIDE];
} OakAgent;

enum { SCALE_TD, SCALE_RAW };
enum { TABLE_GREEDY, TABLE_FRONTIER, TABLE_PLAN, TABLE_CELLQ };
static const uint8_t HEAD_SCALE[OAK_HEADS] = { SCALE_TD, SCALE_RAW, SCALE_RAW }, HEAD_NATURAL[OAK_HEADS] = { 0u, 1u, 0u }, HEAD_ASPIRE[OAK_HEADS] = { 1u, 1u, 0u }, HEAD_TRUST[OAK_HEADS] = { 0u, 0u, 1u };
static const float HEAD_DECAY[OAK_HEADS] = {
    1.0f - 1.0f / (float)OAK_TAP_LAG(0u),
    1.0f - 1.0f / (float)OAK_TAP_LAG(1u),
    1.0f - 1.0f / (float)OAK_TAP_LAG(2u)
};
static const uint8_t TABLE_KEY[OAK_TABLE_ARMS] = { 0u, 1u, 0u, 1u, 0u }, TABLE_MODE[OAK_TABLE_ARMS] = { TABLE_GREEDY, TABLE_GREEDY, TABLE_PLAN, TABLE_FRONTIER, TABLE_CELLQ };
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
static inline uint32_t cellRowShift(uint32_t box, uint32_t actions) {
    if (box) return actions <= 3u ? 4u : 5u;
    return actions <= 2u ? 4u : actions <= 4u ? 5u : 6u;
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
    uint32_t fSlot = a->fSlot;
    float32x4_t vx[8], vp[8];
    {
        float32x4_t e0 = vdupq_n_f32(0.0f), e1 = e0;
        #pragma clang loop unroll(full)
        for (uint32_t c = 0u; c < blocks4; c++) {
            float32x4_t v = (float32x4_t)oak_load4(xCur + 4u * c);
            vx[c] = v;
            if (c & 1u) e1 = vfmaq_f32(e1, v, v); else e0 = vfmaq_f32(e0, v, v);
            if (learning) vp[c] = (float32x4_t)oak_load4(xPrev2 + 4u * c);
        }
        a->groupEnergy[fSlot][0] = 1.0f + oak_sum4((float4)vaddq_f32(e0, e1));
        if (single) {
            projectChunk4(a->projection, a->projBias, a->projectionStep, vx, vp, blocks4, learning, unit);
            return;
        }
        for (uint32_t u = 0u; u < OAK_FIRST_UNITS; u += 4u)
            projectChunk4(a->projection + u * fanIn, a->projBias + u, a->projectionStep + u, vx, vp, blocks4, learning, unit + u);
    }
    uint32_t prevOff = 0u;
    for (uint32_t grp = 1u; grp < OAK_PROJECTION_GROUPS; grp++) {
        uint32_t off = a->groupOff[grp];
        if (off == prevOff) {
            a->groupEnergy[fSlot][grp] = a->groupEnergy[fSlot][grp - 1u];
        } else {
            const float *xc = xCur + off, *xp = xPrev2 + off;
            float32x4_t e0 = vdupq_n_f32(0.0f), e1 = e0;
            #pragma clang loop unroll(full)
            for (uint32_t c = 0u; c < blocks4; c++) {
                float32x4_t v = (float32x4_t)oak_load4(xc + 4u * c);
                vx[c] = v;
                if (c & 1u) e1 = vfmaq_f32(e1, v, v); else e0 = vfmaq_f32(e0, v, v);
                if (learning) vp[c] = (float32x4_t)oak_load4(xp + 4u * c);
            }
            a->groupEnergy[fSlot][grp] = 1.0f + oak_sum4((float4)vaddq_f32(e0, e1));
            prevOff = off;
        }
        uint32_t u = OAK_FIRST_UNITS + 4u * (grp - 1u);
        projectChunk4(a->projection + u * fanIn, a->projBias + u, a->projectionStep + u, vx, vp, blocks4, learning, unit + u);
    }
}

static __attribute__((noinline, no_stack_protector)) void projectSingle(OakAgent *a, const float *restrict xCur, const float *restrict xPrev2, float *restrict unit, int learning) {
    if (a->g.fanIn == OAK_FANIN_MIN) projectUnitsSpec(a, xCur, xPrev2, unit, OAK_FANIN_MIN, OAK_FANIN_MIN / 4u, learning, 1);
    else if (a->groupOff[OAK_PROJECTION_GROUPS - 1u] == 0u && a->liveBlocks4 <= 6u) projectUnitsSpec(a, xCur, xPrev2, unit, OAK_FANIN, 6u, learning, 1);
    else projectUnitsSpec(a, xCur, xPrev2, unit, OAK_FANIN, OAK_FANIN / 4u, learning, 1);
}
static __attribute__((noinline, no_stack_protector)) void projectUnits16(OakAgent *a, const float *restrict xCur, const float *restrict xPrev2, float *restrict unit, int learning) {
    if (learning) projectUnitsSpec(a, xCur, xPrev2, unit, 16u, 4u, 1, 0); else projectUnitsSpec(a, xCur, xPrev2, unit, 16u, 4u, 0, 0);
}
static __attribute__((noinline, no_stack_protector)) void projectUnits32(OakAgent *a, const float *restrict xCur, const float *restrict xPrev2, float *restrict unit, int learning) {
    if (a->groupOff[OAK_PROJECTION_GROUPS - 1u] == 0u && a->liveBlocks4 <= 6u) {
        if (learning) projectUnitsSpec(a, xCur, xPrev2, unit, 32u, 6u, 1, 0); else projectUnitsSpec(a, xCur, xPrev2, unit, 32u, 6u, 0, 0);
        return;
    }
    if (learning) projectUnitsSpec(a, xCur, xPrev2, unit, 32u, 8u, 1, 0); else projectUnitsSpec(a, xCur, xPrev2, unit, 32u, 8u, 0, 0);
}

static inline __attribute__((always_inline)) void evalLinearSpec(
    const float *restrict vw, const float *restrict policy, const float *restrict x, uint32_t count, uint32_t R, float *restrict val, float logits[6]
) {
    const float *restrict p = (const float *)opaque(policy);
    const float *xe = x + (size_t)(count & ~15u), *xn = x + (size_t)count;
    if (R <= 2u) {
        float4 v0 = splat4(0.0f), v1 = v0, v2 = v0, v3 = v0, a0[2] = { v0, v0 }, a1[2] = { v0, v0 }, a2[2] = { v0, v0 }, a3[2] = { v0, v0 };
        #pragma clang loop unroll_count(2)
        for (; x < xe; vw += 16u, x += 16u, p += 16u * R) {
            float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u), x2 = oak_load4(x + 8u), x3 = oak_load4(x + 12u);
            v0 = __builtin_elementwise_fma(oak_load4(vw), x0, v0);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + r * 4u), x0, a0[r]);
            v1 = __builtin_elementwise_fma(oak_load4(vw + 4u), x1, v1);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a1[r] = __builtin_elementwise_fma(oak_load4(p + (R + r) * 4u), x1, a1[r]);
            v2 = __builtin_elementwise_fma(oak_load4(vw + 8u), x2, v2);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a2[r] = __builtin_elementwise_fma(oak_load4(p + (2u * R + r) * 4u), x2, a2[r]);
            v3 = __builtin_elementwise_fma(oak_load4(vw + 12u), x3, v3);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a3[r] = __builtin_elementwise_fma(oak_load4(p + (3u * R + r) * 4u), x3, a3[r]);
        }
        for (; x < xn; vw += 4u, x += 4u, p += 4u * R) {
            float4 x0 = oak_load4(x);
            v0 = __builtin_elementwise_fma(oak_load4(vw), x0, v0);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + r * 4u), x0, a0[r]);
        }
        *val = oak_sum4((v0 + v1) + (v2 + v3));
        #pragma clang loop unroll(full)
        for (uint32_t r = 0u; r < R; r++) logits[r] = oak_sum4((a0[r] + a1[r]) + (a2[r] + a3[r]));
    } else if (R < 6u) {
        float4 v0 = splat4(0.0f), v1 = v0, a0[5], a1[5];
        #pragma clang loop unroll(full)
        for (uint32_t r = 0u; r < R; r++) a0[r] = a1[r] = v0;
        #pragma clang loop unroll_count(2)
        for (; x < xe; vw += 16u, x += 16u, p += 16u * R) {
            float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u);
            v0 = __builtin_elementwise_fma(oak_load4(vw), x0, v0);
            v1 = __builtin_elementwise_fma(oak_load4(vw + 4u), x1, v1);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + r * 4u), x0, a0[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a1[r] = __builtin_elementwise_fma(oak_load4(p + (R + r) * 4u), x1, a1[r]);
            float4 x2 = oak_load4(x + 8u), x3 = oak_load4(x + 12u);
            v0 = __builtin_elementwise_fma(oak_load4(vw + 8u), x2, v0);
            v1 = __builtin_elementwise_fma(oak_load4(vw + 12u), x3, v1);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + (2u * R + r) * 4u), x2, a0[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a1[r] = __builtin_elementwise_fma(oak_load4(p + (3u * R + r) * 4u), x3, a1[r]);
        }
        if (x < xn) {
            float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u);
            v0 = __builtin_elementwise_fma(oak_load4(vw), x0, v0);
            v1 = __builtin_elementwise_fma(oak_load4(vw + 4u), x1, v1);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + r * 4u), x0, a0[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) a1[r] = __builtin_elementwise_fma(oak_load4(p + (R + r) * 4u), x1, a1[r]);
        }
        *val = oak_sum4(v0 + v1);
        #pragma clang loop unroll(full)
        for (uint32_t r = 0u; r < R; r++) logits[r] = oak_sum4(a0[r] + a1[r]);
    } else {
        float4 v0 = splat4(0.0f), v1 = v0, v2 = v0, v3 = v0, a0[6], a1[6];
        #pragma clang loop unroll(full)
        for (uint32_t r = 0u; r < 6u; r++) a0[r] = a1[r] = v0;
        #pragma clang loop unroll_count(2)
        for (; x < xe; vw += 16u, x += 16u, p += 96u) {
            float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u), x2 = oak_load4(x + 8u), x3 = oak_load4(x + 12u);
            v0 = __builtin_elementwise_fma(oak_load4(vw), x0, v0);
            v1 = __builtin_elementwise_fma(oak_load4(vw + 4u), x1, v1);
            v2 = __builtin_elementwise_fma(oak_load4(vw + 8u), x2, v2);
            v3 = __builtin_elementwise_fma(oak_load4(vw + 12u), x3, v3);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < 6u; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + r * 4u), x0, a0[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < 6u; r++) a1[r] = __builtin_elementwise_fma(oak_load4(p + 24u + r * 4u), x1, a1[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < 6u; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + 48u + r * 4u), x2, a0[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < 6u; r++) a1[r] = __builtin_elementwise_fma(oak_load4(p + 72u + r * 4u), x3, a1[r]);
        }
        if (x < xn) {
            float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u);
            v0 = __builtin_elementwise_fma(oak_load4(vw), x0, v0);
            v0 = __builtin_elementwise_fma(oak_load4(vw + 4u), x1, v0);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < 6u; r++) a0[r] = __builtin_elementwise_fma(oak_load4(p + r * 4u), x0, a0[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < 6u; r++) a1[r] = __builtin_elementwise_fma(oak_load4(p + 24u + r * 4u), x1, a1[r]);
        }
        *val = oak_sum4((v0 + v1) + (v2 + v3));
        #pragma clang loop unroll(full)
        for (uint32_t r = 0u; r < 6u; r++) logits[r] = oak_sum4(a0[r] + a1[r]);
    }
}

static inline __attribute__((always_inline)) void metaStep(Channel *c, float signal, float inverseAge, float metaRate, float decay, float alphaFloor) {
    float mg = signal * c->trace, ge = keepFinite(c->energy, c->energy + inverseAge * (mg * mg - c->energy));
    float db = metaRate * (mg * vrsqrtes_f32(fmaxf(ge, 0.0f) + inverseAge));
    float na = keepFinite(c->alpha, fminf(fmaxf(c->alpha * fmaf(db, fmaf(db, 0.5f, 1.0f), 1.0f), alphaFloor), 1.0f));
    float nh = keepFinite(c->trace, (1.0f - decay) * fmaxf(0.0f, 1.0f - c->alpha) * c->trace + c->alpha * signal);
    c->alpha = na; c->trace = nh; c->energy = ge;
}
static inline __attribute__((always_inline)) float4 standardizeTailFast(
    OakAgent *a, float4 x, float4 inverseAge, float4 floorRate, float4 vMetaRate, float4 vOneMinusDecay, float4 vAlphaFloor, float4 vRidgeFloor
) {
    float4 zero = splat4(0.0f), one = splat4(1.0f), half = splat4(0.5f);
    float4 mean = a->tailMean, second = a->tailSecond, alpha = a->tailAlpha, trace = a->tailTrace, energy = a->tailEnergy;
    float4 sig = x - mean, mg = sig * trace;
    float4 ge = __builtin_elementwise_fma(inverseAge, __builtin_elementwise_fma(mg, mg, -energy), energy);
    float4 db = vMetaRate * mg * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(ge, zero) + inverseAge));
    float4 na = __builtin_elementwise_min(__builtin_elementwise_max(alpha * __builtin_elementwise_fma(db, __builtin_elementwise_fma(db, half, one), one), vAlphaFloor), one);
    float4 nh = __builtin_elementwise_fma(vOneMinusDecay * (one - alpha), trace, alpha * sig);
    float4 rate = __builtin_elementwise_max(floorRate, na);
    mean = __builtin_elementwise_fma(rate, sig, mean);
    second = __builtin_elementwise_fma(rate, __builtin_elementwise_fma(x, x, -second), second);
    a->tailMean = mean; a->tailSecond = second; a->tailAlpha = na; a->tailTrace = nh; a->tailEnergy = ge;
    return (x - mean) * oak_rsqrt4_pos(__builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), zero) + vRidgeFloor);
}
static inline float4 standardizeTailSlow(OakAgent *a, float4 x, float4 inverseAge, float4 floorRate, float4 vMetaRate, float4 vOneMinusDecay, float4 vAlphaFloor, float4 vRidgeFloor) {
    float4 zero = splat4(0.0f), one = splat4(1.0f), half = splat4(0.5f);
    float4 mean = a->tailMean, second = a->tailSecond, alpha = a->tailAlpha, trace = a->tailTrace, energy = a->tailEnergy;
    float4 sig = x - mean, mg = sig * trace;
    lane4 fin = oak_finite4(x), upd = fin & oak_finite4(sig);
    float4 ge = oak_keepFinite4(energy, __builtin_elementwise_fma(inverseAge, __builtin_elementwise_fma(mg, mg, -energy), energy));
    float4 db = vMetaRate * mg * oak_rsqrt4_est(__builtin_elementwise_max(ge, zero) + inverseAge);
    float4 na = oak_keepFinite4(alpha, __builtin_elementwise_min(__builtin_elementwise_max(alpha * __builtin_elementwise_fma(db, __builtin_elementwise_fma(db, half, one), one), vAlphaFloor), one));
    float4 nh = oak_keepFinite4(trace, __builtin_elementwise_fma(vOneMinusDecay * __builtin_elementwise_max(zero, one - alpha), trace, alpha * sig));
    alpha = select4(upd, na, alpha); trace = select4(upd, nh, trace); energy = select4(upd, ge, energy);
    float4 rate = __builtin_elementwise_max(floorRate, alpha);
    mean = select4(fin, oak_keepFinite4(mean, __builtin_elementwise_fma(rate, sig, mean)), mean);
    second = select4(fin, oak_keepFinite4(second, __builtin_elementwise_fma(rate, __builtin_elementwise_fma(x, x, -second), second)), second);
    a->tailMean = mean; a->tailSecond = second; a->tailAlpha = alpha; a->tailTrace = trace; a->tailEnergy = energy;
    return (x - mean) * oak_rsqrt4_pos(__builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), zero) + vRidgeFloor);
}
static inline uint32_t addressHash(uint32_t hash) {
    hash ^= hash >> 15u;
    hash *= 0x2C1B3C6Du;
    return hash ^ (hash >> 12u);
}
static inline uint32_t tableCell(uint32_t hash, uint32_t bits) { return addressHash(hash) >> (32u - bits); }
static inline uint32_t cellCode(float value, uint32_t fine) { return fine ? (uint32_t)oak_clamp(floorf(value + 0.5f * (float)OAK_CH_BINS), 0.0f, (float)(OAK_CH_BINS - 1u)) : (uint32_t)oak_clamp(floorf(value + 0.5f * (float)OAK_COARSE_BINS), 0.0f, (float)(OAK_COARSE_BINS - 1u)); }
static inline lane4 cellCode4(float4 value, uint32_t fine) { return (lane4)vminq_u32(vcvtq_u32_f32((float32x4_t)(value + splat4(fine ? 0.5f * (float)OAK_CH_BINS : 0.5f * (float)OAK_COARSE_BINS))), vdupq_n_u32(fine ? (OAK_CH_BINS - 1u) : (OAK_COARSE_BINS - 1u))); }
static inline uint32x4_t mixHash4(uint32x4_t h) { h = veorq_u32(h, vshrq_n_u32(h, 15)); h = vmulq_n_u32(h, 0x2C1B3C6Du); return vshrq_n_u32(veorq_u32(h, vshrq_n_u32(h, 12)), 32 - OAK_TABLE_BITS); }
#define OAK_COARSE_OF(f) ((f) <= 2u ? 0u : (f) >= 4u ? 2u : 1u)
_Static_assert(OAK_COARSE_OF(0u) == 0u, "");
static const uint8_t COARSE_CODE[16] = { OAK_COARSE_OF(0u), OAK_COARSE_OF(1u), OAK_COARSE_OF(2u), OAK_COARSE_OF(3u), OAK_COARSE_OF(4u), OAK_COARSE_OF(5u), OAK_COARSE_OF(6u) };
static inline uint32x4_t coarseOf4(uint32x4_t code) { return vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(COARSE_CODE), vreinterpretq_u8_u32(code))); }
static inline uint32x4_t settledCode4(float4 sd, float4 sd2, float4 sq4) {
    uint32x4_t one = vdupq_n_u32(1u), negative = vcltzq_s32(vreinterpretq_s32_f32((float32x4_t)sd));
    return vbslq_u32(negative, vaddq_u32(one, vcgtq_f32((float32x4_t)sd2, (float32x4_t)sq4)), vsubq_u32(one, vcgeq_f32((float32x4_t)sd2, (float32x4_t)sq4)));
}

static __attribute__((noinline, cold)) void rescanTraceBound(OakAgent *a) {
    uint32_t obsN = a->observationCount, obsStride = a->obsStride, chunks = obsStride >> 2u, levels = a->g.traceLevels; float m = 0.0f;
    if (levels <= 2u) {
        for (uint32_t lv = 0u; lv < levels; lv++) {
            for (uint32_t o = 0u; o < obsN; o++) {
                const Trace2 *t2 = a->trace2 + (o >> 2u); uint32_t l = o & 3u;
                m = fmaxf(m, fabsf(t2->l[lv][l]));
            }
        }
    } else {
        for (uint32_t lv = 0u; lv < 7u; lv++) {
            const Trace7 *t7Base = a->trace7 + lv * chunks;
            for (uint32_t o = 0u; o < obsN; o++) {
                const Trace7 *t7 = t7Base + (o >> 2u); uint32_t l = o & 3u;
                m = fmaxf(m, fmaxf(fabsf(t7->l[l]), fabsf(t7->m[l])));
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
    a->prevCorr = a->obsCorr; a->obsCorr = maxCorr >= 1.0f ? 1.0f : maxCorr * maxCorr; rescanTraceBound(a);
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
    uint32_t chunks = obsStride >> 2u, levels = a->g.traceLevels;
    const float *rates = traceRates(levels);
    if (levels <= 2u) {
        float corr = sqrtf(fmaxf(a->obsCorr, 0.0f));
        for (uint32_t lv = 0u; lv < levels; lv++) {
            float *tr = x + a->g.projected + lv * obsN, invS = traceInvStd(rates[lv], corr, ridge);
            uint32_t fs = 0u, cs = 0u;
            for (uint32_t o = 0u; o < obsN; o++) {
                Trace2 *t2 = a->trace2 + (o >> 2u); uint32_t l = o & 3u;
                float st = standardized[o], lvOld = t2->l[lv][l];
                float val = isfinite(obs[o]) ? fmaf(rates[lv], st - lvOld, lvOld) : lvOld;
                t2->l[lv][l] = val; tr[o] = finiteOrZero(val);
                uint32_t fc = cellCode(finiteOrZero(val * invS), 1u), w = weight[o];
                fs += fc * w; cs += COARSE_CODE[fc] * w;
            }
            fineSum[lv] = fs; coarseSum[lv] = cs; settledSum[lv] = 0u;
        }
    } else {
        for (uint32_t lv = 0u; lv < 7u; lv++) {
            float *tr = x + a->g.projected + lv * obsN;
            Trace7 *t7Base = a->trace7 + lv * chunks;
            uint32_t fs = 0u, cs = 0u, ss = 0u;
            for (uint32_t o = 0u; o < obsN; o++) {
                Trace7 *t7 = t7Base + (o >> 2u); uint32_t l = o & 3u;
                float st = standardized[o], lvOld = t7->l[l];
                float val = isfinite(obs[o]) ? fmaf(rates[lv], st - lvOld, lvOld) : lvOld;
                t7->l[l] = val; tr[o] = finiteOrZero(val);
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
    Trace7 *restrict t7, float4 st, uint32x4_t w,
    float4 vRate, float4 vMoment, float4 vSettle, float4 vRidge, float4 vZero, float4 vQuarter,
    uint32x4_t *fAcc, uint32x4_t *cAcc, uint32x4_t *sAcc
) {
    float4 oldL = oak_load4(t7->l);
    float4 val = __builtin_elementwise_fma(vRate, st - oldL, oldL);
    oak_store4(t7->l, val);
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

static inline __attribute__((always_inline)) uint32_t encodeTaps(OakAgent *a, uint32_t key, uint32_t *restrict taps) {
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
        vst1q_u32(taps, s0); vst1q_u32(taps + 4u, s1); vst1q_u32(taps + 8u, s2); vst1q_u32(taps + 10u, s3);
        return OAK_TAPS;
    }
    uint32_t live = 0u, cells[OAK_TAPS];
    vst1q_u32(cells, s0); vst1q_u32(cells + 4u, s1); vst1q_u32(cells + 8u, s2); vst1q_u32(cells + 10u, s3);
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
    uint32_t *restrict cells = a->cellActive + a->slot * OAK_CELLS;
    if (doFastCorr) {
        a->prevCorr = a->obsCorr;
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
        uint32_t exact = 0x9E3779B9u * power + exactSum;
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
                        uint32_t histShift = a->actionCount <= 4u ? 5u : 6u;
                        if (a->stepCount > 0u) __builtin_prefetch((const char *)a->histTable + ((size_t)a->qCell[(1u - a->slot) * OAK_KEYS + 1u] << histShift), 1, 3);
                        __builtin_prefetch((const char *)a->histTable + ((size_t)histCell << histShift), 0, 3);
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
    uint32_t baseC = 0x9E3779B9u * power + c0, baseF = 2u * 0x9E3779B9u * power + f0, off1 = 0x9E3779B9u * power;
    uint32x4_t h0 = { baseC, baseF, (baseC + 2u * off1) * power + coarseSum[0], (baseF + 2u * off1) * power + fineSum[0] };
    vst1q_u32(cells, mixHash4(h0));
    if (levels == 2u) {
        uint32x4_t h1 = mixHash4((uint32x4_t){ (baseC + 4u * off1) * power + coarseSum[1], (baseF + 4u * off1) * power + fineSum[1], 0u, 0u });
        cells[4] = vgetq_lane_u32(h1, 0); cells[5] = vgetq_lane_u32(h1, 1);
    } else {
        uint32x4_t h1 = { (baseC + 4u * off1) * power + coarseSum[1], (baseF + 4u * off1) * power + fineSum[1], (baseC + 6u * off1) * power + coarseSum[2], (baseF + 6u * off1) * power + fineSum[2] };
        vst1q_u32(cells + 4, mixHash4(h1));
        uint32x4_t h2 = { (baseC + 8u * off1) * power + coarseSum[3], (baseF + 8u * off1) * power + fineSum[3], (baseC + 10u * off1) * power + coarseSum[4], (baseF + 10u * off1) * power + fineSum[4] };
        uint32x4_t h3 = { (baseC + 12u * off1) * power + coarseSum[5], (baseF + 12u * off1) * power + fineSum[5], (baseC + 14u * off1) * power + coarseSum[6], (baseF + 14u * off1) * power + fineSum[6] };
        vst1q_u32(cells + 8, mixHash4(h2)); vst1q_u32(cells + 12, mixHash4(h3));
        uint32x4_t s0 = { (17u * off1) * power + settledSum[0], (18u * off1) * power + settledSum[1], (19u * off1) * power + settledSum[2], (20u * off1) * power + settledSum[3] };
        uint32x4_t s1 = mixHash4((uint32x4_t){ (21u * off1) * power + settledSum[4], (22u * off1) * power + settledSum[5], (23u * off1) * power + settledSum[6], 0u });
        vst1q_u32(cells + 16, mixHash4(s0));
        cells[20] = vgetq_lane_u32(s1, 0); cells[21] = vgetq_lane_u32(s1, 1); cells[22] = vgetq_lane_u32(s1, 2);
    }
    if (doExact) a->tapCount[a->slot] = encodeTaps(a, baseF, cells + tuples + obsN);

}

static __attribute__((noinline, no_stack_protector, preserve_none)) void encode(
    OakAgent *a, const float *restrict x, const float *restrict obs,
    const uint32_t *restrict fineSum, const uint32_t *restrict coarseSum, const uint32_t *restrict settledSum, int traceSafe
) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, obsStride = a->obsStride, tuples = g.tuples;
    const uint32_t *restrict weight = a->hashWeight;
    uint32x4_t vStep4 = { 0u, 1u, 2u, 3u }, exactLanes = vdupq_n_u32(0u), f0Lanes = exactLanes, c0Lanes = exactLanes;
    uint32_t *restrict cells = a->cellActive + a->slot * OAK_CELLS;
    uint8_t *restrict bins = a->obsBin + a->slot * OAK_OBSERVATION_LIMIT;
    int doExact = !a->box, doFastCorr = a->stepCount > 0u && traceSafe, doCtrl = doFastCorr && doExact && obsN > 1u;
    uint32_t selfBits = 0u, act = a->action;
    if (doExact) __builtin_memcpy(&selfBits, obs + a->self, sizeof selfBits);
    uint32x4_t vSelf = vdupq_n_u32(selfBits);
    const float *restrict previous = doFastCorr ? features(a, prevFSlot(a->fSlot)) : x;
    float *restrict chCorr = a->chCorr;
    float rate = a->prevInvStep, omr = 1.0f - rate, ra = rate * a->actionSignal[act];
    float *restrict crBase = a->control + act * obsStride;
    float4 vTrack = splat4(g.trackingRate), vMaxCorr = splat4(0.0f), vOneMinusRate = splat4(omr), vRa = splat4(ra);
    uint32_t exactTail = 0u, f0Tail = 0u, c0Tail = 0u, o = 0u;
    if (__builtin_expect(doCtrl, 1)) {
        uint32x4_t vIdxHash = vmulq_n_u32(vaddq_u32(vdupq_n_u32(OAK_TUPLES_MAX + OAK_OBSERVATION_LIMIT + 1u), vStep4), 0x9E3779B9u);
        uint32x4_t vIdxStep = vdupq_n_u32(4u * 0x9E3779B9u);
        for (; o + 4u <= obsN; o += 4u, vIdxHash = vaddq_u32(vIdxHash, vIdxStep)) {
            float4 x4 = oak_load4(x + o), p4 = oak_load4(previous + o), vc = oak_load4(chCorr + o);
            uint32x4_t fc = (uint32x4_t)cellCode4(x4, 1u);
            uint8x8_t b8 = vmovn_u16(vcombine_u16(vmovn_u32(fc), vdup_n_u16(0u)));
            uint32_t b32 = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
            __builtin_memcpy(bins + o, &b32, sizeof b32);
            uint32x4_t w = vld1q_u32(weight + o);
            f0Lanes = vmlaq_u32(f0Lanes, fc, w);
            c0Lanes = vmlaq_u32(c0Lanes, coarseOf4(fc), w);
            vc = __builtin_elementwise_fma(vTrack, x4 * p4 - vc, vc);
            oak_store4(chCorr + o, vc); vMaxCorr = __builtin_elementwise_max(vMaxCorr, vc);
            oak_store4(crBase + o, __builtin_elementwise_fma(vRa, x4 - p4, vOneMinusRate * oak_load4(crBase + o)));
            uint32x4_t wb;
            __builtin_memcpy(&wb, obs + o, sizeof wb);
            uint32x4_t h = vmulq_n_u32(veorq_u32(vIdxHash, vSelf), 0x01000193u);
            vst1q_u32(cells + tuples + o, mixHash4(vmulq_n_u32(veorq_u32(h, wb), 0x01000193u)));
            uint32x4_t b = veorq_u32(wb, vshrq_n_u32(wb, 16));
            b = vmulq_n_u32(b, 0x85EBCA6Bu); b = veorq_u32(b, vshrq_n_u32(b, 13));
            exactLanes = vmlaq_u32(exactLanes, b, w);
        }
    } else {
        for (; o + 4u <= obsN; o += 4u) {
            float4 x4 = oak_load4(x + o);
            uint32x4_t fc = (uint32x4_t)cellCode4(x4, 1u);
            uint8x8_t b8 = vmovn_u16(vcombine_u16(vmovn_u32(fc), vdup_n_u16(0u)));
            uint32_t b32 = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
            __builtin_memcpy(bins + o, &b32, sizeof b32);
            uint32x4_t w = vld1q_u32(weight + o);
            f0Lanes = vmlaq_u32(f0Lanes, fc, w);
            c0Lanes = vmlaq_u32(c0Lanes, coarseOf4(fc), w);
            if (doFastCorr) {
                float4 p4 = oak_load4(previous + o), vc = oak_load4(chCorr + o);
                vc = __builtin_elementwise_fma(vTrack, x4 * p4 - vc, vc);
                oak_store4(chCorr + o, vc); vMaxCorr = __builtin_elementwise_max(vMaxCorr, vc);
            }
            {
                uint32x4_t wb; __builtin_memcpy(&wb, obs + o, sizeof wb);
                if (doExact) {
                    uint32x4_t idx2 = vaddq_u32(vdupq_n_u32(OAK_TUPLES_MAX + OAK_OBSERVATION_LIMIT + 1u + o), vStep4);
                    uint32x4_t h = vmulq_n_u32(veorq_u32(vmulq_n_u32(idx2, 0x9E3779B9u), vSelf), 0x01000193u);
                    vst1q_u32(cells + tuples + o, mixHash4(vmulq_n_u32(veorq_u32(h, wb), 0x01000193u)));
                } else wb &= vdupq_n_u32(OAK_RESPONSE_MASK);
                uint32x4_t b = veorq_u32(wb, vshrq_n_u32(wb, 16));
                b = vmulq_n_u32(b, 0x85EBCA6Bu); b = veorq_u32(b, vshrq_n_u32(b, 13));
                exactLanes = vmlaq_u32(exactLanes, b, w);
            }
        }
    }
    float maxCorr = vmaxvq_f32((float32x4_t)vMaxCorr);
    if (o<obsN) {
        uint32_t start = o, live = obsN - start;
        uint32x4_t active = vcltq_u32((uint32x4_t){0u,1u,2u,3u},vdupq_n_u32(live));
        float4 x4 = select4((lane4)active,oak_load4(x+start),splat4(0.0f));
        uint32x4_t fine = (uint32x4_t)cellCode4(x4,1u);
        uint32x4_t weight4 = vld1q_u32(weight+start);
        uint8x8_t b8 = vmovn_u16(vcombine_u16(vmovn_u32(fine),vdup_n_u16(0u)));
        uint32_t b32 = vget_lane_u32(vreinterpret_u32_u8(b8),0);
        __builtin_memcpy(bins+start,&b32,sizeof b32);
        f0Lanes = vmlaq_u32(f0Lanes,fine,weight4);
        c0Lanes = vmlaq_u32(c0Lanes,coarseOf4(fine),weight4);
        if (doFastCorr) {
            float4 p4 = select4((lane4)active,oak_load4(previous+start),splat4(0.0f));
            float4 vc = oak_load4(chCorr+start);
            vc = __builtin_elementwise_fma(vTrack,x4*p4-vc,vc);
            oak_store4(chCorr+start,vc);
            maxCorr = fmaxf(maxCorr,vmaxvq_f32((float32x4_t)vc));
            if (doCtrl) oak_store4(crBase+start,__builtin_elementwise_fma(vRa,x4-p4,vOneMinusRate*oak_load4(crBase+start)));
        }
        float4 y4 = { obs[start], live>1u ? obs[start+1u] : 0.0f, live>2u ? obs[start+2u] : 0.0f, 0.0f };
        uint32x4_t wb = vreinterpretq_u32_f32((float32x4_t)y4);
        if (doExact) {
            uint32x4_t idx4 = vaddq_u32(vdupq_n_u32(OAK_TUPLES_MAX+OAK_OBSERVATION_LIMIT+1u+start),(uint32x4_t){0u,1u,2u,3u});
            uint32x4_t h = vmulq_n_u32(veorq_u32(vmulq_n_u32(idx4,0x9E3779B9u),vSelf),OAK_FNV);
            vst1q_u32(cells+tuples+start,mixHash4(vmulq_n_u32(veorq_u32(h,wb),OAK_FNV)));
        } else wb &= vdupq_n_u32(OAK_RESPONSE_MASK);
        wb = vmulq_n_u32(veorq_u32(wb,vshrq_n_u32(wb,16)),0x85EBCA6Bu);
        exactLanes = vmlaq_u32(exactLanes,veorq_u32(wb,vshrq_n_u32(wb,13)),weight4);
    }
    encodeFinish(a, x, fineSum, coarseSum, settledSum, vaddvq_u32(f0Lanes) + f0Tail, vaddvq_u32(c0Lanes) + c0Tail, vaddvq_u32(exactLanes) + exactTail, maxCorr, rate, doExact, doFastCorr);
}

static __attribute__((noinline, cold)) void standardizeSlow(
    OakAgent *a, const float *restrict obs, float *restrict standardized, float *restrict x, uint32_t bulk,
    float4 vInvAge, float4 vFloorRate, float4 vMetaRate, float4 vOneMinusDecay, float4 vAlphaFloor, float4 vAlphaCeil, float4 vRidgeFloor,
    int *allObsFin, float *stAcc, float *stMax
) {
    float4 vZero = splat4(0.0f), vOne = splat4(1.0f), vHalf = splat4(0.5f), stAcc4 = vZero, stMax4 = vZero;
    lane4 obsFinAll = (lane4)vdupq_n_u32(0xffffffffu);
    ChStat4 *restrict cs = a->chStat;
    float mx = 0.0f;
    for (uint32_t o = 0u; o < bulk; o += 4u, cs++) {
        float4 vx = oak_load4(obs + o); lane4 fin = oak_finite4(vx);
        obsFinAll &= fin;
        float4 mean = oak_load4(cs->m), second = oak_load4(cs->s), alpha = oak_load4(cs->a);
        float4 trace = oak_load4(cs->t), energy = oak_load4(cs->e), sig = vx - mean, mg = sig * trace;
        lane4 upd = fin & oak_finite4(sig);
        float4 ge = oak_keepFinite4(energy, __builtin_elementwise_fma(vInvAge, __builtin_elementwise_fma(mg, mg, -energy), energy));
        float4 db = vMetaRate * mg * oak_rsqrt4_est(__builtin_elementwise_max(ge, vZero) + vInvAge);
        float4 na = oak_keepFinite4(alpha, __builtin_elementwise_min(__builtin_elementwise_max(alpha * __builtin_elementwise_fma(db, __builtin_elementwise_fma(db, vHalf, vOne), vOne), vAlphaFloor), vAlphaCeil));
        float4 nh = oak_keepFinite4(trace, __builtin_elementwise_fma(vOneMinusDecay * __builtin_elementwise_max(vZero, vOne - alpha), trace, alpha * sig));
        alpha = select4(upd, na, alpha); trace = select4(upd, nh, trace); energy = select4(upd, ge, energy);
        float4 rate = __builtin_elementwise_max(vFloorRate, alpha);
        mean = select4(fin, oak_keepFinite4(mean, __builtin_elementwise_fma(rate, sig, mean)), mean);
        second = select4(fin, oak_keepFinite4(second, __builtin_elementwise_fma(rate, __builtin_elementwise_fma(vx, vx, -second), second)), second);
        oak_store4(cs->m, mean); oak_store4(cs->s, second); oak_store4(cs->a, alpha); oak_store4(cs->t, trace); oak_store4(cs->e, energy);
        mx = fmaxf(mx, vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(mean)));
        mx = fmaxf(mx, sqrtf(fmaxf(vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(second)), 0.0f)));
        mx = fmaxf(mx, vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(trace)));
        float4 stdv = (vx - mean) * oak_rsqrt4_pos(__builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), vZero) + vRidgeFloor);
        stAcc4 += stdv; stMax4 = __builtin_elementwise_max(stMax4, __builtin_elementwise_abs(stdv));
        oak_store4(standardized + o, stdv); oak_store4(x + o, oak_finiteOrZero4(stdv));
    }
    a->chBound = mx;
    *allObsFin = vminvq_u32((uint32x4_t)obsFinAll) != 0u;
    *stAcc = oak_sum4(stAcc4); *stMax = vmaxvq_f32((float32x4_t)stMax4);
}

static __attribute__((noinline, cold)) void perceiveSlow(
    OakAgent *a, const float *restrict obs, float *restrict x, float4 tailStd, int alreadyStd,
    uint32_t *restrict fineSum, uint32_t *restrict coarseSum, uint32_t *restrict settledSum
) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, obsStride = a->obsStride, actions = a->actionCount, bulk = obsN & ~3u;
    float inverseAge = a->stepCount < OAK_FEATURE_TIMESCALE ? a->invStep : (1.0f / (float)(OAK_FEATURE_TIMESCALE + 1u));
    float floorRate = a->invStep, momentRate = fmaxf(a->invStep, g.trackingRate), settleRate = a->invStep;
    float ridge = a->stepCount < 2u * OAK_CAPACITY ? a->invStep : g.ridgeFloor;
    _Alignas(16) float standardized[OAK_OBSERVATION_LIMIT + 4u];
    int allObsFin = 1; float stAcc = 0.0f, stMax = 0.0f;
    if (alreadyStd) {
        for (uint32_t o = 0u; o < bulk; o += 4u) oak_store4(standardized + o, oak_load4(x + o));
        oak_store4(standardized + bulk, tailStd);
    } else {
        float4 vInvAge = splat4(inverseAge), vFloorRate = splat4(floorRate), vChMetaRate = splat4(g.trackingRate);
        float4 vOneMinusDecay = splat4(1.0f - g.trackingRate), vAlphaFloor = splat4(g.trackingRate * g.trackingRate), vAlphaCeil = splat4(g.ridgeFloor), vRidgeFloor = splat4(g.ridgeFloor);
        standardizeSlow(a, obs, standardized, x, bulk, vInvAge, vFloorRate, vChMetaRate, vOneMinusDecay, vAlphaFloor, vAlphaCeil, vRidgeFloor, &allObsFin, &stAcc, &stMax);
        oak_store4(standardized + bulk, tailStd);
        for (uint32_t o = bulk; o < obsN; o++) {
            if (!isfinite(obs[o])) allObsFin = 0;
            x[o] = finiteOrZero(standardized[o]);
        }
        for (uint32_t d = 0u; d < actions; d++) x[obsN + d] = finiteOrZero(a->actionSignal[d]);
        x[obsN + actions] = finiteOrZero(standardized[obsN]);
        x[obsN + actions + 1u] = 1.0f;
    }
    traceSlow(a, x, standardized, obs, obsN, obsStride, momentRate, settleRate, ridge, fineSum, coarseSum, settledSum);
    a->featBound[a->fSlot] = INFINITY;
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void perceive(OakAgent *a, const float *obs) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, actions = a->actionCount;
    __builtin_assume(actions >= 1u && actions <= OAK_POLICY_MAX);
    float inverseAge = a->stepCount < OAK_FEATURE_TIMESCALE ? a->invStep : (1.0f / (float)(OAK_FEATURE_TIMESCALE + 1u));
    float floorRate = a->invStep;
    float *x = features(a, a->fSlot);
    float momentRate = fmaxf(a->invStep, g.trackingRate), settleRate = a->invStep;
    float4 vInvAge = splat4(inverseAge), vFloorRate = splat4(floorRate), vMetaRate = splat4(g.metaRate), vChMetaRate = splat4(g.trackingRate);
    float4 vOneMinusDecay = splat4(1.0f - g.trackingRate), vAlphaFloor = splat4(g.trackingRate * g.trackingRate), vAlphaCeil = splat4(g.ridgeFloor), vRidgeFloor = splat4(g.ridgeFloor);
    float4 vZero = splat4(0.0f), vOne = splat4(1.0f), vHalf = splat4(0.5f);
    uint32_t bulk = obsN & ~3u, rest = obsN - bulk;
    float4 tail = rest == 0u ? (float4){ a->reward, 0.0f, 0.0f, 0.0f } : rest == 1u ? (float4){ obs[bulk], a->reward, 0.0f, 0.0f } : rest == 2u ? (float4){ obs[bulk], obs[bulk + 1u], a->reward, 0.0f } : (float4){ obs[bulk], obs[bulk + 1u], obs[bulk + 2u], a->reward };
    uint32_t o = 0u, j = 0u;
    float4 obsMax4 = __builtin_elementwise_abs(tail);
    for (; j + 8u <= bulk; j += 8u) {
        float4 vx0 = oak_load4(obs + j), vx1 = oak_load4(obs + j + 4u);
        obsMax4 = vmaxq_f32(obsMax4, vmaxq_f32(__builtin_elementwise_abs(vx0), __builtin_elementwise_abs(vx1)));
    }
    if (j < bulk) {
        float4 vx = oak_load4(obs + j);
        obsMax4 = vmaxq_f32(obsMax4, __builtin_elementwise_abs(vx));
    }
    float obsMax = vmaxvq_f32((float32x4_t)obsMax4);
    float ridge = a->stepCount < 2u * OAK_CAPACITY ? a->invStep : g.ridgeFloor;
    uint32_t fineSum[OAK_TAP_LEVELS], coarseSum[OAK_TAP_LEVELS], settledSum[OAK_TAP_LEVELS], levels = g.traceLevels;
    int traceSafe = 0, encoded = 0;
    if (__builtin_expect(obsMax <= OAK_F32_GUARD_LO && a->chBound <= OAK_F32_GUARD_LO, 1)) {
        a->chBound = fmaxf(a->chBound, obsMax) * (1.0f + OAK_F32_ULP_STEP);
        float4 tailStd = standardizeTailFast(a, tail, vInvAge, vFloorRate, vMetaRate, vOneMinusDecay, vAlphaFloor, vRidgeFloor);
        float4 stMax4 = select4((lane4)vcltq_u32((uint32x4_t){0,1,2,3}, vdupq_n_u32(rest)), __builtin_elementwise_abs(tailStd), vZero);
        ChStat4 *restrict cs = a->chStat;
        for (; o + 8u <= bulk; o += 8u, cs += 2u) {
            float4 vx0 = oak_load4(obs + o), vx1 = oak_load4(obs + o + 4u);
            float4 m0 = oak_load4(cs[0].m), s0 = oak_load4(cs[0].s), a0 = oak_load4(cs[0].a), t0 = oak_load4(cs[0].t), e0 = oak_load4(cs[0].e);
            float4 m1 = oak_load4(cs[1].m), s1 = oak_load4(cs[1].s), a1 = oak_load4(cs[1].a), t1 = oak_load4(cs[1].t), e1 = oak_load4(cs[1].e);
            float4 sig0 = vx0 - m0, mg0 = sig0 * t0, sig1 = vx1 - m1, mg1 = sig1 * t1;
            float4 ge0 = __builtin_elementwise_fma(vInvAge, __builtin_elementwise_fma(mg0, mg0, -e0), e0);
            float4 ge1 = __builtin_elementwise_fma(vInvAge, __builtin_elementwise_fma(mg1, mg1, -e1), e1);
            float4 db0 = vChMetaRate * mg0 * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(ge0, vZero) + vInvAge));
            float4 db1 = vChMetaRate * mg1 * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(ge1, vZero) + vInvAge));
            float4 na0 = __builtin_elementwise_min(__builtin_elementwise_max(a0 * __builtin_elementwise_fma(db0, __builtin_elementwise_fma(db0, vHalf, vOne), vOne), vAlphaFloor), vAlphaCeil);
            float4 na1 = __builtin_elementwise_min(__builtin_elementwise_max(a1 * __builtin_elementwise_fma(db1, __builtin_elementwise_fma(db1, vHalf, vOne), vOne), vAlphaFloor), vAlphaCeil);
            float4 nh0 = __builtin_elementwise_fma(vOneMinusDecay * (vOne - a0), t0, a0 * sig0);
            float4 nh1 = __builtin_elementwise_fma(vOneMinusDecay * (vOne - a1), t1, a1 * sig1);
            float4 r0 = __builtin_elementwise_max(vFloorRate, na0), r1 = __builtin_elementwise_max(vFloorRate, na1);
            m0 = __builtin_elementwise_fma(r0, sig0, m0); s0 = __builtin_elementwise_fma(r0, __builtin_elementwise_fma(vx0, vx0, -s0), s0);
            m1 = __builtin_elementwise_fma(r1, sig1, m1); s1 = __builtin_elementwise_fma(r1, __builtin_elementwise_fma(vx1, vx1, -s1), s1);
            oak_store4(cs[0].m, m0); oak_store4(cs[0].s, s0); oak_store4(cs[0].a, na0); oak_store4(cs[0].t, nh0); oak_store4(cs[0].e, ge0);
            oak_store4(cs[1].m, m1); oak_store4(cs[1].s, s1); oak_store4(cs[1].a, na1); oak_store4(cs[1].t, nh1); oak_store4(cs[1].e, ge1);
            float4 std0 = (vx0 - m0) * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(__builtin_elementwise_fma(-m0, m0, s0), vZero) + vRidgeFloor));
            float4 std1 = (vx1 - m1) * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(__builtin_elementwise_fma(-m1, m1, s1), vZero) + vRidgeFloor));
            stMax4 = vmaxq_f32(stMax4, vmaxq_f32(__builtin_elementwise_abs(std0), __builtin_elementwise_abs(std1)));
            oak_store4(x + o, std0); oak_store4(x + o + 4u, std1);
        }
        if (o < bulk) {
            float4 vx = oak_load4(obs + o);
            float4 mean = oak_load4(cs->m), second = oak_load4(cs->s), alpha = oak_load4(cs->a);
            float4 trace = oak_load4(cs->t), energy = oak_load4(cs->e);
            float4 sig = vx - mean, mg = sig * trace;
            float4 ge = __builtin_elementwise_fma(vInvAge, __builtin_elementwise_fma(mg, mg, -energy), energy);
            float4 db = vChMetaRate * mg * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(ge, vZero) + vInvAge));
            float4 na = __builtin_elementwise_min(__builtin_elementwise_max(alpha * __builtin_elementwise_fma(db, __builtin_elementwise_fma(db, vHalf, vOne), vOne), vAlphaFloor), vAlphaCeil);
            float4 nh = __builtin_elementwise_fma(vOneMinusDecay * (vOne - alpha), trace, alpha * sig);
            float4 rate = __builtin_elementwise_max(vFloorRate, na);
            mean = __builtin_elementwise_fma(rate, sig, mean);
            second = __builtin_elementwise_fma(rate, __builtin_elementwise_fma(vx, vx, -second), second);
            oak_store4(cs->m, mean); oak_store4(cs->s, second); oak_store4(cs->a, na); oak_store4(cs->t, nh); oak_store4(cs->e, ge);
            float4 stdv = (vx - mean) * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), vZero) + vRidgeFloor));
            stMax4 = vmaxq_f32(stMax4, __builtin_elementwise_abs(stdv));
            oak_store4(x + o, stdv);
        }
        float stMax = vmaxvq_f32((float32x4_t)stMax4);
        float tailBuf[4]; oak_store4(tailBuf, tailStd);
        if (rest > 0u) {
            x[bulk] = finiteOrZero(tailBuf[0]);
            if (rest > 1u) { x[bulk + 1u] = finiteOrZero(tailBuf[1]); }
            if (rest > 2u) { x[bulk + 2u] = finiteOrZero(tailBuf[2]); }
        }
        for (uint32_t d = 0u; d < actions; d++) x[obsN + d] = finiteOrZero(a->actionSignal[d]);
        x[obsN + actions] = finiteOrZero(tailBuf[rest]);
        x[obsN + actions + 1u] = 1.0f;
        float *restrict traces = x + g.projected;
        traceSafe = stMax <= OAK_F32_GUARD_LO && a->traceBound <= OAK_F32_GUARD_LO;
        if (__builtin_expect(traceSafe, 1)) {
            a->traceBound = fmaxf(a->traceBound, stMax) * (1.0f + OAK_F32_ULP_STEP);
            float4 vRidge = splat4(ridge);
            const uint32_t *restrict weight = a->hashWeight;
            if (levels == 2u) {
                _Static_assert(OAK_OBSERVATION_LIMIT % 4u == 0u, "");
                Trace2 *restrict t2 = a->trace2;
                float *tr0 = traces, *tr1 = traces + obsN;
                float corr = sqrtf(fmaxf(a->obsCorr, 0.0f));
                float4 vR0 = splat4(TRACE_RATE_2[0]), vR1 = splat4(TRACE_RATE_2[1]);
                float4 vR = { TRACE_RATE_2[0], TRACE_RATE_2[1], TRACE_RATE_2[0], TRACE_RATE_2[0] }, vQ = (vOne - vR) * splat4(corr);
                float4 vVar = (vR * oak_rcp4_fast(splat4(2.0f) - vR)) * ((vOne + vQ) * oak_rcp4_fast(__builtin_elementwise_max(vOne - vQ, vRidge)));
                float4 vInv = oak_rsqrt4_pos(__builtin_elementwise_min(vVar, vOne) + vRidge);
                float4 vI0 = splat4(vInv.x), vI1 = splat4(vInv.y);
                uint32x4_t f0 = vdupq_n_u32(0u), c0 = f0, f1 = f0, c1 = f0;
                uint32x4_t f0Lanes = f0, c0Lanes = f0, exactLanes = f0;
                uint32_t tuples = g.tuples;
                uint32_t *restrict cells = a->cellActive + a->slot * OAK_CELLS;
                uint8_t *restrict bins = a->obsBin + a->slot * OAK_OBSERVATION_LIMIT;
                int doExact = !a->box, doFastCorr = a->stepCount > 0u, doCtrl = doFastCorr && doExact;
                uint32_t selfBits = 0u, act = a->action;
                if (doExact) __builtin_memcpy(&selfBits, obs + a->self, sizeof selfBits);
                uint32x4_t vSelf = vdupq_n_u32(selfBits);
                const float *restrict previous = doFastCorr ? features(a, prevFSlot(a->fSlot)) : x;
                float *restrict chCorr = a->chCorr;
                float rate = a->prevInvStep, omr = 1.0f - rate, ra = rate * a->actionSignal[act];
                float *restrict crBase = a->control + act * a->obsStride;
                float4 vTrack = splat4(g.trackingRate), vMaxCorr = vZero, vOneMinusRate = splat4(omr), vRa = splat4(ra);
                if (__builtin_expect(doCtrl, 1)) {
                    uint32x4_t vStep4 = { 0u, 1u, 2u, 3u };
                    for (o = a->obsStride; o;) {
                        o -= 4u;
                        uint32x4_t vIdxHash = vmulq_n_u32(vaddq_u32(vdupq_n_u32(OAK_TUPLES_MAX + OAK_OBSERVATION_LIMIT + 1u + o), vStep4), 0x9E3779B9u);
                        uint32x4_t w = vld1q_u32(weight + o);
                        lane4 active = (lane4)vtstq_u32(w, w);
                        float4 st = select4(active, oak_load4(x + o), vZero);
                        float4 l0 = oak_load4(t2[o >> 2u].l[0]), l1 = oak_load4(t2[o >> 2u].l[1]);
                        float4 u = select4(active, st, tailStd);
                        float4 v0 = __builtin_elementwise_fma(vR0, u - l0, l0);
                        float4 v1 = __builtin_elementwise_fma(vR1, u - l1, l1);
                        oak_store4(t2[o >> 2u].l[0], v0); oak_store4(tr0 + o, v0);
                        oak_store4(t2[o >> 2u].l[1], v1); oak_store4(tr1 + o, select4(active, v1, vZero));
                        uint32x4_t fc0 = (uint32x4_t)cellCode4(v0 * vI0, 1u);
                        uint32x4_t fc1 = (uint32x4_t)cellCode4(v1 * vI1, 1u);
                        f0 = vmlaq_u32(f0, fc0, w); c0 = vmlaq_u32(c0, coarseOf4(fc0), w);
                        f1 = vmlaq_u32(f1, fc1, w); c1 = vmlaq_u32(c1, coarseOf4(fc1), w);
                        uint32x4_t fc = (uint32x4_t)cellCode4(st, 1u);
                        uint8x8_t b8 = vmovn_u16(vcombine_u16(vmovn_u32(fc), vdup_n_u16(0u)));
                        uint32_t b32 = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
                        __builtin_memcpy(bins + o, &b32, sizeof b32);
                        f0Lanes = vmlaq_u32(f0Lanes, fc, w); c0Lanes = vmlaq_u32(c0Lanes, coarseOf4(fc), w);
                        float4 p4 = select4(active, oak_load4(previous + o), vZero), vc = oak_load4(chCorr + o);
                        vc = __builtin_elementwise_fma(vTrack, st * p4 - vc, vc);
                        oak_store4(chCorr + o, vc); vMaxCorr = __builtin_elementwise_max(vMaxCorr, vc);
                        oak_store4(crBase + o, __builtin_elementwise_fma(vRa, st - p4, vOneMinusRate * oak_load4(crBase + o)));
                        uint32x4_t wb; __builtin_memcpy(&wb, obs + o, sizeof wb);
                        uint32x4_t h = vmulq_n_u32(veorq_u32(vIdxHash, vSelf), 0x01000193u);
                        vst1q_u32(cells + tuples + o, mixHash4(vmulq_n_u32(veorq_u32(h, wb), 0x01000193u)));
                        uint32x4_t b = veorq_u32(wb, vshrq_n_u32(wb, 16));
                        b = vmulq_n_u32(b, 0x85EBCA6Bu); b = veorq_u32(b, vshrq_n_u32(b, 13));
                        exactLanes = vmlaq_u32(exactLanes, b, w);
                    }
                } else {
                    uint32x4_t vStep4 = { 0u, 1u, 2u, 3u };
                    for (o = a->obsStride; o;) {
                        o -= 4u;
                        uint32x4_t w = vld1q_u32(weight + o);
                        lane4 active = (lane4)vtstq_u32(w, w);
                        float4 st = select4(active, oak_load4(x + o), vZero);
                        float4 l0 = oak_load4(t2[o >> 2u].l[0]), l1 = oak_load4(t2[o >> 2u].l[1]);
                        float4 u = select4(active, st, tailStd);
                        float4 v0 = __builtin_elementwise_fma(vR0, u - l0, l0);
                        float4 v1 = __builtin_elementwise_fma(vR1, u - l1, l1);
                        oak_store4(t2[o >> 2u].l[0], v0); oak_store4(tr0 + o, v0);
                        oak_store4(t2[o >> 2u].l[1], v1); oak_store4(tr1 + o, select4(active, v1, vZero));
                        uint32x4_t fc0 = (uint32x4_t)cellCode4(v0 * vI0, 1u);
                        uint32x4_t fc1 = (uint32x4_t)cellCode4(v1 * vI1, 1u);
                        f0 = vmlaq_u32(f0, fc0, w); c0 = vmlaq_u32(c0, coarseOf4(fc0), w);
                        f1 = vmlaq_u32(f1, fc1, w); c1 = vmlaq_u32(c1, coarseOf4(fc1), w);
                        uint32x4_t fc = (uint32x4_t)cellCode4(st, 1u);
                        uint8x8_t b8 = vmovn_u16(vcombine_u16(vmovn_u32(fc), vdup_n_u16(0u)));
                        uint32_t b32 = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
                        __builtin_memcpy(bins + o, &b32, sizeof b32);
                        f0Lanes = vmlaq_u32(f0Lanes, fc, w); c0Lanes = vmlaq_u32(c0Lanes, coarseOf4(fc), w);
                        if (doFastCorr) {
                            float4 p4 = select4(active, oak_load4(previous + o), vZero), vc = oak_load4(chCorr + o);
                            vc = __builtin_elementwise_fma(vTrack, st * p4 - vc, vc);
                            oak_store4(chCorr + o, vc); vMaxCorr = __builtin_elementwise_max(vMaxCorr, vc);
                        }
                        {
                            uint32x4_t wb; __builtin_memcpy(&wb, obs + o, sizeof wb);
                            if (doExact) {
                                uint32x4_t idx2 = vaddq_u32(vdupq_n_u32(OAK_TUPLES_MAX + OAK_OBSERVATION_LIMIT + 1u + o), vStep4);
                                uint32x4_t h = vmulq_n_u32(veorq_u32(vmulq_n_u32(idx2, 0x9E3779B9u), vSelf), 0x01000193u);
                                vst1q_u32(cells + tuples + o, mixHash4(vmulq_n_u32(veorq_u32(h, wb), 0x01000193u)));
                            } else wb &= vdupq_n_u32(OAK_RESPONSE_MASK);
                            uint32x4_t b = veorq_u32(wb, vshrq_n_u32(wb, 16));
                            b = vmulq_n_u32(b, 0x85EBCA6Bu); b = veorq_u32(b, vshrq_n_u32(b, 13));
                            exactLanes = vmlaq_u32(exactLanes, b, w);
                        }
                    }
                }
                float maxCorr = vmaxvq_f32((float32x4_t)vMaxCorr);
                fineSum[0] = vaddvq_u32(f0); coarseSum[0] = vaddvq_u32(c0);
                fineSum[1] = vaddvq_u32(f1); coarseSum[1] = vaddvq_u32(c1);
                encodeFinish(a, x, fineSum, coarseSum, settledSum, vaddvq_u32(f0Lanes), vaddvq_u32(c0Lanes), vaddvq_u32(exactLanes), maxCorr, rate, doExact, doFastCorr);
                encoded = 1;
            } else {
                float4 vMoment = splat4(momentRate), vSettle = splat4(settleRate), vQuarter = splat4(OAK_ELIGIBILITY_DECAY * OAK_ELIGIBILITY_DECAY);
                Trace7 *restrict t7 = a->trace7;
                if (obsN <= 4u) {
                    float4 st = bulk == 4u ? oak_load4(x) : tailStd; uint32x4_t w = vld1q_u32(weight);
                    if (rest == 0u) {
                        for (uint32_t lv = 0u; lv < 7u; lv++, t7++) {
                            float4 vRate = splat4(TRACE_RATE_7[lv]); float *restrict trRow = traces + lv * obsN;
                            uint32x4_t fAcc = vdupq_n_u32(0u), cAcc = fAcc, sAcc = fAcc;
                            oak_store4(trRow, trace7Chunk(t7, st, w, vRate, vMoment, vSettle, vRidge, vZero, vQuarter, &fAcc, &cAcc, &sAcc));
                            fineSum[lv] = vaddvq_u32(fAcc); coarseSum[lv] = vaddvq_u32(cAcc); settledSum[lv] = vaddvq_u32(sAcc);
                        }
                    } else {
                        for (uint32_t lv = 0u; lv < 7u; lv++, t7++) {
                            float4 vRate = splat4(TRACE_RATE_7[lv]); float *restrict trRow = traces + lv * obsN;
                            uint32x4_t fAcc = vdupq_n_u32(0u), cAcc = fAcc, sAcc = fAcc;
                            float4 val = trace7Chunk(t7, st, w, vRate, vMoment, vSettle, vRidge, vZero, vQuarter, &fAcc, &cAcc, &sAcc);
                            trRow[0] = val.x; if (rest > 1u) trRow[1] = val.y; if (rest > 2u) trRow[2] = val.z;
                            fineSum[lv] = vaddvq_u32(fAcc); coarseSum[lv] = vaddvq_u32(cAcc); settledSum[lv] = vaddvq_u32(sAcc);
                        }
                    }
                } else {
                    float4 st0 = oak_load4(x), st1 = bulk == 8u ? oak_load4(x + 4u) : tailStd;
                    uint32x4_t w0 = vld1q_u32(weight), w1 = vld1q_u32(weight + 4u);
                    if (rest == 0u) {
                        for (uint32_t lv = 0u; lv < 7u; lv++, t7 += 2u) {
                            float4 vRate = splat4(TRACE_RATE_7[lv]); float *restrict trRow = traces + lv * obsN;
                            uint32x4_t fAcc = vdupq_n_u32(0u), cAcc = fAcc, sAcc = fAcc;
                            oak_store4(trRow, trace7Chunk(t7, st0, w0, vRate, vMoment, vSettle, vRidge, vZero, vQuarter, &fAcc, &cAcc, &sAcc));
                            oak_store4(trRow + 4u, trace7Chunk(t7 + 1u, st1, w1, vRate, vMoment, vSettle, vRidge, vZero, vQuarter, &fAcc, &cAcc, &sAcc));
                            fineSum[lv] = vaddvq_u32(fAcc); coarseSum[lv] = vaddvq_u32(cAcc); settledSum[lv] = vaddvq_u32(sAcc);
                        }
                    } else {
                        for (uint32_t lv = 0u; lv < 7u; lv++, t7 += 2u) {
                            float4 vRate = splat4(TRACE_RATE_7[lv]); float *restrict trRow = traces + lv * obsN;
                            uint32x4_t fAcc = vdupq_n_u32(0u), cAcc = fAcc, sAcc = fAcc;
                            oak_store4(trRow, trace7Chunk(t7, st0, w0, vRate, vMoment, vSettle, vRidge, vZero, vQuarter, &fAcc, &cAcc, &sAcc));
                            float4 val1 = trace7Chunk(t7 + 1u, st1, w1, vRate, vMoment, vSettle, vRidge, vZero, vQuarter, &fAcc, &cAcc, &sAcc);
                            trRow[4] = val1.x; if (rest > 1u) trRow[5] = val1.y; if (rest > 2u) trRow[6] = val1.z;
                            fineSum[lv] = vaddvq_u32(fAcc); coarseSum[lv] = vaddvq_u32(cAcc); settledSum[lv] = vaddvq_u32(sAcc);
                        }
                    }
                }
            }
            float rwAbs = fabsf(x[obsN + actions]);
            a->featBound[a->fSlot] = (rwAbs <= OAK_F32_GUARD_LO && a->projBound <= OAK_F32_GUARD_MID) ? fmaxf(fmaxf(a->traceBound, rwAbs), 1.0f) : INFINITY;
        } else {
            perceiveSlow(a, obs, x, tailStd, 1, fineSum, coarseSum, settledSum);
        }
    } else {
        float4 tailStd = standardizeTailSlow(a, tail, vInvAge, vFloorRate, vMetaRate, vOneMinusDecay, vAlphaFloor, vRidgeFloor);
        perceiveSlow(a, obs, x, tailStd, 0, fineSum, coarseSum, settledSum);
    }
    if (!encoded) encode(a, x, obs, fineSum, coarseSum, settledSum, traceSafe);
    float *restrict unit = x + g.inputs;
    const float *restrict xPrev2 = features(a, prev2FSlot(a->fSlot));
    int learning = !a->projectionIdle;
    if (g.features < g.inputs + OAK_UNITS) {
        projectSingle(a, x, xPrev2, unit, learning);
        float4 t = oak_tanh4(oak_load4(unit));
        oak_store4(unit, t);
        oak_store4(unit + OAK_UNIT_BLOCK / 2u, t * (float4)vextq_f32((float32x4_t)t, (float32x4_t)t, 1));
        return;
    }
    if (g.fanIn == 16u) projectUnits16(a, x, xPrev2, unit, learning);
    else projectUnits32(a, x, xPrev2, unit, learning);
    uint32_t half = OAK_UNITS / 2u;
    #pragma clang loop unroll(full)
    for (uint32_t k = 0u; k < half; k += 4u) {
        float4 t0 = oak_tanh4(oak_load4(unit + k));
        float4 tRot = (float4)vextq_f32((float32x4_t)t0, (float32x4_t)t0, 1);
        oak_store4(unit + k, t0);
        oak_store4(unit + half + k, t0 * tRot);
    }
}

static inline __attribute__((always_inline)) void evaluateTail(OakAgent *a, OakGeometry g, uint32_t head, uint32_t actions, uint32_t prevCount, float currentValue, float previousValue, float4 qLow, float4 qHigh, int useTd) {
    float avgPrev = a->averageReward, delta = finiteOrZero(a->reward - avgPrev + currentValue - previousValue);
    a->td = delta;
    a->averageReward = keepFinite(avgPrev, avgPrev + g.trackingRate * delta);
    float squareRate = fmaxf(a->invStep, g.trackingRate);
    float tdSq = keepFinite(a->tdSquare, a->tdSquare + squareRate * (delta * delta - a->tdSquare));
    a->tdSquare = tdSq;
    float advPrev = a->advantageCenter, advErr = delta - advPrev, rewardErr = a->reward - avgPrev;
    float rwSq = keepFinite(a->rewardSquare, a->rewardSquare + squareRate * (rewardErr * rewardErr - a->rewardSquare));
    a->rewardSquare = rwSq;
    float rewardGap = a->reward - a->rewardMean;
    a->rewardMean = keepFinite(a->rewardMean, a->rewardMean + squareRate * rewardGap);
    float rwVar = keepFinite(a->rewardVariance, a->rewardVariance + squareRate * (rewardGap * rewardGap - a->rewardVariance));
    a->rewardVariance = rwVar;
    float rv = fmaxf(rwVar, 0.0f) * squareRate;
    float4 rOut = oak_rsqrt4_pos((float4){ tdSq > 0.0f ? tdSq : 1.0f, rv > 0.0f ? rv : 1.0f, 1.0f, 1.0f });
    float tdScale = tdSq > 0.0f ? finiteOrZero(rOut.x) : 0.0f;
    float rvSqrt = rv > 0.0f ? rv * rOut.y : 0.0f;
    a->tdInv = tdScale; a->tdNormalized = finiteOrZero(delta * tdScale);
    float assured = a->rewardMean - rvSqrt;
    float aspPrev = a->stepCount == 0u ? assured : a->aspiration;
    a->aspiration = keepFinite(aspPrev, fmaxf(assured, aspPrev + g.metaRate * (a->rewardMean - aspPrev)));
    float shortfall = finiteOrZero(fmaxf(a->aspiration - a->rewardMean, 0.0f));
    float trust = 1.0f;
    if (__builtin_expect(HEAD_TRUST[head], 0)) { float inf = rwSq * tdScale * tdScale; trust = inf >= 1.0f ? 1.0f : (inf > 0.0f ? finiteOrZero(inf * oak_rsqrt_pos_s(inf)) : 0.0f); }
    float scale = useTd ? tdScale : 1.0f;
    a->advantage = finiteOrZero((advErr - (HEAD_ASPIRE[head] ? shortfall : 0.0f)) * scale * trust);
    a->advantageCenter = keepFinite(advPrev, advPrev + g.trackingRate * advErr);
    float metaInvAge = a->stepCount < OAK_FEATURE_TIMESCALE ? a->invStep : (1.0f / (float)(OAK_FEATURE_TIMESCALE + 1u));
    Channel *meta = a->actorMeta + head;
    if (!a->box || useTd) metaStep(meta, a->advantage, metaInvAge, g.metaRate, g.trackingRate, g.trackingRate * g.trackingRate);
    a->actorStep = meta->alpha * a->advantage * (1.0f / OAK_ACTOR_ALPHA_DENOM);
    oak_store4(a->actorCredit, oak_load4(a->actorCreditStaging));
    a->actorCredit[4] = a->actorCreditStaging[4]; a->actorCredit[5] = a->actorCreditStaging[5];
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
    a->qCellStep = finiteOrZero(g.ridgeFloor * qDelta * oak_rcp_fast_s(1.0f + g.ridgeFloor * (float)prevCount));
    a->qCellAct = a->action;
}

typedef struct { float4 low, highValue, qLow, qHigh; } CellRead;
_Static_assert(OAK_POLICY_MAX < 8u, "");
static inline __attribute__((always_inline)) CellRead evalCells64Body(const CellRow *restrict tab, const CellRow *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n, uint32_t actions) {
    float4 pl0 = splat4(0.0f), pl1 = pl0, ql0 = pl0, ql1 = pl0, qh0 = pl0, qh1 = pl0;
    uint32_t o = 0u;
    const CellRow *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        const CellRow *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        const CellRow *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        pl0 += oak_load4(s0->policy); pl1 += oak_load4(s1->policy);
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
        qh0 += oak_load4(s0->q + 4u); qh1 += oak_load4(s1->q + 4u);
    }
    if (o < obsN) {
        const CellRow *s = ch + bins[o];
        pl0 += oak_load4(s->policy); ql0 += oak_load4(s->q); qh0 += oak_load4(s->q + 4u);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        const CellRow *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        pl0 += oak_load4(s0->policy); pl1 += oak_load4(s1->policy);
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
        qh0 += oak_load4(s0->q + 4u); qh1 += oak_load4(s1->q + 4u);
    }
    if (t < base) {
        const CellRow *s = tab + idx[t];
        pl0 += oak_load4(s->policy); ql0 += oak_load4(s->q); qh0 += oak_load4(s->q + 4u);
        t++;
    }
    float4 qh = qh0 + qh1;
    float value = qh.w;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        const CellRow *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        pl0 += oak_load4(s0->policy); pl1 += oak_load4(s1->policy);
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
        qh += oak_load4(s0->q + 4u) + oak_load4(s1->q + 4u);
    }
    if (t < n) {
        const CellRow *s = tab + idx[t];
        pl0 += oak_load4(s->policy); ql0 += oak_load4(s->q); qh += oak_load4(s->q + 4u);
    }
    float4 pl = pl0 + pl1;
    float4 high = actions == 5u ? (float4){ -(pl.x + pl.y + pl.z + pl.w), 0.0f, 0.0f, 0.0f } : (float4){ qh.z, -(pl.x + pl.y + pl.z + pl.w + qh.z), 0.0f, 0.0f };
    high.w = value;
    return (CellRead){pl, high, ql0 + ql1, qh};
}
static __attribute__((noinline, no_stack_protector)) CellRead evalCells64A5(const CellRow *restrict tab, const CellRow *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n) {
    return evalCells64Body(tab, chTab, bins, obsN, idx, base, n, 5u);
}
static __attribute__((noinline, no_stack_protector)) CellRead evalCells64A6(const CellRow *restrict tab, const CellRow *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n) {
    return evalCells64Body(tab, chTab, bins, obsN, idx, base, n, 6u);
}
static __attribute__((noinline, no_stack_protector)) CellRead evalCells32(const CellRow32 *restrict tab, const CellRow32 *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n) {
    float4 pl0 = splat4(0.0f), pl1 = pl0, ql0 = pl0, ql1 = pl0;
    uint32_t o = 0u;
    const CellRow32 *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        const CellRow32 *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        const CellRow32 *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        pl0 += oak_load4(s0->policy); pl1 += oak_load4(s1->policy);
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
    }
    if (o < obsN) {
        const CellRow32 *s = ch + bins[o];
        pl0 += oak_load4(s->policy); ql0 += oak_load4(s->q);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        const CellRow32 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        pl0 += oak_load4(s0->policy); pl1 += oak_load4(s1->policy);
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
    }
    if (t < base) {
        const CellRow32 *s = tab + idx[t];
        pl0 += oak_load4(s->policy); ql0 += oak_load4(s->q);
        t++;
    }
    float value = ql0.w + ql1.w;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        const CellRow32 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        pl0 += oak_load4(s0->policy); pl1 += oak_load4(s1->policy);
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
    }
    if (t < n) {
        const CellRow32 *s = tab + idx[t];
        pl0 += oak_load4(s->policy); ql0 += oak_load4(s->q);
    }
    return (CellRead){.low = pl0 + pl1, .highValue = {0,0,0,value}, .qLow = ql0 + ql1};
}
static __attribute__((noinline, no_stack_protector)) CellRead evalCells16(const CellRow16 *restrict tab, const CellRow16 *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n) {
    float4 acc0 = splat4(0.0f), acc1 = acc0;
    uint32_t o = 0u;
    const CellRow16 *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        const CellRow16 *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        const CellRow16 *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        acc0 += oak_load4(s0->q); acc1 += oak_load4(s1->q);
    }
    if (o < obsN) {
        const CellRow16 *s = ch + bins[o];
        acc0 += oak_load4(s->q);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        const CellRow16 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        acc0 += oak_load4(s0->q); acc1 += oak_load4(s1->q);
    }
    if (t < base) {
        const CellRow16 *s = tab + idx[t];
        acc0 += oak_load4(s->q);
        t++;
    }
    float value = acc0.z + acc1.z;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        const CellRow16 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        acc0 += oak_load4(s0->q); acc1 += oak_load4(s1->q);
    }
    if (t < n) {
        const CellRow16 *s = tab + idx[t];
        acc0 += oak_load4(s->q);
    }
    float4 tot = acc0 + acc1;
    return (CellRead){.low = {tot.w, -tot.w}, .highValue = {0,0,0,value}, .qLow = {tot.x, tot.y}};
}
static __attribute__((noinline, no_stack_protector)) CellRead evalCells32A4(const CellRow32A4 *restrict tab, const CellRow32A4 *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n) {
    float4 ql0 = splat4(0.0f), ql1 = ql0, pv0 = ql0, pv1 = ql0;
    uint32_t o = 0u;
    const CellRow32A4 *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        const CellRow32A4 *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        const CellRow32A4 *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
        pv0 += oak_load4(s0->policy); pv1 += oak_load4(s1->policy);
    }
    if (o < obsN) {
        const CellRow32A4 *s = ch + bins[o];
        ql0 += oak_load4(s->q); pv0 += oak_load4(s->policy);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        const CellRow32A4 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
        pv0 += oak_load4(s0->policy); pv1 += oak_load4(s1->policy);
    }
    if (t < base) {
        const CellRow32A4 *s = tab + idx[t];
        ql0 += oak_load4(s->q); pv0 += oak_load4(s->policy);
        t++;
    }
    float value = pv0.w + pv1.w;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        const CellRow32A4 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        ql0 += oak_load4(s0->q); ql1 += oak_load4(s1->q);
        pv0 += oak_load4(s0->policy); pv1 += oak_load4(s1->policy);
    }
    if (t < n) {
        const CellRow32A4 *s = tab + idx[t];
        ql0 += oak_load4(s->q); pv0 += oak_load4(s->policy);
    }
    float4 pTot = pv0 + pv1;
    pTot.w = -(pTot.x + pTot.y + pTot.z);
    return (CellRead){.low = pTot, .highValue = {0,0,0,value}, .qLow = ql0 + ql1};
}
static __attribute__((noinline, no_stack_protector)) CellRead evalCellsBox16(const BoxCellRow16 *restrict tab, const float *restrict chVal, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t tuples) {
    float cv = 0.0f;
    for (uint32_t o = 0u; o < obsN; o++) cv += chVal[o * OAK_CH_BINS + bins[o]];
    float4 pv0 = splat4(0.0f), pv1 = pv0;
    pv0.w = cv;
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= tuples; t += 2u) {
        const BoxCellRow16 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        pv0 += oak_load4(s0->policy); pv1 += oak_load4(s1->policy);
    }
    if (t < tuples) {
        const BoxCellRow16 *s = tab + idx[t];
        pv0 += oak_load4(s->policy);
    }
    float4 pv = pv0 + pv1;
    float value = pv.w;
    pv.w = 0.0f;
    return (CellRead){.low = pv, .highValue = {0,0,0,value}};
}
static __attribute__((noinline, no_stack_protector)) CellRead evalCellsBox32(const BoxCellRow32 *restrict tab, const float *restrict chVal, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t tuples) {
    float cv = 0.0f;
    for (uint32_t o = 0u; o < obsN; o++) cv += chVal[o * OAK_CH_BINS + bins[o]];
    float4 pl = splat4(0.0f), ph = splat4(0.0f);
    ph.w = cv;
    uint32_t t = 0u;
    for (; t < tuples; t++) {
        const BoxCellRow32 *s = tab + idx[t];
        pl += oak_load4(s->policy); ph += oak_load4(s->policy + 4u);
    }
    return (CellRead){.low = pl, .highValue = ph};
}

static __attribute__((noinline, no_stack_protector, preserve_none)) void evaluate(OakAgent *a) {
    OakGeometry g = a->g;
    uint32_t count = g.features, actions = a->actionCount, rows = policyRows(a), head = a->learner;
    const uint32_t *curCells = a->cellActive + a->slot * OAK_CELLS;
    uint32_t obsN = a->observationCount, tuples = g.tuples, base = a->box ? tuples : tuples + obsN;
    const float *current = features(a, a->fSlot), *vw = (const float *)opaque(a->valueWeight), *p0 = (const float *)opaque(a->policy);
    float currentValue = 0.0f, logits[6] = { 0.0f };
    if (rows == 1u) evalLinearSpec(vw, p0, current, count, 1u, &currentValue, logits);
    else if (rows == 2u) evalLinearSpec(vw, p0, current, count, 2u, &currentValue, logits);
    else if (rows == 3u) evalLinearSpec(vw, p0, current, count, 3u, &currentValue, logits);
    else if (rows == 4u) evalLinearSpec(vw, p0, current, count, 4u, &currentValue, logits);
    else if (rows == 5u) evalLinearSpec(vw, p0, current, count, 5u, &currentValue, logits);
    else evalLinearSpec(vw, p0, current, count, 6u, &currentValue, logits);
    float previousValue = a->previousValue;
    CellRead cells;
    const uint8_t *curBins = a->obsBin + a->slot * OAK_OBSERVATION_LIMIT;
    uint32_t cellCount = base + a->tapCount[a->slot];
    uint32_t prevCount = base + obsN + a->tapCount[1u - a->slot];
    if (!a->box) {
        if (actions <= 2u) cells = evalCells16(a->cell16, a->chCell16, curBins, obsN, curCells, base, cellCount);
        else if (actions == 3u) cells = evalCells32(a->cell32, a->chCell32, curBins, obsN, curCells, base, cellCount);
        else if (actions == 4u) cells = evalCells32A4(a->cell32a4, a->chCell32a4, curBins, obsN, curCells, base, cellCount);
        else if (actions == 5u) cells = evalCells64A5(a->cell, a->chCell, curBins, obsN, curCells, base, cellCount);
        else cells = evalCells64A6(a->cell, a->chCell, curBins, obsN, curCells, base, cellCount);
    } else {
        if (actions <= 3u) cells = evalCellsBox16(a->boxCell16, a->chVal, curBins, obsN, curCells, tuples);
        else cells = evalCellsBox32(a->boxCell32, a->chVal, curBins, obsN, curCells, tuples);
    }
    float4 cellLow = cells.low, cellHigh = cells.highValue, qLow = cells.qLow, qHigh = cells.qHigh;
    float cellVal = cells.highValue.w;
    a->cellVal = cellVal;
    currentValue += cellVal;
    if (a->stepCount > 0u) previousValue = a->priorValue;
    int useTd = HEAD_SCALE[head] == SCALE_TD || (a->box && HEAD_NATURAL[head]);
    evaluateTail(a, g, head, actions, prevCount, currentValue, previousValue, qLow, qHigh, useTd);
    float4 linLo = { logits[0], logits[1], logits[2], logits[3] };
    lane4 rLo = (lane4)vcltq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vdupq_n_u32(rows));
    oak_store4(a->logit, select4(rLo, linLo + cellLow, cellLow));
    if (actions > 4u) {
        a->logit[4] = rows > 4u ? logits[4] + cellHigh.x : cellHigh.x;
        if (actions > 5u) a->logit[5] = rows > 5u ? logits[5] + cellHigh.y : cellHigh.y;
    }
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
static const uint16x4_t laneBit16_4 = { 1u, 2u, 4u, 8u };
static const uint8x8_t laneIndex8 = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
static inline uint32_t visitedActions(const TableRowHead *row) {
    uint16x8_t v; __builtin_memcpy(&v, (const char *)row + __builtin_offsetof(TableRowHead, visits) + sizeof row->visits - sizeof v, sizeof v);
    return vaddvq_u16(vandq_u16(vtstq_u16(v, v), laneBit16)) >> (sizeof v / sizeof(uint16_t) - OAK_POLICY_MAX);
}
static inline uint32_t visitedActions32(const HistRow32 *row) {
    uint16x4_t v; __builtin_memcpy(&v, row->visits, sizeof v);
    return vaddv_u16(vand_u16(vtst_u16(v, v), laneBit16_4));
}
static inline uint32_t untriedActions(const TableRowHead *row, uint32_t actions) { return ~visitedActions(row) & ((1u << actions) - 1u); }
static inline uint32_t untriedActions32(const HistRow32 *row, uint32_t actions) { return ~visitedActions32(row) & ((1u << actions) - 1u); }
static inline uint32_t knownUntried(const TableRowHead *row, uint32_t tag, uint32_t actions) { return row->owner == tag ? untriedActions(row, actions) : (1u << actions) - 1u; }
static inline uint32_t knownUntried32(const HistRow32 *row, uint32_t tag, uint32_t actions) { return row->owner == tag ? untriedActions32(row, actions) : (1u << actions) - 1u; }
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
static inline uint32_t nearestDistance32(const HistRow32 *row, uint32_t actions) {
    uint32_t dw; __builtin_memcpy(&dw, row->distance, sizeof dw);
    uint8x8_t d = vreinterpret_u8_u32((uint32x2_t){ dw, ~0u });
    return vminv_u8(vorr_u8(d, vcge_u8(laneIndex8, vdup_n_u8((uint8_t)actions))));
}
static inline uint32_t underActions(const ExactRow *ex, uint32_t actions) {
    uint16x8_t v;
    __builtin_memcpy(&v, (const char *)&ex->h + __builtin_offsetof(TableRowHead, visits) + sizeof ex->h.visits - sizeof v, sizeof v);
    uint16x8_t counts = vandq_u16(v, vdupq_n_u16(VISIT_COUNT));
    uint32_t u = vaddvq_u16(vandq_u16(vcltq_u16(counts, vdupq_n_u16(OAK_DYNA_QUEUE)), laneBit16)) >> (sizeof v / sizeof(uint16_t) - OAK_POLICY_MAX);
    return u & ((1u << actions) - 1u);
}
static inline __attribute__((always_inline)) void psPush(OakAgent *a, uint32_t cell, uint32_t tag, float prio) {
    if (!(prio > 0.0f) || !isfinite(prio)) return;
    uint32_t count = a->psCount;
    if (count < OAK_DYNA_QUEUE) {
        for (uint32_t i = 0u; i < count; i++)
            if (a->psCell[i] == cell && a->psTag[i] == tag) { if (prio > a->psPrio[i]) a->psPrio[i] = prio; return; }
        a->psCell[count] = (uint16_t)cell; a->psTag[count] = tag; a->psPrio[count] = prio; a->psCount = count + 1u;
        return;
    }
    uint32_t minIdx = 0u; float minVal = INFINITY;
    for (uint32_t i = 0u; i < OAK_DYNA_QUEUE; i++) {
        if (a->psCell[i] == cell && a->psTag[i] == tag) { if (prio > a->psPrio[i]) a->psPrio[i] = prio; return; }
        if (a->psPrio[i] < minVal) { minVal = a->psPrio[i]; minIdx = i; }
    }
    if (prio > minVal) { a->psCell[minIdx] = (uint16_t)cell; a->psTag[minIdx] = tag; a->psPrio[minIdx] = prio; }
}
static inline void recordPredecessor(ExactRow *dst, uint32_t prevCell, uint32_t act) {
    uint32_t meta = dst->predMeta, count = (meta >> 12u) & 7u;
    for (uint32_t i = 0u; i < count; i++) if (dst->predCell[i] == prevCell && ((meta >> (3u * i)) & 7u) == act) return;
    if (count < OAK_DYNA_PREDS) { dst->predCell[count] = (uint16_t)prevCell; dst->predMeta = (uint16_t)(((count + 1u) << 12u) | (meta & 0x0fffu) | (act << (3u * count))); }
    else { for (uint32_t i = 0u; i < 3u; i++) dst->predCell[i] = dst->predCell[i + 1u]; dst->predCell[3] = (uint16_t)prevCell; dst->predMeta = (uint16_t)((OAK_DYNA_PREDS << 12u) | ((meta & 0x0fffu) >> 3u) | (act << 9u)); }
}
static void claimRow(OakAgent *a, uint32_t key, uint32_t cell, TableRowHead *row, uint32_t tag) {
    uint32_t actions = a->actionCount, untried = untriedActions(row, actions), hadOwner = row->owner != 0u;
    int track = key == 0u && a->exactHit >= a->g.ridgeFloor && a->qTried[0] < OAK_EXACT;
    if (untried != (1u << actions) - 1u) a->qOpen[key] -= (uint32_t)__builtin_popcount(untried);
    for (uint32_t d = 0u; d < actions; d++) {
        if (((untried >> d) & 1u) == 0u) { a->qTried[key] -= 1u; a->qSum[key] -= row->q[d]; if (track && (row->visits[d] & VISIT_COUNT) < OAK_DYNA_QUEUE && a->qUnder > 0u) a->qUnder -= 1u; }
        row->q[d] = 0.0f; row->visits[d] = 0u;
        if (track) { ExactRow *ex = &a->exactTable[cell]; ex->modelProb[d][0] = ex->modelProb[d][1] = ex->modelProb[d][2] = 0u; }
    }
    if (key == 0u && hadOwner) a->exactTable[cell].predMeta = 0u;
    row->owner = tag;
    a->invQTried[key] = a->qTried[key] > 0u ? 1.0f / (float)a->qTried[key] : 0.0f;
}
static inline void claimRowHist32(OakAgent *a, HistRow32 *row, uint32_t tag) {
    uint32_t actions = a->actionCount, mask = (1u << actions) - 1u, untried = untriedActions32(row, actions);
    if (untried != mask) a->qOpen[1] -= (uint32_t)__builtin_popcount(untried);
    for (uint32_t d = 0u; d < actions; d++) {
        if (((untried >> d) & 1u) == 0u) { a->qTried[1] -= 1u; a->qSum[1] -= row->q[d]; }
        row->q[d] = 0.0f; row->visits[d] = 0u;
    }
    row->owner = tag;
    a->invQTried[1] = a->qTried[1] > 0u ? 1.0f / (float)a->qTried[1] : 0.0f;
}

static __attribute__((noinline, no_stack_protector)) void dynaSweep(OakAgent *a) {
    uint32_t actions = a->actionCount, minCov = 255u - (255u / OAK_DYNA_QUEUE);
    float threshSq = a->qNoise[0] * (1.0f / (float)OAK_DYNA_QUEUE);
    for (uint32_t iter = 0u; iter < OAK_DYNA_STEPS && a->psCount > 0u; iter++) {
        uint32_t count = a->psCount, bestIdx = 0u; float bestPrio = a->psPrio[0];
        for (uint32_t i = 1u; i < count; i++) if (a->psPrio[i] > bestPrio) { bestPrio = a->psPrio[i]; bestIdx = i; }
        uint32_t cell = a->psCell[bestIdx], tag = a->psTag[bestIdx];
        a->psCount = --count;
        if (bestIdx < count) { a->psCell[bestIdx] = a->psCell[count]; a->psTag[bestIdx] = a->psTag[count]; a->psPrio[bestIdx] = a->psPrio[count]; }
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
            if (move * move > threshSq && (pex->predMeta >> 12u) != 0u) psPush(a, pCell, pTag, move);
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
    uint32_t trackModel = a->exactHit >= a->g.ridgeFloor && a->qTried[0] < OAK_EXACT;
    uint32_t wasUnder = (key == 0u && trackModel && !firstTry && seen < OAK_DYNA_QUEUE) ? 1u : 0u;
    uint32_t prevUntried = untriedActions(row, actions);
    if (firstTry) {
        if (prevUntried == (1u << actions) - 1u) a->qOpen[key] += actions - 1u; else a->qOpen[key] -= 1u;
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
        float newLow = oak_clamp(low * ((rawV >> 15u) == falling ? a->tableGrow : a->tableShrink), a->g.trackingRate, 1.0f / (float)OAK_DYNA_QUEUE);
        if (newLow != low) { low = newLow; a->tableFloor[key] = low; a->tableHorizon[key] = 2.0f / low - 1.0f; }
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
    if (firstTry) ex->modelReward[act] = finiteOrZero(a->reward);
    else ex->modelReward[act] = keepFinite(ex->modelReward[act], ex->modelReward[act] + mr * (a->reward - ex->modelReward[act]));
    if (firstTry) {
        if (next == previous) { ex->modelProb[act][2] = 255u; ex->modelProb[act][0] = ex->modelProb[act][1] = 0u; }
        else { ex->modelNext[act][0] = (uint16_t)next; ex->modelTag[act][0] = tag8(nextTag); ex->modelProb[act][0] = 255u; ex->modelProb[act][1] = ex->modelProb[act][2] = 0u; newBranch = 1u; }
    } else if (next == previous && ex->modelProb[act][2] == 255u) {
    } else if (next != previous && ex->modelProb[act][0] == 255u && ex->modelNext[act][0] == next && ex->modelTag[act][0] == tag8(nextTag)) {
    } else {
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
        if ((ex->predMeta >> 12u) != 0u) psPush(a, previous, previousTag, prio);
        if (shift && previous != next && (a->exactTable[next].predMeta >> 12u) != 0u) psPush(a, next, nextTag, prio);
    }
    if (a->psCount > 0u) dynaSweep(a);
}
static inline __attribute__((always_inline)) void learnHistTable32(OakAgent *a) {
    uint32_t actions = a->actionCount, act = a->action;
    uint32_t previous = a->qCell[(1u - a->slot) * OAK_KEYS + 1u], next = a->qCell[a->slot * OAK_KEYS + 1u];
    uint32_t previousTag = a->qTag[(1u - a->slot) * OAK_KEYS + 1u], nextTag = a->qTag[a->slot * OAK_KEYS + 1u];
    HistRow32 *row = &a->histTable32[previous];
    const HistRow32 *successor = &a->histTable32[next];
    uint32_t prevClaimed = row->owner != previousTag;
    if (prevClaimed) claimRowHist32(a, row, previousTag);
    uint32_t mask = (1u << actions) - 1u;
    uint32_t nextUntried = 1u;
    float nextBest = 0.0f;
    if (successor->owner == nextTag) {
        uint16x4_t missing = vceqz_u16(vld1_u16(successor->visits));
        uint64_t bits = vget_lane_u64(vreinterpret_u64_u16(missing), 0);
        nextUntried = (bits << ((4u-actions) * 16u)) != 0u;
        uint32x4_t absent = vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u16(missing)));
        float best = vmaxnmvq_f32(vbslq_f32(absent, vdupq_n_f32(-INFINITY), vld1q_f32(successor->q)));
        nextBest = best == -INFINITY ? 0.0f : best;
    }
    uint32_t rawV = row->visits[act], seen = rawV & VISIT_COUNT, firstTry = seen == 0u;
    uint32_t prevUntried = untriedActions32(row, actions);
    if (firstTry) {
        if (prevUntried == mask) a->qOpen[1] += actions - 1u; else a->qOpen[1] -= 1u;
        a->qTried[1] += 1u;
        a->invQTried[1] = 1.0f / (float)a->qTried[1];
    }
    uint32_t visitsInt = seen < VISIT_COUNT ? seen + 1u : VISIT_COUNT;
    float old = row->q[act];
    float avg = a->qSum[1] * a->invQTried[1];
    float delta = finiteOrZero(a->reward - avg + nextBest - old);
    uint32_t falling = delta < 0.0f;
    float low = a->tableFloor[1];
    if ((float)seen * low >= 1.0f) {
        float newLow = oak_clamp(low * ((rawV >> 15u) == falling ? a->tableGrow : a->tableShrink), a->g.trackingRate, 1.0f / (float)OAK_DYNA_QUEUE);
        if (newLow != low) { low = newLow; a->tableFloor[1] = low; a->tableHorizon[1] = 2.0f / low - 1.0f; }
    }
    float invVisits = visitsInt <= OAK_FEATURE_TIMESCALE ? INV_VISITS[visitsInt] : 0.0f;
    float step = fmaxf(low, invVisits), updated = keepFinite(old, old + step * delta);
    row->visits[act] = (uint16_t)(visitsInt | (falling << 15u));
    row->q[act] = updated; a->qSum[1] += updated - old;
    a->qNoise[1] = keepFinite(a->qNoise[1], a->qNoise[1] + a->g.trackingRate * (delta * delta - a->qNoise[1]));
    if (prevClaimed) { uint32_t ff = ~0u; __builtin_memcpy(row->distance, &ff, 4u); }
    uint32_t nd = nextUntried ? 1u : 255u;
    if (!nextUntried && a->qOpen[1]) {
        uint32_t s = nearestDistance32(successor, actions);
        if (s < 254u) nd = s + 1u;
    }
    row->distance[act] = (uint8_t)nd;
}
static __attribute__((noinline, no_stack_protector, preserve_none)) void learnHistTable(OakAgent *a) {
    a->histReadyOnce = 1u;
    if (a->actionCount <= 4u) learnHistTable32(a);
    else learnTableKey(a, 1u, 0);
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
    if (a->histValid[a->slot]) {
        uint32_t cell = a->qCell[a->slot * OAK_KEYS + 1u];
        if (__builtin_expect(firstUse(a->activeHistory, cell), 0)) {
            if (a->actionCount <= 4u) __builtin_memset(a->histTable32+cell,0,sizeof *a->histTable32);
            else __builtin_memset(a->histTable+cell,0,sizeof *a->histTable);
        }
    }
    int histReady = a->histValid[0] && a->histValid[1] && a->exactHit >= a->g.ridgeFloor && a->qTried[0] < OAK_EXACT;
    learnExactTable(a);
    if (histReady) learnHistTable(a);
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

static inline uint32_t greedyTablePick(const TableRowHead *row, uint32_t actions, const float *policy, float noise, float horizon) {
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
static inline uint32_t greedyTablePick32(const HistRow32 *row, uint32_t actions, const float *policy, float noise, float horizon) {
    __builtin_assume(actions >= 2u && actions <= 4u);
    uint32_t first = 0u;
    for (uint32_t d = 1u; d < actions; d++) if (row->q[d] > row->q[first]) first = d;
    uint32x4_t vAct = vdupq_n_u32(actions), vFirst = vdupq_n_u32(first), mMask = vdupq_n_u32(VISIT_COUNT);
    float32x4_t vOne = vdupq_n_f32(1.0f), vZero = vdupq_n_f32(0.0f), vHor = vdupq_n_f32(horizon);
    uint16x4_t vis4; __builtin_memcpy(&vis4, row->visits, sizeof vis4);
    uint32x4_t liveLo = vcltq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vAct);
    float32x4_t pLo = vld1q_f32(policy), qLo = vld1q_f32(row->q);
    float32x4_t wLo = vsubq_f32(vbslq_f32(vceqq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vFirst), vOne, vZero), pLo);
    float32x4_t denLo = vminq_f32(vcvtq_f32_u32(vandq_u32(vmovl_u16(vis4), mMask)), vHor);
    float32x4_t tLo = vbslq_f32(liveLo, vmulq_f32(vmulq_f32(wLo, wLo), (float32x4_t)oak_rcp4_fast((float4)denLo)), vZero);
    float32x4_t pqLo = vbslq_f32(liveLo, vmulq_f32(pLo, qLo), vZero);
    float gap = row->q[first] - oak_sum4((float4)pqLo), spread = oak_sum4((float4)tLo);
    return gap * gap > noise * spread ? first : OAK_POLICY_MAX;
}
static __attribute__((noinline, no_stack_protector)) void loadTieWords(uint32_t seed, uint32_t step, uint32_t actions, uint32_t words[8]) {
    u4 rw = philox4x32(seed, RNG_STREAM_ACT, step, 1u, 0u, 0u);
    u4 rw1 = actions > 4u ? philox4x32(seed, RNG_STREAM_ACT, step, 2u, 0u, 0u) : rw;
    words[0] = rw.x; words[1] = rw.y; words[2] = rw.z; words[3] = rw.w;
    words[4] = rw1.x; words[5] = rw1.y; words[6] = rw1.z; words[7] = rw1.w;
}
static inline uint32_t tableAction(const OakAgent *a, uint32_t arm, uint32_t seed, uint32_t step, const float *policy, float *behaviour) {
    uint32_t actions = a->actionCount, key = TABLE_KEY[arm];
    if (key == 0u ? !a->exactReady : (!a->histReadyOnce || !a->histValid[a->slot])) return OAK_POLICY_MAX;
    uint32_t cell = a->qCell[a->slot * OAK_KEYS + key], tag = a->qTag[a->slot * OAK_KEYS + key];
    if (key != 0u && actions <= 4u) {
        const HistRow32 *hrow32 = &a->histTable32[cell];
        uint32_t unknown = knownUntried32(hrow32, tag, actions);
        if (TABLE_MODE[arm] == TABLE_GREEDY) {
            if (unknown) return OAK_POLICY_MAX;
            uint32_t pick = greedyTablePick32(hrow32, actions, policy, a->qNoise[1], a->tableHorizon[1]);
            if (pick < actions) *behaviour = 1.0f;
            return pick;
        }
        if (unknown == (1u << actions) - 1u) return OAK_POLICY_MAX;
        uint32_t words[8];
        loadTieWords(seed, step, actions, words);
        uint32_t nearest = a->qOpen[1] ? nearestDistance32(hrow32, actions) : 255u, frontier = 0u;
        for (uint32_t d = 0u; d < actions && TABLE_MODE[arm] == TABLE_FRONTIER; d++) frontier |= (nearest < 255u && hrow32->distance[d] == nearest ? 1u : 0u) << d;
        uint32_t pool = unknown ? unknown : frontier ? frontier : (1u << actions) - 1u;
        *behaviour = unknown ? 1.0f / (float)__builtin_popcount(unknown) : 1.0f;
        uint32_t chosen = 0u, chosenWord = 0u; float best = -INFINITY;
        for (uint32_t d = 0u; d < actions; d++) {
            if (((pool >> d) & 1u) == 0u) continue;
            float val = unknown ? 0.0f : hrow32->q[d];
            if (val > best || (val == best && words[d] > chosenWord)) { best = val; chosenWord = words[d]; chosen = d; }
        }
        return chosen;
    }
    const TableRowHead *row = tableRowConst(a, key, cell);
    uint32_t unknown = knownUntried(row, tag, actions);
    if (TABLE_MODE[arm] == TABLE_GREEDY) {
        if (unknown) return OAK_POLICY_MAX;
        uint32_t pick = greedyTablePick(row, actions, policy, a->qNoise[key], a->tableHorizon[key]);
        if (pick < actions) *behaviour = 1.0f;
        return pick;
    }
    if (unknown == (1u << actions) - 1u) return OAK_POLICY_MAX;
    uint32_t words[8];
    loadTieWords(seed, step, actions, words);
    const HistRow *hrow = &a->histTable[cell];
    uint32_t nearest = a->qOpen[key] ? nearestDistance(hrow, actions) : 255u, frontier = 0u;
    for (uint32_t d = 0u; d < actions && TABLE_MODE[arm] == TABLE_FRONTIER; d++) frontier |= (nearest < 255u && hrow->distance[d] == nearest ? 1u : 0u) << d;
    uint32_t pool = unknown ? unknown : frontier ? frontier : (1u << actions) - 1u;
    *behaviour = unknown ? 1.0f / (float)__builtin_popcount(unknown) : 1.0f;
    uint32_t chosen = 0u, chosenWord = 0u; float best = -INFINITY;
    for (uint32_t d = 0u; d < actions; d++) {
        if (((pool >> d) & 1u) == 0u) continue;
        float val = unknown ? 0.0f : row->q[d];
        if (val > best || (val == best && words[d] > chosenWord)) { best = val; chosenWord = words[d]; chosen = d; }
    }
    return chosen;
}
static __attribute__((noinline, no_stack_protector)) uint32_t planAction(OakAgent *a, uint32_t seed, uint32_t step, const float *policy) {
    if (!a->exactReady) return OAK_POLICY_MAX;
    uint32_t actions = a->actionCount, start = a->qCell[a->slot * OAK_KEYS], startTag = a->qTag[a->slot * OAK_KEYS];
    uint32_t startUntried = knownUntried(&a->exactTable[start].h, startTag, actions);
    if (a->planLength && a->planCells[a->planLength - 1u] == start && startUntried != (1u << actions) - 1u) return a->planActions[--a->planLength];
    a->planLength = 0u;
    if (startUntried == (1u << actions) - 1u) return OAK_POLICY_MAX;
    uint32_t stStamp = a->planGeneration != 0u ? a->planNode[start].stamp : 0u;
    uint32_t openOk = a->qOpen[0] > 0u && (a->planOpenMissGen == 0u || stStamp != a->planOpenMissGen);
    uint32_t underOk = a->qUnder > 0u && (a->planUnderMissGen == 0u || stStamp != a->planUnderMissGen);
    uint32_t target = OAK_EXACT, targetAction = 0u, mode = (a->exactHit >= a->g.ridgeFloor && a->qTried[0] < OAK_EXACT) ? (openOk ? 1u : underOk ? 2u : 0u) : 0u;
    if (mode > 0u) {
        if (a->planGeneration == 0u) __builtin_memset(a->planNode, 0, sizeof a->planNode);
        uint32_t gen = ++a->planGeneration, head = 0u, tail = 1u, minProb = 255u / (1u + OAK_TAP_LEVELS);
        uint32_t words[8]; int haveWords = 0;
        a->planQueue[0] = (uint16_t)start; a->planNode[start].stamp = gen;
        while (head < tail && target == OAK_EXACT) {
            uint32_t cell = a->planQueue[head++]; const ExactRow *ex = &a->exactTable[cell];
            uint32_t want = mode == 1u ? untriedActions(&ex->h, actions) : underActions(ex, actions), pick = 0u;
            if (want) {
                if (!haveWords) { loadTieWords(seed, step, actions, words); haveWords = 1; }
                for (uint32_t d = 0u; d < actions; d++)
                    if (((want >> d) & 1u) && (target == OAK_EXACT || words[d] > pick)) { pick = words[d]; target = cell; targetAction = d; }
            }
            if (want || tail == OAK_PLAN_BUDGET) continue;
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
                if (a->planNode[next].stamp == gen) continue;
                uint32_t owner = a->exactTable[next].h.owner;
                if (owner && tag8(owner) != ex->modelTag[d][b]) continue;
                a->planNode[next] = (PlanNode){ gen, (uint16_t)cell, (uint8_t)d, 0u };
                a->planQueue[tail++] = (uint16_t)next;
            }
        }
        if (target == OAK_EXACT && tail < OAK_PLAN_BUDGET) {
            if (mode == 1u) a->planOpenMissGen = gen;
            else a->planUnderMissGen = gen;
        }
    }
    if (target == OAK_EXACT) return greedyTablePick(&a->exactTable[start].h, actions, policy, a->qNoise[0], a->tableHorizon[0]);
    uint32_t len = 0u;
    for (;;) {
        a->planCells[len] = (uint16_t)target;
        a->planActions[len] = (uint8_t)targetAction;
        if (target == start) break;
        targetAction = a->planNode[target].action;
        target = a->planNode[target].parent;
        len++;
    }
    a->planLength = len;
    return targetAction;
}

static __attribute__((noinline, no_stack_protector)) void sampleBoxAction(OakAgent *a, uint32_t seed, uint32_t step, float *ctrl) {
    uint32_t actions = a->actionCount, head = a->learner, j = step & 3u;
    a->sampleNoise = HEAD_NATURAL[head] ? a->boxSigma[1] : a->boxSigma[0];
    float sigma = a->sampleNoise * a->localSigma;
    if (__builtin_expect(j == 0u, 0)) {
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
    oak_store4(a->actionSignal, cLo); oak_store4(a->actorCreditStaging, crLo);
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
        a->actionSignal[4] = ctrl[4] = cHi.x; a->actorCreditStaging[4] = crHi.x;
        if (actions > 5u) { a->actionSignal[5] = ctrl[5] = cHi.y; a->actorCreditStaging[5] = crHi.y; }
    }
}
static __attribute__((noinline, no_stack_protector)) uint32_t sampleTableAction(OakAgent *a, uint32_t seed, uint32_t step, const float *weight, float invTotal, uint32_t sampled, float *behaviour) {
    uint32_t actions = a->actionCount, arm = a->activeHead - OAK_HEADS;
    __builtin_assume(actions >= 2u && actions <= OAK_POLICY_MAX);
    _Alignas(16) float policy[8];
    float4 vInv = splat4(invTotal);
    oak_store4(policy, oak_load4(weight) * vInv);
    if (actions > 4u) oak_store4(policy + 4u, oak_load4(weight + 4u) * vInv);
    uint32_t chosen;
    if (TABLE_MODE[arm] == TABLE_CELLQ) chosen = cellQAction(a, policy, behaviour);
    else if (TABLE_MODE[arm] == TABLE_PLAN) { chosen = planAction(a, seed, step, policy); if (chosen < actions) *behaviour = 1.0f; }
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
    float behaviour = weight[sampled] * invTotal;
    if (a->activeHead >= OAK_HEADS) {
        if (a->activeHead == OAK_HEADS + 4u || (a->exactReady && a->exactHit >= a->g.ridgeFloor)) {
            sampled = sampleTableAction(a, seed, step, weight, invTotal, sampled, &behaviour);
        } else if (a->activeHead == OAK_HEADS) {
            uint32_t best = 0u;
            for (uint32_t d = 1u; d < actions; d++) if (weight[d] > weight[best]) best = d;
            if (weight[best] * 2.0f >= total * (1.0f + a->invActions)) { sampled = best; behaviour = 1.0f; }
        } else if (a->activeHead == OAK_HEADS + 1u) {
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
    float chosen = weight[sampled] * invTotal, ratio = 1.0f;
    if (a->activeHead >= OAK_HEADS) ratio = (behaviour == 1.0f) ? chosen : ((chosen == behaviour && chosen > 0.0f) ? 1.0f : chosen / behaviour);
    uint32x4_t vAct = vdupq_n_u32(actions), vSam = vdupq_n_u32(sampled);
    uint32x4_t idxLo = { 0u, 1u, 2u, 3u }, idxHi = { 4u, 5u, 6u, 7u };
    lane4 lLo = (lane4)vcltq_u32(idxLo, vAct), lHi = (lane4)vcltq_u32(idxHi, vAct);
    lane4 hitLo = (lane4)vceqq_u32(idxLo, vSam), hitHi = (lane4)vceqq_u32(idxHi, vSam);
    float4 vInv = splat4(invTotal), vOne = splat4(1.0f), vZero = splat4(0.0f);
    float4 sigLo = select4(lLo, select4(hitLo, vOne, vZero) - wLo * vInv, vZero);
    float4 sigHi = select4(lHi, select4(hitHi, vOne, vZero) - wHi * vInv, vZero);
    oak_store4(a->actionSignal, sigLo); a->actionSignal[4] = sigHi.x; a->actionSignal[5] = sigHi.y;
    if (HEAD_NATURAL[a->learner]) {
        float natHit = ratio * finiteOrZero((oak_rcp_fast_s(chosen) - 1.0f) * a->invActions);
        float natMiss = -natHit * a->invActionsM1;
        float4 vHit = splat4(natHit), vMiss = splat4(natMiss);
        oak_store4(a->actorCreditStaging, select4(lLo, select4(hitLo, vHit, vMiss), vZero));
        float4 crHi = select4(lHi, select4(hitHi, vHit, vMiss), vZero);
        a->actorCreditStaging[4] = crHi.x; a->actorCreditStaging[5] = crHi.y;
    } else {
        float4 vRat = splat4(ratio);
        oak_store4(a->actorCreditStaging, vRat * sigLo);
        float4 crHi = vRat * sigHi;
        a->actorCreditStaging[4] = crHi.x; a->actorCreditStaging[5] = crHi.y;
    }
}
static __attribute__((noinline, no_stack_protector, preserve_none)) void sampleAction(OakAgent *a, uint32_t seed, uint32_t step, float *ctrl) {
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
    if (actions == 2u) { drawAction(a, seed, step, ctrl, rWord, 2u); return; }
    if (actions == 3u) { drawAction(a, seed, step, ctrl, rWord, 3u); return; }
    if (actions == 4u) { drawAction(a, seed, step, ctrl, rWord, 4u); return; }
    if (actions == 5u) { drawAction(a, seed, step, ctrl, rWord, 5u); return; }
    drawAction(a, seed, step, ctrl, rWord, 6u);
}

static __attribute__((noinline, no_stack_protector)) void updateCellRowsFast64(CellRow *restrict tab, CellRow *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n, uint32_t qAct, float vD, float qS, float4 sL, float s4) {
    float4 qLo = select4((lane4)((lane4){ 0u, 1u, 2u, 3u } == qAct), splat4(qS), splat4(-0.0f));
    float4 qHi = select4((lane4)((lane4){ 4u, 5u, 6u, 7u } == qAct), splat4(qS), splat4(-0.0f));
    qHi.z = s4;
    float4 qHiVal = qHi;
    qHiVal.w = vD;
    uint32_t o = 0u;
    CellRow *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        CellRow *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        CellRow *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        oak_store4(s0->q, oak_load4(s0->q) + qLo); oak_store4(s0->q + 4u, oak_load4(s0->q + 4u) + qHiVal);
        oak_store4(s1->q, oak_load4(s1->q) + qLo); oak_store4(s1->q + 4u, oak_load4(s1->q + 4u) + qHiVal);
        oak_store4(s0->policy, oak_load4(s0->policy) + sL); oak_store4(s1->policy, oak_load4(s1->policy) + sL);
    }
    if (o < obsN) {
        CellRow *s = ch + bins[o];
        oak_store4(s->q, oak_load4(s->q) + qLo); oak_store4(s->q + 4u, oak_load4(s->q + 4u) + qHiVal);
        oak_store4(s->policy, oak_load4(s->policy) + sL);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        CellRow *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + qLo); oak_store4(s0->q + 4u, oak_load4(s0->q + 4u) + qHiVal);
        oak_store4(s1->q, oak_load4(s1->q) + qLo); oak_store4(s1->q + 4u, oak_load4(s1->q + 4u) + qHiVal);
        oak_store4(s0->policy, oak_load4(s0->policy) + sL); oak_store4(s1->policy, oak_load4(s1->policy) + sL);
    }
    if (t < base) {
        CellRow *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + qLo); oak_store4(s->q + 4u, oak_load4(s->q + 4u) + qHiVal);
        oak_store4(s->policy, oak_load4(s->policy) + sL);
        t++;
    }
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        CellRow *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + qLo); oak_store4(s0->q + 4u, oak_load4(s0->q + 4u) + qHi);
        oak_store4(s1->q, oak_load4(s1->q) + qLo); oak_store4(s1->q + 4u, oak_load4(s1->q + 4u) + qHi);
        oak_store4(s0->policy, oak_load4(s0->policy) + sL); oak_store4(s1->policy, oak_load4(s1->policy) + sL);
    }
    if (t < n) {
        CellRow *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + qLo); oak_store4(s->q + 4u, oak_load4(s->q + 4u) + qHi);
        oak_store4(s->policy, oak_load4(s->policy) + sL);
    }
}
static __attribute__((noinline, no_stack_protector)) void updateCellRowsFast32(CellRow32 *restrict tab, CellRow32 *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n, uint32_t qAct, float vD, float qS, float4 sL) {
    float4 qLo = select4((lane4)((lane4){ 0u, 1u, 2u, 3u } == qAct), splat4(qS), splat4(-0.0f));
    float4 qLoVal = qLo;
    qLoVal.w = vD;
    uint32_t o = 0u;
    CellRow32 *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        CellRow32 *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        CellRow32 *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        oak_store4(s0->q, oak_load4(s0->q) + qLoVal); oak_store4(s1->q, oak_load4(s1->q) + qLoVal);
        oak_store4(s0->policy, oak_load4(s0->policy) + sL); oak_store4(s1->policy, oak_load4(s1->policy) + sL);
    }
    if (o < obsN) {
        CellRow32 *s = ch + bins[o];
        oak_store4(s->q, oak_load4(s->q) + qLoVal); oak_store4(s->policy, oak_load4(s->policy) + sL);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        CellRow32 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + qLoVal); oak_store4(s1->q, oak_load4(s1->q) + qLoVal);
        oak_store4(s0->policy, oak_load4(s0->policy) + sL); oak_store4(s1->policy, oak_load4(s1->policy) + sL);
    }
    if (t < base) {
        CellRow32 *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + qLoVal); oak_store4(s->policy, oak_load4(s->policy) + sL);
        t++;
    }
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        CellRow32 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + qLo); oak_store4(s1->q, oak_load4(s1->q) + qLo);
        oak_store4(s0->policy, oak_load4(s0->policy) + sL); oak_store4(s1->policy, oak_load4(s1->policy) + sL);
    }
    if (t < n) {
        CellRow32 *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + qLo); oak_store4(s->policy, oak_load4(s->policy) + sL);
    }
}
static __attribute__((noinline, no_stack_protector)) void updateCellRowsFast16(CellRow16 *restrict tab, CellRow16 *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n, uint32_t qAct, float vD, float qS, float4 sL) {
    float4 dBase = (float4){ qAct == 0u ? qS : -0.0f, qAct == 1u ? qS : -0.0f, vD, sL.x };
    float4 dTap = (float4){ qAct == 0u ? qS : -0.0f, qAct == 1u ? qS : -0.0f, -0.0f, sL.x };
    uint32_t o = 0u;
    CellRow16 *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        CellRow16 *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        CellRow16 *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        oak_store4(s0->q, oak_load4(s0->q) + dBase); oak_store4(s1->q, oak_load4(s1->q) + dBase);
    }
    if (o < obsN) {
        CellRow16 *s = ch + bins[o];
        oak_store4(s->q, oak_load4(s->q) + dBase);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        CellRow16 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + dBase); oak_store4(s1->q, oak_load4(s1->q) + dBase);
    }
    if (t < base) {
        CellRow16 *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + dBase);
        t++;
    }
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        CellRow16 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + dTap); oak_store4(s1->q, oak_load4(s1->q) + dTap);
    }
    if (t < n) {
        CellRow16 *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + dTap);
    }
}
static __attribute__((noinline, no_stack_protector)) void updateCellRowsFast32A4(CellRow32A4 *restrict tab, CellRow32A4 *restrict chTab, const uint8_t *restrict bins, uint32_t obsN, const uint32_t *restrict idx, uint32_t base, uint32_t n, uint32_t qAct, float vD, float qS, float4 sL) {
    float4 qLo = select4((lane4)((lane4){ 0u, 1u, 2u, 3u } == qAct), splat4(qS), splat4(-0.0f));
    float4 pVal = (float4){ sL.x, sL.y, sL.z, vD };
    float4 pTap = (float4){ sL.x, sL.y, sL.z, -0.0f };
    uint32_t o = 0u;
    CellRow32A4 *ch = chTab;
    #pragma clang loop unroll_count(4)
        for (; o + 2u <= obsN; o += 2u) {
        CellRow32A4 *s0 = ch + bins[o]; ch += OAK_CH_BINS;
        CellRow32A4 *s1 = ch + bins[o + 1u]; ch += OAK_CH_BINS;
        oak_store4(s0->q, oak_load4(s0->q) + qLo); oak_store4(s1->q, oak_load4(s1->q) + qLo);
        oak_store4(s0->policy, oak_load4(s0->policy) + pVal); oak_store4(s1->policy, oak_load4(s1->policy) + pVal);
    }
    if (o < obsN) {
        CellRow32A4 *s = ch + bins[o];
        oak_store4(s->q, oak_load4(s->q) + qLo); oak_store4(s->policy, oak_load4(s->policy) + pVal);
    }
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= base; t += 2u) {
        CellRow32A4 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + qLo); oak_store4(s1->q, oak_load4(s1->q) + qLo);
        oak_store4(s0->policy, oak_load4(s0->policy) + pVal); oak_store4(s1->policy, oak_load4(s1->policy) + pVal);
    }
    if (t < base) {
        CellRow32A4 *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + qLo); oak_store4(s->policy, oak_load4(s->policy) + pVal);
        t++;
    }
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= n; t += 2u) {
        CellRow32A4 *s0 = tab + idx[t], *s1 = tab + idx[t + 1u];
        oak_store4(s0->q, oak_load4(s0->q) + qLo); oak_store4(s1->q, oak_load4(s1->q) + qLo);
        oak_store4(s0->policy, oak_load4(s0->policy) + pTap); oak_store4(s1->policy, oak_load4(s1->policy) + pTap);
    }
    if (t < n) {
        CellRow32A4 *s = tab + idx[t];
        oak_store4(s->q, oak_load4(s->q) + qLo); oak_store4(s->policy, oak_load4(s->policy) + pTap);
    }
}
static __attribute__((noinline, cold)) void updateCellRowsBox16(OakAgent *a, const uint8_t *restrict prevBins, const uint32_t *restrict prevCells, uint32_t policyTuples, float valueDelta, float4 stepLow) {
    uint32_t obsN = a->observationCount;
    for (uint32_t o = 0u; o < obsN; o++) a->chVal[o * OAK_CH_BINS + prevBins[o]] += valueDelta;
    float4 stepVal = (float4){ stepLow.x, stepLow.y, stepLow.z, valueDelta };
    BoxCellRow16 *restrict tab = a->boxCell16;
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= policyTuples; t += 2u) {
        BoxCellRow16 *s0 = tab + prevCells[t], *s1 = tab + prevCells[t + 1u];
        oak_store4(s0->policy, oak_load4(s0->policy) + stepVal); oak_store4(s1->policy, oak_load4(s1->policy) + stepVal);
    }
    if (t < policyTuples) {
        BoxCellRow16 *s = tab + prevCells[t];
        oak_store4(s->policy, oak_load4(s->policy) + stepVal);
    }
}
static __attribute__((noinline, cold)) void updateCellRowsBox(OakAgent *a, const uint8_t *restrict prevBins, const uint32_t *restrict prevCells, uint32_t policyTuples, float valueDelta, float4 stepLow, float4 stepHigh) {
    uint32_t obsN = a->observationCount;
    for (uint32_t o = 0u; o < obsN; o++) a->chVal[o * OAK_CH_BINS + prevBins[o]] += valueDelta;
    float4 stepHiVal = (float4){ stepHigh.x, stepHigh.y, -0.0f, valueDelta };
    BoxCellRow32 *restrict tab = a->boxCell32;
    uint32_t t = 0u;
    #pragma clang loop unroll_count(4)
        for (; t + 2u <= policyTuples; t += 2u) {
        BoxCellRow32 *s0 = tab + prevCells[t], *s1 = tab + prevCells[t + 1u];
        oak_store4(s0->policy, oak_load4(s0->policy) + stepLow); oak_store4(s1->policy, oak_load4(s1->policy) + stepLow);
        oak_store4(s0->policy + 4u, oak_load4(s0->policy + 4u) + stepHiVal); oak_store4(s1->policy + 4u, oak_load4(s1->policy + 4u) + stepHiVal);
    }
    if (t < policyTuples) {
        BoxCellRow32 *s = tab + prevCells[t];
        oak_store4(s->policy, oak_load4(s->policy) + stepLow);
        oak_store4(s->policy + 4u, oak_load4(s->policy + 4u) + stepHiVal);
    }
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
    float pb = 0.0f, zb = 0.0f;
    uint32_t total = rows * count;
    for (uint32_t k = 0u; k < total; k++) {
        policy[k] = keepFinite(policy[k], fmaf(pTrace[k], scale, policy[k]));
        pb = fmaxf(pb, fabsf(policy[k]));
        zb = fmaxf(zb, fabsf(pTrace[k]));
    }
    a->polBound[a->learner] = pb; a->pTraceBound = zb;
}
static inline __attribute__((always_inline)) void addPolicyRow(float *restrict row, const float *restrict z, float4 scale, uint32_t count) {
    float *re = row + (size_t)(count & ~15u), *rn = row + (size_t)count;
    for (; row < re; row += 16u, z += 16u) {
        float4 n0 = __builtin_elementwise_fma(oak_load4(z), scale, oak_load4(row)), n1 = __builtin_elementwise_fma(oak_load4(z + 4u), scale, oak_load4(row + 4u));
        float4 n2 = __builtin_elementwise_fma(oak_load4(z + 8u), scale, oak_load4(row + 8u)), n3 = __builtin_elementwise_fma(oak_load4(z + 12u), scale, oak_load4(row + 12u));
        oak_store4(row, n0); oak_store4(row + 4u, n1); oak_store4(row + 8u, n2); oak_store4(row + 12u, n3);
    }
    for (; row < rn; row += 8u, z += 8u) {
        float4 n0 = __builtin_elementwise_fma(oak_load4(z), scale, oak_load4(row)), n1 = __builtin_elementwise_fma(oak_load4(z + 4u), scale, oak_load4(row + 4u));
        oak_store4(row, n0); oak_store4(row + 4u, n1);
    }
}
typedef struct { float4 energy, square; } ValueMoments;

static inline __attribute__((always_inline)) ValueMoments updateValues(
    const float *restrict x, float *restrict w, float *restrict z, uint32_t n, float4 vStep, float4 *left, float4 *right
) {
    float4 vDecay = splat4(OAK_ELIGIBILITY_DECAY), e0 = splat4(0.0f), e1 = e0, q0 = e0, q1 = e0;
    float4 s0 = *left, s1 = *right;
    #pragma clang loop unroll_count(2)
    for (; n >= 8u; n -= 8u, x += 8u, w += 8u, z += 8u) {
        float4 z0 = oak_load4(z), z1 = oak_load4(z + 4u);
        float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u);
        float4 w0 = __builtin_elementwise_fma(z0, vStep, oak_load4(w)), w1 = __builtin_elementwise_fma(z1, vStep, oak_load4(w + 4u));
        oak_store4(w, w0); oak_store4(w + 4u, w1);
        s0 = __builtin_elementwise_fma(w0, x0, s0); s1 = __builtin_elementwise_fma(w1, x1, s1);
        float4 n0 = __builtin_elementwise_fma(z0, vDecay, x0), n1 = __builtin_elementwise_fma(z1, vDecay, x1);
        oak_store4(z, n0); oak_store4(z + 4u, n1);
        e0 = __builtin_elementwise_fma(n0, n0, e0); e1 = __builtin_elementwise_fma(n1, n1, e1);
        q0 = __builtin_elementwise_fma(x0, x0, q0); q1 = __builtin_elementwise_fma(x1, x1, q1);
    }
    if (n) {
        float4 z0 = oak_load4(z), x0 = oak_load4(x), w0 = __builtin_elementwise_fma(z0, vStep, oak_load4(w));
        oak_store4(w, w0); s0 = __builtin_elementwise_fma(w0, x0, s0);
        float4 n0 = __builtin_elementwise_fma(z0, vDecay, x0); oak_store4(z, n0);
        e0 = __builtin_elementwise_fma(n0, n0, e0); q0 = __builtin_elementwise_fma(x0, x0, q0);
    }
    *left = s0;
    *right = s1;
    return (ValueMoments){e0 + e1, q0 + q1};
}

static inline float4 groupTotals(float4 x, float4 y, float4 z) {
    return (float4)vpaddq_f32(vpaddq_f32((float32x4_t)x, (float32x4_t)y), vpaddq_f32((float32x4_t)z, vdupq_n_f32(0.0f)));
}

static __attribute__((noinline, no_stack_protector)) void advanceValueFast(OakAgent *a, float tdEff, float tdRaw, float invAge) {
    OakGeometry g = a->g;
    const float *restrict xBase = features(a, a->fSlot);
    float *restrict wBase = (float *)opaque(a->valueWeight), *restrict zBase = (float *)opaque(a->valueTrace);
    float4 vZero = splat4(0.0f), s0 = vZero, s1 = vZero;
    float4 vOne = splat4(1.0f), vHalf = splat4(0.5f), vInvAge = splat4(invAge);
    float4 vMg = oak_finiteOrZero4(splat4(tdRaw) * oak_load4(a->valPrevDot));
    float4 oldM = oak_load4(a->valGrpM), oldG = oak_load4(a->valGrpG), oldA = oak_load4(a->valGrpAlpha);
    float4 gm = oak_keepFinite4(oldM, __builtin_elementwise_fma(splat4(g.gradFloor), vMg - oldM, oldM));
    float4 ge = oak_keepFinite4(oldG, __builtin_elementwise_fma(vInvAge, __builtin_elementwise_fma(vMg, vMg, -oldG), oldG));
    float4 db = splat4(g.metaRate * a->obsCorr * a->obsCorr) * gm * (float4)vrsqrteq_f32((float32x4_t)(__builtin_elementwise_max(ge, vZero) + vInvAge));
    float4 na = oak_keepFinite4(oldA, __builtin_elementwise_min(__builtin_elementwise_max(oldA * __builtin_elementwise_fma(db, __builtin_elementwise_fma(db, vHalf, vOne), vOne), splat4(g.trackingRate)), splat4(1.0f / (float)OAK_ACTION_PARAMS)));
    oak_store4(a->valGrpM, gm); oak_store4(a->valGrpG, ge); oak_store4(a->valGrpAlpha, na);
    float4 st = oldA * splat4(tdEff);
    ValueMoments v = updateValues(xBase, wBase, zBase, g.projected, splat4(st.x), &s0, &s1);
    ValueMoments h = updateValues(xBase + g.projected, wBase + g.projected, zBase + g.projected, g.inputs - g.projected, splat4(st.y), &s0, &s1);
    ValueMoments u = updateValues(xBase + g.inputs, wBase + g.inputs, zBase + g.inputs, g.features - g.inputs, splat4(st.z), &s0, &s1);
    float4 en = groupTotals(v.energy, h.energy, u.energy), qn = groupTotals(v.square, h.square, u.square);
    float4 prevE = (float4){ a->grpEnergy[0], a->grpEnergy[1], a->grpEnergy[2], 0.0f };
    float4 dot = oak_finiteOrZero4(st * __builtin_elementwise_fma(splat4(OAK_ELIGIBILITY_DECAY * OAK_ELIGIBILITY_DECAY), prevE, en - qn));
    a->valPrevDot[0] = dot.x; a->valPrevDot[1] = dot.y; a->valPrevDot[2] = dot.z;
    a->grpEnergy[0] = en.x; a->grpEnergy[1] = en.y; a->grpEnergy[2] = en.z;
    a->previousValue = oak_sum4(s0 + s1);
    a->valTau = oak_sum4(na * en);
    a->featureEnergy = qn.x + qn.y + qn.z;
}
static __attribute__((noinline, cold)) void advanceValueNoWeight(OakAgent *a) {
    OakGeometry g = a->g;
    uint32_t bounds[4] = { 0u, g.projected, g.inputs, g.features };
    const float *restrict xBase = features(a, a->fSlot);
    const float *restrict wBase = (const float *)opaque(a->valueWeight);
    float *restrict zBase = (float *)opaque(a->valueTrace);
    float4 decay = splat4(OAK_ELIGIBILITY_DECAY), vZero = splat4(0.0f), s0 = vZero, s1 = vZero, q0 = vZero, q1 = vZero;
    float tau = 0.0f;
    for (uint32_t grp = 0u; grp < 3u; grp++) {
        uint32_t lo = bounds[grp], hi = bounds[grp + 1u];
        if (lo == hi) { a->grpEnergy[grp] = 0.0f; continue; }
        float4 e0 = vZero, e1 = vZero;
        const float *restrict x = xBase + lo, *xn = xBase + hi;
        const float *restrict w = wBase + lo;
        float *restrict z = zBase + lo;
        for (; x + 8u <= xn; x += 8u, w += 8u, z += 8u) {
            float4 z0 = oak_load4(z), z1 = oak_load4(z + 4u), x0 = oak_load4(x), x1 = oak_load4(x + 4u);
            s0 = __builtin_elementwise_fma(oak_load4(w), x0, s0); s1 = __builtin_elementwise_fma(oak_load4(w + 4u), x1, s1);
            float4 n0 = __builtin_elementwise_fma(z0, decay, x0), n1 = __builtin_elementwise_fma(z1, decay, x1);
            oak_store4(z, n0); oak_store4(z + 4u, n1);
            e0 = __builtin_elementwise_fma(n0, n0, e0); e1 = __builtin_elementwise_fma(n1, n1, e1);
            q0 = __builtin_elementwise_fma(x0, x0, q0); q1 = __builtin_elementwise_fma(x1, x1, q1);
        }
        if (x < xn) {
            float4 z0 = oak_load4(z), x0 = oak_load4(x);
            s0 = __builtin_elementwise_fma(oak_load4(w), x0, s0);
            float4 n0 = __builtin_elementwise_fma(z0, decay, x0); oak_store4(z, n0);
            e0 = __builtin_elementwise_fma(n0, n0, e0); q0 = __builtin_elementwise_fma(x0, x0, q0);
        }
        float en = oak_sum4(e0 + e1);
        a->grpEnergy[grp] = en;
        tau = fmaf(a->valGrpAlpha[grp], en, tau);
    }
    a->previousValue = oak_sum4(s0 + s1);
    a->valTau = tau;
    a->featureEnergy = oak_sum4(q0 + q1);
    a->valPrevDot[0] = a->valPrevDot[1] = a->valPrevDot[2] = 0.0f;
}
static inline __attribute__((always_inline)) void fusePolicySpec(
    float *restrict pTrace, float *restrict policy, const float *restrict x, uint32_t inputs,
    uint32_t R, float4 pDec, float4 vStep, const float *restrict rowCr, const float *restrict actCr, float4 uAcc[2u * OAK_UNIT_BLOCKS], int projected
) {
    float *restrict z = (float *)opaque(pTrace);
    float *restrict w = (float *)opaque(policy);
    const float *restrict end = x + inputs;
    float4 credit[OAK_POLICY_MAX];
    #pragma clang loop unroll(full)
    for (uint32_t r = 0; r < R; r++) credit[r] = splat4(rowCr[r]);
    #pragma clang loop unroll_count(2)
    for (; x < end; x += 8u, z += 8u*R, w += 8u*R) {
        #pragma clang loop unroll(full)
        for (uint32_t j = 0; j < 2u; j++) {
            float4 m = oak_load4(x + 4u*j);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0; r < R; r++) {
                uint32_t off = 4u*(j*R+r);
                float4 t = __builtin_elementwise_fma(oak_load4(z+off), pDec, m*credit[r]);
                oak_store4(z+off, t);
                oak_store4(w+off, __builtin_elementwise_fma(t, vStep, oak_load4(w+off)));
            }
        }
    }
    uint32_t count = projected ? OAK_UNIT_BLOCKS : 1u;
    #pragma clang loop unroll(disable)
    for (uint32_t b = 0; b < count; b++, x += 8u, z += 8u*R, w += 8u*R) {
        #pragma clang loop unroll(full)
        for (uint32_t j = 0; j < 2u; j++) {
            float4 m = oak_load4(x + 4u*j), total = splat4(0.0f);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0; r < R; r++) {
                uint32_t off = 4u*(j*R+r);
                float4 t = __builtin_elementwise_fma(oak_load4(z+off), pDec, m*credit[r]);
                float4 p = __builtin_elementwise_fma(t, vStep, oak_load4(w+off));
                oak_store4(z+off, t);
                oak_store4(w+off, p);
                float4 c = splat4(actCr[r]);
                total = R == 1u ? c*p : __builtin_elementwise_fma(c,p,total);
            }
            uAcc[2u*b+j] = total;
        }
    }
}
static inline __attribute__((always_inline)) float4 backpropBlock4(
    const float *restrict vwIn, const float *restrict unit,
    float *restrict gSq, float *restrict signals, uint32_t k, uint32_t half,
    float4 cB, float4 gB, float4 vCritic, float4 vActor, float4 vRmsRate, float4 vFloor, float4 scale
) {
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
    return __builtin_elementwise_abs(s0);
}
static __attribute__((noinline, cold)) void rescanPTraceNorm(OakAgent *a, const float *pTrace, uint32_t rows, uint32_t count) {
    uint32_t blocks4 = count >> 2u;
    for (uint32_t i = 0u; i < rows; i++) if (!(a->pTraceNorm[i] <= OAK_F32_GUARD_MID)) {
        float4 s4 = splat4(0.0f);
        const float *p = pTrace + i * 4u;
        for (uint32_t b = 0u; b < blocks4; b++, p += rows * 4u) { float4 v = oak_load4(p); s4 = __builtin_elementwise_fma(v, v, s4); }
        float s = oak_sum4(s4);
        a->pTraceNorm[i] = (s - s) == 0.0f && s <= OAK_F32_GUARD_HI ? sqrtf(fmaxf(s, 0.0f)) * OAK_F32_ROUND_TIGHT : INFINITY;
    }
}
static inline __attribute__((always_inline)) void decayPolicyTraceSpec(float *restrict pTrace, const float *restrict x, uint32_t R, uint32_t count, float4 pDec, const float *restrict rowCr) {
    float4 rc[6];
    #pragma clang loop unroll(full)
    for (uint32_t r = 0u; r < R; r++) rc[r] = splat4(rowCr[r]);
    float *restrict zp = (float *)opaque(pTrace);
    const float *restrict xp = x;
    const float *xEnd = x + (size_t)count;
    if (R == 1u) {
        #pragma clang loop unroll_count(2)
        for (; xp < xEnd; xp += 8u, zp += 8u) {
            float4 x0 = oak_load4(xp), x1 = oak_load4(xp + 4u);
            oak_store4(zp, __builtin_elementwise_fma(oak_load4(zp), pDec, rc[0] * x0));
            oak_store4(zp + 4u, __builtin_elementwise_fma(oak_load4(zp + 4u), pDec, rc[0] * x1));
        }
    } else {
        #pragma clang loop unroll_count(2)
        for (; xp < xEnd; xp += 8u, zp += 8u * R) {
            float4 x0 = oak_load4(xp), x1 = oak_load4(xp + 4u);
            float4 z0[6], z1[6];
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) z0[r] = __builtin_elementwise_fma(oak_load4(zp + r * 4u), pDec, rc[r] * x0);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) oak_store4(zp + r * 4u, z0[r]);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) z1[r] = __builtin_elementwise_fma(oak_load4(zp + (R + r) * 4u), pDec, rc[r] * x1);
            #pragma clang loop unroll(full)
            for (uint32_t r = 0u; r < R; r++) oak_store4(zp + (R + r) * 4u, z1[r]);
        }
    }
}
static __attribute__((noinline, no_stack_protector)) void decayPolicyTraceOnly(OakAgent *a, float *restrict pTrace, const float *restrict x, uint32_t rows, uint32_t count, float pDecS) {
    float4 pDec = splat4(pDecS);
    if (rows == 1u) decayPolicyTraceSpec(pTrace, x, 1u, count, pDec, a->rowCredit);
    else if (rows == 2u) decayPolicyTraceSpec(pTrace, x, 2u, count, pDec, a->rowCredit);
    else if (rows == 3u) decayPolicyTraceSpec(pTrace, x, 3u, count, pDec, a->rowCredit);
    else if (rows == 4u) decayPolicyTraceSpec(pTrace, x, 4u, count, pDec, a->rowCredit);
    else if (rows == 5u) decayPolicyTraceSpec(pTrace, x, 5u, count, pDec, a->rowCredit);
    else decayPolicyTraceSpec(pTrace, x, 6u, count, pDec, a->rowCredit);
    for (uint32_t i = 0u; i < rows; i++) if (__builtin_expect(!(a->pTraceNorm[i] <= OAK_F32_GUARD_MID), 0)) { rescanPTraceNorm(a, pTrace, rows, count); break; }
}
static __attribute__((noinline, no_stack_protector)) float updatePolicyFallback(
    OakAgent *a, float *restrict policy, float *restrict pTrace, const float *restrict x,
    uint32_t rows, uint32_t count, uint32_t policyTuples, uint32_t prevTuples,
    const uint32_t *restrict prevCells, float pDecS, float actorStep, float a2
) {
    float4 pDec = splat4(pDecS), zero4 = splat4(0.0f);
    float change[OAK_POLICY_MAX], changeSquare = 0.0f;
    float4 h0[OAK_POLICY_MAX], h1[OAK_POLICY_MAX], s[OAK_POLICY_MAX];
    for (uint32_t r = 0u; r < rows; r++) h0[r] = h1[r] = s[r] = zero4;
    float *restrict zp = pTrace;
    const float *restrict xp = x;
    for (uint32_t k = 0u; k < count; k += 8u, xp += 8u, zp += 8u * rows) {
        float4 x0 = oak_load4(xp), x1 = oak_load4(xp + 4u);
        for (uint32_t r = 0u; r < rows; r++) {
            float4 cr = splat4(a->rowCredit[r]);
            float4 z0 = __builtin_elementwise_fma(oak_load4(zp + r * 4u), pDec, cr * x0);
            float4 z1 = __builtin_elementwise_fma(oak_load4(zp + (rows + r) * 4u), pDec, cr * x1);
            oak_store4(zp + r * 4u, z0); oak_store4(zp + (rows + r) * 4u, z1);
            h0[r] = __builtin_elementwise_fma(z0, x0, h0[r]);
            h1[r] = __builtin_elementwise_fma(z1, x1, h1[r]);
            s[r] = __builtin_elementwise_fma(z0, z0, __builtin_elementwise_fma(z1, z1, s[r]));
        }
    }
    for (uint32_t r = 0u; r < rows; r++) {
        float nv = oak_sum4(s[r]);
        a->pTraceNorm[r] = (nv - nv) == 0.0f && nv <= OAK_F32_GUARD_HI ? sqrtf(fmaxf(nv, 0.0f)) * OAK_F32_ROUND_TIGHT : INFINITY;
        change[r] = fmaf((float)policyTuples, a->rowCredit[r], oak_sum4(h0[r] + h1[r]));
        changeSquare = fmaf(change[r], change[r], changeSquare);
    }
    if (rows < a->actionCount) {
        float cSum = 0.0f; for (uint32_t i = 0u; i < rows; i++) cSum += change[i];
        changeSquare = fmaxf(0.0f, changeSquare - (cSum * cSum) / (float)a->actionCount);
    }
    float policyStep = ((fabsf(actorStep) <= 1.0f && changeSquare <= 1.0f) || (a2 >= OAK_F32_GUARD_MIN && a2 * changeSquare <= OAK_F32_UNIT_TIGHT)) ? actorStep : finiteOrZero(actorStep / fmaxf(1.0f, fabsf(actorStep) * sqrtf(changeSquare)));
    uint32_t cellShift = cellRowShift(a->box, a->actionCount);
    if (prevTuples > 0u) for (uint32_t i = 0u; i < 8u && i < prevTuples; i++) __builtin_prefetch((const char *)a->cell + ((size_t)prevCells[i] << cellShift), 1, 3);
    if (policyStep != 0.0f) {
        uint32_t head = a->learner; float dPolS = fabsf(policyStep) * a->pTraceBound * OAK_F32_ROUND_WIDE;
        if (__builtin_expect(dPolS <= OAK_F32_GUARD_HI && a->polBound[head] <= OAK_F32_GUARD_HI, 1)) { a->polBound[head] += dPolS; addPolicyRow(policy, pTrace, splat4(policyStep), rows * count); }
        else addPolicySlowAll(a, policy, pTrace, policyStep, rows, count);
    }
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
    float mx = 0.0f;
    uint32_t actions = a->actionCount, stride = (!a->box && actions <= 2u) ? 1u : (actions <= (a->box ? 4u : 5u) ? 4u : OAK_CELL_STRIDE);
    if (a->box) {
        for (uint32_t i = 0u; i < a->observationCount * OAK_CH_BINS; i++) mx = fmaxf(mx, fabsf(a->chVal[i]));
        if (actions <= 3u) {
            for (uint32_t i = 0u; i < OAK_TABLE; i++) { mx = fmaxf(mx, fabsf(a->boxCell16[i].value)); for (uint32_t d = 0u; d < actions; d++) { mx = fmaxf(mx, fabsf(a->boxCell16[i].policy[d])); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf((&a->cellPolicyBank[h][0][0])[i * stride + d])); } }
        } else {
            for (uint32_t i = 0u; i < OAK_TABLE; i++) { mx = fmaxf(mx, fabsf(a->boxCell32[i].value)); for (uint32_t d = 0u; d < actions; d++) { mx = fmaxf(mx, fabsf(a->boxCell32[i].policy[d])); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf((&a->cellPolicyBank[h][0][0])[i * stride + d])); } }
        }
    } else {
        uint32_t chN = a->observationCount * OAK_CH_BINS;
        if (actions <= 2u) {
            for (uint32_t i = 0u; i < chN; i++) { mx = fmaxf(mx, fabsf(a->chCell16[i].value)); for (uint32_t d = 0u; d < actions; d++) mx = fmaxf(mx, fabsf(a->chCell16[i].q[d])); mx = fmaxf(mx, fabsf(a->chCell16[i].policy)); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf(a->chCellPolicyBank[h][i][0])); }
            for (uint32_t i = 0u; i < OAK_TABLE; i++) { mx = fmaxf(mx, fabsf(a->cell16[i].value)); for (uint32_t d = 0u; d < actions; d++) mx = fmaxf(mx, fabsf(a->cell16[i].q[d])); mx = fmaxf(mx, fabsf(a->cell16[i].policy)); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf((&a->cellPolicyBank[h][0][0])[i])); }
        } else if (actions == 3u) {
            for (uint32_t i = 0u; i < chN; i++) { mx = fmaxf(mx, fabsf(a->chCell32[i].value)); for (uint32_t d = 0u; d < 3u; d++) { mx = fmaxf(mx, fabsf(a->chCell32[i].q[d])); mx = fmaxf(mx, fabsf(a->chCell32[i].policy[d])); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf(a->chCellPolicyBank[h][i][d])); } }
            for (uint32_t i = 0u; i < OAK_TABLE; i++) { mx = fmaxf(mx, fabsf(a->cell32[i].value)); for (uint32_t d = 0u; d < 3u; d++) { mx = fmaxf(mx, fabsf(a->cell32[i].q[d])); mx = fmaxf(mx, fabsf(a->cell32[i].policy[d])); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf((&a->cellPolicyBank[h][0][0])[i * stride + d])); } }
        } else if (actions == 4u) {
            for (uint32_t i = 0u; i < chN; i++) { mx = fmaxf(mx, fabsf(a->chCell32a4[i].value)); for (uint32_t d = 0u; d < 4u; d++) mx = fmaxf(mx, fabsf(a->chCell32a4[i].q[d])); for (uint32_t d = 0u; d < 3u; d++) { mx = fmaxf(mx, fabsf(a->chCell32a4[i].policy[d])); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf(a->chCellPolicyBank[h][i][d])); } }
            for (uint32_t i = 0u; i < OAK_TABLE; i++) { mx = fmaxf(mx, fabsf(a->cell32a4[i].value)); for (uint32_t d = 0u; d < 4u; d++) mx = fmaxf(mx, fabsf(a->cell32a4[i].q[d])); for (uint32_t d = 0u; d < 3u; d++) { mx = fmaxf(mx, fabsf(a->cell32a4[i].policy[d])); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf((&a->cellPolicyBank[h][0][0])[i * stride + d])); } }
        } else {
            for (uint32_t i = 0u; i < chN; i++) {
                mx = fmaxf(mx, fabsf(a->chCell[i].value));
                for (uint32_t d = 0u; d < actions; d++) mx = fmaxf(mx, fabsf(a->chCell[i].q[d]));
                for (uint32_t d = 0u; d < 4u; d++) {
                    mx = fmaxf(mx, fabsf(a->chCell[i].policy[d]));
                    for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf(a->chCellPolicyBank[h][i][d]));
                }
                if (actions > 5u) {
                    mx = fmaxf(mx, fabsf(a->chCell[i].p4));
                    for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf(a->chCellPolicyBank[h][i][4]));
                }
            }
            for (uint32_t i = 0u; i < OAK_TABLE; i++) {
                mx = fmaxf(mx, fabsf(a->cell[i].value));
                for (uint32_t d = 0u; d < actions; d++) mx = fmaxf(mx, fabsf(a->cell[i].q[d]));
                for (uint32_t d = 0u; d < 4u; d++) {
                    mx = fmaxf(mx, fabsf(a->cell[i].policy[d]));
                    for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf((&a->cellPolicyBank[h][0][0])[i * stride + d]));
                }
                if (actions > 5u) {
                    mx = fmaxf(mx, fabsf(a->cell[i].p4));
                    for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf((&a->cellPolicyBank[h][0][0])[i * stride + 4u]));
                }
            }
        }
    }
    a->cellBound = mx <= OAK_F32_GUARD_HI ? mx : INFINITY;
}
static __attribute__((noinline, cold)) void updateCellRowsSlow(
    OakAgent *a, const uint8_t *restrict prevBins, const uint32_t *restrict prevCells,
    uint32_t valueTuples, uint32_t policyTuples, uint32_t prevTuples, uint32_t qAct,
    float valueDelta, float qStep, float policyStep, float4 stepLow, float4 stepHigh, int cellSafe
) {
    uint32_t obsN = a->observationCount, actions = a->actionCount;
    if (policyStep != 0.0f) {
        if (a->box) {
            if (valueDelta != 0.0f) for (uint32_t o = 0u; o < obsN; o++) { uint32_t idx = o * OAK_CH_BINS + prevBins[o]; a->chVal[idx] = keepFinite(a->chVal[idx], a->chVal[idx] + valueDelta); }
        } else if (actions <= 2u) {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow16 *s = a->chCell16 + o * OAK_CH_BINS + prevBins[o];
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                s->policy = keepFinite(s->policy, s->policy + stepLow.x);
            }
        } else if (actions == 3u) {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow32 *s = a->chCell32 + o * OAK_CH_BINS + prevBins[o]; float *c = s->policy;
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                float4 lo = oak_load4(c); oak_store4(c, oak_keepFinite4(lo, lo + stepLow));
            }
        } else if (actions == 4u) {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow32A4 *s = a->chCell32a4 + o * OAK_CH_BINS + prevBins[o]; float *c = s->policy;
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                float4 lo = oak_load4(c); float sv = lo.w; lo = oak_keepFinite4(lo, lo + stepLow); lo.w = sv; oak_store4(c, lo);
            }
        } else {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow *s = a->chCell + o * OAK_CH_BINS + prevBins[o]; float *c = s->policy;
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                float4 lo = oak_load4(c); oak_store4(c, oak_keepFinite4(lo, lo + stepLow));
                if (actions > 5u) s->p4 = keepFinite(s->p4, s->p4 + stepHigh.x);
            }
        }
        if (a->box) {
            if (actions <= 3u) {
                BoxCellRow16 *cellTable = a->boxCell16;
                for (uint32_t t = 0u; t < policyTuples; t++) {
                    BoxCellRow16 *s = cellTable + prevCells[t]; float *c = s->policy;
                    if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                    float4 lo = oak_load4(c); float sv = lo.w; lo = oak_keepFinite4(lo, lo + stepLow); lo.w = sv; oak_store4(c, lo);
                }
            } else {
                BoxCellRow32 *cellTable = a->boxCell32;
                for (uint32_t t = 0u; t < policyTuples; t++) {
                    BoxCellRow32 *s = cellTable + prevCells[t]; float *c = s->policy;
                    if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                    float4 lo = oak_load4(c); oak_store4(c, oak_keepFinite4(lo, lo + stepLow));
                    if (actions > 4u) { c[4] = keepFinite(c[4], c[4] + stepHigh.x); c[5] = keepFinite(c[5], c[5] + stepHigh.y); }
                }
            }
        } else if (actions <= 2u) {
            CellRow16 *cellTable = a->cell16;
            for (uint32_t t = 0u; t < policyTuples; t++) {
                CellRow16 *s = cellTable + prevCells[t];
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                s->policy = keepFinite(s->policy, s->policy + stepLow.x);
            }
        } else if (actions == 3u) {
            CellRow32 *cellTable = a->cell32;
            for (uint32_t t = 0u; t < policyTuples; t++) {
                CellRow32 *s = cellTable + prevCells[t]; float *c = s->policy;
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                float4 lo = oak_load4(c); oak_store4(c, oak_keepFinite4(lo, lo + stepLow));
            }
        } else if (actions == 4u) {
            CellRow32A4 *cellTable = a->cell32a4;
            for (uint32_t t = 0u; t < policyTuples; t++) {
                CellRow32A4 *s = cellTable + prevCells[t]; float *c = s->policy;
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                float4 lo = oak_load4(c); float sv = lo.w; lo = oak_keepFinite4(lo, lo + stepLow); lo.w = sv; oak_store4(c, lo);
            }
        } else {
            CellRow *cellTable = a->cell;
            for (uint32_t t = 0u; t < policyTuples; t++) {
                CellRow *s = cellTable + prevCells[t]; float *c = s->policy;
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                float4 lo = oak_load4(c); oak_store4(c, oak_keepFinite4(lo, lo + stepLow));
                if (actions > 5u) s->p4 = keepFinite(s->p4, s->p4 + stepHigh.x);
            }
        }
    } else {
        if (a->box) {
            if (valueDelta != 0.0f) for (uint32_t o = 0u; o < obsN; o++) { uint32_t idx = o * OAK_CH_BINS + prevBins[o]; a->chVal[idx] = keepFinite(a->chVal[idx], a->chVal[idx] + valueDelta); }
        } else if (actions <= 2u) {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow16 *s = a->chCell16 + o * OAK_CH_BINS + prevBins[o];
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        } else if (actions == 3u) {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow32 *s = a->chCell32 + o * OAK_CH_BINS + prevBins[o];
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        } else if (actions == 4u) {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow32A4 *s = a->chCell32a4 + o * OAK_CH_BINS + prevBins[o];
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        } else {
            for (uint32_t o = 0u; o < obsN; o++) {
                CellRow *s = a->chCell + o * OAK_CH_BINS + prevBins[o];
                if (valueDelta != 0.0f) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        }
        if (a->box) {
            if (actions <= 3u) {
                BoxCellRow16 *cellTable = a->boxCell16;
                for (uint32_t t = 0u; t < prevTuples; t++) {
                    BoxCellRow16 *s = cellTable + prevCells[t];
                    if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                }
            } else {
                BoxCellRow32 *cellTable = a->boxCell32;
                for (uint32_t t = 0u; t < prevTuples; t++) {
                    BoxCellRow32 *s = cellTable + prevCells[t];
                    if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                }
            }
        } else if (actions <= 2u) {
            CellRow16 *cellTable = a->cell16;
            for (uint32_t t = 0u; t < prevTuples; t++) {
                CellRow16 *s = cellTable + prevCells[t];
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        } else if (actions == 3u) {
            CellRow32 *cellTable = a->cell32;
            for (uint32_t t = 0u; t < prevTuples; t++) {
                CellRow32 *s = cellTable + prevCells[t];
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        } else if (actions == 4u) {
            CellRow32A4 *cellTable = a->cell32a4;
            for (uint32_t t = 0u; t < prevTuples; t++) {
                CellRow32A4 *s = cellTable + prevCells[t];
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        } else {
            CellRow *cellTable = a->cell;
            for (uint32_t t = 0u; t < prevTuples; t++) {
                CellRow *s = cellTable + prevCells[t];
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        }
    }
    if (!cellSafe && isfinite(a->cellBound)) {
        if (fabsf(valueDelta) <= OAK_F32_GUARD_HI && fabsf(qStep) <= OAK_F32_GUARD_HI && fabsf(policyStep) <= OAK_F32_GUARD_HI) rescanCellBound(a);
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
    const uint32_t *restrict prevCells = a->cellActive + (1u - a->slot) * OAK_CELLS;
    const uint8_t *restrict prevBins = a->obsBin + (1u - a->slot) * OAK_OBSERVATION_LIMIT;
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
    else advanceValueNoWeight(a);
    float *restrict policy = a->policy, *restrict pTrace = a->policyTrace;
    float pDecS = fmaf(a->obsCorr, HEAD_DECAY[a->learner] - OAK_ELIGIBILITY_DECAY, OAK_ELIGIBILITY_DECAY);
    float ref = rows < actions ? a->actorCredit[rows] : 0.0f;
    float4 vZ = splat4(0.0f);
    uint32x4_t idxLo = { 0u, 1u, 2u, 3u }, idxHi = { 4u, 5u, 6u, 7u };
    lane4 actLo = (lane4)vcltq_u32(idxLo, vdupq_n_u32(actions)), actHi = (lane4)vcltq_u32(idxHi, vdupq_n_u32(actions));
    lane4 rowLo = (lane4)vcltq_u32(idxLo, vdupq_n_u32(rows)), rowHi = (lane4)vcltq_u32(idxHi, vdupq_n_u32(rows));
    float4 acLo = oak_load4(a->actorCredit), acHi = oak_load4(a->actorCredit + 4u);
    float cMax = vmaxvq_f32((float32x4_t)__builtin_elementwise_max(select4(actLo, __builtin_elementwise_abs(acLo), vZ), select4(actHi, __builtin_elementwise_abs(acHi), vZ)));
    float4 rcLo = select4(rowLo, acLo - splat4(ref), vZ), rcHi = select4(rowHi, acHi - splat4(ref), vZ);
    oak_store4(a->rowCredit, rcLo); oak_store4(a->rowCredit + 4u, rcHi);
    float4 absLo = __builtin_elementwise_abs(rcLo), absHi = __builtin_elementwise_abs(rcHi);
    float rMax = vmaxvq_f32((float32x4_t)__builtin_elementwise_max(absLo, absHi));
    float xMax = a->featBound[pf];
    a->pTraceBound = (xMax <= OAK_F32_GUARD_HI && rMax <= OAK_F32_GUARD_HI) ? fmaf(pDecS, a->pTraceBound, rMax * xMax) * OAK_F32_ROUND_TIGHT : INFINITY;
    float actorStep = a->actorStep, a2 = actorStep * actorStep, qStep = a->qCellStep, policyStep = 0.0f;
    uint32_t qAct = a->qCellAct, head = a->learner;
    float ubSq;
    int xOk = xSq <= OAK_F32_GUARD_HI;
    if (__builtin_expect(xOk && rMax <= OAK_F32_GUARD_HI, 1)) {
        float4 vPDec = splat4(pDecS), vXn = splat4(xNorm), vEps = splat4(OAK_F32_ROUND_TIGHT), vFpt = splat4((float)totalPolicyTuples);
        float4 zLo = select4(rowLo, __builtin_elementwise_fma(vPDec, oak_load4(a->pTraceNorm), absLo * vXn) * vEps, vZ);
        float4 zHi = select4(rowHi, __builtin_elementwise_fma(vPDec, oak_load4(a->pTraceNorm + 4u), absHi * vXn) * vEps, vZ);
        oak_store4(a->pTraceNorm, zLo); oak_store4(a->pTraceNorm + 4u, zHi);
        float4 cbLo = __builtin_elementwise_fma(vFpt, absLo, zLo * vXn), cbHi = __builtin_elementwise_fma(vFpt, absHi, zHi * vXn);
        ubSq = oak_sum4(__builtin_elementwise_fma(cbLo, cbLo, cbHi * cbHi));
    } else {
        oak_store4(a->pTraceNorm, splat4(INFINITY)); oak_store4(a->pTraceNorm + 4u, splat4(INFINITY));
        ubSq = INFINITY;
    }
    int fusedBackprop = 0;
    float4 uAcc[2u * OAK_UNIT_BLOCKS];
    if (__builtin_expect(actorStep != 0.0f, 1)) {
        float dPol = fabsf(actorStep) * a->pTraceBound * OAK_F32_ROUND_WIDE;
        int exactFuse = ((fabsf(actorStep) <= 1.0f && ubSq <= OAK_F32_UNIT_WIDE) || (a2 >= OAK_F32_GUARD_MIN && a2 * ubSq <= OAK_F32_UNIT_WIDE)) &&
                        dPol <= OAK_F32_GUARD_HI && a->polBound[head] <= OAK_F32_GUARD_HI;
        float4 pDec = splat4(pDecS);
        if (__builtin_expect(exactFuse, 1)) {
            policyStep = actorStep;
            a->polBound[head] += dPol;
            float4 vStep = splat4(actorStep);
            fusedBackprop = 1;
            if (rows == 1u) fusePolicySpec(pTrace, policy, x, inputs, 1u, pDec, vStep, a->rowCredit, a->actorCredit, uAcc, count == inputs + OAK_UNITS);
            else if (rows == 2u) fusePolicySpec(pTrace, policy, x, inputs, 2u, pDec, vStep, a->rowCredit, a->actorCredit, uAcc, count == inputs + OAK_UNITS);
            else if (rows == 3u) fusePolicySpec(pTrace, policy, x, inputs, 3u, pDec, vStep, a->rowCredit, a->actorCredit, uAcc, count == inputs + OAK_UNITS);
            else if (rows == 4u) fusePolicySpec(pTrace, policy, x, inputs, 4u, pDec, vStep, a->rowCredit, a->actorCredit, uAcc, count == inputs + OAK_UNITS);
            else if (rows == 5u) fusePolicySpec(pTrace, policy, x, inputs, 5u, pDec, vStep, a->rowCredit, a->actorCredit, uAcc, count == inputs + OAK_UNITS);
            else fusePolicySpec(pTrace, policy, x, inputs, 6u, pDec, vStep, a->rowCredit, a->actorCredit, uAcc, count == inputs + OAK_UNITS);
        } else policyStep = updatePolicyFallback(a, policy, pTrace, x, rows, count, totalPolicyTuples, prevTuples, prevCells, pDecS, actorStep, a2);
    } else {
        decayPolicyTraceOnly(a, pTrace, x, rows, count, pDecS);
    }
    if (a->groupEnergy[pf][0] != 0.0f) {
        float corrGate = a->obsCorr * a->obsCorr;
        int useTd = HEAD_SCALE[head] == SCALE_TD || (a->box && HEAD_NATURAL[head]);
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
            float *restrict signals = a->projectionStep, *restrict gSq = a->projGradSq; uint32_t half = OAK_UNITS / 2u;
            float4 vCritic = splat4(critic), vActor = splat4(actor), vTrack = splat4(fmaf(corrGate, g.hiddenRate - g.trackingRate, g.trackingRate));
            float4 vRmsRate = splat4(g.trackingRate), vFloor = splat4(a->box ? 1.0f : g.gradFloor);
            float4 vZero = splat4(0.0f), sigMax4 = vZero;
            const float *restrict vwIn = a->valueWeight + inputs;
            if (!fusedBackprop) {
                if (actor == 0.0f) {
                    for (uint32_t j = 0u; j < 2u * OAK_UNIT_BLOCKS; j++) uAcc[j] = vZero;
                } else {
                    const float *restrict pr = policy + (size_t)inputs * rows;
                    for (uint32_t j = 0u; j < 2u * OAK_UNIT_BLOCKS; j++, pr += rows * 4u) {
                        float4 sum = vZero;
                        for (uint32_t r = 0u; r < rows; r++) sum = __builtin_elementwise_fma(splat4(a->actorCredit[r]), oak_load4(pr + r * 4u), sum);
                        uAcc[j] = sum;
                    }
                }
            }
            if (count < inputs + OAK_UNITS) {
                sigMax4 = backpropBlock4(vwIn, unit, gSq, signals, 0u, OAK_UNIT_BLOCK / 2u, uAcc[0], uAcc[1], vCritic, vActor, vRmsRate, vFloor, vTrack * splat4(invE[0]));
            } else {
                #pragma clang loop unroll(full)
                for (uint32_t j = 0; j < OAK_UNIT_BLOCKS; ++j) {
                    uint32_t group = 4u*j < OAK_FIRST_UNITS ? 0u : j - OAK_FIRST_UNITS/4u + 1u;
                    float4 scale = vTrack * splat4(invE[group]);
                    sigMax4 = __builtin_elementwise_max(sigMax4,backpropBlock4(vwIn, unit, gSq, signals, 4u*j, half, uAcc[j], uAcc[j+OAK_UNIT_BLOCKS], vCritic, vActor, vRmsRate, vFloor, scale));
                }
            }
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
    if (prevTuples > 0u) {
        float dCell = fmaxf(fmaxf(fabsf(valueDelta), fabsf(qStep)), fabsf(policyStep) * cMax) * OAK_F32_ROUND_WIDE;
        int cellSafe = dCell <= OAK_F32_GUARD_HI && a->cellBound <= OAK_F32_GUARD_HI;
        if (cellSafe) a->cellBound += dCell;
        if (policyStep != 0.0f) {
            float4 stepLow = ((float4){ a->actorCredit[0], a->actorCredit[1], a->actorCredit[2], a->actorCredit[3] }) * policyStep;
            float4 stepHigh = ((float4){ a->actorCredit[4], a->actorCredit[5], 0.0f, 0.0f }) * policyStep;
            if (__builtin_expect(cellSafe, 1)) {
                if (!a->box) {
                    if (actions <= 2u) updateCellRowsFast16(a->cell16, a->chCell16, prevBins, obsN, prevCells, valueTuples, policyTuples, qAct, valueDelta, qStep, stepLow);
                    else if (actions == 3u) updateCellRowsFast32(a->cell32, a->chCell32, prevBins, obsN, prevCells, valueTuples, policyTuples, qAct, valueDelta, qStep, stepLow);
                    else if (actions == 4u) updateCellRowsFast32A4(a->cell32a4, a->chCell32a4, prevBins, obsN, prevCells, valueTuples, policyTuples, qAct, valueDelta, qStep, stepLow);
                    else updateCellRowsFast64(a->cell, a->chCell, prevBins, obsN, prevCells, valueTuples, policyTuples, qAct, valueDelta, qStep, stepLow, actions > 5u ? stepHigh.x : -0.0f);
                } else {
                    if (actions <= 3u) updateCellRowsBox16(a, prevBins, prevCells, policyTuples, valueDelta, stepLow);
                    else updateCellRowsBox(a, prevBins, prevCells, policyTuples, valueDelta, stepLow, stepHigh);
                }
            } else updateCellRowsSlow(a, prevBins, prevCells, valueTuples, policyTuples, prevTuples, qAct, valueDelta, qStep, policyStep, stepLow, stepHigh, cellSafe);
        } else if (valueDelta != 0.0f || qStep != 0.0f) {
            updateCellRowsSlow(a, prevBins, prevCells, valueTuples, policyTuples, prevTuples, qAct, valueDelta, qStep, 0.0f, splat4(0.0f), splat4(0.0f), cellSafe);
        }
    }
    float pv = a->previousValue + a->cellVal;
    if (__builtin_expect(a->stepCount > 0u && valueDelta != 0.0f, 1)) {
        const uint32_t *restrict curCells = a->cellActive + a->slot * OAK_CELLS;
        const uint8_t *restrict curBins = a->obsBin + a->slot * OAK_OBSERVATION_LIMIT;
        uint32_t match = 0u, o = 0u, t = 0u;
        for (; o + 16u <= obsN; o += 16u) match += (uint32_t)vaddvq_u8(vshrq_n_u8(vceqq_u8(vld1q_u8(curBins + o), vld1q_u8(prevBins + o)), 7));
        if (o < obsN) {
            _Static_assert(OAK_OBSERVATION_LIMIT % 16u == 0u, "");
            uint8x16_t lanes = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
            uint8x16_t valid = vcltq_u8(lanes,vdupq_n_u8((uint8_t)(obsN-o)));
            uint8x16_t equal = vceqq_u8(vld1q_u8(curBins+o),vld1q_u8(prevBins+o));
            match += (uint32_t)vaddvq_u8(vshrq_n_u8(vandq_u8(equal,valid),7));
        }
        uint32x4_t m4a = vdupq_n_u32(0u), m4b = m4a;
        for (; t + 8u <= base; t += 8u) {
            m4a = vsubq_u32(m4a, vceqq_u32(vld1q_u32(curCells + t), vld1q_u32(prevCells + t)));
            m4b = vsubq_u32(m4b, vceqq_u32(vld1q_u32(curCells + t + 4u), vld1q_u32(prevCells + t + 4u)));
        }
        if (t + 4u <= base) { m4a = vsubq_u32(m4a, vceqq_u32(vld1q_u32(curCells + t), vld1q_u32(prevCells + t))); t += 4u; }
        if (t<base) {
            uint32x4_t valid = vcltq_u32((uint32x4_t){0,1,2,3},vdupq_n_u32(base-t));
            uint32x4_t equal = vceqq_u32(vld1q_u32(curCells+t),vld1q_u32(prevCells+t));
            m4b = vsubq_u32(m4b, vandq_u32(equal,valid));
        }
        match += vaddvq_u32(vaddq_u32(m4a, m4b));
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
    __builtin_memset(a, 0, __builtin_offsetof(OakAgent, cell));
    __builtin_memset(a->cell, 0, (size_t)OAK_TABLE << cellRowShift(box, actions));
    if (box) {
        __builtin_memset(a->written, 0, sizeof a->written);
        __builtin_memset(a->known, 0, sizeof a->known);
        __builtin_memset(a->confidence, 0, sizeof a->confidence);
        if (actions > 1u) {
            __builtin_memset(a->bound, 0, sizeof a->bound);
            __builtin_memset(a->heads, 0, sizeof a->heads);
            __builtin_memset(a->ends, 0, sizeof a->ends);
            __builtin_memset(a->hazard, 0, sizeof a->hazard);
        }
        __builtin_memset(a->contextValid, 0, sizeof a->contextValid);
        for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) {
            a->power[j] = 1u;
            for (uint32_t z = 0u; z < OAK_CONTEXT_ORDER(j); z++) a->power[j] *= 0x9E3779B9u;
        }
        __builtin_memset(a->observed, 0, sizeof a->observed);
        __builtin_memset(a->revised, 0, sizeof a->revised);
        __builtin_memset(a->listed, 0, sizeof a->listed);
        a->localSigma = 1.0f;
    }
    if (!box) __builtin_memset(a->exactOwner, 0, sizeof a->exactOwner);
    OakGeometry g = oak_geometry(obsN, actions);
    a->g = g; a->betaFloor = 2.0f * oak_log(g.trackingRate);
    a->tableGrow = oak_exp(g.trackingRate); a->tableShrink = oak_exp(-g.trackingRate);
    for (uint32_t k = 0u; k < OAK_KEYS; k++) { a->tableFloor[k] = 1.0f / (float)OAK_DYNA_QUEUE; a->tableHorizon[k] = 2.0f / a->tableFloor[k] - 1.0f; }
    a->hashPower = 1u;
    for (uint32_t o = obsN; o-- > 0u;) { a->hashWeight[o] = a->hashPower; a->hashPower *= OAK_FNV; }
    a->observationCount = obsN; a->obsStride = (obsN + 3u) & ~3u; a->actionCount = actions; a->box = box;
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
    initPolicyHead(a, a->policy);
    for (uint32_t h = 0u; h < OAK_HEADS; h++) a->polBound[h] = 1.0f;
    for (uint32_t o = 0u; o < (obsN >> 2u); o++) oak_store4(a->chStat[o].a, splat4(g.trackingRate));
    a->tailAlpha = splat4(g.ridgeFloor);
    a->exactHit = 0.0f;
    for (uint32_t grp = 0u; grp < 4u; grp++) a->valGrpAlpha[grp] = g.ridgeFloor;
    for (uint32_t h = 0u; h < OAK_HEADS; h++) a->actorMeta[h].alpha = 1.0f;
}

static __attribute__((noinline, no_stack_protector)) void rotate(OakAgent *a, uint32_t seed, uint32_t step) {
    uint32_t head = a->activeHead;
    float blockMean = a->blockReward / (float)OAK_BLOCK, rate = 1.0f / (a->headWeight[head] + 1.0f);
    a->blockCount += 1u;
    a->headMean[head] = keepFinite(a->headMean[head], a->headMean[head] + rate * (blockMean - a->headMean[head]));
    a->headSquare[head] = keepFinite(a->headSquare[head], a->headSquare[head] + rate * (blockMean * blockMean - a->headSquare[head]));
    a->headWeight[head] += 1.0f; a->headBlocks[head] += 1u; a->blockReward = 0.0f; a->blockSteps = 0u;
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
    uint32_t arms = a->box ? OAK_HEADS : OAK_ARMS, next = arms;
    uint32_t tabLive = !a->box && a->exactReady && a->exactHit >= a->g.ridgeFloor;
    uint32_t armMask = a->box ? ((1u << OAK_HEADS) - 1u) : (tabLive ? ((1u << OAK_ARMS) - 1u) : (((1u << OAK_ARMS) - 1u) & ~(3u << (OAK_HEADS + 2u))));
    if ((a->blockCount & (a->blockCount - 1u)) == 0u)
        for (uint32_t h = 0u; h < arms; h++)
            if (h != head && (h >= OAK_HEADS || h == a->learner) && a->headBlocks[h] >= 2u) {
                a->headMean[h] = a->headSquare[h] = a->headWeight[h] = 0.0f; a->headBlocks[h] = 0u;
            }
    for (uint32_t h = 0u; h < arms && next == arms; h++) if (((armMask >> h) & 1u) && a->headBlocks[h] < 2u) next = h;
    if (next == arms) {
        float4 low = normalFrom4(philox4x32(seed, RNG_STREAM_ACT, step, 4u, 0u, 0u), philox4x32(seed, RNG_STREAM_ACT, step, 5u, 0u, 0u));
        float4 high = !a->box ? normalFrom4(philox4x32(seed, RNG_STREAM_ACT, step, 6u, 0u, 0u), philox4x32(seed, RNG_STREAM_ACT, step, 7u, 0u, 0u)) : splat4(0.0f);
        float draw[8] = { low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w }, bestSample = -INFINITY, pooled = 0.0f, weight = 0.0f;
        for (uint32_t h = 0u; h < arms; h++) if ((armMask >> h) & 1u) { pooled += a->headWeight[h] * fmaxf(a->headSquare[h] - a->headMean[h] * a->headMean[h], 0.0f); weight += a->headWeight[h]; }
        pooled /= weight; next = 0u;
        for (uint32_t h = 0u; h < arms; h++) {
            if (((armMask >> h) & 1u) == 0u) continue;
            float own = fmaxf(a->headSquare[h] - a->headMean[h] * a->headMean[h], 0.0f);
            float spread = (a->headWeight[h] * own + pooled) / ((a->headWeight[h] + 1.0f) * a->headWeight[h]);
            float sample = spread > 0.0f ? a->headMean[h] + draw[h] * sqrtf(spread) : a->headMean[h] + draw[h] * OAK_F32_ULP_STEP;
            if (sample > bestSample) { bestSample = sample; next = h; }
        }
    }
    if (next < OAK_HEADS && next != a->learner) {
        uint32_t count = a->g.inputs + OAK_UNITS, rows = policyRows(a);
        size_t polBytes = (size_t)(rows * count) * sizeof(float);
        {
            OakGeometry g = a->g;
            uint32_t bounds[4] = { 0u, g.projected, g.inputs, g.features };
            const float *restrict xBase = features(a, a->fSlot), *restrict wBase = (const float *)opaque(a->valueWeight);
            float *restrict zBase = (float *)opaque(a->valueTrace);
            float4 vZero = splat4(0.0f), s0 = vZero, s1 = vZero, q0 = vZero, q1 = vZero;
            float tau = 0.0f;
            for (uint32_t grp = 0u; grp < 3u; grp++) {
                uint32_t lo = bounds[grp], hi = bounds[grp + 1u];
                if (lo == hi) { a->grpEnergy[grp] = 0.0f; continue; }
                float4 e0 = vZero, e1 = vZero;
                const float *restrict rx = xBase + lo, *rxn = xBase + hi;
                const float *restrict rw = wBase + lo;
                float *restrict rz = zBase + lo;
                for (; rx + 8u <= rxn; rx += 8u, rw += 8u, rz += 8u) {
                    float4 x0 = oak_load4(rx), x1 = oak_load4(rx + 4u);
                    s0 = __builtin_elementwise_fma(oak_load4(rw), x0, s0); s1 = __builtin_elementwise_fma(oak_load4(rw + 4u), x1, s1);
                    oak_store4(rz, x0); oak_store4(rz + 4u, x1);
                    e0 = __builtin_elementwise_fma(x0, x0, e0); e1 = __builtin_elementwise_fma(x1, x1, e1);
                }
                if (rx < rxn) {
                    float4 x0 = oak_load4(rx);
                    s0 = __builtin_elementwise_fma(oak_load4(rw), x0, s0);
                    oak_store4(rz, x0);
                    e0 = __builtin_elementwise_fma(x0, x0, e0);
                }
                float en = oak_sum4(e0 + e1);
                a->grpEnergy[grp] = en;
                tau = fmaf(a->valGrpAlpha[grp], en, tau);
                q0 += e0; q1 += e1;
            }
            a->previousValue = oak_sum4(s0 + s1);
            a->valTau = tau;
            a->featureEnergy = oak_sum4(q0 + q1);
            a->valPrevDot[0] = a->valPrevDot[1] = a->valPrevDot[2] = a->valPrevDot[3] = 0.0f;
        }
        __builtin_memset(a->policyTrace, 0, polBytes);
        __builtin_memcpy(a->policyBank[a->learner], a->policy, polBytes);
        int loadNext = a->bankInit[next];
        if (loadNext) __builtin_memcpy(a->policy, a->policyBank[next], polBytes);
        else { __builtin_memset(a->policy, 0, polBytes); initPolicyHead(a, a->policy); }
        float4 z4 = splat4(0.0f);
        if (!a->box) {
            float *restrict cdst = &a->chCellPolicyBank[a->learner][0][0], *restrict csrc = &a->chCellPolicyBank[next][0][0];
            uint32_t chN = obsN * OAK_CH_BINS;
            if (actions <= 2u) {
                for (uint32_t i = 0u; i < chN; i++, cdst += OAK_CELL_STRIDE, csrc += OAK_CELL_STRIDE) {
                    float o = a->chCell16[i].policy; cdst[0] = o; a->chCell16[i].policy = loadNext ? csrc[0] : 0.0f;
                }
            } else if (actions == 3u) {
                for (uint32_t i = 0u; i < chN; i++, cdst += OAK_CELL_STRIDE, csrc += OAK_CELL_STRIDE) {
                    float *cp = a->chCell32[i].policy; oak_store4(cdst, oak_load4(cp)); oak_store4(cp, loadNext ? oak_load4(csrc) : z4);
                }
            } else if (actions == 4u) {
                for (uint32_t i = 0u; i < chN; i++, cdst += OAK_CELL_STRIDE, csrc += OAK_CELL_STRIDE) {
                    float *cp = a->chCell32a4[i].policy; float4 o = oak_load4(cp); oak_store4(cdst, o);
                    float4 nv = loadNext ? oak_load4(csrc) : z4; nv.w = o.w; oak_store4(cp, nv);
                }
            } else if (actions == 5u) {
                for (uint32_t i = 0u; i < chN; i++, cdst += OAK_CELL_STRIDE, csrc += OAK_CELL_STRIDE) {
                    float *cp = a->chCell[i].policy; oak_store4(cdst, oak_load4(cp)); oak_store4(cp, loadNext ? oak_load4(csrc) : z4);
                }
            } else {
                for (uint32_t i = 0u; i < chN; i++, cdst += OAK_CELL_STRIDE, csrc += OAK_CELL_STRIDE) {
                    float *cp = a->chCell[i].policy; oak_store4(cdst, oak_load4(cp)); oak_store4(cp, loadNext ? oak_load4(csrc) : z4);
                    cdst[4] = a->chCell[i].p4; a->chCell[i].p4 = loadNext ? csrc[4] : 0.0f;
                }
            }
        }
        float *restrict dst = &a->cellPolicyBank[a->learner][0][0];
        const float *restrict src = &a->cellPolicyBank[next][0][0];
        if (a->box) {
            if (actions <= 3u) {
                BoxCellRow16 *restrict c = a->boxCell16;
                if (loadNext) {
                    for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, src += 16u, c += 4u) {
                        float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                        float4 n0 = oak_load4(src), n1 = oak_load4(src + 4u), n2 = oak_load4(src + 8u), n3 = oak_load4(src + 12u);
                        __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                        __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                        n0.w = o0.w; n1.w = o1.w; n2.w = o2.w; n3.w = o3.w;
                        oak_store4(c[0].policy, n0); oak_store4(c[1].policy, n1); oak_store4(c[2].policy, n2); oak_store4(c[3].policy, n3);
                    }
                } else {
                    for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, c += 4u) {
                        float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                        __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                        __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                        oak_store4(c[0].policy, (float4){ 0.0f, 0.0f, 0.0f, o0.w }); oak_store4(c[1].policy, (float4){ 0.0f, 0.0f, 0.0f, o1.w });
                        oak_store4(c[2].policy, (float4){ 0.0f, 0.0f, 0.0f, o2.w }); oak_store4(c[3].policy, (float4){ 0.0f, 0.0f, 0.0f, o3.w });
                    }
                }
            } else if (actions == 4u) {
                BoxCellRow32 *restrict c = a->boxCell32;
                if (loadNext) {
                    for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, src += 16u, c += 4u) {
                        float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                        float4 n0 = oak_load4(src), n1 = oak_load4(src + 4u), n2 = oak_load4(src + 8u), n3 = oak_load4(src + 12u);
                        __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                        __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                        oak_store4(c[0].policy, n0); oak_store4(c[1].policy, n1); oak_store4(c[2].policy, n2); oak_store4(c[3].policy, n3);
                    }
                } else {
                    for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, c += 4u) {
                        float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                        __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                        __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                        oak_store4(c[0].policy, z4); oak_store4(c[1].policy, z4); oak_store4(c[2].policy, z4); oak_store4(c[3].policy, z4);
                    }
                }
            } else {
                BoxCellRow32 *restrict c = a->boxCell32;
                if (loadNext) {
                    for (uint32_t i = 0u; i < OAK_TABLE; i++, dst += OAK_CELL_STRIDE, src += OAK_CELL_STRIDE, c++) {
                        float4 o0 = oak_load4(c->policy), n0 = oak_load4(src);
                        float o4 = c->policy[4], o5 = c->policy[5], n4 = src[4], n5 = src[5];
                        __builtin_nontemporal_store(o0, (float4 *)dst); dst[4] = o4; dst[5] = o5;
                        oak_store4(c->policy, n0); c->policy[4] = n4; c->policy[5] = n5;
                    }
                } else {
                    for (uint32_t i = 0u; i < OAK_TABLE; i++, dst += OAK_CELL_STRIDE, c++) {
                        float4 o0 = oak_load4(c->policy);
                        float o4 = c->policy[4], o5 = c->policy[5];
                        __builtin_nontemporal_store(o0, (float4 *)dst); dst[4] = o4; dst[5] = o5;
                        oak_store4(c->policy, z4); c->policy[4] = 0.0f; c->policy[5] = 0.0f;
                    }
                }
            }
        } else if (actions <= 2u) {
            CellRow16 *restrict c = a->cell16;
            if (loadNext) {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 4u, src += 4u, c += 4u) {
                    float4 o0 = (float4){ c[0].policy, c[1].policy, c[2].policy, c[3].policy };
                    float4 n0 = oak_load4(src);
                    __builtin_nontemporal_store(o0, (float4 *)dst);
                    c[0].policy = n0.x; c[1].policy = n0.y; c[2].policy = n0.z; c[3].policy = n0.w;
                }
            } else {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 4u, c += 4u) {
                    float4 o0 = (float4){ c[0].policy, c[1].policy, c[2].policy, c[3].policy };
                    __builtin_nontemporal_store(o0, (float4 *)dst);
                    c[0].policy = 0.0f; c[1].policy = 0.0f; c[2].policy = 0.0f; c[3].policy = 0.0f;
                }
            }
        } else if (actions == 3u) {
            CellRow32 *restrict c = a->cell32;
            if (loadNext) {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, src += 16u, c += 4u) {
                    float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                    float4 n0 = oak_load4(src), n1 = oak_load4(src + 4u), n2 = oak_load4(src + 8u), n3 = oak_load4(src + 12u);
                    __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                    __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                    oak_store4(c[0].policy, n0); oak_store4(c[1].policy, n1); oak_store4(c[2].policy, n2); oak_store4(c[3].policy, n3);
                }
            } else {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, c += 4u) {
                    float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                    __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                    __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                    oak_store4(c[0].policy, z4); oak_store4(c[1].policy, z4); oak_store4(c[2].policy, z4); oak_store4(c[3].policy, z4);
                }
            }
        } else if (actions == 4u) {
            CellRow32A4 *restrict c = a->cell32a4;
            if (loadNext) {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, src += 16u, c += 4u) {
                    float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                    float4 n0 = oak_load4(src), n1 = oak_load4(src + 4u), n2 = oak_load4(src + 8u), n3 = oak_load4(src + 12u);
                    __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                    __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                    n0.w = o0.w; n1.w = o1.w; n2.w = o2.w; n3.w = o3.w;
                    oak_store4(c[0].policy, n0); oak_store4(c[1].policy, n1); oak_store4(c[2].policy, n2); oak_store4(c[3].policy, n3);
                }
            } else {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, c += 4u) {
                    float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                    __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                    __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                    oak_store4(c[0].policy, (float4){ 0.0f, 0.0f, 0.0f, o0.w }); oak_store4(c[1].policy, (float4){ 0.0f, 0.0f, 0.0f, o1.w });
                    oak_store4(c[2].policy, (float4){ 0.0f, 0.0f, 0.0f, o2.w }); oak_store4(c[3].policy, (float4){ 0.0f, 0.0f, 0.0f, o3.w });
                }
            }
        } else if (actions == 5u) {
            CellRow *restrict c = a->cell;
            if (loadNext) {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, src += 16u, c += 4u) {
                    float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                    float4 n0 = oak_load4(src), n1 = oak_load4(src + 4u), n2 = oak_load4(src + 8u), n3 = oak_load4(src + 12u);
                    __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                    __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                    oak_store4(c[0].policy, n0); oak_store4(c[1].policy, n1); oak_store4(c[2].policy, n2); oak_store4(c[3].policy, n3);
                }
            } else {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 16u, c += 4u) {
                    float4 o0 = oak_load4(c[0].policy), o1 = oak_load4(c[1].policy), o2 = oak_load4(c[2].policy), o3 = oak_load4(c[3].policy);
                    __builtin_nontemporal_store(o0, (float4 *)dst); __builtin_nontemporal_store(o1, (float4 *)(dst + 4u));
                    __builtin_nontemporal_store(o2, (float4 *)(dst + 8u)); __builtin_nontemporal_store(o3, (float4 *)(dst + 12u));
                    oak_store4(c[0].policy, z4); oak_store4(c[1].policy, z4); oak_store4(c[2].policy, z4); oak_store4(c[3].policy, z4);
                }
            }
        } else {
            CellRow *restrict c = a->cell;
            if (loadNext) {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 32u, src += 32u, c += 4u) {
                    float4 a0 = oak_load4(c[0].policy), a1 = oak_load4(c[1].policy), a2 = oak_load4(c[2].policy), a3 = oak_load4(c[3].policy);
                    float p0 = c[0].p4, p1 = c[1].p4, p2 = c[2].p4, p3 = c[3].p4;
                    float4 s0 = oak_load4(src), s1 = oak_load4(src + 8u), s2 = oak_load4(src + 16u), s3 = oak_load4(src + 24u);
                    float n0 = src[4], n1 = src[12], n2 = src[20], n3 = src[28];
                    __builtin_nontemporal_store(a0, (float4 *)dst); dst[4] = p0;
                    __builtin_nontemporal_store(a1, (float4 *)(dst + 8u)); dst[12] = p1;
                    __builtin_nontemporal_store(a2, (float4 *)(dst + 16u)); dst[20] = p2;
                    __builtin_nontemporal_store(a3, (float4 *)(dst + 24u)); dst[28] = p3;
                    oak_store4(c[0].policy, s0); c[0].p4 = n0; oak_store4(c[1].policy, s1); c[1].p4 = n1;
                    oak_store4(c[2].policy, s2); c[2].p4 = n2; oak_store4(c[3].policy, s3); c[3].p4 = n3;
                }
            } else {
                for (uint32_t i = 0u; i < OAK_TABLE; i += 4u, dst += 32u, c += 4u) {
                    float4 a0 = oak_load4(c[0].policy), a1 = oak_load4(c[1].policy), a2 = oak_load4(c[2].policy), a3 = oak_load4(c[3].policy);
                    float p0 = c[0].p4, p1 = c[1].p4, p2 = c[2].p4, p3 = c[3].p4;
                    __builtin_nontemporal_store(a0, (float4 *)dst); dst[4] = p0;
                    __builtin_nontemporal_store(a1, (float4 *)(dst + 8u)); dst[12] = p1;
                    __builtin_nontemporal_store(a2, (float4 *)(dst + 16u)); dst[20] = p2;
                    __builtin_nontemporal_store(a3, (float4 *)(dst + 24u)); dst[28] = p3;
                    oak_store4(c[0].policy, z4); c[0].p4 = 0.0f; oak_store4(c[1].policy, z4); c[1].p4 = 0.0f;
                    oak_store4(c[2].policy, z4); c[2].p4 = 0.0f; oak_store4(c[3].policy, z4); c[3].p4 = 0.0f;
                }
            }
        }
        a->bankInit[a->learner] = 1u; a->pTraceBound = 0.0f; for (uint32_t d = 0u; d < OAK_POLICY_MAX; d++) a->pTraceNorm[d] = 0.0f; a->learner = next;
    }
    a->activeHead = next;
    uint32_t inputs = a->g.inputs;
    int compact;
    if (a->box) compact = a->exactHit >= 1.0f - a->exactHit;
    else {
        int covered = a->qTried[0] > a->qOpen[0] && a->qTried[0] + a->qOpen[0] <= OAK_PLAN_BUDGET && a->qOpen[1] > a->qTried[1];
        compact = covered || (a->exactHit >= 1.0f - a->g.ridgeFloor && a->qTried[1] > a->qOpen[1]);
    }
    a->coveredActions = compact;
    a->transfer = a->reuse > 0 && (a->qTried[0] >= OAK_EXACT || a->qOpen[0] > OAK_PLAN_BUDGET);
    if (a->transfer && (a->exactHit < 1.0f - a->exactHit || a->qTried[0] > a->qOpen[0])) compact = 1;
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
            float *w = h == a->learner ? a->policy : a->policyBank[h];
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

static inline uint32_t voteSize(const Votes *v) {
    uint8x8_t x;
    __builtin_memcpy(&x, v, sizeof x);
    x = vreinterpret_u8_u16(vset_lane_u16(0u, vreinterpret_u16_u8(x), 3));
    return v->count[0] == UINT8_MAX ? UINT32_MAX : vaddlv_u8(x);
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
    uint32_t valid = (uint32_t)(a->contextValid[j][base >> 6u] >> (base & 63u)) & 3u;
    uint32_t match = ((uint32_t)((valid & 1u) && v[0].owner == (uint16_t)key) | ((uint32_t)((valid & 2u) && v[1].owner == (uint16_t)key) << 1u));
    uint32_t slot = (match != 0u) ? match >> 1u : valid < 3u ? valid & 1u : voteSize(v) > voteSize(v + 1u);
    a->contextCell[j] = base + slot;
    a->contextFound[j] = match;
}

static inline void lookupDirections(OakAgent *a) {
    for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) locateDirections(a, j);
    a->contextReady = 1u;
}

static __attribute__((noinline, no_stack_protector)) void recoverDirections(OakAgent *a) {
    fetchDirections(a);
    lookupDirections(a);
}

static inline int countDirection(OakAgent *a, uint32_t j, uint32_t chosen) {
    uint32_t key = a->contextTag[j], index = a->contextCell[j];
    Votes *c = &a->context[j][index];
    uint64_t bit = UINT64_C(1) << (index & 63u);
    uint64_t *live = &a->contextValid[j][index >> 6u];
    if (!a->contextFound[j]) {
        *live |= bit;
        *c = (Votes){.owner = (uint16_t)key};
    } else if (c->count[0] == UINT8_MAX) {
        VoteTotal *v = &a->wide[j][index & (OAK_HIST - 1u)];
        if (v->owner == key) {
            int novel = v->count[chosen] == 0.0f;
            v->count[chosen] += 1.0f;
            return novel;
        }
        *c = (Votes){.owner = (uint16_t)key};
    }
    int novel = c->count[chosen] == 0u;
    if (++c->count[chosen] == UINT8_MAX) {
        VoteTotal *v = &a->wide[j][index & (OAK_HIST - 1u)];
        v->owner = key;
        for (uint32_t i = 0; i < OAK_POLICY_MAX; i++) v->count[i] = (float)c->count[i];
        c->count[0] = UINT8_MAX;
    }
    return novel;
}

static inline uint32_t evidenceOrder(float n) {
    return 31u - (uint32_t)__builtin_clz((uint32_t)n + 1u);
}

static inline void scoreProbabilities(OakAgent *a, uint32_t chosen) {
    Assessment *w = &a->correction;
    for (uint32_t j = 0; j < w->orders; j++) {
        Confidence *p = a->confidence[j];
        for (uint32_t i = 0; i < a->actionCount; i++) {
            float prob = w->posterior[i];
            float gradient = (float)(i == chosen) - prob;
            Confidence *v = p + w->position[j][i];
            v->energy += prob * (1.0f - prob);
            v->gain += gradient / (v->energy + (float)OAK_CONTEXT_LEVELS);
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
    if (!w->orders) return;
    float peak = w->vote[0], total = 0.0f;
    for (uint32_t i = 1; i < a->actionCount; i++) peak = fmaxf(peak, w->vote[i]);
    for (uint32_t i = 0; i < a->actionCount; i++) {
        float p = a->invActions + ctrl[i];
        if (!(p > 0.0f && p < 1.0f)) { w->orders = 0u; return; }
        float v = p * oak_exp(w->vote[i] - peak);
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
    uint32_t key = a->contextTag[j], index = a->contextCell[j];
    const Votes *c = &a->context[j][index];
    if (!a->contextFound[j]) return;
    float count[OAK_POLICY_MAX];
    if (c->count[0] == UINT8_MAX) {
        const VoteTotal *v = &a->wide[j][index & (OAK_HIST - 1u)];
        if (v->owner != key) return;
        for (uint32_t i = 0; i < OAK_POLICY_MAX; i++) count[i] = v->count[i];
    } else {
        for (uint32_t i = 0; i < OAK_POLICY_MAX; i++) count[i] = (float)c->count[i];
    }
    float total = 0.0f;
    uint32_t used = 0u;
    for (uint32_t i = 0; i < OAK_POLICY_MAX; i++) {
        total += count[i];
        used += count[i] > 0.0f;
    }
    compareOdds(a, count, used, total);
    float discount = 0.5f;
    float strength = 1.0f;
    float back = (float)used * discount;
    float inv = 1.0f / (total + strength);
    float mean = (total - back) * a->invActions;
    for (uint32_t i = 0; i < a->actionCount; i++)
        ctrl[i] = (count[i] - (count[i] > 0.0f ? discount : 0.0f) - mean + (strength + back) * ctrl[i]) * inv;
}

static inline void learnReturn(OakAgent *a, int target) {
    Retrieval *r = &a->recall;
    float error = (float)target - r->probability;
    for (uint32_t i = 0u; i < r->scans; i++) {
        Confidence *v = a->hazard + r->scan[i];
        v->energy += error * error;
        v->gain = keepFinite(v->gain, v->gain + error * oak_rsqrt_pos_s((float)r->scans * (v->energy + 1.0f)));
    }
    r->scans = 0u;
}

static inline void predictReturn(OakAgent *a) {
    Retrieval *r = &a->recall;
    uint32_t n = 0u;
    r->scan[n++] = addressHash(r->plans ? r->selected : OAK_JOURNEY);
    r->scan[n++] = r->phase;
    if (r->plans) {
        r->scan[n++] = addressHash(r->recent[r->selected].start);
        r->scan[n++] = addressHash(r->recent[r->selected + 1u].key * OAK_FNV);
    }
    for (uint32_t i = 0u; i < r->arrivals; i++) {
        uint32_t key = r->recent[i].key;
        r->scan[n++] = addressHash(key * OAK_FNV ^ i);
        r->scan[n++] = addressHash(key ^ OAK_FNV);
    }
    float sum = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        r->scan[i] &= OAK_HIST - 1u;
        sum += a->hazard[r->scan[i]].gain;
    }
    r->scans = n;
    float x = oak_exp(-fabsf(sum));
    r->probability = (sum < 0.0f ? x : 1.0f) / (1.0f + x);
}

static inline void reinforceLinks(OakAgent *a) {
    Retrieval *r = &a->recall;
    if (r->witness) {
        Recall hit = r->hit[r->witness - 1u];
        Reliability *p = r->accuracy + hit.local;
        p->hits += (float)(hit.path == r->path);
        p->misses += (float)(hit.path != r->path);
    }
    if (r->matches) {
        uint32_t hits = 0u;
        for (uint32_t i = 0u; i < r->matches; i++) hits += r->hit[i].path == r->path;
        float chance = (float)hits / (float)r->matches;
        for (uint32_t i = 0u; i < r->matches; i++) {
            Influence *v = a->trust + r->hit[i].cue;
            float success = (float)(r->hit[i].path == r->path);
            float delta = success - chance;
            v->gain += delta;
            v->energy += delta * delta;
            v->misses += 1.0f - success;
            v->hits += success;
        }
    }
    Passage *earlier = r->recent + r->selected;
    r->pairs = r->plans;
    r->forward = r->path;
    r->reverse = earlier->path;
    r->scope = earlier->scope;
    earlier->salience = 0.0f;
    for (uint32_t i = 0u; i < r->pairs; i++) {
        uint32_t cue = earlier[i + 1u].key;
        r->staged[i] = r->queries[i];
        r->staged[r->pairs + i] = addressHash(cue * OAK_FNV ^ r->head);
    }
}

static inline void retrieveLinks(OakAgent *a) {
    Retrieval *r = &a->recall;
    float high = 0.0f;
    for (uint32_t i = 0u; i < r->arrivals; i++) {
        if (r->recent[i].salience > high) {
            high = r->recent[i].salience;
            r->selected = i;
        }
    }
    r->matches = r->plans = r->witness = 0u;
    if (high == 0.0f) return;
    const Passage *p = r->recent + r->selected;
    for (uint32_t i = 1u; r->selected + i < r->arrivals; i++) {
        uint32_t key = addressHash(p[i].key * OAK_FNV ^ p->start);
        r->queries[r->plans++] = key;
        __builtin_prefetch(a->cueBook + (key & (OAK_CONTEXT_BINS - 1u)), 0, 3);
    }
    for (uint32_t i = 0u; i < r->plans; i++) {
        uint32_t key = r->queries[i];
        uint32_t slot = key & (OAK_CONTEXT_BINS - 1u);
        if (!(a->bound[slot >> 6u] & (UINT64_C(1) << (slot & 63u)))) continue;
        Binding x = a->cueBook[slot];
        if (x.key == key && x.path) {
            uint32_t cue = p[i + 1u].key & (OAK_HIST - 1u);
            r->hit[r->matches++] = (Recall){cue, x.path, p->scope == x.scope};
        }
    }
}

static __attribute__((noinline, no_stack_protector)) void closeRoute(OakAgent *a) {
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
    start->familiar |= !novel;
    int target = branch && start->familiar;
    learnReturn(a, target);
    if (target && r->plans) reinforceLinks(a);
    float salience = complete && !novel ? start->changes / (start->visits + 1.0f) : 0.0f;
    uint32_t scope = novel ? a->contextTag[OAK_SCOPE_LEVEL] : r->recent[0].scope;
    __builtin_memmove(r->recent + 1u, r->recent, (OAK_JOURNEY - 1u) * sizeof(Passage));
    r->recent[0] = (Passage){key, r->head, r->path, scope, salience};
    if (r->arrivals < OAK_JOURNEY) r->arrivals++;
    r->path = r->steps = r->head = 0u;
    r->familiar = a->contextFound[OAK_CONTEXT_LEVELS - 1u] != 0u;
    r->phase = a->contextTag[OAK_CONTEXT_LEVELS - 1u];
    retrieveLinks(a);
    if (r->familiar) predictReturn(a);
}


static inline uint32_t pathSlot(uint32_t code) {
    return addressHash(code) & (OAK_HIST - 1u);
}

static inline void learnEnding(OakAgent *a, uint32_t data) {
    uint32_t prefix = 1u;
    for (uint32_t i = 0u; i < OAK_CHAIN_ACTIONS; i++) {
        uint32_t d = (data & OAK_CHAIN_MASK) - 1u;
        if (d >= a->actionCount) break;
        VoteTotal *n = a->endings + pathSlot(prefix);
        if (n->owner != prefix) *n = (VoteTotal){.owner = prefix};
        n->count[d] += 1.0f;
        prefix |= (d + 1u) << (1u + i * OAK_CHAIN_BITS);
        data >>= OAK_CHAIN_BITS;
    }
}

static inline void followRoute(OakAgent *a, uint32_t chosen) {
    Retrieval *r = &a->recall;
    if (r->pairs) {
        if (!r->bound) {
            __builtin_memset(a->trust, 0, sizeof a->trust);
            __builtin_memset(a->endings, 0, sizeof a->endings);
            r->bound = 1u;
        }
        learnEnding(a, r->forward);
        for (uint32_t i = 0u; i < 2u * r->pairs; i++) {
            uint32_t key = r->staged[i], path = i < r->pairs ? r->forward : r->reverse;
            uint32_t slot = key & (OAK_CONTEXT_BINS - 1u);
            a->bound[slot >> 6u] |= UINT64_C(1) << (slot & 63u);
            a->cueBook[slot] = (Binding){key, path, r->scope};
        }
        r->pairs = 0u;
    }
    if (r->steps < OAK_CHAIN_ACTIONS && chosen != UINT32_MAX)
        r->path |= (chosen + 1u) << (r->steps * OAK_CHAIN_BITS);
    r->steps++;
}

static inline uint32_t selectRecall(const OakAgent *a) {
    const Retrieval *r = &a->recall;
    float priority = 0.0f;
    uint32_t chosen = 0u;
    for (uint32_t i = 0; i < r->matches; i++) {
        Recall hit = r->hit[i];
        if (((hit.path & OAK_CHAIN_MASK) - 1u) >= a->actionCount) continue;
        Influence w = a->trust[hit.cue];
        if (w.gain <= 0.0f) continue;
        float score = w.gain * w.gain / (1.0f + w.energy);
        if (score > priority) {
            priority = score;
            chosen = i + 1u;
        }
    }
    return chosen;
}

static inline void useRoutes(OakAgent *a, float *ctrl) {
    Retrieval *r = &a->recall;
    if (!r->bound || !r->familiar || r->steps >= OAK_CHAIN_ACTIONS) return;
    uint32_t prefix = (r->path << 1u) | 1u;
    const VoteTotal *n = a->endings + pathSlot(prefix);
    if (n->owner != prefix) return;
    float count = 0.0f, used = 0.0f;
    for (uint32_t i = 0; i < a->actionCount; i++) {
        count += n->count[i];
        used += (float)(n->count[i] > 0.0f);
    }
    if (r->steps == 0u) r->witness = selectRecall(a);
    uint32_t predicted = UINT32_MAX;
    float strength = 0.0f;
    if (r->witness) {
        Recall hit = r->hit[r->witness - 1u];
        uint32_t width = r->steps * OAK_CHAIN_BITS;
        if ((hit.path & ((1u << width) - 1u)) == r->path) {
            predicted = ((hit.path >> width) & OAK_CHAIN_MASK) - 1u;
            if (predicted < a->actionCount) {
                Influence w = a->trust[hit.cue];
                Reliability p = r->accuracy[hit.local];
                float prior = w.hits / (w.hits + w.misses + 1.0f);
                float odds = (p.hits + prior) / (p.misses + 1.0f - prior);
                strength = finiteOrZero(odds * r->probability);
            }
        }
    }
    float inv = 1.0f / (count + 1.0f);
    for (uint32_t i = 0; i < a->actionCount; i++) {
        float mean = ((n->count[i] - count * a->invActions) / used + ctrl[i]) * inv;
        float base = ctrl[i] + r->probability * (mean - ctrl[i]);
        float vote = i == predicted ? strength : 0.0f;
        ctrl[i] = (base + vote - strength * a->invActions) / (1.0f + strength);
    }
}


static __attribute__((noinline, no_stack_protector)) void reinforceDirections(OakAgent *a, Response *detail, float4 gx, float4 gy, float4 low, float4 high) {
    float h[OAK_CELL_STRIDE];
    oak_store4(h, gx);
    oak_store4(h + 4u, gy);
    float delta[OAK_CELL_STRIDE];
    oak_store4(delta, low);
    oak_store4(delta + 4u, high);
    uint32_t best = 0u;
    for (uint32_t i = 1; i < a->actionCount; i++)
        if (h[i] > h[best] || (h[i] == h[best] && delta[i] > delta[best])) best = i;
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

static inline __attribute__((always_inline)) void learnTransition(OakAgent *a, uint32_t key, uint32x4_t n, float4 lo, float4 hi) {
    float4 gain = splat4(oak_rcp_fast_s(a->localSigma));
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
        if (a->mixed) {
            a->learned[last] = a->change;
            a->revised[last >> 6u] |= m;
        } else {
            a->revised[last >> 6u] &= ~m;
        }
    }
    a->transitionIndex = ix;
    float4 act0 = select4((lane4)vcltq_u32((uint32x4_t){0, 1, 2, 3}, n), oak_load4(a->actionSignal), splat4(0.0f));
    float4 act1 = select4((lane4)vcltq_u32((uint32x4_t){4, 5, 6, 7}, n), oak_load4(a->actionSignal + 4u), splat4(0.0f));
    float4 dx = lo * gain, dy = hi * gain;
    float effort = oak_sum4(dx * dx + dy * dy);
    float4 gx = splat4(0.0f), gy = gx, low = gx, high = gx;
    if (!(a->observed[ix >> 6u] & (UINT64_C(1) << (ix & 63u))) || a->transition[ix].key != tag) {
        *r = (Transition){ .key = tag };
        a->mixed = 0u;
    } else {
        *r = a->transition[ix];
        a->mixed = 1u;
        a->change = (a->revised[ix >> 6u] & (UINT64_C(1) << (ix & 63u))) ? a->learned[ix] : (Direction){0};
        float4 step0 = act0 - oak_load4(r->act), step1 = act1 - (float4){r->act[4], r->act[5], 0.0f, 0.0f};
        if (a->actionCount > 1u) {
            float4 diff = splat4(a->reward - r->last);
            float4 zero = splat4(0.0f);
            low = diff * step0;
            high = diff * step1;
            float4 v0 = oak_load4(a->change.tangent), v1 = (float4){a->change.tangent[4], a->change.tangent[5], 0.0f, 0.0f};
            v0 += (float4)vcvtq_f32_s32((int32x4_t)(low < zero) - (int32x4_t)(low > zero));
            v1 += (float4)vcvtq_f32_s32((int32x4_t)(high < zero) - (int32x4_t)(high > zero));
            oak_store4(a->change.tangent, v0); a->change.tangent[4] = v1.x; a->change.tangent[5] = v1.y;
            gx = v0;
            gy = v1;
        } else {
            float dd = oak_sum4(step0 * step0 + step1 * step1);
            float scale = a->sampleNoise;
            float4 v0 = oak_load4(a->change.tangent), v1 = (float4){a->change.tangent[4], a->change.tangent[5], 0.0f, 0.0f};
            float error = (a->reward - r->last) - oak_sum4(v0 * step0 + v1 * step1);
            float sensitivity = dd > 0.0f ? oak_rcp_fast_s(dd) : 0.0f;
            float4 gainDirect = splat4(finiteOrZero(error * sensitivity));
            v0 = oak_keepFinite4(v0, v0 + gainDirect * step0);
            v1 = oak_keepFinite4(v1, v1 + gainDirect * step1);
            oak_store4(a->change.tangent, v0); a->change.tangent[4] = v1.x; a->change.tangent[5] = v1.y;
            float4 weight = splat4(scale * scale);
            gx = (splat4(1.0f) - act0 * act0) * v0 * weight;
            gy = (splat4(1.0f) - act1 * act1) * v1 * weight;
        }
    }
    r->last = a->reward;
    oak_store4(r->act, act0); r->act[4] = act1.x; r->act[5] = act1.y;
    Response *detail = a->detail + previous;
    if (!responseHit(a->detail, a->known, previous, a->previousPreciseKey)) {
        a->known[previous >> 6u] |= UINT64_C(1) << (previous & 63u);
        *detail = (Response){ .owner = a->previousPreciseKey };
    }
    detail->weight = keepFinite(detail->weight, detail->weight + effort);
    float sq = oak_sum4(gx * gx + gy * gy);
    if (a->actionCount > 1u) {
        if (!(sq > 0.0f && isfinite(sq))) { followRoute(a, UINT32_MAX); return; }
        reinforceDirections(a, detail, gx, gy, low, high);
        return;
    }
    detail->energy = keepFinite(detail->energy, detail->energy + sq * a->invActions);
    if (detail->energy > 0.0f) {
        float4 step = splat4(OAK_ACTION_SCALE * oak_rsqrt_pos_s(detail->energy));
        float4 v = oak_load4(detail->offset);
        oak_store4(detail->offset, oak_keepFinite4(v, v + gx * step));
    }
    uint32_t k = a->sequenceCell;
    Correction *t = a->sequence + k;
    uint64_t mask = UINT64_C(1) << (k & 63u);
    uint64_t *active = a->listed + (k >> 6u);
    if (!(*active & mask) || t->owner != a->priorSequence) {
        *active |= mask;
        *t = (Correction){ .owner = a->priorSequence };
    }
    if (sq > 0.0f && isfinite(sq)) {
        t->energy = keepFinite(t->energy, t->energy + sq);
        float4 v = oak_load4(t->sum);
        oak_store4(t->sum, oak_keepFinite4(v, v + gx));
    }
}

static __attribute__((noinline, no_stack_protector)) void applyResponse(OakAgent *a, const float *obs) {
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
    if (a->stepCount) {
        uint32x4_t n = vdupq_n_u32(a->actionCount);
        float4 lo = select4((lane4)vcltq_u32((uint32x4_t){0, 1, 2, 3}, n), oak_load4(a->actorCredit), splat4(0.0f));
        float4 hi = select4((lane4)vcltq_u32((uint32x4_t){4, 5, 6, 7}, n), oak_load4(a->actorCredit + 4u), splat4(0.0f));
        learnResponse(a->response, a->written, a->priorResponse, a->priorKey, a->td, a->invActions, lo, hi);
        learnTransition(a, key, n, lo, hi);
    }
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
    a->priorResponse = a->responseCell;
    a->priorKey = a->responseKey;
    a->previousPrecise = cell;
    a->previousPreciseKey = key;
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
    if (responseHit(a->detail, a->known, cell, key)) {
        const Response *r = a->detail + cell;
        if (a->actionCount > 1u && r->energy > 0.0f) fetchDirections(a);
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
    if (a->actionCount > 1u) return;
    const Correction *t = a->sequence + leafIndex;
    if ((a->listed[leafIndex >> 6u] & (UINT64_C(1) << (leafIndex & 63u))) && t->owner == seq) {
        float4 x = oak_load4(t->sum), y = {t->sum[4], t->sum[5], 0.0f, 0.0f};
        float evidence = oak_sum4(x * x + y * y);
        float agreement = evidence > 0.0f ? evidence * oak_rcp_fast_s(evidence + t->energy) : 0.0f;
        float gain = t->energy > 0.0f ? agreement * OAK_ACTION_SCALE * oak_rsqrt_pos_s(t->energy * a->invActions) : 0.0f;
        float4 m = oak_load4(a->logit), h = oak_load4(a->logit + 4u);
        oak_store4(a->logit, oak_keepFinite4(m, __builtin_elementwise_fma(splat4(gain), x, m)));
        oak_store4(a->logit + 4u, oak_keepFinite4(h, __builtin_elementwise_fma(splat4(gain), y, h)));
    }
}
static __attribute__((noinline, no_stack_protector)) void combineDirections(OakAgent *a, float *ctrl, const Response *r, float evidence) {
    __builtin_memset(a->correction.vote, 0, sizeof a->correction.vote);
    lookupDirections(a);
    float prior = (float)a->actionCount;
    float w = 1.0f / (prior + evidence);
    float mean = evidence * a->invActions;
    for (uint32_t i = 0; i < a->actionCount; i++)
        ctrl[i] = (r->offset[i] - mean + prior * ctrl[i]) * w;
    for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) readDirections(a, j, ctrl);
    resolveOdds(a, ctrl);
    useRoutes(a, ctrl);
    float certainty = evidence / (1.0f + evidence);
    for (uint32_t i = 0; i < a->actionCount; i++)
        a->actionSignal[i] = ctrl[i] = ctrl[i] * certainty;
}

static inline void applyDirections(OakAgent *a, float *ctrl) {
    a->correction.orders = 0u;
    if (!responseHit(a->detail, a->known, a->previousPrecise, a->previousPreciseKey)) return;
    const Response *r = a->detail + a->previousPrecise;
    if (r->energy > 0.0f) combineDirections(a, ctrl, r, r->energy);
}

static inline void improvePolicy(OakAgent *a) {
    a->qInvNoise = 0.0f;
    if (!a->coveredActions && !a->transfer) return;
    float noise = a->qCellNoise + a->tdSquare + a->rewardVariance;
    a->qInvNoise = noise > 0.0f ? oak_rsqrt_pos_s(noise) : 0.0f;
    float vote = a->qTrust;
    if (!a->coveredActions) {
        float signal = a->qSupport * a->qSupport;
        float bits = (float)(32u - (uint32_t)__builtin_clz(a->stepCount));
        float price = a->qTrustEnergy * bits * 0x1.62e43p-1f;
        if (!(signal > price)) return;
        vote = OAK_ACTION_SCALE * a->qSupport * oak_rsqrt_pos_s(a->qTrustEnergy) * ((signal - price) * oak_rcp_fast_s(signal));
    }
    float4 inv = splat4(vote * a->qInvNoise);
    for (uint32_t d = 0; d < OAK_CELL_STRIDE; d += 4u) {
        float4 m = oak_load4(a->logit + d);
        oak_store4(a->logit+d, oak_keepFinite4(m,__builtin_elementwise_fma(inv, oak_load4(a->qCellValue+d),m)));
    }
}
__attribute__((noinline)) void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step, const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane; (void)env; (void)done;
    OakAgent *a = (OakAgent *)state;
    a->blockReward += finiteOrZero(reward);
    if (++a->blockSteps == OAK_BLOCK) rotate(a, seed, step);
    a->reward = reward; a->stepCount = step; a->slot = step & 1u; a->fSlot = step == 0u ? 0u : (a->fSlot == 2u ? 0u : a->fSlot + 1u);
    a->prevInvStep = a->invStep; a->invStep = step < OAK_FEATURE_TIMESCALE ? INV_VISITS[step + 1u] : 1.0f / ((float)step + 1.0f);
    perceive(a, obs);
    evaluate(a);
    if (a->box) applyResponse(a, obs);
    else if (step > 0u) {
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
        improvePolicy(a);
    }
    sampleAction(a, seed, step, ctrl);
    if (a->box && a->actionCount > 1u) applyDirections(a, ctrl);
    learn(a);
    a->stepCount = step + 1u;
}

#define OAK_FORK_ACTIVE
static inline int oakForkActive(uint32_t *dst, const uint32_t *src) {
    const OakAgent *a = (const OakAgent *)src;
    OakAgent *b = (OakAgent *)dst;
    if (a->box && a->actionCount > 3u && a->blockSteps + 1u < OAK_BLOCK) {
        __builtin_memcpy(b, a, __builtin_offsetof(OakAgent, cell));
        const uint32_t *active = a->cellActive + a->slot * OAK_CELLS;
        for (uint32_t i = 0; i < a->g.tuples; i++) b->boxCell32[active[i]] = a->boxCell32[active[i]];
        uint32_t index = a->priorResponse;
        uint64_t group = a->written[index >> 6u];
        b->written[index >> 6u] = group;
        if (group & (UINT64_C(1) << (index & 63u))) b->response[index] = a->response[index];
        index = a->previousPrecise;
        group = a->known[index >> 6u];
        b->known[index >> 6u] = group;
        if (group & (UINT64_C(1) << (index & 63u))) b->detail[index] = a->detail[index];
        for (uint32_t j = 0u; j < OAK_CONTEXT_LEVELS; j++) {
            index = a->contextReady ? a->contextCell[j] : contextBase(recentContext(a, j));
            uint32_t limit = index + (a->contextReady ? 1u : OAK_CONTEXT_WAYS);
            for (; index < limit; index++) {
                group = a->contextValid[j][index >> 6u];
                b->contextValid[j][index >> 6u] = group;
                if (group & (UINT64_C(1) << (index & 63u))) {
                    b->context[j][index] = a->context[j][index];
                    uint32_t row = index & (OAK_HIST - 1u);
                    __builtin_memcpy(&b->wide[j][row], &a->wide[j][row], sizeof(VoteTotal));
                }
            }
        }
        for (uint32_t i = 0; i < a->recall.matches; i++) {
            index = a->recall.hit[i].cue;
            b->trust[index] = a->trust[index];
        }
        if (a->recall.pairs && a->recall.bound) {
            uint32_t prefix = 1u, data = a->recall.forward;
            for (uint32_t i = 0u; i < OAK_CHAIN_ACTIONS; i++) {
                index = pathSlot(prefix);
                b->endings[index] = a->endings[index];
                prefix |= (data & OAK_CHAIN_MASK) << (1u + i * OAK_CHAIN_BITS);
                data >>= OAK_CHAIN_BITS;
            }
        }
        index = a->recall.head & (OAK_HIST - 1u);
        b->heads[index] = a->heads[index];
        index = addressHash(a->segment) & (OAK_HIST - 1u);
        b->ends[index] = a->ends[index];
        for (uint32_t i = 0u; i < a->recall.scans; i++) {
            index = a->recall.scan[i];
            b->hazard[index] = a->hazard[index];
        }
        for (uint32_t i = 0u; i < 2u * a->recall.pairs; i++) {
            index = a->recall.staged[i] & (OAK_CONTEXT_BINS - 1u);
            group = a->bound[index >> 6u];
            b->bound[index >> 6u] = group;
            if (group & (UINT64_C(1) << (index & 63u))) b->cueBook[index] = a->cueBook[index];
        }
        for (uint32_t j = 0; j < a->correction.orders; j++) {
            for (uint32_t i = 0u; i < a->actionCount; i++) {
                index = a->correction.position[j][i];
                b->confidence[j][index] = a->confidence[j][index];
            }
        }
        index = a->transitionIndex;
        group = a->observed[index >> 6u];
        b->observed[index >> 6u] = group;
        if (group & (UINT64_C(1) << (index & 63u))) b->transition[index] = a->transition[index];
        group = a->revised[index >> 6u];
        b->revised[index >> 6u] = group;
        if (group & (UINT64_C(1) << (index & 63u))) b->learned[index] = a->learned[index];
        return 1;
    }
    return 0;
}
