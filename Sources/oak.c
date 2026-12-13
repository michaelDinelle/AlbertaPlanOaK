#include "geometry.h"
#include "policy.h"

_Static_assert(OAK_LANES == 1u, "");
_Static_assert(OAK_POLICY_MAX == 6u, "");
_Static_assert(OAK_UNITS % 8u == 0u, "");
_Static_assert(OAK_FANIN_BLOCKS == 8u, "");
_Static_assert(OAK_FANIN / OAK_FANIN_BLOCKS == 4u, "");
_Static_assert(2u * OAK_WINDOW_SETS == OAK_UNITS, "");
_Static_assert(OAK_FEATURE_MAX % 8u == 0u, "");
_Static_assert(OAK_TUPLES == 23u, "");
_Static_assert(OAK_TAPS == 2u * OAK_TRACE_LEVELS, "");
_Static_assert(OAK_PERMS * OAK_PERM_STRIDE * sizeof(float) <= 65535u, "");
_Static_assert(OAK_ACTION_PARAMS % 4u == 0u, "");
_Static_assert(OAK_OBSERVATION_LIMIT % 4u == 0u, "");

static inline float4 oak_load4(const float *p) { float4 v; __builtin_memcpy(&v, p, sizeof v); return v; }
static inline float4 oak_load4_off(const float *p, uint16_t off) { float4 v; __builtin_memcpy(&v, (const char *)p + off, sizeof v); return v; }
static inline void oak_store4(float *p, float4 v) { __builtin_memcpy(p, &v, sizeof v); }
static inline lane4 oak_finite4(float4 v) { return (lane4)vcaltq_f32((float32x4_t)v, vdupq_n_f32(INFINITY)); }
static inline float oak_sum4(float4 v) { float32x4_t p = vpaddq_f32((float32x4_t)v, (float32x4_t)v); return vget_lane_f32(vpadd_f32(vget_low_f32(p), vget_low_f32(p)), 0); }
static inline float4 oak_keepFinite4(float4 oldv, float4 newv) { return select4(oak_finite4(newv), newv, oldv); }
static inline float4 oak_finiteOrZero4(float4 v) { return select4(oak_finite4(v), v, splat4(0.0f)); }
static inline float4 oak_rsqrt4(float4 x) {
    float32x4_t v = (float32x4_t)x, r = vrsqrteq_f32(v);
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(v, r), r)); r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(v, r), r));
    return select4((lane4)(x > splat4(0.0f)), (float4)r, splat4(0.0f));
}
static inline float4 oak_rsqrt4_pos(float4 x) { float32x4_t v = (float32x4_t)x, r = vrsqrteq_f32(v); return (float4)vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(v, r), r)); }
static inline float4 oak_rsqrt4_fast(float4 x) { return select4((lane4)(x > splat4(0.0f)), oak_rsqrt4_pos(x), splat4(0.0f)); }
static inline float4 oak_rcp4_fast(float4 x) { float32x4_t v = (float32x4_t)x, r = vrecpeq_f32(v); return (float4)vmulq_f32(r, vrecpsq_f32(v, r)); }
static inline float4 oak_hsum4(float4 a, float4 b, float4 c, float4 d) { return (float4)vpaddq_f32(vpaddq_f32((float32x4_t)a, (float32x4_t)b), vpaddq_f32((float32x4_t)c, (float32x4_t)d)); }
static inline float4 oak_exp4_le0(float4 x) {
    float4 n = __builtin_elementwise_floor(__builtin_elementwise_fma(x, splat4(1.44269504f), splat4(0.5f)));
    float4 f = __builtin_elementwise_fma(-n, splat4(1.428606765330187e-06f), __builtin_elementwise_fma(-n, splat4(0.693145751953125f), x));
    float4 p = __builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(__builtin_elementwise_fma(splat4(1.0f / 5040.0f), f, splat4(1.0f / 720.0f)), f, splat4(1.0f / 120.0f)), f, splat4(1.0f / 24.0f)), f, splat4(1.0f / 6.0f)), f, splat4(0.5f)), f, splat4(1.0f)), f, splat4(1.0f));
    float4 pow2 = (float4)vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32((float32x4_t)__builtin_elementwise_max(n, splat4(-149.0f))), vdupq_n_s32(127)), 23));
    return select4((lane4)(x < splat4(-87.33654f)), splat4(0.0f), p * pow2);
}
static inline float4 oak_tanh4(float4 x) {
    float4 a = __builtin_elementwise_abs(x), x2 = a * a;
    float4 num = a * __builtin_elementwise_fma(x2, __builtin_elementwise_fma(x2, __builtin_elementwise_fma(x2, splat4(1.0f), splat4(378.0f)), splat4(17325.0f)), splat4(135135.0f));
    float4 den = __builtin_elementwise_fma(x2, __builtin_elementwise_fma(x2, __builtin_elementwise_fma(x2, splat4(28.0f), splat4(3150.0f)), splat4(62370.0f)), splat4(135135.0f));
    float4 t = select4((lane4)(a > splat4(5.0f)), splat4(1.0f), num * oak_rcp4_fast(den));
    return select4((lane4)(x != x), x, (float4)(((lane4)t) | (((lane4)x) & 0x80000000u)));
}

typedef struct { float mean, second, alpha, beta, trace, energy; } Channel;
typedef struct { float m[4], s[4], cm[4], cs[4]; } TraceStat4;
typedef struct { float q[OAK_POLICY_MAX], pad, value, policy[OAK_CELL_STRIDE]; } CellRow;
typedef struct { float q[OAK_POLICY_MAX]; uint32_t owner; uint16_t visits[OAK_POLICY_MAX]; } TableRowHead;
static const uint32_t VISIT_COUNT = UINT16_MAX >> 1u;
typedef struct { TableRowHead h; uint16_t predCell[OAK_DYNA_PREDS], predMeta; uint8_t modelProb[OAK_POLICY_MAX][3], modelTag[OAK_POLICY_MAX][2]; uint16_t modelNext[OAK_POLICY_MAX][2]; float modelReward[OAK_POLICY_MAX]; } ExactRow;
typedef struct { TableRowHead h; uint8_t distance[OAK_POLICY_MAX], pad[18]; } HistRow;
_Static_assert(sizeof(CellRow) == 64u && sizeof(ExactRow) == 128u && sizeof(HistRow) == 64u, "");
_Static_assert(__builtin_offsetof(TableRowHead, visits) + sizeof(((TableRowHead *)0)->visits) >= sizeof(uint16x8_t) && OAK_POLICY_MAX <= sizeof(uint8x8_t), "");
_Static_assert(sizeof(HistRow) - __builtin_offsetof(HistRow, distance) >= sizeof(uint8x8_t), "");

typedef struct {
    float feature[2u * OAK_FEATURE_MAX];
    _Alignas(16) float permInput[3u * OAK_PERMS * OAK_PERM_STRIDE];
    float projectionStep[OAK_UNITS], valueWeight[OAK_FEATURE_MAX], valueTrace[OAK_FEATURE_MAX];
    float policy[OAK_HEADS * OAK_POLICY_MAX * OAK_FEATURE_MAX], policyTrace[OAK_POLICY_MAX * OAK_FEATURE_MAX];
    float projection[OAK_UNITS * OAK_FANIN], unitEnergy[2u * OAK_UNITS], unitGate[OAK_UNITS];
    uint16_t inputPerm[OAK_PERMS * OAK_SOURCES_MAX], unitBlock[OAK_WINDOW_SETS * OAK_FANIN_BLOCKS];
    float traceLevel[OAK_TRACE_LEVELS * OAK_OBSERVATION_LIMIT], control[OAK_OBSERVATION_LIMIT * OAK_CELL_STRIDE];
    TraceStat4 traceStat[(OAK_TRACE_LEVELS * OAK_OBSERVATION_LIMIT + 3u) / 4u];
    uint32_t cellActive[2u * OAK_CELLS];
    float chMean[OAK_OBSERVATION_LIMIT], chSecond[OAK_OBSERVATION_LIMIT], chAlpha[OAK_OBSERVATION_LIMIT], chTrace[OAK_OBSERVATION_LIMIT], chEnergy[OAK_OBSERVATION_LIMIT], chCorr[OAK_OBSERVATION_LIMIT];
    Channel actorMeta[OAK_HEADS];
    float4 tailMean, tailSecond, tailAlpha, tailBeta, tailTrace, tailEnergy;
    float headMean[OAK_ARMS], headSquare[OAK_ARMS], headWeight[OAK_ARMS], blockReward, obsCorr, prevCorr;
    uint32_t headBlocks[OAK_ARMS], activeHead, learner, blockSteps, blockCount, self;
    float actionSignal[OAK_ACTION_PARAMS], actorCredit[OAK_POLICY_MAX], rowCredit[OAK_POLICY_MAX], actorCreditStaging[OAK_POLICY_MAX], logit[OAK_POLICY_MAX];
    float reward, td, tdNormalized, tdInv, tdSquare, advantage, advantageCenter, averageReward, actorStep, betaFloor;
    float rewardMean, rewardVariance, aspiration, rewardSquare, traceEnergy, featureEnergy, previousValue, priorValue;
    float projBound, valBound, polBound[OAK_HEADS], pTraceBound, cellBound, traceBound, featBound[2], pTraceNorm[OAK_POLICY_MAX];
    OakGeometry g;
    uint32_t observationCount, actionCount, box, stepCount, slot, sources, permStride, tupleOffset;
    uint32_t qCell[2u * OAK_KEYS], qTag[2u * OAK_KEYS], action, qCellAct, qTried[OAK_KEYS], qOpen[OAK_KEYS], qUnder, projectionIdle;
    float qSum[OAK_KEYS], qNoise[OAK_KEYS], tableFloor[OAK_KEYS], tableGrow, tableShrink, qCellValue[OAK_POLICY_MAX], qCellTaken, qCellGain, qCellNoise, qCellStep;
    uint32_t psTag[OAK_DYNA_QUEUE], psCount, planGeneration, planLength, planIndex;
    float psPrio[OAK_DYNA_QUEUE];
    uint16_t psCell[OAK_DYNA_QUEUE];
    uint8_t bankInit[OAK_HEADS];
    uint32_t delayKey[OAK_DELAY_LINE], delayPair[OAK_DELAY_LINE], tapKey, tapCount[2];
    uint32_t hashWeight[OAK_OBSERVATION_LIMIT], hashPower;
    uint32_t fineCode[(1u + OAK_TRACE_LEVELS) * OAK_OBSERVATION_LIMIT], coarseCode[(1u + OAK_TRACE_LEVELS) * OAK_OBSERVATION_LIMIT], settledCode[OAK_TRACE_LEVELS * OAK_OBSERVATION_LIMIT];
    _Alignas(128) CellRow cell[OAK_TABLE];
    _Alignas(128) ExactRow exactTable[OAK_EXACT];
    _Alignas(128) HistRow histTable[OAK_HIST];
    uint16_t planQueue[OAK_PLAN_BUDGET], planCells[OAK_PLAN_BUDGET], planParent[OAK_EXACT];
    uint8_t planActions[OAK_PLAN_BUDGET], planParentAction[OAK_EXACT];
    uint32_t planStamp[OAK_EXACT];
    _Alignas(128) float cellPolicyBank[OAK_HEADS][OAK_TABLE][OAK_CELL_STRIDE];
} OakAgent;

enum { SCALE_TD, SCALE_RAW, SCALE_MAGNITUDE };
enum { TABLE_GREEDY, TABLE_FRONTIER, TABLE_PLAN, TABLE_CELLQ };
static const uint8_t HEAD_SCALE[OAK_HEADS] = { SCALE_TD, SCALE_RAW, SCALE_RAW }, HEAD_NATURAL[OAK_HEADS] = { 0u, 1u, 0u }, HEAD_ASPIRE[OAK_HEADS] = { 1u, 1u, 0u }, HEAD_TRUST[OAK_HEADS] = { 0u, 0u, 1u };
static const float HEAD_DECAY[OAK_HEADS] = { 0.5f, 0.75f, 0.875f };
static const uint8_t TABLE_KEY[OAK_TABLE_ARMS] = { 0u, 1u, 0u, 1u, 0u }, TABLE_MODE[OAK_TABLE_ARMS] = { TABLE_GREEDY, TABLE_GREEDY, TABLE_PLAN, TABLE_FRONTIER, TABLE_CELLQ };

static inline float *features(OakAgent *a, uint32_t slot) { return a->feature + slot * a->g.features; }
static inline float *projectionInput(OakAgent *a, uint32_t slot) { return a->permInput + slot * OAK_PERMS * a->permStride; }
static inline float *headPolicy(OakAgent *a) { return a->policy + a->learner * OAK_POLICY_MAX * a->g.features; }
static inline uint32_t policyRows(const OakAgent *a) { return a->actionCount - (a->box ? 0u : 1u); }
static inline TableRowHead *tableRow(OakAgent *a, uint32_t key, uint32_t cell) { return key == 0u ? &a->exactTable[cell].h : &a->histTable[cell].h; }
static inline const TableRowHead *tableRowConst(const OakAgent *a, uint32_t key, uint32_t cell) { return key == 0u ? &a->exactTable[cell].h : &a->histTable[cell].h; }
static inline uint8_t tag8(uint32_t tag) { return (uint8_t)(((tag ^ (tag >> 8u) ^ (tag >> 16u) ^ (tag >> 24u)) & 0xffu) | 1u); }
static inline float trackingRateFor(uint32_t step, uint32_t cap) { return fmaxf(1.0f / ((float)step + 1.0f), 1.0f / (float)(cap > 1u ? cap : 1u)); }
static inline __attribute__((always_inline)) void projectUnits(OakAgent *a, const float *restrict px, const float *restrict previous, float *restrict unit, float *restrict energies, int learning) {
    float *restrict proj = a->projection;
    const uint16_t *restrict offsets = a->unitBlock;
    #pragma clang loop unroll(disable)
    for (uint32_t q = 0u; q < OAK_WINDOW_SETS; q++) {
        float32x2_t step; __builtin_memcpy(&step, a->projectionStep + 2u * q, sizeof step);
        float *weight = proj + q * OAK_FANIN_BLOCKS * 8u;
        uint64_t blk[OAK_FANIN_BLOCKS / 4u]; __builtin_memcpy(blk, offsets + q * OAK_FANIN_BLOCKS, sizeof blk);
        float4 sum0[4], sum1[4], sq[4];
        #pragma clang loop unroll(full)
        for (uint32_t k = 0u; k < OAK_FANIN_BLOCKS; k++) {
            uint64_t offset = (blk[k / 4u] >> (16u * (k % 4u))) & 0xffffu;
            float4 w0 = oak_load4(weight + 8u * k), w1 = oak_load4(weight + 8u * k + 4u);
            if (learning) {
                float32x4_t pv = (float32x4_t)oak_load4_off(previous, offset);
                w0 = (float4)vfmaq_lane_f32((float32x4_t)w0, pv, step, 0);
                w1 = (float4)vfmaq_lane_f32((float32x4_t)w1, pv, step, 1);
                oak_store4(weight + 8u * k, w0); oak_store4(weight + 8u * k + 4u, w1);
            }
            float4 v = oak_load4_off(px, offset);
            if (k < 4u) {
                sum0[k] = w0 * v;
                sum1[k] = w1 * v;
                sq[k] = v * v;
            } else {
                sum0[k - 4u] = __builtin_elementwise_fma(w0, v, sum0[k - 4u]);
                sum1[k - 4u] = __builtin_elementwise_fma(w1, v, sum1[k - 4u]);
                sq[k - 4u] = __builtin_elementwise_fma(v, v, sq[k - 4u]);
            }
        }
        float4 dot0 = (sum0[0] + sum0[1]) + (sum0[2] + sum0[3]), dot1 = (sum1[0] + sum1[1]) + (sum1[2] + sum1[3]);
        float4 energy = (sq[0] + sq[1]) + (sq[2] + sq[3]);
        float32x4_t reduced = vpaddq_f32(vpaddq_f32((float32x4_t)dot0, (float32x4_t)dot1), vpaddq_f32((float32x4_t)energy, (float32x4_t)energy));
        float32x2_t pairUnits = vget_low_f32(reduced), pairEnergy = vget_high_f32(reduced);
        __builtin_memcpy(unit + 2u * q, &pairUnits, sizeof pairUnits);
        __builtin_memcpy(energies + 2u * q, &pairEnergy, sizeof pairEnergy);
    }
}
static inline float unitEnergyMax(const float *restrict energies) {
    float4 m = splat4(0.0f);
    for (uint32_t k = 0u; k < OAK_UNITS; k += 4u) m = __builtin_elementwise_max(m, oak_load4(energies + k));
    return vmaxvq_f32((float32x4_t)m);
}

static inline float dotProduct(const float *restrict x, const float *restrict y, uint32_t n) {
    float4 s0 = splat4(0.0f), s1 = s0, s2 = s0, s3 = s0;
    const float *xe = x + (size_t)(n & ~15u), *xn = x + (size_t)n;
    for (; x < xe; x += 16u, y += 16u) {
        s0 = __builtin_elementwise_fma(oak_load4(x), oak_load4(y), s0); s1 = __builtin_elementwise_fma(oak_load4(x + 4u), oak_load4(y + 4u), s1);
        s2 = __builtin_elementwise_fma(oak_load4(x + 8u), oak_load4(y + 8u), s2); s3 = __builtin_elementwise_fma(oak_load4(x + 12u), oak_load4(y + 12u), s3);
    }
    for (; x < xn; x += 4u, y += 4u) s0 = __builtin_elementwise_fma(oak_load4(x), oak_load4(y), s0);
    return oak_sum4((s0 + s1) + (s2 + s3));
}
static inline void dotRows2(const float *restrict r0, const float *restrict r1, const float *restrict x, uint32_t n, float *restrict o0, float *restrict o1) {
    float4 a0 = splat4(0.0f), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    const float *xe = x + (size_t)(n & ~15u), *xn = x + (size_t)n;
    for (; x < xe; r0 += 16u, r1 += 16u, x += 16u) {
        float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u), x2 = oak_load4(x + 8u), x3 = oak_load4(x + 12u);
        a0 = __builtin_elementwise_fma(oak_load4(r0), x0, a0); b0 = __builtin_elementwise_fma(oak_load4(r1), x0, b0);
        a1 = __builtin_elementwise_fma(oak_load4(r0 + 4u), x1, a1); b1 = __builtin_elementwise_fma(oak_load4(r1 + 4u), x1, b1);
        a2 = __builtin_elementwise_fma(oak_load4(r0 + 8u), x2, a2); b2 = __builtin_elementwise_fma(oak_load4(r1 + 8u), x2, b2);
        a3 = __builtin_elementwise_fma(oak_load4(r0 + 12u), x3, a3); b3 = __builtin_elementwise_fma(oak_load4(r1 + 12u), x3, b3);
    }
    for (; x < xn; r0 += 4u, r1 += 4u, x += 4u) { float4 x0 = oak_load4(x); a0 = __builtin_elementwise_fma(oak_load4(r0), x0, a0); b0 = __builtin_elementwise_fma(oak_load4(r1), x0, b0); }
    *o0 = oak_sum4((a0 + a1) + (a2 + a3)); *o1 = oak_sum4((b0 + b1) + (b2 + b3));
}
static inline void dotRows4(const float *restrict r0, const float *restrict r1, const float *restrict r2, const float *restrict r3, const float *restrict x, uint32_t n, float *restrict o0, float *restrict o1, float *restrict o2, float *restrict o3) {
    float4 a0 = splat4(0.0f), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
    const float *xn = x + (size_t)n;
    for (; x < xn; r0 += 8u, r1 += 8u, r2 += 8u, r3 += 8u, x += 8u) {
        float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u);
        a0 = __builtin_elementwise_fma(oak_load4(r0), x0, a0); b0 = __builtin_elementwise_fma(oak_load4(r1), x0, b0);
        c0 = __builtin_elementwise_fma(oak_load4(r2), x0, c0); d0 = __builtin_elementwise_fma(oak_load4(r3), x0, d0);
        a1 = __builtin_elementwise_fma(oak_load4(r0 + 4u), x1, a1); b1 = __builtin_elementwise_fma(oak_load4(r1 + 4u), x1, b1);
        c1 = __builtin_elementwise_fma(oak_load4(r2 + 4u), x1, c1); d1 = __builtin_elementwise_fma(oak_load4(r3 + 4u), x1, d1);
    }
    float4 s = oak_hsum4(a0 + a1, b0 + b1, c0 + c1, d0 + d1); *o0 = s.x; *o1 = s.y; *o2 = s.z; *o3 = s.w;
}
static inline void dotRows3(const float *restrict r0, const float *restrict r1, const float *restrict r2, const float *restrict x, uint32_t n, float *restrict o0, float *restrict o1, float *restrict o2) {
    float4 a0 = splat4(0.0f), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0, c0 = a0, c1 = a0, c2 = a0, c3 = a0;
    const float *xe = x + (size_t)(n & ~15u), *xn = x + (size_t)n;
    for (; x < xe; r0 += 16u, r1 += 16u, r2 += 16u, x += 16u) {
        float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u), x2 = oak_load4(x + 8u), x3 = oak_load4(x + 12u);
        a0 = __builtin_elementwise_fma(oak_load4(r0), x0, a0); b0 = __builtin_elementwise_fma(oak_load4(r1), x0, b0); c0 = __builtin_elementwise_fma(oak_load4(r2), x0, c0);
        a1 = __builtin_elementwise_fma(oak_load4(r0 + 4u), x1, a1); b1 = __builtin_elementwise_fma(oak_load4(r1 + 4u), x1, b1); c1 = __builtin_elementwise_fma(oak_load4(r2 + 4u), x1, c1);
        a2 = __builtin_elementwise_fma(oak_load4(r0 + 8u), x2, a2); b2 = __builtin_elementwise_fma(oak_load4(r1 + 8u), x2, b2); c2 = __builtin_elementwise_fma(oak_load4(r2 + 8u), x2, c2);
        a3 = __builtin_elementwise_fma(oak_load4(r0 + 12u), x3, a3); b3 = __builtin_elementwise_fma(oak_load4(r1 + 12u), x3, b3); c3 = __builtin_elementwise_fma(oak_load4(r2 + 12u), x3, c3);
    }
    for (; x < xn; r0 += 4u, r1 += 4u, r2 += 4u, x += 4u) {
        float4 x0 = oak_load4(x);
        a0 = __builtin_elementwise_fma(oak_load4(r0), x0, a0); b0 = __builtin_elementwise_fma(oak_load4(r1), x0, b0); c0 = __builtin_elementwise_fma(oak_load4(r2), x0, c0);
    }
    *o0 = oak_sum4((a0 + a1) + (a2 + a3)); *o1 = oak_sum4((b0 + b1) + (b2 + b3)); *o2 = oak_sum4((c0 + c1) + (c2 + c3));
}
static inline void dotRows6(const float *restrict r0, const float *restrict r1, const float *restrict r2, const float *restrict r3, const float *restrict r4, const float *restrict r5, const float *restrict x, uint32_t n, float *restrict o0, float *restrict o1, float *restrict o2, float *restrict o3, float *restrict o4, float *restrict o5) {
    float4 a0 = splat4(0.0f), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
    float4 e0 = a0, e1 = a0, e2 = a0, e3 = a0, f0 = a0, f1 = a0, f2 = a0, f3 = a0;
    const float *xe = x + (size_t)(n & ~15u), *xn = x + (size_t)n;
    for (; x < xe; r0 += 16u, r1 += 16u, r2 += 16u, r3 += 16u, r4 += 16u, r5 += 16u, x += 16u) {
        float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u);
        a0 = __builtin_elementwise_fma(oak_load4(r0), x0, a0); b0 = __builtin_elementwise_fma(oak_load4(r1), x0, b0);
        c0 = __builtin_elementwise_fma(oak_load4(r2), x0, c0); d0 = __builtin_elementwise_fma(oak_load4(r3), x0, d0);
        e0 = __builtin_elementwise_fma(oak_load4(r4), x0, e0); f0 = __builtin_elementwise_fma(oak_load4(r5), x0, f0);
        a1 = __builtin_elementwise_fma(oak_load4(r0 + 4u), x1, a1); b1 = __builtin_elementwise_fma(oak_load4(r1 + 4u), x1, b1);
        c1 = __builtin_elementwise_fma(oak_load4(r2 + 4u), x1, c1); d1 = __builtin_elementwise_fma(oak_load4(r3 + 4u), x1, d1);
        e1 = __builtin_elementwise_fma(oak_load4(r4 + 4u), x1, e1); f1 = __builtin_elementwise_fma(oak_load4(r5 + 4u), x1, f1);
        float4 x2 = oak_load4(x + 8u), x3 = oak_load4(x + 12u);
        a0 = __builtin_elementwise_fma(oak_load4(r0 + 8u), x2, a0); b0 = __builtin_elementwise_fma(oak_load4(r1 + 8u), x2, b0);
        c0 = __builtin_elementwise_fma(oak_load4(r2 + 8u), x2, c0); d0 = __builtin_elementwise_fma(oak_load4(r3 + 8u), x2, d0);
        e2 = __builtin_elementwise_fma(oak_load4(r4 + 8u), x2, e2); f2 = __builtin_elementwise_fma(oak_load4(r5 + 8u), x2, f2);
        a1 = __builtin_elementwise_fma(oak_load4(r0 + 12u), x3, a1); b1 = __builtin_elementwise_fma(oak_load4(r1 + 12u), x3, b1);
        c1 = __builtin_elementwise_fma(oak_load4(r2 + 12u), x3, c1); d1 = __builtin_elementwise_fma(oak_load4(r3 + 12u), x3, d1);
        e3 = __builtin_elementwise_fma(oak_load4(r4 + 12u), x3, e3); f3 = __builtin_elementwise_fma(oak_load4(r5 + 12u), x3, f3);
    }
    for (; x < xn; r0 += 8u, r1 += 8u, r2 += 8u, r3 += 8u, r4 += 8u, r5 += 8u, x += 8u) {
        float4 x0 = oak_load4(x), x1 = oak_load4(x + 4u);
        a0 = __builtin_elementwise_fma(oak_load4(r0), x0, a0); b0 = __builtin_elementwise_fma(oak_load4(r1), x0, b0);
        c0 = __builtin_elementwise_fma(oak_load4(r2), x0, c0); d0 = __builtin_elementwise_fma(oak_load4(r3), x0, d0);
        e0 = __builtin_elementwise_fma(oak_load4(r4), x0, e0); f0 = __builtin_elementwise_fma(oak_load4(r5), x0, f0);
        a1 = __builtin_elementwise_fma(oak_load4(r0 + 4u), x1, a1); b1 = __builtin_elementwise_fma(oak_load4(r1 + 4u), x1, b1);
        c1 = __builtin_elementwise_fma(oak_load4(r2 + 4u), x1, c1); d1 = __builtin_elementwise_fma(oak_load4(r3 + 4u), x1, d1);
        e0 = __builtin_elementwise_fma(oak_load4(r4 + 4u), x1, e0); f0 = __builtin_elementwise_fma(oak_load4(r5 + 4u), x1, f0);
    }
    float4 s = oak_hsum4(a0 + a1, b0 + b1, c0 + c1, d0 + d1);
    *o0 = s.x; *o1 = s.y; *o2 = s.z; *o3 = s.w;
    *o4 = oak_sum4((e0 + e1) + (e2 + e3)); *o5 = oak_sum4((f0 + f1) + (f2 + f3));
}
static inline __attribute__((always_inline)) void metaStep(Channel *c, float signal, float inverseAge, float metaRate, float decay, float betaFloor) {
    float mg = signal * c->trace, ge = keepFinite(c->energy, c->energy + inverseAge * (mg * mg - c->energy));
    float nb = oak_clamp(c->beta + metaRate * (mg * oak_rsqrt(fmaxf(ge, 0.0f) + inverseAge)), betaFloor, 0.0f);
    float na = oak_exp4_le0(splat4(nb)).x, nh = keepFinite(c->trace, (1.0f - decay) * fmaxf(0.0f, 1.0f - c->alpha) * c->trace + c->alpha * signal);
    if (isfinite(signal)) { c->alpha = na; c->beta = nb; c->trace = nh; c->energy = ge; }
}
static inline float4 standardizeTail(OakAgent *a, float4 x, float4 inverseAge, float4 floorRate) {
    float4 zero = splat4(0.0f), one = splat4(1.0f);
    float4 signal = x - a->tailMean, mg = signal * a->tailTrace, alpha = a->tailAlpha;
    lane4 finite = oak_finite4(x), update = finite & oak_finite4(signal);
    float4 energy = oak_keepFinite4(a->tailEnergy, a->tailEnergy + inverseAge * (mg * mg - a->tailEnergy));
    float4 inv = one / (float4)vsqrtq_f32(__builtin_elementwise_max(energy, zero) + inverseAge);
    float4 beta = a->tailBeta + splat4(a->g.metaRate) * (mg * inv);
    beta = oak_keepFinite4(a->tailBeta, __builtin_elementwise_min(__builtin_elementwise_max(beta, splat4(a->betaFloor)), zero));
    float4 trace = splat4(1.0f - a->g.trackingRate) * __builtin_elementwise_max(zero, one - alpha) * a->tailTrace + alpha * signal;
    a->tailEnergy = select4(update, energy, a->tailEnergy);
    a->tailBeta = select4(update, beta, a->tailBeta);
    a->tailTrace = select4(update, oak_keepFinite4(a->tailTrace, trace), a->tailTrace);
    a->tailAlpha = select4(update, oak_keepFinite4(alpha, oak_exp4_le0(beta)), alpha);
    float4 rate = __builtin_elementwise_max(floorRate, a->tailAlpha);
    a->tailMean = select4(finite, oak_keepFinite4(a->tailMean, a->tailMean + rate * signal), a->tailMean);
    a->tailSecond = select4(finite, oak_keepFinite4(a->tailSecond, a->tailSecond + rate * (x * x - a->tailSecond)), a->tailSecond);
    float4 variance = __builtin_elementwise_max(a->tailSecond - a->tailMean * a->tailMean, zero);
    return (x - a->tailMean) * (one / (float4)vsqrtq_f32(variance + splat4(a->g.ridgeFloor)));
}
static inline uint32_t tableCell(uint32_t hash, uint32_t bits) { hash ^= hash >> 15u; hash *= 0x2C1B3C6Du; hash ^= hash >> 12u; return hash >> (32u - bits); }
static inline uint32_t cellCode(float value, uint32_t fine) { return fine ? (uint32_t)oak_clamp(floorf(value + 3.5f), 0.0f, 6.0f) : (uint32_t)oak_clamp(floorf(value + 1.5f), 0.0f, 2.0f); }
static inline lane4 cellCode4(float4 value, uint32_t fine) { return (lane4)vminq_u32(vcvtq_u32_f32((float32x4_t)(value + splat4(fine ? 3.5f : 1.5f))), vdupq_n_u32(fine ? 6u : 2u)); }
static inline uint32x4_t mixHash4(uint32x4_t h) { h = veorq_u32(h, vshrq_n_u32(h, 15)); h = vmulq_n_u32(h, 0x2C1B3C6Du); return vshrq_n_u32(veorq_u32(h, vshrq_n_u32(h, 12)), 32 - OAK_TABLE_BITS); }
static inline __attribute__((always_inline)) uint32x4_t streamSums(const uint32_t *restrict weight, uint32_t span, const uint32_t *s0, const uint32_t *s1, const uint32_t *s2, const uint32_t *s3) {
    uint32x4_t a0 = vdupq_n_u32(0u), a1 = a0, a2 = a0, a3 = a0;
    for (uint32_t i = 0u; i < span; i += 4u) {
        uint32x4_t w = vld1q_u32(weight + i);
        a0 = vmlaq_u32(a0, vld1q_u32(s0 + i), w); a1 = vmlaq_u32(a1, vld1q_u32(s1 + i), w);
        a2 = vmlaq_u32(a2, vld1q_u32(s2 + i), w); a3 = vmlaq_u32(a3, vld1q_u32(s3 + i), w);
    }
    return vpaddq_u32(vpaddq_u32(a0, a1), vpaddq_u32(a2, a3));
}
#define OAK_COARSE_OF(f) ((f) <= 2u ? 0u : (f) >= 4u ? 2u : 1u)
_Static_assert(OAK_COARSE_OF(0u) == 0u, "");
static const uint8_t COARSE_CODE[16] = { OAK_COARSE_OF(0u), OAK_COARSE_OF(1u), OAK_COARSE_OF(2u), OAK_COARSE_OF(3u), OAK_COARSE_OF(4u), OAK_COARSE_OF(5u), OAK_COARSE_OF(6u) };
static inline uint32x4_t coarseOf4(uint32x4_t code) { return vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(COARSE_CODE), vreinterpretq_u8_u32(code))); }
static inline uint32x4_t settledCode4(float4 sd, float4 sd2, float4 sq4) {
    uint32x4_t one = vdupq_n_u32(1u), negative = vcltzq_s32(vreinterpretq_s32_f32((float32x4_t)sd));
    return vbslq_u32(negative, vaddq_u32(one, vcgtq_f32((float32x4_t)sd2, (float32x4_t)sq4)), vsubq_u32(one, vcgeq_f32((float32x4_t)sd2, (float32x4_t)sq4)));
}

static __attribute__((noinline, cold)) void rescanTraceBound(OakAgent *a) {
    uint32_t obsN = a->observationCount, n = OAK_TRACE_LEVELS * obsN; float m = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        const TraceStat4 *ts = a->traceStat + (i >> 2u); uint32_t l = i & 3u;
        m = fmaxf(m, fmaxf(fabsf(a->traceLevel[i]), fmaxf(fabsf(ts->m[l]), fabsf(ts->cm[l]))));
        m = fmaxf(m, sqrtf(fmaxf(fabsf(ts->s[l]), fabsf(ts->cs[l]))));
    }
    for (uint32_t o = 0u; o < obsN; o++) { m = fmaxf(m, sqrtf(fabsf(a->chCorr[o]))); for (uint32_t d = 0u; d < a->actionCount; d++) m = fmaxf(m, fabsf(a->control[o * OAK_CELL_STRIDE + d])); }
    a->traceBound = m;
}
static __attribute__((noinline, cold)) void encodeTraceSlowLoop(OakAgent *a, uint32_t obsN, uint32_t traceTotal, float momentRate, float settleRate, float ridge, uint32_t *restrict fineCode, uint32_t *restrict coarseCode, uint32_t *restrict settledCode) {
    for (uint32_t c = 0u; c < traceTotal; c++) {
        TraceStat4 *ts = a->traceStat + (c >> 2u); uint32_t l = c & 3u;
        float val = a->traceLevel[c], sq = val * val;
        float m = keepFinite(ts->m[l], fmaf(momentRate, val - ts->m[l], ts->m[l])), s = keepFinite(ts->s[l], fmaf(momentRate, sq - ts->s[l], ts->s[l]));
        float ct = keepFinite(ts->cm[l], fmaf(settleRate, val - ts->cm[l], ts->cm[l])), sp = keepFinite(ts->cs[l], fmaf(settleRate, sq - ts->cs[l], ts->cs[l]));
        ts->m[l] = m; ts->s[l] = s; ts->cm[l] = ct; ts->cs[l] = sp;
        uint32_t fc = cellCode(finiteOrZero((val - m) * oak_rsqrt(fmaxf(fmaf(-m, m, s), 0.0f) + ridge)), 1u);
        fineCode[obsN + c] = fc; coarseCode[obsN + c] = COARSE_CODE[fc];
        float sd = val - ct, sv = fmaxf(fmaf(-ct, ct, sp), 0.0f) + ridge; uint32_t sc = 1u;
        if (isfinite(sd) && isfinite(sv)) { if (sd < 0.0f && sd * sd > 0.25f * sv) sc = 0u; else if (sd > 0.0f && sd * sd >= 0.25f * sv) sc = 2u; }
        settledCode[c] = sc;
    }
    rescanTraceBound(a);
}
static __attribute__((noinline, cold)) void encodeCtrlSlow(OakAgent *a, const float *restrict x, const float *restrict previous, float rate, float track) {
    float maxCorr = 0.0f;
    for (uint32_t o = 0u; o < a->observationCount; o++) {
        float cc = keepFinite(a->chCorr[o], fmaf(track, x[o] * previous[o] - a->chCorr[o], a->chCorr[o])), *ctrl = a->control + o * OAK_CELL_STRIDE, ch = x[o] - previous[o];
        a->chCorr[o] = cc; maxCorr = fmaxf(maxCorr, cc);
        for (uint32_t d = 0u; d < a->actionCount; d++) ctrl[d] = keepFinite(ctrl[d], fmaf(rate, fmaf(a->actionSignal[d], ch, -ctrl[d]), ctrl[d]));
    }
    a->prevCorr = a->obsCorr; a->obsCorr = maxCorr >= 1.0f ? 1.0f : maxCorr * maxCorr; rescanTraceBound(a);
}
static __attribute__((noinline, cold)) void perceiveTraceSlow(OakAgent *a, float *restrict traces, const float *restrict standardized, const float *restrict obs, uint32_t obsN) {
    static const float TRACE_RATE[OAK_TRACE_LEVELS] = { 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.015625f, 0.0078125f };
    for (uint32_t o = 0u; o < obsN; o++) { float st = standardized[o]; int fin = isfinite(obs[o]); for (uint32_t m = 0u; m < OAK_TRACE_LEVELS; m++) { uint32_t idx = m * obsN + o; float lv = a->traceLevel[idx]; a->traceLevel[idx] = fin ? fmaf(TRACE_RATE[m], st - lv, lv) : lv; traces[idx] = finiteOrZero(a->traceLevel[idx]); } }
}

#define OAK_FNV 0x01000193u

static inline __attribute__((always_inline)) void encodeTraceFast(
    OakAgent *a, uint32_t obsN, uint32_t traceTotal, float momentRate, float settleRate, float ridge,
    uint32_t *restrict fineCode, uint32_t *restrict coarseCode, uint32_t *restrict settledCode
) {
    float4 vMoment = splat4(momentRate), vSettle = splat4(settleRate), vRidge = splat4(ridge), vZero = splat4(0.0f), vQuarter = splat4(0.25f);
    const float *restrict tl = a->traceLevel, *tlEnd = tl + (size_t)((traceTotal + 3u) & ~3u);
    TraceStat4 *restrict ts = a->traceStat;
    uint32_t *restrict fcOut = fineCode + obsN, *restrict ccOut = coarseCode + obsN, *restrict scOut = settledCode;
    for (; tl < tlEnd; tl += 4u, ts++, fcOut += 4u, ccOut += 4u, scOut += 4u) {
        float4 val = oak_load4(tl), sq = val * val;
        float4 mean = oak_load4(ts->m), second = oak_load4(ts->s), center = oak_load4(ts->cm), spread = oak_load4(ts->cs);
        mean = __builtin_elementwise_fma(vMoment, val - mean, mean);
        second = __builtin_elementwise_fma(vMoment, sq - second, second);
        center = __builtin_elementwise_fma(vSettle, val - center, center);
        spread = __builtin_elementwise_fma(vSettle, sq - spread, spread);
        oak_store4(ts->m, mean); oak_store4(ts->s, second); oak_store4(ts->cm, center); oak_store4(ts->cs, spread);
        float4 norm = (val - mean) * oak_rsqrt4_pos(__builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), vZero) + vRidge);
        uint32x4_t fc = (uint32x4_t)cellCode4(norm, 1u);
        vst1q_u32(fcOut, fc); vst1q_u32(ccOut, coarseOf4(fc));
        float4 sd = val - center, sv = __builtin_elementwise_max(__builtin_elementwise_fma(-center, center, spread), vZero) + vRidge;
        vst1q_u32(scOut, settledCode4(sd, sd * sd, vQuarter * sv));
    }
}

static inline __attribute__((always_inline)) uint32_t encodeTaps(OakAgent *a, uint32_t key, uint32_t *restrict taps) {
    uint32_t step = a->stepCount, mask = OAK_DELAY_LINE - 1u, live = 0u;
    #pragma clang loop unroll(full)
    for (uint32_t m = 0u; m < OAK_TRACE_LEVELS; m++) {
        uint32_t past = (step - OAK_TAP_LAG(m)) & mask, tap = OAK_TUPLES + 2u * OAK_OBSERVATION_LIMIT + 1u + m, lag = a->delayKey[past], pair = a->delayPair[past];
        taps[live] = tableCell((tap * 0x9E3779B9u ^ lag) * 0x01000193u, OAK_TABLE_BITS); live += lag != 0u;
        taps[live] = tableCell(((tap + OAK_TRACE_LEVELS) * 0x9E3779B9u ^ pair) * 0x01000193u, OAK_TABLE_BITS); live += pair != 0u;
    }
    for (uint32_t t = 0u; t < live; t++) __builtin_prefetch(a->cell + taps[t], 0, 3);
    a->tapKey = key;
    return live;
}

static __attribute__((noinline, no_stack_protector)) void encode(OakAgent *a, const float *restrict x, const float *restrict obs, int traceSafe) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, traceTotal = OAK_TRACE_LEVELS * obsN;
    uint32_t *restrict fineCode = a->fineCode, *restrict coarseCode = a->coarseCode, *restrict settledCode = a->settledCode;
    const uint32_t *restrict weight = a->hashWeight;
    uint32x4_t vStep4 = { 0u, 1u, 2u, 3u }, exactLanes = vdupq_n_u32(0u);
    uint32_t *restrict cells = a->cellActive + a->slot * OAK_CELLS;
    uint32_t selfBits; __builtin_memcpy(&selfBits, obs + a->self, sizeof selfBits);
    uint32x4_t vSelf = vdupq_n_u32(selfBits);
    uint32_t exactTail = 0u, o = 0u;
    int doExact = !a->box;
    for (; o + 4u <= obsN; o += 4u) {
        uint32x4_t fc = (uint32x4_t)cellCode4(oak_load4(x + o), 1u);
        vst1q_u32(fineCode + o, fc); vst1q_u32(coarseCode + o, coarseOf4(fc));
        uint32x4_t idx1 = vaddq_u32(vdupq_n_u32(OAK_TUPLES + 1u + o), vStep4);
        vst1q_u32(cells + OAK_TUPLES + o, mixHash4(vmulq_n_u32(veorq_u32(vmulq_n_u32(idx1, 0x9E3779B9u), fc), 0x01000193u)));
        uint32x4_t idx2 = vaddq_u32(vdupq_n_u32(OAK_TUPLES + OAK_OBSERVATION_LIMIT + 1u + o), vStep4), wb;
        __builtin_memcpy(&wb, obs + o, sizeof wb);
        uint32x4_t h = vmulq_n_u32(veorq_u32(vmulq_n_u32(idx2, 0x9E3779B9u), vSelf), 0x01000193u);
        vst1q_u32(cells + OAK_TUPLES + obsN + o, mixHash4(vmulq_n_u32(veorq_u32(h, wb), 0x01000193u)));
        if (doExact) {
            uint32x4_t b = veorq_u32(wb, vshrq_n_u32(wb, 16));
            b = vmulq_n_u32(b, 0x85EBCA6Bu); b = veorq_u32(b, vshrq_n_u32(b, 13));
            exactLanes = vmlaq_u32(exactLanes, b, vld1q_u32(weight + o));
        }
    }
    #pragma clang loop vectorize(disable) unroll(disable)
    for (; o < obsN; o++) {
        uint32_t fc = cellCode(x[o], 1u), wb;
        fineCode[o] = fc; coarseCode[o] = COARSE_CODE[fc];
        cells[OAK_TUPLES + o] = tableCell(((OAK_TUPLES + 1u + o) * 0x9E3779B9u ^ fc) * 0x01000193u, OAK_TABLE_BITS);
        __builtin_memcpy(&wb, obs + o, sizeof wb);
        cells[OAK_TUPLES + obsN + o] = tableCell(((((OAK_TUPLES + OAK_OBSERVATION_LIMIT + 1u + o) * 0x9E3779B9u ^ selfBits) * 0x01000193u) ^ wb) * 0x01000193u, OAK_TABLE_BITS);
        if (doExact) { uint32_t b = wb; b ^= b >> 16u; b *= 0x85EBCA6Bu; b ^= b >> 13u; exactTail += b * weight[o]; }
    }
    float momentRate = trackingRateFor(a->stepCount, OAK_FEATURE_TIMESCALE), settleRate = 1.0f / ((float)a->stepCount + 1.0f);
    float ridge = a->stepCount < 2u * OAK_CAPACITY ? 1.0f / ((float)a->stepCount + 1.0f) : g.ridgeFloor;
    if (__builtin_expect(traceSafe, 1)) encodeTraceFast(a, obsN, traceTotal, momentRate, settleRate, ridge, fineCode, coarseCode, settledCode);
    else encodeTraceSlowLoop(a, obsN, traceTotal, momentRate, settleRate, ridge, fineCode, coarseCode, settledCode);
    uint32_t power = a->hashPower, span = (obsN + 3u) & ~3u;
    uint32x4_t d0 = streamSums(weight, span, coarseCode, fineCode, coarseCode + obsN, fineCode + obsN);
    uint32x4_t d1 = streamSums(weight, span, coarseCode + 2u * obsN, fineCode + 2u * obsN, coarseCode + 3u * obsN, fineCode + 3u * obsN);
    uint32x4_t d2 = streamSums(weight, span, coarseCode + 4u * obsN, fineCode + 4u * obsN, coarseCode + 5u * obsN, fineCode + 5u * obsN);
    uint32x4_t d3 = streamSums(weight, span, coarseCode + 6u * obsN, fineCode + 6u * obsN, coarseCode + 7u * obsN, fineCode + 7u * obsN);
    uint32x4_t d4 = streamSums(weight, span, settledCode, settledCode + obsN, settledCode + 2u * obsN, settledCode + 3u * obsN);
    uint32x4_t d5 = streamSums(weight, span, settledCode + 4u * obsN, settledCode + 5u * obsN, settledCode + 6u * obsN, settledCode + 6u * obsN);
    if (doExact) {
        uint32_t exact = 0x9E3779B9u * power + vaddvq_u32(exactLanes) + exactTail, history = exact;
        history = history * power + vgetq_lane_u32(d0, 3); history = history * power + vgetq_lane_u32(d1, 1); history = history * power + vgetq_lane_u32(d1, 3);
        history = history * power + vgetq_lane_u32(d2, 1); history = history * power + vgetq_lane_u32(d2, 3); history = history * power + vgetq_lane_u32(d3, 1);
        history = history * power + vgetq_lane_u32(d3, 3);
        uint32_t exactCell = tableCell(exact, OAK_EXACT_BITS), histCell = tableCell(history, OAK_HIST_BITS);
        a->qCell[a->slot * OAK_KEYS] = exactCell; a->qCell[a->slot * OAK_KEYS + 1u] = histCell;
        a->qTag[a->slot * OAK_KEYS] = exact; a->qTag[a->slot * OAK_KEYS + 1u] = history;
        __builtin_prefetch(&a->exactTable[exactCell], 0, 3); __builtin_prefetch(&a->histTable[histCell], 0, 3);
    }
    uint32x4_t seed = vmulq_n_u32((uint32x4_t){ 1u, 2u, 3u, 4u }, 0x9E3779B9u);
    uint32x4_t coarse = vmlaq_n_u32(vdupq_laneq_u32(d0, 0), seed, power), fine = vmlaq_n_u32(vdupq_laneq_u32(d0, 1), vshlq_n_u32(seed, 1), power);
    uint32x4_t offset = vdupq_n_u32(a->tupleOffset), odd = vuzp1q_u32(coarse, coarse);
    uint32x4_t h0 = vzip1q_u32(odd, fine), h1 = vzip2q_u32(vaddq_u32(odd, offset), fine);
    uint32x4_t h2 = vaddq_u32(h0, vshlq_n_u32(offset, 1)), h3 = vaddq_u32(h1, vshlq_n_u32(offset, 1));
    uint32x4_t h4 = vaddq_u32(coarse, vshlq_n_u32(offset, 2)), h5 = vaddq_u32(h4, offset);
    uint32_t h00 = vgetq_lane_u32(h0, 0), h01 = vgetq_lane_u32(h0, 1);
    h0 = vmlaq_n_u32(d0, h0, power); h1 = vmlaq_n_u32(d1, h1, power); h2 = vmlaq_n_u32(d2, h2, power);
    h3 = vmlaq_n_u32(d3, h3, power); h4 = vmlaq_n_u32(d4, h4, power); h5 = vmlaq_n_u32(d5, h5, power);
    h0 = vsetq_lane_u32(h01, vsetq_lane_u32(h00, h0, 0), 1);
    vst1q_u32(cells, mixHash4(h0)); vst1q_u32(cells + 4, mixHash4(h1)); vst1q_u32(cells + 8, mixHash4(h2));
    vst1q_u32(cells + 12, mixHash4(h3)); vst1q_u32(cells + 16, mixHash4(h4));
    uint32x4_t m5 = mixHash4(h5); cells[20] = vgetq_lane_u32(m5, 0); cells[21] = vgetq_lane_u32(m5, 1); cells[22] = vgetq_lane_u32(m5, 2);
    if (!a->box) a->tapCount[a->slot] = encodeTaps(a, h01, cells + OAK_TUPLES + 2u * obsN);
    for (uint32_t t = 0u; t < 16u; t++) __builtin_prefetch(a->cell + cells[t], 0, 3);
    if (a->stepCount > 0u) {
        const float *restrict previous = features(a, 1u - a->slot);
        float *restrict chCorr = a->chCorr, *restrict control = a->control;
        float32x4_t vRate = vdupq_n_f32(1.0f / (float)a->stepCount), actLow = (float32x4_t)oak_load4(a->actionSignal);
        float32x4_t actHigh = { a->actionSignal[4], a->actionSignal[5], 0.0f, 0.0f };
        float4 vTrack = splat4(g.trackingRate), vMaxCorr = splat4(0.0f);
        int wideAct = a->actionCount > 4u;
        if (__builtin_expect(traceSafe, 1)) {
            #define OAK_CTRL_STEP(PTR, ACT, DIFF, LANE) do { float32x4_t c_ = (float32x4_t)oak_load4((PTR)); oak_store4((PTR), (float4)vfmaq_f32(c_, vRate, vfmaq_laneq_f32(vnegq_f32(c_), (ACT), (DIFF), (LANE)))); } while (0)
            if (!wideAct) {
                for (o = 0u; o + 4u <= obsN; o += 4u) {
                    float4 x4 = oak_load4(x + o), p4 = oak_load4(previous + o), vc = oak_load4(chCorr + o);
                    vc = __builtin_elementwise_fma(vTrack, x4 * p4 - vc, vc);
                    oak_store4(chCorr + o, vc); vMaxCorr = __builtin_elementwise_max(vMaxCorr, vc);
                    float32x4_t diff = (float32x4_t)(x4 - p4); float *ctrl = control + o * OAK_CELL_STRIDE;
                    OAK_CTRL_STEP(ctrl, actLow, diff, 0); OAK_CTRL_STEP(ctrl + OAK_CELL_STRIDE, actLow, diff, 1);
                    OAK_CTRL_STEP(ctrl + 2u * OAK_CELL_STRIDE, actLow, diff, 2); OAK_CTRL_STEP(ctrl + 3u * OAK_CELL_STRIDE, actLow, diff, 3);
                }
            } else {
                for (o = 0u; o + 4u <= obsN; o += 4u) {
                    float4 x4 = oak_load4(x + o), p4 = oak_load4(previous + o), vc = oak_load4(chCorr + o);
                    vc = __builtin_elementwise_fma(vTrack, x4 * p4 - vc, vc);
                    oak_store4(chCorr + o, vc); vMaxCorr = __builtin_elementwise_max(vMaxCorr, vc);
                    float32x4_t diff = (float32x4_t)(x4 - p4); float *ctrl = control + o * OAK_CELL_STRIDE;
                    OAK_CTRL_STEP(ctrl, actLow, diff, 0); OAK_CTRL_STEP(ctrl + 4u, actHigh, diff, 0);
                    OAK_CTRL_STEP(ctrl + OAK_CELL_STRIDE, actLow, diff, 1); OAK_CTRL_STEP(ctrl + OAK_CELL_STRIDE + 4u, actHigh, diff, 1);
                    OAK_CTRL_STEP(ctrl + 2u * OAK_CELL_STRIDE, actLow, diff, 2); OAK_CTRL_STEP(ctrl + 2u * OAK_CELL_STRIDE + 4u, actHigh, diff, 2);
                    OAK_CTRL_STEP(ctrl + 3u * OAK_CELL_STRIDE, actLow, diff, 3); OAK_CTRL_STEP(ctrl + 3u * OAK_CELL_STRIDE + 4u, actHigh, diff, 3);
                }
            }
            #undef OAK_CTRL_STEP
            float maxCorr = vmaxvq_f32((float32x4_t)vMaxCorr);
            #pragma clang loop vectorize(disable) unroll(disable)
            for (; o < obsN; o++) {
                float cc = fmaf(g.trackingRate, x[o] * previous[o] - chCorr[o], chCorr[o]);
                chCorr[o] = cc; maxCorr = fmaxf(maxCorr, cc);
                float *ctrl = control + o * OAK_CELL_STRIDE; float32x4_t c0 = (float32x4_t)oak_load4(ctrl), ch = vdupq_n_f32(x[o] - previous[o]);
                oak_store4(ctrl, (float4)vfmaq_f32(c0, vRate, vfmaq_f32(vnegq_f32(c0), actLow, ch)));
                if (wideAct) { float32x4_t c1 = (float32x4_t)oak_load4(ctrl + 4u); oak_store4(ctrl + 4u, (float4)vfmaq_f32(c1, vRate, vfmaq_f32(vnegq_f32(c1), actHigh, ch))); }
            }
            a->prevCorr = a->obsCorr;
            a->obsCorr = maxCorr >= 1.0f ? 1.0f : maxCorr * maxCorr;
        } else encodeCtrlSlow(a, x, previous, 1.0f / (float)a->stepCount, g.trackingRate);
    }
}

static __attribute__((noinline, no_stack_protector)) void perceive(OakAgent *a, const float *obs) {
    OakGeometry g = a->g;
    uint32_t obsN = a->observationCount, metaAge = a->stepCount < OAK_FEATURE_TIMESCALE ? a->stepCount : OAK_FEATURE_TIMESCALE;
    float standardized[OAK_OBSERVATION_LIMIT + 4u], inverseAge = 1.0f / ((float)metaAge + 1.0f), floorRate = 1.0f / ((float)a->stepCount + 1.0f);
    float *x = features(a, a->slot);
    float4 vInvAge = splat4(inverseAge), vFloorRate = splat4(floorRate), vMetaRate = splat4(g.metaRate);
    float4 vOneMinusDecay = splat4(1.0f - g.trackingRate), vAlphaFloor = splat4(g.trackingRate * g.trackingRate), vRidgeFloor = splat4(g.ridgeFloor);
    float4 vZero = splat4(0.0f), vOne = splat4(1.0f), vHalf = splat4(0.5f);
    uint32_t o = 0u;
    lane4 obsFinAll = (lane4)vdupq_n_u32(0xffffffffu);
    float4 stAcc4 = vZero, stMax4 = vZero;
    const float *restrict before = features(a, 1u - a->slot);
    float *restrict vTrace = a->valueTrace;
    float4 decay = splat4(OAK_ELIGIBILITY_DECAY), e0 = splat4(0.0f), e1 = e0, xx0 = splat4(0.0f), xx1 = xx0;
    for (uint32_t k = 0u; k < g.features; k += 8u) {
        float4 vx0 = oak_load4(before + k), vx1 = oak_load4(before + k + 4u);
        float4 z0 = __builtin_elementwise_fma(oak_load4(vTrace + k), decay, vx0);
        float4 z1 = __builtin_elementwise_fma(oak_load4(vTrace + k + 4u), decay, vx1);
        oak_store4(vTrace + k, z0); oak_store4(vTrace + k + 4u, z1);
        e0 = __builtin_elementwise_fma(z0, z0, e0); e1 = __builtin_elementwise_fma(z1, z1, e1);
        xx0 = __builtin_elementwise_fma(vx0, vx0, xx0); xx1 = __builtin_elementwise_fma(vx1, vx1, xx1);
    }
    a->traceEnergy = oak_sum4(e0 + e1); a->featureEnergy = oak_sum4(xx0 + xx1);
    float previousValue = dotProduct(a->valueWeight, before, g.features);
    float priorValue = previousValue;
    const uint32_t *restrict priorCells = a->cellActive + (1u - a->slot) * OAK_CELLS;
    for (uint32_t t = 0u, n = OAK_TUPLES + 2u * obsN; t < n; t++) priorValue += a->cell[priorCells[t]].value;
    a->previousValue = previousValue; a->priorValue = priorValue;
    for (; o + 4u <= obsN; o += 4u) {
        float4 vx = oak_load4(obs + o); lane4 fin = oak_finite4(vx);
        obsFinAll &= fin;
        float4 mean = oak_load4(a->chMean + o), second = oak_load4(a->chSecond + o), alpha = oak_load4(a->chAlpha + o);
        float4 trace = oak_load4(a->chTrace + o), energy = oak_load4(a->chEnergy + o), sig = vx - mean, mg = sig * trace;
        float4 ge = oak_keepFinite4(energy, __builtin_elementwise_fma(vInvAge, __builtin_elementwise_fma(mg, mg, -energy), energy));
        float4 db = vMetaRate * mg * oak_rsqrt4_fast(__builtin_elementwise_max(ge, vZero) + vInvAge);
        float4 na = oak_keepFinite4(alpha, __builtin_elementwise_min(__builtin_elementwise_max(alpha * __builtin_elementwise_fma(db, __builtin_elementwise_fma(db, vHalf, vOne), vOne), vAlphaFloor), vOne));
        float4 nh = oak_keepFinite4(trace, __builtin_elementwise_fma(vOneMinusDecay * __builtin_elementwise_max(vZero, vOne - alpha), trace, alpha * sig));
        lane4 updMeta = fin & oak_finite4(sig);
        alpha = select4(updMeta, na, alpha); trace = select4(updMeta, nh, trace); energy = select4(updMeta, ge, energy);
        float4 rate = __builtin_elementwise_max(vFloorRate, alpha);
        mean = select4(fin, oak_keepFinite4(mean, __builtin_elementwise_fma(rate, vx - mean, mean)), mean);
        second = select4(fin, oak_keepFinite4(second, __builtin_elementwise_fma(rate, __builtin_elementwise_fma(vx, vx, -second), second)), second);
        oak_store4(a->chMean + o, mean); oak_store4(a->chSecond + o, second); oak_store4(a->chAlpha + o, alpha);
        oak_store4(a->chTrace + o, trace); oak_store4(a->chEnergy + o, energy);
        float4 stdv = (vx - mean) * oak_rsqrt4(__builtin_elementwise_max(__builtin_elementwise_fma(-mean, mean, second), vZero) + vRidgeFloor);
        stAcc4 += stdv; stMax4 = __builtin_elementwise_max(stMax4, __builtin_elementwise_abs(stdv));
        oak_store4(standardized + o, stdv); oak_store4(x + o, oak_finiteOrZero4(stdv));
    }
    int allObsFin = vminvq_u32((uint32x4_t)obsFinAll) != 0u;
    float stAcc = oak_sum4(stAcc4), stMax = vmaxvq_f32((float32x4_t)stMax4);
    uint32_t rest = obsN - o;
    float4 tail = rest == 0u ? (float4){ a->reward, 0.0f, 0.0f, 0.0f } : rest == 1u ? (float4){ obs[o], a->reward, 0.0f, 0.0f } : rest == 2u ? (float4){ obs[o], obs[o + 1u], a->reward, 0.0f } : (float4){ obs[o], obs[o + 1u], obs[o + 2u], a->reward };
    oak_store4(standardized + o, standardizeTail(a, tail, vInvAge, vFloorRate));
    for (; o < obsN; o++) {
        if (!isfinite(obs[o])) allObsFin = 0;
        stAcc += standardized[o]; stMax = fmaxf(stMax, fabsf(standardized[o]));
        x[o] = finiteOrZero(standardized[o]);
    }
    for (uint32_t d = 0u; d < OAK_ACTION_PARAMS; d += 4u) oak_store4(x + obsN + d, oak_finiteOrZero4(oak_load4(a->actionSignal + d)));
    x[obsN + OAK_ACTION_PARAMS] = finiteOrZero(standardized[obsN]);
    x[obsN + OAK_ACTION_PARAMS + 1u] = 1.0f;
    static const float TRACE_RATE[OAK_TRACE_LEVELS] = { 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.015625f, 0.0078125f };
    float *restrict traces = x + g.projected, *restrict tLevel = a->traceLevel;
    int traceSafe = allObsFin && ((stAcc - stAcc) == 0.0f) && stMax <= 1e12f && a->traceBound <= 1e12f;
    if (__builtin_expect(traceSafe, 1)) {
        a->traceBound = fmaxf(a->traceBound, stMax) * (1.0f + 1e-6f);
        size_t stride = (size_t)obsN;
        for (o = 0u; o + 4u <= obsN; o += 4u) {
            float4 st = oak_load4(standardized + o);
            float *restrict tl = tLevel + o, *restrict tr = traces + o;
            #pragma clang loop unroll(full)
            for (uint32_t m = 0u; m < OAK_TRACE_LEVELS; m++, tl += stride, tr += stride) {
                float4 lv = oak_load4(tl);
                float4 upd = __builtin_elementwise_fma(splat4(TRACE_RATE[m]), st - lv, lv);
                oak_store4(tl, upd); oak_store4(tr, upd);
            }
        }
        #pragma clang loop vectorize(disable) unroll(disable)
        for (; o < obsN; o++) {
            float st = standardized[o];
            #pragma clang loop unroll(full)
            for (uint32_t m = 0u; m < OAK_TRACE_LEVELS; m++) {
                uint32_t idx = m * obsN + o; float lv = tLevel[idx];
                float upd = lv + TRACE_RATE[m] * (st - lv);
                tLevel[idx] = upd; traces[idx] = upd;
            }
        }
    } else perceiveTraceSlow(a, traces, standardized, obs, obsN);
    float rwAbs = fabsf(x[obsN + OAK_ACTION_PARAMS]);
    a->featBound[a->slot] = (traceSafe && rwAbs <= 1e12f && a->projBound <= 1e20f) ? fmaxf(fmaxf(a->traceBound, rwAbs), 1.0f) : INFINITY;
    encode(a, x, obs, traceSafe);
    uint32_t inputs = g.inputs, sources = a->sources, permStride = a->permStride;
    uint32_t slot = a->stepCount % 3u;
    float *restrict px = projectionInput(a, slot);
    const float *restrict previous = projectionInput(a, (slot + 1u) % 3u);
    const float *restrict xr = x;
    #pragma clang loop unroll(disable)
    for (uint32_t p = 0u; p < OAK_PERMS; p++) {
        float *restrict dst = px + p * permStride, *restrict d = dst;
        const uint16_t *restrict perm = a->inputPerm + p * sources, *restrict pr = perm, *pe8 = perm + (sources & ~7u), *pe4 = perm + (sources & ~3u);
        for (; pr < pe8; pr += 8u, d += 8u) {
            uint64_t p0, p1; __builtin_memcpy(&p0, pr, 8u); __builtin_memcpy(&p1, pr + 4u, 8u);
            float4 v0 = { xr[p0 & 0xffffu], xr[(p0 >> 16u) & 0xffffu], xr[(p0 >> 32u) & 0xffffu], xr[p0 >> 48u] };
            float4 v1 = { xr[p1 & 0xffffu], xr[(p1 >> 16u) & 0xffffu], xr[(p1 >> 32u) & 0xffffu], xr[p1 >> 48u] };
            oak_store4(d, v0); oak_store4(d + 4u, v1);
        }
        for (; pr < pe4; pr += 4u, d += 4u) {
            uint64_t p4; __builtin_memcpy(&p4, pr, 8u);
            float4 v0 = { xr[p4 & 0xffffu], xr[(p4 >> 16u) & 0xffffu], xr[(p4 >> 32u) & 0xffffu], xr[p4 >> 48u] };
            oak_store4(d, v0);
        }
        #pragma clang loop vectorize(disable) unroll(disable)
        for (uint32_t k = sources & ~3u; k < sources; k++) dst[k] = xr[perm[k]];
        oak_store4(dst + sources, oak_load4(dst));
    }
    float *restrict unit = x + inputs, *restrict energies = a->unitEnergy + a->slot * OAK_UNITS;
    if (a->projectionIdle) projectUnits(a, px, previous, unit, energies, 0);
    else projectUnits(a, px, previous, unit, energies, 1);
    uint32_t half = OAK_UNITS / 2u;
    float *gates = a->unitGate + a->slot * half;
    float4 vGate = splat4(a->obsCorr * a->obsCorr);
    for (uint32_t k = 0u; k < half; k += 4u) {
        float4 t0 = oak_tanh4(oak_load4(unit + k)), t1 = oak_tanh4(oak_load4(unit + half + k));
        oak_store4(unit + k, t0); oak_store4(gates + k, t1);
        oak_store4(unit + half + k, t1 * __builtin_elementwise_fma(vGate, t0 - vOne, vOne));
    }
}

static inline __attribute__((always_inline)) void evaluateTail(OakAgent *a, OakGeometry g, uint32_t head, uint32_t actions, uint32_t prevCount, float currentValue, float previousValue, float4 qLow, float4 qHigh, int useTd) {
    float avgPrev = a->averageReward, delta = finiteOrZero(a->reward - avgPrev + currentValue - previousValue);
    a->td = delta;
    a->averageReward = keepFinite(avgPrev, avgPrev + g.trackingRate * delta);
    float squareRate = trackingRateFor(a->stepCount, OAK_FEATURE_TIMESCALE);
    a->tdSquare = keepFinite(a->tdSquare, a->tdSquare + squareRate * (delta * delta - a->tdSquare));
    float tdScale = oak_rsqrt(a->tdSquare);
    a->tdInv = tdScale; a->tdNormalized = finiteOrZero(delta * tdScale);
    float advPrev = a->advantageCenter, advErr = delta - advPrev, rewardErr = a->reward - avgPrev;
    a->rewardSquare = keepFinite(a->rewardSquare, a->rewardSquare + squareRate * (rewardErr * rewardErr - a->rewardSquare));
    float rewardGap = a->reward - a->rewardMean;
    a->rewardMean = keepFinite(a->rewardMean, a->rewardMean + squareRate * rewardGap);
    a->rewardVariance = keepFinite(a->rewardVariance, a->rewardVariance + squareRate * (rewardGap * rewardGap - a->rewardVariance));
    float assured = a->rewardMean - sqrtf(fmaxf(a->rewardVariance, 0.0f) * squareRate);
    float aspPrev = a->stepCount == 0u ? assured : a->aspiration;
    a->aspiration = keepFinite(aspPrev, fmaxf(assured, aspPrev + g.metaRate * (a->rewardMean - aspPrev)));
    float shortfall = finiteOrZero(fmaxf(a->aspiration - a->rewardMean, 0.0f));
    float trust = 1.0f;
    if (HEAD_TRUST[head]) { float inf = a->rewardSquare / a->tdSquare; trust = inf >= 1.0f ? 1.0f : sqrtf(inf); }
    float scale = useTd ? tdScale : 1.0f;
    a->advantage = finiteOrZero((advErr - (HEAD_ASPIRE[head] ? shortfall : 0.0f)) * scale * trust);
    a->advantageCenter = keepFinite(advPrev, advPrev + g.trackingRate * advErr);
    uint32_t metaAge = a->stepCount < OAK_FEATURE_TIMESCALE ? a->stepCount : OAK_FEATURE_TIMESCALE;
    Channel *meta = a->actorMeta + head;
    if (!a->box || useTd) metaStep(meta, a->advantage, 1.0f / ((float)metaAge + 1.0f), g.metaRate, g.trackingRate, a->betaFloor);
    a->actorStep = meta->alpha * a->advantage / OAK_ACTOR_ALPHA_DENOM;
    oak_store4(a->actorCredit, oak_load4(a->actorCreditStaging));
    a->actorCredit[4] = a->actorCreditStaging[4]; a->actorCredit[5] = a->actorCreditStaging[5];
    a->qCellStep = 0.0f;
    if (a->box) return;
    oak_store4(a->qCellValue, qLow); a->qCellValue[4] = qHigh.x; a->qCellValue[5] = qHigh.y;
    float qBest = a->qCellValue[0];
    for (uint32_t i = 1u; i < actions; i++) qBest = fmaxf(qBest, a->qCellValue[i]);
    if (a->stepCount == 0u) return;
    float qDelta = finiteOrZero(a->reward - a->qCellGain + qBest - a->qCellTaken);
    a->qCellGain = keepFinite(a->qCellGain, a->qCellGain + g.trackingRate * qDelta);
    a->qCellNoise = keepFinite(a->qCellNoise, a->qCellNoise + g.trackingRate * (qDelta * qDelta - a->qCellNoise));
    a->qCellStep = finiteOrZero(g.ridgeFloor * qDelta / (1.0f + g.ridgeFloor * (float)prevCount));
    a->qCellAct = a->action;
}

static inline __attribute__((always_inline)) void evalCells(const CellRow *restrict tab, const uint32_t *restrict idx, uint32_t base, uint32_t n, int wide, float *restrict val, float4 *restrict pL, float4 *restrict pH, float4 *restrict qL, float4 *restrict qH) {
    float v = *val; float4 pl = *pL, ph = *pH, ql = *qL, qh = *qH;
    uint32_t pe = base > 16u ? base - 16u : 0u, t = 0u;
    for (; t < pe; t++) {
        __builtin_prefetch(tab + idx[t + 16u], 0, 3);
        const CellRow *s = tab + idx[t]; const float *p = s->policy;
        v += s->value; pl += oak_load4(p); ql += oak_load4(s->q);
        if (wide) { ph += oak_load4(p + 4u); qh += oak_load4(s->q + 4u); }
    }
    for (; t < base; t++) {
        const CellRow *s = tab + idx[t]; const float *p = s->policy;
        v += s->value; pl += oak_load4(p); ql += oak_load4(s->q);
        if (wide) { ph += oak_load4(p + 4u); qh += oak_load4(s->q + 4u); }
    }
    for (; t < n; t++) {
        const CellRow *s = tab + idx[t]; const float *p = s->policy;
        pl += oak_load4(p); ql += oak_load4(s->q);
        if (wide) { ph += oak_load4(p + 4u); qh += oak_load4(s->q + 4u); }
    }
    *val = v; *pL = pl; *pH = ph; *qL = ql; *qH = qh;
}

static __attribute__((noinline, no_stack_protector)) void evaluate(OakAgent *a) {
    OakGeometry g = a->g;
    uint32_t count = g.features, actions = a->actionCount, rows = policyRows(a), head = a->learner;
    const uint32_t *curCells = a->cellActive + a->slot * OAK_CELLS;
    uint32_t base = OAK_TUPLES + 2u * a->observationCount, cellCount = base + a->tapCount[a->slot], prevCount = base + a->tapCount[1u - a->slot], prevTuples = a->stepCount > 0u ? prevCount : 0u;
    const CellRow *cellTable = a->cell;
    const float *current = features(a, a->slot);
    float currentValue = dotProduct(a->valueWeight, current, count), previousValue = a->previousValue;
    float4 cellLow = splat4(0.0f), cellHigh = cellLow, qLow = cellLow, qHigh = cellLow;
    if (!a->box) {
        if (actions <= 4u) evalCells(cellTable, curCells, base, cellCount, 0, &currentValue, &cellLow, &cellHigh, &qLow, &qHigh);
        else evalCells(cellTable, curCells, base, cellCount, 1, &currentValue, &cellLow, &cellHigh, &qLow, &qHigh);
    } else {
        for (uint32_t t = 0u; t < OAK_TUPLES; t++) {
            if (t + 16u < OAK_TUPLES) __builtin_prefetch(cellTable + curCells[t + 16u], 0, 3);
            const CellRow *s = cellTable + curCells[t]; const float *p = s->policy;
            currentValue += s->value; cellLow += oak_load4(p);
            if (actions > 4u) cellHigh += oak_load4(p + 4u);
        }
        for (uint32_t t = OAK_TUPLES; t < cellCount; t++) {
            if (t + 16u < cellCount) __builtin_prefetch(cellTable + curCells[t + 16u], 0, 3);
            currentValue += cellTable[curCells[t]].value;
        }
    }
    if (prevTuples > 0u) previousValue = a->priorValue;
    float cellLogit[8] = { cellLow.x, cellLow.y, cellLow.z, cellLow.w, cellHigh.x, cellHigh.y, 0.0f, 0.0f };
    const float *policy = headPolicy(a);
    uint32_t d = 0u;
    if (rows >= 6u) {
        float v0, v1, v2, v3, v4, v5;
        dotRows6(policy, policy + count, policy + 2u * count, policy + 3u * count, policy + 4u * count, policy + 5u * count, current, count, &v0, &v1, &v2, &v3, &v4, &v5);
        a->logit[0] = v0 + cellLogit[0]; a->logit[1] = v1 + cellLogit[1]; a->logit[2] = v2 + cellLogit[2];
        a->logit[3] = v3 + cellLogit[3]; a->logit[4] = v4 + cellLogit[4]; a->logit[5] = v5 + cellLogit[5];
        d = 6u;
    } else if (rows >= 4u) {
        float v0, v1, v2, v3;
        dotRows4(policy, policy + count, policy + 2u * count, policy + 3u * count, current, count, &v0, &v1, &v2, &v3);
        a->logit[0] = v0 + cellLogit[0]; a->logit[1] = v1 + cellLogit[1]; a->logit[2] = v2 + cellLogit[2]; a->logit[3] = v3 + cellLogit[3];
        d = 4u;
    } else if (rows == 3u) {
        float v0, v1, v2;
        dotRows3(policy, policy + count, policy + 2u * count, current, count, &v0, &v1, &v2);
        a->logit[0] = v0 + cellLogit[0]; a->logit[1] = v1 + cellLogit[1]; a->logit[2] = v2 + cellLogit[2];
        d = 3u;
    }
    for (; d + 2u <= rows; d += 2u) {
        float v0, v1; dotRows2(policy + d * count, policy + (d + 1u) * count, current, count, &v0, &v1);
        a->logit[d] = v0 + cellLogit[d]; a->logit[d + 1u] = v1 + cellLogit[d + 1u];
    }
    for (; d < rows; d++) a->logit[d] = dotProduct(policy + d * count, current, count) + cellLogit[d];
    for (; d < actions; d++) a->logit[d] = cellLogit[d];
    int useTd = HEAD_SCALE[head] == SCALE_TD || (a->box && HEAD_NATURAL[head]);
    if (useTd) evaluateTail(a, g, head, actions, prevCount, currentValue, previousValue, qLow, qHigh, 1);
    else evaluateTail(a, g, head, actions, prevCount, currentValue, previousValue, qLow, qHigh, 0);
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
static inline float triedValue(const TableRowHead *row, uint32_t tried) {
    uint32x4_t bits = vdupq_n_u32(tried), low = vmovl_u16(vget_low_u16(laneBit16)), high = vmovl_u16(vget_high_u16(laneBit16));
    float32x4_t none = vdupq_n_f32(-INFINITY);
    float32x4_t lo = vbslq_f32(vtstq_u32(bits, low), vld1q_f32(row->q), none);
    float32x4_t hi = vbslq_f32(vtstq_u32(bits, high), vcombine_f32(vld1_f32(row->q + 4u), vget_low_f32(none)), none);
    float best = vmaxnmvq_f32(vmaxnmq_f32(lo, hi));
    return best == -INFINITY ? 0.0f : best;
}
static inline float exactRowValue(const TableRowHead *row, uint8_t t8, uint32_t actions) {
    if (row->owner == 0u || tag8(row->owner) != t8) return 0.0f;
    return triedValue(row, visitedActions(row) & ((1u << actions) - 1u));
}
static inline uint32_t nearestDistance(const HistRow *row, uint32_t actions) {
    uint8x8_t d; __builtin_memcpy(&d, (const char *)row + __builtin_offsetof(HistRow, distance), sizeof d);
    return vminv_u8(vorr_u8(d, vcge_u8(laneIndex8, vdup_n_u8((uint8_t)actions))));
}
static inline uint32_t underActions(const ExactRow *ex, uint32_t actions) {
    uint32_t u = 0u;
    for (uint32_t d = 0u; d < OAK_POLICY_MAX; d++) u |= (uint32_t)((ex->h.visits[d] & VISIT_COUNT) < OAK_DYNA_QUEUE && ex->modelProb[d][0] == 0u) << d;
    return u & ((1u << actions) - 1u);
}
static inline void psPush(OakAgent *a, uint32_t cell, uint32_t tag, float prio) {
    if (!(prio > 0.0f) || !isfinite(prio)) return;
    uint32_t count = a->psCount, minIdx = 0u; float minVal = INFINITY;
    for (uint32_t i = 0u; i < count; i++) {
        if (a->psCell[i] == cell && a->psTag[i] == tag) { if (prio > a->psPrio[i]) a->psPrio[i] = prio; return; }
        if (a->psPrio[i] < minVal) { minVal = a->psPrio[i]; minIdx = i; }
    }
    uint32_t slot = count < OAK_DYNA_QUEUE ? a->psCount++ : prio > minVal ? minIdx : OAK_DYNA_QUEUE;
    if (slot < OAK_DYNA_QUEUE) { a->psCell[slot] = (uint16_t)cell; a->psTag[slot] = tag; a->psPrio[slot] = prio; }
}
static inline void recordPredecessor(ExactRow *dst, uint32_t prevCell, uint32_t act) {
    uint32_t meta = dst->predMeta, count = (meta >> 12u) & 7u;
    for (uint32_t i = 0u; i < count; i++) if (dst->predCell[i] == prevCell && ((meta >> (3u * i)) & 7u) == act) return;
    if (count < OAK_DYNA_PREDS) { dst->predCell[count] = (uint16_t)prevCell; dst->predMeta = (uint16_t)(((count + 1u) << 12u) | (meta & 0x0fffu) | (act << (3u * count))); }
    else { for (uint32_t i = 0u; i < 3u; i++) dst->predCell[i] = dst->predCell[i + 1u]; dst->predCell[3] = (uint16_t)prevCell; dst->predMeta = (uint16_t)((OAK_DYNA_PREDS << 12u) | ((meta & 0x0fffu) >> 3u) | (act << 9u)); }
}
static void claimRow(OakAgent *a, uint32_t key, uint32_t cell, TableRowHead *row, uint32_t tag) {
    uint32_t actions = a->actionCount, untried = untriedActions(row, actions), hadOwner = row->owner != 0u;
    if (untried != (1u << actions) - 1u) a->qOpen[key] -= (uint32_t)__builtin_popcount(untried);
    for (uint32_t d = 0u; d < actions; d++) {
        if (((untried >> d) & 1u) == 0u) { a->qTried[key] -= 1u; a->qSum[key] -= row->q[d]; if (key == 0u && (row->visits[d] & VISIT_COUNT) < OAK_DYNA_QUEUE && a->exactTable[cell].modelProb[d][0] == 0u) a->qUnder -= 1u; }
        row->q[d] = 0.0f; row->visits[d] = 0u;
        if (key == 0u) { ExactRow *ex = &a->exactTable[cell]; ex->modelProb[d][0] = ex->modelProb[d][1] = ex->modelProb[d][2] = 0u; }
    }
    if (key == 0u && hadOwner) a->exactTable[cell].predMeta = 0u;
    row->owner = tag;
}

static __attribute__((noinline)) void dynaSweep(OakAgent *a) {
    uint32_t actions = a->actionCount, minCov = 255u - (255u / OAK_DYNA_QUEUE);
    float threshSq = a->qNoise[0] * a->g.ridgeFloor;
    for (uint32_t iter = 0u; iter < OAK_DYNA_STEPS && a->psCount > 0u; iter++) {
        uint32_t count = a->psCount, bestIdx = 0u; float bestPrio = a->psPrio[0];
        for (uint32_t i = 1u; i < count; i++) if (a->psPrio[i] > bestPrio) { bestPrio = a->psPrio[i]; bestIdx = i; }
        uint32_t cell = a->psCell[bestIdx], tag = a->psTag[bestIdx];
        a->psCount = --count;
        if (bestIdx < count) { a->psCell[bestIdx] = a->psCell[count]; a->psTag[bestIdx] = a->psTag[count]; a->psPrio[bestIdx] = a->psPrio[count]; }
        const ExactRow *target = &a->exactTable[cell];
        if (target->h.owner != tag) continue;
        uint8_t targetT8 = tag8(tag); uint32_t meta = target->predMeta, pCount = (meta >> 12u) & 7u;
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
                if (nCell == cell && nTag == targetT8) matched = 1u;
                const TableRowHead *nrow = &a->exactTable[nCell].h;
                if (nrow->owner != 0u && tag8(nrow->owner) != nTag) { valid = 0u; break; }
                boot += (float)pb * exactRowValue(nrow, nTag, actions);
            }
            if (!matched || !valid) continue;
            uint8_t pT8 = tag8(pTag); float prevMax = exactRowValue(&pex->h, pT8, actions);
            if (pSelf > 0u) boot += (float)pSelf * prevMax;
            boot /= (float)sumP;
            float gain = a->qTried[0] ? a->qSum[0] / (float)a->qTried[0] : 0.0f;
            float val = pex->h.q[pAct] + 0.5f * finiteOrZero(pex->modelReward[pAct] - gain + boot - pex->h.q[pAct]);
            if (isfinite(val)) { a->qSum[0] += val - pex->h.q[pAct]; pex->h.q[pAct] = val; }
            float diff = fabsf(exactRowValue(&pex->h, pT8, actions) - prevMax);
            if ((pex->predMeta >> 12u) != 0u && diff * diff > threshSq) psPush(a, pCell, pTag, diff);
        }
    }
}

static __attribute__((noinline)) void learnTable(OakAgent *a, uint32_t key) {
    uint32_t actions = a->actionCount, act = a->action;
    uint32_t next = a->qCell[a->slot * OAK_KEYS + key], previous = a->qCell[(1u - a->slot) * OAK_KEYS + key];
    uint32_t nextTag = a->qTag[a->slot * OAK_KEYS + key], previousTag = a->qTag[(1u - a->slot) * OAK_KEYS + key];
    TableRowHead *row = tableRow(a, key, previous);
    if (row->owner != previousTag) claimRow(a, key, previous, row, previousTag);
    uint32_t firstTry = row->visits[act] == 0u;
    if (firstTry) {
        a->qTried[key] += 1u;
        if (untriedActions(row, actions) == (1u << actions) - 1u) a->qOpen[key] += actions - 1u;
        else a->qOpen[key] -= 1u;
    }
    const TableRowHead *successor = tableRowConst(a, key, next);
    uint32_t successorUntried = knownUntried(successor, nextTag, actions);
    if (key == 0u) {
        uint32_t mask = OAK_DELAY_LINE - 1u, now = a->stepCount & mask, lag = successor->owner == nextTag ? a->tapKey : 0u, last = a->delayKey[(a->stepCount - 1u) & mask];
        a->delayKey[now] = lag;
        a->delayPair[now] = lag != 0u && last != 0u ? (lag ^ last * 0x01000193u) * 0x01000193u : 0u;
    }
    float bootstrap = triedValue(successor, ~successorUntried & ((1u << actions) - 1u));
    float delta = finiteOrZero(a->reward - a->qSum[key] / (float)a->qTried[key] + bootstrap - row->q[act]);
    a->qNoise[key] = keepFinite(a->qNoise[key], a->qNoise[key] + a->g.trackingRate * (delta * delta - a->qNoise[key]));
    uint32_t stored = row->visits[act], seen = stored & VISIT_COUNT, falling = delta < 0.0f;
    uint32_t trackModel = key == 0u && a->qTried[0] < OAK_EXACT, visitsInt = seen < VISIT_COUNT ? seen + 1u : VISIT_COUNT;
    float low = a->tableFloor[key];
    if ((float)seen * low >= 1.0f) { low = fminf(fmaxf(low * ((stored >> 15u) == falling ? a->tableGrow : a->tableShrink), a->g.trackingRate), 1.0f / (float)OAK_DYNA_QUEUE); a->tableFloor[key] = low; }
    row->visits[act] = (uint16_t)(visitsInt | falling << 15u);
    float step = fmaxf(1.0f / (float)visitsInt, low);
    float value = row->q[act] + step * delta;
    if (isfinite(value)) { a->qSum[key] += value - row->q[act]; row->q[act] = value; }
    if (key == 1u) {
        uint32_t hop = successorUntried ? 1u : 255u;
        if (hop > 1u && a->qOpen[1]) { uint32_t reach = nearestDistance(&a->histTable[next], actions) + 1u; if (reach < hop) hop = reach; }
        a->histTable[previous].distance[act] = (uint8_t)hop; return;
    }
    ExactRow *ex = &a->exactTable[previous]; float reward = finiteOrZero(a->reward);
    uint32_t wasUnder = !firstTry && visitsInt <= OAK_DYNA_QUEUE && ex->modelProb[act][0] == 0u;
    ex->modelReward[act] = firstTry ? reward : ex->modelReward[act] + step * (reward - ex->modelReward[act]);
    uint32_t newBranch = 0u;
    if (firstTry) {
        if (next == previous) { ex->modelProb[act][0] = ex->modelProb[act][1] = 0u; ex->modelProb[act][2] = 255u; }
        else { ex->modelNext[act][0] = (uint16_t)next; ex->modelTag[act][0] = tag8(nextTag); ex->modelProb[act][0] = 255u; ex->modelProb[act][1] = ex->modelProb[act][2] = 0u; newBranch = 1u; }
    } else {
        float mr = visitsInt >= OAK_DYNA_QUEUE ? (1.0f / (float)OAK_DYNA_QUEUE) : 1.0f / (float)visitsInt, dec = 1.0f - mr;
        float p0 = (float)ex->modelProb[act][0] * (1.0f / 255.0f) * dec, p1 = (float)ex->modelProb[act][1] * (1.0f / 255.0f) * dec, pSelf = (float)ex->modelProb[act][2] * (1.0f / 255.0f) * dec;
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
        ex->modelProb[act][0] = (uint8_t)(p0 * 255.0f + 0.5f); ex->modelProb[act][1] = (uint8_t)(p1 * 255.0f + 0.5f); ex->modelProb[act][2] = (uint8_t)(pSelf * 255.0f + 0.5f);
    }
    a->qUnder += (uint32_t)(visitsInt < OAK_DYNA_QUEUE && ex->modelProb[act][0] == 0u) - wasUnder;
    if (trackModel) {
        if (previous != next && (newBranch || (a->exactTable[next].predMeta >> 12u) == 0u) && (successor->owner == 0u || successor->owner == nextTag))
            recordPredecessor(&a->exactTable[next], previous, act);
        uint32_t shift = newBranch && !firstTry; float move = fabsf(step * delta);
        if (move * move > a->qNoise[0] * a->g.ridgeFloor || shift) {
            float prio = move + (shift ? sqrtf(fmaxf(a->qNoise[0], 0.0f)) : 0.0f);
            if ((ex->predMeta >> 12u) != 0u) psPush(a, previous, previousTag, prio);
            if (shift && previous != next && (a->exactTable[next].predMeta >> 12u) != 0u) psPush(a, next, nextTag, prio);
        }
        if (a->psCount > 0u) dynaSweep(a);
    }
}

static inline uint32_t greedyTablePick(const TableRowHead *row, uint32_t actions, const float *policy, float noise, float horizon) {
    uint32_t first = 0u;
    for (uint32_t d = 1u; d < actions; d++) if (row->q[d] > row->q[first]) first = d;
    float gap = row->q[first], spread = 0.0f;
    for (uint32_t d = 0u; d < actions; d++) {
        float w = (d == first ? 1.0f : 0.0f) - policy[d];
        gap -= policy[d] * row->q[d]; spread += w * w / fminf((float)(row->visits[d] & VISIT_COUNT), horizon);
    }
    return gap * gap > noise * spread ? first : OAK_POLICY_MAX;
}
static inline uint32_t tableAction(const OakAgent *a, uint32_t arm, const uint32_t *words, const float *policy, float *behaviour) {
    uint32_t actions = a->actionCount, key = TABLE_KEY[arm], cell = a->qCell[a->slot * OAK_KEYS + key];
    const TableRowHead *row = tableRowConst(a, key, cell);
    uint32_t unknown = knownUntried(row, a->qTag[a->slot * OAK_KEYS + key], actions);
    if (TABLE_MODE[arm] == TABLE_GREEDY) {
        if (unknown) return OAK_POLICY_MAX;
        uint32_t pick = greedyTablePick(row, actions, policy, a->qNoise[key], 2.0f / a->tableFloor[key] - 1.0f);
        if (pick < actions) *behaviour = 1.0f;
        return pick;
    }
    if (unknown == (1u << actions) - 1u) return OAK_POLICY_MAX;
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
static __attribute__((noinline)) uint32_t planAction(OakAgent *a, const uint32_t *words, const float *policy) {
    uint32_t actions = a->actionCount, start = a->qCell[a->slot * OAK_KEYS], startTag = a->qTag[a->slot * OAK_KEYS];
    uint32_t startUntried = knownUntried(&a->exactTable[start].h, startTag, actions);
    if (a->planIndex < a->planLength && a->planCells[a->planIndex] == start && startUntried != (1u << actions) - 1u) return a->planActions[a->planIndex++];
    a->planLength = a->planIndex = 0u;
    if (startUntried == (1u << actions) - 1u) return OAK_POLICY_MAX;
    uint32_t target = OAK_EXACT, targetAction = 0u, mode = a->qOpen[0] > 0u ? 1u : (a->qUnder > 0u && a->qTried[0] < OAK_EXACT) ? 2u : 0u;
    if (mode > 0u) {
        if (a->planGeneration == 0u) __builtin_memset(a->planStamp, 0, sizeof a->planStamp);
        uint32_t gen = ++a->planGeneration, head = 0u, tail = 1u, minProb = 255u / (1u + OAK_TRACE_LEVELS);
        a->planQueue[0] = (uint16_t)start; a->planStamp[start] = gen;
        while (head < tail && target == OAK_EXACT) {
            uint32_t cell = a->planQueue[head++]; const ExactRow *ex = &a->exactTable[cell];
            uint32_t want = mode == 1u ? untriedActions(&ex->h, actions) : underActions(ex, actions), pick = 0u;
            for (uint32_t d = 0u; d < actions; d++)
                if (((want >> d) & 1u) && (target == OAK_EXACT || words[d] > pick)) { pick = words[d]; target = cell; targetAction = d; }
            for (uint32_t d = 0u; d < actions && target == OAK_EXACT; d++) {
                if (ex->h.visits[d] == 0u) continue;
                for (uint32_t b = 0u; b < 2u && tail < OAK_PLAN_BUDGET; b++) {
                    if (ex->modelProb[d][b] < minProb) continue;
                    uint32_t next = ex->modelNext[d][b], nextOwner = a->exactTable[next].h.owner;
                    if ((nextOwner != 0u && tag8(nextOwner) != ex->modelTag[d][b]) || a->planStamp[next] == gen) continue;
                    a->planStamp[next] = gen; a->planParent[next] = (uint16_t)cell; a->planParentAction[next] = (uint8_t)d; a->planQueue[tail++] = (uint16_t)next;
                }
            }
        }
    }
    if (target == OAK_EXACT) return greedyTablePick(&a->exactTable[start].h, actions, policy, a->qNoise[0], 2.0f / a->tableFloor[0] - 1.0f);
    uint32_t len = 1u; for (uint32_t cell = target; cell != start; cell = a->planParent[cell]) len++;
    a->planLength = len; a->planCells[len - 1u] = (uint16_t)target; a->planActions[len - 1u] = (uint8_t)targetAction;
    for (uint32_t cell = target, i = len - 1u; cell != start; cell = a->planParent[cell]) { i--; a->planCells[i] = a->planParent[cell]; a->planActions[i] = a->planParentAction[cell]; }
    return a->planActions[a->planIndex++];
}

static __attribute__((noinline, no_stack_protector)) void sampleAction(OakAgent *a, uint32_t seed, uint32_t step, float *ctrl) {
    uint32_t actions = a->actionCount;
    if (!a->box) {
        u4 rw = philox4x32(seed, RNG_STREAM_ACT, step, 0u, 0u, 0u);
        u4 rw1 = (actions > 4u && a->activeHead >= OAK_HEADS) ? philox4x32(seed, RNG_STREAM_ACT, step, 1u, 0u, 0u) : rw;
        uint32_t words[8] = { rw.x, rw.y, rw.z, rw.w, rw1.x, rw1.y, rw1.z, rw1.w };
        float weight[8], total = 0.0f;
        uint32x4_t vActions = vdupq_n_u32(actions);
        lane4 liveLow = (lane4)vcltq_u32((uint32x4_t){ 0u, 1u, 2u, 3u }, vActions), liveHigh = (lane4)vcltq_u32((uint32x4_t){ 4u, 5u, 6u, 7u }, vActions);
        float4 logitLow = oak_finiteOrZero4(oak_load4(a->logit)), logitHigh = oak_finiteOrZero4((float4){ a->logit[4], a->logit[5], 0.0f, 0.0f });
        float4 vFloor = splat4(-FLT_MAX);
        float4 vm = splat4(vmaxnmvq_f32(vmaxnmq_f32((float32x4_t)select4(liveLow, logitLow, vFloor), (float32x4_t)select4(liveHigh, logitHigh, vFloor))));
        oak_store4(weight, oak_exp4_le0(select4(liveLow, logitLow, vm) - vm));
        if (actions > 4u) oak_store4(weight + 4u, oak_exp4_le0(select4(liveHigh, logitHigh, vm) - vm));
        for (uint32_t d = 0u; d < actions; d++) total += weight[d];
        float invTotal = 1.0f / total, draw = u01(rw.x) * total, acc = 0.0f;
        uint32_t sampled = 0u;
        for (uint32_t d = 0u; d + 1u < actions; d++) { acc += weight[d]; sampled += (uint32_t)(!(draw < acc)); }
        float behaviour = weight[sampled] * invTotal;
        if (a->activeHead >= OAK_HEADS) {
            float policy[OAK_POLICY_MAX]; for (uint32_t d = 0u; d < actions; d++) policy[d] = weight[d] * invTotal;
            uint32_t arm = a->activeHead - OAK_HEADS, chosen;
            if (TABLE_MODE[arm] == TABLE_PLAN) { chosen = planAction(a, words, policy); behaviour = chosen < actions ? 1.0f : behaviour; }
            else if (TABLE_MODE[arm] == TABLE_CELLQ) chosen = cellQAction(a, policy, &behaviour);
            else chosen = tableAction(a, arm, words, policy, &behaviour);
            sampled = chosen < actions ? chosen : sampled;
        }
        a->qCellTaken = a->qCellValue[sampled];
        ctrl[0] = (float)sampled;
        a->action = sampled;
        float chosen = weight[sampled] * invTotal, ratio = a->activeHead >= OAK_HEADS ? chosen / behaviour : 1.0f;
        for (uint32_t d = 0u; d < actions; d++) {
            float credit = (d == sampled ? 1.0f : 0.0f) - weight[d] * invTotal;
            a->actionSignal[d] = credit;
            a->actorCreditStaging[d] = ratio * (HEAD_NATURAL[a->learner] ? finiteOrZero(((d == sampled ? 1.0f / chosen : 0.0f) - 1.0f) / (float)actions) : credit);
        }
        return;
    }
    float sigma = HEAD_NATURAL[a->learner] ? oak_rsqrt((float)(actions * OAK_ACTION_PARAMS)) : 1.0f / (float)OAK_ACTION_PARAMS;
    for (uint32_t pair = 0u; 2u * pair < actions; pair++) {
        u4 r = philox4x32(seed, RNG_STREAM_ACT, step, pair >> 1u, 0u, 0u);
        uint32_t w0 = (pair & 1u) ? r.z : r.x, w1 = (pair & 1u) ? r.w : r.y;
        float radius = sqrtf(-2.0f * oak_log(u01open(w0))), sine, cosine;
        oak_sincos(2.0f * OAK_PI * u01(w1), &sine, &cosine);
        float normals[2] = { radius * cosine, radius * sine };
        for (uint32_t k = 0u; k < 2u && 2u * pair + k < actions; k++) {
            uint32_t d = 2u * pair + k;
            float mu = oak_tanh(finiteOrZero(a->logit[d])), sample = finiteOrZero(mu + normals[k] * sigma);
            float clipped = fmaxf(-1.0f, fminf(1.0f, sample));
            ctrl[d] = a->actionSignal[d] = clipped; a->actionSignal[actions + d] = 0.0f;
            a->actorCreditStaging[d] = (sample - mu) * (1.0f - mu * mu);
        }
    }
}

static inline __attribute__((always_inline)) void updateCellRowsFast(CellRow *restrict tab, const uint32_t *restrict idx, uint32_t base, uint32_t n, uint32_t qAct, float vD, float qS, float4 sL, float4 sH, int wide, int hasQ) {
    uint32_t pe = base > 16u ? base - 16u : 0u, t = 0u;
    for (; t < pe; t++) {
        CellRow *s = tab + idx[t]; float *c = s->policy;
        s->value += vD;
        if (hasQ) s->q[qAct] += qS;
        oak_store4(c, oak_load4(c) + sL);
        if (wide) oak_store4(c + 4u, oak_load4(c + 4u) + sH);
    }
    for (; t < base; t++) {
        CellRow *s = tab + idx[t]; float *c = s->policy;
        s->value += vD;
        if (hasQ) s->q[qAct] += qS;
        oak_store4(c, oak_load4(c) + sL);
        if (wide) oak_store4(c + 4u, oak_load4(c + 4u) + sH);
    }
    for (; t < n; t++) {
        CellRow *s = tab + idx[t]; float *c = s->policy;
        if (hasQ) s->q[qAct] += qS;
        oak_store4(c, oak_load4(c) + sL);
        if (wide) oak_store4(c + 4u, oak_load4(c + 4u) + sH);
    }
}
static __attribute__((noinline, cold)) void addRowSlowAll(float *restrict row, const float *restrict z, float scale, uint32_t count, float *restrict bound) {
    float mx = *bound; for (uint32_t k = 0u; k < count; k++) { row[k] = keepFinite(row[k], fmaf(z[k], scale, row[k])); mx = fmaxf(mx, fabsf(row[k])); } *bound = mx;
}
static __attribute__((noinline, cold)) void addPolicySlowAll(OakAgent *a, float *restrict policy, const float *restrict pTrace, float scale, uint32_t rows, uint32_t count) {
    float pb = 0.0f, zb = 0.0f; for (uint32_t d = 0u; d < rows; d++) { addRowSlowAll(policy + d * count, pTrace + d * count, scale, count, &pb); for (uint32_t k = 0u; k < count; k++) zb = fmaxf(zb, fabsf(pTrace[d * count + k])); } a->polBound[a->learner] = pb; a->pTraceBound = zb;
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
static __attribute__((noinline, cold)) void decayPolicyTraceOnly(OakAgent *a, float *restrict pTrace, const float *restrict x, uint32_t rows, uint32_t count, float pDecS, const float *restrict zn) {
    const float *restrict credit = a->rowCredit;
    float4 pDec = splat4(pDecS); uint32_t d = 0u;
    for (; d + 2u <= rows; d += 2u) {
        float *restrict za = pTrace + d * count, *restrict zb = (float *)opaque(za + count); float4 ca = splat4(credit[d]), cb = splat4(credit[d + 1u]);
        for (const float *restrict xp = x, *xe = x + (size_t)count; xp < xe; xp += 8u, za += 8u, zb += 8u) {
            float4 x0 = oak_load4(xp), x1 = oak_load4(xp + 4u);
            oak_store4(za, __builtin_elementwise_fma(oak_load4(za), pDec, ca * x0)); oak_store4(za + 4u, __builtin_elementwise_fma(oak_load4(za + 4u), pDec, ca * x1));
            oak_store4(zb, __builtin_elementwise_fma(oak_load4(zb), pDec, cb * x0)); oak_store4(zb + 4u, __builtin_elementwise_fma(oak_load4(zb + 4u), pDec, cb * x1));
        }
    }
    for (; d < rows; d++) {
        float *restrict z = pTrace + d * count; float4 cr = splat4(credit[d]);
        for (const float *restrict xp = x, *xe = x + (size_t)count; xp < xe; xp += 8u, z += 8u) { oak_store4(z, __builtin_elementwise_fma(oak_load4(z), pDec, cr * oak_load4(xp))); oak_store4(z + 4u, __builtin_elementwise_fma(oak_load4(z + 4u), pDec, cr * oak_load4(xp + 4u))); }
    }
    for (uint32_t i = 0u; i < rows; i++) if (!(zn[i] <= 1e20f)) { float s = dotProduct(pTrace + i * count, pTrace + i * count, count); a->pTraceNorm[i] = (s - s) == 0.0f && s <= 1e30f ? sqrtf(fmaxf(s, 0.0f)) * 1.0001f : INFINITY; }
}
static __attribute__((noinline, cold)) float updatePolicyFallback(
    OakAgent *a, float *restrict policy, float *restrict pTrace, const float *restrict x,
    uint32_t rows, uint32_t count, uint32_t policyTuples, uint32_t prevTuples,
    const uint32_t *restrict prevCells, float pDecS, float actorStep, float a2
) {
    float4 pDec = splat4(pDecS); float change[OAK_POLICY_MAX], changeSquare = 0.0f; uint32_t d = 0u;
    if (rows >= 4u) {
        float *restrict z0p = pTrace, *restrict z1p = pTrace + count, *restrict z2p = pTrace + 2u * count, *restrict z3p = pTrace + 3u * count;
        float4 c0 = splat4(a->rowCredit[0]), c1 = splat4(a->rowCredit[1]), c2 = splat4(a->rowCredit[2]), c3 = splat4(a->rowCredit[3]);
        float4 a0 = splat4(0.0f), a1 = a0, b0 = a0, b1 = a0, g0 = a0, g1 = a0, h0 = a0, h1 = a0;
        for (uint32_t k = 0u; k < count; k += 8u) {
            float4 x0 = oak_load4(x + k), x1 = oak_load4(x + k + 4u);
            float4 za0 = __builtin_elementwise_fma(oak_load4(z0p + k), pDec, c0 * x0), za1 = __builtin_elementwise_fma(oak_load4(z0p + k + 4u), pDec, c0 * x1);
            float4 zb0 = __builtin_elementwise_fma(oak_load4(z1p + k), pDec, c1 * x0), zb1 = __builtin_elementwise_fma(oak_load4(z1p + k + 4u), pDec, c1 * x1);
            float4 zc0 = __builtin_elementwise_fma(oak_load4(z2p + k), pDec, c2 * x0), zc1 = __builtin_elementwise_fma(oak_load4(z2p + k + 4u), pDec, c2 * x1);
            float4 zd0 = __builtin_elementwise_fma(oak_load4(z3p + k), pDec, c3 * x0), zd1 = __builtin_elementwise_fma(oak_load4(z3p + k + 4u), pDec, c3 * x1);
            oak_store4(z0p + k, za0); oak_store4(z0p + k + 4u, za1); oak_store4(z1p + k, zb0); oak_store4(z1p + k + 4u, zb1);
            oak_store4(z2p + k, zc0); oak_store4(z2p + k + 4u, zc1); oak_store4(z3p + k, zd0); oak_store4(z3p + k + 4u, zd1);
            a0 = __builtin_elementwise_fma(za0, x0, a0); a1 = __builtin_elementwise_fma(za1, x1, a1); b0 = __builtin_elementwise_fma(zb0, x0, b0); b1 = __builtin_elementwise_fma(zb1, x1, b1);
            g0 = __builtin_elementwise_fma(zc0, x0, g0); g1 = __builtin_elementwise_fma(zc1, x1, g1); h0 = __builtin_elementwise_fma(zd0, x0, h0); h1 = __builtin_elementwise_fma(zd1, x1, h1);
        }
        float4 hs = oak_hsum4(a0 + a1, b0 + b1, g0 + g1, h0 + h1); float hv[4] = { hs.x, hs.y, hs.z, hs.w };
        for (uint32_t i = 0u; i < 4u; i++) { change[i] = fmaf((float)policyTuples, a->rowCredit[i], hv[i]); changeSquare = fmaf(change[i], change[i], changeSquare); }
        d = 4u;
    }
    for (; d + 2u <= rows; d += 2u) {
        float *restrict za = pTrace + d * count, *restrict zb = za + count; float4 ca = splat4(a->rowCredit[d]), cb = splat4(a->rowCredit[d + 1u]), a0 = splat4(0.0f), a1 = a0, b0 = a0, b1 = a0;
        for (uint32_t k = 0u; k < count; k += 8u) {
            float4 x0 = oak_load4(x + k), x1 = oak_load4(x + k + 4u), za0 = __builtin_elementwise_fma(oak_load4(za + k), pDec, ca * x0), za1 = __builtin_elementwise_fma(oak_load4(za + k + 4u), pDec, ca * x1), zb0 = __builtin_elementwise_fma(oak_load4(zb + k), pDec, cb * x0), zb1 = __builtin_elementwise_fma(oak_load4(zb + k + 4u), pDec, cb * x1);
            oak_store4(za + k, za0); oak_store4(za + k + 4u, za1); oak_store4(zb + k, zb0); oak_store4(zb + k + 4u, zb1);
            a0 = __builtin_elementwise_fma(za0, x0, a0); a1 = __builtin_elementwise_fma(za1, x1, a1); b0 = __builtin_elementwise_fma(zb0, x0, b0); b1 = __builtin_elementwise_fma(zb1, x1, b1);
        }
        change[d] = fmaf((float)policyTuples, a->rowCredit[d], oak_sum4(a0 + a1)); change[d + 1u] = fmaf((float)policyTuples, a->rowCredit[d + 1u], oak_sum4(b0 + b1));
        changeSquare = fmaf(change[d + 1u], change[d + 1u], fmaf(change[d], change[d], changeSquare));
    }
    for (; d < rows; d++) {
        float *restrict z = pTrace + d * count; float4 cr = splat4(a->rowCredit[d]), c0 = splat4(0.0f), c1 = c0;
        for (uint32_t k = 0u; k < count; k += 8u) {
            float4 x0 = oak_load4(x + k), x1 = oak_load4(x + k + 4u), z0 = __builtin_elementwise_fma(oak_load4(z + k), pDec, cr * x0), z1 = __builtin_elementwise_fma(oak_load4(z + k + 4u), pDec, cr * x1);
            oak_store4(z + k, z0); oak_store4(z + k + 4u, z1); c0 = __builtin_elementwise_fma(z0, x0, c0); c1 = __builtin_elementwise_fma(z1, x1, c1);
        }
        change[d] = fmaf((float)policyTuples, a->rowCredit[d], oak_sum4(c0 + c1)); changeSquare = fmaf(change[d], change[d], changeSquare);
    }
    for (uint32_t i = 0u; i < rows; i++) { float s = dotProduct(pTrace + i * count, pTrace + i * count, count); a->pTraceNorm[i] = (s - s) == 0.0f && s <= 1e30f ? sqrtf(fmaxf(s, 0.0f)) * 1.0001f : INFINITY; }
    float policyStep = ((fabsf(actorStep) <= 1.0f && changeSquare <= 1.0f) || (a2 >= 1e-36f && a2 * changeSquare <= 0.999999f)) ? actorStep : finiteOrZero(actorStep / fmaxf(1.0f, fabsf(actorStep) * sqrtf(changeSquare)));
    if (prevTuples > 0u) for (uint32_t i = 0u; i < 16u; i++) __builtin_prefetch(a->cell + prevCells[i], 1, 3);
    if (policyStep != 0.0f) {
        uint32_t head = a->learner; float dPolS = fabsf(policyStep) * a->pTraceBound * 1.001f;
        if (__builtin_expect(dPolS <= 1e30f && a->polBound[head] <= 1e30f, 1)) { a->polBound[head] += dPolS; addPolicyRow(policy, pTrace, splat4(policyStep), rows * count); }
        else addPolicySlowAll(a, policy, pTrace, policyStep, rows, count);
    }
    return policyStep;
}
static __attribute__((noinline, cold)) void updateProjAllSlow(OakAgent *a, const float *restrict px, const float *restrict signals) {
    float mx = 0.0f;
    for (uint32_t j = 0u; j < OAK_UNITS; j++) for (uint32_t b = 0u; b < OAK_FANIN_BLOCKS; b++) {
        uint32_t window = (j / 2u) * OAK_FANIN_BLOCKS + b;
        float *w = a->projection + window * 8u + 4u * (j % 2u); float4 o = oak_load4(w), nw = oak_keepFinite4(o, __builtin_elementwise_fma(splat4(signals[j]), oak_load4_off(px, a->unitBlock[window]), o));
        oak_store4(w, nw); mx = fmaxf(mx, vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(nw)));
    }
    a->projBound = mx;
}
static __attribute__((noinline, cold)) void rescanCellBound(OakAgent *a) {
    float mx = 0.0f;
    for (uint32_t i = 0u; i < OAK_TABLE; i++) { mx = fmaxf(mx, fabsf(a->cell[i].value)); for (uint32_t d = 0u; d < OAK_POLICY_MAX; d++) { mx = fmaxf(mx, fmaxf(fabsf(a->cell[i].q[d]), fabsf(a->cell[i].policy[d]))); for (uint32_t h = 0u; h < OAK_HEADS; h++) if (h != a->learner && a->bankInit[h]) mx = fmaxf(mx, fabsf(a->cellPolicyBank[h][i][d])); } }
    a->cellBound = mx;
}

static __attribute__((noinline, no_stack_protector)) void learn(OakAgent *a) {
    OakGeometry g = a->g;
    uint32_t count = g.features, inputs = g.inputs, actions = a->actionCount, rows = policyRows(a);
    const float *restrict x = features(a, 1u - a->slot);
    float *restrict vTrace = a->valueTrace;
    const uint32_t *restrict prevCells = a->cellActive + (1u - a->slot) * OAK_CELLS;
    uint32_t valueTuples = a->stepCount > 0u ? OAK_TUPLES + 2u * a->observationCount : 0u, prevTuples = a->stepCount > 0u ? valueTuples + a->tapCount[1u - a->slot] : 0u;
    uint32_t policyTuples = a->stepCount == 0u ? 0u : a->box ? OAK_TUPLES : prevTuples;
    float eSum = a->traceEnergy, xSq = a->featureEnergy, xNorm = sqrtf(fmaxf(xSq, 0.0f));
    float alpha = g.ridgeFloor, valueDelta = finiteOrZero(alpha * a->td / (1.0f + alpha * (eSum + (float)valueTuples)));
    if (valueDelta != 0.0f) {
        float dVal = fabsf(valueDelta) * sqrtf(fmaxf(eSum, 0.0f)) * 1.001f;
        if (__builtin_expect((eSum - eSum) == 0.0f && eSum <= 1e30f && dVal <= 1e30f && a->valBound <= 1e30f, 1)) {
            a->valBound += dVal; addPolicyRow(a->valueWeight, vTrace, splat4(valueDelta), count);
        } else { a->valBound = 0.0f; addRowSlowAll(a->valueWeight, vTrace, valueDelta, count, &a->valBound); }
    }
    float *restrict policy = headPolicy(a), *restrict pTrace = a->policyTrace;
    float pDecS = fmaf(a->obsCorr, HEAD_DECAY[a->learner] - OAK_ELIGIBILITY_DECAY, OAK_ELIGIBILITY_DECAY), cMax = 0.0f, rMax = 0.0f;
    float ref = rows < actions ? a->actorCredit[rows] : 0.0f;
    for (uint32_t i = 0u; i < actions; i++) cMax = fmaxf(cMax, fabsf(a->actorCredit[i]));
    for (uint32_t d = 0u; d < rows; d++) { a->rowCredit[d] = a->actorCredit[d] - ref; rMax = fmaxf(rMax, fabsf(a->rowCredit[d])); }
    float xMax = a->featBound[1u - a->slot];
    a->pTraceBound = (xMax <= 1e30f && rMax <= 1e30f) ? fmaf(pDecS, a->pTraceBound, rMax * xMax) * 1.0001f : INFINITY;
    float actorStep = a->actorStep, a2 = actorStep * actorStep, qStep = a->qCellStep, policyStep = 0.0f;
    uint32_t qAct = a->qCellAct, head = a->learner;
    float zn[OAK_POLICY_MAX], ubSq = 0.0f;
    int xOk = (xSq - xSq) == 0.0f && xSq <= 1e30f;
    for (uint32_t d = 0u; d < rows; d++) {
        float ac = fabsf(a->rowCredit[d]);
        zn[d] = (xOk && ac <= 1e30f) ? fmaf(pDecS, a->pTraceNorm[d], ac * xNorm) * 1.0001f : INFINITY;
        a->pTraceNorm[d] = zn[d];
        float cb = fmaf((float)policyTuples, ac, zn[d] * xNorm);
        ubSq = fmaf(cb, cb, ubSq);
    }
    if (__builtin_expect(actorStep != 0.0f, 1)) {
        float dPol = fabsf(actorStep) * a->pTraceBound * 1.001f;
        int exactFuse = xOk && (ubSq - ubSq) == 0.0f &&
                        ((fabsf(actorStep) <= 1.0f && ubSq <= 0.999f) || (a2 >= 1e-36f && a2 * ubSq <= 0.999f)) &&
                        dPol <= 1e30f && a->polBound[head] <= 1e30f;
        float4 pDec = splat4(pDecS);
        if (__builtin_expect(exactFuse, 1)) {
            policyStep = actorStep;
            a->polBound[head] += dPol;
            float4 vStep = splat4(actorStep);
            uint32_t d = 0u;
            for (; d + 3u <= rows; d += 3u) {
                float *restrict za = pTrace + d * count, *restrict zb = (float *)opaque(za + count), *restrict zc = (float *)opaque(zb + count);
                float *restrict wa = policy + d * count, *restrict wb = (float *)opaque(wa + count), *restrict wc = (float *)opaque(wb + count);
                float4 ca = splat4(a->rowCredit[d]), cb = splat4(a->rowCredit[d + 1u]), cc = splat4(a->rowCredit[d + 2u]);
                for (const float *restrict xp = x, *xe = x + (size_t)count; xp < xe; xp += 8u, za += 8u, zb += 8u, zc += 8u, wa += 8u, wb += 8u, wc += 8u) {
                    float4 x0 = oak_load4(xp), x1 = oak_load4(xp + 4u);
                    float4 za0 = __builtin_elementwise_fma(oak_load4(za), pDec, ca * x0), za1 = __builtin_elementwise_fma(oak_load4(za + 4u), pDec, ca * x1);
                    float4 zb0 = __builtin_elementwise_fma(oak_load4(zb), pDec, cb * x0), zb1 = __builtin_elementwise_fma(oak_load4(zb + 4u), pDec, cb * x1);
                    float4 zc0 = __builtin_elementwise_fma(oak_load4(zc), pDec, cc * x0), zc1 = __builtin_elementwise_fma(oak_load4(zc + 4u), pDec, cc * x1);
                    oak_store4(za, za0); oak_store4(za + 4u, za1);
                    oak_store4(zb, zb0); oak_store4(zb + 4u, zb1);
                    oak_store4(zc, zc0); oak_store4(zc + 4u, zc1);
                    oak_store4(wa, __builtin_elementwise_fma(za0, vStep, oak_load4(wa))); oak_store4(wa + 4u, __builtin_elementwise_fma(za1, vStep, oak_load4(wa + 4u)));
                    oak_store4(wb, __builtin_elementwise_fma(zb0, vStep, oak_load4(wb))); oak_store4(wb + 4u, __builtin_elementwise_fma(zb1, vStep, oak_load4(wb + 4u)));
                    oak_store4(wc, __builtin_elementwise_fma(zc0, vStep, oak_load4(wc))); oak_store4(wc + 4u, __builtin_elementwise_fma(zc1, vStep, oak_load4(wc + 4u)));
                }
            }
            for (; d + 2u <= rows; d += 2u) {
                float *restrict za = pTrace + d * count, *restrict zb = (float *)opaque(za + count);
                float *restrict wa = policy + d * count, *restrict wb = (float *)opaque(wa + count);
                float4 ca = splat4(a->rowCredit[d]), cb = splat4(a->rowCredit[d + 1u]);
                for (const float *restrict xp = x, *xe = x + (size_t)count; xp < xe; xp += 8u, za += 8u, zb += 8u, wa += 8u, wb += 8u) {
                    float4 x0 = oak_load4(xp), x1 = oak_load4(xp + 4u);
                    float4 za0 = __builtin_elementwise_fma(oak_load4(za), pDec, ca * x0), za1 = __builtin_elementwise_fma(oak_load4(za + 4u), pDec, ca * x1);
                    float4 zb0 = __builtin_elementwise_fma(oak_load4(zb), pDec, cb * x0), zb1 = __builtin_elementwise_fma(oak_load4(zb + 4u), pDec, cb * x1);
                    oak_store4(za, za0); oak_store4(za + 4u, za1);
                    oak_store4(zb, zb0); oak_store4(zb + 4u, zb1);
                    oak_store4(wa, __builtin_elementwise_fma(za0, vStep, oak_load4(wa))); oak_store4(wa + 4u, __builtin_elementwise_fma(za1, vStep, oak_load4(wa + 4u)));
                    oak_store4(wb, __builtin_elementwise_fma(zb0, vStep, oak_load4(wb))); oak_store4(wb + 4u, __builtin_elementwise_fma(zb1, vStep, oak_load4(wb + 4u)));
                }
            }
            for (; d < rows; d++) {
                float *restrict z = pTrace + d * count, *restrict w = policy + d * count;
                float4 cr = splat4(a->rowCredit[d]);
                for (const float *restrict xp = x, *xe = x + (size_t)count; xp < xe; xp += 8u, z += 8u, w += 8u) {
                    float4 z0 = __builtin_elementwise_fma(oak_load4(z), pDec, cr * oak_load4(xp)), z1 = __builtin_elementwise_fma(oak_load4(z + 4u), pDec, cr * oak_load4(xp + 4u));
                    oak_store4(z, z0); oak_store4(z + 4u, z1);
                    oak_store4(w, __builtin_elementwise_fma(z0, vStep, oak_load4(w))); oak_store4(w + 4u, __builtin_elementwise_fma(z1, vStep, oak_load4(w + 4u)));
                }
            }
        } else policyStep = updatePolicyFallback(a, policy, pTrace, x, rows, count, policyTuples, prevTuples, prevCells, pDecS, actorStep, a2);
    } else {
        decayPolicyTraceOnly(a, pTrace, x, rows, count, pDecS, zn);
    }
    if (prevTuples > 0u) {
        CellRow *cellTable = a->cell;
        float dCell = fmaxf(fmaxf(fabsf(valueDelta), fabsf(qStep)), fabsf(policyStep) * cMax) * 1.001f;
        int cellSafe = dCell <= 1e30f && a->cellBound <= 1e30f;
        if (cellSafe) a->cellBound += dCell;
        if (policyStep != 0.0f) {
            float4 stepLow = ((float4){ a->actorCredit[0], a->actorCredit[1], a->actorCredit[2], a->actorCredit[3] }) * policyStep;
            float4 stepHigh = ((float4){ a->actorCredit[4], a->actorCredit[5], 0.0f, 0.0f }) * policyStep;
            if (__builtin_expect(cellSafe, 1)) {
                if (!a->box) {
                    if (actions <= 4u) updateCellRowsFast(cellTable, prevCells, valueTuples, policyTuples, qAct, valueDelta, qStep, stepLow, stepHigh, 0, 1);
                    else updateCellRowsFast(cellTable, prevCells, valueTuples, policyTuples, qAct, valueDelta, qStep, stepLow, stepHigh, 1, 1);
                } else {
                    if (actions <= 4u) updateCellRowsFast(cellTable, prevCells, policyTuples, policyTuples, qAct, valueDelta, qStep, stepLow, stepHigh, 0, 0);
                    else updateCellRowsFast(cellTable, prevCells, policyTuples, policyTuples, qAct, valueDelta, qStep, stepLow, stepHigh, 1, 0);
                }
            } else {
                for (uint32_t t = 0u; t < policyTuples; t++) {
                    CellRow *s = cellTable + prevCells[t]; float *c = s->policy;
                    if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                    if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
                    float4 lo = oak_load4(c); oak_store4(c, oak_keepFinite4(lo, lo + stepLow));
                    if (actions > 4u) { float4 hi = oak_load4(c + 4u); oak_store4(c + 4u, oak_keepFinite4(hi, hi + stepHigh)); }
                }
            }
            if (valueDelta != 0.0f) for (uint32_t t = policyTuples; t < prevTuples; t++) {
                float *v = &cellTable[prevCells[t]].value; *v = keepFinite(*v, *v + valueDelta);
            }
        } else if (valueDelta != 0.0f || qStep != 0.0f) {
            for (uint32_t t = 0u; t < prevTuples; t++) {
                CellRow *s = cellTable + prevCells[t];
                if (valueDelta != 0.0f && t < valueTuples) s->value = keepFinite(s->value, s->value + valueDelta);
                if (qStep != 0.0f) s->q[qAct] = keepFinite(s->q[qAct], s->q[qAct] + qStep);
            }
        }
        if (!cellSafe) rescanCellBound(a);
    }
    float corrGate = a->obsCorr * a->obsCorr;
    int useTd = HEAD_SCALE[a->learner] == SCALE_TD || (a->box && HEAD_NATURAL[a->learner]);
    float actor = finiteOrZero(a->advantage * (!useTd ? fmaf(corrGate, a->tdInv - 1.0f, 1.0f) : 1.0f));
    float critic = a->tdNormalized * a->tdInv;
    const float *restrict unit = x + inputs, *restrict gates = a->unitGate + (1u - a->slot) * (OAK_UNITS / 2u);
    const float *restrict energies = a->unitEnergy + (1u - a->slot) * OAK_UNITS;
    if (actor == 0.0f && !(fabsf(critic) > 0.0f) && (critic == 0.0f || (unitEnergyMax(energies) <= 1e30f && a->projBound <= 1e30f))) {
        __builtin_memset(a->projectionStep, 0, sizeof a->projectionStep);
        a->projectionIdle = 1u;
        return;
    }
    float *restrict signals = a->projectionStep; uint32_t half = OAK_UNITS / 2u;
    float4 vCritic = splat4(critic), vActor = splat4(actor), vTrack = splat4(fmaf(corrGate, g.hiddenRate - g.trackingRate, g.trackingRate));
    float4 vOne = splat4(1.0f), vZero = splat4(0.0f), vGate = splat4(a->prevCorr * a->prevCorr);
    float4 evMax4 = vZero, sigMax4 = vZero;
    const float *restrict polIn = policy + inputs, *restrict vwIn = a->valueWeight + inputs;
    for (uint32_t k = 0u; k < half; k += 8u) {
        float4 c0 = vZero, c1 = vZero, c2 = vZero, c3 = vZero;
        const float *pr = polIn + k;
        for (uint32_t i = 0u; i < rows; i++, pr += count) {
            float4 ac = splat4(a->actorCredit[i]);
            c0 = __builtin_elementwise_fma(ac, oak_load4(pr), c0); c1 = __builtin_elementwise_fma(ac, oak_load4(pr + 4u), c1);
            c2 = __builtin_elementwise_fma(ac, oak_load4(pr + half), c2); c3 = __builtin_elementwise_fma(ac, oak_load4(pr + half + 4u), c3);
        }
        float4 top0 = __builtin_elementwise_fma(vCritic, oak_load4(vwIn + k), vActor * c0), top1 = __builtin_elementwise_fma(vCritic, oak_load4(vwIn + k + 4u), vActor * c1);
        float4 top2 = __builtin_elementwise_fma(vCritic, oak_load4(vwIn + half + k), vActor * c2), top3 = __builtin_elementwise_fma(vCritic, oak_load4(vwIn + half + k + 4u), vActor * c3);
        float4 t0 = oak_load4(unit + k), t1 = oak_load4(unit + k + 4u), g0 = oak_load4(gates + k), g1 = oak_load4(gates + k + 4u);
        float4 ev0 = oak_load4(energies + k), ev1 = oak_load4(energies + k + 4u), ev2 = oak_load4(energies + half + k), ev3 = oak_load4(energies + half + k + 4u);
        float4 n0 = __builtin_elementwise_fma(top2 * vGate, g0, top0) * (vOne - t0 * t0) * vTrack, n1 = __builtin_elementwise_fma(top3 * vGate, g1, top1) * (vOne - t1 * t1) * vTrack;
        float4 n2 = (top2 * __builtin_elementwise_fma(vGate, t0 - vOne, vOne)) * (vOne - g0 * g0) * vTrack, n3 = (top3 * __builtin_elementwise_fma(vGate, t1 - vOne, vOne)) * (vOne - g1 * g1) * vTrack;
        float4 s0 = oak_finiteOrZero4(n0 * oak_rcp4_fast(ev0)), s1 = oak_finiteOrZero4(n1 * oak_rcp4_fast(ev1));
        float4 s2 = oak_finiteOrZero4(n2 * oak_rcp4_fast(ev2)), s3 = oak_finiteOrZero4(n3 * oak_rcp4_fast(ev3));
        oak_store4(signals + k, s0); oak_store4(signals + k + 4u, s1); oak_store4(signals + half + k, s2); oak_store4(signals + half + k + 4u, s3);
        evMax4 = __builtin_elementwise_max(evMax4, __builtin_elementwise_max(__builtin_elementwise_max(ev0, ev1), __builtin_elementwise_max(ev2, ev3)));
        sigMax4 = __builtin_elementwise_max(sigMax4, __builtin_elementwise_max(__builtin_elementwise_max(__builtin_elementwise_abs(s0), __builtin_elementwise_abs(s1)), __builtin_elementwise_max(__builtin_elementwise_abs(s2), __builtin_elementwise_abs(s3))));
    }
    float evMax = vmaxvq_f32((float32x4_t)evMax4), sigMax = vmaxvq_f32((float32x4_t)sigMax4);
    float dProj = sigMax * sqrtf(fmaxf(evMax, 0.0f)) * 1.001f;
    if (__builtin_expect(evMax <= 1e30f && dProj <= 1e30f && a->projBound <= 1e30f, 1)) {
        a->projBound += dProj;
        a->projectionIdle = sigMax == 0.0f;
    } else {
        updateProjAllSlow(a, projectionInput(a, (a->stepCount + 2u) % 3u), signals);
        __builtin_memset(signals, 0, sizeof a->projectionStep);
        a->projectionIdle = 1u;
    }
}

uint32_t oak_stateWords(void) { return (uint32_t)(sizeof(OakAgent) / sizeof(uint32_t)); }

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)lane; (void)obs;
    OakAgent *a = (OakAgent *)state; __builtin_memset(a, 0, __builtin_offsetof(OakAgent, exactTable));
    uint32_t obsN = env_obs(env), box = env_box(env); OakGeometry g = oak_geometry(obsN);
    if (!box) { __builtin_memset(a->exactTable, 0, sizeof a->exactTable); __builtin_memset(a->histTable, 0, sizeof a->histTable); }
    a->g = g; a->betaFloor = 2.0f * oak_log(g.trackingRate);
    a->tableGrow = oak_exp(g.trackingRate); a->tableShrink = oak_exp(-g.trackingRate);
    for (uint32_t k = 0u; k < OAK_KEYS; k++) a->tableFloor[k] = 1.0f / (float)OAK_DYNA_QUEUE;
    a->hashPower = 1u;
    for (uint32_t o = obsN; o-- > 0u;) { a->hashWeight[o] = a->hashPower; a->hashPower *= OAK_FNV; }
    a->tupleOffset = 4u * 0x9E3779B9u * a->hashPower;
    a->observationCount = obsN; a->actionCount = env_actions(env); a->box = box;
    uint32_t direct = OAK_PROJECTED_COUNT(obsN), sources = direct + OAK_TRACE_LEVELS * obsN;
    uint32_t permStride = ((sources + 4u + 3u) / 4u) * 4u, spans = (sources + 3u) / 4u;
    a->sources = sources; a->permStride = permStride;
    for (uint32_t p = 0u; p < OAK_PERMS; p++) {
        uint16_t *perm = a->inputPerm + p * sources;
        for (uint32_t i = 0u; i < sources; i++) perm[i] = (uint16_t)(i < direct ? i : g.projected + (i - direct));
        for (uint32_t i = sources - 1u; i > 0u; i--) {
            u4 r = philox4x32(seed, RNG_STREAM_ACT, p * OAK_SOURCES_MAX + i, 11u, 0u, 0u);
            uint32_t pick = (uint32_t)(((uint64_t)r.x * (i + 1u)) >> 32u);
            uint16_t tmp = perm[i]; perm[i] = perm[pick]; perm[pick] = tmp;
        }
    }
    if (sources >= OAK_FANIN) {
        for (uint32_t q = 0u; q < OAK_WINDOW_SETS; q++) {
            uint8_t used[OAK_INPUT_MAX] = {0}; uint16_t *dst = a->unitBlock + q * OAK_FANIN_BLOCKS;
            for (uint32_t b = 0u; b < OAK_FANIN_BLOCKS; b++) {
                uint32_t p = b & (OAK_PERMS - 1u), bestOff = 0u, bestOverlap = 5u;
                const uint16_t *perm = a->inputPerm + p * sources;
                for (uint32_t tries = 0u; tries < 8u && bestOverlap > 0u; tries++) {
                    u4 r = philox4x32(seed, RNG_STREAM_ACT, (q * OAK_FANIN_BLOCKS + b) * 8u + tries, 12u, 0u, 0u);
                    uint32_t off = 4u * (uint32_t)(((uint64_t)r.x * spans) >> 32u), ov = 0u;
                    for (uint32_t t = 0u; t < 4u; t++) ov += used[perm[(off + t) % sources]];
                    if (ov < bestOverlap) { bestOverlap = ov; bestOff = off; }
                }
                for (uint32_t t = 0u; t < 4u; t++) used[perm[(bestOff + t) % sources]] = 1u;
                dst[b] = (uint16_t)((p * permStride + bestOff) * (uint32_t)sizeof(float));
            }
        }
    } else {
        for (uint32_t q = 0u; q < OAK_WINDOW_SETS; q++) {
            uint16_t *dst = a->unitBlock + q * OAK_FANIN_BLOCKS;
            for (uint32_t b = 0u; b < OAK_FANIN_BLOCKS; b += 4u) {
                u4 r = philox4x32(seed, RNG_STREAM_ACT, q * OAK_FANIN_BLOCKS + b, 12u, 0u, 0u);
                uint32_t pick[4] = { r.x, r.y, r.z, r.w };
                for (uint32_t u = 0u; u < 4u; u++)
                    dst[b + u] = (uint16_t)((((b + u) & (OAK_PERMS - 1u)) * permStride + 4u * (uint32_t)(((uint64_t)pick[u] * spans) >> 32u)) * (uint32_t)sizeof(float));
            }
        }
    }
    float fanIn = oak_rsqrt((float)OAK_FANIN), pMax = 0.0f;
    for (uint32_t n = 0u; n < OAK_UNITS * OAK_FANIN; n += 4u) {
        float4 w = normalFrom4(philox4x32(seed, RNG_STREAM_ACT, n, 8u, 0u, 0u), philox4x32(seed, RNG_STREAM_ACT, n, 9u, 0u, 0u)) * fanIn;
        oak_store4(a->projection + n, w); pMax = fmaxf(pMax, vmaxvq_f32((float32x4_t)__builtin_elementwise_abs(w)));
    }
    a->projBound = pMax;
    uint32_t hash = seed * 2654435761u + 977u, action = hash % OAK_POLICY_MAX, rows = policyRows(a);
    float sign = ((hash >> 16u) & 1u) == 0u ? 1.0f : -1.0f;
    for (uint32_t h = 0u; h < OAK_HEADS; h++) {
        float *headRows = a->policy + h * OAK_POLICY_MAX * g.features;
        if (action == rows && rows < a->actionCount) for (uint32_t d = 0u; d < rows; d++) headRows[d * g.features] = -sign * (1.0f / (float)OAK_ACTION_PARAMS);
        else headRows[action * g.features] = sign * (1.0f / (float)OAK_ACTION_PARAMS);
        a->polBound[h] = 1.0f;
    }
    float logAlpha = oak_log(g.ridgeFloor);
    for (uint32_t o = 0u; o < obsN; o++) a->chAlpha[o] = g.ridgeFloor;
    a->tailAlpha = splat4(g.ridgeFloor); a->tailBeta = splat4(logAlpha);
    for (uint32_t h = 0u; h < OAK_HEADS; h++) a->actorMeta[h].alpha = 1.0f;
}

static __attribute__((noinline)) void rotate(OakAgent *a, uint32_t seed, uint32_t step) {
    uint32_t head = a->activeHead;
    float blockMean = a->blockReward / (float)OAK_BLOCK, rate = 1.0f / (a->headWeight[head] + 1.0f);
    a->blockCount += 1u;
    a->headMean[head] = keepFinite(a->headMean[head], a->headMean[head] + rate * (blockMean - a->headMean[head]));
    a->headSquare[head] = keepFinite(a->headSquare[head], a->headSquare[head] + rate * (blockMean * blockMean - a->headSquare[head]));
    a->headWeight[head] += 1.0f; a->headBlocks[head] += 1u; a->blockReward = 0.0f; a->blockSteps = 0u;
    float strongest = -1.0f;
    for (uint32_t o = 0u; o < a->observationCount; o++) {
        float s = 0.0f; for (uint32_t d = 0u; d < a->actionCount; d++) s += fabsf(a->control[o * OAK_CELL_STRIDE + d]);
        if (s > strongest) { strongest = s; a->self = o; }
    }
    uint32_t arms = a->box ? OAK_HEADS : OAK_ARMS, next = arms;
    if ((a->blockCount & (a->blockCount - 1u)) == 0u)
        for (uint32_t h = 0u; h < arms; h++)
            if (h != head && (h >= OAK_HEADS || h == a->learner) && a->headBlocks[h] >= 2u) {
                a->headMean[h] = a->headSquare[h] = a->headWeight[h] = 0.0f; a->headBlocks[h] = 0u;
            }
    for (uint32_t h = 0u; h < arms && next == arms; h++) if (a->headBlocks[h] < 2u) next = h;
    if (next == arms) {
        float4 low = normalFrom4(philox4x32(seed, RNG_STREAM_ACT, step, 4u, 0u, 0u), philox4x32(seed, RNG_STREAM_ACT, step, 5u, 0u, 0u));
        float4 high = normalFrom4(philox4x32(seed, RNG_STREAM_ACT, step, 6u, 0u, 0u), philox4x32(seed, RNG_STREAM_ACT, step, 7u, 0u, 0u));
        float draw[8] = { low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w }, bestSample = -INFINITY, pooled = 0.0f, weight = 0.0f;
        for (uint32_t h = 0u; h < arms; h++) { pooled += a->headWeight[h] * fmaxf(a->headSquare[h] - a->headMean[h] * a->headMean[h], 0.0f); weight += a->headWeight[h]; }
        pooled /= weight; next = 0u;
        for (uint32_t h = 0u; h < arms; h++) {
            float own = fmaxf(a->headSquare[h] - a->headMean[h] * a->headMean[h], 0.0f);
            float sample = a->headMean[h] + draw[h] * sqrtf((a->headWeight[h] * own + pooled) / ((a->headWeight[h] + 1.0f) * a->headWeight[h]));
            if (sample > bestSample) { bestSample = sample; next = h; }
        }
    }
    if (next < OAK_HEADS && next != a->learner) {
        uint32_t count = a->g.features;
        for (uint32_t k = 0u; k < count; k++) a->valueTrace[k] = 0.0f;
        for (uint32_t k = 0u; k < policyRows(a) * count; k++) a->policyTrace[k] = 0.0f;
        float *dst = &a->cellPolicyBank[a->learner][0][0], *src = &a->cellPolicyBank[next][0][0]; float4 z4 = splat4(0.0f);
        int loadNext = a->bankInit[next];
        for (uint32_t i = 0u; i < OAK_TABLE; i++, dst += OAK_CELL_STRIDE, src += OAK_CELL_STRIDE) {
            float *cp = a->cell[i].policy; oak_store4(dst, oak_load4(cp)); oak_store4(dst + 4u, oak_load4(cp + 4u));
            oak_store4(cp, loadNext ? oak_load4(src) : z4); oak_store4(cp + 4u, loadNext ? oak_load4(src + 4u) : z4);
        }
        a->bankInit[a->learner] = 1u; a->pTraceBound = 0.0f; for (uint32_t d = 0u; d < OAK_POLICY_MAX; d++) a->pTraceNorm[d] = 0.0f; a->learner = next;
    }
    a->activeHead = next;
}

__attribute__((noinline)) void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step, const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane; (void)env; (void)done;
    OakAgent *a = (OakAgent *)state;
    a->blockReward += finiteOrZero(reward);
    if (++a->blockSteps == OAK_BLOCK) rotate(a, seed, step);
    a->reward = reward; a->stepCount = step; a->slot = step & 1u;
    perceive(a, obs);
    evaluate(a);
    if (!a->box && step > 0u) for (uint32_t key = 0u; key < OAK_KEYS; key++) learnTable(a, key);
    sampleAction(a, seed, step, ctrl);
    learn(a);
    a->stepCount = step + 1u;
}
