#include "policy.h"
#include "portable.h"
#include "rng.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef float float4u __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t lane4u __attribute__((ext_vector_type(4), aligned(4)));

static inline __attribute__((always_inline)) float4u keepFinite4(float4u old_w, float4u new_w) {
    lane4u fin = (lane4u)(((lane4u)new_w & 0x7fffffffu) < 0x7f800000u);
    return (float4u)(((lane4u)new_w & fin) | ((lane4u)old_w & ~fin));
}

static inline __attribute__((always_inline)) float safe_f(float x) { return isfinite(x) ? x : 0.0f; }
static inline __attribute__((always_inline)) float track_rate(uint32_t step, uint32_t cap) {
    float a = 1.0f / ((float)step + 1.0f);
    float b = 1.0f / (float)(cap > 1u ? cap : 1u);
    return a > b ? a : b;
}
static inline __attribute__((always_inline)) float decode_duration(float raw) {
    return isfinite(raw) ? fmaxf(1.0f, raw) : 1.0f;
}

#define H8E_K 32u
#define H8E_F_MAX 960u
#define H8E_ACT_MAX 192u
#define H8E_O OAK_ENV_OBS_MAX
#define H8E_D 12u
#define H8E_PL 6u
#define H8E_TL 7u
#define H8E_REC_MAX 13u

typedef struct {
    uint32_t O, actDim, D, PL, recFields, percepts, F, activeCount, K, Rn, TL, isBox;
    uint32_t stepCount, stateSlot, selectedOption, rngSeed;
    float invFTS, invK, metaEta, sampleSigma, invTwoSigmaSq, actorAlphaDenom;
    float rho, rewardCenter, td, valueScale, previousFeatureNormSq, rewBuf, invSqrtF, betaLo;
    float stScr[12];
    float invAge[513];
    float optFeatScr[2u * H8E_F_MAX];

    float *rec;
    float *valueW, *state, *featureUtility, *bonusW, *featureMean, *featureSM;
    float *valueAlpha, *valueBeta, *valueH, *valueGE;
    float *optValAlpha, *optValBeta, *optValH, *optValGE;
    float *modelAlpha, *modelBeta, *modelH, *modelGE;
    float *optUseByFeat, *nurStats, *nurScore, *replaceScore;

    uint32_t *featPA, *featPB, *featKind, *featAge, *featBirth;
    uint32_t *nurPA, *nurPB, *nurKind, *nurAge;
    uint32_t *actFeat;

    float obsMean[H8E_O];
    float obsSM[H8E_O];
    float obsAlpha[H8E_O];
    float obsBeta[H8E_O];
    float obsH[H8E_O];
    float obsGE[H8E_O];
    float obsTimescale[H8E_TL * H8E_O];

    float policyMean[H8E_D];
    float policyMeanRaw[H8E_D];
    float actionSignal[H8E_D];
    float optCredit[H8E_K * H8E_D];
    float creditStage[H8E_K * H8E_D];
    float optPolMean[H8E_K * H8E_D];
    float optLogit[H8E_K * H8E_D];
    float importance[H8E_K];
    float impStage[H8E_K];
    float optTd[H8E_K];
    float optUtil[H8E_K];
    float actorAdv[H8E_K];
    float optRewTd[H8E_K];
    float optDurTd[H8E_K];
    float optPrio[H8E_K];
    float continuation[H8E_K];
    float keyboard[H8E_K];
    float optValScale[H8E_K];
    float optValDot[H8E_K];
    float optValAuxScale[H8E_K];
    float optRho[H8E_K];
    float optModelRho[H8E_K];
    float optFit[H8E_K];
    float actorAlpha[H8E_K];
    float actorBeta[H8E_K];
    float actorH[H8E_K];
    float actorGE[H8E_K];
    float predRew[H8E_K];
    float predDur[H8E_K];
    float predNext[H8E_K];
    float twinDis[H8E_K];
    float optNextTd[H8E_K];
    float optNextDot[H8E_K];
    float optNextScale[H8E_K];
    float optNextAuxScale[H8E_K];
    float optPolCoef[H8E_K * H8E_PL];

    float prhStash[H8E_K];
    float pdhStash[H8E_K];
    float pnvStash[H8E_K];
    float pnvaStash[H8E_K];
    float twpStash[H8E_K];
    uint32_t dirtyFlag;

    uint32_t optFeature[H8E_K];
    uint32_t optAge[H8E_K];
    uint32_t lastStopAge[H8E_K];
    uint32_t parked[H8E_K];

    float dynFloats[H8E_F_MAX * (H8E_REC_MAX * H8E_K + 29u)];
    uint32_t dynUints[H8E_F_MAX * 9u + 2u * H8E_ACT_MAX];
} Hist8e;

static void bind_ptrs(Hist8e *s) {
    uint32_t F = s->F, Rn = s->Rn, rf = s->recFields;
    float *fp = s->dynFloats;
    s->rec = fp; fp += F * rf * H8E_K;
    s->valueW = fp; fp += F;
    s->state = fp; fp += 2u * F;
    s->featureUtility = fp; fp += F;
    s->bonusW = fp; fp += F;
    s->featureMean = fp; fp += F;
    s->featureSM = fp; fp += F;
    s->valueAlpha = fp; fp += F;
    s->valueBeta = fp; fp += F;
    s->valueH = fp; fp += F;
    s->valueGE = fp; fp += F;
    s->optValAlpha = fp; fp += F;
    s->optValBeta = fp; fp += F;
    s->optValH = fp; fp += F;
    s->optValGE = fp; fp += F;
    s->modelAlpha = fp; fp += F;
    s->modelBeta = fp; fp += F;
    s->modelH = fp; fp += F;
    s->modelGE = fp; fp += F;
    s->optUseByFeat = fp; fp += F;
    s->nurStats = fp; fp += 4u * Rn;
    s->nurScore = fp; fp += Rn;
    s->replaceScore = fp;

    uint32_t *up = s->dynUints;
    s->featPA = up; up += F;
    s->featPB = up; up += F;
    s->featKind = up; up += F;
    s->featAge = up; up += F;
    s->featBirth = up; up += F;
    s->nurPA = up; up += Rn;
    s->nurPB = up; up += Rn;
    s->nurKind = up; up += Rn;
    s->nurAge = up; up += Rn;
    s->actFeat = up;
}

static inline __attribute__((always_inline)) float *rec_ptr(Hist8e *s, uint32_t feat, uint32_t field) {
    return s->rec + (feat * s->recFields + field) * H8E_K;
}

static inline __attribute__((always_inline)) void metaopt_arr(
    float *al, float *be, float *hv, float *ge,
    uint32_t i, float sig, float x, uint32_t age,
    float metaEta, float decay, float betaLo, const float *invAge
) {
    if (!isfinite(sig) || !isfinite(x)) return;
    float aOld = al[i], bOld = be[i], hOld = hv[i], geOld = ge[i];
    float grad = sig * x;
    float mg = grad * hOld;
    float geRate = (age <= 512u) ? invAge[age] : (1.0f / ((float)age + 1.0f));
    float geNew = keepFinite(geOld, geOld + geRate * (mg * mg - geOld));
    ge[i] = geNew;
    float ridge = geRate;
    float normG = mg / sqrtf(fmaxf(geNew, 0.0f) + ridge);
    float newB = bOld + metaEta * normG;
    float lo = betaLo;
    float cb = newB < lo ? lo : (newB > 0.0f ? 0.0f : newB);
    float b = keepFinite(bOld, cb);
    be[i] = b;
    al[i] = keepFinite(aOld, oak_exp(b));
    float hDecay = (1.0f - decay) * fmaxf(0.0f, 1.0f - aOld * x * x);
    hv[i] = keepFinite(hOld, hDecay * hOld + aOld * grad);
}

static inline __attribute__((always_inline)) uint32_t clampTile(float v) {
    float f = __builtin_elementwise_floor(v);
    return (uint32_t)(f < 0.0f ? 0.0f : (f > 6.0f ? 6.0f : f));
}
static inline __attribute__((always_inline)) uint32_t featureTile(float act) {
    return isfinite(act) ? clampTile(act + 3.5f) : 0u;
}
static inline __attribute__((always_inline)) uint32_t zoomedFeatureTile(float act, uint32_t zoom) {
    if (!isfinite(act)) return 0u;
    float z = (float)(1u << (zoom < 2u ? zoom : 2u));
    return clampTile(act * z + 3.5f);
}
static inline __attribute__((always_inline)) uint32_t jointFeatureTile(float a, float b, uint32_t reuse) {
    if (!isfinite(a) || !isfinite(b) || fabsf(a) >= 3.5f || fabsf(b) >= 3.5f) return 6u;
    a += ((reuse & 1u) == 0u) ? (7.0f / 6.0f) : 0.0f;
    float fA = __builtin_elementwise_floor((a + 3.5f) * (3.0f / 7.0f));
    float fB = __builtin_elementwise_floor((b + 3.5f) * (2.0f / 7.0f));
    uint32_t tA = (uint32_t)(fA < 0.0f ? 0.0f : (fA > 2.0f ? 2.0f : fA));
    uint32_t tB = (uint32_t)(fB < 0.0f ? 0.0f : (fB > 1.0f ? 1.0f : fB));
    return tA * 2u + tB;
}
static inline __attribute__((always_inline)) uint32_t in_prev_active(const uint32_t *prevAct, uint32_t percepts, uint32_t i) {
    return i < percepts || prevAct[percepts + (i - percepts) / 7u] == i;
}

uint32_t oak_stateWords(void) {
    return (uint32_t)((sizeof(Hist8e) + sizeof(uint32_t) - 1u) / sizeof(uint32_t));
}

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)obs;
    Hist8e *s = (Hist8e *)state;
    memset(s, 0, offsetof(Hist8e, dynFloats));
    uint32_t O = env_obs(env);
    uint32_t actDim = env_actions(env);
    uint32_t isBox = env_box(env);
    uint32_t D = 2u * actDim;
    uint32_t PL = actDim > 1u ? actDim : 1u;
    uint32_t rf = 7u + PL;
    uint32_t sources = ((O + D + 2u + 31u) / 32u) * 32u;
    uint32_t percepts = sources > 32u ? sources : 32u;
    uint32_t F = percepts * 15u;
    uint32_t ac = percepts * 3u;
    uint32_t fts = percepts * 8u;

    s->O = O; s->actDim = actDim; s->D = D; s->PL = PL; s->recFields = rf;
    s->percepts = percepts; s->F = F; s->activeCount = ac;
    s->K = H8E_K; s->Rn = F; s->TL = H8E_TL; s->isBox = isBox;
    s->rngSeed = seed;
    s->invFTS = 1.0f / (float)fts;
    s->invK = 1.0f / (float)H8E_K;
    s->metaEta = 1.0f / (float)fts / (float)(fts + D > 1u ? fts + D : 1u);
    s->sampleSigma = 1.0f / (float)(D > 1u ? D : 1u);
    s->invTwoSigmaSq = 1.0f / (2.0f * s->sampleSigma * s->sampleSigma);
    s->actorAlphaDenom = (float)(D * H8E_K);
    s->invSqrtF = 1.0f / sqrtf((float)F);
    s->betaLo = 2.0f * oak_log(s->invFTS);
    for (uint32_t a = 0u; a <= 512u; a++) s->invAge[a] = 1.0f / ((float)a + 1.0f);
    bind_ptrs(s);

    size_t nf = (size_t)F * (rf * H8E_K + 29u);
    size_t nu = (size_t)F * 9u + 2u * ac;
    for (size_t i = 0u; i < nf; i++) s->dynFloats[i] = 0.0f;
    for (size_t i = 0u; i < nu; i++) s->dynUints[i] = 0u;

    float alpha0 = 1.0f / (float)(2u * percepts);
    float beta0 = logf(alpha0);
    for (uint32_t o = 0u; o < O; o++) {
        s->obsAlpha[o] = alpha0;
        s->obsBeta[o] = beta0;
    }
    uint32_t traceChannels = H8E_TL * O;
    if (traceChannels < 1u) traceChannels = 1u;
    for (uint32_t n = 0u; n < F; n++) {
        s->nurPA[n] = n % ((n % 4u == 3u) ? traceChannels : percepts);
        s->nurPB[n] = (n * 7u + 3u) % percepts;
        s->nurKind[n] = n % 4u;
        s->nurScore[n] = -FLT_MAX;
    }
    for (uint32_t i = 0u; i < F; i++) {
        if (i >= percepts) {
            uint32_t idx = i - percepts;
            if (idx < traceChannels) {
                s->featPA[i] = idx;
                s->featKind[i] = 3u;
            } else {
                s->featPA[i] = idx % percepts;
                s->featPB[i] = (idx * 7u + 3u) % percepts;
                s->featKind[i] = idx % 3u;
            }
        }
        s->valueAlpha[i] = alpha0; s->valueBeta[i] = beta0;
        s->optValAlpha[i] = alpha0; s->optValBeta[i] = beta0;
        s->modelAlpha[i] = alpha0; s->modelBeta[i] = beta0;
    }
    float basis = 1.0f / (float)(D > 1u ? D : 1u);
    for (uint32_t kk = 0u; kk < H8E_K; kk++) {
        s->optFeature[kk] = kk;
        s->importance[kk] = 1.0f;
        s->impStage[kk] = 1.0f;
        rec_ptr(s, kk, 0u)[kk] = s->invSqrtF;
        s->optUtil[kk] = (float)F;
        s->actorAlpha[kk] = 1.0f;
        uint32_t h = lane * 2654435761u + kk * 40503u + 977u;
        uint32_t slot = h % PL;
        float sign = ((h >> 16u) & 1u) == 0u ? 1.0f : -1.0f;
        rec_ptr(s, 0u, 7u + slot)[kk] = sign * basis;
    }
}

__attribute__((noinline)) static void h8e_construct(Hist8e *restrict s, const float *restrict obs, float rew) {
    const uint32_t O = s->O, D = s->D, F = s->F, K = H8E_K;
    const uint32_t percepts = s->percepts, ac = s->activeCount;
    float obsNormFloor = 1.0f / (float)(2u * percepts);
    uint32_t ageCap = s->stepCount < F ? s->stepCount : F;
    float stdObs[H8E_O];
    for (uint32_t o = 0u; o < O; o++) {
        float x = obs[o];
        if (isfinite(x)) {
            float om = s->obsMean[o];
            metaopt_arr(s->obsAlpha, s->obsBeta, s->obsH, s->obsGE, o, x - om, 1.0f, ageCap, s->metaEta, s->invFTS, s->betaLo, s->invAge);
            float rate = 1.0f / ((float)s->stepCount + 1.0f);
            if (s->obsAlpha[o] > rate) rate = s->obsAlpha[o];
            s->obsMean[o] = om + rate * (x - om);
            s->obsSM[o] += rate * (x * x - s->obsSM[o]);
        }
        float m = s->obsMean[o];
        float v = fmaxf(s->obsSM[o] - m * m, 0.0f);
        float st = (x - m) / sqrtf(v + obsNormFloor);
        stdObs[o] = st;
        if (isfinite(x)) {
            for (uint32_t mk = 1u; mk <= H8E_TL; mk++) {
                uint32_t slot = (mk - 1u) * O + o;
                float r = 1.0f / (float)(1u << mk);
                s->obsTimescale[slot] += r * (st - s->obsTimescale[slot]);
            }
        }
    }
    for (uint32_t k = 0u; k < K; k++) s->importance[k] = s->impStage[k];
    for (uint32_t j = 0u; j < K * D; j++) s->optCredit[j] = s->creditStage[j];

    const float *restrict prev = s->state + s->stateSlot * F;
    float *restrict curr = s->state + (1u - s->stateSlot) * F;
    uint32_t *restrict actC = s->actFeat + (1u - s->stateSlot) * ac;

    for (uint32_t i = 0u; i < percepts; i++) {
        float x;
        if (i < O) x = stdObs[i];
        else if (i < O + D) x = s->actionSignal[i - O];
        else if (i == O + D) x = rew;
        else if (i == O + D + 1u) x = 1.0f;
        else {
            uint32_t j = i - (O + D + 2u);
            uint32_t lvl = j / (O > 1u ? O : 1u);
            x = (lvl < H8E_TL) ? s->obsTimescale[lvl * O + (j - lvl * O)] : 0.0f;
        }
        if (!isfinite(x)) x = 0.0f;
        curr[i] = x;
        actC[i] = i;
        if (s->featAge[i] < 0xffffffffu) s->featAge[i]++;
    }

    uint32_t srcCnt = O + s->actDim + 1u;
    uint32_t traceSpan = H8E_TL * O;
    for (uint32_t ai = 0u; ai < percepts; ai++) {
        uint32_t si = ai % srcCnt, occ = ai / srcCnt;
        uint32_t tIdx = (si < O + s->actDim) ? si : (O + D);
        uint32_t t1 = 0u;
        if (occ == 0u) t1 = featureTile(curr[tIdx]);
        else if ((ai & 1u) == 0u) t1 = zoomedFeatureTile(curr[tIdx], occ);
        else {
            uint32_t chB = (si + occ) % (O > 1u ? O : 1u);
            t1 = jointFeatureTile(curr[tIdx], curr[chB], occ);
        }
        uint32_t t2 = zoomedFeatureTile(curr[tIdx], occ + 1u);
        for (uint32_t g = 0u; g < 2u; g++) {
            uint32_t gTile = (g == 0u) ? t1 : t2;
            uint32_t lo = percepts + (ai + g * percepts) * 7u;
            uint32_t win = lo + gTile;
            float winVal = 0.0f;
            for (uint32_t i = lo; i < lo + 7u; i++) {
                uint32_t kind = s->featKind[i] & 3u;
                float raw;
                if (kind == 3u) raw = traceSpan > 0u ? s->obsTimescale[s->featPA[i] % traceSpan] : 0.0f;
                else {
                    float a = prev[s->featPA[i] % F], b = prev[s->featPB[i] % F];
                    raw = (kind == 0u) ? (a * b) : (kind == 1u) ? ((a + b) * 0.7071067811865475f) : (a * (b - a));
                }
                uint32_t age = s->featAge[i];
                float invA = (age <= 512u) ? s->invAge[age] : (1.0f / ((float)age + 1.0f));
                float rate = fmaxf(invA, s->invFTS);
                s->featureMean[i] += rate * (raw - s->featureMean[i]);
                s->featureSM[i] += rate * (raw * raw - s->featureSM[i]);
                if (i == win) winVal = raw;
                curr[i] = 0.0f;
            }
            uint32_t wage = s->featAge[win];
            float var = fmaxf(s->featureSM[win] - s->featureMean[win] * s->featureMean[win], 0.0f);
            float invW = (wage <= 512u) ? s->invAge[wage] : (1.0f / ((float)wage + 1.0f));
            float ridge = fmaxf(invW, obsNormFloor);
            winVal = (winVal - s->featureMean[win]) / sqrtf(var + ridge);
            curr[win] = isfinite(winVal) ? winVal : 0.0f;
            actC[percepts + ai + g * percepts] = win;
            if (wage < 0xffffffffu) s->featAge[win] = wage + 1u;
        }
    }
}

__attribute__((noinline)) static void h8e_predict(Hist8e *restrict s, float rew) {
    const uint32_t D = s->D, PL = s->PL, F = s->F, K = H8E_K, ac = s->activeCount;
    const uint32_t rf = s->recFields;
    const float *restrict prev = s->state + s->stateSlot * F;
    const float *restrict curr = s->state + (1u - s->stateSlot) * F;
    const uint32_t *restrict actP = s->actFeat + s->stateSlot * ac;
    const uint32_t *restrict actC = s->actFeat + (1u - s->stateSlot) * ac;

    s->dirtyFlag = 0u;
    float vPrev = 0.0f, vCurr = 0.0f;
    float ovPE = 0.0f, ovCE = 0.0f, ovNE = 0.0f, mPE = 0.0f, mCE = 0.0f, mNE = 0.0f;
    float vDen = 1.0f, xNormSq = 0.0f;
    for (uint32_t a = 0u; a < ac; a++) {
        uint32_t ip = actP[a], ic = actC[a];
        float xp = prev[ip], xc = curr[ic];
        vPrev = fmaf(s->valueW[ip], xp, vPrev);
        vCurr = fmaf(s->valueW[ic], xc, vCurr);
        float ap = s->optValAlpha[ip], acp = s->optValAlpha[ic];
        ovPE = fmaf(ap * xp, xp, ovPE);
        ovCE = fmaf(ap * xp, curr[ip], ovCE);
        ovNE = fmaf(acp * xc, xc, ovNE);
        float am = s->modelAlpha[ip], amc = s->modelAlpha[ic];
        mPE = fmaf(am * xp, xp, mPE);
        mCE = fmaf(am * xp, curr[ip], mCE);
        mNE = fmaf(amc * xc, xc, mNE);
        vDen += s->valueAlpha[ip] * (xp * xp);
        xNormSq = fmaf(xp, xp, xNormSq);
    }
    s->valueScale = (isfinite(vDen) && vDen > 0.0f) ? (1.0f / vDen) : 0.0f;
    s->previousFeatureNormSq = xNormSq;
    s->stScr[1] = vCurr; s->stScr[8] = mPE; s->stScr[9] = mCE; s->stScr[10] = mNE;

    float gauge = s->rewardCenter;
    float avgOld = s->rho;
    float rewC = rew - avgOld;
    float delta = rewC + (vCurr - gauge) - (vPrev - gauge);
    if (!isfinite(delta)) delta = 0.0f;
    s->td = delta;
    float avgNew = avgOld + s->invFTS * delta;
    if (isfinite(avgNew)) s->rho = avgNew;
    float obsRew = isfinite(rew) ? rew : 0.0f;

    float ovP[H8E_K] = {0}, ovN[H8E_K] = {0}, ovAD[H8E_K] = {0};
    float rhA[H8E_K] = {0}, dhA[H8E_K] = {0}, nvA[H8E_K] = {0}, twNA[H8E_K] = {0};
    float pnvA[H8E_K] = {0}, pnvaA[H8E_K] = {0}, prhA[H8E_K] = {0}, pdhA[H8E_K] = {0}, twPA[H8E_K] = {0};
    float pLogit[H8E_PL][H8E_K];
    for (uint32_t j = 0u; j < PL; j++) for (uint32_t k = 0u; k < K; k++) pLogit[j][k] = 0.0f;

    uint32_t liveIdx[H8E_K], nLive = 0u, liveMask = 0u;
    for (uint32_t k = 0u; k < K; k++) {
        if (s->parked[k] == 0u) {
            liveIdx[nLive++] = k;
            liveMask |= (1u << (k >> 2u));
        }
    }
    for (uint32_t a = 0u; a < ac; a++) {
        uint32_t ip = actP[a], ic = actC[a];
        float xp = prev[ip], xc = curr[ic];
        if (xp != 0.0f) {
            const float *restrict bP = s->rec + ip * rf * K;
            if (nLive <= 8u) {
                for (uint32_t li = 0u; li < nLive; li++) {
                    uint32_t k = liveIdx[li];
                    ovP[k] += bP[0u * K + k] * xp;
                    ovAD[k] += bP[1u * K + k] * xp;
                    prhA[k] += bP[2u * K + k] * xp;
                    pdhA[k] += bP[3u * K + k] * xp;
                    pnvA[k] += bP[4u * K + k] * xp;
                    pnvaA[k] += bP[5u * K + k] * xp;
                    twPA[k] += bP[6u * K + k] * xp;
                }
            } else {
                float4u xp4 = xp;
                for (uint32_t kb = 0u; kb < 8u; kb++) {
                    if (!((liveMask >> kb) & 1u)) continue;
                    uint32_t k = kb * 4u;
                    *(float4u *)(ovP + k) += *(const float4u *)(bP + 0u * K + k) * xp4;
                    *(float4u *)(ovAD + k) += *(const float4u *)(bP + 1u * K + k) * xp4;
                    *(float4u *)(prhA + k) += *(const float4u *)(bP + 2u * K + k) * xp4;
                    *(float4u *)(pdhA + k) += *(const float4u *)(bP + 3u * K + k) * xp4;
                    *(float4u *)(pnvA + k) += *(const float4u *)(bP + 4u * K + k) * xp4;
                    *(float4u *)(pnvaA + k) += *(const float4u *)(bP + 5u * K + k) * xp4;
                    *(float4u *)(twPA + k) += *(const float4u *)(bP + 6u * K + k) * xp4;
                }
            }
        }
        if (xc != 0.0f) {
            const float *restrict bC = s->rec + ic * rf * K;
            if (nLive <= 8u) {
                for (uint32_t li = 0u; li < nLive; li++) {
                    uint32_t k = liveIdx[li];
                    ovN[k] += bC[0u * K + k] * xc;
                    rhA[k] += bC[2u * K + k] * xc;
                    dhA[k] += bC[3u * K + k] * xc;
                    nvA[k] += bC[4u * K + k] * xc;
                    twNA[k] += bC[6u * K + k] * xc;
                    for (uint32_t j = 0u; j < PL; j++) {
                        pLogit[j][k] += bC[(7u + j) * K + k] * xc;
                    }
                }
            } else {
                float4u xc4 = xc;
                for (uint32_t kb = 0u; kb < 8u; kb++) {
                    if (!((liveMask >> kb) & 1u)) continue;
                    uint32_t k = kb * 4u;
                    *(float4u *)(ovN + k) += *(const float4u *)(bC + 0u * K + k) * xc4;
                    *(float4u *)(rhA + k) += *(const float4u *)(bC + 2u * K + k) * xc4;
                    *(float4u *)(dhA + k) += *(const float4u *)(bC + 3u * K + k) * xc4;
                    *(float4u *)(nvA + k) += *(const float4u *)(bC + 4u * K + k) * xc4;
                    *(float4u *)(twNA + k) += *(const float4u *)(bC + 6u * K + k) * xc4;
                }
                for (uint32_t j = 0u; j < PL; j++) {
                    const float *restrict prC = bC + (7u + j) * K;
                    for (uint32_t kb = 0u; kb < 8u; kb++) {
                        if (!((liveMask >> kb) & 1u)) continue;
                        uint32_t k = kb * 4u;
                        *(float4u *)(pLogit[j] + k) += *(const float4u *)(prC + k) * xc4;
                    }
                }
            }
        }
    }
    for (uint32_t k = 0u; k < K; k++) {
        s->prhStash[k] = prhA[k];
        s->pdhStash[k] = pdhA[k];
        s->pnvStash[k] = pnvA[k];
        s->pnvaStash[k] = pnvaA[k];
        s->twpStash[k] = twPA[k];
    }

    float gaugeRate = track_rate(s->stepCount, F);
    s->rewardCenter = keepFinite(s->rewardCenter, s->rewardCenter + gaugeRate * (vCurr - s->rewardCenter));

    uint32_t prevSel = s->selectedOption % K;
    float contArr[H8E_K];
    for (uint32_t k = 0u; k < K; k++) {
        if (s->parked[k] != 0u) {
            s->continuation[k] = 0.0f; s->optTd[k] = 0.0f; s->actorAdv[k] = 0.0f;
            s->keyboard[k] = 0.0f; contArr[k] = 0.0f;
            continue;
        }
        for (uint32_t j = 0u; j < PL; j++) s->optLogit[k * D + j] = pLogit[j][k];
        uint32_t feat = s->optFeature[k] % F;
        float sb = s->bonusW[feat] - s->valueW[feat];
        if (!isfinite(sb) || sb < 0.0f) sb = 0.0f;
        float stopVal = (vCurr - gauge) + (1.0f + sb) * curr[feat];
        uint32_t subFin = isfinite(ovP[k]) && isfinite(ovN[k]) && isfinite(stopVal);
        float st = (isfinite(ovN[k]) && isfinite(stopVal) && stopVal >= ovN[k]) ? 1.0f : 0.0f;
        if (k == 0u) st = 0.0f;
        float cont = 1.0f - st;
        s->continuation[k] = cont; contArr[k] = cont;
        if (st > 0.0f) s->lastStopAge[k] = 0u;
        float oar = s->optRho[k];
        float otd = subFin ? (rewC - oar + cont * ovN[k] + st * stopVal - ovP[k]) : 0.0f;
        if (!isfinite(otd)) otd = 0.0f;
        if (k == 0u) otd = delta - oar;
        s->optTd[k] = otd;
        s->actorAdv[k] = otd;
        s->optRho[k] = keepFinite(oar, oar + s->invFTS * otd);
        float imp = s->importance[k];
        s->optFit[k] = keepFinite(s->optFit[k], s->optFit[k] + s->invFTS * imp * (obsRew - s->optFit[k]));
        float be = ovPE - 2.0f * cont * ovCE + cont * cont * ovNE;
        float den = fmaf(imp, be, 1.0f);
        s->optValScale[k] = (isfinite(den) && den > 0.0f) ? (1.0f / den) : 0.0f;
        s->optValDot[k] = isfinite(ovAD[k]) ? ovAD[k] : 0.0f;
        float aden = fmaf(imp, ovPE, 1.0f);
        s->optValAuxScale[k] = (isfinite(aden) && aden > 0.0f) ? (1.0f / aden) : 0.0f;
        s->predRew[k] = rhA[k];
        s->predDur[k] = dhA[k];
        s->predNext[k] = nvA[k];
        float twd = fabsf(nvA[k] - twNA[k]);
        s->twinDis[k] = isfinite(twd) ? twd : 0.0f;
    }

    uint32_t continuing = (prevSel != 0u) && (contArr[prevSel] > 0.0f);
    uint32_t selected = continuing ? prevSel : 0u;
    uint32_t hasKb = 0u;
    for (uint32_t k = 0u; k < K; k++) if (s->keyboard[k] > 0.0f) { hasKb = 1u; break; }
    if ((!continuing && prevSel != 0u) || !hasKb) {
        float bestSc = -FLT_MAX; uint32_t probe = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            float ps = s->twinDis[k] * decode_duration(s->predDur[k]);
            if (isfinite(ps) && ps > bestSc) { bestSc = ps; probe = k; }
        }
        if (bestSc == -FLT_MAX) probe = 0u;
        for (uint32_t k = 0u; k < K; k++) s->keyboard[k] = (k == probe) ? 1.0f : 0.0f;
    }
    s->selectedOption = selected;
    s->rewBuf = rew;
}

__attribute__((noinline)) static void h8e_promote_cold(
    Hist8e *restrict s, uint32_t repKind, uint32_t worst, uint32_t repK, uint32_t repBirth
) {
    const uint32_t D = s->D, PL = s->PL, F = s->F, K = H8E_K, ac = s->activeCount;
    const uint32_t rf = s->recFields;
    s->dirtyFlag = 1u;
    s->parked[repK] = 0u;
    float pScale = 1.0f / (float)(D > 1u ? D : 1u) / sqrtf((float)ac);
    for (uint32_t i = 0u; i < F; i++) {
        for (uint32_t fld = 0u; fld < 6u; fld++) rec_ptr(s, i, fld)[repK] = 0.0f;
        for (uint32_t d = 0u; d < PL; d++) {
            uint32_t h = (i * 2654435761u) ^ (d * 40503u) ^ (repK * 2246822519u) ^ (repBirth * 3266489917u) ^ s->stepCount;
            h ^= h >> 13u; h *= 2654435761u; h ^= h >> 16u;
            float n = (float)(h & 0xffffu) / 32768.0f - 1.0f;
            rec_ptr(s, i, 7u + d)[repK] = rec_ptr(s, i, 7u + d)[0u] + n * pScale;
        }
    }
    if (repKind == 1u) {
        for (uint32_t fld = 0u; fld < rf; fld++) {
            float *r = rec_ptr(s, worst, fld);
            for (uint32_t ok = 0u; ok < K; ok++) r[ok] = 0.0f;
        }
    }
    uint32_t ofi = (repKind == 1u) ? worst : (s->optFeature[repK] % F);
    rec_ptr(s, ofi, 0u)[repK] = s->invSqrtF;
}

__attribute__((noinline)) static void h8e_replace(Hist8e *restrict s) {
    const uint32_t F = s->F, K = H8E_K, percepts = s->percepts, ac = s->activeCount;
    const float *restrict curr = s->state + (1u - s->stateSlot) * F;

    uint32_t eligible = 0u, worst = percepts, haveWorst = 0u, worstAge = 0u;
    float worstUtil = 0.0f, worstRed = 0.0f, worstDown = 0.0f;
    float sumUtil = 0.0f, sumRed = 0.0f, sumDown = 0.0f;
    for (uint32_t i = percepts; i < F; i++) {
        const float *e = s->replaceScore + i * 4u;
        if (e[3] <= 0.0f) continue;
        eligible++;
        sumUtil += e[0]; sumRed += e[1]; sumDown += e[2];
        uint32_t age = s->featAge[i];
        uint32_t w = !haveWorst || e[2] < worstDown || (e[2] == worstDown && e[0] < worstUtil)
            || (e[2] == worstDown && e[0] == worstUtil && e[1] > worstRed)
            || (e[2] == worstDown && e[0] == worstUtil && e[1] == worstRed && age > worstAge);
        if (w) { haveWorst = 1u; worst = i; worstAge = age; worstUtil = e[0]; worstRed = e[1]; worstDown = e[2]; }
    }
    for (uint32_t k = 0u; k < K; k++) {
        if (s->optAge[k] < 0xffffffffu) s->optAge[k]++;
        if (s->lastStopAge[k] < 0xffffffffu) s->lastStopAge[k]++;
    }
    uint32_t staleLimit = F * K;
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        uint32_t found = 0u;
        for (uint32_t k2 = 1u; k2 < K; k2++) {
            if (s->lastStopAge[k2] < staleLimit) continue;
            if ((pass == 0u && s->parked[k2] != 0u) || (pass == 1u && s->parked[k2] == 0u)) {
                for (uint32_t i = 0u; i < F; i++) {
                    for (uint32_t fld = 0u; fld < 6u; fld++) rec_ptr(s, i, fld)[k2] = 0.0f;
                }
                s->dirtyFlag = 1u;
                s->optAge[k2] = 0u; s->lastStopAge[k2] = 0u;
                s->optUtil[k2] = (float)F; s->actorAdv[k2] = 0.0f;
                s->optRho[k2] = 0.0f; s->optModelRho[k2] = 0.0f; s->parked[k2] = 0u;
                rec_ptr(s, s->optFeature[k2] % F, 0u)[k2] = s->invSqrtF;
                found = 1u; break;
            }
        }
        if (found) break;
    }

    uint32_t bestNur = 0xffffffffu; float bestNB = -FLT_MAX;
    for (uint32_t n = 0u; n < F; n++) {
        if (s->nurScore[n] > bestNB) { bestNB = s->nurScore[n]; bestNur = n; }
    }
    float invEl = 1.0f / (float)(eligible > 1u ? eligible : 1u);
    uint32_t sr = (eligible > 1u) && (worstDown <= sumDown * invEl)
        && ((worstUtil < sumUtil * invEl) || (worstRed > sumRed * invEl));
    uint32_t repKind = 0u, repK = 0u, repBirth = 0u;
    if (sr && worst < F && bestNur != 0xffffffffu && bestNB > worstUtil + worstDown) {
        uint32_t spa = 0u, spb = F > 1u ? 1u : 0u;
        float bA = -FLT_MAX, bB = -FLT_MAX;
        for (uint32_t i = 0u; i < F; i++) {
            if (i == worst) continue;
            float u = isfinite(s->featureUtility[i]) ? s->featureUtility[i] : -FLT_MAX;
            if (u > bA) { bA = u; spa = i; }
        }
        for (uint32_t i = 0u; i < F; i++) {
            if (i == worst || i == spa) continue;
            float u = s->featureUtility[i] / (1.0f + fabsf(curr[i] * curr[spa]));
            if (!isfinite(u)) u = -FLT_MAX;
            if (u > bB) { bB = u; spb = i; }
        }
        uint32_t trk = 0xffffffffu, ld = 1u; float ldm = FLT_MAX;
        for (uint32_t ok = 1u; ok < K; ok++) {
            float u = s->optUtil[ok] + s->optPrio[ok];
            if (!isfinite(u)) u = FLT_MAX;
            if (s->optFeature[ok] == worst && trk == 0xffffffffu) trk = ok;
            if (u < ldm) { ldm = u; ld = ok; }
        }
        repK = (trk != 0xffffffffu) ? trk : ld;
        repBirth = s->featBirth[worst] + 1u;
        s->featBirth[worst] = repBirth;
        s->featPA[worst] = s->nurPA[bestNur] % F;
        s->featPB[worst] = s->nurPB[bestNur] % F;
        s->featKind[worst] = s->nurKind[bestNur] & 3u;
        s->featAge[worst] = s->nurAge[bestNur];
        s->featureMean[worst] = s->nurStats[bestNur * 4u];
        s->featureSM[worst] = s->nurStats[bestNur * 4u + 1u];
        s->featureUtility[worst] = s->nurStats[bestNur * 4u + 2u];
        s->valueW[worst] = 0.0f; s->bonusW[worst] = 0.0f;
        s->nurPA[bestNur] = spa; s->nurPB[bestNur] = spb;
        s->nurKind[bestNur] = (s->nurKind[bestNur] + 1u) & 3u; s->nurAge[bestNur] = 0u;
        for (uint32_t q = 0u; q < 4u; q++) s->nurStats[bestNur * 4u + q] = 0.0f;
        s->nurScore[bestNur] = -FLT_MAX;
        float iStep = 1.0f / (float)ac, lStep = oak_log(iStep);
        s->valueAlpha[worst] = iStep; s->valueBeta[worst] = lStep; s->valueH[worst] = 0.0f; s->valueGE[worst] = 0.0f;
        s->optValAlpha[worst] = iStep; s->optValBeta[worst] = lStep; s->optValH[worst] = 0.0f; s->optValGE[worst] = 0.0f;
        s->modelAlpha[worst] = iStep; s->modelBeta[worst] = lStep; s->modelH[worst] = 0.0f; s->modelGE[worst] = 0.0f;
        s->optAge[repK] = 0u; s->optFeature[repK] = worst; s->optUtil[repK] = (float)F;
        s->actorAdv[repK] = 0.0f; s->optRho[repK] = 0.0f; s->optModelRho[repK] = 0.0f; s->optFit[repK] = 0.0f; s->lastStopAge[repK] = 0u;
        repKind = 1u;
    } else if ((s->stepCount % K) == 0u) {
        float fm = 0.0f;
        for (uint32_t k2 = 0u; k2 < K; k2++) fm += s->optFit[k2];
        fm *= s->invK;
        uint32_t rk = 0u; float wf = FLT_MAX;
        for (uint32_t k2 = 1u; k2 < K; k2++) {
            if (s->optAge[k2] < F) continue;
            if (s->optFit[k2] < wf) { wf = s->optFit[k2]; rk = k2; }
        }
        if (rk != 0u && wf < 0.0f && wf < fm) {
            s->optAge[rk] = 0u; s->lastStopAge[rk] = 0u;
            s->optFit[rk] = 0.0f; s->optRho[rk] = 0.0f; s->optModelRho[rk] = 0.0f; s->actorAdv[rk] = 0.0f;
            repKind = 2u; repK = rk; repBirth = s->stepCount;
        }
    }
    s->stateSlot = 1u - s->stateSlot;
    s->stepCount += 1u;
    if (repKind != 0u) h8e_promote_cold(s, repKind, worst, repK, repBirth);
}

__attribute__((noinline)) static void h8e_emit_sample(Hist8e *restrict s, uint32_t step, float *restrict ctrl) {
    const uint32_t D = s->D, PL = s->PL, F = s->F, K = H8E_K, ac = s->activeCount;
    if (s->dirtyFlag) {
        const float *restrict eCurr = s->state + s->stateSlot * F;
        const uint32_t *restrict eAct = s->actFeat + s->stateSlot * ac;
        float lgt[H8E_PL][H8E_K];
        for (uint32_t j = 0u; j < PL; j++) for (uint32_t k = 0u; k < K; k++) lgt[j][k] = 0.0f;
        uint32_t liveIdx[H8E_K], nLive = 0u, liveMask = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            if (s->parked[k] == 0u) {
                liveIdx[nLive++] = k;
                liveMask |= (1u << (k >> 2u));
            }
        }
        for (uint32_t a = 0u; a < ac; a++) {
            uint32_t i = eAct[a];
            float xc = eCurr[i];
            if (xc == 0.0f) continue;
            const float *restrict base = s->rec + i * s->recFields * K;
            if (nLive <= 8u) {
                for (uint32_t li = 0u; li < nLive; li++) {
                    uint32_t k = liveIdx[li];
                    for (uint32_t j = 0u; j < PL; j++) {
                        lgt[j][k] += base[(7u + j) * K + k] * xc;
                    }
                }
            } else {
                float4u x4 = xc;
                for (uint32_t j = 0u; j < PL; j++) {
                    const float *restrict r = base + (7u + j) * K;
                    for (uint32_t kb = 0u; kb < 8u; kb++) {
                        if (!((liveMask >> kb) & 1u)) continue;
                        uint32_t k = kb * 4u;
                        *(float4u *)(lgt[j] + k) += *(const float4u *)(r + k) * x4;
                    }
                }
            }
        }
        for (uint32_t li = 0u; li < nLive; li++) {
            uint32_t k = liveIdx[li];
            for (uint32_t j = 0u; j < PL; j++) s->optLogit[k * D + j] = lgt[j][k];
        }
    }
    for (uint32_t k = 0u; k < K; k++) {
        if (s->parked[k] != 0u) {
            for (uint32_t j = 0u; j < s->actDim; j++) {
                s->optPolMean[k * D + j] = 0.0f;
                s->optLogit[k * D + j] = 0.0f;
            }
            continue;
        }
        for (uint32_t j = 0u; j < PL; j++) {
            float lg = s->optLogit[k * D + j];
            float am = oak_tanh(lg);
            if (!isfinite(am)) am = s->optPolMean[k * D + j];
            s->optPolMean[k * D + j] = am;
        }
    }
    uint32_t selected = s->selectedOption % K;
    for (uint32_t d = 0u; d < PL; d++) {
        float bMean = 0.0f, kNorm = 0.0f, sMean = 0.0f, bLogit = 0.0f, sLogit = 0.0f;
        for (uint32_t ok = 0u; ok < K; ok++) {
            float om = safe_f(s->optPolMean[ok * D + d]);
            float ol = safe_f(s->optLogit[ok * D + d]);
            if (ok == selected) { sMean = om; sLogit = ol; }
            float w = s->keyboard[ok];
            bMean = fmaf(w, om, bMean);
            bLogit = fmaf(w, ol, bLogit);
            kNorm += fabsf(w);
        }
        float m0 = s->optPolMean[d], l0 = s->optLogit[d];
        if (isfinite(m0)) { bMean += m0; kNorm += 1.0f; }
        if (isfinite(l0)) bLogit += l0;
        s->policyMean[d] = (kNorm > 0.0f) ? (bMean / kNorm) : sMean;
        s->policyMeanRaw[d] = (kNorm > 0.0f) ? (bLogit / kNorm) : sLogit;
    }

    uint32_t actDim = s->actDim;
    if (s->isBox) {
        float smp[H8E_PL];
        for (uint32_t d = 0u; d < actDim; d += 2u) {
            u4 rv = philox4x32(s->rngSeed, 2u, step, d >> 2u, 0u, 0u);
            uint32_t w0 = ((d >> 1u) & 1u) ? rv.z : rv.x;
            uint32_t w1 = ((d >> 1u) & 1u) ? rv.w : rv.y;
            float u1 = fmaxf(u01(w0), 1e-7f), u2 = u01(w1);
            float rad = sqrtf(-2.0f * oak_log(u1)), s0, c0;
            oak_sincos(2.0f * OAK_PI * u2, &s0, &c0);
            float z[2] = { rad * c0, rad * s0 };
            for (uint32_t q = 0u; q < 2u && d + q < actDim; q++) {
                uint32_t dd = d + q;
                float mu = safe_f(s->policyMean[dd]);
                float sp = safe_f(mu + s->sampleSigma * z[q]);
                float cl = sp < -1.0f ? -1.0f : (sp > 1.0f ? 1.0f : sp);
                ctrl[dd] = cl;
                s->actionSignal[dd] = cl;
                smp[dd] = sp;
            }
        }
        for (uint32_t k = 0u; k < K; k++) {
            float logI = 0.0f;
            for (uint32_t d = 0u; d < actDim; d++) {
                float om = safe_f(s->optPolMean[k * D + d]);
                s->creditStage[k * D + d] = (smp[d] - om) * (1.0f - om * om);
                float dB = smp[d] - safe_f(s->policyMean[d]);
                float dO = smp[d] - om;
                logI += dB * dB - dO * dO;
            }
            float ratio = oak_exp(logI * s->invTwoSigmaSq);
            s->impStage[k] = isfinite(ratio) ? (ratio > (float)K ? (float)K : ratio) : 0.0f;
        }
    } else {
        u4 rw0 = philox4x32(s->rngSeed, 2u, step, 0u, 0u, 0u);
        u4 rw1 = philox4x32(s->rngSeed, 2u, step, 1u, 0u, 0u);
        uint32_t words[8] = { rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y, rw1.z, rw1.w };
        float maxB = -FLT_MAX;
        for (uint32_t d = 0u; d < actDim; d++) {
            float m = safe_f(s->policyMeanRaw[d]);
            if (m > maxB) maxB = m;
        }
        float sumB = 0.0f, piB[H8E_PL];
        for (uint32_t d = 0u; d < actDim; d++) {
            piB[d] = oak_exp(safe_f(s->policyMeanRaw[d]) - maxB);
            sumB += piB[d];
        }
        uint32_t sampled = 0u; float bestG = -FLT_MAX;
        for (uint32_t d = 0u; d < actDim; d++) {
            float m = safe_f(s->policyMeanRaw[d]);
            float u = u01(words[d & 7u]);
            if (u < 1e-7f) u = 1e-7f;
            if (u > 0x1.fffffep-1f) u = 0x1.fffffep-1f;
            float g = m - oak_log(-oak_log(u));
            if (g > bestG) { bestG = g; sampled = d; }
        }
        ctrl[0] = (float)sampled;
        for (uint32_t d = 1u; d < actDim; d++) ctrl[d] = 0.0f;
        float behActP = piB[sampled] / fmaxf(sumB, FLT_MIN);
        for (uint32_t d = 0u; d < actDim; d++) {
            s->actionSignal[d] = ((d == sampled) ? 1.0f : 0.0f) - piB[d] / fmaxf(sumB, FLT_MIN);
        }
        for (uint32_t k = 0u; k < K; k++) {
            float maxO = -FLT_MAX;
            for (uint32_t d = 0u; d < actDim; d++) {
                float om = safe_f(s->optLogit[k * D + d]);
                if (om > maxO) maxO = om;
            }
            float sumO = 0.0f, piO[H8E_PL];
            for (uint32_t d = 0u; d < actDim; d++) {
                piO[d] = oak_exp(safe_f(s->optLogit[k * D + d]) - maxO);
                sumO += piO[d];
            }
            float invO = 1.0f / fmaxf(sumO, FLT_MIN);
            for (uint32_t d = 0u; d < actDim; d++) {
                s->creditStage[k * D + d] = ((d == sampled) ? 1.0f : 0.0f) - piO[d] * invO;
            }
            float ratio = (piO[sampled] * invO) / fmaxf(behActP, 1e-12f);
            s->impStage[k] = isfinite(ratio) ? (ratio > (float)K ? (float)K : ratio) : 0.0f;
        }
    }
}

__attribute__((noinline)) static void h8e_plan_learn(Hist8e *restrict s) {
    const uint32_t D = s->D, PL = s->PL, F = s->F, K = H8E_K, ac = s->activeCount;
    const uint32_t percepts = s->percepts, rf = s->recFields;
    uint32_t pSlot = 1u - s->stateSlot;
    const uint32_t *restrict pAct = s->actFeat + pSlot * ac;
    const uint32_t *restrict cAct = s->actFeat + (1u - pSlot) * ac;
    const float *restrict pSt = s->state + pSlot * F;
    const float *restrict cSt = s->state + (1u - pSlot) * F;

    uint32_t liveIdx[H8E_K], nLive = 0u, liveMask = 0u;
    for (uint32_t k = 0u; k < K; k++) {
        if (s->parked[k] == 0u) {
            liveIdx[nLive++] = k;
            liveMask |= (1u << (k >> 2u));
        }
    }
    if (s->dirtyFlag) {
        for (uint32_t k = 0u; k < K; k++) {
            s->prhStash[k] = 0.0f; s->pdhStash[k] = 0.0f;
            s->pnvStash[k] = 0.0f; s->pnvaStash[k] = 0.0f; s->twpStash[k] = 0.0f;
        }
        for (uint32_t a = 0u; a < ac; a++) {
            uint32_t ip = pAct[a];
            float xp = pSt[ip];
            if (xp == 0.0f) continue;
            const float *restrict bp = s->rec + ip * rf * K;
            if (nLive <= 8u) {
                for (uint32_t li = 0u; li < nLive; li++) {
                    uint32_t k = liveIdx[li];
                    s->prhStash[k] += bp[2u * K + k] * xp;
                    s->pdhStash[k] += bp[3u * K + k] * xp;
                    s->pnvStash[k] += bp[4u * K + k] * xp;
                    s->pnvaStash[k] += bp[5u * K + k] * xp;
                    s->twpStash[k] += bp[6u * K + k] * xp;
                }
            } else {
                float4u xp4 = xp;
                for (uint32_t kb = 0u; kb < 8u; kb++) {
                    if (!((liveMask >> kb) & 1u)) continue;
                    uint32_t k = kb * 4u;
                    *(float4u *)(s->prhStash + k) += *(const float4u *)(bp + 2u * K + k) * xp4;
                    *(float4u *)(s->pdhStash + k) += *(const float4u *)(bp + 3u * K + k) * xp4;
                    *(float4u *)(s->pnvStash + k) += *(const float4u *)(bp + 4u * K + k) * xp4;
                    *(float4u *)(s->pnvaStash + k) += *(const float4u *)(bp + 5u * K + k) * xp4;
                    *(float4u *)(s->twpStash + k) += *(const float4u *)(bp + 6u * K + k) * xp4;
                }
            }
        }
    }
    float mE1 = isfinite(s->stScr[8]) && s->stScr[8] > 0.0f ? s->stScr[8] : 0.0f;
    float mE2 = s->stScr[9], mE3 = s->stScr[10];
    for (uint32_t k = 0u; k < K; k++) {
        if (s->parked[k] != 0u) {
            s->optRewTd[k] = 0.0f; s->optDurTd[k] = 0.0f; s->optNextTd[k] = 0.0f;
            s->optNextDot[k] = 0.0f; s->optNextScale[k] = 0.0f; s->optNextAuxScale[k] = 0.0f;
            s->optPrio[k] = 0.0f;
            continue;
        }
        float cont = s->continuation[k];
        float bn = mE1 - 2.0f * cont * mE2 + cont * cont * mE3;
        if (!isfinite(bn) || bn < 0.0f) bn = 0.0f;
        float maro = isfinite(s->optModelRho[k]) ? s->optModelRho[k] : 0.0f;
        float imp = s->importance[k];
        float rTd = (k == 0u) ? 0.0f : ((s->rewBuf - maro) + cont * s->predRew[k] - s->prhStash[k]);
        if (isfinite(s->rewBuf)) s->optModelRho[k] = maro + track_rate(s->stepCount, F) * imp * (s->rewBuf - maro);
        float dTd = (k == 0u) ? 0.0f : (1.0f + cont * s->predDur[k] - s->pdhStash[k]);
        float nTd = cont * s->predNext[k] + (1.0f - cont) * s->stScr[1] - s->pnvStash[k];
        uint32_t mfin = isfinite(rTd) && isfinite(dTd) && isfinite(s->predDur[k]) && isfinite(nTd);
        s->optRewTd[k] = isfinite(rTd) ? rTd : 0.0f;
        s->optDurTd[k] = isfinite(dTd) ? dTd : 0.0f;
        s->optNextTd[k] = isfinite(nTd) ? nTd : 0.0f;
        s->optNextDot[k] = isfinite(s->pnvaStash[k]) ? s->pnvaStash[k] : 0.0f;
        float sd1 = fmaf(imp, bn, 1.0f), ad1 = fmaf(imp, mE1, 1.0f);
        s->optNextScale[k] = (isfinite(sd1) && sd1 > 0.0f) ? (1.0f / sd1) : 0.0f;
        s->optNextAuxScale[k] = (isfinite(ad1) && ad1 > 0.0f) ? (1.0f / ad1) : 0.0f;
        float me = s->optNextTd[k] * s->optNextTd[k] + s->optRewTd[k] * s->optRewTd[k];
        if (mfin && isfinite(me)) s->optPrio[k] = sqrtf(fmaxf(me, 0.0f));
        else { float db = fabsf(s->optPrio[k]); s->optPrio[k] = -(db > 0.0f ? db : 1.0f); }

        float adv = isfinite(s->actorAdv[k]) ? s->actorAdv[k] : 0.0f;
        metaopt_arr(s->actorAlpha, s->actorBeta, s->actorH, s->actorGE, k, adv, 1.0f, s->optAge[k], s->metaEta, s->invFTS, s->betaLo, s->invAge);
        float aAl = s->actorAlpha[k] / s->actorAlphaDenom;
        for (uint32_t d = 0u; d < PL; d++) {
            float gs = imp * s->optCredit[k * D + d];
            float pd = 1.0f + aAl * adv * adv * gs * gs * s->previousFeatureNormSq;
            float sc = (isfinite(pd) && pd > 0.0f) ? (1.0f / pd) : 0.0f;
            float c = aAl * adv * gs * sc;
            s->optPolCoef[k * PL + d] = isfinite(c) ? c : 0.0f;
        }
    }

    float4u live4[8], imp4[8], cont4[8], ovd4[8], ovs4[8], otd4[8], oad4[8], oas4[8];
    float4u nvd4[8], nvs4[8], ntd4[8], nad4[8], nas4[8], rtd4[8], dtd4[8], twP4[8], twR4[8], pCoef4[H8E_PL][8];
    for (uint32_t kb = 0u; kb < 8u; kb++) {
        uint32_t k = kb * 4u;
        lane4u lm = (lane4u)(*(const lane4u *)(s->parked + k) == 0u);
        live4[kb] = (float4u)lm;
        imp4[kb] = *(const float4u *)(s->importance + k);
        cont4[kb] = *(const float4u *)(s->continuation + k);
        ovd4[kb] = *(const float4u *)(s->optValDot + k);
        ovs4[kb] = *(const float4u *)(s->optValScale + k);
        otd4[kb] = *(const float4u *)(s->optTd + k);
        oad4[kb] = otd4[kb] - ovd4[kb];
        oas4[kb] = *(const float4u *)(s->optValAuxScale + k);
        nvd4[kb] = *(const float4u *)(s->optNextDot + k);
        nvs4[kb] = *(const float4u *)(s->optNextScale + k);
        ntd4[kb] = *(const float4u *)(s->optNextTd + k);
        nad4[kb] = ntd4[kb] - nvd4[kb];
        nas4[kb] = *(const float4u *)(s->optNextAuxScale + k);
        rtd4[kb] = *(const float4u *)(s->optRewTd + k);
        dtd4[kb] = *(const float4u *)(s->optDurTd + k);
        twP4[kb] = *(const float4u *)(s->twpStash + k);
        twR4[kb] = rtd4[kb] - twP4[kb];
        for (uint32_t j = 0u; j < PL; j++) {
            float4u pc;
            for (uint32_t q = 0u; q < 4u; q++) pc[q] = s->optPolCoef[(k + q) * PL + j];
            pCoef4[j][kb] = pc;
        }
    }
    float4u zero4 = 0.0f;
    for (uint32_t a = 0u; a < ac; a++) {
        uint32_t i = pAct[a];
        float xp = pSt[i], xc = cSt[i];
        if (xp == 0.0f && xc == 0.0f) continue;
        float *restrict base = s->rec + i * rf * K;
        if (nLive <= 8u) {
            float aP = s->optValAlpha[i], aM = s->modelAlpha[i];
            for (uint32_t li = 0u; li < nLive; li++) {
                uint32_t k = liveIdx[li];
                float ct = s->continuation[k], im = s->importance[k];
                uint32_t pos = ct > 0.0f;
                float diffX = xp - ct * xc;
                if (xp != 0.0f) {
                    for (uint32_t j = 0u; j < PL; j++) {
                        float *pr = base + (7u + j) * K + k;
                        *pr = keepFinite(*pr, *pr + s->optPolCoef[k * PL + j] * xp);
                    }
                }
                float ovd = s->optValDot[k], otd = s->optTd[k], ovs = s->optValScale[k], oas = s->optValAuxScale[k];
                float ovg = pos ? (ovd * diffX) : (otd * xp);
                float aPi = aP * im;
                if (k != 0u) {
                    base[0u * K + k] = keepFinite(base[0u * K + k], base[0u * K + k] + aPi * ovg * ovs);
                    if (xp != 0.0f) {
                        base[1u * K + k] = keepFinite(base[1u * K + k], base[1u * K + k] + aPi * (otd - ovd) * xp * oas);
                    }
                }
                float nvd = s->optNextDot[k], ntd = s->optNextTd[k], nvs = s->optNextScale[k], nas = s->optNextAuxScale[k];
                float rtd = s->optRewTd[k], dtd = s->optDurTd[k], twP = s->twpStash[k];
                float nvg = pos ? (nvd * diffX) : (ntd * xp);
                float rmg = pos ? (twP * diffX) : (rtd * xp);
                float aMi = aM * im;
                base[4u * K + k] = keepFinite(base[4u * K + k], base[4u * K + k] + aMi * nvg * nvs);
                base[2u * K + k] = keepFinite(base[2u * K + k], base[2u * K + k] + aMi * rmg * nvs);
                if (xp != 0.0f) {
                    base[5u * K + k] = keepFinite(base[5u * K + k], base[5u * K + k] + aMi * (ntd - nvd) * xp * nas);
                    base[3u * K + k] = keepFinite(base[3u * K + k], base[3u * K + k] + aMi * dtd * xp * nvs * 0.05f);
                    base[6u * K + k] = keepFinite(base[6u * K + k], base[6u * K + k] + aMi * (rtd - twP) * xp * nas);
                }
            }
        } else {
            float4u xp4 = xp, xc4 = xc, aP4 = s->optValAlpha[i], aM4 = s->modelAlpha[i];
            for (uint32_t kb = 0u; kb < 8u; kb++) {
                if (!((liveMask >> kb) & 1u)) continue;
                uint32_t k = kb * 4u;
                lane4u liveM = (lane4u)live4[kb];
                lane4u posC = (lane4u)(cont4[kb] > zero4);
                float4u diffX = xp4 - cont4[kb] * xc4;
                if (xp != 0.0f) {
                    for (uint32_t j = 0u; j < PL; j++) {
                        float *pr = base + (7u + j) * K + k;
                        float4u w = *(const float4u *)pr;
                        float4u wn = keepFinite4(w, w + pCoef4[j][kb] * xp4);
                        *(float4u *)pr = (float4u)(((lane4u)wn & liveM) | ((lane4u)w & ~liveM));
                    }
                }
                float4u aPi4 = aP4 * imp4[kb];
                {
                    float4u ovg = (float4u)((((lane4u)(ovd4[kb] * diffX)) & posC) | (((lane4u)(otd4[kb] * xp4)) & ~posC));
                    float *rv = base + 0u * K + k, *ra = base + 1u * K + k;
                    float4u wv = *(const float4u *)rv;
                    float4u wvn = keepFinite4(wv, wv + aPi4 * ovg * ovs4[kb]);
                    if (kb == 0u) wvn[0] = wv[0];
                    *(float4u *)rv = (float4u)(((lane4u)wvn & liveM) | ((lane4u)wv & ~liveM));
                    if (xp != 0.0f) {
                        float4u wa = *(const float4u *)ra;
                        float4u wan = keepFinite4(wa, wa + aPi4 * oad4[kb] * xp4 * oas4[kb]);
                        if (kb == 0u) wan[0] = wa[0];
                        *(float4u *)ra = (float4u)(((lane4u)wan & liveM) | ((lane4u)wa & ~liveM));
                    }
                }
                float4u aMi4 = aM4 * imp4[kb];
                {
                    float4u nvg = (float4u)((((lane4u)(nvd4[kb] * diffX)) & posC) | (((lane4u)(ntd4[kb] * xp4)) & ~posC));
                    float4u rmg = (float4u)((((lane4u)(twP4[kb] * diffX)) & posC) | (((lane4u)(rtd4[kb] * xp4)) & ~posC));
                    float *rn = base + 4u * K + k, *rr = base + 2u * K + k;
                    float4u wn = *(const float4u *)rn, wr = *(const float4u *)rr;
                    float4u wnn = keepFinite4(wn, wn + aMi4 * nvg * nvs4[kb]);
                    float4u wrn = keepFinite4(wr, wr + aMi4 * rmg * nvs4[kb]);
                    *(float4u *)rn = (float4u)(((lane4u)wnn & liveM) | ((lane4u)wn & ~liveM));
                    *(float4u *)rr = (float4u)(((lane4u)wrn & liveM) | ((lane4u)wr & ~liveM));
                    if (xp != 0.0f) {
                        float *rna = base + 5u * K + k, *rd = base + 3u * K + k, *rt = base + 6u * K + k;
                        float4u wna = *(const float4u *)rna, wd = *(const float4u *)rd, wt = *(const float4u *)rt;
                        float4u wnan = keepFinite4(wna, wna + aMi4 * nad4[kb] * xp4 * nas4[kb]);
                        float4u wdn = keepFinite4(wd, wd + aMi4 * dtd4[kb] * xp4 * nvs4[kb] * 0.05f);
                        float4u wtn = keepFinite4(wt, wt + aMi4 * twR4[kb] * xp4 * nas4[kb]);
                        *(float4u *)rna = (float4u)(((lane4u)wnan & liveM) | ((lane4u)wna & ~liveM));
                        *(float4u *)rd = (float4u)(((lane4u)wdn & liveM) | ((lane4u)wd & ~liveM));
                        *(float4u *)rt = (float4u)(((lane4u)wtn & liveM) | ((lane4u)wt & ~liveM));
                    }
                }
            }
        }
    }
    for (uint32_t a = percepts; a < ac; a++) {
        uint32_t i = cAct[a];
        if (in_prev_active(pAct, percepts, i)) continue;
        float xc = cSt[i];
        if (xc == 0.0f) continue;
        float *restrict base = s->rec + i * rf * K;
        if (nLive <= 8u) {
            float aP = s->optValAlpha[i], aM = s->modelAlpha[i];
            for (uint32_t li = 0u; li < nLive; li++) {
                uint32_t k = liveIdx[li];
                float ct = s->continuation[k], im = s->importance[k];
                if (ct <= 0.0f || im <= 0.0f) continue;
                float mc = im * (-ct * xc);
                if (k != 0u) base[0u * K + k] = keepFinite(base[0u * K + k], base[0u * K + k] + aP * s->optValDot[k] * mc * s->optValScale[k]);
                base[4u * K + k] = keepFinite(base[4u * K + k], base[4u * K + k] + aM * s->optNextDot[k] * mc * s->optNextScale[k]);
                base[2u * K + k] = keepFinite(base[2u * K + k], base[2u * K + k] + aM * s->twpStash[k] * mc * s->optNextScale[k]);
            }
        } else {
            float4u xc4 = xc, aP4 = s->optValAlpha[i], aM4 = s->modelAlpha[i];
            for (uint32_t kb = 0u; kb < 8u; kb++) {
                if (!((liveMask >> kb) & 1u)) continue;
                uint32_t k = kb * 4u;
                lane4u lm = (lane4u)live4[kb] & (lane4u)(cont4[kb] > zero4) & (lane4u)(imp4[kb] > zero4);
                float4u mc = imp4[kb] * (-cont4[kb] * xc4);
                float *rv = base + 0u * K + k, *rn = base + 4u * K + k, *rr = base + 2u * K + k;
                float4u wv = *(const float4u *)rv, wn = *(const float4u *)rn, wr = *(const float4u *)rr;
                float4u wvn = keepFinite4(wv, wv + aP4 * ovd4[kb] * mc * ovs4[kb]);
                if (kb == 0u) wvn[0] = wv[0];
                float4u wnn = keepFinite4(wn, wn + aM4 * nvd4[kb] * mc * nvs4[kb]);
                float4u wrn = keepFinite4(wr, wr + aM4 * twP4[kb] * mc * nvs4[kb]);
                *(float4u *)rv = (float4u)(((lane4u)wvn & lm) | ((lane4u)wv & ~lm));
                *(float4u *)rn = (float4u)(((lane4u)wnn & lm) | ((lane4u)wn & ~lm));
                *(float4u *)rr = (float4u)(((lane4u)wrn & lm) | ((lane4u)wr & ~lm));
            }
        }
    }
    for (uint32_t a = 0u; a < ac; a++) {
        uint32_t i = pAct[a];
        s->valueW[i] = keepFinite(s->valueW[i], s->valueW[i] + s->valueAlpha[i] * s->td * pSt[i] * s->valueScale);
    }
}

__attribute__((noinline)) static void h8e_utilities(Hist8e *restrict s) {
    const uint32_t D = s->D, PL = s->PL, F = s->F, K = H8E_K, ac = s->activeCount;
    const uint32_t percepts = s->percepts, traceSpan = H8E_TL * s->O;
    const float obsNormFloor = 1.0f / (float)(2u * percepts);
    uint32_t pSlot = 1u - s->stateSlot;
    const uint32_t *restrict pAct = s->actFeat + pSlot * ac;
    const float *restrict pSt = s->state + pSlot * F;
    const float *restrict cSt = s->state + (1u - pSlot) * F;
    uint32_t selected = s->selectedOption % K;

    uint32_t tPrev = s->stepCount - 1u;
    float tr = track_rate(tPrev, F);
    uint32_t moSlot = tPrev % 32u;
    uint32_t moOpt = tPrev % K;
    float absTd = fabsf(s->td);
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t rf = s->optFeature[k] % F;
        float *sc = s->optFeatScr + rf * 2u;
        float tdv = fabsf(s->optTd[k]), kbv = fabsf(s->keyboard[k]);
        float ku = kbv * (fabsf(s->actorAdv[k]) + (s->importance[k] > 0.0f ? s->importance[k] : 0.0f));
        if (isfinite(tdv)) sc[0] += tdv;
        if (isfinite(ku)) sc[1] += ku;
    }
    for (uint32_t a = 0u; a < ac; a++) {
        uint32_t i = pAct[a];
        const float *sc = s->optFeatScr + i * 2u;
        float otm = sc[0], kss = sc[1];
        float spl = 0.0f;
        for (uint32_t d = 0u; d < PL; d++) spl += fabsf(rec_ptr(s, i, 7u + d)[selected]);
        float load = fabsf(pSt[i]) * (fabsf(s->valueW[i]) + spl);
        if (!isfinite(load)) load = 0.0f;
        float usig = fabsf(absTd * pSt[i]) + fabsf((otm + kss) * pSt[i]) + load;
        s->featureUtility[i] += tr * (usig - s->featureUtility[i]);
        if (s->valueW[i] > s->bonusW[i]) s->bonusW[i] = s->valueW[i];
        uint32_t fage = s->featAge[i];
        metaopt_arr(s->valueAlpha, s->valueBeta, s->valueH, s->valueGE, i, s->td, pSt[i], fage, s->metaEta, s->invFTS, s->betaLo, s->invAge);
        if (a == moSlot) {
            metaopt_arr(s->optValAlpha, s->optValBeta, s->optValH, s->optValGE, i, s->optTd[moOpt], pSt[i], fage, s->metaEta, s->invFTS, s->betaLo, s->invAge);
            metaopt_arr(s->modelAlpha, s->modelBeta, s->modelH, s->modelGE, i, s->optRewTd[moOpt], pSt[i], fage, s->metaEta, s->invFTS, s->betaLo, s->invAge);
        }
    }
    for (uint32_t k = 0u; k < K; k++) {
        float *sc = s->optFeatScr + (s->optFeature[k] % F) * 2u;
        sc[0] = 0.0f; sc[1] = 0.0f;
    }
    for (uint32_t k = 0u; k < K; k++) {
        float err = s->optPrio[k];
        float us = s->optTd[k] * s->optTd[k] + fabsf(s->keyboard[k]) * fabsf(s->actorAdv[k]) - err;
        s->optUtil[k] += tr * (us - s->optUtil[k]);
    }

    float uSum = 0.0f; uint32_t mLive = 0u;
    for (uint32_t k = 0u; k < K; k++) {
        if (s->parked[k] != 0u || s->optAge[k] < F) continue;
        uSum += safe_f(s->optUtil[k]); mLive++;
    }
    float meanLive = mLive > 0u ? (uSum / (float)mLive) : 0.0f;
    uint32_t selP = s->selectedOption % K;
    uint32_t revOpt = 0xffffffffu;
    for (uint32_t k = 1u; k < K; k++) {
        if (s->parked[k] == 0u) continue;
        if (k == selP || s->keyboard[k] > 0.0f || (isfinite(s->optUtil[k]) && s->optUtil[k] >= meanLive)) {
            revOpt = k; break;
        }
    }
    uint32_t parkOpt = 0xffffffffu; float parkU = FLT_MAX;
    for (uint32_t k = 1u; k < K; k++) {
        uint32_t live = (s->parked[k] == 0u) || (k == revOpt);
        if (!live || s->optAge[k] < F || k == selP || s->keyboard[k] > 0.0f) continue;
        float u = safe_f(s->optUtil[k]);
        if (u < meanLive && u < parkU) { parkU = u; parkOpt = k; }
    }
    if (revOpt != 0xffffffffu) s->parked[revOpt] = 0u;
    if (parkOpt != 0xffffffffu) s->parked[parkOpt] = 1u;

    float fm = 0.0f;
    for (uint32_t k = 0u; k < K; k++) fm += safe_f(s->optFit[k]);
    fm *= s->invK;
    float rate = s->invFTS * s->invK / (1.0f + (s->previousFeatureNormSq > 0.0f ? s->previousFeatureNormSq : 0.0f));
    for (uint32_t d = 0u; d < PL; d++) {
        float m0 = safe_f(s->optPolMean[d]), dir = 0.0f;
        for (uint32_t k = 1u; k < K; k++) {
            float cf = safe_f(s->optFit[k]) - fm;
            dir = fmaf(cf, safe_f(s->optPolMean[k * D + d]) - m0, dir);
        }
        dir = isfinite(dir) ? (dir / (1.0f + fabsf(dir))) : 0.0f;
        float rc = rate * dir;
        for (uint32_t a = 0u; a < ac; a++) {
            uint32_t i = pAct[a];
            if (pSt[i] == 0.0f) continue;
            float w0 = rec_ptr(s, i, 7u + d)[0u];
            rec_ptr(s, i, 7u + d)[0u] = keepFinite(w0, w0 + rc * pSt[i]);
        }
    }

    uint32_t hs = (tPrev & 2u) != 0u ? 1u : 0u;
    for (uint32_t n = hs; n < F; n += 2u) {
        uint32_t kind = s->nurKind[n] & 3u;
        float raw;
        if (kind == 3u) raw = traceSpan > 0u ? s->obsTimescale[s->nurPA[n] % traceSpan] : 0.0f;
        else {
            float a = pSt[s->nurPA[n] % F], b = pSt[s->nurPB[n] % F];
            raw = (kind == 0u) ? (a * b) : (kind == 1u) ? ((a + b) * 0.7071067811865475f) : (a * (b - a));
        }
        uint32_t nage = s->nurAge[n];
        float invNa = (nage <= 512u) ? s->invAge[nage] : (1.0f / ((float)nage + 1.0f));
        float nrate = fmaxf(invNa, s->invFTS);
        float *ns = s->nurStats + n * 4u;
        ns[0] += nrate * (raw - ns[0]);
        ns[1] += nrate * (raw * raw - ns[1]);
        float nvar = fmaxf(ns[1] - ns[0] * ns[0], 0.0f);
        float nridge = fmaxf(invNa, obsNormFloor);
        float xt = (raw - ns[0]) / sqrtf(nvar + nridge);
        float csig = fabsf(s->td * xt);
        if (isfinite(csig)) { ns[2] += tr * (csig - ns[2]); ns[3] += tr * (csig * csig - ns[3]); }
        if (nage < 0xffffffffu) nage++;
        s->nurAge[n] = nage;
        float uN = ns[2], lcb = -FLT_MAX;
        if (nage >= F && isfinite(uN)) {
            float vu = fmaxf(ns[3] - uN * uN, 0.0f);
            float v = uN - sqrtf(vu * s->invFTS);
            if (isfinite(v)) lcb = v;
        }
        s->nurScore[n] = lcb;
    }
    for (uint32_t k = 0u; k < K; k++) {
        float u = s->optUtil[k] + fabsf(s->keyboard[k]);
        if (isfinite(u)) s->optUseByFeat[s->optFeature[k] % F] += u;
    }
    for (uint32_t i = percepts + hs; i < F; i += 2u) {
        float *e4 = s->replaceScore + i * 4u;
        if (s->featAge[i] < F) { e4[0] = 0.0f; e4[1] = 0.0f; e4[2] = 0.0f; e4[3] = 0.0f; continue; }
        uint32_t pa = s->featPA[i] % F;
        float u = safe_f(s->featureUtility[i]), rd = safe_f(fabsf(cSt[i] * cSt[pa]));
        float du = safe_f(s->optUseByFeat[i] + fabsf(s->valueW[i]));
        e4[0] = u; e4[1] = rd; e4[2] = du; e4[3] = 1.0f;
    }
    for (uint32_t k = 0u; k < K; k++) s->optUseByFeat[s->optFeature[k] % F] = 0.0f;
}

void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step,
             const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)env; (void)seed; (void)done;
    Hist8e *s = (Hist8e *)state;
    const float rew = (step == 0u) ? 0.0f : reward;
    h8e_construct(s, obs, rew);
    h8e_predict(s, rew);
    h8e_replace(s);
    h8e_emit_sample(s, step, ctrl);
    if (((step + 1u + lane) & 31u) != 0u) {
        h8e_plan_learn(s);
        h8e_utilities(s);
    }
}
