#include "policy.h"
#include "portable.h"
#include "rng.h"
#include <math.h>
#include <stddef.h>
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

#define H9B_K 32u
#define H9B_R 512u
#define H9B_O OAK_ENV_OBS_MAX
#define H9B_D 12u
#define H9B_DL 6u
#define H9B_TL 4u
#define H9B_CORE 32u
#define H9B_ACT 64u
#define H9B_BANK 7u

typedef struct {
    uint32_t O, actDim, D, DL, R, K, Rn, traceLevels, anchorCount, isBox;
    uint32_t stepCount, stateSlot, selectedOption, rngSeed;
    float invR, invK, metaEta, rho, valueGauge, td, planTd;
    float valueScale, planScale, xNormPrev, rewBuf, invSqrtR, betaLo;
    float fcs[12];
    float invAge[513];
    float optFeatScr[3u * H9B_R];

    float *valueW, *psi, *optPolicy, *psiAux, *vStop, *vsAux, *vStop2;
    float *state, *utilFeat, *bonusW, *featureMean, *featureSM;
    float *alpha, *beta, *hMeta, *gradEnergy;
    float *alphaPsi, *betaPsi, *hPsi, *gradEnergyPsi;
    float *alphaModel, *betaModel, *hModel, *gradEnergyModel;
    float *optUseByFeat, *dynaTd, *dynaAcc, *nurStats, *lcbScr, *eligScr;
    float *ring;
    uint32_t *featureAge, *featureParentA, *featureParentB, *featureKind, *featureBirthCount;
    uint32_t *nurParentA, *nurParentB, *nurKind, *nurAge, *ringIdx;

    float observationMean[H9B_O];
    float obsSM[H9B_O];
    float obsTraceMulti[H9B_TL * H9B_O];
    float policyMean[H9B_D];
    float actionSignal[H9B_D];
    float optionActorCredit[H9B_K * H9B_D];
    float creditStage[H9B_K * H9B_D];
    float optionPolicyMean[H9B_K * H9B_D];
    float muRaw[H9B_K * H9B_D];
    float polCoef[H9B_DL * H9B_K];
    float importance[H9B_K];
    float impStage[H9B_K];
    float tdPsi[H9B_K];
    float utilOpt[H9B_K];
    float actorAdv[H9B_K];
    float optRewardTd[H9B_K];
    float headScale[H9B_K];
    float modelScale[H9B_K];
    float hDotPsi[H9B_K];
    float psiAuxScale[H9B_K];
    float durationTd[H9B_K];
    float durationHat[H9B_K];
    float prioOpt[H9B_K];
    float continuation[H9B_K];
    float keyboard[H9B_K];
    float tdPsiFast[H9B_K];
    float tdPsiPeak[H9B_K];
    float psiRho[H9B_K];
    float optRho[H9B_K];
    float optFit[H9B_K];
    float alphaAct[H9B_K];
    float betaAct[H9B_K];
    float hAct[H9B_K];
    float energyAct[H9B_K];
    float vsNextC[H9B_K];
    float vsTd[H9B_K];
    float vsDot[H9B_K];
    float vsScale[H9B_K];
    float vsAuxScale[H9B_K];
    float dynaD[32];
    float dynaC[H9B_K];

    uint32_t optFeature[H9B_K];
    uint32_t optAge[H9B_K];
    uint32_t lastStopAge[H9B_K];
    uint32_t actIdx[2u * H9B_ACT];
    uint32_t dynaSlot[32];

    float dynFloats[
        H9B_R * (1u + 5u * H9B_K + H9B_DL * H9B_K + 2u + 19u + 1u + 1u + 1u + 4u + 1u + 4u + 64u)
    ];
    uint32_t dynUints[H9B_R * (5u + 4u + 32u)];
} Hist9b;

static void bind_ptrs(Hist9b *s) {
    uint32_t R = s->R, K = s->K, DL = s->DL, Rn = s->Rn;
    float *fp = s->dynFloats;
    s->valueW = fp; fp += R;
    s->psi = fp; fp += R * K;
    s->optPolicy = fp; fp += R * DL * K;
    s->psiAux = fp; fp += R * K;
    s->vStop = fp; fp += R * K;
    s->vsAux = fp; fp += R * K;
    s->vStop2 = fp; fp += R * K;
    s->state = fp; fp += 2u * R;
    s->utilFeat = fp; fp += R;
    s->bonusW = fp; fp += R;
    s->featureMean = fp; fp += R;
    s->featureSM = fp; fp += R;
    s->alpha = fp; fp += R;
    s->beta = fp; fp += R;
    s->hMeta = fp; fp += R;
    s->gradEnergy = fp; fp += R;
    s->alphaPsi = fp; fp += R;
    s->betaPsi = fp; fp += R;
    s->hPsi = fp; fp += R;
    s->gradEnergyPsi = fp; fp += R;
    s->alphaModel = fp; fp += R;
    s->betaModel = fp; fp += R;
    s->hModel = fp; fp += R;
    s->gradEnergyModel = fp; fp += R;
    s->optUseByFeat = fp; fp += R;
    s->dynaTd = fp; fp += R;
    s->dynaAcc = fp; fp += R;
    s->nurStats = fp; fp += 4u * Rn;
    s->lcbScr = fp; fp += Rn;
    s->eligScr = fp; fp += 4u * R;
    s->ring = fp;

    uint32_t *up = s->dynUints;
    s->featureAge = up; up += R;
    s->featureParentA = up; up += R;
    s->featureParentB = up; up += R;
    s->featureKind = up; up += R;
    s->featureBirthCount = up; up += R;
    s->nurParentA = up; up += Rn;
    s->nurParentB = up; up += Rn;
    s->nurKind = up; up += Rn;
    s->nurAge = up; up += Rn;
    s->ringIdx = up;
}

static inline __attribute__((always_inline)) void metaopt_slot(
    float *alpha, float *beta, float *h, float *energy,
    uint32_t i, float signal, float x,
    uint32_t age, float metaEta, float decay, float betaLo, const float *invAge
) {
    if (!isfinite(signal) || !isfinite(x)) return;
    float aOld = alpha[i], hOld = h[i];
    float grad = signal * x;
    float metaGrad = grad * hOld;
    float geRate = (age <= 512u) ? invAge[age] : (1.0f / ((float)age + 1.0f));
    float geOld = energy[i];
    float geNew = keepFinite(geOld, geOld + geRate * (metaGrad * metaGrad - geOld));
    energy[i] = geNew;
    float ridge = geRate;
    float normGrad = metaGrad / sqrtf(fmaxf(geNew, 0.0f) + ridge);
    float bOld = beta[i];
    float bNew = bOld + metaEta * normGrad;
    float lo = betaLo;
    float cb = bNew < lo ? lo : (bNew > 0.0f ? 0.0f : bNew);
    float b = keepFinite(bOld, cb);
    beta[i] = b;
    alpha[i] = keepFinite(aOld, oak_exp(b));
    float traceDecay = (1.0f - decay) * fmaxf(0.0f, 1.0f - aOld * x * x);
    h[i] = keepFinite(hOld, traceDecay * hOld + aOld * grad);
}

static inline __attribute__((always_inline)) uint32_t in_prev_active(const uint32_t *actP, uint32_t i) {
    return (i < H9B_CORE) || (actP[H9B_CORE + (i - H9B_CORE) / H9B_BANK] == i);
}

uint32_t oak_stateWords(void) {
    return (uint32_t)((sizeof(Hist9b) + sizeof(uint32_t) - 1u) / sizeof(uint32_t));
}

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)obs;
    Hist9b *s = (Hist9b *)state;
    memset(s, 0, offsetof(Hist9b, dynFloats));
    uint32_t O = env_obs(env);
    uint32_t actDim = env_actions(env);
    uint32_t isBox = env_box(env);
    uint32_t D = 2u * actDim;
    uint32_t DL = actDim > 1u ? actDim : 1u;
    int tr = (int)log2((double)(O > 1u ? O : 1u)) + 1;
    uint32_t tl = tr > 1 ? (uint32_t)(tr - 1) : 0u;
    if (tl > H9B_TL) tl = H9B_TL;
    uint32_t inputW = (tl + 1u) * (O > 1u ? O : 1u) + D + 2u;
    uint32_t R = 32u;
    while (R < 2u * inputW) R *= 2u;
    if (R < 256u) R = 256u;
    if (R > H9B_R) R = H9B_R;

    s->O = O; s->actDim = actDim; s->D = D; s->DL = DL;
    s->R = R; s->K = H9B_K; s->Rn = R; s->traceLevels = tl;
    s->anchorCount = H9B_CORE; s->isBox = isBox;
    s->rngSeed = seed;
    s->invR = 1.0f / (float)R;
    s->invK = 1.0f / (float)H9B_K;
    s->metaEta = s->invR / (float)(R + D > 1u ? R + D : 1u);
    s->invSqrtR = 1.0f / sqrtf((float)R);
    s->betaLo = 2.0f * oak_log(s->invR);
    for (uint32_t a = 0u; a <= 512u; a++) s->invAge[a] = 1.0f / ((float)a + 1.0f);
    bind_ptrs(s);

    size_t nf = (size_t)R * (1u + 5u * H9B_K + DL * H9B_K + 2u + 19u + 1u + 1u + 1u + 4u + 1u + 4u + 64u);
    size_t nu = (size_t)R * (5u + 4u + 32u);
    for (size_t i = 0u; i < nf; i++) s->dynFloats[i] = 0.0f;
    for (size_t i = 0u; i < nu; i++) s->dynUints[i] = 0u;

    uint32_t traceChannels = tl * O;
    if (traceChannels < 1u) traceChannels = 1u;
    for (uint32_t n = 0u; n < R; n++) {
        s->nurParentA[n] = n % ((n % 4u == 3u) ? traceChannels : H9B_CORE);
        s->nurParentB[n] = (n * 7u + 3u) % H9B_CORE;
        s->nurKind[n] = n % 4u;
        s->lcbScr[n] = -FLT_MAX;
    }
    float alpha0 = 1.0f / (float)(O > 1u ? O : 1u);
    float beta0 = logf(alpha0);
    for (uint32_t i = 0u; i < R; i++) {
        if (i >= H9B_CORE) {
            uint32_t idx = i - H9B_CORE;
            if (idx < traceChannels) {
                s->featureParentA[i] = idx;
                s->featureKind[i] = 3u;
            } else {
                s->featureParentA[i] = idx % H9B_CORE;
                s->featureParentB[i] = (idx * 7u + 3u) % H9B_CORE;
                s->featureKind[i] = idx % 3u;
            }
        }
        s->alpha[i] = alpha0; s->beta[i] = beta0;
        s->alphaPsi[i] = alpha0; s->betaPsi[i] = beta0;
        s->alphaModel[i] = alpha0; s->betaModel[i] = beta0;
    }
    float basis = 1.0f / (float)(D > 1u ? D : 1u);
    for (uint32_t kk = 0u; kk < H9B_K; kk++) {
        s->optFeature[kk] = kk;
        s->psi[kk * H9B_K + kk] = s->invSqrtR;
        s->vStop2[((kk * 7u + 5u) % R) * H9B_K + kk] = s->invSqrtR;
        s->utilOpt[kk] = (float)R;
        s->alphaAct[kk] = 1.0f;
        uint32_t h = lane * 2654435761u + kk * 40503u + 977u;
        uint32_t slot = h % DL;
        float sign = ((h >> 16u) & 1u) == 0u ? 1.0f : -1.0f;
        s->optPolicy[slot * H9B_K + kk] = sign * basis;
    }
}

__attribute__((noinline)) static void h9b_encode(Hist9b *restrict s, const float *restrict obs, float rew) {
    const uint32_t O = s->O, D = s->D, R = s->R, K = H9B_K;
    float obsRate = track_rate(s->stepCount, O);
    float obsFloor = 1.0f / (float)(O > 1u ? O : 1u);
    float stdObs[H9B_O];
    for (uint32_t o = 0u; o < O; o++) {
        float x = obs[o];
        if (isfinite(x)) {
            s->observationMean[o] += obsRate * (x - s->observationMean[o]);
            s->obsSM[o] += obsRate * (x * x - s->obsSM[o]);
        }
        float m = s->observationMean[o];
        float v = fmaxf(s->obsSM[o] - m * m, 0.0f);
        float sd = (x - m) / sqrtf(v + obsFloor);
        stdObs[o] = sd;
        for (uint32_t mk = 1u; mk <= s->traceLevels; mk++) {
            uint32_t slot = (mk - 1u) * O + o;
            float rate = 1.0f / (float)(1u << mk);
            s->obsTraceMulti[slot] += rate * (sd - s->obsTraceMulti[slot]);
        }
    }
    for (uint32_t k = 0u; k < K; k++) s->importance[k] = s->impStage[k];
    for (uint32_t j = 0u; j < K * D; j++) s->optionActorCredit[j] = s->creditStage[j];

    const float *restrict prev = s->state + s->stateSlot * R;
    float *restrict curr = s->state + (1u - s->stateSlot) * R;
    const uint32_t *restrict actP = s->actIdx + s->stateSlot * H9B_ACT;
    uint32_t *restrict actC = s->actIdx + (1u - s->stateSlot) * H9B_ACT;

    for (uint32_t i = 0u; i < H9B_CORE; i++) {
        float x;
        if (i < O) x = stdObs[i];
        else if (i < O + D) x = s->actionSignal[i - O];
        else if (i == O + D) x = rew;
        else if (i == O + D + 1u) x = 1.0f;
        else x = 0.0f;
        if (!isfinite(x)) x = 0.0f;
        curr[i] = x;
        actC[i] = i;
        if (s->featureAge[i] < 0xffffffffu) s->featureAge[i] += 1u;
    }

    uint32_t traceSpan = s->traceLevels * O;
    uint32_t gateDiv = O + D + 1u;
    for (uint32_t b = 0u; b < 32u; b++) {
        float gz = curr[b % gateDiv];
        uint32_t tile = 3u;
        if (isfinite(gz)) {
            float fl = __builtin_elementwise_floor(gz + 3.5f);
            tile = (uint32_t)(fl < 0.0f ? 0.0f : (fl > 6.0f ? 6.0f : fl));
        }
        uint32_t lo = H9B_CORE + b * H9B_BANK;
        uint32_t winner = lo + tile;
        float winX = 0.0f;
        for (uint32_t i = lo; i < lo + H9B_BANK; i++) {
            uint32_t kind = s->featureKind[i] & 3u;
            float raw;
            if (kind == 3u) {
                raw = traceSpan > 0u ? s->obsTraceMulti[s->featureParentA[i] % traceSpan] : 0.0f;
            } else {
                float a = prev[s->featureParentA[i] % R];
                float bval = prev[s->featureParentB[i] % R];
                raw = (kind == 0u) ? (a * bval)
                    : (kind == 1u) ? ((a + bval) * 0.7071067811865475f)
                                   : (a * (bval - a));
            }
            uint32_t age = s->featureAge[i];
            float rate = (age < R) ? s->invAge[age] : s->invR;
            s->featureMean[i] += rate * (raw - s->featureMean[i]);
            s->featureSM[i] += rate * (raw * raw - s->featureSM[i]);
            if (i == winner) winX = raw;
            curr[i] = 0.0f;
        }
        uint32_t wage = s->featureAge[winner];
        float var = fmaxf(s->featureSM[winner] - s->featureMean[winner] * s->featureMean[winner], 0.0f);
        float ridge = (wage < s->O) ? s->invAge[wage] : obsFloor;
        float wx = (winX - s->featureMean[winner]) / sqrtf(var + ridge);
        curr[winner] = isfinite(wx) ? wx : 0.0f;
        actC[H9B_CORE + b] = winner;
        if (wage < 0xffffffffu) s->featureAge[winner] = wage + 1u;
    }

    float vPrev = 0.0f, vCurr = 0.0f;
    float mNorm = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float denomTd = 1.0f, denomPlan = 1.0f, xNormP = 0.0f;
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t ip = actP[a], ic = actC[a];
        float xp = prev[ip], xc = curr[ic];
        vPrev = fmaf(s->valueW[ip], xp, vPrev);
        vCurr = fmaf(s->valueW[ic], xc, vCurr);
        float am = s->alphaModel[ip];
        if (isfinite(am) && am > 0.0f) {
            mNorm = fmaf(am * xp, xp, mNorm);
            m1 = fmaf(am * xp, xp, m1);
            m2 = fmaf(am * xp, curr[ip], m2);
        }
        float amc = s->alphaModel[ic];
        if (isfinite(amc) && amc > 0.0f) m3 = fmaf(amc * xc, xc, m3);
        float ap = s->alphaPsi[ip];
        if (isfinite(ap) && ap > 0.0f) {
            t1 = fmaf(ap * xp, xp, t1);
            t2 = fmaf(ap * xp, curr[ip], t2);
        }
        float acp = s->alphaPsi[ic];
        if (isfinite(acp) && acp > 0.0f) t3 = fmaf(acp * xc, xc, t3);
        float alp = s->alpha[ip], alc = s->alpha[ic];
        if (isfinite(alp) && alp > 0.0f) denomTd += alp * (xp * xp);
        if (isfinite(alc) && alc > 0.0f) denomPlan += alc * (xc * xc);
        xNormP = fmaf(xp, xp, xNormP);
    }
    s->valueScale = (isfinite(denomTd) && denomTd > 0.0f) ? (1.0f / denomTd) : 0.0f;
    s->planScale = (isfinite(denomPlan) && denomPlan > 0.0f) ? (1.0f / denomPlan) : 0.0f;
    s->xNormPrev = xNormP;

    float gauge = isfinite(s->valueGauge) ? s->valueGauge : 0.0f;
    float vPrevG = vPrev - gauge, vCurrG = vCurr - gauge;
    float rhoOld = s->rho;
    float rewardC = rew - rhoOld;
    float delta = rewardC + vCurrG - vPrevG;
    if (!isfinite(delta)) delta = 0.0f;
    s->td = delta;
    float rhoNew = rhoOld + s->invR * delta;
    if (isfinite(rhoNew)) s->rho = rhoNew;

    s->fcs[0] = vPrev; s->fcs[1] = vCurr; s->fcs[3] = mNorm;
    s->fcs[5] = t1; s->fcs[6] = t2; s->fcs[7] = t3;
    s->fcs[8] = m1; s->fcs[9] = m2; s->fcs[10] = m3;

    float psiP[H9B_K] = {0}, psiN[H9B_K] = {0}, hDotA[H9B_K] = {0}, vsNextA[H9B_K] = {0};
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t ip = actP[a], ic = actC[a];
        float xp = prev[ip], xc = curr[ic];
        if (xp != 0.0f) {
            float4u xp4 = xp;
            const float *restrict ppP = s->psi + ip * K;
            const float *restrict paP = s->psiAux + ip * K;
            for (uint32_t k = 0u; k < K; k += 4u) {
                *(float4u *)(psiP + k) += *(const float4u *)(ppP + k) * xp4;
                *(float4u *)(hDotA + k) += *(const float4u *)(paP + k) * xp4;
            }
        }
        if (xc != 0.0f) {
            float4u xc4 = xc;
            const float *restrict ppN = s->psi + ic * K;
            const float *restrict vsC = s->vStop + ic * K;
            for (uint32_t k = 0u; k < K; k += 4u) {
                *(float4u *)(psiN + k) += *(const float4u *)(ppN + k) * xc4;
                *(float4u *)(vsNextA + k) += *(const float4u *)(vsC + k) * xc4;
            }
        }
    }

    float gaugeRate = track_rate(s->stepCount, R);
    s->valueGauge = keepFinite(s->valueGauge, s->valueGauge + gaugeRate * (vCurr - s->valueGauge));

    uint32_t best = 0u;
    float bestScore = -FLT_MAX;
    float tgG[H9B_K], tgCont[H9B_K];
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t feat = s->optFeature[k] % R;
        float wBonus = s->bonusW[feat] - s->valueW[feat];
        if (!isfinite(wBonus) || wBonus < 0.0f) wBonus = 0.0f;
        float zStop = vCurrG + (1.0f + wBonus) * curr[feat];
        float psiPrev = psiP[k], psiNext = psiN[k];
        uint32_t rrFin = isfinite(psiPrev) && isfinite(psiNext) && isfinite(zStop);
        float betaStop = (isfinite(psiNext) && isfinite(zStop) && zStop >= psiNext) ? 1.0f : 0.0f;
        if (k == 0u) betaStop = 0.0f;
        float cont = 1.0f - betaStop;
        s->continuation[k] = cont;
        tgCont[k] = cont;
        if (betaStop > 0.0f) s->lastStopAge[k] = 0u;
        float psiRhoOld = isfinite(s->psiRho[k]) ? s->psiRho[k] : 0.0f;
        float dPsi = rrFin ? (rewardC - psiRhoOld + cont * psiNext + betaStop * zStop - psiPrev) : 0.0f;
        if (!isfinite(dPsi)) dPsi = 0.0f;
        if (k == 0u) dPsi = delta - psiRhoOld;
        s->tdPsi[k] = dPsi;
        s->psiRho[k] = keepFinite(psiRhoOld, psiRhoOld + s->invR * dPsi);
        float absD = fabsf(dPsi);
        float fo = isfinite(s->tdPsiFast[k]) ? s->tdPsiFast[k] : 0.0f;
        float po = isfinite(s->tdPsiPeak[k]) ? s->tdPsiPeak[k] : 0.0f;
        s->tdPsiFast[k] = (1.0f - s->invR) * fo + s->invR * absD;
        s->tdPsiPeak[k] = absD > po ? absD : po;
        float imp = s->importance[k];
        if (!isfinite(imp) || imp < 0.0f) imp = 0.0f;
        float fitOld = isfinite(s->optFit[k]) ? s->optFit[k] : 0.0f;
        s->optFit[k] = keepFinite(fitOld, fitOld + s->invR * imp * (rew - fitOld));
        float implicitTrace = t1 - 2.0f * cont * t2 + cont * cont * t3;
        float hDen = fmaf(imp, implicitTrace, 1.0f);
        s->headScale[k] = (isfinite(hDen) && hDen > 0.0f) ? (1.0f / hDen) : 0.0f;
        float mDen = fmaf(imp, mNorm, 1.0f);
        s->modelScale[k] = (isfinite(mDen) && mDen > 0.0f) ? (1.0f / mDen) : 0.0f;
        s->hDotPsi[k] = isfinite(hDotA[k]) ? hDotA[k] : 0.0f;
        float aDen = fmaf(imp, t1, 1.0f);
        s->psiAuxScale[k] = (isfinite(aDen) && aDen > 0.0f) ? (1.0f / aDen) : 0.0f;

        float vModel = (k == 0u) ? vCurr : vsNextA[k];
        s->vsNextC[k] = vsNextA[k];
        s->durationHat[k] = 1.0f;
        float qAdv = vModel - vCurr;
        float pOpt = s->prioOpt[k];
        uint32_t trusted = rrFin && (isfinite(pOpt) && pOpt >= 0.0f) && isfinite(vModel) && isfinite(qAdv);
        tgG[k] = trusted ? qAdv : NAN;
        s->actorAdv[k] = dPsi;
        if (trusted && qAdv > bestScore) { bestScore = qAdv; best = k; }
    }

    uint32_t prevSel = s->selectedOption % K;
    uint32_t continuing = (prevSel != 0u) && tgCont[prevSel] > 0.0f;
    uint32_t selected = continuing ? prevSel : best;
    float prevMag = 0.0f;
    for (uint32_t k = 0u; k < K; k++) {
        if (isfinite(s->keyboard[k]) && s->keyboard[k] > 0.0f) prevMag += s->keyboard[k];
    }
    if ((!continuing && best != prevSel) || prevMag <= 0.0f) {
        float mag = 0.0f;
        uint32_t haveBest = bestScore > -FLT_MAX;
        for (uint32_t k = 0u; k < K; k++) {
            float lam = (isfinite(tgG[k]) && haveBest) ? oak_exp(tgG[k] - bestScore) : 0.0f;
            if (!isfinite(lam)) lam = 0.0f;
            if (s->optAge[k] < R && k != best && k != 0u) lam = 0.0f;
            s->keyboard[k] = lam;
            mag += lam;
        }
        if (mag <= 0.0f) {
            uint32_t probe = s->stepCount % K;
            for (uint32_t k = 0u; k < K; k++) s->keyboard[k] = (k == probe) ? 1.0f : 0.0f;
        }
    }
    float planDelta = (bestScore <= -FLT_MAX) ? 0.0f : bestScore;
    float perr = s->prioOpt[best];
    float trust = (isfinite(perr) && perr >= 0.0f) ? (1.0f / (1.0f + perr)) : 0.0f;
    planDelta *= trust;
    if (isfinite(planDelta)) {
        float r2 = s->rho + s->invR * planDelta;
        if (isfinite(r2)) s->rho = r2;
    }
    s->planTd = isfinite(planDelta) ? planDelta : 0.0f;
    s->selectedOption = selected;
}

__attribute__((noinline)) static void h9b_promote_cold(
    Hist9b *restrict s, uint32_t promoKind, uint32_t worst, uint32_t pkK, uint32_t pkBirth
) {
    const uint32_t R = s->R, DL = s->DL, D = s->D, K = H9B_K, KDL = DL * K;
    float basis = 1.0f / (float)(D > 1u ? D : 1u);
    float pert = basis / sqrtf((float)H9B_ACT);
    for (uint32_t i = 0u; i < R; i++) {
        uint32_t idx = i * K + pkK;
        s->psi[idx] = 0.0f; s->psiAux[idx] = 0.0f; s->vStop[idx] = 0.0f; s->vsAux[idx] = 0.0f;
        for (uint32_t d = 0u; d < DL; d++) {
            uint32_t h = (i * 2654435761u) ^ (d * 40503u) ^ (pkK * 2246822519u) ^ (pkBirth * 3266489917u) ^ s->stepCount;
            h ^= h >> 13u; h *= 2654435761u; h ^= h >> 16u;
            float z = (float)(h & 0xffffu) / 32768.0f - 1.0f;
            float w0 = safe_f(s->optPolicy[i * KDL + d * K]);
            s->optPolicy[i * KDL + d * K + pkK] = w0 + z * pert;
        }
    }
    if (promoKind == 1u) {
        for (uint32_t ok = 0u; ok < K; ok++) {
            uint32_t idx = worst * K + ok;
            s->psi[idx] = 0.0f; s->psiAux[idx] = 0.0f;
            s->vStop[idx] = 0.0f; s->vsAux[idx] = 0.0f; s->vStop2[idx] = 0.0f;
        }
        for (uint32_t d = 0u; d < DL; d++) {
            for (uint32_t ok = 0u; ok < K; ok++) s->optPolicy[worst * KDL + d * K + ok] = 0.0f;
        }
    }
    uint32_t fi = (promoKind == 1u) ? worst : (s->optFeature[pkK] % R);
    s->psi[fi * K + pkK] = s->invSqrtR;
}

__attribute__((noinline)) static void h9b_replace(Hist9b *restrict s, float rew) {
    const uint32_t R = s->R, K = H9B_K;
    const float obsFloor = 1.0f / (float)(s->O > 1u ? s->O : 1u);
    const float *restrict curr = s->state + (1u - s->stateSlot) * R;
    const uint32_t *restrict actC = s->actIdx + (1u - s->stateSlot) * H9B_ACT;

    uint32_t slot = s->stepCount % R;
    for (uint32_t tid = 0u; tid < 32u; tid++) {
        s->ring[slot * 64u + tid] = curr[actC[tid]];
        uint32_t gi = actC[H9B_CORE + tid];
        s->ringIdx[slot * 32u + tid] = gi;
        s->ring[slot * 64u + H9B_CORE + tid] = curr[gi];
    }
    float p0 = fabsf(s->td) + fabsf(s->planTd);
    s->dynaTd[slot] = isfinite(p0) ? p0 : 0.0f;
    s->rewBuf = rew;

    uint32_t eligible = 0u, worst = s->anchorCount, haveWorst = 0u, worstAge = 0u;
    float worstUtil = 0.0f, worstRed = 0.0f, worstDown = 0.0f;
    float sumUtil = 0.0f, sumRed = 0.0f, sumDown = 0.0f;
    for (uint32_t i = s->anchorCount; i < R; i++) {
        const float *e = s->eligScr + i * 4u;
        if (e[3] > 0.0f) {
            eligible++;
            float u = e[0], r = e[1], d = e[2];
            sumUtil += u; sumRed += r; sumDown += d;
            uint32_t w = !haveWorst || d < worstDown || (d == worstDown && u < worstUtil)
                || (d == worstDown && u == worstUtil && r > worstRed)
                || (d == worstDown && u == worstUtil && r == worstRed && s->featureAge[i] > worstAge);
            if (w) { haveWorst = 1u; worst = i; worstAge = s->featureAge[i]; worstUtil = u; worstRed = r; worstDown = d; }
        }
    }
    for (uint32_t k = 0u; k < K; k++) {
        if (s->optAge[k] < 0xffffffffu) s->optAge[k]++;
        if (s->lastStopAge[k] < 0xffffffffu) s->lastStopAge[k]++;
    }
    uint32_t staleLimit = R * K;
    for (uint32_t k = 1u; k < K; k++) {
        if (s->lastStopAge[k] < staleLimit) continue;
        s->optAge[k] = 0u; s->lastStopAge[k] = 0u; s->utilOpt[k] = (float)R;
        s->actorAdv[k] = 0.0f; s->psiRho[k] = 0.0f; s->optRho[k] = 0.0f;
        uint32_t feat = s->optFeature[k] % R;
        for (uint32_t i = 0u; i < R; i++) {
            uint32_t idx = i * K + k;
            s->psi[idx] = 0.0f; s->psiAux[idx] = 0.0f; s->vStop[idx] = 0.0f; s->vsAux[idx] = 0.0f;
        }
        s->psi[feat * K + k] = s->invSqrtR;
        break;
    }

    float invEl = 1.0f / (float)(eligible > 1u ? eligible : 1u);
    uint32_t sr = (eligible > 1u) && (worstDown <= sumDown * invEl)
        && ((worstUtil < sumUtil * invEl) || (worstRed > sumRed * invEl));
    uint32_t bestN = 0xffffffffu; float bestNU = -FLT_MAX;
    for (uint32_t n = 0u; n < R; n++) {
        if (s->lcbScr[n] > bestNU) { bestNU = s->lcbScr[n]; bestN = n; }
    }
    uint32_t promoKind = 0u, pkK = 0u, pkBirth = 0u;
    if (sr && worst < R && bestN != 0xffffffffu && bestNU > worstUtil + worstDown) {
        uint32_t pa = s->nurParentA[bestN] % R, pb = s->nurParentB[bestN] % R;
        uint32_t birth = s->featureBirthCount[worst] + 1u;
        s->featureBirthCount[worst] = birth;
        s->featureParentA[worst] = pa; s->featureParentB[worst] = pb;
        s->featureKind[worst] = s->nurKind[bestN] % 4u;
        s->featureAge[worst] = s->nurAge[bestN];
        s->featureMean[worst] = s->nurStats[bestN * 4u];
        s->featureSM[worst] = s->nurStats[bestN * 4u + 1u];
        s->utilFeat[worst] = s->nurStats[bestN * 4u + 2u];
        s->valueW[worst] = 0.0f; s->bonusW[worst] = 0.0f;
        uint32_t spa = 0u, spb = R > 1u ? 1u : 0u;
        float bestA = -FLT_MAX, bestB = -FLT_MAX;
        for (uint32_t i = 0u; i < R; i++) {
            if (i == worst) continue;
            float u = isfinite(s->utilFeat[i]) ? s->utilFeat[i] : -FLT_MAX;
            if (u > bestA) { bestA = u; spa = i; }
        }
        for (uint32_t i = 0u; i < R; i++) {
            if (i == worst || i == spa) continue;
            float u = s->utilFeat[i] / (1.0f + fabsf(curr[i] * curr[spa]));
            if (!isfinite(u)) u = -FLT_MAX;
            if (u > bestB) { bestB = u; spb = i; }
        }
        s->nurParentA[bestN] = spa; s->nurParentB[bestN] = spb;
        s->nurKind[bestN] = (s->nurKind[bestN] + 1u) % 4u; s->nurAge[bestN] = 0u;
        for (uint32_t q = 0u; q < 4u; q++) s->nurStats[bestN * 4u + q] = 0.0f;
        s->lcbScr[bestN] = -FLT_MAX;
        float b0 = oak_log(obsFloor);
        s->alpha[worst] = obsFloor; s->beta[worst] = b0; s->hMeta[worst] = 0.0f; s->gradEnergy[worst] = 0.0f;
        s->alphaPsi[worst] = obsFloor; s->betaPsi[worst] = b0; s->hPsi[worst] = 0.0f; s->gradEnergyPsi[worst] = 0.0f;
        s->alphaModel[worst] = obsFloor; s->betaModel[worst] = b0; s->hModel[worst] = 0.0f; s->gradEnergyModel[worst] = 0.0f;
        uint32_t rk = 1u; float wb = FLT_MAX;
        for (uint32_t ok = 1u; ok < K; ok++) {
            float u = s->utilOpt[ok] + s->prioOpt[ok];
            if (!isfinite(u)) u = FLT_MAX;
            if (s->optFeature[ok] == worst) { rk = ok; break; }
            if (u < wb) { wb = u; rk = ok; }
        }
        s->optAge[rk] = 0u; s->optFeature[rk] = worst; s->utilOpt[rk] = (float)R;
        s->actorAdv[rk] = 0.0f; s->psiRho[rk] = 0.0f; s->optRho[rk] = 0.0f; s->optFit[rk] = 0.0f; s->lastStopAge[rk] = 0u;
        promoKind = 1u; pkK = rk; pkBirth = birth;
    } else if ((s->stepCount % K) == 0u) {
        float fitMean = 0.0f;
        for (uint32_t k2 = 0u; k2 < K; k2++) fitMean += isfinite(s->optFit[k2]) ? s->optFit[k2] : 0.0f;
        fitMean *= s->invK;
        uint32_t kR = 0u; float fWorst = FLT_MAX;
        for (uint32_t k2 = 1u; k2 < K; k2++) {
            if (s->optAge[k2] < R) continue;
            float f = isfinite(s->optFit[k2]) ? s->optFit[k2] : 0.0f;
            if (f < fWorst) { fWorst = f; kR = k2; }
        }
        if (kR != 0u && fWorst < 0.0f && fWorst < fitMean) {
            s->optAge[kR] = 0u; s->lastStopAge[kR] = 0u;
            s->optFit[kR] = 0.0f; s->psiRho[kR] = 0.0f; s->optRho[kR] = 0.0f; s->actorAdv[kR] = 0.0f;
            promoKind = 2u; pkK = kR; pkBirth = s->stepCount;
        }
    }
    s->stateSlot = 1u - s->stateSlot;
    s->stepCount += 1u;
    if (promoKind != 0u) h9b_promote_cold(s, promoKind, worst, pkK, pkBirth);
}

__attribute__((noinline)) static void h9b_emit_sample(Hist9b *restrict s, uint32_t step, float *restrict ctrl) {
    const uint32_t R = s->R, K = H9B_K, DL = s->DL, D = s->D, KDL = DL * K;
    const float *restrict emitCurr = s->state + s->stateSlot * R;
    const uint32_t *restrict emitAct = s->actIdx + s->stateSlot * H9B_ACT;

    float raw[H9B_DL][H9B_K];
    for (uint32_t d = 0u; d < DL; d++) for (uint32_t k = 0u; k < K; k++) raw[d][k] = 0.0f;
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t fi = emitAct[a];
        float xv = emitCurr[fi];
        if (xv == 0.0f) continue;
        float4u x4 = xv;
        const float *restrict row = s->optPolicy + fi * KDL;
        for (uint32_t d = 0u; d < DL; d++) {
            const float *restrict dr = row + d * K;
            for (uint32_t k = 0u; k < K; k += 4u) *(float4u *)(raw[d] + k) += *(const float4u *)(dr + k) * x4;
        }
    }
    uint32_t sel = s->selectedOption % K;
    for (uint32_t d = 0u; d < DL; d++) {
        float blend = 0.0f, wNorm = 0.0f, fallback = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float mu = oak_tanh(raw[d][k]);
            if (!isfinite(mu)) mu = s->optionPolicyMean[k * D + d];
            s->optionPolicyMean[k * D + d] = mu;
            float om = isfinite(mu) ? mu : 0.0f;
            if (k == sel) fallback = om;
            float w = safe_f(s->keyboard[k]);
            blend = fmaf(w, om, blend);
            wNorm += fabsf(w);
        }
        float m0 = safe_f(s->optionPolicyMean[d]);
        if (isfinite(s->optionPolicyMean[d])) { blend += m0; wNorm += 1.0f; }
        s->policyMean[d] = (wNorm > 0.0f) ? (blend / wNorm) : fallback;
    }

    uint32_t actDim = s->actDim;
    if (s->isBox) {
        float sd = 1.0f / (float)(D > 1u ? D : 1u);
        u4 r0 = philox4x32(s->rngSeed, 2u, step, 0u, 0u, 0u);
        u4 r1 = philox4x32(s->rngSeed, 2u, step, 1u, 0u, 0u);
        uint32_t rawRng[6] = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y };
        float samples[H9B_DL];
        for (uint32_t d = 0u; d < actDim; d += 2u) {
            float u1 = fmaxf(u01(rawRng[d]), 1e-7f), u2 = u01(rawRng[d + 1u]);
            float rad = sqrtf(-2.0f * oak_log(u1)), s0, c0;
            oak_sincos(2.0f * OAK_PI * u2, &s0, &c0);
            float z[2] = { rad * c0, rad * s0 };
            for (uint32_t q = 0u; q < 2u && d + q < actDim; q++) {
                uint32_t dd = d + q;
                float mu = safe_f(s->policyMean[dd]);
                float smp = safe_f(mu + sd * z[q]);
                float cl = smp < -1.0f ? -1.0f : (smp > 1.0f ? 1.0f : smp);
                ctrl[dd] = cl;
                s->actionSignal[dd] = cl;
                samples[dd] = smp;
            }
        }
        float inv2s2 = 1.0f / (2.0f * sd * sd);
        for (uint32_t k = 0u; k < K; k++) {
            float acc = 0.0f;
            for (uint32_t d = 0u; d < actDim; d++) {
                float om = safe_f(s->optionPolicyMean[k * D + d]);
                s->creditStage[k * D + d] = (samples[d] - om) * (1.0f - om * om);
                float dB = samples[d] - safe_f(s->policyMean[d]);
                float dO = samples[d] - om;
                acc += dB * dB - dO * dO;
            }
            float ratio = oak_exp(acc * inv2s2);
            s->impStage[k] = isfinite(ratio) ? (ratio > (float)K ? (float)K : ratio) : 0.0f;
        }
    } else {
        uint32_t chosen = 0u;
        float bestM = safe_f(s->policyMean[0]);
        for (uint32_t d = 1u; d < actDim; d++) {
            float m = safe_f(s->policyMean[d]);
            if (m > bestM) { bestM = m; chosen = d; }
        }
        ctrl[0] = (float)chosen;
        for (uint32_t d = 1u; d < actDim; d++) ctrl[d] = 0.0f;
        for (uint32_t d = 0u; d < actDim; d++) s->actionSignal[d] = (d == chosen) ? 1.0f : 0.0f;
        float behZ = 0.0f;
        for (uint32_t d = 0u; d < actDim; d++) behZ += oak_exp(safe_f(s->policyMean[d]) - bestM);
        float behProb = 1.0f / fmaxf(behZ, FLT_MIN);
        for (uint32_t k = 0u; k < K; k++) {
            float maxOm = -FLT_MAX;
            for (uint32_t d = 0u; d < actDim; d++) {
                float om = safe_f(s->optionPolicyMean[k * D + d]);
                if (om > maxOm) maxOm = om;
            }
            float optZ = 0.0f, pi[H9B_DL];
            for (uint32_t d = 0u; d < actDim; d++) {
                pi[d] = oak_exp(safe_f(s->optionPolicyMean[k * D + d]) - maxOm);
                optZ += pi[d];
            }
            float invOptZ = 1.0f / fmaxf(optZ, FLT_MIN);
            for (uint32_t d = 0u; d < actDim; d++) {
                pi[d] *= invOptZ;
                s->creditStage[k * D + d] = ((d == chosen) ? 1.0f : 0.0f) - pi[d];
            }
            float ratio = pi[chosen] / fmaxf(behProb, 1e-6f);
            s->impStage[k] = ratio > (float)K ? (float)K : ratio;
        }
    }
}

__attribute__((noinline)) static void h9b_plan_learn(Hist9b *restrict s) {
    const uint32_t R = s->R, K = H9B_K, DL = s->DL, D = s->D, KDL = DL * K;
    uint32_t pSlot = 1u - s->stateSlot;
    const uint32_t *restrict pAct = s->actIdx + pSlot * H9B_ACT;
    const uint32_t *restrict cAct = s->actIdx + (1u - pSlot) * H9B_ACT;
    const float *restrict pSt = s->state + pSlot * R;
    const float *restrict cSt = s->state + (1u - pSlot) * R;

    float vsPrev[H9B_K] = {0}, vsDotA[H9B_K] = {0};
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t ip = pAct[a];
        float xp = pSt[ip];
        if (xp == 0.0f) continue;
        float4u xp4 = xp;
        const float *restrict vp = s->vStop + ip * K;
        const float *restrict ap = s->vsAux + ip * K;
        for (uint32_t k = 0u; k < K; k += 4u) {
            *(float4u *)(vsPrev + k) += *(const float4u *)(vp + k) * xp4;
            *(float4u *)(vsDotA + k) += *(const float4u *)(ap + k) * xp4;
        }
    }
    float mP1 = s->fcs[8], mP2 = s->fcs[9], mP3 = s->fcs[10];
    if (!isfinite(mP1) || mP1 < 0.0f) mP1 = 0.0f;
    for (uint32_t k = 0u; k < K; k++) {
        float cont = s->continuation[k];
        float bn = mP1 - 2.0f * cont * mP2 + cont * cont * mP3;
        if (!isfinite(bn) || bn < 0.0f) bn = 0.0f;
        float optRhoOld = isfinite(s->optRho[k]) ? s->optRho[k] : 0.0f;
        float imp = s->importance[k];
        if (!isfinite(imp) || imp < 0.0f) imp = 0.0f;
        float rTd = (s->rewBuf - s->rho) - optRhoOld;
        if (isfinite(rTd)) s->optRho[k] = optRhoOld + s->invR * rTd;
        float dTd = (k == 0u) ? 0.0f : 1.0f;
        float vTd = cont * s->vsNextC[k] + (1.0f - cont) * s->fcs[1] - vsPrev[k];
        uint32_t mfin = isfinite(rTd) && isfinite(vTd);
        s->optRewardTd[k] = isfinite(rTd) ? rTd : 0.0f;
        s->durationTd[k] = dTd;
        s->vsTd[k] = isfinite(vTd) ? vTd : 0.0f;
        s->vsDot[k] = isfinite(vsDotA[k]) ? vsDotA[k] : 0.0f;
        float sDen = fmaf(imp, bn, 1.0f), aDen = fmaf(imp, mP1, 1.0f);
        s->vsScale[k] = (isfinite(sDen) && sDen > 0.0f) ? (1.0f / sDen) : 0.0f;
        s->vsAuxScale[k] = (isfinite(aDen) && aDen > 0.0f) ? (1.0f / aDen) : 0.0f;
        float mErr = s->vsTd[k] * s->vsTd[k] + s->optRewardTd[k] * s->optRewardTd[k];
        if (mfin && isfinite(mErr)) s->prioOpt[k] = sqrtf(fmaxf(mErr, 0.0f));
        else { float db = fabsf(s->prioOpt[k]); s->prioOpt[k] = -(db > 0.0f ? db : 1.0f); }

        float adv = isfinite(s->actorAdv[k]) ? s->actorAdv[k] : 0.0f;
        metaopt_slot(s->alphaAct, s->betaAct, s->hAct, s->energyAct, k, adv, 1.0f, s->optAge[k], s->metaEta, s->invR, s->betaLo, s->invAge);
        float aAlpha = s->alphaAct[k] / (float)(D * 32u);
        for (uint32_t d = 0u; d < DL; d++) {
            float tg = safe_f(s->optionActorCredit[k * D + d]);
            float gs = imp * tg;
            float pDen = 1.0f + aAlpha * adv * adv * gs * gs * s->xNormPrev;
            float sc = (isfinite(pDen) && pDen > 0.0f) ? (1.0f / pDen) : 0.0f;
            float c = aAlpha * adv * gs * sc;
            s->polCoef[d * K + k] = isfinite(c) ? c : 0.0f;
        }
    }

    float4u imp4[8], hD4[8], sc4[8], td4[8], vD4[8], vsc4[8], vtd4[8], pE4[8], psc4[8], vE4[8], vasc4[8], cont4[8];
    float4u pc4[H9B_DL][8];
    float4u zero4 = 0.0f;
    for (uint32_t kb = 0u; kb < 8u; kb++) {
        uint32_t k = kb * 4u;
        float4u im = *(const float4u *)(s->importance + k);
        lane4u imM = (lane4u)((((lane4u)im & 0x7fffffffu) < 0x7f800000u) & (im > 0.0f));
        imp4[kb] = (float4u)((lane4u)im & imM);
        float4u ct = *(const float4u *)(s->continuation + k);
        lane4u ctM = (lane4u)(((lane4u)ct & 0x7fffffffu) < 0x7f800000u);
        cont4[kb] = (float4u)((lane4u)ct & ctM);
        hD4[kb] = *(const float4u *)(s->hDotPsi + k);
        sc4[kb] = *(const float4u *)(s->headScale + k);
        td4[kb] = *(const float4u *)(s->tdPsi + k);
        vD4[kb] = *(const float4u *)(s->vsDot + k);
        vsc4[kb] = *(const float4u *)(s->vsScale + k);
        vtd4[kb] = *(const float4u *)(s->vsTd + k);
        pE4[kb] = td4[kb] - hD4[kb];
        psc4[kb] = *(const float4u *)(s->psiAuxScale + k);
        vE4[kb] = vtd4[kb] - vD4[kb];
        vasc4[kb] = *(const float4u *)(s->vsAuxScale + k);
        for (uint32_t d = 0u; d < DL; d++) pc4[d][kb] = *(const float4u *)(s->polCoef + d * K + k);
    }
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t i = pAct[a];
        float xp = pSt[i], xc = cSt[i];
        if (xp == 0.0f && xc == 0.0f) continue;
        float4u xp4 = xp, xc4 = xc, aP4 = s->alphaPsi[i], aM4 = s->alphaModel[i];
        float *restrict prow = s->optPolicy + i * KDL;
        if (xp != 0.0f) {
            for (uint32_t d = 0u; d < DL; d++) {
                float *restrict pd = prow + d * K;
                for (uint32_t kb = 0u; kb < 8u; kb++) {
                    float4u w = *(const float4u *)(pd + kb * 4u);
                    *(float4u *)(pd + kb * 4u) = keepFinite4(w, w + pc4[d][kb] * xp4);
                }
            }
        }
        float *restrict psir = s->psi + i * K;
        float *restrict psiar = s->psiAux + i * K;
        float *restrict vsr = s->vStop + i * K;
        float *restrict vsar = s->vsAux + i * K;
        for (uint32_t kb = 0u; kb < 8u; kb++) {
            uint32_t k = kb * 4u;
            lane4u posC = (lane4u)(cont4[kb] > zero4);
            float4u gPsi = (float4u)((((lane4u)(hD4[kb] * (xp4 - cont4[kb] * xc4))) & posC) | (((lane4u)(td4[kb] * xp4)) & ~posC));
            float4u w = *(const float4u *)(psir + k);
            float4u wn = w + aP4 * imp4[kb] * gPsi * sc4[kb];
            if (kb == 0u) wn[0] = w[0];
            *(float4u *)(psir + k) = keepFinite4(w, wn);

            float4u h = *(const float4u *)(psiar + k);
            float4u hn = h + aP4 * imp4[kb] * pE4[kb] * xp4 * psc4[kb];
            if (kb == 0u) hn[0] = h[0];
            *(float4u *)(psiar + k) = keepFinite4(h, hn);

            float4u gv = (float4u)((((lane4u)(vD4[kb] * (xp4 - cont4[kb] * xc4))) & posC) | (((lane4u)(vtd4[kb] * xp4)) & ~posC));
            float4u vw = *(const float4u *)(vsr + k);
            *(float4u *)(vsr + k) = keepFinite4(vw, vw + aM4 * imp4[kb] * gv * vsc4[kb]);
            float4u vh = *(const float4u *)(vsar + k);
            *(float4u *)(vsar + k) = keepFinite4(vh, vh + aM4 * imp4[kb] * vE4[kb] * xp4 * vasc4[kb]);
        }
    }
    for (uint32_t a = H9B_CORE; a < H9B_ACT; a++) {
        uint32_t i = cAct[a];
        if (in_prev_active(pAct, i) || cSt[i] == 0.0f) continue;
        float4u xc4 = cSt[i], aP4 = s->alphaPsi[i], aM4 = s->alphaModel[i];
        float *restrict psir = s->psi + i * K;
        float *restrict vsr = s->vStop + i * K;
        for (uint32_t kb = 0u; kb < 8u; kb++) {
            uint32_t k = kb * 4u;
            lane4u posC = (lane4u)(cont4[kb] > zero4);
            float4u m = imp4[kb] * (-cont4[kb] * xc4);
            float4u w = *(const float4u *)(psir + k);
            float4u wn = w + (float4u)((lane4u)(aP4 * hD4[kb] * m * sc4[kb]) & posC);
            if (kb == 0u) wn[0] = w[0];
            *(float4u *)(psir + k) = keepFinite4(w, wn);
            float4u vw = *(const float4u *)(vsr + k);
            *(float4u *)(vsr + k) = keepFinite4(vw, vw + (float4u)((lane4u)(aM4 * vD4[kb] * m * vsc4[kb]) & posC));
        }
    }
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t ip = pAct[a];
        float dv = s->td * pSt[ip] * s->valueScale + s->planTd * cSt[ip] * s->planScale;
        s->valueW[ip] = keepFinite(s->valueW[ip], s->valueW[ip] + s->alpha[ip] * dv);
    }
    for (uint32_t a = H9B_CORE; a < H9B_ACT; a++) {
        uint32_t ic = cAct[a];
        if (in_prev_active(pAct, ic)) continue;
        float dv = s->planTd * cSt[ic] * s->planScale;
        s->valueW[ic] = keepFinite(s->valueW[ic], s->valueW[ic] + s->alpha[ic] * dv);
    }
    for (uint32_t i = 0u; i < R; i++) {
        float acc = s->dynaAcc[i];
        if (acc != 0.0f && isfinite(acc)) {
            s->valueW[i] = keepFinite(s->valueW[i], s->valueW[i] + s->alpha[i] * acc);
            s->dynaAcc[i] = 0.0f;
        }
    }
}

__attribute__((noinline)) static void h9b_dyna(Hist9b *restrict s) {
    const uint32_t R = s->R, K = H9B_K;
    uint32_t pSlot = 1u - s->stateSlot;
    const uint32_t *restrict pAct = s->actIdx + pSlot * H9B_ACT;
    const uint32_t *restrict cAct = s->actIdx + (1u - pSlot) * H9B_ACT;
    const float *restrict pSt = s->state + pSlot * R;
    const float *restrict cSt = s->state + (1u - pSlot) * R;

    uint32_t written = s->stepCount < R ? s->stepCount : R;
    uint32_t part = R / 32u;
    uint32_t kbBest = 0u; float kbw = -FLT_MAX;
    for (uint32_t k = 0u; k < K; k++) {
        float w = s->keyboard[k];
        if (isfinite(w) && w > kbw) { kbw = w; kbBest = k; }
    }
    uint32_t selK = s->selectedOption % K;
    for (uint32_t tid = 0u; tid < 32u; tid++) {
        uint32_t bestSlot = 0xffffffffu; float bestPrio = -1.0f;
        uint32_t lo = tid * part;
        for (uint32_t rs = lo; rs < lo + part && rs < written; rs++) {
            float p = isfinite(s->dynaTd[rs]) ? s->dynaTd[rs] : 0.0f;
            if (p > bestPrio) { bestPrio = p; bestSlot = rs; }
        }
        float d = 0.0f;
        if (bestSlot != 0xffffffffu) {
            const uint32_t *restrict ri = s->ringIdx + bestSlot * 32u;
            const float *restrict rv = s->ring + bestSlot * 64u;
            float vX = 0.0f, xmNorm = 0.0f;
            uint32_t c3 = (s->stepCount + tid) % K;
            uint32_t cand[4] = { 0u, selK, kbBest, c3 };
            uint32_t uCols[3] = { 0u, 0u, 0u }, nCols = 0u, cSlot[4] = { 0u, 0u, 0u, 0u };
            for (uint32_t c = 1u; c < 4u; c++) {
                uint32_t kk = cand[c];
                if (kk == 0u) continue;
                uint32_t pos = nCols;
                for (uint32_t u = 0u; u < nCols; u++) {
                    if (uCols[u] == kk) { pos = u; break; }
                }
                if (pos == nCols) uCols[nCols++] = kk;
                cSlot[c] = pos;
            }
            float u1[3] = { 0.0f, 0.0f, 0.0f }, u2[3] = { 0.0f, 0.0f, 0.0f };
            if (nCols == 0u) {
                for (uint32_t a = 0u; a < H9B_CORE; a++) {
                    float xv = rv[a];
                    if (xv == 0.0f) continue;
                    vX = fmaf(s->valueW[a], xv, vX);
                    float ai = s->alpha[a];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                }
                for (uint32_t a = 0u; a < 32u; a++) {
                    float xv = rv[H9B_CORE + a];
                    if (xv == 0.0f) continue;
                    uint32_t fi = ri[a];
                    vX = fmaf(s->valueW[fi], xv, vX);
                    float ai = s->alpha[fi];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                }
            } else if (nCols == 1u) {
                uint32_t k0 = uCols[0];
                float a10 = 0.0f, a20 = 0.0f;
                for (uint32_t a = 0u; a < H9B_CORE; a++) {
                    float xv = rv[a];
                    if (xv == 0.0f) continue;
                    vX = fmaf(s->valueW[a], xv, vX);
                    float ai = s->alpha[a];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                    uint32_t row = a * K;
                    a10 = fmaf(s->vStop[row + k0], xv, a10);
                    a20 = fmaf(s->vStop2[row + k0], xv, a20);
                }
                for (uint32_t a = 0u; a < 32u; a++) {
                    float xv = rv[H9B_CORE + a];
                    if (xv == 0.0f) continue;
                    uint32_t fi = ri[a];
                    vX = fmaf(s->valueW[fi], xv, vX);
                    float ai = s->alpha[fi];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                    uint32_t row = fi * K;
                    a10 = fmaf(s->vStop[row + k0], xv, a10);
                    a20 = fmaf(s->vStop2[row + k0], xv, a20);
                }
                u1[0] = a10; u2[0] = a20;
            } else if (nCols == 2u) {
                uint32_t k0 = uCols[0], k1 = uCols[1];
                float a10 = 0.0f, a20 = 0.0f, a11 = 0.0f, a21 = 0.0f;
                for (uint32_t a = 0u; a < H9B_CORE; a++) {
                    float xv = rv[a];
                    if (xv == 0.0f) continue;
                    vX = fmaf(s->valueW[a], xv, vX);
                    float ai = s->alpha[a];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                    uint32_t row = a * K;
                    const float *restrict vs = s->vStop + row;
                    const float *restrict vs2 = s->vStop2 + row;
                    a10 = fmaf(vs[k0], xv, a10); a20 = fmaf(vs2[k0], xv, a20);
                    a11 = fmaf(vs[k1], xv, a11); a21 = fmaf(vs2[k1], xv, a21);
                }
                for (uint32_t a = 0u; a < 32u; a++) {
                    float xv = rv[H9B_CORE + a];
                    if (xv == 0.0f) continue;
                    uint32_t fi = ri[a];
                    vX = fmaf(s->valueW[fi], xv, vX);
                    float ai = s->alpha[fi];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                    uint32_t row = fi * K;
                    const float *restrict vs = s->vStop + row;
                    const float *restrict vs2 = s->vStop2 + row;
                    a10 = fmaf(vs[k0], xv, a10); a20 = fmaf(vs2[k0], xv, a20);
                    a11 = fmaf(vs[k1], xv, a11); a21 = fmaf(vs2[k1], xv, a21);
                }
                u1[0] = a10; u2[0] = a20; u1[1] = a11; u2[1] = a21;
            } else {
                uint32_t k0 = uCols[0], k1 = uCols[1], k2 = uCols[2];
                float a10 = 0.0f, a20 = 0.0f, a11 = 0.0f, a21 = 0.0f, a12 = 0.0f, a22 = 0.0f;
                for (uint32_t a = 0u; a < H9B_CORE; a++) {
                    float xv = rv[a];
                    if (xv == 0.0f) continue;
                    vX = fmaf(s->valueW[a], xv, vX);
                    float ai = s->alpha[a];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                    uint32_t row = a * K;
                    const float *restrict vs = s->vStop + row;
                    const float *restrict vs2 = s->vStop2 + row;
                    a10 = fmaf(vs[k0], xv, a10); a20 = fmaf(vs2[k0], xv, a20);
                    a11 = fmaf(vs[k1], xv, a11); a21 = fmaf(vs2[k1], xv, a21);
                    a12 = fmaf(vs[k2], xv, a12); a22 = fmaf(vs2[k2], xv, a22);
                }
                for (uint32_t a = 0u; a < 32u; a++) {
                    float xv = rv[H9B_CORE + a];
                    if (xv == 0.0f) continue;
                    uint32_t fi = ri[a];
                    vX = fmaf(s->valueW[fi], xv, vX);
                    float ai = s->alpha[fi];
                    if (isfinite(ai) && ai > 0.0f) xmNorm = fmaf(ai * xv, xv, xmNorm);
                    uint32_t row = fi * K;
                    const float *restrict vs = s->vStop + row;
                    const float *restrict vs2 = s->vStop2 + row;
                    a10 = fmaf(vs[k0], xv, a10); a20 = fmaf(vs2[k0], xv, a20);
                    a11 = fmaf(vs[k1], xv, a11); a21 = fmaf(vs2[k1], xv, a21);
                    a12 = fmaf(vs[k2], xv, a12); a22 = fmaf(vs2[k2], xv, a22);
                }
                u1[0] = a10; u2[0] = a20; u1[1] = a11; u2[1] = a21; u1[2] = a12; u2[2] = a22;
            }
            float bq = -FLT_MAX, bdis = 0.0f;
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t kk = cand[c];
                float v1 = u1[cSlot[c]], v2 = u2[cSlot[c]];
                float q = (kk == 0u) ? vX : 0.5f * (v1 + v2);
                float dis = (kk == 0u) ? 0.0f : fabsf(v1 - v2);
                if (isfinite(q) && q > bq) { bq = q; bdis = isfinite(dis) ? dis : 1e6f; }
            }
            if (bq > -FLT_MAX && isfinite(vX)) {
                d = (bq - vX) / (1.0f + bdis);
                float den = 1.0f + xmNorm + s->invR * d * d + bdis;
                d = (isfinite(d) && den > 0.0f) ? (d / den) * s->invK : 0.0f;
                s->dynaTd[bestSlot] = fabsf(d) * (float)K;
            }
        }
        if (d != 0.0f && bestSlot != 0xffffffffu) {
            const uint32_t *ri = s->ringIdx + bestSlot * 32u;
            const float *rv = s->ring + bestSlot * 64u;
            for (uint32_t a = 0u; a < H9B_CORE; a++) s->dynaAcc[a] += d * rv[a];
            for (uint32_t a = 0u; a < 32u; a++) s->dynaAcc[ri[a]] += d * rv[H9B_CORE + a];
        }
    }

    float vsP2[H9B_K] = {0}, vsN2[H9B_K] = {0};
    float vX2 = 0.0f, xNormP2 = 0.0f;
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t ip = pAct[a], ic = cAct[a];
        float xp = pSt[ip], xc = cSt[ic];
        if (xp != 0.0f) {
            float4u xp4 = xp;
            const float *restrict vp = s->vStop2 + ip * K;
            for (uint32_t k = 0u; k < K; k += 4u) *(float4u *)(vsP2 + k) += *(const float4u *)(vp + k) * xp4;
            float am = s->alphaModel[ip];
            if (isfinite(am) && am > 0.0f) xNormP2 = fmaf(am * xp, xp, xNormP2);
        }
        if (xc != 0.0f) {
            float4u xc4 = xc;
            const float *restrict vn = s->vStop2 + ic * K;
            for (uint32_t k = 0u; k < K; k += 4u) *(float4u *)(vsN2 + k) += *(const float4u *)(vn + k) * xc4;
            vX2 = fmaf(s->valueW[ic], xc, vX2);
        }
    }
    for (uint32_t k = 0u; k < K; k++) {
        float cont = isfinite(s->continuation[k]) ? s->continuation[k] : 0.0f;
        float imp = s->importance[k];
        if (!isfinite(imp) || imp < 0.0f) imp = 0.0f;
        float vtd2 = cont * vsN2[k] + (1.0f - cont) * vX2 - vsP2[k];
        if (!isfinite(vtd2)) vtd2 = 0.0f;
        float scS = fmaf(imp, xNormP2, 1.0f);
        scS = (isfinite(scS) && scS > 0.0f) ? (1.0f / scS) : 0.0f;
        s->dynaC[k] = imp * vtd2 * scS;
    }
    float4u dc4[8];
    for (uint32_t kb = 0u; kb < 8u; kb++) dc4[kb] = *(const float4u *)(s->dynaC + kb * 4u);
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t ip = pAct[a];
        if (pSt[ip] == 0.0f) continue;
        float4u aM4 = s->alphaModel[ip] * pSt[ip];
        float *restrict v2r = s->vStop2 + ip * K;
        for (uint32_t kb = 0u; kb < 8u; kb++) {
            float4u w = *(const float4u *)(v2r + kb * 4u);
            *(float4u *)(v2r + kb * 4u) = keepFinite4(w, w + aM4 * dc4[kb]);
        }
    }
}

__attribute__((noinline)) static void h9b_analytics(Hist9b *restrict s) {
    const uint32_t R = s->R, K = H9B_K, DL = s->DL, D = s->D, KDL = DL * K;
    const float obsFloor = 1.0f / (float)(s->O > 1u ? s->O : 1u);
    const uint32_t traceSpan = s->traceLevels * s->O;
    uint32_t pSlot = 1u - s->stateSlot;
    const uint32_t *restrict pAct = s->actIdx + pSlot * H9B_ACT;
    const float *restrict pSt = s->state + pSlot * R;
    const float *restrict cSt = s->state + (1u - pSlot) * R;
    uint32_t selected = s->selectedOption % K;

    uint32_t tPrev = s->stepCount - 1u;
    float invT = track_rate(tPrev, R);
    float absPl = fabsf(s->td) + fabsf(s->planTd);
    uint32_t metaSlot = tPrev % 32u;
    uint32_t kSlot = tPrev % K;
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t rf = s->optFeature[k] % R;
        float *sc = s->optFeatScr + rf * 3u;
        float pu = fabsf(s->tdPsi[k]), km = fabsf(s->keyboard[k]);
        float mu = km * fabsf(s->planTd);
        float ip = s->importance[k] > 0.0f ? s->importance[k] : 0.0f;
        float ku = km * (fabsf(s->actorAdv[k]) + ip);
        if (isfinite(pu)) sc[0] += pu;
        if (isfinite(mu)) sc[1] += mu;
        if (isfinite(ku)) sc[2] += ku;
    }
    for (uint32_t a = 0u; a < H9B_ACT; a++) {
        uint32_t i = pAct[a];
        const float *sc = s->optFeatScr + i * 3u;
        float psiS = sc[0], modS = sc[1], keyS = sc[2];
        float actLoad = 0.0f;
        for (uint32_t d = 0u; d < DL; d++) actLoad += fabsf(s->optPolicy[i * KDL + d * K + selected]);
        float load = fabsf(pSt[i]) * (fabsf(s->valueW[i]) + actLoad);
        if (!isfinite(load)) load = 0.0f;
        float g = fabsf(absPl * pSt[i]) + fabsf((psiS + modS + keyS) * pSt[i]) + load;
        s->utilFeat[i] += invT * (g - s->utilFeat[i]);
        float hw = isfinite(s->bonusW[i]) ? s->bonusW[i] : 0.0f;
        if (isfinite(s->valueW[i]) && s->valueW[i] > hw) s->bonusW[i] = s->valueW[i];
        uint32_t age = s->featureAge[i];
        metaopt_slot(s->alpha, s->beta, s->hMeta, s->gradEnergy, i, s->td, pSt[i], age, s->metaEta, s->invR, s->betaLo, s->invAge);
        if (a == metaSlot) {
            metaopt_slot(s->alphaPsi, s->betaPsi, s->hPsi, s->gradEnergyPsi, i, s->tdPsi[kSlot], pSt[i], age, s->metaEta, s->invR, s->betaLo, s->invAge);
            metaopt_slot(s->alphaModel, s->betaModel, s->hModel, s->gradEnergyModel, i, s->optRewardTd[kSlot], pSt[i], age, s->metaEta, s->invR, s->betaLo, s->invAge);
        }
    }
    for (uint32_t k = 0u; k < K; k++) {
        float *sc = s->optFeatScr + (s->optFeature[k] % R) * 3u;
        sc[0] = 0.0f; sc[1] = 0.0f; sc[2] = 0.0f;
    }
    for (uint32_t k = 0u; k < K; k++) {
        float err = isfinite(s->prioOpt[k]) ? s->prioOpt[k] : 0.0f;
        float u = s->tdPsi[k] * s->tdPsi[k] + fabsf(s->keyboard[k]) * (fabsf(s->planTd) + fabsf(s->actorAdv[k])) - err;
        s->utilOpt[k] += invT * (u - s->utilOpt[k]);
    }
    float fitMean = 0.0f;
    for (uint32_t k = 0u; k < K; k++) fitMean += isfinite(s->optFit[k]) ? s->optFit[k] : 0.0f;
    fitMean *= s->invK;
    float consRate = s->invR * s->invK / (1.0f + (isfinite(s->xNormPrev) && s->xNormPrev > 0.0f ? s->xNormPrev : 0.0f));
    for (uint32_t d = 0u; d < DL; d++) {
        float m0 = safe_f(s->optionPolicyMean[d]), dir = 0.0f;
        for (uint32_t k = 1u; k < K; k++) {
            float cf = safe_f(s->optFit[k]) - fitMean;
            dir = fmaf(cf, safe_f(s->optionPolicyMean[k * D + d]) - m0, dir);
        }
        dir = isfinite(dir) ? (dir / (1.0f + fabsf(dir))) : 0.0f;
        float rc = consRate * dir;
        for (uint32_t a = 0u; a < H9B_ACT; a++) {
            uint32_t i = pAct[a];
            float w0 = s->optPolicy[i * KDL + d * K];
            s->optPolicy[i * KDL + d * K] = keepFinite(w0, w0 + rc * pSt[i]);
        }
    }

    uint32_t halfStart = (tPrev & 2u) != 0u ? 1u : 0u;
    for (uint32_t n = halfStart; n < R; n += 2u) {
        uint32_t kind = s->nurKind[n] & 3u;
        float raw;
        if (kind == 3u) raw = traceSpan > 0u ? s->obsTraceMulti[s->nurParentA[n] % traceSpan] : 0.0f;
        else {
            float a = pSt[s->nurParentA[n] % R], b = pSt[s->nurParentB[n] % R];
            raw = (kind == 0u) ? (a * b) : (kind == 1u) ? ((a + b) * 0.7071067811865475f) : (a * (b - a));
        }
        uint32_t age = s->nurAge[n];
        float rate = (age < R) ? s->invAge[age] : s->invR;
        float *ns = s->nurStats + n * 4u;
        ns[0] += rate * (raw - ns[0]);
        ns[1] += rate * (raw * raw - ns[1]);
        float var = fmaxf(ns[1] - ns[0] * ns[0], 0.0f);
        float ridge = (age < s->O) ? s->invAge[age] : obsFloor;
        float xt = (raw - ns[0]) / sqrtf(var + ridge);
        float sig = fabsf(s->td * xt) + fabsf(s->planTd * xt);
        if (isfinite(sig)) { ns[2] += invT * (sig - ns[2]); ns[3] += invT * (sig * sig - ns[3]); }
        if (age < 0xffffffffu) age += 1u;
        s->nurAge[n] = age;
        float uN = ns[2], lcb = -FLT_MAX;
        if (age >= R && isfinite(uN)) {
            float varU = fmaxf(ns[3] - uN * uN, 0.0f);
            float v = uN - sqrtf(varU * s->invR);
            if (isfinite(v)) lcb = v;
        }
        s->lcbScr[n] = lcb;
    }
    for (uint32_t k = 0u; k < K; k++) {
        float u = s->utilOpt[k] + fabsf(s->keyboard[k]);
        if (isfinite(u)) s->optUseByFeat[s->optFeature[k] % R] += u;
    }
    for (uint32_t i = s->anchorCount + halfStart; i < R; i += 2u) {
        float *e4 = s->eligScr + i * 4u;
        if (s->featureAge[i] < R) { e4[0] = 0.0f; e4[1] = 0.0f; e4[2] = 0.0f; e4[3] = 0.0f; continue; }
        uint32_t pa = s->featureParentA[i] % R;
        float u = safe_f(s->utilFeat[i]), red = safe_f(fabsf(cSt[i] * cSt[pa]));
        float du = safe_f(s->optUseByFeat[i] + fabsf(s->valueW[i]));
        e4[0] = u; e4[1] = red; e4[2] = du; e4[3] = 1.0f;
    }
    for (uint32_t k = 0u; k < K; k++) s->optUseByFeat[s->optFeature[k] % R] = 0.0f;
}

void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step,
             const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane; (void)env; (void)seed; (void)done;
    Hist9b *s = (Hist9b *)state;
    const float rew = (step == 0u) ? 0.0f : reward;
    h9b_encode(s, obs, rew);
    h9b_replace(s, rew);
    h9b_emit_sample(s, step, ctrl);
    h9b_plan_learn(s);
    h9b_dyna(s);
    h9b_analytics(s);
}
