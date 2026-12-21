#include "policy.h"
#include "portable.h"
#include <math.h>
#include <string.h>

typedef float float4u __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t lane4u __attribute__((ext_vector_type(4), aligned(4)));

static inline float4u keepFinite4(float4u old_w, float4u new_w) {
    lane4u fin = (lane4u)(((lane4u)new_w & 0x7fffffffu) < 0x7f800000u);
    return (float4u)(((lane4u)new_w & fin) | ((lane4u)old_w & ~fin));
}

static inline float hsum4(float4u v) {
    return (v[0] + v[1]) + (v[2] + v[3]);
}

static inline float safe_w(float old_w, float new_w) {
    return isfinite(new_w) ? new_w : old_w;
}

static inline float safe_f(float x) {
    return isfinite(x) ? x : 0.0f;
}

#define H98_O OAK_ENV_OBS_MAX
#define H98_R 32u
#define H98_D 12u
#define H98_TL 4u

typedef struct {
    uint32_t O, actDim, D, R, K, RP, traceLevels, anchorCount, isBox;
    uint32_t stepCount, stateSlot, selectedOption;
    float invR, invK, metaEta, rho, valueGauge, td, planTd;
    uint64_t rngState;

    float valueW[H98_R];
    float psi[H98_R * H98_R];
    float optPolicy[H98_R * H98_D * H98_R];
    float optReward[H98_R * H98_R];
    float optTransition[H98_R * H98_R * H98_R];
    float optDuration[H98_R * H98_R];

    float observationMean[H98_O];
    float obsSM[H98_O];
    float obsTraceMulti[H98_TL * H98_O];
    float state[2u * H98_R];

    float policyMean[H98_D];
    float actionSignal[H98_D];
    float optionActorCredit[H98_R * H98_D];
    float optionPolicyMean[H98_R * H98_D];
    float importance[H98_R];

    float tdPsi[H98_R];
    float utilFeat[H98_R];
    float utilOpt[H98_R];
    float bonusW[H98_R];
    float featureMean[H98_R];
    float featureSM[H98_R];

    float alpha[H98_R];
    float beta[H98_R];
    float hMeta[H98_R];
    float gradEnergy[H98_R];

    float alphaPsi[H98_R];
    float betaPsi[H98_R];
    float hPsi[H98_R];
    float gradEnergyPsi[H98_R];

    float alphaModel[H98_R];
    float betaModel[H98_R];
    float hModel[H98_R];
    float gradEnergyModel[H98_R];

    float actorAdv[H98_R];
    float optRewardTd[H98_R];
    float headDenom[H98_R];
    float durationTd[H98_R];
    float durationHat[H98_R];
    float prioOpt[H98_R];
    float continuation[H98_R];
    float keyboard[H98_R];
    float modelDenom[H98_R];

    uint32_t optFeature[H98_R];
    uint32_t featureAge[H98_R];
    uint32_t optAge[H98_R];
    uint32_t featureParentA[H98_R];
    uint32_t featureParentB[H98_R];
    uint32_t featureKind[H98_R];
    uint32_t featureBirthCount[H98_R];
    uint32_t badFeatureAge[H98_R];
} Hist98a;

static inline float track_rate(uint32_t step, uint32_t cap) {
    float a = 1.0f / ((float)step + 1.0f);
    float b = 1.0f / (float)(cap > 1u ? cap : 1u);
    return a > b ? a : b;
}

static inline float decode_duration(float raw) {
    return isfinite(raw) ? fmaxf(1.0f, raw) : 1.0f;
}

static inline float nextU01(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ull;
    uint64_t z = *s;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    z ^= z >> 31u;
    return (float)(z >> 40u) * (1.0f / (float)(1u << 24u));
}

static inline float nextNormal(uint64_t *s) {
    float u1 = fmaxf(nextU01(s), 1e-7f);
    float u2 = nextU01(s);
    float sn, cs;
    oak_sincos(2.0f * OAK_PI * u2, &sn, &cs);
    return sqrtf(-2.0f * oak_log(u1)) * cs;
}

static inline void metaopt_slot(float *alpha, float *beta, float *h, float *energy,
                                uint32_t i, float signal, float x,
                                uint32_t age, float metaEta, float decay) {
    if (!isfinite(signal) || !isfinite(x)) return;
    float aOld = alpha[i];
    float hOld = h[i];
    float grad = signal * x;
    float metaGrad = grad * hOld;
    float geRate = 1.0f / ((float)age + 1.0f);
    float geOld = energy[i];
    float geNew = geOld + geRate * (metaGrad * metaGrad - geOld);
    energy[i] = safe_w(geOld, geNew);
    float ridge = 1.0f / ((float)age + 1.0f);
    float normGrad = metaGrad / sqrtf(fmaxf(energy[i], 0.0f) + ridge);
    float bOld = beta[i];
    float bNew = bOld + metaEta * normGrad;
    beta[i] = safe_w(bOld, bNew);
    alpha[i] = safe_w(aOld, oak_exp(beta[i]));
    float curvature = x * x;
    float traceDecay = (1.0f - decay) * (1.0f - aOld * curvature);
    h[i] = safe_w(hOld, traceDecay * hOld + aOld * grad);
}

uint32_t oak_stateWords(void) {
    return (uint32_t)((sizeof(Hist98a) + sizeof(uint32_t) - 1u) / sizeof(uint32_t));
}

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)lane;
    (void)obs;
    Hist98a *s = (Hist98a *)state;
    memset(s, 0, sizeof *s);
    uint32_t O = env_obs(env);
    uint32_t actDim = env_actions(env);
    uint32_t isBox = env_box(env);
    uint32_t D = isBox ? (2u * actDim) : actDim;
    uint32_t R = O;
    if (2u * D > R) R = 2u * D;
    if (R < 2u) R = 2u;
    if (R > H98_R) R = H98_R;
    uint32_t RP = (R + 3u) & ~3u;
    int tr = (int)log2((double)(O > 1u ? O : 1u)) + 1;
    uint32_t traceLevels = tr > 1 ? (uint32_t)(tr - 1) : 0u;
    if (traceLevels > H98_TL) traceLevels = H98_TL;
    uint32_t anchors = O > D ? O : D;
    if (anchors < 1u) anchors = 1u;
    if (anchors > R) anchors = R;

    s->O = O;
    s->actDim = actDim;
    s->D = D;
    s->R = R;
    s->K = R;
    s->RP = RP;
    s->traceLevels = traceLevels;
    s->anchorCount = anchors;
    s->isBox = isBox;
    s->invR = 1.0f / (float)R;
    s->invK = 1.0f / (float)R;
    s->metaEta = s->invR / (float)(R + D > 1u ? R + D : 1u);
    s->rngState = (uint64_t)seed * 0x9e3779b97f4a7c15ull + 1ull;

    float inv = 1.0f / sqrtf((float)R);
    float alpha = 1.0f / (float)(O > 1u ? O : 1u);
    float beta = logf(alpha);
    for (uint32_t i = 0u; i < R; i++) {
        s->psi[i * RP + i] = inv;
        s->optFeature[i] = i;
        s->featureParentA[i] = i % anchors;
        s->featureParentB[i] = (i * 7u + 3u) % anchors;
        s->featureKind[i] = i % 3u;
        s->utilOpt[i] = (float)R;
        s->importance[i] = 1.0f;
        s->alpha[i] = alpha; s->beta[i] = beta;
        s->alphaPsi[i] = alpha; s->betaPsi[i] = beta;
        s->alphaModel[i] = alpha; s->betaModel[i] = beta;
    }
    float basis = 1.0f / (float)(D > 1u ? D : 1u);
    for (uint32_t k = 0u; k < R; k++) {
        uint32_t slot = k % (D > 1u ? D : 1u);
        float sign = ((k / (D > 1u ? D : 1u)) % 2u == 0u) ? 1.0f : -1.0f;
        s->optPolicy[(k * D + slot) * RP] = sign * basis;
    }
}

void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step,
             const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane;
    (void)env;
    (void)seed;
    (void)done;
    Hist98a *s = (Hist98a *)state;
    const uint32_t O = s->O, D = s->D, R = s->R, K = s->K, RP = s->RP;
    const uint32_t actDim = s->actDim;
    const uint32_t stepCount = s->stepCount;
    const float rew = (step == 0u) ? 0.0f : reward;

    float stdObs[H98_O];
    float obsRate = track_rate(stepCount, O);
    float obsDenomFloor = 1.0f / (float)(O > 1u ? O : 1u);
    for (uint32_t o = 0u; o < O; o++) {
        float x = obs[o];
        if (isfinite(x)) {
            s->observationMean[o] += obsRate * (x - s->observationMean[o]);
            s->obsSM[o] += obsRate * (x * x - s->obsSM[o]);
        }
        float mean = s->observationMean[o];
        float var = fmaxf(s->obsSM[o] - mean * mean, 0.0f);
        float st = (x - mean) / sqrtf(var + obsDenomFloor);
        stdObs[o] = st;
        for (uint32_t m = 1u; m <= s->traceLevels; m++) {
            uint32_t slot = (m - 1u) * O + o;
            float rate = 1.0f / (float)(1u << m);
            s->obsTraceMulti[slot] += rate * (st - s->obsTraceMulti[slot]);
        }
    }

    const float *restrict prev = s->state + s->stateSlot * H98_R;
    float *restrict curr = s->state + (1u - s->stateSlot) * H98_R;
    uint32_t obsSpan = (s->traceLevels + 1u) * O;
    uint32_t linWidth = obsSpan + D + K + 2u;
    for (uint32_t i = 0u; i < R; i++) {
        float raw = 0.0f;
        uint32_t directBias = 0u;
        if (i < s->anchorCount) {
            uint32_t wm1 = linWidth > 1u ? (linWidth - 1u) : 1u;
            uint32_t ch = (i == 0u) ? (linWidth - 1u) : (((i * wm1) / s->anchorCount) % wm1);
            if (ch < O) raw = stdObs[ch];
            else if (ch < obsSpan) raw = s->obsTraceMulti[ch - O];
            else {
                uint32_t tail = ch - obsSpan;
                if (tail < D) raw = s->actionSignal[tail];
                else {
                    tail -= D;
                    if (tail < K) raw = s->keyboard[tail];
                    else if (tail == K) raw = rew;
                    else raw = 1.0f;
                }
            }
            directBias = (ch + 1u == linWidth) ? 1u : 0u;
        } else {
            uint32_t pa = s->featureParentA[i] % R;
            uint32_t pb = s->featureParentB[i] % R;
            float a = prev[pa], b = prev[pb];
            uint32_t kind = s->featureKind[i] % 3u;
            if (kind == 0u) raw = a * b;
            else if (kind == 1u) raw = (a + b) * 0.7071067811865475f;
            else raw = a * (b - a);
        }
        if (directBias) {
            curr[i] = 1.0f;
            continue;
        }
        uint32_t age = s->featureAge[i];
        float rate = fmaxf(1.0f / ((float)age + 1.0f), s->invR);
        s->featureMean[i] += rate * (raw - s->featureMean[i]);
        s->featureSM[i] += rate * (raw * raw - s->featureSM[i]);
        float var = fmaxf(s->featureSM[i] - s->featureMean[i] * s->featureMean[i], 0.0f);
        float ridge = 1.0f / ((float)age + 1.0f);
        float x = (raw - s->featureMean[i]) / sqrtf(var + ridge);
        curr[i] = isfinite(x) ? x : prev[i];
    }

    float4u vPrev4 = 0.0f, vCurr4 = 0.0f;
    for (uint32_t i = 0u; i < RP; i += 4u) {
        float4u w = *(const float4u *)(s->valueW + i);
        vPrev4 += w * *(const float4u *)(prev + i);
        vCurr4 += w * *(const float4u *)(curr + i);
    }
    float vPrev = hsum4(vPrev4), vCurr = hsum4(vCurr4);
    float gauge = isfinite(s->valueGauge) ? s->valueGauge : 0.0f;
    float vPrevG = vPrev - gauge;
    float vCurrG = vCurr - gauge;

    float rhoOld = s->rho;
    float rewardC = rew - rhoOld;
    float delta = rewardC + vCurrG - vPrevG;
    if (!isfinite(delta)) delta = 0.0f;
    s->td = delta;
    float rhoNew = rhoOld + s->invR * delta;
    if (isfinite(rhoNew)) s->rho = rhoNew;

    float alphaTraceNorm = 0.0f, modelTraceNorm = 0.0f;
    for (uint32_t i = 0u; i < R; i++) {
        float x = prev[i];
        if (!isfinite(x)) continue;
        float xx = x * x;
        float av = s->alpha[i], am = s->alphaModel[i];
        if (isfinite(av) && av > 0.0f) alphaTraceNorm = fmaf(av, xx, alphaTraceNorm);
        if (isfinite(am) && am > 0.0f) modelTraceNorm = fmaf(am, xx, modelTraceNorm);
    }
    if (!isfinite(alphaTraceNorm) || alphaTraceNorm <= 0.0f) alphaTraceNorm = 0.0f;
    if (!isfinite(modelTraceNorm) || modelTraceNorm <= 0.0f) modelTraceNorm = 0.0f;

    float qAdvArr[H98_R];
    float contArr[H98_R];
    float rHatArr[H98_R];
    float lRawArr[H98_R];
    float nHatMat[H98_R * H98_R];
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t feat = s->optFeature[k] % R;
        const float *restrict pr = s->psi + k * RP;
        float4u pp4 = 0.0f, pn4 = 0.0f, pxx4 = 0.0f, pxy4 = 0.0f;
        for (uint32_t i = 0u; i < RP; i += 4u) {
            float4u w = *(const float4u *)(pr + i);
            float4u pv = *(const float4u *)(prev + i);
            float4u cv = *(const float4u *)(curr + i);
            float4u ap = *(const float4u *)(s->alphaPsi + i);
            lane4u posMask = (lane4u)((((lane4u)ap & 0x7fffffffu) < 0x7f800000u) & (ap > 0.0f));
            float4u apv = (float4u)((lane4u)ap & posMask);
            pp4 += w * pv;
            pn4 += w * cv;
            pxx4 += apv * pv * pv;
            pxy4 += apv * pv * cv;
        }
        float psiPrev = hsum4(pp4), psiNext = hsum4(pn4);
        float psiXX = hsum4(pxx4), psiXY = hsum4(pxy4);
        float zStop = vCurrG - s->valueW[feat] * curr[feat] + s->bonusW[feat] * curr[feat];
        float betaStop = (isfinite(psiNext) && isfinite(zStop) && zStop >= psiNext) ? 1.0f : 0.0f;
        float cont = 1.0f - betaStop;
        s->continuation[k] = cont;
        contArr[k] = cont;
        float dPsi = rewardC + cont * psiNext + betaStop * zStop - psiPrev;
        if (!isfinite(dPsi)) dPsi = 0.0f;
        s->tdPsi[k] = dPsi;
        float imp = s->importance[k];
        if (!isfinite(imp) || imp < 0.0f) imp = 0.0f;
        float denom = fmaf(imp, psiXX - cont * psiXY, 1.0f);
        s->headDenom[k] = (isfinite(denom) && denom > 0.0f) ? denom : 0.0f;
        float mdenom = fmaf(imp, modelTraceNorm, 1.0f);
        s->modelDenom[k] = (isfinite(mdenom) && mdenom > 0.0f) ? mdenom : 0.0f;

        const float *restrict orow = s->optReward + k * RP;
        const float *restrict drow = s->optDuration + k * RP;
        float4u rh4 = 0.0f, lr4 = 0.0f;
        float vModel = 0.0f;
        for (uint32_t i = 0u; i < RP; i += 4u) {
            float4u cv = *(const float4u *)(curr + i);
            rh4 += *(const float4u *)(orow + i) * cv;
            lr4 += *(const float4u *)(drow + i) * cv;
        }
        for (uint32_t j = 0u; j < R; j++) {
            const float *restrict nrow = s->optTransition + (k * R + j) * RP;
            float4u nh4 = 0.0f;
            for (uint32_t i = 0u; i < RP; i += 4u) {
                nh4 += *(const float4u *)(nrow + i) * *(const float4u *)(curr + i);
            }
            float nHat = hsum4(nh4);
            nHatMat[k * R + j] = nHat;
            vModel = fmaf(s->valueW[j], nHat, vModel);
        }
        float rHat = hsum4(rh4);
        float lRaw = hsum4(lr4);
        rHatArr[k] = rHat;
        lRawArr[k] = lRaw;
        float dur = decode_duration(lRaw);
        s->durationHat[k] = dur;
        float q = rHat - s->rho * dur + vModel;
        float qAdv = q - vCurr;
        qAdvArr[k] = isfinite(qAdv) ? qAdv : 0.0f;
    }

    float gaugeRate = track_rate(stepCount, R);
    s->valueGauge = safe_w(s->valueGauge, s->valueGauge + gaugeRate * (vCurr - s->valueGauge));
    float actorBaseline = 0.0f;
    for (uint32_t k = 0u; k < K; k++) actorBaseline += s->tdPsi[k];
    actorBaseline *= s->invK;
    for (uint32_t k = 0u; k < K; k++) {
        float adv = s->tdPsi[k] - actorBaseline;
        s->actorAdv[k] = isfinite(adv) ? adv : 0.0f;
    }

    uint32_t bestK = 0u;
    float bestScore = -FLT_MAX, bestQ = 0.0f, meanQ = 0.0f;
    for (uint32_t k = 0u; k < K; k++) {
        float qAdv = qAdvArr[k];
        float modelErr = s->prioOpt[k];
        uint32_t usableModel = isfinite(modelErr) ? 1u : 0u;
        float dur = s->durationHat[k];
        if (!isfinite(dur) || dur <= 0.0f) dur = 1.0f;
        float score = usableModel ? ((qAdv - modelErr) / dur) : -FLT_MAX;
        if (usableModel && isfinite(score)) meanQ += score;
        if (score > bestScore) { bestScore = score; bestQ = qAdv; bestK = k; }
    }
    uint32_t selected = bestK;
    uint32_t prevSel = s->selectedOption % K;
    uint32_t continuing = contArr[prevSel] > 0.0f ? 1u : 0u;
    meanQ *= s->invK;
    if (continuing) selected = prevSel;
    float prevMag = 0.0f;
    for (uint32_t k = 0u; k < K; k++) {
        if (isfinite(s->keyboard[k])) prevMag += fabsf(s->keyboard[k]);
    }
    uint32_t refreshKeyboard = (!continuing || prevMag <= 0.0f) ? 1u : 0u;
    float mag = 0.0f;
    for (uint32_t k = 0u; k < K; k++) {
        float qAdv = qAdvArr[k];
        float modelErr = s->prioOpt[k];
        float dur = s->durationHat[k];
        if (!isfinite(dur) || dur <= 0.0f) dur = 1.0f;
        float lam = isfinite(modelErr) ? ((qAdv - modelErr) / dur - meanQ) : 0.0f;
        if (!isfinite(lam)) lam = 0.0f;
        if (refreshKeyboard) s->keyboard[k] = lam;
        mag += fabsf(lam);
    }
    if (refreshKeyboard && mag <= 0.0f) {
        uint32_t probe = stepCount % (K > 1u ? K : 1u);
        for (uint32_t k = 0u; k < K; k++) {
            s->keyboard[k] = ((k == probe) ? 1.0f : -s->invK) * s->invK;
        }
    }
    float planNum = 0.0f, planNorm = 0.0f;
    for (uint32_t k = 0u; k < K; k++) {
        float w = isfinite(s->keyboard[k]) ? s->keyboard[k] : 0.0f;
        planNum = fmaf(w, qAdvArr[k], planNum);
        planNorm += fabsf(w);
    }
    float planDelta = (planNorm > 0.0f) ? (planNum / planNorm) : bestQ;
    s->planTd = isfinite(planDelta) ? planDelta : 0.0f;
    s->selectedOption = selected;

    for (uint32_t k = 0u; k < K; k++) {
        float cont = s->continuation[k];
        float imp = s->importance[k];
        if (!isfinite(imp) || imp < 0.0f) imp = 0.0f;
        float mDen = s->modelDenom[k];
        float mScale = (isfinite(mDen) && mDen > 0.0f) ? (1.0f / mDen) : 0.0f;
        float impScale = imp * mScale;
        float nErr = 0.0f;
        for (uint32_t j = 0u; j < R; j++) {
            float *restrict trow = s->optTransition + (k * R + j) * RP;
            float4u np4 = 0.0f;
            for (uint32_t i = 0u; i < RP; i += 4u) {
                np4 += *(const float4u *)(trow + i) * *(const float4u *)(prev + i);
            }
            float target = (1.0f - cont) * curr[j] + cont * nHatMat[k * R + j];
            float nTd = target - hsum4(np4);
            if (!isfinite(nTd)) nTd = 0.0f;
            float vw = s->valueW[j];
            float vRel = isfinite(vw) ? vw * vw : 0.0f;
            nErr += vRel * nTd * nTd;
            float nCoeff = impScale * nTd;
            if (nCoeff != 0.0f) {
                for (uint32_t i = 0u; i < RP; i += 4u) {
                    float4u wt = *(const float4u *)(trow + i);
                    float4u am = *(const float4u *)(s->alphaModel + i);
                    float4u pv = *(const float4u *)(prev + i);
                    *(float4u *)(trow + i) = keepFinite4(wt, wt + am * nCoeff * pv);
                }
            }
        }
        const float *restrict orow = s->optReward + k * RP;
        const float *restrict drow = s->optDuration + k * RP;
        float4u rp4 = 0.0f, lp4 = 0.0f;
        for (uint32_t i = 0u; i < RP; i += 4u) {
            float4u pv = *(const float4u *)(prev + i);
            rp4 += *(const float4u *)(orow + i) * pv;
            lp4 += *(const float4u *)(drow + i) * pv;
        }
        float rHat = rHatArr[k], rPrev = hsum4(rp4);
        float lRaw = lRawArr[k], lPrev = hsum4(lp4);
        float rTd = rew + cont * rHat - rPrev;
        float dTd = 1.0f + cont * lRaw - lPrev;
        if (!isfinite(rTd)) rTd = 0.0f;
        if (!isfinite(dTd)) dTd = 0.0f;
        s->optRewardTd[k] = rTd;
        s->durationTd[k] = dTd;
        s->durationHat[k] = decode_duration(lRaw);
        float rd = s->rho * dTd;
        float modelErr = nErr + rTd * rTd + rd * rd;
        s->prioOpt[k] = isfinite(modelErr) ? sqrtf(fmaxf(modelErr, 0.0f)) : 0.0f;
    }

    float valDenom = 1.0f + alphaTraceNorm;
    float curNormSum = 0.0f;
    for (uint32_t i = 0u; i < R; i++) {
        float a = s->alpha[i];
        if (isfinite(a) && a > 0.0f) curNormSum += a * curr[i] * curr[i];
    }
    valDenom += curNormSum;
    float updateEnergy = s->td * s->td + s->planTd * s->planTd;
    if (isfinite(updateEnergy)) valDenom += s->invR * updateEnergy;
    float valScale = (isfinite(valDenom) && valDenom > 0.0f) ? (1.0f / valDenom) : 0.0f;
    for (uint32_t i = 0u; i < RP; i += 4u) {
        float4u w = *(const float4u *)(s->valueW + i);
        float4u av = *(const float4u *)(s->alpha + i);
        float4u g = s->td * *(const float4u *)(prev + i) + s->planTd * *(const float4u *)(curr + i);
        *(float4u *)(s->valueW + i) = keepFinite4(w, w + av * g * valScale);
    }

    float xNorm = 0.0f;
    for (uint32_t j = 0u; j < R; j++) xNorm = fmaf(prev[j], prev[j], xNorm);
    float actorAlpha = 1.0f / (float)(D * R > 1u ? D * R : 1u);

    for (uint32_t k = 0u; k < K; k++) {
        float imp = s->importance[k];
        if (!isfinite(imp) || imp < 0.0f) imp = 0.0f;
        float hDen = s->headDenom[k];
        float hScale = (isfinite(hDen) && hDen > 0.0f) ? (1.0f / hDen) : 0.0f;
        float mDen = s->modelDenom[k];
        float mScale = (isfinite(mDen) && mDen > 0.0f) ? (1.0f / mDen) : 0.0f;

        float *restrict pr = s->psi + k * RP;
        float *restrict orow = s->optReward + k * RP;
        float *restrict drow = s->optDuration + k * RP;
        float psiCoeff = imp * s->tdPsi[k] * hScale;
        float rCoeff = imp * s->optRewardTd[k] * mScale;
        float dCoeff = imp * s->durationTd[k] * mScale;
        for (uint32_t i = 0u; i < RP; i += 4u) {
            float4u pv = *(const float4u *)(prev + i);
            float4u wpsi = *(const float4u *)(pr + i);
            *(float4u *)(pr + i) = keepFinite4(wpsi, wpsi + *(const float4u *)(s->alphaPsi + i) * psiCoeff * pv);
            float4u am = *(const float4u *)(s->alphaModel + i);
            float4u wor = *(const float4u *)(orow + i);
            *(float4u *)(orow + i) = keepFinite4(wor, wor + am * rCoeff * pv);
            float4u wod = *(const float4u *)(drow + i);
            *(float4u *)(drow + i) = keepFinite4(wod, wod + am * dCoeff * pv);
        }

        for (uint32_t d = 0u; d < D; d++) {
            float tg = s->optionActorCredit[k * D + d];
            if (!isfinite(tg)) tg = 0.0f;
            float gs = imp * tg;
            float adv = s->actorAdv[k];
            float pDen = 1.0f + actorAlpha * adv * adv * gs * gs * xNorm;
            float pScale = (isfinite(pDen) && pDen > 0.0f) ? (1.0f / pDen) : 0.0f;
            float c = actorAlpha * adv * gs * pScale;
            if (c == 0.0f) continue;
            float *restrict prow = s->optPolicy + (k * D + d) * RP;
            for (uint32_t i = 0u; i < RP; i += 4u) {
                float4u wp = *(const float4u *)(prow + i);
                *(float4u *)(prow + i) = keepFinite4(wp, wp + c * *(const float4u *)(prev + i));
            }
        }
    }

    float invT = track_rate(stepCount, R);
    uint32_t metaSlot = stepCount % (R > 1u ? R : 1u);
    float absPlanTd = fabsf(s->td) + fabsf(s->planTd);
    for (uint32_t i = 0u; i < R; i++) {
        float psiSignal = 0.0f, modelSignal = 0.0f, keyboardSignal = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            if ((s->optFeature[k] % R) != i) continue;
            float psiUse = fabsf(s->tdPsi[k]);
            float modelUse = fabsf(s->keyboard[k]) * fabsf(s->planTd);
            float impPos = s->importance[k] > 0.0f ? s->importance[k] : 0.0f;
            float keyUse = fabsf(s->keyboard[k]) * (fabsf(s->actorAdv[k]) + impPos);
            if (isfinite(psiUse)) psiSignal += psiUse;
            if (isfinite(modelUse)) modelSignal += modelUse;
            if (isfinite(keyUse)) keyboardSignal += keyUse;
        }
        float g = fabsf(absPlanTd * prev[i]) + fabsf((psiSignal + modelSignal + keyboardSignal) * prev[i]);
        s->utilFeat[i] += invT * (g - s->utilFeat[i]);
        uint32_t age = s->featureAge[i];
        metaopt_slot(s->alpha, s->beta, s->hMeta, s->gradEnergy, i, s->td, prev[i], age, s->metaEta, s->invR);
        if (i == metaSlot) {
            metaopt_slot(s->alphaPsi, s->betaPsi, s->hPsi, s->gradEnergyPsi, i, psiSignal, prev[i], age, s->metaEta, s->invR);
            metaopt_slot(s->alphaModel, s->betaModel, s->hModel, s->gradEnergyModel, i, modelSignal, prev[i], age, s->metaEta, s->invR);
        }
        if (isfinite(s->valueW[i]) && s->valueW[i] > s->bonusW[i]) s->bonusW[i] = s->valueW[i];
    }
    for (uint32_t k = 0u; k < K; k++) {
        float err = isfinite(s->prioOpt[k]) ? s->prioOpt[k] : 0.0f;
        float u = s->tdPsi[k] * s->tdPsi[k]
                + fabsf(s->keyboard[k]) * (fabsf(s->planTd) + fabsf(s->actorAdv[k]))
                - err;
        s->utilOpt[k] += invT * (u - s->utilOpt[k]);
    }

    uint32_t candidateStart = s->anchorCount;
    uint32_t eligible = 0u, worst = candidateStart, haveWorst = 0u, worstAge = 0u;
    float worstUtil = 0.0f, worstRed = 0.0f, worstDownstream = 0.0f;
    float eligibleUtilSum = 0.0f, eligibleRedSum = 0.0f, eligibleDownstreamSum = 0.0f;
    for (uint32_t i = candidateStart; i < R; i++) {
        if (s->featureAge[i] >= R) {
            eligible += 1u;
            uint32_t pa = s->featureParentA[i] % R;
            float util = isfinite(s->utilFeat[i]) ? s->utilFeat[i] : 0.0f;
            float red = fabsf(curr[i] * curr[pa]);
            if (!isfinite(red)) red = 0.0f;
            float optionUse = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                if ((s->optFeature[k] % R) != i) continue;
                float use = s->utilOpt[k] + fabsf(s->keyboard[k]);
                if (isfinite(use)) optionUse += use;
            }
            float downstreamUse = optionUse + fabsf(s->valueW[i]) + fabsf(s->bonusW[i]);
            if (!isfinite(downstreamUse)) downstreamUse = 0.0f;
            eligibleUtilSum += util;
            eligibleRedSum += red;
            eligibleDownstreamSum += downstreamUse;
            uint32_t worse = !haveWorst
                || downstreamUse < worstDownstream
                || (downstreamUse == worstDownstream && util < worstUtil)
                || (downstreamUse == worstDownstream && util == worstUtil && red > worstRed)
                || (downstreamUse == worstDownstream && util == worstUtil && red == worstRed && s->featureAge[i] > worstAge);
            if (worse) {
                haveWorst = 1u; worst = i; worstAge = s->featureAge[i];
                worstUtil = util; worstRed = red; worstDownstream = downstreamUse;
            }
        }
    }
    for (uint32_t k = 0u; k < K; k++) if (s->optAge[k] < 0xffffffffu) s->optAge[k] += 1u;
    for (uint32_t i = 0u; i < R; i++) if (s->featureAge[i] < 0xffffffffu) s->featureAge[i] += 1u;

    float invEl = 1.0f / (float)(eligible > 1u ? eligible : 1u);
    uint32_t structurallyReplaceable = (eligible > 1u)
        && (worstDownstream <= eligibleDownstreamSum * invEl)
        && ((worstUtil < eligibleUtilSum * invEl) || (worstRed > eligibleRedSum * invEl));
    for (uint32_t i = candidateStart; i < R; i++) {
        if (structurallyReplaceable && i == worst) {
            if (s->badFeatureAge[i] < 0xffffffffu) s->badFeatureAge[i] += 1u;
        } else {
            s->badFeatureAge[i] = 0u;
        }
    }
    uint32_t replaceAge = R * (eligible > 1u ? eligible : 1u);
    if (structurallyReplaceable && worst < R && s->badFeatureAge[worst] >= replaceAge) {
        uint32_t pa = 0u, pb = R > 1u ? 1u : 0u;
        float bestA = -FLT_MAX, bestB = -FLT_MAX;
        for (uint32_t i = 0u; i < R; i++) {
            if (i == worst) continue;
            float u = isfinite(s->utilFeat[i]) ? s->utilFeat[i] : -FLT_MAX;
            if (u > bestA) { bestA = u; pa = i; }
        }
        for (uint32_t i = 0u; i < R; i++) {
            if (i == worst || i == pa) continue;
            float decor = 1.0f / (1.0f + fabsf(curr[i] * curr[pa]));
            float u = s->utilFeat[i] * decor;
            if (!isfinite(u)) u = -FLT_MAX;
            if (u > bestB) { bestB = u; pb = i; }
        }
        uint32_t birth = s->featureBirthCount[worst] + 1u;
        s->featureBirthCount[worst] = birth;
        s->featureParentA[worst] = pa;
        s->featureParentB[worst] = pb;
        s->featureKind[worst] = birth % 3u;
        s->featureAge[worst] = 0u;
        s->badFeatureAge[worst] = 0u;
        s->featureMean[worst] = 0.0f; s->featureSM[worst] = 0.0f;
        s->utilFeat[worst] = 0.0f; s->valueW[worst] = 0.0f; s->bonusW[worst] = 0.0f;
        float logInvR = oak_log(s->invR);
        s->alpha[worst] = s->invR; s->beta[worst] = logInvR; s->hMeta[worst] = 0.0f; s->gradEnergy[worst] = 0.0f;
        s->alphaPsi[worst] = s->invR; s->betaPsi[worst] = logInvR; s->hPsi[worst] = 0.0f; s->gradEnergyPsi[worst] = 0.0f;
        s->alphaModel[worst] = s->invR; s->betaModel[worst] = logInvR; s->hModel[worst] = 0.0f; s->gradEnergyModel[worst] = 0.0f;

        uint32_t rk = 0u;
        float worstBasis = FLT_MAX;
        for (uint32_t ok = 0u; ok < K; ok++) {
            float use = s->utilOpt[ok] + s->prioOpt[ok];
            if (!isfinite(use)) use = FLT_MAX;
            if (s->optFeature[ok] == worst) { rk = ok; break; }
            if (use < worstBasis) { worstBasis = use; rk = ok; }
        }
        s->optAge[rk] = 0u;
        s->optFeature[rk] = worst;
        s->utilOpt[rk] = (float)R;
        s->actorAdv[rk] = 0.0f;
        float *restrict zpsi = s->psi + rk * RP;
        float *restrict zor = s->optReward + rk * RP;
        float *restrict zod = s->optDuration + rk * RP;
        for (uint32_t i = 0u; i < RP; i++) { zpsi[i] = 0.0f; zor[i] = 0.0f; zod[i] = 0.0f; }
        float *restrict zop = s->optPolicy + rk * D * RP;
        for (uint32_t i = 0u; i < D * RP; i++) zop[i] = 0.0f;
        float *restrict zot = s->optTransition + rk * R * RP;
        for (uint32_t i = 0u; i < R * RP; i++) zot[i] = 0.0f;
        if (D > 0u) {
            uint32_t slot = rk % D;
            float sign = ((rk / D) % 2u == 0u) ? 1.0f : -1.0f;
            s->optPolicy[(rk * D + slot) * RP] = sign / (float)D;
        }
        s->psi[rk * RP + worst] = 1.0f / sqrtf((float)R);
    }

    s->stateSlot = 1u - s->stateSlot;
    s->stepCount = stepCount + 1u;

    const float *restrict emitCurr = s->state + s->stateSlot * H98_R;
    uint32_t sel = s->selectedOption % K;
    float blend[H98_D], wNorm[H98_D], fallback[H98_D];
    for (uint32_t d = 0u; d < D; d++) { blend[d] = 0.0f; wNorm[d] = 0.0f; fallback[d] = 0.0f; }
    for (uint32_t k = 0u; k < K; k++) {
        float wk = isfinite(s->keyboard[k]) ? s->keyboard[k] : 0.0f;
        float aw = fabsf(wk);
        for (uint32_t d = 0u; d < D; d++) {
            const float *restrict prow = s->optPolicy + (k * D + d) * RP;
            float4u mu4 = 0.0f;
            for (uint32_t i = 0u; i < RP; i += 4u) {
                mu4 += *(const float4u *)(prow + i) * *(const float4u *)(emitCurr + i);
            }
            float mu = hsum4(mu4);
            if (!isfinite(mu)) mu = s->optionPolicyMean[k * D + d];
            s->optionPolicyMean[k * D + d] = mu;
            float om = isfinite(mu) ? mu : 0.0f;
            if (k == sel) fallback[d] = om;
            blend[d] = fmaf(wk, om, blend[d]);
            wNorm[d] += aw;
        }
    }
    for (uint32_t d = 0u; d < D; d++) {
        s->policyMean[d] = (wNorm[d] > 0.0f) ? (blend[d] / wNorm[d]) : fallback[d];
    }

    if (s->isBox) {
        float sd = 1.0f / (float)(D > 1u ? D : 1u);
        float logSigma = -oak_log(sd);
        float behavior = 0.0f;
        float logp[H98_R];
        for (uint32_t k = 0u; k < K; k++) logp[k] = 0.0f;
        for (uint32_t d = 0u; d < actDim; d++) {
            float mu = safe_f(s->policyMean[d]);
            float z = nextNormal(&s->rngState);
            float sample = safe_f(mu + sd * z);
            float clamped = fmaxf(-1.0f, fminf(1.0f, sample));
            ctrl[d] = clamped;
            s->actionSignal[d] = clamped;
            s->actionSignal[actDim + d] = 0.0f;
            behavior += logSigma - 0.5f * z * z;
            for (uint32_t k = 0u; k < K; k++) {
                float om = safe_f(s->optionPolicyMean[k * D + d]);
                float oz = (sample - om) / sd;
                logp[k] += logSigma - 0.5f * oz * oz;
                s->optionActorCredit[k * D + d] = sample - om;
                s->optionActorCredit[k * D + actDim + d] = 0.0f;
            }
        }
        for (uint32_t k = 0u; k < K; k++) s->importance[k] = oak_exp(logp[k] - behavior);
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
            float optZ = 0.0f, pi[H98_D];
            for (uint32_t d = 0u; d < actDim; d++) {
                pi[d] = oak_exp(safe_f(s->optionPolicyMean[k * D + d]) - maxOm);
                optZ += pi[d];
            }
            float invOptZ = 1.0f / fmaxf(optZ, FLT_MIN);
            for (uint32_t d = 0u; d < actDim; d++) {
                pi[d] *= invOptZ;
                s->optionActorCredit[k * D + d] = ((d == chosen) ? 1.0f : 0.0f) - pi[d];
            }
            s->importance[k] = pi[chosen] / fmaxf(behProb, 1e-6f);
        }
    }
}
