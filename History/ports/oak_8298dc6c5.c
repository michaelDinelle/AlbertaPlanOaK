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

#define H82_R 64u
#define H82_HALF_R 32u
#define H82_K 32u
#define H82_O OAK_ENV_OBS_MAX
#define H82_D OAK_ENV_ACT_MAX

typedef struct {
    uint32_t baseO, D, stepCount, stateSlot, isBox;
    uint64_t rngState;
    float rho, alphaPi, reward, td, planAdv;
    float encoder[H82_HALF_R * H82_O];
    float phase[H82_HALF_R];
    float valueW[H82_R];
    float psi[H82_K * H82_R];
    float optPolicy[H82_K * H82_D * H82_R];
    float optReward[H82_K * H82_R];
    float optTransition[H82_K * H82_R];
    float observationMean[H82_O];
    float obsSM[H82_O];
    float state[2u * H82_R];
    float policyMean[H82_D];
    float scoreGrad[H82_D];
    float tdPsi[H82_K];
    float chord[H82_K];
    float chordPrev[H82_K];
    float utilFeat[H82_R];
    float utilOpt[H82_K];
    float alpha[H82_R];
    float beta[H82_R];
    float hMeta[H82_R];
} Hist829;

static inline float4u oak_pow2i4(lane4u n_biased) {
    return (float4u)(n_biased << 23);
}

static inline float4u oak_exp4(float4u x) {
    float4u xi = __builtin_elementwise_rint(x * 1.44269504f);
    float4u f = x - xi * 0.693145751953125f - xi * 1.428606765330187e-06f;
    float4u p = (float4u)(1.0f / 5040.0f);
    p = p * f + (1.0f / 720.0f);
    p = p * f + (1.0f / 120.0f);
    p = p * f + (1.0f / 24.0f);
    p = p * f + (1.0f / 6.0f);
    p = p * f + 0.5f;
    p = p * f + 1.0f;
    p = p * f + 1.0f;
    float4u lo = (float4u)(-149.0f), hi = (float4u)(126.0f);
    float4u nb = __builtin_elementwise_min(__builtin_elementwise_max(xi, lo), hi);
    int4 ni = __builtin_convertvector(nb, int4);
    float4u r = p * oak_pow2i4((lane4u)(ni + 127));
    lane4u zeroMask = (lane4u)(x < -87.33654f);
    return (float4u)((lane4u)r & ~zeroMask);
}

static inline float track_rate(uint32_t step, uint32_t baseO) {
    float a = 1.0f / ((float)step + 1.0f);
    float b = 1.0f / (float)(baseO > 1u ? baseO : 1u);
    return a > b ? a : b;
}

static inline float hash_uniform(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t z = a ^ (b * 0x7feb352du) ^ (c * 0x846ca68bu);
    z = (z ^ (z >> 16u)) * 0x9e3779b9u;
    z = (z ^ (z >> 13u)) * 0xc2b2ae35u;
    z ^= z >> 16u;
    return (float)(z >> 8u) * 5.9604645e-8f;
}

static inline float standardized_obs(float x, float mean, float sm, uint32_t baseO) {
    float var = fmaxf(sm - mean * mean, 0.0f);
    return (x - mean) / sqrtf(var + 1.0f / (float)(baseO > 1u ? baseO : 1u));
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

static void sampleBlock(uint32_t seedBase, uint32_t off, float *dst, uint32_t count, float scale) {
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t x = seedBase + (off + i) * 0x7feb352du;
        x = (x ^ (x >> 16u)) * 0x846ca68bu;
        x ^= x >> 16u;
        float u = (float)(x >> 8u) * 5.9604645e-8f * 2.0f - 1.0f;
        dst[i] = u * scale;
    }
}

uint32_t oak_stateWords(void) {
    return (uint32_t)((sizeof(Hist829) + sizeof(uint32_t) - 1u) / sizeof(uint32_t));
}

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)lane;
    (void)obs;
    Hist829 *s = (Hist829 *)state;
    memset(s, 0, sizeof *s);
    uint32_t baseO = env_obs(env);
    uint32_t D = env_actions(env);
    s->baseO = baseO;
    s->D = D;
    s->isBox = env_box(env);
    s->rngState = (uint64_t)seed * 0x9e3779b97f4a7c15ull + 1ull;

    float invR = 1.0f / sqrtf((float)H82_R);
    uint32_t seedBase = seed * 0x9e3779b9u;
    uint32_t off = 0u;
    uint32_t nEnc = H82_HALF_R * baseO;
    sampleBlock(seedBase, off, s->encoder, nEnc, 1.0f); off += nEnc;
    for (uint32_t i = 0u; i < H82_HALF_R; i++) {
        uint32_t x = seedBase + (off + i) * 0x7feb352du;
        x = (x ^ (x >> 16u)) * 0x846ca68bu;
        x ^= x >> 16u;
        s->phase[i] = ((float)(x >> 8u) * 5.9604645e-8f) * 6.283185307179586f;
    }
    off += H82_HALF_R;
    sampleBlock(seedBase, off, s->valueW, H82_R, invR); off += H82_R;
    sampleBlock(seedBase, off, s->psi, H82_K * H82_R, invR); off += H82_K * H82_R;
    sampleBlock(seedBase, off, s->optPolicy, H82_K * D * H82_R, invR); off += H82_K * D * H82_R;
    sampleBlock(seedBase, off, s->optReward, H82_K * H82_R, invR); off += H82_K * H82_R;
    sampleBlock(seedBase, off, s->optTransition, H82_K * H82_R, invR);

    for (uint32_t k = 0u; k < H82_K; k++) {
        s->psi[k * H82_R + k] += invR;
        s->chord[k] = 1.0f / (float)H82_K;
    }

    float aInit = 1.0f / (float)(baseO > 1u ? baseO : 1u);
    float bInit = logf(aInit);
    for (uint32_t i = 0u; i < H82_R; i++) {
        s->alpha[i] = aInit;
        s->beta[i] = bInit;
    }
}

void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step, const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane;
    (void)env;
    (void)seed;
    (void)done;
    Hist829 *s = (Hist829 *)state;
    const uint32_t baseO = s->baseO;
    const uint32_t D = s->D;
    const uint32_t stepCount = s->stepCount;
    const float rew = step == 0u ? 0.0f : reward;

    float invT = track_rate(stepCount, baseO);
    for (uint32_t o = 0u; o < baseO; o++) {
        float x = obs[o];
        if (!isfinite(x)) continue;
        s->observationMean[o] += invT * (x - s->observationMean[o]);
        s->obsSM[o] += invT * (x * x - s->obsSM[o]);
    }

    float stdObs[H82_O];
    for (uint32_t o = 0u; o < baseO; o++) {
        stdObs[o] = standardized_obs(obs[o], s->observationMean[o], s->obsSM[o], baseO);
    }

    const float *restrict prev = s->state + s->stateSlot * H82_R;
    float *restrict curr = s->state + (1u - s->stateSlot) * H82_R;

    for (uint32_t pre = 0u; pre < H82_HALF_R; pre++) {
        const float *restrict row = s->encoder + pre * baseO;
        float z = s->phase[pre];
        for (uint32_t o = 0u; o < baseO; o++) z = fmaf(row[o], stdObs[o], z);
        float c, sn;
        oak_sincos(z, &sn, &c);
        curr[pre] = isfinite(c) ? c : prev[pre];
        curr[pre + H82_HALF_R] = isfinite(sn) ? sn : prev[pre + H82_HALF_R];
    }

    for (uint32_t k = 0u; k < H82_K; k++) s->chordPrev[k] = s->chord[k];
    float maxL = -FLT_MAX;
    float logits[H82_K];
    for (uint32_t k = 0u; k < H82_K; k++) {
        const float *restrict pr = s->psi + k * H82_R;
        float4u acc = 0.0f;
        for (uint32_t i = 0u; i < H82_R; i += 4u) {
            acc += *(const float4u *)(pr + i) * *(const float4u *)(curr + i);
        }
        float l = hsum4(acc);
        logits[k] = l;
        if (l > maxL) maxL = l;
    }
    float Z = 0.0f;
    for (uint32_t k = 0u; k < H82_K; k++) {
        logits[k] = oak_exp(logits[k] - maxL);
        Z += logits[k];
    }
    float invZ = 1.0f / fmaxf(Z, FLT_MIN);
    for (uint32_t k = 0u; k < H82_K; k++) s->chord[k] = logits[k] * invZ;

    float4u ss4 = 0.0f, vPrev4 = 0.0f, vNext4 = 0.0f;
    for (uint32_t i = 0u; i < H82_R; i += 4u) {
        float4u cv = *(const float4u *)(curr + i);
        float4u pv = *(const float4u *)(prev + i);
        float4u wv = *(const float4u *)(s->valueW + i);
        ss4 += cv * cv;
        vPrev4 += wv * pv;
        vNext4 += wv * cv;
    }
    float ss = hsum4(ss4), gg = 0.0f;
    for (uint32_t p = 0u; p < D; p++) gg = fmaf(s->scoreGrad[p], s->scoreGrad[p], gg);
    s->alphaPi = 1.0f / ((float)(baseO > 1u ? baseO : 1u) + ss * gg);
    s->rho += invT * (rew - s->rho);

    float vPrev = hsum4(vPrev4), vNext = hsum4(vNext4);
    float reward_c = rew - s->rho;
    float delta = reward_c + vNext - vPrev;
    if (!isfinite(delta)) delta = 0.0f;
    s->td = delta;

    for (uint32_t k = 0u; k < H82_K; k++) {
        const float *restrict pr = s->psi + k * H82_R;
        float4u acc = 0.0f;
        for (uint32_t i = 0u; i < H82_R; i += 4u) {
            acc += *(const float4u *)(pr + i) * *(const float4u *)(prev + i);
        }
        float dk = reward_c + curr[k] - hsum4(acc);
        s->tdPsi[k] = isfinite(dk) ? dk : 0.0f;
    }

    float rTdArr[H82_K];
    float bestQ = -FLT_MAX;
    for (uint32_t k = 0u; k < H82_K; k++) {
        const float *restrict orow = s->optReward + k * H82_R;
        const float *restrict trow = s->optTransition + k * H82_R;
        float4u rAcc = 0.0f, pAcc = 0.0f, vAcc = 0.0f;
        for (uint32_t i = 0u; i < H82_R; i += 4u) {
            float4u cv = *(const float4u *)(curr + i);
            float4u pv = *(const float4u *)(prev + i);
            float4u wv = *(const float4u *)(s->valueW + i);
            float4u ov = *(const float4u *)(orow + i);
            rAcc += ov * cv;
            pAcc += ov * pv;
            vAcc += wv * *(const float4u *)(trow + i) * cv;
        }
        float Q = hsum4(rAcc) + hsum4(vAcc);
        if (isfinite(Q) && Q > bestQ) bestQ = Q;
        rTdArr[k] = rew - hsum4(pAcc);
    }
    float adv = bestQ > -FLT_MAX ? (bestQ - vNext) : 0.0f;
    if (isfinite(adv)) s->planAdv = adv;

    float deltaValue = delta + s->planAdv;
    for (uint32_t i = 0u; i < H82_R; i += 4u) {
        float4u av = *(const float4u *)(s->alpha + i);
        float4u pv = *(const float4u *)(prev + i);
        float4u w = *(const float4u *)(s->valueW + i);
        *(float4u *)(s->valueW + i) = keepFinite4(w, w + av * deltaValue * pv);
    }
    for (uint32_t k = 0u; k < H82_K; k++) {
        float *restrict pr = s->psi + k * H82_R;
        float dkp = s->tdPsi[k];
        for (uint32_t i = 0u; i < H82_R; i += 4u) {
            float4u av = *(const float4u *)(s->alpha + i);
            float4u pv = *(const float4u *)(prev + i);
            float4u w = *(const float4u *)(pr + i);
            *(float4u *)(pr + i) = keepFinite4(w, w + av * dkp * pv);
        }
    }
    float fBaseO = (float)(baseO > 1u ? baseO : 1u);
    float ap[H82_R];
    for (uint32_t i = 0u; i < H82_R; i += 4u) {
        *(float4u *)(ap + i) = *(const float4u *)(s->alpha + i) * fBaseO * *(const float4u *)(prev + i);
    }
    for (uint32_t k = 0u; k < H82_K; k++) {
        float cp = s->chordPrev[k];
        float r_td = rTdArr[k];
        float *restrict orow = s->optReward + k * H82_R;
        float *restrict trow = s->optTransition + k * H82_R;
        for (uint32_t i = 0u; i < H82_R; i += 4u) {
            float4u pv = *(const float4u *)(prev + i);
            float4u cv = *(const float4u *)(curr + i);
            float4u av = *(const float4u *)(s->alpha + i);
            float4u g = cp * pv;
            float4u wr = *(const float4u *)(orow + i);
            float4u wt = *(const float4u *)(trow + i);
            *(float4u *)(orow + i) = keepFinite4(wr, wr + av * r_td * g);
            *(float4u *)(trow + i) = keepFinite4(wt, wt + av * (cv - wt * pv) * g);
        }
        for (uint32_t d = 0u; d < D; d++) {
            float *restrict prow = s->optPolicy + (k * D + d) * H82_R;
            float baseC = s->alphaPi * delta * cp * s->scoreGrad[d];
            if (baseC == 0.0f) continue;
            for (uint32_t i = 0u; i < H82_R; i += 4u) {
                float4u apv = *(const float4u *)(ap + i);
                float4u w = *(const float4u *)(prow + i);
                *(float4u *)(prow + i) = keepFinite4(w, w + baseC * apv);
            }
        }
    }

    float absPsiSum = 0.0f;
    for (uint32_t k = 0u; k < H82_K; k++) absPsiSum += fabsf(s->tdPsi[k]);

    float invR = 1.0f / (float)H82_R;
    float gamma = 1.0f - invR;
    float eta = invR / fBaseO;
    float betaCap = -oak_log(fBaseO);
    float absErr = fabsf(delta) + absPsiSum;
    for (uint32_t i = 0u; i < H82_R; i += 4u) {
        float4u xi = *(const float4u *)(prev + i);
        float4u ax = (float4u)((lane4u)xi & 0x7fffffffu);
        float4u uf = *(const float4u *)(s->utilFeat + i);
        *(float4u *)(s->utilFeat + i) = uf + invT * (ax * absErr - uf);

        float4u aOld = *(const float4u *)(s->alpha + i);
        float4u hOld = *(const float4u *)(s->hMeta + i);
        float4u bOld = *(const float4u *)(s->beta + i);
        float4u dw = aOld * delta * xi;
        float4u nb = keepFinite4(bOld, bOld + eta * delta * xi * hOld);
        lane4u capMask = (lane4u)(nb > betaCap);
        nb = (float4u)(((lane4u)(float4u)betaCap & capMask) | ((lane4u)nb & ~capMask));
        *(float4u *)(s->hMeta + i) = gamma * hOld + dw;
        *(float4u *)(s->beta + i) = nb;
        *(float4u *)(s->alpha + i) = oak_exp4(nb);
    }
    for (uint32_t k = 0u; k < H82_K; k++) {
        float dk = s->tdPsi[k];
        s->utilOpt[k] += invT * (dk * dk - s->utilOpt[k]);
    }
    float4u pmVec[H82_D];
    for (uint32_t p = 0u; p < D; p++) pmVec[p] = 0.0f;
    for (uint32_t k = 0u; k < H82_K; k++) {
        float ck = s->chord[k];
        for (uint32_t p = 0u; p < D; p++) {
            const float *restrict prow = s->optPolicy + (k * D + p) * H82_R;
            float4u acc = 0.0f;
            for (uint32_t i = 0u; i < H82_R; i += 4u) {
                acc += *(const float4u *)(prow + i) * *(const float4u *)(curr + i);
            }
            pmVec[p] += ck * acc;
        }
    }
    for (uint32_t p = 0u; p < D; p++) {
        float mu = hsum4(pmVec[p]);
        if (isfinite(mu)) s->policyMean[p] = mu;
    }

    float invSqrtR = 1.0f / sqrtf((float)H82_R);
    uint32_t worstK = 0u; float worstUO = FLT_MAX;
    for (uint32_t k = 0u; k < H82_K; k++) {
        if (s->utilOpt[k] < worstUO) { worstUO = s->utilOpt[k]; worstK = k; }
    }
    for (uint32_t i = 0u; i < H82_R; i++) {
        s->psi[worstK * H82_R + i] = (hash_uniform(stepCount, worstK, i) * 2.0f - 1.0f) * invSqrtR;
        s->optReward[worstK * H82_R + i] = (hash_uniform(stepCount, worstK, H82_R + i) * 2.0f - 1.0f) * invSqrtR;
        s->optTransition[worstK * H82_R + i] = (hash_uniform(stepCount, worstK, 2u * H82_R + i) * 2.0f - 1.0f) * invSqrtR;
    }
    for (uint32_t pi = 0u; pi < D * H82_R; pi++) {
        s->optPolicy[worstK * D * H82_R + pi] = (hash_uniform(stepCount, worstK, 3u * H82_R + pi) * 2.0f - 1.0f) * invSqrtR;
    }
    s->utilOpt[worstK] = 0.0f;

    uint32_t worstI = 0u; float worstUF = FLT_MAX;
    for (uint32_t i = 0u; i < H82_R; i++) {
        if (s->utilFeat[i] < worstUF) { worstUF = s->utilFeat[i]; worstI = i; }
    }
    uint32_t pre = worstI < H82_HALF_R ? worstI : worstI - H82_HALF_R;
    for (uint32_t o = 0u; o < baseO; o++) {
        s->encoder[pre * baseO + o] = hash_uniform(stepCount, pre, o + 0xdeadbeefu) * 2.0f - 1.0f;
    }
    s->phase[pre] = hash_uniform(stepCount, pre, 0xfeedf00du) * 6.283185307179586f;
    s->utilFeat[pre] = 0.0f;
    s->utilFeat[pre + H82_HALF_R] = 0.0f;
    float betaInit = -oak_log(fBaseO);
    float aInit = oak_exp(betaInit);
    s->beta[pre] = betaInit; s->beta[pre + H82_HALF_R] = betaInit;
    s->alpha[pre] = aInit; s->alpha[pre + H82_HALF_R] = aInit;
    s->hMeta[pre] = 0.0f; s->hMeta[pre + H82_HALF_R] = 0.0f;

    s->stateSlot = 1u - s->stateSlot;
    s->stepCount = stepCount + 1u;

    if (s->isBox) {
        for (uint32_t d = 0u; d < D; d++) {
            float z = nextNormal(&s->rngState);
            float raw = s->policyMean[d] + z;
            ctrl[d] = fmaxf(-1.0f, fminf(1.0f, isfinite(raw) ? raw : 0.0f));
            s->scoreGrad[d] = z;
        }
    } else {
        float maxLogit = -FLT_MAX;
        for (uint32_t d = 0u; d < D; d++) {
            if (s->policyMean[d] > maxLogit) maxLogit = s->policyMean[d];
        }
        uint32_t bestIdx = 0u;
        float bestKey = -FLT_MAX;
        for (uint32_t d = 0u; d < D; d++) {
            float u = fmaxf(nextU01(&s->rngState), 1e-7f);
            float key = s->policyMean[d] - oak_log(-oak_log(u));
            if (key > bestKey) { bestKey = key; bestIdx = d; }
        }
        float Zp = 0.0f;
        for (uint32_t d = 0u; d < D; d++) Zp += oak_exp(s->policyMean[d] - maxLogit);
        float invZp = 1.0f / fmaxf(Zp, FLT_MIN);
        for (uint32_t d = 0u; d < D; d++) {
            float pi_d = oak_exp(s->policyMean[d] - maxLogit) * invZp;
            s->scoreGrad[d] = (d == bestIdx ? 1.0f : 0.0f) - pi_d;
        }
        ctrl[0] = (float)bestIdx;
        for (uint32_t d = 1u; d < D; d++) ctrl[d] = 0.0f;
    }
}
