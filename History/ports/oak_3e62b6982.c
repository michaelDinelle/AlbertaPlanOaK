#include "policy.h"
#include <math.h>
#include <string.h>

#define MAX_R 6u
#define MAX_O OAK_ENV_OBS_MAX
#define MAX_A OAK_ENV_ACT_MAX

typedef struct {
    uint32_t obsDim, actDim, rank, activeRank, rewardCount;
    float rewardRate;
    float encoderWeights[MAX_R * MAX_O];
    float policyWeights[MAX_A * MAX_R];
    float valueWeights[MAX_R];
    float gvfWeights[(MAX_R + 1u) * MAX_R];
    float rewardModelWeights[MAX_R + MAX_A];
    float stateModelWeights[MAX_R * (MAX_R + MAX_A)];
    float optionPolicyWeights[MAX_R * MAX_A];
    float optionValueWeights[MAX_R * MAX_R];
    float previousState[MAX_R];
    float previousAction[MAX_A];
} Hist3e6;

static inline float oak_sanitize(float value) {
    return isfinite(value) ? value : 0.0f;
}

static inline float oak_safe_tanh(float value) {
    return oak_sanitize(tanhf(value));
}

static inline float oak_inverse_rms(const float *values, uint32_t count) {
    float sumSquares = 0.0f;
    for (uint32_t i = 0u; i < count; i++) {
        float v = oak_sanitize(values[i]);
        sumSquares += v * v;
    }
    float meanSquare = sumSquares / (float)(count > 0u ? count : 1u);
    return 1.0f / sqrtf(fmaxf(meanSquare, FLT_EPSILON));
}

static void fillSigned(uint32_t seed, uint32_t streamTag, float *dst, uint32_t n, float scale) {
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t w = baselineWord(seed, RNG_STREAM_ACT, streamTag, i);
        dst[i] = uniformRange(w, -scale, scale);
    }
}

uint32_t oak_stateWords(void) {
    return (uint32_t)((sizeof(Hist3e6) + sizeof(uint32_t) - 1u) / sizeof(uint32_t));
}

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)lane;
    (void)obs;
    Hist3e6 *s = (Hist3e6 *)state;
    memset(s, 0, sizeof *s);
    uint32_t obsDim = env_obs(env);
    uint32_t actDim = env_actions(env);
    uint32_t r = obsDim < (actDim > 1u ? actDim : 1u) ? obsDim : (actDim > 1u ? actDim : 1u);
    if (r < 1u) r = 1u;
    s->obsDim = obsDim;
    s->actDim = actDim;
    s->rank = r;
    s->activeRank = 1u;

    float encoderScale = 1.0f / sqrtf((float)(obsDim > 1u ? obsDim : 1u));
    float rankScale = 1.0f / sqrtf((float)r);
    float transitionScale = 1.0f / sqrtf((float)(r + actDim));
    float optionScale = 1.0f / sqrtf((float)(actDim > 1u ? actDim : 1u));

    fillSigned(seed, 0u, s->encoderWeights, r * obsDim, encoderScale);
    fillSigned(seed, 1u, s->policyWeights, actDim * r, rankScale);
    fillSigned(seed, 2u, s->valueWeights, r, rankScale);
    fillSigned(seed, 3u, s->gvfWeights, (r + 1u) * r, rankScale);
    fillSigned(seed, 4u, s->rewardModelWeights, r + actDim, transitionScale);
    fillSigned(seed, 5u, s->stateModelWeights, r * (r + actDim), transitionScale);
    fillSigned(seed, 6u, s->optionPolicyWeights, r * actDim, optionScale);
    fillSigned(seed, 7u, s->optionValueWeights, r * r, rankScale);
}

void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step, const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane;
    (void)seed;
    Hist3e6 *s = (Hist3e6 *)state;
    const uint32_t obsDim = s->obsDim;
    const uint32_t rank = s->rank;
    const uint32_t actDim = s->actDim;
    uint32_t activeRank = s->activeRank;
    if (activeRank < 1u) activeRank = 1u;
    if (activeRank > rank) activeRank = rank;

    float st[MAX_R] = {0};
    float action[MAX_A] = {0};

    for (uint32_t f = 0u; f < rank; f++) {
        float proj = 0.0f;
        const uint32_t wOff = f * obsDim;
        for (uint32_t idx = 0u; idx < obsDim; idx++) {
            proj += s->encoderWeights[wOff + idx] * oak_sanitize(obs[idx]);
        }
        st[f] = oak_sanitize(proj);
    }
    const float stateScale = oak_inverse_rms(st, rank);
    for (uint32_t f = 0u; f < rank; f++) {
        st[f] = oak_sanitize(st[f] * stateScale);
    }

    float residual = 0.0f, total = 0.0f;
    for (uint32_t idx = 0u; idx < obsDim; idx++) {
        float observed = oak_sanitize(obs[idx]);
        float rebuilt = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) rebuilt += st[f] * s->encoderWeights[f * obsDim + idx];
        float delta = observed - oak_sanitize(rebuilt);
        residual += delta * delta;
        total += observed * observed;
    }

    const float encodeAlpha = 1.0f / (float)(obsDim > 1u ? obsDim : 1u);
    for (uint32_t idx = 0u; idx < obsDim; idx++) {
        float observed = oak_sanitize(obs[idx]);
        float rebuilt = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) rebuilt += st[f] * s->encoderWeights[f * obsDim + idx];
        float delta = observed - oak_sanitize(rebuilt);
        for (uint32_t f = 0u; f < activeRank; f++) {
            uint32_t wi = f * obsDim + idx;
            s->encoderWeights[wi] = oak_sanitize(s->encoderWeights[wi] + encodeAlpha * delta * st[f]);
        }
    }

    float unexplained = total > FLT_EPSILON ? fminf(fmaxf(residual / total, 0.0f), 1.0f) : 0.0f;
    activeRank = (uint32_t)ceilf((float)rank * sqrtf(unexplained));
    if (activeRank < 1u) activeRank = 1u;
    if (activeRank > rank) activeRank = rank;
    s->activeRank = activeRank;

    float batchReward = oak_sanitize(reward);
    uint32_t hasPrev = s->rewardCount > 0u;
    s->rewardCount += 1u;
    float previousRewardRate = s->rewardRate;
    s->rewardRate = oak_sanitize(s->rewardRate + (batchReward - s->rewardRate) / (float)s->rewardCount);

    const float optionAlpha = 1.0f / (float)activeRank;

    if (hasPrev) {
        const float featureAlpha = 1.0f / (float)activeRank;
        const float transitionAlpha = 1.0f / (float)(activeRank + actDim);
        const uint32_t terminated = done > 0u;
        const float previousScale = oak_inverse_rms(s->previousState, activeRank);
        const float currentScale = oak_inverse_rms(st, activeRank);

        float valuePrev = 0.0f, valueNow = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) {
            valuePrev += s->valueWeights[f] * s->previousState[f] * previousScale;
            if (!terminated) valueNow += s->valueWeights[f] * st[f] * currentScale;
        }
        float td = oak_sanitize(batchReward - previousRewardRate + valueNow - valuePrev);
        float tdUpdate = oak_safe_tanh(td);
        for (uint32_t f = 0u; f < activeRank; f++) {
            s->valueWeights[f] = oak_sanitize(s->valueWeights[f] + featureAlpha * tdUpdate * s->previousState[f] * previousScale);
        }

        float actionGradSq = 0.0f;
        float actionGrads[MAX_A];
        for (uint32_t a = 0u; a < actDim; a++) {
            float ag = s->rewardModelWeights[rank + a];
            for (uint32_t pf = 0u; pf < activeRank; pf++) {
                ag += s->valueWeights[pf] * s->stateModelWeights[pf * (rank + actDim) + rank + a];
            }
            ag = oak_sanitize(ag);
            actionGrads[a] = ag;
            actionGradSq += ag * ag;
        }
        float agScale = 1.0f / sqrtf(fmaxf(actionGradSq / (float)actDim, FLT_EPSILON));
        for (uint32_t a = 0u; a < actDim; a++) {
            uint32_t rOff = a * rank;
            float ag = oak_sanitize(actionGrads[a] * agScale);
            float beh = oak_sanitize(s->previousAction[a]);
            float target = oak_safe_tanh(beh + ag);
            float logit = 0.0f;
            for (uint32_t f = 0u; f < activeRank; f++) logit += s->policyWeights[rOff + f] * s->previousState[f] * previousScale;
            float pErr = oak_sanitize(target - oak_safe_tanh(logit));
            for (uint32_t f = 0u; f < activeRank; f++) {
                uint32_t idx = rOff + f;
                s->policyWeights[idx] = oak_sanitize(s->policyWeights[idx] + featureAlpha * pErr * s->previousState[f] * previousScale);
            }
        }

        for (uint32_t q = 0u; q < activeRank + 1u; q++) {
            uint32_t wOff = q * rank;
            float pred = 0.0f;
            for (uint32_t f = 0u; f < activeRank; f++) pred += s->gvfWeights[wOff + f] * s->previousState[f] * previousScale;
            pred = oak_sanitize(pred);
            float tgt = q == 0u ? batchReward : (terminated ? 0.0f : st[q - 1u] * currentScale);
            float eu = oak_safe_tanh(oak_sanitize(tgt - pred));
            for (uint32_t f = 0u; f < activeRank; f++) {
                uint32_t idx = wOff + f;
                s->gvfWeights[idx] = oak_sanitize(s->gvfWeights[idx] + featureAlpha * eu * s->previousState[f] * previousScale);
            }
        }

        float rPred = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) rPred += s->rewardModelWeights[f] * s->previousState[f] * previousScale;
        for (uint32_t a = 0u; a < actDim; a++) rPred += s->rewardModelWeights[rank + a] * s->previousAction[a];
        float rUpd = oak_safe_tanh(oak_sanitize(batchReward - oak_sanitize(rPred)));
        for (uint32_t f = 0u; f < activeRank; f++) {
            s->rewardModelWeights[f] = oak_sanitize(s->rewardModelWeights[f] + transitionAlpha * rUpd * s->previousState[f] * previousScale);
        }
        for (uint32_t a = 0u; a < actDim; a++) {
            uint32_t idx = rank + a;
            s->rewardModelWeights[idx] = oak_sanitize(s->rewardModelWeights[idx] + transitionAlpha * rUpd * s->previousAction[a]);
        }

        if (!terminated) {
            for (uint32_t si = 0u; si < activeRank; si++) {
                uint32_t rOff = si * (rank + actDim);
                float pred = 0.0f;
                for (uint32_t f = 0u; f < activeRank; f++) pred += s->stateModelWeights[rOff + f] * s->previousState[f] * previousScale;
                for (uint32_t a = 0u; a < actDim; a++) pred += s->stateModelWeights[rOff + rank + a] * s->previousAction[a];
                float tgt = st[si] * currentScale;
                float eu = oak_safe_tanh(oak_sanitize(tgt - oak_sanitize(pred)));
                for (uint32_t f = 0u; f < activeRank; f++) {
                    uint32_t idx = rOff + f;
                    s->stateModelWeights[idx] = oak_sanitize(s->stateModelWeights[idx] + transitionAlpha * eu * s->previousState[f] * previousScale);
                }
                for (uint32_t a = 0u; a < actDim; a++) {
                    uint32_t idx = rOff + rank + a;
                    s->stateModelWeights[idx] = oak_sanitize(s->stateModelWeights[idx] + transitionAlpha * eu * s->previousAction[a]);
                }
            }
        }
    }

    const float currentScale = oak_inverse_rms(st, activeRank);
    for (uint32_t a = 0u; a < actDim; a++) {
        float logit = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) logit += s->policyWeights[a * rank + f] * st[f] * currentScale;
        action[a] = oak_safe_tanh(logit);
    }

    float baseRew = 0.0f;
    for (uint32_t f = 0u; f < activeRank; f++) baseRew += s->rewardModelWeights[f] * st[f] * currentScale;
    for (uint32_t a = 0u; a < actDim; a++) baseRew += s->rewardModelWeights[rank + a] * action[a];
    float baseVal = 0.0f;
    for (uint32_t pf = 0u; pf < activeRank; pf++) {
        uint32_t rOff = pf * (rank + actDim);
        float ps = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) ps += s->stateModelWeights[rOff + f] * st[f] * currentScale;
        for (uint32_t a = 0u; a < actDim; a++) ps += s->stateModelWeights[rOff + rank + a] * action[a];
        baseVal += oak_sanitize(ps) * s->valueWeights[pf];
    }
    float baseScore = oak_safe_tanh(baseRew) + oak_safe_tanh(baseVal);

    float offeredNs = step == 0u ? (float)(rank + actDim) : 1000000.0f;
    uint32_t workScale = obsDim + actDim + activeRank;
    uint32_t candLimit = (uint32_t)(offeredNs / (float)(workScale > 1u ? workScale : 1u));
    if (candLimit < 1u) candLimit = 1u;
    if (candLimit > activeRank) candLimit = activeRank;

    float bestImp = -FLT_MAX;
    int32_t bestOpt = -1;
    for (uint32_t opt = 0u; opt < candLimit; opt++) {
        float rPred = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) rPred += s->rewardModelWeights[f] * st[f] * currentScale;
        float candActs[MAX_A];
        for (uint32_t a = 0u; a < actDim; a++) {
            candActs[a] = oak_safe_tanh(action[a] + s->optionPolicyWeights[opt * actDim + a] * st[opt] * currentScale);
            rPred += s->rewardModelWeights[rank + a] * candActs[a];
        }
        float pVal = 0.0f, pOptSt = 0.0f;
        for (uint32_t pf = 0u; pf < activeRank; pf++) {
            uint32_t rOff = pf * (rank + actDim);
            float ps = 0.0f;
            for (uint32_t f = 0u; f < activeRank; f++) ps += s->stateModelWeights[rOff + f] * st[f] * currentScale;
            for (uint32_t a = 0u; a < actDim; a++) ps += s->stateModelWeights[rOff + rank + a] * candActs[a];
            ps = oak_sanitize(ps);
            if (pf == opt) pOptSt = ps;
            pVal += ps * s->valueWeights[pf];
        }
        float optVal = 0.0f;
        for (uint32_t f = 0u; f < activeRank; f++) optVal += s->optionValueWeights[opt * rank + f] * st[f] * currentScale;
        optVal = oak_safe_tanh(optVal);
        float optProg = oak_safe_tanh(pOptSt - st[opt] * currentScale);
        float cScore = oak_sanitize(oak_safe_tanh(rPred) + oak_safe_tanh(pVal) + optVal + optProg);
        float cImp = oak_sanitize(cScore - baseScore);
        if (bestOpt < 0 || cImp > bestImp) {
            bestImp = cImp;
            bestOpt = (int32_t)opt;
        }
    }

    float optSig = bestOpt >= 0 ? oak_safe_tanh(bestImp) : 0.0f;
    for (uint32_t a = 0u; a < actDim; a++) {
        float finalA = action[a];
        if (bestOpt >= 0 && bestImp > 0.0f) {
            finalA = oak_safe_tanh(action[a] + optSig * s->optionPolicyWeights[(uint32_t)bestOpt * actDim + a] * st[(uint32_t)bestOpt] * currentScale);
        }
        action[a] = finalA;
    }

    if (hasPrev && bestOpt >= 0) {
        uint32_t opt = (uint32_t)bestOpt;
        float sc = st[opt] * currentScale;
        for (uint32_t a = 0u; a < actDim; a++) {
            uint32_t idx = opt * actDim + a;
            s->optionPolicyWeights[idx] = oak_sanitize(s->optionPolicyWeights[idx] + optionAlpha * optSig * sc * action[a]);
        }
        uint32_t vOff = opt * rank;
        for (uint32_t f = 0u; f < activeRank; f++) {
            uint32_t idx = vOff + f;
            s->optionValueWeights[idx] = oak_sanitize(s->optionValueWeights[idx] + optionAlpha * optSig * sc * st[f] * currentScale);
        }
    }

    for (uint32_t f = 0u; f < rank; f++) s->previousState[f] = st[f];

    if (env_box(env)) {
        for (uint32_t a = 0u; a < actDim; a++) {
            s->previousAction[a] = action[a];
            ctrl[a] = fmaxf(-1.0f, fminf(1.0f, action[a]));
        }
    } else {
        uint32_t best = 0u;
        for (uint32_t a = 1u; a < actDim; a++) {
            if (action[a] > action[best]) best = a;
        }
        for (uint32_t a = 0u; a < actDim; a++) s->previousAction[a] = (a == best) ? 1.0f : 0.0f;
        ctrl[0] = (float)best;
        for (uint32_t a = 1u; a < actDim; a++) ctrl[a] = 0.0f;
    }
}
