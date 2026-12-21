#include "policy.h"
#include <math.h>
#include <string.h>

#define MAX_IN (OAK_ENV_OBS_MAX + OAK_ENV_ACT_MAX)

typedef struct {
    uint32_t obsDim, actDim, stateDim, stepCount;
    float rho, wealth, gSum;
    float perceptionW[OAK_ENV_OBS_MAX * MAX_IN];
    float perceptionAlpha[OAK_ENV_OBS_MAX * MAX_IN];
    float policyW[OAK_ENV_ACT_MAX * OAK_ENV_OBS_MAX];
    float valueTheta[OAK_ENV_OBS_MAX];
    float modelW[OAK_ENV_OBS_MAX];
    float lastState[OAK_ENV_OBS_MAX];
    float lastAction[OAK_ENV_ACT_MAX];
} Hist965;

uint32_t oak_stateWords(void) {
    return (uint32_t)((sizeof(Hist965) + sizeof(uint32_t) - 1u) / sizeof(uint32_t));
}

void oak_init(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, const float *obs) {
    (void)lane;
    (void)obs;
    Hist965 *s = (Hist965 *)state;
    memset(s, 0, sizeof *s);
    s->obsDim = env_obs(env);
    s->actDim = env_actions(env);
    s->stateDim = s->obsDim;
    s->wealth = 1.0f;

    uint32_t inDim = s->obsDim + s->actDim;
    uint32_t pSize = s->stateDim * inDim;
    float pScale = 1.0f / sqrtf((float)inDim);
    for (uint32_t i = 0u; i < pSize; i++) {
        uint32_t w = baselineWord(seed, RNG_STREAM_ACT, 0u, i);
        s->perceptionW[i] = uniformRange(w, -pScale, pScale);
        s->perceptionAlpha[i] = 1.0f / (float)pSize;
    }

    uint32_t polSize = s->actDim * s->stateDim;
    float polScale = 1.0f / sqrtf((float)(s->stateDim ? s->stateDim : 1u));
    for (uint32_t i = 0u; i < polSize; i++) {
        uint32_t w = baselineWord(seed, RNG_STREAM_ACT, 1u, i);
        s->policyW[i] = uniformRange(w, -polScale, polScale);
    }

    for (uint32_t i = 0u; i < s->stateDim; i++) {
        uint32_t w = baselineWord(seed, RNG_STREAM_ACT, 2u, i);
        s->modelW[i] = uniformRange(w, -1.0f, 1.0f);
    }
}

void oak_act(uint32_t *state, uint32_t lane, uint32_t env, uint32_t seed, uint32_t step, const float *obs, float reward, uint32_t done, float *ctrl) {
    (void)lane;
    (void)seed;
    (void)step;
    (void)done;
    Hist965 *s = (Hist965 *)state;
    s->stepCount += 1u;
    uint32_t O = s->obsDim, A = s->actDim, S = s->stateDim, inDim = O + A;

    float input[MAX_IN];
    for (uint32_t i = 0u; i < O; i++) input[i] = obs[i];
    for (uint32_t i = 0u; i < A; i++) input[O + i] = s->lastAction[i];

    float st[OAK_ENV_OBS_MAX];
    for (uint32_t i = 0u; i < S; i++) {
        float sum = 0.0f;
        const float *row = s->perceptionW + i * inDim;
        for (uint32_t j = 0u; j < inDim; j++) sum += row[j] * input[j];
        st[i] = tanhf(sum);
    }

    float v = 0.0f, vNext = 0.0f;
    for (uint32_t i = 0u; i < S; i++) {
        v += s->valueTheta[i] * s->lastState[i];
        vNext += s->valueTheta[i] * st[i];
    }
    for (uint32_t gid = 0u; gid < S; gid++) {
        float delta = reward - s->rho + vNext - v;
        s->rho += delta / (1.0f + fabsf(delta));
        float grad = delta * s->lastState[gid];
        s->gSum += fabsf(grad);
        float eta = s->wealth / (s->gSum + FLT_EPSILON);
        s->valueTheta[gid] += grad * eta;
        if (gid == 0u) s->wealth += -grad * s->valueTheta[gid] * eta;
    }

    float action[OAK_ENV_ACT_MAX];
    for (uint32_t d = 0u; d < A; d++) {
        float sum = 0.0f;
        const float *row = s->policyW + d * S;
        for (uint32_t j = 0u; j < S; j++) sum += row[j] * st[j];
        action[d] = tanhf(sum);
    }

    const float eps = sqrtf(FLT_EPSILON);
    for (uint32_t i = 0u; i < S; i++) {
        float *row = s->perceptionW + i * inDim;
        for (int it = 0; it < 256; it++) {
            float norm2 = 0.0f;
            for (uint32_t k = 0u; k < inDim; k++) norm2 += row[k] * row[k];
            float scale = 1.5f - 0.5f * norm2;
            float maxDiff = 0.0f;
            int bad = 0;
            for (uint32_t k = 0u; k < inDim; k++) {
                float prev = row[k];
                float next = prev * scale;
                if (!isfinite(next)) bad = 1;
                float diff = fabsf(next - prev);
                if (diff > maxDiff) maxDiff = diff;
                row[k] = next;
            }
            if (bad || maxDiff <= eps) break;
        }
    }

    for (uint32_t i = 0u; i < S; i++) s->lastState[i] = st[i];
    for (uint32_t d = 0u; d < A; d++) s->lastAction[d] = action[d];

    if (env_box(env)) {
        for (uint32_t d = 0u; d < A; d++) ctrl[d] = fmaxf(-1.0f, fminf(1.0f, action[d]));
    } else {
        uint32_t best = 0u;
        for (uint32_t d = 1u; d < A; d++) {
            if (action[d] > action[best]) best = d;
        }
        ctrl[0] = (float)best;
        for (uint32_t d = 1u; d < A; d++) ctrl[d] = 0.0f;
    }
}
