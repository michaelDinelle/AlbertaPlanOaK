#ifndef OAK_WASM_LEAGUE_FTZ_H
#define OAK_WASM_LEAGUE_FTZ_H
#include "env.h"

static inline float league_ftz1(float x) {
    uint32_t u = floatWord(x);
    return (u & 0x7f800000u) == 0u ? wordFloat(u & 0x80000000u) : x;
}

static inline void leagueScore_ftz(float *winRate, uint32_t member, float outcome) {
    float cur = league_ftz1(winRate[member]);
    float diff = league_ftz1(league_ftz1(outcome) - cur);
    float delta = league_ftz1(0.125f * diff);
    winRate[member] = league_ftz1(cur + delta);
}

#define leagueScore(w, m, o) leagueScore_ftz((w), (m), (o))
#endif
