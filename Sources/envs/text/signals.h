#include <limits.h>

enum {
    TEXT_SYMBOLS = UCHAR_MAX + 1u, TEXT_SHIFT = 2u, TEXT_ARITY = 1u << TEXT_SHIFT,
    TEXT_FACTORS = CHAR_BIT / TEXT_SHIFT, TEXT_NODES = TEXT_SYMBOLS / TEXT_ARITY * 2u,
    TEXT_HORIZON = 1000000u
};
_Static_assert(TEXT_SYMBOLS == 256u && TEXT_HORIZON <= UINT32_MAX / TEXT_FACTORS, "");
_Static_assert(TEXT_SHIFT*TEXT_FACTORS == CHAR_BIT, "");

static inline void textHistory(float *obs, uint32_t last, uint32_t step) {
    for (uint32_t i = 0; i < CHAR_BIT; i++)
        obs[i] = step ? ((last >> (CHAR_BIT-1u-i)) & 1u ? 1.0f : -1.0f) : 0.0f;
    obs[CHAR_BIT] = obs[CHAR_BIT+1u] = 0.0f;
}

typedef struct {
    double q[TEXT_ARITY];
} TextChoice;

static inline float textCoordinate(float probability) {
    return probability - 1.0f/(float)TEXT_ARITY;
}

static inline double textMarginal(TextChoice v) {
    return (v.q[2]+v.q[3]) / ((v.q[0]+v.q[1])+(v.q[2]+v.q[3]));
}

static inline double textConditional(TextChoice v, uint32_t high) {
    double mass = v.q[high]+v.q[high+1];
    return mass ? v.q[high+1]/mass : 0.0;
}
