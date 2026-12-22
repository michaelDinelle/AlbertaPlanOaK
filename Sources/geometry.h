#ifndef OAK_GEOMETRY_H
#define OAK_GEOMETRY_H
#include <float.h>
#include "env.h"

#define OAK_CAPACITY 64u

_Static_assert(OAK_CAPACITY % 4u == 0u, "");

#define OAK_TAP_LEVELS 7u
#define OAK_TRACE_LEVELS_OF(obs) ((OAK_CAPACITY / (obs)) >= (1u + OAK_TAP_LEVELS) ? OAK_TAP_LEVELS : 2u)
#define OAK_ACTION_PARAMS (2u * OAK_ENV_ACT_MAX)
#define OAK_POLICY_MAX OAK_ENV_ACT_MAX
#define OAK_OBSERVATION_LIMIT OAK_ENV_OBS_MAX
#define OAK_UNITS ((OAK_CAPACITY * 5u) / 8u)
#define OAK_UNIT_BLOCK 8u
#define OAK_UNIT_BLOCKS (OAK_UNITS / OAK_UNIT_BLOCK)
_Static_assert(OAK_UNIT_BLOCKS > 1u && OAK_UNIT_BLOCKS % 2u, "");
#define OAK_PROJECTION_GROUPS (OAK_UNIT_BLOCKS < OAK_UNIT_GROUPS ? OAK_UNIT_BLOCKS : OAK_UNIT_GROUPS)
#define OAK_FIRST_UNITS (4u * (OAK_UNIT_BLOCKS + 1u - OAK_PROJECTION_GROUPS))
#define OAK_FANIN_MIN (OAK_CAPACITY / 4u)
#define OAK_FANIN (OAK_CAPACITY / 2u)
#define OAK_UNIT_GROUPS 3u
_Static_assert(OAK_PROJECTION_GROUPS > 0u && OAK_UNIT_BLOCKS >= OAK_PROJECTION_GROUPS, "");
_Static_assert(OAK_FANIN % 4u == 0u, "");
_Static_assert(OAK_FANIN_MIN % 4u == 0u, "");
_Static_assert(OAK_UNITS % 8u == 0u, "");
#define OAK_PROJECTED_COUNT(obs, acts) ((obs) + (acts) + 2u)
#define OAK_PROJECTED(obs, acts) (((OAK_PROJECTED_COUNT(obs, acts) + 3u) / 4u) * 4u)
#define OAK_LIVE_INPUTS(obs, acts) (OAK_PROJECTED(obs, acts) + (obs) * OAK_TRACE_LEVELS_OF(obs))
#define OAK_FANIN_OF(obs, acts) ((OAK_PROJECTED(obs, acts) + (obs) <= OAK_FANIN_MIN && (OAK_LIVE_INPUTS(obs, acts) <= OAK_FANIN_MIN || OAK_LIVE_INPUTS(obs, acts) > OAK_FANIN)) ? OAK_FANIN_MIN : OAK_FANIN)
#define OAK_INPUTS_RAW(obs, acts) (((OAK_LIVE_INPUTS(obs, acts) + 7u) / 8u) * 8u)
#define OAK_INPUTS(obs, acts) (OAK_INPUTS_RAW(obs, acts) < OAK_FANIN_OF(obs, acts) ? OAK_FANIN_OF(obs, acts) : OAK_INPUTS_RAW(obs, acts))
#define OAK_INPUT_MAX OAK_INPUTS(OAK_OBSERVATION_LIMIT, OAK_POLICY_MAX)
#define OAK_FEATURE_MAX (OAK_INPUT_MAX + OAK_UNITS)
#define OAK_FEATURE_STRIDE ((OAK_FEATURE_MAX + OAK_FANIN - 1u) / OAK_FANIN * OAK_FANIN)
_Static_assert(OAK_INPUTS(1u, 1u) >= OAK_FANIN_MIN, "");
_Static_assert(OAK_INPUTS(8u, OAK_POLICY_MAX) <= OAK_INPUT_MAX && OAK_INPUTS(16u, OAK_POLICY_MAX) <= OAK_INPUT_MAX, "");
#define OAK_FEATURE_TIMESCALE (OAK_CAPACITY * (1u + OAK_TAP_LEVELS))
#define OAK_ELIGIBILITY_DECAY (1.0f / (float)OAK_TAP_LAG(0u))
#define OAK_DYNA_PREDS 4u
#define OAK_DYNA_STEPS 2u
#define OAK_DYNA_QUEUE (2u * (1u + OAK_TAP_LEVELS))
#define OAK_TABLE_BITS 14u
#define OAK_TABLE (1u << OAK_TABLE_BITS)
#define OAK_TUPLES_OF(tl) ((tl) == OAK_TAP_LEVELS ? (3u * (tl) + 2u) : (2u * (1u + (tl))))
#define OAK_TUPLES_MAX OAK_TUPLES_OF(OAK_TAP_LEVELS)
#define OAK_DELAY_LINE (1u << OAK_TAP_LEVELS)
#define OAK_TAP_LAG(level) (2u << (level))
_Static_assert(OAK_TAP_LAG(OAK_TAP_LEVELS - 1u) == OAK_DELAY_LINE, "");
#define OAK_TAPS (2u * OAK_TAP_LEVELS)
#define OAK_CELLS (OAK_TUPLES_MAX + 2u * OAK_OBSERVATION_LIMIT + OAK_TAPS)
_Static_assert(OAK_TABLE <= UINT16_MAX && OAK_TAPS >= 8u, "");
#define OAK_CH_BINS 7u
#define OAK_RESPONSE_PRECISION (32u - (uint32_t)__builtin_clz(OAK_CH_BINS))
#define OAK_RESPONSE_MASK (UINT32_MAX << (FLT_MANT_DIG - 1u - OAK_RESPONSE_PRECISION))
#define OAK_ACTION_SCALE (1.0f / (float)OAK_ACTION_PARAMS)
_Static_assert(FLT_RADIX == 2 && sizeof(float) == sizeof(uint32_t) && OAK_RESPONSE_PRECISION < FLT_MANT_DIG, "");
#define OAK_COARSE_BINS OAK_UNIT_GROUPS
#define OAK_CH_CELLS (OAK_OBSERVATION_LIMIT * OAK_CH_BINS)
#define OAK_CELL_ROWS (OAK_TABLE + OAK_CH_CELLS)
_Static_assert(OAK_CELL_ROWS <= UINT16_MAX, "");
#define OAK_CELL_STRIDE 8u
#define OAK_CELL_WORDS (3u * OAK_CELL_STRIDE / 2u)
_Static_assert(OAK_CELL_WORDS == 12u, "");
#define OAK_HEADS 3u
#define OAK_KEYS 2u
#define OAK_TABLE_ARMS 5u
#define OAK_ARMS (OAK_HEADS + OAK_TABLE_ARMS)
_Static_assert(OAK_ARMS <= 8u, "");
#define OAK_EXACT_BITS 15u
_Static_assert(OAK_EXACT_BITS <= 16u, "");
#define OAK_EXACT (1u << OAK_EXACT_BITS)
#define OAK_HIST_BITS 15u
#define OAK_HIST (1u << OAK_HIST_BITS)
#define OAK_CONTEXT_LEVELS 5u
#define OAK_CONTEXT_OFFSET(k) ((k) ? (2u + (k) * ((k) - 1u) / 2u) : 1u)
#define OAK_JOURNEY OAK_DYNA_QUEUE
#define OAK_RELATIONS 2u
#define OAK_SCOPE_LEVEL (OAK_CONTEXT_LEVELS / 2u)
#define OAK_HEAD_ORDER OAK_JOURNEY
#define OAK_SPAN (2u * OAK_JOURNEY)
#define OAK_SLOTS (OAK_HIST / OAK_JOURNEY)
_Static_assert((OAK_SLOTS & (OAK_SLOTS - 1u)) == 0u, "");
#define OAK_CHAIN_BITS (32u - (uint32_t)__builtin_clz(OAK_POLICY_MAX))
#define OAK_CHAIN_ACTIONS (32u / OAK_CHAIN_BITS)
#define OAK_CHAIN_MASK ((1u << OAK_CHAIN_BITS) - 1u)
#define OAK_CALIBRATION_BITS (sizeof(uint32_t) * 8u)
#define OAK_ORDER_BINS (OAK_CALIBRATION_BITS * OAK_CALIBRATION_BITS * OAK_POLICY_MAX)
#define OAK_MATCH_BINS ((OAK_CONTEXT_LEVELS + 1u) * (OAK_HIST_BITS + 1u) * OAK_CALIBRATION_BITS)
_Static_assert(OAK_JOURNEY > 1u && OAK_SCOPE_LEVEL < OAK_CONTEXT_LEVELS && OAK_RELATIONS == 2u, "");
_Static_assert(OAK_CHAIN_ACTIONS > 0u && OAK_CHAIN_BITS * OAK_CHAIN_ACTIONS < 32u && OAK_CHAIN_MASK >= OAK_POLICY_MAX, "");
#define OAK_CONTEXT_BINS (OAK_HIST * OAK_DYNA_QUEUE)
#define OAK_CONTEXT_ORDER(k) (1u + OAK_TAP_LAG(1u) * OAK_CONTEXT_OFFSET(k))
#define OAK_CONTEXT_SPAN OAK_CONTEXT_ORDER(OAK_CONTEXT_LEVELS-1u)
#define OAK_SITE_LEVEL (OAK_CONTEXT_LEVELS - 2u)
_Static_assert(OAK_CONTEXT_ORDER(OAK_SITE_LEVEL) > OAK_HEAD_ORDER && OAK_CONTEXT_ORDER(OAK_SITE_LEVEL - 1u) <= OAK_HEAD_ORDER, "");
_Static_assert(OAK_CONTEXT_LEVELS > 0u && OAK_CONTEXT_SPAN <= OAK_DELAY_LINE && (OAK_CONTEXT_BINS & (OAK_CONTEXT_BINS - 1u)) == 0u && OAK_CONTEXT_BINS%64u == 0u, "");
#define OAK_CONTEXT_WAYS (OAK_CONTEXT_BINS / (2u * OAK_VOTE_ROWS))
#define OAK_VOTE_BITS (sizeof(uint16_t) * __CHAR_BIT__)
#define OAK_PAYOFF_ROWS (OAK_HIST / OAK_CAPACITY)
#define OAK_PAYOFF_SHIFT (FLT_MANT_DIG - 1u - OAK_CHAIN_BITS)
_Static_assert((OAK_PAYOFF_ROWS & (OAK_PAYOFF_ROWS - 1u)) == 0u, "");
#define OAK_VOTE_ROWS (1u << OAK_VOTE_BITS)
#define OAK_EXTENDED (OAK_VOTE_ROWS >> 1u)
_Static_assert(OAK_CONTEXT_BINS / OAK_CONTEXT_WAYS >= OAK_VOTE_ROWS * 2u, "");
_Static_assert(OAK_CONTEXT_WAYS == 4u && OAK_CONTEXT_BINS/OAK_CONTEXT_WAYS == 2u * OAK_VOTE_ROWS, "");
_Static_assert(OAK_EXACT % 64u == 0u && OAK_HIST % 64u == 0u && OAK_HIST_BITS <= 16u, "");
#define OAK_QROW (2u * OAK_CELL_STRIDE)
#define OAK_PLAN_BUDGET (2u * OAK_FEATURE_TIMESCALE)
#define OAK_BLOCK OAK_FEATURE_TIMESCALE
_Static_assert(OAK_CELL_STRIDE > OAK_POLICY_MAX, "");
#define OAK_ACTOR_ALPHA_DENOM ((float)(OAK_ACTION_PARAMS * OAK_CAPACITY))
#define OAK_F32_GUARD_HI (FLT_MAX * (FLT_EPSILON * (float)OAK_CAPACITY))
#define OAK_F32_GUARD_MID (FLT_MAX * (FLT_EPSILON * FLT_EPSILON * FLT_EPSILON))
#define OAK_F32_GUARD_LO (1.0f / (FLT_EPSILON * FLT_EPSILON * (float)OAK_CAPACITY))
#define OAK_F32_GUARD_MIN (FLT_MIN * (float)OAK_CAPACITY)
#define OAK_F32_ULP_STEP (FLT_EPSILON * (float)OAK_CELL_STRIDE)
#define OAK_F32_ROUND_TIGHT (1.0f + FLT_EPSILON * (float)OAK_FEATURE_TIMESCALE)
#define OAK_F32_ROUND_WIDE (1.0f + FLT_EPSILON * (float)(OAK_FEATURE_TIMESCALE * OAK_CELL_STRIDE))
#define OAK_F32_UNIT_TIGHT (1.0f - OAK_F32_ULP_STEP)
#define OAK_F32_UNIT_WIDE (1.0f - FLT_EPSILON * (float)(OAK_FEATURE_TIMESCALE * OAK_CELL_STRIDE))
#define OAK_SQRT_UB_SCALE (1.0f + 1.0f / (float)OAK_CAPACITY)

typedef struct {
    uint32_t projected, inputs, features, fanIn, traceLevels, tuples;
    float trackingRate, metaRate, ridgeFloor, hiddenRate, gradFloor;
} OakGeometry;

static inline OakGeometry oak_geometry(uint32_t obs, uint32_t acts) {
    OakGeometry g;
    g.projected = OAK_PROJECTED(obs, acts);
    g.fanIn = OAK_FANIN_OF(obs, acts);
    g.traceLevels = OAK_TRACE_LEVELS_OF(obs);
    g.tuples = OAK_TUPLES_OF(g.traceLevels);
    g.inputs = OAK_INPUTS(obs, acts);
    g.features = g.inputs + OAK_UNITS;
    g.trackingRate = 1.0f / (float)OAK_FEATURE_TIMESCALE;
    g.metaRate = g.trackingRate / (float)(OAK_FEATURE_TIMESCALE + OAK_ACTION_PARAMS);
    g.ridgeFloor = 1.0f / (float)(2u * OAK_CAPACITY);
    g.hiddenRate = sqrtf(g.trackingRate * g.ridgeFloor);
    g.gradFloor = 1.0f / (float)OAK_FANIN;
    return g;
}

#endif
