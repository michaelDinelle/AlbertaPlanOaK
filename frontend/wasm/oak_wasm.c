#include <emscripten/emscripten.h>
#include <stdlib.h>
#include <string.h>
#include "bundle_format.h"
#include "lane.h"

#define OAK_EVAL_CAP 260u
#define OAK_SLOTS 8u

typedef struct {
    const EnvSpec *spec;
    uint32_t seed, horizon, width, controls, extraWords, ckptStride, ckptRowBytes, ckptCount;
    uint32_t loadedSteps, used;
    size_t actionBytes, actionCap, ckptBytes, ckptCap;
    uint8_t *actionBuf;
    uint8_t *ckptBuf;
} BundleSlot;

static float *g_shared;
static uint8_t g_sharedBuilt[OAK_ENV_TABLE_MAX];
static uint32_t g_allSharedLoaded;

static uint32_t *g_evalExtra;
static uint32_t *g_evalExtraRaw;
static uint32_t g_extraCapWords;
static uint32_t *g_initExtra;
static uint32_t *g_initExtraRaw;
static uint32_t g_initExtraCapWords;
static uint32_t *g_scanExtra;
static uint32_t *g_scanExtraRaw;
static uint32_t g_scanExtraCapWords;
static uint32_t *g_evalBuf;
static size_t g_evalCap;
static uint32_t *g_scanBuf;
static size_t g_scanCap;
static Lane g_evalLane;
static Lane g_initLane;
static Lane g_scanLane;

static BundleSlot g_slots[OAK_SLOTS];
static uint32_t g_activeSlot;
static uint32_t g_lastWidth;
static uint32_t g_lastControls;
static uint32_t g_cursorValid;
static uint32_t g_cursorSlot;
static uint32_t g_cursorStep;
static uint32_t g_scanCursorValid;
static uint32_t g_scanCursorSlot;
static uint32_t g_scanCursorStep;

static void ensure_shared_alloc(void) {
    if (!g_shared) {
        uint64_t sw = env_sharedWords();
        g_shared = (float *)calloc((size_t)(sw + 1u), sizeof(float));
        if (!g_shared) __builtin_trap();
    }
}

static void ensure_shared_for(const EnvSpec *spec) {
    ensure_shared_alloc();
    if (g_allSharedLoaded) return;
    for (uint32_t i = 0u; i < OAK_ENV_TABLE_COUNT; i++) {
        if (env_at(i)->id == spec->id) {
            if (g_sharedBuilt[i]) return;
            for (uint32_t j = 0u; j < OAK_ENV_TABLE_COUNT; j++) {
                if (strcmp(env_at(j)->family, spec->family) == 0) g_sharedBuilt[j] = 1u;
            }
            const EnvSpec *one = spec;
            env_buildShared(g_shared, &one, 1u);
            return;
        }
    }
}

static const EnvSpec *spec_by_id(uint32_t envId) {
    for (uint32_t i = 0u; i < OAK_ENV_TABLE_COUNT; i++) {
        if (env_at(i)->id == envId) return env_at(i);
    }
    return 0;
}

static void ensure_extra_cap(uint32_t extraWords) {
    if (extraWords <= g_extraCapWords) return;
    g_cursorValid = 0u;
    free(g_evalExtraRaw);
    size_t allocWords = (size_t)extraWords + 64u;
    g_evalExtraRaw = (uint32_t *)calloc(allocWords, 4u);
    if (!g_evalExtraRaw) __builtin_trap();
    g_evalExtra = (uint32_t *)(((uintptr_t)g_evalExtraRaw + 63u) & ~(uintptr_t)63u);
    g_extraCapWords = extraWords;
}

static void ensure_init_extra_cap(uint32_t extraWords) {
    if (extraWords <= g_initExtraCapWords) return;
    free(g_initExtraRaw);
    size_t allocWords = (size_t)extraWords + 64u;
    g_initExtraRaw = (uint32_t *)calloc(allocWords, 4u);
    if (!g_initExtraRaw) __builtin_trap();
    g_initExtra = (uint32_t *)(((uintptr_t)g_initExtraRaw + 63u) & ~(uintptr_t)63u);
    g_initExtraCapWords = extraWords;
}

static void ensure_scan_extra_cap(uint32_t extraWords) {
    if (extraWords <= g_scanExtraCapWords) return;
    g_scanCursorValid = 0u;
    free(g_scanExtraRaw);
    size_t allocWords = (size_t)extraWords + 64u;
    g_scanExtraRaw = (uint32_t *)calloc(allocWords, 4u);
    if (!g_scanExtraRaw) __builtin_trap();
    g_scanExtra = (uint32_t *)(((uintptr_t)g_scanExtraRaw + 63u) & ~(uintptr_t)63u);
    g_scanExtraCapWords = extraWords;
}

static void ensure_eval_cap(size_t need) {
    if (need <= g_evalCap) return;
    free(g_evalBuf);
    g_evalBuf = (uint32_t *)malloc(need);
    if (!g_evalBuf) __builtin_trap();
    g_evalCap = need;
}

static void ensure_scan_cap(size_t need) {
    if (need <= g_scanCap) return;
    free(g_scanBuf);
    g_scanBuf = (uint32_t *)malloc(need);
    if (!g_scanBuf) __builtin_trap();
    g_scanCap = need;
}

static uint8_t *resize_buf(uint8_t *ptr, size_t *cap, size_t need) {
    size_t alloc = need ? need : 1u;
    if (alloc <= *cap && (*cap <= 4u * 1024u * 1024u || *cap <= alloc * 2u)) return ptr;
    free(ptr);
    uint8_t *np = (uint8_t *)malloc(alloc);
    if (!np) __builtin_trap();
    *cap = alloc;
    return np;
}

static void pack_frame(const EnvSpec *s, uint32_t controls, const Lane *l, const uint32_t *extra, const float *ctrl, uint32_t *dst) {
    const float *shared = g_shared + env_sharedOffset(s->id);
    uint32_t at = 0u;
    for (uint32_t k = 0u; k < s->words; k++) dst[at++] = l->words[k];
    at += env_view(s->id, l->words, extra, shared, dst + at);
    for (uint32_t k = 0u; k < s->obs; k++) dst[at++] = floatWord(l->obs[k]);
    for (uint32_t k = 0u; k < controls; k++) dst[at++] = floatWord(ctrl[k]);
    dst[at++] = floatWord(l->tally.reward);
    dst[at++] = floatWord((float)l->tally.done);
}

static void init_env_lane(const EnvSpec *s, uint32_t seed, uint32_t horizon, uint32_t extraWords, Lane *l, uint32_t *extra) {
    l->tally = (LaneTally){ .hash = OAK_HASH_BASIS, .health = OAK_HEALTH_ALIVE };
    l->env = s->id;
    l->seed = seed;
    l->extraOffset = 0u;
    for (uint32_t i = 0u; i < OAK_ENV_WORDS_MAX; i++) l->words[i] = 0u;
    for (uint32_t i = 0u; i < OAK_ENV_OBS_MAX; i++) l->obs[i] = 0.0f;
    if (extraWords) memset(extra, 0, (size_t)extraWords * 4u);
    const float *shared = g_shared + env_sharedOffset(s->id);
    env_reset(s->id, seed, l->words, extra, horizon);
    env_observe(s->id, seed, l->words, extra, 0u, l->obs, shared);
}

static void load_ckpt(const BundleSlot *b, uint32_t idx, Lane *l, uint32_t *extra) {
    const uint8_t *p = b->ckptBuf + (size_t)idx * b->ckptRowBytes;
    memcpy(&l->tally, p, sizeof(LaneTally));
    p += sizeof(LaneTally);
    if (b->spec->words) { memcpy(l->words, p, b->spec->words * 4u); p += b->spec->words * 4u; }
    if (b->spec->obs) { memcpy(l->obs, p, b->spec->obs * 4u); p += b->spec->obs * 4u; }
    if (b->extraWords) memcpy(extra, p, (size_t)b->extraWords * 4u);
    l->env = b->spec->id;
    l->seed = b->seed;
}

static void load_action(const BundleSlot *b, uint32_t step, float *ctrl) {
    for (uint32_t d = 0u; d < OAK_ENV_ACT_MAX; d++) ctrl[d] = 0.0f;
    if (b->spec->box) {
        memcpy(ctrl, b->actionBuf + (size_t)step * b->controls * 4u, b->controls * 4u);
    } else {
        ctrl[0] = (float)b->actionBuf[step];
    }
}

EMSCRIPTEN_KEEPALIVE void *wasm_alloc(uint32_t bytes) { return malloc(bytes ? bytes : 1u); }
EMSCRIPTEN_KEEPALIVE void wasm_free(void *p) { free(p); }
EMSCRIPTEN_KEEPALIVE uint32_t wasm_shared_bytes(void) { return (uint32_t)(env_sharedWords() * sizeof(float)); }
EMSCRIPTEN_KEEPALIVE int32_t wasm_env_id_by_name(const char *name) {
    const EnvSpec *s = env_named(name);
    return s ? (int32_t)s->id : -1;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_load_all_shared(const uint8_t *src, uint32_t bytes) {
    uint32_t expected = (uint32_t)(env_sharedWords() * sizeof(float));
    if (!src || bytes != expected) return 0u;
    ensure_shared_alloc();
    memcpy(g_shared, src, expected);
    for (uint32_t i = 0u; i < OAK_ENV_TABLE_COUNT; i++) g_sharedBuilt[i] = 1u;
    g_allSharedLoaded = 1u;
    g_cursorValid = 0u;
    g_scanCursorValid = 0u;
    return 1u;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_width(void) { return g_lastWidth; }
EMSCRIPTEN_KEEPALIVE uint32_t wasm_controls(void) { return g_lastControls; }
EMSCRIPTEN_KEEPALIVE uint32_t *wasm_eval_buf_ptr(void) { return g_evalBuf; }
EMSCRIPTEN_KEEPALIVE uint32_t *wasm_scan_buf_ptr(void) { return g_scanBuf; }

EMSCRIPTEN_KEEPALIVE uint32_t wasm_init_frame(uint32_t envId, uint32_t seed, uint32_t horizon) {
    const EnvSpec *spec = spec_by_id(envId);
    if (!spec) return 0u;
    ensure_shared_for(spec);
    uint32_t controls = spec->box ? spec->actions : 1u;
    uint32_t viewWords = env_view(spec->id, 0, 0, 0, 0);
    uint32_t width = spec->words + viewWords + spec->obs + controls + 2u;
    uint32_t extraWords = env_extraWords(spec->id, horizon);
    ensure_init_extra_cap(extraWords);
    ensure_eval_cap((size_t)OAK_EVAL_CAP * width * 4u);
    init_env_lane(spec, seed, horizon, extraWords, &g_initLane, g_initExtra);
    float zeroCtrl[OAK_ENV_ACT_MAX] = {0};
    pack_frame(spec, controls, &g_initLane, g_initExtra, zeroCtrl, g_evalBuf);
    g_lastWidth = width;
    g_lastControls = controls;
    return width;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_slot_begin(uint32_t slot, const uint8_t *hdrBytes, uint32_t hdrLen) {
    if (slot >= OAK_SLOTS || !hdrBytes || hdrLen < sizeof(BundleHeader)) return 0u;
    BundleHeader h;
    memcpy(&h, hdrBytes, sizeof h);
    if (h.magic != OAK_BUNDLE_MAGIC || h.keyStride == 0u || h.chunkSteps == 0u) return 0u;
    const EnvSpec *spec = spec_by_id(h.envId);
    if (!spec) return 0u;
    ensure_shared_for(spec);
    uint32_t controls = spec->box ? spec->actions : 1u;
    uint32_t viewWords = env_view(spec->id, 0, 0, 0, 0);
    uint32_t width = spec->words + viewWords + spec->obs + controls + 2u;
    uint32_t extraWords = env_extraWords(spec->id, h.horizon);
    uint32_t ckptRowBytes = (uint32_t)sizeof(LaneTally) + (spec->words + spec->obs + extraWords) * 4u;
    uint32_t ckptStride = oak_ckpt_stride(h.horizon, ckptRowBytes);
    uint32_t ckptCount = oak_ckpt_count(h.horizon, ckptStride);
    size_t actionBytes = spec->box ? (size_t)h.horizon * controls * 4u : (size_t)h.horizon;
    if (h.width != width || h.controls != controls || h.isBox != spec->box || h.extraWords != extraWords ||
        h.ckptStride != ckptStride || h.ckptRowBytes != ckptRowBytes || h.ckptCount != ckptCount || h.actionBytes != actionBytes) {
        return 0u;
    }
    ensure_extra_cap(extraWords);
    ensure_eval_cap((size_t)OAK_EVAL_CAP * width * 4u);
    if (g_cursorValid && g_cursorSlot == slot) g_cursorValid = 0u;
    if (g_scanCursorValid && g_scanCursorSlot == slot) g_scanCursorValid = 0u;
    BundleSlot *b = &g_slots[slot];
    b->spec = spec;
    b->seed = h.seed;
    b->horizon = h.horizon;
    b->width = width;
    b->controls = controls;
    b->extraWords = extraWords;
    b->ckptStride = ckptStride;
    b->ckptRowBytes = ckptRowBytes;
    b->ckptCount = ckptCount;
    b->loadedSteps = 0u;
    b->used = 1u;
    b->actionBytes = actionBytes;
    b->ckptBytes = (size_t)ckptCount * ckptRowBytes;
    b->actionBuf = resize_buf(b->actionBuf, &b->actionCap, b->actionBytes);
    b->ckptBuf = resize_buf(b->ckptBuf, &b->ckptCap, b->ckptBytes);
    g_activeSlot = slot;
    g_lastWidth = width;
    g_lastControls = controls;
    return width;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_slot_append_chunk(uint32_t slot, const uint8_t *chunkBytes, uint32_t chunkLen) {
    if (slot >= OAK_SLOTS || !chunkBytes || chunkLen < sizeof(ChunkHeader)) return 0xffffffffu;
    BundleSlot *b = &g_slots[slot];
    if (!b->used || !b->spec) return 0xffffffffu;
    ChunkHeader ch;
    memcpy(&ch, chunkBytes, sizeof ch);
    if (ch.magic != OAK_CHUNK_MAGIC || ch.startStep != b->loadedSteps || chunkLen != sizeof ch + ch.payloadBytes) return 0xffffffffu;
    uint32_t endStep = ch.startStep + ch.nSteps;
    if (endStep > b->horizon) return 0xffffffffu;
    size_t actBytes = b->spec->box ? (size_t)ch.nSteps * b->controls * 4u : (size_t)ch.nSteps;
    uint32_t hasCkpt = oak_chunk_has_ckpt(endStep, b->horizon, b->ckptStride);
    size_t ckptBytes = hasCkpt ? (size_t)b->ckptRowBytes : 0u;
    uint32_t keysCount = oak_chunk_keys(ch.startStep, endStep, OAK_KEY_STRIDE);
    size_t keyBytes = (size_t)keysCount * b->width * 4u;
    if (actBytes + ckptBytes + keyBytes != ch.payloadBytes) return 0xffffffffu;
    const uint8_t *p = chunkBytes + sizeof ch;
    if (actBytes) {
        size_t dstOff = b->spec->box ? (size_t)ch.startStep * b->controls * 4u : (size_t)ch.startStep;
        memcpy(b->actionBuf + dstOff, p, actBytes);
        p += actBytes;
    }
    if (hasCkpt) {
        uint32_t ckptIdx = (endStep / b->ckptStride) - 1u;
        memcpy(b->ckptBuf + (size_t)ckptIdx * b->ckptRowBytes, p, ckptBytes);
    }
    b->loadedSteps = endStep;
    return endStep;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_slot_select(uint32_t slot) {
    if (slot >= OAK_SLOTS || !g_slots[slot].used) return 0u;
    g_activeSlot = slot;
    g_lastWidth = g_slots[slot].width;
    g_lastControls = g_slots[slot].controls;
    return g_lastWidth;
}

EMSCRIPTEN_KEEPALIVE void wasm_slot_free(uint32_t slot) {
    if (slot >= OAK_SLOTS) return;
    if (g_cursorValid && g_cursorSlot == slot) g_cursorValid = 0u;
    if (g_scanCursorValid && g_scanCursorSlot == slot) g_scanCursorValid = 0u;
    BundleSlot *b = &g_slots[slot];
    free(b->actionBuf);
    free(b->ckptBuf);
    memset(b, 0, sizeof *b);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_slot_bytes(uint32_t slot) {
    if (slot >= OAK_SLOTS || !g_slots[slot].used) return 0u;
    return (uint32_t)(g_slots[slot].actionCap + g_slots[slot].ckptCap);
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_slot_loaded(uint32_t slot) {
    if (slot >= OAK_SLOTS || !g_slots[slot].used) return 0u;
    return g_slots[slot].loadedSteps;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_import_bundle(uint32_t slot, const uint8_t *src, uint32_t len) {
    if (!src || len < sizeof(BundleHeader) + sizeof(BundleFooter)) return 0u;
    uint32_t width = wasm_slot_begin(slot, src, len);
    if (!width) return 0u;
    BundleHeader h;
    memcpy(&h, src, sizeof h);
    size_t pos = sizeof(BundleHeader) + (size_t)width * 4u;
    if (pos > len) return 0u;
    for (uint32_t c = 0u; c < h.chunkCount; c++) {
        if (pos + sizeof(ChunkHeader) > len) return 0u;
        ChunkHeader ch;
        memcpy(&ch, src + pos, sizeof ch);
        size_t fullChunk = sizeof ch + ch.payloadBytes;
        if (pos + fullChunk > len) return 0u;
        if (wasm_slot_append_chunk(slot, src + pos, (uint32_t)fullChunk) == 0xffffffffu) return 0u;
        pos += fullChunk;
    }
    if (pos + sizeof(BundleFooter) != len) return 0u;
    BundleFooter f;
    memcpy(&f, src + pos, sizeof f);
    if (f.magic != OAK_FOOTER_MAGIC) return 0u;
    return width;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_eval_range(uint32_t startStep, uint32_t count) {
    if (g_activeSlot >= OAK_SLOTS) return 0u;
    const BundleSlot *b = &g_slots[g_activeSlot];
    if (!b->used || !b->spec || startStep > b->loadedSteps || count == 0u) return 0u;
    if (count > OAK_EVAL_CAP) count = OAK_EVAL_CAP;
    uint32_t endStep = startStep + count - 1u;
    if (endStep > b->loadedSteps) endStep = b->loadedSteps;
    uint32_t ckptIdx = (b->ckptStride < b->horizon) ? (startStep / b->ckptStride) : 0u;
    if (ckptIdx > b->ckptCount) ckptIdx = b->ckptCount;
    uint32_t base = ckptIdx * b->ckptStride;
    uint32_t cur;
    if (g_cursorValid && g_cursorSlot == g_activeSlot && g_cursorStep <= startStep && g_cursorStep >= base) {
        cur = g_cursorStep;
    } else {
        if (base == 0u) {
            init_env_lane(b->spec, b->seed, b->horizon, b->extraWords, &g_evalLane, g_evalExtra);
        } else {
            load_ckpt(b, ckptIdx - 1u, &g_evalLane, g_evalExtra);
        }
        cur = base;
    }
    const EnvSpec *s = b->spec;
    uint32_t env = s->id, seed = b->seed;
    const float *shared = g_shared + env_sharedOffset(env);
    uint32_t emitted = 0u;
    float ctrl[OAK_ENV_ACT_MAX] = {0};
    if (cur == startStep) {
        if (startStep > 0u) load_action(b, startStep - 1u, ctrl);
        pack_frame(s, b->controls, &g_evalLane, g_evalExtra, ctrl, g_evalBuf);
        emitted = 1u;
    }
    while (cur < endStep) {
        load_action(b, cur, ctrl);
        uint32_t done = 0u;
        float reward = env_step(env, seed, cur + 1u, ctrl, g_evalLane.words, g_evalExtra, g_evalLane.obs, &done, shared);
        g_evalLane.tally.done = done;
        g_evalLane.tally.reward = reward;
        g_evalLane.tally.step = cur + 1u;
        cur += 1u;
        if (cur >= startStep) {
            pack_frame(s, b->controls, &g_evalLane, g_evalExtra, ctrl, g_evalBuf + (size_t)emitted * b->width);
            emitted++;
        }
    }
    g_cursorValid = 1u;
    g_cursorSlot = g_activeSlot;
    g_cursorStep = cur;
    return emitted;
}

EMSCRIPTEN_KEEPALIVE uint32_t wasm_scan_range(uint32_t slot, uint32_t startStep, uint32_t count) {
    if (slot >= OAK_SLOTS) return 0u;
    const BundleSlot *b = &g_slots[slot];
    if (!b->used || !b->spec || startStep > b->loadedSteps || count == 0u) return 0u;
    if (count > OAK_EVAL_CAP) count = OAK_EVAL_CAP;
    ensure_scan_extra_cap(b->extraWords);
    ensure_scan_cap((size_t)OAK_EVAL_CAP * b->width * 4u);
    uint32_t endStep = startStep + count - 1u;
    if (endStep > b->loadedSteps) endStep = b->loadedSteps;
    uint32_t ckptIdx = (b->ckptStride < b->horizon) ? (startStep / b->ckptStride) : 0u;
    if (ckptIdx > b->ckptCount) ckptIdx = b->ckptCount;
    uint32_t base = ckptIdx * b->ckptStride;
    uint32_t cur;
    if (g_scanCursorValid && g_scanCursorSlot == slot && g_scanCursorStep <= startStep && g_scanCursorStep >= base) {
        cur = g_scanCursorStep;
    } else {
        if (base == 0u) {
            init_env_lane(b->spec, b->seed, b->horizon, b->extraWords, &g_scanLane, g_scanExtra);
        } else {
            load_ckpt(b, ckptIdx - 1u, &g_scanLane, g_scanExtra);
        }
        cur = base;
    }
    const EnvSpec *s = b->spec;
    uint32_t env = s->id, seed = b->seed;
    const float *shared = g_shared + env_sharedOffset(env);
    uint32_t emitted = 0u;
    float ctrl[OAK_ENV_ACT_MAX] = {0};
    if (cur == startStep) {
        if (startStep > 0u) load_action(b, startStep - 1u, ctrl);
        pack_frame(s, b->controls, &g_scanLane, g_scanExtra, ctrl, g_scanBuf);
        emitted = 1u;
    }
    while (cur < endStep) {
        load_action(b, cur, ctrl);
        uint32_t done = 0u;
        float reward = env_step(env, seed, cur + 1u, ctrl, g_scanLane.words, g_scanExtra, g_scanLane.obs, &done, shared);
        g_scanLane.tally.done = done;
        g_scanLane.tally.reward = reward;
        g_scanLane.tally.step = cur + 1u;
        cur += 1u;
        if (cur >= startStep) {
            pack_frame(s, b->controls, &g_scanLane, g_scanExtra, ctrl, g_scanBuf + (size_t)emitted * b->width);
            emitted++;
        }
    }
    g_scanCursorValid = 1u;
    g_scanCursorSlot = slot;
    g_scanCursorStep = cur;
    return emitted;
}
