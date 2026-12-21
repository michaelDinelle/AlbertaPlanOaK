#ifndef OAK_BUNDLE_FORMAT_H
#define OAK_BUNDLE_FORMAT_H
#include <stdint.h>
#include "env.h"

#define OAK_BUNDLE_MAGIC 0x424B414Fu
#define OAK_CHUNK_MAGIC 0x4B48434Fu
#define OAK_FOOTER_MAGIC 0x544F4F46u
#define OAK_KEY_STRIDE 1000u
#define OAK_CHUNK_STEPS 2000u

static inline uint64_t oak_shared_bytes(const EnvSpec *spec) {
    uint64_t offset = env_sharedOffset(spec->id), end = env_sharedWords();
    for (uint32_t i = 0; i < OAK_ENV_TABLE_COUNT; i++) {
        uint64_t next = env_sharedOffset(env_at(i)->id);
        if (next > offset && next < end) end = next;
    }
    return (end - offset) * sizeof(float);
}

typedef struct {
    uint32_t magic, envId, policy, seed, horizon, width, controls, isBox;
    uint32_t extraWords, ckptStride, keyStride, chunkSteps;
    uint32_t expectedHashLo, expectedHashHi, ckptCount, keyCount;
    uint32_t actionBytes, ckptRowBytes, chunkCount, reserved;
} BundleHeader;

typedef struct {
    uint32_t magic, startStep, nSteps, payloadBytes;
} ChunkHeader;

typedef struct {
    uint32_t magic, hashLo, hashHi, health;
} BundleFooter;

static inline uint32_t oak_ckpt_stride(uint32_t horizon, uint32_t rowBytes) {
    uint64_t targetBytes = 4ull * 1024ull * 1024ull;
    if (horizon <= OAK_CHUNK_STEPS || rowBytes == 0u || (uint64_t)rowBytes > targetBytes) {
        return horizon ? horizon : OAK_CHUNK_STEPS;
    }
    uint32_t stride = OAK_CHUNK_STEPS;
    uint64_t count = (uint64_t)(horizon - 1u) / stride;
    if (count * (uint64_t)rowBytes > targetBytes) {
        uint64_t maxRows = targetBytes / (uint64_t)rowBytes;
        if (maxRows < 1u) return horizon;
        uint64_t raw = ((uint64_t)horizon + maxRows) / (maxRows + 1u);
        stride = (uint32_t)(((raw + OAK_CHUNK_STEPS - 1ull) / OAK_CHUNK_STEPS) * OAK_CHUNK_STEPS);
        if (stride < OAK_CHUNK_STEPS) stride = OAK_CHUNK_STEPS;
        if (stride > horizon) stride = horizon;
    }
    return stride;
}

static inline uint32_t oak_ckpt_count(uint32_t horizon, uint32_t ckptStride) {
    if (ckptStride == 0u || ckptStride >= horizon) return 0u;
    return (horizon - 1u) / ckptStride;
}

static inline uint32_t oak_chunk_has_ckpt(uint32_t endStep, uint32_t horizon, uint32_t ckptStride) {
    return (endStep < horizon && ckptStride > 0u && ckptStride < horizon && (endStep % ckptStride) == 0u) ? 1u : 0u;
}

static inline uint32_t oak_chunk_keys(uint32_t startStep, uint32_t endStep, uint32_t keyStride) {
    return (endStep / keyStride) - (startStep / keyStride);
}

#endif
