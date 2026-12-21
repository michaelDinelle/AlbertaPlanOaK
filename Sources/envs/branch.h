void oakFork(uint32_t *dst, const uint32_t *src) {
#ifdef OAK_FEATURE_STRIDE
    const OakAgent *a = (const OakAgent *)src;
    OakAgent *b = (OakAgent *)dst;
    if (a->box && a->actionCount > 3u && a->blockSteps + 1u < OAK_BLOCK) {
        __builtin_memcpy(b, a, __builtin_offsetof(OakAgent, cell));
        const uint32_t *active = a->cellActive + a->slot * OAK_CELLS;
        for (uint32_t i = 0; i < a->g.tuples; i++) b->boxCell32[active[i]] = a->boxCell32[active[i]];
        return;
    }
#endif
    __builtin_memcpy(dst, src, sizeof(uint32_t) * oak_stateWords());
}
