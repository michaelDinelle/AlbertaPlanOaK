void oakFork(uint32_t *dst, const uint32_t *src) {
#ifdef OAK_FORK_ACTIVE
    if (oakForkActive(dst, src)) return;
#endif
    __builtin_memcpy(dst, src, sizeof(uint32_t) * oak_stateWords());
}
