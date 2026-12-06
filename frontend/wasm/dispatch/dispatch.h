#ifndef OAK_WASM_DISPATCH_H
#define OAK_WASM_DISPATCH_H

#include <stddef.h>

#define DISPATCH_APPLY_AUTO 0

static inline void dispatch_apply_f(size_t iterations, void *queue, void *context, void (*work)(void *, size_t)) {
    (void)queue;
    for (size_t i = 0; i < iterations; i++) work(context, i);
}

#endif
