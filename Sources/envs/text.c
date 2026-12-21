#include "../env.h"
#include <stdio.h>
#include <string.h>
#ifndef __EMSCRIPTEN__
#include <CommonCrypto/CommonDigest.h>
#endif
#include "text/signals.h"
#include "text/rules.h"
#include "text/models.h"

#define BOOK_FIRST 16000u
#define BOOK_STEPS 1000000u
#define BOOK_SIZE (BOOK_STEPS * OAK_ENV_SEEDS)
#define BOOK_TARGETS "9045e2557bf9f1975baba0f4b931b236c6ef35027c63840eb0230aa211ae5bc9"
#define BOOK_SUPPORT "37cc975168b15e74a42ad0038f6ac5985223cf890171a9be424666de5e652492"

enum {
    LAST, HASH, PROSE, LOG_BYTES, QUESTIONS, SWAPS, ONES, BIT_LOSS, FLIPPED_LOSS, LOCAL_BIT_LOSS,
    CORRECT_TWICE, DISTANCE, SHORT, SHORT_ERR, SUPPORT_HASH, SAMPLES, LABELS, EXAMPLES, IMPOSSIBLE
};

#ifndef __EMSCRIPTEN__
int text_control(const char *name) {
    const char *names[] = { "previous", "suffix", "byte8", "byte32", "byte128", "isolated", "additional" };
    for (uint32_t i = 0; i < sizeof names / sizeof *names; i++) if (!strcmp(name, names[i])) {
        model = PREVIOUS + i;
        return 1;
    }
    return 0;
}

static void loadBook(unsigned char *data, const char *id) {
    char path[128], hex[65];
    snprintf(path, sizeof path, ".oak-benchmarks/books/%s", id);
    FILE *f = fopen(path, "rb");
    if (!f || fread(data, 1u, BOOK_SIZE, f) != BOOK_SIZE || fgetc(f) != EOF || ferror(f) || fclose(f)) {
        fprintf(stderr, "Incomplete corpus %s, run python3 Sources/envs/text/stage.py\n", id);
        abort();
    }
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, BOOK_SIZE, hash);
    for (uint32_t i = 0u; i < sizeof hash; i++) sprintf(hex + 2u * i, "%02x", hash[i]);
    if (strcmp(hex, id)) {
        fprintf(stderr, "Corpus hash mismatch %s\n", id);
        abort();
    }
}
#endif

uint64_t text_shared(float *table) {
    if (table) {
#ifndef __EMSCRIPTEN__
        unsigned char *data = (unsigned char *)table;
        loadBook(data, BOOK_TARGETS);
        if (model == ADDITIONAL) loadBook(data + BOOK_SIZE, BOOK_SUPPORT);
#else
        abort();
#endif
    }
    return (model == ADDITIONAL ? 2u : 1u) * BOOK_SIZE / sizeof(float);
}

uint32_t text_extraWords(uint32_t instance, uint32_t steps) {
    (void)instance; (void)steps;
    uint32_t base = sizeof(Reader) / sizeof(uint32_t);
    if (model == IDEAL) return base;
    if (model == PREVIOUS) return base + (TEXT_SYMBOLS+1u)*TEXT_NODES*TEXT_ARITY*sizeof(uint32_t) / sizeof(uint32_t);
    if (model == SUFFIX) return base + SLOTS * sizeof(Context) / sizeof(uint32_t);
    return base + networkWords() * (model == ISOLATED ? 2u : 1u);
}

void text_reset(uint32_t instance, uint32_t seed, uint32_t *words, uint32_t *extra, uint32_t steps) {
    (void)instance;
    if (seed - BOOK_FIRST >= OAK_ENV_SEEDS || steps > BOOK_STEPS) abort();
    Reader *b = (Reader *)extra;
    words[HASH] = 2166136261u;
    b->cursor[1] = 400000u;
    if (model >= BYTE8) {
        networkInit((float *)b->storage, seed);
        if (model == ISOLATED) memcpy(b->storage + networkWords(), b->storage, networkWords() * sizeof(float));
        if (model == ADDITIONAL) words[SUPPORT_HASH] = 2166136261u;
    }
}

static const unsigned char *source(const float *shared, uint32_t seed) {
    return (const unsigned char *)shared + (seed - BOOK_FIRST) * BOOK_STEPS;
}

static uint32_t currentByte(const Reader *b, const unsigned char *data) {
    if (b->log.at < b->log.length) return b->log.line[b->log.at];
    uint32_t at = b->cursor[b->writer];
    if (at >= (b->writer ? BOOK_STEPS : 400000u)) abort();
    return data[at];
}

void text_observe(uint32_t instance, uint32_t seed, const uint32_t *words, const uint32_t *extra,
                   uint32_t step, float *obs, const float *shared) {
    (void)instance; (void)seed; (void)extra; (void)shared;
    textHistory(obs, words[LAST], step);
}

static void accumulate(uint32_t *words, uint32_t key, float loss) {
    float sum = wordFloat(words[key]), add = loss - wordFloat(words[key + 1u]);
    words[key] = floatWord(sum + add);
    words[key + 1u] = floatWord(((sum + add) - sum) - add);
}

static float comparator(Reader *b, uint32_t *w, uint32_t index, uint32_t byte, const unsigned char *data) {
    if (model < SUFFIX) abort();
    double loss = 0.0;
    if (model == SUFFIX) {
        for (uint32_t s = 0; s < 8; s++) {
            uint32_t node = (byte | 256u) >> (s + 1u), bit = (byte >> s) & 1u;
            double shorter = -1.0;
            double actual = suffixMix(b, node, bit, 0, &shorter);
            double other = -1.0;
            b->one[7u-s] = bit ? actual : suffixMix(b, node, 1u, 0, &other);
            loss -= log2(actual);
            accumulate(w, SHORT, (float)-log2(shorter));
        }
        for (uint32_t s = 0; s < 8; s++) {
            double shorter = -1.0;
            suffixMix(b, (byte | 256u) >> (s + 1u), (byte >> s) & 1u, 1, &shorter);
        }
    } else {
        float *net = network(b);
        encodeHistory(net, &b->target, b->hidden);
        for (uint32_t s = 0; s < 8; s++) {
            uint32_t node = (byte | 256u) >> (s + 1u), bit = (byte >> s) & 1u;
            double logit = (double)logOdds(net, b->hidden, node);
            double wrong = bit ? -logit : logit;
            loss += (fmax(wrong, 0.0) + log1p(exp(-fabs(logit)))) * M_LOG2E;
            b->one[7u-s] = 1.0 / (1.0 + exp(-logit));
            b->predictions[s] = (float)b->one[7u-s];
        }
        learnByte(net, &b->target, b->hidden, byte, b->predictions);
        if (model == ADDITIONAL) {
            encodeHistory(net, &b->support, b->hidden);
            uint32_t auxiliary = data[BOOK_SIZE + index];
            learnByte(net, &b->support, b->hidden, auxiliary, NULL);
            w[SUPPORT_HASH] = (w[SUPPORT_HASH] ^ auxiliary) * 16777619u;
            remember(&b->support, auxiliary);
        }
    }
    w[EXAMPLES] += 1u + (model == ADDITIONAL);
    w[LABELS] += 8u * (1u + (model == ADDITIONAL));
    remember(&b->target, byte);
    return (float)-loss;
}

static void advance(Reader *b, uint32_t seed, uint32_t step, uint32_t byte, uint32_t *w) {
    Text *t = &b->log;
    if (t->at < t->length) {
        if (w && t->at == t->answer) {
            uint32_t shift = t->branch, bit = (byte >> shift) & 1u;
            double q = b->one[7u - shift], actual = bit ? q : 1.0 - q;
            Counts *c = &b->keys[(256u | byte) >> (shift + 1u)];
            float p = ((float)c->one + 0.5f) / (float)(c->zero + c->one + 1u);
            countBit(c, bit);
            w[QUESTIONS]++;
            w[SWAPS] += t->swap;
            w[ONES] += bit;
            if (b->pending == 2u) {
                w[BIT_LOSS] = floatWord(wordFloat(w[BIT_LOSS]) - (float)log2(actual));
                if (actual == 1.0) w[IMPOSSIBLE]++;
                else w[FLIPPED_LOSS] = floatWord(wordFloat(w[FLIPPED_LOSS]) - (float)log2(1.0 - actual));
                w[CORRECT_TWICE] += (actual >= 0.5) + (actual > 0.5);
            }
            w[LOCAL_BIT_LOSS] = floatWord(wordFloat(w[LOCAL_BIT_LOSS]) - log2f(bit ? p : 1.0f - p));
            w[DISTANCE] += step - 1u - t->published;
        }
        if (w) w[LOG_BYTES]++;
        t->at++;
    } else {
        if (w) w[PROSE]++;
        b->cursor[b->writer]++;
        b->passage++;
        b->sinceLog++;
        if (byte != '\n') return;
        if (b->sinceLog >= 384u && step <= BOOK_STEPS - sizeof t->line) {
            nextLine(t, seed, step);
            b->sinceLog = 0u;
        }
    }
    if (t->at == t->length && byte == '\n' && b->passage >= (b->writer ? 30000u : 20000u)) {
        b->writer ^= 1u;
        b->passage = 0u;
    }
}

int textExhausted(const uint32_t *state) {
    const Reader *b = (const Reader *)state;
    return b->log.at == b->log.length && b->cursor[b->writer] >= (b->writer ? BOOK_STEPS : 400000u);
}

void text_oracle(uint32_t instance, uint32_t seed, uint32_t step, const uint32_t *words, uint32_t *extra,
                 const float *obs, float *ctrl, const float *shared) {
    (void)instance; (void)words;
    Reader *b = (Reader *)extra;
    if (b->pending || model == PREVIOUS) abort();
    if (model != IDEAL) {
        b->pending = 1u;
        return;
    }
    uint32_t depth = step % TEXT_FACTORS;
    if (!shared || obs[CHAR_BIT] != (float)depth) abort();
    const unsigned char *data = source(shared, seed);
    if (step && !depth) {
        uint32_t emitted = 0;
        for (uint32_t i = 0; i < CHAR_BIT; i++) emitted = 2u*emitted + (obs[i] > 0);
        if (emitted != currentByte(b, data)) abort();
        advance(b, seed, step/TEXT_FACTORS, emitted, NULL);
    }
    if (textExhausted(extra)) {
        if (step / TEXT_FACTORS <= BOOK_STEPS || depth) abort();
        return;
    }
    uint32_t byte = currentByte(b, data);
    uint32_t remaining = CHAR_BIT - depth*TEXT_SHIFT;
    if (obs[CHAR_BIT+1u] != (float)((byte >> remaining) << remaining)*0x1p-7f) abort();
    uint32_t symbol = (byte >> (remaining-TEXT_SHIFT)) % TEXT_ARITY;
    for (uint32_t i = 0; i < TEXT_ARITY; i++) ctrl[i] = textCoordinate((float)(i == symbol));
}

float text_step(uint32_t instance, uint32_t seed, uint32_t step, const float *ctrl, uint32_t *words,
                 uint32_t *extra, float *obs, uint32_t *done, const float *shared) {
    Reader *b = (Reader *)extra;
    (void)ctrl;
    if (!b->pending) abort();
    const unsigned char *data = source(shared, seed);
    uint32_t byte = currentByte(b, data);
    float reward = b->pending == 2u ? (float)-b->surprise : comparator(b, words, step - 1u, byte, data);
    if (!isfinite(reward) || reward > 0.0f) abort();
    if (model == PREVIOUS) {
        words[EXAMPLES]++;
        words[LABELS] += 8u;
    }
    advance(b, seed, step, byte, words);
    b->pending = 0u;
    words[HASH] = (words[HASH] ^ byte) * 16777619u;
    words[LAST] = byte;
    words[SAMPLES]++;
    text_observe(instance, seed, words, extra, step, obs, shared);
    *done = 0u;
    return reward;
}

void text_report(FILE *out, const uint32_t *w) {
    fprintf(out, "{\"stream\":%u,\"samples\":%u,\"examples\":%u,\"labels\":%u,\"auxiliary\":%u",
            w[HASH], w[SAMPLES], w[EXAMPLES], w[LABELS], w[SUPPORT_HASH]);
    fprintf(out, ",\"prose\":%u,\"logBytes\":%u,\"questions\":%u,\"swaps\":%u,\"ones\":%u,"
                 "\"bitLoss\":%.9g,\"localBitLoss\":%.9g,\"correctTwice\":%u,\"distance\":%u",
            w[PROSE], w[LOG_BYTES], w[QUESTIONS], w[SWAPS], w[ONES], (double)wordFloat(w[BIT_LOSS]),
            (double)wordFloat(w[LOCAL_BIT_LOSS]), w[CORRECT_TWICE], w[DISTANCE]);
    if (w[IMPOSSIBLE]) fprintf(out, ",\"flippedLoss\":null,\"impossibleFlips\":%u", w[IMPOSSIBLE]);
    else fprintf(out, ",\"flippedLoss\":%.9g", (double)wordFloat(w[FLIPPED_LOSS]));
    if (model == SUFFIX) fprintf(out, ",\"shortLoss\":%.9g", (double)wordFloat(w[SHORT]));
    fputc('}', out);
}
