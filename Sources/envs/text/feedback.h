static uint32_t *previousCounts(Reader *b, uint32_t node) {
    if (model != PREVIOUS || b->pending || !node || node >= TEXT_NODES) abort();
    uint32_t last = b->target.length ? b->target.history[0] : TEXT_SYMBOLS;
    return b->storage + (last*TEXT_NODES + node)*TEXT_ARITY;
}

void textFeedback(uint32_t *state, uint32_t node, uint32_t symbol) {
    Reader *b = (Reader *)state;
    if (symbol >= TEXT_ARITY) abort();
    uint32_t *counts = previousCounts(b,node);
    counts[symbol]++;
    if (node >= TEXT_SYMBOLS/TEXT_ARITY) remember(&b->target, (node*TEXT_ARITY + symbol) & UCHAR_MAX);
}

void textPrevious(uint32_t *state, uint32_t node, float *ctrl) {
    const uint32_t *counts = previousCounts((Reader *)state,node);
    double n = 0;
    for (uint32_t i = 0; i < TEXT_ARITY; i++) n += counts[i];
    double total = n + (double)TEXT_ARITY*0.5;
    for (uint32_t i = 0; i < TEXT_ARITY; i++)
        ctrl[i] = (float)(((double)counts[i]+0.5)/total - 1.0/(double)TEXT_ARITY);
}

uint32_t textTarget(const uint32_t *extra, const float *shared, uint32_t seed) {
    return currentByte((const Reader *)extra, source(shared, seed));
}

void textForecast(uint32_t *extra, const TextChoice *choices, uint32_t byte, double loss) {
    Reader *b = (Reader *)extra;
    if (b->pending || model > PREVIOUS) abort();
    if (b->log.at < b->log.length && b->log.at == b->log.answer) {
        uint32_t d = CHAR_BIT - 1u - b->log.branch;
        TextChoice v = choices[d / TEXT_SHIFT];
        b->one[d] = d & 1u ? textConditional(v,(byte >> b->log.branch) & 2u) : textMarginal(v);
    }
    b->surprise = loss;
    b->pending = 2u;
}

void textIndex(const float *shared, uint32_t seed, uint32_t *events, uint8_t *bytes) {
    Reader b = {0};
    b.cursor[1] = 400000u;
    uint32_t words[OAK_ENV_WORDS_MAX] = {0};
    const unsigned char *data = source(shared, seed);
    for (uint32_t i = 0; i < BOOK_STEPS; i++) {
        Text *t = &b.log;
        if (t->at < t->length && t->at == t->answer) {
            if (t->start >= t->published || t->published > i) abort();
            *events++ = i;
            *events++ = t->start;
            *events++ = t->published;
            *events++ = 7u - t->branch;
        }
        bytes[i] = (uint8_t)currentByte(&b, data);
        advance(&b, seed, i + 1u, bytes[i], words);
    }
    *events = UINT32_MAX;
}
