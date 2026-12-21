enum {
    IDEAL, PREVIOUS, SUFFIX, BYTE8, BYTE32, BYTE128, ISOLATED, ADDITIONAL,
    HISTORY = 16, INPUTS = 8, MAX_WIDTH = 128, SLOTS = 1 << 21
};

static uint32_t model;

typedef struct {
    uint32_t zero, one;
} Counts;

typedef struct {
    uint32_t key;
    Counts counts;
} Context;

typedef struct {
    uint32_t history[HISTORY];
    uint32_t length;
} Past;

typedef struct {
    double one[8], surprise;
    uint32_t pending;
    Past target, support;
    Text log;
    Counts keys[256];
    uint32_t cursor[2], writer, passage, sinceLog;
    float hidden[MAX_WIDTH], predictions[8];
    uint32_t storage[];
} Reader;

static uint32_t width(void) {
    return model == BYTE8 ? 8u : model == BYTE128 ? 128u : 32u;
}

static uint32_t networkWords(void) {
    return 2u * (INPUTS * 257u + 256u) * width();
}

static void remember(Past *past, uint32_t byte) {
    for (uint32_t i = HISTORY - 1u; i; i--) past->history[i] = past->history[i - 1u];
    past->history[0] = byte;
    past->length++;
}

static void countBit(Counts *c, uint32_t bit) {
    if (bit) c->one++;
    else c->zero++;
}

static double suffixMix(Reader *b, uint32_t prefix, uint32_t bit, int update, double *shorter) {
    uint32_t key = (2166136261u ^ prefix) * 16777619u;
    double p = 0.5;
    Context *table = (Context *)b->storage;
    for (uint32_t k = 0; k <= HISTORY && k <= b->target.length; k++) {
        if (k) key = (key ^ (b->target.history[k - 1u] + 256u)) * 16777619u;
        uint32_t hash = (key ^ (key >> 16)) * 0x9e3779b9u;
        uint32_t index = k == 0 ? prefix : k == 1 ? 256u + (b->target.history[0] << 8) + prefix :
                         257u * 256u + (uint32_t)(((uint64_t)hash * (SLOTS - 257u * 256u)) >> 32);
        Context *slot = table + index;
        if (slot->key != key || !(slot->counts.zero | slot->counts.one)) {
            if (update) {
                slot->key = key;
                slot->counts = (Counts){1u - bit, bit};
            }
            break;
        }
        Counts *c = &slot->counts;
        double escape = 1.0 + (c->zero && c->one);
        p = ((bit ? c->one : c->zero) + escape * p) / (c->zero + c->one + escape);
        if (update) countBit(c, bit);
        if (k == 3u) *shorter = p;
    }
    if (*shorter < 0.0) *shorter = p;
    return p;
}

static void networkInit(float *net, uint32_t seed) {
    uint32_t size = networkWords() / 2u;
    for (uint32_t i = 0; i < size; i += 4u) {
        u4 r = philox4x32(seed, ENV_RNG_STREAM, i / 4u, 2u, 0u, 0u);
        uint32_t draw[] = { r.x, r.y, r.z, r.w };
        float scale = sqrtf(3.0f / (float)(i < INPUTS * 257u * width() ? INPUTS : width()));
        for (uint32_t j = 0; j < 4; j++) net[i + j] = scale * (2.0f * u01(draw[j]) - 1.0f);
    }
}

static uint32_t feature(const Past *past, uint32_t i) {
    return i * 257u + (i < past->length ? past->history[i] : 256u);
}

static void encodeHistory(const float *net, const Past *past, float *hidden) {
    uint32_t w = width();
    memset(hidden, 0, w * sizeof *hidden);
    for (uint32_t i = 0; i < INPUTS; i++) {
        const float *row = net + feature(past, i) * w;
        for (uint32_t j = 0; j < w; j++) hidden[j] += row[j];
    }
    for (uint32_t j = 0; j < w; j++) hidden[j] = hidden[j] > 0.0f ? hidden[j] : 0.0f;
}

static float logOdds(const float *net, const float *hidden, uint32_t prefix) {
    const float *row = net + (INPUTS * 257u + prefix) * width();
    float logit = 0.0f;
    for (uint32_t j = 0; j < width(); j++) logit += hidden[j] * row[j];
    return logit;
}

static void adaGrad(float *row, const float *gradient, float scale) {
    float *energy = row + networkWords() / 2u;
    for (uint32_t j = 0; j < width(); j++) {
        float g = gradient[j];
        energy[j] += g * g;
        row[j] += scale * g / sqrtf(1.0f + energy[j]);
    }
}

static void learnByte(float *net, const Past *past, const float *hidden, uint32_t byte,
                       const float *predictions) {
    float grad[MAX_WIDTH] = {0}, delta[MAX_WIDTH];
    float scale = 1.0f / sqrtf((float)(width() * INPUTS));
    for (uint32_t s = 0; s < 8; s++) {
        uint32_t node = (byte | 256u) >> (s + 1u), bit = (byte >> s) & 1u;
        float p = predictions ? predictions[s] : 1.0f / (1.0f + expf(-logOdds(net, hidden, node)));
        float *row = net + (INPUTS * 257u + node) * width();
        float error = (float)bit - p;
        for (uint32_t j = 0; j < width(); j++) {
            delta[j] = error * hidden[j];
            grad[j] += error * row[j];
        }
        adaGrad(row, delta, scale);
    }
    for (uint32_t j = 0; j < width(); j++) if (hidden[j] <= 0.0f) grad[j] = 0.0f;
    for (uint32_t i = 0; i < INPUTS; i++) adaGrad(net + feature(past, i) * width(), grad, scale);
}

static float *network(Reader *b) {
    uint32_t offset = model == ISOLATED && b->writer ? networkWords() : 0u;
    return (float *)(b->storage + offset);
}
