#include <mach-o/dyld.h>

enum { TEXT_STRIDE = OAK_WINDOW * 16u, TEXT_SLOTS = TEXT_HORIZON / TEXT_STRIDE + 1u };

typedef struct {
    uint64_t online, private;
    char visible[65], generated[65], cache[65], feedback[65];
    uint64_t received, delivered, samples, alternatives;
    double next;
} TextAudit;

static TextAudit textAudit[OAK_ENV_SEEDS];

static void textDigest(CC_SHA256_CTX *ctx, char hex[65]) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, ctx);
    for (uint32_t i = 0; i < sizeof digest; i++) sprintf(hex + 2u*i, "%02x", digest[i]);
}

static void digestStream(FILE *f, char hex[65]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    unsigned char data[32768];
    size_t n;
    rewind(f);
    while ((n = fread(data, 1, sizeof data, f))) CC_SHA256_Update(&ctx, data, (CC_LONG)n);
    if (ferror(f)) die("Cannot read replay evidence");
    textDigest(&ctx, hex);
    rewind(f);
}

static void transferState(FILE *f, void *data, size_t bytes, int save) {
    if (!bytes) return;
    size_t capacity = bytes + bytes / 4u + 4096u;
    uint8_t *buf = malloc(capacity);
    if (!buf) die("Cannot allocate seek memory");
    if (save) {
        size_t n = compression_encode_buffer(buf, capacity, data, bytes, NULL, COMPRESSION_LZ4);
        if (!n || fwrite(&n, sizeof n, 1, f) != 1 || fwrite(buf, 1, n, f) != n)
            die("Cannot save seek state");
    } else {
        size_t n;
        if (fread(&n, sizeof n, 1, f) != 1 || !n || n > capacity || fread(buf, 1, n, f) != n ||
            compression_decode_buffer(data, bytes, buf, n, NULL, COMPRESSION_LZ4) != bytes)
            die("Corrupt seek state");
    }
    free(buf);
}

static void textSeekState(FILE *f, Lane *l, uint32_t *state, uint32_t *extra, uint32_t policy, TextChoice *held, int save) {
    transferState(f, held, sizeof *held, save);
    transferState(f, l, sizeof *l, save);
    transferState(f, state, sizeof(uint32_t) * textStateWords(l->env,policy), save);
    transferState(f, extra, sizeof(uint32_t) * env_extraWords(l->env, TEXT_HORIZON), save);
}

static void verifyOutcomes(const TextPath *sealed, TextAudit *audit) {
    TextTree tree;
    textDistribution(sealed, &tree);
    TextPath start = textClone(sealed);
    uint32_t *memory = textMemory(start.bytes);
    for (uint32_t byte = 0; byte < TEXT_SYMBOLS; byte++) {
        uint32_t node = 1;
        double weight = 1.0;
        for (uint32_t d = 0; d < TEXT_FACTORS; d++) {
            uint32_t symbol = (byte >> (CHAR_BIT-(d+1u)*TEXT_SHIFT)) % TEXT_ARITY;
            weight *= tree.choice[node].q[symbol];
            float controls[TEXT_ARITY];
            for (uint32_t i = 0; i < TEXT_ARITY; i++) controls[i] = textCoordinate((float)(i == symbol));
            TextChoice altered = textAction(controls);
            if (textSample(altered, 0) != symbol || textSample(altered, UINT64_MAX) != symbol) die("Point mass sampling failed");
            altered.q[(symbol+1u)%TEXT_ARITY] = 3.0;
            altered = textNormalize(altered);
            if (textLog(altered.q[symbol]) != -2.0) die("Counterfactual log score failed");
            node = node*TEXT_ARITY + symbol;
        }
        if (weight != tree.mass[node]) die("Invalid withheld mass");
        audit->alternatives++;
        if (!weight) continue;
        TextPath test = start;
        test.state = memory;
        if (start.bytes) memcpy(test.state,start.state,start.bytes);
        TextScore actual = textAdvance(&test,byte,0,0);
        checkTree(&tree,&actual);
        if (actual.byte != byte || test.received != start.received + TEXT_FACTORS) die("Incomplete outcome");
    }
    textClose(&start);
    free(memory);
}

static void textAuditLane(Run *run, uint32_t laneIndex, TextPath *p, Lane *l, uint32_t *extra, const float *shared, float *sums) {
    TextAudit *audit = textAudit + laneIndex;
    char path[4096];
    snprintf(path, sizeof path, "%s/%u.state", run->audit, p->seed);
    FILE *f = fopen(path, "wb+x");
    uint64_t offsets[TEXT_SLOTS] = {0};
    if (!f || fwrite(offsets, sizeof offsets, 1, f) != 1) die("Cannot create seek file");
    TextPath writer = textClone(p), direct = textClone(p);
    if (writer.state == p->state || writer.state == extra || p->state == extra || direct.state == writer.state) abort();
    verifyOutcomes(&direct,audit);
    CC_SHA256_CTX sourceHash, writerHash, feedbackHash;
    CC_SHA256_Init(&feedbackHash);
    CC_SHA256_Init(&sourceHash);
    CC_SHA256_Init(&writerHash);
    TextScore *source = calloc(OAK_WINDOW, sizeof *source), *freeRun = calloc(OAK_WINDOW, sizeof *freeRun);
    if (!source || !freeRun) abort();
    for (uint32_t w = 0; w < run->windows; w++) {
        uint32_t start = p->step, count = run->steps - start;
        if (count > OAK_WINDOW) count = OAK_WINDOW;
        if (writer.step != start || direct.step != start) abort();
        if (start % TEXT_STRIDE == 0u) {
            offsets[start/TEXT_STRIDE] = (uint64_t)ftello(f);
            textSeekState(f, l, p->state, extra, p->policy, &p->held, 1);
        }
        uint64_t begin = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        for (uint32_t i = 0; i < count; i++) source[i] = textSource(p, l, extra, shared);
        audit->online += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - begin;
        sums[w] = l->tally.sum;
        begin = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        for (uint32_t i = 0; i < count; i++) freeRun[i] = textGenerate(&writer, 0u);
        audit->private += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - begin;
        for (uint32_t i = 0; i < count; i++) {
            const TextScore *s = source + i;
            double mass = 1.0;
            for (uint32_t d = 0; d < TEXT_FACTORS; d++) {
                if (memcmp(&s->choice[d], &direct.held, sizeof(TextChoice)))
                    die("Conditional vector differs from direct policy action");
                uint32_t remaining = CHAR_BIT - (d+1u)*TEXT_SHIFT;
                uint32_t index = s->byte >> remaining;
                uint32_t symbol = index % TEXT_ARITY;

                double realized = direct.held.q[symbol];
                mass *= realized;
                float reward = (float)log2(realized);
                if (floatWord(reward) != floatWord(s->feedback[d])) die("Incorrect transition feedback");
                uint32_t next = (d+1u) % TEXT_FACTORS;
                direct.received++;
                float obs[OAK_ENV_OBS_MAX] = {0};
                uint32_t last = next ? direct.last : s->byte;
                if (!next || direct.step) for (uint32_t j = 0; j < CHAR_BIT; j++)
                    obs[j] = ((last >> (CHAR_BIT-1u-j)) & 1u) ? 1.0f : -1.0f;
                obs[CHAR_BIT] = (float)next;
                obs[CHAR_BIT+1u] = next ? (float)(index << remaining)*0x1p-7f : 0.0f;
                direct.held = textPolicy(&direct, obs, reward, direct.step*TEXT_FACTORS + d + 1u);
            }
            if (s->mass != mass || s->loss != -log2(mass)) die("Byte score differs from realized factors");
            direct.last = s->byte;
            direct.step++;
            uint8_t visible = (uint8_t)s->byte;
            CC_SHA256_Update(&sourceHash, &visible, sizeof visible);
            CC_SHA256_Update(&feedbackHash, s->feedback, sizeof s->feedback);
            uint8_t generated = (uint8_t)freeRun[i].byte;
            double emitted = 1.0;
            u4 draw = {0};
            for (uint32_t d = 0; d < TEXT_FACTORS; d++) {
                if (!(d & 1u)) draw = philox4x32(p->seed,0x47454e45u,0u,start+i,d/2u,0u);
                uint64_t value = (d&1u) ? ((uint64_t)draw.z << 32)|draw.w : ((uint64_t)draw.x << 32)|draw.y;
                double u = (double)(value >> 11)*0x1p-53;
                uint32_t symbol = (generated >> (CHAR_BIT-(d+1u)*TEXT_SHIFT)) % TEXT_ARITY;
                TextChoice v = freeRun[i].choice[d];
                double lo = 0.0;
                for (uint32_t j = 0; j < symbol; j++) lo += v.q[j];
                if (u < lo || (u >= lo+v.q[symbol] && lo+v.q[symbol] < 1.0-TEXT_ARITY*DBL_EPSILON) ||
                    !(v.q[symbol] > 0) || (float)log2(v.q[symbol]) != freeRun[i].feedback[d]) die("Generated draw or feedback mismatch");
                emitted *= v.q[symbol];
                audit->samples++;
            }
            if (emitted != freeRun[i].mass || -log2(emitted) != freeRun[i].loss) die("Incorrect generated byte score");
            CC_SHA256_Update(&writerHash, &generated, sizeof generated);
        }
        if (direct.received != p->received || p->received != writer.received || memcmp(&p->held,&direct.held,sizeof p->held))
            die("Missing feedback across byte boundary");
        if (p->bytes && memcmp(direct.state, p->state, p->bytes)) die("Learner state differs");
    }
    verifyOutcomes(&direct,audit);
    audit->received = p->received;
    audit->delivered = writer.received;
    audit->next = textMarginal(p->held);
    textDigest(&feedbackHash, audit->feedback);
    if (fseeko(f, 0, SEEK_SET) || fwrite(offsets, sizeof offsets, 1, f) != 1 || fflush(f)) die("Seek table write");
    digestStream(f, audit->cache);
    if (fclose(f)) die("Cannot close seek file");
    textDigest(&sourceHash, audit->visible);
    textDigest(&writerHash, audit->generated);
    textClose(&writer);
    textClose(&direct);
    free(source);
    free(freeRun);
}

typedef struct {
    uint32_t batch, first;
    const EnvSpec *spec;
    char name[32];
} TextBlock;

static TextBlock textBlock(const char *root, Run *run) {
    char *meta = recordedMeta(root);
    TextBlock b = {0};
    uint32_t window = 0;
    if (sscanf(metaField(meta, "\"policy\""), "\"policy\": \"%31[^\"]\"", b.name) != 1 ||
        sscanf(metaField(meta, "\"steps\""), "\"steps\": %u", &run->steps) != 1 || run->steps != TEXT_HORIZON ||
        sscanf(metaField(meta, "\"batch\""), "\"batch\": %u", &b.batch) != 1 ||
        sscanf(metaField(meta, "\"window\""), "\"window\": %u", &window) != 1 || window != OAK_WINDOW)
        die("Invalid Text metadata");
    run->policy = policyNamed(b.name);
    if (controlName) die("A recorded replay policy is required");
    for (const char *cursor = metaField(meta, "\"envSchedule\""); (cursor = strstr(cursor, "\"envId\"")); cursor += 7) {
        char name[96];
        uint32_t lo, hi;
        if (sscanf(cursor, "\"envId\": \"%95[^\"]\", \"seedStart\": %u, \"seedEnd\": %u", name, &lo, &hi) != 3 ||
            hi < lo || hi - lo + 1u != OAK_ENV_SEEDS) die("Incomplete replay schedule");
        const EnvSpec *spec = env_named(name);
        if (!spec || spec->seedStart != lo) die("Changed replay schedule");
        if (!strcmp(spec->family, "text")) { b.spec = spec; break; }
        b.first += OAK_ENV_SEEDS;
    }
    free(meta);
    if (!b.spec || b.first + OAK_ENV_SEEDS > b.batch) die("Missing Text block");
    return b;
}

static int replayInference(const char *root, const char *out) {
    for (uint32_t mask = 0; mask < 1u << TEXT_ARITY; mask++) {
        float actions[TEXT_ARITY];
        for (uint32_t i = 0; i < TEXT_ARITY; i++) actions[i] = mask & (1u<<i) ? 1.0f : -1.0f;
        TextChoice v = textAction(actions);
        for (uint32_t i = 0; i < TEXT_ARITY; i++) if (!isfinite(log2(v.q[i]))) die("Invalid endpoint mass");
    }
    for (uint32_t mask = 0; mask < 1u << TEXT_ARITY; mask++) {
        uint32_t n = (uint32_t)__builtin_popcount(mask);
        if (n && (n & (n-1u))) continue;
        float actions[TEXT_ARITY] = {0};
        if (n) for (uint32_t i = 0; i < TEXT_ARITY; i++)
            actions[i] = textCoordinate((mask & (1u<<i)) ? 1.0f/(float)n : 0.0f);
        TextChoice v = textAction(actions);
        for (uint32_t i = 0; i < TEXT_ARITY; i++) {
            double expected = !n ? 1.0/(double)TEXT_ARITY : (mask & (1u<<i)) ? 1.0/(double)n : 0.0;
            if (v.q[i] != expected) die("Unrepresentable probability");
            if (expected == 1.0 && (textSample(v,0) != i || textSample(v,UINT64_MAX) != i || textLog(v.q[i]) != 0.0))
                die("Invalid perfect prediction");
        }
    }
    Run run = {.seeds = OAK_ENV_SEEDS, .audit = out};
    TextBlock b = textBlock(root, &run);
    scheduleLanes(&run, &b.spec, 1u);
    allocateRun(&run, 0);
    double wall = drive(&run);
    uint64_t hashes[OAK_ENV_SEEDS];
    uint32_t health[OAK_ENV_SEEDS];
    for (uint32_t i = 0; i < run.seeds; i++) {
        LaneTally *t = &run.lanes[i].tally;
        if (t->step != run.steps || t->health != OAK_HEALTH_ALIVE || !textAudit[i].private || !textAudit[i].online)
            die("Incomplete replay");
        hashes[i] = t->hash;
        health[i] = t->health;
    }
    compareReplay(root, "hash.u64", b.first * sizeof *hashes, sizeof hashes, hashes);
    compareReplay(root, "health.u32", b.first * sizeof *health, sizeof health, health);
    for (uint32_t w = 0; w < run.windows; w++) {
        uint32_t end = w + 1 == run.windows ? run.steps : (w+1) * OAK_WINDOW;
        compareReplay(root, "ends.u32", w * sizeof end, sizeof end, &end);
        compareReplay(root, "series/rewardSum.f32", ((size_t)w * b.batch + b.first) * sizeof(float),
                      run.seeds * sizeof(float), run.rewardSum + (size_t)w * run.seeds);
    }
    char path[4096];
    snprintf(path, sizeof path, "%s/audit.json", out);
    FILE *f = fopen(path, "wx");
    if (!f) die("Cannot write inference audit");
    fprintf(f, "{\"transitionsPerByte\":%u,\"withheldOutcomesPerLane\":%u,\"replayWallSeconds\":%.9g,\"lanes\":%u,\"windows\":%u,\"bytesPerLane\":%u,\"streams\":[",
            TEXT_FACTORS, 2u*TEXT_SYMBOLS, wall, run.seeds, run.windows, run.steps);
    for (uint32_t i = 0; i < run.seeds; i++) {
        TextAudit *a = textAudit + i;
        fprintf(f, "%s{\"seed\":%u,\"rewardHash\":\"%016llx\",\"visibleSHA256\":\"%s\",\"generatedSHA256\":\"%s\","
                   "\"stateSHA256\":\"%s\",\"onlineCpuNs\":%llu,\"inferenceCpuNs\":%llu,"
                   "\"sourceFeedback\":%llu,\"generatedFeedback\":%llu,\"drawChecks\":%llu,\"outcomeChecks\":%llu,\"feedbackSHA256\":\"%s\",\"nextBitOne\":%.17g}",
                i ? "," : "", run.lanes[i].seed, (unsigned long long)hashes[i], a->visible, a->generated, a->cache,
                (unsigned long long)a->online, (unsigned long long)a->private,
                (unsigned long long)a->received, (unsigned long long)a->delivered,
                (unsigned long long)a->samples, (unsigned long long)a->alternatives,a->feedback,a->next);
    }
    if (fprintf(f, "]}\n") < 0 || ferror(f) || fclose(f)) die("Inference audit write");
    return 0;
}

static char *textRead(const char *root, const char *file) {
    char name[4096];
    snprintf(name, sizeof name, "%s/%s", root, file);
    FILE *f = fopen(name, "rb");
    if (!f || fseeko(f, 0, SEEK_END)) die("Missing replay proof");
    off_t n = ftello(f);
    rewind(f);
    if (n < 1) die("Invalid proof");
    char *data = calloc((size_t)n + 1, 1);
    if (!data || fread(data, 1, (size_t)n, f) != (size_t)n || fclose(f)) die("Cannot read proof");
    return data;
}

static uint32_t textRequest(const char *line, const char *key, uint32_t missing) {
    const char *v = strstr(line, key);
    if (!v) return missing;
    v = strchr(v, ':');
    if (!v) die("Invalid request");
    char *end = NULL;
    unsigned long parsed = strtoul(++v, &end, 10);
    if (v == end || parsed > UINT32_MAX || !strchr(",} \t\r\n", *end)) die("Expected an unsigned byte count");
    return (uint32_t)parsed;
}

static void textBytes(const uint8_t *a, uint32_t from, uint32_t end) {
    putchar('[');
    for (uint32_t i = from; i < end; i++) printf("%s%u", i == from ? "" : ",", a[i]);
    putchar(']');
}

static void textDoubles(const double *a, uint32_t n) {
    putchar('[');
    for (uint32_t i = 0; i < n; i++) printf("%s%.17g", i ? "," : "", a[i]);
    putchar(']');
}

static void textVerify(const Lane *l, uint32_t horizon, const float *sums, uint64_t recorded) {
    uint32_t n = l->tally.step;
    if (n && (!(n % OAK_WINDOW) || n == horizon) && floatWord(sums[(n-1u)/OAK_WINDOW]) != floatWord(l->tally.sum))
        die("Reward sum mismatch");
    if (n == horizon && recorded != l->tally.hash) die("Reward hash mismatch");
}

static int textService(const char *root, const char *seedString) {
    const char *id = strrchr(root, '/');
    if (!id || root[0] != '/' || !*++id) die("Expected absolute recording root");
    char *end = NULL;
    unsigned long seed = strtoul(seedString, &end, 10);
    Run run = {.seeds = 1};
    TextBlock b = textBlock(root, &run);
    if (seed < b.spec->seedStart || seed >= b.spec->seedStart + OAK_ENV_SEEDS || !end || *end)
        die("Seed outside recorded Text block");
    uint32_t index = b.first + (uint32_t)seed - b.spec->seedStart;
    char file[4096], digest[65], text[65], key[512];
    uint32_t size = sizeof file;
    if (_NSGetExecutablePath(file, &size)) die("Cannot resolve binary");
    FILE *binary = fopen(file, "rb");
    if (!binary) die("Missing binary");
    digestStream(binary, digest);
    fclose(binary);
    char *sources = textRead(root, "sources.json"), *proof = textRead(root, "text-state/proof.json");
    if (sscanf(metaField(sources, "\"Text\""), "\"Text\": \"%64[0-9a-f]\"", text) != 1 || strlen(text) != 64)
        die("Invalid Text source");
    snprintf(key, sizeof key, "\"recording\":\"%s\",\"policy\":\"%s\"", id, b.name);
    metaField(proof, key);
    snprintf(key, sizeof key, "\"recordedBinarySHA256\":\"%s\"", digest);
    metaField(proof, key);
    snprintf(key, sizeof key, "\"textDigest\":\"%s\"", text);
    metaField(proof, key);
    uint64_t recorded = 0;
    snprintf(file, sizeof file, "%s/hash.u64", root);
    FILE *hash = fopen(file, "rb");
    if (!hash || fseeko(hash, index * sizeof recorded, SEEK_SET) || fread(&recorded, sizeof recorded, 1, hash) != 1 || fclose(hash))
        die("Missing lane identity");
    snprintf(file, sizeof file, "%s/text-state/%lu.state", root, seed);
    FILE *cache = fopen(file, "rb");
    if (!cache) die("Missing authenticated seek states");
    digestStream(cache, digest);
    uint64_t offsets[TEXT_SLOTS];
    if (fread(offsets, sizeof offsets, 1, cache) != 1) die("Missing seek offsets");
    snprintf(key, sizeof key, "\"seed\":%lu,\"rewardHash\":\"%016llx\"", seed, (unsigned long long)recorded);
    const char *identity = metaField(proof, key);
    snprintf(key, sizeof key, "\"stateSHA256\":\"%s\"", digest);
    if (metaField(identity, key) >= metaField(identity, "}")) die("Mismatched seek state");
    uint32_t healthy = OAK_HEALTH_ALIVE;
    compareReplay(root, "health.u32", index * sizeof healthy, sizeof healthy, &healthy);
    run.firstSeed = (uint32_t)seed - b.spec->seedStart;
    scheduleLanes(&run, &b.spec, 1u);
    allocateRun(&run, 1);
    snprintf(file, sizeof file, "%s/series/rewardSum.f32", root);
    FILE *totals = fopen(file, "rb");
    if (!totals) die("Missing reward sums");
    for (uint32_t w = 0; w < run.windows; w++) {
        if (fseeko(totals, ((size_t)w * b.batch + index) * sizeof(float), SEEK_SET) ||
            fread(run.rewardSum+w, sizeof(float), 1, totals) != 1) die("Missing reward windows");
    }
    fclose(totals);
    flushToZero();
    Lane *l = run.lanes;
    const float *shared = run.shared + env_sharedOffset(l->env);
    uint32_t *state = laneBuffer(&run, run.stateWords);
    uint32_t *rules = calloc(4u * run.steps + 1u, sizeof *rules);
    uint8_t *stream = malloc(run.steps), *written = NULL;
    if (!rules || !stream) die("Text index allocation failed");
    textIndex(shared, l->seed, rules, stream);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, stream, run.steps);
    textDigest(&ctx, digest);
    snprintf(key, sizeof key, "\"visibleSHA256\":\"%s\"", digest);
    if (metaField(identity, key) >= metaField(identity, "}")) die("Mismatched source bytes");
    free(proof); free(sources);
    TextPath src = {0}, writer = {0};
    TextTree forecast, generated;
    uint32_t origin = 0;
    size_t capacity = 0;
    char *line = NULL;
    int ready = 0;
    while (getline(&line, &capacity, stdin) >= 0) {
        int anchor = strstr(line, "\"cursor\"") != NULL;
        if (!anchor && !ready) die("An initial cursor is required");
        uint32_t cursor = textRequest(line, "\"cursor\"", src.step);
        uint32_t count = textRequest(line, "\"count\"", 0u), h = textRequest(line, "\"history\"", 0u);
        if (cursor > run.steps) die("Cursor out of range");
        if (anchor) {
            uint32_t slot = cursor / TEXT_STRIDE;
            if (!ready || cursor < src.step || src.step < slot * TEXT_STRIDE) {
                TextChoice held = {0};
                if (!offsets[slot] || fseeko(cache, (off_t)offsets[slot], SEEK_SET)) die("Missing seek entry");
                textSeekState(cache, l, state, run.extra, run.policy, &held, 0);
                if (l->seed != seed || l->env != b.spec->id || l->tally.step != slot * TEXT_STRIDE)
                    die("Mismatched seek entry");
                src = textPath(l, run.policy, state, run.extra, shared, 0, &held);
                textVerify(l, run.steps, run.rewardSum, recorded);
            }
            while (src.step < cursor) {
                TextScore s = textSource(&src, l, run.extra, shared);
                if (s.byte != stream[src.step-1u]) die("Source changed during seek");
                textVerify(l, run.steps, run.rewardSum, recorded);
            }
            if (ready) textClose(&writer);
            writer = textClone(&src);
            origin = src.step;
        }
        if (UINT32_MAX - writer.step < count) die("Policy clock overflow");
        uint32_t start = src.step, before = writer.step - origin, after = before + count;
        written = realloc(written, (size_t)after + 1u);
        double *a = malloc(((size_t)count + 1u) * sizeof(double));
        double *losses = malloc(((size_t)count + 1u) * sizeof(double));
        double *g = malloc(((size_t)count + 1u) * sizeof(double));
        if (!written || !a || !g || !losses) die("Playback allocation failed");
        for (uint32_t i = 0; i < count; i++) {
            if (writer.complete) {
                if (src.step != run.steps) die("Generation stopped before source end");
                count = i;
                after = before + i;
                break;
            }
            TextScore sample = textGenerate(&writer, origin);
            if (!i && !anchor) checkTree(&generated, &sample);
            written[before+i] = (uint8_t)sample.byte;
            g[i] = sample.mass;
            if (src.step < run.steps) {
                TextScore s = textSource(&src, l, run.extra, shared);
                if (!i && !anchor) checkTree(&forecast, &s);
                if (s.byte != stream[src.step-1u]) die("Source changed");
                textVerify(l, run.steps, run.rewardSum, recorded);
                a[i] = s.mass;
                losses[i] = s.loss;
            }
        }
        textDistribution(&src, &forecast);
        int complete = writer.complete;
        if (!complete) textDistribution(&writer, &generated);
        if (anchor && !count && memcmp(forecast.mass+256, generated.mass+256, 256u*sizeof(double)))
            die("Branch differs at prompt");
        printf("{\"transitionsPerByte\":%u,\"sourceFeedback\":%llu,\"generatedFeedback\":%llu,", TEXT_FACTORS, (unsigned long long)src.received, (unsigned long long)writer.received - (unsigned long long)origin*TEXT_FACTORS);
        printf("\"recording\":\"%s\",\"policy\":\"%s\",\"seed\":%lu,\"steps\":%u,\"textDigest\":\"%s\","
               "\"rewardHash\":\"%016llx\",\"origin\":%u,\"cursor\":%u,\"generatedOffset\":%u,"
               "\"totalLossBits\":%.17g,\"source\":", id, b.name, seed, run.steps, text,
               (unsigned long long)recorded, origin, src.step, after, -(double)l->tally.sum);
        textBytes(stream, start, src.step);
        fputs(",\"generated\":", stdout); textBytes(written, before, after);
        fputs(",\"sourceHistory\":", stdout); textBytes(stream, h < src.step ? src.step-h : 0, src.step);
        fputs(",\"generatedHistory\":", stdout); textBytes(written, h < after ? after-h : 0, after);
        fputs(",\"sourceProbabilities\":", stdout); textDoubles(a, src.step-start);
        fputs(",\"losses\":", stdout); textDoubles(losses, src.step-start);
        fputs(",\"generatedProbabilities\":", stdout); textDoubles(g, count);
        printf(",\"generationComplete\":%s,\"generatedNext\":", complete ? "true" : "false");
        if (complete) fputs("null",stdout);
        else textDoubles(generated.mass+256, 256);
        fputs(",\"probabilities\":", stdout); textDoubles(forecast.mass+256, 256);
        printf(",\"greedy\":%u,", forecast.greedy);
        if (src.step < run.steps) {
            uint32_t byte = stream[src.step];
            double mass = forecast.mass[256u+byte], one[8];
            for (uint32_t d = 0; d < 8; d++) one[d] = forecast.one[(byte | 256u) >> (8u-d)];
            printf("\"actual\":%u,\"actualProbability\":%.17g,\"lossBits\":%.17g,\"bitOne\":", byte, mass, -textLog(mass));
            textDoubles(one, 8);
            double path[TEXT_FACTORS];
            for (uint32_t d = 0; d < TEXT_FACTORS; d++) {
                uint32_t chosen = (byte | TEXT_SYMBOLS) >> (CHAR_BIT - TEXT_SHIFT*(d+1u));
                path[d] = forecast.choice[chosen/TEXT_ARITY].q[chosen%TEXT_ARITY];
            }
            fputs(",\"realized\":",stdout); textDoubles(path,TEXT_FACTORS);
        } else fputs("\"actual\":null,\"actualProbability\":null,\"lossBits\":null,\"bitOne\":null,\"realized\":null", stdout);
        uint32_t *r = rules;
        while (*r < src.step) r += 4;
        if (*r == src.step) {
            printf(",\"rule\":{\"start\":%u,\"end\":%u,\"depth\":%u,\"distance\":%u}",r[1],r[2],r[3],src.step-r[2]);
            r += 4;
        } else fputs(",\"rule\":null", stdout);
        if (*r == UINT32_MAX) fputs(",\"nextRule\":null", stdout);
        else printf(",\"nextRule\":%u", *r);
        puts("}");
        if (fflush(stdout)) die("Text replay closed");
        free(a); free(losses); free(g);
        ready = 1;
    }
    if (ready) textClose(&writer);
    free(line); free(state); free(rules); free(stream); free(written);
    fclose(cache);
    return 0;
}
