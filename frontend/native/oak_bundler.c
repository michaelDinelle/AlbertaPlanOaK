#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include "../wasm/bundle_format.h"
#include "geometry.h"
#include "lane.h"

#define INTERACTIVE_THREADS 4
#define PREWARM_THREADS 3

enum { JOB_STREAM = 0, JOB_SHARED = 1 };

typedef struct Job {
    int fd;
    int kind;
    char envName[128];
    uint32_t policy;
    uint32_t seed;
    uint32_t horizon;
    char outPath[1024];
    char expectedHex[32];
    struct Job *next;
} Job;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t cond;
    Job *head;
    Job *tail;
    int shutdown;
} Queue;

static float *g_shared;
static uint8_t g_sharedBuilt[OAK_ENV_TABLE_MAX];
static pthread_mutex_t g_sharedLock = PTHREAD_MUTEX_INITIALIZER;
static Queue g_fastQ = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL, NULL, 0 };
static Queue g_bgQ = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, NULL, NULL, 0 };
static uint64_t g_tmpSeq;
static pthread_mutex_t g_seqLock = PTHREAD_MUTEX_INITIALIZER;

static void enable_ftz(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, fpcr" : "=r"(v));
    v |= (1ull << 24);
    __asm__ volatile("msr fpcr, %0" :: "r"(v));
#endif
}

static uint64_t next_seq(void) {
    pthread_mutex_lock(&g_seqLock);
    uint64_t id = ++g_tmpSeq;
    pthread_mutex_unlock(&g_seqLock);
    return id;
}

static int fd_closed(int fd) {
    struct pollfd p = { .fd = fd, .events = POLLIN };
    int r = poll(&p, 1, 0);
    if (r < 0) return errno != EINTR;
    if (r == 0) return 0;
    if (p.revents & (POLLHUP | POLLERR | POLLNVAL)) return 1;
    if (p.revents & POLLIN) {
        char b;
        ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return 1;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0u) {
        ssize_t n = send(fd, p, rem, 0);
        if (n > 0) {
            p += (size_t)n;
            rem -= (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        return 0;
    }
    return 1;
}

static int read_line(int fd, char *out, size_t cap) {
    size_t used = 0u;
    while (used + 1u < cap) {
        char c;
        ssize_t n = recv(fd, &c, 1, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        if (c == '\n') {
            out[used] = '\0';
            return 1;
        }
        out[used++] = c;
    }
    out[used] = '\0';
    return used > 0u;
}

static void ensure_shared_alloc_locked(void) {
    if (!g_shared) {
        uint64_t sw = env_sharedWords();
        g_shared = (float *)calloc((size_t)(sw + 1u), sizeof(float));
        if (!g_shared) abort();
    }
}

static void ensure_shared_for(const EnvSpec *spec) {
    pthread_mutex_lock(&g_sharedLock);
    ensure_shared_alloc_locked();
    for (uint32_t i = 0u; i < OAK_ENV_TABLE_COUNT; i++) {
        if (env_at(i)->id == spec->id) {
            if (!g_sharedBuilt[i]) {
                for (uint32_t j = 0u; j < OAK_ENV_TABLE_COUNT; j++) {
                    if (strcmp(env_at(j)->family, spec->family) == 0) g_sharedBuilt[j] = 1u;
                }
                const EnvSpec *one = spec;
                env_buildShared(g_shared, &one, 1u);
            }
            break;
        }
    }
    pthread_mutex_unlock(&g_sharedLock);
}

static void ensure_all_shared(void) {
    pthread_mutex_lock(&g_sharedLock);
    ensure_shared_alloc_locked();
    for (uint32_t i = 0u; i < OAK_ENV_TABLE_COUNT; i++) {
        if (g_sharedBuilt[i]) continue;
        const EnvSpec *spec = env_at(i);
        for (uint32_t j = 0u; j < OAK_ENV_TABLE_COUNT; j++) {
            if (strcmp(env_at(j)->family, spec->family) == 0) g_sharedBuilt[j] = 1u;
        }
        env_buildShared(g_shared, &spec, 1u);
    }
    pthread_mutex_unlock(&g_sharedLock);
}

static void pack_frame(const EnvSpec *s, const float *shared, uint32_t controls, const Lane *l, const uint32_t *extra, const float *ctrl, uint32_t *dst) {
    uint32_t at = 0u;
    for (uint32_t k = 0u; k < s->words; k++) dst[at++] = l->words[k];
    at += env_view(s->id, l->words, extra, shared, dst + at);
    for (uint32_t k = 0u; k < s->obs; k++) dst[at++] = floatWord(l->obs[k]);
    for (uint32_t k = 0u; k < controls; k++) dst[at++] = floatWord(ctrl[k]);
    dst[at++] = floatWord(l->tally.reward);
    dst[at++] = floatWord((float)l->tally.done);
}

static void store_ckpt_at(const EnvSpec *s, uint32_t extraWords, uint8_t *dst, const Lane *l, const uint32_t *extra) {
    uint8_t *p = dst;
    memcpy(p, &l->tally, sizeof(LaneTally));
    p += sizeof(LaneTally);
    if (s->words) { memcpy(p, l->words, s->words * 4u); p += s->words * 4u; }
    if (s->obs) { memcpy(p, l->obs, s->obs * 4u); p += s->obs * 4u; }
    if (extraWords) memcpy(p, extra, (size_t)extraWords * 4u);
}

static void run_shared_job(const Job *job) {
    ensure_all_shared();
    uint64_t totalBytes = env_sharedWords() * sizeof(float);
    char tmpPath[1120];
    snprintf(tmpPath, sizeof tmpPath, "%s.tmp.%llu", job->outPath, (unsigned long long)next_seq());
    FILE *fp = fopen(tmpPath, "wb");
    if (!fp) {
        write_all(job->fd, "ERR open_failed\n", 16u);
        return;
    }
    size_t wrote = fwrite(g_shared, 1, (size_t)totalBytes, fp);
    int closed = fclose(fp);
    if (wrote != (size_t)totalBytes || closed != 0 || rename(tmpPath, job->outPath) != 0) {
        remove(tmpPath);
        write_all(job->fd, "ERR write_failed\n", 17u);
        return;
    }
    char resp[64];
    int n = snprintf(resp, sizeof resp, "OK %llu\n", (unsigned long long)totalBytes);
    if (n > 0) write_all(job->fd, resp, (size_t)n);
}

static void run_stream_job(const Job *job) {
    if (fd_closed(job->fd)) return;
    const EnvSpec *spec = env_named(job->envName);
    if (!spec || job->policy >= POLICY_COUNT) return;
    ensure_shared_for(spec);
    if (fd_closed(job->fd)) return;

    uint32_t horizon = job->horizon;
    uint32_t controls = spec->box ? spec->actions : 1u;
    uint32_t viewWords = env_view(spec->id, 0, 0, 0, 0);
    uint32_t width = spec->words + viewWords + spec->obs + controls + 2u;
    uint32_t extraWords = env_extraWords(spec->id, horizon);
    uint32_t ckptRowBytes = (uint32_t)sizeof(LaneTally) + (spec->words + spec->obs + extraWords) * 4u;
    uint32_t ckptStride = oak_ckpt_stride(horizon, ckptRowBytes);
    uint32_t ckptCount = oak_ckpt_count(horizon, ckptStride);
    uint32_t keyCount = (horizon / OAK_KEY_STRIDE) + 1u;
    uint32_t chunkCount = horizon ? ((horizon + OAK_CHUNK_STEPS - 1u) / OAK_CHUNK_STEPS) : 0u;
    size_t actionBytes = spec->box ? (size_t)horizon * controls * 4u : (size_t)horizon;

    int checkHash = strcmp(job->expectedHex, "-") != 0;
    uint64_t expectedHash = checkHash ? strtoull(job->expectedHex, NULL, 16) : 0ull;

    uint32_t *extraRaw = (uint32_t *)calloc((size_t)extraWords + 64u, 4u);
    uint32_t *extra = (uint32_t *)(((uintptr_t)extraRaw + 63u) & ~(uintptr_t)63u);
    uint32_t sw = policy_stateWords(job->policy);
    uint32_t *state = (uint32_t *)calloc((size_t)sw + 4u, 4u);
    uint32_t *keyRow = (uint32_t *)malloc((size_t)width * 4u);

    size_t maxActChunk = spec->box ? (size_t)OAK_CHUNK_STEPS * controls * 4u : (size_t)OAK_CHUNK_STEPS;
    size_t maxCkptChunk = ckptCount ? (size_t)ckptRowBytes : 0u;
    size_t maxKeysChunk = (size_t)((OAK_CHUNK_STEPS + OAK_KEY_STRIDE - 1u) / OAK_KEY_STRIDE + 1u) * width * 4u;
    size_t headSize = sizeof(BundleHeader) + (size_t)width * 4u;
    size_t scratchCap = sizeof(ChunkHeader) + maxActChunk + maxCkptChunk + maxKeysChunk;
    if (scratchCap < headSize) scratchCap = headSize;
    uint8_t *scratch = (uint8_t *)malloc(scratchCap);

    if (!extraRaw || !state || !keyRow || !scratch) {
        free(extraRaw); free(state); free(keyRow); free(scratch);
        return;
    }

    int writeFile = strcmp(job->outPath, "-") != 0;
    char tmpPath[1120];
    FILE *fp = NULL;
    if (writeFile) {
        snprintf(tmpPath, sizeof tmpPath, "%s.tmp.%llu", job->outPath, (unsigned long long)next_seq());
        fp = fopen(tmpPath, "wb");
        if (!fp) {
            free(extraRaw); free(state); free(keyRow); free(scratch);
            return;
        }
        setvbuf(fp, NULL, _IOFBF, 262144u);
    }

    const float *shared = g_shared + env_sharedOffset(spec->id);
    Lane lane;
    memset(&lane, 0, sizeof lane);
    lane.env = spec->id;
    lane.seed = job->seed;
    lane_init(&lane, 0u, horizon, state, extra, shared, job->policy);

    BundleHeader h = {
        OAK_BUNDLE_MAGIC, spec->id, job->policy, job->seed, horizon, width, controls, spec->box,
        extraWords, ckptStride, OAK_KEY_STRIDE, OAK_CHUNK_STEPS,
        (uint32_t)(expectedHash & 0xffffffffull), (uint32_t)(expectedHash >> 32), ckptCount, keyCount,
        (uint32_t)actionBytes, ckptRowBytes, chunkCount, 0u
    };
    float zeroCtrl[OAK_ENV_ACT_MAX] = {0};
    pack_frame(spec, shared, controls, &lane, extra, zeroCtrl, keyRow);
    memcpy(scratch, &h, sizeof h);
    memcpy(scratch + sizeof h, keyRow, (size_t)width * 4u);

    int ok = write_all(job->fd, scratch, headSize);
    if (ok && fp) ok = fwrite(scratch, 1, headSize, fp) == headSize;

    LaneTally t = lane.tally;
    float ctrl[OAK_ENV_ACT_MAX];

    for (uint32_t c = 0u; ok && c < chunkCount; c++) {
        if (fd_closed(job->fd)) { ok = 0; break; }
        uint32_t startStep = t.step;
        uint32_t nSteps = horizon - startStep;
        if (nSteps > OAK_CHUNK_STEPS) nSteps = OAK_CHUNK_STEPS;
        uint32_t endStep = startStep + nSteps;

        size_t actBytes = spec->box ? (size_t)nSteps * controls * 4u : (size_t)nSteps;
        uint32_t hasCkpt = oak_chunk_has_ckpt(endStep, horizon, ckptStride);
        size_t ckptBytes = hasCkpt ? (size_t)ckptRowBytes : 0u;
        uint32_t keysInChunk = oak_chunk_keys(startStep, endStep, OAK_KEY_STRIDE);
        size_t keyBytes = (size_t)keysInChunk * width * 4u;

        uint8_t *actDst = scratch + sizeof(ChunkHeader);
        uint8_t *ckptDst = actDst + actBytes;
        uint8_t *keyDst = ckptDst + ckptBytes;
        uint32_t keyPos = 0u;

        for (uint32_t i = 0u; i < nSteps; i++) {
            for (uint32_t d = 0u; d < OAK_ENV_ACT_MAX; d++) ctrl[d] = 0.0f;
            policy_act(job->policy, state, 0u, spec->id, job->seed, t.step, lane.obs, t.reward, t.done, lane.words, extra, ctrl, shared);
            if (spec->box) memcpy(actDst + (size_t)i * controls * 4u, ctrl, controls * 4u);
            else actDst[i] = (uint8_t)(int)ctrl[0];
            uint32_t done = 0u;
            float reward = env_step(spec->id, job->seed, t.step + 1u, ctrl, lane.words, extra, lane.obs, &done, shared);
            t.done = done;
            t.reward = reward;
            t.hash = (t.hash ^ (uint64_t)floatWord(reward)) * OAK_HASH_PRIME;
            if (isfinite(reward)) {
                float adjusted = reward - t.compensation;
                float next = t.sum + adjusted;
                t.compensation = (next - t.sum) - adjusted;
                t.sum = next;
            }
            if (t.health == OAK_HEALTH_ALIVE && (!isfinite(reward) || !lane_finite(lane.obs, spec->obs))) t.health = t.step + 1u;
            t.step += 1u;
            if ((t.step % OAK_KEY_STRIDE) == 0u) {
                lane.tally = t;
                pack_frame(spec, shared, controls, &lane, extra, ctrl, keyRow);
                memcpy(keyDst + (size_t)keyPos * width * 4u, keyRow, (size_t)width * 4u);
                keyPos++;
            }
        }
        if (hasCkpt) {
            lane.tally = t;
            store_ckpt_at(spec, extraWords, ckptDst, &lane, extra);
        }

        ChunkHeader ch = { OAK_CHUNK_MAGIC, startStep, nSteps, (uint32_t)(actBytes + ckptBytes + keyBytes) };
        memcpy(scratch, &ch, sizeof ch);
        size_t chunkLen = sizeof ch + ch.payloadBytes;
        ok = write_all(job->fd, scratch, chunkLen);
        if (ok && fp) ok = fwrite(scratch, 1, chunkLen, fp) == chunkLen;
    }

    if (ok && checkHash && t.hash != expectedHash) ok = 0;

    if (ok) {
        BundleFooter f = { OAK_FOOTER_MAGIC, (uint32_t)(t.hash & 0xffffffffull), (uint32_t)(t.hash >> 32), t.health };
        if (fp) {
            int fileOk = fwrite(&f, 1, sizeof f, fp) == sizeof f && fclose(fp) == 0;
            fp = NULL;
            if (fileOk) {
                if (rename(tmpPath, job->outPath) != 0) remove(tmpPath);
            } else {
                remove(tmpPath);
            }
        }
        write_all(job->fd, &f, sizeof f);
    } else if (fp) {
        fclose(fp);
        remove(tmpPath);
    }

    free(extraRaw); free(state); free(keyRow); free(scratch);
}

static void enqueue_job(Queue *q, Job *job) {
    pthread_mutex_lock(&q->lock);
    job->next = NULL;
    if (q->tail) q->tail->next = job;
    else q->head = job;
    q->tail = job;
    pthread_cond_signal(&q->cond);
    pthread_mutex_unlock(&q->lock);
}

static void *worker_main(void *arg) {
    Queue *q = (Queue *)arg;
    enable_ftz();
    for (;;) {
        pthread_mutex_lock(&q->lock);
        while (!q->head && !q->shutdown) pthread_cond_wait(&q->cond, &q->lock);
        if (!q->head && q->shutdown) {
            pthread_mutex_unlock(&q->lock);
            break;
        }
        Job *job = q->head;
        q->head = job->next;
        if (!q->head) q->tail = NULL;
        pthread_mutex_unlock(&q->lock);

        if (job->kind == JOB_SHARED) run_shared_job(job);
        else run_stream_job(job);
        close(job->fd);
        free(job);
    }
    return NULL;
}

static void stop_queue(Queue *q) {
    pthread_mutex_lock(&q->lock);
    q->shutdown = 1;
    pthread_cond_broadcast(&q->cond);
    pthread_mutex_unlock(&q->lock);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: oak-bundler <socket-path>\n");
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);
    enable_ftz();

    const char *sockPath = argv[1];
    unlink(sockPath);

    int listenFd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (listenFd < 0) return 1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    addr.sun_family = AF_UNIX;
    if (strlen(sockPath) >= sizeof addr.sun_path) {
        close(listenFd);
        return 1;
    }
    strcpy(addr.sun_path, sockPath);
    if (bind(listenFd, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(listenFd, 128) != 0) {
        close(listenFd);
        return 1;
    }

    pthread_t fastThreads[INTERACTIVE_THREADS];
    pthread_t bgThreads[PREWARM_THREADS];
    for (int i = 0; i < INTERACTIVE_THREADS; i++) pthread_create(&fastThreads[i], NULL, worker_main, &g_fastQ);
    for (int i = 0; i < PREWARM_THREADS; i++) pthread_create(&bgThreads[i], NULL, worker_main, &g_bgQ);

    printf("READY\n");
    fflush(stdout);

    struct pollfd pfds[2] = {
        { .fd = listenFd, .events = POLLIN },
        { .fd = STDIN_FILENO, .events = POLLIN },
    };

    for (;;) {
        int r = poll(pfds, 2, -1);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pfds[1].revents & (POLLHUP | POLLERR | POLLNVAL)) break;
        if (pfds[1].revents & POLLIN) {
            char discard[64];
            if (read(STDIN_FILENO, discard, sizeof discard) <= 0) break;
        }
        if (pfds[0].revents & POLLIN) {
            int clientFd = accept(listenFd, NULL, NULL);
            if (clientFd < 0) continue;
            char line[2048];
            if (!read_line(clientFd, line, sizeof line)) {
                close(clientFd);
                continue;
            }
            int prio = 0;
            char cmd[16];
            if (sscanf(line, "%d %15s", &prio, cmd) < 2) {
                close(clientFd);
                continue;
            }
            Job *job = (Job *)calloc(1, sizeof(Job));
            if (!job) {
                close(clientFd);
                continue;
            }
            job->fd = clientFd;
            if (strcmp(cmd, "SHARED") == 0) {
                job->kind = JOB_SHARED;
                if (sscanf(line, "%*d %*15s %1023s", job->outPath) != 1) {
                    close(clientFd);
                    free(job);
                    continue;
                }
                enqueue_job(&g_fastQ, job);
            } else if (strcmp(cmd, "STREAM") == 0) {
                job->kind = JOB_STREAM;
                if (sscanf(line, "%*d %*15s %127s %u %u %u %1023s %31s",
                           job->envName, &job->policy, &job->seed, &job->horizon, job->outPath, job->expectedHex) != 6) {
                    close(clientFd);
                    free(job);
                    continue;
                }
                enqueue_job(prio == 0 ? &g_fastQ : &g_bgQ, job);
            } else {
                close(clientFd);
                free(job);
            }
        }
    }

    close(listenFd);
    unlink(sockPath);
    stop_queue(&g_fastQ);
    stop_queue(&g_bgQ);
    for (int i = 0; i < INTERACTIVE_THREADS; i++) pthread_join(fastThreads[i], NULL);
    for (int i = 0; i < PREWARM_THREADS; i++) pthread_join(bgThreads[i], NULL);
    free(g_shared);
    return 0;
}
