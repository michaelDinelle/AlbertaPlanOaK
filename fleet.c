#define _DARWIN_C_SOURCE
#include <CommonCrypto/CommonDigest.h>
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "Sources/rng.h"
#include "Sources/envs/text/signals.h"
#undef OAK_PI
extern char **environ;

enum { OAK_SEEDS = 32u, OAK_STEPS = 1000000u, OAK_TERMINAL = 100000u, OAK_BOOT = 10000u, OAK_PROBE_STEPS = 20000u, OAK_PROBE_BLOCKS = 3u, OAK_TIEBREAK = 4u, OAK_TRACE_SEC = 10u };
static const double OAK_MARGIN = 0.01, OAK_ALPHA = 0.05, OAK_POWER = 0.8, OAK_PI = 3.14159265358979323846;

static char REPO[PATH_MAX], BENCH[PATH_MAX], ACTIVE[PATH_MAX], JMSG[2048];
static int HAS_ACTIVE, IN_JOB;
static jmp_buf JJMP;
static volatile sig_atomic_t GOT_INT;

static void die(const char *fmt, ...) { va_list a; va_start(a, fmt); vsnprintf(JMSG, sizeof JMSG, fmt, a); va_end(a); if (IN_JOB) longjmp(JJMP, 1); fprintf(stderr, "%s\n", JMSG); exit(1); }
static void *xmal(size_t n) { void *p = malloc(n ? n : 1u); if (!p) die("oom"); return p; }
static void *xcal(size_t n, size_t s) { void *p = calloc(n ? n : 1u, s ? s : 1u); if (!p) die("oom"); return p; }
static void *xrea(void *p, size_t n) { void *q = realloc(p, n ? n : 1u); if (!q) die("oom"); return q; }
static char *xndup(const char *s, size_t n) { char *p = xmal(n + 1u); memcpy(p, s, n); p[n] = '\0'; return p; }
static char *xdup(const char *s) { return xndup(s, strlen(s)); }
static char *pf(const char *fmt, ...) {
    static _Thread_local char ring[32][4096]; static _Thread_local unsigned slot;
    char *d = ring[slot++ & 31u]; va_list a; va_start(a, fmt); if ((size_t)vsnprintf(d, 4096u, fmt, a) >= 4096u) die("path"); va_end(a); return d;
}
typedef struct { char **v; size_t n, c; } SV;
static void svAdd(SV *s, char *p) { if (s->n == s->c) s->v = xrea(s->v, (s->c = s->c ? s->c * 2u : 16u) * sizeof *s->v); s->v[s->n++] = p; }
static int cmpS(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }
static void svSort(SV *s) { if (s->n > 1u) qsort(s->v, s->n, sizeof *s->v, cmpS); }
static void svFree(SV *s) { for (size_t i = 0u; i < s->n; i++) free(s->v[i]); free(s->v); *s = (SV){0}; }
static bool isKind(const char *p, mode_t m) { struct stat st; return !stat(p, &st) && (!m || (st.st_mode & S_IFMT) == m); }
static const char *baseOf(const char *p) { const char *s = strrchr(p, '/'); return s ? s + 1 : p; }
static void mkdirP(const char *p) { char t[PATH_MAX]; snprintf(t, sizeof t, "%s", p); for (char *q = t + 1; *q; q++) if (*q == '/') { *q = '\0'; mkdir(t, 0755); *q = '/'; } if (mkdir(t, 0755) && errno != EEXIST) die("mkdir %s", t); }
static void rmRf(const char *pIn) {
    char p[PATH_MAX]; snprintf(p, sizeof p, "%s", pIn); struct stat st; if (lstat(p, &st)) return;
    if (!S_ISDIR(st.st_mode)) { unlink(p); return; } DIR *d = opendir(p); if (!d) return;
    for (struct dirent *e; (e = readdir(d)); ) if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) rmRf(pf("%s/%s", p, e->d_name));
    closedir(d); rmdir(p);
}
static char *readAll(const char *p, size_t *len) {
    FILE *f = fopen(p, "rb"); if (!f) die("read %s: %s", p, strerror(errno));
    fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f); char *b = xmal((size_t)sz + 1u);
    if (sz > 0 && fread(b, 1u, (size_t)sz, f) != (size_t)sz) die("short read %s", p); b[sz] = '\0'; fclose(f); if (len) *len = (size_t)sz; return b;
}
static void preadAll(int fd, void *b, size_t n, off_t o, const char *p) { for (size_t g = 0u; g < n; ) { ssize_t r = pread(fd, (char *)b + g, n - g, o + (off_t)g); if (r <= 0) { if (r < 0 && errno == EINTR) continue; die("short read %s", p); } g += (size_t)r; } }
static char *readLine(const char *p) { char *s = readAll(p, NULL), *nl = strpbrk(s, "\r\n"); if (nl) *nl = '\0'; return s; }
static void writeAll(const char *p, const void *d, size_t n) { FILE *f = fopen(p, "wb"); if (!f) die("write %s: %s", p, strerror(errno)); if ((n && fwrite(d, 1u, n, f) != n) || fclose(f)) die("write %s", p); }
static void copyFast(const char *s, const char *d) { unlink(d); if (!clonefile(s, d, 0)) return; size_t n = 0u; char *b = readAll(s, &n); writeAll(d, b, n); free(b); struct stat st; if (!stat(s, &st)) chmod(d, st.st_mode & 0777); }
static void copyTree(const char *sIn, const char *dIn) {
    char s[PATH_MAX], d[PATH_MAX]; snprintf(s, sizeof s, "%s", sIn); snprintf(d, sizeof d, "%s", dIn); mkdirP(d); DIR *dir = opendir(s); if (!dir) die("opendir %s", s);
    for (struct dirent *e; (e = readdir(dir)); ) if (e->d_name[0] != '.') { char sp[PATH_MAX], dp[PATH_MAX]; snprintf(sp, sizeof sp, "%s/%s", s, e->d_name); snprintf(dp, sizeof dp, "%s/%s", d, e->d_name); if (isKind(sp, S_IFDIR)) copyTree(sp, dp); else copyFast(sp, dp); }
    closedir(dir);
}
static void listExt(const char *dir, const char *ext, const char *pre, SV *out) {
    DIR *d = opendir(dir); if (!d) return; size_t el = ext ? strlen(ext) : 0u;
    for (struct dirent *e; (e = readdir(d)); ) { size_t nl = strlen(e->d_name); if (e->d_name[0] != '.' && (!el || (nl > el && !strcmp(e->d_name + nl - el, ext)))) svAdd(out, xdup(pre ? pf("%s/%s", pre, e->d_name) : e->d_name)); }
    closedir(d); svSort(out);
}
static void hexEnc(const uint8_t *r, size_t n, char *o) { for (size_t i = 0u; i < n; i++) sprintf(o + 2u * i, "%02x", r[i]); o[2u * n] = '\0'; }
static void shaHex(const void *d, size_t n, char o[65]) { uint8_t r[32]; CC_SHA256(d, (CC_LONG)n, r); hexEnc(r, 32u, o); }
static void shaFile(const char *p, char o[65]) { size_t n = 0u; char *d = readAll(p, &n); shaHex(d, n, o); free(d); }
static bool filesEq(const char *a, const char *b) { struct stat sa, sb; if (stat(a, &sa) || stat(b, &sb) || sa.st_size != sb.st_size) return false; size_t la = 0u, lb = 0u; char *da = readAll(a, &la), *db = readAll(b, &lb); bool eq = la == lb && !memcmp(da, db, la); free(da); free(db); return eq; }
static void hashEntry(CC_SHA256_CTX *c, const char *root, const char *rel) { char z = '\0'; size_t n = 0u; char *d = readAll(pf("%s/%s", root, rel), &n); CC_SHA256_Update(c, rel, (CC_LONG)strlen(rel)); CC_SHA256_Update(c, &z, 1u); CC_SHA256_Update(c, d, (CC_LONG)n); CC_SHA256_Update(c, &z, 1u); free(d); }
static void collectRec(const char *root, const char *rel, SV *out) {
    DIR *d = opendir(pf("%s/%s", root, rel)); if (!d) die("opendir %s", rel);
    for (struct dirent *e; (e = readdir(d)); ) if (e->d_name[0] != '.') { char cr[PATH_MAX]; snprintf(cr, sizeof cr, "%s/%s", rel, e->d_name); if (isKind(pf("%s/%s", root, cr), S_IFDIR)) collectRec(root, cr, out); else if (isKind(pf("%s/%s", root, cr), S_IFREG)) svAdd(out, xdup(cr)); }
    closedir(d);
}
static void digestEntries(const char *root, const char *const *ents, size_t cnt, char out[65]) {
    SV s = {0}; for (size_t i = 0u; i < cnt; i++) svAdd(&s, xdup(ents[i])); svSort(&s); CC_SHA256_CTX c; CC_SHA256_Init(&c);
    for (size_t i = 0u; i < s.n; i++) { SV fs = {0}; if (isKind(pf("%s/%s", root, s.v[i]), S_IFDIR)) { collectRec(root, s.v[i], &fs); svSort(&fs); } else svAdd(&fs, xdup(s.v[i])); for (size_t j = 0u; j < fs.n; j++) hashEntry(&c, root, fs.v[j]); svFree(&fs); }
    svFree(&s); uint8_t r[32]; CC_SHA256_Final(r, &c); hexEnc(r, 32u, out);
}
static void stampNow(char o[32]) { time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm); strftime(o, 32u, "%Y-%m-%dT%H:%M:%S", &tm); }
static uint64_t timeNs(void) { struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
static double monoSec(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec; }
static char *fmtCommas(double v) { static _Thread_local char b[8][32]; static _Thread_local unsigned k; char raw[64], *o = b[k++ & 7u], *q = o; snprintf(raw, sizeof raw, "%.0f", v); const char *p = raw; if (*p == '-') *q++ = *p++; for (size_t i = 0u, d = strlen(p); i < d; i++) { if (i && (d - i) % 3u == 0u) *q++ = ','; *q++ = p[i]; } *q = '\0'; return o; }
static char *fmtVal(double v) { static _Thread_local char b[8][32]; static _Thread_local unsigned k; char *o = b[k++ & 7u]; double a = fabs(v); snprintf(o, 32u, (a < 1e-3 || a >= 1e4) ? "%.4g" : "%.4f", v); return o; }
static pid_t spawnProc(char *const av[], const char *cwd, int inFd, int outFd, int errFd, bool setsid, bool search) {
    posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa); if (cwd) posix_spawn_file_actions_addchdir(&fa, cwd);
    if (inFd == -2) posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0); else if (inFd >= 0) posix_spawn_file_actions_adddup2(&fa, inFd, 0);
    if (outFd == -2) posix_spawn_file_actions_addopen(&fa, 1, "/dev/null", O_WRONLY, 0); else if (outFd >= 0) posix_spawn_file_actions_adddup2(&fa, outFd, 1);
    if (errFd == -2) posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0); else if (errFd >= 0) posix_spawn_file_actions_adddup2(&fa, errFd, 2);
    posix_spawnattr_t at; posix_spawnattr_init(&at); if (setsid) posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSID);
    pid_t pid = 0; int rc = (search ? posix_spawnp : posix_spawn)(&pid, av[0], &fa, setsid ? &at : NULL, av, environ);
    posix_spawnattr_destroy(&at); posix_spawn_file_actions_destroy(&fa); if (rc) die("spawn %s: %s", av[0], strerror(rc)); return pid;
}
static int runProc(char *const av[], const char *cwd, char **cap, int capFd, bool quiet) {
    int p[2] = {-1, -1}; if (cap && pipe(p)) die("pipe");
    pid_t pid = spawnProc(av, cwd, -1, (cap && capFd == 1) ? p[1] : quiet ? -2 : -1, (cap && capFd == 2) ? p[1] : quiet ? -2 : -1, false, true);
    if (p[1] >= 0) close(p[1]);
    if (cap) { size_t l = 0u; FILE *m = open_memstream(cap, &l); char tmp[8192]; ssize_t n; while ((n = read(p[0], tmp, sizeof tmp)) > 0 || (n < 0 && errno == EINTR)) if (n > 0) fwrite(tmp, 1u, (size_t)n, m); fclose(m); close(p[0]); }
    int st = 0; while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {} return WIFEXITED(st) ? WEXITSTATUS(st) : 128;
}

typedef enum { JN, JB, JD, JS, JA, JO } JK;
typedef struct JV JV; typedef struct { char *k; JV *v; } JF;
struct JV { JK k; double d; char *s; JV **a; JF *f; size_t n, c; };
static JV *jNew(JK k) { JV *v = xcal(1u, sizeof *v); v->k = k; return v; }
static void jFree(JV *v) { if (!v) return; if (v->k == JS) free(v->s); else if (v->k == JA) { for (size_t i = 0u; i < v->n; i++) jFree(v->a[i]); free(v->a); } else if (v->k == JO) { for (size_t i = 0u; i < v->n; i++) { free(v->f[i].k); jFree(v->f[i].v); } free(v->f); } free(v); }
static void jWs(const char **p) { while (isspace((unsigned char)**p)) (*p)++; }
static char *jStr(const char **p) {
    if (*(*p)++ != '"') die("json str"); char *o = NULL; size_t l = 0u; FILE *m = open_memstream(&o, &l);
    while (**p && **p != '"') { if (**p == '\\') { char c = *(++(*p)); if (!c) die("json esc"); (*p)++; fputc(c == 'n' ? '\n' : c == 'r' ? '\r' : c == 't' ? '\t' : c, m); } else fputc(*(*p)++, m); }
    if (*(*p)++ != '"') die("json end"); fclose(m); return o;
}
static JV *jVal(const char **p) {
    jWs(p); char c = **p; if (c == '"') { JV *v = jNew(JS); v->s = jStr(p); return v; }
    if (c == '{' || c == '[') {
        (*p)++; JV *v = jNew(c == '{' ? JO : JA); jWs(p); char cl = c == '{' ? '}' : ']'; if (**p == cl) { (*p)++; return v; }
        for (;;) {
            jWs(p);
            if (c == '{') { char *k = jStr(p); jWs(p); if (*(*p)++ != ':') die("json :"); if (v->n == v->c) v->f = xrea(v->f, (v->c = v->c ? v->c * 2u : 8u) * sizeof *v->f); v->f[v->n++] = (JF){ k, jVal(p) }; }
            else { if (v->n == v->c) v->a = xrea(v->a, (v->c = v->c ? v->c * 2u : 8u) * sizeof *v->a); v->a[v->n++] = jVal(p); }
            jWs(p); if (**p == ',') { (*p)++; continue; } if (**p == cl) { (*p)++; break; } die("json delim");
        }
        return v;
    }
    if (!strncmp(*p, "true", 4u) || !strncmp(*p, "null", 4u)) { *p += 4u; JV *v = jNew(c == 't' ? JB : JN); v->d = c == 't'; return v; }
    if (!strncmp(*p, "false", 5u)) { *p += 5u; return jNew(JB); }
    char *e = NULL; double d = strtod(*p, &e); if (e == *p) die("json tok"); *p = e; JV *v = jNew(JD); v->d = d; return v;
}
static JV *jParse(const char *s) { return jVal(&s); }
static JV *jFile(const char *p) { char *s = readAll(p, NULL); JV *v = jParse(s); free(s); return v; }
static JV *jGet(const JV *o, const char *k) { if (!o || o->k != JO) return NULL; for (size_t i = 0u; i < o->n; i++) if (!strcmp(o->f[i].k, k)) return o->f[i].v; return NULL; }

static JV *field(const JV *o, const char *key, JK kind) {
    JV *v = jGet(o, key);
    if (!v || v->k != kind || (kind == JD && !isfinite(v->d))) die("Invalid recording field %s", key);
    return v;
}
static uint32_t natural(const JV *v) {
    if (!v || v->k != JD || !(v->d >= 0 && v->d <= UINT32_MAX) || (double)(uint32_t)v->d != v->d) die("Invalid unsigned integer");
    return (uint32_t)v->d;
}

static bool isId(char c) { return isalnum((unsigned char)c) || c == '_'; }
static const char *scanId(const char *s, const char *e) { while (s < e && isId(*s)) s++; return s; }
static bool isScalar(const char *s) { static const char *const T[] = { "int8_t","uint8_t","int16_t","uint16_t","int32_t","uint32_t","int","float","double" }; for (size_t i = 0u; i < 9u; i++) if (!strcmp(s, T[i])) return true; return false; }
static bool isNumLit(const char *s) {
    if (*s == '-') s++; if (!isdigit((unsigned char)*s)) return false; while (isdigit((unsigned char)*s)) s++;
    if (*s == '.') { s++; if (!isdigit((unsigned char)*s)) return false; while (isdigit((unsigned char)*s)) s++; }
    if (*s == 'e' || *s == 'E') { s++; if (*s == '-') s++; if (!isdigit((unsigned char)*s)) return false; while (isdigit((unsigned char)*s)) s++; }
    return !*s || ((*s == 'u' || *s == 'U' || *s == 'f' || *s == 'F') && !s[1]);
}
typedef struct { char kind[32], name[64]; bool arr; } CField; typedef struct { char name[64]; CField f[128]; size_t n; } CStruct; typedef struct { char a[64], k[32]; } CAlias;
static const char *resAlias(const CAlias *al, size_t n, const char *k) { for (size_t i = 0u; i < n; i++) if (!strcmp(al[i].a, k)) return al[i].k; return k; }
static size_t parseFields(const char *body, CField *out) {
    size_t n = 0u;
    for (const char *p = body, *sc; *p; p = sc ? sc + 1 : p + strlen(p)) {
        sc = strchr(p, ';'); char *dl = xndup(p, sc ? (size_t)(sc - p) : strlen(p)), *s = dl; while (*s && isspace((unsigned char)*s)) s++;
        if (*s) {
            char *ks = s, kd[32] = {0}; while (*s && !isspace((unsigned char)*s)) s++; memcpy(kd, ks, (size_t)(s - ks));
            for (; *s; ) {
                while (*s && (isspace((unsigned char)*s) || *s == ',')) s++; if (!*s) break; char *ns = s; while (*s && *s != ',') s++; char *ne = s; while (ne > ns && isspace((unsigned char)ne[-1])) ne--;
                if (ne > ns) { char *br = memchr(ns, '[', (size_t)(ne - ns)); size_t nl = br ? (size_t)(br - ns) : (size_t)(ne - ns); while (nl && isspace((unsigned char)ns[nl - 1u])) nl--; memcpy(out[n].kind, kd, 32u); memcpy(out[n].name, ns, nl); out[n].name[nl] = '\0'; out[n++].arr = br != NULL; }
            }
        }
        free(dl);
    }
    return n;
}
static void cKey(FILE *f, size_t *idx, const char *k) { fprintf(f, "fputs(\"%s\\\"%s\\\":\",out);\n", (*idx)++ ? "," : "", k); }
static void cVal(FILE *f, const char *e, const char *k, bool arr, const CAlias *al, size_t na) { const char *b = resAlias(al, na, k); if (arr) fprintf(f, "fputc('[',out);for(uint32_t j=0u;j<(uint32_t)(sizeof %s/sizeof(%s));j++)fprintf(out,\"%%s%%.9g\",j?\",\":\"\",(double)((const %s*)(const void*)&%s)[j]);fputc(']',out);\n", e, b, b, e); else fprintf(f, "fprintf(out,\"%%.9g\",(double)(%s));\n", e); }
static void genCatUnit(const char *outIn, const char *fn, const char *fam, const char *src) {
    static const char *const HOOK[][2] = {
        {"hall","fputs(\",\\\"grid\\\":\",out);catalogWalls(out,&HALL_WALLS);\n"},
        {"maze","if(k->layout){int s=(int)maze_side(k);fprintf(out,\",\\\"grid\\\":{\\\"w\\\":%d,\\\"h\\\":%d,\\\"walls\\\":[\",s+2,s+2);for(int y=0;y<s+2;y++)for(int x=0;x<s+2;x++)fprintf(out,\"%s%d\",x||y?\",\":\"\",maze_wall(k,0,x,y));fputs(\"]}\",out);}\n"},
        {"corridor","int w=4*(int)(k->doors+1u)+1,h=7;fprintf(out,\",\\\"grid\\\":{\\\"w\\\":%d,\\\"h\\\":%d,\\\"walls\\\":[\",w,h);for(int y=0;y<h;y++)for(int x=0;x<w;x++)fprintf(out,\"%s%d\",x||y?\",\":\"\",corridor_wall(k,x,y));fputs(\"]}\",out);\n"},
        {"taxi","fputs(\",\\\"fences\\\":[\",out);int fl=1;for(int y=0;y<(int)TAXI_SIDE;y++)for(int x=0;x<(int)TAXI_SIDE;x++)for(uint32_t a=0u;a<4u;a++){int dx,dy;gridDelta(a,&dx,&dy);int nx=x+dx,ny=y+dy;if(nx<0||ny<0||nx>=(int)TAXI_SIDE||ny>=(int)TAXI_SIDE||!taxi_blocked(x,y,nx,ny))continue;fprintf(out,\"%s[%d,%d,%d,%d]\",fl?\"\":\",\",x,y,nx,ny);fl=0;}fputs(\"]\",out);\n"},
        {"cliff","uint8_t m[CLIFF_WIDTH*CLIFF_HEIGHT]={0};for(uint32_t y=0u;y<CLIFF_HEIGHT;y++)for(uint32_t x=0u;x<CLIFF_WIDTH;x++)for(uint32_t a=0u;a<4u;a++){int dx,dy;gridDelta(a,&dx,&dy);int tx=(int)x+dx,ty=(int)y-dy;tx=tx<0?0:tx>=(int)CLIFF_WIDTH?(int)CLIFF_WIDTH-1:tx;ty=ty<0?0:ty>=(int)CLIFF_HEIGHT?(int)CLIFF_HEIGHT-1:ty;uint8_t c=cliff_move(x,y,a);if(c==CLIFF_FELL)m[(uint32_t)ty*CLIFF_WIDTH+(uint32_t)tx]=1u;if(c==CLIFF_REACHED)m[(uint32_t)ty*CLIFF_WIDTH+(uint32_t)tx]=2u;}fputs(\",\\\"hazards\\\":[\",out);int fl=1;for(uint32_t c=0u;c<CLIFF_WIDTH*CLIFF_HEIGHT;c++)if(m[c]==1u){fprintf(out,\"%s[%u,%u]\",fl?\"\":\",\",c%CLIFF_WIDTH,c/CLIFF_WIDTH);fl=0;}fputs(\"]\",out);for(uint32_t c=0u;c<CLIFF_WIDTH*CLIFF_HEIGHT;c++)if(m[c]==2u)fprintf(out,\",\\\"goal\\\":[%u,%u]\",c%CLIFF_WIDTH,c/CLIFF_WIDTH);\n"},
        {"blocking","for(int y=0;y<(int)BLOCKING_HEIGHT;y++)for(int x=0;x<(int)BLOCKING_WIDTH;x++)for(uint32_t a=0u;a<4u;a++){int dx,dy;gridDelta(a,&dx,&dy);if(!gridWall(&k->phase[0],x+dx,y+dy)&&blocking_move(&k->phase[0],x,y,a)/BLOCKING_GOAL){fprintf(out,\",\\\"goal\\\":[%d,%d]\",x+dx,y+dy);goto pl;}}pl:;\n"}
    };
    char outP[PATH_MAX], kType[64] = {0}, kBody[4096] = {0}; snprintf(outP, sizeof outP, "%s", outIn); CAlias al[32]; size_t na = 0u, ns = 0u, pi = 0u, ci = 0u; CStruct sh[64];
    for (const char *p = src, *nl; *p; p = nl ? nl + 1 : p + strlen(p)) {
        nl = strchr(p, '\n'); size_t ll = nl ? (size_t)(nl - p) : strlen(p);
        if (!strncmp(p, "typedef ", 8u) && strncmp(p, "typedef struct ", 15u)) { char k[32], a[64], sc, *ln = xndup(p, ll); if (sscanf(ln, "typedef %31s %63[^;]%c", k, a, &sc) == 3 && sc == ';' && isScalar(k)) { strcpy(al[na].k, k); strcpy(al[na++].a, a); } free(ln); }
    }
    for (const char *p = src; (p = strstr(p, "typedef struct {")); ) {
        const char *bs = p + 16, *be = strchr(bs, '}'); if (!be) break; const char *nm = be + 1; while (*nm && isspace((unsigned char)*nm)) nm++; const char *ne = scanId(nm, nm + 64);
        if (*ne == ';' && ne > nm && (size_t)(ne - nm) < 64u) {
            size_t nl = (size_t)(ne - nm), bl = (size_t)(be - bs); char name[64] = {0}, *body = xndup(bs, bl); memcpy(name, nm, nl);
            if (nl >= 5u && !strcmp(name + nl - 5u, "Knobs") && !kType[0]) { strcpy(kType, name); memcpy(kBody, body, bl + 1u); }
            CField fs[128]; size_t nf = parseFields(body, fs); bool ok = true; for (size_t i = 0u; i < nf; i++) if (!isScalar(resAlias(al, na, fs[i].kind))) ok = false;
            if (ok && ns < 64u) { strcpy(sh[ns].name, name); memcpy(sh[ns].f, fs, nf * sizeof *fs); sh[ns++].n = nf; } free(body);
        }
        p = ne;
    }
    FILE *f = fopen(outP, "wb"); if (!f) die("write %s", outP);
    fprintf(f, "#include <stdio.h>\n#include \"../../Sources/envs/%s\"\n__attribute__((noinline,cold,optnone,unused)) static void catalogWalls(FILE *out,const GridWalls *g){fprintf(out,\"{\\\"w\\\":%%d,\\\"h\\\":%%d,\\\"walls\\\":[\",g->width,g->height);for(int y=0;y<g->height;y++)for(int x=0;x<g->width;x++)fprintf(out,\"%%s%%d\",x||y?\",\":\"\",gridWall(g,x,y));fputs(\"]}\",out);}\n__attribute__((noinline,cold,optnone)) void catalog_%s(FILE *out,uint32_t instance){\n", fn, fam);
    if (kType[0]) { const char *tp = strstr(src, pf("static const %s ", kType)); if (!tp) die("knobs %s", fam); tp += 14 + strlen(kType); const char *te = scanId(tp, tp + 64); fprintf(f, "const %s *k=&%.*s[instance];\n", kType, (int)(te - tp), tp); } else fputs("(void)instance;\n", f);
    fputs("fputs(\",\\\"parameters\\\":{\",out);\n", f);
    if (kType[0]) { CField kf[128]; size_t nkf = parseFields(kBody, kf); for (size_t i = 0u; i < nkf; i++) { cKey(f, &pi, kf[i].name); if (!strcmp(kf[i].kind, "GridWalls")) fprintf(f, "fputc('[',out);for(int j=0;j<%d;j++){if(j)fputc(',',out);catalogWalls(out,&k->%s[j]);}fputc(']',out);\n", atoi(strstr(kBody, pf("%s[", kf[i].name)) + strlen(kf[i].name) + 1), kf[i].name); else fprintf(f, "fprintf(out,\"%%.9g\",(double)(k->%s));\n", kf[i].name); } }
    if (!strcmp(fam, "jbw")) { const char *pp = strstr(src, "step / ") + 7; size_t i = 0u; while (isdigit((unsigned char)pp[i]) || pp[i] == 'u') i++; fprintf(f, "fputs(\",\\\"polarityPeriod\\\":\",out);fprintf(out,\"%%u\",%.*s);\n", (int)i, pp); }
    fputs("fputs(\"},\\\"constants\\\":{\",out);\n", f);
    for (int pass = 0; pass < 2; pass++) for (const char *p = src, *nl; *p; p = nl ? nl + 1 : p + strlen(p)) {
        nl = strchr(p, '\n'); const char *le = nl ? nl : p + strlen(p);
        if (!pass && !strncmp(p, "#define ", 8u)) {
            const char *ks = p + 8, *ke = scanId(ks, le);
            if (ke > ks && ke < le && *ke == ' ') { const char *vs = ke + 1, *ve = le; while (vs < ve && isspace((unsigned char)*vs)) vs++; while (ve > vs && isspace((unsigned char)ve[-1])) ve--; char *val = xndup(vs, (size_t)(ve - vs)), *key = xndup(ks, (size_t)(ke - ks)); if (isNumLit(val)) { cKey(f, &ci, key); fprintf(f, "fprintf(out,\"%%.9g\",(double)(%s));\n", key); } free(val); free(key); }
        } else if (pass && !strncmp(p, "static const ", 13u)) {
            const char *ks = p + 13, *ke = scanId(ks, le);
            if (ke > ks && ke < le && *ke == ' ') {
                const char *ns2 = ke + 1, *ne2 = scanId(ns2, le), *de = ne2; while (de < le && *de == '[') { while (de < le && *de != ']') de++; if (de < le) de++; }
                if (ne2 > ns2 && de + 3 <= le && !strncmp(de, " = ", 3u)) {
                    char *kd = xndup(ks, (size_t)(ke - ks)), *nm = xndup(ns2, (size_t)(ne2 - ns2)); bool hd = de > ne2;
                    if (isScalar(resAlias(al, na, kd))) { cKey(f, &ci, nm); cVal(f, nm, kd, hd, al, na); }
                    else if (strcmp(kd, kType)) for (size_t si = 0u; si < ns; si++) if (!strcmp(sh[si].name, kd)) {
                        cKey(f, &ci, nm); if (hd) fprintf(f, "fputc('[',out);for(uint32_t i=0u;i<(uint32_t)(sizeof %s/sizeof %s[0]);i++){if(i)fputc(',',out);\n", nm, nm); fputs("fputc('{',out);\n", f);
                        for (size_t fi = 0u, fi0 = 0u; fi < sh[si].n; fi++) { cKey(f, &fi0, sh[si].f[fi].name); cVal(f, pf(hd ? "%s[i].%s" : "%s.%s", nm, sh[si].f[fi].name), sh[si].f[fi].kind, sh[si].f[fi].arr, al, na); }
                        fputs(hd ? "fputc('}',out);}fputc(']',out);\n" : "fputc('}',out);\n", f); break;
                    }
                    free(kd); free(nm);
                }
            }
        }
    }
    fputs("fputc('}',out);\n", f); for (size_t i = 0u; i < 6u; i++) if (!strcmp(fam, HOOK[i][0])) fputs(HOOK[i][1], f);
    if (!strcmp(fam, "jbw")) {
        const char *d1 = strstr(src, "response[current + i] = ") + 24, *q = src; char dec[32] = {0}, dif[32] = {0};
        for (size_t i = 0u; d1[i] && (isdigit((unsigned char)d1[i]) || d1[i] == '.' || d1[i] == 'f'); i++) dec[i] = d1[i];
        while ((q = strstr(q, "+= "))) { const char *r = q + 3; size_t j = 0u; while (r[j] && (isdigit((unsigned char)r[j]) || r[j] == '.')) j++; if (j && r[j] == 'f' && !strncmp(r + j + 1, " * (", 4u)) { memcpy(dif, r, j + 1u); break; } q += 3; }
        fprintf(f, "fprintf(out,\",\\\"scent\\\":{\\\"decay\\\":%%.9g,\\\"diffusion\\\":%%.9g,\\\"lifetime\\\":%%u,\\\"values\\\":[\",(double)%s,(double)%s,JBW_DESTRUCTION_LIFETIME);for(uint32_t it=JBW_EMPTY;it<=JBW_TRUFFLE;it++){float s[3];jbw_scent(it,s);fprintf(out,\"%%s[%%.9g,%%.9g,%%.9g]\",it?\",\":\"\",(double)s[0],(double)s[1],(double)s[2]);}fputs(\"]}\",out);\n", dec, dif);
    }
    fputs("}\n", f);
    if (!strcmp(fam, "text")) fputs("#include \"../../Sources/envs/text/feedback.h\"\n", f);
    if (fclose(f)) die("close %s", outP);
}
static void genCatalog(const char *tree) {
    char *ec = readAll(pf("%s/Sources/env.c", tree), NULL); SV fams = {0}, files = {0}, reports = {0}, controls = {0};
    for (const char *p = ec, *nl; *p; p = nl ? nl + 1 : p + strlen(p)) { nl = strchr(p, '\n'); const char *le = nl ? nl : p + strlen(p); if (!strncmp(p, "    F(", 6u)) { const char *fe = scanId(p + 6, le); if (fe > p + 6 && *fe == ',') svAdd(&fams, xndup(p + 6, (size_t)(fe - (p + 6)))); } }
    free(ec); rmRf(pf("%s/.build/catalog", tree)); mkdirP(pf("%s/.build/catalog", tree)); listExt(pf("%s/Sources/envs", tree), ".c", NULL, &files);
    for (size_t i = 0u; i < files.n; i++) {
        char *src = readAll(pf("%s/Sources/envs/%s", tree, files.v[i]), NULL), fam[64] = {0};
        for (const char *rp = strstr(src, "_reset("); rp; rp = strstr(rp + 7, "_reset(")) { const char *s = rp; while (s > src && isId(s[-1])) s--; if (s >= src + 5 && !strncmp(s - 5, "void ", 5u)) { memcpy(fam, s, (size_t)(rp - s)); break; } }
        if (!fam[0]) die("family %s", files.v[i]);
        if (strstr(src, pf("void %s_report(", fam))) svAdd(&reports, xdup(fam));
        if (strstr(src, pf("int %s_control(", fam))) svAdd(&controls, xdup(fam));
        genCatUnit(pf("%s/.build/catalog/%s.c", tree, fam), files.v[i], fam, src); free(src);
    }
    if (files.n != fams.n) die("catalog mismatch"); svFree(&files);
    FILE *h = fopen(pf("%s/.build/catalog.h", tree), "wb"); if (!h) die("catalog.h");
    for (size_t i = 0u; i < fams.n; i++) fprintf(h, "void catalog_%s(FILE *out,uint32_t instance);\n", fams.v[i]);
    fputs("static void catalogDetails(FILE *out,const EnvSpec *env){\n", h);
    for (size_t i = 0u; i < fams.n; i++) fprintf(h, "if(!strcmp(env->family,\"%s\")){catalog_%s(out,env->instance);return;}\n", fams.v[i], fams.v[i]);
    fputs("abort();\n}\n", h);
    fputs("static int catalogControl(const char *name){\n", h);
    for (size_t i = 0; i < controls.n; i++)
        fprintf(h, "int %s_control(const char*);\nif(%s_control(name))return 1;\n", controls.v[i], controls.v[i]);
    fputs("return 0;\n}\n", h);
    svFree(&controls);
    fputs("static void catalogReport(FILE *out,const EnvSpec *env,const Lane *lanes,uint32_t count){\n", h);
    for (size_t i = 0u; i < reports.n; i++) {
        fprintf(h, "if(!strcmp(env->family,\"%s\")){\nvoid %s_report(FILE*,const uint32_t*);\n", reports.v[i], reports.v[i]);
        fputs("fputs(\", \\\"metrics\\\": [\",out);\nfor(uint32_t i=0;i<count;i++){\nif(i)fputc(',',out);\n", h);
        fprintf(h, "%s_report(out,lanes[i].words);\n}\nfputc(']',out);\n}\n", reports.v[i]);
    }
    fputs("}\n", h); fclose(h); svFree(&fams); svFree(&reports);
}

static char *tcFingerprint(void) {
    static char *TC_CACHE; if (TC_CACHE) return xdup(TC_CACHE);
    char *ca[] = { "clang","-###","-x","c","-c","/dev/null","-o","/dev/null",NULL }, *la[] = { "ld","-v",NULL }, *dr = NULL, *lv = NULL, *o = NULL; size_t l = 0u;
    if (runProc(ca, NULL, &dr, 2, true)) die("clang probe"); const char *is = strstr(dr, "\"-isysroot\" \""); if (!is) die("isysroot");
    is += 13; char *rs = xndup(is, (size_t)(strchr(is, '"') - is)), res[PATH_MAX]; if (!realpath(rs, res)) snprintf(res, sizeof res, "%s", rs); free(rs);
    runProc(la, NULL, &lv, 2, true); FILE *m = open_memstream(&o, &l); fputs(dr, m); fputs(res, m); fputs(lv, m); fclose(m); free(dr); free(lv); return xdup(TC_CACHE = o);
}
typedef struct { size_t sz; char *src, *dst; } CJob;
typedef struct { CJob *j; size_t n; _Atomic size_t nxt; char **fl; size_t nf; const char *tree; pid_t pid; _Atomic int fail; } CPool;
static int cmpJob(const void *a, const void *b) { size_t sa = ((const CJob *)a)->sz, sb = ((const CJob *)b)->sz; return sb > sa ? 1 : sb < sa ? -1 : 0; }
static void *ccWork(void *arg) {
    CPool *p = arg; char **av = xmal((p->nf + 6u) * sizeof *av); av[0] = "clang"; for (size_t i = 0u; i < p->nf; i++) av[1u + i] = p->fl[i]; av[1u + p->nf] = "-c"; av[3u + p->nf] = "-o"; av[5u + p->nf] = NULL;
    for (;;) { size_t i = __c11_atomic_fetch_add(&p->nxt, 1u, __ATOMIC_RELAXED); if (i >= p->n || __c11_atomic_load(&p->fail, __ATOMIC_RELAXED)) break; char *tmp = pf("%s.%d.%zu", p->j[i].dst, (int)p->pid, i); av[2u + p->nf] = p->j[i].src; av[4u + p->nf] = tmp; if (runProc(av, p->tree, NULL, 0, false) || rename(tmp, p->j[i].dst)) { unlink(tmp); __c11_atomic_store(&p->fail, 1, __ATOMIC_RELAXED); break; } }
    free(av); return NULL;
}
static void runJobs(CJob *ms, size_t nm, char **fl, size_t nf, const char *tree) {
    if (!nm) return; qsort(ms, nm, sizeof *ms, cmpJob); long nc = sysconf(_SC_NPROCESSORS_ONLN); size_t nt = (size_t)(nc < 1 ? 1 : nc); if (nt > nm) nt = nm;
    CPool pool = { ms, nm, 0u, fl, nf, tree, getpid(), 0 }; pthread_t *ts = xcal(nt, sizeof *ts);
    for (size_t t = 0u; t < nt; t++) pthread_create(&ts[t], NULL, ccWork, &pool); for (size_t t = 0u; t < nt; t++) pthread_join(ts[t], NULL); free(ts); if (pool.fail) die("compile failed");
}
static void hashGroup(const char *tree, const char *bk, size_t bl, const char *const *ps, size_t n, uint8_t o[32]) { CC_SHA256_CTX c; CC_SHA256_Init(&c); CC_SHA256_Update(&c, bk, (CC_LONG)bl); for (size_t i = 0u; i < n; i++) hashEntry(&c, tree, ps[i]); CC_SHA256_Final(o, &c); }
typedef struct { bool fullLto, base; } BuildFlags;
static bool buildProfile(const char *tree, char path[PATH_MAX], char digest[65]) {
    const char *inputs[] = {"Sources"};
    char source[65], saved[65], dir[PATH_MAX], origin[PATH_MAX];
    digestEntries(tree, inputs, 1, source);
    snprintf(dir, sizeof dir, "%s/profiles/%s", BENCH, source);
    if (!isKind(dir, S_IFDIR)) return false;
    JV *data = jFile(pf("%s/index.json", dir));
    const char *trial = field(data, "recording", JS)->s;
    if (strlen(trial) != 40 || strspn(trial, "0123456789abcdef") != 40) die("Invalid compiler profile origin");
    snprintf(origin, sizeof origin, "%s/tries/%s/source", BENCH, trial);
    digestEntries(origin, inputs, 1, saved);
    if (strcmp(saved, source)) die("Compiler profile source mismatch");
    shaFile(pf("%s/tries/%s/oak", BENCH, trial), saved);
    if (strncmp(saved, trial, 40) || strcmp(saved, field(data, "binary", JS)->s)) die("Compiler profile binary mismatch");
    snprintf(path, PATH_MAX, "%s/counts.profdata", dir);
    shaFile(path, digest);
    if (strcmp(digest, field(field(data, "sha256", JO), "counts.profdata", JS)->s)) die("Compiler profile mismatch");
    jFree(data);
    return true;
}
static void buildTree(const char *tree, bool verb, BuildFlags flags, const char *object) {
    mkdirP(pf("%s/.build", tree)); mkdirP(pf("%s/.build/cache/obj", REPO)); mkdirP(pf("%s/.build/cache/thinlto", REPO)); mkdirP(pf("%s/.build/cache/cat", REPO));
    char profile[PATH_MAX], profileHash[65], use[PATH_MAX + 20];
    bool guided = !object && !flags.base && !(HAS_ACTIVE && strstr(ACTIVE, "-history")) && buildProfile(tree, profile, profileHash);
    if (guided) flags.fullLto = true;
    static const char ORD[] =
        "_oak_act\n_lane_run_oak\n_lane_window\n_perceive\n_projectUnits\n_encode\n_evaluate\n_evalCells16\n_evalCells32\n"
        "_evalCells32A4\n_evalCells48A5\n_evalCells48A6\n_evalCellsBox16\n_evalCellsBox32\n"
        "_learn\n_advanceValueFast\n_traceValues\n_updateCellRows16\n_updateCellRows32\n"
        "_updateCellRows32A4\n_updateCellRows48A5\n_updateCellRows48A6\n_updateCellRowsBox16\n_updateCellRowsBox32\n_decayPolicyTraceOnly\n"
        "_applyResponse\n_learnTransition\n_learnExactAndHist\n_learnExactTable\n_learnHistTable\n"
        "_dynaSweep\n_sampleAction\n_sampleTableAction\n_sampleBoxAction\n_planAction\n"
        "_loadTieWords\n_rotate\n_textWindow\n_textNext\n"
        "_text_step\n_textGenerate\n_oak_init\n_worker\n";
    writeAll(pf("%s/.build/hot.order", tree), ORD, sizeof ORD - 1u); uint64_t cl = 128u; size_t cls = sizeof cl, bkl = 0u, nm = 0u; sysctlbyname("hw.cachelinesize", &cl, &cls, NULL, 0u);
    char af[48], *tc = tcFingerprint(), *bk = NULL, catDg[65], catKey[65], catH[PATH_MAX], catA[PATH_MAX]; snprintf(af, sizeof af, "-falign-functions=%llu", (unsigned long long)cl);
    const char *ce[] = { "Sources/env.c","Sources/env.h","Sources/rng.h","Sources/portable.h","Sources/envs","fleet.c" }; digestEntries(tree, ce, 6u, catDg);
    CC_SHA256_CTX khc; uint8_t khr[32]; CC_SHA256_Init(&khc); CC_SHA256_Update(&khc, catDg, 64u); if (guided) CC_SHA256_Update(&khc,profileHash,64u); CC_SHA256_Update(&khc, tc, (CC_LONG)strlen(tc)); CC_SHA256_Update(&khc, af, (CC_LONG)strlen(af)); CC_SHA256_Update(&khc, flags.fullLto ? "lto-all" : "lto-cat", 7u); CC_SHA256_Final(khr, &khc); hexEnc(khr, 32u, catKey); catKey[32] = '\0';
    snprintf(catH, sizeof catH, "%s/.build/cache/cat/%s.h", REPO, catKey); snprintf(catA, sizeof catA, "%s/.build/cache/cat/%s.lst", REPO, catKey);
    char *fl[14] = { "-O3","-mcpu=apple-m4",flags.fullLto ? "-flto=full" : "-flto=thin",af };
    size_t nf = 4;
    if (guided) {
        snprintf(use, sizeof use, "-fprofile-use=%s", profile);
        fl[nf++] = use;
        fl[nf++] = "-Werror=profile-instr-out-of-date";
    }
    fl[nf++] = "-fno-fast-math"; fl[nf++] = "-ffp-contract=off"; fl[nf++] = "-Werror=double-promotion";
    fl[nf++] = "-Wall"; fl[nf++] = "-Wextra"; fl[nf++] = "-ISources";
    SV objs = {0}; bool catOk = isKind(catH, S_IFREG) && isKind(catA, S_IFREG);
    if (catOk) { copyFast(catH, pf("%s/.build/catalog.h", tree)); char *ls = readAll(catA, NULL); for (char *p = ls, *nl; *p; p = nl ? nl + 1 : p + strlen(p)) { nl = strchr(p, '\n'); if (nl) *nl = '\0'; if (*p) { if (!isKind(p, S_IFREG)) catOk = false; else svAdd(&objs, xdup(p)); } } free(ls); if (!catOk) svFree(&objs); }
    if (!catOk) {
        genCatalog(tree); SV tS = {0}; listExt(pf("%s/.build/catalog", tree), ".c", ".build/catalog", &tS); CJob *cj = xcal(tS.n, sizeof *cj); size_t ntj = 0u, ll = 0u; char *lb = NULL; FILE *lm = open_memstream(&lb, &ll);
        for (size_t i = 0u; i < tS.n; i++) { size_t sz = 0u; char *d = readAll(pf("%s/%s", tree, tS.v[i]), &sz), hex[65]; uint8_t r[32]; CC_SHA256_CTX c; CC_SHA256_Init(&c); CC_SHA256_Update(&c, catKey, 32u); CC_SHA256_Update(&c, tS.v[i], (CC_LONG)strlen(tS.v[i])); CC_SHA256_Update(&c, d, (CC_LONG)sz); CC_SHA256_Final(r, &c); free(d); hexEnc(r, 32u, hex); hex[32] = '\0'; char *dst = xdup(pf("%s/.build/cache/obj/%s.o", REPO, hex)); svAdd(&objs, dst); fprintf(lm, "%s\n", dst); if (!isKind(dst, 0)) cj[ntj++] = (CJob){ sz, xdup(tS.v[i]), xdup(dst) }; }
        fclose(lm); runJobs(cj, ntj, fl, nf, tree); for (size_t i = 0u; i < ntj; i++) { free(cj[i].src); free(cj[i].dst); } free(cj); svFree(&tS);
        char *tmpL = xdup(pf("%s.%d", catA, (int)getpid())), *tmpH = xdup(pf("%s.%d", catH, (int)getpid())); copyFast(pf("%s/.build/catalog.h", tree), tmpH); writeAll(tmpL, lb, ll); free(lb); if (rename(tmpH, catH) || rename(tmpL, catA)) { unlink(tmpH); unlink(tmpL); die("cat cache"); } free(tmpL); free(tmpH);
    }
    if (flags.base) fl[nf++] = "-DOAK_PRESET_BASE";
    FILE *bm = open_memstream(&bk, &bkl); fputs(tc, bm); if (guided) fputs(profileHash, bm); fputc('\0', bm); free(tc); for (size_t i = 0u; i < nf; i++) { fputs(fl[i], bm); fputc('\0', bm); } fclose(bm);
    static const char shape[] = "#include \"../Sources/oak.c\"\n#include \"../Sources/envs/branch.h\"\n";
    static const char branch[] = "#include \"../Sources/policy.h\"\n#include \"../Sources/envs/branch.h\"\n";
    if (object) {
        if (!HAS_ACTIVE || !strstr(ACTIVE, "-history")) die("Historical object outside history");
        char *cc[] = {"clang","-O3","-mcpu=apple-m4","-fno-fast-math","-ffp-contract=off","-Wall","-Wextra","-ISources",
                      "-c","Sources/oak.c","-o",".build/port.o",NULL};
        char digest[65];
        if (runProc(cc, tree, NULL, 0, false)) die("Historical policy build failed");
        shaFile(pf("%s/.build/port.o",tree),digest);
        if (strcmp(digest, object)) die("Historical object mismatch %s != %s", digest, object);
        printf("Verified original policy object %s\n", digest);
        svAdd(&objs, xdup(".build/port.o"));
    }
    writeAll(pf("%s/.build/shape.c", tree), object ? branch : shape, object ? sizeof branch - 1u : sizeof shape - 1u);
    uint8_t ch[32]; SV cH = {0}, cS = {0}; listExt(pf("%s/Sources", tree), ".h", "Sources", &cH); svAdd(&cH, xdup(".build/catalog.h")); svAdd(&cH, xdup("Sources/envs/text/signals.h")); svAdd(&cH, xdup("Sources/envs/inference.h")); svAdd(&cH, xdup(".build/shape.c")); svAdd(&cH, xdup("Sources/envs/branch.h")); svAdd(&cH, xdup("Sources/envs/text/service.h")); hashGroup(tree, bk, bkl, (const char *const *)cH.v, cH.n, ch); free(bk); svFree(&cH);
    listExt(pf("%s/Sources", tree), ".c", "Sources", &cS); CJob *ms = xcal(cS.n, sizeof *ms);
    for (size_t i = 0u; i < cS.n; i++) {
        size_t l = 0u; char *d = readAll(pf("%s/%s", tree, cS.v[i]), &l), z = '\0', hex[65]; uint8_t r[32]; CC_SHA256_CTX c; CC_SHA256_Init(&c); CC_SHA256_Update(&c, ch, 32u); CC_SHA256_Update(&c, cS.v[i], (CC_LONG)strlen(cS.v[i])); CC_SHA256_Update(&c, &z, 1u); CC_SHA256_Update(&c, d, (CC_LONG)l); CC_SHA256_Final(r, &c); free(d); hexEnc(r, 32u, hex); hex[32] = '\0'; char *dst = xdup(pf("%s/.build/cache/obj/%s.o", REPO, hex)); svAdd(&objs, dst); if (!isKind(dst, 0)) {
            const char *unit = !strcmp(cS.v[i], "Sources/oak.c") ? ".build/shape.c" : cS.v[i];
            ms[nm++] = (CJob){ l, xdup(unit), xdup(dst) };
        }
    }
    svFree(&cS); runJobs(ms, nm, fl, nf, tree); for (size_t i = 0u; i < nm; i++) { free(ms[i].src); free(ms[i].dst); } free(ms);
    char **la = xmal((nf + objs.n + 13u) * sizeof *la); size_t argIndex = 0u; la[argIndex++] = "clang"; for (size_t i = 0u; i < nf; i++) la[argIndex++] = fl[i]; for (size_t i = 0u; i < objs.n; i++) la[argIndex++] = objs.v[i];
    la[argIndex++] = "-Wl,-mllvm,-enable-post-misched";
    if (guided) la[argIndex++] = "-Wl,-mllvm,-misched-cluster=false";
    la[argIndex++] = "-lm"; la[argIndex++] = "-lpthread"; la[argIndex++] = "-lcompression"; la[argIndex++] = "-Wl,-order_file,.build/hot.order"; la[argIndex++] = pf("-Wl,-cache_path_lto,%s/.build/cache/thinlto-enable-post-misched", REPO); la[argIndex++] = "-o"; la[argIndex++] = ".build/oak"; la[argIndex++] = NULL;
    if (runProc(la, tree, NULL, 0, false)) die("link failed"); free(la); svFree(&objs);
    char *na[] = { "nm","-n",pf("%s/.build/oak", tree),NULL }, *no = NULL, fs[128] = {0}; if (runProc(na, NULL, &no, 1, false)) die("nm failed");
    for (const char *p = no, *nl; p && *p; p = nl ? nl + 1 : NULL) { nl = strchr(p, '\n'); char ad[64], kd[8], sm[128]; if (sscanf(p, "%63s %7s %127s", ad, kd, sm) == 3 && (kd[0] == 't' || kd[0] == 'T') && !kd[1] && strcmp(sm, "__mh_execute_header")) { strcpy(fs, sm); break; } }
    free(no); if (strcmp(fs, "_oak_act")) die("first sym %s != _oak_act", fs); if (verb) puts("Build complete.");
}

typedef struct { char *id; uint32_t s0, s1, base, obs, actions, box; JV *metrics; } EBlk;
typedef struct { char root[PATH_MAX], pol[32]; uint32_t steps, lanes, nEnd, *ends, *health, *seeds; double sps, *score, *radar; float *total; uint64_t *hash; EBlk *blks; size_t nBlk, nSeed; JV *srcJ, *meta; } Rec;
static bool recDone(const char *r) { const char *p = pf("%s/meta.json", r); if (!isKind(p, S_IFREG)) return false; JV *m = jFile(p); bool ok = jGet(m, "finishedAt") != NULL; jFree(m); return ok; }
static Rec *readRecording(const char *root, const char *cache) {
    Rec *r = xcal(1u, sizeof *r); snprintf(r->root, sizeof r->root, "%s", root); JV *m = jFile(pf("%s/meta.json", r->root)); if (!jGet(m, "finishedAt")) die("Incomplete: %s", r->root);
    r->meta = m;
    r->steps = natural(jGet(m, "steps")); r->lanes = natural(jGet(m, "batch"));
    if (cache) {
        field(m, "stepsPerSecond", JN);
        if (strcmp(field(m, "cacheFrom", JS)->s, cache) ||
            natural(jGet(m, "cachedCount")) + OAK_SEEDS != r->lanes ||
            (natural(jGet(m, "rechecked")) + 1u) * OAK_SEEDS != r->lanes) die("Invalid historical lane accounting");
    } else {
        r->sps = field(m, "stepsPerSecond", JD)->d;
        if (!(r->sps > 0 && isfinite(r->sps)) || jGet(m, "cacheFrom")) die("Invalid recorded throughput");
    }
    snprintf(r->pol, sizeof r->pol, "%s", field(m, "policy", JS)->s);
    JV *sj = field(m, "seeds", JA), *sc = field(m, "envSchedule", JA);
    if (!r->steps || !r->lanes || sj->n != r->lanes || !sc->n) die("Invalid recording: %s", r->root);
    r->nSeed = sj->n; r->seeds = xmal(sj->n * sizeof *r->seeds);
    for (size_t i = 0u; i < sj->n; i++) r->seeds[i] = natural(sj->a[i]);
    r->nBlk = sc->n; r->blks = xcal(sc->n, sizeof *r->blks);
    uint32_t base = 0u;
    for (size_t i = 0u; i < sc->n; i++) {
        JV *e = sc->a[i]; EBlk *b = r->blks + i;
        *b = (EBlk){xdup(field(e, "envId", JS)->s), natural(jGet(e, "seedStart")), natural(jGet(e, "seedEnd")), base,
                    natural(jGet(e, "obs")), natural(jGet(e, "actions")), natural(jGet(e, "box")), jGet(e, "metrics")};
        if (b->s1 < b->s0 || b->s1 - b->s0 >= r->lanes - base) die("Invalid seed block %s", b->id);
        for (size_t j = 0u; j < i; j++) {
            EBlk *p = r->blks + j;
            if (!strcmp(b->id, p->id) || (b->s0 <= p->s1 && p->s0 <= b->s1)) die("Duplicate block %s", b->id);
        }
        for (uint32_t k = 0; k <= b->s1 - b->s0; k++) if (r->seeds[base++] != b->s0 + k) die("Lane mismatch %s", b->id);
    }
    if (base != r->lanes) die("Incomplete schedule %s", r->root);
    size_t lE, lH, lHe; struct stat st; const char *sp = pf("%s/series/rewardSum.f32", r->root); r->ends = (uint32_t *)readAll(pf("%s/ends.u32", r->root), &lE); r->nEnd = (uint32_t)(lE / 4u); r->hash = (uint64_t *)readAll(pf("%s/hash.u64", r->root), &lH); r->health = (uint32_t *)readAll(pf("%s/health.u32", r->root), &lHe);
    if (!r->nEnd || lE % 4u || r->ends[r->nEnd - 1u] != r->steps || stat(sp, &st) || (size_t)st.st_size != (size_t)r->nEnd * r->lanes * 4u || lH != 8ull * r->lanes || lHe != 4ull * r->lanes) die("Incomplete: %s", r->root);
    uint32_t window = natural(jGet(m, "window"));
    if (!window || r->nEnd != 1u + (r->steps - 1u) / window) die("Invalid window count %s", r->root);
    for (uint32_t i = 1u; i < r->nEnd; i++) if (r->ends[i-1u] != i * window) die("Invalid window %s", r->root);
    uint32_t si = 0u, cut = r->steps > OAK_TERMINAL ? r->steps - OAK_TERMINAL : 0u; for (uint32_t i = 0u; i < r->nEnd; i++) if (r->ends[i] <= cut) si = i; double span = (double)(r->ends[r->nEnd - 1u] - r->ends[si]); size_t bytes = (size_t)r->lanes * sizeof(float);
    float *r0 = xmal(bytes), *r1 = xmal(bytes); int sfd = open(sp, O_RDONLY); if (sfd < 0) die("read %s: %s", sp, strerror(errno)); preadAll(sfd, r0, bytes, (off_t)((size_t)si * bytes), sp); preadAll(sfd, r1, bytes, (off_t)((size_t)(r->nEnd - 1u) * bytes), sp); close(sfd);
    r->score = xmal(r->lanes * sizeof(double));
    r->radar = xmal(r->lanes * sizeof(double));
    for (uint32_t l = 0u; l < r->lanes; l++) {
        r->score[l] = (double)r1[l] / r->steps;
        r->radar[l] = ((double)r1[l] - (double)r0[l]) / span;
    }
    free(r0); r->total = r1; return r;
}
static Rec *loadRec(const char *root) { return readRecording(root, NULL); }
static void freeRec(Rec *r) { if (!r) return; free(r->ends); free(r->score); free(r->radar); free(r->total); jFree(r->meta); free(r->hash); free(r->health); free(r->seeds); for (size_t i = 0u; i < r->nBlk; i++) free(r->blks[i].id); free(r->blks); jFree(r->srcJ); free(r); }
static const EBlk *rBlk(const Rec *r, const char *id) { for (size_t i = 0u; i < r->nBlk; i++) if (!strcmp(r->blks[i].id, id)) return &r->blks[i]; return NULL; }
static int rLane(const Rec *r, const char *id, uint32_t s) { const EBlk *b = rBlk(r, id); return (!b || s < b->s0 || s > b->s1) ? -1 : (int)(b->base + (s - b->s0)); }
static JV *rSrc(Rec *r) { return r->srcJ ? r->srcJ : (r->srcJ = jFile(pf("%s/sources.json", r->root))); }
typedef struct { struct { char nm[128]; Rec *r; } e[64]; size_t n; } RCache;
static Rec *rcGet(RCache *c, const char *nm) { for (size_t i = 0u; i < c->n; i++) if (!strcmp(c->e[i].nm, nm)) return c->e[i].r; if (c->n >= sizeof c->e / sizeof *c->e || strlen(nm) >= 128u) die("Invalid baseline set"); snprintf(c->e[c->n].nm, 128u, "%s", nm); return (c->e[c->n++].r = loadRec(pf("%s/%s", BENCH, nm))); }
static void rcFree(RCache *c) { for (size_t i = 0u; i < c->n; i++) freeRec(c->e[i].r); c->n = 0u; }

typedef struct { char *id, *cat; uint32_t s0, s1, obs, actions, box; char dig[65]; } EMeta;
static int cmpEM(const void *a, const void *b) { return strcmp(((const EMeta *)a)->id, ((const EMeta *)b)->id); }
static void envDigests(const char *tree, EMeta *es, size_t n) {
    char *ec = readAll(pf("%s/Sources/env.c", tree), NULL); struct { char id[96], fam[64]; char *row; } *rows = xcal(n, sizeof *rows); size_t nr = 0u, nf = 0u;
    for (const char *p = ec, *nl; *p; p = nl ? nl + 1 : p + strlen(p)) {
        nl = strchr(p, '\n'); const char *s = p, *e = nl ? nl : p + strlen(p); while (s < e && isspace((unsigned char)*s)) s++; while (e > s && isspace((unsigned char)e[-1])) e--;
        if (e - s > 2 && s[0] == 'X' && s[1] == '(') { const char *c1 = memchr(s + 2, ',', (size_t)(e - s - 2)); if (c1) { const char *fs = c1 + 1; while (fs < e && isspace((unsigned char)*fs)) fs++; const char *fe = scanId(fs, e), *q1 = memchr(fe, '"', (size_t)(e - fe)), *q2 = q1 ? memchr(q1 + 1, '"', (size_t)(e - q1 - 1)) : NULL; if (q2 && fe > fs) { if (nr == n) die("Recording omits part of the catalog"); memcpy(rows[nr].fam, fs, (size_t)(fe - fs)); memcpy(rows[nr].id, q1 + 1, (size_t)(q2 - q1 - 1)); rows[nr++].row = xndup(s, (size_t)(e - s)); } } }
    }
    if (nr != n) die("Catalog size mismatch");
    free(ec); SV fs = {0}; listExt(pf("%s/Sources/envs", tree), ".c", NULL, &fs); char **tx = xcal(fs.n, sizeof *tx); for (size_t i = 0u; i < fs.n; i++) tx[i] = readAll(pf("%s/Sources/envs/%s", tree, fs.v[i]), NULL);
    struct { char fam[64], dig[65]; } *fc = xcal(n, sizeof *fc);
    for (size_t i = 0u; i < n; i++) {
        if (strcmp(rows[i].id, es[i].id)) die("Catalog order mismatch at %s", es[i].id);
        const char *lh = NULL; for (size_t k = 0u; k < nf; k++) if (!strcmp(fc[k].fam, rows[i].fam)) lh = fc[k].dig;
        if (!lh) {
            const char *hk = pf("%s_step(", rows[i].fam); size_t hl = strlen(hk); int ow = -1, cnt = 0;
            for (size_t f = 0u; f < fs.n; f++) for (const char *q = tx[f]; (q = strstr(q, hk)); q += hl) if (q == tx[f] || !isId(q[-1])) { ow = (int)f; cnt++; break; }
            if (cnt != 1) die("%s owners %d", es[i].id, cnt);
            const char *en[] = { "Sources/env.h","Sources/rng.h","Sources/portable.h",pf("Sources/envs/%s", fs.v[ow]),
                                 "Sources/envs/text/manifest.json","Sources/envs/text/models.h","Sources/envs/text/rules.h","Sources/envs/text/feedback.h",
                                 "Sources/envs/inference.h", "Sources/envs/text/signals.h" };
            strcpy(fc[nf].fam, rows[i].fam);
            digestEntries(tree, en, !strcmp(rows[i].fam, "text") ? 10u : 4u, fc[nf].dig);
            lh = fc[nf++].dig;
        }
        const char *cb = pf("%s%s", lh, rows[i].row); shaHex(cb, strlen(cb), es[i].dig);
    }
    for (size_t i = 0u; i < fs.n; i++) free(tx[i]); free(tx); svFree(&fs); for (size_t i = 0u; i < nr; i++) free(rows[i].row); free(rows); free(fc);
}

static int cmpD(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y ? 1 : 0; }
static double meanA(const double *x, size_t n) { double s = 0.0, c = 0.0; for (size_t i = 0u; i < n; i++) { double t = s + x[i]; c += fabs(s) >= fabs(x[i]) ? (s - t) + x[i] : (x[i] - t) + s; s = t; } return (s + c) / (double)n; }
static double qSorted(const double *s, size_t n, double q) { double p = (double)(n - 1u) * q; size_t lo = (size_t)floor(p), hi = (size_t)ceil(p); return s[lo] + (s[hi] - s[lo]) * (p - (double)lo); }
static double iqmA(const double *x, size_t n) { double *s = xmal(n * sizeof *s); memcpy(s, x, n * sizeof *s); qsort(s, n, sizeof *s, cmpD); size_t lo = n / 4u, hi = n - n / 4u; double sm = 0.0; for (size_t i = lo; i < hi; i++) sm += s[i]; free(s); return sm / (double)(hi - lo); }
static double scaleA(const double *x, size_t n) {
    double *s = xmal(n * sizeof *s); memcpy(s, x, n * sizeof *s); qsort(s, n, sizeof *s, cmpD); double iqr = qSorted(s, n, 0.75) - qSorted(s, n, 0.25); if (iqr > 0.0) { free(s); return iqr; }
    double m = qSorted(s, n, 0.5); for (size_t i = 0u; i < n; i++) s[i] = fabs(x[i] - m); qsort(s, n, sizeof *s, cmpD); double mad = qSorted(s, n, 0.5) * 1.4826; free(s); return mad > 0.0 ? mad : 1.0;
}
static double normInv(double p) {
    static const double a[] = {-39.69683028665376,220.9460984245205,-275.9285104469687,138.357751867269,-30.66479806614716,2.506628277459239}, b[] = {-54.47609879822406,161.5858368580409,-155.6989798598866,66.80131188771972,-13.28068155288572}, c[] = {-7.784894002430293e-3,-0.3223964580411365,-2.400758277161838,-2.549732539343734,4.374664141464968,2.938163982698783}, d[] = {7.784695709041462e-3,0.3224671290700398,2.445134137142996,3.754408661907416};
    if (p < 0.02425 || p > 0.97575) { double q = sqrt(-2.0 * log(p < 0.5 ? p : 1.0 - p)); return (p < 0.5 ? 1.0 : -1.0) * (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0); }
    double q = p - 0.5, r = q * q; return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
}
typedef struct { double v, a; } RItem;
static int cmpRA(const void *a, const void *b) { double x = ((const RItem *)a)->a, y = ((const RItem *)b)->a; return x < y ? -1 : x > y ? 1 : 0; }
static double wilcoxonLess(const double *df, size_t n) {
    RItem *nz = xmal(n * sizeof *nz); size_t m = 0u; for (size_t i = 0u; i < n; i++) if (df[i] != 0.0) nz[m++] = (RItem){ df[i], fabs(df[i]) };
    if (!m) { free(nz); return 1.0; } qsort(nz, m, sizeof *nz, cmpRA); double pos = 0.0, tie = 0.0;
    for (size_t i = 0u, j; i < m; i = j + 1u) { for (j = i; j + 1u < m && nz[j + 1u].a == nz[i].a; j++) {} double rk = (double)(i + j + 2u) / 2.0, t = (double)(j - i + 1u); for (size_t k = i; k <= j; k++) if (nz[k].v > 0.0) pos += rk; tie += t * t * t - t; }
    free(nz); double dm = (double)m, var = dm * (dm + 1.0) * (2.0 * dm + 1.0) / 24.0 - tie / 48.0; return var <= 0.0 ? 1.0 : 0.5 * erfc(-(pos - dm * (dm + 1.0) / 4.0) / sqrt(2.0 * var));
}
typedef struct { double p; size_t i; } PItem;
static int cmpP(const void *a, const void *b) { double x = ((const PItem *)a)->p, y = ((const PItem *)b)->p; return x < y ? -1 : x > y ? 1 : 0; }
static void holm(const double *pv, size_t n, bool *rej) { PItem *o = xmal(n * sizeof *o); for (size_t i = 0u; i < n; i++) { o[i] = (PItem){ pv[i], i }; rej[i] = false; } qsort(o, n, sizeof *o, cmpP); for (size_t r = 0u; r < n && o[r].p <= OAK_ALPHA / (double)(n - r); r++) rej[o[r].i] = true; free(o); }
static double winsA(const double *a, const double *b, size_t n) { double s = 0.0; for (size_t i = 0u; i < n; i++) s += a[i] > b[i] ? 1.0 : a[i] == b[i] ? 0.5 : 0.0; return s / (double)n; }
static double rhoOf(const double *a, const double *b, size_t n) { double ma = meanA(a, n), mb = meanA(b, n), va = 0.0, vb = 0.0, cv = 0.0; for (size_t i = 0u; i < n; i++) { double da = a[i] - ma, db = b[i] - mb; va += da * da; vb += db * db; cv += da * db; } if (va <= 0.0 || vb <= 0.0) return 0.0; double r = cv / sqrt(va * vb); return r < 1.0 ? r : 1.0; }
static double mdrOf(double rho, size_t tests, size_t n) { return (normInv(1.0 - OAK_ALPHA / (double)tests) + normInv(OAK_POWER)) * sqrt(2.0 * (1.0 - rho)) / (2.0 * normInv(0.75) * sqrt((double)n)); }
static double signTail(size_t w, size_t l) { size_t n = w + l; if (!n) return 1.0; double l2 = (double)n * log(2.0), s = 0.0; for (size_t k = w; k <= n; k++) s += exp(lgamma((double)n + 1.0) - lgamma((double)k + 1.0) - lgamma((double)(n - k) + 1.0) - l2); return s > 1.0 ? 1.0 : s; }
typedef struct { const double *const *g; const size_t *sz; size_t ng, tn; bool iqm; double *reps; size_t r0, r1; } BTask;
static void qSelect(double *a, size_t n, size_t k) {
    for (size_t l = 0u, r = n; l + 1u < r; ) { size_t m = l + ((r - l) >> 1u), lt = l, i = l, gt = r; double x = a[l], y = a[m], z = a[r - 1u], p = (x <= y) ? (y <= z ? y : (x <= z ? z : x)) : (x <= z ? x : (y <= z ? z : y)); while (i < gt) { double v = a[i]; if (v < p) { a[i++] = a[lt]; a[lt++] = v; } else if (v > p) { a[i] = a[--gt]; a[gt] = v; } else i++; } if (k < lt) r = lt; else if (k < gt) return; else l = gt; }
}
static void *bootWork(void *arg) {
    BTask *t = arg; double *p = t->iqm ? xmal(t->tn * sizeof *p) : NULL; size_t lo = t->tn / 4u, hi = t->tn - t->tn / 4u;
    for (size_t r = t->r0; r < t->r1; r++) {
        uint64_t rng = 0x243f6a8885a308d3ull ^ (uint64_t)r * 0x9e3779b97f4a7c15ull; size_t pos = 0u; double sm = 0.0;
        for (size_t g = 0u; g < t->ng; g++) for (size_t j = 0u; j < t->sz[g]; j++) { uint64_t z = (rng += 0x9e3779b97f4a7c15ull); z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull; z ^= z >> 31u; double v = t->g[g][(size_t)(((__uint128_t)z * t->sz[g]) >> 64u)]; if (t->iqm) p[pos++] = v; else sm += v; }
        if (t->iqm) { if (lo < t->tn) qSelect(p, t->tn, lo); if (hi < t->tn && lo < hi) qSelect(p + lo, t->tn - lo, hi - lo); double s = 0.0; for (size_t i = lo; i < hi; i++) s += p[i]; t->reps[r] = s / (double)(hi - lo); } else t->reps[r] = sm / (double)t->tn;
    }
    free(p); return NULL;
}
static void bootCI(const double *const *g, const size_t *sz, size_t ng, bool iqm, double *lo, double *hi) {
    size_t tn = 0u; for (size_t i = 0u; i < ng; i++) tn += sz[i]; double *reps = xmal(OAK_BOOT * sizeof *reps);
    long nc = sysconf(_SC_NPROCESSORS_ONLN); size_t nt = (size_t)(nc < 1 ? 1 : nc), ch = (OAK_BOOT + nt - 1u) / nt; pthread_t *ts = xcal(nt, sizeof *ts); BTask *tk = xcal(nt, sizeof *tk);
    for (size_t i = 0u; i < nt; i++) { size_t s = i * ch, e = s + ch > OAK_BOOT ? OAK_BOOT : s + ch; tk[i] = (BTask){ g, sz, ng, tn, iqm, reps, s, e }; pthread_create(&ts[i], NULL, bootWork, &tk[i]); }
    for (size_t i = 0u; i < nt; i++) pthread_join(ts[i], NULL); free(ts); free(tk); qsort(reps, OAK_BOOT, sizeof *reps, cmpD); *lo = qSorted(reps, OAK_BOOT, 0.025); *hi = qSorted(reps, OAK_BOOT, 0.975); free(reps);
}
typedef struct { char **c; size_t nr, nc; } Tab;
static void tabInit(Tab *t, size_t nr, size_t nc) { t->nr = nr; t->nc = nc; t->c = xcal(nr * nc, sizeof *t->c); }
static void tabSet(Tab *t, size_t r, size_t c, const char *s) { t->c[r * t->nc + c] = xdup(s); }
static void tabPrint(const char *const *h, Tab *t) {
    size_t *w = xcal(t->nc, sizeof *w); for (size_t c = 0u; c < t->nc; c++) { w[c] = strlen(h[c]); for (size_t r = 0u; r < t->nr; r++) { size_t l = strlen(t->c[r * t->nc + c]); if (l > w[c]) w[c] = l; } }
    for (size_t c = 0u; c < t->nc; c++) printf("%s%-*s", c ? " | " : "", (int)w[c], h[c]); putchar('\n');
    for (size_t r = 0u; r < t->nr; r++) { for (size_t c = 0u; c < t->nc; c++) printf(c ? " | %*s" : "%-*s", (int)w[c], t->c[r * t->nc + c]); putchar('\n'); }
    free(w); for (size_t i = 0u; i < t->nr * t->nc; i++) free(t->c[i]); free(t->c);
}

typedef struct { pid_t pid; char stat[16], name[64]; } PInfo;
static size_t listPs(PInfo **out) {
    char *av[] = { "ps","-ax","-o","pid=,stat=,comm=",NULL }, *b = NULL; if (runProc(av, NULL, &b, 1, true)) die("ps");
    size_t cap = 256u, n = 0u; PInfo *a = xmal(cap * sizeof *a);
    for (const char *p = b, *nl; p && *p; p = nl ? nl + 1 : NULL) { nl = strchr(p, '\n'); char st[16], cm[PATH_MAX]; long pid = 0; if (sscanf(p, "%ld %15s %[^\n]", &pid, st, cm) == 3) { if (n == cap) a = xrea(a, (cap *= 2u) * sizeof *a); a[n].pid = (pid_t)pid; snprintf(a[n].stat, 16u, "%s", st); snprintf(a[n++].name, 64u, "%s", baseOf(cm)); } }
    free(b); *out = a; return n;
}
static size_t quietPause(pid_t pd[64]) { if (HAS_ACTIVE && isKind(pf("%s/cancel", ACTIVE), 0)) die("CANCELLED"); PInfo *ps = NULL; size_t n = listPs(&ps), k = 0u; for (size_t i = 0u; i < n && k < 64u; i++) if (!strcmp(ps[i].name, "oak") && ps[i].stat[0] != 'T' && !kill(ps[i].pid, SIGSTOP)) pd[k++] = ps[i].pid; free(ps); return k; }
static void quietResume(const pid_t *p, size_t n) { for (size_t i = 0u; i < n; i++) kill(p[i], SIGCONT); }
static double probeOnce(const char *eng, const char *tag, uint32_t idx, uint64_t **st, size_t lanes) {
    char root[PATH_MAX], *o = NULL; snprintf(root, sizeof root, "%s/probe-%s-%u", BENCH, tag, idx); rmRf(root); pid_t pd[64]; size_t np = quietPause(pd), hl = 0u;
    char *av[] = { "caffeinate","-i",(char *)eng,"record","oak",pf("%u", OAK_PROBE_STEPS),root,NULL }; int rc = runProc(av, REPO, &o, 1, false); quietResume(pd, np); if (rc) die("Probe failed with exit status %d for %s", rc, eng);
    uint64_t *hs = (uint64_t *)readAll(pf("%s/hash.u64", root), &hl); rmRf(root);
    char *colon = strrchr(o, ':');
    double sps = colon ? strtod(colon + 1, NULL) : 0.0; free(o);
    if (!isfinite(sps) || sps <= 0.0) die("Invalid probe timing");
    if (hl != lanes * sizeof *hs) die("Probe schedule mismatch %s", tag);
    if (st) *st = hs; else free(hs); return sps;
}
static void refEngine(const Rec *ref, char out[PATH_MAX]) {
    if (!isKind(pf("%s/source/Sources", ref->root), S_IFDIR)) die("Reference lacks source snapshot: %s", baseOf(ref->root));
    snprintf(out, PATH_MAX, "%s/oak", ref->root);
    if (!isKind(out, S_IFREG) || access(out, X_OK)) die("Reference lacks frozen binary: %s", out);
}
static double speedStage(const char *eng, const char *oth, const Rec *ref, size_t lanes) {
    bool cmp = lanes == ref->lanes;
    char d1[65], d2[65], kh[65], p[PATH_MAX]; const char *rn = baseOf(ref->root); shaFile(eng, d1); shaFile(oth, d2); const char *cb = pf("%s%s", d1, d2); shaHex(cb, strlen(cb), kh); kh[40] = '\0';
    snprintf(p, sizeof p, "%s/speed/%s.json", BENCH, kh); double ratio = 1.0; size_t div = 0u;
    if (isKind(p, S_IFREG)) { JV *j = jFile(p); ratio = field(j, "ratio", JD)->d; div = natural(jGet(j, "diverged")); printf("speed stage already measured at %s for this binary pair\n", jGet(j, "at")->s); if (cmp && div) printf("reward streams diverge from recorded %.9s on %zu lanes within %u steps\n", rn, div, OAK_PROBE_STEPS); jFree(j); }
    else if (filesEq(eng, oth)) printf("binary identical to recorded %.9s; no probe\n", rn);
    else {
        printf("timing against frozen %.9s (%.9s)\n", rn, d2); fflush(stdout); double rs[OAK_PROBE_BLOCKS];
        for (uint32_t b = 0u; b < OAK_PROBE_BLOCKS; b++) {
            uint64_t *sa = NULL, *sb = NULL; double a = probeOnce(eng, "candidate", 2u * b, cmp && !b ? &sa : NULL, lanes), x = probeOnce(oth, "reference", 2u * b, cmp && !b ? &sb : NULL, ref->lanes);
            if (cmp && !b) { for (size_t i = 0u; i < lanes; i++) if (sa[i] != sb[i]) div++; if (div) printf("reward streams diverge from recorded %.9s on %zu of %zu lanes within %u steps\n", rn, div, lanes, OAK_PROBE_STEPS); free(sa); free(sb); }
            double c = probeOnce(oth, "reference", 2u * b + 1u, NULL, ref->lanes), d = probeOnce(eng, "candidate", 2u * b + 1u, NULL, lanes);
            rs[b] = (a + d) / (x + c); printf("speed block %u: candidate %s  reference %s  ratio %.4f\n", b + 1u, fmtCommas((a + d) / 2.0), fmtCommas((x + c) / 2.0), rs[b]); fflush(stdout);
        }
        qsort(rs, OAK_PROBE_BLOCKS, sizeof(double), cmpD); ratio = qSorted(rs, OAK_PROBE_BLOCKS, 0.5); mkdirP(pf("%s/speed", BENCH)); char ts[32]; stampNow(ts);
        const char *js = pf("{\n \"at\": \"%s\",\n \"ratio\": %.17g,\n \"diverged\": %zu\n}\n", ts, ratio, div); writeAll(p, js, strlen(js));
    }
    if (!isfinite(ratio) || ratio <= 0.0) die("Invalid paired speed");
    printf("paired %s against recorded %.9s: %.4fx\n", cmp ? "speed" : "aggregate throughput across schedules", rn, ratio); fflush(stdout); return ratio;
}
static void snapTree(const char *dstIn, const char *srcIn) { char dst[PATH_MAX], src[PATH_MAX]; snprintf(dst, sizeof dst, "%s", dstIn); snprintf(src, sizeof src, "%s", srcIn); rmRf(dst); mkdirP(dst); copyTree(pf("%s/Sources", src), pf("%s/Sources", dst)); if (isKind(pf("%s/fleet.c", src), S_IFREG)) copyFast(pf("%s/fleet.c", src), pf("%s/fleet.c", dst)); }
static void keepEng(const char *eng, const char *root) { char st[PATH_MAX]; snprintf(st, sizeof st, "%s/.oak.partial", root); copyFast(eng, st); chmod(st, 0755); if (rename(st, pf("%s/oak", root))) die("keepEng"); }
static void runJob(const char *dir); static bool pendingJob(bool timing, char out[PATH_MAX]);
static void supervise(char *const av[]) {
    pid_t pid = spawnProc(av, REPO, -1, -1, -1, true, true), cpid = 0; char *ca[] = { "caffeinate","-i","-w",pf("%d", (int)pid),NULL }; posix_spawnp(&cpid, "caffeinate", NULL, NULL, ca, environ);
    if (HAS_ACTIVE) { const char *l = pf("%d\n", (int)pid); writeAll(pf("%s/pid", ACTIVE), l, strlen(l)); } int st = 0;
    for (char nxt[PATH_MAX]; waitpid(pid, &st, WNOHANG) != pid; ) {
        if (!pendingJob(true, nxt)) { sleep(2); continue; }
        for (bool stopped = false; !waitpid(pid, &st, WNOHANG) && !stopped; ) { PInfo *pi = NULL; size_t np = listPs(&pi); for (size_t i = 0u; i < np; i++) if (pi[i].pid == pid && pi[i].stat[0] == 'T') stopped = true; free(pi); if (!stopped && kill(pid, SIGTSTP)) break; if (!stopped) usleep(50000); }
        char ts[32]; stampNow(ts); printf("%s paused for probe %s\n", ts, baseOf(nxt)); fflush(stdout); runJob(nxt); stampNow(ts); printf("%s resumed\n", ts); fflush(stdout); kill(pid, SIGCONT);
    }
    if (cpid > 0) waitpid(cpid, NULL, 0); if (!WIFEXITED(st) || WEXITSTATUS(st)) die("engine exit %d", st);
}
static void writeSrcJ(const char *p, const char *pol, const EMeta *es, size_t n, const char *pd) { EMeta *s = xmal(n * sizeof *s); memcpy(s, es, n * sizeof *s); qsort(s, n, sizeof *s, cmpEM); FILE *f = fopen(p, "wb"); if (!f) die("write %s", p); fputs("{\n \"envs\": {\n", f); for (size_t i = 0u; i < n; i++) fprintf(f, "  \"%s\": \"%s\"%s\n", s[i].id, s[i].dig, i + 1u < n ? "," : ""); fprintf(f, " },\n \"policy\": \"%s\",\n \"policyDigest\": \"%s\"\n}\n", pol, pd); fclose(f); free(s); }
static Rec *recordRun(const char *eng, const char *pol, const char *rootIn, const EMeta *es, size_t n, const char *pd, const char *tree, const char *const *only, size_t no, const char *cache) {
    char root[PATH_MAX], st[PATH_MAX]; snprintf(root, sizeof root, "%s", rootIn); printf("Recording %s into %s\n", pol, baseOf(root)); fflush(stdout); rmRf(root); snprintf(st, sizeof st, "%s.source", root); snapTree(st, tree);
    char **av = xmal((no + 8u) * sizeof *av); size_t a = 0u; av[a++] = (char *)eng; av[a++] = "record"; av[a++] = (char *)pol; av[a++] = pf("%u", OAK_STEPS); av[a++] = root; for (size_t i = 0u; i < no; i++) av[a++] = (char *)only[i];
    if (cache) {
        if (no || strcmp(pol, "oak") || !HAS_ACTIVE || !strstr(ACTIVE, "-history")) die("Invalid extension request");
        av[a++] = "--extend"; av[a++] = (char *)cache;
    }
    av[a] = NULL;
    supervise(av); free(av); writeSrcJ(pf("%s/sources.json", root), pol, es, n, pd); if (rename(st, pf("%s/source", root))) die("rename src"); keepEng(eng, root); return readRecording(root, cache);
}
typedef struct { RCache c; size_t *idx; } BSet;
static void checkBlock(Rec *r, const EMeta *e, const char *pol, const char *pd) {
    const EBlk *b = rBlk(r, e->id);
    JV *src = rSrc(r);
    if (!b || strcmp(r->pol, pol) || r->steps != OAK_STEPS || strcmp(field(src, "policy", JS)->s, pol) ||
        strcmp(field(src, "policyDigest", JS)->s, pd) || strcmp(field(field(src, "envs", JO), e->id, JS)->s, e->dig) ||
        b->s0 != e->s0 || b->s1 != e->s1 || b->obs != e->obs || b->actions != e->actions || b->box != e->box)
        die("Source or schedule mismatch %s %s in %s", pol, e->id, r->root);
    for (uint32_t i = 0; i <= b->s1 - b->s0; i++) {
        uint32_t l = b->base + i;
        if (r->health[l] != UINT32_MAX || !isfinite(r->total[l]) || !isfinite(r->score[l]) || !isfinite(r->radar[l]))
            die("Unhealthy %s lane %s seed %u", pol, e->id, b->s0 + i);
    }
}

static void checkFleet(Rec *r, const EMeta *es, size_t n) {
    char source[PATH_MAX], pd[65]; const char *entries[] = {"Sources"};
    snprintf(source, sizeof source, "%s/source", r->root);
    digestEntries(source, entries, 1u, pd);
    if (r->nBlk != n || field(rSrc(r), "envs", JO)->n != n) die("Recording size mismatch %s", r->root);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(r->blks[i].id, es[i].id)) die("Lane order mismatch %s", es[i].id);
        checkBlock(r, es + i, "oak", pd);
    }
}

static void checkExpansion(Rec *ref, const char *frozen, const char *tree, const EMeta *es, size_t n) {
    if (n <= ref->nBlk) die("REFUSE: adoption requires an expanded schedule");
    checkFleet(ref, es, ref->nBlk);
    char saved[PATH_MAX]; snprintf(saved, sizeof saved, "%s/source", ref->root);
    SV files = {0}; collectRec(saved, "Sources", &files);
    for (size_t i = 0; i < files.n; i++) {
        const char *file = files.v[i];
        if (!strcmp(file, "Sources/env.c")) continue;
        const char *a = pf("%s/%s", saved, file), *b = pf("%s/%s", tree, file);
        if (filesEq(a, b)) continue;
        if (strcmp(file, "Sources/main.c")) die("REFUSE: adoption changes %s", file);
        char frozenHost[65], queuedHost[65];
        shaFile(a, frozenHost); shaFile(b, queuedHost);
        if (strcmp(frozenHost, "bf32bc02cdc541f33f21b5b3894bbb21f922236e135d6d8d6e0ce7ad85c9a5a4") ||
            strcmp(queuedHost, "9fe6f34be9434b7b11e92ef0bd0272e4f3dc7d7be882e62db6e29f1a3c869c25"))
            die("REFUSE: unexpected recording host change");
    }
    svFree(&files);
    listExt(pf("%s/Sources", tree), NULL, "Sources", &files);
    for (size_t i = 0; i < files.n; i++) if (!isKind(pf("%s/%s", saved, files.v[i]), 0)) die("Unexpected source %s", files.v[i]);
    svFree(&files);
    char *av[] = {(char *)frozen, "envs", NULL}, *out = NULL;
    if (runProc(av, REPO, &out, 1, false)) die("Cannot read frozen catalog");
    JV *catalog = jParse(out); free(out);
    if (catalog->k != JA || catalog->n != ref->nBlk) die("Frozen catalog size mismatch");
    for (size_t i = 0; i < n; i++) {
        const EMeta *e = es + i;
        if (e->s1 < e->s0 || e->s1 - e->s0 + 1u != OAK_SEEDS) die("Invalid adoption block %s", e->id);
        if (i >= ref->nBlk) continue;
        JV *f = catalog->a[i];
        if (strcmp(field(f, "envId", JS)->s, e->id) || strcmp(field(f, "category", JS)->s, e->cat) ||
            natural(jGet(f, "seedStart")) != e->s0 || natural(jGet(f, "seedEnd")) != e->s1 ||
            natural(jGet(f, "obs")) != e->obs || natural(jGet(f, "actions")) != e->actions || natural(jGet(f, "box")) != e->box)
            die("Frozen catalog mismatch %s", e->id);
    }
    jFree(catalog);
    printf("Expansion: %zu to %zu environments, %u to %u lanes.\n",
           ref->nBlk, n, ref->lanes, (unsigned)(n * OAK_SEEDS));
}

static void checkRetained(const Rec *ref, const Rec *c, size_t count) {
    if (count > ref->nBlk || count > c->nBlk) die("Missing retained schedule");
    if (ref->nEnd != c->nEnd || memcmp(ref->ends, c->ends, ref->nEnd * sizeof *ref->ends)) die("Recording windows differ");
    float *x = (float *)readAll(pf("%s/series/rewardSum.f32", ref->root), NULL);
    float *y = (float *)readAll(pf("%s/series/rewardSum.f32", c->root), NULL);
    for (size_t i = 0; i < count; i++) {
        const EBlk *b = ref->blks + i;
        for (uint32_t k = 0; k <= b->s1 - b->s0; k++) {
            int l = rLane(c, b->id, b->s0 + k);
            if (l < 0 || c->hash[l] != ref->hash[b->base + k]) die("Reward hash mismatch %s seed %u", b->id, b->s0 + k);
        }
        const EBlk *a = rBlk(c, b->id);
        for (uint32_t j = 0; j < ref->nEnd; j++)
            if (memcmp(x + (size_t)j * ref->lanes + b->base, y + (size_t)j * c->lanes + a->base, (b->s1 - b->s0 + 1u) * sizeof(float)))
                die("Reward sums differ for %s", b->id);
    }
    free(x); free(y);
    printf("All %u shared lanes match by environment and seed: reward hashes and all %u recorded sums per lane\n", (unsigned)(count*OAK_SEEDS), ref->nEnd);
}

static void checkSharedRewards(const Rec *ref, const Rec *c) {
    checkRetained(ref,c,ref->nBlk);
}

static BSet ensureBase(const char *pol, const EMeta *es, size_t n, const char *eng, const char *tree, const JV *pinned, size_t common) {
    char pd[65], h[65]; const char *pfile = !strcmp(pol, "random") ? "Sources/random.c" : !strcmp(pol, "ppo") ? "Sources/ppo.c" :
        !strcmp(pol, "oracle") ? NULL : "Sources/envs/text/models.h"; digestEntries(tree, pfile ? &pfile : NULL, pfile ? 1u : 0u, pd);
    char **fn = xcal(n, sizeof *fn), **mid = xcal(n, sizeof *mid); size_t *mi = xmal(n * sizeof *mi), nm = 0u;
    for (size_t i = 0u; i < n; i++) { const char *bj = pf("{\"digest\": \"%s\", \"env\": \"%s\", \"policy\": \"%s\", \"policyDigest\": \"%s\", \"seeds\": [%u, %u], \"steps\": %u}", es[i].dig, es[i].id, pol, pd, es[i].s0, es[i].s1, OAK_STEPS); shaHex(bj, strlen(bj), h); h[40] = '\0'; const char *lp = pf("%s/baselines/%s/%s", BENCH, pol, h);
        if (isKind(lp, S_IFREG)) fn[i] = readLine(lp);
        else { mi[nm] = i; mid[nm++] = xdup(h); }
        if (i < common && (!fn[i] || strcmp(fn[i], field(field(pinned, pol, JO), es[i].id, JS)->s)))
            die("Missing or changed baseline index %s %s", pol, es[i].id);
    }
    if (nm) {
        SV s = {0}; for (size_t i = 0u; i < nm; i++) svAdd(&s, xdup(mid[i])); svSort(&s); char *jb = NULL, bn[128]; size_t jl = 0u; FILE *m = open_memstream(&jb, &jl); fputc('[', m); for (size_t i = 0u; i < s.n; i++) fprintf(m, "%s\"%s\"", i ? ", " : "", s.v[i]); fputc(']', m); fclose(m);
        shaHex(jb, jl, h); h[40] = '\0'; free(jb); svFree(&s); snprintf(bn, sizeof bn, "%s-%s", pol, h); EMeta *se = xmal(nm * sizeof *se); const char **sn = xmal(nm * sizeof *sn); for (size_t i = 0u; i < nm; i++) { se[i] = es[mi[i]]; sn[i] = se[i].id; }
        printf("Reusing %s for %zu environments, recording %zu missing block%s\n", pol, n - nm, nm, nm == 1u ? "" : "s");
        if (recDone(pf("%s/%s", BENCH, bn))) die("Missing baseline index for completed %s", bn);
        Rec *created = recordRun(eng, pol, pf("%s/%s", BENCH, bn), se, nm, pd, tree, sn, nm, NULL);
        if (created->nBlk != nm) die("Baseline block count");
        for (size_t i = 0; i < nm; i++) checkBlock(created, se + i, pol, pd);
        freeRec(created); free(se); free(sn); mkdirP(pf("%s/baselines/%s", BENCH, pol));
        for (size_t i = 0u; i < nm; i++) { const char *l = pf("%s\n", bn); writeAll(pf("%s/baselines/%s/%s", BENCH, pol, mid[i]), l, strlen(l)); fn[mi[i]] = xdup(bn); }
    } else { printf("Reusing %s for all %zu environments\n", pol, n); fflush(stdout); }
    for (size_t i = 0u; i < nm; i++) free(mid[i]); free(mid); free(mi); BSet bs = { .idx = xcal(n, sizeof(size_t)) };
    for (size_t i = 0u; i < n; i++) { Rec *rec = rcGet(&bs.c, fn[i]); size_t sl = 0u; while (strcmp(bs.c.e[sl].nm, fn[i])) sl++; checkBlock(rec, es + i, pol, pd); bs.idx[i] = sl; free(fn[i]); }
    free(fn); return bs;
}

enum { BOOK_OAK, BOOK_PPO, BOOK_RANDOM, BOOK_ORACLE, BOOK_PREVIOUS, BOOK_SUFFIX, BOOK_BYTE8,
       BOOK_BYTE32, BOOK_BYTE128, BOOK_ISOLATED, BOOK_ADDITIONAL, BOOK_COUNT };
static const char *const textPolicies[BOOK_COUNT] = {
    "oak","ppo","random","oracle","previous","suffix","byte8","byte32","byte128","isolated","additional"
};

static void verifyCorpus(const char *tree) {
    JV *m = jFile(pf("%s/Sources/envs/text/manifest.json", tree));
    if (field(m, "streams", JA)->n != OAK_SEEDS) die("Corpus lane count");
    char *src = readAll(pf("%s/Sources/envs/text.c", tree), NULL);
    const char *role[] = {"targets","auxiliary"};
    for (int i = 0; i < 2; i++) {
        const char *id = field(m, role[i], JS)->s;
        if (strlen(id) != 64 || strspn(id, "0123456789abcdef") != 64 ||
            !strstr(src, pf("#define %s \"%s\"", i ? "BOOK_SUPPORT" : "BOOK_TARGETS", id))) die("Unpinned corpus %s", role[i]);
        char file[PATH_MAX], sha[65];
        snprintf(file, sizeof file, "%s/books/%s", BENCH, id);
        if (!isKind(file, S_IFREG)) die("Missing %s, run python3 Sources/envs/text/stage.py", file);
        shaFile(file, sha);
        if (strcmp(sha, id)) die("Corpus digest mismatch %s", role[i]);
    }
    free(src); jFree(m);
}

typedef struct { double mean, lo, hi; } BookCI;

static BookCI bookInterval(const double *left, const double *right) {
    double delta[OAK_SEEDS], reps[OAK_BOOT];
    for (size_t i = 0; i < OAK_SEEDS; i++) delta[i] = left[i] - (right ? right[i] : 0.0);
    const double *values = delta;
    const size_t n = OAK_SEEDS;
    BTask task = {&values, &n, 1, n, false, reps, 0, OAK_BOOT};
    bootWork(&task);
    qsort(reps, OAK_BOOT, sizeof *reps, cmpD);
    return (BookCI){meanA(delta, n), qSorted(reps, OAK_BOOT, OAK_ALPHA / 2), qSorted(reps, OAK_BOOT, 1 - OAK_ALPHA / 2)};
}

static void printBookCI(FILE *out, const char *name, BookCI c) {
    fprintf(out, "\"%s\":{\"mean\":%.9g,\"lo\":%.9g,\"hi\":%.9g}", name, c.mean, c.lo, c.hi);
}

static BookCI bookContrast(FILE *out, const char *name, const double *x, const double *y) {
    BookCI c = bookInterval(x, y);
    printf("%-35s %10.6f [%10.6f, %10.6f]\n", name, c.mean, c.lo, c.hi);
    fputs(",\n  ", out);
    printBookCI(out, name, c);
    return c;
}

static void writeTextLoss(const Rec *oak, const BookCI estimates[BOOK_COUNT]) {
    double random = estimates[BOOK_RANDOM].mean, reference = estimates[BOOK_ORACLE].mean;
    if (!(random > reference)) die("Invalid Text reference scale");
    char path[PATH_MAX], tmp[PATH_MAX];
    snprintf(path, sizeof path, "%s/text-loss.json", oak->root);
    snprintf(tmp, sizeof tmp, "%s.%d.partial", path, (int)getpid());
    FILE *out = fopen(tmp, "wb");
    if (!out) die("Cannot write Text loss");
    if (reference != 0.0) die("The Text ideal must have zero surprise");
    fprintf(out, "{\n  \"recording\":\"%s\",\"envId\":\"Text\",\"streams\":%u,\"bytesPerStream\":%u,\n"
                 "  \"reward\":\"log2 P(realized byte | past)\",\n"
                 "  \"objective\":\"minimize causal bits per byte over the entire continuing source\",\n"
                 "  \"bitsPerByte\":\"-mean reward\",\"bytePerplexity\":\"2 ^ bitsPerByte\",\n"
                 "  \"precision\":\"Double probability product and log, float reward and compensated cumulative sum. Every policy uses the same continuous map. Normalize |x_i + 1/K| + |mean(x)|. Centered probabilities x_i = p_i - 1/K encode the closed simplex including exact zeros and ones. An impossible realized outcome fails the recording.\",\n"
                 "  \"credit\":\"Each vector action receives the log probability of its realized outcome on the next call, including across byte boundaries and at source end. The byte total counts each contribution once. Generation is isolated.\",\n"
                 "  \"interval\":\"95%% paired complete-stream bootstrap, transformed endpoints for perplexity\",\n"
                 "  \"ideal\":{\"name\":\"Laplace's demon\",\"probability\":1,\"bitsPerByte\":0,\"bytePerplexity\":1},\n"
                 "  \"reference\":{\"zero\":\"random\",\"one\":\"oracle\","
                 "\"oracle\":\"mathematical perfect prediction\",\"clipped\":false},\n"
                 "  \"forecasts\":[\n", baseOf(oak->root), OAK_SEEDS, OAK_STEPS);
    for (size_t p = 0; p < BOOK_COUNT; p++) {
        BookCI b = estimates[p];
        double relative = (random - b.mean) / (random - reference);
        if (!isfinite(relative) || !isfinite(exp2(b.hi))) die("Invalid Text loss");
        fprintf(out, "    {\"policy\":\"%s\",\"bitsPerByte\":%.12g,\"bytePerplexity\":%.12g,"
                     "\"bitsPerByte95\":[%.12g,%.12g],\"bytePerplexity95\":[%.12g,%.12g],"
                     "\"fullStreamRelative\":%.12g}%s\n", textPolicies[p], b.mean, exp2(b.mean),
                     b.lo, b.hi, exp2(b.lo), exp2(b.hi), relative, p + 1u == BOOK_COUNT ? "" : ",");
    }
    if (fputs("  ]\n}\n", out) < 0 || ferror(out) || fclose(out)) die("Incomplete Text loss");
    if (isKind(path, S_IFREG) && !filesEq(path, tmp)) die("Text loss differs from recording");
    if (rename(tmp, path)) die("Cannot save Text loss");
    BookCI b = estimates[BOOK_OAK];
    printf("OaK online performance across all %u target bytes\n"
           "  %.6f bits/byte [%.6f, %.6f], byte perplexity %.6f [%.6f, %.6f]. Lower is better.\n"
           "  Laplace's demon represents perfect prediction, zero surprise and byte perplexity one.\n"
           "  Finite action precision and unpredictable continuations limit causal peers.\n%s\n",
           OAK_SEEDS * OAK_STEPS, b.mean, b.lo, b.hi, exp2(b.mean), exp2(b.lo), exp2(b.hi), path);
}

static Rec *historyBlock(const char *id) {
    if (strlen(id) != 40 || strspn(id,"0123456789abcdef") != 40) die("Invalid historical block identity");
    char path[PATH_MAX];
    snprintf(path,sizeof path,"%s/history/blocks/%s",BENCH,id);
    JV *meta = jFile(pf("%s/meta.json",path));
    Rec *r = readRecording(path,field(meta,"cacheFrom",JS)->s);
    jFree(meta);
    return r;
}

static double reportText(Rec *oak, bool store) {
    const char *env = "Text";
    const EBlk *target = rBlk(oak, env);
    if (!target ||
        target->s1 - target->s0 + 1 != OAK_SEEDS || !target->metrics || target->metrics->n != OAK_SEEDS)
        die("Missing Text block");
    JV *links = jFile(pf("%s/baselines.json", oak->root));
    JV *manifest = jFile(pf("%s/source/Sources/envs/text/manifest.json", oak->root));
    RCache cache = {0};
    char *json = NULL;
    size_t len = 0;
    FILE *out = open_memstream(&json, &len);
    if (!out) die("Cannot create text report");
    fprintf(out, "{\n  \"recording\":\"%s\",\"stepsPerSecond\":%s,\"seeds\":%u,\"bytesPerSeed\":%u,\n"
                 "  \"targets\":\"%s\",\"auxiliary\":\"%s\",\n"
                 "  \"interval\":\"95%% percentile bootstrap over paired complete streams\",\"resamples\":%u,\n"
                 "  \"forecasts\":[\n", baseOf(oak->root), oak->sps > 0 ? pf("%.3f", oak->sps) : "null", OAK_SEEDS, OAK_STEPS,
                 field(manifest,"targets",JS)->s, field(manifest,"auxiliary",JS)->s, OAK_BOOT);
    printf("\nText, %u independent lanes x %u target bytes, 64 works interleaved with continuing port logs. 95%% paired stream bootstrap.\n", OAK_SEEDS, OAK_STEPS);
    puts("Every replay policy forecasts and receives every full byte. Only Laplace's demon knows the deterministic generator. Lower bits/byte is better.");
    puts("CPU is thread time for initialization and the entire online lane per target byte, including scoring.");
    puts("Oracle is Laplace's demon. Previous uses causal previous-byte half-counts. Suffix backs off over up to 16 bytes. Short uses its first 3 orders plus order 0.");
    puts("Neural controls have an eight-byte context and learn from complete target bytes. Width follows the name.");
    puts("Isolated routes to separate byte32 weights by writer, including each following log. Additional learns one independent auxiliary byte after each target.");
    printf("%-12s %10s  %24s %12s %10s %12s %12s\n", "forecast", "bits/byte", "95% interval", "byte PPL", "CPU ns/B", "bytes/lane", "labels/lane");
    double loss[BOOK_COUNT][OAK_SEEDS], cpu[BOOK_COUNT][OAK_SEEDS];
    double shortBpb[OAK_SEEDS], ruleLoss[OAK_SEEDS], flipped[OAK_SEEDS], fair[OAK_SEEDS];
    BookCI bpb[BOOK_COUNT], cost[BOOK_COUNT];
    bool quality = true;
    size_t matched = 0;
    const char *digest = field(field(rSrc(oak), "envs", JO), env, JS)->s;
    Rec *measured = oak;
    while (jGet(measured->meta,"cacheFrom") && target->base + OAK_SEEDS < measured->lanes) {
        Rec *parent = historyBlock(field(measured->meta,"cacheFrom",JS)->s);
        if (parent->nBlk+1 != measured->nBlk || !rBlk(parent,env) || rBlk(parent,env)->base != target->base)
            die("Text measurement lineage mismatch");
        checkRetained(parent,measured,parent->nBlk);
        if (measured != oak) freeRec(measured);
        measured = parent;
    }
    for (size_t p = 0; p < BOOK_COUNT; p++) {
        const char *name = textPolicies[p];
        Rec *r = p == BOOK_OAK ? measured : rcGet(&cache, field(field(links, name, JO), env, JS)->s);
        const EBlk *b = rBlk(r, env);
        JV *time = field(r->meta, "laneCpuNs", JA);
        if (!b || !b->metrics || b->metrics->k != JA || b->metrics->n != OAK_SEEDS ||
            time->n != r->lanes || strcmp(r->pol, name) || r->steps != OAK_STEPS ||
            b->s0 != target->s0 || b->s1 != target->s1 || b->obs != target->obs || b->actions != target->actions ||
            b->box != target->box || strcmp(field(field(rSrc(r), "envs", JO), env, JS)->s, digest))
            die("Book control mismatch %s", name);
        uint32_t examples = OAK_STEPS * (1u + (p == BOOK_ADDITIONAL));
        uint32_t labels = examples * CHAR_BIT;
        for (size_t i = 0; i < OAK_SEEDS; i++) {
            size_t lane = b->base + i;
            JV *m = b->metrics->a[i], *ns = time->a[lane];
            uint32_t hash = natural(jGet(m, "stream"));
            if (r->health[lane] != UINT32_MAX || !isfinite(r->total[lane]) || ns->k != JD || !(ns->d > 0 && ns->d < 1e15) ||
                hash != natural(jGet(target->metrics->a[i], "stream")) || natural(jGet(m, "samples")) != OAK_STEPS ||
                natural(jGet(m, "examples")) != (p < BOOK_PREVIOUS ? 0u : examples) ||
                natural(jGet(m, "labels")) != (p < BOOK_PREVIOUS ? 0u : labels) ||
                (natural(jGet(m, "auxiliary")) != 0u) != (p == BOOK_ADDITIONAL))
                die("Invalid book measurements %s seed %u", name, r->seeds[lane]);
            const char *features[] = {"prose","logBytes","questions","swaps","ones","distance","localBitLoss"};
            for (size_t k = 0; k < sizeof features / sizeof *features; k++)
                if (field(m, features[k], JD)->d != field(target->metrics->a[i], features[k], JD)->d)
                    die("Text stream mismatch %s seed %u", name, r->seeds[lane]);
            if (natural(jGet(m, "prose")) + natural(jGet(m, "logBytes")) != OAK_STEPS)
                die("Incomplete prose and logs");
            for (size_t j = 0; j < i; j++) if (natural(jGet(b->metrics->a[j], "stream")) == hash) die("Duplicate text stream");
            loss[p][i] = -(double)r->total[lane] / OAK_STEPS;
            if (p == BOOK_ORACLE && r->total[lane] != 0.0f) die("Text ideal mismatch");
            cpu[p][i] = ns->d / OAK_STEPS;
            if (p == BOOK_SUFFIX) shortBpb[i] = field(m, "shortLoss", JD)->d / OAK_STEPS;
        }
        bpb[p] = bookInterval(loss[p], NULL);
        cost[p] = bookInterval(cpu[p], NULL);
        BookCI delta = bookInterval(loss[BOOK_OAK], loss[p]);
        BookCI timeDelta = bookInterval(cpu[BOOK_OAK], cpu[p]);
        if (p >= BOOK_PREVIOUS && delta.hi >= 0.0) quality = false;
        if (p >= BOOK_BYTE8 && p <= BOOK_BYTE128 && cost[p].mean <= cost[BOOK_OAK].mean &&
            (!matched || bpb[p].mean < bpb[matched].mean)) matched = p;
        printf("%-12s %10.6f  [%10.6f, %10.6f] %12.6g %10s %12u %12u\n",
               name, bpb[p].mean, bpb[p].lo, bpb[p].hi, exp2(bpb[p].mean),
               pf("%.1f", cost[p].mean), examples, p < BOOK_PREVIOUS ? 0u : labels);
        fprintf(out, "    {\"policy\":\"%s\",\"recording\":\"%s\",\"bytes\":%u,\"scoredBytes\":%u,\"supervisedBits\":%u,",
                name, baseOf(r->root), examples, OAK_STEPS, p < BOOK_PREVIOUS ? 0u : labels);
        if (p <= BOOK_PREVIOUS)
            fprintf(out, "\"transitionsPerByte\":%u,\"transitions\":%u,\"forecastCalls\":%u,", TEXT_FACTORS, OAK_STEPS*TEXT_FACTORS, OAK_STEPS*TEXT_FACTORS+1u);
        printBookCI(out, "bitsPerByte", bpb[p]); fputc(',', out);
        printBookCI(out, "oakMinusControlBpb", delta);
        fputc(',', out); printBookCI(out, "cpuNsPerTarget", cost[p]);
        fputc(',', out); printBookCI(out, "oakMinusControlNs", timeDelta);
        fprintf(out, "}%s\n", p + 1 == BOOK_COUNT ? "" : ",");
    }
    double prose = 0, logs = 0, questions = 0, correct = 0, swaps = 0, ones = 0, distance = 0, local = 0;
    for (size_t i = 0; i < OAK_SEEDS; i++) {
        JV *m = target->metrics->a[i];
        uint32_t count = natural(jGet(m, "questions"));
        if (!count) die("No rule questions");
        prose += natural(jGet(m, "prose")); logs += natural(jGet(m, "logBytes"));
        correct += 0.5 * natural(jGet(m, "correctTwice")); swaps += natural(jGet(m, "swaps"));
        ones += natural(jGet(m, "ones")); distance += natural(jGet(m, "distance"));
        questions += count; local += field(m, "localBitLoss", JD)->d;
        ruleLoss[i] = field(m, "bitLoss", JD)->d / count;
        flipped[i] = field(m, "flippedLoss", JD)->d / count;
        fair[i] = 1.0;
    }
    double normalized = (bpb[BOOK_RANDOM].mean - bpb[BOOK_OAK].mean) / (bpb[BOOK_RANDOM].mean - bpb[BOOK_ORACLE].mean);
    fprintf(out, "  ],\n  \"normalized\":%.9g,\"proseBytes\":%.0f,\"logBytes\":%.0f,"
                 "\"ruleBits\":%.0f,\"accuracy\":%.9g,\"swaps\":%.0f,\"ones\":%.0f,\"meanDelay\":%.9g,\"localBitsPerKey\":%.9g",
            normalized, prose, logs, questions, correct/questions, swaps, ones, distance/questions, local/questions);
    printf("Text full-stream reference scale %.6f (random 0, Laplace's demon 1). %.0f prose and %.0f log bytes.\n", normalized, prose, logs);
    printf("Rule-sensitive bits %.0f, accuracy %.3f%%, swap %.3f%%, ones %.3f%%, mean delay %.1f bytes, local %.6f bits/key.\n",
           questions, 100*correct/questions, 100*swaps/questions, 100*ones/questions, distance/questions, local/questions);
    puts("Online CPU includes all conditional forecasts. Private generation is verified and timed separately.");
    puts("Paired differences in bits/byte except CPU in ns per target and rules in bits/key");
    bookContrast(out, "Short", shortBpb, NULL);
    BookCI context = bookContrast(out, "Suffix minus short", loss[BOOK_SUFFIX], shortBpb);
    bookContrast(out, "OaK minus previous", loss[BOOK_OAK], loss[BOOK_PREVIOUS]);
    bookContrast(out, "OaK minus suffix", loss[BOOK_OAK], loss[BOOK_SUFFIX]);
    bookContrast(out, "OaK minus byte128", loss[BOOK_OAK], loss[BOOK_BYTE128]);
    bookContrast(out, "OaK minus additional", loss[BOOK_OAK], loss[BOOK_ADDITIONAL]);
    BookCI reuse = bookContrast(out, "Byte32 minus isolated", loss[BOOK_BYTE32], loss[BOOK_ISOLATED]);
    BookCI data = bookContrast(out, "Additional minus byte32", loss[BOOK_ADDITIONAL], loss[BOOK_BYTE32]);
    BookCI efficiency = bookContrast(out, "OaK minus additional CPU", cpu[BOOK_OAK], cpu[BOOK_ADDITIONAL]);
    bookContrast(out, "Rule loss", ruleLoss, NULL);
    bookContrast(out, "Flipped loss", flipped, NULL);
    BookCI rulesFair = bookContrast(out, "Rule loss minus fair", ruleLoss, fair);
    BookCI rulesFlip = bookContrast(out, "Rule loss minus flipped", ruleLoss, flipped);
    const char *budget = matched ? textPolicies[matched] : "none";
    printf("Best measured neural control at or below OaK's mean CPU budget on the same bytes: %s\n", budget);
    if (matched) bookContrast(out, "OaK minus budget match", loss[BOOK_OAK], loss[matched]);
    bool helpers = context.hi < 0 && reuse.hi < 0 && data.hi < 0;
    bool rulesPass = rulesFair.hi < 0 && rulesFlip.hi < 0;
    bool pass = quality && matched && efficiency.hi < 0 && rulesPass && helpers;
    const char *decision = pass ? "PILOT" : "HOLD";
    fprintf(out, ",\n  \"withinCpuBudget\":\"%s\",\"beatsAllControls\":%s,\"lowerCpuThanAdditional\":%s,"
                 "\"delayedRules\":%s,\"positiveControls\":%s,\"decision\":\"%s\"\n}\n",
            budget, quality ? "true" : "false", efficiency.hi < 0 ? "true" : "false",
            rulesPass ? "true" : "false", helpers ? "true" : "false", decision);
    printf("Pretraining prescreen %s. Require paired upper bounds below zero for OaK loss vs every supervised control,\n"
           "OaK CPU vs the extra-data net, rules vs fair and flipped, and positive context, weight sharing and extra-data gains.\n"
           "At least one same-data neural control must fit the CPU budget. These measures do not estimate frontier cost or a scaling factor.\n", decision);
    if (ferror(out) || fclose(out)) die("Text report failed");
    char result[PATH_MAX];
    snprintf(result, sizeof result, "%s/text-screen.json", oak->root);
    if (store) {
        const char *tmp = pf("%s.partial", result);
        writeAll(tmp, json, len);
        if (isKind(result, S_IFREG) && !filesEq(result, tmp)) die("Measurement report changed");
        if (rename(tmp, result)) die("Cannot save text report");
    } else {
        size_t bytes;
        char *saved = readAll(result, &bytes);
        if (len != bytes || memcmp(json, saved, len)) die("Text report differs from recording");
        free(saved);
    }
    printf("%s\n", result);
    writeTextLoss(oak, bpb);
    if (measured != oak) freeRec(measured);
    free(json); jFree(links); jFree(manifest); rcFree(&cache);
    return bpb[BOOK_OAK].mean;
}

typedef struct { double lo, hi; bool guard, ident; } Verdict;
static void reportWork(const Rec *r) {
    JV *times = field(r->meta, "laneCpuNs", JA);
    if (times->n != r->lanes) die("Missing lane CPU times");
    double ns = 0;
    uint32_t dead = 0;
    for (uint32_t i = 0; i < r->lanes; i++) {
        if (times->a[i]->k != JD || !(times->a[i]->d > 0.0)) die("Invalid lane CPU time");
        ns += times->a[i]->d;
        dead += r->health[i] != UINT32_MAX;
    }
    double steps = (double)r->steps * r->lanes, wall = steps / r->sps;
    printf("%.12s: dead lanes %u of %u   %s steps/s   %.1f s   %.1f lane CPU ns/step   %.2f average busy lane threads\n",
        baseOf(r->root), dead, r->lanes, fmtCommas(r->sps), wall, ns / steps, ns / (1e9 * wall));
}

static Verdict reportGate(const Rec *c, const BSet *rb, const BSet *pb, const BSet *ob, const Rec *best) {
    size_t ne = c->nBlk, totD = 0u; const char *hB[] = {"env","oak","random","oracle","score","ppo","win>ppo","best","d","win>best","guard p","rho","mdr"}, *hN[] = {"env","oak","random","oracle","score","ppo","win>ppo","mdr"};
    Tab tab; tabInit(&tab, ne, best ? 13u : 8u); double **dG = xcal(ne, sizeof *dG), **wG = xcal(ne, sizeof *wG), *pv = xcal(ne, sizeof *pv), *wb = xcal(ne, sizeof *wb); size_t *gS = xcal(ne, sizeof *gS);
    for (size_t e = 0u; e < ne; e++) {
        const EBlk *b = &c->blks[e]; size_t n = b->s1 - b->s0 + 1u; const double *oak = c->score + b->base;
        const Rec *rr = rb->c.e[rb->idx[e]].r, *pr = pb->c.e[pb->idx[e]].r, *orR = ob->c.e[ob->idx[e]].r;
        const double *rnd = rr->score + rBlk(rr, b->id)->base, *ppo = pr->score + rBlk(pr, b->id)->base, *ora = orR->score + rBlk(orR, b->id)->base;
        double mO = meanA(oak, n), mR = meanA(rnd, n), mOr = meanA(ora, n);
        tabSet(&tab, e, 0u, b->id); tabSet(&tab, e, 1u, fmtVal(mO)); tabSet(&tab, e, 2u, fmtVal(mR)); tabSet(&tab, e, 3u, fmtVal(mOr)); tabSet(&tab, e, 4u, fmtVal((mO - mR) / (mOr - mR))); tabSet(&tab, e, 5u, fmtVal(meanA(ppo, n))); tabSet(&tab, e, 6u, fmtVal(winsA(oak, ppo, n)));
        if (best) {
            const double *ref = best->score + rBlk(best, b->id)->base; double sc = scaleA(ref, n), *df = xmal(n * sizeof(double)); dG[e] = xmal(n * sizeof(double)); wG[e] = xmal(n * sizeof(double));
            for (size_t i = 0u; i < n; i++) { df[i] = oak[i] - ref[i]; dG[e][i] = df[i] / sc; wG[e][i] = df[i] > 0.0 ? 1.0 : df[i] == 0.0 ? 0.5 : 0.0; }
            gS[e] = n; totD += n; double p = wilcoxonLess(df, n), rh = rhoOf(oak, ref, n), w = winsA(oak, ref, n); pv[e] = p; wb[e] = w; free(df);
            tabSet(&tab, e, 7u, fmtVal(meanA(ref, n))); tabSet(&tab, e, 8u, fmtVal(iqmA(dG[e], n))); tabSet(&tab, e, 9u, fmtVal(w)); tabSet(&tab, e, 10u, fmtVal(p)); tabSet(&tab, e, 11u, fmtVal(rh)); tabSet(&tab, e, 12u, fmtVal(mdrOf(rh, ne, n)));
        } else tabSet(&tab, e, 7u, fmtVal(mdrOf(0.0, ne, n)));
    }
    tabPrint(best ? hB : hN, &tab); reportWork(c);
    Verdict v = {0};
    if (best) {
        double *allD = xmal(totD * sizeof *allD), plo = 0.0, phi = 0.0; for (size_t e = 0u, pos = 0u; e < ne; e++) { memcpy(allD + pos, dG[e], gS[e] * sizeof(double)); pos += gS[e]; }
        double suite = iqmA(allD, totD); free(allD); bootCI((const double *const *)dG, gS, ne, true, &v.lo, &v.hi); bootCI((const double *const *)wG, gS, ne, false, &plo, &phi);
        bool *rej = xcal(ne, 1u); holm(pv, ne, rej); char *fd = NULL; size_t fl = 0u; FILE *fm = open_memstream(&fd, &fl);
        for (size_t e = 0u; e < ne; e++) if (rej[e]) { if (v.guard) fputs(", ", fm); fputs(c->blks[e].id, fm); v.guard = true; } fclose(fm);
        v.ident = true; for (size_t e = 0u; e < ne && v.ident; e++) for (uint32_t s = c->blks[e].s0; s <= c->blks[e].s1; s++) { int cl = rLane(c, c->blks[e].id, s), bl = rLane(best, c->blks[e].id, s); if (cl < 0 || bl < 0 || c->hash[cl] != best->hash[bl]) { v.ident = false; break; } }
        printf("suite IQM d: %+.4f  95%% CI [%+.4f, %+.4f]   P(improve): %.3f [%.3f, %.3f]\nregression guard (Holm %g): %s%s\nreward streams: %s\n", suite, v.lo, v.hi, meanA(wb, ne), plo, phi, OAK_ALPHA, v.guard ? "fired on " : "silent", v.guard ? fd : "", v.ident ? "identical" : "different");
        free(fd); free(rej);
    }
    fflush(stdout); for (size_t e = 0u; e < ne; e++) { free(dG[e]); free(wG[e]); } free(dG); free(wG); free(gS); free(pv); free(wb); return v;
}

static Rec *tryRun(const char *engIn, const char *rootIn, uint32_t f, uint32_t cnt, const char *tree) {
    char eng[PATH_MAX], root[PATH_MAX]; snprintf(eng, sizeof eng, "%s", engIn); snprintf(root, sizeof root, "%s", rootIn);
    if (recDone(root)) { printf("already tried: %.9s (seeds %u..%u)\n", baseOf(root), f, f + cnt - 1u); fflush(stdout); }
    else { rmRf(root); char st[PATH_MAX]; if (tree) { snprintf(st, sizeof st, "%s.source", root); snapTree(st, tree); } pid_t pd[64]; size_t np = quietPause(pd); char *av[] = { "caffeinate","-i",eng,"try","oak",pf("%u", OAK_STEPS),pf("%u", f),pf("%u", cnt),root,NULL }; int rc = runProc(av, REPO, NULL, 0, false); quietResume(pd, np); if (rc) die("try failed"); if (tree) { if (rename(st, pf("%s/source", root))) die("rename"); keepEng(eng, root); } }
    return loadRec(root);
}
typedef struct { char *env, *cat; double c, r, b, p, d; bool same; } TRow;
static int cmpTR(const void *a, const void *b) { const TRow *x = a, *y = b; int c = strcmp(x->cat, y->cat); return c ? c : strcmp(x->env, y->env); }
typedef struct { char ver[32]; bool closer; size_t w, l; } TSum;
static TSum cmpTries(const EMeta *mt, size_t ne, const Rec *best, Rec *const *cs, size_t nc, Rec *const *rs) {
    for (size_t part = 0; part < nc; part++) {
        uint32_t last = part ? OAK_TIEBREAK - 1u : 0u;
        const Rec *pair[] = {cs[part], rs[part]};
        for (size_t side = 0; side < 2; side++) {
            const Rec *r = pair[side];
            if (r == best) continue;
            if (r->steps != OAK_STEPS || r->nBlk != ne || strcmp(r->pol, "oak")) die("Incomplete try %s", r->root);
            for (size_t e = 0; e < ne; e++) {
                const EBlk *b = r->blks + e;
                if (strcmp(mt[e].id, b->id) || b->s0 != mt[e].s0 + part || b->s1 != mt[e].s0 + last ||
                    b->obs != mt[e].obs || b->actions != mt[e].actions || b->box != mt[e].box)
                    die("Try schedule mismatch %s", mt[e].id);
            }
        }
    }
    JV *lk = jFile(pf("%s/baselines.json", best->root)); RCache rc = {0}; TRow *tr = xcal(ne, sizeof *tr);
    for (size_t e = 0u; e < ne; e++) {
        const char *env = mt[e].id, *cat = mt[e].cat;
        Rec *rr = rcGet(&rc, jGet(jGet(lk, "random"), env)->s), *orR = rcGet(&rc, jGet(jGet(lk, "oracle"), env)->s), *pr = rcGet(&rc, jGet(jGet(lk, "ppo"), env)->s);
        const EBlk *rb = rBlk(rr, env), *ob = rBlk(orR, env); double lo = meanA(rr->score + rb->base, rb->s1 - rb->s0 + 1u), den = meanA(orR->score + ob->base, ob->s1 - ob->s0 + 1u) - lo, sc = 0, sr = 0, sb = 0, sp = 0; size_t nk = 0u; bool same = true;
        for (size_t part = 0; part < nc; part++) {
            const Rec *c = cs[part], *r = rs[part];
            const EBlk *b = c->blks + e;
            for (uint32_t s = b->s0; s <= b->s1; s++, nk++) {
                uint32_t i = b->base + (s - b->s0), j = r->blks[e].base + (s - r->blks[e].s0);
                if (c->health[i] != UINT32_MAX || r->health[j] != UINT32_MAX || !isfinite(c->score[i]) || !isfinite(r->score[j]))
                    die("Unhealthy try %s seed %u", env, s);
                same &= c->hash[i] == r->hash[j];
                sc += (c->score[i] - lo) / den;
                sr += (r->score[j] - lo) / den;
                sb += (best->score[best->blks[e].base + nk] - lo) / den;
                sp += (pr->score[rLane(pr, env, s)] - lo) / den;
            }
        }
        tr[e] = (TRow){ xdup(env), xdup(cat), sc / (double)nk, sr / (double)nk, sb / (double)nk, sp / (double)nk, same ? 0.0 : (sc - sr) / (double)nk, same };
    }
    jFree(lk); rcFree(&rc); qsort(tr, ne, sizeof *tr, cmpTR);
    const char *h1[] = {"env","category","oak","ref","recorded","ppo","d"}, *h2[] = {"group","n","oak","ref","recorded","ppo","wins","losses","p better","p worse"};
    Tab t1; tabInit(&t1, ne, 7u); for (size_t e = 0u; e < ne; e++) { tabSet(&t1, e, 0u, tr[e].env); tabSet(&t1, e, 1u, tr[e].cat); tabSet(&t1, e, 2u, fmtVal(tr[e].c)); tabSet(&t1, e, 3u, fmtVal(tr[e].r)); tabSet(&t1, e, 4u, fmtVal(tr[e].b)); tabSet(&t1, e, 5u, fmtVal(tr[e].p)); tabSet(&t1, e, 6u, tr[e].same ? "=" : fmtVal(tr[e].d)); } tabPrint(h1, &t1);
    SV cats = {0}; for (size_t e = 0u; e < ne; e++) { bool seen = false; for (size_t i = 0u; i < cats.n; i++) if (!strcmp(cats.v[i], tr[e].cat)) seen = true; if (!seen) svAdd(&cats, xdup(tr[e].cat)); }
    svSort(&cats); size_t ng = 1u + cats.n, sw = 0u, sl = 0u; double *pB = xcal(ng, sizeof *pB), *pW = xcal(ng, sizeof *pW); Tab t2; tabInit(&t2, ng, 10u);
    for (size_t g = 0u; g < ng; g++) {
        const char *gn = g ? cats.v[g - 1u] : "suite"; size_t cnt = 0u, w = 0u, l = 0u; double sc = 0, sr = 0, sb = 0, sp = 0;
        for (size_t e = 0u; e < ne; e++) if (!g || !strcmp(tr[e].cat, gn)) { cnt++; sc += tr[e].c; sr += tr[e].r; sb += tr[e].b; sp += tr[e].p; if (tr[e].d > 0.0) w++; else if (tr[e].d < 0.0) l++; }
        pB[g] = signTail(w, l); pW[g] = signTail(l, w); if (!g) { sw = w; sl = l; }
        tabSet(&t2, g, 0u, gn); tabSet(&t2, g, 1u, pf("%zu", cnt)); tabSet(&t2, g, 2u, fmtVal(sc / (double)cnt)); tabSet(&t2, g, 3u, fmtVal(sr / (double)cnt)); tabSet(&t2, g, 4u, fmtVal(sb / (double)cnt)); tabSet(&t2, g, 5u, fmtVal(sp / (double)cnt)); tabSet(&t2, g, 6u, pf("%zu", w)); tabSet(&t2, g, 7u, pf("%zu", l)); tabSet(&t2, g, 8u, fmtVal(pB[g])); tabSet(&t2, g, 9u, fmtVal(pW[g]));
    }
    putchar('\n'); tabPrint(h2, &t2); svFree(&cats);
    double *cv = xmal(ne * sizeof(double)), *rv = xmal(ne * sizeof(double)), cS[3], rS[3]; size_t cB = 0u, cA = 0u, rB = 0u, rA = 0u; bool allS = true;
    for (size_t e = 0u; e < ne; e++) { cv[e] = tr[e].c; rv[e] = tr[e].r; if (tr[e].c < 0.0) cB++; if (tr[e].c > tr[e].p) cA++; if (tr[e].r < 0.0) rB++; if (tr[e].r > tr[e].p) rA++; if (!tr[e].same) allS = false; }
    cS[0] = meanA(cv, ne); cS[1] = iqmA(cv, ne); qsort(cv, ne, sizeof(double), cmpD); cS[2] = qSorted(cv, ne, 0.5); rS[0] = meanA(rv, ne); rS[1] = iqmA(rv, ne); qsort(rv, ne, sizeof(double), cmpD); rS[2] = qSorted(rv, ne, 0.5); free(cv); free(rv);
    printf("oak: mean %+.4f  IQM %+.4f  median %+.4f  below Random %zu  above PPO %zu\nref: mean %+.4f  IQM %+.4f  median %+.4f  below Random %zu  above PPO %zu\n", cS[0], cS[1], cS[2], cB, cA, rS[0], rS[1], rS[2], rB, rA);
    for (size_t i = 0; i < nc; i++) reportWork(cs[i]);
    fflush(stdout); bool *rW = xcal(ng, 1u), *rB2 = xcal(ng, 1u), aW = false, aB = false; holm(pW, ng, rW); holm(pB, ng, rB2); for (size_t g = 0u; g < ng; g++) { if (rW[g]) aW = true; if (rB2[g]) aB = true; }
    free(rW); free(rB2); free(pB); free(pW); for (size_t e = 0u; e < ne; e++) { free(tr[e].env); free(tr[e].cat); } free(tr);
    TSum ts = { .closer = cS[0] > rS[0] && cS[1] > rS[1] && cS[2] > rS[2], .w = sw, .l = sl }; strcpy(ts.ver, allS ? "IDENTICAL" : aW ? "WORSE" : aB ? "BETTER" : "NO SIGNAL"); return ts;
}
static void attemptTry(const char *eng, const char *tree, const EMeta *mt, size_t ne, const Rec *best, char out[256]) {
    mkdirP(pf("%s/tries", BENCH)); char key[65], ch[64] = {0}, lbl[64], cp[PATH_MAX], ver[64]; shaFile(eng, key); key[40] = '\0'; snprintf(cp, sizeof cp, "%s/tries/champion-%s", BENCH, baseOf(best->root));
    Rec *cand = tryRun(eng, pf("%s/tries/%s", BENCH, key), 0u, 1u, tree), *refO = NULL; const Rec *ref = best;
    if (isKind(cp, S_IFREG)) { char *t = readLine(cp); snprintf(ch, sizeof ch, "%s", t); free(t); ref = refO = loadRec(pf("%s/tries/%s", BENCH, ch)); snprintf(lbl, sizeof lbl, "champion %.9s", ch); } else snprintf(lbl, sizeof lbl, "reference %.9s", baseOf(best->root));
    Rec *cA[2] = { cand, NULL }, *rA[2] = { (Rec *)ref, (Rec *)best }; TSum s = cmpTries(mt, ne, best, cA, 1u, rA); snprintf(ver, sizeof ver, "%s", s.ver);
    if (!strcmp(s.ver, "NO SIGNAL") && s.closer) {
        printf("\ntie-break: mean, IQM and median all improved; adding seeds 1..%u of every block\n", OAK_TIEBREAK - 1u); fflush(stdout);
        Rec *w = tryRun(eng, pf("%s/tries/%s+1+%u", BENCH, key, OAK_TIEBREAK - 1u), 1u, OAK_TIEBREAK - 1u, NULL), *rw = NULL;
        if (ch[0]) { rA[1] = rw = tryRun(pf("%s/tries/%s/oak", BENCH, ch), pf("%s/tries/%s+1+%u", BENCH, ch, OAK_TIEBREAK - 1u), 1u, OAK_TIEBREAK - 1u, NULL); }
        cA[1] = w; s = cmpTries(mt, ne, best, cA, 2u, rA); snprintf(ver, sizeof ver, "%s on %u seeds", s.ver, OAK_TIEBREAK); freeRec(w); freeRec(rw);
    }
    if (!strncmp(ver, "IDENTICAL", 9u) || !strncmp(ver, "BETTER", 6u)) { const char *l = pf("%s\n", key); writeAll(cp, l, strlen(l)); }
    freeRec(cand); freeRec(refO); snprintf(out, 256u, "%s: try %.9s against %s; suite %zu wins, %zu losses", ver, key, lbl, s.w, s.l);
}

typedef struct { char nm[128]; size_t n; } TFunc;
static int cmpTF(const void *a, const void *b) { size_t x = ((const TFunc *)a)->n, y = ((const TFunc *)b)->n; return y > x ? 1 : y < x ? -1 : 0; }
static void addCnt(TFunc *a, size_t *n, size_t cap, const char *nm, size_t v) { size_t i = 0u; while (i < *n && strcmp(a[i].nm, nm)) i++; if (i < *n) a[i].n += v; else if (*n < cap) { snprintf(a[*n].nm, sizeof a[*n].nm, "%s", nm); a[(*n)++].n = v; } }
static const char *xmlAttr(const char *s, const char *e, const char *k, size_t *len) { size_t kl = strlen(k); for (const char *p = s; p < e; p++) if ((size_t)(e - p) > kl + 2u && !memcmp(p, k, kl) && p[kl] == '=' && (p[kl + 1u] == '"' || p[kl + 1u] == '\'') && (p == s || p[-1] == ' ' || p[-1] == '\t')) { const char *v = p + kl + 2u, *q = memchr(v, p[kl + 1u], (size_t)(e - v)); if (q) { *len = (size_t)(q - v); return v; } } return NULL; }
static uint32_t xmlId(const char *s, const char *e, bool *hi, bool *hr, uint32_t *rf) { size_t l = 0u; const char *a = xmlAttr(s, e, "id", &l), *b = xmlAttr(s, e, "ref", &l); *hi = a != NULL; *hr = b != NULL; *rf = b ? (uint32_t)strtoul(b, NULL, 10) : 0u; return a ? (uint32_t)strtoul(a, NULL, 10) : 0u; }
static void traceEng(const char *eng) {
    char rt[PATH_MAX], rp[PATH_MAX], *xml = NULL, *nmo = NULL; snprintf(rt, sizeof rt, "%s/probe-trace", BENCH); snprintf(rp, sizeof rp, "%s/trace.trace", BENCH); rmRf(rt); rmRf(rp); pid_t pd[64]; size_t np = quietPause(pd), ns = 0u, cs = 0u, rows = 0u, nf = 0u, np2 = 0u;
    char *xa[] = { "xcrun","xctrace","record","--template","Time Profiler","--time-limit",pf("%us", OAK_TRACE_SEC),"--output",rp,"--target-stdout","/dev/null","--launch","--",(char *)eng,"record","oak",pf("%u", OAK_PROBE_STEPS),rt,NULL };
    int rc = runProc(xa, REPO, NULL, 0, true); quietResume(pd, np); rmRf(rt); if ((rc && rc != 54) || !isKind(rp, S_IFDIR)) { rmRf(rp); die("xctrace failed"); }
    char *ea[] = { "xcrun","xctrace","export","--input",rp,"--xpath","/trace-toc/run[@number=\"1\"]/data/table[@schema=\"time-profile\"]",NULL }, *na[] = { "nm","-n",(char *)eng,NULL }; rc = runProc(ea, REPO, &xml, 1, true); rmRf(rp); if (rc) die("xctrace export");
    typedef struct { uint64_t a; char nm[96]; } Sym; Sym *syms = NULL; if (!runProc(na, REPO, &nmo, 1, false)) { for (char *p = nmo, *nl; *p; p = nl ? nl + 1 : p + strlen(p)) { nl = strchr(p, '\n'); char kd = 0, nm[96] = {0}; uint64_t a = 0u; if (nl) *nl = '\0'; if (sscanf(p, "%llx %c %95s", &a, &kd, nm) == 3 && (kd == 't' || kd == 'T')) { if (ns == cs) syms = xrea(syms, (cs = cs ? cs * 2u : 512u) * sizeof *syms); syms[ns].a = a; snprintf(syms[ns++].nm, 96u, "%s", nm); } } free(nmo); }
    enum { IDMAX = 1u << 21 }; typedef struct { char nm[96]; uint64_t addr; uint32_t bin, cnt; } Fr; Fr *fr = xcal(IDMAX, sizeof *fr); uint32_t *bt = xcal(IDMAX, sizeof *bt), curFr = 0u, curBt = 0u, rowBt = 0u; uint64_t *bLd = xcal(IDMAX, sizeof *bLd); uint8_t *bOak = xcal(IDMAX, 1u); bool inBt = false, inRow = false;
    for (const char *p = xml; (p = strchr(p, '<')) != NULL; p++) {
        const char *gt = strchr(p, '>'); if (!gt) break; bool hi = false, hr = false; uint32_t rf = 0u; size_t nl = 0u, al = 0u;
        if (!strncmp(p, "<row>", 5) || !strncmp(p, "<row ", 5)) { inRow = true; rowBt = 0u; }
        else if (!strncmp(p, "</row>", 6)) { if (inRow && rowBt && rowBt < IDMAX && bt[rowBt] && bt[rowBt] < IDMAX) { fr[bt[rowBt]].cnt++; rows++; } inRow = false; rowBt = 0u; }
        else if (!strncmp(p, "</backtrace>", 12) || !strncmp(p, "</tagged-backtrace>", 19)) { inBt = false; curBt = 0u; } else if (!strncmp(p, "</frame>", 8)) curFr = 0u;
        else if (!strncmp(p, "<binary ", 8)) { uint32_t id = xmlId(p, gt, &hi, &hr, &rf); if (hi && id < IDMAX) { const char *nm = xmlAttr(p, gt, "name", &nl), *la = xmlAttr(p, gt, "load-addr", &al); if (nm && nl == 3u && !memcmp(nm, "oak", 3)) bOak[id] = 1u; if (la) bLd[id] = strtoull(la, NULL, 16); } if (curFr && (hi || hr)) fr[curFr].bin = hi ? id : rf; }
        else if (!strncmp(p, "<frame ", 7)) { uint32_t id = xmlId(p, gt, &hi, &hr, &rf), fid = hi ? id : rf; if (hi && id < IDMAX) { const char *nm = xmlAttr(p, gt, "name", &nl), *ad = xmlAttr(p, gt, "addr", &al); if (nm) { if (nl >= 95u) nl = 95u; memcpy(fr[id].nm, nm, nl); fr[id].nm[nl] = '\0'; } else strcpy(fr[id].nm, "?"); if (ad) fr[id].addr = strtoull(ad, NULL, 16); if (gt[-1] != '/') curFr = id; } if (inBt && curBt < IDMAX && !bt[curBt] && fid < IDMAX) bt[curBt] = fid; }
        else if (!strncmp(p, "<backtrace ", 11) || !strncmp(p, "<tagged-backtrace ", 18)) { uint32_t id = xmlId(p, gt, &hi, &hr, &rf), bid = hi ? id : hr ? rf : 0u; if (hi && id < IDMAX) { curBt = id; inBt = (gt[-1] != '/'); } if (inRow && !rowBt && bid < IDMAX) rowBt = bid; }
        p = gt;
    }
    TFunc *fs = xcal(2048u, sizeof *fs), *pl = xcal(4096u, sizeof *pl);
    for (size_t i = 1u; i < IDMAX; i++) if (fr[i].cnt) { addCnt(fs, &nf, 2048u, fr[i].nm, fr[i].cnt); uint32_t b = fr[i].bin; if (b < IDMAX && bOak[b] && bLd[b] && ns) { uint64_t st = (0x100000000ULL + fr[i].addr - bLd[b]) & ~3ULL; size_t lo = 0u, hi2 = ns; while (lo + 1u < hi2) { size_t md = (lo + hi2) / 2u; if (syms[md].a <= st) lo = md; else hi2 = md; } addCnt(pl, &np2, 4096u, pf("%s+0x%llx", syms[lo].nm, (unsigned long long)(st - syms[lo].a)), fr[i].cnt); } }
    qsort(fs, nf, sizeof *fs, cmpTF); qsort(pl, np2, sizeof *pl, cmpTF); printf("%zu samples\n", rows);
    for (size_t i = 0u; i < nf && i < 20u; i++) printf("  %6.2f%%  %6zu  %s\n", rows ? 100.0 * (double)fs[i].n / (double)rows : 0.0, fs[i].n, fs[i].nm);
    for (size_t i = 0u; i < np2 && i < 35u; i++) printf("  %6.2f%%  %6zu  %s\n", rows ? 100.0 * (double)pl[i].n / (double)rows : 0.0, pl[i].n, pl[i].nm);
    fflush(stdout); free(fs); free(pl); free(fr); free(bt); free(bLd); free(bOak); free(syms); free(xml);
}

static EMeta *readCatalog(const char *tree, const char *eng, size_t *size) {
    char *av[] = {(char *)eng,"envs",NULL}, *raw = NULL;
    if (runProc(av, REPO, &raw, 1, false)) die("oak envs");
    JV *catalog = jParse(raw);
    free(raw);
    if (catalog->k != JA || !catalog->n) die("Empty catalog");
    *size = catalog->n;
    EMeta *ms = xcal(*size, sizeof *ms);
    for (size_t i = 0; i < *size; i++) {
        JV *r = catalog->a[i];
        ms[i] = (EMeta){xdup(field(r, "envId", JS)->s), xdup(field(r, "category", JS)->s), natural(jGet(r, "seedStart")),
                        natural(jGet(r, "seedEnd")), natural(jGet(r, "obs")), natural(jGet(r, "actions")), natural(jGet(r, "box")), {0}};
    }
    jFree(catalog);
    envDigests(tree, ms, *size);
    return ms;
}

static EMeta *currentCatalog(Rec *recording) {
    char engine[PATH_MAX]; size_t n;
    refEngine(recording, engine);
    EMeta *ms = readCatalog(REPO, engine, &n);
    checkFleet(recording, ms, n);
    return ms;
}

static void runHistory(const char *tree, Rec *ref, char out[256]);
static void runInference(const char *tree, Rec *ref, char out[256]);
static void ensureInference(const char *tree, const char *engine, Rec *oak);

static void checkLinks(Rec *archive, const JV *links);
static void checkControls(Rec *target, const EMeta *ms, const char *tree, const JV *links);

static char *suiteId(const char *best) {
    const char *path = pf("%s/suite-%s", BENCH, best);
    char *id = isKind(path, S_IFREG) ? readLine(path) : xdup(best);
    if (strlen(id) != 40 || strspn(id, "0123456789abcdef") != 40) die("Invalid suite recording");
    return id;
}

static void selectSuite(const Rec *best, const Rec *target) {
    if (target->nBlk <= best->nBlk) return;
    const char *temp = pf("%s/suite", ACTIVE), *id = baseOf(target->root);
    writeAll(temp, pf("%s\n", id), strlen(id) + 1u);
    if (rename(temp, pf("%s/suite-%s", BENCH, baseOf(best->root)))) die("Cannot select suite recording");
    printf("Local suite: %s (%zu environments). Protected best: %s\n", id, target->nBlk, baseOf(best->root));
}

static void execJob(const char *treeIn, const char *verb, char out[256]) {
    char tree[PATH_MAX], bp[PATH_MAX], bestId[64], eng[PATH_MAX], td[65], tid[65]; snprintf(tree, sizeof tree, "%s", treeIn);
    snprintf(bp, sizeof bp, "%s/best", REPO);
    if (!isKind(bp, S_IFREG)) die("No recorded best"); char *bt = readLine(bp); if (!bt[0]) { free(bt); die("No recorded best"); } snprintf(bestId, sizeof bestId, "%s", bt); free(bt);
    Rec *ref = loadRec(pf("%s/%s", BENCH, bestId));
    if (!strcmp(verb, "history") || !strcmp(verb, "inference")) {
        if (!strcmp(verb, "history")) runHistory(tree, ref, out);
        else runInference(tree, ref, out);
        freeRec(ref);
        return;
    }
    bool preview = !strcmp(verb, "preview");
    bool judged = !preview && strcmp(verb, "adopt") != 0;
    buildTree(tree, false, (BuildFlags){0}, NULL); snprintf(eng, sizeof eng, "%s/.build/oak", tree);
    const char *te[] = { "Sources","fleet.c" }; digestEntries(tree, te, isKind(pf("%s/fleet.c", tree), S_IFREG) ? 2u : 1u, td);
    size_t ne;
    EMeta *ms = readCatalog(tree, eng, &ne);
    size_t textBlock = ne;
    for (size_t i = 0; i < ne; i++) if (!strcmp(ms[i].id, "Text")) textBlock = i;
    if (textBlock < ne) verifyCorpus(tree);
    const char *key = preview ? pf("preview/%s/%zu",td,ne) : pf("%s/%zu", td, ne); shaHex(key, strlen(key), tid); tid[40] = '\0';
    printf("Catalog: %zu environments, %zu lanes. Protected best: %s (%zu environments).\n", ne, ne * OAK_SEEDS, bestId, ref->nBlk);
    if (!strcmp(verb, "trace")) { traceEng(eng); snprintf(out, 256u, "trace: sampled %u s", OAK_TRACE_SEC); goto done; }
    char oth[PATH_MAX]; refEngine(ref, oth);
    if (!strcmp(verb, "try")) {
        char *id = suiteId(bestId);
        Rec *target = !strcmp(id,bestId) ? ref : loadRec(pf("%s/%s",BENCH,id));
        if (target->nBlk != ne) die("Need a verified full recording of all %zu environments. Queue ./fleet history <recording>", ne);
        checkFleet(target, ms, ne);
        JV *links = jFile(pf("%s/baselines.json", target->root));
        if (target != ref) {
            char source[PATH_MAX];
            snprintf(source, sizeof source, "%s/source", target->root);
            checkExpansion(ref, oth, source, ms, ne);
            checkSharedRewards(ref, target);
            checkLinks(ref, links);
        }
        checkControls(target, ms, tree, links);
        jFree(links);
        printf("Try reference: %s (%zu environments)\n", id, ne);
        attemptTry(eng, tree, ms, ne, target, out);
        if (target != ref) freeRec(target);
        free(id);
        goto done;
    }
    if (judged && (ne < ref->nBlk || (ne != ref->nBlk && strcmp(verb,"probe"))))
        die("Protected schedule differs from the catalog. Use ./fleet adopt before promotion");
    if (judged) checkFleet(ref, ms, ref->nBlk);
    if (!judged) checkExpansion(ref, oth, tree, ms, ne);
    if (filesEq(eng, oth)) { if (!strcmp(verb, "probe")) { snprintf(out, 256u, "probe: binary identical to recorded %.9s", bestId); goto done; } die("REJECT: binary identical to recorded %.9s; nothing to judge", bestId); }
    double ratio = 0;
    if (preview) {
        printf("Local preview %s. Complete schedule. No speed comparison, promotion or publication.\n",tid);
        fflush(stdout);
    } else {
        ratio = speedStage(eng, oth, ref, ne * OAK_SEEDS);
        if (!strcmp(verb, "probe")) { snprintf(out, 256u, "probe: %.4fx aggregate throughput, %zu environments against recorded %.9s (%zu)", ratio, ne, bestId, ref->nBlk); goto done; }
        if (ratio < 1.0) die("%s: paired throughput %.6fx against recorded %.9s; best stays %s", judged ? "REJECT" : "REFUSE", ratio, bestId, bestId);
    }
    JV *pinned = judged ? NULL : jFile(pf("%s/baselines.json", ref->root));
    size_t common = judged ? 0 : ref->nBlk;
    BSet rb = ensureBase("random", ms, ne, eng, tree, pinned, common);
    BSet pb = ensureBase("ppo", ms, ne, eng, tree, pinned, common);
    BSet ob = ensureBase("oracle", ms, ne, eng, tree, pinned, common);
    BSet controls[BOOK_COUNT];
    if (textBlock < ne) for (size_t p = BOOK_PREVIOUS; p < BOOK_COUNT; p++)
        controls[p] = ensureBase(textPolicies[p], ms + textBlock, 1u, eng, tree, pinned, textBlock < common);
    jFree(pinned);
    char cr[PATH_MAX], pd[65], bk[65]; snprintf(cr, sizeof cr, "%s/%s", BENCH, tid); const char *pe[] = { "Sources" }; digestEntries(tree, pe, 1u, pd);
    if (!strcmp(tid, bestId)) die("Candidate aliases the recorded best");
    Rec *cand = recDone(cr) ? loadRec(cr) : recordRun(eng, "oak", cr, ms, ne, pd, tree, NULL, 0u, NULL);
    if (!filesEq(pf("%s/oak", cr), eng) || strcmp(field(rSrc(cand), "policyDigest", JS)->s, pd) ||
        !filesEq(pf("%s/source/fleet.c", cr), pf("%s/fleet.c", tree))) die("Candidate does not match the queued snapshot");
    checkFleet(cand, ms, ne);
    if (!judged) checkSharedRewards(ref, cand);
    shaFile(eng, bk); bk[40] = '\0'; const char *trd = pf("%s/tries/%s", BENCH, bk);
    if (recDone(trd)) { Rec *att = loadRec(trd); size_t nd = 0u; for (size_t i = 0u; i < att->nBlk; i++) { int al = rLane(att, att->blks[i].id, att->blks[i].s0), cl = rLane(cand, att->blks[i].id, att->blks[i].s0); if (al < 0 || cl < 0 || att->hash[al] != cand->hash[cl]) nd++; } freeRec(att); if (nd) die("ERROR: try differs from fleet on %zu envs", nd); }
    EMeta *ord = xmal(ne * sizeof *ord); memcpy(ord, ms, ne * sizeof *ord); qsort(ord, ne, sizeof *ord, cmpEM); const char *pN[3] = { "oracle","ppo","random" }; const BSet *pS[3] = { &ob,&pb,&rb };
    char links[PATH_MAX], staging[PATH_MAX];
    snprintf(links, sizeof links, "%s/baselines.json", cr);
    snprintf(staging, sizeof staging, "%s.partial", links);
    FILE *bf = fopen(staging, "wb"); if (!bf) die("Cannot write baseline links"); fputs("{\n", bf);
    for (int pi = 0; pi < 3; pi++) { fprintf(bf, " \"%s\": {\n", pN[pi]); for (size_t k = 0u; k < ne; k++) { size_t ix = 0u; while (strcmp(ms[ix].id, ord[k].id)) ix++; fprintf(bf, "  \"%s\": \"%s\"%s\n", ord[k].id, pS[pi]->c.e[pS[pi]->idx[ix]].nm, k + 1u < ne ? "," : ""); } fprintf(bf, " }%s\n", pi < 2 || textBlock < ne ? "," : ""); }
    if (textBlock < ne) for (size_t p = BOOK_PREVIOUS; p < BOOK_COUNT; p++) {
        BSet *set = &controls[p];
        fprintf(bf, " \"%s\": {\"Text\": \"%s\"}%s\n", textPolicies[p], set->c.e[set->idx[0]].nm, p + 1 < BOOK_COUNT ? "," : "");
        rcFree(&set->c);
        free(set->idx);
    }
    fputs("}\n", bf); if (ferror(bf) || fclose(bf)) die("Cannot finish baseline links"); free(ord);
    if (isKind(links, S_IFREG) && !filesEq(links, staging)) die("Candidate baseline links changed");
    if (rename(staging, links)) die("Cannot store baseline links");
    Verdict v = reportGate(cand, &rb, &pb, &ob, judged ? ref : NULL);
    if (textBlock < ne) {
        reportText(cand, true);
        ensureInference(tree, eng, cand);
    }
    if (preview) {
        char *current = readLine(bp);
        if (strcmp(current, bestId)) die("Best changed during local preview");
        free(current);
        selectSuite(ref, cand);
        snprintf(out,256u,"PREVIEW: %s, %.3f recorded steps/s. Unpaired, no promotion. Best stays %s",tid,cand->sps,bestId);
        rcFree(&rb.c); free(rb.idx); rcFree(&pb.c); free(pb.idx); rcFree(&ob.c); free(ob.idx); freeRec(cand);
        goto done;
    }
    double recorded = cand->sps; bool atMark = recorded >= ref->sps;
    bool promote = atMark && (judged ? ((v.ident || (v.lo >= -OAK_MARGIN && !v.guard)) &&
        ((v.lo > 0.0 && !v.guard && ratio >= 1.0) || ratio >= 1.0 + OAK_MARGIN)) : ratio >= 1.0);
    printf("Steps/s: %.3f recorded against %.3f, paired %s %.6fx\n", recorded, ref->sps,
           judged ? "speed" : "aggregate throughput across schedules", ratio);
    fflush(stdout); rcFree(&rb.c); free(rb.idx); rcFree(&pb.c); free(pb.idx); rcFree(&ob.c); free(ob.idx); freeRec(cand);
    if (isKind(pf("%s/cancel", ACTIVE), 0)) die("CANCELLED: best stays %s", bestId);
    if (promote) {
        char *current = readLine(bp);
        if (strcmp(current, bestId)) die("Best changed during recording");
        free(current);
        const char *l = pf("%s\n", tid);
        snprintf(staging, sizeof staging, "%s/best", ACTIVE);
        writeAll(staging, l, strlen(l));
        if (rename(staging, bp)) die("Cannot replace best");
        snprintf(out, 256u, "%s: %s", judged ? "PROMOTE" : "ADOPT", tid);
    }
    else if (!atMark) die("REJECT: recorded %s steps/s, below the best's %s; best stays %s", fmtCommas(recorded), fmtCommas(ref->sps), bestId);
    else die("REJECT: best stays %s", bestId);
done:
    for (size_t i = 0u; i < ne; i++) { free(ms[i].id); free(ms[i].cat); } free(ms); freeRec(ref);
}

static bool isTiming(const char *v) { return !strcmp(v, "probe") || !strcmp(v, "trace") || !strcmp(v, "try"); }
static void listJobs(SV *o) { SV raw = {0}; listExt(pf("%s/.build/queue", REPO), NULL, NULL, &raw); for (size_t i = 0u; i < raw.n; i++) { const char *jp = pf("%s/.build/queue/%s", REPO, raw.v[i]); if (isKind(pf("%s/job.json", jp), S_IFREG)) svAdd(o, xdup(jp)); } svFree(&raw); }
static bool pendingJob(bool timing, char out[PATH_MAX]) { SV js = {0}; listJobs(&js); bool ok = false; for (size_t i = 0u; i < js.n && !ok; i++) if (!isKind(pf("%s/started", js.v[i]), 0)) { JV *j = jFile(pf("%s/job.json", js.v[i])); if (isTiming(jGet(j, "verb")->s) == timing) { snprintf(out, PATH_MAX, "%s", js.v[i]); ok = true; } jFree(j); } svFree(&js); return ok; }
static void runJob(const char *dirIn) {
    char dir[PATH_MAX], verb[32], ts[32], pa[PATH_MAX], ver[256] = {0}; snprintf(dir, sizeof dir, "%s", dirIn);
    JV *j = jFile(pf("%s/job.json", dir)); snprintf(verb, sizeof verb, "%s", jGet(j, "verb")->s); jFree(j); stampNow(ts); writeAll(pf("%s/started", dir), pf("%s\n", ts), strlen(ts) + 1u);
    int ph = HAS_ACTIVE, pij = IN_JOB; if (ph) strcpy(pa, ACTIVE); strcpy(ACTIVE, dir); HAS_ACTIVE = 1; fflush(stdout); fflush(stderr);
    int so = dup(1), se = dup(2), fd = open(pf("%s/log", dir), O_WRONLY | O_CREAT | O_APPEND, 0644); dup2(fd, 1); dup2(fd, 2); close(fd); printf("%s %s %s\n", ts, verb, baseOf(dir)); fflush(stdout);
    jmp_buf pj; memcpy(pj, JJMP, sizeof pj); IN_JOB = 1; if (!setjmp(JJMP)) { if (isKind(pf("%s/cancel", dir), 0)) die("CANCELLED"); execJob(pf("%s/tree", dir), verb, ver); } else snprintf(ver, sizeof ver, "%s", JMSG);
    IN_JOB = pij; memcpy(JJMP, pj, sizeof JJMP); stampNow(ts); printf("%s %s\n", ts, ver); fflush(stdout); fflush(stderr);
    dup2(so, 1); dup2(se, 2); close(so); close(se); HAS_ACTIVE = ph; if (ph) strcpy(ACTIVE, pa); unlink(pf("%s/pid", dir)); writeAll(pf("%s/verdict", dir), pf("%s\n", ver), strlen(ver) + 1u);
    FILE *vf = fopen(pf("%s/verdicts.log", BENCH), "a"); if (vf) { fprintf(vf, "%s %s %s: %s\n", ts, verb, baseOf(dir), ver); fclose(vf); }
    char *sc = NULL; size_t sl = 0u; FILE *sm = open_memstream(&sc, &sl); fputs("display notification \"", sm); for (const char *s = pf("%.240s", ver); *s; s++) { if (*s == '"' || *s == '\\') fputc('\\', sm); fputc(*s == '\n' ? ' ' : *s, sm); } fprintf(sm, "\" with title \"OaK %s\"", verb); fclose(sm);
    char *oa[] = { "osascript","-e",sc,NULL }; runProc(oa, NULL, NULL, 0, true); free(sc); rmRf(pf("%s/tree", dir));
}
static void cmdServe(void) {
    if (getpriority(PRIO_PROCESS, 0) > 0) { puts("refusing reduced priority"); return; }
    mkdirP(BENCH); int fd = open(pf("%s/runner.lock", BENCH), O_WRONLY | O_CREAT, 0644); if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB)) return;
    setvbuf(stdout, NULL, _IOLBF, 0u); SV js = {0}; listJobs(&js);
    for (size_t i = 0u; i < js.n; i++) {
        char sp[PATH_MAX], pp[PATH_MAX]; snprintf(sp, sizeof sp, "%s/started", js.v[i]); snprintf(pp, sizeof pp, "%s/pid", js.v[i]);
        if (isKind(sp, 0) && !isKind(pf("%s/verdict", js.v[i]), 0)) { if (isKind(pp, S_IFREG)) { char *t = readLine(pp); pid_t orp = (pid_t)atol(t); free(t); PInfo *pi = NULL; size_t np = listPs(&pi); for (size_t k = 0u; k < np; k++) if (pi[k].pid == orp && !strcmp(pi[k].name, "oak")) kill(orp, SIGKILL); free(pi); unlink(pp); } unlink(sp); }
    }
    svFree(&js); for (char job[PATH_MAX]; ; ) { if (pendingJob(true, job) || pendingJob(false, job)) { runJob(job); continue; } flock(fd, LOCK_UN); if ((!pendingJob(true, job) && !pendingJob(false, job)) || flock(fd, LOCK_EX | LOCK_NB)) { close(fd); return; } }
}
static bool wakeRunner(const char *self) { if (getpriority(PRIO_PROCESS, 0) > 0) return false; mkdirP(BENCH); int lfd = open(pf("%s/runner.log", BENCH), O_WRONLY | O_CREAT | O_APPEND, 0644); char *av[] = { (char *)self,"serve",NULL }; spawnProc(av, REPO, -2, lfd, lfd, true, false); close(lfd); return true; }
static void onSig(int s) { (void)s; GOT_INT = 1; }
static void followJob(const char *dir, const char *self) {
    signal(SIGINT, onSig); off_t off = 0; double chk = monoSec();
    for (;;) {
        if (GOT_INT) { writeAll(pf("%s/cancel", dir), "", 0u); printf("\ncancelling %s\n", baseOf(dir)); return; }
        bool done = isKind(pf("%s/verdict", dir), 0); FILE *f = fopen(pf("%s/log", dir), "rb");
        if (f) { fseeko(f, off, SEEK_SET); char b[4096]; size_t n; while ((n = fread(b, 1u, sizeof b, f))) { fwrite(b, 1u, n, stdout); off += (off_t)n; } fflush(stdout); fclose(f); }
        if (done) return;
        if (monoSec() - chk > 10.0) { chk = monoSec(); int fd = open(pf("%s/runner.lock", BENCH), O_WRONLY | O_CREAT, 0644); if (fd >= 0) { if (!flock(fd, LOCK_EX | LOCK_NB)) { flock(fd, LOCK_UN); close(fd); wakeRunner(self); } else close(fd); } }
        usleep(25000);
    }
}

static const char *const CT[8] = {"control","navigation","memory","decision","prediction","world","games","puzzles"};
typedef struct { const char *date, *era, *col; double sps, overall, axes[8]; } RadarStep;
typedef struct { double r, g, b; } Rgb;
typedef struct {
    CTFontRef title, era, row, axis, sub, small, micro, pill, monoHero, monoRow, monoSmall;
} RadarFonts;
typedef struct {
    int seg, eraA, eraB;
    double u, prog, yOak, yPpo, yRnd, eraMix, ghostA[64];
} RadarFrameState;
static double clampD(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
static double smoothD(double u) { u = clampD(u, 0.0, 1.0); return u * u * (3.0 - 2.0 * u); }
static double easeCubic(double u) { u = clampD(u, 0.0, 1.0); return u < 0.5 ? 4.0 * u * u * u : 1.0 - pow(-2.0 * u + 2.0, 3.0) * 0.5; }
static double lerpD(double a, double b, double t) { return a + (b - a) * t; }
static Rgb hexRgb(const char *h) {
    unsigned v = 0u;
    if (*h == '#') h++;
    sscanf(h, "%x", &v);
    return (Rgb){ ((v >> 16) & 255u) / 255.0, ((v >> 8) & 255u) / 255.0, (v & 255u) / 255.0 };
}
static void fmtClock(double sec, char *out, size_t n) {
    if (sec >= 86400.0) { double d = sec / 86400.0; snprintf(out, n, d >= 10.0 ? "%.0f days / fleet" : "%.1f days / fleet", d); }
    else if (sec >= 3600.0) snprintf(out, n, "%.1f hrs / fleet", sec / 3600.0);
    else if (sec >= 60.0) snprintf(out, n, "%.1f min / fleet", sec / 60.0);
    else snprintf(out, n, "%.0f s / fleet", sec);
}
static double spsXPos(double t, double x0, double x1, int maxT) { return x0 + (t / (double)maxT) * (x1 - x0); }
static double spsYPos(double sps, double y0, double y1, double loLog, double hiLog) {
    double lv = clampD(log10(sps > 1.0 ? sps : 1.0), loLog, hiLog);
    return y1 - ((lv - loLog) / (hiLog - loLog)) * (y1 - y0);
}
static CTFontRef makeRadarFont(const char *name, double sz) {
    CFStringRef s = CFStringCreateWithCString(NULL, name, kCFStringEncodingUTF8);
    CTFontRef f = CTFontCreateWithName(s, (CGFloat)sz, NULL);
    CFRelease(s);
    return f;
}
static RadarFonts loadRadarFonts(void) {
    return (RadarFonts){
        .title = makeRadarFont("HelveticaNeue-Bold", 23.0),
        .era = makeRadarFont("HelveticaNeue-Bold", 18.0),
        .row = makeRadarFont("HelveticaNeue-Medium", 12.8),
        .axis = makeRadarFont("HelveticaNeue-Medium", 12.6),
        .sub = makeRadarFont("HelveticaNeue", 11.4),
        .small = makeRadarFont("HelveticaNeue-Medium", 10.6),
        .micro = makeRadarFont("HelveticaNeue-Bold", 9.6),
        .pill = makeRadarFont("HelveticaNeue-Bold", 10.2),
        .monoHero = makeRadarFont("Menlo-Bold", 18.5),
        .monoRow = makeRadarFont("Menlo-Bold", 12.5),
        .monoSmall = makeRadarFont("Menlo-Regular", 10.8),
    };
}
static void freeRadarFonts(RadarFonts *f) {
    CFRelease(f->title); CFRelease(f->era); CFRelease(f->row); CFRelease(f->axis);
    CFRelease(f->sub); CFRelease(f->small); CFRelease(f->micro); CFRelease(f->pill);
    CFRelease(f->monoHero); CFRelease(f->monoRow); CFRelease(f->monoSmall);
}
static void setRgb(CGContextRef ctx, Rgb c, double a, bool stroke) {
    if (stroke) CGContextSetRGBStrokeColor(ctx, c.r, c.g, c.b, a);
    else CGContextSetRGBFillColor(ctx, c.r, c.g, c.b, a);
}
static double drawRadarText(CGContextRef ctx, CGColorSpaceRef cs, CTFontRef font, double x, double y, int align, Rgb c, double a, const char *fmt, ...) {
    char buf[256];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    CFStringRef str = CFStringCreateWithCString(NULL, buf, kCFStringEncodingUTF8);
    CGFloat comps[4] = { c.r, c.g, c.b, a };
    CGColorRef col = CGColorCreate(cs, comps);
    const void *keys[2] = { kCTFontAttributeName, kCTForegroundColorAttributeName };
    const void *vals[2] = { font, col };
    CFDictionaryRef attrs = CFDictionaryCreate(NULL, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFAttributedStringRef as = CFAttributedStringCreate(NULL, str, attrs);
    CTLineRef line = CTLineCreateWithAttributedString(as);
    double w = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    double dx = align == 0 ? x : align == 1 ? x - w * 0.5 : x - w;
    CGContextSetTextMatrix(ctx, CGAffineTransformMakeScale(1.0, -1.0));
    CGContextSetTextPosition(ctx, dx, y);
    CTLineDraw(line, ctx);
    CFRelease(line); CFRelease(as); CFRelease(attrs); CGColorRelease(col); CFRelease(str);
    return w;
}
static void addRoundRect(CGContextRef ctx, double x, double y, double w, double h, double r) {
    if (r > w * 0.5) r = w * 0.5;
    if (r > h * 0.5) r = h * 0.5;
    CGMutablePathRef p = CGPathCreateMutable();
    CGPathMoveToPoint(p, NULL, x + r, y);
    CGPathAddLineToPoint(p, NULL, x + w - r, y);
    CGPathAddArcToPoint(p, NULL, x + w, y, x + w, y + r, r);
    CGPathAddLineToPoint(p, NULL, x + w, y + h - r);
    CGPathAddArcToPoint(p, NULL, x + w, y + h, x + w - r, y + h, r);
    CGPathAddLineToPoint(p, NULL, x + r, y + h);
    CGPathAddArcToPoint(p, NULL, x, y + h, x, y + h - r, r);
    CGPathAddLineToPoint(p, NULL, x, y + r);
    CGPathAddArcToPoint(p, NULL, x, y, x + r, y, r);
    CGPathCloseSubpath(p);
    CGContextAddPath(ctx, p);
    CGPathRelease(p);
}
static void addRadarPoly(CGContextRef ctx, const double axes[8], double cx, double cy, double R, double lo, double sp, const double ang[8]) {
    for (int i = 0; i < 8; i++) {
        double rd = R * clampD((axes[i] - lo) / sp, 0.0, 1.06);
        double px = cx + rd * cos(ang[i]), py = cy + rd * sin(ang[i]);
        if (i == 0) CGContextMoveToPoint(ctx, px, py); else CGContextAddLineToPoint(ctx, px, py);
    }
    CGContextClosePath(ctx);
}
static void radarTargetYs(double ov, double ppoAll, double *yOak, double *yPpo, double *yRnd) {
    double r0 = 136.0, g = 33.0;
    int rk = ov > ppoAll ? 2 : ov > 0.0 ? 1 : 0;
    *yPpo = r0 + (rk < 2 ? 1 : 2) * g;
    *yRnd = r0 + (rk == 0 ? 2 : 3) * g;
    *yOak = r0 + (rk == 0 ? 3 : rk == 1 ? 2 : 1) * g;
}
static void drawRadarFrame(CGContextRef ctx, CGColorSpaceRef cs, const RadarFonts *F, const RadarStep *M, int nM,
                           const size_t ac[9], const double axPpo[8], double ppoAll, double ppoSps, const char *best,
                           const RadarFrameState *S) {
    const double W = 960.0, H = 520.0;
    const Rgb ink = hexRgb("#0f172a"), body = hexRgb("#1e293b"), muted = hexRgb("#64748b"), faint = hexRgb("#94a3b8");
    const Rgb grid = hexRgb("#dce3ed"), spoke = hexRgb("#e5ebf3"), cardBg = hexRgb("#f8fafc"), cardBd = hexRgb("#e2e8f0");
    const Rgb oakC = hexRgb("#5548b4"), oakHi = hexRgb("#6d5ce7"), ppoC = hexRgb("#5ca3cb"), rndC = hexRgb("#ea7b4c"), oraC = hexRgb("#3fa363");
    const Rgb trackBg = hexRgb("#e9eef5"), white = {1.0, 1.0, 1.0};

    const RadarStep *sa = &M[S->seg], *sb = &M[S->seg + 1];
    double axes[8], ov = lerpD(sa->overall, sb->overall, S->u);
    for (int i = 0; i < 8; i++) axes[i] = lerpD(sa->axes[i], sb->axes[i], S->u);
    double sps = pow(10.0, lerpD(log10(sa->sps), log10(sb->sps), S->u));
    double tPos = (double)S->seg + S->u;
    Rgb colA = hexRgb(M[S->eraA].col), colB = hexRgb(M[S->eraB].col);
    Rgb curCol = { lerpD(colA.r, colB.r, S->eraMix), lerpD(colA.g, colB.g, S->eraMix), lerpD(colA.b, colB.b, S->eraMix) };

    CGContextSaveGState(ctx);
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0.0, 0.0, W, H));

    double cx = 256.0, cy = 274.0, R = 152.0, lo = -0.25, sp = 1.25, ang[8];
    for (int i = 0; i < 8; i++) ang[i] = -OAK_PI / 2.0 + 2.0 * OAK_PI * i / 8.0;

    {
        CGFloat locs[2] = { 0.0, 1.0 };
        CGFloat cols[8] = { oakC.r, oakC.g, oakC.b, 0.045, oakC.r, oakC.g, oakC.b, 0.0 };
        CGGradientRef gr = CGGradientCreateWithColorComponents(cs, cols, locs, 2);
        CGContextDrawRadialGradient(ctx, gr, CGPointMake(cx, cy), 0.0, CGPointMake(cx, cy), R * 1.28, 0);
        CGGradientRelease(gr);
    }

    drawRadarText(ctx, cs, F->title, 32.0, 38.0, 0, ink, 1.0, "OaK Evolution");
    drawRadarText(ctx, cs, F->sub, 32.0, 56.5, 0, muted, 1.0, "%zu environments \xc2\xb7 32 seeds \xc2\xb7 1M steps \xc2\xb7 Random = 0, Oracle = 1 \xc2\xb7 best %.7s", ac[8], best);

    for (int i = 1; i <= 3; i++) {
        double rr = R * (0.25 * i - lo) / sp;
        CGContextSaveGState(ctx);
        CGFloat dash[2] = { 2.0, 4.0 };
        CGContextSetLineDash(ctx, 0.0, dash, 2);
        CGContextSetLineWidth(ctx, 1.0);
        setRgb(ctx, grid, 1.0, true);
        CGContextAddArc(ctx, cx, cy, rr, 0.0, 2.0 * OAK_PI, 0);
        CGContextStrokePath(ctx);
        CGContextRestoreGState(ctx);
    }

    CGContextSaveGState(ctx);
    CGContextSetLineWidth(ctx, 1.0);
    setRgb(ctx, spoke, 1.0, true);
    for (int i = 0; i < 8; i++) {
        CGContextMoveToPoint(ctx, cx, cy);
        CGContextAddLineToPoint(ctx, cx + R * cos(ang[i]), cy + R * sin(ang[i]));
    }
    CGContextStrokePath(ctx);
    CGContextRestoreGState(ctx);

    {
        CGContextSaveGState(ctx);
        CGFloat d0[2] = { 3.5, 4.0 };
        CGContextSetLineDash(ctx, 0.0, d0, 2);
        CGContextSetLineWidth(ctx, 1.7);
        setRgb(ctx, rndC, 0.9, true);
        CGContextAddArc(ctx, cx, cy, R * (-lo) / sp, 0.0, 2.0 * OAK_PI, 0);
        CGContextStrokePath(ctx);
        CGFloat d1[2] = { 7.0, 5.0 };
        CGContextSetLineDash(ctx, 0.0, d1, 2);
        CGContextSetLineWidth(ctx, 1.8);
        setRgb(ctx, oraC, 0.9, true);
        CGContextAddArc(ctx, cx, cy, R * (1.0 - lo) / sp, 0.0, 2.0 * OAK_PI, 0);
        CGContextStrokePath(ctx);
        CGContextRestoreGState(ctx);
    }

    for (int m = 0; m < nM - 1; m++) {
        double ga = S->ghostA[m];
        if (ga <= 0.002) continue;
        Rgb mc = hexRgb(M[m].col);
        CGContextSaveGState(ctx);
        CGContextSetLineWidth(ctx, 1.2);
        CGContextSetLineJoin(ctx, kCGLineJoinRound);
        setRgb(ctx, mc, 0.24 * ga, true);
        addRadarPoly(ctx, M[m].axes, cx, cy, R, lo, sp, ang);
        CGContextStrokePath(ctx);
        CGContextRestoreGState(ctx);
    }

    CGContextSaveGState(ctx);
    CGContextSetLineJoin(ctx, kCGLineJoinRound);
    addRadarPoly(ctx, axPpo, cx, cy, R, lo, sp, ang);
    setRgb(ctx, ppoC, 0.07, false);
    CGContextFillPath(ctx);
    addRadarPoly(ctx, axPpo, cx, cy, R, lo, sp, ang);
    setRgb(ctx, ppoC, 0.92, true);
    CGContextSetLineWidth(ctx, 2.0);
    CGContextStrokePath(ctx);
    setRgb(ctx, ppoC, 1.0, false);
    for (int i = 0; i < 8; i++) {
        double rd = R * clampD((axPpo[i] - lo) / sp, 0.0, 1.06);
        double px = cx + rd * cos(ang[i]), py = cy + rd * sin(ang[i]);
        CGContextFillRect(ctx, CGRectMake(px - 2.4, py - 2.4, 4.8, 4.8));
    }
    CGContextRestoreGState(ctx);

    CGContextSaveGState(ctx);
    addRadarPoly(ctx, axes, cx, cy, R, lo, sp, ang);
    CGContextClip(ctx);
    {
        CGFloat locs[2] = { 0.0, 1.0 };
        CGFloat cols[8] = { oakHi.r, oakHi.g, oakHi.b, 0.06, oakC.r, oakC.g, oakC.b, 0.22 };
        CGGradientRef gr = CGGradientCreateWithColorComponents(cs, cols, locs, 2);
        CGContextDrawRadialGradient(ctx, gr, CGPointMake(cx, cy), 0.0, CGPointMake(cx, cy), R * 1.05, kCGGradientDrawsAfterEndLocation);
        CGGradientRelease(gr);
    }
    CGContextRestoreGState(ctx);

    CGContextSaveGState(ctx);
    CGFloat glowC[4] = { oakC.r, oakC.g, oakC.b, 0.30 };
    CGColorRef glow = CGColorCreate(cs, glowC);
    CGContextSetShadowWithColor(ctx, CGSizeMake(0.0, 0.0), 6.0, glow);
    CGContextSetLineWidth(ctx, 2.8);
    CGContextSetLineJoin(ctx, kCGLineJoinRound);
    setRgb(ctx, oakC, 1.0, true);
    addRadarPoly(ctx, axes, cx, cy, R, lo, sp, ang);
    CGContextStrokePath(ctx);
    CGColorRelease(glow);
    CGContextRestoreGState(ctx);

    for (int i = 0; i < 8; i++) {
        double rd = R * clampD((axes[i] - lo) / sp, 0.0, 1.06);
        double px = cx + rd * cos(ang[i]), py = cy + rd * sin(ang[i]);
        setRgb(ctx, oakC, 0.20, false);
        CGContextAddArc(ctx, px, py, 6.4, 0.0, 2.0 * OAK_PI, 0);
        CGContextFillPath(ctx);
        setRgb(ctx, oakC, 1.0, false);
        CGContextAddArc(ctx, px, py, 4.0, 0.0, 2.0 * OAK_PI, 0);
        CGContextFillPath(ctx);
        setRgb(ctx, white, 1.0, true);
        CGContextSetLineWidth(ctx, 1.4);
        CGContextAddArc(ctx, px, py, 4.0, 0.0, 2.0 * OAK_PI, 0);
        CGContextStrokePath(ctx);
    }

    {
        double la = -18.0 * OAK_PI / 180.0, lc = cos(la), ls = sin(la);
        double rr[3] = { R * (-lo) / sp + 6.5, R * (0.5 - lo) / sp, R * (1.0 - lo) / sp + 6.5 };
        const char *lb[3] = { "0", "0.5", "1" };
        Rgb lc3[3] = { rndC, muted, oraC };
        CTFontRef lf[3] = { F->micro, F->small, F->micro };
        for (int i = 0; i < 3; i++) {
            double tx = cx + rr[i] * lc, ty = cy + rr[i] * ls + 3.0;
            double pw = i == 1 ? 22.0 : 12.0;
            addRoundRect(ctx, tx - (i == 1 ? pw * 0.5 : 3.0), ty - 9.5, pw, 12.5, 4.0);
            setRgb(ctx, white, 0.88, false);
            CGContextFillPath(ctx);
            drawRadarText(ctx, cs, lf[i], tx, ty, i == 1 ? 1 : 0, lc3[i], 1.0, "%s", lb[i]);
        }
    }

    for (int i = 0; i < 8; i++) {
        double c = cos(ang[i]), s = sin(ang[i]), dist = R + (fabs(c) < 0.2 ? 23.0 : 21.0);
        double lx = cx + dist * c, ly = cy + dist * s + (s < -0.5 ? -8.0 : s > 0.5 ? 6.0 : -2.0);
        int al = c > 0.35 ? 0 : c < -0.35 ? 2 : 1;
        drawRadarText(ctx, cs, F->axis, lx, ly, al, body, 1.0, "%s", CT[i]);
        drawRadarText(ctx, cs, F->small, lx, ly + 13.5, al, muted, 0.88, "n = %zu", ac[i]);
    }

    {
        double ly = 500.0;
        setRgb(ctx, oakC, 1.0, false); CGContextAddArc(ctx, 104.0, ly - 3.5, 4.0, 0.0, 2.0 * OAK_PI, 0); CGContextFillPath(ctx);
        drawRadarText(ctx, cs, F->small, 113.0, ly, 0, ink, 1.0, "OaK");
        setRgb(ctx, ppoC, 1.0, false); CGContextFillRect(ctx, CGRectMake(164.0, ly - 7.0, 7.0, 7.0));
        drawRadarText(ctx, cs, F->small, 176.0, ly, 0, muted, 1.0, "PPO");
        CGContextSaveGState(ctx);
        CGFloat d0[2] = { 3.0, 3.0 }; CGContextSetLineDash(ctx, 0.0, d0, 2); CGContextSetLineWidth(ctx, 2.0);
        setRgb(ctx, rndC, 1.0, true); CGContextMoveToPoint(ctx, 224.0, ly - 3.5); CGContextAddLineToPoint(ctx, 242.0, ly - 3.5); CGContextStrokePath(ctx);
        drawRadarText(ctx, cs, F->small, 248.0, ly, 0, muted, 1.0, "Random (0)");
        CGFloat d1[2] = { 5.0, 3.0 }; CGContextSetLineDash(ctx, 0.0, d1, 2);
        setRgb(ctx, oraC, 1.0, true); CGContextMoveToPoint(ctx, 330.0, ly - 3.5); CGContextAddLineToPoint(ctx, 348.0, ly - 3.5); CGContextStrokePath(ctx);
        drawRadarText(ctx, cs, F->small, 354.0, ly, 0, muted, 1.0, "Oracle (1)");
        CGContextRestoreGState(ctx);
    }

    double cardX = 516.0, cardY = 24.0, cardW = 416.0, cardH = 472.0;
    CGContextSaveGState(ctx);
    CGFloat shC[4] = { 0.06, 0.09, 0.16, 0.05 };
    CGColorRef sh = CGColorCreate(cs, shC);
    CGContextSetShadowWithColor(ctx, CGSizeMake(0.0, -3.0), 12.0, sh);
    addRoundRect(ctx, cardX, cardY, cardW, cardH, 14.0);
    setRgb(ctx, cardBg, 1.0, false);
    CGContextFillPath(ctx);
    CGColorRelease(sh);
    CGContextRestoreGState(ctx);
    addRoundRect(ctx, cardX, cardY, cardW, cardH, 14.0);
    setRgb(ctx, cardBd, 1.0, true);
    CGContextSetLineWidth(ctx, 1.0);
    CGContextStrokePath(ctx);

    double px0 = cardX + 22.0, px1 = cardX + cardW - 22.0;

    {
        double dy = 56.0;
        setRgb(ctx, curCol, 0.18, false); CGContextAddArc(ctx, px0 + 6.0, dy - 5.5, 9.5, 0.0, 2.0 * OAK_PI, 0); CGContextFillPath(ctx);
        setRgb(ctx, curCol, 1.0, false); CGContextAddArc(ctx, px0 + 6.0, dy - 5.5, 5.0, 0.0, 2.0 * OAK_PI, 0); CGContextFillPath(ctx);
        double a0 = S->eraA == S->eraB ? 1.0 : 1.0 - S->eraMix;
        double a1 = S->eraA == S->eraB ? 0.0 : S->eraMix;
        if (a0 > 0.002) {
            bool isBest = !strcmp(M[S->eraA].date, "Current best");
            drawRadarText(ctx, cs, F->era, px0 + 20.0, dy, 0, ink, a0, "%s", M[S->eraA].era);
            if (isBest) {
                addRoundRect(ctx, px1 - 84.0, dy - 14.5, 84.0, 20.0, 10.0);
                setRgb(ctx, curCol, 0.12 * a0, false); CGContextFillPath(ctx);
                drawRadarText(ctx, cs, F->pill, px1 - 42.0, dy - 1.0, 1, curCol, a0, "Current best");
                drawRadarText(ctx, cs, F->sub, px0 + 20.0, dy + 19.0, 0, muted, a0, "best %.7s", best);
            } else {
                drawRadarText(ctx, cs, F->sub, px0 + 20.0, dy + 19.0, 0, muted, a0, "%s", M[S->eraA].date);
            }
        }
        if (a1 > 0.002) {
            bool isBest = !strcmp(M[S->eraB].date, "Current best");
            drawRadarText(ctx, cs, F->era, px0 + 20.0, dy, 0, ink, a1, "%s", M[S->eraB].era);
            if (isBest) {
                addRoundRect(ctx, px1 - 84.0, dy - 14.5, 84.0, 20.0, 10.0);
                setRgb(ctx, curCol, 0.12 * a1, false); CGContextFillPath(ctx);
                drawRadarText(ctx, cs, F->pill, px1 - 42.0, dy - 1.0, 1, curCol, a1, "Current best");
                drawRadarText(ctx, cs, F->sub, px0 + 20.0, dy + 19.0, 0, muted, a1, "best %.7s", best);
            } else {
                drawRadarText(ctx, cs, F->sub, px0 + 20.0, dy + 19.0, 0, muted, a1, "%s", M[S->eraB].date);
            }
        }
    }

    setRgb(ctx, cardBd, 1.0, true); CGContextSetLineWidth(ctx, 1.0);
    CGContextMoveToPoint(ctx, px0, 92.0); CGContextAddLineToPoint(ctx, px1, 92.0); CGContextStrokePath(ctx);
    drawRadarText(ctx, cs, F->micro, px0, 112.0, 0, muted, 1.0, "OVERALL RANKING \xc2\xb7 %zu ENVS", ac[8]);

    double trkX = px0 + 92.0, trkW = 224.0, zeroX = trkX + trkW * (0.25 / 1.25);
    double rowY0 = 136.0, rowGap = 33.0;
    for (int j = 0; j < 4; j++) {
        addRoundRect(ctx, trkX, rowY0 + j * rowGap - 9.5, trkW, 11.0, 5.5);
        setRgb(ctx, trackBg, 1.0, false); CGContextFillPath(ctx);
    }

    int rk = ov > ppoAll ? 2 : ov > 0.0 ? 1 : 0;
    int rPpo = rk < 2 ? 2 : 3, rRnd = rk == 0 ? 3 : 4, rOak = rk == 0 ? 4 : rk == 1 ? 3 : 2;

    drawRadarText(ctx, cs, F->row, px0, rowY0, 0, oraC, 1.0, "1. Oracle");
    addRoundRect(ctx, zeroX, rowY0 - 9.5, trkX + trkW - zeroX, 11.0, 5.5);
    setRgb(ctx, oraC, 0.90, false); CGContextFillPath(ctx);
    drawRadarText(ctx, cs, F->monoRow, px1, rowY0, 2, body, 1.0, "1.000");

    {
        double ppoW = trkX + trkW * clampD((ppoAll + 0.25) / 1.25, 0.0, 1.0) - zeroX;
        drawRadarText(ctx, cs, F->row, px0, S->yPpo, 0, ppoC, 1.0, "%d. PPO", rPpo);
        addRoundRect(ctx, zeroX, S->yPpo - 9.5, ppoW, 11.0, 5.5);
        setRgb(ctx, ppoC, 0.90, false); CGContextFillPath(ctx);
        drawRadarText(ctx, cs, F->monoRow, px1, S->yPpo, 2, body, 1.0, "%.3f", ppoAll);
    }
    {
        drawRadarText(ctx, cs, F->row, px0, S->yRnd, 0, rndC, 1.0, "%d. Random", rRnd);
        addRoundRect(ctx, zeroX - 1.5, S->yRnd - 9.5, 3.0, 11.0, 1.5);
        setRgb(ctx, rndC, 0.92, false); CGContextFillPath(ctx);
        drawRadarText(ctx, cs, F->monoRow, px1, S->yRnd, 2, body, 1.0, "0.000");
    }
    {
        double vx = trkX + trkW * clampD((ov + 0.25) / 1.25, 0.0, 1.0);
        double bx = vx < zeroX ? vx : zeroX, bw = fabs(vx - zeroX);
        if (bw < 3.0) { bx = zeroX - 1.5; bw = 3.0; }
        drawRadarText(ctx, cs, F->row, px0, S->yOak, 0, oakC, 1.0, "%d. OaK", rOak);
        CGContextSaveGState(ctx);
        addRoundRect(ctx, bx, S->yOak - 9.5, bw, 11.0, 5.5);
        CGContextClip(ctx);
        CGFloat locs[2] = { 0.0, 1.0 };
        CGFloat cols[8] = { oakC.r, oakC.g, oakC.b, 0.95, oakHi.r, oakHi.g, oakHi.b, 0.95 };
        CGGradientRef gr = CGGradientCreateWithColorComponents(cs, cols, locs, 2);
        CGContextDrawLinearGradient(ctx, gr, CGPointMake(bx, 0.0), CGPointMake(bx + bw, 0.0), 0);
        CGGradientRelease(gr);
        CGContextRestoreGState(ctx);
        drawRadarText(ctx, cs, F->monoRow, px1, S->yOak, 2, ink, 1.0, "%.3f", ov);
    }

    setRgb(ctx, rndC, 0.85, true); CGContextSetLineWidth(ctx, 1.3);
    for (int j = 0; j < 4; j++) {
        double ty = rowY0 + j * rowGap - 10.5;
        CGContextMoveToPoint(ctx, zeroX, ty); CGContextAddLineToPoint(ctx, zeroX, ty + 13.0);
    }
    CGContextStrokePath(ctx);

    setRgb(ctx, cardBd, 1.0, true); CGContextSetLineWidth(ctx, 1.0);
    CGContextMoveToPoint(ctx, px0, 258.0); CGContextAddLineToPoint(ctx, px1, 258.0); CGContextStrokePath(ctx);

    {
        char clk[48]; fmtClock(7840000000.0 / sps, clk, sizeof clk);
        double nw = drawRadarText(ctx, cs, F->monoHero, px0, 289.0, 0, ink, 1.0, "%s", fmtCommas(sps));
        drawRadarText(ctx, cs, F->sub, px0 + nw + 6.0, 289.0, 0, muted, 1.0, "steps/s");
        drawRadarText(ctx, cs, F->monoSmall, px1, 289.0, 2, muted, 1.0, "%s", clk);
    }

    double gx0 = px0 + 38.0, gx1 = px1 - 2.0, gy0 = 314.0, gy1 = 456.0;
    double maxSps = ppoSps;
    for (int i = 0; i < nM; i++) if (M[i].sps > maxSps) maxSps = M[i].sps;
    double loLog = 2.5, hiLog = fmax(7.6, ceil((log10(maxSps) + 0.28) * 4.0) / 4.0);

    static const double TLOG[6] = { 1e3, 1e4, 1e5, 1e6, 1e7, 1e8 };
    static const char *const TLBL[6] = { "1K", "10K", "100K", "1M", "10M", "100M" };
    for (int i = 0; i < 6; i++) {
        if (log10(TLOG[i]) > hiLog + 0.02) break;
        double y = spsYPos(TLOG[i], gy0, gy1, loLog, hiLog);
        CGContextSaveGState(ctx);
        CGFloat dash[2] = { 2.0, 3.0 }; CGContextSetLineDash(ctx, 0.0, dash, 2);
        CGContextSetLineWidth(ctx, 1.0); setRgb(ctx, cardBd, 1.0, true);
        CGContextMoveToPoint(ctx, gx0, y); CGContextAddLineToPoint(ctx, gx1, y); CGContextStrokePath(ctx);
        CGContextRestoreGState(ctx);
        drawRadarText(ctx, cs, F->small, gx0 - 7.0, y + 3.5, 2, faint, 1.0, "%s", TLBL[i]);
    }

    setRgb(ctx, hexRgb("#cbd5e1"), 1.0, true); CGContextSetLineWidth(ctx, 1.0);
    CGContextMoveToPoint(ctx, gx0, gy1); CGContextAddLineToPoint(ctx, gx1, gy1); CGContextStrokePath(ctx);

    {
        double yp = spsYPos(ppoSps, gy0, gy1, loLog, hiLog);
        CGContextSaveGState(ctx);
        CGFloat dash[2] = { 4.0, 3.5 }; CGContextSetLineDash(ctx, 0.0, dash, 2);
        CGContextSetLineWidth(ctx, 1.3); setRgb(ctx, ppoC, 0.9, true);
        CGContextMoveToPoint(ctx, gx0, yp); CGContextAddLineToPoint(ctx, gx1, yp); CGContextStrokePath(ctx);
        CGContextRestoreGState(ctx);
        drawRadarText(ctx, cs, F->pill, gx0 + 4.0, yp - 5.5, 0, ppoC, 1.0, "PPO %.1fM", ppoSps / 1e6);
    }

    CGContextSaveGState(ctx);
    CGContextSetLineWidth(ctx, 1.4); CGContextSetLineJoin(ctx, kCGLineJoinRound);
    setRgb(ctx, hexRgb("#d5dde8"), 1.0, true);
    for (int i = 0; i < nM; i++) {
        double x = spsXPos((double)i, gx0, gx1, nM - 1), y = spsYPos(M[i].sps, gy0, gy1, loLog, hiLog);
        if (i == 0) CGContextMoveToPoint(ctx, x, y); else CGContextAddLineToPoint(ctx, x, y);
    }
    CGContextStrokePath(ctx);
    CGContextRestoreGState(ctx);

    double curX = spsXPos(tPos, gx0, gx1, nM - 1), curY = spsYPos(sps, gy0, gy1, loLog, hiLog);

    for (int i = 0; i < S->seg; i++) {
        double x0 = spsXPos((double)i, gx0, gx1, nM - 1), y0 = spsYPos(M[i].sps, gy0, gy1, loLog, hiLog);
        double x1 = spsXPos((double)(i + 1), gx0, gx1, nM - 1), y1 = spsYPos(M[i + 1].sps, gy0, gy1, loLog, hiLog);
        Rgb mc = hexRgb(M[i + 1].col);
        CGContextSaveGState(ctx);
        CGContextMoveToPoint(ctx, x0, gy1); CGContextAddLineToPoint(ctx, x0, y0);
        CGContextAddLineToPoint(ctx, x1, y1); CGContextAddLineToPoint(ctx, x1, gy1);
        CGContextClosePath(ctx); CGContextClip(ctx);
        CGFloat locs[2] = { 0.0, 1.0 };
        CGFloat cols[8] = { mc.r, mc.g, mc.b, 0.20, mc.r, mc.g, mc.b, 0.0 };
        CGGradientRef gr = CGGradientCreateWithColorComponents(cs, cols, locs, 2);
        CGContextDrawLinearGradient(ctx, gr, CGPointMake(0.0, fmin(y0, y1)), CGPointMake(0.0, gy1), 0);
        CGGradientRelease(gr);
        CGContextRestoreGState(ctx);
    }
    if (S->u > 0.001) {
        double x0 = spsXPos((double)S->seg, gx0, gx1, nM - 1), y0 = spsYPos(M[S->seg].sps, gy0, gy1, loLog, hiLog);
        Rgb mc = hexRgb(M[S->seg + 1].col);
        CGContextSaveGState(ctx);
        CGContextMoveToPoint(ctx, x0, gy1); CGContextAddLineToPoint(ctx, x0, y0);
        CGContextAddLineToPoint(ctx, curX, curY); CGContextAddLineToPoint(ctx, curX, gy1);
        CGContextClosePath(ctx); CGContextClip(ctx);
        CGFloat locs[2] = { 0.0, 1.0 };
        CGFloat cols[8] = { mc.r, mc.g, mc.b, 0.20, mc.r, mc.g, mc.b, 0.0 };
        CGGradientRef gr = CGGradientCreateWithColorComponents(cs, cols, locs, 2);
        CGContextDrawLinearGradient(ctx, gr, CGPointMake(0.0, fmin(y0, curY)), CGPointMake(0.0, gy1), 0);
        CGGradientRelease(gr);
        CGContextRestoreGState(ctx);
    }

    CGContextSaveGState(ctx);
    CGContextSetLineWidth(ctx, 2.7); CGContextSetLineCap(ctx, kCGLineCapRound);
    for (int i = 0; i < S->seg; i++) {
        double x0 = spsXPos((double)i, gx0, gx1, nM - 1), y0 = spsYPos(M[i].sps, gy0, gy1, loLog, hiLog);
        double x1 = spsXPos((double)(i + 1), gx0, gx1, nM - 1), y1 = spsYPos(M[i + 1].sps, gy0, gy1, loLog, hiLog);
        setRgb(ctx, hexRgb(M[i + 1].col), 1.0, true);
        CGContextMoveToPoint(ctx, x0, y0); CGContextAddLineToPoint(ctx, x1, y1); CGContextStrokePath(ctx);
    }
    if (S->u > 0.001) {
        double x0 = spsXPos((double)S->seg, gx0, gx1, nM - 1), y0 = spsYPos(M[S->seg].sps, gy0, gy1, loLog, hiLog);
        setRgb(ctx, hexRgb(M[S->seg + 1].col), 1.0, true);
        CGContextMoveToPoint(ctx, x0, y0); CGContextAddLineToPoint(ctx, curX, curY); CGContextStrokePath(ctx);
    }
    CGContextRestoreGState(ctx);

    for (int i = 0; i <= S->seg; i++) {
        double x = spsXPos((double)i, gx0, gx1, nM - 1), y = spsYPos(M[i].sps, gy0, gy1, loLog, hiLog);
        setRgb(ctx, hexRgb(M[i].col), 1.0, false);
        CGContextAddArc(ctx, x, y, 2.7, 0.0, 2.0 * OAK_PI, 0); CGContextFillPath(ctx);
    }

    setRgb(ctx, curCol, 0.16, false); CGContextAddArc(ctx, curX, curY, 9.0, 0.0, 2.0 * OAK_PI, 0); CGContextFillPath(ctx);
    setRgb(ctx, curCol, 0.30, false); CGContextAddArc(ctx, curX, curY, 5.8, 0.0, 2.0 * OAK_PI, 0); CGContextFillPath(ctx);
    setRgb(ctx, curCol, 1.0, false);  CGContextAddArc(ctx, curX, curY, 3.8, 0.0, 2.0 * OAK_PI, 0); CGContextFillPath(ctx);
    setRgb(ctx, white, 1.0, true); CGContextSetLineWidth(ctx, 1.5);
    CGContextAddArc(ctx, curX, curY, 3.8, 0.0, 2.0 * OAK_PI, 0); CGContextStrokePath(ctx);

    {
        double tx[16]; int t0[16], t1[16], nt = 0; char tl[16][4];
        for (int i = 0; i < nM - 1 && nt < 15; i++) {
            char m3[4]; snprintf(m3, sizeof m3, "%.3s", M[i].date);
            if (!nt || strcmp(tl[nt - 1], m3)) { t0[nt] = t1[nt] = i; memcpy(tl[nt], m3, 4u); nt++; }
            else t1[nt - 1] = i;
        }
        for (int i = 0; i < nt; i++) {
            tx[i] = i == 0 ? 0.0 : i == nt - 1 ? (double)(nM - 1) : 0.5 * (double)(t0[i] + t1[i]);
            int al = i == 0 ? 0 : i == nt - 1 ? 2 : 1;
            drawRadarText(ctx, cs, F->small, spsXPos(tx[i], gx0, gx1, nM - 1), 474.0, al, muted, 1.0, "%s", tl[i]);
        }
    }

    setRgb(ctx, hexRgb("#edf2f7"), 1.0, false);
    CGContextFillRect(ctx, CGRectMake(0.0, H - 3.5, W, 3.5));
    setRgb(ctx, curCol, 0.92, false);
    CGContextFillRect(ctx, CGRectMake(0.0, H - 3.5, W * clampD(S->prog, 0.0, 1.0), 3.5));

    CGContextRestoreGState(ctx);
}
static bool writeAllFd(int fd, const void *buf, size_t n) {
    const uint8_t *p = buf;
    for (size_t g = 0u; g < n; ) {
        ssize_t w = write(fd, p + g, n - g);
        if (w <= 0) { if (w < 0 && errno == EINTR) continue; return false; }
        g += (size_t)w;
    }
    return true;
}
static void writeRadarMp4(const char *outPath, const RadarStep *M, int nM, const size_t ac[9], const double axPpo[8], double ppoAll, double ppoSps, const char *best) {
    enum { PW = 1920, PH = 1040, FPS = 60, SWEEP = 26, SETTLE = 16 };
    const size_t fsz = (size_t)PW * (size_t)PH * 4u;
    uint8_t *pix = xcal(fsz, 1u);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(pix, PW, PH, 8, PW * 4, cs, kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst);
    if (!ctx) die("radar bitmap");
    CGContextSetAllowsAntialiasing(ctx, true);
    CGContextSetShouldAntialias(ctx, true);
    CGContextSetAllowsFontSmoothing(ctx, true);
    CGContextSetShouldSmoothFonts(ctx, true);
    CGContextTranslateCTM(ctx, 0.0, (CGFloat)PH);
    CGContextScaleCTM(ctx, 2.0, -2.0);
    RadarFonts F = loadRadarFonts();

    int p[2]; if (pipe(p)) die("radar pipe");
    fcntl(p[1], F_SETFD, FD_CLOEXEC);
    char *av[] = {
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgra", "-s", "1920x1040", "-r", "60", "-i", "pipe:0",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.2",
        "-preset", "veryslow", "-tune", "animation", "-crf", "24", "-g", "240", "-bf", "6",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart", "-f", "mp4", (char *)outPath, NULL
    };
    pid_t pid = spawnProc(av, NULL, p[0], -2, -1, false, true);
    close(p[0]);

    int animTotal = 0;
    for (int seg = 0; seg < nM - 1; seg++) animTotal += seg < 8 ? 38 : 22;

    bool ok = true;
    RadarFrameState st = {0};
    st.seg = nM - 2; st.u = 1.0; st.prog = 1.0;
    for (int m = 0; m < nM - 1; m++) st.ghostA[m] = 1.0;
    radarTargetYs(M[nM - 1].overall, ppoAll, &st.yOak, &st.yPpo, &st.yRnd);
    st.eraA = nM - 1; st.eraB = nM - 1; st.eraMix = 0.0;
    drawRadarFrame(ctx, cs, &F, M, nM, ac, axPpo, ppoAll, ppoSps, best, &st);
    ok = writeAllFd(p[1], pix, fsz);

    for (int i = 1; i <= SWEEP && ok; i++) {
        double k = easeCubic((double)i / (double)SWEEP);
        double tPos = lerpD((double)(nM - 1), 0.0, k);
        int seg = (int)floor(tPos);
        if (seg >= nM - 1) { seg = nM - 2; st.u = 1.0; } else st.u = tPos - (double)seg;
        st.seg = seg; st.prog = 1.0 - k;
        for (int m = 0; m < nM - 1; m++) st.ghostA[m] = clampD((tPos - (double)m) * 2.0, 0.0, 1.0);
        double ov = lerpD(M[st.seg].overall, M[st.seg + 1].overall, st.u), tO, tP, tR;
        radarTargetYs(ov, ppoAll, &tO, &tP, &tR);
        st.yOak = lerpD(st.yOak, tO, 0.25); st.yPpo = lerpD(st.yPpo, tP, 0.25); st.yRnd = lerpD(st.yRnd, tR, 0.25);
        st.eraA = nM - 1; st.eraB = 0; st.eraMix = k;
        drawRadarFrame(ctx, cs, &F, M, nM, ac, axPpo, ppoAll, ppoSps, best, &st);
        ok = writeAllFd(p[1], pix, fsz);
    }

    radarTargetYs(M[0].overall, ppoAll, &st.yOak, &st.yPpo, &st.yRnd);
    memset(st.ghostA, 0, sizeof st.ghostA);
    int fIdx = 0;
    for (int seg = 0; seg < nM - 1 && ok; seg++) {
        int steps = seg < 8 ? 38 : 22;
        for (int s = 0; s < steps && ok; s++) {
            double u = smoothD((double)s / (double)steps);
            st.seg = seg; st.u = u; st.prog = (double)fIdx / (double)animTotal;
            double tPos = (double)seg + u;
            for (int m = 0; m < nM - 1; m++) {
                double target = tPos - (double)m >= 0.05 ? 1.0 : 0.0;
                st.ghostA[m] += (target - st.ghostA[m]) * 0.22;
            }
            double ov = lerpD(M[seg].overall, M[seg + 1].overall, u), tO, tP, tR;
            radarTargetYs(ov, ppoAll, &tO, &tP, &tR);
            st.yOak += (tO - st.yOak) * 0.22; st.yPpo += (tP - st.yPpo) * 0.22; st.yRnd += (tR - st.yRnd) * 0.22;
            st.eraA = seg; st.eraB = seg + 1; st.eraMix = clampD((u - 0.35) / 0.30, 0.0, 1.0);
            drawRadarFrame(ctx, cs, &F, M, nM, ac, axPpo, ppoAll, ppoSps, best, &st);
            ok = writeAllFd(p[1], pix, fsz);
            fIdx++;
        }
    }

    st.seg = nM - 2; st.u = 1.0; st.prog = 1.0; st.eraA = nM - 1; st.eraB = nM - 1; st.eraMix = 0.0;
    double tO, tP, tR; radarTargetYs(M[nM - 1].overall, ppoAll, &tO, &tP, &tR);
    for (int i = 0; i < SETTLE && ok; i++) {
        for (int m = 0; m < nM - 1; m++) st.ghostA[m] = i + 1 < SETTLE ? st.ghostA[m] + (1.0 - st.ghostA[m]) * 0.35 : 1.0;
        st.yOak = i + 1 < SETTLE ? st.yOak + (tO - st.yOak) * 0.35 : tO;
        st.yPpo = i + 1 < SETTLE ? st.yPpo + (tP - st.yPpo) * 0.35 : tP;
        st.yRnd = i + 1 < SETTLE ? st.yRnd + (tR - st.yRnd) * 0.35 : tR;
        drawRadarFrame(ctx, cs, &F, M, nM, ac, axPpo, ppoAll, ppoSps, best, &st);
        ok = writeAllFd(p[1], pix, fsz);
    }

    close(p[1]);
    int status = 0; while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    freeRadarFonts(&F); CGContextRelease(ctx); CGColorSpaceRelease(cs); free(pix);
    if (!ok || !WIFEXITED(status) || WEXITSTATUS(status)) { unlink(outPath); die("radar ffmpeg"); }
}
static char *trimLine(char *s) {
    char *p = s; while (*p && isspace((unsigned char)*p)) p++;
    size_t n = strlen(p); while (n && isspace((unsigned char)p[n - 1u])) p[--n] = '\0';
    return xdup(p);
}
static void parseGhRepo(const char *remote, char out[256]) {
    const char *p = strstr(remote, "github.com");
    if (!p) die("origin remote is not github.com: %s", remote);
    p += 10; if (*p == ':' || *p == '/') p++;
    size_t n = strlen(p);
    while (n && isspace((unsigned char)p[n - 1u])) n--;
    if (n >= 4u && !memcmp(p + n - 4u, ".git", 4u)) n -= 4u;
    if (!n || n >= 256u) die("bad github remote: %s", remote);
    memcpy(out, p, n); out[n] = '\0';
}
static char *uploadRadarMp4(const char *mp4Path, const char *sha) {
    char *cachePath = xdup(pf("%s/radar-upload.json", BENCH));
    if (isKind(cachePath, S_IFREG)) {
        JV *c = jFile(cachePath);
        const JV *cs = jGet(c, "sha"), *cu = jGet(c, "url");
        if (cs && cu && cs->k == JS && cu->k == JS && !strcmp(cs->s, sha) && *cu->s) {
            char *u = xdup(cu->s); jFree(c); free(cachePath); return u;
        }
        jFree(c);
    }
    char *rmRaw = NULL, *ga[] = { "git","remote","get-url","origin",NULL };
    if (runProc(ga, REPO, &rmRaw, 1, false)) die("git remote origin");
    char slug[256]; parseGhRepo(rmRaw, slug); free(rmRaw);
    char *idRaw = NULL, *ia[] = { "gh","api",pf("repos/%s", slug),"--jq",".id",NULL };
    if (runProc(ia, REPO, &idRaw, 1, false)) die("gh api repo id");
    char *repoId = trimLine(idRaw); free(idRaw);
    char *tokRaw = NULL, *ta[] = { "gh","auth","token",NULL };
    if (runProc(ta, REPO, &tokRaw, 1, false)) die("gh auth token");
    char *tok = trimLine(tokRaw); free(tokRaw);

    int inP[2], outP[2]; if (pipe(inP) || pipe(outP)) die("upload pipe");
    fcntl(inP[1], F_SETFD, FD_CLOEXEC); fcntl(outP[0], F_SETFD, FD_CLOEXEC);
    char *ep = xdup(pf("https://uploads.github.com/user-attachments/assets?name=%s&content_type=video%%2Fmp4&repository_id=%s", baseOf(mp4Path), repoId));
    char *ca[] = { "curl","-fsS","-X","POST","-K","-",ep,"-H","Content-Type: application/octet-stream","-H","Accept: application/vnd.github+json","--data-binary",pf("@%s", mp4Path),NULL };
    pid_t pid = spawnProc(ca, REPO, inP[0], outP[1], -1, false, true);
    close(inP[0]); close(outP[1]);
    char *cfg = xdup(pf("header = \"Authorization: Bearer %s\"\n", tok));
    bool ok = writeAllFd(inP[1], cfg, strlen(cfg));
    memset(cfg, 0, strlen(cfg)); free(cfg);
    memset(tok, 0, strlen(tok)); free(tok);
    free(repoId); free(ep);
    close(inP[1]);

    char *resp = NULL; size_t rl = 0u; FILE *m = open_memstream(&resp, &rl);
    char tmp[4096]; ssize_t rd;
    while ((rd = read(outP[0], tmp, sizeof tmp)) > 0 || (rd < 0 && errno == EINTR)) if (rd > 0) fwrite(tmp, 1u, (size_t)rd, m);
    fclose(m); close(outP[0]);
    int st = 0; while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    if (!ok || !WIFEXITED(st) || WEXITSTATUS(st)) { free(resp); free(cachePath); die("upload radar mp4"); }

    JV *j = jParse(resp); free(resp);
    const JV *ju = jGet(j, "url");
    if (!ju || ju->k != JS || !*ju->s) { jFree(j); free(cachePath); die("upload response missing url"); }
    char *url = xdup(ju->s); jFree(j);
    mkdirP(BENCH);
    char *cacheJson = xdup(pf("{\"sha\": \"%s\", \"url\": \"%s\"}\n", sha, url));
    writeAll(cachePath, cacheJson, strlen(cacheJson));
    free(cacheJson); free(cachePath);
    return url;
}
static const RadarStep HIST[] = {
    {"Apr 8, 2026", "Meta \xc2\xb7 Muse Spark", "#ec4899", 650.0, -0.007129341102548437, {0.0011315957168112972, -0.031028943885240884, 0.008656356354805715, -0.3249959927888051, 0.09032891951316875, -0.03752877416184193, 0.07359881728158509, 0.1052759174122809}},
    {"Apr 14, 2026", "GPT-5.4", "#10b981", 1017.0, -0.05791076137249011, {-0.2799973824460771, 0.07057204820702828, -0.07109855935228099, -0.367457128558879, 0.02151400042736986, -0.046011431544395825, 0.07901203197562938, 0.10510537737064021}},
    {"Apr 19, 2026", "Opus 4.7 \xc2\xb7 Cursor", "#f59e0b", 1615.0, -0.02746495871866456, {-0.061247958873323044, 0.010938548455731598, -0.03253135649543435, -0.2629677251566249, -0.030850871293586653, 0.028133422054828914, 0.049025188890840225, 0.07678602145736751}},
    {"Apr 26, 2026", "Codex \xc2\xb7 GPT-5.5", "#14b8a6", 3772.0, -0.016827817468461393, {-0.14511590822025663, 0.07095927792765863, 0.0012820707342198422, -0.17278170758510517, -0.028795412711621678, -0.03703035244512134, 0.05692834250797311, 0.10511150300544371}},
    {"Jul 5, 2026", "Claude Fable 5", "#a855f7", 470000.0, 0.043968358203975384, {-0.18746523110142577, 0.0319719228316203, -0.020098685647504333, 0.07095938078448118, 0.23219595797671133, -0.04036431187671938, 0.11255222278517994, 0.10597508297847892}},
    {"Sep 14, 2026", "Claude Opus 5", "#8b5cf6", 917000.0, 0.35848988076069993, {0.358801382635306, 0.307356886130711, 0.48353723570462614, 0.7305006330294214, 0.47945441263292277, 0.1844772702947128, 0.18237894081803854, 0.17401383184615382}},
    {"Sep 23, 2026", "Claude Opus 5.5", "#6366f1", 4464909.0, 0.361770, {0.437656, 0.239534, 0.473065, 0.739377, 0.470211, 0.180689, 0.185742, 0.170040}},
    {"Sep 26, 2026", "Claude Opus 5.5", "#6366f1", 6324857.0, 0.525215, {0.648314, 0.492014, 0.574996, 0.881842, 0.824497, 0.295818, 0.262807, 0.381748}},
    {"Nov 19, 2026", "Gemini Neon", "#3b82f6", 7205505.0, 0.539272, {0.646482, 0.591000, 0.570126, 0.888579, 0.849090, 0.297459, 0.267014, 0.384115}},
    {"Nov 20, 2026", "Gemini Neon", "#3b82f6", 8636290.0, 0.546266, {0.657170, 0.617924, 0.600044, 0.886205, 0.851351, 0.298010, 0.263160, 0.381700}},
    {"Nov 20, 2026", "Gemini Neon", "#3b82f6", 9325948.0, 0.552383, {0.672955, 0.619074, 0.607066, 0.887465, 0.848672, 0.302466, 0.272424, 0.383059}},
    {"Nov 20, 2026", "Gemini Neon", "#3b82f6", 11725835.0, 0.555341, {0.692757, 0.619074, 0.607066, 0.887465, 0.848877, 0.302466, 0.273073, 0.383053}},
    {"Nov 21, 2026", "Gemini Neon", "#3b82f6", 12197512.863, 0.5559800397366652, {0.6927573851102649, 0.6243956582111366, 0.6051892855762316, 0.8877230466056998, 0.851861989293629, 0.3024661016914101, 0.27307342473237917, 0.3830650126651776}},
    {"Dec 11, 2026", "Codex \xc2\xb7 GPT 6.3 Astra", "#14b8a6", 12828237.369, 0.5560, {0.6928, 0.6244, 0.6052, 0.8877, 0.8519, 0.3025, 0.2731, 0.3831}},
    {"Dec 12, 2026", "Claude Fable 5.2", "#c026d3", 14271686.580, 0.5560, {0.6928, 0.6244, 0.6052, 0.8877, 0.8519, 0.3025, 0.2731, 0.3831}},
    {"Dec 13, 2026", "Claude Opus 5.5", "#6366f1", 16812978.286, 0.5830, {0.6814, 0.6540, 0.7836, 0.9018, 0.8537, 0.3002, 0.2721, 0.3828}},
    {"Dec 13, 2026", "Gemini Neon", "#3b82f6", 18990580.544, 0.5845, {0.6778, 0.6644, 0.7898, 0.8963, 0.8587, 0.3048, 0.2731, 0.3783}}
};
enum { HISTORY = sizeof HIST / sizeof HIST[0] };
typedef struct { const char *commit, *archive; BuildFlags flags; } Milestone;
static const Milestone milestones[] = {
    {"965685603c15539fcc9c7f353ce4beb6cb1c65a2", "hist-965685603", {false, false}},
    {"3e62b69824457c1ddc887b9bda851b278c297f8a", "hist-3e62b6982", {false, false}},
    {"8298dc6c5c608c3899fd9e3e8888ede0ca577b99", "hist-8298dc6c5", {false, false}},
    {"98a92ad0fad1dcb11dfe3b2eaf98f1603dbadd49", "hist-98a92ad0f", {false, false}},
    {"9b77404f1dbf205b6c269b6da8451e00cea4cb7d", "hist-9b77404f1", {false, false}},
    {"8e0d17150ef9dab7af3f9605332615b951ba3050", "hist-8e0d17150", {false, false}},
    {"c22cd44c8416ed1f1de05340a2a206a893ce78ed", "24536da670b12ad4dae6d71bebb433f5b0ab56c1", {true, true}},
    {"fd8513f7287fcba0003ddd5cb43ef30af32b163c", "2e8d380cf5fece71c2160ff3a91312a6d0db9b29", {true, false}},
    {"593444f1d193c96625137b7cebfb1695cd44a1d0", "832970d21f165b924ba64b29778e6cc849536140", {true, false}},
    {"8e5d1b0ff13d8c591ee264a557e5642f76f29bf7", "3715659a661b397d95941e07370b1da2eaf6f921", {true, false}},
    {"12aab92877ebea3f4edd8a60f782f62cff356b5e", "74cf6b525ca10b2a96a866806663ade0b777b2e1", {true, false}},
    {"68bf48a6748c92e252fcc655bb86a3443ae5d0d5", "a8e2e71057b22b8b874a5d68c4c2d4b4b2fd0243", {false, false}},
    {"ab4f38df17f64e4654115e7c52a35ec0659b153d", "e72b4a8eaa14533a80f8a498bd73017eaea8fd74", {false, false}},
    {"940f7f53f92f9852de2b24052b7950edfcde261f", "5a4410cc91cf81b9d6b62a2e96cf299ccd615934", {false, false}},
    {"7e385a8dae261522f7f7a035adf9283db665b451", "257f8e2c8315fc614b75a9e7f62022e34c90524d", {false, false}},
    {"c310d0bc38b77815d7e6856ab887932dfb6b9ecd", "8a728971681c1ca443ed6cab22709d539ec4a101", {false, false}},
    {"6c08bf411a0263157e62fa59ba1aaa15ed3ede10", "fa995ea79b53183d9f535a9809b69c41a42d5999", {false, false}},
    {"8fea157b7bcbe7f2c0c07c3ff10c259ffb2faae9", "177b4dafa003a5da7ba896e25f89e178a0a4444e", {false, false}}
};
enum { FIRST_C = 6, FIRST_CACHED = FIRST_C + 1 };
_Static_assert(sizeof milestones / sizeof milestones[0] == HISTORY + 1, "");

static char *milestoneBlob(const Milestone *m, const char *file) {
    char *blob = NULL;
    char *cmd[] = {"git", "--no-replace-objects", "cat-file", "blob", pf("%s:%s", m->commit, file), NULL};
    if (runProc(cmd, REPO, &blob, 1, false) || !blob || !*blob) die("Cannot resolve %.9s %s", m->commit, file);
    return blob;
}

static void pinnedFile(const Milestone *m, const char *file, const char *from, const char *to) {
    char *blob = milestoneBlob(m, pf("Sources/%s", file));
    if (from) {
        size_t n;
        char *src = readAll(pf("%s/Sources/%s", from, file), &n);
        if (n != strlen(blob) || memcmp(src, blob, n)) die("Source mismatch %.9s %s", m->commit, file);
        free(src);
    }
    if (to) writeAll(pf("%s/Sources/%s", to, file), blob, strlen(blob));
    free(blob);
}

static void checkLinks(Rec *archive, const JV *links) {
    JV *recorded = jFile(pf("%s/baselines.json", archive->root));
    for (int p = BOOK_PPO; p <= BOOK_ORACLE; p++) {
        const char *policy = textPolicies[p];
        JV *a = field(recorded, policy, JO), *b = field(links, policy, JO);
        if (a->n != archive->nBlk) die("Incomplete %s links", policy);
        for (size_t i = 0; i < archive->nBlk; i++) {
            const char *id = archive->blks[i].id;
            if (strcmp(field(a, id, JS)->s, field(b, id, JS)->s)) die("Control mismatch %s %s", id, policy);
        }
    }
    jFree(recorded);
}

static void checkCachedWork(Rec *r, Rec *archive) {
    size_t common = r->nBlk - 1;
    checkRetained(archive, r, common);
    JV *cpu = field(r->meta, "laneCpuNs", JA);
    if (cpu->n != r->lanes) die("Missing lane accounting");
    for (size_t i = 0; i < r->lanes; i++) {
        bool ran = i >= common * OAK_SEEDS || !(i % OAK_SEEDS);
        JV *t = cpu->a[i];
        if (t->k != JD || !isfinite(t->d) || t->d < 0 || (t->d > 0) != ran) die("Unverified cached lane %zu", i);
    }
    printf("Verified all %zu first seeds independently. Retained %zu measured lanes. No inferred fleet rate.\n",
           common, common * (OAK_SEEDS - 1));
}

static void checkControls(Rec *target, const EMeta *ms, const char *tree, const JV *links) {
    if (links->n != BOOK_COUNT - 1u) die("Incomplete control set");
    for (int p = BOOK_PPO; p < BOOK_COUNT; p++) {
        size_t n = p <= BOOK_ORACLE ? target->nBlk : 1;
        const EBlk *text = rBlk(target,"Text");
        if (!text) die("Missing Text control block");
        const EMeta *es = p <= BOOK_ORACLE ? ms : ms + (text-target->blks);
        if (field(links, textPolicies[p], JO)->n != n) die("Control block count");
        BSet bs = ensureBase(textPolicies[p], es, n, NULL, tree, links, n);
        rcFree(&bs.c); free(bs.idx);
    }
}

static void historyProof(const Rec *r, char digest[65]) {
    const char *e[] = {"meta.json","ends.u32","hash.u64","health.u32","series/rewardSum.f32"};
    digestEntries(r->root, e, sizeof e / sizeof *e, digest);
}

static const char earliestCache[] = "history/blocks/190d421a5406b17f0b38136d362dc3e10298f7b5";

static Rec *firstKernelCache(const EMeta *ms, size_t n, const JV *links) {
    Rec *r = loadRec(pf("%s/%s", BENCH, earliestCache));
    char proof[65], pd[65], dir[PATH_MAX];
    historyProof(r,proof);
    snprintf(dir,sizeof dir,"%s/source",r->root);
    const char *inputs[] = {"Sources"};
    digestEntries(dir,inputs,1,pd);
    if (strcmp(proof,"d05202fa216f900491216ce87d682780fd429f7a790c0616963647db9100f64a") ||
        strcmp(pd,"0b599a8702ce121b2ea08c3132d40a1be987ef5aa44802c0eff616b4edd0b247") ||
        r->nBlk != n || r->lanes != n*OAK_SEEDS || strcmp(r->blks[n-1].id,"Text")) die("Invalid measured kernel cache");
    const char *deps[] = {"oak.c","geometry.h","lane.h","env.h","policy.h","policy.c","rng.h","portable.h","random.c","ppo.c"};
    for (size_t i = 0; i < sizeof deps / sizeof *deps; i++) pinnedFile(milestones+FIRST_C,deps[i],dir,NULL);
    JV *original = jFile(pf("%s/baselines.json",r->root));
    for (size_t i = 0; i+1 < n; i++) {
        if (strcmp(r->blks[i].id,ms[i].id)) die("Changed historical lane ordering");
        checkBlock(r,ms+i,"oak",pd);
        for (int p = BOOK_PPO; p <= BOOK_ORACLE; p++)
            if (strcmp(field(field(original,textPolicies[p],JO),ms[i].id,JS)->s,
                       field(field(links,textPolicies[p],JO),ms[i].id,JS)->s)) die("Changed historical baseline");
    }
    jFree(original);
    return r;
}

static void checkDiagnosticHost(const char *tree, const char *root) {
    const char *entries[] = {"Sources"};
    char a[65], b[65];
    digestEntries(tree, entries, 1, a);
    digestEntries(root, entries, 1, b);
    if (strcmp(a, b)) die("Saved and queued sources differ");
}

static void historyHost(const char *tree, const Rec *target) {
    char root[PATH_MAX];
    snprintf(root, sizeof root, "%s/source", target->root);
    checkDiagnosticHost(tree, root);
}

typedef struct { const char *source, *object, *binary, *archive, *kernel; } RadarPort;
static const Milestone portHost = {.commit="c190f1df45294c243453b41f120422e65f898be1"};
static const RadarPort ports[FIRST_C] = {
    {"1c52e204b5ad348971d0bd9ac0aca363e13b815e93bf0c5e994303781d80831a", "7f18ebeffc22fb8fcfe978d10ba681ef113e4f767a3b791ddedbc85633858bad", "58df5771fea4c545cdd6be6650bc31ef249a337446e0a3ba11311e37d7f193c0", "f00fffc38b09e3566f946ec678445eea7e34f81797f8b4fc4a442ef52b6011f4", "54e20b53a2eff84be0d287dad0724fa6003a75f8dc71d0839af1dab774fbf236"},
    {"b415eb39b42c643e67de49a2f74d39baee415523779a340332bb452625305964", "1e8954b6329875a47918eccd45ea5cb6e757090467e63e212c3366188b326c9a", "5d397344640a096489da05a21148aaf0b8c0a7337b55f4a212f3d413f506940b", "958f28011244916c06abf745027a5b8f5f26ed076036051137bc66256f2ddeef", "d401db24c271774eb6fd56567f994387c6a9cb8e3738bb16909fc9abd33d30f6"},
    {"b54843c2d8770fbc1ee9afafa785455165b193d2225f6bb636f8361959f65815", "e1b7ca3fab43cabb0b29a0da85aff86eac5b1531ba5e5238f6418bd679a19b17", "18e5f990badaf03644c36126bb3d321325a08e93fbde4c77d0db21f8f00342bc", "dde7b11b0242f8e2938ca6621ec3c4aedd1ba305ac43c82754192798996a2ca3", "d6358c7accbb531d136d828ed309164aa3270c8671af7f211645988b17e9472b"},
    {"2ea353cc30fd94752ab7e4b3d6576dc45a5b0fc27bc7b9ad350a9e4c6cd07da7", "61e98ed73caac922e5509ff56af6e854ead40b265a824c1676da0c4cfcbb48d0", "7dcd7d87afbc2abf1157ac268e6aff54d76f4f609cadc43f571b0b6f0617b805", "f0a2db2f671430da201ab6a5bc84558022c235d7bd0f307847e5358dc82e4379", "8abb4c74422dc70c42baa398bbee89b4f9b437fee46413c584e8e78fd49d80a8"},
    {"c294b0d349ec84ffa89d7d040e63d5e58f423b996b2297297cf9d4a29ac368f4", "7a9dc387aa3ef95189fc7ae2b480d25817d4068d839616ef64c4eef78531f1bc", "acd1021acda42eac62ba65e12c24f50f452323ed15bfbc72d02e6fab0e66e13d", "334ec356267a0cf234c537355bdb1cefe2dd791d44a7b843003ec921156d3771", "5e284e4e9f1127f2edbed74da650da521ebf0797031436a2e6e5af260eb2f02e"},
    {"698915962cfb5985a93513dd207059cddf2bbf97681c1e025b923ad6fd3b5577", "72db333125b24f0fae04db69c538cb0c8f9189cfa117490b1c6c8dbed67a889e", "321da47b9d0aec91bc169634cccdd40f44a48a0312c42a721dd22b7abcd76554", "7f62b474f2a92f0841a7e1f4b66355a5241cb40c36e44def11ef7262063397eb", "d0baa1a172eec7af7ac3cd873f28dbcad1883ac88b44fe04a724db6c04257cdc"}
};

static void checkPort(size_t i, const Rec *archive, const Rec *ref, const char *snapshot) {
    const Milestone *m = milestones+i;
    const RadarPort *port = ports+i;
    char digest[65];
    historyProof(archive, digest);
    if (strcmp(digest,port->archive) || strcmp(archive->pol,"oak") || archive->steps != ref->steps ||
        archive->nBlk != ref->nBlk || archive->lanes != ref->lanes || archive->nEnd != ref->nEnd ||
        memcmp(archive->seeds, ref->seeds, ref->lanes * sizeof *ref->seeds) ||
        memcmp(archive->ends, ref->ends, ref->nEnd * sizeof *ref->ends)) die("Historical port archive mismatch %.9s", m->commit);
    for (size_t e = 0; e < ref->nBlk; e++) {
        const EBlk *a = archive->blks+e, *b = ref->blks+e;
        if (strcmp(a->id,b->id) || a->s0 != b->s0 || a->s1 != b->s1 || a->box != b->box || a->obs != b->obs ||
            a->actions != b->actions) die("Historical port schedule mismatch");
    }
    for (size_t l = 0; l < archive->lanes; l++) if (archive->health[l] != UINT32_MAX) die("Historical lane health");
    char *source = milestoneBlob(m,i ? "Sources/OakKernel.metal" : "Sources/Kernels.metal");
    shaHex(source,strlen(source),digest);
    free(source);
    if (strcmp(digest,port->kernel)) die("Historical Metal kernel mismatch");
    shaFile(pf("%s/Sources/oak.c",snapshot), digest);
    if (strcmp(digest,port->source)) die("Historical port source mismatch %.9s",m->commit);
    const char *files[] = {"geometry.h","lane.h","policy.h","policy.c","env.h","portable.h","rng.h","ppo.c","random.c"};
    for (size_t k = 0; k < sizeof files / sizeof *files; k++) pinnedFile(&portHost,files[k],snapshot,NULL);
    pinnedFile(&portHost,"env.c",pf("%s/source",ref->root),NULL);
}

static const char *portCache(size_t i) {
    static char key[FIRST_C][41];
    memcpy(key[i],ports[i].archive,40);
    return key[i];
}

static void preparePort(size_t i, const char *tree, const char *work, Rec *archive, Rec *ref, const char *cache) {
    snapTree(work,tree);
    copyFast(pf("%s/History/ports/oak_%.9s.c",tree,milestones[i].commit),pf("%s/Sources/oak.c",work));
    pinnedFile(&portHost,"geometry.h",NULL,work);
    pinnedFile(&portHost,"lane.h",NULL,work);
    checkPort(i,archive,ref,work);
    char path[PATH_MAX], proof[65];
    snprintf(path,sizeof path,"%s/%s",BENCH,cache);
    if (!isKind(path,0) && clonefile(archive->root,path,0)) die("Cannot materialize historical lane cache");
    Rec *cached = loadRec(path);
    historyProof(cached,proof);
    if (strcmp(proof,ports[i].archive)) die("Unverified historical lane cache");
    freeRec(cached);
}

static void prepareSubject(size_t index, const char *tree, const char *work, Rec *archive, Rec *ref) {
    const Milestone *m = milestones + index;
    char snapshot[PATH_MAX];
    if (archive) {
        snprintf(snapshot, sizeof snapshot, "%s/source", archive->root);
        if (!filesEq(pf("%s/Sources/env.c", snapshot), pf("%s/source/Sources/env.c", ref->root)))
            die("Shared dispatch changed %.9s", m->commit);
        char *build = readAll(pf("%s/%s", snapshot, m->flags.fullLto ? "setup.sh" : "fleet.c"), NULL);
        const char *opts[] = {"-mcpu=apple-m4","-fno-fast-math","-ffp-contract=off",m->flags.fullLto ? "-flto=full" : "-flto=thin"};
        for (size_t k = 0; k < sizeof opts / sizeof *opts; k++) if (!strstr(build, opts[k])) die("Missing compiler flag %s", opts[k]);
        free(build);
    }
    snapTree(work, tree);
    const char *vary[] = {"oak.c", "geometry.h", "lane.h"};
    for (size_t i = 0; i < sizeof vary / sizeof *vary; i++)
        pinnedFile(m, vary[i], archive ? snapshot : NULL, work);
    const char *same[] = {"env.h", "policy.h", "policy.c", "rng.h", "portable.h", "ppo.c", "random.c"};
    for (size_t i = 0; i < sizeof same / sizeof *same; i++) {
        pinnedFile(m, same[i], work, NULL);
        if (archive && !filesEq(pf("%s/Sources/%s", snapshot, same[i]), pf("%s/Sources/%s", work, same[i])))
            die("Kernel dependency mismatch %s", same[i]);
    }

}

static void checkTextStream(const Rec *r, const Rec *target) {
    const EBlk *a = rBlk(r, "Text"), *b = rBlk(target, "Text");
    if (!a || !b || !a->metrics || !b->metrics || a->metrics->n != OAK_SEEDS || b->metrics->n != OAK_SEEDS) die("Missing Text streams");
    for (size_t i = 0; i < OAK_SEEDS; i++)
        if (natural(jGet(a->metrics->a[i], "stream")) != natural(jGet(b->metrics->a[i], "stream"))) die("Changed Text stream %zu", i);
}

typedef struct {
    char visible[OAK_SEEDS][65];
    double online, inference, wall, bpb;
} ReplayCost;

static void verifyAudit(Rec *r, const char *dir, JV *audit, ReplayCost *cost) {
    const EBlk *b = rBlk(r, "Text");
    JV *streams = field(audit,"streams",JA);
    if (!b || natural(jGet(audit,"withheldOutcomesPerLane")) != 2u*TEXT_SYMBOLS ||
        natural(jGet(audit,"transitionsPerByte")) != TEXT_FACTORS || natural(jGet(audit,"lanes")) != OAK_SEEDS || natural(jGet(audit,"windows")) != r->nEnd ||
        natural(jGet(audit,"bytesPerLane")) != OAK_STEPS || streams->n != OAK_SEEDS ||
        !(field(audit,"replayWallSeconds",JD)->d > 0)) die("Incomplete replay evidence");
    cost->wall = field(audit,"replayWallSeconds",JD)->d;
    for (uint32_t i = 0; i < OAK_SEEDS; i++) {
        JV *s = streams->a[i];
        const char *visible = field(s,"visibleSHA256",JS)->s, *generated = field(s,"generatedSHA256",JS)->s;
        char hash[17], state[65];
        snprintf(hash, sizeof hash, "%016llx", (unsigned long long)r->hash[b->base+i]);
        shaFile(pf("%s/%u.state",dir,b->s0+i), state);
        double online = field(s,"onlineCpuNs",JD)->d, inference = field(s,"inferenceCpuNs",JD)->d;
        const char *feedback = field(s,"feedbackSHA256",JS)->s;
        double next = field(s,"nextBitOne",JD)->d;
        if (natural(jGet(s,"sourceFeedback")) != TEXT_FACTORS*OAK_STEPS || natural(jGet(s,"generatedFeedback")) != TEXT_FACTORS*OAK_STEPS ||
            natural(jGet(s,"drawChecks")) != TEXT_FACTORS*OAK_STEPS || natural(jGet(s,"outcomeChecks")) != 2u*TEXT_SYMBOLS ||
            !(next >= 0.0 && next <= 1.0) || strlen(feedback) != 64 || strspn(feedback,"0123456789abcdef") != 64 ||
            natural(jGet(s,"seed")) != b->s0+i || strcmp(field(s,"rewardHash",JS)->s,hash) ||
            strcmp(field(s,"stateSHA256",JS)->s,state) || strlen(visible) != 64 || strlen(generated) != 64 ||
            strspn(visible,"0123456789abcdef") != 64 || strspn(generated,"0123456789abcdef") != 64 ||
            !(online > 0 && inference > 0 && isfinite(online+inference))) die("Invalid replay evidence");
        if (!strcmp(r->pol,"oracle")) {
            uint64_t ideal = UINT64_C(0xcbf29ce484222325);
            for (uint32_t n = 0; n < OAK_STEPS; n++) ideal *= UINT64_C(0x100000001b3);
            if (r->hash[b->base+i] != ideal || strcmp(visible,generated)) die("Incorrect deterministic replay");
        }
        memcpy(cost->visible[i], visible, 65);
        cost->online += online * 1e-9;
        cost->inference += inference * 1e-9;
        cost->bpb += -(double)r->total[b->base + i] / ((double)OAK_STEPS * OAK_SEEDS);
    }
}

static double replayMass(const JV *v, size_t i) {
    if (i >= v->n || v->a[i]->k != JD || !(v->a[i]->d >= 0.0 && v->a[i]->d <= 1.0)) die("Invalid playback probability");
    return v->a[i]->d;
}

static void equalArray(const JV *x, const JV *y, const char *key) {
    JV *a = field(x,key,JA), *b = field(y,key,JA);
    if (a->n != b->n) die("Replay length changed for %s",key);
    for (size_t i = 0; i < a->n; i++)
        if (a->a[i]->k != JD || b->a[i]->k != JD || a->a[i]->d != b->a[i]->d) die("Replay changed for %s",key);
}

static JV *playbackRequest(FILE *in, FILE *out, Rec *r, uint32_t lane, uint32_t origin,
                           const JV *prior, uint32_t count, uint32_t window) {
    uint32_t start = prior ? natural(jGet(prior,"cursor")) : origin;
    uint32_t before = prior ? natural(jGet(prior,"generatedOffset")) : 0;
    uint32_t actual = count < r->steps-start ? count : r->steps-start;
    fprintf(in,"{%s\"count\":%u,\"history\":%u}\n",prior ? "" : pf("\"cursor\":%u,",origin),count,window);
    if (fflush(in)) die("Replay input closed");
    char *line = NULL;
    size_t size = 0;
    if (getline(&line,&size,out)<0) die("Replay closed for %s seed %u at %u",r->pol,r->seeds[lane],start);
    JV *j = jParse(line);
    free(line);
    if (strcmp(field(j,"recording",JS)->s,baseOf(r->root)) || strcmp(field(j,"policy",JS)->s,r->pol) ||
        strcmp(field(j,"textDigest",JS)->s,field(field(rSrc(r),"envs",JO),"Text",JS)->s) ||
        strcmp(field(j,"rewardHash",JS)->s,pf("%016llx",(unsigned long long)r->hash[lane])) ||
        natural(jGet(j,"steps")) != r->steps || natural(jGet(j,"seed")) != r->seeds[lane] ||
        natural(jGet(j,"origin")) != origin || natural(jGet(j,"cursor")) != start+actual ||
        field(j,"generationComplete",JB)->d || natural(jGet(j,"transitionsPerByte")) != TEXT_FACTORS ||
        natural(jGet(j,"sourceFeedback")) != (start+actual)*TEXT_FACTORS ||
        natural(jGet(j,"generatedFeedback")) != (before+count)*TEXT_FACTORS ||
        natural(jGet(j,"generatedOffset")) != before+count) die("Wrong replay identity or clocks");
    const char *names[] = {"probabilities","generatedNext"};
    for (size_t k = 0; k < 2; k++) {
        JV *q = field(j,names[k],JA);
        if (q->n != 256) die("Incomplete next-byte tree");
        double sum = 0;
        uint32_t greedy = 0;
        for (uint32_t i = 0; i < 256; i++) {
            sum += replayMass(q,i);
            if (q->a[i]->d > q->a[greedy]->d) greedy = i;
        }
        if (!(fabs(1.0-sum) <= 256.0*DBL_EPSILON) || (!k && natural(jGet(j,"greedy")) != greedy))
            die("Invalid distribution or greedy byte");
        JV *bytes = field(j,k ? "generated" : "source",JA), *probs = field(j,k ? "generatedProbabilities" : "sourceProbabilities",JA);
        JV *history = field(j,k ? "generatedHistory" : "sourceHistory",JA);
        if (bytes->n != (k ? count : actual) || probs->n != bytes->n || history->n < bytes->n)
            die("Missing playback data");
        for (size_t i = 0; i < bytes->n; i++) {
            uint32_t byte = natural(bytes->a[i]);
            double mass = replayMass(probs,i);
            if (!(mass > 0.0) || byte >= 256 || natural(history->a[history->n-bytes->n+i]) != byte ||
                (!i && prior && replayMass(field(prior,names[k],JA),byte) != mass))
                die("Incorrect realized mass or feedback");
            if (!k) {
                JV *loss = field(j,"losses",JA);
                if (loss->n != actual || loss->a[i]->k != JD || loss->a[i]->d != -log2(mass))
                    die("Incorrect byte log score");
            }
        }
    }
    uint32_t cursor = start+actual;
    double total = field(j,"totalLossBits",JD)->d;
    if (total < 0 || (!cursor && total != 0) ||
        (cursor == r->steps && total != -(double)r->total[lane])) die("Invalid replay total");
    if (cursor == r->steps) {
        field(j,"actual",JN); field(j,"lossBits",JN); field(j,"actualProbability",JN); field(j,"bitOne",JN); field(j,"realized",JN);
    } else {
        uint32_t byte = natural(jGet(j,"actual"));
        JV *conditional = field(j,"bitOne",JA), *path = field(j,"realized",JA), *probabilities = field(j,"probabilities",JA);
        if (byte >= TEXT_SYMBOLS || conditional->n != CHAR_BIT || path->n != TEXT_FACTORS) die("Missing realized factors");
        double product = 1.0;
        for (uint32_t d = 0; d < TEXT_FACTORS; d++) product *= replayMass(path,d);
        for (uint32_t d = 0; d < CHAR_BIT; d++) {
            uint32_t span = TEXT_SYMBOLS >> d, start = byte & ~(span-1u);
            double zero = 0, one = 0;
            for (uint32_t i = 0; i < span/2; i++) {
                zero += replayMass(probabilities,start+i);
                one += replayMass(probabilities,start+span/2+i);
            }
            double q = replayMass(conditional,d);
            if (!(one+zero > 0.0) || fabs(q-one/(one+zero)) > span*DBL_EPSILON) die("Incorrect conditional mass");
        }
        if (!(product > 0.0) || product != replayMass(field(j,"probabilities",JA),byte) ||
            product != field(j,"actualProbability",JD)->d || -log2(product) != field(j,"lossBits",JD)->d)
            die("Realized factors do not match forecast");
    }
    return j;
}

static void checkPlayback(Rec *r, const char *binary, const char *proof) {
    char digest[65], path[PATH_MAX], temp[PATH_MAX];
    shaFile(proof,digest);
    snprintf(path,sizeof path,"%s/text-playback.json",r->root);
    const EBlk *b = rBlk(r,"Text");
    if (isKind(path,S_IFREG)) {
        JV *j = jFile(path);
        if (strcmp(field(j,"proofSHA256",JS)->s,digest) || natural(jGet(j,"seeds")) != OAK_SEEDS)
            die("Playback evidence changed");
        jFree(j);
        return;
    }
    if (!HAS_ACTIVE) die("Missing verified Text playback");
    uint32_t window = natural(jGet(r->meta,"window"));
    for (size_t i = 0; i < OAK_SEEDS; i++) {
        if (isKind(pf("%s/cancel",ACTIVE),0)) die("CANCELLED");
        uint32_t lane = b->base+i;
        char *av[] = {(char *)binary, "text", r->root, pf("%u",r->seeds[lane]), NULL};
        int in[2], out[2];
        if (pipe(in) || pipe(out) || fcntl(in[1],F_SETFD,FD_CLOEXEC) || fcntl(out[0],F_SETFD,FD_CLOEXEC))
            die("Cannot open replay pipes");
        pid_t pid = spawnProc(av,REPO,in[0],out[1],-1,false,false);
        close(in[0]); close(out[1]);
        FILE *write = fdopen(in[1],"w"), *read = fdopen(out[0],"r");
        if (!write || !read) die("Cannot open replay stream");
        JV *empty = playbackRequest(write,read,r,lane,0,NULL,0,window);
        JV *first = playbackRequest(write,read,r,lane,0,empty,1,window);
        uint32_t cursor = natural(jGet(empty,"nextRule"));
        JV *rule = playbackRequest(write,read,r,lane,cursor,NULL,0,window);
        JV *event = field(rule,"rule",JO);
        if (natural(jGet(event,"start")) >= natural(jGet(event,"end")) ||
            natural(jGet(event,"end")) + natural(jGet(event,"distance")) != cursor ||
            natural(jGet(event,"depth")) >= 8) die("Invalid causal rule span");
        JV *partial = playbackRequest(write,read,r,lane,cursor,rule,1,window);
        JV *full = playbackRequest(write,read,r,lane,cursor,partial,window-1,window);
        JV *reset = playbackRequest(write,read,r,lane,cursor,NULL,window,window);
        const char *keys[] = {"generatedHistory","sourceHistory","probabilities","generatedNext"};
        for (size_t k=0;k<sizeof keys/sizeof *keys;k++) equalArray(full,reset,keys[k]);
        uint32_t mid = r->steps/2u + r->seeds[lane];
        JV *interior = playbackRequest(write,read,r,lane,mid,NULL,0,window);
        JV *forward = playbackRequest(write,read,r,lane,mid,interior,window,window);
        JV *again = playbackRequest(write,read,r,lane,mid,NULL,window,window);
        for (size_t k=0;k<sizeof keys/sizeof *keys;k++) equalArray(forward,again,keys[k]);
        jFree(interior); jFree(forward); jFree(again);
        JV *penultimate = playbackRequest(write,read,r,lane,r->steps-1,NULL,0,window);
        JV *beyond = playbackRequest(write,read,r,lane,r->steps-1,penultimate,2,window);
        JV *end = playbackRequest(write,read,r,lane,r->steps,NULL,0,window);
        equalArray(beyond,end,"probabilities");
        JV *more = playbackRequest(write,read,r,lane,r->steps,end,1,window);
        JV *rewound = playbackRequest(write,read,r,lane,0,NULL,0,window);
        equalArray(empty,rewound,"probabilities");
        jFree(empty); jFree(first); jFree(rule); jFree(partial); jFree(full); jFree(reset);
        jFree(penultimate); jFree(beyond); jFree(end); jFree(more); jFree(rewound);
        fclose(write); fclose(read);
        int status;
        if (waitpid(pid,&status,0) != pid || !WIFEXITED(status) || WEXITSTATUS(status)) die("Playback failed");
    }
    snprintf(temp,sizeof temp,"%s.%d.partial",path,(int)getpid());
    const char *data = pf("{\"proofSHA256\":\"%s\",\"seeds\":%u,\"checks\":[\"identity\",\"normalization\",\"argmax\","
                          "\"chain rule\",\"branch feedback\",\"interior prompt\",\"per-draw sampling\",\"seek and chunk invariance\",\"rule span\",\"source end\",\"continuation past end\"]}\n",
                          digest,OAK_SEEDS);
    writeAll(temp,data,strlen(data));
    if (rename(temp,path)) die("Cannot attach playback evidence");
    printf("Verified continuous playback, seeking and post-source writing for %s across %u seeds\n",r->pol,OAK_SEEDS);
}

static void ensureInference(const char *tree, const char *engine, Rec *oak) {
    (void)tree; (void)engine;
    JV *links = jFile(pf("%s/baselines.json", oak->root));
    RCache cache = {0};
    ReplayCost cost[BOOK_ORACLE+1] = {0};
    for (size_t p = BOOK_OAK; p <= BOOK_ORACLE; p++) {
        const char *name = textPolicies[p];
        Rec *r = p == BOOK_OAK ? oak : rcGet(&cache, field(field(links,name,JO),"Text",JS)->s);
        if (strcmp(r->pol,name) || r->steps != OAK_STEPS) die("Wrong replay policy or horizon");
        checkTextStream(r, oak);
        char dir[PATH_MAX], proof[PATH_MAX], evidence[65], binary[PATH_MAX], measured[65];
        snprintf(dir,sizeof dir,"%s/text-state",r->root);
        snprintf(proof,sizeof proof,"%s/proof.json",dir);
        refEngine(r, binary);
        shaFile(binary, measured);
        historyProof(r, evidence);
        const char *env = field(field(rSrc(r),"envs",JO),"Text",JS)->s;
        const char *policy = field(rSrc(r),"policyDigest",JS)->s;
        if (strcmp(env, field(field(rSrc(oak),"envs",JO),"Text",JS)->s)) die("Changed Text input");
        if (!isKind(dir, 0)) {
            if (!HAS_ACTIVE) die("Missing replay proof for %s. Queue ./fleet inference %s", name, baseOf(oak->root));
            if (isKind(pf("%s/cancel", ACTIVE), 0)) die("CANCELLED");
            char stage[PATH_MAX], tmp[PATH_MAX], info[PATH_MAX], verified[65];
            snprintf(stage,sizeof stage,"%s/.%s-%s", r->root, baseOf(ACTIVE),name);
            if (mkdir(stage,0755)) die("Cannot stage replay proof");
            snprintf(info,sizeof info,"%s/audit.json",stage);
            snprintf(tmp,sizeof tmp,"%s/proof.json",stage);
            printf("Verifying %s full source and self-fed replay against %s\n", name, r->root);
            fflush(stdout);
            char *av[] = {binary,"replay","inference",r->root,stage,NULL};
            supervise(av);
            JV *review = jFile(info);
            ReplayCost check = {0};
            verifyAudit(r,stage,review,&check);
            if (p && memcmp(cost->visible,check.visible,sizeof check.visible)) die("Changed peer observations");
            historyProof(r,verified);
            if (strcmp(verified,evidence)) die("Recording changed during replay");
            FILE *f = fopen(tmp,"wx");
            if (!f) die("Cannot write replay proof");
            char *result = readAll(info,NULL);
            fprintf(f,"{\"recording\":\"%s\",\"policy\":\"%s\",\"rewardsSHA256\":\"%s\",\"textDigest\":\"%s\","
                      "\"policyDigest\":\"%s\",\"recordedBinarySHA256\":\"%s\",\"audit\":%s}\n",
                    baseOf(r->root),name,evidence,env,policy,measured,result);
            free(result); jFree(review);
            if (ferror(f) || fclose(f) || unlink(info) || rename(stage,dir)) die("Cannot attach replay proof");
        }
        JV *doc = jFile(proof);
        if (strcmp(field(doc,"recording",JS)->s,baseOf(r->root)) || strcmp(field(doc,"policy",JS)->s,name) ||
            strcmp(field(doc,"rewardsSHA256",JS)->s,evidence) || strcmp(field(doc,"policyDigest",JS)->s,policy) ||
            strcmp(field(doc,"textDigest",JS)->s,env) || strcmp(field(doc,"recordedBinarySHA256",JS)->s,measured))
            die("Changed replay evidence %s", name);
        verifyAudit(r,dir,field(doc,"audit",JO),cost+p);
        checkPlayback(r,binary,proof);
        printf("Authenticated %s, 32 complete streams, %u windows\n%s\n",name,r->nEnd,proof);
        jFree(doc);
    }
    char output[PATH_MAX], tmp[PATH_MAX];
    snprintf(output, sizeof output, "%s/text-replay.json", oak->root);
    snprintf(tmp, sizeof tmp, "%s.%d.partial", output, (int)getpid());
    FILE *f = fopen(tmp, "wx");
    if (!f) die("Peer cost report");
    fprintf(f, "{\"recording\":\"%s\",\"bytes\":%u,\"generatedBytesPerPeer\":%u,\"transitionsPerByte\":%u,"
               "\"cost\":\"Thread CPU per full replay. Online and private share the initial empty-prefix action, then process every categorical outcome on their respective clocks. Online includes source updates and scoring. Private generates from the empty prompt. Wall includes independent direct-policy verification and seek storage. Tree queries for display are separate.\","
               "\"policies\":[\n", baseOf(oak->root), OAK_SEEDS*OAK_STEPS, OAK_SEEDS*OAK_STEPS, TEXT_FACTORS);
    for (size_t p = BOOK_OAK; p <= BOOK_ORACLE; p++) {
        const char *name = textPolicies[p];
        const char *id = p ? field(field(links, name, JO), "Text", JS)->s : baseOf(oak->root);
        const ReplayCost *r = cost + p;
        if (memcmp(cost->visible, r->visible, sizeof r->visible)) die("Changed replay inputs %s", name);
        double relative = (r->bpb - cost[BOOK_RANDOM].bpb) / (cost[BOOK_ORACLE].bpb - cost[BOOK_RANDOM].bpb);
        if (!isfinite(relative)) die("Invalid Text normalization");
        fprintf(f, "%s{\"policy\":\"%s\",\"recording\":\"%s\",\"onlineCpuSeconds\":%.12g,\"inferenceCpuSeconds\":%.12g,"
                   "\"replayWallSeconds\":%.12g,\"bitsPerByte\":%.12g,\"bytePerplexity\":%.12g,"
                   "\"fullStreamRelative\":%.12g}", p ? ",\n" : "",name,id,r->online,r->inference,r->wall,r->bpb,exp2(r->bpb),relative);
        printf("%-7s %8.3f online CPU s  %8.3f generation CPU s  %8.3f verified replay s\n", name,r->online,r->inference,r->wall);
    }
    if (fputs("]}\n", f) < 0 || ferror(f) || fclose(f)) die("Cannot save peer costs");
    if (isKind(output, 0)) {
        if (!filesEq(tmp, output)) die("Changed peer costs");
        if (unlink(tmp)) die("Cannot release temporary cost report");
    } else if (rename(tmp, output)) die("Cannot attach peer costs");
    printf("Four policies matched every recorded Text stream. Only Laplace's demon has perfect knowledge.\n%s\n", output);
    rcFree(&cache);
    jFree(links);
}

static void runInference(const char *tree, Rec *best, char out[256]) {
    JV *job = jFile(pf("%s/job.json", ACTIVE));
    const char *id = field(job, "target", JS)->s;
    if (strlen(id) != 40 || strspn(id, "0123456789abcdef") != 40) die("Invalid recording");
    Rec *target = loadRec(pf("%s/%s", BENCH, id));
    char point[PATH_MAX], frozen[PATH_MAX];
    refEngine(target, point);
    size_t n;
    EMeta *ms = readCatalog(tree, point, &n);
    if (!rBlk(target,"Text")) die("Expected unified Text");
    if (strcmp(id, baseOf(best->root))) {
        refEngine(best, frozen);
        checkExpansion(best, frozen, tree, ms, n);
        checkSharedRewards(best, target);
    }
    checkFleet(target, ms, n);
    historyHost(tree, target);
    verifyCorpus(tree);
    JV *links = jFile(pf("%s/baselines.json", target->root));
    checkControls(target, ms, tree, links);
    reportText(target, false);
    ensureInference(tree, NULL, target);
    char *current = readLine(pf("%s/best", REPO));
    if (strcmp(current, baseOf(best->root))) die("Best changed during replay");
    free(current);
    for (size_t i = 0; i < n; i++) { free(ms[i].id); free(ms[i].cat); }
    free(ms); freeRec(target); jFree(job); jFree(links);
    snprintf(out, 256, "INFERENCE: four replay policies verified. No recording or speed change.");
}

static JV *historyPrefix(Rec *target, const Rec *ref, const EMeta *ms, const JV *links) {
    size_t count = target->nBlk - 1;
    if (count == ref->nBlk) return NULL;
    SV dirs = {0};
    listExt(pf("%s/history",BENCH),NULL,NULL,&dirs);
    JV *index = NULL;
    for (size_t i = 0; i < dirs.n && !index; i++) {
        const char *id = dirs.v[i];
        if (strlen(id) != 40 || strspn(id,"0123456789abcdef") != 40 || !isKind(pf("%s/history/%s/index.json",BENCH,id),S_IFREG)) continue;
        Rec *p = loadRec(pf("%s/%s",BENCH,id));
        bool match = p->nBlk == count && p->steps == target->steps && p->lanes == count * OAK_SEEDS &&
                     !memcmp(p->seeds,target->seeds,p->lanes * sizeof *p->seeds);
        for (size_t e = 0; match && e < count; e++)
            match = !strcmp(p->blks[e].id,ms[e].id) && !strcmp(field(field(rSrc(p),"envs",JO),ms[e].id,JS)->s,ms[e].dig);
        if (match) {
            checkFleet(p,ms,count);
            checkLinks(p,links);
            checkSharedRewards(p,target);
            checkTextStream(p,target);
            JV *priorLinks = jFile(pf("%s/baselines.json",p->root));
            for (int j = BOOK_PREVIOUS; j < BOOK_COUNT; j++)
                if (strcmp(field(field(priorLinks,textPolicies[j],JO),"Text",JS)->s,field(field(links,textPolicies[j],JO),"Text",JS)->s))
                    die("Historical Text control changed");
            jFree(priorLinks);
            index = jFile(pf("%s/history/%s/index.json",BENCH,id));
            if (strcmp(field(index,"target",JS)->s,id) || field(index,"subjects",JA)->n != HISTORY) die("Incomplete prefix history");
        }
        freeRec(p);
    }
    svFree(&dirs);
    if (!index) die("No verified history covers the first %zu environments with these exact sources, seeds and controls",count);
    return index;
}

static Rec *prefixSubject(const JV *prefix, size_t i, Rec *origin, const Rec *ref, const Rec *target, const EMeta *ms, const JV *links) {
    if (!prefix) return NULL;
    const JV *item = field(prefix,"subjects",JA)->a[i];
    const char *id = field(item,"recording",JS)->s;
    if (strcmp(field(item,"commit",JS)->s,milestones[i].commit) || strlen(id) != 40 || strspn(id,"0123456789abcdef") != 40)
        die("Invalid history prefix subject");
    char proof[65], snapshot[PATH_MAX];
    Rec *r = historyBlock(id);
    const char *path = r->root;
    historyProof(r,proof);
    if (strcmp(proof,field(item,"evidence",JS)->s)) die("Prefix evidence changed");
    checkFleet(r,ms,target->nBlk-1);
    checkRetained(origin,r,ref->nBlk);
    checkTextStream(r,target);
    checkLinks(r,links);
    if (!filesEq(pf("%s/baselines.json",path),pf("%s/%s/baselines.json",BENCH,field(prefix,"target",JS)->s)))
        die("Prefix controls changed");
    snprintf(snapshot,sizeof snapshot,"%s/source",path);
    if (i < FIRST_C) checkPort(i,origin,ref,snapshot);
    else {
        const char *deps[] = {"oak.c","geometry.h","lane.h"};
        for (size_t k=0; k<sizeof deps / sizeof *deps; k++) pinnedFile(milestones+i,deps[k],snapshot,NULL);
    }
    return r;
}

static void retainMetrics(Rec *archive, Rec **out, const char *cache) {
    Rec *r = *out;
    char path[PATH_MAX], temp[PATH_MAX];
    snprintf(path,sizeof path,"%s/meta.json",r->root);
    snprintf(temp,sizeof temp,"%s.partial",path);
    char *src = readAll(pf("%s/meta.json",archive->root),NULL), *dst = readAll(path,NULL);
    const char *p = src, *q = dst, *marker = "\"metrics\": [";
    FILE *f = fopen(temp,"wb");
    if (!f) die("Cannot assemble retained lane diagnostics");
    for (size_t e = 0; e < archive->nBlk; e++) {
        if (!archive->blks[e].metrics) continue;
        const char *a = strstr(p,marker), *b = strstr(q,marker);
        if (!a || !b || !r->blks[e].metrics || archive->blks[e].metrics->n != OAK_SEEDS || r->blks[e].metrics->n != OAK_SEEDS)
            die("Missing retained metrics");
        a += strlen(marker); b += strlen(marker);
        const char *u = a, *v = b;
        jFree(jVal(&u)); jFree(jVal(&v));
        if (u-a != v-b || memcmp(a,b,u-a)) die("First-seed diagnostics differ for %s",archive->blks[e].id);
        p = a-1;
        jFree(jVal(&p));
        fwrite(q,1,(size_t)(b-q),f);
        fwrite(a,1,(size_t)(p-a),f);
        q = b-1;
        jFree(jVal(&q));
    }
    fputs(q,f);
    if (ferror(f) || fclose(f) || rename(temp,path)) die("Cannot finalize retained diagnostics");
    free(src); free(dst);
    *out = readRecording(r->root,cache);
    freeRec(r);
}

static void runHistory(const char *tree, Rec *best, char out[256]) {
    const char *keeper = baseOf(best->root);
    JV *job = jFile(pf("%s/job.json", ACTIVE));
    const char *evaluation = field(job,"target",JS)->s;
    if (strlen(evaluation) != 40 || strspn(evaluation, "0123456789abcdef") != 40) die("Invalid target");
    if (strcmp(keeper, milestones[HISTORY].archive) && strcmp(keeper, evaluation))
        die("History requires the current complete lineup or its protected extension");
    Rec *ref = loadRec(pf("%s/%s", BENCH, milestones[HISTORY].archive));
    Rec *target = loadRec(pf("%s/%s", BENCH, evaluation));
    char frozen[PATH_MAX], point[PATH_MAX], work[PATH_MAX], directory[PATH_MAX], link[PATH_MAX];
    refEngine(ref, frozen); refEngine(target, point);
    snprintf(directory, sizeof directory, "%s/history/%s", BENCH, evaluation);
    snprintf(work, sizeof work, "%s/subject", tree);
    snprintf(link, sizeof link, "%s/baselines.json", target->root);
    mkdirP(directory);
    mkdirP(pf("%s/history/blocks", BENCH));
    char controls[65]; shaFile(link, controls);
    size_t n;
    EMeta *ms = readCatalog(tree, point, &n);
    if (n <= ref->nBlk || strcmp(ms[ref->nBlk].id,"Text")) die("Expected the unified Text extension");
    checkExpansion(ref, frozen, tree, ms, n);
    historyHost(tree, target);
    checkFleet(target, ms, n);
    checkSharedRewards(ref, target);
    verifyCorpus(tree);
    JV *links = jFile(link);
    checkControls(target, ms, tree, links);
    checkLinks(ref, links);
    JV *prefix = historyPrefix(target,ref,ms,links);
    reportText(target, false);
    ensureInference(tree, NULL, target);
    printf("Historical subjects only. No promotion, new reference, or inferred timings. Target %s\n", evaluation);
    char ids[HISTORY][65] = {{0}}, proofs[HISTORY][65] = {{0}};
    char index[PATH_MAX], temp[PATH_MAX];
    snprintf(index, sizeof index, "%s/index.json", directory);
    JV *prior = isKind(index, S_IFREG) ? jFile(index) : NULL;
    JV *items = prior ? field(prior, "subjects", JA) : NULL;
    if (prior && (strcmp(field(prior, "target", JS)->s, evaluation) || items->n > HISTORY))
        die("Mismatched history collection");
    const char *inputs[] = {"Sources"};
    size_t matched = 0;
    for (size_t i = 0; i < HISTORY; i++) {
        if (isKind(pf("%s/cancel", ACTIVE), 0)) die("CANCELLED");
        const Milestone *m = milestones + i;
        const char *cache = i < FIRST_C ? portCache(i) : i == FIRST_C ? earliestCache : m->archive;
        Rec *archive = i == FIRST_C ? firstKernelCache(ms,ref->nBlk+1,links) : loadRec(pf("%s/%s", BENCH, m->archive));
        if (i > FIRST_C) {
            checkFleet(archive, ms, ref->nBlk);
            checkLinks(archive, links);
            char saved[PATH_MAX];
            refEngine(archive, saved);
        }
        if (i < FIRST_C) preparePort(i, tree, work, archive, ref, cache);
        else prepareSubject(i, tree, work, i == FIRST_C ? NULL : archive, ref);
        Rec *base = prefixSubject(prefix,i,archive,ref,target,ms,links);
        if (base) {
            freeRec(archive);
            archive = base;
            cache = baseOf(base->root);
            char path[PATH_MAX], digest[65], expected[65];
            snprintf(path,sizeof path,"%s/%s",BENCH,cache);
            if (!isKind(path,0) && clonefile(base->root,path,0)) die("Cannot materialize prefix");
            Rec *cached = readRecording(path,field(base->meta,"cacheFrom",JS)->s);
            historyProof(cached,digest);
            historyProof(base,expected);
            if (strcmp(digest,expected)) die("Incompatible prefix cache");
            freeRec(cached);
        }
        printf("Subject %s, %s, %.9s, %s\n", HIST[i].date, HIST[i].era, m->commit, cache);
        char pd[65], root[PATH_MAX], engine[PATH_MAX], to[PATH_MAX];
        const JV *item = NULL;
        for (size_t k = 0; items && k < items->n; k++) if (!strcmp(field(items->a[k],"commit",JS)->s,m->commit)) {
            if (item) die("Duplicate history entry");
            item = items->a[k];
            matched++;
        }
        if (item) {
            const char *saved = field(item, "recording", JS)->s;
            if (strcmp(field(item, "commit", JS)->s, m->commit) || strlen(saved) != 40 || strspn(saved, "0123456789abcdef") != 40)
                die("Invalid cached milestone");
            char snapshot[PATH_MAX];
            snprintf(snapshot, sizeof snapshot, "%s/history/blocks/%s/source", BENCH, saved);
            checkDiagnosticHost(work, snapshot);
            digestEntries(snapshot, inputs, 1, pd);
        } else digestEntries(work, inputs, 1, pd);
        const char *key = pf("%s/%s/%s/%d/%d/%u", controls, pd, cache ? cache : "", m->flags.fullLto, m->flags.base, OAK_STEPS);
        shaHex(key, strlen(key), ids[i]); ids[i][40] = 0;
        snprintf(root, sizeof root, "%s/history/blocks/%s", BENCH, ids[i]);
        snprintf(to, sizeof to, "%s/baselines.json", root);
        bool done = recDone(root);
        if (item && (strcmp(ids[i], field(item, "recording", JS)->s) || !done)) die("Invalid history recording");
        Rec *r;
        if (done) {
            printf("Reusing completed subject %s\n", ids[i]);
            r = readRecording(root, cache);
        } else {
            if (isKind(root, 0)) die("Incomplete historical recording %s", root);
            buildTree(work, false, m->flags, i < FIRST_C ? ports[i].object : NULL);
            snprintf(engine, sizeof engine, "%s/.build/oak", work);
            char *av[] = {engine, "envs", NULL}, *bv[] = {point, "envs", NULL}, *a = NULL, *b = NULL;
            if (runProc(av, REPO, &a, 1, false) || runProc(bv, REPO, &b, 1, false) || strcmp(a, b)) die("Historical catalog changed");
            free(a); free(b);
            r = recordRun(engine, "oak", root, ms, n, pd, work, NULL, 0u, cache);
        }
        if (strcmp(field(rSrc(r), "policyDigest", JS)->s, pd)) die("Historical source mismatch");
        checkFleet(r, ms, n);
        checkCachedWork(r, archive);
        if (base && !done) retainMetrics(base,&r,cache);
        checkTextStream(r, target);
        if (!isKind(to, 0)) copyFast(link, to);
        if (!filesEq(link, to)) die("Historical control links changed");
        reportText(r, !isKind(pf("%s/text-screen.json", root), 0));
        historyProof(r, proofs[i]);
        if (item && strcmp(proofs[i], field(item, "evidence", JS)->s)) die("History evidence mismatch");
        printf("Verified historical subject %.9s in %s\n", m->commit, root);
        freeRec(r); freeRec(archive);
    }
    char *current = readLine(pf("%s/best", REPO));
    if (strcmp(current, keeper)) die("Best changed");
    free(current);
    if (items && matched != items->n) die("Unrecognized historical subject");
    jFree(prior);
    snprintf(temp, sizeof temp, "%s.partial", index);
    FILE *f = fopen(temp, "wb");
    if (!f) die("Cannot create history index");
    fprintf(f, "{\"target\":\"%s\",\"subjects\":[\n",evaluation);
    for (size_t i = 0; i < HISTORY; i++)
        fprintf(f, "{\"commit\":\"%s\",\"recording\":\"%s\",\"evidence\":\"%s\"}%s\n",
                milestones[i].commit, ids[i], proofs[i], i+1 == HISTORY ? "" : ",");
    if (fputs("]}\n", f) < 0 || ferror(f) || fclose(f)) die("Cannot finish history index");
    if (matched == HISTORY && !filesEq(index, temp)) die("History index conflict");
    if (rename(temp, index)) die("Cannot store history index");
    selectSuite(best, target);
    jFree(prefix); jFree(job); jFree(links); freeRec(target); freeRec(ref);
    for (size_t i = 0; i < n; i++) { free(ms[i].id); free(ms[i].cat); }
    free(ms);
    snprintf(out, 256, "HISTORY: %u complete subjects including %u verified Metal ports. Best unchanged.", HISTORY+1, FIRST_C);
}

typedef struct { char env[96], cat[32]; double m[4]; } RadarRow;

static void radarMeans(const RadarRow *rows, size_t n, double ax[9][4], size_t ac[9]) {
    for (size_t e = 0; e < n; e++) {
        const RadarRow *r = rows + e;
        int c = 0;
        while (c < 8 && strcmp(r->cat, CT[c])) c++;
        if (c == 8) die("Invalid category %s", r->cat);
        ac[c]++; ac[8]++;
        for (int a = 0; a < 4; a++) {
            double score = (r->m[a] - r->m[3]) / (r->m[1] - r->m[3]);
            if (!isfinite(score)) die("Invalid radar row %s", r->env);
            ax[c][a] += score;
            ax[8][a] += score;
        }
    }
    for (int g = 0; g < 9; g++) {
        if (!ac[g]) die("Missing category");
        for (int a = 0; a < 4; a++) ax[g][a] /= (double)ac[g];
    }
}

static RadarStep subjectScores(const Rec *r, const Rec *target, const RadarRow *rows, RadarStep label) {
    if (r->steps != OAK_STEPS || r->lanes != r->nBlk * OAK_SEEDS || r->lanes > target->lanes ||
        memcmp(target->seeds, r->seeds, sizeof *r->seeds * r->lanes) ||
        r->nEnd != target->nEnd || memcmp(target->ends, r->ends, sizeof *r->ends * r->nEnd))
        die("Invalid milestone schedule %s", r->root);
    RadarRow *data = xmal(r->nBlk * sizeof *data);
    memcpy(data, rows, r->nBlk * sizeof *data);
    for (size_t i = 0; i < r->nBlk; i++) {
        const EBlk *b = &r->blks[i], *t = &target->blks[i];
        if (strcmp(b->id, t->id) || b->s0 != t->s0 || b->s1 != t->s1 ||
            b->obs != t->obs || b->actions != t->actions || b->box != t->box) die("Incompatible block %s", b->id);
        for (size_t k = 0; k < OAK_SEEDS; k++) if (r->health[b->base+k] != UINT32_MAX) die("Unhealthy milestone %s", b->id);
        data[i].m[0] = meanA(r->radar + b->base, OAK_SEEDS);
    }
    double ax[9][4] = {{0}};
    size_t ac[9] = {0};
    radarMeans(data, r->nBlk, ax, ac);
    label.overall = ax[8][0];
    for (int i = 0; i < 8; i++) label.axes[i] = ax[i][0];
    free(data);
    return label;
}

static void printAxes(FILE *f, const RadarStep *s) {
    fprintf(f, ",%.17g", s->overall);
    for (int j = 0; j < 8; j++) fprintf(f, ",%.17g", s->axes[j]);
}

static int measuredTimeline(Rec *oak, const RadarRow *rows, RadarStep *chart) {
    const char *evaluation = baseOf(oak->root);
    char dir[PATH_MAX], index[PATH_MAX], path[PATH_MAX], temp[PATH_MAX];
    snprintf(dir, sizeof dir, "%s/history/%s", BENCH, evaluation);
    snprintf(index, sizeof index, "%s/index.json", dir);
    snprintf(path, sizeof path, "%s/milestones.csv", oak->root);
    snprintf(temp, sizeof temp, "%s.%d.partial", path, (int)getpid());
    JV *doc = jFile(index);
    JV *subjects = field(doc, "subjects", JA);
    if (strcmp(field(doc, "target", JS)->s, evaluation) || subjects->n != HISTORY)
        die("Historical index mismatch");
    char binary[PATH_MAX], source[PATH_MAX];
    refEngine(oak, binary);
    snprintf(source, sizeof source, "%s/source", oak->root);
    size_t n;
    EMeta *ms = readCatalog(source, binary, &n);
    checkFleet(oak, ms, n);
    Rec *ref = loadRec(pf("%s/%s", BENCH, milestones[HISTORY].archive));
    if (n <= ref->nBlk || !rBlk(oak, "Text")) die("Expected the unified Text recording");
    checkSharedRewards(ref, oak);
    JV *links = jFile(pf("%s/baselines.json", oak->root));
    checkControls(oak, ms, source, links);
    JV *prefix = historyPrefix(oak,ref,ms,links);
    FILE *f = fopen(temp, "wb");
    if (!f) die("Cannot write milestone provenance");
    fputs("date,kernelContributor,kernelCommit,language,publishedStepsPerSecond,", f);
    for (int a = 0; a < 2; a++) {
        size_t count = a ? n : ref->nBlk;
        if (a) fputs("evaluationContributor,status,",f);
        fprintf(f,"recording%zu,recording%zuStepsPerSecond,",count,count);
        if (a) fputs("retainedLanes,recheckedLanes,newLanes,",f);
        fprintf(f,"recording%zuEvidenceSHA256,score%zu,",count,count);
        for (int g = 0; g < 8; g++) fprintf(f,"%s%zu,",CT[g],count);
    }
    fprintf(f,"recordingPath,scoring,controls,kernelURL,kernelSource,kernelSHA256,declaredOriginalRecording,"
              "historicalStepsPerSecond,archiveEvidence,recording%zuSourceSHA256,recording%zuTextLossSHA256,"
              "recording%zuStartedUTC,recording%zuFinishedUTC,portSource,portSHA256,portObjectSHA256,portBinarySHA256,"
              "recordingBinarySHA256,controlsSHA256,historicalRateBasis\n",n,n,n,n);
    char controls[65];
    shaFile(pf("%s/baselines.json",oak->root),controls);
    int count = 0;
    for (size_t i = 0; i <= HISTORY; i++) {
        const Milestone *m = milestones + i;
        Rec *archive = i != FIRST_C ? loadRec(pf("%s/%s", BENCH, m->archive)) : NULL;
        RadarStep origin = i < HISTORY ? HIST[i] : (RadarStep){"Dec 17, 2026", "Gemini Neon", "#3b82f6", archive->sps, 0, {0}};
        char evidence[65] = "", kernelHash[65], inference[65] = "", sourceHash[65] = "", started[32] = "", finished[32] = "";
        const char *file = i >= FIRST_C ? "Sources/oak.c" : i ? "Sources/OakKernel.metal" : "Sources/Kernels.metal";
        char *kernel = milestoneBlob(m, file);
        shaHex(kernel, strlen(kernel), kernelHash);
        free(kernel);
        char *declared = NULL;
        if (i >= FIRST_C) {
            char *id = milestoneBlob(m, "best");
            declared = trimLine(id);
            free(id);
            if (strcmp(declared, i == FIRST_CACHED ? "3b4387c016138dd57e2cb692c5e3dbe870054ae8" : m->archive))
                die("Milestone recording mismatch %.9s", m->commit);
        }
        if (archive) {
            if (archive->nBlk != ref->nBlk) die("Wrong archival schedule");
            if (i >= FIRST_CACHED) {
                checkFleet(archive, ms, ref->nBlk);
                checkLinks(archive, links);
            }
            RadarStep check = subjectScores(archive, oak, rows, origin);
            if (i < HISTORY) {
                double precision = i < FIRST_C || i == 12 ? 1e-12 : i < 13 ? 0.00000051 : 0.000051;
                if (fabs(check.overall - origin.overall) > precision) die("Archived score mismatch %.9s", m->commit);
                for (int g = 0; g < 8; g++) if (fabs(check.axes[g] - origin.axes[g]) > precision)
                    die("Archived axis mismatch %.9s %s", m->commit, CT[g]);
            }
            origin = check;
            historyProof(archive, evidence);
        }
        fprintf(f, "\"%s\",\"%s\",%s,%s,%.3f,%s,%s,%s", origin.date, origin.era, m->commit, i < FIRST_C ? "Metal" : "C",
                origin.sps, archive ? m->archive : "", archive ? pf("%.3f", archive->sps) : "", evidence);
        printAxes(f, &origin);
        if (i > FIRST_CACHED && fabs(origin.sps - archive->sps) > 0.5) die("Milestone throughput mismatch %.9s", m->commit);
        fputs(",GPT 6.3 Astra,", f);
        const char *cache = i < FIRST_C ? portCache(i) : i == FIRST_C ? earliestCache : i < HISTORY ? m->archive : NULL;
        if (i == FIRST_C) archive = firstKernelCache(ms,ref->nBlk+1,links);
        Rec *r = oak;
        if (i < HISTORY) {
            Rec *base = prefixSubject(prefix,i,archive,ref,oak,ms,links);
            if (base) cache = baseOf(base->root);
            JV *item = subjects->a[i];
            const char *id = field(item,"recording",JS)->s;
            if (strcmp(m->commit, field(item,"commit",JS)->s) || strlen(id) != 40 || strspn(id,"0123456789abcdef") != 40)
                die("Invalid milestone index %zu", i);
            r = readRecording(pf("%s/history/blocks/%s", BENCH, id), cache);
            checkFleet(r, ms, n);
            checkTextStream(r, oak);
            checkCachedWork(r,base ? base : archive);
            freeRec(base);
            if (!filesEq(pf("%s/baselines.json", r->root), pf("%s/baselines.json", oak->root))) die("Historical baseline mismatch");
            historyProof(r, evidence);
            if (strcmp(evidence, field(item,"evidence",JS)->s)) die("Historical evidence changed");
        } else {
            checkSharedRewards(archive, oak);
            historyProof(r, evidence);
        }
        char snapshot[PATH_MAX];
        snprintf(snapshot, sizeof snapshot, "%s/source", r->root);
        if (i < FIRST_C) {
            checkPort(i,archive,ref,snapshot);
            if (!filesEq(pf("%s/History/ports/oak_%.9s.c",REPO,m->commit),pf("%s/Sources/oak.c",snapshot)))
                die("Project port differs from recording %.9s",m->commit);
        } else {
            pinnedFile(m, "oak.c", snapshot, NULL);
            pinnedFile(m, "geometry.h", snapshot, NULL);
            pinnedFile(m, "lane.h", snapshot, NULL);
        }
        snprintf(sourceHash, sizeof sourceHash, "%s", field(rSrc(r), "policyDigest", JS)->s);
        shaFile(pf("%s/text-loss.json", r->root), inference);
        snprintf(started, sizeof started, "%s", field(r->meta, "startedAt", JS)->s);
        snprintf(finished, sizeof finished, "%s", field(r->meta, "finishedAt", JS)->s);
        RadarStep s = subjectScores(r, oak, rows, origin);
        chart[count++] = s;
        fprintf(f, "%s,%s,%s,%zu,%zu,%u,%s", i == HISTORY ? "full recording reused" : cache ? "verified extension" : "full recording",
                baseOf(r->root), cache ? "" : pf("%.3f", r->sps), i == HISTORY ? (size_t)r->lanes : cache ? (n-1)*(OAK_SEEDS-1) : 0,
                cache ? n-1 : 0, i == HISTORY ? 0 : cache ? OAK_SEEDS : r->lanes, evidence);
        printAxes(f, &s);
        fprintf(f, ",%s", r->root);
        char measured[65];
        shaFile(pf("%s/oak",r->root),measured);
        if (i < HISTORY) freeRec(r);
        fprintf(f, ",\"32 seeds x 1M steps. Window-aligned radar display uses steps 899073 through 1000000.\",%s/baselines.json,"
                   "https://github.com/michaelDinelle/AlbertaPlanOaK/commit/%s,%s,%s,%s,%.3f,%s,%s,%s,%s,%s,", oak->root,
                m->commit, file, kernelHash, declared ? declared : "", origin.sps, i < FIRST_C ? "December 5 CPU port with matching object" :
                i == FIRST_C ? "published scores only" : i == FIRST_CACHED ? "matching kernel recording" : "original recording",
                sourceHash, inference, started, finished);
        if (i < FIRST_C) fprintf(f,"History/ports/oak_%.9s.c,%s,%s,%s,",m->commit,ports[i].source,ports[i].object,ports[i].binary);
        else fputs(",,,,",f);
        fprintf(f,"%s,%s,%s\n",measured,controls,i <= FIRST_CACHED ? "published milestone rate" : "recorded milestone rate");
        free(declared);
        freeRec(archive);
    }
    if (ferror(f) || fclose(f) || rename(temp, path)) die("Cannot store milestone provenance");
    printf("Historical evidence and coverage for %d comparable kernels\n%s\n", count, path);
    for (size_t i = 0; i < n; i++) { free(ms[i].id); free(ms[i].cat); }
    free(ms); freeRec(ref); jFree(links); jFree(doc); jFree(prefix);
    return count;
}

static void radarReadme(const Rec *oak, const char *url, const RadarStep *M, int current, size_t ne, const size_t ac[9], double ax[9][4], const double sps[4], const RadarRow *rs) {
    const char *recording = baseOf(oak->root);
    const char *dir = url ? REPO : oak->root;
    char *best = readLine(pf("%s/best", REPO));
    bool accepted = !strcmp(best, recording);
    free(best);
    if ((url && !accepted) || strcmp(oak->root, pf("%s/%s", BENCH, recording)) ||
        strlen(recording) != 40 || strspn(recording, "0123456789abcdef") != 40) die("Invalid radar recording");
    if (current < HISTORY || ne != ac[8] || M[current].overall != ax[8][0]) die("Incomplete radar timeline");
    for (int c = 0; c < 8; c++) if (M[current].axes[c] != ax[c][0]) die("Radar endpoint mismatch %s", CT[c]);
    char *rm = readAll(pf("%s/README.md", REPO), NULL);
    const char *mk = "<details>\n<summary>For Agents</summary>\n", *hd = strstr(rm, mk);
    const char *bf = strstr(rm, "butterfly.webp"), *bfClose = bf ? strstr(bf, "</p>") : NULL;
    const char *alb = strstr(rm, "[The Alberta Plan"), *fig = strstr(rm, "fc-stomp.png");
    if (!hd || !bfClose || !alb || !fig || bfClose >= alb || alb >= fig || fig >= hd) die("README radar slot");
    const char *path = pf("%s/README.md", dir), *tmp = pf("%s/.README.%d.md", dir, (int)getpid());
    FILE *rf = fopen(tmp, "wx");
    if (!rf) die("Cannot open README");
    if (url) {
        fwrite(rm, 1, (size_t)(bfClose - rm) + strlen("</p>"), rf);
        fprintf(rf, "\n\n%s\n\n", url);
        fwrite(alb, 1, (size_t)(hd - alb) + strlen(mk), rf);
    } else {
        fwrite(rm, 1, (size_t)(bf - rm), rf);
        fputs("../../", rf);
        fwrite(bf, 1, (size_t)(bfClose - bf) + strlen("</p>"), rf);
        fputs("\n\n[OaK evolution](oak-performance-radar.mp4)\n\n", rf);
        fwrite(alb, 1, (size_t)(fig - alb), rf);
        fputs("../../", rf);
        fwrite(fig, 1, (size_t)(hd - fig) + strlen(mk), rf);
    }
    fprintf(rf, "\n### OaK evolution\n\nNormalized score `(agent - random) / (oracle - random)` across all %zu environments "
                "(32 seeds x 1M steps, final 100k aligned to recording windows). The categories are ", ne);
    for (int i = 0; i < 8; i++) fprintf(rf, "%s`%s` (n=%zu)", i ? ", " : "", CT[i], ac[i]);
    fputs(".\n\nThe chart and table retain the original milestone rates. Measurement boundaries vary and some are undocumented. "
          "The fleet clock uses the published 7.84 billion-step scale. Baseline rates are lane-weighted harmonic means. "
          "The radar draws values below −0.25 at the center. The tables retain their numerical scores.\n\n", rf);
    if (current == HISTORY) {
        fprintf(rf, "The chart retains the published rate for %s (`%.7s`). GPT 6.3 Astra evaluated that kernel on the expanded suite. "
                    "The %s recording `%.7s` measured %s steps/s over %zu environments.",
                M[current].era, milestones[HISTORY].archive, accepted ? "adopted" : "local preview", recording, fmtCommas(sps[0]), ne);
    } else {
        fprintf(rf, "The current best `%.7s` measured %s steps/s over %zu environments.", recording, fmtCommas(sps[0]), ne);
    }
    if (!url) fputs(" See [milestone provenance](milestones.csv) for source, timing and coverage.", rf);
    fputs("\n\n", rf);
    fputs("| Date | Model | Steps/s | Overall | Control | Navigation | Memory | Decision | Prediction | World | Games | Puzzles |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n", rf);
    for (int i = 0; i <= current; i++) {
        fprintf(rf, "| %s | %s | %s | %.4f", M[i].date, M[i].era, fmtCommas(M[i].sps), M[i].overall);
        for (int c = 0; c < 8; c++) fprintf(rf, " | %.4f", M[i].axes[c]);
        fputs(" |\n", rf);
    }
    static const int BL_IDX[3] = { 2, 1, 3 };
    static const char *const BL_NM[3] = { "PPO", "Oracle", "Random" };
    for (int b = 0; b < 3; b++) {
        int a = BL_IDX[b];
        fprintf(rf, "| Baseline | %s | %s | %.4f", BL_NM[b], fmtCommas(sps[a]), ax[8][a]);
        for (int c = 0; c < 8; c++) fprintf(rf, " | %.4f", ax[c][a]);
        fputs(" |\n", rf);
    }
    fprintf(rf, "\n### %s recording (`%.7s`)\n\n| Environment | Category | OaK | Oracle | Random | PPO | Score |\n|---|---|---:|---:|---:|---:|---:|\n", accepted ? "Best" : "Local", recording);
    for (size_t e = 0u; e < ne; e++) fprintf(rf, "| %s | %s | %s | %s | %s | %s | %s |\n", rs[e].env, rs[e].cat, fmtVal(rs[e].m[0]), fmtVal(rs[e].m[1]), fmtVal(rs[e].m[3]), fmtVal(rs[e].m[2]), fmtVal((rs[e].m[0] - rs[e].m[3]) / (rs[e].m[1] - rs[e].m[3])));
    fputs("\n</details>\n", rf);
    int failed = ferror(rf);
    if (fclose(rf) || failed || rename(tmp, path)) { unlink(tmp); die("Cannot save README"); }
    free(rm);
    printf("%s\n", path);
}

static const char evaluatedSuite[] = "2d164ba811a59e8d3e8e4caede1ead1105c6aa13";

static bool sameEvaluation(Rec *r) {
    char root[PATH_MAX], hash[65];
    snprintf(root, sizeof root, "%s/%s", BENCH, evaluatedSuite);
    shaFile(pf("%s/baselines.json", r->root), hash);
    if (strcmp(hash, "a59415d1c92fdb587d7f66eb11ba5db4848c6ac50411d3a92c0acf5ff3d05153")) return false;
    if (!filesEq(pf("%s/ends.u32", r->root), pf("%s/ends.u32", root))) die("Changed recording windows");
    JV *src = jFile(pf("%s/sources.json", root));
    const JV *envs = field(src,"envs",JO);
    if (r->nBlk != envs->n) die("Changed environment coverage");
    for (size_t i = 0; i < r->nBlk; i++) {
        const char *id = r->blks[i].id;
        if (strcmp(field(envs,id,JS)->s,field(field(rSrc(r),"envs",JO),id,JS)->s))
            die("Changed environment with identical controls %s", id);
    }
    jFree(src);
    shaFile(pf("%s/history/%s/index.json", BENCH, evaluatedSuite), hash);
    if (strcmp(hash, "eefb842d33812bd3ce19df94cdae1ea9b5a491c0c715e633886397b665e073be")) die("Historical index mismatch");
    shaFile(pf("%s/milestones.csv", root), hash);
    if (strcmp(hash, "a458bc8e15cf55478ed98ccec563d805e55bd8fc6de118d380ef3d32a4bda62f")) die("Historical rows mismatch");
    return true;
}
static const struct {
    const char *recording, *commit, *digest;
    RadarStep step;
} promoted[] = {
    {"a8f77922f2a5750adeacf3d0f917079f34c0e563", "136fc441cc79857685fbb75fcd1153ad9aec91ff", "beb80e18a885f6869fa091ca0c1250ea7cae901bf661cc3c77976ec923a39b78", {"Dec 21, 2026", "GPT 6.3 Astra Persistent", "#14b8a6", 0, 0, {0}}},
    {"8ba6c3fad8c8230b832d7814f0bc96ee62a8d485", "5c0965494a835463e7b38ab983697b4844198f4c", "3a2d2ab695d28046f0ce07c6e5a3282bb6a33ee7b6409426218a6126e5964878", {"Dec 21, 2026", "GPT 6.3 Astra Persistent", "#14b8a6", 0, 0, {0}}},
    {"881d3d6bc5449ec3bd75987e8245d909737af83f", "38a2ed9b5b08d815bc7cf3830002dbfb4bd13f23", "f2efc4c8812bb30defddee76a3d1eb3cd3a90d098d159b2183f622e155e8c365", {"Dec 22, 2026", "GPT 6.3 Astra Persistent", "#14b8a6", 0, 0, {0}}},
    {"c3609efb8311017be9a99f28f3ff0c8b7a6d4928", "17e3fe834971cda250712f0c8c8a728ec7cf5e35", "f208202b9f3ac91f0e0e193f36cf60072367b720f98c2cec18480194c13b9851", {"Dec 22, 2026", "GPT 6.3 Astra Persistent", "#14b8a6", 0, 0, {0}}},
};
enum { PROMOTIONS = sizeof promoted / sizeof *promoted };

static void savedTimeline(RadarStep *chart, const char *data, size_t n, int current) {
    const char *start = strstr(data, ",publishedStepsPerSecond,"), *endScore = strstr(data, pf(",score%zu,",n));
    if (!start || !endScore || start >= endScore || !strchr(data,'\n') || endScore > strchr(data,'\n')) die("Invalid score columns");
    int gap = 0;
    for (const char *p = start + 1; p < endScore; p++) gap += *p == ',';
    const char *p = strchr(data, '\n');
    for (int i = 0; i <= current; i++) {
        int index = i - HISTORY - 1;
        RadarStep s = index >= 0 ? promoted[index].step : i < HISTORY ? HIST[i] : (RadarStep){"Dec 17, 2026", "Gemini Neon", "#3b82f6", 0, 0, {0}};
        const char *commit = index >= 0 ? promoted[index].commit : milestones[i].commit;
        const char *label = pf("\"%s\",\"%s\",%s,", s.date, s.era, commit);
        if (!p || strncmp(++p,label,strlen(label))) die("Changed milestone %d",i);
        p = strchr(p + strlen(label), ',');
        char *end = NULL;
        if (!p || (s.sps = strtod(p+1,&end)) <= 0 || !isfinite(s.sps) || *end != ',') die("Invalid milestone speed");
        p = end;
        for (int k = 0; k < gap && p; k++) p = strchr(p+1, ',');
        for (int k = 0; k <= 8; k++) {
            if (!p || *p != ',') die("Incomplete axes");
            double x = strtod(p+1,&end);
            if (end == p+1 || *end != ',' || !isfinite(x)) die("Invalid axis");
            if (k) s.axes[k-1] = x;
            else s.overall = x;
            p = end;
        }
        chart[i] = s;
        p = strchr(p, '\n');
    }
    if (!p || p[1]) die("Extra milestones");
}

static char *recordedCommit(const Rec *r) {
    const char *id = baseOf(r->root);
    char *log = NULL;
    char *cmd[] = {"git","--no-replace-objects","log","--reverse","--format=%H",pf("-S%s", id),"--","best",NULL};
    if (runProc(cmd,REPO,&log,1,false)) die("Cannot verify promotion");
    if (log && *log) {
        log[strcspn(log,"\r\n")] = 0;
        Milestone m = {.commit=log, .archive=id};
        char *declared = milestoneBlob(&m,"best");
        declared[strcspn(declared,"\r\n")] = 0;
        if (strcmp(declared,id)) die("Promotion commit mismatch");
        free(declared);
        const char *source = pf("%s/source",r->root);
        pinnedFile(&m,"oak.c",source,NULL);
        pinnedFile(&m,"geometry.h",source,NULL);
        pinnedFile(&m,"lane.h",source,NULL);
        pinnedFile(&m,"envs/branch.h",source,NULL);
        return log;
    }
    free(log);
    char *best = readLine(pf("%s/best",REPO));
    if (strcmp(best,id)) die("Uncommitted recording is not the promoted best");
    free(best);
    historyHost(REPO,r);
    return xdup("");
}
static void appendPromotion(Rec *r, const RadarStep *s, const char *ledger) {
    const char *id = baseOf(r->root);
    char proof[65], source[65], binary[65], loss[65], controls[65];
    char *commit = recordedCommit(r);
    historyProof(r,proof);
    shaFile(pf("%s/source/Sources/oak.c",r->root),source);
    shaFile(pf("%s/oak",r->root),binary);
    shaFile(pf("%s/text-loss.json",r->root),loss);
    shaFile(pf("%s/baselines.json",r->root),controls);
    const char *url = *commit ? pf("https://github.com/michaelDinelle/AlbertaPlanOaK/commit/%s",commit) : "";
    const char *path = pf("%s/milestones.csv",r->root), *temp = pf("%s.%d.partial",path,(int)getpid());
    FILE *f = fopen(temp,"wb");
    if (!f) die("Cannot append radar milestone");
    fputs(ledger,f);
    fprintf(f,"\"%s\",\"%s\",%s,C,%.3f",s->date,s->era,commit,s->sps);
    for (int i = 0; i < 12; i++) fputc(',',f);
    fprintf(f,",%s,full recording,%s,%.3f,0,0,%u,%s",s->era,id,s->sps,r->lanes,proof);
    printAxes(f,s);
    fprintf(f,",%s,\"32 seeds x 1M steps. Window-aligned radar display uses steps 899073 through 1000000.\","
              "%s/baselines.json,%s,Sources/oak.c,%s,%s,%.3f,original recording,%s,%s,%s,%s,,,,,%s,%s,recorded milestone rate\n",
            r->root,r->root,url,source,id,s->sps,field(rSrc(r),"policyDigest",JS)->s,loss,
            field(r->meta,"startedAt",JS)->s,field(r->meta,"finishedAt",JS)->s,binary,controls);
    if (ferror(f) || fclose(f) || rename(temp,path)) die("Cannot save milestone");
    free(commit);
}

static void cmdRadar(bool local, const char *recording) {
    static const char *const PN[3] = {"oracle","ppo","random"};
    char *protected = readLine(pf("%s/best", REPO));
    char *best = recording ? xdup(recording) : suiteId(protected);
    if (!local && strcmp(best,protected)) die("Only an adopted suite can publish. Use ./fleet radar --local");
    free(protected);
    if (strlen(best) != 40 || strspn(best, "0123456789abcdef") != 40) die("Invalid recording id");
    Rec *oak = loadRec(pf("%s/%s", BENCH, best));
    if (strcmp(oak->pol, "oak") || oak->steps != OAK_STEPS || oak->lanes != oak->nBlk * OAK_SEEDS) die("Radar requires a full fleet");
    JV *lk = jFile(pf("%s/%s/baselines.json", BENCH, best)); RCache rc = {0};
    EMeta *catalog = currentCatalog(oak);
    size_t ne = oak->nBlk; RadarRow *rs = xcal(ne, sizeof *rs); double sps[4] = { oak->sps, 0, 0, 0 };
    for (int pi = 0; pi < 3; pi++) {
        struct { char nm[128]; double ln; Rec *r; } pl[64]; size_t np = 0u;
        for (size_t e = 0u; e < ne; e++) {
            const EBlk *b = &oak->blks[e]; const char *rn = field(field(lk, PN[pi], JO), b->id, JS)->s;
            Rec *f = rcGet(&rc, rn); const EBlk *pb = rBlk(f, b->id);
            if (!pb || strcmp(f->pol, PN[pi]) || f->steps != oak->steps || pb->s0 != b->s0 || pb->s1 != b->s1 ||
                pb->obs != b->obs || pb->actions != b->actions || pb->box != b->box || b->s1 - b->s0 + 1u != OAK_SEEDS ||
                strcmp(field(field(rSrc(oak), "envs", JO), b->id, JS)->s, field(field(rSrc(f), "envs", JO), b->id, JS)->s))
                die("Radar baseline mismatch %s %s", PN[pi], b->id);
            rs[e].m[pi + 1] = meanA(f->radar + pb->base, pb->s1 - pb->s0 + 1u);
            size_t k = 0u; while (k < np && strcmp(pl[k].nm, rn)) k++;
            if (k == np) { snprintf(pl[np].nm, 128u, "%s", rn); pl[np].ln = 0.0; pl[np++].r = f; }
            pl[k].ln += (double)(b->s1 - b->s0 + 1u);
        }
        double tl = 0.0, tt = 0.0; for (size_t k = 0u; k < np; k++) { tl += pl[k].ln; tt += pl[k].ln / pl[k].r->sps; } sps[pi + 1] = tl / tt;
    }
    for (size_t e = 0u; e < ne; e++) { const EBlk *b = &oak->blks[e]; snprintf(rs[e].env, 96u, "%s", b->id); rs[e].m[0] = meanA(oak->radar + b->base, b->s1 - b->s0 + 1u); snprintf(rs[e].cat, sizeof rs[e].cat, "%s", catalog[e].cat); }
    ensureInference(NULL, NULL, oak);
    jFree(lk); rcFree(&rc);
    double ax[9][4] = {{0}}, axPpo[8]; size_t ac[9] = {0};
    radarMeans(rs, ne, ax, ac);
    for (int i = 0; i < 8; i++) axPpo[i] = ax[i][2];
    RadarStep M[HISTORY+PROMOTIONS+2] = {0};
    int current = HISTORY;
    const char *kernel = milestones[HISTORY].archive;
    if (sameEvaluation(oak)) {
        if (strcmp(best,evaluatedSuite) && strcmp(best,"46a97c58400e410c2d981d671a3da3c3c7ce6e3f")) {
            for (int i = 0; i < PROMOTIONS; i++) {
                kernel = promoted[i].recording;
                current++;
                if (!strcmp(best,kernel)) break;
            }
        }
        const char *file = pf("%s/%s/milestones.csv", BENCH, current == HISTORY ? evaluatedSuite : kernel);
        if (current > HISTORY) {
            char hash[65];
            shaFile(file,hash);
            if (strcmp(hash,promoted[current-HISTORY-1].digest)) die("Promoted milestone ledger mismatch");
        }
        char *ledger = readAll(file, NULL);
        savedTimeline(M,ledger,ne,current);
        printf("Reused %d verified milestones for %zu environments\n", current+1, ne);
        if (!strcmp(best,"eaba56804dca7fd58312d7d9fa8bdaba9e709b67")) {
            kernel = best;
            M[++current] = subjectScores(oak,oak,rs,(RadarStep){"Dec 22, 2026", "GPT 6.3 Astra Persistent", "#14b8a6", oak->sps, 0, {0}});
            appendPromotion(oak,M+current,ledger);
        } else {
            if (strcmp(best,kernel) && strcmp(best,evaluatedSuite) && strcmp(best,"46a97c58400e410c2d981d671a3da3c3c7ce6e3f")) die("Missing promoted kernel attribution");
            if (ax[8][0] != M[current].overall) die("Historical endpoint mismatch");
            for (int i = 0; i < 8; i++) if (ax[i][0] != M[current].axes[i]) die("Changed radar axis %s",CT[i]);
            if (current == HISTORY && strcmp(best,evaluatedSuite)) writeAll(pf("%s/milestones.csv", oak->root), ledger, strlen(ledger));
        }
        free(ledger);
    } else {
        if (!isKind(pf("%s/history/%s/index.json", BENCH, best), S_IFREG)) die("Missing history for this evaluation");
        if (measuredTimeline(oak, rs, M) != current+1) die("Incomplete radar timeline");
    }
    M[current].date = "Current best";
    const char *dir = local ? oak->root : REPO;
    const char *name = "oak-performance-radar";
    char *mp4 = xdup(pf("%s/%s.mp4", dir, name)), *tmpMp4 = xdup(pf("%s/.%s.%d.mp4", dir, name, (int)getpid()));
    writeRadarMp4(tmpMp4, M, current + 1, ac, axPpo, ax[8][2], sps[2], kernel);
    if (rename(tmpMp4, mp4)) { unlink(tmpMp4); free(tmpMp4); die("rename mp4"); }
    struct stat ms = {0}; stat(mp4, &ms);
    if (local) {
        radarReadme(oak, NULL, M, current, ne, ac, ax, sps, rs);
        for (int g = 0; g < 9; g++) printf("%-11s n=%3zu  OaK %+.6f  Oracle %+.3f  PPO %+.6f  Random %+.3f\n", g < 8 ? CT[g] : "all", ac[g], ax[g][0], ax[g][1], ax[g][2], ax[g][3]);
        printf("Local radar for %u lanes, %.3f steps/s\n%s\n", oak->lanes, oak->sps, mp4);
        free(tmpMp4); free(mp4); free(best); free(rs); freeRec(oak);
        return;
    }
    char sha[65]; shaFile(mp4, sha);
    char *videoUrl = uploadRadarMp4(mp4, sha);
    free(tmpMp4); free(mp4);
    radarReadme(oak, videoUrl, M, current, ne, ac, ax, sps, rs);
    for (int g = 0; g < 9; g++) printf("%-11s n=%3zu  OaK %+.3f  Oracle %+.3f  PPO %+.3f  Random %+.3f\n", g < 8 ? CT[g] : "all", ac[g], ax[g][0], ax[g][1], ax[g][2], ax[g][3]);
    printf("radar: oak-performance-radar.mp4 (%.1f KB, 1920x1040 @ 60fps, H.264 +faststart)\n", (double)ms.st_size / 1024.0);
    printf("url:   %s\n", videoUrl);
    free(videoUrl); free(best); free(rs); freeRec(oak);
}

int main(int argc, char **argv) {
    char raw[PATH_MAX], self[PATH_MAX], cp[PATH_MAX], src[PATH_MAX]; uint32_t sz = sizeof raw;
    if (_NSGetExecutablePath(raw, &sz) || !realpath(raw, self)) die("self"); snprintf(cp, sizeof cp, "%s", self); if (!realpath(dirname(cp), REPO)) die("repo");
    snprintf(BENCH, sizeof BENCH, "%s/.oak-benchmarks", REPO); snprintf(src, sizeof src, "%s/fleet.c", REPO); struct stat sS, sE;
    if (!stat(src, &sS) && !stat(self, &sE) && (sS.st_mtimespec.tv_sec > sE.st_mtimespec.tv_sec || (sS.st_mtimespec.tv_sec == sE.st_mtimespec.tv_sec && sS.st_mtimespec.tv_nsec > sE.st_mtimespec.tv_nsec))) {
        char tmp[PATH_MAX]; snprintf(tmp, sizeof tmp, "%s.rebuild.%d", self, (int)getpid()); char *cc[] = { "clang","-O3","-mcpu=apple-m4","-std=c11","-fno-fast-math","-ffp-contract=off","-Wall","-Wextra",src,"-lm","-lpthread","-framework","CoreGraphics","-framework","CoreText","-framework","CoreFoundation","-o",tmp,NULL };
        if (runProc(cc, REPO, NULL, 0, false) || rename(tmp, self)) { unlink(tmp); die("self-rebuild"); } execv(self, argv); die("execv");
    }
    const char *verb = argc > 1 ? argv[1] : "judge";
    if (!strcmp(verb, "build")) {
        buildTree(REPO, true, (BuildFlags){0}, NULL);
        return 0;
    }
    if (!strcmp(verb, "radar")) {
        if (argc > 4 || (argc > 2 && strcmp(argv[2], "--local"))) die("usage: ./fleet radar [--local [recording]]");
        cmdRadar(argc > 2, argc == 4 ? argv[3] : NULL);
        return 0;
    }
    if (!strcmp(verb, "serve")) { cmdServe(); return 0; }
    const char *historical = NULL;
    if (!strcmp(verb, "history") || !strcmp(verb, "inference")) {
        if (argc > 3) die("usage: ./fleet %s [recording]", verb);
        historical = argc == 3 ? argv[2] : suiteId(readLine(pf("%s/best", REPO)));
        if (strlen(historical) != 40 || strspn(historical, "0123456789abcdef") != 40) die("Invalid recording id");
        Rec *target = loadRec(pf("%s/%s", BENCH, historical));
        if (target->steps != OAK_STEPS || target->lanes != target->nBlk * OAK_SEEDS ||
            strcmp(target->pol, "oak") || !rBlk(target, "Text")) die("Specify a completed unified Text recording with ./fleet %s <recording>", verb);
        currentCatalog(target);
        if (!strcmp(verb, "history") && sameEvaluation(target)) {
            printf("Verified suite history %s already covers this recording. No job queued.\n", evaluatedSuite);
            freeRec(target);
            return 0;
        }
        freeRec(target);
    }
    if (!strcmp(verb,"preview") && argc != 2) die("usage: ./fleet preview");
    if (!isTiming(verb) && strcmp(verb, "judge") && strcmp(verb, "adopt") && strcmp(verb, "preview") && !historical) die("usage: ./fleet [judge|try|probe|trace|adopt|preview|history|inference|build|radar|serve]");
    mkdirP(pf("%s/.build/queue", REPO)); char nm[64], ts[32], st[PATH_MAX], job[PATH_MAX];
    snprintf(nm, sizeof nm, "%llu-%s", (unsigned long long)timeNs(), verb); snprintf(st, sizeof st, "%s/.build/queue/.%s", REPO, nm); snprintf(job, sizeof job, "%s/.build/queue/%s", REPO, nm);
    snapTree(pf("%s/tree", st), historical ? pf("%s/%s/source", BENCH, historical) : REPO);
    if (historical) copyFast(src, pf("%s/tree/fleet.c",st));
    if (!strcmp(verb,"history")) copyTree(pf("%s/History/ports",REPO),pf("%s/tree/History/ports",st));
    stampNow(ts);
    const char *jb = pf("{\"verb\": \"%s\", \"submitted\": \"%s\"%s}\n", verb, ts, historical ? pf(", \"target\": \"%s\"", historical) : "");
    writeAll(pf("%s/job.json", st), jb, strlen(jb));
    if (rename(st, job)) die("rename job");
    if (!wakeRunner(self)) printf("queued %s as %s; run from un-niced shell\n", verb, nm); else if (isTiming(verb)) followJob(job, self);
    else printf("queued %s as %s; its log is .build/queue/%s/log and the verdict lands in .oak-benchmarks/verdicts.log\n", verb, nm, nm);
    return 0;
}
