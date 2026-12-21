#ifndef OAK_WASM_ARM_NEON_H
#define OAK_WASM_ARM_NEON_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

typedef int8_t int8x8_t __attribute__((ext_vector_type(8)));
typedef uint8_t uint8x8_t __attribute__((ext_vector_type(8)));
typedef int16_t int16x4_t __attribute__((ext_vector_type(4)));
typedef uint16_t uint16x4_t __attribute__((ext_vector_type(4)));
typedef int32_t int32x2_t __attribute__((ext_vector_type(2)));
typedef uint32_t uint32x2_t __attribute__((ext_vector_type(2)));
typedef int64_t int64x1_t __attribute__((ext_vector_type(1)));
typedef uint64_t uint64x1_t __attribute__((ext_vector_type(1)));
typedef float float32x2_t __attribute__((ext_vector_type(2)));

typedef int8_t int8x16_t __attribute__((ext_vector_type(16)));
typedef uint8_t uint8x16_t __attribute__((ext_vector_type(16)));
typedef int16_t int16x8_t __attribute__((ext_vector_type(8)));
typedef uint16_t uint16x8_t __attribute__((ext_vector_type(8)));
typedef int32_t int32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t uint32x4_t __attribute__((ext_vector_type(4)));
typedef int64_t int64x2_t __attribute__((ext_vector_type(2)));
typedef uint64_t uint64x2_t __attribute__((ext_vector_type(2)));
typedef float float32x4_t __attribute__((ext_vector_type(4)));

typedef struct { uint8x16_t val[2]; } uint8x16x2_t;
typedef struct { uint8x16_t val[3]; } uint8x16x3_t;
typedef struct { uint8x16_t val[4]; } uint8x16x4_t;
typedef struct { uint32x4_t val[4]; } uint32x4x4_t;
typedef struct { float32x4_t val[2]; } float32x4x2_t;
typedef struct { float32x4_t val[3]; } float32x4x3_t;
typedef struct { float32x4_t val[4]; } float32x4x4_t;

static inline uint32_t oak_wasm_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float oak_wasm_u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static inline uint32_t oak_wasm_crc32cw(uint32_t c, uint32_t d) {
    c ^= d;
    for (int i = 0; i < 32; i++) c = (c >> 1) ^ (0x82F63B78u & -(c & 1u));
    return c;
}
static inline uint32_t oak_wasm_crc32cd(uint32_t c, uint64_t d) {
    c = oak_wasm_crc32cw(c, (uint32_t)d);
    return oak_wasm_crc32cw(c, (uint32_t)(d >> 32));
}
#define __builtin_arm_crc32cw oak_wasm_crc32cw
#define __builtin_arm_crc32cd oak_wasm_crc32cd

static inline int8x16_t vreinterpretq_s8_u8(uint8x16_t a) { int8x16_t r; memcpy(&r, &a, 16); return r; }
static inline uint8x16_t vreinterpretq_u8_s8(int8x16_t a) { uint8x16_t r; memcpy(&r, &a, 16); return r; }
static inline int8x16_t vreinterpretq_s8_u16(uint16x8_t a) { int8x16_t r; memcpy(&r, &a, 16); return r; }
static inline uint8x16_t vreinterpretq_u8_u16(uint16x8_t a) { uint8x16_t r; memcpy(&r, &a, 16); return r; }
static inline uint8x16_t vreinterpretq_u8_u32(uint32x4_t a) { uint8x16_t r; memcpy(&r, &a, 16); return r; }
static inline uint8x16_t vreinterpretq_u8_u64(uint64x2_t a) { uint8x16_t r; memcpy(&r, &a, 16); return r; }
static inline int16x8_t vreinterpretq_s16_u16(uint16x8_t a) { int16x8_t r; memcpy(&r, &a, 16); return r; }
static inline uint16x8_t vreinterpretq_u16_s16(int16x8_t a) { uint16x8_t r; memcpy(&r, &a, 16); return r; }
static inline uint16x8_t vreinterpretq_u16_s8(int8x16_t a) { uint16x8_t r; memcpy(&r, &a, 16); return r; }
static inline uint16x8_t vreinterpretq_u16_u8(uint8x16_t a) { uint16x8_t r; memcpy(&r, &a, 16); return r; }
static inline uint16x8_t vreinterpretq_u16_u32(uint32x4_t a) { uint16x8_t r; memcpy(&r, &a, 16); return r; }
static inline int32x4_t vreinterpretq_s32_u16(uint16x8_t a) { int32x4_t r; memcpy(&r, &a, 16); return r; }
static inline uint32x4_t vreinterpretq_u32_f32(float32x4_t a) { uint32x4_t r; memcpy(&r, &a, 16); return r; }
static inline uint32x4_t vreinterpretq_u32_s32(int32x4_t a) { uint32x4_t r; memcpy(&r, &a, 16); return r; }
static inline uint32x4_t vreinterpretq_u32_u16(uint16x8_t a) { uint32x4_t r; memcpy(&r, &a, 16); return r; }
static inline uint32x4_t vreinterpretq_u32_u64(uint64x2_t a) { uint32x4_t r; memcpy(&r, &a, 16); return r; }
static inline uint32x4_t vreinterpretq_u32_u8(uint8x16_t a) { uint32x4_t r; memcpy(&r, &a, 16); return r; }
static inline uint64x2_t vreinterpretq_u64_u32(uint32x4_t a) { uint64x2_t r; memcpy(&r, &a, 16); return r; }
static inline uint64x2_t vreinterpretq_u64_u8(uint8x16_t a) { uint64x2_t r; memcpy(&r, &a, 16); return r; }
static inline float32x4_t vreinterpretq_f32_s32(int32x4_t a) { float32x4_t r; memcpy(&r, &a, 16); return r; }
static inline float32x4_t vreinterpretq_f32_u32(uint32x4_t a) { float32x4_t r; memcpy(&r, &a, 16); return r; }
static inline uint8x8_t vreinterpret_u8_s8(int8x8_t a) { uint8x8_t r; memcpy(&r, &a, 8); return r; }
static inline uint64x1_t vreinterpret_u64_u8(uint8x8_t a) { uint64x1_t r; memcpy(&r, &a, 8); return r; }

static inline int8x8_t vdup_n_s8(int8_t v) { return (int8x8_t){v,v,v,v,v,v,v,v}; }
static inline uint8x8_t vdup_n_u8(uint8_t v) { return (uint8x8_t){v,v,v,v,v,v,v,v}; }
static inline uint32x2_t vdup_n_u32(uint32_t v) { return (uint32x2_t){v,v}; }
static inline int8x16_t vdupq_n_s8(int8_t v) { return (int8x16_t){v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v}; }
static inline uint8x16_t vdupq_n_u8(uint8_t v) { return (uint8x16_t){v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v}; }
static inline int16x8_t vdupq_n_s16(int16_t v) { return (int16x8_t){v,v,v,v,v,v,v,v}; }
static inline uint16x8_t vdupq_n_u16(uint16_t v) { return (uint16x8_t){v,v,v,v,v,v,v,v}; }
static inline int32x4_t vdupq_n_s32(int32_t v) { return (int32x4_t){v,v,v,v}; }
static inline uint32x4_t vdupq_n_u32(uint32_t v) { return (uint32x4_t){v,v,v,v}; }
static inline int64x2_t vdupq_n_s64(int64_t v) { return (int64x2_t){v,v}; }
static inline uint64x2_t vdupq_n_u64(uint64_t v) { return (uint64x2_t){v,v}; }
static inline float32x4_t vdupq_n_f32(float v) { return (float32x4_t){v,v,v,v}; }
#define vdup_lane_f32(a, l) ((float32x2_t){(a)[l], (a)[l]})
#define vdupq_laneq_u32(a, l) vdupq_n_u32((a)[l])
#define vdupq_laneq_u64(a, l) vdupq_n_u64((a)[l])
static inline uint8x8_t vcreate_u8(uint64_t v) { uint8x8_t r; memcpy(&r, &v, 8); return r; }

static inline int8x8_t vld1_s8(const int8_t *p) { int8x8_t r; memcpy(&r, p, 8); return r; }
static inline uint8x8_t vld1_u8(const uint8_t *p) { uint8x8_t r; memcpy(&r, p, 8); return r; }
static inline uint32x2_t vld1_u32(const uint32_t *p) { uint32x2_t r; memcpy(&r, p, 8); return r; }
static inline float32x2_t vld1_f32(const float *p) { float32x2_t r; memcpy(&r, p, 8); return r; }
#define vld1_lane_u8(p, v, l) ({ uint8x8_t _t = (v); _t[l] = *(p); _t; })
static inline int8x16_t vld1q_s8(const int8_t *p) { int8x16_t r; memcpy(&r, p, 16); return r; }
static inline uint8x16_t vld1q_u8(const uint8_t *p) { uint8x16_t r; memcpy(&r, p, 16); return r; }
static inline int16x8_t vld1q_s16(const int16_t *p) { int16x8_t r; memcpy(&r, p, 16); return r; }
static inline uint16x8_t vld1q_u16(const uint16_t *p) { uint16x8_t r; memcpy(&r, p, 16); return r; }
static inline int32x4_t vld1q_s32(const int32_t *p) { int32x4_t r; memcpy(&r, p, 16); return r; }
static inline uint32x4_t vld1q_u32(const uint32_t *p) { uint32x4_t r; memcpy(&r, p, 16); return r; }
static inline uint64x2_t vld1q_u64(const uint64_t *p) { uint64x2_t r; memcpy(&r, p, 16); return r; }
static inline float32x4_t vld1q_f32(const float *p) { float32x4_t r; memcpy(&r, p, 16); return r; }
static inline float32x4_t vld1q_dup_f32(const float *p) { return vdupq_n_f32(*p); }
static inline uint8x16x2_t vld1q_u8_x2(const uint8_t *p) { return (uint8x16x2_t){{vld1q_u8(p), vld1q_u8(p + 16)}}; }
static inline uint8x16x3_t vld1q_u8_x3(const uint8_t *p) { return (uint8x16x3_t){{vld1q_u8(p), vld1q_u8(p + 16), vld1q_u8(p + 32)}}; }
static inline uint8x16x4_t vld1q_u8_x4(const uint8_t *p) { return (uint8x16x4_t){{vld1q_u8(p), vld1q_u8(p + 16), vld1q_u8(p + 32), vld1q_u8(p + 48)}}; }
static inline float32x4x2_t vld2q_f32(const float *p) {
    float32x4x2_t r;
    for (int i = 0; i < 4; i++) { r.val[0][i] = p[2 * i]; r.val[1][i] = p[2 * i + 1]; }
    return r;
}

static inline void vst1_u8(uint8_t *p, uint8x8_t v) { memcpy(p, &v, 8); }
static inline void vst1_u32(uint32_t *p, uint32x2_t v) { memcpy(p, &v, 8); }
static inline void vst1q_u8(uint8_t *p, uint8x16_t v) { memcpy(p, &v, 16); }
static inline void vst1q_u16(uint16_t *p, uint16x8_t v) { memcpy(p, &v, 16); }
static inline void vst1q_s32(int32_t *p, int32x4_t v) { memcpy(p, &v, 16); }
static inline void vst1q_u32(uint32_t *p, uint32x4_t v) { memcpy(p, &v, 16); }
static inline void vst1q_u64(uint64_t *p, uint64x2_t v) { memcpy(p, &v, 16); }
static inline void vst1q_f32(float *p, float32x4_t v) { memcpy(p, &v, 16); }
static inline void vst2q_f32(float *p, float32x4x2_t v) {
    for (int i = 0; i < 4; i++) { p[2 * i] = v.val[0][i]; p[2 * i + 1] = v.val[1][i]; }
}
static inline void vst3q_f32(float *p, float32x4x3_t v) {
    for (int i = 0; i < 4; i++) { p[3 * i] = v.val[0][i]; p[3 * i + 1] = v.val[1][i]; p[3 * i + 2] = v.val[2][i]; }
}
static inline void vst4q_f32(float *p, float32x4x4_t v) {
    for (int i = 0; i < 4; i++) { p[4 * i] = v.val[0][i]; p[4 * i + 1] = v.val[1][i]; p[4 * i + 2] = v.val[2][i]; p[4 * i + 3] = v.val[3][i]; }
}
static inline void vst4q_u32(uint32_t *p, uint32x4x4_t v) {
    for (int i = 0; i < 4; i++) { p[4 * i] = v.val[0][i]; p[4 * i + 1] = v.val[1][i]; p[4 * i + 2] = v.val[2][i]; p[4 * i + 3] = v.val[3][i]; }
}

#define vgetq_lane_u8(v, l) ((v)[l])
#define vgetq_lane_u16(v, l) ((v)[l])
#define vgetq_lane_u32(v, l) ((v)[l])
#define vgetq_lane_u64(v, l) ((v)[l])
#define vget_lane_u64(v, l) ((v)[l])
#define vget_lane_f32(v, l) ((v)[l])
#define vsetq_lane_u16(val, vec, l) ({ uint16x8_t _t = (vec); _t[l] = (val); _t; })
#define vsetq_lane_u32(val, vec, l) ({ uint32x4_t _t = (vec); _t[l] = (val); _t; })

static inline uint8x8_t vget_low_u8(uint8x16_t a) { return __builtin_shufflevector(a, a, 0,1,2,3,4,5,6,7); }
static inline uint8x8_t vget_high_u8(uint8x16_t a) { return __builtin_shufflevector(a, a, 8,9,10,11,12,13,14,15); }
static inline int8x8_t vget_low_s8(int8x16_t a) { return __builtin_shufflevector(a, a, 0,1,2,3,4,5,6,7); }
static inline int16x4_t vget_low_s16(int16x8_t a) { return __builtin_shufflevector(a, a, 0,1,2,3); }
static inline uint16x4_t vget_low_u16(uint16x8_t a) { return __builtin_shufflevector(a, a, 0,1,2,3); }
static inline uint16x4_t vget_high_u16(uint16x8_t a) { return __builtin_shufflevector(a, a, 4,5,6,7); }
static inline uint32x2_t vget_low_u32(uint32x4_t a) { return __builtin_shufflevector(a, a, 0, 1); }
static inline float32x2_t vget_low_f32(float32x4_t a) { return __builtin_shufflevector(a, a, 0, 1); }

static inline uint8x16_t vcombine_u8(uint8x8_t lo, uint8x8_t hi) { return __builtin_shufflevector(lo, hi, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15); }
static inline int8x16_t vcombine_s8(int8x8_t lo, int8x8_t hi) { return __builtin_shufflevector(lo, hi, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15); }
static inline uint32x4_t vcombine_u32(uint32x2_t lo, uint32x2_t hi) { return __builtin_shufflevector(lo, hi, 0, 1, 2, 3); }
static inline float32x4_t vcombine_f32(float32x2_t lo, float32x2_t hi) { return __builtin_shufflevector(lo, hi, 0, 1, 2, 3); }

static inline uint8x8_t vadd_u8(uint8x8_t a, uint8x8_t b) { return a + b; }
static inline uint8x8_t vsub_u8(uint8x8_t a, uint8x8_t b) { return a - b; }
static inline int8x16_t vaddq_s8(int8x16_t a, int8x16_t b) { return a + b; }
static inline uint8x16_t vaddq_u8(uint8x16_t a, uint8x16_t b) { return a + b; }
static inline int16x8_t vaddq_s16(int16x8_t a, int16x8_t b) { return a + b; }
static inline uint16x8_t vaddq_u16(uint16x8_t a, uint16x8_t b) { return a + b; }
static inline int32x4_t vaddq_s32(int32x4_t a, int32x4_t b) { return a + b; }
static inline uint32x4_t vaddq_u32(uint32x4_t a, uint32x4_t b) { return a + b; }
static inline int8x16_t vsubq_s8(int8x16_t a, int8x16_t b) { return a - b; }
static inline uint8x16_t vsubq_u8(uint8x16_t a, uint8x16_t b) { return a - b; }
static inline int16x8_t vsubq_s16(int16x8_t a, int16x8_t b) { return a - b; }
static inline int32x4_t vsubq_s32(int32x4_t a, int32x4_t b) { return a - b; }
static inline uint32x4_t vsubq_u32(uint32x4_t a, uint32x4_t b) { return a - b; }
static inline float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { return a - b; }
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return a * b; }
static inline float32x4_t vmulq_n_f32(float32x4_t a, float b) { return a * vdupq_n_f32(b); }
static inline uint32x4_t vmulq_n_u32(uint32x4_t a, uint32_t b) { return a * vdupq_n_u32(b); }
static inline float32x4_t vdivq_f32(float32x4_t a, float32x4_t b) { return a / b; }
static inline float32x4_t vnegq_f32(float32x4_t a) { return -a; }
static inline int16x8_t vnegq_s16(int16x8_t a) { return -a; }
static inline int8x8_t vabs_s8(int8x8_t a) { int8x8_t r; for (int i=0;i<8;i++) r[i]=a[i]<0?(int8_t)-a[i]:a[i]; return r; }
static inline int16x8_t vabsq_s16(int16x8_t a) { int16x8_t r; for (int i=0;i<8;i++) r[i]=a[i]<0?(int16_t)-a[i]:a[i]; return r; }
static inline uint8x16_t vabdq_u8(uint8x16_t a, uint8x16_t b) { uint8x16_t r; for (int i=0;i<16;i++) r[i]=a[i]>b[i]?(uint8_t)(a[i]-b[i]):(uint8_t)(b[i]-a[i]); return r; }
static inline uint8x16_t vqaddq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)wasm_u8x16_add_sat((v128_t)a, (v128_t)b); }
static inline uint8x16_t vqsubq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)wasm_u8x16_sub_sat((v128_t)a, (v128_t)b); }
static inline uint32x4_t vqsubq_u32(uint32x4_t a, uint32x4_t b) { uint32x4_t r; for (int i=0;i<4;i++) r[i]=a[i]>b[i]?a[i]-b[i]:0u; return r; }
static inline uint8x16_t vmlaq_u8(uint8x16_t a, uint8x16_t b, uint8x16_t c) { return a + b * c; }
static inline uint16x8_t vmlaq_n_u16(uint16x8_t a, uint16x8_t b, uint16_t c) { return a + b * vdupq_n_u16(c); }
static inline float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { return __builtin_elementwise_fma(b, c, a); }
#define vfmaq_laneq_f32(a, b, c, l) __builtin_elementwise_fma((b), vdupq_n_f32((c)[l]), (a))

static inline uint8x8_t vand_u8(uint8x8_t a, uint8x8_t b) { return a & b; }
static inline uint8x8_t vorr_u8(uint8x8_t a, uint8x8_t b) { return a | b; }
static inline uint8x8_t vbsl_u8(uint8x8_t m, uint8x8_t a, uint8x8_t b) { return (a & m) | (b & ~m); }
static inline int8x16_t vandq_s8(int8x16_t a, int8x16_t b) { return a & b; }
static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { return a & b; }
static inline int16x8_t vandq_s16(int16x8_t a, int16x8_t b) { return a & b; }
static inline uint16x8_t vandq_u16(uint16x8_t a, uint16x8_t b) { return a & b; }
static inline int32x4_t vandq_s32(int32x4_t a, int32x4_t b) { return a & b; }
static inline uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) { return a & b; }
static inline uint64x2_t vandq_u64(uint64x2_t a, uint64x2_t b) { return a & b; }
static inline uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) { return a | b; }
static inline int16x8_t vorrq_s16(int16x8_t a, int16x8_t b) { return a | b; }
static inline uint16x8_t vorrq_u16(uint16x8_t a, uint16x8_t b) { return a | b; }
static inline uint32x4_t vorrq_u32(uint32x4_t a, uint32x4_t b) { return a | b; }
static inline uint64x2_t vorrq_u64(uint64x2_t a, uint64x2_t b) { return a | b; }
static inline uint8x16_t veorq_u8(uint8x16_t a, uint8x16_t b) { return a ^ b; }
static inline uint16x8_t veorq_u16(uint16x8_t a, uint16x8_t b) { return a ^ b; }
static inline uint32x4_t veorq_u32(uint32x4_t a, uint32x4_t b) { return a ^ b; }
static inline uint32x4_t veor3q_u32(uint32x4_t a, uint32x4_t b, uint32x4_t c) { return a ^ b ^ c; }
static inline uint8x16_t vmvnq_u8(uint8x16_t a) { return ~a; }
static inline uint16x8_t vmvnq_u16(uint16x8_t a) { return ~a; }
static inline uint32x4_t vmvnq_u32(uint32x4_t a) { return ~a; }
static inline uint8x16_t vbicq_u8(uint8x16_t a, uint8x16_t b) { return a & ~b; }
static inline uint16x8_t vbicq_u16(uint16x8_t a, uint16x8_t b) { return a & ~b; }
static inline uint32x4_t vbicq_u32(uint32x4_t a, uint32x4_t b) { return a & ~b; }
static inline uint64x2_t vbicq_u64(uint64x2_t a, uint64x2_t b) { return a & ~b; }
static inline uint8x16_t vornq_u8(uint8x16_t a, uint8x16_t b) { return a | ~b; }
static inline uint16x8_t vornq_u16(uint16x8_t a, uint16x8_t b) { return a | ~b; }
static inline uint32x4_t vornq_u32(uint32x4_t a, uint32x4_t b) { return a | ~b; }
static inline uint8x16_t vbslq_u8(uint8x16_t m, uint8x16_t a, uint8x16_t b) { return (a & m) | (b & ~m); }
static inline uint16x8_t vbslq_u16(uint16x8_t m, uint16x8_t a, uint16x8_t b) { return (a & m) | (b & ~m); }
static inline int32x4_t vbslq_s32(uint32x4_t m, int32x4_t a, int32x4_t b) { return (int32x4_t)(((uint32x4_t)a & m) | ((uint32x4_t)b & ~m)); }
static inline uint32x4_t vbslq_u32(uint32x4_t m, uint32x4_t a, uint32x4_t b) { return (a & m) | (b & ~m); }
static inline float32x4_t vbslq_f32(uint32x4_t m, float32x4_t a, float32x4_t b) { return vreinterpretq_f32_u32((vreinterpretq_u32_f32(a) & m) | (vreinterpretq_u32_f32(b) & ~m)); }

static inline uint8x8_t vceq_u8(uint8x8_t a, uint8x8_t b) { return (uint8x8_t)(a == b); }
static inline uint8x8_t vcge_u8(uint8x8_t a, uint8x8_t b) { return (uint8x8_t)(a >= b); }
static inline uint8x8_t vcle_u8(uint8x8_t a, uint8x8_t b) { return (uint8x8_t)(a <= b); }
static inline uint8x8_t vtst_u8(uint8x8_t a, uint8x8_t b) { return (uint8x8_t)((a & b) != (uint8x8_t){0}); }
static inline uint8x8_t vcltz_s8(int8x8_t a) { return (uint8x8_t)(a < (int8x8_t){0}); }
static inline uint8x16_t vceqq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)(a == b); }
static inline uint8x16_t vceqzq_u8(uint8x16_t a) { return (uint8x16_t)(a == vdupq_n_u8(0)); }
static inline uint16x8_t vceqzq_u16(uint16x8_t a) { return (uint16x8_t)(a == vdupq_n_u16(0)); }
static inline uint16x8_t vceqq_s16(int16x8_t a, int16x8_t b) { return (uint16x8_t)(a == b); }
static inline uint16x8_t vceqq_u16(uint16x8_t a, uint16x8_t b) { return (uint16x8_t)(a == b); }
static inline uint32x4_t vceqq_u32(uint32x4_t a, uint32x4_t b) { return (uint32x4_t)(a == b); }
static inline uint8x16_t vcgeq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)(a >= b); }
static inline uint16x8_t vcgeq_u16(uint16x8_t a, uint16x8_t b) { return (uint16x8_t)(a >= b); }
static inline uint32x4_t vcgeq_u32(uint32x4_t a, uint32x4_t b) { return (uint32x4_t)(a >= b); }
static inline uint8x16_t vcgtq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)(a > b); }
static inline uint16x8_t vcgtq_s16(int16x8_t a, int16x8_t b) { return (uint16x8_t)(a > b); }
static inline uint32x4_t vcgtq_u32(uint32x4_t a, uint32x4_t b) { return (uint32x4_t)(a > b); }
static inline uint32x4_t vcgtq_f32(float32x4_t a, float32x4_t b) { return (uint32x4_t)(a > b); }
static inline uint8x16_t vcleq_s8(int8x16_t a, int8x16_t b) { return (uint8x16_t)(a <= b); }
static inline uint8x16_t vcleq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)(a <= b); }
static inline uint16x8_t vcleq_u16(uint16x8_t a, uint16x8_t b) { return (uint16x8_t)(a <= b); }
static inline uint32x4_t vcleq_u32(uint32x4_t a, uint32x4_t b) { return (uint32x4_t)(a <= b); }
static inline uint8x16_t vcltq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)(a < b); }
static inline uint16x8_t vcltq_u16(uint16x8_t a, uint16x8_t b) { return (uint16x8_t)(a < b); }
static inline uint32x4_t vcltq_u32(uint32x4_t a, uint32x4_t b) { return (uint32x4_t)(a < b); }
static inline uint8x16_t vtstq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)((a & b) != vdupq_n_u8(0)); }
static inline uint16x8_t vtstq_u16(uint16x8_t a, uint16x8_t b) { return (uint16x8_t)((a & b) != vdupq_n_u16(0)); }
static inline uint32x4_t vtstq_u32(uint32x4_t a, uint32x4_t b) { return (uint32x4_t)((a & b) != vdupq_n_u32(0)); }
static inline uint32x4_t vcaltq_f32(float32x4_t a, float32x4_t b) {
    float32x4_t aa = __builtin_elementwise_abs(a), bb = __builtin_elementwise_abs(b);
    return (uint32x4_t)(aa < bb);
}

#define vshlq_n_u8(a, n) ((a) << (uint8_t)(n))
#define vshlq_n_u16(a, n) ((a) << (uint16_t)(n))
#define vshlq_n_u32(a, n) ((a) << (uint32_t)(n))
#define vshlq_n_s32(a, n) ((a) << (int32_t)(n))
#define vshrq_n_u8(a, n) ((a) >> (uint8_t)(n))
#define vshrq_n_s16(a, n) ((a) >> (int16_t)(n))
#define vshrq_n_u16(a, n) ((a) >> (uint16_t)(n))
#define vshrq_n_s32(a, n) ((a) >> (int32_t)(n))
#define vshrq_n_u32(a, n) ((a) >> (uint32_t)(n))
#define vsliq_n_u8(a, b, n) (((a) & (uint8_t)((1u << (n)) - 1u)) | (uint8x16_t)((b) << (uint8_t)(n)))
#define vsliq_n_u16(a, b, n) (((a) & (uint16_t)((1u << (n)) - 1u)) | (uint16x8_t)((b) << (uint16_t)(n)))
#define vsraq_n_u16(a, b, n) ((a) + ((b) >> (uint16_t)(n)))
#define vshrn_n_u16(a, n) ((uint8x8_t){(uint8_t)((a)[0]>>(n)),(uint8_t)((a)[1]>>(n)),(uint8_t)((a)[2]>>(n)),(uint8_t)((a)[3]>>(n)),(uint8_t)((a)[4]>>(n)),(uint8_t)((a)[5]>>(n)),(uint8_t)((a)[6]>>(n)),(uint8_t)((a)[7]>>(n))})
static inline uint16x8_t vmovl_u8(uint8x8_t a) { uint16x8_t r; for(int i=0;i<8;i++) r[i]=a[i]; return r; }
static inline int16x8_t vmovl_s8(int8x8_t a) { int16x8_t r; for(int i=0;i<8;i++) r[i]=a[i]; return r; }
static inline uint16x8_t vmovl_high_u8(uint8x16_t a) { return vmovl_u8(vget_high_u8(a)); }
static inline int16x8_t vmovl_high_s8(int8x16_t a) { int16x8_t r; for(int i=0;i<8;i++) r[i]=a[8+i]; return r; }
static inline uint32x4_t vmovl_u16(uint16x4_t a) { uint32x4_t r; for(int i=0;i<4;i++) r[i]=a[i]; return r; }
static inline int32x4_t vmovl_s16(int16x4_t a) { int32x4_t r; for(int i=0;i<4;i++) r[i]=a[i]; return r; }
static inline uint32x4_t vmovl_high_u16(uint16x8_t a) { uint32x4_t r; for(int i=0;i<4;i++) r[i]=a[4+i]; return r; }
static inline int32x4_t vmovl_high_s16(int16x8_t a) { int32x4_t r; for(int i=0;i<4;i++) r[i]=a[4+i]; return r; }
static inline uint8x8_t vmovn_u16(uint16x8_t a) { uint8x8_t r; for(int i=0;i<8;i++) r[i]=(uint8_t)a[i]; return r; }
static inline uint16x8_t vaddl_u8(uint8x8_t a, uint8x8_t b) { return vmovl_u8(a) + vmovl_u8(b); }
#define vshll_n_u16(a, n) (vmovl_u16(a) << (uint32_t)(n))
#define vshll_high_n_u16(a, n) (vmovl_high_u16(a) << (uint32_t)(n))
static inline uint16x8_t vshlq_u16(uint16x8_t a, int16x8_t b) { uint16x8_t r; for(int i=0;i<8;i++){int s=b[i]; r[i]=s>=0?(s>=16?0:(uint16_t)(a[i]<<s)):((-s)>=16?0:(uint16_t)(a[i]>>(-s)));} return r; }
static inline uint32x4_t vshlq_u32(uint32x4_t a, int32x4_t b) { uint32x4_t r; for(int i=0;i<4;i++){int s=b[i]; r[i]=s>=0?(s>=32?0:a[i]<<s):((-s)>=32?0:a[i]>>(-s));} return r; }
static inline uint64x2_t vshlq_u64(uint64x2_t a, int64x2_t b) { uint64x2_t r; for(int i=0;i<2;i++){int s=(int)b[i]; r[i]=s>=0?(s>=64?0:a[i]<<s):((-s)>=64?0:a[i]>>(-s));} return r; }

static inline uint64x2_t vmull_n_u32(uint32x2_t a, uint32_t b) { return (uint64x2_t){(uint64_t)a[0]*b, (uint64_t)a[1]*b}; }
static inline uint64x2_t vmull_high_n_u32(uint32x4_t a, uint32_t b) { return (uint64x2_t){(uint64_t)a[2]*b, (uint64_t)a[3]*b}; }

static inline uint64_t vcnt_u8(uint8x8_t a) {
    uint64_t x;
    memcpy(&x, &a, 8);
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    return (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
}
static inline uint8x16_t vcntq_u8(uint8x16_t a) { return (uint8x16_t)wasm_i8x16_popcnt((v128_t)a); }
static inline int32x4_t vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    for (int i = 0; i < 4; i++) acc[i] += (int32_t)a[4*i]*b[4*i] + (int32_t)a[4*i+1]*b[4*i+1] + (int32_t)a[4*i+2]*b[4*i+2] + (int32_t)a[4*i+3]*b[4*i+3];
    return acc;
}
static inline uint16x8_t vpadalq_u8(uint16x8_t acc, uint8x16_t a) {
    for (int i = 0; i < 8; i++) acc[i] += (uint16_t)a[2*i] + (uint16_t)a[2*i+1];
    return acc;
}
static inline uint8x8_t vmin_u8(uint8x8_t a, uint8x8_t b) { uint8x8_t r; for(int i=0;i<8;i++) r[i]=a[i]<b[i]?a[i]:b[i]; return r; }
static inline uint8x16_t vminq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)wasm_u8x16_min((v128_t)a, (v128_t)b); }
static inline uint8x16_t vmaxq_u8(uint8x16_t a, uint8x16_t b) { return (uint8x16_t)wasm_u8x16_max((v128_t)a, (v128_t)b); }
static inline int16x8_t vminq_s16(int16x8_t a, int16x8_t b) { return (int16x8_t)wasm_i16x8_min((v128_t)a, (v128_t)b); }
static inline int16x8_t vmaxq_s16(int16x8_t a, int16x8_t b) { return (int16x8_t)wasm_i16x8_max((v128_t)a, (v128_t)b); }
static inline uint32x4_t vminq_u32(uint32x4_t a, uint32x4_t b) { return (uint32x4_t)wasm_u32x4_min((v128_t)a, (v128_t)b); }
static inline float32x4_t vminq_f32(float32x4_t a, float32x4_t b) { return (float32x4_t)wasm_f32x4_min((v128_t)a, (v128_t)b); }
static inline float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) { return (float32x4_t)wasm_f32x4_max((v128_t)a, (v128_t)b); }

static inline uint8_t vaddv_u8(uint8x8_t a) { uint32_t s=0; for(int i=0;i<8;i++) s+=a[i]; return (uint8_t)s; }
static inline uint8_t vaddvq_u8(uint8x16_t a) { uint32_t s=0; for(int i=0;i<16;i++) s+=a[i]; return (uint8_t)s; }
static inline uint16_t vaddvq_u16(uint16x8_t a) { uint32_t s=0; for(int i=0;i<8;i++) s+=a[i]; return (uint16_t)s; }
static inline int32_t vaddvq_s32(int32x4_t a) { return a[0]+a[1]+a[2]+a[3]; }
static inline uint32_t vaddvq_u32(uint32x4_t a) { return a[0]+a[1]+a[2]+a[3]; }
static inline int32_t vaddlvq_s8(int8x16_t a) { int32_t s=0; for(int i=0;i<16;i++) s+=a[i]; return s; }
static inline uint16_t vaddlvq_u8(uint8x16_t a) { uint32_t s=0; for(int i=0;i<16;i++) s+=a[i]; return (uint16_t)s; }
static inline int32_t vaddlvq_s16(int16x8_t a) { int32_t s=0; for(int i=0;i<8;i++) s+=a[i]; return s; }
static inline uint8_t vmaxvq_u8(uint8x16_t a) { uint8_t m=a[0]; for(int i=1;i<16;i++) if(a[i]>m) m=a[i]; return m; }
static inline uint32_t vmaxvq_u32(uint32x4_t a) { uint32_t m=a[0]; for(int i=1;i<4;i++) if(a[i]>m) m=a[i]; return m; }
static inline float vmaxvq_f32(float32x4_t a) { float m=a[0]; for(int i=1;i<4;i++) if(a[i]>m) m=a[i]; return m; }
static inline uint8_t vminvq_u8(uint8x16_t a) { uint8_t m=a[0]; for(int i=1;i<16;i++) if(a[i]<m) m=a[i]; return m; }
static inline uint16_t vminvq_u16(uint16x8_t a) { uint16_t m=a[0]; for(int i=1;i<8;i++) if(a[i]<m) m=a[i]; return m; }
static inline uint32_t vminvq_u32(uint32x4_t a) { uint32_t m=a[0]; for(int i=1;i<4;i++) if(a[i]<m) m=a[i]; return m; }
static inline float vminvq_f32(float32x4_t a) { float m=a[0]; for(int i=1;i<4;i++) if(a[i]<m) m=a[i]; return m; }

static inline float32x2_t vpadd_f32(float32x2_t a, float32x2_t b) { return (float32x2_t){a[0]+a[1], b[0]+b[1]}; }
static inline float32x4_t vpaddq_f32(float32x4_t a, float32x4_t b) { return (float32x4_t){a[0]+a[1], a[2]+a[3], b[0]+b[1], b[2]+b[3]}; }
static inline uint8x16_t vpaddq_u8(uint8x16_t a, uint8x16_t b) {
    uint8x16_t r;
    for(int i=0;i<8;i++) { r[i]=(uint8_t)(a[2*i]+a[2*i+1]); r[8+i]=(uint8_t)(b[2*i]+b[2*i+1]); }
    return r;
}

static inline uint8x16_t vextq_u8_fn(uint8x16_t a, uint8x16_t b, int n) {
    uint8x16_t r;
    for (int i = 0; i < 16; i++) { int k = n + i; r[i] = k < 16 ? a[k] : b[k - 16]; }
    return r;
}
#define vextq_u8(a, b, n) vextq_u8_fn((a), (b), (n))
static inline uint32x4_t vextq_u32_fn(uint32x4_t a, uint32x4_t b, int n) {
    uint32x4_t r;
    for (int i = 0; i < 4; i++) { int k = n + i; r[i] = k < 4 ? a[k] : b[k - 4]; }
    return r;
}
#define vextq_u32(a, b, n) vextq_u32_fn((a), (b), (n))

static inline uint8x16_t vuzp1q_u8(uint8x16_t a, uint8x16_t b) { return __builtin_shufflevector(a, b, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30); }
static inline uint16x8_t vuzp1q_u16(uint16x8_t a, uint16x8_t b) { return __builtin_shufflevector(a, b, 0,2,4,6,8,10,12,14); }
static inline uint16x8_t vuzp2q_u16(uint16x8_t a, uint16x8_t b) { return __builtin_shufflevector(a, b, 1,3,5,7,9,11,13,15); }
static inline uint32x4_t vuzp1q_u32(uint32x4_t a, uint32x4_t b) { return __builtin_shufflevector(a, b, 0, 2, 4, 6); }
static inline uint32x4_t vuzp2q_u32(uint32x4_t a, uint32x4_t b) { return __builtin_shufflevector(a, b, 1, 3, 5, 7); }
static inline uint8x16_t vzip1q_u8(uint8x16_t a, uint8x16_t b) { return __builtin_shufflevector(a, b, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23); }
static inline uint8x16_t vzip2q_u8(uint8x16_t a, uint8x16_t b) { return __builtin_shufflevector(a, b, 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31); }
static inline uint32x4_t vzip1q_u32(uint32x4_t a, uint32x4_t b) { return __builtin_shufflevector(a, b, 0, 4, 1, 5); }
static inline uint32x4_t vzip2q_u32(uint32x4_t a, uint32x4_t b) { return __builtin_shufflevector(a, b, 2, 6, 3, 7); }
static inline uint64x2_t vzip1q_u64(uint64x2_t a, uint64x2_t b) { return __builtin_shufflevector(a, b, 0, 2); }
static inline uint64x2_t vzip2q_u64(uint64x2_t a, uint64x2_t b) { return __builtin_shufflevector(a, b, 1, 3); }

static inline uint8x8_t vtbl1_u8(uint8x8_t t, uint8x8_t idx) {
    uint8x8_t r;
    for (int i = 0; i < 8; i++) { uint8_t k = idx[i]; r[i] = k < 8u ? t[k] : 0u; }
    return r;
}
static inline uint8x16_t vqtbl1q_u8(uint8x16_t t, uint8x16_t idx) {
    return (uint8x16_t)wasm_i8x16_swizzle((v128_t)t, (v128_t)idx);
}
static inline int8x16_t vqtbl1q_s8(int8x16_t t, uint8x16_t idx) {
    return (int8x16_t)wasm_i8x16_swizzle((v128_t)t, (v128_t)idx);
}
static inline uint8x16_t vqtbx1q_u8(uint8x16_t def, uint8x16_t t, uint8x16_t idx) {
    uint8x16_t s = vqtbl1q_u8(t, idx);
    return vbslq_u8(vcltq_u8(idx, vdupq_n_u8(16u)), s, def);
}
static inline uint8x16_t vqtbl2q_u8(uint8x16x2_t t, uint8x16_t idx) {
    uint8x16_t r;
    for (int i = 0; i < 16; i++) { uint8_t k = idx[i]; r[i] = k < 32u ? t.val[k >> 4][k & 15u] : 0u; }
    return r;
}
static inline uint8x16_t vqtbl3q_u8(uint8x16x3_t t, uint8x16_t idx) {
    uint8x16_t r;
    for (int i = 0; i < 16; i++) { uint8_t k = idx[i]; r[i] = k < 48u ? t.val[k >> 4][k & 15u] : 0u; }
    return r;
}
static inline uint8x16_t vqtbl4q_u8(uint8x16x4_t t, uint8x16_t idx) {
    uint8x16_t r;
    for (int i = 0; i < 16; i++) { uint8_t k = idx[i]; r[i] = k < 64u ? t.val[k >> 4][k & 15u] : 0u; }
    return r;
}

static inline float32x4_t vcvtq_f32_s32(int32x4_t a) { return __builtin_convertvector(a, float32x4_t); }
static inline float32x4_t vcvtq_f32_u32(uint32x4_t a) { return __builtin_convertvector(a, float32x4_t); }
static inline int32x4_t vcvtq_s32_f32(float32x4_t a) {
    int32x4_t r;
    for (int i = 0; i < 4; i++) {
        float x = a[i];
        r[i] = x != x ? 0 : (x >= 2147483648.0f ? 0x7fffffff : (x <= -2147483648.0f ? (int32_t)0x80000000 : (int32_t)x));
    }
    return r;
}
static inline uint32x4_t vcvtq_u32_f32(float32x4_t a) {
    uint32x4_t r;
    for (int i = 0; i < 4; i++) {
        float x = a[i];
        r[i] = (x != x || x <= 0.0f) ? 0u : (x >= 4294967296.0f ? 0xffffffffu : (uint32_t)x);
    }
    return r;
}
static inline uint32x4_t vcvtpq_u32_f32(float32x4_t a) {
    uint32x4_t r;
    for (int i = 0; i < 4; i++) {
        float x = a[i];
        if (x != x || x <= 0.0f) r[i] = 0u;
        else {
            float c = ceilf(x);
            r[i] = c >= 4294967296.0f ? 0xffffffffu : (uint32_t)c;
        }
    }
    return r;
}
#define vcvtq_n_f32_s32(a, n) (vcvtq_f32_s32(a) * vdupq_n_f32(scalbnf(1.0f, -(int)(n))))
#define vcvtq_n_f32_u32(a, n) (vcvtq_f32_u32(a) * vdupq_n_f32(scalbnf(1.0f, -(int)(n))))
#define vcvts_n_f32_u32(a, n) ((float)(a) * scalbnf(1.0f, -(int)(n)))

static const uint32_t M4_RECPE[256] = {
    0x7f8000u,0x7e8000u,0x7d8000u,0x7c8000u,0x7b8000u,0x7a8000u,0x798000u,0x788000u,0x780000u,0x770000u,0x760000u,0x750000u,0x740000u,0x730000u,0x728000u,0x718000u,
    0x708000u,0x6f8000u,0x6e8000u,0x6e0000u,0x6d0000u,0x6c0000u,0x6b8000u,0x6a8000u,0x698000u,0x690000u,0x680000u,0x670000u,0x668000u,0x658000u,0x648000u,0x640000u,
    0x630000u,0x628000u,0x618000u,0x610000u,0x600000u,0x5f8000u,0x5e8000u,0x5e0000u,0x5d0000u,0x5c8000u,0x5b8000u,0x5b0000u,0x5a0000u,0x598000u,0x588000u,0x580000u,
    0x570000u,0x568000u,0x560000u,0x550000u,0x548000u,0x538000u,0x530000u,0x528000u,0x518000u,0x510000u,0x508000u,0x4f8000u,0x4f0000u,0x4e8000u,0x4e0000u,0x4d0000u,
    0x4c8000u,0x4c0000u,0x4b0000u,0x4a8000u,0x4a0000u,0x498000u,0x488000u,0x480000u,0x478000u,0x470000u,0x468000u,0x458000u,0x450000u,0x448000u,0x440000u,0x438000u,
    0x430000u,0x420000u,0x418000u,0x410000u,0x408000u,0x400000u,0x3f8000u,0x3f0000u,0x3e0000u,0x3d8000u,0x3d0000u,0x3c8000u,0x3c0000u,0x3b8000u,0x3b0000u,0x3a8000u,
    0x3a0000u,0x398000u,0x390000u,0x388000u,0x380000u,0x378000u,0x370000u,0x368000u,0x360000u,0x358000u,0x350000u,0x348000u,0x340000u,0x338000u,0x330000u,0x328000u,
    0x320000u,0x318000u,0x310000u,0x308000u,0x300000u,0x2f8000u,0x2f0000u,0x2e8000u,0x2e0000u,0x2d8000u,0x2d0000u,0x2c8000u,0x2c0000u,0x2c0000u,0x2b8000u,0x2b0000u,
    0x2a8000u,0x2a0000u,0x298000u,0x290000u,0x288000u,0x288000u,0x280000u,0x278000u,0x270000u,0x268000u,0x260000u,0x258000u,0x258000u,0x250000u,0x248000u,0x240000u,
    0x238000u,0x230000u,0x230000u,0x228000u,0x220000u,0x218000u,0x210000u,0x210000u,0x208000u,0x200000u,0x1f8000u,0x1f8000u,0x1f0000u,0x1e8000u,0x1e0000u,0x1d8000u,
    0x1d8000u,0x1d0000u,0x1c8000u,0x1c0000u,0x1c0000u,0x1b8000u,0x1b0000u,0x1a8000u,0x1a8000u,0x1a0000u,0x198000u,0x198000u,0x190000u,0x188000u,0x180000u,0x180000u,
    0x178000u,0x170000u,0x170000u,0x168000u,0x160000u,0x160000u,0x158000u,0x150000u,0x150000u,0x148000u,0x140000u,0x140000u,0x138000u,0x130000u,0x130000u,0x128000u,
    0x120000u,0x120000u,0x118000u,0x110000u,0x110000u,0x108000u,0x100000u,0x100000u,0x0f8000u,0x0f0000u,0x0f0000u,0x0e8000u,0x0e8000u,0x0e0000u,0x0d8000u,0x0d8000u,
    0x0d0000u,0x0d0000u,0x0c8000u,0x0c0000u,0x0c0000u,0x0b8000u,0x0b8000u,0x0b0000u,0x0a8000u,0x0a8000u,0x0a0000u,0x0a0000u,0x098000u,0x090000u,0x090000u,0x088000u,
    0x088000u,0x080000u,0x080000u,0x078000u,0x078000u,0x070000u,0x068000u,0x068000u,0x060000u,0x060000u,0x058000u,0x058000u,0x050000u,0x050000u,0x048000u,0x048000u,
    0x040000u,0x038000u,0x038000u,0x030000u,0x030000u,0x028000u,0x028000u,0x020000u,0x020000u,0x018000u,0x018000u,0x010000u,0x010000u,0x008000u,0x008000u,0x000000u
};
static const uint32_t M4_RSQRTE[512] = {
    0x348000u,0x348000u,0x340000u,0x340000u,0x338000u,0x338000u,0x328000u,0x328000u,0x320000u,0x320000u,0x318000u,0x318000u,0x308000u,0x308000u,0x300000u,0x300000u,
    0x2f8000u,0x2f8000u,0x2e8000u,0x2e8000u,0x2e0000u,0x2e0000u,0x2d8000u,0x2d8000u,0x2d0000u,0x2d0000u,0x2c0000u,0x2c0000u,0x2b8000u,0x2b8000u,0x2b0000u,0x2b0000u,
    0x2a8000u,0x2a8000u,0x2a0000u,0x2a0000u,0x290000u,0x290000u,0x288000u,0x288000u,0x280000u,0x280000u,0x278000u,0x278000u,0x270000u,0x270000u,0x268000u,0x268000u,
    0x260000u,0x260000u,0x258000u,0x258000u,0x250000u,0x250000u,0x240000u,0x240000u,0x238000u,0x238000u,0x230000u,0x230000u,0x228000u,0x228000u,0x220000u,0x220000u,
    0x218000u,0x218000u,0x210000u,0x210000u,0x208000u,0x208000u,0x200000u,0x200000u,0x1f8000u,0x1f8000u,0x1f0000u,0x1f0000u,0x1e8000u,0x1e8000u,0x1e0000u,0x1e0000u,
    0x1e0000u,0x1e0000u,0x1d8000u,0x1d8000u,0x1d0000u,0x1d0000u,0x1c8000u,0x1c8000u,0x1c0000u,0x1c0000u,0x1b8000u,0x1b8000u,0x1b0000u,0x1b0000u,0x1a8000u,0x1a8000u,
    0x1a0000u,0x1a0000u,0x198000u,0x198000u,0x198000u,0x198000u,0x190000u,0x190000u,0x188000u,0x188000u,0x180000u,0x180000u,0x178000u,0x178000u,0x170000u,0x170000u,
    0x170000u,0x170000u,0x168000u,0x168000u,0x160000u,0x160000u,0x158000u,0x158000u,0x150000u,0x150000u,0x150000u,0x150000u,0x148000u,0x148000u,0x140000u,0x140000u,
    0x138000u,0x138000u,0x130000u,0x130000u,0x130000u,0x130000u,0x128000u,0x128000u,0x120000u,0x120000u,0x118000u,0x118000u,0x118000u,0x118000u,0x110000u,0x110000u,
    0x108000u,0x108000u,0x108000u,0x108000u,0x100000u,0x100000u,0x0f8000u,0x0f8000u,0x0f0000u,0x0f0000u,0x0f0000u,0x0f0000u,0x0e8000u,0x0e8000u,0x0e0000u,0x0e0000u,
    0x0e0000u,0x0e0000u,0x0d8000u,0x0d8000u,0x0d0000u,0x0d0000u,0x0d0000u,0x0d0000u,0x0c8000u,0x0c8000u,0x0c0000u,0x0c0000u,0x0c0000u,0x0c0000u,0x0b8000u,0x0b8000u,
    0x0b0000u,0x0b0000u,0x0b0000u,0x0b0000u,0x0a8000u,0x0a8000u,0x0a0000u,0x0a0000u,0x0a0000u,0x0a0000u,0x098000u,0x098000u,0x098000u,0x098000u,0x090000u,0x090000u,
    0x088000u,0x088000u,0x088000u,0x088000u,0x080000u,0x080000u,0x080000u,0x080000u,0x078000u,0x078000u,0x070000u,0x070000u,0x070000u,0x070000u,0x068000u,0x068000u,
    0x068000u,0x068000u,0x060000u,0x060000u,0x058000u,0x058000u,0x058000u,0x058000u,0x050000u,0x050000u,0x050000u,0x050000u,0x048000u,0x048000u,0x048000u,0x048000u,
    0x040000u,0x040000u,0x040000u,0x040000u,0x038000u,0x038000u,0x030000u,0x030000u,0x030000u,0x030000u,0x028000u,0x028000u,0x028000u,0x028000u,0x020000u,0x020000u,
    0x020000u,0x020000u,0x018000u,0x018000u,0x018000u,0x018000u,0x010000u,0x010000u,0x010000u,0x010000u,0x008000u,0x008000u,0x008000u,0x008000u,0x000000u,0x000000u,
    0x7f8000u,0x7f8000u,0x7e8000u,0x7e8000u,0x7d8000u,0x7d8000u,0x7c8000u,0x7c8000u,0x7b8000u,0x7b8000u,0x7a8000u,0x7a8000u,0x798000u,0x798000u,0x790000u,0x790000u,
    0x780000u,0x780000u,0x770000u,0x770000u,0x760000u,0x760000u,0x750000u,0x750000u,0x748000u,0x748000u,0x738000u,0x738000u,0x728000u,0x728000u,0x720000u,0x720000u,
    0x710000u,0x710000u,0x700000u,0x700000u,0x6f8000u,0x6f8000u,0x6e8000u,0x6e8000u,0x6d8000u,0x6d8000u,0x6d0000u,0x6d0000u,0x6c0000u,0x6c0000u,0x6b8000u,0x6b8000u,
    0x6a8000u,0x6a8000u,0x6a0000u,0x6a0000u,0x690000u,0x690000u,0x688000u,0x688000u,0x678000u,0x678000u,0x670000u,0x670000u,0x660000u,0x660000u,0x658000u,0x658000u,
    0x648000u,0x648000u,0x640000u,0x640000u,0x630000u,0x630000u,0x628000u,0x628000u,0x620000u,0x620000u,0x610000u,0x610000u,0x608000u,0x608000u,0x600000u,0x600000u,
    0x5f0000u,0x5f0000u,0x5e8000u,0x5e8000u,0x5e0000u,0x5e0000u,0x5d0000u,0x5d0000u,0x5c8000u,0x5c8000u,0x5c0000u,0x5c0000u,0x5b8000u,0x5b8000u,0x5a8000u,0x5a8000u,
    0x5a0000u,0x5a0000u,0x598000u,0x598000u,0x590000u,0x590000u,0x580000u,0x580000u,0x578000u,0x578000u,0x570000u,0x570000u,0x568000u,0x568000u,0x560000u,0x560000u,
    0x550000u,0x550000u,0x548000u,0x548000u,0x540000u,0x540000u,0x538000u,0x538000u,0x530000u,0x530000u,0x528000u,0x528000u,0x520000u,0x520000u,0x518000u,0x518000u,
    0x510000u,0x510000u,0x500000u,0x500000u,0x4f8000u,0x4f8000u,0x4f0000u,0x4f0000u,0x4e8000u,0x4e8000u,0x4e0000u,0x4e0000u,0x4d8000u,0x4d8000u,0x4d0000u,0x4d0000u,
    0x4c8000u,0x4c8000u,0x4c0000u,0x4c0000u,0x4b8000u,0x4b8000u,0x4b0000u,0x4b0000u,0x4a8000u,0x4a8000u,0x4a0000u,0x4a0000u,0x498000u,0x498000u,0x490000u,0x490000u,
    0x488000u,0x488000u,0x480000u,0x480000u,0x478000u,0x478000u,0x470000u,0x470000u,0x468000u,0x468000u,0x460000u,0x460000u,0x460000u,0x460000u,0x458000u,0x458000u,
    0x450000u,0x450000u,0x448000u,0x448000u,0x440000u,0x440000u,0x438000u,0x438000u,0x430000u,0x430000u,0x428000u,0x428000u,0x420000u,0x420000u,0x418000u,0x418000u,
    0x418000u,0x418000u,0x410000u,0x410000u,0x408000u,0x408000u,0x400000u,0x400000u,0x3f8000u,0x3f8000u,0x3f0000u,0x3f0000u,0x3f0000u,0x3f0000u,0x3e8000u,0x3e8000u,
    0x3e0000u,0x3e0000u,0x3d8000u,0x3d8000u,0x3d0000u,0x3d0000u,0x3c8000u,0x3c8000u,0x3c8000u,0x3c8000u,0x3c0000u,0x3c0000u,0x3b8000u,0x3b8000u,0x3b0000u,0x3b0000u,
    0x3b0000u,0x3b0000u,0x3a8000u,0x3a8000u,0x3a0000u,0x3a0000u,0x398000u,0x398000u,0x390000u,0x390000u,0x390000u,0x390000u,0x388000u,0x388000u,0x380000u,0x380000u,
    0x378000u,0x378000u,0x378000u,0x378000u,0x370000u,0x370000u,0x368000u,0x368000u,0x368000u,0x368000u,0x360000u,0x360000u,0x358000u,0x358000u,0x350000u,0x350000u
};

static inline float oak_wasm_recpe1(float x) {
    uint32_t u = oak_wasm_f2u(x), s = u & 0x80000000u, e = (u >> 23) & 0xffu;
    if (e == 0xffu) return (u & 0x7fffffu) ? oak_wasm_u2f(0x7fc00000u) : oak_wasm_u2f(s);
    if (e == 0u) return oak_wasm_u2f(s | 0x7f800000u);
    if (e >= 253u) return oak_wasm_u2f(s);
    uint32_t oe = 253u - e, idx = (u >> 15) & 0xffu;
    return oak_wasm_u2f(s | (oe << 23) | M4_RECPE[idx]);
}
static inline float oak_wasm_rsqrte1(float x) {
    uint32_t u = oak_wasm_f2u(x), s = u & 0x80000000u, e = (u >> 23) & 0xffu;
    if (e == 0u) return oak_wasm_u2f(s | 0x7f800000u);
    if (s || (e == 0xffu && (u & 0x7fffffu))) return oak_wasm_u2f(0x7fc00000u);
    if (e == 0xffu) return 0.0f;
    uint32_t oe = (380u - e) >> 1, idx = ((e & 1u) << 8) | ((u >> 15) & 0xffu);
    return oak_wasm_u2f((oe << 23) | M4_RSQRTE[idx]);
}
static inline float32x4_t vrecpeq_f32(float32x4_t v) { return (float32x4_t){oak_wasm_recpe1(v[0]),oak_wasm_recpe1(v[1]),oak_wasm_recpe1(v[2]),oak_wasm_recpe1(v[3])}; }
static inline float32x4_t vrecpsq_f32(float32x4_t a, float32x4_t b) { return __builtin_elementwise_fma(-a, b, vdupq_n_f32(2.0f)); }
static inline float32x4_t vrsqrteq_f32(float32x4_t v) { return (float32x4_t){oak_wasm_rsqrte1(v[0]),oak_wasm_rsqrte1(v[1]),oak_wasm_rsqrte1(v[2]),oak_wasm_rsqrte1(v[3])}; }
static inline float32x4_t vrsqrtsq_f32(float32x4_t a, float32x4_t b) { return __builtin_elementwise_fma(-a, b, vdupq_n_f32(3.0f)) * vdupq_n_f32(0.5f); }

#endif
