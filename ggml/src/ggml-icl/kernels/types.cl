#ifndef GGML_ICL_TYPES_CL
#define GGML_ICL_TYPES_CL

#include "opencl_common.cl"

#define QUANT_K_Q8_1 32u
#define QUANT_K_Q8_1_X4 128u

typedef struct {
    half2 ds[4];
    int4 qs[8];
} block_q8_1_x4_packed128;

#define QUANT_K_IQ2_K 256

typedef struct {
    half d;
    uint16_t extra;
    uint8_t scales[QUANT_K_IQ2_K/32];
    uint8_t qs[QUANT_K_IQ2_K/4];
} block_iq2_k;

typedef struct {
    half d;
    uint16_t extra;
    uint16_t scales[QUANT_K_IQ2_K/32/2];
    uint16_t qs[QUANT_K_IQ2_K/4/2];
} block_iq2_k_packed16;

typedef struct {
    uint32_t de;
    uint32_t scales[QUANT_K_IQ2_K/32/4];
    uint32_t qs[QUANT_K_IQ2_K/4/4];
} block_iq2_k_packed32;

#define QUANT_K_IQ3_K 256

typedef struct {
    half d;
    uint16_t extra;
    uint16_t scales_h;
    uint8_t scales_l[QUANT_K_IQ3_K/32];
    uint8_t qs[QUANT_K_IQ3_K/4];
    uint8_t qh[QUANT_K_IQ3_K/8];
} block_iq3_k;

typedef struct {
    half d;
    uint16_t extra;
    uint16_t scales_h;
    uint16_t scales_l[QUANT_K_IQ3_K/32/2];
    uint16_t qs[QUANT_K_IQ3_K/4/2];
    uint16_t qh[QUANT_K_IQ3_K/8/2];
} block_iq3_k_packed16;

#define QUANT_K_IQ4_K 256

typedef struct {
    half d;
    uint16_t extra;
    uint8_t scales_h[QUANT_K_IQ4_K/64];
    uint8_t scales_l[QUANT_K_IQ4_K/32];
    uint8_t qs[QUANT_K_IQ4_K/2];
} block_iq4_k;

typedef struct {
    half d;
    uint16_t extra;
    uint16_t scales_h[QUANT_K_IQ4_K/64/2];
    uint16_t scales_l[QUANT_K_IQ4_K/32/2];
    uint16_t qs[QUANT_K_IQ4_K/2/2];
} block_iq4_k_packed16;

typedef struct {
    uint32_t de;
    uint32_t scales_h;
    uint32_t scales_l[QUANT_K_IQ4_K/32/4];
    uint32_t qs[QUANT_K_IQ4_K/2/4];
} block_iq4_k_packed32;

#define QUANT_K_IQ5_K 256

typedef struct {
    half d;
    uint16_t extra;
    uint8_t scales_h[QUANT_K_IQ5_K/64];
    uint8_t scales_l[QUANT_K_IQ5_K/32];
    uint8_t qs[QUANT_K_IQ5_K/2];
    uint8_t qh[QUANT_K_IQ5_K/8];
} block_iq5_k;

typedef struct {
    half d;
    uint16_t extra;
    uint16_t scales_h[QUANT_K_IQ5_K/64/2];
    uint16_t scales_l[QUANT_K_IQ5_K/32/2];
    uint16_t qs[QUANT_K_IQ5_K/2/2];
    uint16_t qh[QUANT_K_IQ5_K/8/2];
} block_iq5_k_packed16;

typedef struct {
    uint32_t de;
    uint32_t scales_h;
    uint32_t scales_l[QUANT_K_IQ5_K/32/4];
    uint32_t qs[QUANT_K_IQ5_K/2/4];
    uint32_t qh[QUANT_K_IQ5_K/8/4];
} block_iq5_k_packed32;

#define QUANT_K_IQ6_K 256

typedef struct {
    half d;
    uint16_t extra;
    int8_t scales[QUANT_K_IQ6_K/16];
    uint8_t qs[QUANT_K_IQ6_K/2];
    uint8_t qh[QUANT_K_IQ6_K/4];
} block_iq6_k;

typedef struct {
    half d;
    uint16_t extra;
    uint16_t scales[QUANT_K_IQ6_K/16/2];
    uint16_t qs[QUANT_K_IQ6_K/2/2];
    uint16_t qh[QUANT_K_IQ6_K/4/2];
} block_iq6_k_packed16;

typedef struct {
    uint32_t de;
    int32_t scales[QUANT_K_IQ6_K/16/4];
    uint32_t qs[QUANT_K_IQ6_K/2/4];
    uint32_t qh[QUANT_K_IQ6_K/4/4];
} block_iq6_k_packed32;

#define QUANT_K_IQ4_KSS 256

typedef struct {
    uint8_t qs[QUANT_K_IQ4_KSS/2];
} block_iq4_kss;

typedef struct {
    uint16_t qs[QUANT_K_IQ4_KSS/2/2];
} block_iq4_kss_packed16;

typedef struct {
    uint32_t qs[QUANT_K_IQ4_KSS/2/4];
} block_iq4_kss_packed32;

#define QUANT_K_IQ2_KS 256

typedef struct {
    uint16_t extra;
    uint8_t scales[QUANT_K_IQ2_KS/64];
    uint8_t qs[QUANT_K_IQ2_KS/4];
} block_iq2_ks;

typedef struct {
    uint16_t extra;
    uint16_t scales[QUANT_K_IQ2_KS/64/2];
    uint16_t qs[QUANT_K_IQ2_KS/4/2];
} block_iq2_ks_packed16;

#define QUANT_K_IQ3_KS 256

typedef struct {
    uint16_t extra;
    uint8_t scales[QUANT_K_IQ3_KS/64];
    uint8_t qs[QUANT_K_IQ3_KS/4];
    uint8_t qh[QUANT_K_IQ3_KS/8];
} block_iq3_ks;

typedef struct {
    uint16_t extra;
    uint16_t scales[QUANT_K_IQ3_KS/64/2];
    uint16_t qs[QUANT_K_IQ3_KS/4/2];
    uint16_t qh[QUANT_K_IQ3_KS/8/2];
} block_iq3_ks_packed16;

#define QUANT_K_IQ4_KS 256

typedef struct {
    uint8_t scales[QUANT_K_IQ4_KS/32];
    uint8_t qs[QUANT_K_IQ4_KS/2];
} block_iq4_ks;

typedef struct {
    uint16_t scales[QUANT_K_IQ4_KS/32/2];
    uint16_t qs[QUANT_K_IQ4_KS/2/2];
} block_iq4_ks_packed16;

typedef struct {
    uint32_t scales[QUANT_K_IQ4_KS/32/4];
    uint32_t qs[QUANT_K_IQ4_KS/2/4];
} block_iq4_ks_packed32;

#define QUANT_K_IQ5_KS 256

typedef struct {
    uint8_t scales[QUANT_K_IQ5_KS/32];
    uint8_t qs[QUANT_K_IQ5_KS/2];
    uint8_t qh[QUANT_K_IQ5_KS/8];
} block_iq5_ks;

typedef struct {
    uint16_t scales[QUANT_K_IQ5_KS/32/2];
    uint16_t qs[QUANT_K_IQ5_KS/2/2];
    uint16_t qh[QUANT_K_IQ5_KS/8/2];
} block_iq5_ks_packed16;

typedef struct {
    uint32_t scales[QUANT_K_IQ5_KS/32/4];
    uint32_t qs[QUANT_K_IQ5_KS/2/4];
    uint32_t qh[QUANT_K_IQ5_KS/8/4];
} block_iq5_ks_packed32;

#define QUANT_K_IQ2_KL 256

typedef struct {
    uint16_t scales_h;
    uint8_t scales_l[QUANT_K_IQ2_KL/64];
    uint8_t qs[QUANT_K_IQ2_KL/4];
    uint8_t qh[QUANT_K_IQ2_KL/16];
} block_iq2_kl;

typedef struct {
    uint16_t scales_h;
    uint16_t scales_l[QUANT_K_IQ2_KL/64/2];
    uint16_t qs[QUANT_K_IQ2_KL/4/2];
    uint16_t qh[QUANT_K_IQ2_KL/16/2];
} block_iq2_kl_packed16;

#define QUANT_K_IQ1_KT 256

typedef struct {
    uint8_t sh[QUANT_K_IQ1_KT/32];
    uint8_t ql[QUANT_K_IQ1_KT/8];
    uint8_t qh[QUANT_K_IQ1_KT/16];
} block_iq1_kt;

typedef struct {
    uint16_t sh[QUANT_K_IQ1_KT/32/2];
    uint16_t ql[QUANT_K_IQ1_KT/8/2];
    uint16_t qh[QUANT_K_IQ1_KT/16/2];
} block_iq1_kt_packed16;

typedef struct {
    uint32_t sh[QUANT_K_IQ1_KT/32/4];
    uint32_t ql[QUANT_K_IQ1_KT/8/4];
    uint32_t qh[QUANT_K_IQ1_KT/16/4];
} block_iq1_kt_packed32;

#define QUANT_K_IQ2_KT 256

typedef struct {
    uint8_t scales[QUANT_K_IQ2_KT/64];
    uint8_t ql[QUANT_K_IQ2_KT/4];
} block_iq2_kt;

typedef struct {
    uint16_t scales[QUANT_K_IQ2_KT/64/2];
    uint16_t ql[QUANT_K_IQ2_KT/4/2];
} block_iq2_kt_packed16;

typedef struct {
    uint32_t scales;
    uint32_t ql[QUANT_K_IQ2_KT/4/4];
} block_iq2_kt_packed32;

#define QUANT_K_IQ3_KT 256

typedef struct {
    uint8_t scales[QUANT_K_IQ3_KT/64];
    uint8_t ql[QUANT_K_IQ3_KT/4];
    uint8_t qh[QUANT_K_IQ3_KT/8];
} block_iq3_kt;

typedef struct {
    uint16_t scales[QUANT_K_IQ3_KT/64/2];
    uint16_t ql[QUANT_K_IQ3_KT/4/2];
    uint16_t qh[QUANT_K_IQ3_KT/8/2];
} block_iq3_kt_packed16;

typedef struct {
    uint32_t scales;
    uint32_t ql[QUANT_K_IQ3_KT/4/4];
    uint32_t qh[QUANT_K_IQ3_KT/8/4];
} block_iq3_kt_packed32;

#define QUANT_K_IQ4_KT 256

typedef struct {
    uint8_t qs[QUANT_K_IQ4_KT/2];
} block_iq4_kt;

typedef struct {
    uint16_t qs[QUANT_K_IQ4_KT/2/2];
} block_iq4_kt_packed16;

typedef struct {
    uint32_t qs[QUANT_K_IQ4_KT/2/4];
} block_iq4_kt_packed32;

#if defined(DATA_A_IQ2_K)
#define QUANT_K QUANT_K_IQ2_K
#define A_TYPE A_TYPE_PACKED32
#define A_TYPE_ALIGN 4
#define A_TYPE_BLOCK block_iq2_k
#define A_TYPE_PACKED16 block_iq2_k_packed16
#define A_TYPE_PACKED32 block_iq2_k_packed32
#elif defined(DATA_A_IQ3_K)
#define QUANT_K QUANT_K_IQ3_K
#define A_TYPE A_TYPE_PACKED16
#define A_TYPE_ALIGN 2
#define A_TYPE_BLOCK block_iq3_k
#define A_TYPE_PACKED16 block_iq3_k_packed16
#elif defined(DATA_A_IQ4_K)
#define QUANT_K QUANT_K_IQ4_K
#define A_TYPE A_TYPE_PACKED32
#define A_TYPE_ALIGN 4
#define A_TYPE_BLOCK block_iq4_k
#define A_TYPE_PACKED16 block_iq4_k_packed16
#define A_TYPE_PACKED32 block_iq4_k_packed32
#elif defined(DATA_A_IQ5_K)
#define QUANT_K QUANT_K_IQ5_K
#define A_TYPE A_TYPE_PACKED32
#define A_TYPE_ALIGN 4
#define A_TYPE_BLOCK block_iq5_k
#define A_TYPE_PACKED16 block_iq5_k_packed16
#define A_TYPE_PACKED32 block_iq5_k_packed32
#elif defined(DATA_A_IQ6_K)
#define QUANT_K QUANT_K_IQ6_K
#define A_TYPE A_TYPE_PACKED32
#define A_TYPE_ALIGN 4
#define A_TYPE_BLOCK block_iq6_k
#define A_TYPE_PACKED16 block_iq6_k_packed16
#define A_TYPE_PACKED32 block_iq6_k_packed32
#elif defined(DATA_A_IQ4_KSS)
#define QUANT_K QUANT_K_IQ4_KSS
#define A_TYPE uint32_t
#define A_TYPE_ALIGN 4
#define A_ROW_META_TYPE float
#define A_TYPE_BLOCK block_iq4_kss
#define A_TYPE_PACKED16 block_iq4_kss_packed16
#define A_TYPE_PACKED32 block_iq4_kss_packed32
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ2_KS)
#define QUANT_K QUANT_K_IQ2_KS
#define A_TYPE uint16_t
#define A_TYPE_ALIGN 2
#define A_ROW_META_TYPE half
#define A_ROW_META_IS_HALF
#define A_TYPE_BLOCK block_iq2_ks
#define A_TYPE_PACKED16 block_iq2_ks_packed16
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ3_KS)
#define QUANT_K QUANT_K_IQ3_KS
#define A_TYPE uint16_t
#define A_TYPE_ALIGN 2
#define A_ROW_META_TYPE half
#define A_ROW_META_IS_HALF
#define A_TYPE_BLOCK block_iq3_ks
#define A_TYPE_PACKED16 block_iq3_ks_packed16
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ4_KS)
#define QUANT_K QUANT_K_IQ4_KS
#define A_TYPE uint32_t
#define A_TYPE_ALIGN 4
#define A_ROW_META_TYPE float
#define A_TYPE_BLOCK block_iq4_ks
#define A_TYPE_PACKED16 block_iq4_ks_packed16
#define A_TYPE_PACKED32 block_iq4_ks_packed32
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ5_KS)
#define QUANT_K QUANT_K_IQ5_KS
#define A_TYPE uint32_t
#define A_TYPE_ALIGN 4
#define A_ROW_META_TYPE float
#define A_TYPE_BLOCK block_iq5_ks
#define A_TYPE_PACKED16 block_iq5_ks_packed16
#define A_TYPE_PACKED32 block_iq5_ks_packed32
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ2_KL)
#define QUANT_K QUANT_K_IQ2_KL
#define A_TYPE uint16_t
#define A_TYPE_ALIGN 2
#define A_ROW_META_TYPE half
#define A_ROW_META_IS_HALF
#define A_TYPE_BLOCK block_iq2_kl
#define A_TYPE_PACKED16 block_iq2_kl_packed16
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ1_KT)
#define QUANT_K QUANT_K_IQ1_KT
#define A_TYPE uint32_t
#define A_TYPE_ALIGN 4
#define A_ROW_META_TYPE float
#define A_TYPE_BLOCK block_iq1_kt
#define A_TYPE_PACKED16 block_iq1_kt_packed16
#define A_TYPE_PACKED32 block_iq1_kt_packed32
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ2_KT)
#define QUANT_K QUANT_K_IQ2_KT
#define A_TYPE uint32_t
#define A_TYPE_ALIGN 4
#define A_ROW_META_TYPE float
#define A_TYPE_BLOCK block_iq2_kt
#define A_TYPE_PACKED16 block_iq2_kt_packed16
#define A_TYPE_PACKED32 block_iq2_kt_packed32
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ3_KT)
#define QUANT_K QUANT_K_IQ3_KT
#define A_TYPE uint32_t
#define A_TYPE_ALIGN 4
#define A_ROW_META_TYPE float
#define A_TYPE_BLOCK block_iq3_kt
#define A_TYPE_PACKED16 block_iq3_kt_packed16
#define A_TYPE_PACKED32 block_iq3_kt_packed32
#define DATA_A_IQK_ROW
#elif defined(DATA_A_IQ4_KT)
#define QUANT_K QUANT_K_IQ4_KT
#define A_TYPE uint32_t
#define A_TYPE_ALIGN 4
#define A_ROW_META_TYPE float
#define A_TYPE_BLOCK block_iq4_kt
#define A_TYPE_PACKED16 block_iq4_kt_packed16
#define A_TYPE_PACKED32 block_iq4_kt_packed32
#define DATA_A_IQK_ROW
#endif

#ifdef A_TYPE_BLOCK
#define QUANT_R 1
#define DATA_A_QUANT_K
#endif

#if defined(DATA_A_IQK_ROW)
#define IQK_ROW_META_SIZE ((uint32_t) sizeof(A_ROW_META_TYPE))
#define IQK_BLOCK_SIZE ((uint32_t) sizeof(A_TYPE_BLOCK))
#endif

#endif // GGML_ICL_TYPES_CL
