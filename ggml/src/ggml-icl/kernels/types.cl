#include "opencl_common.cl"

#define QUANT_K_Q8_1 32u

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

#if defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT)
__constant int8_t kvalues_iqkt_scale_const[16] = {
    (int8_t)(-127), (int8_t)(-104), (int8_t)(-83), (int8_t)(-65), (int8_t)(-49), (int8_t)(-35), (int8_t)(-22), (int8_t)(-10),
    (int8_t)(1), (int8_t)(13), (int8_t)(25), (int8_t)(38), (int8_t)(53), (int8_t)(69), (int8_t)(89), (int8_t)(113)
};
#endif

__constant int8_t kvalues_iq2_k_const[8] = {
    (int8_t)(-31), (int8_t)(-13), (int8_t)(1), (int8_t)(17), (int8_t)(-26), (int8_t)(-8), (int8_t)(6), (int8_t)(22)
};

__constant int8_t kvalues_iq3_k_const[16] = {
    (int8_t)(-63), (int8_t)(-40), (int8_t)(-23), (int8_t)(-10), (int8_t)(1), (int8_t)(13), (int8_t)(28), (int8_t)(47),
    (int8_t)(-59), (int8_t)(-36), (int8_t)(-19), (int8_t)(-6), (int8_t)(5), (int8_t)(17), (int8_t)(32), (int8_t)(51)
};

__constant int8_t kvalues_iq4_k_const[32] = {
    (int8_t)(-127), (int8_t)(-104), (int8_t)(-83), (int8_t)(-65), (int8_t)(-49), (int8_t)(-35), (int8_t)(-22), (int8_t)(-10), (int8_t)(1), (int8_t)(13), (int8_t)(25), (int8_t)(38), (int8_t)(53), (int8_t)(69), (int8_t)(89), (int8_t)(113),
    (int8_t)(-123), (int8_t)(-100), (int8_t)(-79), (int8_t)(-61), (int8_t)(-45), (int8_t)(-31), (int8_t)(-18), (int8_t)(-6), (int8_t)(5), (int8_t)(17), (int8_t)(29), (int8_t)(42), (int8_t)(57), (int8_t)(73), (int8_t)(93), (int8_t)(117)
};

__constant int8_t kvalues_iq5_k_const[64] = {
    (int8_t)(-126), (int8_t)(-114), (int8_t)(-103), (int8_t)(-92), (int8_t)(-83), (int8_t)(-74), (int8_t)(-65), (int8_t)(-57), (int8_t)(-50), (int8_t)(-43), (int8_t)(-36), (int8_t)(-30), (int8_t)(-24), (int8_t)(-18), (int8_t)(-12), (int8_t)(-6),
    (int8_t)(-1), (int8_t)(5), (int8_t)(11), (int8_t)(17), (int8_t)(23), (int8_t)(29), (int8_t)(36), (int8_t)(43), (int8_t)(51), (int8_t)(59), (int8_t)(68), (int8_t)(77), (int8_t)(87), (int8_t)(97), (int8_t)(109), (int8_t)(121),
    (int8_t)(-124), (int8_t)(-112), (int8_t)(-101), (int8_t)(-90), (int8_t)(-81), (int8_t)(-72), (int8_t)(-63), (int8_t)(-55), (int8_t)(-48), (int8_t)(-41), (int8_t)(-34), (int8_t)(-28), (int8_t)(-22), (int8_t)(-16), (int8_t)(-10), (int8_t)(-4),
    (int8_t)(1), (int8_t)(7), (int8_t)(13), (int8_t)(19), (int8_t)(25), (int8_t)(31), (int8_t)(38), (int8_t)(45), (int8_t)(53), (int8_t)(61), (int8_t)(70), (int8_t)(79), (int8_t)(89), (int8_t)(99), (int8_t)(111), (int8_t)(123)
};

__constant uint32_t kpacked32_iq6_k_const[16] = {
    0x938D8781u, 0xA8A39E98u, 0xBAB6B1ACu, 0xCAC6C2BEu,
    0xD8D4D1CDu, 0xE4E1DEDBu, 0xF0EDEAE7u, 0xFBF8F5F3u,
    0x060300FEu, 0x110E0C09u, 0x1E1B1714u, 0x2C282421u,
    0x3B37332Fu, 0x4D48443Fu, 0x625C5752u, 0x79736D67u
};

__constant uint32_t kvalues_iq2_kl_const[16] = {
    0x0DC1E9C1u, 0xF6D8C1D8u, 0x2FD80DD8u, 0xE9E9D8E9u,
    0x0DE901E9u, 0xC1F61CE9u, 0x0DF601F6u, 0xE9012FF6u,
    0x0101F601u, 0x1C010D01u, 0xE90DD80Du, 0x010DF60Du,
    0xC11C0D0Du, 0x011CE91Cu, 0x2F1C1C1Cu, 0x0D2FE92Fu
};

__constant uint32_t kpacked32_iq5_k_const[16] = {
    0xA4998E82u, 0xC7BFB6ADu, 0xE2DCD5CEu, 0xFAF4EEE8u,
    0x110B05FFu, 0x2B241D17u, 0x4D443B33u, 0x796D6157u,
    0xA69B9084u, 0xC9C1B8AFu, 0xE4DED7D0u, 0xFCF6F0EAu,
    0x130D0701u, 0x2D261F19u, 0x4F463D35u, 0x7B6F6359u
};


__constant uint32_t kpacked_iq2_k_lo = 0x1101F3E1u; // -31, -13, 1, 17
__constant uint32_t kpacked_iq2_k_hi = 0x1606F8E6u; // -26,  -8, 6, 22

__constant uint32_t kpacked32_iq3_k_lo = 0xF6E9D8C1u;
__constant uint32_t kpacked32_iq3_k_hi = 0x2F1C0D01u;

__constant uint32_t kpacked32_iq4_k_0 = 0xBFAD9881u;
__constant uint32_t kpacked32_iq4_k_1 = 0xF6EADDCFu;
__constant uint32_t kpacked32_iq4_k_2 = 0x26190D01u;
__constant uint32_t kpacked32_iq4_k_3 = 0x71594535u;

#if defined(DATA_A_IQ2_K) || defined(DATA_A_IQ2_KS)
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 512
#elif defined(DATA_A_IQ3_K) || defined(DATA_A_IQ3_KS)
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 512
#elif defined(DATA_A_IQ4_K) || defined(DATA_A_IQ4_KSS) || defined(DATA_A_IQ4_KS)
typedef uint16_t iqk_lut;
#define IQK_LUT_SIZE 512
#elif defined(DATA_A_IQ5_K) || defined(DATA_A_IQ5_KS)
typedef uint16_t iqk_lut;
#define IQK_LUT_SIZE 1024
#elif defined(DATA_A_IQ2_KL)
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 1024
#elif defined(DATA_A_IQ6_K)
typedef int8_t iqk_lut;
#define IQK_LUT_SIZE 128
#elif defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT)
typedef int8_t iqk_lut;
#define IQK_LUT_SIZE 16
#else
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 1
#endif

#if defined(DATA_A_IQ2_K) || defined(DATA_A_IQ2_KS)
static inline void init_iq2k_table(__local iqk_lut * lut) {
    const uint32_t shift1 = (get_sub_group_local_id() << 3u) & 0x18u;
    const uint32_t shift2 = (get_sub_group_local_id() << 1u) & 0x18u;
    const uint8_t val1_lo = (uint8_t)(kpacked_iq2_k_lo >> shift1);
    const uint8_t val2_lo = (uint8_t)(kpacked_iq2_k_lo >> shift2);
    const uint8_t val1_hi = (uint8_t)(kpacked_iq2_k_hi >> shift1);
    const uint8_t val2_hi = (uint8_t)(kpacked_iq2_k_hi >> shift2);
    const uint16_t base_lo_u16 = as_ushort((char2)(val1_lo, val2_lo));
    const uint16_t base_hi_u16 = as_ushort((char2)(val1_hi, val2_hi));
    const uint32_t base_lo = (uint32_t)(base_lo_u16) << 8u;
    const uint32_t base_hi = (uint32_t)(base_hi_u16) << 8u;
    // assume only BLOCK_SIZE and 256 being multiplies of 4*it.
    for (uint32_t index_ = (get_sub_group_local_id() + get_sub_group_size() * get_sub_group_id()) * 4u;
         index_ < 256u; index_ += BLOCK_SIZE * 4u) {

        const uint32_t shift3 = (index_ >> 3u) & 0x18u;

        const uint32_t pack_lo = base_lo | ((kpacked_iq2_k_lo << (24u - shift3)) & 0xff000000u);
        const uint32_t pack_hi = base_hi | ((kpacked_iq2_k_hi << (24u - shift3)) & 0xff000000u);

        lut[index_    ] = pack_lo + (uint8_t)(kvalues_iq2_k_const[0]);
        lut[index_ + 1] = pack_lo + (uint8_t)(kvalues_iq2_k_const[1]);
        lut[index_ + 2] = pack_lo + (uint8_t)(kvalues_iq2_k_const[2]);
        lut[index_ + 3] = pack_lo + (uint8_t)(kvalues_iq2_k_const[3]);
        lut[256u + index_    ] = pack_hi + (uint8_t)(kvalues_iq2_k_const[4]);
        lut[256u + index_ + 1] = pack_hi + (uint8_t)(kvalues_iq2_k_const[5]);
        lut[256u + index_ + 2] = pack_hi + (uint8_t)(kvalues_iq2_k_const[6]);
        lut[256u + index_ + 3] = pack_hi + (uint8_t)(kvalues_iq2_k_const[7]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

#if defined(DATA_A_IQ3_K) || defined(DATA_A_IQ3_KS)
static inline void init_iq3k_table(__local iqk_lut * lut) {
    const uint32_t laneid = get_sub_group_local_id();
    const uint32_t y_target = (bool)(laneid & 4u) ? kpacked32_iq3_k_hi : kpacked32_iq3_k_lo;
    const uint32_t y_shift = (laneid & 3u) << 3;
    const uint32_t y_value = ((y_target >> y_shift) & 0xffu) << 16;

    for (uint32_t index_ = (laneid + get_sub_group_size() * get_sub_group_id()) * 8u;
         index_ < 512u; index_ += BLOCK_SIZE * 8u) {
        const uint32_t z_shift = 24u - ((index_ >> 3u) & 0x18u);
        const uint32_t z_target = (bool)(index_ & 0x100u) ? kpacked32_iq3_k_hi : kpacked32_iq3_k_lo;
        const uint32_t z_value = (z_target << z_shift) & 0xff000000u;
        const uint32_t base = z_value | y_value;

        lut[index_      ] = base | ((uint8_t)(kvalues_iq3_k_const[0]) << 8);
        lut[index_ +  1u] = base | ((uint8_t)(kvalues_iq3_k_const[1]) << 8);
        lut[index_ +  2u] = base | ((uint8_t)(kvalues_iq3_k_const[2]) << 8);
        lut[index_ +  3u] = base | ((uint8_t)(kvalues_iq3_k_const[3]) << 8);
        lut[index_ +  4u] = base | ((uint8_t)(kvalues_iq3_k_const[4]) << 8);
        lut[index_ +  5u] = base | ((uint8_t)(kvalues_iq3_k_const[5]) << 8);
        lut[index_ +  6u] = base | ((uint8_t)(kvalues_iq3_k_const[6]) << 8);
        lut[index_ +  7u] = base | ((uint8_t)(kvalues_iq3_k_const[7]) << 8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

#if defined(DATA_A_IQ4_K) || defined(DATA_A_IQ4_KSS) || defined(DATA_A_IQ4_KS)
static inline void init_iq4k_table(__local iqk_lut * lut) {
    const uint32_t laneid = get_sub_group_local_id();
    if (get_sub_group_id() == 0) {
        const uint32_t packed = (bool)(laneid & 0x8u) ?
            ((bool)(laneid & 0x4u) ? kpacked32_iq4_k_3 : kpacked32_iq4_k_2) :
            ((bool)(laneid & 0x4u) ? kpacked32_iq4_k_1 : kpacked32_iq4_k_0);
        const uint16_t high_value_lo = (uint16_t)(packed >> ((laneid & 0x3u) << 3u)) << 8u;
        const uint16_t high_value_hi = high_value_lo + (uint16_t)(0x0400u);

        const uint32_t index = laneid * 16u;
        OPENCL_UNROLL for (uint32_t i = 0; i < 16u; ++i) {
            lut[index + i] = high_value_lo | (uint16_t)((uint8_t)(kvalues_iq4_k_const[i]));
        }
        OPENCL_UNROLL for (uint32_t i = 0; i < 16u; ++i) {
            lut[256u + index + i] = high_value_hi | (uint16_t)((uint8_t)(kvalues_iq4_k_const[i + 16u]));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

#if defined(DATA_A_IQ5_K) || defined(DATA_A_IQ5_KS)
static inline void init_iq5k_table(__local iqk_lut * lut) {
    const uint32_t invocation_id = get_local_id(0);
    for (uint32_t i = invocation_id; i < 32u; i += BLOCK_SIZE) {
        const uint32_t packed = (bool)(i & 0x10u) ?
            ((bool)(i & 0x8u) ?
                ((bool)(i & 0x4u) ? kpacked32_iq5_k_const[7] : kpacked32_iq5_k_const[6]) :
                ((bool)(i & 0x4u) ? kpacked32_iq5_k_const[5] : kpacked32_iq5_k_const[4])) :
            ((bool)(i & 0x8u) ?
                ((bool)(i & 0x4u) ? kpacked32_iq5_k_const[3] : kpacked32_iq5_k_const[2]) :
                ((bool)(i & 0x4u) ? kpacked32_iq5_k_const[1] : kpacked32_iq5_k_const[0]));
        const uint16_t high_value =
            ((uint16_t)(packed >> ((i & 0x3u) << 3u)) << 8u) ^ (uint16_t)(0x8000u);

        const uint32_t index = i * 32u;
        OPENCL_UNROLL for (uint32_t j = 0; j < 32u; ++j) {
            lut[index + j] = high_value | (uint16_t)((uint8_t)(kvalues_iq5_k_const[j]) ^ (uint8_t)(0x80u));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

#if defined(DATA_A_IQ2_KL)
static inline void init_iq2kl_table(__local iqk_lut * lut) {
    const uint32_t laneid = get_sub_group_local_id();
    const uint32_t sgid = get_sub_group_id();
    const uint32_t sgsize = get_sub_group_size();
    const uint32_t lane_val = kvalues_iq2_kl_const[laneid % 16u];
    //const ushort2 lane_val = as_ushort2(kvalues_iq2_kl_const[laneid % 16u]);

    for (uint32_t i = sgid * sgsize + laneid; i < 32u; i += BLOCK_SIZE) {
        const uint32_t val = sub_group_shuffle(lane_val, i / 2u);
        const uint32_t high_val = (bool)(i & 1u) ? (val & 0xffff0000u) : (val << 16u);
        //const uint high_val = (uint)(val[i & 1u]) << 16u;
        const uint32_t table_base = i * 32u;

        OPENCL_UNROLL for (uint32_t j = 0; j < 16u; ++j) {
            const ushort2 low_pair = as_ushort2(sub_group_broadcast(lane_val, j));
            lut[table_base + 2u * j     ] = high_val | low_pair.x;
            lut[table_base + 2u * j + 1u] = high_val | low_pair.y;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

#if defined(DATA_A_IQ6_K) || defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT)
#define NEEDS_INIT_IQ_SHMEM
static inline void init_iq_shmem(__local iqk_lut * lut) {
#if defined(DATA_A_IQ6_K)
    for (uint32_t i = get_local_id(0); i < 16; i += BLOCK_SIZE) {
        const uint32_t packed = kpacked32_iq6_k_const[i];
        const char4 values = as_char4(packed);
        lut[4 * i    ] = values.x;
        lut[4 * i + 1] = values.y;
        lut[4 * i + 2] = values.z;
        lut[4 * i + 3] = values.w;

        const char4 values_hi = as_char4(packed + 0x01010101u);
        lut[64 + 4 * i    ] = values_hi.x;
        lut[64 + 4 * i + 1] = values_hi.y;
        lut[64 + 4 * i + 2] = values_hi.z;
        lut[64 + 4 * i + 3] = values_hi.w;
    }
#endif
#if defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT)
    for (uint32_t i = get_local_id(0); i < 16; i += BLOCK_SIZE) {
        lut[i] = kvalues_iqkt_scale_const[i];
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif
