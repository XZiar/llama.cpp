#include "opencl_common.cl"

static inline uint32_t u4x4_to_u8x4(uint32_t x) {
    x = (x | (x << 8)) & 0x00ff00ffu;
    return (x | (x << 4)) & 0x0f0f0f0fu;
}

static inline uint32_t u2x4_to_u8x4(uint16_t x) {
    const uint32_t t = (x | (x << 6)) & (uint16_t)(0x3333);
    return (t | (t << 12u)) & 0x03030303u;
}

static inline uint32_t u2x4_to_u8x4_sub32(uint16_t x) {
    const uint16_t t = (x | (x << 6)) & (uint16_t)(0x3333);
    return (t * 0x10010u + 0xe0e0e0e0u) & 0xf0f0f0f0u;
}

static inline __attribute__((overloadable)) uint32_t test_bit_to_get_bit(uint32_t dat, int32_t idx_test, int32_t idx_get) {
    const uint32_t dat_shift = idx_test == idx_get ? dat :
        (idx_test < idx_get ? dat << (idx_get - idx_test) : dat >> (idx_test - idx_get));
    return dat_shift & (1u << idx_get);
}
static inline __attribute__((overloadable)) uint16_t test_bit_to_get_bit(uint16_t dat, int32_t idx_test, int32_t idx_get) {
    const uint16_t dat_shift = idx_test == idx_get ? dat :
        (idx_test < idx_get ? dat << (idx_get - idx_test) : dat >> (idx_test - idx_get));
    return dat_shift & ((uint16_t)(1) << idx_get);
}
static inline __attribute__((overloadable)) uint8_t test_bit_to_get_bit(uint8_t dat, int32_t idx_test, int32_t idx_get) {
    const uint8_t dat_shift = idx_test == idx_get ? dat :
        (idx_test < idx_get ? dat << (idx_get - idx_test) : dat >> (idx_test - idx_get));
    // intermediates are free to be promoted to i16
    return dat_shift & ((uint8_t)(1) << idx_get);
}

static inline __attribute__((overloadable)) uint8_t test_bit_to_get_high4(uint32_t dat, int32_t idx, uint8_t val) {
    const uint32_t shift = test_bit_to_get_bit(dat, idx, 2);
    return (uint8_t)(bitfieldExtract((uint32_t)(val), (int32_t)(shift), 4));
    // const uint dat_shift = idx == 2 ? dat : (idx < 2 ? dat << (2 - idx) : dat >> (idx - 2));
    // return (uchar)(bitfieldExtract((uint)(val), (int)(dat_shift & 4u), 4));
    // return (val >> (dat_shift & 4u)) & (uchar)(0x0F);
}

static inline __attribute__((overloadable)) uint16_t shift_to_get_high4(uint16_t shift, uint16_t val) {
    return (val >> shift) & (uint16_t)(0x0F);
    // return (ushort)(bitfieldExtract((uint)(val), shift, 4));
}
static inline __attribute__((overloadable)) uint8_t shift_to_get_high4(uint16_t shift, uint8_t val) {
    return (val >> shift) & (uint8_t)(0x0F);
    // return (uchar)(bitfieldExtract((uint)(val), shift, 4));
}

static inline __attribute__((overloadable)) uint16_t test_bit_to_get_high4(uint16_t dat, int32_t idx, uint16_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);
}
static inline __attribute__((overloadable)) uint8_t test_bit_to_get_high4(uint16_t dat, int32_t idx, uint8_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);

    // arithmetic/logic execution dtype is at least 16bit and src1 does not accept byte
    // LLVM's shift uses same dtype for all srcs, so promote val to u16
}

static inline __attribute__((overloadable)) uint16_t test_bit_to_get_high4(uint8_t dat, int32_t idx, uint16_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);
}
static inline __attribute__((overloadable)) uint8_t test_bit_to_get_high4(uint8_t dat, int32_t idx, uint8_t val) {
    const uint16_t shift = test_bit_to_get_bit(dat, idx, 2);
    return shift_to_get_high4(shift, val);
}

#define READ16x2(src, idx) as_uint((ushort2)(src[idx], src[idx + 1u]))
//#define READ16x2(src, idx) bitfieldInsert((uint)(src[idx]), (uint)(src[idx + 1u]), 16, 16)

#if defined(DATA_A_IQ2_K) || defined(DATA_A_IQ2_KS)
static inline __attribute__((overloadable)) int32_t unpack_iq2_k(__local iqk_lut * lut, uint32_t values, bool is_hi_table) {
    const uint32_t table_offset = is_hi_table ? 256u : 0u;
    const uint32_t index = table_offset + dot_4x8packed_uu_uint(values, 0x40100401u);
    return (int32_t)(lut[index]);
}
#endif

#if defined(DATA_A_IQ3_K) || defined(DATA_A_IQ3_KS)
static inline __attribute__((overloadable)) int32_t unpack_iq3_k(__local iqk_lut * lut, uint32_t ql, uint32_t qh, bool is_hi_table) {
    const uint32_t indexes = (ql & 0x03030303u) | ((qh & 0x01010101u) << 2u);
    const uint32_t index = dot_4x8packed_uu_uint(indexes, 0x40080100u);
    const uint32_t low_target = (bool)(qh & 0x1u) ? kpacked32_iq3_k_hi : kpacked32_iq3_k_lo;
    const uint32_t low_shift = (ql & 0x3u) << 3u;
    const uint32_t low_value = (low_target >> low_shift) & 0xffu;
    return (int32_t)((lut[index] | low_value) + (is_hi_table ? 0x04040404u : 0u));
}

static inline __attribute__((overloadable)) int32_t unpack_iq3_k(__local iqk_lut * lut, uint32_t ql, uint32_t qh, uint16_t shift_h, bool is_hi_table) {
    const uint16_t shift_l = (shift_h & (uint16_t)(3)) << 1;
    return unpack_iq3_k(lut, ql >> shift_l, qh >> shift_h, is_hi_table);
}

static inline __attribute__((overloadable)) int32_t unpack_iq3_k(__local iqk_lut * lut, uint32_t ql, uint32_t qh, uint16_t shift_h, uint16_t extra_bit01, int32_t hi_table_bit_idx) {
    const uint16_t shift_l = (shift_h & (uint16_t)(3)) << 1;
    const bool is_hi_table = (bool)(test_bit_to_get_bit(extra_bit01, hi_table_bit_idx, 6));
    return unpack_iq3_k(lut, ql >> shift_l, qh >> shift_h, is_hi_table);
}
#endif

#if defined(DATA_A_IQ4_K) || defined(DATA_A_IQ4_KSS) || defined(DATA_A_IQ4_KS)
static inline __attribute__((overloadable)) int32_t unpack_iq4_k(__local iqk_lut * lut, uint32_t values, bool is_hi_table) {
    const uint32_t table_base = is_hi_table ? 256u : 0u;
    const uint32_t index0 = table_base + dot_4x8packed_uu_uint(values & 0x00000F0Fu, 0x00001001u);
    const uint32_t index1 = table_base + dot_4x8packed_uu_uint(values & 0x0F0F0000u, 0x10010000u);
    return (int32_t)(as_uint((ushort2)(lut[index0], lut[index1])));
}

static inline __attribute__((overloadable)) int32_t unpack_iq4_k(__local iqk_lut * lut, uint32_t values, uint32_t shift, bool is_hi_table) {
    return unpack_iq4_k(lut, values >> shift, is_hi_table);
}

#endif

#if defined(DATA_A_IQ5_K) || defined(DATA_A_IQ5_KS)
static inline __attribute__((overloadable)) int32_t unpack_iq5_k(__local iqk_lut * lut, uint32_t ql, uint32_t qh, bool is_high_table) {
    const uint32_t indexes = (ql & 0x0F0F0F0Fu) | (qh & 0x10101010u);
    const uint32_t index0 = dot_4x8packed_uu_uint(indexes & 0x1f1fu, 0x00002001u); // WA for intel bug
    const uint32_t index1 = dot_4x8packed_uu_uint(indexes, 0x20010000u);
    const uint32_t values_lut = as_uint((ushort2)(lut[index0], lut[index1]));
    return (int32_t)((values_lut + (is_high_table ? 0x02020202u : 0u)) ^ 0x80808080u);
}

static inline __attribute__((overloadable)) int32_t unpack_iq5_k(__local iqk_lut * lut, uint32_t values, uint32_t qh, uint32_t shift, bool is_high_table) {
    return unpack_iq5_k(lut, values >> (4 * (shift & 1)), (qh >> shift) << 4u, is_high_table);
}
#endif

#if defined(DATA_A_IQ6_K)
static inline __attribute__((overloadable)) int32_t unpack_iq6_k(__local iqk_lut * lut, uint32_t values, uint32_t qh, uint32_t shift, bool is_hi_table) {
    const uint32_t low = (values >> (4 * ((shift / 2) & 1))) & 0x0F0F0F0Fu;
    const uint32_t high = ((qh >> shift) & 0x03030303u) << 4u;
    const uchar4 indexes = as_uchar4(low | high);
    const uchar4 values_lut = (uchar4)(lut[indexes.x],
                                     lut[indexes.y],
                                     lut[indexes.z],
                                     lut[indexes.w]);
    return (int32_t)(as_uint(values_lut) + (is_hi_table ? 0x01010101u : 0u));
}
#endif

#if defined(DATA_A_IQ2_KL)
static inline __attribute__((overloadable)) int2 unpack_iq2_kl(__local iqk_lut * lut, uint32_t values, uint32_t high) {
    const uint32_t indexes = (values & 0x0F0F0F0Fu) | ((high & 0x01010101u) << 4u);
    const uint32_t index0 = dot_4x8packed_uu_uint(indexes & 0x1f1fu, 0x00002001u); // WA for intel bug
    const uint32_t index1 = dot_4x8packed_uu_uint(indexes, 0x20010000u);
    return (int2)((int32_t)(lut[index0]), (int32_t)(lut[index1]));
}
#endif

#ifndef DATA_A_IQK_ROW
static inline float iqk_block_scale(const __global A_TYPE * weights) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    return (float) data_a->d;
}
#endif

#if defined(DATA_A_IQ2_K)
static inline void prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_idx = laneid & (uint16_t)(0x0c);
    const uint4 qs = (uint4)(data_a_packed32[ib_k].qs[qs_idx     ],
                             data_a_packed32[ib_k].qs[qs_idx + 1u],
                             data_a_packed32[ib_k].qs[qs_idx + 2u],
                             data_a_packed32[ib_k].qs[qs_idx + 3u]);
    const uint32_t scale_packed = data_a_packed32[ib_k].scales[is_high_half ? 1u : 0u];
    const uint32_t scale_shifted = scale_packed >> (is_high_16 ? 4 : 0);
    const uint32_t scale_sub8 = ((scale_shifted | 0xF0F0F0F0u) - 0x78787878u) ^ 0x80808080u;
    *a_scales = as_char4(scale_sub8);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift = slot << 1u;
        const uint16_t extra_shift_idx = shift + (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
        const bool is_hi_table = (bool)((data_a[ib_k].extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}

static inline void prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> (uint16_t)(2);
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_idx = laneid & (uint16_t)(0x0c);
    const uint4 qs = (uint4)(data_a_packed32[ib_k].qs[qs_idx     ],
                             data_a_packed32[ib_k].qs[qs_idx + 1u],
                             data_a_packed32[ib_k].qs[qs_idx + 2u],
                             data_a_packed32[ib_k].qs[qs_idx + 3u]);
    const uint32_t scale_packed = data_a_packed32[ib_k].scales[is_high_half ? 1u : 0u];
    const uint32_t scale_shifted = scale_packed >> (is_high_16 ? 4 : 0);
    const uint32_t scale_sub8 = ((scale_shifted | 0xF0F0F0F0u) - 0x78787878u) ^ 0x80808080u;
    *a_scales = as_char4(scale_sub8); // as_char4(scale_shifted & 0x0F0F0F0Fu) - (char4)(-8)
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift = preshift_i << 1u;
        const uint16_t extra_shift_idx = preshift_i * (uint16_t)(2) + (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
        const bool is_hi_table = (bool)((data_a[ib_k].extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                          unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                          unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                          unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ3_K)
static inline void prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_idx = subid << 3;
    const uint16_t qh_idx = is_high_16 ? (uint16_t)(8) : (uint16_t)(0);
    const uint32_t ql0 = READ16x2(data_a_packed16[ib_k].qs, qs_idx);
    const uint32_t ql1 = READ16x2(data_a_packed16[ib_k].qs, qs_idx + 2u);
    const uint32_t ql2 = READ16x2(data_a_packed16[ib_k].qs, qs_idx + 4u);
    const uint32_t ql3 = READ16x2(data_a_packed16[ib_k].qs, qs_idx + 6u);
    const uint32_t h_0 = READ16x2(data_a_packed16[ib_k].qh, qh_idx + (is_high_half ? 4u : 0u));
    const uint32_t h_1 = READ16x2(data_a_packed16[ib_k].qh, qh_idx + (is_high_half ? 6u : 2u));
    const uint32_t h_0_xor = sub_group_shuffle_xor(h_0, 8u);
    const uint32_t h_1_xor = sub_group_shuffle_xor(h_1, 8u);
    const uint32_t qh0 = is_high_half ? h_0_xor : h_0;
    const uint32_t qh1 = is_high_half ? h_1_xor : h_1;
    const uint32_t qh2 = is_high_half ? h_0 : h_0_xor;
    const uint32_t qh3 = is_high_half ? h_1 : h_1_xor;
    const uint16_t scale_shift = (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
    const uint32_t scale_idx = is_high_half ? 2u : 0u;
    const uint32_t scale_packed = READ16x2(data_a_packed16[ib_k].scales_l, scale_idx);
    const uint32_t scale_nibbles = (scale_packed >> (is_high_16 ? 4u : 0u)) & 0x0F0F0F0Fu;
    const uint32_t scale_shifted = (scale_nibbles << 1u) | 0x01010101u;
    const uint16_t scale_h = data_a_packed16[ib_k].scales_h >> scale_shift;
    const uint32_t scale_sign = ((scale_h & (uint16_t)(0x55)) * 0x41041u) & 0x01010101u;
    *a_scales = as_char4((scale_sign * 254u) ^ scale_shifted);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift_h = slot + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const uint16_t shift_l = slot << 1u;
        const uint16_t extra_shift_idx = shift_l + scale_shift;
        const bool is_hi_table = (bool)((data_a[ib_k].extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq3_k(lut, ql0 >> shift_l, qh0 >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql1 >> shift_l, qh1 >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql2 >> shift_l, qh2 >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql3 >> shift_l, qh3 >> shift_h, is_hi_table));
    }
}

static inline void prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> (uint16_t)(2);
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_idx = subid << 3;
    const uint16_t qh_idx = is_high_16 ? (uint16_t)(8) : (uint16_t)(0);
    const uint32_t ql0 = READ16x2(data_a_packed16[ib_k].qs, qs_idx);
    const uint32_t ql1 = READ16x2(data_a_packed16[ib_k].qs, qs_idx + 2u);
    const uint32_t ql2 = READ16x2(data_a_packed16[ib_k].qs, qs_idx + 4u);
    const uint32_t ql3 = READ16x2(data_a_packed16[ib_k].qs, qs_idx + 6u);
    const uint32_t h_0 = READ16x2(data_a_packed16[ib_k].qh, qh_idx + (is_high_half ? 4u : 0u));
    const uint32_t h_1 = READ16x2(data_a_packed16[ib_k].qh, qh_idx + (is_high_half ? 6u : 2u));
    const uint32_t h_0_xor = sub_group_shuffle_xor(h_0, 8u);
    const uint32_t h_1_xor = sub_group_shuffle_xor(h_1, 8u);
    const uint32_t qh0 = is_high_half ? h_0_xor : h_0;
    const uint32_t qh1 = is_high_half ? h_1_xor : h_1;
    const uint32_t qh2 = is_high_half ? h_0 : h_0_xor;
    const uint32_t qh3 = is_high_half ? h_1 : h_1_xor;
    const uint16_t scale_shift = (is_high_half ? (uint16_t)(8) : (uint16_t)(0)) + (uint16_t)(is_high_16);
    const uint32_t scale_idx = is_high_half ? 2u : 0u;
    const uint32_t scale_packed = READ16x2(data_a_packed16[ib_k].scales_l, scale_idx);
    const uint32_t scale_nibbles = (scale_packed >> (is_high_16 ? 4u : 0u)) & 0x0F0F0F0Fu;
    const uint32_t scale_shifted = (scale_nibbles << 1u) | 0x01010101u;
    const uint16_t scale_h = data_a_packed16[ib_k].scales_h >> scale_shift;
    const uint32_t scale_sign = ((scale_h & (uint16_t)(0x55)) * 0x41041u) & 0x01010101u;
    *a_scales = as_char4((scale_sign * 254u) ^ scale_shifted);
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift_h = preshift_i + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const uint16_t shift_l = preshift_i << 1u;
        const uint16_t extra_shift_idx = preshift_i * (uint16_t)(2) + scale_shift;
        const bool is_hi_table = (bool)((data_a[ib_k].extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq3_k(lut, ql0 >> shift_l, qh0 >> shift_h, is_hi_table),
                          unpack_iq3_k(lut, ql1 >> shift_l, qh1 >> shift_h, is_hi_table),
                          unpack_iq3_k(lut, ql2 >> shift_l, qh2 >> shift_h, is_hi_table),
                          unpack_iq3_k(lut, ql3 >> shift_l, qh3 >> shift_h, is_hi_table));

    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ4_K)
static inline void prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint16_t table_offset_bits = data_a[ib_k].extra >> (ib32 << 1u);
    const uint4 qs0 = (uint4)(data_a_packed32[ib_k].qs[qs_idx + 0u],
                              data_a_packed32[ib_k].qs[qs_idx + 1u],
                              data_a_packed32[ib_k].qs[qs_idx + 2u],
                              data_a_packed32[ib_k].qs[qs_idx + 3u]);
    const uint4 qs1 = (uint4)(data_a_packed32[ib_k].qs[qs_idx + 4u],
                              data_a_packed32[ib_k].qs[qs_idx + 5u],
                              data_a_packed32[ib_k].qs[qs_idx + 6u],
                              data_a_packed32[ib_k].qs[qs_idx + 7u]);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 2u) ? qs1 : qs0;
        const uint16_t shift = (slot & (uint16_t)(1)) << 2u;
        const bool is_hi_table = (bool)((table_offset_bits >> slot) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq4_k(lut, qs.x >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.y >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.z >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.w >> shift, is_hi_table));
    }

    const uint16_t scale_l = data_a_packed16[ib_k].scales_l[subid];
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint16_t scale_h = data_a[ib_k].scales_h[subid];
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h);
    *a_scales = as_char4(scale_lo | scale_hi);
}

static inline void prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED16 * data_a_packed16 = (const __global A_TYPE_PACKED16 *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t row = (uint16_t)(get_sub_group_local_id()) & (uint16_t)(3);
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint16_t table_offset_bits = data_a[ib_k].extra >> (ib32 << 1u);

    const bool swap_qs_halves = (bool)(row & (uint16_t)(2));
    const uint16_t qs_idx0 = qs_idx + (swap_qs_halves ? (uint16_t)(4) : (uint16_t)(0));
    const uint16_t qs_idx1 = qs_idx + (swap_qs_halves ? (uint16_t)(0) : (uint16_t)(4));
    const uint4 qs0 = (uint4)(data_a_packed32[ib_k].qs[qs_idx0 + 0u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 1u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 2u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 3u]);
    const uint4 qs1 = (uint4)(data_a_packed32[ib_k].qs[qs_idx1 + 0u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 1u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 2u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 3u]);
    const uint16_t shift0 = (row & (uint16_t)(1)) << 2u;
    const uint16_t shift1 = ((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2u;
    const bool is_hi_table0 = (bool)((table_offset_bits >> row) & (uint16_t)(1));
    const bool is_hi_table1 = (bool)((table_offset_bits >> (row ^ (uint16_t)(1))) & (uint16_t)(1));
    const bool is_hi_table2 = (bool)((table_offset_bits >> (row ^ (uint16_t)(2))) & (uint16_t)(1));
    const bool is_hi_table3 = (bool)((table_offset_bits >> (row ^ (uint16_t)(3))) & (uint16_t)(1));

    qs_a[0] = (int4)(unpack_iq4_k(lut, qs0.x >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.y >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.z >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.w >> shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq4_k(lut, qs0.x >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.y >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.z >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.w >> shift1, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq4_k(lut, qs1.x >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.y >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.z >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.w >> shift0, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq4_k(lut, qs1.x >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.y >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.z >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.w >> shift1, is_hi_table3));

    const uint16_t scale_l = data_a_packed16[ib_k].scales_l[subid];
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint16_t scale_h = data_a[ib_k].scales_h[subid];
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h);
    *a_scales = as_char4(scale_lo | scale_hi);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ5_K)
static inline void prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint4 qs0 = (uint4)(data_a_packed32[ib_k].qs[qs_idx + 0u],
                              data_a_packed32[ib_k].qs[qs_idx + 1u],
                              data_a_packed32[ib_k].qs[qs_idx + 2u],
                              data_a_packed32[ib_k].qs[qs_idx + 3u]);
    const uint4 qs1 = (uint4)(data_a_packed32[ib_k].qs[qs_idx + 4u],
                              data_a_packed32[ib_k].qs[qs_idx + 5u],
                              data_a_packed32[ib_k].qs[qs_idx + 6u],
                              data_a_packed32[ib_k].qs[qs_idx + 7u]);
    const uint4 qh0 = (uint4)(data_a_packed32[ib_k].qh[0], data_a_packed32[ib_k].qh[1],
                              data_a_packed32[ib_k].qh[2], data_a_packed32[ib_k].qh[3]);
    const uint4 qh1 = (uint4)(data_a_packed32[ib_k].qh[4], data_a_packed32[ib_k].qh[5],
                              data_a_packed32[ib_k].qh[6], data_a_packed32[ib_k].qh[7]);
    const uint16_t table_offset_bits = data_a[ib_k].extra >> (ib32 << 1u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t block = slot >> 1u;
        const uint4 qs = ((slot & 1u) ? qs1 : qs0) >> (block << 2u);
        const uint4 qh = (((slot & 1u) ? qh1 : qh0) >> ib32) << (4u - block);
        const bool is_high_table = (bool)((table_offset_bits >> slot) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq5_k(lut, qs.x, qh.x, is_high_table),
                            unpack_iq5_k(lut, qs.y, qh.y, is_high_table),
                            unpack_iq5_k(lut, qs.z, qh.z, is_high_table),
                            unpack_iq5_k(lut, qs.w, qh.w, is_high_table));
    }

    const uint16_t scale_l = (uint16_t)(data_a_packed32[ib_k].scales_l[subid >> 1] >>
                                      ((subid & (uint16_t)(1)) << 4));
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(data_a[ib_k].scales_h[subid]);
    *a_scales = as_char4(scale_lo | scale_hi);
}

static inline void prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint16_t qh_idx = (uint16_t)(0);
    const bool is_odd_row = (bool)(row & (uint16_t)(1));
    const uint16_t qs_idx0 = qs_idx + (is_odd_row ? (uint16_t)(4) : (uint16_t)(0));
    const uint16_t qs_idx1 = qs_idx + (is_odd_row ? (uint16_t)(0) : (uint16_t)(4));
    const uint16_t qh_idx0 = qh_idx + (is_odd_row ? (uint16_t)(4) : (uint16_t)(0));
    const uint16_t qh_idx1 = qh_idx + (is_odd_row ? (uint16_t)(0) : (uint16_t)(4));
    const uint4 qs0 = (uint4)(data_a_packed32[ib_k].qs[qs_idx0 + 0u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 1u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 2u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 3u]);
    const uint4 qs1 = (uint4)(data_a_packed32[ib_k].qs[qs_idx1 + 0u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 1u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 2u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 3u]);
    const uint4 qh0 = (uint4)(data_a_packed32[ib_k].qh[qh_idx0 + 0u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 1u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 2u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 3u]);
    const uint4 qh1 = (uint4)(data_a_packed32[ib_k].qh[qh_idx1 + 0u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 1u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 2u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 3u]);
    const bool is_high_first = (bool)(row & (uint16_t)(2));
    const uint4 qh_shifted0 = qh0 >> ib32;
    const uint4 qh_shifted1 = qh1 >> ib32;
    const uint16_t table_offset_bits = data_a[ib_k].extra >> (ib32 << 1);
    const bool is_high_table0 = (bool)((table_offset_bits >> row) & 1u);
    const bool is_high_table1 = (bool)((table_offset_bits >> (row ^ (uint16_t)(1))) & 1u);
    const bool is_high_table2 = (bool)((table_offset_bits >> (row ^ (uint16_t)(2))) & 1u);
    const bool is_high_table3 = (bool)((table_offset_bits >> (row ^ (uint16_t)(3))) & 1u);

    qs_a[0] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs0.x >> 4u) : qs0.x, is_high_first ? (qh_shifted0.x << 3u) : (qh_shifted0.x << 4u), is_high_table0),
                      unpack_iq5_k(lut, is_high_first ? (qs0.y >> 4u) : qs0.y, is_high_first ? (qh_shifted0.y << 3u) : (qh_shifted0.y << 4u), is_high_table0),
                      unpack_iq5_k(lut, is_high_first ? (qs0.z >> 4u) : qs0.z, is_high_first ? (qh_shifted0.z << 3u) : (qh_shifted0.z << 4u), is_high_table0),
                      unpack_iq5_k(lut, is_high_first ? (qs0.w >> 4u) : qs0.w, is_high_first ? (qh_shifted0.w << 3u) : (qh_shifted0.w << 4u), is_high_table0));
    qs_a[1] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs1.x >> 4u) : qs1.x, is_high_first ? (qh_shifted1.x << 3u) : (qh_shifted1.x << 4u), is_high_table1),
                      unpack_iq5_k(lut, is_high_first ? (qs1.y >> 4u) : qs1.y, is_high_first ? (qh_shifted1.y << 3u) : (qh_shifted1.y << 4u), is_high_table1),
                      unpack_iq5_k(lut, is_high_first ? (qs1.z >> 4u) : qs1.z, is_high_first ? (qh_shifted1.z << 3u) : (qh_shifted1.z << 4u), is_high_table1),
                      unpack_iq5_k(lut, is_high_first ? (qs1.w >> 4u) : qs1.w, is_high_first ? (qh_shifted1.w << 3u) : (qh_shifted1.w << 4u), is_high_table1));
    qs_a[2] = (int4)(unpack_iq5_k(lut, is_high_first ? qs0.x : (qs0.x >> 4u), is_high_first ? (qh_shifted0.x << 4u) : (qh_shifted0.x << 3u), is_high_table2),
                      unpack_iq5_k(lut, is_high_first ? qs0.y : (qs0.y >> 4u), is_high_first ? (qh_shifted0.y << 4u) : (qh_shifted0.y << 3u), is_high_table2),
                      unpack_iq5_k(lut, is_high_first ? qs0.z : (qs0.z >> 4u), is_high_first ? (qh_shifted0.z << 4u) : (qh_shifted0.z << 3u), is_high_table2),
                      unpack_iq5_k(lut, is_high_first ? qs0.w : (qs0.w >> 4u), is_high_first ? (qh_shifted0.w << 4u) : (qh_shifted0.w << 3u), is_high_table2));
    qs_a[3] = (int4)(unpack_iq5_k(lut, is_high_first ? qs1.x : (qs1.x >> 4u), is_high_first ? (qh_shifted1.x << 4u) : (qh_shifted1.x << 3u), is_high_table3),
                      unpack_iq5_k(lut, is_high_first ? qs1.y : (qs1.y >> 4u), is_high_first ? (qh_shifted1.y << 4u) : (qh_shifted1.y << 3u), is_high_table3),
                      unpack_iq5_k(lut, is_high_first ? qs1.z : (qs1.z >> 4u), is_high_first ? (qh_shifted1.z << 4u) : (qh_shifted1.z << 3u), is_high_table3),
                      unpack_iq5_k(lut, is_high_first ? qs1.w : (qs1.w >> 4u), is_high_first ? (qh_shifted1.w << 4u) : (qh_shifted1.w << 3u), is_high_table3));

    const uint16_t scale_l = (uint16_t)(data_a_packed32[ib_k].scales_l[subid >> 1] >>
                                      ((subid & (uint16_t)(1)) << 4));
    const uint32_t scale_lo = u4x4_to_u8x4(scale_l);
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(data_a[ib_k].scales_h[subid]);
    *a_scales = as_char4(scale_lo | scale_hi);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ6_K)
static inline void prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint16_t qs_idx = ib32 << 2u;
    const uint16_t qh_idx = (ib32 >> 2u) << 3u;
    const uint4 qs0 = (uint4)(data_a_packed32[ib_k].qs[qs_idx + 0u],
                              data_a_packed32[ib_k].qs[qs_idx + 1u],
                              data_a_packed32[ib_k].qs[qs_idx + 2u],
                              data_a_packed32[ib_k].qs[qs_idx + 3u]);
    const uint4 qs1 = (uint4)(data_a_packed32[ib_k].qs[qs_idx + 4u],
                              data_a_packed32[ib_k].qs[qs_idx + 5u],
                              data_a_packed32[ib_k].qs[qs_idx + 6u],
                              data_a_packed32[ib_k].qs[qs_idx + 7u]);
    const uint4 qh0 = (uint4)(data_a_packed32[ib_k].qh[qh_idx + 0u],
                              data_a_packed32[ib_k].qh[qh_idx + 1u],
                              data_a_packed32[ib_k].qh[qh_idx + 2u],
                              data_a_packed32[ib_k].qh[qh_idx + 3u]);
    const uint4 qh1 = (uint4)(data_a_packed32[ib_k].qh[qh_idx + 4u],
                              data_a_packed32[ib_k].qh[qh_idx + 5u],
                              data_a_packed32[ib_k].qh[qh_idx + 6u],
                              data_a_packed32[ib_k].qh[qh_idx + 7u]);
    const uint16_t table_offset_bits = data_a[ib_k].extra >> (ib32 << 1u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 1u) ? qs1 : qs0;
        const uint4 qh = (slot & 1u) ? qh1 : qh0;
        const uint16_t block = ib32 + (slot >> 1u);
        const uint16_t shift = (block & (uint16_t)(3)) << 1u;
        const bool is_hi_table = (bool)((table_offset_bits >> slot) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq6_k(lut, qs.x, qh.x, shift, is_hi_table),
                            unpack_iq6_k(lut, qs.y, qh.y, shift, is_hi_table),
                            unpack_iq6_k(lut, qs.z, qh.z, shift, is_hi_table),
                            unpack_iq6_k(lut, qs.w, qh.w, shift, is_hi_table));
    }

    *a_scales = as_char4(data_a_packed32[ib_k].scales[subid]);
}

static inline void prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t ib_k, int4 qs_a[4], char4 * a_scales) {
    const __global A_TYPE_BLOCK * data_a = (const __global A_TYPE_BLOCK *) weights;
    const __global A_TYPE_PACKED32 * data_a_packed32 = (const __global A_TYPE_PACKED32 *) weights;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2;
    const uint16_t ib32 = subid << 1;
    const uint16_t qs_idx = ib32 << 2;
    const uint16_t qh_idx = (ib32 >> 2) << 3;
    const uint16_t qs_idx0 = qs_idx + ((row & (uint16_t)(1)) << 2);
    const uint16_t qs_idx1 = qs_idx + (((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2);
    const uint16_t qh_idx0 = qh_idx + ((row & (uint16_t)(1)) << 2);
    const uint16_t qh_idx1 = qh_idx + (((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2);
    const uint4 qs0 = (uint4)(data_a_packed32[ib_k].qs[qs_idx0 + 0u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 1u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 2u],
                              data_a_packed32[ib_k].qs[qs_idx0 + 3u]);
    const uint4 qs1 = (uint4)(data_a_packed32[ib_k].qs[qs_idx1 + 0u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 1u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 2u],
                              data_a_packed32[ib_k].qs[qs_idx1 + 3u]);
    const uint4 qh0 = (uint4)(data_a_packed32[ib_k].qh[qh_idx0 + 0u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 1u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 2u],
                              data_a_packed32[ib_k].qh[qh_idx0 + 3u]);
    const uint4 qh1 = (uint4)(data_a_packed32[ib_k].qh[qh_idx1 + 0u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 1u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 2u],
                              data_a_packed32[ib_k].qh[qh_idx1 + 3u]);
    const uint16_t block0 = ib32 + ((row & (uint16_t)(2)) >> 1);
    const uint16_t block1 = ib32 + (((row ^ (uint16_t)(2)) & (uint16_t)(2)) >> 1);
    const uint16_t shift0 = (block0 & (uint16_t)(3)) << 1;
    const uint16_t shift1 = (block1 & (uint16_t)(3)) << 1;
    const uint16_t table_offset_bits = data_a[ib_k].extra >> (ib32 << 1);
    const bool is_hi_table0 = (bool)((table_offset_bits >> row) & 1u);
    const bool is_hi_table1 = (bool)((table_offset_bits >> (row ^ (uint16_t)(1))) & 1u);
    const bool is_hi_table2 = (bool)((table_offset_bits >> (row ^ (uint16_t)(2))) & 1u);
    const bool is_hi_table3 = (bool)((table_offset_bits >> (row ^ (uint16_t)(3))) & 1u);

    qs_a[0] = (int4)(unpack_iq6_k(lut, qs0.x, qh0.x, shift0, is_hi_table0),
                      unpack_iq6_k(lut, qs0.y, qh0.y, shift0, is_hi_table0),
                      unpack_iq6_k(lut, qs0.z, qh0.z, shift0, is_hi_table0),
                      unpack_iq6_k(lut, qs0.w, qh0.w, shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq6_k(lut, qs1.x, qh1.x, shift0, is_hi_table1),
                      unpack_iq6_k(lut, qs1.y, qh1.y, shift0, is_hi_table1),
                      unpack_iq6_k(lut, qs1.z, qh1.z, shift0, is_hi_table1),
                      unpack_iq6_k(lut, qs1.w, qh1.w, shift0, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq6_k(lut, qs0.x, qh0.x, shift1, is_hi_table2),
                      unpack_iq6_k(lut, qs0.y, qh0.y, shift1, is_hi_table2),
                      unpack_iq6_k(lut, qs0.z, qh0.z, shift1, is_hi_table2),
                      unpack_iq6_k(lut, qs0.w, qh0.w, shift1, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq6_k(lut, qs1.x, qh1.x, shift1, is_hi_table3),
                      unpack_iq6_k(lut, qs1.y, qh1.y, shift1, is_hi_table3),
                      unpack_iq6_k(lut, qs1.z, qh1.z, shift1, is_hi_table3),
                      unpack_iq6_k(lut, qs1.w, qh1.w, shift1, is_hi_table3));

    *a_scales = as_char4(data_a_packed32[ib_k].scales[subid]);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQK_ROW)
static inline uint8_t iqks_load_u8(const __global A_TYPE * weights, uint32_t offset) {
    return ((const __global uint8_t *) weights)[offset];
}

static inline uint16_t iqks_load_u16(const __global A_TYPE * weights, uint32_t offset) {
    OPENCL_ASSUME((offset & 1u) == 0u);
    return ((const __global uint16_t *) weights)[offset / 2u];
}

static inline uint32_t iqks_load_u32(const __global A_TYPE * weights, uint32_t offset) {
#if A_TYPE_ALIGN >= 4
    OPENCL_ASSUME((offset & 3u) == 0u);
    return ((const __global uint32_t *) weights)[offset / 4u];
#elif 1
    return as_uint(vload4(0, ((const __global uint8_t *) weights) + offset));
#elif defined(INTEL_IP_VERSION)
    uint32_t result;
    __asm__("{\n"
        ".decl gather_bytes v_type=G type=ub num_elts=64 align=GRF alias=<%0, 0>\n"
            "svm_gather.1.4 (M1, 16) %1.0 gather_bytes.0\n"
            "}\n"
            : "=rw"(result) : "rw"((ulong) ((const __global uint8_t *) weights + offset)));
    return result;
#else
    return as_uint((ushort2)(iqks_load_u16(weights, offset), iqks_load_u16(weights, offset + 2u)));
#endif
}

static inline float iqks_row_scale(const __global A_TYPE * weights, uint32_t row_offset) {
#if defined(A_ROW_META_IS_HALF)
    return (float)(as_half(iqks_load_u16(weights, row_offset)));
#else
    return as_float(iqks_load_u32(weights, row_offset));
#endif
}

#if defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT) || defined(DATA_A_IQ3_KT) || defined(DATA_A_IQ4_KT)
static inline int8_t iqkt_next(uint32_t * state) {
    *state *= 0xCBAC1FEDu;
    const uint32_t value = *state & 0x3F3F3F3Fu;
    return (int8_t)(dot_4x8packed_ss_int(value, 0x01010101u) + (-126));
}

static inline int32_t iqkt_value4(const __global A_TYPE * weights, uint32_t block_offset, uint8_t element) {
    const uint8_t group8 = (uint8_t)(element / 8u);
    const uint8_t pos8 = (uint8_t)(element % 8u);
    const uint8_t ib32 = (uint8_t)(element / 32u);
    uint32_t state;

#if defined(DATA_A_IQ1_KT)
    const uint8_t sh = iqks_load_u8(weights, block_offset + ib32);
    const uint8_t x = iqks_load_u8(weights, block_offset + 8 + group8);
    const uint8_t y_ = iqks_load_u8(weights, block_offset + 40 + group8 % 16);
    const uint8_t y = (bool)(element & 128u) ? y_ >> 4u : y_ & (uint8_t)(0x0F);
    const bool z = (bool)(sh & ((uint8_t)(1) << (4 + group8 % 4)));
    state = as_ushort((uchar2)(x, y)) | (uint16_t)(z ? 0x2000u : 0x1000u);
#elif defined(DATA_A_IQ2_KT) || defined(DATA_A_IQ3_KT)
    state = (uint32_t)(iqks_load_u16(weights, block_offset + 4 + 2 * group8)) + 4096;
#else
    const uint32_t header = iqks_load_u32(weights, block_offset + 4 * ib32);
    //const uchar seed_index = (ushort)(2 * group8 + pos8 / 4u);
    const uint16_t seed_index = (uint16_t)(bitfieldExtract((uint32_t)(element), 2, 1)) + ((element >> 2) & (uint8_t)(0x3e));
    const uint8_t x = iqks_load_u8(weights, block_offset + 32 + seed_index);
    const uint8_t y_ = iqks_load_u8(weights, block_offset + 96 + (seed_index % 32u));
    const uint8_t y = test_bit_to_get_high4(element, 7, y_);
    // const uchar z = (uchar)((header >> (8 + 3 * (seed_index % 8))) & 7);
    const uint32_t z = bitfieldExtract(header, 8 + 3 * (seed_index % (uint16_t)(8)), 3);
    // const bool w = (bool)(header & 1u);
    const uint32_t high = z + test_bit_to_get_bit(header, 0, 3) + 1u;
    state = as_ushort((uchar2)(x, y)) | ((uint32_t)(high) << 12u);
#endif

    const uint8_t count =
#if defined(DATA_A_IQ4_KT)
        (uint8_t)(pos8 % 4);
#else
        pos8;
#endif

    OPENCL_UNROLL for (uint8_t j = (uint8_t)(0); j < count; ++j) {
        iqkt_next(&state);
    }

    char4 values;
    values.x = iqkt_next(&state);
    values.y = iqkt_next(&state);
    values.z = iqkt_next(&state);
    values.w = iqkt_next(&state);

#if defined(DATA_A_IQ3_KT)
    const uchar4 signs = as_uchar4((iqks_load_u32(weights, block_offset + 68 + element % 32) >> ib32) & 0x01010101u);
    const char4 desired_sign = -convert_char4(signs);
    const char4 sign_mask = (values >> (int8_t)(7)) ^ desired_sign;
    values = (values ^ sign_mask) - sign_mask;
#endif
    return as_uint(values);
}

static inline int4 iqkt_unpack16(const __global A_TYPE * weights, uint32_t block_byte_offset, uint32_t element) {
    return (int4)(iqkt_value4(weights, block_byte_offset, (uint8_t)(element)),
                   iqkt_value4(weights, block_byte_offset, (uint8_t)(element + 4u)),
                   iqkt_value4(weights, block_byte_offset, (uint8_t)(element + 8u)),
                   iqkt_value4(weights, block_byte_offset, (uint8_t)(element + 12u)));
}

static inline int8_t iqkt_scale_i8(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, uint32_t ib32) {
#if defined(DATA_A_IQ1_KT)
    const uint8_t scale = iqks_load_u8(weights, block_byte_offset + ib32) & (uint8_t)(0x0F);
    return (int8_t)(lut[scale]);
#elif defined(DATA_A_IQ2_KT)
    const uint8_t scale_packed = iqks_load_u8(weights, block_byte_offset + (ib32 & 3u));
    const uint8_t scale = (scale_packed >> (4u * (ib32 >> 2u))) & (uint8_t)(0x0F);
    return (int8_t)(lut[scale]);
#elif defined(DATA_A_IQ3_KT)
    const uint8_t scale_packed = iqks_load_u8(weights, block_byte_offset + (ib32 & 3u));
    return (int8_t)((scale_packed >> (4u * (ib32 >> 2u))) & (uint8_t)(0x0F));
#else
    return (int8_t)((int32_t)(iqks_load_u8(weights, block_byte_offset + (ib32 << 2u)) >> 1u) - 64);
#endif
}

static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint32_t block0 = (uint32_t)(subid) << 1u;
    const uint32_t block1 = block0 + 1u;

    qs_a[0] = iqkt_unpack16(weights, block_byte_offset, block0 << 5u);
    qs_a[1] = iqkt_unpack16(weights, block_byte_offset, (block0 << 5u) + 16u);
    qs_a[2] = iqkt_unpack16(weights, block_byte_offset, block1 << 5u);
    qs_a[3] = iqkt_unpack16(weights, block_byte_offset, (block1 << 5u) + 16u);

    const int8_t scale0 = iqkt_scale_i8(weights, lut, block_byte_offset, block0);
    const int8_t scale1 = iqkt_scale_i8(weights, lut, block_byte_offset, block1);
    *a_scales = (char4)(scale0, scale0, scale1, scale1);
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> (uint16_t)(2);
    const uint32_t block_base = (uint32_t)(subid) << 1u;
    const uint32_t block0 = block_base + (((uint32_t)(row) & 2u) >> 1u);
    const uint32_t block1 = block_base + ((((uint32_t)(row) ^ 2u) & 2u) >> 1u);
    const uint32_t half0 = ((uint32_t)(row) & 1u) << 4u;
    const uint32_t half1 = (((uint32_t)(row) ^ 1u) & 1u) << 4u;

    qs_a[0] = iqkt_unpack16(weights, block_byte_offset, (block0 << 5u) + half0);
    qs_a[1] = iqkt_unpack16(weights, block_byte_offset, (block0 << 5u) + half1);
    qs_a[2] = iqkt_unpack16(weights, block_byte_offset, (block1 << 5u) + half0);
    qs_a[3] = iqkt_unpack16(weights, block_byte_offset, (block1 << 5u) + half1);

    const int8_t scale0 = iqkt_scale_i8(weights, lut, block_byte_offset, block_base);
    const int8_t scale1 = iqkt_scale_i8(weights, lut, block_byte_offset, block_base + 1u);
    *a_scales = (char4)(scale0, scale0, scale1, scale1);
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ2_KS)
static inline void rm_prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = laneid & (uint16_t)(0x0c);
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint32_t qs_offset_bytes = block_byte_offset + 6u + 4u * qs_offset;
    const uint4 qs = (uint4)(iqks_load_u32(weights, qs_offset_bytes),
                            iqks_load_u32(weights, qs_offset_bytes + 4u),
                            iqks_load_u32(weights, qs_offset_bytes + 8u),
                            iqks_load_u32(weights, qs_offset_bytes + 12u));
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + 2u + (is_high_half ? 2u : 0u));
    const uint32_t scale_lo4 = u4x4_to_u8x4(scale_packed);
    const uint32_t e = extra >> (is_high_half ? 12u : 8u);
    const uint32_t neg_scale_hi4bit = (~e) & 0x0fu;
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift = slot << 1u;
        const uint16_t extra_shift_idx = slot + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const bool is_hi_table = (bool)((extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                            unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}

static inline void rm_prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> (uint16_t)(2);
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = laneid & (uint16_t)(0x0c);
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint32_t qs_offset_bytes = block_byte_offset + 6u + 4u * qs_offset;
    const uint4 qs = (uint4)(iqks_load_u32(weights, qs_offset_bytes),
                           iqks_load_u32(weights, qs_offset_bytes + 4u),
                           iqks_load_u32(weights, qs_offset_bytes + 8u),
                           iqks_load_u32(weights, qs_offset_bytes + 12u));
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + 2u + (is_high_half ? 2u : 0u));
    const uint32_t scale_lo4 = u4x4_to_u8x4(scale_packed);
    const uint32_t e = extra >> (is_high_half ? 12u : 8u);
    const uint32_t neg_scale_hi4bit = (~e) & 0x0fu;
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift = preshift_i << 1;
        const uint16_t extra_shift_idx = preshift_i + (is_high_half ? (uint16_t)(4) : (uint16_t)(0));
        const bool is_hi_table = (bool)((extra >> extra_shift_idx) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq2_k(lut, (qs.x >> shift) & 0x03030303u, is_hi_table),
                          unpack_iq2_k(lut, (qs.y >> shift) & 0x03030303u, is_hi_table),
                          unpack_iq2_k(lut, (qs.z >> shift) & 0x03030303u, is_hi_table),
                          unpack_iq2_k(lut, (qs.w >> shift) & 0x03030303u, is_hi_table));
    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ3_KS)
static inline void rm_prepare_a_k16x4_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = (is_high_half ? (uint16_t)(32) : (uint16_t)(0)) +
                               (is_high_16 ? (uint16_t)(16) : (uint16_t)(0));
    const uint16_t qh_offset = is_high_16 ? (uint16_t)(16) : (uint16_t)(0);
    const uint32_t qs_offset_bytes = block_byte_offset + 6u + qs_offset;
    const uint32_t qh_offset_bytes = block_byte_offset + 70u + qh_offset;
    const uint32_t ql0 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes      ), iqks_load_u16(weights, qs_offset_bytes +  2u)));
    const uint32_t ql1 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes +  4u), iqks_load_u16(weights, qs_offset_bytes +  6u)));
    const uint32_t ql2 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes +  8u), iqks_load_u16(weights, qs_offset_bytes + 10u)));
    const uint32_t ql3 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes + 12u), iqks_load_u16(weights, qs_offset_bytes + 14u)));
    const uint32_t h_0 = as_uint((ushort2)(iqks_load_u16(weights, qh_offset_bytes + (is_high_half ?  8u :  0u)),
                                         iqks_load_u16(weights, qh_offset_bytes + (is_high_half ? 10u :  2u))));
    const uint32_t h_1 = as_uint((ushort2)(iqks_load_u16(weights, qh_offset_bytes + (is_high_half ? 12u :  4u)),
                                         iqks_load_u16(weights, qh_offset_bytes + (is_high_half ? 14u :  6u))));
    const uint32_t h_0_xor = sub_group_shuffle_xor(h_0, 8u);
    const uint32_t h_1_xor = sub_group_shuffle_xor(h_1, 8u);
    const uint32_t qh0 = is_high_half ? h_0_xor : h_0;
    const uint32_t qh1 = is_high_half ? h_1_xor : h_1;
    const uint32_t qh2 = is_high_half ? h_0 : h_0_xor;
    const uint32_t qh3 = is_high_half ? h_1 : h_1_xor;
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint16_t scale_group_offset = is_high_half ? 4u : 0u;
    const uint32_t scale_packed = iqks_load_u32(weights, block_byte_offset + 2u);
    const uint32_t scale_lo4 = (scale_packed >> scale_group_offset) & 0x0f0f0f0fu;
    const uint16_t neg_scale_hi4bit = (~(extra >> scale_group_offset)) & (uint16_t)(0x0f);
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t shift_h = slot + scale_group_offset;
        const uint16_t shift_l = slot << 1u;
        const bool is_hi_table = (bool)((extra >> (shift_h + (uint16_t)(8))) & (uint16_t)(1));

        qs_a[slot] = (int4)(unpack_iq3_k(lut, ql0 >> shift_l, qh0 >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql1 >> shift_l, qh1 >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql2 >> shift_l, qh2 >> shift_h, is_hi_table),
                            unpack_iq3_k(lut, ql3 >> shift_l, qh3 >> shift_h, is_hi_table));
    }
}

static inline void rm_prepare_a_k16x4_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2;
    const bool is_high_16 = (bool)(subid & (uint16_t)(1));
    const bool is_high_half = (bool)(subid & (uint16_t)(2));
    const uint16_t qs_offset = (is_high_half ? (uint16_t)(32) : (uint16_t)(0)) +
                               (is_high_16 ? (uint16_t)(16) : (uint16_t)(0));
    const uint16_t qh_offset = is_high_16 ? (uint16_t)(16) : (uint16_t)(0);
    const uint32_t qs_offset_bytes = block_byte_offset +  6u + qs_offset;
    const uint32_t qh_offset_bytes = block_byte_offset + 70u + qh_offset;
    const uint32_t ql0 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes      ), iqks_load_u16(weights, qs_offset_bytes +  2u)));
    const uint32_t ql1 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes +  4u), iqks_load_u16(weights, qs_offset_bytes +  6u)));
    const uint32_t ql2 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes +  8u), iqks_load_u16(weights, qs_offset_bytes + 10u)));
    const uint32_t ql3 = as_uint((ushort2)(iqks_load_u16(weights, qs_offset_bytes + 12u), iqks_load_u16(weights, qs_offset_bytes + 14u)));
    const uint32_t h_0 = as_uint((ushort2)(iqks_load_u16(weights, qh_offset_bytes + (is_high_half ?  8u :  0u)),
                                      iqks_load_u16(weights, qh_offset_bytes + (is_high_half ? 10u :  2u))));
    const uint32_t h_1 = as_uint((ushort2)(iqks_load_u16(weights, qh_offset_bytes + (is_high_half ? 12u :  4u)),
                                      iqks_load_u16(weights, qh_offset_bytes + (is_high_half ? 14u :  6u))));
    const uint32_t h_0_xor = sub_group_shuffle_xor(h_0, 8u);
    const uint32_t h_1_xor = sub_group_shuffle_xor(h_1, 8u);
    const uint32_t qh0 = is_high_half ? h_0_xor : h_0;
    const uint32_t qh1 = is_high_half ? h_1_xor : h_1;
    const uint32_t qh2 = is_high_half ? h_0 : h_0_xor;
    const uint32_t qh3 = is_high_half ? h_1 : h_1_xor;
    const uint16_t extra = iqks_load_u16(weights, block_byte_offset);
    const uint32_t scale_group_offset = is_high_half ? 4u : 0u;
    const uint32_t scale_packed = iqks_load_u32(weights, block_byte_offset + 2u);
    const uint32_t scale_lo4 = (scale_packed >> (is_high_half ? 4u : 0u)) & 0x0f0f0f0fu;
    const uint16_t e = extra >> (is_high_half ? 4u : 0u);
    const uint16_t neg_scale_hi4bit = (~e) & (uint16_t)(0x0f);
    const uint32_t scale_hi4 = ((neg_scale_hi4bit * 0x00204081u) & 0x01010101u) * 0xf0u;
    *a_scales = as_char4(scale_lo4 | scale_hi4);
    const uint16_t row = laneid & (uint16_t)(3);

    OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(4); ++i) {
        const uint16_t preshift_i = i ^ row;
        const uint16_t shift_h = preshift_i + (uint16_t)(scale_group_offset);
        const uint16_t shift_l = preshift_i << 1;
        const bool is_hi_table = (bool)((extra >> (shift_h + (uint16_t)(8))) & (uint16_t)(1));

        qs_a[i] = (int4)(unpack_iq3_k(lut, ql0 >> shift_l, qh0 >> shift_h, is_hi_table),
                          unpack_iq3_k(lut, ql1 >> shift_l, qh1 >> shift_h, is_hi_table),
                          unpack_iq3_k(lut, ql2 >> shift_l, qh2 >> shift_h, is_hi_table),
                          unpack_iq3_k(lut, ql3 >> shift_l, qh3 >> shift_h, is_hi_table));
    }
}
#define SG_A_SHAPE_16x4
#endif

#if defined(DATA_A_IQ4_KS)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4u);
    const uint4 qs0 = (uint4)(iqks_load_u32(weights, qs_offset +  0u),
                             iqks_load_u32(weights, qs_offset +  4u),
                             iqks_load_u32(weights, qs_offset +  8u),
                             iqks_load_u32(weights, qs_offset + 12u));
    const uint4 qs1 = (uint4)(iqks_load_u32(weights, qs_offset + 16u),
                             iqks_load_u32(weights, qs_offset + 20u),
                             iqks_load_u32(weights, qs_offset + 24u),
                             iqks_load_u32(weights, qs_offset + 28u));
    const ushort2 scale_repeated = convert_ushort2(as_uchar2(iqks_load_u16(weights, block_byte_offset + ib32))) * (uint16_t)(0x0101);
    *a_scales = as_char4((as_uint(scale_repeated) & 0xfefefefeu) ^ 0x81818181u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 2u) ? qs1 : qs0;
        const uint16_t shift = (slot & (uint16_t)(1)) << 2u;
        const bool is_hi_table = (bool)(scale_repeated[slot >> 1u] & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq4_k(lut, qs.x >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.y >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.z >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.w >> shift, is_hi_table));
    }
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2;
    const uint16_t ib32 = subid << 1;
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4);

    const bool swap_qs_halves = (bool)(row & (uint16_t)(2));
    const uint32_t qs_offset0 = qs_offset + (swap_qs_halves ? 16u : 0u);
    const uint32_t qs_offset1 = qs_offset + (swap_qs_halves ? 0u : 16u);
    const uint4 qs0 = (uint4)(iqks_load_u32(weights, qs_offset0 +  0u),
                            iqks_load_u32(weights, qs_offset0 +  4u),
                            iqks_load_u32(weights, qs_offset0 +  8u),
                            iqks_load_u32(weights, qs_offset0 + 12u));
    const uint4 qs1 = (uint4)(iqks_load_u32(weights, qs_offset1 +  0u),
                            iqks_load_u32(weights, qs_offset1 +  4u),
                            iqks_load_u32(weights, qs_offset1 +  8u),
                            iqks_load_u32(weights, qs_offset1 + 12u));
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + ib32);
    const uchar2 scale_bytes = as_uchar2(scale_packed);
    const uint16_t scale_lo = (uint16_t)(scale_bytes.x) * (uint16_t)(0x0101);
    const uint16_t scale_hi = (uint16_t)(scale_bytes.y) * (uint16_t)(0x0101);
    const uint32_t scale_repeated = as_uint((ushort2)(scale_lo, scale_hi));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint16_t table_bits = ((scale_lo & (uint16_t)(1)) * (uint16_t)(3)) |
                                ((scale_hi & (uint16_t)(1)) * (uint16_t)(12));
    const uint16_t shift0 = (row & (uint16_t)(1)) << 2;
    const uint16_t shift1 = ((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2;
    const bool is_hi_table0 = (bool)((table_bits >> row) & 1u);
    const bool is_hi_table1 = (bool)((table_bits >> (row ^ (uint16_t)(1))) & 1u);
    const bool is_hi_table2 = (bool)((table_bits >> (row ^ (uint16_t)(2))) & 1u);
    const bool is_hi_table3 = (bool)((table_bits >> (row ^ (uint16_t)(3))) & 1u);

    qs_a[0] = (int4)(unpack_iq4_k(lut, qs0.x >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.y >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.z >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.w >> shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq4_k(lut, qs0.x >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.y >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.z >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.w >> shift1, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq4_k(lut, qs1.x >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.y >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.z >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.w >> shift0, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq4_k(lut, qs1.x >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.y >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.z >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.w >> shift1, is_hi_table3));
}
#define SG_A_SHAPE_32x2
#endif

#if defined(DATA_A_IQ4_KSS)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint32_t qs_offset = block_byte_offset + (ib32 << 4u);
    const uint4 qs0_raw = (uint4)(iqks_load_u32(weights, qs_offset +  0u),
                                 iqks_load_u32(weights, qs_offset +  4u),
                                 iqks_load_u32(weights, qs_offset +  8u),
                                 iqks_load_u32(weights, qs_offset + 12u));
    const uint4 qs1_raw = (uint4)(iqks_load_u32(weights, qs_offset + 16u),
                                 iqks_load_u32(weights, qs_offset + 20u),
                                 iqks_load_u32(weights, qs_offset + 24u),
                                 iqks_load_u32(weights, qs_offset + 28u));

    const uint32_t scale_bits0 = (qs0_raw.x & 0x00010001u) |
                                ((qs0_raw.y & 0x00010001u) << 2u) |
                                ((qs0_raw.z & 0x00010001u) << 4u) |
                                ((qs0_raw.w & 0x00010001u) << 6u);
    const uint32_t scale_bits1 = (qs1_raw.x & 0x00010001u) |
                                ((qs1_raw.y & 0x00010001u) << 2u) |
                                ((qs1_raw.z & 0x00010001u) << 4u) |
                                ((qs1_raw.w & 0x00010001u) << 6u);
    const uint16_t scale0 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits0, 0x00020001u));
    const uint16_t scale1 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits1, 0x00020001u));
    const uint32_t scale_repeated = as_uint((ushort2)(scale0, scale1) * (uint16_t)(0x0101));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint4 qs0_masked = qs0_raw & 0xfffefffeu;
    const uint4 qs1_masked = qs1_raw & 0xfffefffeu;
    const uint4 qs0 = qs0_masked ^ (qs0_masked >> 1u);
    const uint4 qs1 = qs1_masked ^ (qs1_masked >> 1u);
    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint4 qs = (slot & 2u) ? qs1 : qs0;
        const uint16_t shift = (slot & (uint16_t)(1)) << 2u;
        const bool is_hi_table = (bool)(((slot & 2u) ? scale1 : scale0) & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq4_k(lut, qs.x >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.y >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.z >> shift, is_hi_table),
                            unpack_iq4_k(lut, qs.w >> shift, is_hi_table));
    }
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2;
    const uint16_t ib32 = subid << 1;
    const uint32_t qs_offset = block_byte_offset + (ib32 << 4);
    const bool swap_qs_halves = (bool)(row & (uint16_t)(2));
    const uint32_t qs_offset0 = qs_offset + (swap_qs_halves ? 16u : 0u);
    const uint32_t qs_offset1 = qs_offset + (swap_qs_halves ? 0u : 16u);

    const uint4 qs0_raw = (uint4)(iqks_load_u32(weights, qs_offset0 +  0u),
                                iqks_load_u32(weights, qs_offset0 +  4u),
                                iqks_load_u32(weights, qs_offset0 +  8u),
                                iqks_load_u32(weights, qs_offset0 + 12u));
    const uint4 qs1_raw = (uint4)(iqks_load_u32(weights, qs_offset1 +  0u),
                                iqks_load_u32(weights, qs_offset1 +  4u),
                                iqks_load_u32(weights, qs_offset1 +  8u),
                                iqks_load_u32(weights, qs_offset1 + 12u));

    const uint32_t scale_bits0 = (qs0_raw.x & 0x00010001u) |
                             ((qs0_raw.y & 0x00010001u) << 2) |
                             ((qs0_raw.z & 0x00010001u) << 4) |
                             ((qs0_raw.w & 0x00010001u) << 6);
    const uint32_t scale_bits1 = (qs1_raw.x & 0x00010001u) |
                             ((qs1_raw.y & 0x00010001u) << 2) |
                             ((qs1_raw.z & 0x00010001u) << 4) |
                             ((qs1_raw.w & 0x00010001u) << 6);
    const uint16_t scale0 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits0, 0x00020001u));
    const uint16_t scale1 = (uint16_t)(dot_4x8packed_uu_uint(scale_bits1, 0x00020001u));
    const uint16_t scale0_repeated = scale0 * (uint16_t)(0x0101);
    const uint16_t scale1_repeated = scale1 * (uint16_t)(0x0101);
    const uint32_t scale_repeated = as_uint((ushort2)(scale0_repeated, scale1_repeated));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint4 qs0_masked = qs0_raw & 0xfffefffeu;
    const uint4 qs1_masked = qs1_raw & 0xfffefffeu;
    const uint4 qs0 = qs0_masked ^ (qs0_masked >> 1u);
    const uint4 qs1 = qs1_masked ^ (qs1_masked >> 1u);

    const uint16_t shift0 = (row & (uint16_t)(1)) << 2;
    const uint16_t shift1 = ((row ^ (uint16_t)(1)) & (uint16_t)(1)) << 2;
    const bool is_hi_table0 = (bool)(scale0 & (uint16_t)(1u));
    const bool is_hi_table1 = (bool)(scale0 & (uint16_t)(1u));
    const bool is_hi_table2 = (bool)(scale1 & (uint16_t)(1u));
    const bool is_hi_table3 = (bool)(scale1 & (uint16_t)(1u));

    qs_a[0] = (int4)(unpack_iq4_k(lut, qs0.x >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.y >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.z >> shift0, is_hi_table0),
                      unpack_iq4_k(lut, qs0.w >> shift0, is_hi_table0));
    qs_a[1] = (int4)(unpack_iq4_k(lut, qs0.x >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.y >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.z >> shift1, is_hi_table1),
                      unpack_iq4_k(lut, qs0.w >> shift1, is_hi_table1));
    qs_a[2] = (int4)(unpack_iq4_k(lut, qs1.x >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.y >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.z >> shift0, is_hi_table2),
                      unpack_iq4_k(lut, qs1.w >> shift0, is_hi_table2));
    qs_a[3] = (int4)(unpack_iq4_k(lut, qs1.x >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.y >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.z >> shift1, is_hi_table3),
                      unpack_iq4_k(lut, qs1.w >> shift1, is_hi_table3));
}
#define SG_A_SHAPE_32x2
#define SG_A_SCALE_SHIFTED
#endif

#if defined(DATA_A_IQ2_KL)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t subid = laneid >> 2u;
    const uint16_t ib32 = subid << 1u;
    const bool is_high_half = (bool)(laneid & (uint16_t)(8));
    const uint32_t qs_offset = block_byte_offset + 6u + (ib32 << 3u);
    const uint32_t qh_offset = block_byte_offset + 70u + (is_high_half ? 8u : 0u);
    const uint2 qs0 = (uint2)(iqks_load_u32(weights, qs_offset +  0u),
                             iqks_load_u32(weights, qs_offset +  4u));
    const uint2 qs1 = (uint2)(iqks_load_u32(weights, qs_offset +  8u),
                             iqks_load_u32(weights, qs_offset + 12u));
    const uint2 qh_raw = (uint2)(iqks_load_u32(weights, qh_offset + 0u),
                                iqks_load_u32(weights, qh_offset + 4u));
    const uint2 qh_raw_xor = shuffle_xor_uint2(qh_raw, 8u);
    const uint2 qh0 = is_high_half ? qh_raw_xor : qh_raw;
    const uint2 qh1 = is_high_half ? qh_raw : qh_raw_xor;

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t block = slot >> 1u;
        const uint2 qs = ((slot & 1u) ? qs1 : qs0) >> (block << 2u);
        const uint2 qh = ((slot & 1u) ? qh1 : qh0) >> (ib32 + block);
        const int2 values0 = unpack_iq2_kl(lut, qs.x, qh.x);
        const int2 values1 = unpack_iq2_kl(lut, qs.y, qh.y);
        qs_a[slot] = (int4)(values0, values1);
    }

    const uint32_t scale_offset = block_byte_offset + 2u + (ib32 & (uint16_t)(3));
    const uint16_t scale_l = iqks_load_u16(weights, scale_offset);
    const uint16_t scale_h = iqks_load_u16(weights, block_byte_offset) >> (ib32 << 1u);
    const uint16_t scale_shift = ib32 & (uint16_t)(4);
    const uint16_t scale_nibbles = (scale_l >> scale_shift) & (uint16_t)(0x0f0f);
    const uint32_t scale_lo = u4x4_to_u8x4(scale_nibbles * (uint16_t)(0x11));
    const uint16_t scale_h_repeated = ((scale_h & (uint16_t)(3)) * (uint16_t)(5)) |
                                      (((scale_h >> 2u) & (uint16_t)(3)) * (uint16_t)(0x50));
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h_repeated);
    *a_scales = as_char4(scale_lo | scale_hi);
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> 2u;
    const uint16_t ib32 = subid << 1u;
    const bool is_odd_row = (bool)(row & (uint16_t)(1));
    const bool is_high_half = (bool)(laneid & (uint16_t)(8));
    const uint32_t qs_offset = block_byte_offset + 6u + (ib32 << 3u);
    const uint32_t qh_offset = block_byte_offset + 70u + (is_high_half ? 8u : 0u);

    const uint32_t qs_offset0 = qs_offset + (is_odd_row ? 8u : 0u);
    const uint32_t qs_offset1 = qs_offset + (is_odd_row ? 0u : 8u);
    const uint2 qs0 = (uint2)(iqks_load_u32(weights, qs_offset0 + 0u),
                            iqks_load_u32(weights, qs_offset0 + 4u));
    const uint2 qs1 = (uint2)(iqks_load_u32(weights, qs_offset1 + 0u),
                            iqks_load_u32(weights, qs_offset1 + 4u));
    const uint2 qh_raw = (uint2)(iqks_load_u32(weights, qh_offset + 0u),
                               iqks_load_u32(weights, qh_offset + 4u));
    const uint2 qh_raw_xor = shuffle_xor_uint2(qh_raw, 8u);
    const bool swap_qh = is_high_half != is_odd_row;
    const uint2 qh0 = swap_qh ? qh_raw_xor : qh_raw;
    const uint2 qh1 = swap_qh ? qh_raw : qh_raw_xor;

    const bool is_high_block = (bool)(laneid & (uint16_t)(2));
    const uint16_t block0 = ib32 + (is_high_block ? (uint16_t)(1) : (uint16_t)(0));
    const uint16_t block1 = ib32 + (is_high_block ? (uint16_t)(0) : (uint16_t)(1));
    const uint16_t shift0 = is_high_block ? (uint16_t)(4) : (uint16_t)(0);
    const uint16_t shift1 = is_high_block ? (uint16_t)(0) : (uint16_t)(4);
    const int2 values00 = unpack_iq2_kl(lut, qs0.x >> shift0, qh0.x >> block0);
    const int2 values01 = unpack_iq2_kl(lut, qs0.y >> shift0, qh0.y >> block0);
    const int2 values10 = unpack_iq2_kl(lut, qs1.x >> shift0, qh1.x >> block0);
    const int2 values11 = unpack_iq2_kl(lut, qs1.y >> shift0, qh1.y >> block0);
    const int2 values20 = unpack_iq2_kl(lut, qs0.x >> shift1, qh0.x >> block1);
    const int2 values21 = unpack_iq2_kl(lut, qs0.y >> shift1, qh0.y >> block1);
    const int2 values30 = unpack_iq2_kl(lut, qs1.x >> shift1, qh1.x >> block1);
    const int2 values31 = unpack_iq2_kl(lut, qs1.y >> shift1, qh1.y >> block1);

    qs_a[0] = (int4)(values00.x, values00.y, values01.x, values01.y);
    qs_a[1] = (int4)(values10.x, values10.y, values11.x, values11.y);
    qs_a[2] = (int4)(values20.x, values20.y, values21.x, values21.y);
    qs_a[3] = (int4)(values30.x, values30.y, values31.x, values31.y);

    const uint32_t scale_offset = block_byte_offset + 2u + (ib32 & (uint16_t)(3));
    const uint16_t scale_l = iqks_load_u16(weights, scale_offset);
    const uint16_t scale_h = iqks_load_u16(weights, block_byte_offset) >> (ib32 << 1u);
    const uint16_t scale_shift = ib32 & (uint16_t)(4);
    const uint16_t scale_nibbles = (scale_l >> scale_shift) & (uint16_t)(0x0f0f);
    const uint32_t scale_lo = u4x4_to_u8x4(scale_nibbles * (uint16_t)(0x11));
    const uint16_t scale_h_repeated = ((scale_h & (uint16_t)(3)) * (uint16_t)(5)) |
                                      (((scale_h >> 2u) & (uint16_t)(3)) * (uint16_t)(0x50));
    const uint32_t scale_hi = u2x4_to_u8x4_sub32(scale_h_repeated);
    const char4 scale_values = as_char4(scale_lo | scale_hi);
    *a_scales = (bool)(row & (uint16_t)(2)) ? scale_values.zwxy : scale_values;
}
#define SG_A_SHAPE_32x2
#define SG_A_SCALE_SHIFTED
#endif

#if defined(DATA_A_IQ5_KS)
static inline void rm_prepare_a_k32x2_iter(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t subid = (uint16_t)(get_sub_group_local_id()) >> 2u;
    const uint16_t ib32 = subid << 1u;
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4u);
    const uint32_t qh_offset = block_byte_offset + 136u;
    const uint4 qs0 = (uint4)(iqks_load_u32(weights, qs_offset +  0u),
                             iqks_load_u32(weights, qs_offset +  4u),
                             iqks_load_u32(weights, qs_offset +  8u),
                             iqks_load_u32(weights, qs_offset + 12u));
    const uint4 qs1 = (uint4)(iqks_load_u32(weights, qs_offset + 16u),
                             iqks_load_u32(weights, qs_offset + 20u),
                             iqks_load_u32(weights, qs_offset + 24u),
                             iqks_load_u32(weights, qs_offset + 28u));
    const uint4 qh0 = (uint4)(iqks_load_u32(weights, qh_offset +  0u),
                             iqks_load_u32(weights, qh_offset +  4u),
                             iqks_load_u32(weights, qh_offset +  8u),
                             iqks_load_u32(weights, qh_offset + 12u));
    const uint4 qh1 = (uint4)(iqks_load_u32(weights, qh_offset + 16u),
                             iqks_load_u32(weights, qh_offset + 20u),
                             iqks_load_u32(weights, qh_offset + 24u),
                             iqks_load_u32(weights, qh_offset + 28u));
    const ushort2 scale_repeated = convert_ushort2(as_uchar2(iqks_load_u16(weights, block_byte_offset + ib32))) * (uint16_t)(0x0101);
    *a_scales = as_char4((as_uint(scale_repeated) & 0xfefefefeu) ^ 0x81818181u);

    OPENCL_UNROLL for (uint16_t slot = 0; slot < 4u; ++slot) {
        const uint16_t block = slot >> 1u;
        const uint4 qs = ((slot & 1u) ? qs1 : qs0) >> (block << 2u);
        const uint4 qh = (((slot & 1u) ? qh1 : qh0) >> ib32) << (4u - block);
        const bool is_high_table = (bool)(scale_repeated[block] & (uint16_t)(1));
        qs_a[slot] = (int4)(unpack_iq5_k(lut, qs.x, qh.x, is_high_table),
                            unpack_iq5_k(lut, qs.y, qh.y, is_high_table),
                            unpack_iq5_k(lut, qs.z, qh.z, is_high_table),
                            unpack_iq5_k(lut, qs.w, qh.w, is_high_table));
    }
}

static inline void rm_prepare_a_k32x2_iter_shifted(const __global A_TYPE * weights, __local iqk_lut * lut, uint32_t block_byte_offset, int4 qs_a[4], char4 * a_scales) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
    const uint16_t subid = laneid >> (uint16_t)(2);
    const uint16_t ib32 = subid << (uint16_t)(1);
    const uint32_t qs_offset = block_byte_offset + 8u + (ib32 << 4u);
    const uint32_t qh_offset = block_byte_offset + 136u;

    const bool is_odd_row = (bool)(row & (uint16_t)(1));
    const uint32_t qs_offset0 = qs_offset + (is_odd_row ? 16u : 0u);
    const uint32_t qs_offset1 = qs_offset + (is_odd_row ? 0u : 16u);
    const uint32_t qh_offset0 = qh_offset + (is_odd_row ? 16u : 0u);
    const uint32_t qh_offset1 = qh_offset + (is_odd_row ? 0u : 16u);
    const uint4 qs0 = (uint4)(iqks_load_u32(weights, qs_offset0 +  0u),
                            iqks_load_u32(weights, qs_offset0 +  4u),
                            iqks_load_u32(weights, qs_offset0 +  8u),
                            iqks_load_u32(weights, qs_offset0 + 12u));
    const uint4 qs1 = (uint4)(iqks_load_u32(weights, qs_offset1 +  0u),
                            iqks_load_u32(weights, qs_offset1 +  4u),
                            iqks_load_u32(weights, qs_offset1 +  8u),
                            iqks_load_u32(weights, qs_offset1 + 12u));
    const uint4 qh0 = (uint4)(iqks_load_u32(weights, qh_offset0 +  0u),
                            iqks_load_u32(weights, qh_offset0 +  4u),
                            iqks_load_u32(weights, qh_offset0 +  8u),
                            iqks_load_u32(weights, qh_offset0 + 12u));
    const uint4 qh1 = (uint4)(iqks_load_u32(weights, qh_offset1 +  0u),
                            iqks_load_u32(weights, qh_offset1 +  4u),
                            iqks_load_u32(weights, qh_offset1 +  8u),
                            iqks_load_u32(weights, qh_offset1 + 12u));

    const bool is_high_first = (bool)(row & (uint16_t)(2));
    const uint4 qh_shifted0 = qh0 >> ib32;
    const uint4 qh_shifted1 = qh1 >> ib32;
    const uint16_t block0 = ib32 + ((row & (uint16_t)(2)) >> 1u);
    const uint16_t block1 = ib32 + (((row ^ (uint16_t)(2)) & (uint16_t)(2)) >> 1u);
    const uint16_t scale_packed = iqks_load_u16(weights, block_byte_offset + ib32);
    const uchar2 scale_bytes = as_uchar2(scale_packed);
    const uint16_t scale_lo = (uint16_t)(scale_bytes.x) * (uint16_t)(0x0101);
    const uint16_t scale_hi = (uint16_t)(scale_bytes.y) * (uint16_t)(0x0101);
    const uint32_t scale_repeated = as_uint((ushort2)(scale_lo, scale_hi));
    *a_scales = as_char4((scale_repeated & 0xfefefefeu) ^ 0x81818181u);

    const uint16_t scale_table_bits = (scale_packed | (scale_packed >> 7u)) & (uint16_t)(3);
    const bool is_high_table0 = (bool)((scale_table_bits >> (block0 - ib32)) & (uint16_t)(1));
    const bool is_high_table1 = is_high_table0;
    const bool is_high_table2 = (bool)((scale_table_bits >> (block1 - ib32)) & (uint16_t)(1));
    const bool is_high_table3 = is_high_table2;

    qs_a[0] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs0.x >> 4u) : qs0.x, is_high_first ? (qh_shifted0.x << 3u) : (qh_shifted0.x << 4u), is_high_table0),
                      unpack_iq5_k(lut, is_high_first ? (qs0.y >> 4u) : qs0.y, is_high_first ? (qh_shifted0.y << 3u) : (qh_shifted0.y << 4u), is_high_table0),
                      unpack_iq5_k(lut, is_high_first ? (qs0.z >> 4u) : qs0.z, is_high_first ? (qh_shifted0.z << 3u) : (qh_shifted0.z << 4u), is_high_table0),
                      unpack_iq5_k(lut, is_high_first ? (qs0.w >> 4u) : qs0.w, is_high_first ? (qh_shifted0.w << 3u) : (qh_shifted0.w << 4u), is_high_table0));
    qs_a[1] = (int4)(unpack_iq5_k(lut, is_high_first ? (qs1.x >> 4u) : qs1.x, is_high_first ? (qh_shifted1.x << 3u) : (qh_shifted1.x << 4u), is_high_table1),
                      unpack_iq5_k(lut, is_high_first ? (qs1.y >> 4u) : qs1.y, is_high_first ? (qh_shifted1.y << 3u) : (qh_shifted1.y << 4u), is_high_table1),
                      unpack_iq5_k(lut, is_high_first ? (qs1.z >> 4u) : qs1.z, is_high_first ? (qh_shifted1.z << 3u) : (qh_shifted1.z << 4u), is_high_table1),
                      unpack_iq5_k(lut, is_high_first ? (qs1.w >> 4u) : qs1.w, is_high_first ? (qh_shifted1.w << 3u) : (qh_shifted1.w << 4u), is_high_table1));
    qs_a[2] = (int4)(unpack_iq5_k(lut, is_high_first ? qs0.x : (qs0.x >> 4u), is_high_first ? (qh_shifted0.x << 4u) : (qh_shifted0.x << 3u), is_high_table2),
                      unpack_iq5_k(lut, is_high_first ? qs0.y : (qs0.y >> 4u), is_high_first ? (qh_shifted0.y << 4u) : (qh_shifted0.y << 3u), is_high_table2),
                      unpack_iq5_k(lut, is_high_first ? qs0.z : (qs0.z >> 4u), is_high_first ? (qh_shifted0.z << 4u) : (qh_shifted0.z << 3u), is_high_table2),
                      unpack_iq5_k(lut, is_high_first ? qs0.w : (qs0.w >> 4u), is_high_first ? (qh_shifted0.w << 4u) : (qh_shifted0.w << 3u), is_high_table2));
    qs_a[3] = (int4)(unpack_iq5_k(lut, is_high_first ? qs1.x : (qs1.x >> 4u), is_high_first ? (qh_shifted1.x << 4u) : (qh_shifted1.x << 3u), is_high_table3),
                      unpack_iq5_k(lut, is_high_first ? qs1.y : (qs1.y >> 4u), is_high_first ? (qh_shifted1.y << 4u) : (qh_shifted1.y << 3u), is_high_table3),
                      unpack_iq5_k(lut, is_high_first ? qs1.z : (qs1.z >> 4u), is_high_first ? (qh_shifted1.z << 4u) : (qh_shifted1.z << 3u), is_high_table3),
                      unpack_iq5_k(lut, is_high_first ? qs1.w : (qs1.w >> 4u), is_high_first ? (qh_shifted1.w << 4u) : (qh_shifted1.w << 3u), is_high_table3));
}
#define SG_A_SHAPE_32x2
#endif
#endif
