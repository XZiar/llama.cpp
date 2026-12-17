#ifndef GGML_ICL_INIT_QUANT_LUT_CL
#define GGML_ICL_INIT_QUANT_LUT_CL

#include "types.cl"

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

#if defined(DATA_A_IQ2_K) || defined(DATA_A_IQ2_KS)
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 512
__constant int8_t kvalues_iq2_k_const[8] = {
    (int8_t)(-31), (int8_t)(-13), (int8_t)(1), (int8_t)(17), (int8_t)(-26), (int8_t)(-8), (int8_t)(6), (int8_t)(22)
};
__constant uint32_t kpacked_iq2_k_lo = 0x1101F3E1u; // -31, -13, 1, 17
__constant uint32_t kpacked_iq2_k_hi = 0x1606F8E6u; // -26,  -8, 6, 22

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
    const uint32_t wg_size = get_num_sub_groups() * get_sub_group_size();
    // assume only wg_size and 256 being multiplies of 4*it.
    for (uint32_t index_ = (get_sub_group_local_id() + get_sub_group_size() * get_sub_group_id()) * 4u;
         index_ < 256u; index_ += wg_size * 4u) {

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

static inline __attribute__((overloadable)) int32_t unpack_iq2_k(__local iqk_lut * lut, uint32_t values, bool is_hi_table) {
    const uint32_t table_offset = is_hi_table ? 256u : 0u;
    const uint32_t index = table_offset + dot_4x8packed_uu_uint(values, 0x40100401u);
    return (int32_t)(lut[index]);
}

#elif defined(DATA_A_IQ3_K) || defined(DATA_A_IQ3_KS)
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 512
__constant int8_t kvalues_iq3_k_const[16] = {
    (int8_t)(-63), (int8_t)(-40), (int8_t)(-23), (int8_t)(-10), (int8_t)(1), (int8_t)(13), (int8_t)(28), (int8_t)(47),
    (int8_t)(-59), (int8_t)(-36), (int8_t)(-19), (int8_t)(-6), (int8_t)(5), (int8_t)(17), (int8_t)(32), (int8_t)(51)
};
__constant uint32_t kpacked32_iq3_k_lo = 0xF6E9D8C1u;
__constant uint32_t kpacked32_iq3_k_hi = 0x2F1C0D01u;

static inline void init_iq3k_table(__local iqk_lut * lut) {
    const uint32_t laneid = get_sub_group_local_id();
    const uint32_t y_target = (bool)(laneid & 4u) ? kpacked32_iq3_k_hi : kpacked32_iq3_k_lo;
    const uint32_t y_shift = (laneid & 3u) << 3;
    const uint32_t y_value = ((y_target >> y_shift) & 0xffu) << 16;
    const uint32_t wg_size = get_num_sub_groups() * get_sub_group_size();

    for (uint32_t index_ = (laneid + get_sub_group_size() * get_sub_group_id()) * 8u;
         index_ < 512u; index_ += wg_size * 8u) {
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

#elif defined(DATA_A_IQ4_K) || defined(DATA_A_IQ4_KSS) || defined(DATA_A_IQ4_KS)
typedef uint16_t iqk_lut;
#define IQK_LUT_SIZE 512
__constant int8_t kvalues_iq4_k_const[32] = {
    (int8_t)(-127), (int8_t)(-104), (int8_t)(-83), (int8_t)(-65), (int8_t)(-49), (int8_t)(-35), (int8_t)(-22), (int8_t)(-10), (int8_t)(1), (int8_t)(13), (int8_t)(25), (int8_t)(38), (int8_t)(53), (int8_t)(69), (int8_t)(89), (int8_t)(113),
    (int8_t)(-123), (int8_t)(-100), (int8_t)(-79), (int8_t)(-61), (int8_t)(-45), (int8_t)(-31), (int8_t)(-18), (int8_t)(-6), (int8_t)(5), (int8_t)(17), (int8_t)(29), (int8_t)(42), (int8_t)(57), (int8_t)(73), (int8_t)(93), (int8_t)(117)
};
__constant uint32_t kpacked32_iq4_k_0 = 0xBFAD9881u;
__constant uint32_t kpacked32_iq4_k_1 = 0xF6EADDCFu;
__constant uint32_t kpacked32_iq4_k_2 = 0x26190D01u;
__constant uint32_t kpacked32_iq4_k_3 = 0x71594535u;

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

static inline __attribute__((overloadable)) int32_t unpack_iq4_k(__local iqk_lut * lut, uint32_t values, bool is_hi_table) {
    const uint32_t table_base = is_hi_table ? 256u : 0u;
    const uint32_t index0 = table_base + dot_4x8packed_uu_uint(values & 0x00000F0Fu, 0x00001001u);
    const uint32_t index1 = table_base + dot_4x8packed_uu_uint(values & 0x0F0F0000u, 0x10010000u);
    return (int32_t)(as_uint((ushort2)(lut[index0], lut[index1])));
}

static inline __attribute__((overloadable)) int32_t unpack_iq4_k(__local iqk_lut * lut, uint32_t values, uint32_t shift, bool is_hi_table) {
    return unpack_iq4_k(lut, values >> shift, is_hi_table);
}

#elif defined(DATA_A_IQ5_K) || defined(DATA_A_IQ5_KS)
typedef uint16_t iqk_lut;
#define IQK_LUT_SIZE 1024
__constant int8_t kvalues_iq5_k_const[64] = {
    (int8_t)(-126), (int8_t)(-114), (int8_t)(-103), (int8_t)(-92), (int8_t)(-83), (int8_t)(-74), (int8_t)(-65), (int8_t)(-57), (int8_t)(-50), (int8_t)(-43), (int8_t)(-36), (int8_t)(-30), (int8_t)(-24), (int8_t)(-18), (int8_t)(-12), (int8_t)(-6),
    (int8_t)(-1), (int8_t)(5), (int8_t)(11), (int8_t)(17), (int8_t)(23), (int8_t)(29), (int8_t)(36), (int8_t)(43), (int8_t)(51), (int8_t)(59), (int8_t)(68), (int8_t)(77), (int8_t)(87), (int8_t)(97), (int8_t)(109), (int8_t)(121),
    (int8_t)(-124), (int8_t)(-112), (int8_t)(-101), (int8_t)(-90), (int8_t)(-81), (int8_t)(-72), (int8_t)(-63), (int8_t)(-55), (int8_t)(-48), (int8_t)(-41), (int8_t)(-34), (int8_t)(-28), (int8_t)(-22), (int8_t)(-16), (int8_t)(-10), (int8_t)(-4),
    (int8_t)(1), (int8_t)(7), (int8_t)(13), (int8_t)(19), (int8_t)(25), (int8_t)(31), (int8_t)(38), (int8_t)(45), (int8_t)(53), (int8_t)(61), (int8_t)(70), (int8_t)(79), (int8_t)(89), (int8_t)(99), (int8_t)(111), (int8_t)(123)
};
__constant uint32_t kpacked32_iq5_k_const[16] = {
    0xA4998E82u, 0xC7BFB6ADu, 0xE2DCD5CEu, 0xFAF4EEE8u,
    0x110B05FFu, 0x2B241D17u, 0x4D443B33u, 0x796D6157u,
    0xA69B9084u, 0xC9C1B8AFu, 0xE4DED7D0u, 0xFCF6F0EAu,
    0x130D0701u, 0x2D261F19u, 0x4F463D35u, 0x7B6F6359u
};

static inline void init_iq5k_table(__local iqk_lut * lut) {
    const uint32_t sglid = get_sub_group_local_id();
    const uint32_t sgid = get_sub_group_id();
    const uint32_t sgsize = get_sub_group_size();
    const uint32_t wg_size = get_num_sub_groups() * sgsize;
    for (uint32_t i = sgid * sgsize + sglid; i < 32u; i += wg_size) {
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

#elif defined(DATA_A_IQ2_KL)
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 1024
__constant uint32_t kvalues_iq2_kl_const[16] = {
    0x0DC1E9C1u, 0xF6D8C1D8u, 0x2FD80DD8u, 0xE9E9D8E9u,
    0x0DE901E9u, 0xC1F61CE9u, 0x0DF601F6u, 0xE9012FF6u,
    0x0101F601u, 0x1C010D01u, 0xE90DD80Du, 0x010DF60Du,
    0xC11C0D0Du, 0x011CE91Cu, 0x2F1C1C1Cu, 0x0D2FE92Fu
};

static inline void init_iq2kl_table(__local iqk_lut * lut) {
    const uint32_t laneid = get_sub_group_local_id();
    const uint32_t sgid = get_sub_group_id();
    const uint32_t sgsize = get_sub_group_size();
    const uint32_t wg_size = get_num_sub_groups() * sgsize;
    const uint32_t lane_val = kvalues_iq2_kl_const[laneid % 16u];
    //const ushort2 lane_val = as_ushort2(kvalues_iq2_kl_const[laneid % 16u]);

    for (uint32_t i = sgid * sgsize + laneid; i < 32u; i += wg_size) {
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

static inline __attribute__((overloadable)) int2 unpack_iq2_kl(__local iqk_lut * lut, uint32_t values, uint32_t high) {
    const uint32_t indexes = (values & 0x0F0F0F0Fu) | ((high & 0x01010101u) << 4u);
    const uint32_t index0 = dot_4x8packed_uu_uint(indexes & 0x1f1fu, 0x00002001u); // WA for intel bug
    const uint32_t index1 = dot_4x8packed_uu_uint(indexes, 0x20010000u);
    return (int2)((int32_t)(lut[index0]), (int32_t)(lut[index1]));
}

#elif defined(DATA_A_IQ6_K)
typedef int8_t iqk_lut;
#define IQK_LUT_SIZE 128
__constant uint32_t kpacked32_iq6_k_const[16] = {
    0x938D8781u, 0xA8A39E98u, 0xBAB6B1ACu, 0xCAC6C2BEu,
    0xD8D4D1CDu, 0xE4E1DEDBu, 0xF0EDEAE7u, 0xFBF8F5F3u,
    0x060300FEu, 0x110E0C09u, 0x1E1B1714u, 0x2C282421u,
    0x3B37332Fu, 0x4D48443Fu, 0x625C5752u, 0x79736D67u
};

static inline void init_iq6k_table(__local iqk_lut * lut) {
    const uint32_t sglid = get_sub_group_local_id();
    const uint32_t sgid = get_sub_group_id();
    const uint32_t sgsize = get_sub_group_size();
    const uint32_t wg_size = get_num_sub_groups() * sgsize;
    for (uint32_t i = sgid * sgsize + sglid; i < 16; i += wg_size) {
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
    barrier(CLK_LOCAL_MEM_FENCE);
}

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

#elif defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT)
typedef int8_t iqk_lut;
#define IQK_LUT_SIZE 16
__constant int8_t kvalues_iqkt_scale_const[16] = {
    (int8_t)(-127), (int8_t)(-104), (int8_t)(-83), (int8_t)(-65), (int8_t)(-49), (int8_t)(-35), (int8_t)(-22), (int8_t)(-10),
    (int8_t)(1), (int8_t)(13), (int8_t)(25), (int8_t)(38), (int8_t)(53), (int8_t)(69), (int8_t)(89), (int8_t)(113)
};

static inline void init_iqkt_table(__local iqk_lut * lut) {
    const uint32_t sglid = get_sub_group_local_id();
    const uint32_t sgid = get_sub_group_id();
    const uint32_t sgsize = get_sub_group_size();
    const uint32_t wg_size = get_num_sub_groups() * sgsize;
    for (uint32_t i = sgid * sgsize + sglid; i < 16; i += wg_size) {
        lut[i] = kvalues_iqkt_scale_const[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#else
typedef uint32_t iqk_lut;
#define IQK_LUT_SIZE 1
#endif

static inline void init_quant_lut(__local iqk_lut * lut) {
#if defined(DATA_A_IQ2_K) || defined(DATA_A_IQ2_KS)
    init_iq2k_table(lut);
#elif defined(DATA_A_IQ2_KL)
    init_iq2kl_table(lut);
#elif defined(DATA_A_IQ3_K) || defined(DATA_A_IQ3_KS)
    init_iq3k_table(lut);
#elif defined(DATA_A_IQ4_K) || defined(DATA_A_IQ4_KSS) || defined(DATA_A_IQ4_KS)
    init_iq4k_table(lut);
#elif defined(DATA_A_IQ5_K) || defined(DATA_A_IQ5_KS)
    init_iq5k_table(lut);
#elif defined(DATA_A_IQ6_K)
    init_iq6k_table(lut);
#elif defined(DATA_A_IQ1_KT) || defined(DATA_A_IQ2_KT)
    init_iqkt_table(lut);
#endif
}

#endif // GGML_ICL_INIT_QUANT_LUT_CL
