#define IQK_MMQ_LUT
#define IQK_MMQ_LUT_LARGE
#define MMQ
typedef float D_TYPE;
typedef float FLOAT_TYPE;

#include "mul_mat_vec_base.cl"

#include "mmq_iqk.cl"

#ifdef MUL_MAT_ID_DUAL
# define NO_EXPORT
# include "glu.cl"
# undef NO_EXPORT
#endif

#define SGROW_SUBGROUP_SIZE 16
typedef block_q8_1_x4_packed128 B_TYPEV4;
typedef float4 FLOAT_TYPE4;

#define NUM_ROWS 4

#ifdef MUL_MAT_ID_DUAL
# if !defined(MUL_MAT_ID) || defined(MMID_REDUCE_EXPERTS) || NUM_K_COOP != 1
#   error MUL_MAT_ID_DUAL requires MUL_MAT_ID and NUM_K_COOP == 1, and excludes MMID_REDUCE_EXPERTS
# endif
# define SGROW_MMID_SUBGROUPS (2 * MMID_EXP_BATCH)
#elif defined(MUL_MAT_ID)
# define SGROW_MMID_SUBGROUPS MMID_EXP_BATCH
#endif

#ifdef MUL_MAT_ID
typedef FLOAT_TYPE sgrow_scratch[SGROW_MMID_SUBGROUPS][NUM_ROWS][NUM_K_COOP][NUM_COLS];
#else
typedef FLOAT_TYPE sgrow_scratch[NUM_ROWS][NUM_K_COOP][NUM_COLS];
#endif

#ifdef MMID_REDUCE_EXPERTS
# if !defined(MUL_MAT_ID) || NUM_K_COOP != 1 || MMID_EXP_BATCH <= 1 || MMID_EXP_BATCH > SGROW_SUBGROUP_SIZE || NUM_COLS != 1
#   error MMID_REDUCE_EXPERTS requires MUL_MAT_ID, NUM_K_COOP == 1, 1 < MMID_EXP_BATCH <= SGROW_SUBGROUP_SIZE, and NUM_COLS == 1
# endif
#endif

#ifdef MMID_ACT_SHARE
# if !(defined(MUL_MAT_ID) && defined(INTEL_IP_VERSION) && !defined(SGROW_NOASM) && NUM_K_COOP == 1 && NUM_COLS == 1)
#   error MMID_ACT_SHARE requires MUL_MAT_ID, INTEL_IP_VERSION, NUM_K_COOP == 1 and NUM_COLS == 1
# endif
# if MMID_ACT_SHARE <= 0 || MMID_ACT_SHARE % 256 != 0
#   error MMID_ACT_SHARE must be a positive multiple of 256
# endif
#define SGROW_ACT_BLOCKS (MMID_ACT_SHARE / QUANT_K)

// one QUANT_K slice of the activation, lane-ordered for sgrow_iter
typedef struct {
    int4 qs[SGROW_SUBGROUP_SIZE];
    float ds[SGROW_SUBGROUP_SIZE];
} sgrow_act_block;
#endif

#if defined(INTEL_IP_VERSION) && !defined(SGROW_NOASM)

# define SGROW_DP4A_SLOT(SLOT, AX, AY, AZ, AW) \
    "dp4a (M1, 16) %" #SLOT "(0,0)<1> 0x0:d qs_b_x(0," #SLOT ")<4;4,0> %" #AX "(0,0)<8;8,1>\n" \
    "dp4a (M1, 16) %" #SLOT "(0,0)<1> %" #SLOT "(0,0)<8;8,1> qs_b_y(0," #SLOT ")<4;4,0> %" #AY "(0,0)<8;8,1>\n" \
    "dp4a (M1, 16) %" #SLOT "(0,0)<1> %" #SLOT "(0,0)<8;8,1> qs_b_z(0," #SLOT ")<4;4,0> %" #AZ "(0,0)<8;8,1>\n" \
    "dp4a (M1, 16) %" #SLOT "(0,0)<1> %" #SLOT "(0,0)<8;8,1> qs_b_w(0," #SLOT ")<4;4,0> %" #AW "(0,0)<8;8,1>\n"

static inline int4 sgrow_gather_dp4a(const int4 qs_b, const int4 qs_a[4]) {
    int32_t q_sums[4];
# if 0
    OPENCL_UNROLL for (uint32_t slot = 0; slot < 4u; ++slot) {
        const int4 qs_b_slot = (int4)(quad_broadcast(qs_b.x, slot),
                                        quad_broadcast(qs_b.y, slot),
                                        quad_broadcast(qs_b.z, slot),
                                        quad_broadcast(qs_b.w, slot));
        q_sums[slot] = dot_4x8packed_ss_int(as_uint(qs_a[slot].x), as_uint(qs_b_slot.x))
                        + dot_4x8packed_ss_int(as_uint(qs_a[slot].y), as_uint(qs_b_slot.y))
                        + dot_4x8packed_ss_int(as_uint(qs_a[slot].z), as_uint(qs_b_slot.z))
                        + dot_4x8packed_ss_int(as_uint(qs_a[slot].w), as_uint(qs_b_slot.w));
    }
# else
//            "lsc_load.ugm (M1, 16) qs_b:d32x4 flat[%4.0]:a64\n"
//            "svm_gather4scaled.rgba (M1, 16) 0x0:uq %4.0 qs_b.0\n"

    // int4 is planar in a SIMD16 register: x, y, z, w are 64 bytes apart
    __asm__("{\n"
            ".decl qs_b_x v_type=G type=d num_elts=16 align=GRF alias=<%4, 0>\n"
            ".decl qs_b_y v_type=G type=d num_elts=16 align=GRF alias=<%4, 64>\n"
            ".decl qs_b_z v_type=G type=d num_elts=16 align=GRF alias=<%4, 128>\n"
            ".decl qs_b_w v_type=G type=d num_elts=16 align=GRF alias=<%4, 192>\n"
            SGROW_DP4A_SLOT(0, 5, 6, 7, 8)
            SGROW_DP4A_SLOT(1, 9, 10, 11, 12)
            SGROW_DP4A_SLOT(2, 13, 14, 15, 16)
            SGROW_DP4A_SLOT(3, 17, 18, 19, 20)
            "}\n"
            : "=rw"(q_sums[0]), "=rw"(q_sums[1]), "=rw"(q_sums[2]), "=rw"(q_sums[3])
            : "rw"(qs_b),
              "rw"(qs_a[0].x), "rw"(qs_a[0].y), "rw"(qs_a[0].z), "rw"(qs_a[0].w),
              "rw"(qs_a[1].x), "rw"(qs_a[1].y), "rw"(qs_a[1].z), "rw"(qs_a[1].w),
              "rw"(qs_a[2].x), "rw"(qs_a[2].y), "rw"(qs_a[2].z), "rw"(qs_a[2].w),
              "rw"(qs_a[3].x), "rw"(qs_a[3].y), "rw"(qs_a[3].z), "rw"(qs_a[3].w));
# endif
    return (int4)(q_sums[0], q_sums[1], q_sums[2], q_sums[3]);
}
# undef SGROW_DP4A_SLOT

// bit pattern is a half2 (d, s); returns d as float
static inline float q8_1_widen_half2(float raw) {
    float d;
    __asm__("{\n"
            ".decl h v_type=G type=hf num_elts=32 align=GRF alias=<%1, 0>\n"
            "mov (M1, 16) %0(0,0)<1> h(0,0)<2;1,0>\n"
            "}\n"
            : "=rw"(d)
            : "rw"(raw));
    return d;
}

static inline void sgrow_iter(const __global A_TYPE * weights,
# ifdef MMID_ACT_SHARE
                              const __local sgrow_act_block * activations,
# else
                              const __global B_TYPEV4 * activations,
# endif
                              const mmvec_params p, __local iqk_lut * lut,
                              FLOAT_TYPE temp[NUM_COLS], const uint32_t first_row, const uint32_t first_col,
                              const uint32_t a_offset) {
    int4 qs_a[4];
    char4 a_scales;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
# ifdef DATA_A_IQK_ROW
    const uint32_t bytes_in_k = IQK_ROW_META_SIZE + (p.ncols / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_offset_in_row = IQK_ROW_META_SIZE + (first_col / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_row_begin = a_offset + (first_row + row) * bytes_in_k;
    const float a_blk_scale = iqks_row_scale(weights, a_row_begin);
#   if defined(SG_A_SHAPE_16x4)
    rm_prepare_a_k16x4_iter(weights, lut, a_row_begin + a_offset_in_row, qs_a, &a_scales);
#   elif defined(SG_A_SHAPE_32x2)
    rm_prepare_a_k32x2_iter(weights, lut, a_row_begin + a_offset_in_row, qs_a, &a_scales);
#   endif
# else
    const uint32_t blocks_in_k = p.ncols / QUANT_K;
    const uint32_t ib_k = a_offset + (first_row + row) * blocks_in_k + first_col / QUANT_K;
    const float a_blk_scale = iqk_block_scale(weights + ib_k);
#   if defined(SG_A_SHAPE_16x4)
    prepare_a_k16x4_iter(weights, lut, ib_k, qs_a, &a_scales);
#   elif defined(SG_A_SHAPE_32x2)
    prepare_a_k32x2_iter(weights, lut, ib_k, qs_a, &a_scales);
#   endif
# endif

    const uint32_t b_ib_base = first_col / QUANT_K_Q8_1_X4;
    const uint32_t b_blocks_per_col = p.stride_b / QUANT_K_Q8_1_X4;
    const uint16_t subid = laneid >> 2u;
    const uint32_t b_ib_lane = b_ib_base + (subid >> 1u);
# if defined(SG_A_SHAPE_16x4)
    const uint16_t b_qs_idx = (row << 1u) + (subid & (uint16_t)(1));
    int32_t scaled_q_sums[NUM_COLS][4];
# elif defined(SG_A_SHAPE_32x2)
    const uint16_t b_qs_idx = ((subid & (uint16_t)(1)) << 2u) + row;
    int32_t scaled_q_sums[NUM_COLS][2];
# endif

    OPENCL_UNROLL for (uint32_t col = 0; col < NUM_COLS; ++col) {
# ifdef MMID_ACT_SHARE
        const int4 qs_b = activations->qs[laneid];
# else
        const uint32_t b_block_outer = b_ib_lane + col * b_blocks_per_col;
        const int4 qs_b = activations[b_block_outer].qs[b_qs_idx];
# endif
        const int4 q_sums = sgrow_gather_dp4a(qs_b, qs_a);
# if defined(SG_A_SHAPE_16x4)
        scaled_q_sums[col][0] = a_scales[0] * q_sums[0];
        scaled_q_sums[col][1] = a_scales[1] * q_sums[1];
        scaled_q_sums[col][2] = a_scales[2] * q_sums[2];
        scaled_q_sums[col][3] = a_scales[3] * q_sums[3];
# elif defined(SG_A_SHAPE_32x2)
        scaled_q_sums[col][0] = a_scales[0] * q_sums[0] + a_scales[1] * q_sums[1];
        scaled_q_sums[col][1] = a_scales[2] * q_sums[2] + a_scales[3] * q_sums[3];
# endif
    }

# if defined(SG_A_SHAPE_16x4)

    // slots 0,2 use SA and slots 1,3 use SB; <8;8,0> at subreg N broadcasts element N of each 8-lane half (one b block per half)
#   define SGROW_MAD_COL(COL, SA, SB, N0, N1, N2, N3) \
    { \
    float tmp; \
    __asm__("mul (M1, 16) %0(0,0)<1> %1(0,0)<1;1,0> %5(0," #N0 ")<8;8,0>\n" \
            "mad (M1, 16) %0(0,0)<1> %2(0,0)<1;1,0> %6(0," #N1 ")<8;8,0> %0(0,0)<1;1,0>\n" \
            "mad (M1, 16) %0(0,0)<1> %3(0,0)<1;1,0> %5(0," #N2 ")<8;8,0> %0(0,0)<1;1,0>\n" \
            "mad (M1, 16) %0(0,0)<1> %4(0,0)<1;1,0> %6(0," #N3 ")<8;8,0> %0(0,0)<1;1,0>\n" \
            : "+rw"(tmp) \
            : "rw"((float)(scaled_q_sums[COL][0])), "rw"((float)(scaled_q_sums[COL][1])), \
              "rw"((float)(scaled_q_sums[COL][2])), "rw"((float)(scaled_q_sums[COL][3])), \
              "rw"(SA), "rw"(SB)); \
    temp[COL] += (float)(tmp * a_blk_scale); \
    }

#   if defined(MMID_ACT_SHARE)

    const float b_scale = activations->ds[laneid];

    SGROW_MAD_COL(0, b_scale, b_scale, 0, 1, 2, 3)

#   elif NUM_COLS <= 2

    // each 8-lane half holds (s0c0 s1c0 s2c0 s3c0 s0c1 s1c1 s2c1 s3c1); lanes with col >= NUM_COLS are never used
    const uint32_t b_block_ds = b_ib_lane + (uint16_t)(subid & (uint16_t)(NUM_COLS - 1)) * b_blocks_per_col;
    const float b_scale = q8_1_widen_half2(*(const __global float *)(&activations[b_block_ds].ds[row]));

    SGROW_MAD_COL(0, b_scale, b_scale, 0, 1, 2, 3)
#     if NUM_COLS > 1
    SGROW_MAD_COL(1, b_scale, b_scale, 4, 5, 6, 7)
#     endif

#   else

    // each 8-lane half: x = (s0c0 s2c0 s0c1 s2c1 ...), y = (s1c0 s3c0 s1c1 s3c1 ...); lanes with col >= NUM_COLS are never used
    const uint32_t b_block_ds = b_ib_lane + min((uint16_t)((laneid >> 1) & 0x3), (uint16_t)(NUM_COLS - 1)) * b_blocks_per_col;
    const float2 b_scales_raw = *(const __global float2 *)(&activations[b_block_ds].ds[(row & (uint16_t)(1)) << 1u]);
    const float b_scale_x = q8_1_widen_half2(b_scales_raw.x);
    const float b_scale_y = q8_1_widen_half2(b_scales_raw.y);

    SGROW_MAD_COL(0, b_scale_x, b_scale_y, 0, 0, 1, 1)
    SGROW_MAD_COL(1, b_scale_x, b_scale_y, 2, 2, 3, 3)
    SGROW_MAD_COL(2, b_scale_x, b_scale_y, 4, 4, 5, 5)
#     if NUM_COLS > 3
    SGROW_MAD_COL(3, b_scale_x, b_scale_y, 6, 6, 7, 7)
#     endif

#   endif
# undef SGROW_MAD_COL

# elif defined(SG_A_SHAPE_32x2)

    // tmp = sq0 * SCALE_LO[LO] + sq1 * SCALE_HI[HI]; <4;4,0> at subreg N broadcasts lane N of each quad
#   define SGROW_MAD_COL(COL, SCALE_LO, SCALE_HI, LO, HI) \
    { \
    float tmp; \
    __asm__("mul (M1, 16) %0(0,0)<1> %1(0,0)<1;1,0> %3(0," #LO ")<4;4,0>\n" \
            "mad (M1, 16) %0(0,0)<1> %2(0,0)<1;1,0> %4(0," #HI ")<4;4,0> %0(0,0)<1;1,0>\n" \
            : "+rw"(tmp) \
            : "rw"((float)(scaled_q_sums[COL][0])), "rw"((float)(scaled_q_sums[COL][1])), \
              "rw"(SCALE_LO), "rw"(SCALE_HI)); \
    temp[COL] += (float)(tmp * a_blk_scale); \
    }

#   if defined(MMID_ACT_SHARE)

    const float b_scale = activations->ds[laneid];

    SGROW_MAD_COL(0, b_scale, b_scale, 0, 2)

#   elif NUM_COLS <= 2

    // quad lanes hold (scale0 col0, scale0 col1, scale1 col0, scale1 col1); lanes with col >= NUM_COLS are never used
    const uint32_t b_block_ds = b_ib_lane + (uint16_t)(row & (uint16_t)(NUM_COLS - 1)) * b_blocks_per_col;
    const float b_scale = q8_1_widen_half2(*(const __global float *)(&activations[b_block_ds].ds[((subid & (uint16_t)(1)) << 1u) + (row >> 1u)]));

    SGROW_MAD_COL(0, b_scale, b_scale, 0, 2)
#     if NUM_COLS > 1
    SGROW_MAD_COL(1, b_scale, b_scale, 1, 3)
#     endif

#   else

    // lane with row == col holds that col's two ds; lanes with row >= NUM_COLS are never used
    const uint32_t b_block_ds = b_ib_lane + min(row, (uint16_t)(NUM_COLS - 1)) * b_blocks_per_col;
    const float2 b_scales_raw = *(const __global float2 *)(&activations[b_block_ds].ds[(subid & (uint16_t)(1)) << 1u]);
    const float2 b_scales = (float2)(q8_1_widen_half2(b_scales_raw.x), q8_1_widen_half2(b_scales_raw.y));

    SGROW_MAD_COL(0, b_scales.x, b_scales.y, 0, 0)
    SGROW_MAD_COL(1, b_scales.x, b_scales.y, 1, 1)
    SGROW_MAD_COL(2, b_scales.x, b_scales.y, 2, 2)
#     if NUM_COLS > 3
    SGROW_MAD_COL(3, b_scales.x, b_scales.y, 3, 3)
#     endif

#   endif
# undef SGROW_MAD_COL

# endif
}

#else

static inline void sgrow_iter(const __global A_TYPE * weights, const __global B_TYPEV4 * activations,
                              const mmvec_params p, __local iqk_lut * lut,
                              FLOAT_TYPE temp[NUM_COLS], const uint32_t first_row, const uint32_t first_col,
                              const uint32_t a_offset) {
    int4 qs_a[4];
    char4 a_scales;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
# ifdef DATA_A_IQK_ROW
    const uint32_t bytes_in_k = IQK_ROW_META_SIZE + (p.ncols / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_offset_in_row = IQK_ROW_META_SIZE + (first_col / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_row_begin = a_offset + (first_row + row) * bytes_in_k;
    const float a_blk_scale = iqks_row_scale(weights, a_row_begin);
#   if defined(SG_A_SHAPE_16x4)
    rm_prepare_a_k16x4_iter_shifted(weights, lut, a_row_begin + a_offset_in_row, qs_a, &a_scales);
#   elif defined(SG_A_SHAPE_32x2)
    rm_prepare_a_k32x2_iter_shifted(weights, lut, a_row_begin + a_offset_in_row, qs_a, &a_scales);
#   endif
# else
    const uint32_t blocks_in_k = p.ncols / QUANT_K;
    const uint32_t ib_k = a_offset + (first_row + row) * blocks_in_k + first_col / QUANT_K;
    const float a_blk_scale = iqk_block_scale(weights + ib_k);
#   if defined(SG_A_SHAPE_16x4)
    prepare_a_k16x4_iter_shifted(weights, lut, ib_k, qs_a, &a_scales);
#   elif defined(SG_A_SHAPE_32x2)
    prepare_a_k32x2_iter_shifted(weights, lut, ib_k, qs_a, &a_scales);
#   endif
# endif
# if defined(SG_A_SHAPE_16x4)
    const uint32_t as4 = as_uint(a_scales);
    const uint32_t as4_swap8 = ((as4 << 8) & 0xff00ff00u) | ((as4 >> 8) & 0x00ff00ffu);
    const ushort2 as2_pair = as_ushort2((bool)(laneid & (uint16_t)(1)) ? as4_swap8 : as4);
    const char4 a_scales_shift = as_char4(as_uint(
        (bool)(laneid & (uint16_t)(2)) ? as2_pair.yx : as2_pair));
    //char4 a_scales_shift = (bool)(laneid & (ushort)(1)) ? a_scales.yxwz : a_scales;
    //a_scales_shift = (bool)(laneid & (ushort)(2)) ? a_scales_shift.zwxy : a_scales_shift;
# elif defined(SG_A_SHAPE_32x2)
#   ifdef SG_A_SCALE_SHIFTED
    const char4 a_scales_shift = a_scales;
#   else
    const uint32_t as4 = as_uint(a_scales);
    const uint32_t as4_swap8 = ((as4 << 8) & 0xff00ff00u) | ((as4 >> 8) & 0x00ff00ffu);
    const ushort2 as2_pair = as_ushort2((bool)(laneid & (uint16_t)(1)) ? as4_swap8 : as4);
    const char4 a_scales_shift = as_char4(as_uint(
        (bool)(laneid & (uint16_t)(2)) ? as2_pair.yx : as2_pair));
    //char4 a_scales_shift = (bool)(laneid & (ushort)(1)) ? a_scales.yxwz : a_scales;
    //a_scales_shift = (bool)(laneid & (ushort)(2)) ? a_scales_shift.zwxy : a_scales_shift;
#   endif
# endif
    const uint32_t b_ib_base = first_col / QUANT_K_Q8_1_X4;
    const uint32_t b_blocks_per_col = p.stride_b / QUANT_K_Q8_1_X4;
    const uint16_t subid = laneid >> 2u;
    const uint32_t b_ib_lane = b_ib_base + (subid >> 1u);
# if defined(SG_A_SHAPE_16x4)
    const uint16_t b_qs_idx = (row << (uint16_t)(1)) + (subid & (uint16_t)(1));
# elif defined(SG_A_SHAPE_32x2)
    const uint16_t b_qs_idx = ((subid & (uint16_t)(1)) << 2u) + row;
# endif

    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        const uint32_t b_block_outer = b_ib_lane + j * b_blocks_per_col;
        const int4 qs_b = activations[b_block_outer].qs[b_qs_idx];
        const float b_scale = (float)(activations[b_block_outer].ds[b_qs_idx >> 1u].x);

# if defined(SG_A_SHAPE_32x2)
        const float b_scale_v = sub_group_shuffle_xor(b_scale, 2u);
# endif

        float tmp = 0;

        OPENCL_UNROLL for (uint32_t slot = 0; slot < 4u; ++slot) {
            const int4 qs_b_slot = slot == 0u ? qs_b : shuffle_xor_int4(qs_b, slot);
# if defined(SG_A_SHAPE_16x4)
            const float b_scale_slot = sub_group_shuffle_xor(b_scale, slot);
# elif defined(SG_A_SHAPE_32x2)
            const float b_scale_slot = (slot & 2u) ? b_scale_v : b_scale;
# endif
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[slot].x), as_uint(qs_b_slot.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[slot].y), as_uint(qs_b_slot.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[slot].z), as_uint(qs_b_slot.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[slot].w), as_uint(qs_b_slot.w));
            const int32_t scaled_q_sum = a_scales_shift[slot] * q_sum;
            tmp += (float)(b_scale_slot * (float)(scaled_q_sum));
        }

        temp[j] += (float)(tmp * a_blk_scale);
    }
}

#endif

static inline void post_process_result(const __global D_TYPE * fuse0, const __global D_TYPE * fuse1,
                                       const mmvec_params p,
#ifdef MUL_MAT_ID
                                       const uint32_t expert_id, const bool expert_skip,
#endif
                                       const FLOAT_TYPE input[NUM_COLS], FLOAT_TYPE result[NUM_COLS],
                                       const uint32_t d_offset, const uint32_t first_row, const uint16_t row) {
    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        FLOAT_TYPE value = input[j];
#ifdef MUL_MAT_ID
        if (expert_skip) {
            value = (float)(0);
        } else {
            APPLY_WEIGHT_SCALE(value, first_row + row);
            if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                value += (float)(fuse0[expert_id*p.stride_d + first_row + row]);
            }
        }
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
            const uint32_t expert_i0 = MMID_EXPERT_I0;
            const uint32_t token_offset = (p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0_PER_TOKEN) != 0 ?
                    p.expert_i1 * MMID_NUM_IDS : 0;
            value *= (float)(fuse0[token_offset + expert_i0]);
        }
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
            const uint32_t expert_i0 = MMID_EXPERT_I0;
            const uint32_t token_offset = (p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1_PER_TOKEN) != 0 ?
                    p.expert_i1 * MMID_NUM_IDS : 0;
            value *= (float)(fuse1[token_offset + expert_i0]);
        }
#else
        APPLY_WEIGHT_SCALE(value, first_row + row);
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
            value += (float)(fuse0[j*p.stride_d + d_offset + first_row + row]);
        }
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
            value += (float)(fuse1[j*p.stride_d + d_offset + first_row + row]);
        }
#endif
        result[j] = value;
    }
}

#ifdef MMID_REDUCE_EXPERTS
static inline void output_reduce_exps(__global D_TYPE * output, const __global D_TYPE * fuse0,
                                        const __global D_TYPE * fuse1, const mmvec_params params,
                                        const uint32_t expert_id, const bool expert_skip,
                                        __local sgrow_scratch scratch, const FLOAT_TYPE reduced[NUM_COLS],
                                        const uint32_t d_offset, const uint32_t first_row) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid >> (uint16_t)(2);
    const uint16_t subid = laneid & (uint16_t)(3);
    const uint32_t sgid = (uint32_t)get_local_id(1);
    if (subid == 0) {
        FLOAT_TYPE result[NUM_COLS];
        post_process_result(fuse0, fuse1, params, expert_id, expert_skip,
                            reduced, result, d_offset, first_row, row);
        scratch[sgid][row][0][0] = result[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sgid == 0 && laneid < MMID_EXP_BATCH) {
        FLOAT_TYPE4 expert_result = vload4(laneid, (__local FLOAT_TYPE *) scratch);
        FLOAT_TYPE result[NUM_ROWS];
        result[0] = sub_group_non_uniform_reduce_add(expert_result.s0);
        result[1] = sub_group_non_uniform_reduce_add(expert_result.s1);
        result[2] = sub_group_non_uniform_reduce_add(expert_result.s2);
        result[3] = sub_group_non_uniform_reduce_add(expert_result.s3);
        if (laneid == 0) {
            OPENCL_UNROLL for (uint32_t i = 0; i < NUM_ROWS; ++i) {
                output[d_offset + first_row + i] = (D_TYPE) result[i];
            }
        }
    }
}
#elif defined(MUL_MAT_ID_DUAL)
static inline void output_glu(__global D_TYPE * output, const __global D_TYPE * fuse0,
                              const __global D_TYPE * fuse1, const mmvec_params params,
                              const uint32_t expert_id, const bool expert_skip,
                              GLU_ARGS,
                              __local sgrow_scratch scratch, const FLOAT_TYPE reduced[NUM_COLS],
                              const uint32_t d_offset, const uint32_t first_row) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid >> (uint16_t)(2);
    const uint16_t subid = laneid & (uint16_t)(3);
    const uint32_t sgid = (uint32_t)get_local_id(1);
    if (subid == 0) {
        FLOAT_TYPE result[NUM_COLS];
        post_process_result(fuse0, fuse1, params, expert_id, expert_skip,
                            reduced, result, d_offset, first_row, row);
        OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
            scratch[sgid][row][0][j] = result[j];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // even subgroups hold the gate, the following odd ones hold up
    if ((sgid & 1u) == 0 && subid == 0) {
        OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
            const float value = glu_value(scratch[sgid][row][0][j], scratch[sgid + 1u][row][0][j],
                                          glu_op_id, glu_alpha, glu_limit);
            output[j*params.stride_d + d_offset + first_row + row] = (D_TYPE) value;
        }
    }
}
#else

static inline void write_result(__global D_TYPE * output, const mmvec_params p,
                                const FLOAT_TYPE result[NUM_COLS], const uint32_t d_offset,
                                const uint32_t first_row, const uint16_t row) {
    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        output[j*p.stride_d + d_offset + first_row + row] = (D_TYPE) result[j];
    }
}

static inline void output_per_xdim(__global D_TYPE * output, const __global D_TYPE * fuse0,
                                const __global D_TYPE * fuse1, const mmvec_params params,
# ifdef MUL_MAT_ID
                                const uint32_t expert_id, const bool expert_skip,
# endif
                                __local sgrow_scratch scratch, FLOAT_TYPE reduced[NUM_COLS],
                                const uint32_t d_offset, const uint32_t first_row) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid >> (uint16_t)(2);
    const uint16_t subid = laneid & (uint16_t)(3);
    const uint16_t k_coop_id = (uint16_t)(get_local_id(0) / SGROW_SUBGROUP_SIZE);

# if NUM_K_COOP > 1
    if (k_coop_id > 0 && subid == 0) {
        OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
#   ifdef MUL_MAT_ID
            scratch[get_local_id(1)][row][k_coop_id - 1u][j] = reduced[j];
#   else
            scratch[row][k_coop_id - 1u][j] = reduced[j];
#   endif
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (k_coop_id == 0) {
        OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(NUM_K_COOP - 1); i += (uint16_t)(4)) {
            FLOAT_TYPE others[NUM_COLS];
            OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) others[j] = (float)(0);
            const uint16_t sg_offset = i + subid;
            if (sg_offset < NUM_K_COOP - 1) {
                OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
#   ifdef MUL_MAT_ID
                    others[j] = scratch[get_local_id(1)][row][sg_offset][j];
#   else
                    others[j] = scratch[row][sg_offset][j];
#   endif
                }
            }
            OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
                reduced[j] += clustered_add4(others[j]);
            }
        }
        if (subid == 0) {
            FLOAT_TYPE result[NUM_COLS];
            post_process_result(fuse0, fuse1, params,
#   ifdef MUL_MAT_ID
                                expert_id, expert_skip,
#   endif
                                reduced, result, d_offset, first_row, row);
            write_result(output, params, result, d_offset, first_row, row);
        }
    }
# else
    if (subid == 0) {
        FLOAT_TYPE result[NUM_COLS];
        post_process_result(fuse0, fuse1, params,
    #ifdef MUL_MAT_ID
                            expert_id, expert_skip,
    #endif
                            reduced, result, d_offset, first_row, row);
        write_result(output, params, result, d_offset, first_row, row);
    }
# endif
}
#endif

static inline void compute_outputs(const __global A_TYPE * weights, const __global B_TYPEV4 * activations,
                                   __global D_TYPE * output, const __global D_TYPE * fuse0, const __global D_TYPE * fuse1,
#ifdef MUL_MAT_ID
                                   const __global int32_t * ids,
#endif
#ifdef MUL_MAT_ID_DUAL
                                   GLU_ARGS,
#endif
                                   const mmvec_params params, __local iqk_lut * lut,
#ifdef MMID_ACT_SHARE
                                   __local sgrow_act_block * act_share,
#endif
                                   __local sgrow_scratch scratch,
                                   const uint32_t first_row) {
    uint32_t a_offset;
    uint32_t b_offset;
    uint32_t d_offset;
#ifdef MUL_MAT_ID
    const uint32_t expert_i0 = MMID_EXPERT_I0;
    const int32_t expert = ids[expert_i0 + params.expert_i1 * params.nbi1];
    const bool expert_skip = expert < 0 || (uint32_t) expert >= params.num_experts;
    const uint32_t expert_id = expert_skip ? 0u : (uint32_t) expert;
    get_offsets(params, expert_id, &a_offset, &b_offset, &d_offset);
#else
    get_offsets(params, &a_offset, &b_offset, &d_offset);
#endif
    b_offset /= QUANT_K_Q8_1_X4;
    activations += b_offset;

    FLOAT_TYPE temp[NUM_COLS];

    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        temp[j] = (float)(0.0f);
    }

#ifdef MMID_ACT_SHARE
    const uint16_t stage_lane = (uint16_t)(get_sub_group_local_id());
    const uint16_t stage_row = stage_lane & (uint16_t)(3);
    const uint16_t stage_subid = stage_lane >> 2u;
# if defined(SG_A_SHAPE_16x4)
    const uint16_t stage_qs_idx = (stage_row << 1u) + (stage_subid & (uint16_t)(1));
    const uint16_t stage_ds_idx = stage_row;
# elif defined(SG_A_SHAPE_32x2)
    const uint16_t stage_qs_idx = ((stage_subid & (uint16_t)(1)) << 2u) + stage_row;
    const uint16_t stage_ds_idx = ((stage_subid & (uint16_t)(1)) << 1u) + (stage_row >> 1u);
# endif
    for (uint32_t chunk_col = 0; chunk_col < params.ncols; chunk_col += MMID_ACT_SHARE) {
        // each subgroup stages whole QUANT_K slices, strided by the subgroup count
        OPENCL_UNROLL for (uint32_t slice = get_local_id(1); slice < SGROW_ACT_BLOCKS; slice += SGROW_MMID_SUBGROUPS) {
            // out-of-range slices are clamped to the last one and never consumed
            const uint32_t slice_col = min(chunk_col + slice * QUANT_K, params.ncols - QUANT_K);
            const __global B_TYPEV4 * src = activations + slice_col / QUANT_K_Q8_1_X4 + (stage_subid >> 1u);
            act_share[slice].qs[stage_lane] = src->qs[stage_qs_idx];
            act_share[slice].ds[stage_lane] = (float)(src->ds[stage_ds_idx].x);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint32_t num_slices = min((uint32_t)SGROW_ACT_BLOCKS, (params.ncols - chunk_col + QUANT_K - 1u) / QUANT_K);
        for (uint32_t slice = 0; slice < num_slices; ++slice) {
            sgrow_iter(weights, act_share + slice, params, lut, temp, first_row, chunk_col + slice * QUANT_K, a_offset);
        }
        if (chunk_col + MMID_ACT_SHARE < params.ncols) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
#else
    const uint16_t subgroup_work = (uint16_t)(QUANT_K);
    const uint16_t col_stride = subgroup_work * (uint16_t)(NUM_K_COOP);
    const uint16_t k_coop_id = (uint16_t)(get_local_id(0) / SGROW_SUBGROUP_SIZE);
    uint32_t first_col = k_coop_id * subgroup_work;
    uint32_t num_iters = first_col < params.ncols ?
        (params.ncols - first_col + col_stride - 1u) / col_stride : 0u;

    while (num_iters >= 2u) {
        sgrow_iter(weights, activations, params, lut, temp, first_row, first_col, a_offset);
        first_col += col_stride;
        sgrow_iter(weights, activations, params, lut, temp, first_row, first_col, a_offset);
        first_col += col_stride;
        num_iters -= 2u;
    }
    if (num_iters > 0u) {
        sgrow_iter(weights, activations, params, lut, temp, first_row, first_col, a_offset);
    }
#endif

    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t shuffle_lane = (laneid & (uint16_t)(3)) * (uint16_t)(4) + (laneid >> (uint16_t)(2));
    FLOAT_TYPE reduced[NUM_COLS];
    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        reduced[j] = clustered_add4(sub_group_shuffle(temp[j], shuffle_lane));
    }

#ifdef MMID_REDUCE_EXPERTS
    output_reduce_exps(output, fuse0, fuse1, params,
                       expert_id, expert_skip,
                       scratch, reduced,
                       d_offset, first_row);
#elif defined(MUL_MAT_ID_DUAL)
    output_glu(output, fuse0, fuse1, params,
               expert_id, expert_skip,
               glu_op_id, glu_alpha, glu_limit,
               scratch, reduced,
               d_offset, first_row);
#else
    output_per_xdim(output, fuse0, fuse1, params,
# ifdef MUL_MAT_ID
                    expert_id, expert_skip,
# endif
                    scratch, reduced,
                    d_offset, first_row);
#endif
}

#ifdef MUL_MAT_ID_DUAL
__attribute__((reqd_work_group_size(SGROW_SUBGROUP_SIZE, SGROW_MMID_SUBGROUPS, 1)))
__attribute__((intel_reqd_sub_group_size(SGROW_SUBGROUP_SIZE)))
__kernel void mul_mat_id_dual_vec_sgrow_iqk(MMVECID_DUAL_KERNEL_ARGS, GLU_ARGS) {
    __local iqk_lut lut[IQK_LUT_SIZE];
#ifdef MMID_ACT_SHARE
    __local sgrow_act_block act_share[SGROW_ACT_BLOCKS];
#endif
    __local sgrow_scratch scratch;
    const uint32_t first_row = NUM_ROWS * (get_group_id(0) + get_num_groups(0) * get_group_id(2));
    if (first_row >= params.stride_d) {
        return;
    }

    init_quant_lut(lut);

    if ((get_local_id(1) & 1) != 0) {
        weights = (const __global A_TYPE *) ((const __global uchar *) weights1 + offsets.weights1);
    } else {
        weights = (const __global A_TYPE *) ((const __global uchar *) weights + offsets.weights);
    }
    output = (__global D_TYPE *) ((__global uchar *) output + offsets.output);
    if (offsets.fuse0) {
        fuse0 = (const __global D_TYPE *) ((const __global uchar *) fuse0 + offsets.fuse0);
    }
    if (offsets.fuse1) {
        fuse1 = (const __global D_TYPE *) ((const __global uchar *) fuse1 + offsets.fuse1);
    }
    ids = (const __global int32_t *) ((const __global uchar *) ids + offsets.ids);
    compute_outputs(weights, activations, output, fuse0, fuse1,
                    ids,
                    glu_op_id, glu_alpha, glu_limit,
                    params, lut,
#ifdef MMID_ACT_SHARE
                    act_share,
#endif
                    scratch,
                    first_row);
}
#elif defined(MUL_MAT_ID)
__attribute__((reqd_work_group_size(SGROW_SUBGROUP_SIZE * NUM_K_COOP, MMID_EXP_BATCH, 1)))
__attribute__((intel_reqd_sub_group_size(SGROW_SUBGROUP_SIZE)))
__kernel void mul_mat_id_vec_sgrow_iqk(MMVECID_KERNEL_ARGS) {
    __local iqk_lut lut[IQK_LUT_SIZE];
#ifdef MMID_ACT_SHARE
    __local sgrow_act_block act_share[SGROW_ACT_BLOCKS];
#endif
    __local sgrow_scratch scratch;
    const uint32_t first_row = NUM_ROWS * (get_group_id(0) + get_num_groups(0) * get_group_id(2));
    if (first_row >= params.stride_d) {
        return;
    }

    init_quant_lut(lut);

    weights = (const __global A_TYPE *) ((const __global uchar *) weights + offsets.weights);
    output = (__global D_TYPE *) ((__global uchar *) output + offsets.output);
    if (offsets.fuse0) {
        fuse0 = (const __global D_TYPE *) ((const __global uchar *) fuse0 + offsets.fuse0);
    }
    if (offsets.fuse1) {
        fuse1 = (const __global D_TYPE *) ((const __global uchar *) fuse1 + offsets.fuse1);
    }
    ids = (const __global int32_t *) ((const __global uchar *) ids + offsets.ids);
    compute_outputs(weights, activations, output, fuse0, fuse1,
                    ids,
                    params, lut,
#ifdef MMID_ACT_SHARE
                    act_share,
#endif
                    scratch,
                    first_row);
}
#else
__attribute__((reqd_work_group_size(SGROW_SUBGROUP_SIZE * NUM_K_COOP, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SGROW_SUBGROUP_SIZE)))
__kernel void mul_mat_vec_sgrow_iqk(MMVEC_KERNEL_ARGS) {
    __local iqk_lut lut[IQK_LUT_SIZE];
    __local sgrow_scratch scratch;
    const uint32_t first_row = NUM_ROWS * (get_group_id(0) + get_num_groups(0) * get_group_id(2));
    if (first_row >= params.stride_d) {
        return;
    }

    init_quant_lut(lut);

    weights = (const __global A_TYPE *) ((const __global uchar *) weights + offsets.weights);
    output = (__global D_TYPE *) ((__global uchar *) output + offsets.output);
    if (offsets.fuse0) {
        fuse0 = (const __global D_TYPE *) ((const __global uchar *) fuse0 + offsets.fuse0);
    }
    if (offsets.fuse1) {
        fuse1 = (const __global D_TYPE *) ((const __global uchar *) fuse1 + offsets.fuse1);
    }
    compute_outputs(weights, activations, output, fuse0, fuse1,
                    params, lut,
                    scratch,
                    first_row);
}
#endif