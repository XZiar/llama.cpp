#define IQK_MMQ_LUT
#define IQK_MMQ_LUT_LARGE
#define MMQ
#define B_TYPEV4 block_q8_1_x4_packed128
#define D_TYPE float
#define FLOAT_TYPE float

#include "mul_mat_vec_base.cl"

#include "mmq_iqk.cl"

#define SGROW_SUBGROUP_SIZE 16
#define SGROW_SUBGROUPS (BLOCK_SIZE / SGROW_SUBGROUP_SIZE)

typedef FLOAT_TYPE sgrow_scratch[NUM_ROWS][SGROW_SUBGROUPS][NUM_COLS];

#if defined(SG_A_SHAPE_16x4)
#define SG_ITER iter_16x4
static inline void SG_ITER(const __global A_TYPE * weights, const __global B_TYPEV4 * activations,
                           const mmvec_params p, __local iqk_lut * lut,
                           FLOAT_TYPE temp[NUM_COLS], const uint32_t first_row, const uint32_t first_col,
                           const uint32_t a_offset, const uint32_t b_offset) {
    int4 qs_a[4];
    char4 a_scales;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
#ifdef DATA_A_IQK_ROW
    const uint32_t bytes_in_k = IQK_ROW_META_SIZE + (p.ncols / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_offset_in_row = IQK_ROW_META_SIZE + (first_col / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_row_begin = a_offset + (first_row + row) * bytes_in_k;
    const float a_blk_scale = iqks_row_scale(weights, a_row_begin);
    rm_prepare_a_k16x4_iter_shifted(weights, lut, a_row_begin + a_offset_in_row, qs_a, &a_scales);
#else
    const uint32_t blocks_in_k = p.ncols / QUANT_K;
    const uint32_t ib_k = a_offset + (first_row + row) * blocks_in_k + first_col / QUANT_K;
    const float a_blk_scale = iqk_block_scale(weights + ib_k);
    prepare_a_k16x4_iter_shifted(weights, lut, ib_k, qs_a, &a_scales);
#endif
    const uint32_t as4 = as_uint(a_scales);
    const uint32_t as4_swap8 = ((as4 << 8) & 0xff00ff00u) | ((as4 >> 8) & 0x00ff00ffu);
    const ushort2 as2_pair = as_ushort2((bool)(laneid & (uint16_t)(1)) ? as4_swap8 : as4);
    const char4 a_scales_shift = as_char4(as_uint(
        (bool)(laneid & (uint16_t)(2)) ? as2_pair.yx : as2_pair));
    //char4 a_scales_shift = (bool)(laneid & (ushort)(1)) ? a_scales.yxwz : a_scales;
    //a_scales_shift = (bool)(laneid & (ushort)(2)) ? a_scales_shift.zwxy : a_scales_shift;
    const uint32_t b_ib_base = first_col / (QUANT_K_Q8_1 * 4u) + b_offset / 4u;
    const uint32_t b_blocks_per_col = p.stride_b / (QUANT_K_Q8_1 * 4u);
    const uint16_t subid = laneid >> (uint16_t)(2);
    const uint32_t b_ib_lane = b_ib_base + (subid >> (uint16_t)(1));
    const uint16_t b_qs_idx = (row << (uint16_t)(1)) + (subid & (uint16_t)(1));

    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        const uint32_t b_block_outer = b_ib_lane + j * b_blocks_per_col;
        const int4 qs_b = activations[b_block_outer].qs[b_qs_idx];
        const float b_scale = (float)(activations[b_block_outer].ds[b_qs_idx >> 1u].x);

        float tmp = 0;

        {
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[0].x), as_uint(qs_b.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[0].y), as_uint(qs_b.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[0].z), as_uint(qs_b.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[0].w), as_uint(qs_b.w));
            const int32_t scaled_q_sum = a_scales_shift[0] * q_sum;
            tmp += (float)(b_scale * (float)(scaled_q_sum));
        }
        {
            const int4 qs_b_h = shuffle_xor_int4(qs_b, 1u);
            const float b_scale_h = sub_group_shuffle_xor(b_scale, 1u);
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[1].x), as_uint(qs_b_h.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[1].y), as_uint(qs_b_h.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[1].z), as_uint(qs_b_h.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[1].w), as_uint(qs_b_h.w));
            const int32_t scaled_q_sum = a_scales_shift[1] * q_sum;
            tmp += (float)(b_scale_h * (float)(scaled_q_sum));
        }
        {
            const int4 qs_b_v = shuffle_xor_int4(qs_b, 2u);
            const float b_scale_v = sub_group_shuffle_xor(b_scale, 2u);
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[2].x), as_uint(qs_b_v.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[2].y), as_uint(qs_b_v.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[2].z), as_uint(qs_b_v.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[2].w), as_uint(qs_b_v.w));
            const int32_t scaled_q_sum = a_scales_shift[2] * q_sum;
            tmp += (float)(b_scale_v * (float)(scaled_q_sum));
        }
        {
            const int4 qs_b_d = shuffle_xor_int4(qs_b, 3u);
            const float b_scale_d = sub_group_shuffle_xor(b_scale, 3u);
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[3].x), as_uint(qs_b_d.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[3].y), as_uint(qs_b_d.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[3].z), as_uint(qs_b_d.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[3].w), as_uint(qs_b_d.w));
            const int32_t scaled_q_sum = a_scales_shift[3] * q_sum;
            tmp += (float)(b_scale_d * (float)(scaled_q_sum));
        }

        temp[j] += (float)(tmp * a_blk_scale);
    }
}
#elif defined(SG_A_SHAPE_32x2)
#define SG_ITER iter_32x2
static inline void SG_ITER(const __global A_TYPE * weights, const __global B_TYPEV4 * activations,
                           const mmvec_params p, __local iqk_lut * lut,
                           FLOAT_TYPE temp[NUM_COLS], const uint32_t first_row, const uint32_t first_col,
                           const uint32_t a_offset, const uint32_t b_offset) {
    int4 qs_a[4];
    char4 a_scales;
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid & (uint16_t)(3);
#ifdef DATA_A_IQK_ROW
    const uint32_t bytes_in_k = IQK_ROW_META_SIZE + (p.ncols / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_offset_in_row = IQK_ROW_META_SIZE + (first_col / QUANT_K) * IQK_BLOCK_SIZE;
    const uint32_t a_row_begin = a_offset + (first_row + row) * bytes_in_k;
    const float a_blk_scale = iqks_row_scale(weights, a_row_begin);
    rm_prepare_a_k32x2_iter_shifted(weights, lut, a_row_begin + a_offset_in_row, qs_a, &a_scales);
#else
    const uint32_t blocks_in_k = p.ncols / QUANT_K;
    const uint32_t ib_k = a_offset + (first_row + row) * blocks_in_k + first_col / QUANT_K;
    const float a_blk_scale = iqk_block_scale(weights + ib_k);
    prepare_a_k32x2_iter_shifted(weights, lut, ib_k, qs_a, &a_scales);
#endif
#ifdef SG_A_SCALE_SHIFTED
    const char4 a_scales_shift = a_scales;
#else
    const uint32_t as4 = as_uint(a_scales);
    const uint32_t as4_swap8 = ((as4 << 8) & 0xff00ff00u) | ((as4 >> 8) & 0x00ff00ffu);
    const ushort2 as2_pair = as_ushort2((bool)(laneid & (uint16_t)(1)) ? as4_swap8 : as4);
    const char4 a_scales_shift = as_char4(as_uint(
        (bool)(laneid & (uint16_t)(2)) ? as2_pair.yx : as2_pair));
    //char4 a_scales_shift = (bool)(laneid & (ushort)(1)) ? a_scales.yxwz : a_scales;
    //a_scales_shift = (bool)(laneid & (ushort)(2)) ? a_scales_shift.zwxy : a_scales_shift;
#endif
    const uint32_t b_ib_base = first_col / (QUANT_K_Q8_1 * 4u) + b_offset / 4u;
    const uint32_t b_blocks_per_col = p.stride_b / (QUANT_K_Q8_1 * 4u);
    const uint16_t subid = laneid >> 2u;
    const uint32_t b_ib_lane = b_ib_base + (subid >> 1u);
    const uint16_t b_qs_idx = ((subid & (uint16_t)(1)) << 2u) + row;

    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        const uint32_t b_block_outer = b_ib_lane + j * b_blocks_per_col;
        const int4 qs_b = activations[b_block_outer].qs[b_qs_idx];
        const float b_scale = (float)(activations[b_block_outer].ds[b_qs_idx >> 1u].x);
        const float b_scale_v = sub_group_shuffle_xor(b_scale, 2u);

        float tmp = 0;
        {
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[0].x), as_uint(qs_b.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[0].y), as_uint(qs_b.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[0].z), as_uint(qs_b.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[0].w), as_uint(qs_b.w));
            const int32_t scaled_q_sum = a_scales_shift[0] * q_sum;
            tmp += (float)(b_scale * (float)(scaled_q_sum));
        }
        {
            const int4 qs_b_h = shuffle_xor_int4(qs_b, 1u);
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[1].x), as_uint(qs_b_h.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[1].y), as_uint(qs_b_h.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[1].z), as_uint(qs_b_h.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[1].w), as_uint(qs_b_h.w));
            const int32_t scaled_q_sum = a_scales_shift[1] * q_sum;
            tmp += (float)(b_scale * (float)(scaled_q_sum));
        }
        {
            const int4 qs_b_v = shuffle_xor_int4(qs_b, 2u);
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[2].x), as_uint(qs_b_v.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[2].y), as_uint(qs_b_v.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[2].z), as_uint(qs_b_v.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[2].w), as_uint(qs_b_v.w));
            const int32_t scaled_q_sum = a_scales_shift[2] * q_sum;
            tmp += (float)(b_scale_v * (float)(scaled_q_sum));
        }
        {
            const int4 qs_b_d = shuffle_xor_int4(qs_b, 3u);
            const int32_t q_sum = dot_4x8packed_ss_int(as_uint(qs_a[3].x), as_uint(qs_b_d.x))
                                + dot_4x8packed_ss_int(as_uint(qs_a[3].y), as_uint(qs_b_d.y))
                                + dot_4x8packed_ss_int(as_uint(qs_a[3].z), as_uint(qs_b_d.z))
                                + dot_4x8packed_ss_int(as_uint(qs_a[3].w), as_uint(qs_b_d.w));
            const int32_t scaled_q_sum = a_scales_shift[3] * q_sum;
            tmp += (float)(b_scale_v * (float)(scaled_q_sum));
        }

        temp[j] += (float)(tmp * a_blk_scale);
    }
}
#endif

static inline void write_sgrow_result(__global D_TYPE * output, const __global D_TYPE * fuse0,
                                      const __global D_TYPE * fuse1, const mmvec_params p,
#ifdef MUL_MAT_ID
                                      const uint32_t expert_id, const bool expert_skip,
#endif
                                      const FLOAT_TYPE temp[NUM_COLS], const uint32_t d_offset,
                                      const uint32_t first_row, const uint16_t row) {
    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        FLOAT_TYPE result = temp[j];
#ifdef MUL_MAT_ID
        if (expert_skip) {
            result = (float)(0);
        } else {
            APPLY_WEIGHT_SCALE(result, first_row + row);
            if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                result += (float)(fuse0[expert_id*p.stride_d + first_row + row]);
            }
        }
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
            const uint32_t expert_i0 = get_global_id(1);
            result *= (float)(fuse0[expert_i0]);
        }
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
            const uint32_t expert_i0 = get_global_id(1);
            result *= (float)(fuse1[expert_i0]);
        }
#else
        APPLY_WEIGHT_SCALE(result, first_row + row);
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
            result += (float)(fuse0[j*p.stride_d + d_offset + first_row + row]);
        }
        if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
            result += (float)(fuse1[j*p.stride_d + d_offset + first_row + row]);
        }
#endif
        output[j*p.stride_d + d_offset + first_row + row] = (D_TYPE) result;
    }
}

static inline void reduce_sgrow(__global D_TYPE * output, const __global D_TYPE * fuse0,
                                const __global D_TYPE * fuse1, const mmvec_params params,
#ifdef MUL_MAT_ID
                                const uint32_t expert_id, const bool expert_skip,
#endif
                                __local sgrow_scratch * scratch, const FLOAT_TYPE temp[NUM_COLS],
                                const uint32_t d_offset, const uint32_t first_row) {
    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t row = laneid >> (uint16_t)(2);
    const uint16_t subid = laneid & (uint16_t)(3);
    FLOAT_TYPE reduced[NUM_COLS];

    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        reduced[j] = clustered_add4(temp[j]);
    }
#if SGROW_SUBGROUPS > 1
    if (get_sub_group_id() > 0 && subid == 0) {
        OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
            (*scratch)[row][get_sub_group_id() - 1u][j] = reduced[j];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (get_sub_group_id() == 0) {
        OPENCL_UNROLL for (uint16_t i = (uint16_t)(0); i < (uint16_t)(SGROW_SUBGROUPS - 1); i += (uint16_t)(4)) {
            FLOAT_TYPE others[NUM_COLS];
            OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) others[j] = (float)(0);
            const uint16_t sg_offset = i + subid;
            if (sg_offset < SGROW_SUBGROUPS - 1) {
                OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
                    others[j] = (*scratch)[row][sg_offset][j];
                }
            }
            OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
                reduced[j] += clustered_add4(others[j]);
            }
        }
        if (subid == 0) {
            write_sgrow_result(output, fuse0, fuse1, params,
#ifdef MUL_MAT_ID
                               expert_id, expert_skip,
#endif
                               reduced, d_offset, first_row, row);
        }
    }
#else
    if (subid == 0) {
        write_sgrow_result(output, fuse0, fuse1, params,
    #ifdef MUL_MAT_ID
                   expert_id, expert_skip,
    #endif
                   reduced, d_offset, first_row, row);
    }
#endif
}

static inline void compute_outputs(const __global A_TYPE * weights, const __global B_TYPEV4 * activations,
                                   __global D_TYPE * output, const __global D_TYPE * fuse0, const __global D_TYPE * fuse1,
#ifdef MUL_MAT_ID
                                   const __global int32_t * ids,
#endif
                                   const mmvec_params params, __local iqk_lut * lut,
                                   __local sgrow_scratch * scratch, const uint32_t first_row) {
    uint32_t a_offset;
    uint32_t b_offset;
    uint32_t d_offset;
#ifdef MUL_MAT_ID
    const uint32_t expert_i0 = get_group_id(1);
    const int32_t expert = ids[expert_i0 + params.expert_i1 * params.nbi1];
    const bool expert_skip = expert < 0 || (uint32_t) expert >= params.num_experts;
    const uint32_t expert_id = expert_skip ? 0u : (uint32_t) expert;
    get_offsets(params, expert_id, &a_offset, &b_offset, &d_offset);
#else
    get_offsets(params, &a_offset, &b_offset, &d_offset);
#endif
    b_offset /= QUANT_K_Q8_1;

    FLOAT_TYPE temp[NUM_COLS];

    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        temp[j] = (float)(0.0f);
    }

    const uint16_t subgroup_work = (uint16_t)(QUANT_K); // K_PER_ITER * get_sub_group_size()
    const uint16_t col_stride = subgroup_work * (uint16_t)(SGROW_SUBGROUPS);
    const uint16_t subgroup_id = (uint16_t)(get_sub_group_id());
    uint32_t first_col = subgroup_id * subgroup_work;
    uint32_t num_iters = first_col < params.ncols ?
        (params.ncols - first_col + col_stride - 1u) / col_stride : 0u;

    while (num_iters >= 2u) {
        SG_ITER(weights, activations, params, lut, temp, first_row, first_col, a_offset, b_offset);
        first_col += col_stride;
        SG_ITER(weights, activations, params, lut, temp, first_row, first_col, a_offset, b_offset);
        first_col += col_stride;
        num_iters -= 2u;
    }
    if (num_iters > 0u) {
        SG_ITER(weights, activations, params, lut, temp, first_row, first_col, a_offset, b_offset);
    }

    const uint16_t laneid = (uint16_t)(get_sub_group_local_id());
    const uint16_t shuffle_lane = (laneid & (uint16_t)(3)) * (uint16_t)(4) + (laneid >> (uint16_t)(2));
    OPENCL_UNROLL for (uint32_t j = 0; j < NUM_COLS; ++j) {
        temp[j] = sub_group_shuffle(temp[j], shuffle_lane);
    }

    reduce_sgrow(output, fuse0, fuse1, params,
#ifdef MUL_MAT_ID
                 expert_id, expert_skip,
#endif
                 scratch, temp, d_offset, first_row);
}

__attribute__((intel_reqd_sub_group_size(SGROW_SUBGROUP_SIZE)))
__attribute__((reqd_work_group_size(BLOCK_SIZE, 1, 1)))
__kernel void mul_mat_vec_sgrow_iqk(MMVEC_KERNEL_ARGS) {
    __local iqk_lut lut[IQK_LUT_SIZE];
    __local sgrow_scratch scratch;
    const uint32_t first_row = NUM_ROWS * (get_group_id(0) + get_num_groups(0) * get_group_id(2));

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
#elif defined(NEEDS_INIT_IQ_SHMEM)
    init_iq_shmem(lut);
#endif

    if (first_row >= params.stride_d) {
        return;
    }
    weights = (const __global A_TYPE *) ((const __global uchar *) weights + offsets.weights);
    output = (__global D_TYPE *) ((__global uchar *) output + offsets.output);
    if (offsets.fuse0) {
        fuse0 = (const __global D_TYPE *) ((const __global uchar *) fuse0 + offsets.fuse0);
    }
    if (offsets.fuse1) {
        fuse1 = (const __global D_TYPE *) ((const __global uchar *) fuse1 + offsets.fuse1);
    }
#ifdef MUL_MAT_ID
    ids = (const __global int32_t *) ((const __global uchar *) ids + offsets.ids);
#endif
    compute_outputs(weights, activations, output, fuse0, fuse1,
#ifdef MUL_MAT_ID
                    ids,
#endif
                    params, lut, &scratch, first_row);
}