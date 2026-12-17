#include "types.cl"

#define MAT_VEC_FUSION_FLAGS_BIAS0 0x1
#define MAT_VEC_FUSION_FLAGS_BIAS1 0x2
#define MAT_VEC_FUSION_FLAGS_SCALE0 0x4
#define MAT_VEC_FUSION_FLAGS_SCALE1 0x8
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE 0x10
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC 0x20
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D 0x40
#define MAT_VEC_FUSION_FLAGS_SCALE0_PER_TOKEN 0x80
#define MAT_VEC_FUSION_FLAGS_SCALE1_PER_TOKEN 0x100

#define MMVEC_BUFFER_ARGS const __global A_TYPE * weights, const __global B_TYPEV4 * activations, \
    __global D_TYPE * output, const __global D_TYPE * fuse0, const __global D_TYPE * fuse1
#define MMVECID_BUFFER_ARGS MMVEC_BUFFER_ARGS, const __global int32_t * ids
#define MMVECID_DUAL_BUFFER_ARGS MMVECID_BUFFER_ARGS, const __global A_TYPE * weights1

typedef struct {
    uint32_t ncols;
    uint32_t stride_a;
    uint32_t stride_b;
    uint32_t stride_d;

    uint32_t batch_stride_a;
    uint32_t batch_stride_b;
    uint32_t batch_stride_d;

    uint32_t fusion_flags;
    uint32_t scale_stride;
    uint32_t scale_expert_stride;

#ifdef MUL_MAT_ID
    uint32_t num_experts;
    uint32_t ne11;
    uint32_t expert_i1;
    uint32_t nbi1;
#else
    uint32_t ne11;
    uint32_t ne02;
    uint32_t ne12;
    uint32_t broadcast2;
    uint32_t broadcast3;
#endif
} mmvec_params;

typedef struct {
    ulong weights;
    ulong output;
    ulong fuse0;
    ulong fuse1;
    ulong ids;
#ifdef MUL_MAT_ID_DUAL
    ulong weights1;
#endif
} mmvec_buffer_offsets;

#define MMVEC_KERNEL_ARGS MMVEC_BUFFER_ARGS, mmvec_params params, mmvec_buffer_offsets offsets
#define MMVECID_KERNEL_ARGS MMVECID_BUFFER_ARGS, mmvec_params params, mmvec_buffer_offsets offsets
#define MMVECID_DUAL_KERNEL_ARGS MMVECID_DUAL_BUFFER_ARGS, mmvec_params params, mmvec_buffer_offsets offsets

// the dual kernel interleaves two work items per id along dim 1
#ifdef MUL_MAT_ID_DUAL
#define MMID_EXPERT_I0 ((uint32_t)get_global_id(1) >> 1)
#define MMID_NUM_IDS ((uint32_t)get_global_size(1) >> 1)
#else
#define MMID_EXPERT_I0 ((uint32_t)get_global_id(1))
#define MMID_NUM_IDS ((uint32_t)get_global_size(1))
#endif

static inline void get_offsets(const mmvec_params params,
#ifdef MUL_MAT_ID
                               const uint32_t expert_id,
#endif
                               uint32_t * a_offset, uint32_t * b_offset, uint32_t * d_offset) {
#ifdef MUL_MAT_ID
    const uint32_t expert_i0 = MMID_EXPERT_I0;
#else
    const uint32_t tiles_per_batch = params.ne11 / NUM_COLS;
    const uint32_t batch_idx = (uint32_t)get_group_id(1) / tiles_per_batch;
    const uint32_t column = ((uint32_t)get_group_id(1) % tiles_per_batch) * NUM_COLS;
    uint32_t batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint32_t i13 = batch_idx / params.ne12;
        const uint32_t i12 = batch_idx % params.ne12;

        const uint32_t i03 = i13 / params.broadcast3;
        const uint32_t i02 = i12 / params.broadcast2;

        batch_idx_a = i03 * params.ne02 + i02;
    }
#endif

    *a_offset =
#ifdef MUL_MAT_ID
            expert_id *
#else
            batch_idx_a *
#endif
#ifdef DATA_A_IQK_ROW
            params.batch_stride_a;
#else
            (params.batch_stride_a / QUANT_K);
#endif
    *b_offset =
#ifdef MUL_MAT_ID
            (expert_i0 % params.ne11) * params.stride_b + params.expert_i1 * params.batch_stride_b;
#else
            batch_idx * params.batch_stride_b + column * params.stride_b;
#endif
    *d_offset =
#ifdef MMID_REDUCE_EXPERTS
            params.expert_i1 * params.batch_stride_d;
#elif defined(MUL_MAT_ID)
            expert_i0 * params.stride_d + params.expert_i1 * params.batch_stride_d;
#else
            batch_idx * params.batch_stride_d + column * params.stride_d;
#endif
}

#ifdef MUL_MAT_ID
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.scale_expert_stride + (row) * p.scale_stride) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? expert_id * p.scale_stride : 0u))
#else
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? (row) * p.scale_stride : 0u)
#endif
#define APPLY_WEIGHT_SCALE(acc, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc) *= (FLOAT_TYPE)(fuse0[WEIGHT_SCALE_INDEX(row)]); \
    }