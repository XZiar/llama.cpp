#pragma once

#include "common-float.cuh"
#include "common-reduce.cuh"

#include "mmq-config.cuh"
#include "quantize-unpack.cuh"
#include "iqk_cuda_common.h"

// Fused gate/up/GLU: the weight tile alternates chunks of this many up and gate rows, so rows r and r + 8 of an MMA tile (same thread) pair up.
static constexpr int GGML_CUDA_MMQ_FUSION_ROWS = 8;

// Source of weight tile row i; with has_fusion the up or gate row that the interleaved tile holds there.
template <typename block_t, bool has_fusion>
static __device__ __forceinline__ const block_t * ggml_cuda_mmq_x_row(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int kbx0, const int i, const int stride) {
    if constexpr (has_fusion) {
        constexpr int R = GGML_CUDA_MMQ_FUSION_ROWS;
        const char * x_src = (i / R) % 2 == 0 ? x : x_gate;
        const int row = (i / (2*R))*R + i % R;
        return (const block_t *)(x_src + row*stride) + kbx0;
    } else {
        GGML_UNUSED(x_gate);
        return (const block_t *)(x + i*stride) + kbx0;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q1_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int blocks_per_iter = MMQ_ITER_K / QK1_0;
    constexpr int threads_per_row = blocks_per_iter * QI1_0;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK1_0 / QK8_1;
    constexpr int scale_entries_per_row = blocks_per_iter * scale_entries_per_block;

    const int txi  = threadIdx.x % threads_per_row;
    const int kbx  = txi / QI1_0;
    const int kqsx = txi % QI1_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q1_0 * bxi = (const block_q1_0 *)(x + i*stride) + kbx0 + kbx;
        const int16_t    * qxi = (const int16_t *) bxi->qs + kqsx * 2;

        const int dst_offset = kbx*(scale_entries_per_block*QI8_0) + kqsx*QI8_0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int q  = qxi[j];

#if defined(GGML_USE_HIP)
            const uint32_t q_bits = (uint16_t) q;

            // Expand each group of four Q1_0 bits into byte selectors for v_perm_b32.
            const uint32_t q0_bits = q_bits >>  0;
            const uint32_t q1_bits = q_bits >>  4;
            const uint32_t q2_bits = q_bits >>  8;
            const uint32_t q3_bits = q_bits >> 12;

            const uint32_t q0_indices = (q0_bits & 0x01) | ((q0_bits & 0x02) << 7) | ((q0_bits & 0x04) << 14) | ((q0_bits & 0x08) << 21);
            const uint32_t q1_indices = (q1_bits & 0x01) | ((q1_bits & 0x02) << 7) | ((q1_bits & 0x04) << 14) | ((q1_bits & 0x08) << 21);
            const uint32_t q2_indices = (q2_bits & 0x01) | ((q2_bits & 0x02) << 7) | ((q2_bits & 0x04) << 14) | ((q2_bits & 0x08) << 21);
            const uint32_t q3_indices = (q3_bits & 0x01) | ((q3_bits & 0x02) << 7) | ((q3_bits & 0x04) << 14) | ((q3_bits & 0x08) << 21);

            const int v0 = ggml_hip_perm(0x000001FF, 0x000001FF, q0_indices);
            const int v1 = ggml_hip_perm(0x000001FF, 0x000001FF, q1_indices);
            const int v2 = ggml_hip_perm(0x000001FF, 0x000001FF, q2_indices);
            const int v3 = ggml_hip_perm(0x000001FF, 0x000001FF, q3_indices);
#else
            // unpack crumbs into nibble indices
            const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0); // [0, 1, 4, 5] [ 8,  9, 12, 13]
            const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2); // [2, 3, 6, 7] [10, 11, 14, 15]
            // unpack nibbles into byte values
            const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >>  0);
            const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >>  0);
            const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
            const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
            // unshuffle values
            const int v0 = __byte_perm(s0, s1, 0x5410);
            const int v1 = __byte_perm(s0, s1, 0x7632);
            const int v2 = __byte_perm(s2, s3, 0x5410);
            const int v3 = __byte_perm(s2, s3, 0x7632);
#endif // defined(GGML_USE_HIP)

            x_qs[i*sram_stride + dst_offset + j*4+0] = v0;
            x_qs[i*sram_stride + dst_offset + j*4+1] = v1;
            x_qs[i*sram_stride + dst_offset + j*4+2] = v2;
            x_qs[i*sram_stride + dst_offset + j*4+3] = v3;
        }
    }

    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q1_0 * bxi = (const block_q1_0 *)(x + i*stride) + kbx0 + scale_block;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + ksx + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q2_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int blocks_per_iter = MMQ_ITER_K / QK2_0;
    constexpr int threads_per_row = blocks_per_iter * QI2_0;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK2_0 / QK8_1;
    constexpr int scale_entries_per_row = blocks_per_iter * scale_entries_per_block;

    const int txi  = threadIdx.x % threads_per_row;
    const int kbx  = txi / QI2_0;
    const int kqsx = txi % QI2_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_0 * bxi = (const block_q2_0 *)(x + i*stride) + kbx0 + kbx;
        const int16_t    * qxi = (const int16_t *) bxi->qs + kqsx * 4;

        const int dst_offset = kbx*(scale_entries_per_block*QI8_0) + kqsx*QI8_0;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q  = qxi[j];

#if defined(GGML_USE_HIP)
            const uint32_t qx_indices = (q & 0x03) | ((q & 0x0C) << 6) | ((q & 0x30) << 12) | ((q & 0xC0) << 18);
            const uint32_t qy_bits    = q >> 8;
            const uint32_t qy_indices = (qy_bits & 0x03) | ((qy_bits & 0x0C) << 6) | ((qy_bits & 0x30) << 12) | ((qy_bits & 0xC0) << 18);
            const int      qx         = ggml_hip_perm(0x020100FF, 0x020100FF, qx_indices);
            const int      qy         = ggml_hip_perm(0x020100FF, 0x020100FF, qy_indices);
#else
            // unpack even and odd crumbs into byte values
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            // unshuffle values
            const int qx = __byte_perm(qe, qo, 0x5140);
            const int qy = __byte_perm(qe, qo, 0x7362);
#endif // defined(GGML_USE_HIP)

            x_qs[i*sram_stride + dst_offset + j*2+0] = qx;
            x_qs[i*sram_stride + dst_offset + j*2+1] = qy;
        }
    }

    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_0 * bxi = (const block_q2_0 *)(x + i*stride) + kbx0 + scale_block;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + ksx + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }
}

#if !defined(GGML_USE_HIP)
static __device__ __forceinline__ void ggml_cuda_mmq_decode_ptq1_0_qs4(uint32_t packed, int * __restrict__ dst, int stride) {
    uint32_t v_lo = __byte_perm(packed, 0, 0x4140);
    uint32_t v_hi = __byte_perm(packed, 0, 0x4342);

#pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t w_lo = v_lo * 3;
        const uint32_t w_hi = v_hi * 3;
        v_lo = w_lo & 0x00FF00FF;
        v_hi = w_hi & 0x00FF00FF;
        dst[t * stride] = __vsub4(__byte_perm(w_lo, w_hi, 0x7531), 0x01010101);
    }
}

template <ggml_type type, int J, bool fallback>
static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_ptq1_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int blocks_per_iter = MMQ_ITER_K / QK_PTQ1_0;
    constexpr int threads_per_block = 8;
    constexpr int threads_per_row = blocks_per_iter * threads_per_block;
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / threads_per_block;
    const int lane = txi % threads_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows * nwarps) {
        int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_ptq1_0 * bxi = (const block_ptq1_0 *)(x + i * stride) + kbx0 + kbx;
        int * row = x_qs + i * sram_stride + kbx * (QK_PTQ1_0 / 4);

        if (lane < 4) {
            ggml_cuda_mmq_decode_ptq1_0_qs4(get_int_b4(bxi->qs, lane), row + lane, 4);
        } else if (lane < 6) {
            const int g = lane - 4;
            ggml_cuda_mmq_decode_ptq1_0_qs4(get_int_b4(bxi->qs + 16, g), row + 20 + g, 2);
        } else if (lane == 6) {
            uint32_t v = (uint32_t) bxi->qh[0] | ((uint32_t) bxi->qh[1] << 16);
#pragma unroll
            for (int t = 0; t < 4; t += 2) {
                const uint32_t w0 = v * 3;
                v = w0 & 0x00FF00FF;
                const uint32_t w1 = v * 3;
                v = w1 & 0x00FF00FF;
                row[30 + t / 2] = __vsub4(__byte_perm(w0, w1, 0x7531), 0x01010101);
            }
        }
    }

    constexpr int scale_entries_per_block = QK_PTQ1_0 / QK8_1;
    constexpr int scale_entries_per_row = blocks_per_iter * scale_entries_per_block;
    constexpr int rows_per_warp = warp_size / scale_entries_per_row;
    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / scale_entries_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_ptq1_0 * bxi = (const block_ptq1_0 *)(x + i * stride) + kbx0 + scale_block;
        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + ksx + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }
}
#endif

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q4_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_0);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI4_0;
    const int kqsx = txi % QI4_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_0 * bxi = (const block_q4_0 *)(x + i*stride) + kbx0 + kbx;
        const int qs0 = get_int_b2(bxi->qs, kqsx);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kbx*(2*QI4_0) + kqsx + 0]     = __vsub4((qs0 >> 0) & 0x0F0F0F0F, 0x08080808);
        x_qs[i*sram_stride + kbx*(2*QI4_0) + kqsx + QI4_0] = __vsub4((qs0 >> 4) & 0x0F0F0F0F, 0x08080808);
#else
        x_qs[i*sram_stride + txi] = qs0;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_0 * bxi = (const block_q4_0 *)(x + i*stride) + kbx0 + kbxd;

        x_df[i*sram_stride + kbxd] = bxi->d;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q4_1(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    half2 * x_dm = (half2 *) (x_qs + MMQ_TILE_NE_K);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_1);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI4_1;
    const int kqsx = txi % QI4_1;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_1 * bxi = (const block_q4_1 *)(x + i*stride) + kbx0 + kbx;
        const int qs0 = get_int_b4(bxi->qs, kqsx);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kbx*(2*QI4_1) + kqsx + 0]     = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i*sram_stride + kbx*(2*QI4_1) + kqsx + QI4_1] = (qs0 >> 4) & 0x0F0F0F0F;
#else
        x_qs[i*sram_stride + txi] = qs0;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_1;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_1 * bxi = (const block_q4_1 *)(x + i*stride) + kbx0 + kbxd;

        x_dm[i*sram_stride + kbxd] = bxi->dm;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q5_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_0);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI5_0;
    const int kqsx = txi % QI5_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_0 * bxi = (const block_q5_0 *)(x + i*stride) + kbx0 + kbx;

        const int ql = get_int_b2(bxi->qs, kqsx);
        const int qh = get_int_b2(bxi->qh, 0) >> (4 * kqsx);

        int qs0 = (ql >>  0)   & 0x0F0F0F0F;
        qs0    |= (qh <<  4)   & 0x00000010;  // 0 ->  4
        qs0    |= (qh << 11)   & 0x00001000;  // 1 -> 12
        qs0    |= (qh << 18)   & 0x00100000;  // 2 -> 20
        qs0    |= (qh << 25)   & 0x10000000;  // 3 -> 28
        qs0     = __vsub4(qs0, 0x10101010); // subtract 16

        int qs1 = (ql >>  4)   & 0x0F0F0F0F;
        qs1    |= (qh >> 12)   & 0x00000010;  // 16 ->  4
        qs1    |= (qh >>  5)   & 0x00001000;  // 17 -> 12
        qs1    |= (qh <<  2)   & 0x00100000;  // 18 -> 20
        qs1    |= (qh <<  9)   & 0x10000000;  // 19 -> 28
        qs1     = __vsub4(qs1, 0x10101010); // subtract 16

        x_qs[i*sram_stride + kbx*(2*QI5_0) + kqsx + 0]     = qs0;
        x_qs[i*sram_stride + kbx*(2*QI5_0) + kqsx + QI5_0] = qs1;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_0 * bxi = (const block_q5_0 *)(x + i*stride) + kbx0 + kbxd;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kbxd + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q5_1(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_1);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI5_1;
    const int kqsx = txi % QI5_1;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_1 * bxi = (const block_q5_1 *)(x + i*stride) + kbx0 + kbx;

        const int ql = get_int_b4(bxi->qs, kqsx);
        const int qh = get_int_b4(bxi->qh, 0) >> (4 * kqsx);

        int qs0 = (ql >>  0) & 0x0F0F0F0F;
        qs0    |= (qh <<  4) & 0x00000010; // 0 ->  4
        qs0    |= (qh << 11) & 0x00001000; // 1 -> 12
        qs0    |= (qh << 18) & 0x00100000; // 2 -> 20
        qs0    |= (qh << 25) & 0x10000000; // 3 -> 28

        int qs1 = (ql >>  4) & 0x0F0F0F0F;
        qs1    |= (qh >> 12) & 0x00000010; // 16 ->  4
        qs1    |= (qh >>  5) & 0x00001000; // 17 -> 12
        qs1    |= (qh <<  2) & 0x00100000; // 18 -> 20
        qs1    |= (qh <<  9) & 0x10000000; // 19 -> 28

        x_qs[i*sram_stride + kbx*(2*QI5_1) + kqsx + 0]     = qs0;
        x_qs[i*sram_stride + kbx*(2*QI5_1) + kqsx + QI5_1] = qs1;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_1;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_1 * bxi = (const block_q5_1 *)(x + i*stride) + kbx0 + kbxd;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_dm[i*sram_stride + kbxd + (staggered ? (i/8)%4 : 0)] = bxi->dm;
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q8_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_tile + 2*MMQ_TILE_NE_K);

    // MMQ_ITER_K / (4 * QR8_0) == 64 required. but NV has only 32 threads per warp
    constexpr int threads_per_row = 32;
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI8_0;
    const int kqsx = txi % QI8_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q8_0 * bxi = ggml_cuda_mmq_x_row<block_q8_0, has_fusion>(x, x_gate, kbx0, i, stride) + kbx;

        x_qs[i*sram_stride + 0             + txi] = get_int_b2(bxi[0].qs,                   kqsx);
        x_qs[i*sram_stride + MMQ_TILE_NE_K + txi] = get_int_b2(bxi[MMQ_TILE_NE_K/QI8_0].qs, kqsx);
    }

    constexpr int blocks_per_tile_x_row = 2*MMQ_TILE_NE_K / QI8_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q8_0 * bxi = ggml_cuda_mmq_x_row<block_q8_0, has_fusion>(x, x_gate, kbx0, i, stride) + kbxd;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kbxd + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }
}

// ---------------------------------------------------------------------------------------------

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q2_K(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR2_K);
    constexpr int nrows = ggml_cuda_get_physical_warp_size() / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_K * bxi = (const block_q2_K *)(x + i*stride) + kbx0;

        const int x_ql_0 = get_int_b2(bxi->qs, kqsx);
        const int sc_m   = bxi->scales[kqsx];

        // Re-quantize Q2_K to Q8_0 (32-element blocks) on load so MMQ can use the faster Q8_0xQ8_1 dot products.
        // Each of the 16 threads per row (kqsx = 0..15) owns one 16-element Q2_K sub-block; lanes (2*b, 2*b + 1) form Q8_0 block b.
        const float2 dm     = __half22float2(bxi->dm);
        const float  d_s    = dm.x * (sc_m & 0x0F);
        const float  m_s    = dm.y * (sc_m >> 4);
        // w(q) = d_s*q - m_s is linear in q in {0, 1, 2, 3}, so max |w| occurs at q = 0 or q = 3.
        const float  amax_s = fmaxf(fabsf(m_s), fabsf(3.0f*d_s - m_s));
        const float  amax_b = fmaxf(amax_s, ggml_cuda_shfl_xor(amax_s, 1, 16));

        // Use a power-of-2 Q8_0 scale d_q8 = 2^(e - 6) derived from the IEEE-754 exponent e of amax_b * (128/127):
        // since amax_b * (128/127) < 2^(e + 1), |w / d_q8| < 127, avoiding int8 overflow and eliminating float division.
        // id_256 = 256 / d_q8 = 2^(14 - e) scales directly into Q8.8 fixed-point (biased exponent 127 + 14 - e = 268 - (e + 127)).
        const uint32_t exp_bits = __float_as_uint(amax_b * (128.0f / 127.0f)) & 0x7F800000u;
        const float    d_q8     = amax_b != 0.0f ? __uint_as_float(exp_bits - (6u << 23)) : 0.0f;
        const float    id_256   = amax_b != 0.0f ? __uint_as_float((268u << 23) - exp_bits) : 0.0f;

        if ((kqsx & 1) == 0) {
            constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
            x_df[i*sram_stride + kqsx/2 + (staggered ? (i/8)%4 : 0)] = d_q8;
        }

        // Build a 4-byte LUT [q8(0), q8(1), q8(2), q8(3)] for this sub-block in Q8.8 fixed-point:
        // adding 128 (+0.5 in Q8.8) puts the rounded signed int8 value directly in byte 1 of q0..q3.
        const int q0 = __float2int_rn(-m_s * id_256) + 128;
        const int dq = __float2int_rn( d_s * id_256);
        const int q1 = q0 + dq;
        const int q2 = q1 + dq;
        const int q3 = q2 + dq;
#ifdef GGML_USE_HIP
        const uint32_t lut01 = ggml_hip_perm(q1, q0, 0x00000501u);
        const uint32_t lut23 = ggml_hip_perm(q3, q2, 0x00000501u);
        const uint32_t lut   = ggml_hip_perm(lut23, lut01, 0x05040100u);
#else
        const uint32_t lut01 = __byte_perm(q0, q1, 0x0051);
        const uint32_t lut23 = __byte_perm(q2, q3, 0x0051);
        const uint32_t lut   = __byte_perm(lut01, lut23, 0x5410);
#endif // GGML_USE_HIP

#pragma unroll
        for (int l = 0; l < QR2_K; ++l) {
            const int k = (kqsx/8)*32 + l*8 + kqsx % 8;
            const int s = k / 4; // Q2_K sub-block index (0..15) for elements 4*k .. 4*k + 3.

            const uint32_t lut_l = ggml_cuda_shfl(lut, s, 16);

            const int x_qs_k = (x_ql_0 >> (2*l)) & 0x03030303;
#ifdef GGML_USE_HIP
            // Use v_perm_b32 directly (x_qs_k bytes are already 0..3 selectors); HIP __byte_perm with a runtime selector spills to scratch.
            x_qs[i*sram_stride + k] = ggml_hip_perm(0, lut_l, x_qs_k);
#else
            // Pack the 4 byte-spaced 2-bit quants in x_qs_k into the 4 low nibbles expected by __byte_perm.
            const int sel = __byte_perm(x_qs_k | (x_qs_k >> 4), 0, 0x0020);
            x_qs[i*sram_stride + k] = __byte_perm(lut_l, 0, sel);
#endif // GGML_USE_HIP
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q3_K(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR3_K);
    constexpr int nrows           = warp_size / threads_per_row;
    const int kqsx                = threadIdx.x % threads_per_row;

    if constexpr (ggml_cuda_mmq_get_sram_layout(type, J, fallback, GGML_PREC_Q8) == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0) {
        // q3_K has blocks of size 16 with integer scales.
        // These blocks can be converted losslessly into q8_0 blocks of size 32 by applying the integer scale to the nibbles.
        // However, this is not universally faster.

        constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
        int   * x_qs = (int   *)  x_tile;
        float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
            int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

            if (fallback) {
                i = min(i, i_max);
            }

            const block_q3_K * bxi = (const block_q3_K *)(x + i*stride) + kbx0;

            const int x_ql_0 = get_int_b2(bxi->qs,    kqsx);
            const int x_qh_0 = get_int_b2(bxi->hmask, kqsx % (QI3_K/2)) >> (4 * (kqsx / (QI3_K/2)));

            // Losslessly upcast Q3_K to Q8_0 (32-element blocks) on load so the MMA path can use Q8_0xQ8_1 dot products.
            // In Q3_K, w = d * sc * (q_u - 4) with sc in [-32, 31] and q_u in [0, 7].
            // Flipping the sign to w = (-d) * (sc * (4 - q_u)) maps sc * (4 - q_u) into [-128, 124], fitting exactly in int8_t.
            if (kqsx < 8) {
                constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
                x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = -__half2float(bxi->d);
            }

            const int sc_packed = unpack_scales_q3_K(bxi->scales, kqsx / 4);
            const int sc        = (int) (int8_t) (sc_packed >> (8 * (kqsx % 4)));
            const int sc2       = sc  + sc;
            const int sc3       = sc2 + sc;
            const int sc4       = sc2 + sc2;

            // 8-entry int8 LUT indexed by q_u in 0..7:
            //   lut_lo = [4*sc, 3*sc, 2*sc, sc]
            //   lut_hi = [0, -sc, -2*sc, -3*sc]
#ifdef GGML_USE_HIP
            const uint32_t lo01   = ggml_hip_perm(sc3,  sc4,  0x00000400u);
            const uint32_t lo23   = ggml_hip_perm(sc,   sc2,  0x00000400u);
            const uint32_t lut_lo = ggml_hip_perm(lo23, lo01, 0x05040100u);
            const uint32_t hi01   = ggml_hip_perm(-sc,  0,    0x00000400u);
            const uint32_t hi23   = ggml_hip_perm(-sc3, -sc2, 0x00000400u);
            const uint32_t lut_hi = ggml_hip_perm(hi23, hi01, 0x05040100u);
#else
            const uint32_t lo01   = __byte_perm(sc4,  sc3,  0x0040);
            const uint32_t lo23   = __byte_perm(sc2,  sc,   0x0040);
            const uint32_t lut_lo = __byte_perm(lo01, lo23, 0x5410);
            const uint32_t hi01   = __byte_perm(0,    -sc,  0x0040);
            const uint32_t hi23   = __byte_perm(-sc2, -sc3, 0x0040);
            const uint32_t lut_hi = __byte_perm(hi01, hi23, 0x5410);
#endif // GGML_USE_HIP

#pragma unroll
            for (int l = 0; l < QR3_K; ++l) {
                const int k = (kqsx/8)*32 + l*8 + kqsx % 8;
                const int s = k / 4; // Q3_K sub-block index (0..15) for elements 4*k .. 4*k + 3.

                const uint32_t lut_lo_l = ggml_cuda_shfl(lut_lo, s, 16);
                const uint32_t lut_hi_l = ggml_cuda_shfl(lut_hi, s, 16);

                const int x_ql_k =  (x_ql_0 >> (2*l))       & 0x03030303;
                const int x_qh_k = ((x_qh_0 >>    l)  << 2) & 0x04040404;
                const int x_q_u  = x_ql_k | x_qh_k; // 4 unsigned 3-bit quants in 0..7.

#ifdef GGML_USE_HIP
                x_qs[i*sram_stride + k] = ggml_hip_perm(lut_hi_l, lut_lo_l, x_q_u);
#else
                const int sel = __byte_perm(x_q_u | (x_q_u >> 4), 0, 0x0020);
                x_qs[i*sram_stride + k] = __byte_perm(lut_lo_l, lut_hi_l, sel);
#endif // GGML_USE_HIP
            }
        }
    } else {
        // Path without repacking the q3_k blocks to blocks of size 32.
        // They are instead kept as blocks of size 16 with the integer scale being applied to the per-superblock float scale.
        constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
        int   * x_qs = (int   *)  x_tile;
        float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
            int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

            if (fallback) {
                i = min(i, i_max);
            }

            const block_q3_K * bxi = (const block_q3_K *)(x + i*stride) + kbx0;

            const int x_ql_0 = get_int_b2(bxi->qs,    kqsx);
            const int x_qh_0 = get_int_b2(bxi->hmask, kqsx % (QI3_K/2)) >> (4 * (kqsx / (QI3_K/2)));

#pragma unroll
            for (int l = 0; l < QR3_K; ++l) {
                const int k = (kqsx/8)*32 + l*8 + kqsx % 8;

                const int x_ql_k =  (x_ql_0 >> (2*l))       & 0x03030303;
                const int x_qh_k = ((x_qh_0 >>    l)  << 2) & 0x04040404;

                const int x_qs_k = __vsub4(x_ql_k | x_qh_k, 0x04040404);

                x_qs[i*sram_stride + k] = x_qs_k;
            }
        }

        constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
            int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/4;

            if (fallback) {
                i = min(i, i_max);
            }

            const block_q3_K * bxi = (const block_q3_K *)(x + i*stride) + kbx0;

            const int ksc = threadIdx.x % 4;

            const int sc = unpack_scales_q3_K(bxi->scales, ksc);

            const int8_t * sc8 = (const int8_t *) &sc;
            const float d = bxi->d;
            constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
            const int pad_off = staggered ? (i/8)%4 : 0;

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_df[i*sram_stride + sizeof(int)*ksc + l + pad_off] = d*sc8[l];
            }
        }
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q4_K(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_K * bxi = ggml_cuda_mmq_x_row<block_q4_K, has_fusion>(x, x_gate, kbx0, i, stride);
        const int qs0 = get_int_b4(bxi->qs, txi);

        x_qs[i*sram_stride + 16*(txi/8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i*sram_stride + 16*(txi/8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
    }

    constexpr int rows_per_warp = warp_size / 2;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(GCN)
        // Need if on AMD instead of % because warp_size == 64
        // This causes double work and throughput loss (MI300X)
        // H100 loses about 100 t/s with 'if' condition over '%'
        int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/2;
        if (i < I) {
#else
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/2) % I;
        {
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(GCN)
            if (fallback) {
                i = min(i, i_max);
            }

            const block_q4_K * bxi = ggml_cuda_mmq_x_row<block_q4_K, has_fusion>(x, x_gate, kbx0, i, stride);

            const int * scales = (const int *) bxi->scales;
            const int ksc = threadIdx.x % 2;

            const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
            const int  m32 = unpack_scales_q45_K(scales, ksc + 2);

            const uint8_t * sc8 = (const uint8_t *) &sc32;
            const uint8_t *  m8 = (const uint8_t *)  &m32;

            constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
            const int pad_off = staggered ? (i/8)%4 : 0;

#ifdef FAST_FP16_AVAILABLE
            const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_dm[i*sram_stride + sizeof(int)*ksc + l + pad_off] = dm*make_half2(sc8[l], m8[l]);
            }
#else
            const float2 dm = __half22float2(bxi->dm);

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_dm[i*sram_stride + sizeof(int)*ksc + l + pad_off] = make_half2(dm.x*sc8[l], -dm.y*m8[l]);
            }
#endif // FAST_FP16_AVAILABLE
        }
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q5_K(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_K * bxi = ggml_cuda_mmq_x_row<block_q5_K, has_fusion>(x, x_gate, kbx0, i, stride);
        const int ky = QR5_K*txi;

        const int ql = get_int_b4(bxi->qs, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_b4(bxi->qh, txi % (QI5_K/4));
        const int qh0 = ((qh >> (2 * (txi / (QI5_K/4)) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (txi / (QI5_K/4)) + 1)) << 4) & 0x10101010;

        const int kq0 = ky - ky % (QI5_K/2) + txi % (QI5_K/4) + 0;
        const int kq1 = ky - ky % (QI5_K/2) + txi % (QI5_K/4) + QI5_K/4;

        x_qs[i*sram_stride + kq0] = ql0 | qh0;
        x_qs[i*sram_stride + kq1] = ql1 | qh1;
    }

    constexpr int rows_per_warp = warp_size / 2;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(GCN)
        // Need if on AMD instead of % because warp_size == 64
        // This causes double work and throughput loss (MI300X)
        // H100 loses about 100 t/s with 'if' condition over '%'
        int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/2;
        if (i < I) {
#else
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/2) % I;
        {
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(GCN)
            if (fallback) {
                i = min(i, i_max);
            }

            const block_q5_K * bxi = ggml_cuda_mmq_x_row<block_q5_K, has_fusion>(x, x_gate, kbx0, i, stride);

            const int * scales = (const int *) bxi->scales;
            const int ksc = threadIdx.x % 2;

            const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
            const int  m32 = unpack_scales_q45_K(scales, ksc + 2);

            const uint8_t * sc8 = (const uint8_t *) &sc32;
            const uint8_t *  m8 = (const uint8_t *)  &m32;

            constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
            const int pad_off = staggered ? (i/8)%4 : 0;

#ifdef FAST_FP16_AVAILABLE
            const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_dm[i*sram_stride + sizeof(int)*ksc + l + pad_off] = dm*make_half2(sc8[l], m8[l]);
            }
#else
            const float2 dm = __half22float2(bxi->dm);

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_dm[i*sram_stride + sizeof(int)*ksc + l + pad_off] = make_half2(dm.x*sc8[l], -dm.y*m8[l]);
            }
#endif // FAST_FP16_AVAILABLE
        }
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q6_K(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
    int   * x_sc = (int   *) (x_df + MMQ_TILE_NE_K/QI6_K);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR6_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = ggml_cuda_mmq_x_row<block_q6_K, has_fusion>(x, x_gate, kbx0, i, stride);

        const int ql = get_int_b2(bxi->ql, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_b2(bxi->qh, (QI6_K/4) * (txi / (QI6_K/2)) + txi % (QI6_K/4));
        const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
        const int qh1 =  (qh >> ((txi & 0x08) >> 2))       & 0x30303030;

        const int kq0 = 2*txi - txi % (QI6_K/2) + 0;
        const int kq1 = 2*txi - txi % (QI6_K/2) + QI6_K/2;

        x_qs[i*sram_stride + kq0] = __vsub4(ql0 | qh0, 0x20202020);
        x_qs[i*sram_stride + kq1] = __vsub4(ql1 | qh1, 0x20202020);
    }

    constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*warp_size) {
        int i = (i0 + threadIdx.y*warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = ggml_cuda_mmq_x_row<block_q6_K, has_fusion>(x, x_gate, kbx0, i, stride);

        x_df[i*sram_stride + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }

    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/(MMQ_TILE_NE_K/8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = ggml_cuda_mmq_x_row<block_q6_K, has_fusion>(x, x_gate, kbx0, i, stride) + (threadIdx.x % (MMQ_TILE_NE_K/8)) / 4;

        x_sc[i*sram_stride + threadIdx.x%4 + (staggered ? (i/8)%4 : 0)] = get_int_b2(bxi->scales, threadIdx.x % (MMQ_TILE_NE_K/8));
    }
}

// ---------------------------------------------------------------------------------------------

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq1_s(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    half2 * x_ds = (half2 *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR1_S);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_s * bxi = (const block_iq1_s *)(x + i*stride) + kbx0;

        const int       qs_packed = get_int_b2(bxi->qs, kqsx);
        const uint8_t * qs        = (const uint8_t *) &qs_packed;

        const int qh = bxi->qh[kqsx];

#pragma unroll
        for (int l = 0; l < QR1_S/2; ++l) {
            const int grid = iq1s_grid_gpu[qs[l] | (((qh >> (3*l)) & 0x07) << 8)];

            const int grid0 = (grid >> 0) & 0x0F0F0F0F;
            const int grid1 = (grid >> 4) & 0x0F0F0F0F;

            x_qs[i*sram_stride + 8*kqsx + (2*l+0)] = grid0;
            x_qs[i*sram_stride + 8*kqsx + (2*l+1)] = grid1;
        }

        const float  d1q   = __half2float(bxi->d) * (((qh >> 11) & 0x0E) + 1);
        const float  delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_ds[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = make_half2(d1q, d1q*delta);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_xxs(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XXS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_xxs * bxi = (const block_iq2_xxs *)(x + i*stride) + kbx0;

        const int q2 = get_int_b2(bxi->qs, 2*kqsx+0);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bxi->qs, 2*kqsx+1);

#pragma unroll
        for (int l = 0; l < QR2_XXS; ++l) {
            const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[l]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);

            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = grid0;
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = grid1;
        }

        const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
        const float d = bxi->d;
        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = d * ls / 8; // (d * scale + d / 2) / 4
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_xs(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XS)) / 2;
    constexpr int nrows           = warp_size / threads_per_row;
    const int kqsx                = threadIdx.x % threads_per_row;

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    // iq2xs_grid only contains 3 unique unsigned byte values {8, 25, 43} (with (g >> 4) in {0, 1, 2}).
    // Each thread owns one 32-element Q8_0 block (two 16-element sub-blocks with odd scales s0, s1 in {1, 3, ..., 31}).
    // Re-quantize to Q8_0 using shared scale d_q8 = d * max(s0, s1) / 16, so the larger sub-block maps
    // {8, 25, 43} exactly to {16, 50, 86} and the smaller sub-block scales by min(s0, s1) / max(s0, s1).
    //
    // 8-byte signed LUT layout across (lut_pos, lut_neg) for byte permutation:
    //   bytes 0..3 (lut_pos): [+q0, +q1, +q2, unused]
    //   bytes 4..7 (lut_neg): [-q0, -q1, -q2, unused]
    constexpr uint32_t lut_max_pos = 0x00563210u; // [ +16,  +50,  +86, 0]
    constexpr uint32_t lut_max_neg = 0x00AACEF0u; // [ -16,  -50,  -86, 0]

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_xs * bxi = (const block_iq2_xs *)(x + i*stride) + kbx0;

        const int ls        = bxi->scales[kqsx];
        const int s0        = 2*(ls & 0x0F) + 1;
        const int s1        = 2*(ls >>   4) + 1;
        const bool s0_is_max = s0 >= s1;
        const int s_max     = s0_is_max ? s0 : s1;
        const int s_min     = s0_is_max ? s1 : s0;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = __half2float(bxi->d) * (float) s_max * (1.0f / 16.0f);

        const float r = (float) s_min / (float) s_max;
        const int q0  = __float2int_rn(16.0f * r);
        const int q1  = __float2int_rn(50.0f * r);
        const int q2v = __float2int_rn(86.0f * r);

        // Pack byte 0 of (q0, q1, q2v) into bytes [0, 1, 2] of lut_min_pos (and negated into lut_min_neg):
        //   inner perm: [q0, q1, q0, q0]  (byte 0 from q0, byte 4 = byte 0 of q1)
        //   outer perm: [q0, q1, q2v, q0] (bytes 0, 1 from inner, byte 4 = byte 0 of q2v; byte 3 is unused)
#ifdef GGML_USE_HIP
        // ggml_hip_perm(hi, lo, sel): 1 selector byte per output byte (0..3 -> lo, 4..7 -> hi).
        const uint32_t lut_min_pos = ggml_hip_perm( q2v, ggml_hip_perm( q1,  q0, 0x00000400u), 0x00040100u);
        const uint32_t lut_min_neg = ggml_hip_perm(-q2v, ggml_hip_perm(-q1, -q0, 0x00000400u), 0x00040100u);
#else
        // __byte_perm(lo, hi, sel): 1 selector nibble per output byte (0..3 -> lo, 4..7 -> hi).
        const uint32_t lut_min_pos = __byte_perm(__byte_perm( q0,  q1, 0x0040),  q2v, 0x0410);
        const uint32_t lut_min_neg = __byte_perm(__byte_perm(-q0, -q1, 0x0040), -q2v, 0x0410);
#endif // GGML_USE_HIP

        const int2 q2_packed = make_int2(get_int_b2(bxi->qs, 2*kqsx+0), get_int_b2(bxi->qs, 2*kqsx+1));
        const uint16_t * q2 = (const uint16_t *) &q2_packed;

#pragma unroll
        for (int l = 0; l < QR2_XS; ++l) {
            const bool is_max_sb = (l < 2) ? s0_is_max : !s0_is_max;
            const uint32_t lut_pos = is_max_sb ? lut_max_pos : lut_min_pos;
            const uint32_t lut_neg = is_max_sb ? lut_max_neg : lut_min_neg;

            const uint2 grid_pos = ((const uint2 *) iq2xs_grid)[q2[l] & 0x1FF];
            const uint32_t signs = unpack_ksigns(q2[l] >> 9);

            // Build 4 byte-wide LUT indices in {0, 1, 2, 4, 5, 6}:
            //   bits 0..1: (grid_byte >> 4) maps {8, 25, 43} -> {0, 1, 2}
            //   bit  2:    sign bit (+4 selects lut_neg bytes 4..6 instead of lut_pos bytes 0..2)
            // Layout of idx0/idx1 (MSB..LSB): [0x0i3, 0x0i2, 0x0i1, 0x0i0]
            const uint32_t idx0 = ((grid_pos.x >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x08040201u, 0) & 0x04040404u);
            const uint32_t idx1 = ((grid_pos.y >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x80402010u, 0) & 0x04040404u);

#ifdef GGML_USE_HIP
            // ggml_hip_perm(hi, lo, sel) takes 1 selector byte per output byte directly (0..3 -> lut_pos, 4..7 -> lut_neg).
            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = ggml_hip_perm(lut_neg, lut_pos, idx0);
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = ggml_hip_perm(lut_neg, lut_pos, idx1);
#else
            // __byte_perm(lo, hi, sel) takes 4 selector nibbles packed in the low 16 bits: 0x0000[i3][i2][i1][i0].
            // Since each i_k only uses bits 0..2:
            //   idx | (idx >> 4) -> [..., (i3<<4)|i2, ..., (i1<<4)|i0] in bytes [3, 2, 1, 0]
            //   __byte_perm(..., 0, 0x0020) extracts bytes 0 and 2 -> 0x0000[i3][i2][i1][i0].
            const int sel0 = __byte_perm(idx0 | (idx0 >> 4), 0, 0x0020);
            const int sel1 = __byte_perm(idx1 | (idx1 >> 4), 0, 0x0020);
            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = __byte_perm(lut_pos, lut_neg, sel0);
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = __byte_perm(lut_pos, lut_neg, sel1);
#endif // GGML_USE_HIP
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_s(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    // iq2s_grid only contains 3 unique unsigned byte values {8, 25, 43} (with (g >> 4) in {0, 1, 2}).
    // Each thread owns one 32-element Q8_0 block (two 16-element sub-blocks with odd scales s0, s1 in {1, 3, ..., 31}).
    // Re-quantize to Q8_0 using shared scale d_q8 = d * max(s0, s1) / 16, so the larger sub-block maps
    // {8, 25, 43} exactly to {16, 50, 86} and the smaller sub-block scales by min(s0, s1) / max(s0, s1).
    //
    // 8-byte signed LUT layout across (lut_pos, lut_neg) for byte permutation:
    //   bytes 0..3 (lut_pos): [+q0, +q1, +q2, unused]
    //   bytes 4..7 (lut_neg): [-q0, -q1, -q2, unused]
    constexpr uint32_t lut_max_pos = 0x00563210u; // [ +16,  +50,  +86, 0]
    constexpr uint32_t lut_max_neg = 0x00AACEF0u; // [ -16,  -50,  -86, 0]

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_s * bxi = (const block_iq2_s *)(x + i*stride) + kbx0;

        const int ls         = bxi->scales[kqsx];
        const int s0         = 2*(ls & 0x0F) + 1;
        const int s1         = 2*(ls >>   4) + 1;
        const bool s0_is_max = s0 >= s1;
        const int s_max      = s0_is_max ? s0 : s1;
        const int s_min      = s0_is_max ? s1 : s0;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = __half2float(bxi->d) * (float) s_max * (1.0f / 16.0f);

        const float r = (float) s_min / (float) s_max;
        const int q0  = __float2int_rn(16.0f * r);
        const int q1  = __float2int_rn(50.0f * r);
        const int q2v = __float2int_rn(86.0f * r);

        // Pack byte 0 of (q0, q1, q2v) into bytes [0, 1, 2] of lut_min_pos (and negated into lut_min_neg):
        //   inner perm: [q0, q1, q0, q0]  (byte 0 from q0, byte 4 = byte 0 of q1)
        //   outer perm: [q0, q1, q2v, q0] (bytes 0, 1 from inner, byte 4 = byte 0 of q2v; byte 3 is unused)
#ifdef GGML_USE_HIP
        // ggml_hip_perm(hi, lo, sel): 1 selector byte per output byte (0..3 -> lo, 4..7 -> hi).
        const uint32_t lut_min_pos = ggml_hip_perm( q2v, ggml_hip_perm( q1,  q0, 0x00000400u), 0x00040100u);
        const uint32_t lut_min_neg = ggml_hip_perm(-q2v, ggml_hip_perm(-q1, -q0, 0x00000400u), 0x00040100u);
#else
        // __byte_perm(lo, hi, sel): 1 selector nibble per output byte (0..3 -> lo, 4..7 -> hi).
        const uint32_t lut_min_pos = __byte_perm(__byte_perm( q0,  q1, 0x0040),  q2v, 0x0410);
        const uint32_t lut_min_neg = __byte_perm(__byte_perm(-q0, -q1, 0x0040), -q2v, 0x0410);
#endif // GGML_USE_HIP

        const int       qs_packed       = get_int_b2(bxi->qs, kqsx);
        const uint8_t * qs              = (const uint8_t *) &qs_packed;
        const int       qh              = bxi->qh[kqsx];
        const uint32_t  signs_packed_32 = get_int_b2(bxi->qs, QK_K/32 + kqsx);

#pragma unroll
        for (int l = 0; l < QR2_S; ++l) {
            const bool is_max_sb = (l < 2) ? s0_is_max : !s0_is_max;
            const uint32_t lut_pos = is_max_sb ? lut_max_pos : lut_min_pos;
            const uint32_t lut_neg = is_max_sb ? lut_max_neg : lut_min_neg;

            const uint2 grid_pos = ((const uint2 *) iq2s_grid)[qs[l] | ((qh << (8 - 2*l)) & 0x300)];

            // Broadcast byte l of signs_packed_32 into all 4 bytes so bitmasks 0x08040201 / 0x80402010
            // test sign bits 0..3 / 4..7 in bytes 0..3 respectively.
#ifdef GGML_USE_HIP
            const uint32_t signs = ggml_hip_perm(0u, signs_packed_32, 0x01010101u * l);
#else
            const uint32_t signs = __byte_perm(signs_packed_32, 0u, 0x1111u * l);
#endif // GGML_USE_HIP

            // Build 4 byte-wide LUT indices in {0, 1, 2, 4, 5, 6}:
            //   bits 0..1: (grid_byte >> 4) maps {8, 25, 43} -> {0, 1, 2}
            //   bit  2:    sign bit (+4 selects lut_neg bytes 4..6 instead of lut_pos bytes 0..2)
            // Layout of idx0/idx1 (MSB..LSB): [0x0i3, 0x0i2, 0x0i1, 0x0i0]
            const uint32_t idx0 = ((grid_pos.x >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x08040201u, 0) & 0x04040404u);
            const uint32_t idx1 = ((grid_pos.y >> 4) & 0x03030303u) | (__vcmpne4(signs & 0x80402010u, 0) & 0x04040404u);

#ifdef GGML_USE_HIP
            // ggml_hip_perm(hi, lo, sel) takes 1 selector byte per output byte directly (0..3 -> lut_pos, 4..7 -> lut_neg).
            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = ggml_hip_perm(lut_neg, lut_pos, idx0);
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = ggml_hip_perm(lut_neg, lut_pos, idx1);
#else
            // __byte_perm(lo, hi, sel) takes 4 selector nibbles packed in the low 16 bits: 0x0000[i3][i2][i1][i0].
            // Since each i_k only uses bits 0..2:
            //   idx | (idx >> 4) -> [..., (i3<<4)|i2, ..., (i1<<4)|i0] in bytes [3, 2, 1, 0]
            //   __byte_perm(..., 0, 0x0020) extracts bytes 0 and 2 -> 0x0000[i3][i2][i1][i0].
            const int sel0 = __byte_perm(idx0 | (idx0 >> 4), 0, 0x0020);
            const int sel1 = __byte_perm(idx1 | (idx1 >> 4), 0, 0x0020);
            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = __byte_perm(lut_pos, lut_neg, sel0);
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = __byte_perm(lut_pos, lut_neg, sel1);
#endif // GGML_USE_HIP
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_xxs(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR3_XXS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_xxs * bxi = (const block_iq3_xxs *)(x + i*stride) + kbx0;

        const int2 q3_packed = make_int2(get_int_b2(bxi->qs, 2*kqsx+0), get_int_b2(bxi->qs, 2*kqsx+1));
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bxi->qs, QK_K/16 + kqsx);

#pragma unroll
        for (int l = 0; l < QR3_XXS; ++l) {
            const int2 grid_pos = make_int2(iq3xxs_grid[q3[2*l+0]], iq3xxs_grid[q3[2*l+1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7*l));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = grid_l;
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = grid_h;
        }

        const int ls = aux32 >> 28;
        const float d = bxi->d;
        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = (ls*d + d/2)/2;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_s(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR3_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_s * bxi = (const block_iq3_s *)(x + i*stride) + kbx0;

        const int2      qs_packed = make_int2(get_int_b2(bxi->qs, 2*kqsx+0), get_int_b2(bxi->qs, 2*kqsx+1));
        const uint8_t * qs        = (const uint8_t *) &qs_packed;

        const int qh = bxi->qh[kqsx];

        const int       signs_packed_32 = get_int_b2(bxi->signs, kqsx);
        const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

#pragma unroll
        for (int l = 0; l < QR3_S; ++l) {
            const int2 grid_pos = make_int2(
                iq3s_grid[qs[2*l+0] | ((qh << (8 - 2*l)) & 0x100)],
                iq3s_grid[qs[2*l+1] | ((qh << (7 - 2*l)) & 0x100)]);

            const int signs0 = __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);

            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

            x_qs[i*sram_stride + 8*kqsx + (2*l+0)] = grid_l;
            x_qs[i*sram_stride + 8*kqsx + (2*l+1)] = grid_h;
        }

        const int ls = 1 + 2*((bxi->scales[kqsx/2] >> (((2*kqsx) << 1) & 0x04)) & 0x0F);
        const float d = bxi->d;
        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = ls*d;
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_xs(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_XS);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_xs * bxi = ggml_cuda_mmq_x_row<block_iq4_xs, has_fusion>(x, x_gate, kbx0, i, stride);

        const int aux_q4 = get_int_b4(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = 8 * (kqsx / 4) + kqsx % 4;

        x_qs[i*sram_stride + k0 + 0] = v.x;
        x_qs[i*sram_stride + k0 + 4] = v.y;
    }

    constexpr int rows_per_warp = warp_size / 8;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / (MMQ_TILE_NE_K/4);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_xs * bxi = ggml_cuda_mmq_x_row<block_iq4_xs, has_fusion>(x, x_gate, kbx0, i, stride);

        const float d = __half2float(bxi->d);

        const int ls = ((bxi->scales_l[(threadIdx.x % 8)/2] >> (4*(threadIdx.x % 2))) & 0x0F)
            | (((bxi->scales_h >> (2*(threadIdx.x % 8))) & 0x03) << 4);

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + threadIdx.x % 8 + (staggered ? (i/8)%4 : 0)] = d * (ls - 32);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_nl(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_NL);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI4_NL;
    const int kqsx = txi % QI4_NL;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_nl * bxi = (const block_iq4_nl *)(x + i*stride) + kbx0 + kbx;

        const int aux_q4 = get_int_b2(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = kbx * (2 * QI4_NL) + kqsx;

        x_qs[i*sram_stride + k0 + 0]      = v.x;
        x_qs[i*sram_stride + k0 + QI4_NL] = v.y;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_NL;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_nl * bxi = (const block_iq4_nl *)(x + i*stride) + kbx0 + kbxd;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kbxd + (staggered ? (i/8)%4 : 0)] = __half2float(bxi->d);
    }
}

// ---------------------------------------------------------------------------------------------

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_mxfp4(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR_MXFP4);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI_MXFP4;
    const int kqsx = txi % QI_MXFP4;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4 * bxi = (const block_mxfp4 *)(x + i*stride) + kbx0 + kbx;

        const int aux_q4 = get_int_b1(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
        const int k0 = kbx * (2 * QI_MXFP4) + kqsx;

        x_qs[i*sram_stride + k0 + 0]        = v.x;
        x_qs[i*sram_stride + k0 + QI_MXFP4] = v.y;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI_MXFP4;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4 * bxi = (const block_mxfp4 *)(x + i*stride) + kbx0 + kbxd;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + kbxd + (staggered ? (i/8)%4 : 0)] = ggml_cuda_e8m0_to_fp32(bxi->e)*0.5f;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_mxfp4_fp4(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q4);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);

    int *      x_qs = (int *) x_tile;
    uint32_t * x_sc = (uint32_t *) (x_qs + 2 * MMQ_TILE_NE_K);

    const int txi = threadIdx.x;

    constexpr int iter_k = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4);

    constexpr int threads_per_row = iter_k / QK_MXFP4;  // each thread processes 1 block
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    const int     kbx             = txi % threads_per_row;
    const int     row_in_warp     = txi / threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;

        if constexpr (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4 * bxi = (const block_mxfp4 *)(x + i*stride) + kbx0 + kbx;

        // quantize_mxfp4_mmq permutes nibbles to match the quantized format
        const int k0 = kbx * 4;
        memcpy(x_qs + i*sram_stride + k0, bxi->qs, 16);

        // Load E8M0 scales: pack 2 consecutive scales into one uint32
        if (kbx % 2 == 0) {
            uint32_t e = bxi->e;
            e |= ((bxi + 1)->e << 8);
            x_sc[i*sram_stride + kbx / 2] = e;
        }
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_nvfp4(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kb0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);

    int   * x_qs = (int   *) x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_ITER_K / QK_NVFP4;
    constexpr int rows_per_warp = warp_size / threads_per_row;
    const int kbx = threadIdx.x % threads_per_row;
    const int row_in_warp = threadIdx.x / threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;

        if constexpr (fallback) {
            i = min(i, i_max);
        }

        const block_nvfp4 * bxi = ggml_cuda_mmq_x_row<block_nvfp4, has_fusion>(x, x_gate, kb0, i, stride) + kbx;
        const uint32_t * __restrict__ src_qs = reinterpret_cast<const uint32_t *>(bxi->qs);
        const int kqs = 16 * kbx;
        const int ksc = 4 * kbx;
        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, prec_src1);
        const int pad_off = staggered ? (i/8)%4 : 0;

#pragma unroll
        for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; ++sub) {
            const int2 q0 = get_int_from_table_16(src_qs[2 * sub + 0], kvalues_mxfp4);
            const int2 q1 = get_int_from_table_16(src_qs[2 * sub + 1], kvalues_mxfp4);

            x_qs[i*sram_stride + kqs + 4 * sub + 0] = q0.x;
            x_qs[i*sram_stride + kqs + 4 * sub + 1] = q1.x;
            x_qs[i*sram_stride + kqs + 4 * sub + 2] = q0.y;
            x_qs[i*sram_stride + kqs + 4 * sub + 3] = q1.y;
            x_df[i*sram_stride + ksc + sub + pad_off] = ggml_cuda_ue4m3_to_fp32(bxi->d[sub]);
        }
    }
}

template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_nvfp4_nvfp4(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4) / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q4);
    constexpr int iter_k          = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4);
    constexpr int threads_per_row = iter_k / QK_NVFP4; // each thread processes 1 block
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    constexpr int sram_stride     = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);

    uint32_t * x_u32 = (uint32_t *) x_tile;

    const int txi = threadIdx.x;
    const int kbx = txi % threads_per_row;
    const int row_in_warp = txi / threads_per_row;

    uint32_t * x_u32_scale = x_u32 + 64 + kbx;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;

        if constexpr (fallback) {
            i = min(i, i_max);
        }

        const block_nvfp4 * bxi = ggml_cuda_mmq_x_row<block_nvfp4, has_fusion>(x, x_gate, kbx0, i, stride) + kbx;

        const uint32_t * src_qs = reinterpret_cast<const uint32_t *>(bxi->qs);

#pragma unroll
        for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; ++sub) {
            x_u32[i*sram_stride + 8*kbx + 2 * sub + 0] = src_qs[2 * sub + 0];
            x_u32[i*sram_stride + 8*kbx + 2 * sub + 1] = src_qs[2 * sub + 1];
        }

        x_u32_scale[i*sram_stride] = get_int_b4(bxi->d, 0);
    }
}

// Unpack TQ1_0 trits into Q8_0 SRAM layout (256 weights/block = MMQ_ITER_K).
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_tq1_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int threads_per_row         = QK_K / 16;
    constexpr int nrows                   = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK_K / QK8_1;
    constexpr int pow3[5]                 = {1, 3, 9, 27, 81};

    static_assert(MMQ_ITER_K == QK_K, "TQ MMQ assumes one block per iteration");
    static_assert(threads_per_row <= warp_size, "TQ MMQ needs at least one row per warp");
    static_assert(threads_per_row * (QI8_0 / 2) == 2 * MMQ_TILE_NE_K, "TQ tile row must hold QK_K bytes");

    const int kqsx       = threadIdx.x % threads_per_row;
    const int dst_offset = kqsx * (QI8_0 / 2);

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_tq1_0 * bxi = (const block_tq1_0 *)(x + i*stride) + kbx0;

        int * row = x_qs + i*sram_stride + dst_offset;

        if (kqsx < 10) {
            const int p3  = pow3[kqsx / 2];
            const int kqs = 4 * (kqsx % 2);

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                row[j] = __vsub4(ggml_cuda_tq1_0_digits4(get_int_b2(bxi->qs, kqs + j), p3), 0x01010101);
            }
        } else if (kqsx < 15) {
            const int p3 = pow3[kqsx - 10];

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                row[j] = __vsub4(ggml_cuda_tq1_0_digits4(get_int_b2(bxi->qs, 8 + j), p3), 0x01010101);
            }
        } else {
            const int qh4 = get_int_b2(bxi->qh, 0);

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                row[j] = __vsub4(ggml_cuda_tq1_0_digits4(qh4, pow3[j]), 0x01010101);
            }
        }
    }

    const int ksx = threadIdx.x % scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_tq1_0 * bxi = (const block_tq1_0 *)(x + i*stride) + kbx0;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + ksx + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }
}

// Unpack TQ2_0 2-bit weights into Q8_0 SRAM layout (256 weights/block = MMQ_ITER_K).
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_tq2_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);

    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);

    constexpr int threads_per_row         = QK_K / 16;
    constexpr int nrows                   = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK_K / QK8_1;

    static_assert(MMQ_ITER_K == QK_K, "TQ MMQ assumes one block per iteration");
    static_assert(threads_per_row <= warp_size, "TQ MMQ needs at least one row per warp");
    static_assert(threads_per_row * (QI8_0 / 2) == 2 * MMQ_TILE_NE_K, "TQ tile row must hold QK_K bytes");

    const int kqsx       = threadIdx.x % threads_per_row;
    const int dst_offset = kqsx * (QI8_0 / 2);

    const int shift = 2 * ((kqsx >> 1) & 3);
    const int woff  = 8 * (kqsx >> 3) + 4 * (kqsx & 1);

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_tq2_0 * bxi = (const block_tq2_0 *)(x + i*stride) + kbx0;

        int * row = x_qs + i*sram_stride + dst_offset;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            row[j] = ggml_cuda_tq2_0_unpack4(get_int_b2(bxi->qs, woff + j), shift);
        }
    }

    const int ksx = threadIdx.x % scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_tq2_0 * bxi = (const block_tq2_0 *)(x + i*stride) + kbx0;

        constexpr bool staggered = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
        x_df[i*sram_stride + ksx + (staggered ? (i/8)%4 : 0)] = bxi->d;
    }
}

// ---------------------------------------------------------------------------------------------

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);
    
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    #pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/qstep) {
        int i = i0 + threadIdx.y*(warp_size/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_k * bxi = (const block_iq2_k *)(x + i*stride) + kbx0;

        const float d = bxi->d;
        uint16_t extra = bxi->extra >> (kqsx/4);

#ifdef __CUDA_ARCH__

        uint32_t extra32[2] = { uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101 };
        #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {
            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 2) & 0x44444444);
            uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 0) & 0x44444444);
            int2 v1 = get_int_from_table_8(val1, iq2nl_values);
            int2 v2 = get_int_from_table_8(val2, iq2nl_values);
            x_qs[i*sram_stride + kqsx + 32*l +  0] = v1.x;
            x_qs[i*sram_stride + kqsx + 32*l +  8] = v2.x;
            x_qs[i*sram_stride + kqsx + 32*l + 16] = v1.y;
            x_qs[i*sram_stride + kqsx + 32*l + 24] = v2.y;
        }

#else

        auto all_values = (const int *)iq2k_table;

        #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);

            x_qs[i*sram_stride + kqsx + 32*l +  0] = int_from_table_4((ql >> 0) & 0x03030303, all_values + ((extra & 0x01) << 8));
            x_qs[i*sram_stride + kqsx + 32*l +  8] = int_from_table_4((ql >> 2) & 0x03030303, all_values + ((extra & 0x04) << 6));
            x_qs[i*sram_stride + kqsx + 32*l + 16] = int_from_table_4((ql >> 4) & 0x03030303, all_values + ((extra & 0x10) << 4));
            x_qs[i*sram_stride + kqsx + 32*l + 24] = int_from_table_4((ql >> 6) & 0x03030303, all_values + ((extra & 0x40) << 2));

            extra >>= 8;
        }
#endif // __CUDA_ARCH__

        const int pad_off = staggered ? (i/8)%4 : 0;
        x_df[i*sram_stride + 2*kqsx+0 + pad_off] = d * (((bxi->scales[kqsx] >> 0) & 0xf) - 8);
        x_df[i*sram_stride + 2*kqsx+1 + pad_off] = d * (((bxi->scales[kqsx] >> 4) & 0xf) - 8);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/qstep) {
        int i = i0 + threadIdx.y*(warp_size/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_k * bxi = (const block_iq3_k *)(x + i*stride) + kbx0;

        const float d = bxi->d;

        uint16_t extra = bxi->extra >> (kqsx/4);
        uint32_t extra32[2] = { uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101 };
        int qh = get_int_b2(bxi->qh, kqsx);

    #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {

            //extra << 3, extra << 1, extra >> 1, extra >> 3
            const int ql = get_int_b2(bxi->qs, kqsx + qstep*l);
            uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 3) & 0x88888888)
                          | ((qh << 2) & 0x04040404) | ((qh << 4) & 0x40404040);
            uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 1) & 0x88888888)
                          | ((qh << 1) & 0x04040404) | ((qh << 3) & 0x40404040);
            int2 v1 = get_int_from_table_16(val1, iq3nl_values);
            int2 v2 = get_int_from_table_16(val2, iq3nl_values);

            qh >>= 4;

            x_qs[i*sram_stride + kqsx + 32*l +  0] = v1.x;
            x_qs[i*sram_stride + kqsx + 32*l +  8] = v2.x;
            x_qs[i*sram_stride + kqsx + 32*l + 16] = v1.y;
            x_qs[i*sram_stride + kqsx + 32*l + 24] = v2.y;
        }

        uint16_t sh = bxi->scales_h >> 2*kqsx;
        const int pad_off = staggered ? (i/8)%4 : 0;
        x_df[i*sram_stride + 2*kqsx+0 + pad_off] = d * ((2*(bxi->scales_l[kqsx] & 0xf) + 1) * (sh & 1 ? -1 : 1));
        x_df[i*sram_stride + 2*kqsx+1 + pad_off] = d * ((2*(bxi->scales_l[kqsx] >>  4) + 1) * (sh & 2 ? -1 : 1));
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/qstep) {
        int i = i0 + threadIdx.y*(warp_size/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_k * bxi = (const block_iq4_k *)(x + i*stride) + kbx0;
        const uint16_t extra = bxi->extra >> 2*kqsx;

        auto values_l = iq4k_table + ((extra & 1) << 8);
        auto values_h = iq4k_table + ((extra & 2) << 7);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int q4 = get_int_b4(bxi->qs, (qstep/2)*kqsx + l);

            aux32[0] = (q4 >> 0) & 0x0f0f0f0f;
            aux32[1] = (q4 >> 4) & 0x0f0f0f0f;

            int val0 = int_from_table_x(aux8+0, values_l);
            int val1 = int_from_table_x(aux8+4, values_h);

            x_qs[i*sram_stride + 8*kqsx + l + 0] = val0;
            x_qs[i*sram_stride + 8*kqsx + l + 4] = val1;
        }

        const uint8_t sh = bxi->scales_h[kqsx/2] >> 4*(kqsx%2);
        const int ls1 = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int ls2 = ((bxi->scales_l[kqsx] >>  4) | ((sh << 2) & 0x30)) - 32;

        const float d = bxi->d;

        const int pad_off = staggered ? (i/8)%4 : 0;
        x_df[i*sram_stride + 2*kqsx+0 + pad_off] = d * ls1;
        x_df[i*sram_stride + 2*kqsx+1 + pad_off] = d * ls2;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq5_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    auto values = iq5nl_values;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/qstep) {
        int i = i0 + threadIdx.y*(warp_size/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq5_k * bxi = (const block_iq5_k *)(x + i*stride) + kbx0;

        int qh = get_int_b4(bxi->qh, kqsx);
        uint16_t extra = bxi->extra >> (kqsx/4);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((extra & 1) * 0x20202020); // this is very slightly faster
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((extra & 4) * 0x08080808); // then the version below
            //aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((extra & 1) ? 0x20202020 : 0);
            //aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((extra & 4) ? 0x20202020 : 0);
            qh    >>= 2;
            extra >>= 4;

            const char4 val0  = make_char4(values[aux8[0]], values[aux8[1]], values[aux8[2]], values[aux8[3]]);
            const char4 val1  = make_char4(values[aux8[4]], values[aux8[5]], values[aux8[6]], values[aux8[7]]);

            x_qs[i*sram_stride + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*sram_stride + kqsx + 16*l + 8] = *(const int *)&val1;
        }

        const uint8_t sh = bxi->scales_h[kqsx/2] >> 4*(kqsx%2);
        const int ls1 = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
        const int ls2 = ((bxi->scales_l[kqsx] >>  4) | ((sh << 2) & 0x30)) - 32;

        const float d = bxi->d;

        const int pad_off = staggered ? (i/8)%4 : 0;
        x_df[i*sram_stride + 2*kqsx+0 + pad_off] = d * ls1;
        x_df[i*sram_stride + 2*kqsx+1 + pad_off] = d * ls2;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq6_k(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    auto values = iq6nl_values;
    int qh[2];

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/qstep) {
        int i = i0 + threadIdx.y*(warp_size/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq6_k * bxi = (const block_iq6_k *)(x + i*stride) + kbx0;

        const float d = bxi->d;
        uint16_t extra = bxi->extra >> (kqsx/4);

        qh[0] = get_int_b4(bxi->qh, kqsx+0);
        qh[1] = get_int_b4(bxi->qh, kqsx+8);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh[l/2] & 0x03030303) << 4) | ((extra & 1) * 0x40404040);
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh[l/2] & 0x0c0c0c0c) << 2) | ((extra & 4) * 0x10101010);
            qh[l/2] >>= 4;
            extra   >>= 4;

            const char4 val0  = make_char4(values[aux8[0]], values[aux8[1]], values[aux8[2]], values[aux8[3]]);
            const char4 val1  = make_char4(values[aux8[4]], values[aux8[5]], values[aux8[6]], values[aux8[7]]);

            x_qs[i*sram_stride + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*sram_stride + kqsx + 16*l + 8] = *(const int *)&val1;
        }


        const int pad_off = staggered ? (i/8)%4 : 0;
        x_df[i*sram_stride + 2*kqsx+0 + pad_off] = d * bxi->scales[2*kqsx+0];
        x_df[i*sram_stride + 2*kqsx+1 + pad_off] = d * bxi->scales[2*kqsx+1];
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_kss(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_TILE_NE_K / 4;
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const block_iq4_kss * bxi = (const block_iq4_kss *)(dptr + 1) + kbx0;
        const uint32_t * q4 = bxi->qs + 4*kqsx;
        uint32_t s32 = (q4[0] & 0x00010001) | ((q4[1] & 0x00010001) << 2) | ((q4[2] & 0x00010001) << 4) | ((q4[3] & 0x00010001) << 6);
        uint8_t ls = (s32 | (s32 >> 15)) & 0xff;

        auto values = iq4k_values + ((ls & 1) << 4);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t val = q4[j] & 0xfffefffe;
            val = val ^ (val >> 1);
            auto v = get_int_from_table_16(val, values);
            x_qs[i*sram_stride + 8*kqsx + j + 0] = v.x;
            x_qs[i*sram_stride + 8*kqsx + j + 4] = v.y;
        }
        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = dptr[0] * ((ls & 254) - 127);
    }

}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    const int kqsx = threadIdx.x%16;

#ifdef __CUDA_ARCH__
    #pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*(warp_size/16)) {
        int i = i0 + threadIdx.y*(warp_size/16) + threadIdx.x/16;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_ks * bxi = (const block_iq2_ks *)(x + i*stride + sizeof(half)) + kbx0;

        uint16_t extra = bxi->extra >> 4*(kqsx/8);
        int q2 = get_int_b2(bxi->qs, kqsx);

        uint32_t extra32 = uint32_t(extra & 0xf) * 0x01010101;
        uint32_t val1 = ((q2 >> 0) & 0x33333333) | ((extra32 << 2) & 0x04040404) | ((extra32 << 4) & 0x40404040);
        uint32_t val2 = ((q2 >> 2) & 0x33333333) | ((extra32 << 1) & 0x04040404) | ((extra32 << 3) & 0x40404040);
        int2 v1 = get_int_from_table_8(val1, iq2nl_values);
        int2 v2 = get_int_from_table_8(val2, iq2nl_values);

        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  0] = v1.x;
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  8] = v2.x;
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 16] = v1.y;
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 24] = v2.y;
    }

#else // __CUDA_ARCH__

    const int * all_values = (const int *)iq2k_table;
    #pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*(warp_size/16)) {
        int i = i0 + threadIdx.y*(warp_size/16) + threadIdx.x/16;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_ks * bxi = (const block_iq2_ks *)(x + i*stride + sizeof(half)) + kbx0;

        uint16_t extra = bxi->extra >> 4*(kqsx/8);
        int q2 = get_int_b2(bxi->qs, kqsx);

        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  0] = int_from_table_4((q2 >> 0) & 0x03030303, all_values + ((extra & 1) << 8));
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) +  8] = int_from_table_4((q2 >> 2) & 0x03030303, all_values + ((extra & 2) << 7));
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 16] = int_from_table_4((q2 >> 4) & 0x03030303, all_values + ((extra & 4) << 6));
        x_qs[i*sram_stride + kqsx%8 + 32*(kqsx/8) + 24] = int_from_table_4((q2 >> 6) & 0x03030303, all_values + ((extra & 8) << 5));
    }
#endif // __CUDA_ARCH__

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * (warp_size/4)) {
        int i = i0 + threadIdx.y * (warp_size/4) + threadIdx.x / 4;

        if (fallback) {
            i = min(i, i_max);
        }

        const half * dptr = (const half *)(x + i*stride);
        const float d = dptr[0];
        const block_iq2_ks * bxi = (const block_iq2_ks *)(dptr + 1) + kbx0;
        const int ls1 = ((bxi->scales[threadIdx.x % 4] >> 0) & 0xf) | ((bxi->extra >> (4 + 2*(threadIdx.x % 4))) & 0x10);
        const int ls2 = ((bxi->scales[threadIdx.x % 4] >> 4) & 0xf) | ((bxi->extra >> (5 + 2*(threadIdx.x % 4))) & 0x10);

        const int pad_off = staggered ? (i/8)%4 : 0;
        x_df[i*sram_stride + 2*(threadIdx.x % 4) + 0 + pad_off] = d * (ls1 - 16);
        x_df[i*sram_stride + 2*(threadIdx.x % 4) + 1 + pad_off] = d * (ls2 - 16);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/qstep) {
        int i = i0 + threadIdx.y*(warp_size/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const half * dptr = (const half *)(x + i*stride);
        const float d = __half2float(dptr[0]);
        const block_iq3_ks * bxi = (const block_iq3_ks *)(dptr + 1) + kbx0;

        //uint16_t extra = bxi->extra >> 8;
        int qh = get_int_b2(bxi->qh, kqsx);

        uint32_t extra32 = uint32_t(bxi->extra >> 8) * 0x01010101;

        #pragma unroll
        for (int l = 0; l < qstep/4; ++l) {

            const int ql = get_int_b2(bxi->qs, kqsx + qstep*l);
            uint32_t val1 = ((ql >> 0) & 0x33333333) | ((qh << 2) & 0x04040404) | ((extra32 << 3) & 0x08080808)
                                                     | ((qh << 4) & 0x40404040) | ((extra32 << 5) & 0x80808080);
            uint32_t val2 = ((ql >> 2) & 0x33333333) | ((qh << 1) & 0x04040404) | ((extra32 << 2) & 0x08080808)
                                                     | ((qh << 3) & 0x40404040) | ((extra32 << 4) & 0x80808080);
            int2 v1 = get_int_from_table_16(val1, iq3nl_values);
            int2 v2 = get_int_from_table_16(val2, iq3nl_values);

            extra32 >>= 4;
            qh      >>= 4;

            x_qs[i*sram_stride + kqsx + 32*l +  0] = v1.x;
            x_qs[i*sram_stride + kqsx + 32*l +  8] = v2.x;
            x_qs[i*sram_stride + kqsx + 32*l + 16] = v1.y;
            x_qs[i*sram_stride + kqsx + 32*l + 24] = v2.y;
        }

        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = d * (int(((bxi->scales[kqsx%4] >> 4*(kqsx/4)) & 0xf) | (((bxi->extra >> kqsx) & 1) << 4)) - 16);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_TILE_NE_K / 4;
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const block_iq4_ks * bxi = (const block_iq4_ks *)(dptr + 1) + kbx0;
        const int ls = (bxi->scales[kqsx] & 254) - 127;

        auto values = iq4k_values + ((bxi->scales[kqsx] & 1) << 4);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q4 = get_int_b4(bxi->qs, 4*kqsx+j);
            const int2 v = get_int_from_table_16(q4, values);
            x_qs[i*sram_stride + 8*kqsx + j + 0] = v.x;
            x_qs[i*sram_stride + 8*kqsx + j + 4] = v.y;
        }
        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = dptr[0] * ls;
    }

}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq5_ks(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int qstep = 8;
    const int kqsx = threadIdx.x % qstep;

    auto values = iq5nl_values;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/qstep) {
        int i = i0 + threadIdx.y*(warp_size/qstep) + threadIdx.x/qstep;

        if (fallback) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const float d = dptr[0];
        const block_iq5_ks * bxi = (const block_iq5_ks *)(dptr + 1) + kbx0;

        int qh = get_int_b4(bxi->qh, kqsx);

    #pragma unroll
        for (int l = 0; l < qstep/2; ++l) {

            const int ql = get_int_b4(bxi->qs, kqsx + qstep*l);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((bxi->scales[2*l+0] & 1) * 0x20202020);
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((bxi->scales[2*l+1] & 1) * 0x20202020);
            qh    >>= 2;

            const char4 val0  = make_char4(values[aux8[0]], values[aux8[1]], values[aux8[2]], values[aux8[3]]);
            const char4 val1  = make_char4(values[aux8[4]], values[aux8[5]], values[aux8[6]], values[aux8[7]]);

            x_qs[i*sram_stride + kqsx + 16*l + 0] = *(const int *)&val0;
            x_qs[i*sram_stride + kqsx + 16*l + 8] = *(const int *)&val1;
        }

        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = d * ((bxi->scales[kqsx] & 254) - 127);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_kl(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    constexpr int threads_per_row = MMQ_TILE_NE_K / 4;
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    uint32_t aux32[2];
    const uint8_t * a8 = (const uint8_t *)aux32;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const half * dptr = (const half *)(x + i*stride);
        const float d = *dptr;
        const block_iq2_kl * bxi = (const block_iq2_kl *)(dptr + 1) + kbx0;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto ql = get_int_b2(bxi->qs, 4*(kqsx/2) + 2*(kqsx%2) + j);
            auto qh = get_int_b2(bxi->qh, 2*(kqsx%2) + j) >> 2*(kqsx/2);
            aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh << 4) & 0x10101010);
            aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh << 3) & 0x10101010);
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                int val1 = iq2kl_values[a8[2*l+0]] | (iq2kl_values[a8[2*l+1]] << 16);
                int val2 = iq2kl_values[a8[2*l+4]] | (iq2kl_values[a8[2*l+5]] << 16);
                x_qs[i*sram_stride + 16*(kqsx/2) + 4*(kqsx%2) + 2*j + l + 0] = val1;
                x_qs[i*sram_stride + 16*(kqsx/2) + 4*(kqsx%2) + 2*j + l + 8] = val2;
            }
        }

        int ls = int(((bxi->scales_l[kqsx%4] >> 4*(kqsx/4)) & 0xf) | (((bxi->scales_h >> 2*kqsx) & 3) << 4)) - 32;

        x_df[i*sram_stride + kqsx + (staggered ? (i/8)%4 : 0)] = d * ls;
    }

}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq1_kt(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    constexpr uint32_t ka = 0xCBAC1FED;
    constexpr uint32_t km = 0x3f3f3f3f;

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    const int tid = threadIdx.y * warp_size + threadIdx.x;
    const int kqsx = tid % MMQ_TILE_NE_K;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / MMQ_TILE_NE_K) {
        int i = i0 + tid/MMQ_TILE_NE_K;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_kt * bxi = (const block_iq1_kt *)(x + i*stride + sizeof(float)) + kbx0;

        int ib32 = kqsx/4;
        int j    = kqsx%4;
        uint32_t val = bxi->ql[kqsx] + ((bxi->qh[kqsx%16] << (8 - 4*(kqsx/16))) & 0xf00) + ((bxi->sh[kqsx/4] << (8 - (kqsx%4))) & 0x1000) + 4096;
        int2 v = {0, 0};
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v.x |= (ggml_cuda_dp4a(val & km, 0x01010101, -126) & 0xff) << 8*k;
        }
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v.y |= (ggml_cuda_dp4a(val & km, 0x01010101, -126) & 0xff) << 8*k;
        }
        x_qs[i*sram_stride + 8*ib32 + 2*j + 0] = v.x;
        x_qs[i*sram_stride + 8*ib32 + 2*j + 1] = v.y;
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / (MMQ_TILE_NE_K/4)) {
        int i = i0 + tid/(MMQ_TILE_NE_K/4);

        if (fallback) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const float d = dptr[0];
        const block_iq1_kt * bxi = (const block_iq1_kt *)(dptr + 1) + kbx0;
        const int scale_lane = tid % (MMQ_TILE_NE_K/4);
        const int ls = iq4k_values[bxi->sh[scale_lane] & 0xf];

        x_df[i*sram_stride + scale_lane + (staggered ? (i/8)%4 : 0)] = d * ls;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_kt(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    constexpr uint32_t ka = 0xCBAC1FED;
    constexpr uint32_t km = 0x3f3f3f3f;

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    const int tid = threadIdx.y * warp_size + threadIdx.x;
    const int kqsx = tid % MMQ_TILE_NE_K;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / MMQ_TILE_NE_K) {
        int i = i0 + tid/MMQ_TILE_NE_K;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_kt * bxi = (const block_iq2_kt *)(x + i*stride + sizeof(float)) + kbx0;

        int ib32 = kqsx/4;
        int j    = kqsx%4;
        const auto ql = (const uint16_t *)bxi->ql;
        uint32_t val = ql[4*ib32+j] + 4096;
        int2 v = {0, 0};
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v.x |= (ggml_cuda_dp4a(val & km, 0x01010101, -126) & 0xff) << 8*k;
        }
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v.y |= (ggml_cuda_dp4a(val & km, 0x01010101, -126) & 0xff) << 8*k;
        }
        x_qs[i*sram_stride + 8*ib32 + 2*j + 0] = v.x;
        x_qs[i*sram_stride + 8*ib32 + 2*j + 1] = v.y;
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / (MMQ_TILE_NE_K/4)) {
        int i = i0 + tid/(MMQ_TILE_NE_K/4);

        if (fallback) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const float d = dptr[0]; // fudge factor 1.05f removed
        const block_iq2_kt * bxi = (const block_iq2_kt *)(dptr + 1) + kbx0;
        const int scale_lane = tid % (MMQ_TILE_NE_K/4);
        int ib32 = scale_lane;
        const int ls = iq4k_values[(bxi->scales[ib32%4] >> 4*(ib32/4)) & 0xf];

        x_df[i*sram_stride + scale_lane + (staggered ? (i/8)%4 : 0)] = d * ls;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_kt(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    constexpr uint32_t ka = 0xCBAC1FED;
    constexpr uint32_t km = 0x3f3f3f3f;

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    const int tid = threadIdx.y * warp_size + threadIdx.x;
    const int kqsx = tid % MMQ_TILE_NE_K;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / MMQ_TILE_NE_K) {
        int i = i0 + tid/MMQ_TILE_NE_K;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_kt * bxi = (const block_iq3_kt *)(x + i*stride + sizeof(float)) + kbx0;

        int ib32 = kqsx/4;
        int j    = kqsx%4;
        const auto ql = (const uint16_t *)bxi->ql;
        const auto qh = (const uint32_t *)bxi->qh;
        uint32_t mask = 0x01010101 << ib32;
        uint32_t val = ql[4*ib32+j] + 4096;
        int2 v = {0, 0};
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v.x |= std::abs(ggml_cuda_dp4a(val & km, 0x01010101, -126)) << 8*k;
        }
        auto signs = __vcmpne4(qh[2*j+0] & mask, 0);
        v.x = __vsub4(v.x ^ signs, signs);
        for (int k = 0; k < 4; ++k) {
            val *= ka;
            v.y |= std::abs(ggml_cuda_dp4a(val & km, 0x01010101, -126)) << 8*k;
        }
        signs = __vcmpne4(qh[2*j+1] & mask, 0);
        v.y = __vsub4(v.y ^ signs, signs);
        x_qs[i*sram_stride + 8*ib32 + 2*j + 0] = v.x;
        x_qs[i*sram_stride + 8*ib32 + 2*j + 1] = v.y;
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / (MMQ_TILE_NE_K/4)) {
        int i = i0 + tid/(MMQ_TILE_NE_K/4);

        if (fallback) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const float d = dptr[0]; // fudge factor 1.01f removed
        const block_iq3_kt * bxi = (const block_iq3_kt *)(dptr + 1) + kbx0;
        const int scale_lane = tid % (MMQ_TILE_NE_K/4);
        int ib32 = scale_lane;
        const int ls = (bxi->scales[ib32%4] >> 4*(ib32/4)) & 0xf;

        x_df[i*sram_stride + scale_lane + (staggered ? (i/8)%4 : 0)] = d * ls;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_kt(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    constexpr uint32_t ka = 0xCBAC1FED;
    constexpr uint32_t km = 0x3f3f3f3f;

    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);

    const int tid = threadIdx.y * warp_size + threadIdx.x;
    const int kqsx = tid % MMQ_TILE_NE_K;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / MMQ_TILE_NE_K) {
        int i = i0 + tid/MMQ_TILE_NE_K;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_kt * bxi = (const block_iq4_kt *)(x + i*stride + sizeof(float)) + kbx0;

        int ib32 = kqsx/4;
        int j    = kqsx%4;
        const auto shb = bxi->qs;
        const auto ql  = (const uint8_t *)(shb + 8);
        const auto qh  = ql + 64;
        const uint32_t sh = shb[ib32] >> (8 + 6*j);
        uint32_t offset = 4096 + ((shb[ib32] & 1) << 15);
        uint32_t val1 = offset + ql[8*ib32+2*j+0] + ((qh[8*(ib32%4)+2*j+0] << (8 - 4*(ib32/4))) & 0xf00) + ((sh & 7) << 12);
        uint32_t val2 = offset + ql[8*ib32+2*j+1] + ((qh[8*(ib32%4)+2*j+1] << (8 - 4*(ib32/4))) & 0xf00) + ((sh & 56) << 9);
        int2 v = {0, 0};
        for (int k = 0; k < 4; ++k) {
            val1 *= ka;
            val2 *= ka;
            v.x |= (ggml_cuda_dp4a(val1 & km, 0x01010101, -126) & 0xff) << 8*k;
            v.y |= (ggml_cuda_dp4a(val2 & km, 0x01010101, -126) & 0xff) << 8*k;
        }
        x_qs[i*sram_stride + 8*ib32 + 2*j + 0] = v.x;
        x_qs[i*sram_stride + 8*ib32 + 2*j + 1] = v.y;
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / (MMQ_TILE_NE_K/4)) {
        int i = i0 + tid/(MMQ_TILE_NE_K/4);

        if (fallback) {
            i = min(i, i_max);
        }

        const float * dptr = (const float *)(x + i*stride);
        const block_iq4_kt * bxi = (const block_iq4_kt *)(dptr + 1) + kbx0;
        const int scale_lane = tid % (MMQ_TILE_NE_K/4);
        const int ls = (bxi->qs[scale_lane] & 0xff) >> 1;

        x_df[i*sram_stride + scale_lane + (staggered ? (i/8)%4 : 0)] = dptr[0] * (ls - 64);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq1_s_r4(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q8) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q8);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q8);
    constexpr bool staggered  = ggml_cuda_mmq_get_sram_staggered(type, J, fallback, GGML_PREC_Q8);

    int   * x_qs = (int   *)  x_tile;
    half2 * x_ds = (half2 *) (x_qs + MMQ_TILE_NE_K*2);

    const int tid = threadIdx.y * warp_size + threadIdx.x;
    const int logical_lane = tid % MMQ_TILE_NE_K;
    const int kbx  = logical_lane / 4;
    const int kqsx = logical_lane % 4;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += (nwarps * warp_size) / MMQ_TILE_NE_K) {
        int i = i0 + tid/MMQ_TILE_NE_K;

        if (fallback) {
            i = min(i, i_max);
        }
        const int i4 = i/4;
        const int ir = i%4;

        const block_iq1_s_r4 * bxi = (const block_iq1_s_r4 *)(x + 4*i4*stride + 4*sizeof(half)) + kbx0 + kbx;

        const int grid = iq1s_grid_gpu[bxi->qs[4*kqsx+ir] | (((bxi->qh[ir] >> 3*kqsx) & 7) << 8)];

        x_qs[i*sram_stride + 8*kbx + 2*kqsx + 0] = (grid >> 0) & 0x0F0F0F0F;
        x_qs[i*sram_stride + 8*kbx + 2*kqsx + 1] = (grid >> 4) & 0x0F0F0F0F;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / 4;
    const int kbxd = tid % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * warp_size/blocks_per_tile_x_row) {
        int i = i0 + tid/blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }
        const int i4 = i/4;
        const int ir = i%4;

        const half * dptr = (const half *)(x + 4*i4*stride);
        const block_iq1_s_r4 * bxi = (const block_iq1_s_r4 *)(dptr + 4) + kbx0 + kbxd;

        const int qh = bxi->qh[ir];
        const float d1q   = __half2float(dptr[ir]) * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
        x_ds[i*sram_stride + kbxd + (staggered ? (i/8)%4 : 0)] = make_half2(d1q, d1q*delta);
    }
}
