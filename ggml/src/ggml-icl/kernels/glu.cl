#include "opencl_common.cl"

enum glu_op {
    REGLU, GEGLU, SWIGLU, SWIGLU_OAI, GEGLU_ERF, GEGLU_QUICK, SWIGLU_CLAMP,
};

static float glu_value(float gate, float up, uint op, float alpha, float limit) {
    switch (op) {
        case REGLU:
            return fmax(gate, 0.0f) * up;
        case GEGLU:
            return (0.5f*gate*(1.0f + tanh(0.7978845608f*gate*(1.0f + 0.044715f*gate*gate)))) * up;
        case SWIGLU:
            return (gate / (1.0f + exp(-gate))) * up;
        case SWIGLU_OAI:
            gate = fmin(gate, limit);
            up = clamp(up, -limit, limit);
            return (gate / (1.0f + exp(-alpha*gate))) * (up + 1.0f);
        case GEGLU_ERF:
            return (0.5f*gate*(1.0f + erf(0.7071067812f*gate))) * up;
        case GEGLU_QUICK:
            return (gate / (1.0f + exp(-1.702f*gate))) * up;
        case SWIGLU_CLAMP:
            gate = fmin(gate, limit);
            return (gate / (1.0f + exp(-alpha*gate))) * clamp(up, -limit, limit);
    }
    return 0.0f;
}

#define GLU_ARGS const uint glu_op_id, const float glu_alpha, const float glu_limit

#ifndef NO_EXPORT
#include "types.cl"
#define NO_EXPORT
#include "quantize_q8_1_x4.cl"
#undef NO_EXPORT

typedef FP_TYPE(INPUT_TYPE) storage_t;
typedef FP_CONCAT(FP_LOAD_TYPE(INPUT_TYPE), 8) load_vec_t;

static size_t row_offset(ulong4 layout, size_t row, uint ne1, uint ne2) {
    return layout.x + (row % ne1)*layout.y + (row / ne1 % ne2)*layout.z + (row / ne1 / ne2)*layout.w;
}

static inline float8 glu_values8(load_vec_t gate, load_vec_t up, uint op, float alpha, float limit) {
    float8 result;
    __attribute__((opencl_unroll_hint))
    for (uint element = 0; element < 8; ++element) {
        const float gate_value = fp_to_float(gate[element], INPUT_TYPE);
        const float up_value = fp_to_float(up[element], INPUT_TYPE);
        result[element] = glu_value(gate_value, up_value, op, alpha, limit);
    }
    return result;
}

__kernel void icl_glu(const __global storage_t * gate, const __global storage_t * up, __global storage_t * output,
                      ulong4 gate_layout, ulong4 up_layout, ulong4 out_layout,
                      uint ne1, uint ne2, GLU_ARGS) {
    const size_t column = get_global_id(0);
    const size_t row = get_global_id(1);
    const __global storage_t * gate_row = gate + row_offset(gate_layout, row, ne1, ne2);
    const __global storage_t * up_row = up + row_offset(up_layout, row, ne1, ne2);
    __global storage_t * out_row = output + row_offset(out_layout, row, ne1, ne2);
    const float gate_value = fp_to_float(load_fp(gate_row, column, INPUT_TYPE), INPUT_TYPE);
    const float up_value = fp_to_float(load_fp(up_row, column, INPUT_TYPE), INPUT_TYPE);
    const float result = glu_value(gate_value, up_value, glu_op_id, glu_alpha, glu_limit);
    store_fp(out_row, column, fp_from_float(result, INPUT_TYPE), INPUT_TYPE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void icl_glu8x16(const __global storage_t * gate, const __global storage_t * up, __global storage_t * output,
                         ulong4 gate_layout, ulong4 up_layout, ulong4 out_layout,
                         uint ne1, uint ne2, GLU_ARGS) {
    const size_t chunk = get_group_id(0)*16 + get_sub_group_local_id();
    const size_t row = get_global_id(1);
    const __global storage_t * gate_row = gate + row_offset(gate_layout, row, ne1, ne2);
    const __global storage_t * up_row = up + row_offset(up_layout, row, ne1, ne2);
    __global storage_t * out_row = output + row_offset(out_layout, row, ne1, ne2);
    const load_vec_t gate_values = load_fpv8(gate_row, chunk, INPUT_TYPE);
    const load_vec_t up_values = load_fpv8(up_row, chunk, INPUT_TYPE);
    const float8 result = glu_values8(gate_values, up_values, glu_op_id, glu_alpha, glu_limit);
    store_fpv8(out_row, chunk, fpv8_from_float(result, INPUT_TYPE), INPUT_TYPE);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void icl_glu8x16_q8_1_x4(const __global storage_t * gate, const __global storage_t * up,
                                  __global block_q8_1_x4_packed128 * output, ulong4 gate_layout, ulong4 up_layout,
                                  uint ne1, uint ne2, GLU_ARGS) {
    const size_t block = get_group_id(0);
    const size_t row = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    const size_t chunk = block*16 + lane;
    const __global storage_t * gate_row = gate + row_offset(gate_layout, row, ne1, ne2);
    const __global storage_t * up_row = up + row_offset(up_layout, row, ne1, ne2);
    const load_vec_t gate_values = load_fpv8(gate_row, chunk, INPUT_TYPE);
    const load_vec_t up_values = load_fpv8(up_row, chunk, INPUT_TYPE);
    const float8 result = glu_values8(gate_values, up_values, glu_op_id, glu_alpha, glu_limit);

    __global block_q8_1_x4_packed128 * dst = output + row*get_num_groups(0) + block;
    float scale;
    int sum;
    const char8 quantized = subgroup_quantize_q8_1_x4(result, &scale, &sum);
    vstore8(quantized, lane, (__global char *) dst->qs);
    if ((lane & 3u) == 0u) {
        dst->ds[lane / 4u] = convert_half2_rte((float2)(scale, scale * sum));
    }
}
#endif