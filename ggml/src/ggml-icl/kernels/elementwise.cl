#include "opencl_common.cl"

typedef FP_TYPE(INPUT_TYPE) storage_t;
typedef FP_LOAD_TYPE(INPUT_TYPE) value_t;

static size_t row_offset(ulong4 layout, size_t row, uint ne1, uint ne2) {
    return layout.x + (row % ne1)*layout.y + (row / ne1 % ne2)*layout.z + (row / ne1 / ne2)*layout.w;
}

__kernel void icl_binary(const __global storage_t * lhs, const __global storage_t * rhs, __global storage_t * output,
                         const __global int * ids, ulong4 lhs_layout, ulong4 rhs_layout, ulong4 out_layout,
                         ulong2 ids_layout, ulong4 rhs_shape, uint ne1, uint ne2, uint multiply) {
    const size_t column = get_global_id(0);
    const size_t row = get_global_id(1);
    const size_t i1 = row % ne1;
    const size_t i2 = row / ne1 % ne2;
    const size_t i3 = row / ne1 / ne2;
    const __global storage_t * lhs_row = lhs + row_offset(lhs_layout, row, ne1, ne2);
    __global storage_t * out_row = output + row_offset(out_layout, row, ne1, ne2);
    if (ids) {
        const __global int * ids_row = ids + ids_layout.x + i2 * ids_layout.y;
        const int expert = ids_row[i1];
        if (expert < 0 || (ulong) expert >= rhs_shape.y) {
            out_row[column] = lhs_row[column];
            return;
        }
        const __global storage_t * rhs_row = rhs + rhs_layout.x + expert * rhs_layout.y;
        const value_t left = load_fp(lhs_row, column, INPUT_TYPE);
        const value_t right = load_fp(rhs_row, column, INPUT_TYPE);
        store_fp(out_row, column, left + right, INPUT_TYPE);
    } else {
        const size_t offset = rhs_layout.x + (i1 % rhs_shape.y)*rhs_layout.y + (i2 % rhs_shape.z)*rhs_layout.z + (i3 % rhs_shape.w)*rhs_layout.w;
        const value_t left = load_fp(lhs_row, column, INPUT_TYPE);
        const value_t right = load_fp(rhs + offset, column % rhs_shape.x, INPUT_TYPE);
        store_fp(out_row, column, multiply ? left * right : left + right, INPUT_TYPE);
    }
}

__kernel void icl_clamp(const __global storage_t * input, __global storage_t * output, ulong4 in_layout, ulong4 out_layout,
                        uint ne1, uint ne2, float lower, float upper) {
    const size_t column = get_global_id(0);
    const size_t row = get_global_id(1);
    const __global storage_t * in_row = input + row_offset(in_layout, row, ne1, ne2);
    __global storage_t * out_row = output + row_offset(out_layout, row, ne1, ne2);
    const value_t value = load_fp(in_row, column, INPUT_TYPE);
    const value_t min_value = fp_from_float(lower, INPUT_TYPE);
    const value_t max_value = fp_from_float(upper, INPUT_TYPE);
    store_fp(out_row, column, fmax(fmin(value, max_value), min_value), INPUT_TYPE);
}

__kernel void icl_reduceadd(const __global storage_t * input, __global storage_t * output,
                            ulong4 in_layout, ulong4 out_layout, uint n_experts) {
    const size_t column = get_global_id(0);
    const size_t row = get_global_id(1);
    const __global storage_t * in_row = input + in_layout.x + row * in_layout.z;
    __global storage_t * out_row = output + out_layout.x + row * out_layout.y;
    value_t sum = (value_t) 0;
    for (uint expert = 0; expert < n_experts; ++expert) {
        sum += load_fp(in_row + expert * in_layout.y, column, INPUT_TYPE);
    }
    store_fp(out_row, column, sum, INPUT_TYPE);
}