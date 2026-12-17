#ifndef GGML_ICL_OPENCL_COMMON_CL
#define GGML_ICL_OPENCL_COMMON_CL

// These extensions do not require a pragma to enable them.
// #pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
// #pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
// #pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
// #pragma OPENCL EXTENSION cl_khr_subgroup_clustered_reduce : enable
// #pragma OPENCL EXTENSION cl_khr_extended_bit_ops : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef char int8_t;
typedef uchar uint8_t;
typedef short int16_t;
typedef ushort uint16_t;
typedef int int32_t;
typedef uint uint32_t;

#define FP_CONCAT_IMPL(left, right) left##right
#define FP_CONCAT(left, right) FP_CONCAT_IMPL(left, right)

#define GENERATE_ALL_VEC(generator) \
    generator(2) \
    generator(3) \
    generator(4) \
    generator(8) \
    generator(16)

#define FP_TYPE(type) FP_CONCAT(FP_TYPE_, type)
#define FP_TYPE_fp16 half
#define FP_TYPE_fp32 float
#define FP_TYPE_bf16 ushort

#define FP_LOAD_TYPE(type) FP_CONCAT(FP_LOAD_TYPE_, type)
#define FP_LOAD_TYPE_fp16 half
#define FP_LOAD_TYPE_fp32 float
#define FP_LOAD_TYPE_bf16 float

#define load_fp(input, index, type) FP_CONCAT(load_fp_, type)(input, index)
#define load_fp_fp16(input, index) ((input)[(index)])
#define load_fp_fp32(input, index) ((input)[(index)])
#define load_fp_bf16(input, index) icl_bf16_to_fp32((input)[(index)])

#define load_fpv8(input, index, type) FP_CONCAT(load_fpv8_, type)(input, index)
#define load_fpv8_fp16(input, index) vload8((index), (input))
#define load_fpv8_fp32(input, index) vload8((index), (input))
#define load_fpv8_bf16(input, index) icl_bf16_to_fp32(vload8((index), (input)))

#define fp_to_float(value, type) FP_CONCAT(fp_to_float_, type)(value)
#define fp_to_float_fp16(value) convert_float(value)
#define fp_to_float_fp32(value) (value)
#define fp_to_float_bf16(value) (value)

#define fp_from_float(value, type) FP_CONCAT(fp_from_float_, type)(value)
#define fp_from_float_fp16(value) convert_half_rte(value)
#define fp_from_float_fp32(value) (value)
#define fp_from_float_bf16(value) (value)

#define fpv8_from_float(value, type) FP_CONCAT(fpv8_from_float_, type)(value)
#define fpv8_from_float_fp16(value) convert_half8_rte(value)
#define fpv8_from_float_fp32(value) (value)
#define fpv8_from_float_bf16(value) (value)

static inline __attribute__((overloadable)) ushort icl_fp32_to_bf16(float value) {
#ifdef cl_intel_bfloat16_conversions
    return intel_convert_bfloat16_as_ushort(value);
#else
    const uint bits = as_uint(value);
    return (ushort) ((bits & 0x7fffffffu) > 0x7f800000u ? (bits >> 16u) | 0x0040u :
                     (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
#endif
}

static inline __attribute__((overloadable)) float icl_bf16_to_fp32(ushort value) {
#ifdef cl_intel_bfloat16_conversions
    return intel_convert_as_bfloat16_float(value);
#else
    return as_float((uint) value << 16u);
#endif
}

#ifdef cl_intel_bfloat16_conversions
#define DEFINE_BF16_CONVERSIONS_VEC(width) \
static inline __attribute__((overloadable)) ushort##width icl_fp32_to_bf16(float##width values) { \
    return intel_convert_bfloat16##width##_as_ushort##width(values); \
} \
static inline __attribute__((overloadable)) float##width icl_bf16_to_fp32(ushort##width values) { \
    return intel_convert_as_bfloat16##width##_float##width(values); \
}
#else
#define DEFINE_BF16_CONVERSIONS_VEC(width) \
static inline __attribute__((overloadable)) ushort##width icl_fp32_to_bf16(float##width values) { \
    ushort##width result; \
    for (uint element = 0; element < width; ++element) { \
        result[element] = icl_fp32_to_bf16(values[element]); \
    } \
    return result; \
} \
static inline __attribute__((overloadable)) float##width icl_bf16_to_fp32(ushort##width values) { \
    return as_float##width(convert_uint##width(values) << 16u); \
}
#endif

GENERATE_ALL_VEC(DEFINE_BF16_CONVERSIONS_VEC)
#undef DEFINE_BF16_CONVERSIONS_VEC

#define store_fp(output, index, value, type) FP_CONCAT(store_fp_, type)(output, index, value)
#define store_fp_fp16(output, index, value) ((output)[(index)] = (value))
#define store_fp_fp32(output, index, value) ((output)[(index)] = (value))
#define store_fp_bf16(output, index, value) ((output)[(index)] = icl_fp32_to_bf16(value))

#define store_fpv8(output, index, value, type) FP_CONCAT(store_fpv8_, type)(output, index, value)
#define store_fpv8_fp16(output, index, value) vstore8((value), (index), (output))
#define store_fpv8_fp32(output, index, value) vstore8((value), (index), (output))
#define store_fpv8_bf16(output, index, value) vstore8(icl_fp32_to_bf16(value), (index), (output))

#define INTEL_PACK_IP_VERSION(architecture, release, reserved, revision) \
    (((revision) & 0x3fu) | (((reserved) & 0xffu) << 6u) | (((release) & 0xffu) << 14u) | (((architecture) & 0x3ffu) << 22u))

#if defined(INTEL_IP_VERSION) && INTEL_IP_VERSION >= INTEL_PACK_IP_VERSION(12, 55, 0, 0)
#define USE_LSC 1
#endif
#ifndef USE_LSC
#define USE_LSC 0
#endif

#define OPENCL_UNROLL _Pragma("unroll")

#if defined(cl_khr_expect_assume) && defined(__has_builtin)
#if __has_builtin(__builtin_assume)
#define OPENCL_ASSUME(condition) __builtin_assume(condition)
#endif
#endif
#ifndef OPENCL_ASSUME
#define OPENCL_ASSUME(condition) ((void)0)
#endif

#ifdef cl_khr_subgroups
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#elif defined(cl_intel_subgroups)
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define sub_group_shuffle intel_sub_group_shuffle
#define sub_group_shuffle_xor intel_sub_group_shuffle_xor
#define shuffle_xor_int4 intel_sub_group_shuffle_xor
#define shuffle_xor_uint2 intel_sub_group_shuffle_xor
#elif defined(cl_khr_subgroup_shuffle)
static inline int4 shuffle_xor_int4(int4 value, uint32_t mask) {
    return (int4)(sub_group_shuffle_xor(value.x, mask), sub_group_shuffle_xor(value.y, mask),
                  sub_group_shuffle_xor(value.z, mask), sub_group_shuffle_xor(value.w, mask));
}

static inline uint2 shuffle_xor_uint2(uint2 value, uint32_t mask) {
    return (uint2)(sub_group_shuffle_xor(value.x, mask), sub_group_shuffle_xor(value.y, mask));
}
#else
#error "ICL requires subgroup shuffle support"
#endif

#if defined(INTEL_IP_VERSION)

// Broadcast value from lane index (0-3) of the caller's quad.
#define DEFINE_QUAD_BROADCAST(TYPE) \
static inline __attribute__((overloadable)) TYPE quad_broadcast(TYPE value, uint32_t index) { \
    TYPE result; \
    switch (index) { \
        case 0u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 0)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        case 1u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 1)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        case 2u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 2)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        case 3u: \
            __asm__("mov (M1_NM, 16) %0(0, 0)<1> %1(0, 3)<4;4,0>\n" \
                    : "=rw"(result) : "rw"(value)); \
            break; \
        default: \
            return (TYPE)0; \
    } \
    return result; \
}

DEFINE_QUAD_BROADCAST(int16_t)
DEFINE_QUAD_BROADCAST(uint16_t)
DEFINE_QUAD_BROADCAST(int)
DEFINE_QUAD_BROADCAST(uint)
DEFINE_QUAD_BROADCAST(half)
DEFINE_QUAD_BROADCAST(float)
#undef DEFINE_QUAD_BROADCAST

#else

static inline int quad_broadcast(int value, uint32_t index) {
    const uint32_t quad_base = (uint32_t)(get_sub_group_local_id()) & ~3u;
    return sub_group_shuffle(value, quad_base | index);
}

#endif


static inline uint32_t bitfieldExtract(uint32_t bits, uint32_t offset, uint32_t count) {
#ifdef cl_khr_extended_bit_ops
    return bitfield_extract_unsigned(bits, offset, count);
#else
    return (bits >> offset) & ((1u << count) - 1u);
#endif
}

static inline float clustered_add4(float value) {
#ifdef cl_khr_subgroup_clustered_reduce
    return sub_group_clustered_reduce_add(value, 4u);
#else
    value += sub_group_shuffle_xor(value, 1u);
    return value + sub_group_shuffle_xor(value, 2u);
#endif
}

#endif