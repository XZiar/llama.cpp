#include "ggml-icl.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#include <OpenCL/cl_ext.h>
#else
#include <CL/cl.h>
#include <CL/cl_ext.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

const std::map<std::string_view, std::string_view, std::less<>> & get_kernels();

static std::string_view get_kernel_file(std::string_view name) {
    const auto & kernels = get_kernels();
    const auto kernel = kernels.find(name);
    if (kernel == kernels.end()) {
        throw std::out_of_range("ICL: kernel file not found: " + std::string(name));
    }
    return kernel->second;
}

static const char * ggml_icl_matmul_define(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_K:   return "DATA_A_IQ2_K";
        case GGML_TYPE_IQ3_K:   return "DATA_A_IQ3_K";
        case GGML_TYPE_IQ4_K:   return "DATA_A_IQ4_K";
        case GGML_TYPE_IQ5_K:   return "DATA_A_IQ5_K";
        case GGML_TYPE_IQ6_K:   return "DATA_A_IQ6_K";
        case GGML_TYPE_IQ2_KS:  return "DATA_A_IQ2_KS";
        case GGML_TYPE_IQ2_KL:  return "DATA_A_IQ2_KL";
        case GGML_TYPE_IQ3_KS:  return "DATA_A_IQ3_KS";
        case GGML_TYPE_IQ4_KS:  return "DATA_A_IQ4_KS";
        case GGML_TYPE_IQ4_KSS: return "DATA_A_IQ4_KSS";
        case GGML_TYPE_IQ5_KS:  return "DATA_A_IQ5_KS";
        case GGML_TYPE_IQ1_KT:  return "DATA_A_IQ1_KT";
        case GGML_TYPE_IQ2_KT:  return "DATA_A_IQ2_KT";
        case GGML_TYPE_IQ3_KT:  return "DATA_A_IQ3_KT";
        case GGML_TYPE_IQ4_KT:  return "DATA_A_IQ4_KT";
        default: return nullptr;
    }
}

using ggml_icl_program = std::unique_ptr<std::remove_pointer_t<cl_program>, decltype(&clReleaseProgram)>;
using ggml_icl_kernel = std::unique_ptr<std::remove_pointer_t<cl_kernel>, decltype(&clReleaseKernel)>;
using ggml_icl_mem = std::unique_ptr<std::remove_pointer_t<cl_mem>, decltype(&clReleaseMemObject)>;
using ggml_icl_event = std::unique_ptr<std::remove_pointer_t<cl_event>, decltype(&clReleaseEvent)>;
using ggml_icl_context_handle = std::shared_ptr<std::remove_pointer_t<cl_context>>;
using ggml_icl_queue_handle = std::unique_ptr<std::remove_pointer_t<cl_command_queue>, decltype(&clReleaseCommandQueue)>;

static void ggml_icl_check(cl_int status, const char * operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

static ggml_icl_event ggml_icl_check_event(cl_int status, cl_event event, const char * operation) {
    ggml_icl_event result { event, clReleaseEvent };
    ggml_icl_check(status, operation);
    return result;
}

class ggml_icl_buffer {
public:
    virtual ~ggml_icl_buffer() = default;

    virtual cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const = 0;
    virtual ggml_icl_event acquire_from_cpu(cl_command_queue) { return { nullptr, clReleaseEvent }; }
    virtual void pass_to_cpu(cl_command_queue, size_t, size_t) {}

    const size_t size;
    void * host_ptr = nullptr;

protected:
    explicit ggml_icl_buffer(size_t size) : size(size) {}
};

class ggml_icl_system_buffer final : public ggml_icl_buffer {
public:
    ggml_icl_system_buffer(void * ptr, size_t size) : ggml_icl_buffer(size) {
        host_ptr = ptr;
    }

    cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const override {
        ggml_icl_check(clSetKernelArgSVMPointer(kernel, index, static_cast<char *>(host_ptr) + offset), "clSetKernelArgSVMPointer");
        return 0;
    }
};

class ggml_icl_svm_buffer final : public ggml_icl_buffer {
public:
    ggml_icl_svm_buffer(cl_context context, cl_command_queue cleanup_queue, cl_svm_mem_flags flags, size_t size) :
        ggml_icl_buffer(size), context(context), cleanup_queue(cleanup_queue),
        fine((flags & CL_MEM_SVM_FINE_GRAIN_BUFFER) != 0) {
        host_ptr = clSVMAlloc(context, flags, size, TENSOR_ALIGNMENT);
        if (!host_ptr) {
            throw std::bad_alloc();
        }
    }

    ~ggml_icl_svm_buffer() override {
        if (mapped) {
            const cl_int status = clEnqueueSVMUnmap(cleanup_queue, host_ptr, 0, nullptr, nullptr);
            if (status != CL_SUCCESS || clFinish(cleanup_queue) != CL_SUCCESS) {
                GGML_LOG_ERROR("ICL: failed to unmap SVM buffer before release\n");
                return;
            }
        }
        clSVMFree(context, host_ptr);
    }

    cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const override {
        ggml_icl_check(clSetKernelArgSVMPointer(kernel, index, static_cast<char *>(host_ptr) + offset), "clSetKernelArgSVMPointer");
        return 0;
    }

    ggml_icl_event acquire_from_cpu(cl_command_queue queue) override {
        if (!mapped) {
            return { nullptr, clReleaseEvent };
        }
        cl_event output = nullptr;
        const cl_int status = clEnqueueSVMUnmap(queue, host_ptr, 0, nullptr, &output);
        auto event = ggml_icl_check_event(status, output, "clEnqueueSVMUnmap");
        mapped = false;
        return event;
    }

    void pass_to_cpu(cl_command_queue queue, size_t, size_t) override {
        if (!fine && !mapped) {
            ggml_icl_check(clEnqueueSVMMap(queue, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, host_ptr, size, 0, nullptr, nullptr), "clEnqueueSVMMap");
            mapped = true;
        }
    }

private:
    cl_context context;
    cl_command_queue cleanup_queue;
    bool fine;
    bool mapped = false;
};

class ggml_icl_mem_buffer final : public ggml_icl_buffer {
public:
    ggml_icl_mem_buffer(cl_context context, cl_command_queue cleanup_queue, size_t size, bool visible, void * host) :
        ggml_icl_buffer(size), cleanup_queue(cleanup_queue), owns_host(visible && !host) {
        cl_int status = CL_SUCCESS;
        memory.reset(clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, size, nullptr, &status));
        ggml_icl_check(status, "clCreateBuffer");
        if (visible) {
            host_ptr = owns_host ? ggml_aligned_malloc(size) : host;
            if (!host_ptr) {
                throw std::bad_alloc();
            }
        }
    }

    ~ggml_icl_mem_buffer() override {
        if (mapped_ptr) {
            const cl_int status = clEnqueueUnmapMemObject(cleanup_queue, memory.get(), mapped_ptr, 0, nullptr, nullptr);
            if (status != CL_SUCCESS || clFinish(cleanup_queue) != CL_SUCCESS) {
                GGML_LOG_ERROR("ICL: failed to unmap OpenCL buffer before release\n");
            }
        }
        if (owns_host) {
            ggml_aligned_free(host_ptr, size);
        }
    }

    cl_ulong bind(cl_kernel kernel, cl_uint index, size_t offset) const override {
        const cl_mem arg = memory.get();
        ggml_icl_check(clSetKernelArg(kernel, index, sizeof(arg), &arg), "clSetKernelArg(buffer)");
        return offset;
    }

    ggml_icl_event acquire_from_cpu(cl_command_queue queue) override {
        if (!host_ptr) {
            return { nullptr, clReleaseEvent };
        }
        map(queue);
        std::memcpy(mapped_ptr, host_ptr, size);
        cl_event output = nullptr;
        const cl_int status = clEnqueueUnmapMemObject(queue, memory.get(), mapped_ptr, 0, nullptr, &output);
        auto event = ggml_icl_check_event(status, output, "clEnqueueUnmapMemObject");
        mapped_ptr = nullptr;
        return event;
    }

    void pass_to_cpu(cl_command_queue queue, size_t begin, size_t end) override {
        if (!host_ptr) {
            return;
        }
        map(queue);
        if (begin < end) {
            std::memcpy(static_cast<char *>(host_ptr) + begin, static_cast<const char *>(mapped_ptr) + begin, end - begin);
        }
    }

private:
    void map(cl_command_queue queue) {
        if (!mapped_ptr) {
            cl_int status = CL_SUCCESS;
            void * ptr = clEnqueueMapBuffer(queue, memory.get(), CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
                    0, size, 0, nullptr, nullptr, &status);
            ggml_icl_check(status, "clEnqueueMapBuffer");
            mapped_ptr = ptr;
        }
    }

    cl_command_queue cleanup_queue;
    ggml_icl_mem memory { nullptr, clReleaseMemObject };
    const bool owns_host;
    void * mapped_ptr = nullptr;
};

static std::unique_ptr<ggml_icl_buffer> ggml_icl_make_buffer(cl_context context, cl_command_queue cleanup_queue,
        cl_svm_mem_flags svm_flags, size_t size, bool visible, void * host = nullptr, bool system = false) {
    if (host && system) {
        return std::make_unique<ggml_icl_system_buffer>(host, size);
    }
    if (!host && svm_flags) {
        try {
            return std::make_unique<ggml_icl_svm_buffer>(context, cleanup_queue, svm_flags, size);
        } catch (const std::bad_alloc &) {
            if (visible) {
                GGML_LOG_WARN("ICL: SVM allocation failed, falling back to a host-backed OpenCL buffer\n");
            }
        }
    }
    return std::make_unique<ggml_icl_mem_buffer>(context, cleanup_queue, size, visible, host);
}

static constexpr cl_uint GGML_ICL_BIAS0 = 0x1;
static constexpr cl_uint GGML_ICL_BIAS1 = 0x2;
static constexpr cl_uint GGML_ICL_SCALE0 = 0x4;
static constexpr cl_uint GGML_ICL_SCALE1 = 0x8;

struct ggml_icl_graph_memory;

struct ggml_icl_task {
    virtual ~ggml_icl_task() = default;
    virtual void prepare(ggml_icl_graph_memory & memory) = 0;
    virtual void submit(ggml_icl_graph_memory & memory) = 0;

    const char * const name;
    const ggml_tensor * output;
    std::multimap<std::string_view, const ggml_icl_task *> dependencies;
    ggml_icl_event first_evt { nullptr, clReleaseEvent };
    ggml_icl_event evt { nullptr, clReleaseEvent };

protected:
    ggml_icl_task(const char * name, const ggml_tensor * output) : name(name), output(output) {}
    explicit ggml_icl_task(const ggml_tensor * output) : ggml_icl_task(ggml_op_name(output->op), output) {}
};

struct ggml_icl_quantize_task final : ggml_icl_task {
    const ggml_tensor * input;
    std::unique_ptr<ggml_icl_buffer> packed;

    explicit ggml_icl_quantize_task(const ggml_tensor * input) : ggml_icl_task("quantize_q8_1_x4", nullptr), input(input) {}
    void allocate_packed(ggml_icl_graph_memory & memory);
    void prepare(ggml_icl_graph_memory & memory) override;
    void submit(ggml_icl_graph_memory & memory) override;
};

struct ggml_icl_mulmat_task final : ggml_icl_task {
    const ggml_tensor * mat;
    const ggml_icl_quantize_task & quantized;
    std::array<const ggml_tensor *, 2> fuse {};
    cl_uint fusion_flags = 0;

    ggml_icl_mulmat_task(const ggml_tensor * mat, const ggml_icl_quantize_task & quantized, const ggml_icl_task & producer) :
        ggml_icl_task(mat), mat(mat), quantized(quantized) {
        dependencies.emplace("input", &producer);
    }
    void prepare(ggml_icl_graph_memory & memory) override;
    void submit(ggml_icl_graph_memory & memory) override;
};

struct ggml_icl_binary_task final : ggml_icl_task {
    explicit ggml_icl_binary_task(const ggml_tensor * output) : ggml_icl_task(output) {}
    void prepare(ggml_icl_graph_memory & memory) override;
    void submit(ggml_icl_graph_memory & memory) override;
};

struct ggml_icl_glu_task final : ggml_icl_task {
    const ggml_tensor * gate;
    const ggml_tensor * up;
    ggml_glu_op activation;
    bool swapped;
    float alpha;
    float limit;
    std::unique_ptr<ggml_icl_quantize_task> quantized;

    explicit ggml_icl_glu_task(const ggml_tensor * output) :
        ggml_icl_task(output), gate(output->src[0]), up(output->src[1]), activation(ggml_get_glu_op(output)),
        swapped(!up && ggml_get_op_params_i32(output, 1) != 0),
        alpha(ggml_get_op_params_f32(output, 2)), limit(ggml_get_op_params_f32(output, 3)) {}
    void prepare(ggml_icl_graph_memory & memory) override;
    void submit(ggml_icl_graph_memory & memory) override;
};

struct ggml_icl_clamp_task final : ggml_icl_task {
    explicit ggml_icl_clamp_task(const ggml_tensor * output) : ggml_icl_task(output) {}
    void prepare(ggml_icl_graph_memory & memory) override;
    void submit(ggml_icl_graph_memory & memory) override;
};

using ggml_icl_tasks = std::vector<std::unique_ptr<ggml_icl_task>>;

template<typename Task, typename... Args>
static Task & ggml_icl_add_task(ggml_icl_tasks & tasks, Args &&... args) {
    auto task = std::make_unique<Task>(std::forward<Args>(args)...);
    auto & result = *task;
    tasks.push_back(std::move(task));
    return result;
}

static constexpr size_t ggml_icl_q8_1_x4_values = 4 * QK8_1;

static std::string ggml_icl_build_log(cl_program program, cl_device_id device) {
    size_t size = 0;
    if (!program || clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size) != CL_SUCCESS || size <= 1) {
        return {};
    }
    std::string log(size, '\0');
    if (clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n' || log.back() == '\r')) {
        log.pop_back();
    }
    return log;
}

static void ggml_icl_log_kernel_info(cl_kernel kernel, cl_device_id device) {
    const auto memory_size = [&](cl_kernel_work_group_info param) -> std::string {
        cl_ulong size = 0;
        if (clGetKernelWorkGroupInfo(kernel, device, param, sizeof(size), &size, nullptr) == CL_SUCCESS) {
            return std::to_string(size) + " B";
        }
        return "unavailable";
    };
    const auto local = memory_size(CL_KERNEL_LOCAL_MEM_SIZE);
    const auto private_mem = memory_size(CL_KERNEL_PRIVATE_MEM_SIZE);
#ifdef CL_KERNEL_SPILL_MEM_SIZE_INTEL
    const auto spill = memory_size(CL_KERNEL_SPILL_MEM_SIZE_INTEL);
#else
    const std::string spill = "unavailable";
#endif
    GGML_LOG_INFO("ICL: kernel memory: local=%s, private/work-item=%s, Intel spill/work-item=%s\n",
                  local.c_str(), private_mem.c_str(), spill.c_str());
}

struct ggml_icl_context {
    ggml_icl_context_handle context;
    ggml_icl_queue_handle queue { nullptr, clReleaseCommandQueue };
    cl_device_id device = nullptr;
    std::optional<cl_uint> ip_version;
    ggml_backend_dev_t backend_device = nullptr;
    bool svm_fine_grain_system = false;
    cl_svm_mem_flags svm_alloc_flags = 0;
    std::mutex * ownership_mutex = nullptr;
    bool profile = false;
    const char * opencl_c_std = nullptr;
    std::map<std::pair<std::string, std::string>, ggml_icl_program> programs;

    ggml_icl_program make_source(std::string_view source) const {
        const char * text = source.data();
        const size_t size = source.size();
        cl_int status = CL_SUCCESS;
        ggml_icl_program program { clCreateProgramWithSource(context.get(), 1, &text, &size, &status), clReleaseProgram };
        if (status != CL_SUCCESS || !program) {
            throw std::runtime_error("clCreateProgramWithSource failed: " + std::to_string(status));
        }
        return program;
    }

    cl_program get_program(const std::string & file, const std::string & options, bool & compiled) {
        std::string build_options = std::string("-cl-std=") + opencl_c_std;
        if (!options.empty()) {
            build_options += " " + options;
        }
        if (ip_version) {
            build_options += " -D INTEL_IP_VERSION=" + std::to_string(*ip_version);
        }
        const auto key = std::make_pair(file, build_options);
        const auto cached = programs.find(key);
        compiled = cached == programs.end();
        if (!compiled) {
            return cached->second.get();
        }

        const auto source = make_source(get_kernel_file(file));
        std::vector<ggml_icl_program> headers;
        std::vector<cl_program> header_ids;
        std::vector<const char *> header_names;
        for (const auto & entry : get_kernels()) {
            if (entry.first != file) {
                headers.push_back(make_source(entry.second));
                header_ids.push_back(headers.back().get());
                header_names.push_back(entry.first.data());
            }
        }

        cl_program object = source.get();
        cl_int status = clCompileProgram(object, 1, &device, build_options.c_str(), (cl_uint) headers.size(),
                header_ids.empty() ? nullptr : header_ids.data(), header_names.empty() ? nullptr : header_names.data(), nullptr, nullptr);
        const auto compile_log = ggml_icl_build_log(object, device);
        if (status != CL_SUCCESS) {
            throw std::runtime_error("clCompileProgram failed: " + std::to_string(status) + "\n" + compile_log);
        }

        ggml_icl_program linked {
            clLinkProgram(context.get(), 1, &device, nullptr, 1, &object, nullptr, nullptr, &status), clReleaseProgram,
        };
        const auto link_log = ggml_icl_build_log(linked.get(), device);
        if (status != CL_SUCCESS || !linked) {
            throw std::runtime_error("clLinkProgram failed: " + std::to_string(status) + "\n" + link_log);
        }
        GGML_LOG_INFO("ICL: compiled %s (%s)\n", file.c_str(), build_options.c_str());
        if (!compile_log.empty()) {
            GGML_LOG_INFO("ICL: compiler log:\n%s\n", compile_log.c_str());
        }
        if (!link_log.empty()) {
            GGML_LOG_INFO("ICL: linker log:\n%s\n", link_log.c_str());
        }
        return programs.emplace(key, std::move(linked)).first->second.get();
    }
};

static const char * ggml_icl_input_options(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return "-D INPUT_TYPE=fp32";
        case GGML_TYPE_F16:  return "-D INPUT_TYPE=fp16";
        case GGML_TYPE_BF16: return "-D INPUT_TYPE=bf16";
        default: return nullptr;
    }
}

static bool ggml_icl_matmul_supported(const ggml_tensor * op) {
    if (!op || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }

    const ggml_tensor * weights = op->src[0];
    const ggml_tensor * input = op->src[1];
    if (!weights || !input || !ggml_icl_matmul_define(weights->type) ||
            !ggml_icl_input_options(input->type) || op->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t input_size = ggml_element_size(input);
    if (ggml_is_empty(weights) || ggml_is_empty(input) || ggml_is_empty(op) ||
            !ggml_is_contiguous(weights) || input->nb[0] != input_size || !ggml_is_contiguous(op) ||
            input->view_offs % input_size != 0 || input->nb[1] % input_size != 0 ||
            input->nb[2] % input_size != 0 || input->nb[3] % input_size != 0 ||
            input->ne[0] % ggml_icl_q8_1_x4_values != 0 ||
            weights->ne[0] != input->ne[0] || op->ne[0] != weights->ne[1]) {
        return false;
    }

    const auto * traits = ggml_get_type_traits(weights->type);
    constexpr int64_t index_limit = std::numeric_limits<cl_uint>::max() - 1024;
    if (weights->ne[0] % traits->blck_size != 0 || weights->ne[1] % 4 != 0 ||
            ggml_nelements(weights) > index_limit || ggml_nbytes(weights) > size_t(index_limit) ||
            ggml_nelements(input) > index_limit || ggml_nelements(op) > index_limit ||
            (traits->nrows_interleaved > 1 && weights->ne[1] % traits->nrows_interleaved != 0)) {
        return false;
    }

    const ggml_tensor * scale = op->src[op->op == GGML_OP_MUL_MAT_ID ? 3 : 2];
    if (scale && (scale->type != GGML_TYPE_F32 || ggml_is_empty(scale) ||
            scale->nb[0] % sizeof(float) != 0 || scale->nb[1] % sizeof(float) != 0 ||
            scale->nb[0] / sizeof(float) > size_t(index_limit) || scale->nb[1] / sizeof(float) > size_t(index_limit) ||
            ggml_nbytes(scale) / sizeof(float) > size_t(index_limit))) {
        return false;
    }

    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        return ids && ids->type == GGML_TYPE_I32 && ggml_is_contiguous_to_1(ids) &&
             ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0 &&
             ids->nb[1] / sizeof(int32_t) <= size_t(index_limit) && ggml_nbytes(ids) / sizeof(int32_t) <= size_t(index_limit) &&
               weights->ne[3] == 1 && input->ne[3] == 1 && op->ne[3] == 1 &&
               ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[1] == input->ne[2] &&
               ids->ne[0] % input->ne[1] == 0 && op->ne[1] == ids->ne[0] && op->ne[2] == ids->ne[1];
    }

    return input->ne[2] % weights->ne[2] == 0 && input->ne[3] % weights->ne[3] == 0 &&
           op->ne[1] == input->ne[1] && op->ne[2] == input->ne[2] && op->ne[3] == input->ne[3];
}

static bool ggml_icl_elementwise_rows(const ggml_tensor * tensor, ggml_type type) {
    if (!tensor || tensor->type != type || ggml_is_empty(tensor) || !ggml_icl_input_options(type)) {
        return false;
    }
    const size_t size = ggml_element_size(tensor);
    return tensor->nb[0] == size && tensor->view_offs % size == 0 &&
           tensor->nb[1] % size == 0 && tensor->nb[2] % size == 0 && tensor->nb[3] % size == 0 &&
           tensor->ne[1] <= std::numeric_limits<cl_uint>::max() && tensor->ne[2] <= std::numeric_limits<cl_uint>::max();
}

static bool ggml_icl_glu_supported(const ggml_tensor * op) {
    const ggml_tensor * gate = op->src[0];
    const ggml_tensor * up = op->src[1];
    if (!ggml_icl_elementwise_rows(op, op->type) || !ggml_icl_elementwise_rows(gate, op->type)) {
        return false;
    }
    const auto activation = ggml_get_glu_op(op);
    if (static_cast<unsigned>(activation) >= GGML_GLU_OP_COUNT ||
            ((activation == GGML_GLU_OP_SWIGLU_OAI || activation == GGML_GLU_OP_SWIGLU_CLAMP) &&
             !(ggml_get_op_params_f32(op, 3) >= 0.0f))) {
        return false;
    }
    if (up) {
        return ggml_icl_elementwise_rows(up, op->type) && ggml_are_same_shape(op, gate) && ggml_are_same_shape(op, up);
    }
    return op->ne[0] == gate->ne[0]/2 && op->ne[1] == gate->ne[1] &&
           op->ne[2] == gate->ne[2] && op->ne[3] == gate->ne[3];
}

static bool ggml_icl_clamp_supported(const ggml_tensor * op) {
    return ggml_icl_elementwise_rows(op, op->type) && ggml_icl_elementwise_rows(op->src[0], op->type) && ggml_are_same_shape(op, op->src[0]) &&
           ggml_get_op_params_f32(op, 0) <= ggml_get_op_params_f32(op, 1);
}

static bool ggml_icl_binary_supported(const ggml_tensor * op) {
    const ggml_tensor * lhs = op->src[0];
    const ggml_tensor * rhs = op->src[1];
        if (!ggml_icl_elementwise_rows(op, op->type) || !ggml_icl_elementwise_rows(lhs, op->type) ||
            !ggml_icl_elementwise_rows(rhs, op->type) || !ggml_are_same_shape(op, lhs)) {
        return false;
    }
    if (op->op == GGML_OP_ADD_ID) {
        const ggml_tensor * ids = op->src[2];
        return ids && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
               ids->view_offs % sizeof(int32_t) == 0 && ids->nb[1] % sizeof(int32_t) == 0 &&
               ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] && ids->ne[2] == 1 && ids->ne[3] == 1 &&
               rhs->ne[0] == op->ne[0];
    }
    return (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) && ggml_can_repeat(rhs, op);
}

static bool ggml_icl_overlaps(const ggml_tensor * lhs, const ggml_tensor * rhs) {
    const auto left = reinterpret_cast<uintptr_t>(lhs->data);
    const auto right = reinterpret_cast<uintptr_t>(rhs->data);
    return left <= right ? right - left < ggml_nbytes(lhs) : left - right < ggml_nbytes(rhs);
}

static void ggml_icl_fuse_mulmat(const ggml_cgraph * graph, int & index, ggml_icl_mulmat_task & task) {
    const ggml_tensor * mat = task.mat;
    const bool by_id = mat->op == GGML_OP_MUL_MAT_ID;
    if (mat->src[by_id ? 3 : 2]) {
        return;
    }

    for (size_t slot = 0; slot < task.fuse.size() && index + 1 < graph->n_nodes; ++slot) {
        const ggml_tensor * prev = task.output;
        const ggml_tensor * next = graph->nodes[index + 1];
        if ((next->op != GGML_OP_ADD && next->op != GGML_OP_ADD_ID && next->op != GGML_OP_MUL) ||
                !ggml_can_fuse(graph, index, { prev->op, next->op }) ||
                !ggml_icl_binary_supported(next) || !ggml_is_contiguous(next)) {
            break;
        }

        const ggml_tensor * rhs = next->src[next->src[0] == prev ? 1 : 0];
        cl_uint flag;
        if (!by_id && next->op == GGML_OP_ADD && ggml_are_same_stride(prev, rhs) && ggml_are_same_shape(prev, rhs)) {
            flag = slot == 0 ? GGML_ICL_BIAS0 : GGML_ICL_BIAS1;
        } else if (by_id && slot == 0 && next->op == GGML_OP_ADD_ID && next->src[0] == prev &&
                next->src[2] == mat->src[2] && ggml_is_contiguous(rhs) && rhs->ne[1] >= mat->src[0]->ne[2]) {
            flag = GGML_ICL_BIAS0;
        } else if (by_id && next->op == GGML_OP_MUL && next->src[0] == prev &&
                (slot == 0 || task.fusion_flags == GGML_ICL_BIAS0) && ggml_is_contiguous(rhs) &&
                rhs->ne[0] == 1 && rhs->ne[1] == next->ne[1] && rhs->ne[2] == 1 && rhs->ne[3] == 1) {
            flag = slot == 0 ? GGML_ICL_SCALE0 : GGML_ICL_SCALE1;
        } else {
            break;
        }

        if (ggml_icl_overlaps(next, mat->src[0]) || (by_id && ggml_icl_overlaps(next, mat->src[2])) ||
                ggml_icl_overlaps(next, rhs) || (slot != 0 && ggml_icl_overlaps(next, task.fuse[0]))) {
            break;
        }
        task.fuse[slot] = rhs;
        task.fusion_flags |= flag;
        task.output = next;
        ++index;
    }
}

static bool ggml_icl_is_metadata_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

static const ggml_tensor * ggml_icl_storage(const ggml_tensor * tensor) {
    while (tensor->view_src) {
        tensor = tensor->view_src;
    }
    return tensor;
}

static ggml_backend_buffer_t ggml_icl_storage_buffer(const ggml_tensor * tensor, const ggml_tensor * root) {
    return root->buffer ? root->buffer : tensor->buffer;
}

static void ggml_icl_build_tasks(const ggml_cgraph * graph, ggml_icl_tasks & tasks) {
    struct quantized_input {
        size_t version = 0;
        const ggml_icl_quantize_task * task = nullptr;
    };
    struct access {
        size_t version = 0;
        const ggml_icl_task * writer = nullptr;
        std::set<const ggml_icl_task *> readers;
    };
    struct tensor_producer {
        int node_index;
        ggml_icl_task * task;
    };
    std::map<uintptr_t, access> ranges;
    std::map<const ggml_tensor *, quantized_input> quantized;
    std::map<const ggml_tensor *, tensor_producer> producers;
    const auto ensure_access_boundary = [&](uintptr_t address) {
        const auto next = ranges.lower_bound(address);
        if (next != ranges.end() && next->first == address) {
            return next;
        }
        return ranges.emplace_hint(next, address, next == ranges.begin() ? access{} : std::prev(next)->second);
    };
    const auto get_tensor_access_range = [&](const ggml_tensor * tensor) {
        const auto begin = reinterpret_cast<uintptr_t>(tensor->data);
        const size_t bytes = ggml_nbytes(tensor);
        if (!begin || bytes > std::numeric_limits<uintptr_t>::max() - begin) {
            throw std::runtime_error("invalid tensor address range");
        }
        const auto first = ensure_access_boundary(begin);
        return std::make_pair(first, ensure_access_boundary(begin + bytes));
    };
    const auto link = [&](ggml_icl_task & task, std::string_view name, const ggml_tensor * tensor, bool write = false) {
        if (!tensor) {
            return;
        }
        const auto [first, last] = get_tensor_access_range(tensor);
        std::set<const ggml_icl_task *> dependencies;
        for (auto it = first; it != last; ++it) {
            auto & range = it->second;
            if (range.writer) {
                dependencies.insert(range.writer);
            }
            if (write) {
                dependencies.insert(range.readers.begin(), range.readers.end());
                range = { tasks.size(), &task, {} };
            } else {
                range.readers.insert(&task);
            }
        }
        dependencies.erase(&task);
        for (const auto * dependency : dependencies) {
            task.dependencies.emplace(name, dependency);
        }
    };

    const auto create_quantize_task = [&](const ggml_tensor * input) -> std::pair<const ggml_icl_quantize_task &, const ggml_icl_task &> {
        const auto producer = producers.find(input);
        if (producer != producers.end() && ggml_node_has_n_uses(graph, producer->second.node_index, 1)) {
            if (input->op == GGML_OP_GLU) {
                auto & glu = static_cast<ggml_icl_glu_task &>(*producer->second.task);
                glu.quantized = std::make_unique<ggml_icl_quantize_task>(input);
                glu.output = nullptr;
                return { *glu.quantized, glu };
            }
        }

        const auto [first, last] = get_tensor_access_range(input);
        size_t version = 0;
        for (auto it = first; it != last; ++it) {
            version = std::max(version, it->second.version);
        }
        auto & packed = quantized[input];
        if (!packed.task || packed.version != version) {
            auto & quantize = ggml_icl_add_task<ggml_icl_quantize_task>(tasks, input);
            link(quantize, "input", input);
            packed = { version, &quantize };
        }
        return { *packed.task, *packed.task };
    };

    for (int index = 0; index < graph->n_nodes; ++index) {
        const ggml_tensor * node = graph->nodes[index];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_icl_is_metadata_op(node->op) || ggml_is_empty(node)) {
            continue;
        }

        if (ggml_icl_matmul_supported(node)) {
            const bool by_id = node->op == GGML_OP_MUL_MAT_ID;
            const auto [packed, producer] = create_quantize_task(node->src[1]);
            auto & task = ggml_icl_add_task<ggml_icl_mulmat_task>(tasks, node, packed, producer);
            ggml_icl_fuse_mulmat(graph, index, task);
            link(task, "weights", node->src[0]);
            link(task, "scale", node->src[by_id ? 3 : 2]);
            link(task, "fuse0", task.fuse[0]);
            link(task, "fuse1", task.fuse[1]);
            if (by_id) {
                link(task, "ids", node->src[2]);
            }
        } else if (ggml_icl_binary_supported(node)) {
            auto & task = ggml_icl_add_task<ggml_icl_binary_task>(tasks, node);
            link(task, "lhs", node->src[0]);
            link(task, "rhs", node->src[1]);
            if (node->op == GGML_OP_ADD_ID) {
                link(task, "ids", node->src[2]);
            }
        } else if (node->op == GGML_OP_GLU && ggml_icl_glu_supported(node)) {
            auto & task = ggml_icl_add_task<ggml_icl_glu_task>(tasks, node);
            link(task, "gate", task.gate);
            link(task, "up", task.up);
        } else if (node->op == GGML_OP_CLAMP && ggml_icl_clamp_supported(node)) {
            link(ggml_icl_add_task<ggml_icl_clamp_task>(tasks, node), "input", node->src[0]);
        } else {
            throw std::runtime_error(std::string("unsupported operation ") + ggml_op_name(node->op));
        }
        auto & task = *tasks.back();
        link(task, "output", task.output, true);
        producers.emplace(task.output, tensor_producer{ index, &task });
    }
}

struct ggml_icl_mulmat_params {
    cl_uint ncols;
    cl_uint stride_a;
    cl_uint stride_b;
    cl_uint stride_d;
    cl_uint batch_stride_a;
    cl_uint batch_stride_b;
    cl_uint batch_stride_d;
    cl_uint fusion_flags;
    cl_uint scale_stride;
    cl_uint scale_expert_stride;
};

struct ggml_icl_buffer_arg {
    ggml_icl_buffer * buffer = nullptr;
    size_t offset = 0;
    cl_event ready = nullptr;
};

struct ggml_icl_graph_memory {
    struct access {
        bool persistent = false;
        size_t write_begin = std::numeric_limits<size_t>::max();
        size_t write_end = 0;
        ggml_icl_event ready { nullptr, clReleaseEvent };
    };

    ggml_icl_context & ctx;
    std::map<void *, std::unique_ptr<ggml_icl_buffer>> borrowed;
    std::map<ggml_icl_buffer *, access> acquired;
    std::set<ggml_backend_buffer_t> writable_buffers;

    explicit ggml_icl_graph_memory(ggml_icl_context & ctx) : ctx(ctx) {}

    void mark_output(const ggml_tensor * tensor) {
        if (const auto buffer = ggml_icl_storage_buffer(tensor, ggml_icl_storage(tensor))) {
            writable_buffers.insert(buffer);
        }
    }

    void prepare_binding(const ggml_tensor * tensor, bool write = false) {
        if (!tensor) {
            return;
        }
        auto [it, first_binding] = bindings.try_emplace(tensor);
        auto & binding = it->second;
        if (first_binding) {
            binding = acquire_tensor(tensor);
        }
        if (write) {
            auto & usage = acquired.at(binding.buffer);
            usage.write_begin = std::min(usage.write_begin, binding.offset);
            usage.write_end = std::max(usage.write_end, binding.offset + ggml_nbytes(tensor));
        }
    }

    ggml_icl_buffer_arg get_binding(const ggml_tensor * tensor) const {
        return tensor ? bindings.at(tensor) : ggml_icl_buffer_arg{};
    }

    void pass_to_cpu() const {
        for (const auto & entry : acquired) {
            const auto & access = entry.second;
            if (access.persistent || access.write_begin < access.write_end) {
                entry.first->pass_to_cpu(ctx.queue.get(), access.write_begin, access.write_end);
            }
        }
    }

private:
    std::map<const ggml_tensor *, ggml_icl_buffer_arg> bindings;

    ggml_icl_buffer_arg acquire_tensor(const ggml_tensor * tensor);
};

struct ggml_icl_dispatch {
    ggml_icl_graph_memory & memory;
    ggml_icl_task & task;
    ggml_icl_kernel kernel { nullptr, clReleaseKernel };
    std::vector<cl_event> waits;

    ggml_icl_dispatch(ggml_icl_graph_memory & memory, ggml_icl_task & task, const char * file, const char * name,
                      const std::string & options = {}) :
        memory(memory), task(task) {
        auto & ctx = memory.ctx;
        bool compiled = false;
        const cl_program program = ctx.get_program(file, options, compiled);
        cl_int status = CL_SUCCESS;
        kernel.reset(clCreateKernel(program, name, &status));
        ggml_icl_check(status, "clCreateKernel");
        if (compiled) {
            ggml_icl_log_kernel_info(kernel.get(), ctx.device);
        }
        for (const auto & dep : task.dependencies) {
            GGML_ASSERT(dep.second->evt);
            wait_for(dep.second->evt.get());
        }
    }

    void wait_for(cl_event event) {
        if (event && std::find(waits.begin(), waits.end(), event) == waits.end()) {
            waits.push_back(event);
        }
    }

    template<typename T>
    void arg(cl_uint index, const T & value) const {
        ggml_icl_check(clSetKernelArg(kernel.get(), index, sizeof(value), &value), "clSetKernelArg");
    }

    cl_ulong buffer(cl_uint index, const ggml_icl_buffer_arg & value) {
        if (value.buffer) {
            wait_for(value.ready);
            return value.buffer->bind(kernel.get(), index, value.offset);
        }
        arg(index, cl_mem{});
        return 0;
    }

    cl_ulong buffer(cl_uint index, const ggml_tensor * tensor) {
        return buffer(index, memory.get_binding(tensor));
    }

    void enqueue(cl_uint dimensions, const size_t * global, const size_t * local = nullptr) {
        if (task.evt) {
            waits.assign(1, task.evt.get());
        }
        cl_event output = nullptr;
        auto & ctx = memory.ctx;
        const cl_int status = clEnqueueNDRangeKernel(ctx.queue.get(), kernel.get(), dimensions, nullptr, global, local,
                static_cast<cl_uint>(waits.size()), waits.empty() ? nullptr : waits.data(), &output);
        auto event = ggml_icl_check_event(status, output, "clEnqueueNDRangeKernel");
        if (ctx.profile && !task.first_evt) {
            task.first_evt = std::move(task.evt);
        }
        task.evt = std::move(event);
    }
};

static void ggml_icl_profile_graph(const ggml_icl_tasks & tasks) {
    cl_ulong queued = std::numeric_limits<cl_ulong>::max();
    cl_ulong start = queued;
    cl_ulong end = 0;
    for (const auto & entry : tasks) {
        const auto & task = *entry;
        const cl_event first = task.first_evt ? task.first_evt.get() : task.evt.get();
        cl_ulong task_queued = 0, task_start = 0, task_end = 0;
        if (clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_QUEUED, sizeof(task_queued), &task_queued, nullptr) != CL_SUCCESS ||
            clGetEventProfilingInfo(first, CL_PROFILING_COMMAND_START, sizeof(task_start), &task_start, nullptr) != CL_SUCCESS ||
            clGetEventProfilingInfo(task.evt.get(), CL_PROFILING_COMMAND_END, sizeof(task_end), &task_end, nullptr) != CL_SUCCESS) {
            GGML_LOG_WARN("ICL: graph event profiling unavailable\n");
            return;
        }
        queued = std::min(queued, task_queued);
        start = std::min(start, task_start);
        end = std::max(end, task_end);
    }
    if (end >= start && start >= queued) {
        GGML_LOG_INFO("ICL: graph (%zu tasks): queued-to-start=%.3f us, start-to-end=%.3f us\n",
                tasks.size(), (start - queued)/1000.0, (end - start)/1000.0);
    } else {
        GGML_LOG_WARN("ICL: graph event profiling unavailable\n");
    }
}

static cl_ulong ggml_icl_element_offset(const ggml_tensor * tensor, cl_ulong offset) {
    const size_t size = ggml_element_size(tensor);
    if (reinterpret_cast<uintptr_t>(tensor->data) % size != 0 || offset % size != 0) {
        throw std::runtime_error("unaligned elementwise tensor");
    }
    return offset / size;
}

static std::array<cl_ulong, 4> ggml_icl_elementwise_layout(const ggml_tensor * tensor, cl_ulong offset) {
    const size_t size = ggml_element_size(tensor);
    return { ggml_icl_element_offset(tensor, offset), tensor->nb[1] / size, tensor->nb[2] / size, tensor->nb[3] / size };
}

void ggml_icl_quantize_task::allocate_packed(ggml_icl_graph_memory & memory) {
    const size_t blocks_per_row = input->ne[0] / ggml_icl_q8_1_x4_values;
    const size_t rows = ggml_nrows(input);
    auto & ctx = memory.ctx;
    packed = ggml_icl_make_buffer(ctx.context.get(), ctx.queue.get(), ctx.svm_alloc_flags,
        rows * blocks_per_row * sizeof(block_q8_1_x4), false);
}

void ggml_icl_quantize_task::prepare(ggml_icl_graph_memory & memory) {
    allocate_packed(memory);
    memory.prepare_binding(input);
}

void ggml_icl_quantize_task::submit(ggml_icl_graph_memory & memory) {
    ggml_icl_dispatch dispatch(memory, *this, "quantize_q8_1_x4.cl", "quantize_q8_1_x4",
                               ggml_icl_input_options(input->type));
    const auto offset = dispatch.buffer(0, input);
    dispatch.buffer(1, { packed.get(), 0 });
    const size_t input_size = ggml_element_size(input);
    GGML_ASSERT(offset % input_size == 0);
    dispatch.arg(2, std::array<cl_ulong, 4>{ offset / input_size, input->nb[1] / input_size,
                                           input->nb[2] / input_size, input->nb[3] / input_size });
    dispatch.arg(3, static_cast<cl_uint>(input->ne[1]));
    dispatch.arg(4, static_cast<cl_uint>(input->ne[2]));
    const size_t local[] = { 16, 1 };
    const size_t global[] = { size_t(input->ne[0]) / ggml_icl_q8_1_x4_values * local[0], size_t(ggml_nrows(input)) };
    dispatch.enqueue(2, global, local);
}

void ggml_icl_mulmat_task::prepare(ggml_icl_graph_memory & memory) {
    const bool by_id = mat->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = mat->src[by_id ? 3 : 2];
    memory.prepare_binding(mat->src[0]);
    memory.prepare_binding(output, true);
    memory.prepare_binding(scale ? scale : fuse[0]);
    memory.prepare_binding(fuse[1]);
    memory.prepare_binding(by_id ? mat->src[2] : nullptr);
}

void ggml_icl_mulmat_task::submit(ggml_icl_graph_memory & memory) {
    const ggml_tensor * dst = output;
    constexpr size_t block_size = 64;
    constexpr size_t rows_per_group = 4;
    const bool by_id = mat->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * weights = mat->src[0];
    const ggml_tensor * input = mat->src[1];
    const ggml_tensor * ids = by_id ? mat->src[2] : nullptr;
    const ggml_tensor * scale = mat->src[by_id ? 3 : 2];
    const auto ncols = static_cast<cl_uint>(weights->ne[0]);
    const auto nrows = static_cast<cl_uint>(weights->ne[1]);
    const auto ne11 = static_cast<cl_uint>(input->ne[1]);
    const auto ne12 = static_cast<cl_uint>(input->ne[2]);
    const auto ne02 = static_cast<cl_uint>(weights->ne[2]);

    cl_uint cols_per_group = 1;
    if (!by_id) {
        for (cl_uint cols = 4; cols > 1; --cols) {
            if (ne11 % cols == 0) {
                cols_per_group = cols;
                break;
            }
        }
    }
    std::string options = "-D BLOCK_SIZE=" + std::to_string(block_size) +
                          " -D NUM_ROWS=" + std::to_string(rows_per_group) + " -D NUM_COLS=" + std::to_string(cols_per_group) + " -D " +
                          ggml_icl_matmul_define(weights->type);
    if (by_id) {
        options += " -D MUL_MAT_ID=1";
    }
    const char * sgrow_ver = std::getenv("sgrowver");
    if (sgrow_ver && std::string_view(sgrow_ver) == "noasm") {
        sgrow_ver = nullptr;
        options += " -D SGROW_NOASM=1";
    }
    const std::string kernel_file = std::string("mul_mat_vec_sgrow") + (sgrow_ver ? sgrow_ver : "") + "_iqk.cl";
    ggml_icl_dispatch dispatch(memory, *this, kernel_file.c_str(), "mul_mat_vec_sgrow_iqk", options);

    const bool row_metadata = ggml_get_type_traits(weights->type)->row_meta_size != 0;
    ggml_icl_mulmat_params params = {
        ncols, row_metadata ? static_cast<cl_uint>(weights->nb[1]) : ncols, ncols, nrows,
        row_metadata ? static_cast<cl_uint>(weights->nb[2]) : ncols * nrows,
        ncols * ne11, nrows * static_cast<cl_uint>(dst->ne[1]), fusion_flags, 0, 0,
    };
    if (scale) {
        constexpr cl_uint weight_scale = 0x10;
        constexpr cl_uint weight_scale_vec = 0x20;
        constexpr cl_uint weight_scale_2d = 0x40;
        const bool per_channel_expert = by_id && scale->ne[0] == nrows && scale->ne[1] == ne02;
        const bool per_channel_or_expert = ggml_nelements(scale) == (by_id ? ne02 : nrows);
        params.fusion_flags = weight_scale | (per_channel_expert ? weight_scale_2d :
                                             per_channel_or_expert ? weight_scale_vec : 0);
        params.scale_stride = static_cast<cl_uint>(scale->nb[0] / sizeof(float));
        params.scale_expert_stride = static_cast<cl_uint>(scale->nb[1] / sizeof(float));
    }

    const auto weights_offset = dispatch.buffer(0, weights);
    dispatch.buffer(1, { quantized.packed.get(), 0 });
    const auto output_offset = dispatch.buffer(2, dst);
    const auto fuse0_offset = dispatch.buffer(3, scale ? scale : fuse[0]);
    const auto fuse1_offset = dispatch.buffer(4, fuse[1]);
    const auto ids_offset = by_id ? dispatch.buffer(5, ids) : 0;
    const cl_uint params_index = by_id ? 6 : 5;
    const cl_ulong offsets[] = { weights_offset, output_offset, fuse0_offset, fuse1_offset, ids_offset };
    dispatch.arg(params_index + 1, offsets);

    const size_t local[] = { block_size, 1, 1 };
    const size_t global[] = { nrows / rows_per_group * block_size, by_id ? size_t(ids->ne[0]) : size_t(ggml_nrows(input)) / cols_per_group, 1 };
    if (by_id) {
        struct {
            ggml_icl_mulmat_params common;
            cl_uint num_experts, ne11, expert_i1, nbi1;
        } kernel_params { params, ne02, ne11, 0, static_cast<cl_uint>(ids->nb[1] / sizeof(int32_t)) };
        for (; kernel_params.expert_i1 < ne12; ++kernel_params.expert_i1) {
            dispatch.arg(params_index, kernel_params);
            dispatch.enqueue(3, global, local);
        }
    } else {
        const struct {
            ggml_icl_mulmat_params common;
            cl_uint ne11, ne02, ne12, broadcast2, broadcast3;
        } kernel_params { params, ne11, ne02, ne12, ne12 / ne02, static_cast<cl_uint>(input->ne[3] / weights->ne[3]) };
        dispatch.arg(params_index, kernel_params);
        dispatch.enqueue(3, global, local);
    }
}

void ggml_icl_binary_task::prepare(ggml_icl_graph_memory & memory) {
    memory.prepare_binding(output->src[0]);
    memory.prepare_binding(output->src[1]);
    memory.prepare_binding(output, true);
    memory.prepare_binding(output->op == GGML_OP_ADD_ID ? output->src[2] : nullptr);
}

void ggml_icl_binary_task::submit(ggml_icl_graph_memory & memory) {
    const ggml_tensor * dst = output;
    const ggml_tensor * lhs = dst->src[0];
    const ggml_tensor * rhs = dst->src[1];
    const ggml_tensor * ids = dst->op == GGML_OP_ADD_ID ? dst->src[2] : nullptr;
    ggml_icl_dispatch dispatch(memory, *this, "elementwise.cl", "icl_binary", ggml_icl_input_options(dst->type));
    const auto lhs_offset = dispatch.buffer(0, lhs);
    const auto rhs_offset = dispatch.buffer(1, rhs);
    const auto out_offset = dispatch.buffer(2, dst);
    const auto ids_offset = dispatch.buffer(3, ids);
    dispatch.arg(4, ggml_icl_elementwise_layout(lhs, lhs_offset));
    dispatch.arg(5, ggml_icl_elementwise_layout(rhs, rhs_offset));
    dispatch.arg(6, ggml_icl_elementwise_layout(dst, out_offset));
    dispatch.arg(7, std::array<cl_ulong, 2>{ ids ? ggml_icl_element_offset(ids, ids_offset) : 0, ids ? ids->nb[1] / sizeof(int32_t) : 0 });
    dispatch.arg(8, std::array<cl_ulong, 4>{ cl_ulong(rhs->ne[0]), cl_ulong(rhs->ne[1]), cl_ulong(rhs->ne[2]), cl_ulong(rhs->ne[3]) });
    dispatch.arg(9, static_cast<cl_uint>(dst->ne[1]));
    dispatch.arg(10, static_cast<cl_uint>(dst->ne[2]));
    dispatch.arg(11, static_cast<cl_uint>(dst->op == GGML_OP_MUL));
    const size_t global[] = { size_t(dst->ne[0]), size_t(ggml_nrows(dst)) };
    dispatch.enqueue(2, global);
}

void ggml_icl_glu_task::prepare(ggml_icl_graph_memory & memory) {
    memory.prepare_binding(gate);
    memory.prepare_binding(up);
    if (quantized) {
        quantized->allocate_packed(memory);
    } else {
        memory.prepare_binding(output, true);
    }
}

void ggml_icl_glu_task::submit(ggml_icl_graph_memory & memory) {
    static_assert(GGML_GLU_OP_REGLU == 0 && GGML_GLU_OP_GEGLU == 1 && GGML_GLU_OP_SWIGLU == 2 &&
                  GGML_GLU_OP_SWIGLU_OAI == 3 && GGML_GLU_OP_GEGLU_ERF == 4 && GGML_GLU_OP_GEGLU_QUICK == 5 &&
                  GGML_GLU_OP_SWIGLU_CLAMP == 6 && GGML_GLU_OP_COUNT == 7, "ICL GLU kernel enum mismatch");

    const ggml_tensor * dst = quantized ? quantized->input : output;
    const ggml_tensor * up_tensor = up ? up : gate;
    constexpr size_t lanes = 16;
    constexpr size_t elements_per_lane = 8;
    const bool tiled = dst->ne[0] % (lanes * elements_per_lane) == 0;
    const char * kernel = quantized ? "icl_glu8x16_q8_1_x4" : tiled ? "icl_glu8x16" : "icl_glu";
    ggml_icl_dispatch dispatch(memory, *this, "glu.cl", kernel, ggml_icl_input_options(dst->type));
    auto gate_layout = ggml_icl_elementwise_layout(gate, dispatch.buffer(0, gate));
    auto up_layout = ggml_icl_elementwise_layout(up_tensor, dispatch.buffer(1, up_tensor));
    if (!up) {
        (swapped ? gate_layout : up_layout)[0] += dst->ne[0];
    }

    dispatch.arg(3, gate_layout);
    dispatch.arg(4, up_layout);
    cl_uint arg = 5;
    if (quantized) {
        dispatch.buffer(2, { quantized->packed.get(), 0 });
    } else {
        const auto out_offset = dispatch.buffer(2, dst);
        dispatch.arg(arg++, ggml_icl_elementwise_layout(dst, out_offset));
    }
    dispatch.arg(arg++, static_cast<cl_uint>(dst->ne[1]));
    dispatch.arg(arg++, static_cast<cl_uint>(dst->ne[2]));
    dispatch.arg(arg++, static_cast<cl_uint>(activation));
    dispatch.arg(arg++, alpha);
    dispatch.arg(arg, limit);
    const size_t local[] = { lanes, 1 };
    const size_t global[] = { size_t(dst->ne[0]) / (tiled ? elements_per_lane : 1), size_t(ggml_nrows(dst)) };
    dispatch.enqueue(2, global, tiled ? local : nullptr);
}

void ggml_icl_clamp_task::prepare(ggml_icl_graph_memory & memory) {
    memory.prepare_binding(output->src[0]);
    memory.prepare_binding(output, true);
}

void ggml_icl_clamp_task::submit(ggml_icl_graph_memory & memory) {
    const ggml_tensor * dst = output;
    ggml_icl_dispatch dispatch(memory, *this, "elementwise.cl", "icl_clamp", ggml_icl_input_options(dst->type));
    const auto src_offset = dispatch.buffer(0, dst->src[0]);
    const auto out_offset = dispatch.buffer(1, dst);
    dispatch.arg(2, ggml_icl_elementwise_layout(dst->src[0], src_offset));
    dispatch.arg(3, ggml_icl_elementwise_layout(dst, out_offset));
    dispatch.arg(4, static_cast<cl_uint>(dst->ne[1]));
    dispatch.arg(5, static_cast<cl_uint>(dst->ne[2]));
    dispatch.arg(6, ggml_get_op_params_f32(dst, 0));
    dispatch.arg(7, ggml_get_op_params_f32(dst, 1));
    const size_t global[] = { size_t(dst->ne[0]), size_t(ggml_nrows(dst)) };
    dispatch.enqueue(2, global);
}

static ggml_status ggml_icl_compute_tasks(ggml_icl_context & ctx, ggml_icl_tasks & tasks) {
    if (tasks.empty()) {
        return GGML_STATUS_SUCCESS;
    }
    std::lock_guard<std::mutex> lock(*ctx.ownership_mutex);
    ggml_icl_graph_memory memory(ctx);
    const ggml_icl_task * current = nullptr;
    try {
        if (!ctx.svm_fine_grain_system) {
            for (const auto & task : tasks) {
                if (task->output) {
                    memory.mark_output(task->output);
                }
            }
        }
        for (const auto & task : tasks) {
            current = task.get();
            task->prepare(memory);
        }
        for (const auto & task : tasks) {
            current = task.get();
            task->submit(memory);
        }
        current = nullptr;
        std::vector<cl_event> events;
        events.reserve(tasks.size());
        for (const auto & task : tasks) {
            GGML_ASSERT(task->evt);
            events.push_back(task->evt.get());
        }
        ggml_icl_check(clWaitForEvents(static_cast<cl_uint>(events.size()), events.data()), "clWaitForEvents(graph)");
        memory.pass_to_cpu();
        if (ctx.profile) {
            ggml_icl_profile_graph(tasks);
        }
    } catch (const std::exception & error) {
        clFinish(ctx.queue.get());
        try {
            memory.pass_to_cpu();
        } catch (const std::exception & restore_error) {
            GGML_LOG_ERROR("ICL: unable to restore CPU buffer ownership: %s\n", restore_error.what());
        }
        GGML_LOG_ERROR("ICL: %s failed: %s\n", current ? current->name : "graph sync", error.what());
        return GGML_STATUS_FAILED;
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_icl_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    try {
        ggml_icl_tasks tasks;
        ggml_icl_build_tasks(graph, tasks);
        auto * ctx = static_cast<ggml_icl_context *>(backend->context);
        return ggml_icl_compute_tasks(*ctx, tasks);
    } catch (const std::exception & error) {
        GGML_LOG_ERROR("ICL: task planning failed: %s\n", error.what());
        return GGML_STATUS_FAILED;
    }
}

struct ggml_icl_device_context {
    cl_platform_id platform;
    cl_device_id id;
    std::optional<cl_uint> ip_version;
    std::string name;
    std::string description;
    size_t memory;
    size_t max_alloc_size = std::numeric_limits<size_t>::max();
    size_t local_mem_size = 0;
    ggml_icl_context_handle context;
    ggml_icl_queue_handle buffer_queue { nullptr, clReleaseCommandQueue };
    std::mutex ownership_mutex;
    cl_svm_mem_flags svm_alloc_flags = 0;
    bool svm_fine_grain_system;
    const char * opencl_c_std = nullptr;
    bool out_of_order = false;
    bool throttle_hints = false;
    ggml_backend_buffer_type buffer_type = {};
    ggml_backend_device device;
};

ggml_icl_buffer_arg ggml_icl_graph_memory::acquire_tensor(const ggml_tensor * tensor) {
    const ggml_tensor * root = ggml_icl_storage(tensor);
    const auto buffer = ggml_icl_storage_buffer(tensor, root);
    const auto * device = static_cast<const ggml_icl_device_context *>(ctx.backend_device->context);
    const bool persistent = buffer && buffer->buft == &device->buffer_type;

    const bool shared = persistent || (buffer && writable_buffers.count(buffer) != 0);
    void * base = shared ? ggml_backend_buffer_get_base(buffer) : root->data;
    const size_t size = shared ? ggml_backend_buffer_get_size(buffer) : ggml_nbytes(root);
    const uintptr_t address = reinterpret_cast<uintptr_t>(tensor->data);
    const uintptr_t start = reinterpret_cast<uintptr_t>(base);
    const size_t offset = address - start;
    const size_t bytes = ggml_nbytes(tensor);
    if (!base || address < start || offset > size || bytes > size - offset) {
        throw std::runtime_error("tensor outside its host buffer");
    }
    ggml_icl_buffer * storage;
    if (persistent) {
        storage = static_cast<ggml_icl_buffer *>(buffer->context);
    } else {
        auto & wrapper = borrowed[base];
        if (!wrapper) {
            wrapper = ggml_icl_make_buffer(ctx.context.get(), ctx.queue.get(), 0, size, true, base, ctx.svm_fine_grain_system);
        }
        storage = wrapper.get();
    }
    auto [it, first_use] = acquired.try_emplace(storage);
    auto & usage = it->second;
    if (first_use) {
        usage.persistent = persistent;
        usage.ready = storage->acquire_from_cpu(ctx.queue.get());
    }
    return { storage, offset, usage.ready.get() };
}

static const char * ggml_backend_icl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return static_cast<ggml_icl_device_context *>(buft->context)->name.c_str();
}

static void * ggml_backend_icl_buffer_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<ggml_icl_buffer *>(buffer->context)->host_ptr;
}

static void ggml_backend_icl_buffer_free(ggml_backend_buffer_t buffer) {
    delete static_cast<ggml_icl_buffer *>(buffer->context);
}

static void ggml_backend_icl_buffer_memset_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void ggml_backend_icl_buffer_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void ggml_backend_icl_buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static void ggml_backend_icl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::memset(ggml_backend_icl_buffer_get_base(buffer), value, buffer->size);
}

static const ggml_backend_buffer_i ggml_backend_icl_buffer_i = {
    /* .free_buffer     = */ ggml_backend_icl_buffer_free,
    /* .get_base        = */ ggml_backend_icl_buffer_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ ggml_backend_icl_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_icl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_icl_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_icl_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static ggml_backend_buffer_t ggml_backend_icl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * device = static_cast<ggml_icl_device_context *>(buft->context);
    const auto queue = device->buffer_queue.get();
    try {
        auto storage = ggml_icl_make_buffer(device->context.get(), queue, device->svm_alloc_flags, std::max<size_t>(size, 1), true);
        storage->pass_to_cpu(queue, 0, 0);
        return ggml_backend_buffer_init(buft, ggml_backend_icl_buffer_i, storage.release(), size);
    } catch (const std::exception & error) {
        GGML_LOG_ERROR("ICL: failed to allocate %zu bytes of host-visible memory: %s\n", size, error.what());
        return nullptr;
    }
}

static size_t ggml_backend_icl_buffer_type_get_alignment(ggml_backend_buffer_type_t) {
    return TENSOR_ALIGNMENT;
}

static size_t ggml_backend_icl_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const auto * device = static_cast<const ggml_icl_device_context *>(buft->context);
    return device->max_alloc_size;
}

static bool ggml_backend_icl_buffer_type_is_host(ggml_backend_buffer_type_t) {
    return true;
}

static const ggml_backend_buffer_type_i ggml_backend_icl_buffer_type_i = {
    /* .get_name         = */ ggml_backend_icl_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_icl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_icl_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_icl_buffer_type_get_max_size,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_icl_buffer_type_is_host,
};

static ggml_guid_t ggml_backend_icl_guid() {
    static ggml_guid guid = { 'G', 'G', 'M', 'L', '-', 'I', 'C', 'L' };
    return &guid;
}

static const char * ggml_backend_icl_device_name(ggml_backend_dev_t dev) {
    return static_cast<ggml_icl_device_context *>(dev->context)->name.c_str();
}

static const char * ggml_backend_icl_device_description(ggml_backend_dev_t dev) {
    return static_cast<ggml_icl_device_context *>(dev->context)->description.c_str();
}

static void ggml_backend_icl_device_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    constexpr size_t opencl_memory_margin = 1024ull*1024ull*1024ull;
    *total = static_cast<ggml_icl_device_context *>(dev->context)->memory;
    *free = *total > opencl_memory_margin ? *total - opencl_memory_margin : 0;
}

static enum ggml_backend_dev_type ggml_backend_icl_device_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static void ggml_backend_icl_device_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name = ggml_backend_icl_device_name(dev);
    props->description = ggml_backend_icl_device_description(dev);
    props->type = ggml_backend_icl_device_type(dev);
    ggml_backend_icl_device_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.buffer_from_host_ptr = static_cast<ggml_icl_device_context *>(dev->context)->svm_fine_grain_system;
    props->caps.mmap_support = true;
}

static const char * ggml_backend_icl_name(ggml_backend_t backend) {
    return ggml_backend_icl_device_name(backend->device);
}

static void ggml_backend_icl_free(ggml_backend_t backend) {
    delete static_cast<ggml_icl_context *>(backend->context);
    delete backend;
}

static cl_command_queue ggml_icl_create_queue(const ggml_icl_device_context & device, bool profile, cl_int * status) {
#ifndef CL_QUEUE_THROTTLE_KHR
    constexpr cl_queue_properties CL_QUEUE_THROTTLE_KHR = 0x1097;
    constexpr cl_queue_properties CL_QUEUE_THROTTLE_HIGH_KHR = 1 << 0;
#endif
    const cl_queue_properties properties[] = {
        CL_QUEUE_PROPERTIES, (device.out_of_order ? CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE : 0) |
                             (profile ? CL_QUEUE_PROFILING_ENABLE : 0),
        device.throttle_hints ? CL_QUEUE_THROTTLE_KHR : 0, CL_QUEUE_THROTTLE_HIGH_KHR,
        0,
    };
    return clCreateCommandQueueWithProperties(device.context.get(), device.id, properties, status);
}

static ggml_backend_t ggml_backend_icl_device_init(ggml_backend_dev_t dev, const char *) {
    auto * device = static_cast<ggml_icl_device_context *>(dev->context);
    auto backend = std::make_unique<ggml_backend>();
    auto ctx = std::make_unique<ggml_icl_context>();
    cl_int status = CL_SUCCESS;
    ctx->context = device->context;
    if (!ctx->context) {
        GGML_LOG_ERROR("ICL: OpenCL context for %s is unavailable\n", device->name.c_str());
        return nullptr;
    }
    ctx->profile = std::getenv("GGML_ICL_PROFILE") != nullptr;
    ctx->queue.reset(ggml_icl_create_queue(*device, ctx->profile, &status));
    if (status != CL_SUCCESS || !ctx->queue) {
        GGML_LOG_ERROR("ICL: failed to create OpenCL command queue for %s (%d)\n", device->name.c_str(), status);
        return nullptr;
    }

    static const ggml_backend_i iface = [] {
        ggml_backend_i result = {};
        result.get_name = ggml_backend_icl_name;
        result.free = ggml_backend_icl_free;
        result.graph_compute = ggml_icl_graph_compute;
        return result;
    }();
    ctx->device = device->id;
    ctx->ip_version = device->ip_version;
    ctx->backend_device = dev;
    ctx->svm_fine_grain_system = device->svm_fine_grain_system;
    ctx->svm_alloc_flags = device->svm_alloc_flags;
    ctx->ownership_mutex = &device->ownership_mutex;
    ctx->opencl_c_std = device->opencl_c_std;
    *backend = { ggml_backend_icl_guid(), iface, dev, ctx.release() };
    return backend.release();
}

static ggml_backend_buffer_type_t ggml_backend_icl_device_buffer_type(ggml_backend_dev_t dev) {
    auto * device = static_cast<ggml_icl_device_context *>(dev->context);
    return device->svm_fine_grain_system ? ggml_backend_cpu_buffer_type() : &device->buffer_type;
}

static ggml_backend_buffer_t ggml_backend_icl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t) {
    auto * device = static_cast<ggml_icl_device_context *>(dev->context);
    if (!device->svm_fine_grain_system) {
        return nullptr;
    }
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool ggml_backend_icl_device_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return ggml_icl_matmul_supported(op);
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_MUL:
            return ggml_icl_binary_supported(op);
        case GGML_OP_GLU:
            return ggml_icl_glu_supported(op);
        case GGML_OP_CLAMP:
            return ggml_icl_clamp_supported(op);
        default:
            return ggml_icl_is_metadata_op(op->op);
    }
}

static bool ggml_backend_icl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name == ggml_backend_icl_buffer_type_get_name) {
        return buft == &static_cast<ggml_icl_device_context *>(dev->context)->buffer_type;
    }
    return ggml_backend_buft_is_host(buft);
}

static std::string ggml_icl_device_string(cl_device_id id, cl_device_info property) {
    size_t size = 0;
    if (clGetDeviceInfo(id, property, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return {};
    }
    std::string result(size, '\0');
    if (clGetDeviceInfo(id, property, size, result.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    result.pop_back();
    return result;
}

static const char * ggml_icl_opencl_c_std(cl_device_id id, std::string_view device_version) {
    const bool opencl3 = device_version.rfind("OpenCL 3.", 0) == 0;
    if (!opencl3 && device_version.rfind("OpenCL 2.", 0) != 0) {
        return nullptr;
    }

    if (opencl3) {
#ifndef CL_DEVICE_OPENCL_C_ALL_VERSIONS
        constexpr cl_device_info CL_DEVICE_OPENCL_C_ALL_VERSIONS = 0x1066;
#endif
        struct name_version {
            cl_uint version;
            char name[64];
        };
        size_t size = 0;
        if (clGetDeviceInfo(id, CL_DEVICE_OPENCL_C_ALL_VERSIONS, 0, nullptr, &size) == CL_SUCCESS &&
                size && size % sizeof(name_version) == 0) {
            std::vector<name_version> versions(size / sizeof(name_version));
            if (clGetDeviceInfo(id, CL_DEVICE_OPENCL_C_ALL_VERSIONS, size, versions.data(), nullptr) == CL_SUCCESS) {
                cl_uint major = 0;
                for (const auto & version : versions) {
                    major = std::max(major, version.version >> 22);
                }
                if (major == 3) {
                    return "CL3.0";
                }
                if (major == 2) {
                    return "CL2.0";
                }
                return nullptr;
            }
        }
    }

    const auto version = ggml_icl_device_string(id, CL_DEVICE_OPENCL_C_VERSION);
    if (opencl3 && version.rfind("OpenCL C 3.", 0) == 0) {
        return "CL3.0";
    }
    return version.rfind("OpenCL C 2.", 0) == 0 ? "CL2.0" : nullptr;
}

static bool ggml_icl_device_supports_mulmat(cl_device_id id, const std::string & extensions) {
    const bool has_shuffle = extensions.find(" cl_khr_subgroup_shuffle ") != std::string::npos ||
                             extensions.find(" cl_intel_subgroups ") != std::string::npos;
    if (!has_shuffle ||
            extensions.find(" cl_intel_required_subgroup_size ") == std::string::npos ||
            extensions.find(" cl_khr_fp16 ") == std::string::npos ||
            extensions.find(" cl_khr_integer_dot_product ") == std::string::npos) {
        return false;
    }

#ifndef CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR
    constexpr cl_device_info CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR = 0x1073;
    constexpr cl_bitfield CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR = 1 << 0;
#endif
    cl_bitfield dot_capabilities = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR, sizeof(dot_capabilities), &dot_capabilities, nullptr) != CL_SUCCESS ||
            (dot_capabilities & CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR) == 0) {
        return false;
    }

#ifndef CL_DEVICE_SUB_GROUP_SIZES_INTEL
    constexpr cl_device_info CL_DEVICE_SUB_GROUP_SIZES_INTEL = 0x4108;
#endif
    size_t size = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_SUB_GROUP_SIZES_INTEL, 0, nullptr, &size) != CL_SUCCESS || size % sizeof(size_t) != 0 || size == 0) {
        return false;
    }
    std::vector<size_t> subgroup_sizes(size / sizeof(size_t));
    if (clGetDeviceInfo(id, CL_DEVICE_SUB_GROUP_SIZES_INTEL, size, subgroup_sizes.data(), nullptr) != CL_SUCCESS ||
            std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 16) == subgroup_sizes.end()) {
        return false;
    }
    return true;
}

static void ggml_icl_log_intel_device_attributes(cl_device_id id, const char * name) {
#ifndef CL_DEVICE_IP_VERSION_INTEL
    constexpr cl_device_info CL_DEVICE_IP_VERSION_INTEL = 0x4250;
    constexpr cl_device_info CL_DEVICE_ID_INTEL = 0x4251;
    constexpr cl_device_info CL_DEVICE_NUM_SLICES_INTEL = 0x4252;
    constexpr cl_device_info CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL = 0x4253;
    constexpr cl_device_info CL_DEVICE_NUM_EUS_PER_SUB_SLICE_INTEL = 0x4254;
    constexpr cl_device_info CL_DEVICE_NUM_THREADS_PER_EU_INTEL = 0x4255;
    constexpr cl_device_info CL_DEVICE_FEATURE_CAPABILITIES_INTEL = 0x4256;
    constexpr cl_bitfield CL_DEVICE_FEATURE_FLAG_DP4A_INTEL = 1 << 0;
    constexpr cl_bitfield CL_DEVICE_FEATURE_FLAG_DPAS_INTEL = 1 << 1;
#endif
    std::string failed_queries;
    const auto record_failure = [&failed_queries](const char * label) {
        if (!failed_queries.empty()) {
            failed_queries += ", ";
        }
        failed_queries += label;
    };
    const auto query_uint = [id, &record_failure](cl_device_info property, const char * label) {
        cl_uint value = 0;
        if (clGetDeviceInfo(id, property, sizeof(value), &value, nullptr) != CL_SUCCESS) {
            record_failure(label);
        }
        return value;
    };
    const cl_uint device_id = query_uint(CL_DEVICE_ID_INTEL, "device ID");
    const cl_uint ip_version = query_uint(CL_DEVICE_IP_VERSION_INTEL, "IP version");
    const cl_uint slices = query_uint(CL_DEVICE_NUM_SLICES_INTEL, "slices");
    const cl_uint subslices = query_uint(CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL, "sub-slices per slice");
    const cl_uint eus = query_uint(CL_DEVICE_NUM_EUS_PER_SUB_SLICE_INTEL, "EUs per sub-slice");
    const cl_uint threads = query_uint(CL_DEVICE_NUM_THREADS_PER_EU_INTEL, "threads per EU");

    cl_bitfield capabilities = 0;
    if (clGetDeviceInfo(id, CL_DEVICE_FEATURE_CAPABILITIES_INTEL, sizeof(capabilities), &capabilities, nullptr) != CL_SUCCESS) {
        record_failure("feature capabilities");
    }
    GGML_LOG_INFO("ICL: %s Intel DID=0x%04x ver=0x%08x(%u.%u.%u.%u) %u x %u x %u x %u dp4a=%s dpas=%s\n",
            name, device_id, ip_version,
            (ip_version >> 22u) & 0x3ffu, (ip_version >> 14u) & 0xffu, (ip_version >> 6u) & 0xffu, ip_version & 0x3fu,
            slices, subslices, eus, threads,
            capabilities & CL_DEVICE_FEATURE_FLAG_DP4A_INTEL ? "yes" : "no",
            capabilities & CL_DEVICE_FEATURE_FLAG_DPAS_INTEL ? "yes" : "no");
    if (!failed_queries.empty()) {
        GGML_LOG_INFO("ICL: %s Intel attribute query failed for %s; using 0\n", name, failed_queries.c_str());
    }
}

static uint32_t ggml_icl_device_ip_version(cl_device_id id) {
#ifndef CL_DEVICE_IP_VERSION_INTEL
    constexpr cl_device_info CL_DEVICE_IP_VERSION_INTEL = 0x4250;
#endif
    cl_uint value = 0;
    return clGetDeviceInfo(id, CL_DEVICE_IP_VERSION_INTEL, sizeof(value), &value, nullptr) == CL_SUCCESS ? value : 0;
}

static std::vector<std::unique_ptr<ggml_icl_device_context>> ggml_icl_probe_devices(ggml_backend_reg_t reg) {
    static const ggml_backend_device_i iface = [] {
        ggml_backend_device_i result = {};
        result.get_name = ggml_backend_icl_device_name;
        result.get_description = ggml_backend_icl_device_description;
        result.get_memory = ggml_backend_icl_device_memory;
        result.get_type = ggml_backend_icl_device_type;
        result.get_props = ggml_backend_icl_device_props;
        result.init_backend = ggml_backend_icl_device_init;
        result.get_buffer_type = ggml_backend_icl_device_buffer_type;
        result.buffer_from_host_ptr = ggml_backend_icl_device_buffer_from_host_ptr;
        result.supports_op = ggml_backend_icl_device_supports_op;
        result.supports_buft = ggml_backend_icl_device_supports_buft;
        return result;
    }();

    std::vector<std::unique_ptr<ggml_icl_device_context>> devices;
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) {
        return devices;
    }

    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), &platform_count) != CL_SUCCESS) {
        return devices;
    }
    platforms.resize(std::min<size_t>(platform_count, platforms.size()));

    for (cl_platform_id platform : platforms) {
        cl_uint device_count = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &device_count) != CL_SUCCESS || device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> ids(device_count);
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, device_count, ids.data(), &device_count) != CL_SUCCESS) {
            continue;
        }
        ids.resize(std::min<size_t>(device_count, ids.size()));

        for (cl_device_id id : ids) {
            const auto supported = [id](cl_device_info property) {
                cl_bool value = CL_FALSE;
                return clGetDeviceInfo(id, property, sizeof(value), &value, nullptr) == CL_SUCCESS && value == CL_TRUE;
            };
            if (!supported(CL_DEVICE_HOST_UNIFIED_MEMORY) || !supported(CL_DEVICE_AVAILABLE) ||
                    !supported(CL_DEVICE_COMPILER_AVAILABLE) || !supported(CL_DEVICE_LINKER_AVAILABLE) ||
                    !supported(CL_DEVICE_ENDIAN_LITTLE)) {
                continue;
            }
            const auto extensions = ggml_icl_device_string(id, CL_DEVICE_EXTENSIONS);
            const auto extension_list = " " + extensions + " ";
            if (!ggml_icl_device_supports_mulmat(id, extension_list)) {
                continue;
            }
            const auto version = ggml_icl_device_string(id, CL_DEVICE_VERSION);
            const auto * opencl_c_std = ggml_icl_opencl_c_std(id, version);
            if (!opencl_c_std) {
                continue;
            }

            auto device = std::make_unique<ggml_icl_device_context>();
            device->platform = platform;
            device->id = id;
            cl_uint vendor_id = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_VENDOR_ID, sizeof(vendor_id), &vendor_id, nullptr) == CL_SUCCESS && vendor_id == 0x8086) {
                device->ip_version = ggml_icl_device_ip_version(id);
            }
            device->opencl_c_std = opencl_c_std;
            device->throttle_hints = extension_list.find(" cl_khr_throttle_hints ") != std::string::npos;
            cl_command_queue_properties queue_properties = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_QUEUE_ON_HOST_PROPERTIES, sizeof(queue_properties), &queue_properties, nullptr) == CL_SUCCESS) {
                device->out_of_order = (queue_properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) != 0;
            }
            cl_device_svm_capabilities svm_capabilities = 0;
            const cl_int svm_status = clGetDeviceInfo(id, CL_DEVICE_SVM_CAPABILITIES, sizeof(svm_capabilities), &svm_capabilities, nullptr);
            if (svm_status == CL_SUCCESS) {
                if (svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) {
                    device->svm_alloc_flags = CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER;
                } else if (svm_capabilities & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER) {
                    device->svm_alloc_flags = CL_MEM_READ_WRITE;
                }
            }
            device->svm_fine_grain_system = svm_status == CL_SUCCESS &&
                    (svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM) != 0;
            device->name = "ICL" + std::to_string(devices.size());
            const cl_context_properties context_properties[] = {
                CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0,
            };
            cl_int context_status = CL_SUCCESS;
            cl_context context = clCreateContext(context_properties, 1, &id, nullptr, nullptr, &context_status);
            if (context_status != CL_SUCCESS || !context) {
                GGML_LOG_WARN("ICL: failed to create OpenCL context for %s (%d)\n", device->name.c_str(), context_status);
                continue;
            }
            device->context = ggml_icl_context_handle(context, clReleaseContext);
            if (!device->svm_fine_grain_system) {
                device->buffer_queue.reset(ggml_icl_create_queue(*device, false, &context_status));
                if (context_status != CL_SUCCESS || !device->buffer_queue) {
                    GGML_LOG_WARN("ICL: failed to create buffer queue for %s (%d)\n", device->name.c_str(), context_status);
                    continue;
                }
            }
            device->description = ggml_icl_device_string(id, CL_DEVICE_NAME);
            if (device->description.empty()) {
                device->description = "OpenCL integrated GPU";
            }
            GGML_LOG_INFO("ICL: %s (%s): %s; kernels=%s, queues=%s, throttle=%s\n",
                    device->name.c_str(), device->description.c_str(), version.c_str(), device->opencl_c_std,
                    device->out_of_order ? "out-of-order" : "in-order", device->throttle_hints ? "high" : "default");
            if (extension_list.find(" cl_intel_device_attribute_query ") != std::string::npos) {
                ggml_icl_log_intel_device_attributes(id, device->name.c_str());
            }
            GGML_LOG_DEBUG("ICL: %s (%s) OpenCL extensions: %s\n", device->name.c_str(), device->description.c_str(), extensions.c_str());
            const auto svm_support = [svm_status, svm_capabilities](cl_device_svm_capabilities capability) {
                return svm_status == CL_SUCCESS ? ((svm_capabilities & capability) != 0 ? "yes" : "no") : "n/a";
            };
            GGML_LOG_INFO("ICL: %s OpenCL 2.0 SVM: coarse-grain buffer=%s, fine-grain buffer=%s, fine-grain system=%s, atomics=%s\n",
                    device->name.c_str(),
                    svm_support(CL_DEVICE_SVM_COARSE_GRAIN_BUFFER),
                    svm_support(CL_DEVICE_SVM_FINE_GRAIN_BUFFER),
                    svm_support(CL_DEVICE_SVM_FINE_GRAIN_SYSTEM),
                    svm_support(CL_DEVICE_SVM_ATOMICS));
            cl_ulong global_memory = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_memory), &global_memory, nullptr) == CL_SUCCESS) {
                device->memory = (size_t) std::min<cl_ulong>(global_memory, std::numeric_limits<size_t>::max());
            }
            cl_ulong max_alloc_size = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc_size), &max_alloc_size, nullptr) == CL_SUCCESS && max_alloc_size) {
                device->max_alloc_size = (size_t) std::min<cl_ulong>(max_alloc_size, std::numeric_limits<size_t>::max());
            }
            cl_ulong local_mem_size = 0;
            if (clGetDeviceInfo(id, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_mem_size), &local_mem_size, nullptr) == CL_SUCCESS) {
                device->local_mem_size = (size_t) local_mem_size;
            }
            GGML_LOG_INFO("ICL: %s memory: global=%.2f GB, max alloc=%zu MB, local=%zu KB\n", device->name.c_str(),
                    device->memory / 1024.0 / 1024.0 / 1024.0, device->max_alloc_size / (1024 * 1024), device->local_mem_size / 1024);
            device->device = { iface, reg, device.get() };
            device->buffer_type = {
                /* .iface   = */ ggml_backend_icl_buffer_type_i,
                /* .device  = */ &device->device,
                /* .context = */ device.get(),
            };
            devices.push_back(std::move(device));
        }
    }
    return devices;
}

static const auto & ggml_icl_devices(ggml_backend_reg_t reg) {
    static const auto devices = ggml_icl_probe_devices(reg);
    return devices;
}

static size_t ggml_backend_icl_reg_device_count(ggml_backend_reg_t reg) {
    return ggml_icl_devices(reg).size();
}

static ggml_backend_dev_t ggml_backend_icl_reg_device(ggml_backend_reg_t reg, size_t index) {
    const auto & devices = ggml_icl_devices(reg);
    return index < devices.size() ? &devices[index]->device : nullptr;
}

ggml_backend_reg_t ggml_backend_icl_reg(void) {
    static ggml_backend_reg reg = {
        GGML_BACKEND_API_VERSION,
        { [](ggml_backend_reg_t) { return "ICL"; }, ggml_backend_icl_reg_device_count, ggml_backend_icl_reg_device, nullptr },
        nullptr,
    };
    return &reg;
}

ggml_backend_t ggml_backend_icl_init(size_t device) {
    ggml_backend_dev_t dev = ggml_backend_icl_reg_device(ggml_backend_icl_reg(), device);
    return dev ? ggml_backend_icl_device_init(dev, nullptr) : nullptr;
}

bool ggml_backend_is_icl(ggml_backend_t backend) {
    return backend && ggml_guid_matches(backend->guid, ggml_backend_icl_guid());
}

GGML_BACKEND_DL_IMPL(ggml_backend_icl_reg)
