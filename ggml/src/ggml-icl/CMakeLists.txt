find_package(OpenCL 2.0 REQUIRED)

file(GLOB GGML_ICL_KERNEL_FILES LIST_DIRECTORIES false CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cl")
set(GGML_ICL_KERNEL_ENTRIES "")
foreach(kernel_file IN LISTS GGML_ICL_KERNEL_FILES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${kernel_file}")
    get_filename_component(kernel_name "${kernel_file}" NAME)
    file(READ "${kernel_file}" kernel_source)

    set(delimiter_index 0)
    while (TRUE)
        set(delimiter "icl${delimiter_index}")
        string(FIND "${kernel_name}\n${kernel_source}" ")${delimiter}\"" delimiter_pos)
        if (delimiter_pos EQUAL -1)
            break()
        endif()
        math(EXPR delimiter_index "${delimiter_index} + 1")
    endwhile()

    set(kernel_literals "")
    string(LENGTH "${kernel_source}" remaining)
    set(offset 0)
    while (remaining GREATER 8192)
        string(SUBSTRING "${kernel_source}" ${offset} 8192 chunk)
        string(FIND "${chunk}" "\n" last_line REVERSE)
        set(chunk_size 8192)
        if (last_line GREATER_EQUAL 0)
            math(EXPR chunk_size "${last_line} + 1")
            string(SUBSTRING "${chunk}" 0 ${chunk_size} chunk)
        endif()
        string(APPEND kernel_literals "R\"${delimiter}(${chunk})${delimiter}\"\n            ")
        math(EXPR offset "${offset} + ${chunk_size}")
        math(EXPR remaining "${remaining} - ${chunk_size}")
    endwhile()
    string(SUBSTRING "${kernel_source}" ${offset} ${remaining} chunk)
    string(APPEND kernel_literals "R\"${delimiter}(${chunk})${delimiter}\"")
    string(APPEND GGML_ICL_KERNEL_ENTRIES
        "        kernels.emplace(R\"${delimiter}(${kernel_name})${delimiter}\", ${kernel_literals});\n")
endforeach()

set(GGML_ICL_GENERATED_KERNELS "${CMAKE_CURRENT_BINARY_DIR}/kernels.cpp")
configure_file(kernels.cpp.in "${GGML_ICL_GENERATED_KERNELS}" @ONLY)

ggml_add_backend_library(ggml-icl
                         ggml-icl.cpp
                         "${GGML_ICL_GENERATED_KERNELS}"
                         ../../include/ggml-icl.h)

target_link_libraries(ggml-icl PRIVATE OpenCL::OpenCL)
target_compile_features(ggml-icl PRIVATE cxx_std_20)
target_compile_definitions(ggml-icl PRIVATE CL_TARGET_OPENCL_VERSION=200)