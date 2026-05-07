#pragma once

#define CL_HPP_MINIMUM_OPENCL_VERSION 120
#define CL_HPP_TARGET_OPENCL_VERSION 120
#define CL_HPP_ENABLE_EXCEPTIONS

#if defined(__APPLE__)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace clu {

struct Context {
    cl_platform_id platform = nullptr;
    cl_device_id   device   = nullptr;
    cl_context     ctx      = nullptr;
    cl_command_queue queue  = nullptr;

    ~Context();
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& o) noexcept { *this = std::move(o); }
    Context& operator=(Context&& o) noexcept {
        platform = o.platform; device = o.device;
        ctx = o.ctx; queue = o.queue;
        o.platform = nullptr; o.device = nullptr;
        o.ctx = nullptr; o.queue = nullptr;
        return *this;
    }
};

Context create_context(bool prefer_gpu = true);
std::string device_name(cl_device_id d);

cl_program build_program_from_file(const Context& c,
                                   const std::string& path,
                                   const std::string& options = "");
cl_kernel  create_kernel(cl_program p, const std::string& name);

cl_mem alloc_buffer(const Context& c, cl_mem_flags flags, size_t bytes,
                    void* host_ptr = nullptr);

void write_buffer(const Context& c, cl_mem buf, size_t bytes, const void* src);
void read_buffer (const Context& c, cl_mem buf, size_t bytes, void* dst);

double run_kernel_ms(const Context& c, cl_kernel k,
                     cl_uint dim, const size_t* gws, const size_t* lws);

void check(cl_int err, const char* where);

}  // namespace clu
