#include "cl_utils.hpp"

#include <fstream>
#include <iostream>
#include <sstream>

namespace clu {

void check(cl_int err, const char* where) {
    if (err != CL_SUCCESS) {
        std::ostringstream os;
        os << "OpenCL error " << err << " at " << where;
        throw std::runtime_error(os.str());
    }
}

Context::~Context() {
    if (queue)  clReleaseCommandQueue(queue);
    if (ctx)    clReleaseContext(ctx);
}

std::string device_name(cl_device_id d) {
    char buf[256] = {};
    clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(buf), buf, nullptr);
    return std::string(buf);
}

Context create_context(bool prefer_gpu) {
    cl_uint num_platforms = 0;
    check(clGetPlatformIDs(0, nullptr, &num_platforms), "clGetPlatformIDs(count)");
    if (num_platforms == 0) throw std::runtime_error("no OpenCL platforms found");

    std::vector<cl_platform_id> platforms(num_platforms);
    check(clGetPlatformIDs(num_platforms, platforms.data(), nullptr),
          "clGetPlatformIDs");

    Context c;
    cl_device_type want = prefer_gpu ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_CPU;

    for (auto p : platforms) {
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, want, 0, nullptr, &nd) == CL_SUCCESS && nd > 0) {
            std::vector<cl_device_id> devs(nd);
            clGetDeviceIDs(p, want, nd, devs.data(), nullptr);
            c.platform = p;
            c.device   = devs[0];
            break;
        }
    }
    if (!c.device) {
        for (auto p : platforms) {
            cl_uint nd = 0;
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) == CL_SUCCESS && nd > 0) {
                std::vector<cl_device_id> devs(nd);
                clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, devs.data(), nullptr);
                c.platform = p;
                c.device   = devs[0];
                break;
            }
        }
    }
    if (!c.device) throw std::runtime_error("no usable OpenCL device");

    cl_int err = CL_SUCCESS;
    c.ctx = clCreateContext(nullptr, 1, &c.device, nullptr, nullptr, &err);
    check(err, "clCreateContext");

    cl_command_queue_properties props = CL_QUEUE_PROFILING_ENABLE;
    c.queue = clCreateCommandQueue(c.ctx, c.device, props, &err);
    check(err, "clCreateCommandQueue");
    return c;
}

static std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open kernel file: " + path);
    std::ostringstream os;
    os << f.rdbuf();
    return os.str();
}

cl_program build_program_from_file(const Context& c,
                                   const std::string& path,
                                   const std::string& options) {
    std::string src = slurp(path);
    const char* p = src.c_str();
    size_t len = src.size();
    cl_int err = CL_SUCCESS;
    cl_program prog = clCreateProgramWithSource(c.ctx, 1, &p, &len, &err);
    check(err, "clCreateProgramWithSource");
    err = clBuildProgram(prog, 1, &c.device, options.c_str(), nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(prog, c.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::string log(log_size, '\0');
        clGetProgramBuildInfo(prog, c.device, CL_PROGRAM_BUILD_LOG,
                              log_size, log.data(), nullptr);
        std::cerr << "build log for " << path << ":\n" << log << "\n";
        check(err, "clBuildProgram");
    }
    return prog;
}

cl_kernel create_kernel(cl_program p, const std::string& name) {
    cl_int err = CL_SUCCESS;
    cl_kernel k = clCreateKernel(p, name.c_str(), &err);
    check(err, "clCreateKernel");
    return k;
}

cl_mem alloc_buffer(const Context& c, cl_mem_flags flags, size_t bytes, void* host_ptr) {
    cl_int err = CL_SUCCESS;
    cl_mem b = clCreateBuffer(c.ctx, flags, bytes, host_ptr, &err);
    check(err, "clCreateBuffer");
    return b;
}

void write_buffer(const Context& c, cl_mem buf, size_t bytes, const void* src) {
    check(clEnqueueWriteBuffer(c.queue, buf, CL_TRUE, 0, bytes, src, 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");
}

void read_buffer(const Context& c, cl_mem buf, size_t bytes, void* dst) {
    check(clEnqueueReadBuffer(c.queue, buf, CL_TRUE, 0, bytes, dst, 0, nullptr, nullptr),
          "clEnqueueReadBuffer");
}

double run_kernel_ms(const Context& c, cl_kernel k,
                     cl_uint dim, const size_t* gws, const size_t* lws) {
    cl_event ev = nullptr;
    check(clEnqueueNDRangeKernel(c.queue, k, dim, nullptr, gws, lws, 0, nullptr, &ev),
          "clEnqueueNDRangeKernel");
    check(clWaitForEvents(1, &ev), "clWaitForEvents");

    cl_ulong start = 0, end = 0;
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,   sizeof(end),   &end,   nullptr);
    clReleaseEvent(ev);
    return double(end - start) * 1.0e-6;
}

}  // namespace clu
