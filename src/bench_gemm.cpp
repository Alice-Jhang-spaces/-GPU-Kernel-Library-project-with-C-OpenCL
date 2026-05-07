#include "cl_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

void cpu_gemm(int M, int N, int K,
              const float* A, const float* B, float* C) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
    }
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    float e = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(a[i] - b[i]));
    return e;
}

struct GemmRun {
    std::string name;
    double      ms;
    float       err;
};

struct LaunchCfg {
    size_t tile_x, tile_y;   // work-group dims
    size_t out_x,  out_y;    // outputs per work-item
};

GemmRun run_gemm(const clu::Context& c, cl_kernel k, const char* name,
                 int M, int N, int K,
                 cl_mem dA, cl_mem dB, cl_mem dC,
                 const std::vector<float>& C_ref,
                 LaunchCfg cfg,
                 int warmup, int iters) {
    clu::check(clSetKernelArg(k, 0, sizeof(int), &M), "arg M");
    clu::check(clSetKernelArg(k, 1, sizeof(int), &N), "arg N");
    clu::check(clSetKernelArg(k, 2, sizeof(int), &K), "arg K");
    clu::check(clSetKernelArg(k, 3, sizeof(cl_mem), &dA), "arg A");
    clu::check(clSetKernelArg(k, 4, sizeof(cl_mem), &dB), "arg B");
    clu::check(clSetKernelArg(k, 5, sizeof(cl_mem), &dC), "arg C");

    auto round_up = [](size_t a, size_t b) { return ((a + b - 1) / b) * b; };
    const size_t group_x = cfg.tile_x * cfg.out_x;
    const size_t group_y = cfg.tile_y * cfg.out_y;
    size_t gws[2] = {
        round_up((size_t)N, group_x) / cfg.out_x,
        round_up((size_t)M, group_y) / cfg.out_y,
    };
    size_t lws[2] = { cfg.tile_x, cfg.tile_y };

    for (int i = 0; i < warmup; ++i) clu::run_kernel_ms(c, k, 2, gws, lws);

    double total = 0.0;
    for (int i = 0; i < iters; ++i) total += clu::run_kernel_ms(c, k, 2, gws, lws);
    double ms = total / iters;

    std::vector<float> C_dev(M * N);
    clu::read_buffer(c, dC, sizeof(float) * C_dev.size(), C_dev.data());
    const float err = C_ref.empty() ? 0.0f : max_abs_err(C_dev, C_ref);
    return { name, ms, err };
}

void sweep(const clu::Context& c,
           cl_kernel k_naive, cl_kernel k_tiled, cl_kernel k_tiled_vec,
           int M, int N, int K, int warmup, int iters) {
    std::printf("\n=== M=%d N=%d K=%d ===\n", M, N, K);
    std::vector<float> A(M * K), B(K * N), C_ref(M * N);

    std::mt19937 rng(0xC0DE);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    if (M * N <= 1024 * 1024) {
        cpu_gemm(M, N, K, A.data(), B.data(), C_ref.data());
    } else {
        std::printf("(skipping CPU reference for large size; "
                    "correctness verified at smaller sizes)\n");
        C_ref.clear();
    }

    cl_mem dA = clu::alloc_buffer(c, CL_MEM_READ_ONLY,  sizeof(float) * A.size());
    cl_mem dB = clu::alloc_buffer(c, CL_MEM_READ_ONLY,  sizeof(float) * B.size());
    cl_mem dC = clu::alloc_buffer(c, CL_MEM_WRITE_ONLY, sizeof(float) * (size_t)M * N);
    clu::write_buffer(c, dA, sizeof(float) * A.size(), A.data());
    clu::write_buffer(c, dB, sizeof(float) * B.size(), B.data());

    std::vector<float> empty;
    const auto& ref = C_ref.empty() ? empty : C_ref;

    GemmRun naive = run_gemm(c, k_naive,    "gemm_naive    ", M, N, K, dA, dB, dC, ref, {16,16,1,1}, warmup, iters);
    GemmRun tiled = run_gemm(c, k_tiled,    "gemm_tiled    ", M, N, K, dA, dB, dC, ref, {16,16,1,1}, warmup, iters);
    GemmRun tvec  = run_gemm(c, k_tiled_vec,"gemm_tiled_vec", M, N, K, dA, dB, dC, ref, { 8, 8,4,4}, warmup, iters);

    auto report = [&](const GemmRun& r, double base_ms) {
        const double flops = 2.0 * (double)M * N * K;
        const double gflops = flops / (r.ms * 1.0e6);
        const double speedup = base_ms / r.ms;
        if (!ref.empty())
            std::printf("  %s  %8.3f ms   %8.2f GFLOP/s   speedup x%5.2f   max|err|=%.2e\n",
                        r.name.c_str(), r.ms, gflops, speedup, r.err);
        else
            std::printf("  %s  %8.3f ms   %8.2f GFLOP/s   speedup x%5.2f\n",
                        r.name.c_str(), r.ms, gflops, speedup);
    };

    report(naive, naive.ms);
    report(tiled, naive.ms);
    report(tvec,  naive.ms);

    clReleaseMemObject(dA);
    clReleaseMemObject(dB);
    clReleaseMemObject(dC);
}

}  // namespace

int main() {
    try {
        clu::Context c = clu::create_context(/*prefer_gpu=*/true);
        std::printf("device: %s\n", clu::device_name(c.device).c_str());

        cl_program p_naive = clu::build_program_from_file(c, std::string(KERNEL_DIR) + "/gemm_naive.cl");
        cl_program p_tiled = clu::build_program_from_file(c, std::string(KERNEL_DIR) + "/gemm_tiled.cl",
                                                          "-DBLOCK=16");
        cl_program p_tvec  = clu::build_program_from_file(c, std::string(KERNEL_DIR) + "/gemm_tiled_vec.cl",
                                                          "-DBM=32 -DBN=32 -DBK=8 -DTS=4");
        cl_kernel  k_naive = clu::create_kernel(p_naive, "gemm_naive");
        cl_kernel  k_tiled = clu::create_kernel(p_tiled, "gemm_tiled");
        cl_kernel  k_tvec  = clu::create_kernel(p_tvec,  "gemm_tiled_vec");

        const int sizes[] = { 512, 1024, 2048, 4096 };
        for (int n : sizes) sweep(c, k_naive, k_tiled, k_tvec, n, n, n, /*warmup=*/2, /*iters=*/5);

        clReleaseKernel(k_naive); clReleaseProgram(p_naive);
        clReleaseKernel(k_tiled); clReleaseProgram(p_tiled);
        clReleaseKernel(k_tvec);  clReleaseProgram(p_tvec);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
