#include "cl_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

void cpu_attention(int B, int H, int S, int D,
                   const float* Q, const float* K, const float* V, float* O) {
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> scores(S);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const int bh = ((b * H) + h) * S * D;
            for (int qi = 0; qi < S; ++qi) {
                const float* q = Q + bh + qi * D;
                float m = -INFINITY;
                for (int s = 0; s < S; ++s) {
                    const float* k = K + bh + s * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += q[d] * k[d];
                    scores[s] = dot * scale;
                    if (scores[s] > m) m = scores[s];
                }
                float sum = 0.0f;
                for (int s = 0; s < S; ++s) {
                    scores[s] = std::exp(scores[s] - m);
                    sum += scores[s];
                }
                const float inv = 1.0f / sum;
                float* o = O + bh + qi * D;
                for (int d = 0; d < D; ++d) o[d] = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const float w = scores[s] * inv;
                    const float* v = V + bh + s * D;
                    for (int d = 0; d < D; ++d) o[d] += w * v[d];
                }
            }
        }
    }
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    float e = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(a[i] - b[i]));
    return e;
}

void run_case(const clu::Context& c, cl_kernel k,
              int B, int H, int S, int D,
              int warmup, int iters) {
    if (D & (D - 1)) {
        std::printf("D=%d not a power of two; skipping\n", D);
        return;
    }
    const size_t n = (size_t)B * H * S * D;
    std::vector<float> Q(n), K_(n), V(n), O_dev(n), O_ref(n);

    std::mt19937 rng(0xBEEF);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : Q)  x = dist(rng);
    for (auto& x : K_) x = dist(rng);
    for (auto& x : V)  x = dist(rng);

    cpu_attention(B, H, S, D, Q.data(), K_.data(), V.data(), O_ref.data());

    cl_mem dQ = clu::alloc_buffer(c, CL_MEM_READ_ONLY,  sizeof(float) * n);
    cl_mem dK = clu::alloc_buffer(c, CL_MEM_READ_ONLY,  sizeof(float) * n);
    cl_mem dV = clu::alloc_buffer(c, CL_MEM_READ_ONLY,  sizeof(float) * n);
    cl_mem dO = clu::alloc_buffer(c, CL_MEM_WRITE_ONLY, sizeof(float) * n);
    clu::write_buffer(c, dQ, sizeof(float) * n, Q.data());
    clu::write_buffer(c, dK, sizeof(float) * n, K_.data());
    clu::write_buffer(c, dV, sizeof(float) * n, V.data());

    clu::check(clSetKernelArg(k, 0, sizeof(int), &B), "arg B");
    clu::check(clSetKernelArg(k, 1, sizeof(int), &H), "arg H");
    clu::check(clSetKernelArg(k, 2, sizeof(int), &S), "arg S");
    clu::check(clSetKernelArg(k, 3, sizeof(int), &D), "arg D");
    clu::check(clSetKernelArg(k, 4, sizeof(cl_mem), &dQ), "arg Q");
    clu::check(clSetKernelArg(k, 5, sizeof(cl_mem), &dK), "arg K");
    clu::check(clSetKernelArg(k, 6, sizeof(cl_mem), &dV), "arg V");
    clu::check(clSetKernelArg(k, 7, sizeof(cl_mem), &dO), "arg O");

    size_t lws[3] = { (size_t)D, 1, 1 };
    size_t gws[3] = { (size_t)S * D, (size_t)H, (size_t)B };

    for (int i = 0; i < warmup; ++i) clu::run_kernel_ms(c, k, 3, gws, lws);

    double total = 0.0;
    for (int i = 0; i < iters; ++i) total += clu::run_kernel_ms(c, k, 3, gws, lws);
    const double ms = total / iters;

    clu::read_buffer(c, dO, sizeof(float) * n, O_dev.data());
    const float err = max_abs_err(O_dev, O_ref);

    // Cost model: 2*S*D FMAs per query for QKᵀ + 2*S*D for SV  = 4*S*D FLOPs / query.
    const double flops = 4.0 * (double)B * H * S * S * D;
    const double gflops = flops / (ms * 1.0e6);

    std::printf("  B=%d H=%d S=%-4d D=%-3d   %8.3f ms   %8.2f GFLOP/s   max|err|=%.2e\n",
                B, H, S, D, ms, gflops, err);

    clReleaseMemObject(dQ);
    clReleaseMemObject(dK);
    clReleaseMemObject(dV);
    clReleaseMemObject(dO);
}

}  // namespace

int main() {
    try {
        clu::Context c = clu::create_context(true);
        std::printf("device: %s\n", clu::device_name(c.device).c_str());

        cl_program prog = clu::build_program_from_file(
            c, std::string(KERNEL_DIR) + "/attention.cl",
            "-DMAX_D=128 -DMAX_S=1024");
        cl_kernel  k    = clu::create_kernel(prog, "attention_fused");

        struct Case { int B, H, S, D; };
        const Case cases[] = {
            { 1, 4,  128,  64 },
            { 2, 8,  256,  64 },
            { 1, 8,  512,  64 },
            { 1, 4, 1024,  64 },
            { 1, 8,  512, 128 },
        };
        std::printf("\n=== fused attention ===\n");
        for (auto& cc : cases) {
            run_case(c, k, cc.B, cc.H, cc.S, cc.D, /*warmup=*/2, /*iters=*/5);
        }

        clReleaseKernel(k);
        clReleaseProgram(prog);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
