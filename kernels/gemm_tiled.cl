#ifndef BLOCK
#define BLOCK 16
#endif

__kernel void gemm_tiled(const int M, const int N, const int K,
                         __global const float* A,
                         __global const float* B,
                         __global       float* C)
{
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int gx = get_group_id(0) * BLOCK + lx;
    const int gy = get_group_id(1) * BLOCK + ly;

    __local float As[BLOCK][BLOCK];
    __local float Bs[BLOCK][BLOCK];

    float acc = 0.0f;
    const int num_tiles = (K + BLOCK - 1) / BLOCK;

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * BLOCK + lx;
        const int b_row = t * BLOCK + ly;

        As[ly][lx] = (gy < M && a_col < K) ? A[gy * K + a_col] : 0.0f;
        Bs[ly][lx] = (b_row < K && gx < N) ? B[b_row * N + gx] : 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int k = 0; k < BLOCK; ++k) {
            acc = mad(As[ly][k], Bs[k][lx], acc);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (gy < M && gx < N) {
        C[gy * N + gx] = acc;
    }
}
