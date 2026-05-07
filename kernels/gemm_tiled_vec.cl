// Register-blocked GEMM with coalesced loads and stores.
//
// Per work-group: BM x BN tile of C, BK-deep K-strip staged in local memory.
// Each work-item produces a TS x TS micro-tile of C in registers.
//
// Default tuning: BM=BN=32, BK=8, TS=4 → 8x8 work-items per group, 16 outputs
// per item, ~2 KB local memory.
//
// Output ownership is interleaved on the inner axis: thread (ly, lx) owns
// rows gy_base + ly*TS + i (i in [0, TS)) and cols gx_base + lx + j*WGx
// (j in [0, TS), WGx = BN/TS). This way consecutive work-items along axis 0
// touch consecutive columns of A's K-strip, B's BN row, and C — keeping every
// global access coalesced.

#ifndef BM
#define BM 32
#endif
#ifndef BN
#define BN 32
#endif
#ifndef BK
#define BK 8
#endif
#ifndef TS
#define TS 4
#endif

#define WGX (BN / TS)
#define WGY (BM / TS)

__kernel void gemm_tiled_vec(const int M, const int N, const int K,
                             __global const float* A,
                             __global const float* B,
                             __global       float* C)
{
    const int lx = get_local_id(0);   // 0 .. WGX-1
    const int ly = get_local_id(1);   // 0 .. WGY-1
    const int gx_base = get_group_id(0) * BN;
    const int gy_base = get_group_id(1) * BM;

    __local float As[BM][BK];
    __local float Bs[BK][BN];

    float acc[TS][TS];
    #pragma unroll
    for (int i = 0; i < TS; ++i)
        #pragma unroll
        for (int j = 0; j < TS; ++j)
            acc[i][j] = 0.0f;

    const int num_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {
        const int k_base = t * BK;

        // A tile: BM x BK.  WGY*WGX work-items load BM*BK elements,
        // (BM*BK)/(WGY*WGX) = TS each, all with consecutive-lx coalescing.
        #pragma unroll
        for (int i = 0; i < TS; ++i) {
            const int row_in_tile = ly * TS + i;
            const int row = gy_base + row_in_tile;
            const int col = k_base + lx;
            As[row_in_tile][lx] = (row < M && col < K) ? A[row * K + col] : 0.0f;
        }

        // B tile: BK x BN.  Thread (ly, lx) loads cols (lx + j*WGX) of row ly.
        #pragma unroll
        for (int j = 0; j < TS; ++j) {
            const int col_in_tile = lx + j * WGX;
            const int row = k_base + ly;
            const int col = gx_base + col_in_tile;
            Bs[ly][col_in_tile] = (row < K && col < N) ? B[row * N + col] : 0.0f;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a_reg[TS];
            float b_reg[TS];
            #pragma unroll
            for (int i = 0; i < TS; ++i) a_reg[i] = As[ly * TS + i][k];
            #pragma unroll
            for (int j = 0; j < TS; ++j) b_reg[j] = Bs[k][lx + j * WGX];

            #pragma unroll
            for (int i = 0; i < TS; ++i)
                #pragma unroll
                for (int j = 0; j < TS; ++j)
                    acc[i][j] = mad(a_reg[i], b_reg[j], acc[i][j]);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (int i = 0; i < TS; ++i) {
        const int row = gy_base + ly * TS + i;
        if (row >= M) continue;
        #pragma unroll
        for (int j = 0; j < TS; ++j) {
            const int col = gx_base + lx + j * WGX;
            if (col < N) C[row * N + col] = acc[i][j];
        }
    }
}
