// Fused single-head attention:  O = softmax(Q Kᵀ / sqrt(D)) V
//
// One work-group per (batch, head, query_row).
// Work-items in a group cooperate over the head dimension D and the sequence
// dimension S, using local memory to stage Q, the score row, and reductions.
//
// Constraints (chosen for a portable, readable kernel — production code would
// tile over S in the FlashAttention style to lift the MAX_S limit):
//   - get_local_size(0) == D
//   - D is a power of two and D <= MAX_D
//   - S <= MAX_S
//
// Q, K, V, O are laid out as [B, H, S, D] row-major.

#ifndef MAX_D
#define MAX_D 128
#endif
#ifndef MAX_S
#define MAX_S 1024
#endif

__kernel void attention_fused(const int B, const int H, const int S, const int D,
                              __global const float* Q,
                              __global const float* K,
                              __global const float* V,
                              __global       float* O)
{
    const int q_row = get_group_id(0);
    const int h     = get_group_id(1);
    const int b     = get_group_id(2);
    const int tid   = get_local_id(0);
    const int wsz   = get_local_size(0);

    const int bh_base = ((b * H + h) * S) * D;
    const int q_off   = bh_base + q_row * D;

    __local float q_local[MAX_D];
    __local float reduce [MAX_D];
    __local float scores [MAX_S];
    __local float stat   [2];      // [0] = rowmax, [1] = rowsum

    q_local[tid] = (tid < D) ? Q[q_off + tid] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const float scale = 1.0f / sqrt((float)D);

    // Pass 1: scores[s] = dot(Q_row, K[s, :]) * scale.
    for (int s = 0; s < S; ++s) {
        const int k_off = bh_base + s * D;
        reduce[tid] = (tid < D) ? q_local[tid] * K[k_off + tid] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int off = wsz >> 1; off > 0; off >>= 1) {
            if (tid < off) reduce[tid] += reduce[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) scores[s] = reduce[0] * scale;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Pass 2a: rowmax via parallel reduction over scores[0..S).
    {
        float local_max = -INFINITY;
        for (int s = tid; s < S; s += wsz) local_max = fmax(local_max, scores[s]);
        reduce[tid] = local_max;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int off = wsz >> 1; off > 0; off >>= 1) {
            if (tid < off) reduce[tid] = fmax(reduce[tid], reduce[tid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) stat[0] = reduce[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Pass 2b: scores[s] := exp(scores[s] - rowmax),  rowsum := sum.
    {
        const float m = stat[0];
        for (int s = tid; s < S; s += wsz) scores[s] = exp(scores[s] - m);
        barrier(CLK_LOCAL_MEM_FENCE);

        float local_sum = 0.0f;
        for (int s = tid; s < S; s += wsz) local_sum += scores[s];
        reduce[tid] = local_sum;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int off = wsz >> 1; off > 0; off >>= 1) {
            if (tid < off) reduce[tid] += reduce[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) stat[1] = reduce[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Pass 3: O[q_row, d=tid] = sum_s (scores[s] / rowsum) * V[s, d].
    if (tid < D) {
        const float inv_l = 1.0f / stat[1];
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            acc = mad(scores[s], V[bh_base + s * D + tid], acc);
        }
        O[q_off + tid] = acc * inv_l;
    }
}
