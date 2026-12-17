#include "common.cuh"

// ============================================================================
// On-the-fly FP32 -> Q8_1 activation quantizer (32 threads = 1 block of 32)
// ============================================================================
extern "C" __global__ void quantize_f32_to_q8_1(
    const float* __restrict__ x,
    block_q8_1* __restrict__ y,
    int K
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int nb = K >> 5;
    if (blk >= nb) return;

    float v = x[(size_t)b * K + (blk << 5) + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }

    block_q8_1* out = &y[(size_t)b * nb + blk];
    out->qs[lane] = (int8_t)q;
    if (lane == 0) {
        out->ds = make_float2(d, d * (float)qsum);
    }
}

// ============================================================================
// Fused RMSNorm + Q8_1 Quantize
// ============================================================================
extern "C" __global__ void rms_norm_and_q8_1(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    block_q8_1* __restrict__ out_q8,
    int dim,
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    const float* xb = x + (size_t)b * dim;
    float* ob = out_f32 ? (out_f32 + (size_t)b * dim) : nullptr;
    int nb = dim >> 5;
    block_q8_1* qb = out_q8 + (size_t)b * nb;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = xb[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_buf[8];
    if (lane == 0) s_buf[warp_id] = ss;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < 8; ++i) total += s_buf[i];
        s_buf[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float scale = s_buf[0];

    for (int blk = warp_id; blk < nb; blk += 8) {
        int idx = (blk << 5) + lane;
        float v = xb[idx] * scale * w[idx];
        if (ob) ob[idx] = v;

        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        int qsum = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        }
        qb[blk].qs[lane] = (int8_t)q;
        if (lane == 0) {
            qb[blk].ds = make_float2(d, d * (float)qsum);
        }
    }
}

// ============================================================================
// Fused SwiGLU + Q8_1 Quantize
// ============================================================================
extern "C" __global__ void swiglu_and_q8_1(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    block_q8_1* __restrict__ out_q8,
    int K
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int nb = K >> 5;
    if (blk >= nb) return;

    size_t idx = (size_t)b * K + (blk << 5) + lane;
    float g = gate[idx];
    float v = (g / (1.0f + expf(-g))) * up[idx];

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }

    block_q8_1* out = &out_q8[(size_t)b * nb + blk];
    out->qs[lane] = (int8_t)q;
    if (lane == 0) {
        out->ds = make_float2(d, d * (float)qsum);
    }
}

// ============================================================================
// Fast GPU Token Embedding Lookup (inside CUDA Graph!)
// ============================================================================
extern "C" __global__ void embed_lookup_q4_K(
    const block_q4_K* __restrict__ table,
    const int* __restrict__ d_tok_id,
    float* __restrict__ out,
    int dim
) {
    int tok = d_tok_id[0];
    int nb = dim >> 8;
    const block_q4_K* row = table + (size_t)tok * nb;
    int tid = threadIdx.x;
    for (int b = 0; b < nb; ++b) {
        const block_q4_K* wb = &row[b];
        float d = __half2float(wb->d);
        float dmin = __half2float(wb->dmin);
        int chunk = tid >> 6;
        int in_chunk = tid & 63;
        int is_hi = in_chunk >> 5;
        int l = in_chunk & 31;
        uint8_t sc, m;
        get_scale_min_k4(chunk * 2 + is_hi, wb->scales, &sc, &m);
        uint8_t qbyte = wb->qs[chunk * 32 + l];
        int qv = is_hi ? (qbyte >> 4) : (qbyte & 0x0F);
        out[b * 256 + tid] = d * (float)sc * (float)qv - dmin * (float)m;
    }
}

extern "C" __global__ void embed_lookup_q6_K(
    const block_q6_K* __restrict__ table,
    const int* __restrict__ d_tok_id,
    float* __restrict__ out,
    int dim
) {
    int tok = d_tok_id[0];
    int nb = dim >> 8;
    const block_q6_K* row = table + (size_t)tok * nb;
    int tid = threadIdx.x;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K* wb = &row[b];
        float d = __half2float(wb->d);
        int half_idx = tid >> 7;
        int in_half = tid & 127;
        int part = in_half >> 5;
        int l = in_half & 31;
        int is = l >> 4;
        const uint8_t* ql = wb->ql + half_idx * 64 + ((part & 1) ? 32 : 0);
        const uint8_t* qh = wb->qh + half_idx * 32;
        const int8_t* sc = wb->scales + half_idx * 8;
        int lo = (part >= 2) ? (ql[l] >> 4) : (ql[l] & 0x0F);
        int hi = (qh[l] >> (part * 2)) & 3;
        int qv = (lo | (hi << 4)) - 32;
        out[b * 256 + tid] = d * (float)sc[part * 2 + is] * (float)qv;
    }
}

extern "C" __global__ void embed_lookup_q8_0(
    const block_q8_0* __restrict__ table,
    const int* __restrict__ d_tok_id,
    float* __restrict__ out,
    int dim
) {
    int tok = d_tok_id[0];
    int nb = dim >> 5;
    const block_q8_0* row = table + (size_t)tok * nb;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        int b = i >> 5;
        int j = i & 31;
        out[i] = __half2float(row[b].d) * (float)row[b].qs[j];
    }
}

extern "C" __global__ void embed_lookup_q4_0(
    const block_q4_0* __restrict__ table,
    const int* __restrict__ d_tok_id,
    float* __restrict__ out,
    int dim
) {
    int tok = d_tok_id[0];
    int nb = dim >> 5;
    const block_q4_0* row = table + (size_t)tok * nb;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        int b = i >> 5;
        int j = i & 31;
        uint8_t byte = row[b].qs[j & 15];
        int q = (j < 16) ? (byte & 0x0F) : (byte >> 4);
        out[i] = __half2float(row[b].d) * (float)(q - 8);
    }
}

extern "C" __global__ void embed_lookup_q5_0(
    const block_q5_0* __restrict__ table,
    const int* __restrict__ d_tok_id,
    float* __restrict__ out,
    int dim
) {
    int tok = d_tok_id[0];
    int nb = dim >> 5;
    const block_q5_0* row = table + (size_t)tok * nb;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        int b = i >> 5;
        int j = i & 31;
        uint32_t qh = load_u32_unaligned(row[b].qh);
        uint8_t byte = row[b].qs[j & 15];
        int q = ((j < 16) ? (byte & 0x0F) : (byte >> 4)) | (((qh >> j) & 1) << 4);
        out[i] = __half2float(row[b].d) * (float)(q - 16);
    }
}

// Pascal sm_61 Read-Only Cache (`LDG.E.CI`) branchless 2-byte-aligned 32-bit loader!
__device__ __forceinline__ uint32_t load_u32_2b(const void* p) {
    size_t addr = reinterpret_cast<size_t>(p);
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(addr & ~static_cast<size_t>(3u));
    uint32_t odd = (uint32_t)(addr & 2u);
    uint32_t lo = __ldg(&p32[0]);
    uint32_t hi = odd ? __ldg(&p32[1]) : 0u;
    return __funnelshift_r(lo, hi, odd << 3);
}

// ============================================================================
// 1. Q4_0 Fused GEMV
// ============================================================================
extern "C" __global__ void gemv_q4_0_q8_1(
    const block_q4_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    int nb = K >> 5;
    const block_q4_0* w_row = W + (size_t)row * nb;
    const block_q8_1* x_vec = X + (size_t)b * nb;

    float acc = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_q4_0* wb = &w_row[i];
        const block_q8_1* xb = &x_vec[i];
        float wd = __half2float(__ldg(&wb->d));
        float2 xds = __ldg(&xb->ds);
        const int* x4 = (const int*)xb->qs;
        int sumi = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t w4 = load_u32_2b(&wb->qs[j * 4]);
            sumi = __dp4a((int)(w4 & 0x0F0F0F0Fu), __ldg(&x4[j]), sumi);
            sumi = __dp4a((int)((w4 >> 4) & 0x0F0F0F0Fu), __ldg(&x4[j + 4]), sumi);
        }
        acc = fmaf(wd, fmaf(xds.x, (float)sumi, -8.0f * xds.y), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        size_t idx = (size_t)b * N + row;
        Y[idx] = add_to_y ? (Y[idx] + acc) : acc;
    }
}

// ============================================================================
// 2. Q5_0 Fused GEMV
// ============================================================================
extern "C" __global__ void gemv_q5_0_q8_1(
    const block_q5_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    int nb = K >> 5;
    const block_q5_0* w_row = W + (size_t)row * nb;
    const block_q8_1* x_vec = X + (size_t)b * nb;

    float acc = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_q5_0* wb = &w_row[i];
        const block_q8_1* xb = &x_vec[i];
        float wd = __half2float(__ldg(&wb->d));
        float2 xds = __ldg(&xb->ds);
        uint32_t qh = load_u32_2b(wb->qh);

        int sumi = 0;
        const int* x4 = (const int*)xb->qs;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int base = j * 4;
            uint32_t w4 = load_u32_2b(&wb->qs[base]);
            uint32_t h0 =
                (((qh >> (base + 0)) & 1u) << 4) |
                (((qh >> (base + 1)) & 1u) << 12) |
                (((qh >> (base + 2)) & 1u) << 20) |
                (((qh >> (base + 3)) & 1u) << 28);
            uint32_t h1 =
                (((qh >> (base + 16)) & 1u) << 4) |
                (((qh >> (base + 17)) & 1u) << 12) |
                (((qh >> (base + 18)) & 1u) << 20) |
                (((qh >> (base + 19)) & 1u) << 28);
            sumi = __dp4a((int)((w4 & 0x0F0F0F0Fu) | h0), __ldg(&x4[j]), sumi);
            sumi = __dp4a((int)(((w4 >> 4) & 0x0F0F0F0Fu) | h1), __ldg(&x4[j + 4]), sumi);
        }
        acc = fmaf(wd, fmaf(xds.x, (float)sumi, -16.0f * xds.y), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        size_t idx = (size_t)b * N + row;
        Y[idx] = add_to_y ? (Y[idx] + acc) : acc;
    }
}

// ============================================================================
// 3. Q8_0 Fused GEMV — Zero-Shuffle Branchless 8-Block (272B Contiguous) LDG.E.32!
// 4 lanes/block (8 bytes = 2x dp4a per lane), 100% coalesced, 0 shfl_sync, 0 divergence,
// 100% active lanes even at K=256 (hc_up) & K=512 (shexp_down)!
// ============================================================================
__device__ __forceinline__ void q8_0_load_8blks_branchless(
    const block_q8_0* __restrict__ w_blk8,
    int b_id,
    int q8,
    float& out_wd,
    int& out_w0,
    int& out_w1
) {
    const block_q8_0* wb = w_blk8 + b_id;
    out_wd = __half2float(__ldg(&wb->d));
    int wi = (b_id * 34 + 2 + (q8 << 3)) >> 2;
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(w_blk8);
    uint32_t a = __ldg(&p32[wi]);
    uint32_t b = __ldg(&p32[wi + 1]);
    uint32_t c = ((b_id & 1) == 0) ? __ldg(&p32[wi + 2]) : 0u;
    int sh = ((b_id & 1) ^ 1) << 4; // 16 if even block (2 mod 4), 0 if odd block (0 mod 4)
    out_w0 = (int)__funnelshift_r(a, b, sh);
    out_w1 = (int)__funnelshift_r(b, c, sh);
}

// Dedicated ultra-lean B=1 2-Row Paired Zero-Shuffle Coalesced Q8_0 GEMV (100% occupancy!)
// Grid: ((N + 7) / 8, 1, 1), Block: 128 (4 warps x 2 rows)
extern "C" __global__ void gemv_q8_0_b1_q8_1(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (warp_id << 1);
    if (row0 >= N) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < N);

    int nb = K >> 5;
    const block_q8_0* w_row0 = W + (size_t)row0 * nb;
    const block_q8_0* w_row1 = W + (size_t)row1 * nb;

    float acc0 = 0.0f, acc1 = 0.0f;
    if ((nb & 7) == 0 && ((((size_t)w_row0) & 3u) == 0)) {
        int b_id = lane >> 2;
        int q8 = lane & 3;
        for (int i = 0; i < nb; i += 8) {
            const block_q8_1* xb = &X[i + b_id];
            float xd = __ldg(&xb->ds.x);
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);

            float wd0; int w0_0, w1_0;
            q8_0_load_8blks_branchless(w_row0 + i, b_id, q8, wd0, w0_0, w1_0);
            acc0 = fmaf(wd0 * xd, (float)__dp4a(w0_0, x8.x, __dp4a(w1_0, x8.y, 0)), acc0);

            if (has1) {
                float wd1; int w0_1, w1_1;
                q8_0_load_8blks_branchless(w_row1 + i, b_id, q8, wd1, w0_1, w1_1);
                acc1 = fmaf(wd1 * xd, (float)__dp4a(w0_1, x8.x, __dp4a(w1_1, x8.y, 0)), acc1);
            }
        }
    } else {
        for (int i = lane; i < nb; i += 32) {
            const block_q8_1* xb = &X[i];
            float xd = __ldg(&xb->ds.x);
            const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
            int2 xa = __ldg(&x2[0]);
            int2 xb2 = __ldg(&x2[1]);
            int2 xc = __ldg(&x2[2]);
            int2 xd2 = __ldg(&x2[3]);
            {
                const block_q8_0* wb = &w_row0[i];
                float wd = __half2float(__ldg(&wb->d));
                int s = __dp4a((int)load_u32_2b(&wb->qs[0]),  xa.x,
                        __dp4a((int)load_u32_2b(&wb->qs[4]),  xa.y,
                        __dp4a((int)load_u32_2b(&wb->qs[8]),  xb2.x,
                        __dp4a((int)load_u32_2b(&wb->qs[12]), xb2.y,
                        __dp4a((int)load_u32_2b(&wb->qs[16]), xc.x,
                        __dp4a((int)load_u32_2b(&wb->qs[20]), xc.y,
                        __dp4a((int)load_u32_2b(&wb->qs[24]), xd2.x,
                        __dp4a((int)load_u32_2b(&wb->qs[28]), xd2.y, 0))))))));
                acc0 = fmaf(wd * xd, (float)s, acc0);
            }
            if (has1) {
                const block_q8_0* wb = &w_row1[i];
                float wd = __half2float(__ldg(&wb->d));
                int s = __dp4a((int)load_u32_2b(&wb->qs[0]),  xa.x,
                        __dp4a((int)load_u32_2b(&wb->qs[4]),  xa.y,
                        __dp4a((int)load_u32_2b(&wb->qs[8]),  xb2.x,
                        __dp4a((int)load_u32_2b(&wb->qs[12]), xb2.y,
                        __dp4a((int)load_u32_2b(&wb->qs[16]), xc.x,
                        __dp4a((int)load_u32_2b(&wb->qs[20]), xc.y,
                        __dp4a((int)load_u32_2b(&wb->qs[24]), xd2.x,
                        __dp4a((int)load_u32_2b(&wb->qs[28]), xd2.y, 0))))))));
                acc1 = fmaf(wd * xd, (float)s, acc1);
            }
        }
    }
    acc0 = warp_reduce_sum(acc0);
    if (has1) acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        if (bias) acc0 += bias[row0];
        Y[row0] = add_to_y ? (Y[row0] + acc0) : acc0;
        if (has1) {
            if (bias) acc1 += bias[row1];
            Y[row1] = add_to_y ? (Y[row1] + acc1) : acc1;
        }
    }
}

// Single-grid Fused Dual Gate + Up Q8_0 (B=1, 2-row paired, 128B-coalesced!)
// Grid: ((2 * N + 7) / 8, 1, 1), Block: 128 — fuses Qwen4 shexp_gate + shexp_up into 1 launch!
extern "C" __global__ void gemv_gate_up_dual_q8_0_b1(
    const block_q8_0* __restrict__ Wg,
    const block_q8_0* __restrict__ Wu,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row0 = (blockIdx.x << 3) + (warp_id << 1);
    if (g_row0 >= 2 * N) return;
    bool is_up = (g_row0 >= N);
    int row0 = is_up ? (g_row0 - N) : g_row0;
    const block_q8_0* W = is_up ? Wu : Wg;
    float* Y = is_up ? UpOut : GateOut;
    int row1 = row0 + 1;
    bool has1 = (row1 < N);

    int nb = K >> 5;
    const block_q8_0* w_row0 = W + (size_t)row0 * nb;
    const block_q8_0* w_row1 = W + (size_t)row1 * nb;

    float acc0 = 0.0f, acc1 = 0.0f;
    if ((nb & 7) == 0 && ((((size_t)w_row0) & 3u) == 0)) {
        int b_id = lane >> 2;
        int q8 = lane & 3;
        for (int i = 0; i < nb; i += 8) {
            const block_q8_1* xb = &X[i + b_id];
            float xd = __ldg(&xb->ds.x);
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);

            float wd0; int w0_0, w1_0;
            q8_0_load_8blks_branchless(w_row0 + i, b_id, q8, wd0, w0_0, w1_0);
            acc0 = fmaf(wd0 * xd, (float)__dp4a(w0_0, x8.x, __dp4a(w1_0, x8.y, 0)), acc0);

            if (has1) {
                float wd1; int w0_1, w1_1;
                q8_0_load_8blks_branchless(w_row1 + i, b_id, q8, wd1, w0_1, w1_1);
                acc1 = fmaf(wd1 * xd, (float)__dp4a(w0_1, x8.x, __dp4a(w1_1, x8.y, 0)), acc1);
            }
        }
    } else {
        for (int i = lane; i < nb; i += 32) {
            const block_q8_1* xb = &X[i];
            float xd = __ldg(&xb->ds.x);
            const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
            int2 xa = __ldg(&x2[0]), xb2 = __ldg(&x2[1]), xc = __ldg(&x2[2]), xd2 = __ldg(&x2[3]);
            const block_q8_0* wb0 = &w_row0[i];
            float wd0 = __half2float(__ldg(&wb0->d));
            int s0 = __dp4a((int)load_u32_2b(&wb0->qs[0]), xa.x, __dp4a((int)load_u32_2b(&wb0->qs[4]), xa.y,
                     __dp4a((int)load_u32_2b(&wb0->qs[8]), xb2.x, __dp4a((int)load_u32_2b(&wb0->qs[12]), xb2.y,
                     __dp4a((int)load_u32_2b(&wb0->qs[16]), xc.x, __dp4a((int)load_u32_2b(&wb0->qs[20]), xc.y,
                     __dp4a((int)load_u32_2b(&wb0->qs[24]), xd2.x, __dp4a((int)load_u32_2b(&wb0->qs[28]), xd2.y, 0))))))));
            acc0 = fmaf(wd0 * xd, (float)s0, acc0);
            if (has1) {
                const block_q8_0* wb1 = &w_row1[i];
                float wd1 = __half2float(__ldg(&wb1->d));
                int s1 = __dp4a((int)load_u32_2b(&wb1->qs[0]), xa.x, __dp4a((int)load_u32_2b(&wb1->qs[4]), xa.y,
                         __dp4a((int)load_u32_2b(&wb1->qs[8]), xb2.x, __dp4a((int)load_u32_2b(&wb1->qs[12]), xb2.y,
                         __dp4a((int)load_u32_2b(&wb1->qs[16]), xc.x, __dp4a((int)load_u32_2b(&wb1->qs[20]), xc.y,
                         __dp4a((int)load_u32_2b(&wb1->qs[24]), xd2.x, __dp4a((int)load_u32_2b(&wb1->qs[28]), xd2.y, 0))))))));
                acc1 = fmaf(wd1 * xd, (float)s1, acc1);
            }
        }
    }
    acc0 = warp_reduce_sum(acc0);
    if (has1) acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        Y[row0] = acc0;
        if (has1) Y[row1] = acc1;
    }
}

template <int BB>
__device__ __forceinline__ void gemv_q8_0_q8_1_body(
    const block_q8_0* __restrict__ w_row,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int row,
    int b_tile,
    int N,
    int nb,
    int add_to_y,
    int lane
) {
    float acc[BB];
    #pragma unroll
    for (int bb = 0; bb < BB; ++bb) acc[bb] = 0.0f;

    if ((nb & 7) == 0 && ((((size_t)w_row) & 3u) == 0)) {
        int b_id = lane >> 2;
        int q8 = lane & 3;
        for (int i = 0; i < nb; i += 8) {
            float wd; int w0, w1;
            q8_0_load_8blks_branchless(w_row + i, b_id, q8, wd, w0, w1);
            #pragma unroll
            for (int bb = 0; bb < BB; ++bb) {
                const block_q8_1* xb = &X[(size_t)(b_tile + bb) * nb + i + b_id];
                int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);
                acc[bb] = fmaf(wd * __ldg(&xb->ds.x), (float)__dp4a(w0, x8.x, __dp4a(w1, x8.y, 0)), acc[bb]);
            }
        }
    } else {
        for (int i = lane; i < nb; i += 32) {
            const block_q8_0* wb = &w_row[i];
            float wd = __half2float(__ldg(&wb->d));
            int wv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                wv[j] = (int)load_u32_2b(&wb->qs[j * 4]);
            }
            #pragma unroll
            for (int bb = 0; bb < BB; ++bb) {
                const block_q8_1* xb = &X[(size_t)(b_tile + bb) * nb + i];
                const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
                int2 xa = __ldg(&x2[0]);
                int2 xb2 = __ldg(&x2[1]);
                int2 xc = __ldg(&x2[2]);
                int2 xd2 = __ldg(&x2[3]);
                int sumi = __dp4a(wv[0], xa.x, __dp4a(wv[1], xa.y,
                           __dp4a(wv[2], xb2.x, __dp4a(wv[3], xb2.y,
                           __dp4a(wv[4], xc.x, __dp4a(wv[5], xc.y,
                           __dp4a(wv[6], xd2.x, __dp4a(wv[7], xd2.y, 0))))))));
                acc[bb] = fmaf(wd * __ldg(&xb->ds.x), (float)sumi, acc[bb]);
            }
        }
    }
    float bv = bias ? bias[row] : 0.0f;
    #pragma unroll
    for (int bb = 0; bb < BB; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) {
            v += bv;
            size_t idx = (size_t)(b_tile + bb) * N + row;
            Y[idx] = add_to_y ? (Y[idx] + v) : v;
        }
    }
}

extern "C" __global__ void gemv_q8_0_q8_1(
    const block_q8_0* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b_tile = blockIdx.y * 8;
    if (row >= N) return;

    int nb = K >> 5;
    const block_q8_0* w_row = W + (size_t)row * nb;
    int b_rem = B - b_tile;
    if (b_rem > 8) b_rem = 8;

    switch (b_rem) {
        case 1: gemv_q8_0_q8_1_body<1>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
        case 2: gemv_q8_0_q8_1_body<2>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
        case 3: gemv_q8_0_q8_1_body<3>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
        case 4: gemv_q8_0_q8_1_body<4>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
        case 5: gemv_q8_0_q8_1_body<5>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
        case 6: gemv_q8_0_q8_1_body<6>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
        case 7: gemv_q8_0_q8_1_body<7>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
        default: gemv_q8_0_q8_1_body<8>(w_row, X, Y, bias, row, b_tile, N, nb, add_to_y, lane); break;
    }
}

// ============================================================================
// 4. MXFP4 Fused GEMV
// ============================================================================
extern "C" __global__ void gemv_mxfp4_f32(
    const block_mxfp4* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    int nb = K >> 5;
    const block_mxfp4* w_row = W + (size_t)row * nb;
    const float* x_vec = X + (size_t)b * K;

    float acc = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_mxfp4 wb = w_row[i];
        float d = e8m0_to_fp32_half(wb.e);
        const float* xp = x_vec + (i << 5);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wb.qs[j];
            sum = fmaf((float)KVALUES_MXFP4[byte & 0x0F], __ldg(&xp[j]), sum);
            sum = fmaf((float)KVALUES_MXFP4[byte >> 4], __ldg(&xp[j + 16]), sum);
        }
        acc = fmaf(d, sum, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        size_t idx = (size_t)b * N + row;
        Y[idx] = add_to_y ? (Y[idx] + acc) : acc;
    }
}

// ============================================================================
// 5. Q4_K — 100% OCCUPANCY (0 SMEM), LDG.E.128 (uint4), TRUE WEIGHT-REUSE BATCHED GEMM!
// For B=1: identical 100%-occupancy register count (~36 regs) -> 110-154+ T/s!
// For B=2..8 (speculative verification / prefill): loads EVERY weight block ONCE
// from GDDR6 and dots against all B activation vectors -> B-times effective BW!!
// Grid: (ceil(N / 4), 1, 1) when B <= 8; passes `batch` as parameter!
// ============================================================================
// Dedicated 100%-Occupancy (<= 34 regs, 0 stack) B=1 LDG.E.128 (uint4) Q4_K GEMV!
// Grid: ((N + 3) / 4, 1, 1), Block: 128 (4 warps x 1 row)
extern "C" __global__ void gemv_q4_K_b1_q8_1(
    const block_q4_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    const block_q4_K* w_row = W + (size_t)row * nb_k;

    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    float acc = 0.0f;
    for (int i = blk_off; i < nb_k; i += 4) {
        const block_q4_K* wb = &w_row[i];
        uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
        uint4 hdr = __ldg((const uint4*)wb);
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);

        const block_q8_1* xb0 = &X[i * 8 + sb_lo];
        const block_q8_1* xb1 = &X[i * 8 + sb_hi];
        int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
        int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
        int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
        int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

        int dot0 = __dp4a((int)(w16.x & 0x0F0F0F0Fu), x0a.x, __dp4a((int)(w16.y & 0x0F0F0F0Fu), x0a.y,
                   __dp4a((int)(w16.z & 0x0F0F0F0Fu), x0b.x, __dp4a((int)(w16.w & 0x0F0F0F0Fu), x0b.y, 0))));
        int dot1 = __dp4a((int)((w16.x >> 4) & 0x0F0F0F0Fu), x1a.x, __dp4a((int)((w16.y >> 4) & 0x0F0F0F0Fu), x1a.y,
                   __dp4a((int)((w16.z >> 4) & 0x0F0F0F0Fu), x1b.x, __dp4a((int)((w16.w >> 4) & 0x0F0F0F0Fu), x1b.y, 0))));

        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);
        acc = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc);
        acc = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc);
        if (half_c == 0) {
            acc = fmaf(-dmin * (float)m0, xds0.y, acc);
            acc = fmaf(-dmin * (float)m1, xds1.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        Y[row] = add_to_y ? (Y[row] + acc) : acc;
    }
}

// Single-grid Fused Dual Gate + Up Q4_K (B=1, 100% occ <= 36 regs, LDG.E.128, 0 stack!)
// Grid: ((2 * N + 3) / 4, 1, 1), Block: 128 — eliminates 1 full launch/layer & keeps X L2-hot!
extern "C" __global__ void gemv_gate_up_dual_q4_K_b1(
    const block_q4_K* __restrict__ Wg,
    const block_q4_K* __restrict__ Wu,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = (blockIdx.x << 2) + warp_id;
    if (g_row >= 2 * N) return;

    bool is_up = (g_row >= N);
    int row = is_up ? (g_row - N) : g_row;
    const block_q4_K* W = is_up ? Wu : Wg;
    float* Y = is_up ? UpOut : GateOut;

    int nb_k = K >> 8;
    const block_q4_K* w_row = W + (size_t)row * nb_k;
    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    float acc = 0.0f;
    for (int i = blk_off; i < nb_k; i += 4) {
        const block_q4_K* wb = &w_row[i];
        uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
        uint4 hdr = __ldg((const uint4*)wb);
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);

        const block_q8_1* xb0 = &X[i * 8 + sb_lo];
        const block_q8_1* xb1 = &X[i * 8 + sb_hi];
        int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
        int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
        int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
        int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

        int dot0 = __dp4a((int)(w16.x & 0x0F0F0F0Fu), x0a.x, __dp4a((int)(w16.y & 0x0F0F0F0Fu), x0a.y,
                   __dp4a((int)(w16.z & 0x0F0F0F0Fu), x0b.x, __dp4a((int)(w16.w & 0x0F0F0F0Fu), x0b.y, 0))));
        int dot1 = __dp4a((int)((w16.x >> 4) & 0x0F0F0F0Fu), x1a.x, __dp4a((int)((w16.y >> 4) & 0x0F0F0F0Fu), x1a.y,
                   __dp4a((int)((w16.z >> 4) & 0x0F0F0F0Fu), x1b.x, __dp4a((int)((w16.w >> 4) & 0x0F0F0F0Fu), x1b.y, 0))));

        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);
        acc = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc);
        acc = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc);
        if (half_c == 0) {
            acc = fmaf(-dmin * (float)m0, xds0.y, acc);
            acc = fmaf(-dmin * (float)m1, xds1.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void gemv_q4_K_q8_1(
    const block_q4_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b_tile = blockIdx.y * 8;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q4_K* w_row = W + (size_t)row * nb_k;

    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    int b_rem = B - b_tile;
    if (b_rem > 8) b_rem = 8;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int i = blk_off; i < nb_k; i += 4) {
        const block_q4_K* wb = &w_row[i];
        uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
        uint4 hdr = __ldg((const uint4*)wb);
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd);
        float dmin = __high2float(dd);

        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
        float d_sc0 = d * (float)sc0;
        float d_sc1 = d * (float)sc1;
        float dm0 = -dmin * (float)m0;
        float dm1 = -dmin * (float)m1;

        int wl0 = (int)(w16.x & 0x0F0F0F0Fu), wl1 = (int)(w16.y & 0x0F0F0F0Fu);
        int wl2 = (int)(w16.z & 0x0F0F0F0Fu), wl3 = (int)(w16.w & 0x0F0F0F0Fu);
        int wh0 = (int)((w16.x >> 4) & 0x0F0F0F0Fu), wh1 = (int)((w16.y >> 4) & 0x0F0F0F0Fu);
        int wh2 = (int)((w16.z >> 4) & 0x0F0F0F0Fu), wh3 = (int)((w16.w >> 4) & 0x0F0F0F0Fu);

        for (int bb = 0; bb < b_rem; ++bb) {
            const block_q8_1* x_ptr = X + (size_t)(b_tile + bb) * nb_8;
            const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
            int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
            int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
            int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
            int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

            int dot0 = __dp4a(wl0, x0a.x, __dp4a(wl1, x0a.y, __dp4a(wl2, x0b.x, __dp4a(wl3, x0b.y, 0))));
            int dot1 = __dp4a(wh0, x1a.x, __dp4a(wh1, x1a.y, __dp4a(wh2, x1b.x, __dp4a(wh3, x1b.y, 0))));
            float2 xds0 = __ldg(&xb0->ds);
            float2 xds1 = __ldg(&xb1->ds);
            acc[bb] = fmaf(d_sc0 * xds0.x, (float)dot0, acc[bb]);
            acc[bb] = fmaf(d_sc1 * xds1.x, (float)dot1, acc[bb]);
            if (half_c == 0) {
                acc[bb] = fmaf(dm0, xds0.y, acc[bb]);
                acc[bb] = fmaf(dm1, xds1.y, acc[bb]);
            }
        }
    }
    float bv = bias ? bias[row] : 0.0f;
    for (int bb = 0; bb < b_rem; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) {
            v += bv;
            size_t idx = (size_t)(b_tile + bb) * N + row;
            Y[idx] = add_to_y ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// 6. Q6_K — Dedicated 100%-Occupancy (<= 32 regs) Single-dp4a Sign-Xor B=1 + Batched GEMM!
//    Uses exact algebra `((q_u6 << 2) ^ 0x80808080) = 4 * (q_u6 - 32)` in signed int8
//    to cut `__dp4a` instructions in HALF (4 -> 2) and SFU `int->float` conversions in HALF!
// ============================================================================
extern "C" __global__ void gemv_q6_K_b1_q8_1(
    const block_q6_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    const block_q6_K* w_row = W + (size_t)row * nb_k;

    int half_l   = lane >> 4;
    int hl       = lane & 15;
    int sh       = hl >> 3;
    int pos4     = hl & 7;
    int hi16     = pos4 >> 2;
    int sbl      = half_l * 4 + sh;
    int sbh      = sbl + 2;
    int qsl      = sh * 2;
    int qsh      = (sh + 2) * 2;
    int scl      = half_l * 8 + sh * 2 + hi16;
    int sch      = half_l * 8 + (sh + 2) * 2 + hi16;
    int ql_off   = half_l * 64 + sh * 32 + pos4 * 4;
    int qh_off   = half_l * 32 + pos4 * 4;

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q6_K* wb = &w_row[i];
        float d4 = 0.25f * __half2float(__ldg(&wb->d));
        int sc_lo = (int)__ldg(&wb->scales[scl]);
        int sc_hi = (int)__ldg(&wb->scales[sch]);
        uint32_t l4 = load_u32_2b(wb->ql + ql_off);
        uint32_t h4 = load_u32_2b(wb->qh + qh_off);
        int q_lo4 = (int)((((l4 & 0x0F0F0F0Fu) << 2) | (((h4 >> qsl) & 0x03030303u) << 6)) ^ 0x80808080u);
        int q_hi4 = (int)(((((l4 >> 4) & 0x0F0F0F0Fu) << 2) | (((h4 >> qsh) & 0x03030303u) << 6)) ^ 0x80808080u);
        const block_q8_1* xb_lo = &X[i * 8 + sbl];
        const block_q8_1* xb_hi = &X[i * 8 + sbh];
        int x_lo = __ldg(((const int*)xb_lo->qs) + pos4);
        int x_hi = __ldg(((const int*)xb_hi->qs) + pos4);
        int sdot_lo = sc_lo * __dp4a(q_lo4, x_lo, 0);
        int sdot_hi = sc_hi * __dp4a(q_hi4, x_hi, 0);
        float part = fmaf(__ldg(&xb_lo->ds.x), (float)sdot_lo, __ldg(&xb_hi->ds.x) * (float)sdot_hi);
        acc = fmaf(d4, part, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        Y[row] = add_to_y ? (Y[row] + acc) : acc;
    }
}

template <int BB>
__device__ __forceinline__ void gemv_q6_K_q8_1_body(
    const block_q6_K* __restrict__ w_row,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int row,
    int b_tile,
    int N,
    int nb_k,
    int nb_8,
    int add_to_y,
    int lane
) {
    int half_l   = lane >> 4;
    int hl       = lane & 15;
    int sh       = hl >> 3;
    int pos4     = hl & 7;
    int hi16     = pos4 >> 2;
    int sbl      = half_l * 4 + sh;
    int sbh      = sbl + 2;
    int qsl      = sh * 2;
    int qsh      = (sh + 2) * 2;
    int scl      = half_l * 8 + sh * 2 + hi16;
    int sch      = half_l * 8 + (sh + 2) * 2 + hi16;
    int ql_off   = half_l * 64 + sh * 32 + pos4 * 4;
    int qh_off   = half_l * 32 + pos4 * 4;

    float acc[BB];
    #pragma unroll
    for (int bb = 0; bb < BB; ++bb) acc[bb] = 0.0f;

    for (int i = 0; i < nb_k; ++i) {
        const block_q6_K* wb = &w_row[i];
        float d4 = 0.25f * __half2float(__ldg(&wb->d));
        int sc_lo = (int)__ldg(&wb->scales[scl]);
        int sc_hi = (int)__ldg(&wb->scales[sch]);
        uint32_t l4 = load_u32_2b(wb->ql + ql_off);
        uint32_t h4 = load_u32_2b(wb->qh + qh_off);
        int q_lo4 = (int)((((l4 & 0x0F0F0F0Fu) << 2) | (((h4 >> qsl) & 0x03030303u) << 6)) ^ 0x80808080u);
        int q_hi4 = (int)(((((l4 >> 4) & 0x0F0F0F0Fu) << 2) | (((h4 >> qsh) & 0x03030303u) << 6)) ^ 0x80808080u);

        #pragma unroll
        for (int bb = 0; bb < BB; ++bb) {
            const block_q8_1* x_ptr = X + (size_t)(b_tile + bb) * nb_8;
            const block_q8_1* xb_lo = &x_ptr[i * 8 + sbl];
            const block_q8_1* xb_hi = &x_ptr[i * 8 + sbh];
            int x_lo = __ldg(((const int*)xb_lo->qs) + pos4);
            int x_hi = __ldg(((const int*)xb_hi->qs) + pos4);
            int sdot_lo = sc_lo * __dp4a(q_lo4, x_lo, 0);
            int sdot_hi = sc_hi * __dp4a(q_hi4, x_hi, 0);
            float part = fmaf(__ldg(&xb_lo->ds.x), (float)sdot_lo, __ldg(&xb_hi->ds.x) * (float)sdot_hi);
            acc[bb] = fmaf(d4, part, acc[bb]);
        }
    }
    float bv = bias ? bias[row] : 0.0f;
    #pragma unroll
    for (int bb = 0; bb < BB; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) {
            v += bv;
            size_t idx = (size_t)(b_tile + bb) * N + row;
            Y[idx] = add_to_y ? (Y[idx] + v) : v;
        }
    }
}

extern "C" __global__ void gemv_q6_K_q8_1(
    const block_q6_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b_tile = blockIdx.y * 8;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q6_K* w_row = W + (size_t)row * nb_k;
    int b_rem = B - b_tile;
    if (b_rem > 8) b_rem = 8;

    switch (b_rem) {
        case 1: gemv_q6_K_q8_1_body<1>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
        case 2: gemv_q6_K_q8_1_body<2>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
        case 3: gemv_q6_K_q8_1_body<3>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
        case 4: gemv_q6_K_q8_1_body<4>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
        case 5: gemv_q6_K_q8_1_body<5>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
        case 6: gemv_q6_K_q8_1_body<6>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
        case 7: gemv_q6_K_q8_1_body<7>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
        default: gemv_q6_K_q8_1_body<8>(w_row, X, Y, bias, row, b_tile, N, nb_k, nb_8, add_to_y, lane); break;
    }
}

// ============================================================================
// 7. Q2_K — Dedicated 100%-Occupancy B=1 + Batched GEMM!
// ============================================================================
extern "C" __global__ void gemv_q2_K_b1_q8_1(
    const block_q2_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    const block_q2_K* w_row = W + (size_t)row * nb_k;
    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);
    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q2_K* wb = &w_row[i];
        float d = __half2float(__ldg(&wb->d));
        float dmin = __half2float(__ldg(&wb->dmin));
        uint8_t sc = __ldg(&wb->scales[sc_idx]);
        float dl = d * (float)(sc & 0x0F);
        float ml = dmin * (float)(sc >> 4);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(wb->qs + half_l * 32 + pos8);
        uint32_t w0 = __ldg(&qp[0]);
        uint32_t w1 = __ldg(&qp[1]);
        int q0 = (int)((w0 >> j_shift) & 0x03030303u);
        int q1 = (int)((w1 >> j_shift) & 0x03030303u);
        const block_q8_1* xb = &X[i * 8 + sb];
        int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
        int dot  = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0));
        int xsum = __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
        acc = fmaf(__ldg(&xb->ds.x), dl * (float)dot - ml * (float)xsum, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        Y[row] = add_to_y ? (Y[row] + acc) : acc;
    }
}

extern "C" __global__ void gemv_q2_K_q8_1(
    const block_q2_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b_tile = blockIdx.y * 8;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q2_K* w_row = W + (size_t)row * nb_k;

    int sb_lane  = lane & 15;
    int blk_off  = lane >> 4;
    int half_idx = sb_lane >> 3;
    int pos4     = sb_lane & 7;
    int is_hi16  = pos4 >> 2;

    int b_rem = B - b_tile;
    if (b_rem > 8) b_rem = 8;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int i = blk_off; i < nb_k; i += 2) {
        const block_q2_K* wb = &w_row[i];
        float d = __half2float(__ldg(&wb->d));
        float dmin = __half2float(__ldg(&wb->dmin));
        uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + sb_lane);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int sb = half_idx * 4 + j;
            uint8_t sc = __ldg(&wb->scales[sb * 2 + is_hi16]);
            float dl = d * (float)(sc & 0x0F);
            float ml = dmin * (float)(sc >> 4);
            int q4 = (int)((w4 >> (j * 2)) & 0x03030303u);
            for (int bb = 0; bb < b_rem; ++bb) {
                const block_q8_1* xb = &X[(size_t)(b_tile + bb) * nb_8 + i * 8 + sb];
                int x4 = __ldg(((const int*)xb->qs) + pos4);
                int dot = __dp4a(q4, x4, 0);
                int xsum = __dp4a(0x01010101, x4, 0);
                acc[bb] = fmaf(__ldg(&xb->ds.x), dl * (float)dot - ml * (float)xsum, acc[bb]);
            }
        }
    }
    float bv = bias ? bias[row] : 0.0f;
    for (int bb = 0; bb < b_rem; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) {
            v += bv;
            size_t idx = (size_t)(b_tile + bb) * N + row;
            Y[idx] = add_to_y ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// 8. Q3_K — Dedicated 100%-Occupancy B=1 + Batched GEMM!
// ============================================================================
extern "C" __global__ void gemv_q3_K_b1_q8_1(
    const block_q3_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    const block_q3_K* w_row = W + (size_t)row * nb_k;
    const uint32_t km1 = 0x03030303u;
    const uint32_t km2 = 0x0f0f0f0fu;

    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);
    int u_idx = sc_idx >> 2;
    int a_off = (u_idx & 1) << 2;
    int a_sh  = (u_idx & 2) << 1;
    int t_sh  = u_idx << 1;
    int b_sh  = (sc_idx & 3) << 3;

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q3_K* wb = &w_row[i];
        float d_all = __half2float(__ldg(&wb->d));
        uint32_t a_w = load_u32_2b(wb->scales + a_off);
        uint32_t tmp = load_u32_2b(wb->scales + 8);
        uint32_t sc_w = ((a_w >> a_sh) & km2) | (((tmp >> t_sh) & km1) << 4);
        int sc_val = (int)((sc_w >> b_sh) & 0xFFu) - 32;
        float dl = d_all * (float)sc_val;

        const uint8_t* qp = wb->qs + half_l * 32 + pos8;
        const uint8_t* hp = wb->hmask + pos8;
        uint32_t w0 = load_u32_2b(qp);
        uint32_t w1 = load_u32_2b(qp + 4);
        uint32_t h0 = load_u32_2b(hp);
        uint32_t h1 = load_u32_2b(hp + 4);
        int q0 = (int)(((w0 >> j_shift) & 0x03030303u) | (((h0 >> sb) & 0x01010101u) << 2));
        int q1 = (int)(((w1 >> j_shift) & 0x03030303u) | (((h1 >> sb) & 0x01010101u) << 2));

        const block_q8_1* xb = &X[i * 8 + sb];
        int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
        int dot = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0))
                - 4 * __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
        acc = fmaf(dl * __ldg(&xb->ds.x), (float)dot, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        Y[row] = add_to_y ? (Y[row] + acc) : acc;
    }
}

extern "C" __global__ void gemv_q3_K_q8_1(
    const block_q3_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b_tile = blockIdx.y * 8;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q3_K* w_row = W + (size_t)row * nb_k;

    int sb_lane  = lane & 15;
    int blk_off  = lane >> 4;
    int half_idx = sb_lane >> 3;
    int pos4     = sb_lane & 7;
    int is_hi16  = pos4 >> 2;

    int b_rem = B - b_tile;
    if (b_rem > 8) b_rem = 8;

    const uint32_t km1 = 0x03030303u;
    const uint32_t km2 = 0x0f0f0f0fu;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int i = blk_off; i < nb_k; i += 2) {
        const block_q3_K* wb = &w_row[i];
        float d_all = __half2float(__ldg(&wb->d));

        uint32_t a0 = load_u32_2b(wb->scales + 0);
        uint32_t a1 = load_u32_2b(wb->scales + 4);
        uint32_t tmp = load_u32_2b(wb->scales + 8);
        uint32_t sc_lo = half_idx
            ? (((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4))
            : ((a0 & km2) | (((tmp >> 0) & km1) << 4));
        uint32_t sc_hi = half_idx
            ? (((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4))
            : ((a1 & km2) | (((tmp >> 2) & km1) << 4));

        uint32_t w4 = load_u32_2b(wb->qs + sb_lane * 4);
        uint32_t h4 = load_u32_2b(wb->hmask + pos4 * 4);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int sb = half_idx * 4 + j;
            uint32_t lo2 = (w4 >> (j * 2)) & 0x03030303u;
            uint32_t hb = ((h4 >> (uint32_t)sb) & 0x01010101u) << 2;
            int q4 = (int)(lo2 | hb);
            uint32_t sc_w = (j < 2) ? sc_lo : sc_hi;
            int sc_shift = (((j & 1) << 1) + is_hi16) << 3;
            int sc_val = (int)((sc_w >> sc_shift) & 0xFFu) - 32;
            float dl = d_all * (float)sc_val;
            for (int bb = 0; bb < b_rem; ++bb) {
                const block_q8_1* xb = &X[(size_t)(b_tile + bb) * nb_8 + i * 8 + sb];
                int x4 = __ldg(((const int*)xb->qs) + pos4);
                int dot = __dp4a(q4, x4, 0) - 4 * __dp4a(0x01010101, x4, 0);
                acc[bb] = fmaf(dl * __ldg(&xb->ds.x), (float)dot, acc[bb]);
            }
        }
    }
    float bv = bias ? bias[row] : 0.0f;
    for (int bb = 0; bb < b_rem; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) {
            v += bv;
            size_t idx = (size_t)(b_tile + bb) * N + row;
            Y[idx] = add_to_y ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// 9. Q5_K — Dedicated 100%-Occupancy B=1 2-Row Paired + Batched GEMM!
// ============================================================================
extern "C" __global__ void gemv_q5_K_b1_q8_1(
    const block_q5_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (warp_id << 1);
    if (row0 >= N) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < N);

    int nb_k = K >> 8;
    const block_q5_K* w_row0 = W + (size_t)row0 * nb_k;
    const block_q5_K* w_row1 = W + (size_t)row1 * nb_k;

    int chunk = lane >> 3;
    int pos4  = lane & 7;
    int sb_lo = chunk * 2;
    int sb_hi = sb_lo + 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q8_1* xb0 = &X[i * 8 + sb_lo];
        const block_q8_1* xb1 = &X[i * 8 + sb_hi];
        int x0_4 = __ldg(((const int*)xb0->qs) + pos4);
        int x1_4 = __ldg(((const int*)xb1->qs) + pos4);
        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);

        {
            const block_q5_K* wb = &w_row0[i];
            uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + lane);
            uint32_t h4 = __ldg(((const uint32_t*)wb->qh) + pos4);
            uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
            int dot0 = __dp4a((int)((w4 & 0x0F0F0F0Fu) | (((h4 >> sb_lo) & 0x01010101u) << 4)), x0_4, 0);
            int dot1 = __dp4a((int)(((w4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> sb_hi) & 0x01010101u) << 4)), x1_4, 0);
            acc0 = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc0);
            acc0 = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc0);
            if (pos4 == 0) {
                acc0 = fmaf(-dmin * (float)m0, xds0.y, acc0);
                acc0 = fmaf(-dmin * (float)m1, xds1.y, acc0);
            }
        }
        if (has1) {
            const block_q5_K* wb = &w_row1[i];
            uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + lane);
            uint32_t h4 = __ldg(((const uint32_t*)wb->qh) + pos4);
            uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
            int dot0 = __dp4a((int)((w4 & 0x0F0F0F0Fu) | (((h4 >> sb_lo) & 0x01010101u) << 4)), x0_4, 0);
            int dot1 = __dp4a((int)(((w4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> sb_hi) & 0x01010101u) << 4)), x1_4, 0);
            acc1 = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc1);
            acc1 = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc1);
            if (pos4 == 0) {
                acc1 = fmaf(-dmin * (float)m0, xds0.y, acc1);
                acc1 = fmaf(-dmin * (float)m1, xds1.y, acc1);
            }
        }
    }
    acc0 = warp_reduce_sum(acc0);
    if (has1) acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        if (bias) acc0 += bias[row0];
        Y[row0] = add_to_y ? (Y[row0] + acc0) : acc0;
        if (has1) {
            if (bias) acc1 += bias[row1];
            Y[row1] = add_to_y ? (Y[row1] + acc1) : acc1;
        }
    }
}

extern "C" __global__ void gemv_q5_K_q8_1(
    const block_q5_K* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b_tile = blockIdx.y * 8;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q5_K* w_row = W + (size_t)row * nb_k;

    int chunk = lane >> 3;
    int pos4  = lane & 7;
    int sb_lo = chunk * 2;
    int sb_hi = sb_lo + 1;

    int b_rem = B - b_tile;
    if (b_rem > 8) b_rem = 8;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int i = 0; i < nb_k; ++i) {
        const block_q5_K* wb = &w_row[i];
        uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + lane);
        uint32_t h4 = __ldg(((const uint32_t*)wb->qh) + pos4);

        uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
        float d_sc0 = d * (float)sc0;
        float d_sc1 = d * (float)sc1;
        float dm0 = -dmin * (float)m0;
        float dm1 = -dmin * (float)m1;

        int q0 = (int)((w4 & 0x0F0F0F0Fu) | (((h4 >> sb_lo) & 0x01010101u) << 4));
        int q1 = (int)(((w4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> sb_hi) & 0x01010101u) << 4));

        for (int bb = 0; bb < b_rem; ++bb) {
            const block_q8_1* x_ptr = X + (size_t)(b_tile + bb) * nb_8;
            const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
            int dot0 = __dp4a(q0, __ldg(((const int*)xb0->qs) + pos4), 0);
            int dot1 = __dp4a(q1, __ldg(((const int*)xb1->qs) + pos4), 0);
            float2 xds0 = __ldg(&xb0->ds);
            float2 xds1 = __ldg(&xb1->ds);
            acc[bb] = fmaf(d_sc0 * xds0.x, (float)dot0, acc[bb]);
            acc[bb] = fmaf(d_sc1 * xds1.x, (float)dot1, acc[bb]);
            if (pos4 == 0) {
                acc[bb] = fmaf(dm0, xds0.y, acc[bb]);
                acc[bb] = fmaf(dm1, xds1.y, acc[bb]);
            }
        }
    }
    float bv = bias ? bias[row] : 0.0f;
    for (int bb = 0; bb < b_rem; ++bb) {
        float v = warp_reduce_sum(acc[bb]);
        if (lane == 0) {
            v += bv;
            size_t idx = (size_t)(b_tile + bb) * N + row;
            Y[idx] = add_to_y ? (Y[idx] + v) : v;
        }
    }
}

// ============================================================================
// 10. FP32 / FP16 / BF16 Fused GEMV
// ============================================================================
extern "C" __global__ void gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    const float* w_row = W + (size_t)row * K;
    const float* x_vec = X + (size_t)b * K;
    float acc = 0.0f;
    if ((K & 3) == 0) {
        int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_vec);
        for (int i = lane; i < k4; i += 32) {
            float4 wv = __ldg(&w4[i]);
            float4 xv = __ldg(&x4[i]);
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(__ldg(&w_row[i]), __ldg(&x_vec[i]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        size_t idx = (size_t)b * N + row;
        Y[idx] = add_to_y ? (Y[idx] + acc) : acc;
    }
}

extern "C" __global__ void gemv_f16(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    const __half* w_row = W + (size_t)row * K;
    const float* x_vec = X + (size_t)b * K;
    float acc = 0.0f;
    if ((K & 3) == 0 && ((((size_t)w_row) & 7u) == 0)) {
        int k4 = K >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_vec);
        for (int i = lane; i < k4; i += 32) {
            uint2 wh = __ldg(&w4[i]);
            float4 xv = __ldg(&x4[i]);
            acc = fmaf(__half2float((__half)(wh.x & 0xFFFFu)), xv.x, acc);
            acc = fmaf(__half2float((__half)(wh.x >> 16)),     xv.y, acc);
            acc = fmaf(__half2float((__half)(wh.y & 0xFFFFu)), xv.z, acc);
            acc = fmaf(__half2float((__half)(wh.y >> 16)),     xv.w, acc);
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(__half2float(__ldg(&w_row[i])), __ldg(&x_vec[i]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        size_t idx = (size_t)b * N + row;
        Y[idx] = add_to_y ? (Y[idx] + acc) : acc;
    }
}

extern "C" __global__ void gemv_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    const float* __restrict__ bias,
    int N,
    int K,
    int add_to_y
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    const uint16_t* w_row = W + (size_t)row * K;
    const float* x_vec = X + (size_t)b * K;
    float acc = 0.0f;
    if ((K & 3) == 0 && ((((size_t)w_row) & 7u) == 0)) {
        int k4 = K >> 2;
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_vec);
        for (int i = lane; i < k4; i += 32) {
            uint2 wb = __ldg(&w4[i]);
            float4 xv = __ldg(&x4[i]);
            acc = fmaf(__uint_as_float(wb.x << 16),         xv.x, acc);
            acc = fmaf(__uint_as_float(wb.x & 0xFFFF0000u), xv.y, acc);
            acc = fmaf(__uint_as_float(wb.y << 16),         xv.z, acc);
            acc = fmaf(__uint_as_float(wb.y & 0xFFFF0000u), xv.w, acc);
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(bf16_to_fp32(__ldg(&w_row[i])), __ldg(&x_vec[i]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        size_t idx = (size_t)b * N + row;
        Y[idx] = add_to_y ? (Y[idx] + acc) : acc;
    }
}

// ============================================================================
// 11. FUSED GATE + UP + SwiGLU KERNELS (Reads X ONCE, eliminates 2 launches!)
// ============================================================================
extern "C" __global__ void gemv_gate_up_swiglu_q4_K(
    const block_q4_K* __restrict__ Wg,
    const block_q4_K* __restrict__ Wu,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q4_K* wg_row = Wg + (size_t)row * nb_k;
    const block_q4_K* wu_row = Wu + (size_t)row * nb_k;
    const block_q8_1* x_ptr  = X  + (size_t)b * nb_8;

    int blk_off = lane >> 4;
    int l16     = lane & 15;
    int chunk   = l16 >> 2;
    int q4      = l16 & 3;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;
    int qs_off  = chunk * 32 + q4 * 8;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = blk_off; i < nb_k; i += 2) {
        const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
        int2 x0 = __ldg(reinterpret_cast<const int2*>(xb0->qs + q4 * 8));
        int2 x1 = __ldg(reinterpret_cast<const int2*>(xb1->qs + q4 * 8));
        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);

        {
            const block_q4_K* wb = &wg_row[i];
            uint2 w8 = __ldg(reinterpret_cast<const uint2*>(wb->qs + qs_off));
            uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
            int d0 = __dp4a((int)(w8.x & 0x0F0F0F0Fu), x0.x, __dp4a((int)(w8.y & 0x0F0F0F0Fu), x0.y, 0));
            int d1 = __dp4a((int)((w8.x >> 4) & 0x0F0F0F0Fu), x1.x, __dp4a((int)((w8.y >> 4) & 0x0F0F0F0Fu), x1.y, 0));
            acc_g = fmaf(d * (float)sc0 * xds0.x, (float)d0, acc_g);
            acc_g = fmaf(d * (float)sc1 * xds1.x, (float)d1, acc_g);
            if (q4 == 0) {
                acc_g = fmaf(-dmin * (float)m0, xds0.y, acc_g);
                acc_g = fmaf(-dmin * (float)m1, xds1.y, acc_g);
            }
        }
        {
            const block_q4_K* wb = &wu_row[i];
            uint2 w8 = __ldg(reinterpret_cast<const uint2*>(wb->qs + qs_off));
            uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
            int d0 = __dp4a((int)(w8.x & 0x0F0F0F0Fu), x0.x, __dp4a((int)(w8.y & 0x0F0F0F0Fu), x0.y, 0));
            int d1 = __dp4a((int)((w8.x >> 4) & 0x0F0F0F0Fu), x1.x, __dp4a((int)((w8.y >> 4) & 0x0F0F0F0Fu), x1.y, 0));
            acc_u = fmaf(d * (float)sc0 * xds0.x, (float)d0, acc_u);
            acc_u = fmaf(d * (float)sc1 * xds1.x, (float)d1, acc_u);
            if (q4 == 0) {
                acc_u = fmaf(-dmin * (float)m0, xds0.y, acc_u);
                acc_u = fmaf(-dmin * (float)m1, xds1.y, acc_u);
            }
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        Y[(size_t)b * N + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

extern "C" __global__ void gemv_gate_up_swiglu_q2_K(
    const block_q2_K* __restrict__ Wg,
    const block_q2_K* __restrict__ Wu,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q2_K* wg_row = Wg + (size_t)row * nb_k;
    const block_q2_K* wu_row = Wu + (size_t)row * nb_k;
    const block_q8_1* x_ptr  = X  + (size_t)b * nb_8;

    int sb_lane  = lane & 15;
    int blk_off  = lane >> 4;
    int half_idx = sb_lane >> 3;
    int pos4     = sb_lane & 7;
    int is_hi16  = pos4 >> 2;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = blk_off; i < nb_k; i += 2) {
        const block_q2_K* wbg = &wg_row[i];
        const block_q2_K* wbu = &wu_row[i];
        float dg = __half2float(__ldg(&wbg->d)), dmg = __half2float(__ldg(&wbg->dmin));
        float du = __half2float(__ldg(&wbu->d)), dmu = __half2float(__ldg(&wbu->dmin));
        uint32_t wg4 = __ldg(((const uint32_t*)wbg->qs) + sb_lane);
        uint32_t wu4 = __ldg(((const uint32_t*)wbu->qs) + sb_lane);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int sb = half_idx * 4 + j;
            const block_q8_1* xb = &x_ptr[i * 8 + sb];
            int x4 = __ldg(((const int*)xb->qs) + pos4);
            float xd = __ldg(&xb->ds.x);
            int xsum = __dp4a(0x01010101, x4, 0);

            uint8_t scg = __ldg(&wbg->scales[sb * 2 + is_hi16]);
            int dotg = __dp4a((int)((wg4 >> (j * 2)) & 0x03030303u), x4, 0);
            acc_g = fmaf(xd, dg * (float)(scg & 0x0F) * (float)dotg - dmg * (float)(scg >> 4) * (float)xsum, acc_g);

            uint8_t scu = __ldg(&wbu->scales[sb * 2 + is_hi16]);
            int dotu = __dp4a((int)((wu4 >> (j * 2)) & 0x03030303u), x4, 0);
            acc_u = fmaf(xd, du * (float)(scu & 0x0F) * (float)dotu - dmu * (float)(scu >> 4) * (float)xsum, acc_u);
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        Y[(size_t)b * N + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

extern "C" __global__ void gemv_gate_up_swiglu_q4_0(
    const block_q4_0* __restrict__ Wg,
    const block_q4_0* __restrict__ Wu,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N) return;

    int nb = K >> 5;
    const block_q4_0* wg_row = Wg + (size_t)row * nb;
    const block_q4_0* wu_row = Wu + (size_t)row * nb;
    const block_q8_1* x_vec  = X  + (size_t)b * nb;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = lane; i < nb; i += 32) {
        const block_q8_1* xb = &x_vec[i];
        float2 xds = __ldg(&xb->ds);
        const int* x4 = (const int*)xb->qs;

        const block_q4_0* wbg = &wg_row[i];
        const block_q4_0* wbu = &wu_row[i];
        float wdg = __half2float(__ldg(&wbg->d));
        float wdu = __half2float(__ldg(&wbu->d));
        int sg = 0, su = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int xv0 = __ldg(&x4[j]);
            int xv1 = __ldg(&x4[j + 4]);
            uint32_t wg4 = load_u32_2b(&wbg->qs[j * 4]);
            uint32_t wu4 = load_u32_2b(&wbu->qs[j * 4]);
            sg = __dp4a((int)(wg4 & 0x0F0F0F0Fu), xv0, sg);
            sg = __dp4a((int)((wg4 >> 4) & 0x0F0F0F0Fu), xv1, sg);
            su = __dp4a((int)(wu4 & 0x0F0F0F0Fu), xv0, su);
            su = __dp4a((int)((wu4 >> 4) & 0x0F0F0F0Fu), xv1, su);
        }
        acc_g = fmaf(wdg, fmaf(xds.x, (float)sg, -8.0f * xds.y), acc_g);
        acc_u = fmaf(wdu, fmaf(xds.x, (float)su, -8.0f * xds.y), acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        Y[(size_t)b * N + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

// ============================================================================
// 12. FUSED Q + K + V SINGLE-GRID KERNEL FOR Q4_K
// ============================================================================
extern "C" __global__ void gemv_qkv_q4_K(
    const block_q4_K* __restrict__ Wq,
    const block_q4_K* __restrict__ Wk,
    const block_q4_K* __restrict__ Wv,
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Q,
    float* __restrict__ K_out,
    float* __restrict__ V,
    int Nq,
    int Nk,
    int Nv,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    int total = Nq + Nk + Nv;
    if (g_row >= total) return;

    const block_q4_K* W;
    const float* bias;
    float* Y;
    int row, N_out;
    if (g_row < Nq) {
        W = Wq; bias = bq; Y = Q; row = g_row; N_out = Nq;
    } else if (g_row < Nq + Nk) {
        W = Wk; bias = bk; Y = K_out; row = g_row - Nq; N_out = Nk;
    } else {
        W = Wv; bias = bv; Y = V; row = g_row - Nq - Nk; N_out = Nv;
    }

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q4_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)b * nb_8;

    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    float acc = 0.0f;
    for (int i = blk_off; i < nb_k; i += 4) {
        const block_q4_K* wb = &w_row[i];
        uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
        uint4 hdr = __ldg((const uint4*)wb);
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);

        const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
        int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
        int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
        int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
        int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

        int d0 = __dp4a((int)(w16.x & 0x0F0F0F0Fu), x0a.x, __dp4a((int)(w16.y & 0x0F0F0F0Fu), x0a.y,
                 __dp4a((int)(w16.z & 0x0F0F0F0Fu), x0b.x, __dp4a((int)(w16.w & 0x0F0F0F0Fu), x0b.y, 0))));
        int d1 = __dp4a((int)((w16.x >> 4) & 0x0F0F0F0Fu), x1a.x, __dp4a((int)((w16.y >> 4) & 0x0F0F0F0Fu), x1a.y,
                 __dp4a((int)((w16.z >> 4) & 0x0F0F0F0Fu), x1b.x, __dp4a((int)((w16.w >> 4) & 0x0F0F0F0Fu), x1b.y, 0))));

        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);
        acc = fmaf(d * (float)sc0 * xds0.x, (float)d0, acc);
        acc = fmaf(d * (float)sc1 * xds1.x, (float)d1, acc);
        if (half_c == 0) {
            acc = fmaf(-dmin * (float)m0, xds0.y, acc);
            acc = fmaf(-dmin * (float)m1, xds1.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        Y[(size_t)b * N_out + row] = acc;
    }
}

// ============================================================================
// 13. BATCHED MULTI-EXPERT GPU MoE KERNELS (34 launches/layer -> 3 launches/layer!)
//     Passes up to 16 (expert_ptr, tok_bi, weight) jobs directly by value in
//     constant-memory kernel args (ZERO extra VRAM, ZERO H2D copy, ZERO local spill!)
// ============================================================================
struct MoeGateUpArgs16 {
    uint64_t gate[16];
    uint64_t up[16];
    int32_t tok_bi[16];
    int32_t n_jobs;
    int32_t _pad;
};

struct MoeDownArgs16 {
    uint64_t down[16];
    float weight[16];
    int32_t tok_bi[16];
    int32_t n_jobs;
    int32_t batch_b;
};

// Constant-memory Batched MoE Gate+Up & Down+Add for Q5_K and Q8_0 (Qwen4-35B-A3B UD-Q6_K!)
extern "C" __global__ void moe_batch_gate_up_q5_K_q8_1(
    MoeGateUpArgs16 args,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int job = blockIdx.y;
    int is_up = blockIdx.z;
    if (row >= N || job >= args.n_jobs) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q5_K* W = reinterpret_cast<const block_q5_K*>(is_up ? args.up[job] : args.gate[job]);
    const block_q5_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)args.tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int chunk = lane >> 3;
    int pos4  = lane & 7;
    int sb_lo = chunk * 2;
    int sb_hi = sb_lo + 1;

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q5_K* wb = &w_row[i];
        uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + lane);
        uint32_t h4 = __ldg(((const uint32_t*)wb->qh) + pos4);
        uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
        const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
        int dot0 = __dp4a((int)((w4 & 0x0F0F0F0Fu) | (((h4 >> sb_lo) & 0x01010101u) << 4)), __ldg(((const int*)xb0->qs) + pos4), 0);
        int dot1 = __dp4a((int)(((w4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> sb_hi) & 0x01010101u) << 4)), __ldg(((const int*)xb1->qs) + pos4), 0);
        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);
        acc = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc);
        acc = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc);
        if (pos4 == 0) {
            acc = fmaf(-dmin * (float)m0, xds0.y, acc);
            acc = fmaf(-dmin * (float)m1, xds1.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void moe_batch_gate_up_q8_0_q8_1(
    MoeGateUpArgs16 args,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int job = blockIdx.y;
    int is_up = blockIdx.z;
    if (row >= N || job >= args.n_jobs) return;

    int nb = K >> 5;
    const block_q8_0* W = reinterpret_cast<const block_q8_0*>(is_up ? args.up[job] : args.gate[job]);
    const block_q8_0* w_row = W + (size_t)row * nb;
    const block_q8_1* x_ptr = X + (size_t)args.tok_bi[job] * nb;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    float acc = 0.0f;
    if ((nb & 7) == 0 && ((((size_t)w_row) & 3u) == 0)) {
        int b_id = lane >> 2;
        int q8 = lane & 3;
        for (int i = 0; i < nb; i += 8) {
            float wd; int w0, w1;
            q8_0_load_8blks_branchless(w_row + i, b_id, q8, wd, w0, w1);
            const block_q8_1* xb = &x_ptr[i + b_id];
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);
            acc = fmaf(wd * __ldg(&xb->ds.x), (float)__dp4a(w0, x8.x, __dp4a(w1, x8.y, 0)), acc);
        }
    } else {
        for (int i = lane; i < nb; i += 32) {
            const block_q8_0* wb = &w_row[i];
            const block_q8_1* xb = &x_ptr[i];
            float wd = __half2float(__ldg(&wb->d));
            float xd = __ldg(&xb->ds.x);
            const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int2 xv = __ldg(&x2[j]);
                sumi = __dp4a((int)load_u32_2b(&wb->qs[j * 8]), xv.x,
                       __dp4a((int)load_u32_2b(&wb->qs[j * 8 + 4]), xv.y, sumi));
            }
            acc = fmaf(wd * xd, (float)sumi, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void moe_batch_down_add_q5_K_q8_1(
    MoeDownArgs16 args,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N || b >= args.batch_b) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int chunk = lane >> 3;
    int pos4  = lane & 7;
    int sb_lo = chunk * 2;
    int sb_hi = sb_lo + 1;

    float total = 0.0f;
    for (int job = 0; job < args.n_jobs; ++job) {
        if (args.tok_bi[job] != b) continue;
        const block_q5_K* W = reinterpret_cast<const block_q5_K*>(args.down[job]);
        const block_q5_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q5_K* wb = &w_row[i];
            uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + lane);
            uint32_t h4 = __ldg(((const uint32_t*)wb->qh) + pos4);
            uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
            const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
            int dot0 = __dp4a((int)((w4 & 0x0F0F0F0Fu) | (((h4 >> sb_lo) & 0x01010101u) << 4)), __ldg(((const int*)xb0->qs) + pos4), 0);
            int dot1 = __dp4a((int)(((w4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> sb_hi) & 0x01010101u) << 4)), __ldg(((const int*)xb1->qs) + pos4), 0);
            float2 xds0 = __ldg(&xb0->ds);
            float2 xds1 = __ldg(&xb1->ds);
            acc = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc);
            acc = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc);
            if (pos4 == 0) {
                acc = fmaf(-dmin * (float)m0, xds0.y, acc);
                acc = fmaf(-dmin * (float)m1, xds1.y, acc);
            }
        }
        total = fmaf(args.weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}

extern "C" __global__ void moe_batch_down_add_q8_0_q8_1(
    MoeDownArgs16 args,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N || b >= args.batch_b) return;

    int nb = K >> 5;
    float total = 0.0f;
    for (int job = 0; job < args.n_jobs; ++job) {
        if (args.tok_bi[job] != b) continue;
        const block_q8_0* W = reinterpret_cast<const block_q8_0*>(args.down[job]);
        const block_q8_0* w_row = W + (size_t)row * nb;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb;
        float acc = 0.0f;
        if ((nb & 7) == 0 && ((((size_t)w_row) & 3u) == 0)) {
            int b_id = lane >> 2;
            int q8 = lane & 3;
            for (int i = 0; i < nb; i += 8) {
                float wd; int w0, w1;
                q8_0_load_8blks_branchless(w_row + i, b_id, q8, wd, w0, w1);
                const block_q8_1* xb = &x_ptr[i + b_id];
                int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);
                acc = fmaf(wd * __ldg(&xb->ds.x), (float)__dp4a(w0, x8.x, __dp4a(w1, x8.y, 0)), acc);
            }
        } else {
            for (int i = lane; i < nb; i += 32) {
                const block_q8_0* wb = &w_row[i];
                const block_q8_1* xb = &x_ptr[i];
                float wd = __half2float(__ldg(&wb->d));
                float xd = __ldg(&xb->ds.x);
                const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int2 xv = __ldg(&x2[j]);
                    sumi = __dp4a((int)load_u32_2b(&wb->qs[j * 8]), xv.x,
                           __dp4a((int)load_u32_2b(&wb->qs[j * 8 + 4]), xv.y, sumi));
                }
                acc = fmaf(wd * xd, (float)sumi, acc);
            }
        }
        total = fmaf(args.weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}

// Grid: ((N + 3) / 4, n_jobs, 2)  |  blockIdx.z == 0 => GateOut, 1 => UpOut
// 32-lane zero-idle zero-inner-loop Q2_K batched MoE kernel!
extern "C" __global__ void moe_batch_gate_up_q2_K_q8_1(
    MoeGateUpArgs16 args,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int job = blockIdx.y;
    int is_up = blockIdx.z;
    if (row >= N || job >= args.n_jobs) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q2_K* W = reinterpret_cast<const block_q2_K*>(is_up ? args.up[job] : args.gate[job]);
    const block_q2_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)args.tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q2_K* wb = &w_row[i];
        float d = __half2float(__ldg(&wb->d));
        float dmin = __half2float(__ldg(&wb->dmin));
        uint8_t sc = __ldg(&wb->scales[sc_idx]);
        float dl = d * (float)(sc & 0x0F);
        float ml = dmin * (float)(sc >> 4);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(wb->qs + half_l * 32 + pos8);
        uint32_t w0 = __ldg(&qp[0]);
        uint32_t w1 = __ldg(&qp[1]);
        int q0 = (int)((w0 >> j_shift) & 0x03030303u);
        int q1 = (int)((w1 >> j_shift) & 0x03030303u);
        const block_q8_1* xb = &x_ptr[i * 8 + sb];
        int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
        int dot  = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0));
        int xsum = __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
        acc = fmaf(__ldg(&xb->ds.x), dl * (float)dot - ml * (float)xsum, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[row] = acc;
    }
}

extern "C" __global__ void moe_batch_gate_up_q4_K_q8_1(
    MoeGateUpArgs16 args,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int job = blockIdx.y;
    int is_up = blockIdx.z;
    if (row >= N || job >= args.n_jobs) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q4_K* W = reinterpret_cast<const block_q4_K*>(is_up ? args.up[job] : args.gate[job]);
    const block_q4_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)args.tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    float acc = 0.0f;
    for (int i = blk_off; i < nb_k; i += 4) {
        const block_q4_K* wb = &w_row[i];
        uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
        uint4 hdr = __ldg((const uint4*)wb);
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);

        const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
        int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
        int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
        int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
        int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

        int d0 = __dp4a((int)(w16.x & 0x0F0F0F0Fu), x0a.x, __dp4a((int)(w16.y & 0x0F0F0F0Fu), x0a.y,
                 __dp4a((int)(w16.z & 0x0F0F0F0Fu), x0b.x, __dp4a((int)(w16.w & 0x0F0F0F0Fu), x0b.y, 0))));
        int d1 = __dp4a((int)((w16.x >> 4) & 0x0F0F0F0Fu), x1a.x, __dp4a((int)((w16.y >> 4) & 0x0F0F0F0Fu), x1a.y,
                 __dp4a((int)((w16.z >> 4) & 0x0F0F0F0Fu), x1b.x, __dp4a((int)((w16.w >> 4) & 0x0F0F0F0Fu), x1b.y, 0))));

        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);
        acc = fmaf(d * (float)sc0 * xds0.x, (float)d0, acc);
        acc = fmaf(d * (float)sc1 * xds1.x, (float)d1, acc);
        if (half_c == 0) {
            acc = fmaf(-dmin * (float)m0, xds0.y, acc);
            acc = fmaf(-dmin * (float)m1, xds1.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[row] = acc;
    }
}

// Grid: ((N + 3) / 4, batch_b, 1) — 32-lane ZERO-IDLE on K=768 (nb_k=3!), 1 scale decode!
extern "C" __global__ void moe_batch_down_add_q3_K_q8_1(
    MoeDownArgs16 args,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N || b >= args.batch_b) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);
    int u_idx = sc_idx >> 2;
    int a_off = (u_idx & 1) << 2;
    int a_sh  = (u_idx & 2) << 1;
    int t_sh  = u_idx << 1;
    int b_sh  = (sc_idx & 3) << 3;
    const uint32_t km1 = 0x03030303u;
    const uint32_t km2 = 0x0f0f0f0fu;

    float total = 0.0f;
    for (int job = 0; job < args.n_jobs; ++job) {
        if (args.tok_bi[job] != b) continue;
        const block_q3_K* W = reinterpret_cast<const block_q3_K*>(args.down[job]);
        const block_q3_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q3_K* wb = &w_row[i];
            float d_all = __half2float(__ldg(&wb->d));
            uint32_t a_w = load_u32_2b(wb->scales + a_off);
            uint32_t tmp = load_u32_2b(wb->scales + 8);
            uint32_t sc_w = ((a_w >> a_sh) & km2) | (((tmp >> t_sh) & km1) << 4);
            int sc_val = (int)((sc_w >> b_sh) & 0xFFu) - 32;
            float dl = d_all * (float)sc_val;

            const uint8_t* qp = wb->qs + half_l * 32 + pos8;
            const uint8_t* hp = wb->hmask + pos8;
            uint32_t w0 = load_u32_2b(qp);
            uint32_t w1 = load_u32_2b(qp + 4);
            uint32_t h0 = load_u32_2b(hp);
            uint32_t h1 = load_u32_2b(hp + 4);
            int q0 = (int)(((w0 >> j_shift) & 0x03030303u) | (((h0 >> sb) & 0x01010101u) << 2));
            int q1 = (int)(((w1 >> j_shift) & 0x03030303u) | (((h1 >> sb) & 0x01010101u) << 2));

            const block_q8_1* xb = &x_ptr[i * 8 + sb];
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
            int dot = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0))
                    - 4 * __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
            acc = fmaf(dl * __ldg(&xb->ds.x), (float)dot, acc);
        }
        total = fmaf(args.weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        X_res[(size_t)b * N + row] += total;
    }
}

extern "C" __global__ void moe_batch_down_add_q2_K_q8_1(
    MoeDownArgs16 args,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N || b >= args.batch_b) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);

    float total = 0.0f;
    for (int job = 0; job < args.n_jobs; ++job) {
        if (args.tok_bi[job] != b) continue;
        const block_q2_K* W = reinterpret_cast<const block_q2_K*>(args.down[job]);
        const block_q2_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q2_K* wb = &w_row[i];
            float d = __half2float(__ldg(&wb->d));
            float dmin = __half2float(__ldg(&wb->dmin));
            uint8_t sc = __ldg(&wb->scales[sc_idx]);
            float dl = d * (float)(sc & 0x0F);
            float ml = dmin * (float)(sc >> 4);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(wb->qs + half_l * 32 + pos8);
            uint32_t w0 = __ldg(&qp[0]);
            uint32_t w1 = __ldg(&qp[1]);
            int q0 = (int)((w0 >> j_shift) & 0x03030303u);
            int q1 = (int)((w1 >> j_shift) & 0x03030303u);
            const block_q8_1* xb = &x_ptr[i * 8 + sb];
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
            int dot  = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0));
            int xsum = __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
            acc = fmaf(__ldg(&xb->ds.x), dl * (float)dot - ml * (float)xsum, acc);
        }
        total = fmaf(args.weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        X_res[(size_t)b * N + row] += total;
    }
}

extern "C" __global__ void moe_batch_down_add_q4_K_q8_1(
    MoeDownArgs16 args,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N || b >= args.batch_b) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    float total = 0.0f;
    for (int job = 0; job < args.n_jobs; ++job) {
        if (args.tok_bi[job] != b) continue;
        const block_q4_K* W = reinterpret_cast<const block_q4_K*>(args.down[job]);
        const block_q4_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = blk_off; i < nb_k; i += 4) {
            const block_q4_K* wb = &w_row[i];
            uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
            uint4 hdr = __ldg((const uint4*)wb);
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);

            const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
            int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
            int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
            int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
            int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

            int d0 = __dp4a((int)(w16.x & 0x0F0F0F0Fu), x0a.x, __dp4a((int)(w16.y & 0x0F0F0F0Fu), x0a.y,
                     __dp4a((int)(w16.z & 0x0F0F0F0Fu), x0b.x, __dp4a((int)(w16.w & 0x0F0F0F0Fu), x0b.y, 0))));
            int d1 = __dp4a((int)((w16.x >> 4) & 0x0F0F0F0Fu), x1a.x, __dp4a((int)((w16.y >> 4) & 0x0F0F0F0Fu), x1a.y,
                     __dp4a((int)((w16.z >> 4) & 0x0F0F0F0Fu), x1b.x, __dp4a((int)((w16.w >> 4) & 0x0F0F0F0Fu), x1b.y, 0))));

            float2 xds0 = __ldg(&xb0->ds);
            float2 xds1 = __ldg(&xb1->ds);
            acc = fmaf(d * (float)sc0 * xds0.x, (float)d0, acc);
            acc = fmaf(d * (float)sc1 * xds1.x, (float)d1, acc);
            if (half_c == 0) {
                acc = fmaf(-dmin * (float)m0, xds0.y, acc);
                acc = fmaf(-dmin * (float)m1, xds1.y, acc);
            }
        }
        total = fmaf(args.weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        X_res[(size_t)b * N + row] += total;
    }
}

// 32-lane ZERO-IDLE zero-inner-loop Q6_K Batched MoE kernels + Fused QKV Q6_K
extern "C" __global__ void moe_batch_gate_up_q6_K_q8_1(
    MoeGateUpArgs16 args,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int job = blockIdx.y;
    int is_up = blockIdx.z;
    if (row >= N || job >= args.n_jobs) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q6_K* W = reinterpret_cast<const block_q6_K*>(is_up ? args.up[job] : args.gate[job]);
    const block_q6_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)args.tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int half_idx = lane >> 4;
    int hl       = lane & 15;
    int sub_half = hl >> 3;
    int pos4     = hl & 7;
    int is_hi16  = pos4 >> 2;
    int sb_lo    = half_idx * 4 + sub_half;
    int sb_hi    = sb_lo + 2;
    int qh_sh_lo = sub_half * 2;
    int qh_sh_hi = (sub_half + 2) * 2;
    int sc_lo_i  = half_idx * 8 + sub_half * 2 + is_hi16;
    int sc_hi_i  = half_idx * 8 + (sub_half + 2) * 2 + is_hi16;
    int ql_off   = half_idx * 64 + sub_half * 32 + pos4 * 4;
    int qh_off   = half_idx * 32 + pos4 * 4;

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q6_K* wb = &w_row[i];
        float d = __half2float(__ldg(&wb->d));
        float sc_lo = (float)__ldg(&wb->scales[sc_lo_i]);
        float sc_hi = (float)__ldg(&wb->scales[sc_hi_i]);
        uint32_t l4 = load_u32_2b(wb->ql + ql_off);
        uint32_t h4 = load_u32_2b(wb->qh + qh_off);
        int q_lo = (int)((l4 & 0x0F0F0F0Fu) | (((h4 >> qh_sh_lo) & 0x03030303u) << 4));
        int q_hi = (int)(((l4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> qh_sh_hi) & 0x03030303u) << 4));
        const block_q8_1* xb_lo = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb_hi = &x_ptr[i * 8 + sb_hi];
        int x_lo = __ldg(((const int*)xb_lo->qs) + pos4);
        int x_hi = __ldg(((const int*)xb_hi->qs) + pos4);
        int dot_lo = __dp4a(q_lo, x_lo, 0) - 32 * __dp4a(0x01010101, x_lo, 0);
        int dot_hi = __dp4a(q_hi, x_hi, 0) - 32 * __dp4a(0x01010101, x_hi, 0);
        acc = fmaf(d * sc_lo * __ldg(&xb_lo->ds.x), (float)dot_lo, acc);
        acc = fmaf(d * sc_hi * __ldg(&xb_hi->ds.x), (float)dot_hi, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[row] = acc;
    }
}

extern "C" __global__ void moe_batch_down_add_q6_K_q8_1(
    MoeDownArgs16 args,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    if (row >= N || b >= args.batch_b) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int half_idx = lane >> 4;
    int hl       = lane & 15;
    int sub_half = hl >> 3;
    int pos4     = hl & 7;
    int is_hi16  = pos4 >> 2;
    int sb_lo    = half_idx * 4 + sub_half;
    int sb_hi    = sb_lo + 2;
    int qh_sh_lo = sub_half * 2;
    int qh_sh_hi = (sub_half + 2) * 2;
    int sc_lo_i  = half_idx * 8 + sub_half * 2 + is_hi16;
    int sc_hi_i  = half_idx * 8 + (sub_half + 2) * 2 + is_hi16;
    int ql_off   = half_idx * 64 + sub_half * 32 + pos4 * 4;
    int qh_off   = half_idx * 32 + pos4 * 4;

    float total = 0.0f;
    for (int job = 0; job < args.n_jobs; ++job) {
        if (args.tok_bi[job] != b) continue;
        const block_q6_K* W = reinterpret_cast<const block_q6_K*>(args.down[job]);
        const block_q6_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q6_K* wb = &w_row[i];
            float d = __half2float(__ldg(&wb->d));
            float sc_lo = (float)__ldg(&wb->scales[sc_lo_i]);
            float sc_hi = (float)__ldg(&wb->scales[sc_hi_i]);
            uint32_t l4 = load_u32_2b(wb->ql + ql_off);
            uint32_t h4 = load_u32_2b(wb->qh + qh_off);
            int q_lo = (int)((l4 & 0x0F0F0F0Fu) | (((h4 >> qh_sh_lo) & 0x03030303u) << 4));
            int q_hi = (int)(((l4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> qh_sh_hi) & 0x03030303u) << 4));
            const block_q8_1* xb_lo = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb_hi = &x_ptr[i * 8 + sb_hi];
            int x_lo = __ldg(((const int*)xb_lo->qs) + pos4);
            int x_hi = __ldg(((const int*)xb_hi->qs) + pos4);
            int dot_lo = __dp4a(q_lo, x_lo, 0) - 32 * __dp4a(0x01010101, x_lo, 0);
            int dot_hi = __dp4a(q_hi, x_hi, 0) - 32 * __dp4a(0x01010101, x_hi, 0);
            acc = fmaf(d * sc_lo * __ldg(&xb_lo->ds.x), (float)dot_lo, acc);
            acc = fmaf(d * sc_hi * __ldg(&xb_hi->ds.x), (float)dot_hi, acc);
        }
        total = fmaf(args.weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        X_res[(size_t)b * N + row] += total;
    }
}

extern "C" __global__ void gemv_qkv_q6_K(
    const block_q6_K* __restrict__ Wq,
    const block_q6_K* __restrict__ Wk,
    const block_q6_K* __restrict__ Wv,
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Q,
    float* __restrict__ K_out,
    float* __restrict__ V,
    int Nq,
    int Nk,
    int Nv,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = (blockIdx.x << 2) + warp_id;
    int b = blockIdx.y;
    int total_n = Nq + Nk + Nv;
    if (g_row >= total_n) return;

    const block_q6_K* W;
    const float* bias;
    float* Y;
    int row;
    int n_out;
    if (g_row < Nq) {
        W = Wq; bias = bq; Y = Q; row = g_row; n_out = Nq;
    } else if (g_row < Nq + Nk) {
        W = Wk; bias = bk; Y = K_out; row = g_row - Nq; n_out = Nk;
    } else {
        W = Wv; bias = bv; Y = V; row = g_row - Nq - Nk; n_out = Nv;
    }

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q6_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)b * nb_8;

    int half_idx = lane >> 4;
    int hl       = lane & 15;
    int sub_half = hl >> 3;
    int pos4     = hl & 7;
    int is_hi16  = pos4 >> 2;
    int sb_lo    = half_idx * 4 + sub_half;
    int sb_hi    = sb_lo + 2;
    int qh_sh_lo = sub_half * 2;
    int qh_sh_hi = (sub_half + 2) * 2;
    int sc_lo_i  = half_idx * 8 + sub_half * 2 + is_hi16;
    int sc_hi_i  = half_idx * 8 + (sub_half + 2) * 2 + is_hi16;
    int ql_off   = half_idx * 64 + sub_half * 32 + pos4 * 4;
    int qh_off   = half_idx * 32 + pos4 * 4;

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q6_K* wb = &w_row[i];
        float d = __half2float(__ldg(&wb->d));
        float sc_lo = (float)__ldg(&wb->scales[sc_lo_i]);
        float sc_hi = (float)__ldg(&wb->scales[sc_hi_i]);
        uint32_t l4 = load_u32_2b(wb->ql + ql_off);
        uint32_t h4 = load_u32_2b(wb->qh + qh_off);
        int q_lo = (int)((l4 & 0x0F0F0F0Fu) | (((h4 >> qh_sh_lo) & 0x03030303u) << 4));
        int q_hi = (int)(((l4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> qh_sh_hi) & 0x03030303u) << 4));
        const block_q8_1* xb_lo = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb_hi = &x_ptr[i * 8 + sb_hi];
        int x_lo = __ldg(((const int*)xb_lo->qs) + pos4);
        int x_hi = __ldg(((const int*)xb_hi->qs) + pos4);
        int dot_lo = __dp4a(q_lo, x_lo, 0) - 32 * __dp4a(0x01010101, x_lo, 0);
        int dot_hi = __dp4a(q_hi, x_hi, 0) - 32 * __dp4a(0x01010101, x_hi, 0);
        acc = fmaf(d * sc_lo * __ldg(&xb_lo->ds.x), (float)dot_lo, acc);
        acc = fmaf(d * sc_hi * __ldg(&xb_hi->ds.x), (float)dot_hi, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        Y[(size_t)b * n_out + row] = acc;
    }
}

// ============================================================================
// 14. FUSED Q + K + V WEIGHT-REUSE BATCHED KERNEL FOR Q8_0 (Qwen4 QSA + Q8_0 models!)
// ============================================================================
// Dedicated lean B=1 QKV Q8_0 (<= 34 regs, 100% occupancy!)
extern "C" __global__ void gemv_qkv_q8_0_b1(
    const block_q8_0* __restrict__ Wq,
    const block_q8_0* __restrict__ Wk,
    const block_q8_0* __restrict__ Wv,
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Q,
    float* __restrict__ K_out,
    float* __restrict__ V,
    int Nq,
    int Nk,
    int Nv,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = (blockIdx.x << 2) + warp_id;
    int total_n = Nq + Nk + Nv;
    if (g_row >= total_n) return;

    const block_q8_0* W;
    const float* bias;
    float* Y;
    int row;
    if (g_row < Nq) {
        W = Wq; bias = bq; Y = Q; row = g_row;
    } else if (g_row < Nq + Nk) {
        W = Wk; bias = bk; Y = K_out; row = g_row - Nq;
    } else {
        W = Wv; bias = bv; Y = V; row = g_row - Nq - Nk;
    }

    int nb = K >> 5;
    const block_q8_0* w_row = W + (size_t)row * nb;
    float acc = 0.0f;
    if ((nb & 7) == 0 && ((((size_t)w_row) & 3u) == 0)) {
        int b_id = lane >> 2;
        int q8 = lane & 3;
        for (int i = 0; i < nb; i += 8) {
            float wd; int w0, w1;
            q8_0_load_8blks_branchless(w_row + i, b_id, q8, wd, w0, w1);
            const block_q8_1* xb = &X[i + b_id];
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);
            acc = fmaf(wd * __ldg(&xb->ds.x), (float)__dp4a(w0, x8.x, __dp4a(w1, x8.y, 0)), acc);
        }
    } else {
        for (int i = lane; i < nb; i += 32) {
            const block_q8_0* wb = &w_row[i];
            const block_q8_1* xb = &X[i];
            float wd = __half2float(__ldg(&wb->d));
            float xd = __ldg(&xb->ds.x);
            const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int2 xv = __ldg(&x2[j]);
                int w0 = (int)load_u32_2b(&wb->qs[j * 8]);
                int w1 = (int)load_u32_2b(&wb->qs[j * 8 + 4]);
                sumi = __dp4a(w0, xv.x, __dp4a(w1, xv.y, sumi));
            }
            acc = fmaf(wd * xd, (float)sumi, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        Y[row] = acc;
    }
}

extern "C" __global__ void gemv_qkv_q8_0(
    const block_q8_0* __restrict__ Wq,
    const block_q8_0* __restrict__ Wk,
    const block_q8_0* __restrict__ Wv,
    const float* __restrict__ bq,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const block_q8_1* __restrict__ X,
    float* __restrict__ Q,
    float* __restrict__ K_out,
    float* __restrict__ V,
    int Nq,
    int Nk,
    int Nv,
    int K,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = (blockIdx.x << 2) + warp_id;
    int b_tile = blockIdx.y * 8;
    int total_n = Nq + Nk + Nv;
    if (g_row >= total_n) return;

    const block_q8_0* W;
    const float* bias;
    float* Y;
    int row, n_out;
    if (g_row < Nq) {
        W = Wq; bias = bq; Y = Q; row = g_row; n_out = Nq;
    } else if (g_row < Nq + Nk) {
        W = Wk; bias = bk; Y = K_out; row = g_row - Nq; n_out = Nk;
    } else {
        W = Wv; bias = bv; Y = V; row = g_row - Nq - Nk; n_out = Nv;
    }

    int nb = K >> 5;
    const block_q8_0* w_row = W + (size_t)row * nb;
    int b_rem = B - b_tile;
    if (b_rem > 8) b_rem = 8;

    switch (b_rem) {
        case 1: gemv_q8_0_q8_1_body<1>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
        case 2: gemv_q8_0_q8_1_body<2>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
        case 3: gemv_q8_0_q8_1_body<3>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
        case 4: gemv_q8_0_q8_1_body<4>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
        case 5: gemv_q8_0_q8_1_body<5>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
        case 6: gemv_q8_0_q8_1_body<6>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
        case 7: gemv_q8_0_q8_1_body<7>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
        default: gemv_q8_0_q8_1_body<8>(w_row, X, Y, bias, row, b_tile, n_out, nb, 0, lane); break;
    }
}

// ============================================================================
// 15. INDIRECT-CONTROL GRAPHABLE GPU MoE KERNELS (Wave 7A: 3 WDDM launches -> 1 cuGraphLaunch!)
// Reads expert pointers, routing weights, and `n_jobs` from a zero-copy mapped
// `MoeIndirectCtrl` block in pinned host RAM -> allows capturing the ENTIRE GPU MoE
// expert pass [Gate+Up -> SwiGLU+Q8_1 -> Down+Add] into ONE fixed CUDA Graph!
// Supports Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 (covering LFM2.5, Qwen3-30B, Qwen4-35B!).
// ============================================================================
struct MoeIndirectCtrl {
    uint64_t gate[16];
    uint64_t up[16];
    uint64_t down[16];
    float    weight[16];
    int32_t  tok_bi[16];
    int32_t  n_jobs;
    int32_t  batch_b;
};

extern "C" __global__ void swiglu_and_q8_1_indirect(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    block_q8_1* __restrict__ out_q8,
    int K
) {
    int blk = blockIdx.x;
    int job = blockIdx.y;
    int lane = threadIdx.x;
    int nb = K >> 5;
    if (job >= ctrl->n_jobs || blk >= nb) return;

    size_t idx = (size_t)job * K + (blk << 5) + lane;
    float g = gate[idx];
    float v = (g / (1.0f + expf(-g))) * up[idx];

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax / 127.0f;
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }

    block_q8_1* out = &out_q8[(size_t)job * nb + blk];
    out->qs[lane] = (int8_t)q;
    if (lane == 0) {
        out->ds = make_float2(d, d * (float)qsum);
    }
}

extern "C" __global__ void moe_indirect_gate_up_q2_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int job = blockIdx.y;
    if (job >= ctrl->n_jobs) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int is_up = blockIdx.z;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q2_K* W = reinterpret_cast<const block_q2_K*>(is_up ? ctrl->up[job] : ctrl->gate[job]);
    const block_q2_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)ctrl->tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q2_K* wb = &w_row[i];
        float d = __half2float(__ldg(&wb->d));
        float dmin = __half2float(__ldg(&wb->dmin));
        uint8_t sc = __ldg(&wb->scales[sc_idx]);
        float dl = d * (float)(sc & 0x0F);
        float ml = dmin * (float)(sc >> 4);
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(wb->qs + half_l * 32 + pos8);
        uint32_t w0 = __ldg(&qp[0]);
        uint32_t w1 = __ldg(&qp[1]);
        int q0 = (int)((w0 >> j_shift) & 0x03030303u);
        int q1 = (int)((w1 >> j_shift) & 0x03030303u);
        const block_q8_1* xb = &x_ptr[i * 8 + sb];
        int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
        int dot  = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0));
        int xsum = __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
        acc = fmaf(__ldg(&xb->ds.x), dl * (float)dot - ml * (float)xsum, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void moe_indirect_gate_up_q4_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int job = blockIdx.y;
    if (job >= ctrl->n_jobs) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int is_up = blockIdx.z;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q4_K* W = reinterpret_cast<const block_q4_K*>(is_up ? ctrl->up[job] : ctrl->gate[job]);
    const block_q4_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)ctrl->tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    float acc = 0.0f;
    for (int i = blk_off; i < nb_k; i += 4) {
        const block_q4_K* wb = &w_row[i];
        uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
        uint4 hdr = __ldg((const uint4*)wb);
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);

        const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
        int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
        int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
        int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
        int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

        int d0 = __dp4a((int)(w16.x & 0x0F0F0F0Fu), x0a.x, __dp4a((int)(w16.y & 0x0F0F0F0Fu), x0a.y,
                 __dp4a((int)(w16.z & 0x0F0F0F0Fu), x0b.x, __dp4a((int)(w16.w & 0x0F0F0F0Fu), x0b.y, 0))));
        int d1 = __dp4a((int)((w16.x >> 4) & 0x0F0F0F0Fu), x1a.x, __dp4a((int)((w16.y >> 4) & 0x0F0F0F0Fu), x1a.y,
                 __dp4a((int)((w16.z >> 4) & 0x0F0F0F0Fu), x1b.x, __dp4a((int)((w16.w >> 4) & 0x0F0F0F0Fu), x1b.y, 0))));

        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);
        acc = fmaf(d * (float)sc0 * xds0.x, (float)d0, acc);
        acc = fmaf(d * (float)sc1 * xds1.x, (float)d1, acc);
        if (half_c == 0) {
            acc = fmaf(-dmin * (float)m0, xds0.y, acc);
            acc = fmaf(-dmin * (float)m1, xds1.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void moe_indirect_gate_up_q5_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int job = blockIdx.y;
    if (job >= ctrl->n_jobs) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int is_up = blockIdx.z;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q5_K* W = reinterpret_cast<const block_q5_K*>(is_up ? ctrl->up[job] : ctrl->gate[job]);
    const block_q5_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)ctrl->tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int chunk = lane >> 3;
    int pos4  = lane & 7;
    int sb_lo = chunk * 2;
    int sb_hi = sb_lo + 1;

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q5_K* wb = &w_row[i];
        uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + lane);
        uint32_t h4 = __ldg(((const uint32_t*)wb->qh) + pos4);
        uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
        __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
        float d = __low2float(dd), dmin = __high2float(dd);
        uint32_t sc0, m0, sc1, m1;
        get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
        uint32_t hb0 = ((h4 >> sb_lo) & 0x01010101u) << 4;
        uint32_t hb1 = ((h4 >> sb_hi) & 0x01010101u) << 4;
        const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
        int dot0 = __dp4a((int)((w4 & 0x0F0F0F0Fu) | hb0), __ldg(((const int*)xb0->qs) + pos4), 0);
        int dot1 = __dp4a((int)(((w4 >> 4) & 0x0F0F0F0Fu) | hb1), __ldg(((const int*)xb1->qs) + pos4), 0);
        float2 xds0 = __ldg(&xb0->ds);
        float2 xds1 = __ldg(&xb1->ds);
        acc = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc);
        acc = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc);
        if (pos4 == 0) {
            acc = fmaf(-dmin * (float)m0, xds0.y, acc);
            acc = fmaf(-dmin * (float)m1, xds1.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void moe_indirect_gate_up_q6_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int job = blockIdx.y;
    if (job >= ctrl->n_jobs) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int is_up = blockIdx.z;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    const block_q6_K* W = reinterpret_cast<const block_q6_K*>(is_up ? ctrl->up[job] : ctrl->gate[job]);
    const block_q6_K* w_row = W + (size_t)row * nb_k;
    const block_q8_1* x_ptr = X + (size_t)ctrl->tok_bi[job] * nb_8;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    int half_idx = lane >> 4;
    int hl       = lane & 15;
    int sub_half = hl >> 3;
    int pos4     = hl & 7;
    int is_hi16  = pos4 >> 2;
    int sb_lo    = half_idx * 4 + sub_half;
    int sb_hi    = sb_lo + 2;
    int qh_sh_lo = sub_half * 2;
    int qh_sh_hi = (sub_half + 2) * 2;
    int sc_lo_i  = half_idx * 8 + sub_half * 2 + is_hi16;
    int sc_hi_i  = half_idx * 8 + (sub_half + 2) * 2 + is_hi16;
    int ql_off   = half_idx * 64 + sub_half * 32 + pos4 * 4;
    int qh_off   = half_idx * 32 + pos4 * 4;

    float acc = 0.0f;
    for (int i = 0; i < nb_k; ++i) {
        const block_q6_K* wb = &w_row[i];
        float d = __half2float(__ldg(&wb->d));
        float sc_lo = (float)__ldg(&wb->scales[sc_lo_i]);
        float sc_hi = (float)__ldg(&wb->scales[sc_hi_i]);
        uint32_t l4 = load_u32_2b(wb->ql + ql_off);
        uint32_t h4 = load_u32_2b(wb->qh + qh_off);
        int q_lo = (int)((l4 & 0x0F0F0F0Fu) | (((h4 >> qh_sh_lo) & 0x03030303u) << 4));
        int q_hi = (int)(((l4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> qh_sh_hi) & 0x03030303u) << 4));
        const block_q8_1* xb_lo = &x_ptr[i * 8 + sb_lo];
        const block_q8_1* xb_hi = &x_ptr[i * 8 + sb_hi];
        int x_lo = __ldg(((const int*)xb_lo->qs) + pos4);
        int x_hi = __ldg(((const int*)xb_hi->qs) + pos4);
        int dot_lo = __dp4a(q_lo, x_lo, 0) - 32 * __dp4a(0x01010101, x_lo, 0);
        int dot_hi = __dp4a(q_hi, x_hi, 0) - 32 * __dp4a(0x01010101, x_hi, 0);
        acc = fmaf(d * sc_lo * __ldg(&xb_lo->ds.x), (float)dot_lo, acc);
        acc = fmaf(d * sc_hi * __ldg(&xb_hi->ds.x), (float)dot_hi, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void moe_indirect_gate_up_q8_0_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ X,
    float* __restrict__ GateOut,
    float* __restrict__ UpOut,
    int N,
    int K
) {
    int job = blockIdx.y;
    if (job >= ctrl->n_jobs) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int is_up = blockIdx.z;
    if (row >= N) return;

    int nb = K >> 5;
    const block_q8_0* W = reinterpret_cast<const block_q8_0*>(is_up ? ctrl->up[job] : ctrl->gate[job]);
    const block_q8_0* w_row = W + (size_t)row * nb;
    const block_q8_1* x_vec = X + (size_t)ctrl->tok_bi[job] * nb;
    float* Y = (is_up ? UpOut : GateOut) + (size_t)job * N;

    float acc = 0.0f;
    if ((nb & 7) == 0 && ((((size_t)w_row) & 3u) == 0)) {
        int b_id = lane >> 2;
        int q8 = lane & 3;
        for (int i = 0; i < nb; i += 8) {
            float wd; int w0, w1;
            q8_0_load_8blks_branchless(w_row + i, b_id, q8, wd, w0, w1);
            const block_q8_1* xb = &x_vec[i + b_id];
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);
            acc = fmaf(wd * __ldg(&xb->ds.x), (float)__dp4a(w0, x8.x, __dp4a(w1, x8.y, 0)), acc);
        }
    } else {
        for (int i = lane; i < nb; i += 32) {
            const block_q8_0* wb = &w_row[i];
            const block_q8_1* xb = &x_vec[i];
            float wd = __half2float(__ldg(&wb->d));
            float xd = __ldg(&xb->ds.x);
            const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int2 xv = __ldg(&x2[j]);
                int w0 = (int)load_u32_2b(&wb->qs[j * 8]);
                int w1 = (int)load_u32_2b(&wb->qs[j * 8 + 4]);
                sumi = __dp4a(w0, xv.x, __dp4a(w1, xv.y, sumi));
            }
            acc = fmaf(wd * xd, (float)sumi, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[row] = acc;
}

extern "C" __global__ void moe_indirect_down_add_q2_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int n_jobs = ctrl->n_jobs;
    int b = blockIdx.y;
    if (n_jobs <= 0 || b >= ctrl->batch_b) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);

    float total = 0.0f;
    for (int job = 0; job < n_jobs; ++job) {
        if (ctrl->tok_bi[job] != b) continue;
        const block_q2_K* W = reinterpret_cast<const block_q2_K*>(ctrl->down[job]);
        const block_q2_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q2_K* wb = &w_row[i];
            float d = __half2float(__ldg(&wb->d));
            float dmin = __half2float(__ldg(&wb->dmin));
            uint8_t sc = __ldg(&wb->scales[sc_idx]);
            float dl = d * (float)(sc & 0x0F);
            float ml = dmin * (float)(sc >> 4);
            const uint32_t* qp = reinterpret_cast<const uint32_t*>(wb->qs + half_l * 32 + pos8);
            uint32_t w0 = __ldg(&qp[0]);
            uint32_t w1 = __ldg(&qp[1]);
            int q0 = (int)((w0 >> j_shift) & 0x03030303u);
            int q1 = (int)((w1 >> j_shift) & 0x03030303u);
            const block_q8_1* xb = &x_ptr[i * 8 + sb];
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
            int dot  = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0));
            int xsum = __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
            acc = fmaf(__ldg(&xb->ds.x), dl * (float)dot - ml * (float)xsum, acc);
        }
        total = fmaf(ctrl->weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}

extern "C" __global__ void moe_indirect_down_add_q3_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int n_jobs = ctrl->n_jobs;
    int b = blockIdx.y;
    if (n_jobs <= 0 || b >= ctrl->batch_b) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int sb = lane >> 2;
    int p  = lane & 3;
    int half_l = sb >> 2;
    int j_shift = (sb & 3) * 2;
    int pos8 = p * 8;
    int sc_idx = sb * 2 + (p >> 1);
    int u_idx = sc_idx >> 2;
    int a_off = (u_idx & 1) << 2;
    int a_sh  = (u_idx & 2) << 1;
    int t_sh  = u_idx << 1;
    int b_sh  = (sc_idx & 3) << 3;
    const uint32_t km1 = 0x03030303u;
    const uint32_t km2 = 0x0f0f0f0fu;

    float total = 0.0f;
    for (int job = 0; job < n_jobs; ++job) {
        if (ctrl->tok_bi[job] != b) continue;
        const block_q3_K* W = reinterpret_cast<const block_q3_K*>(ctrl->down[job]);
        const block_q3_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q3_K* wb = &w_row[i];
            float d_all = __half2float(__ldg(&wb->d));
            uint32_t a_w = load_u32_2b(wb->scales + a_off);
            uint32_t tmp = load_u32_2b(wb->scales + 8);
            uint32_t sc_w = ((a_w >> a_sh) & km2) | (((tmp >> t_sh) & km1) << 4);
            int sc_val = (int)((sc_w >> b_sh) & 0xFFu) - 32;
            float dl = d_all * (float)sc_val;

            const uint8_t* qp = wb->qs + half_l * 32 + pos8;
            const uint8_t* hp = wb->hmask + pos8;
            uint32_t w0 = load_u32_2b(qp);
            uint32_t w1 = load_u32_2b(qp + 4);
            uint32_t h0 = load_u32_2b(hp);
            uint32_t h1 = load_u32_2b(hp + 4);
            int q0 = (int)(((w0 >> j_shift) & 0x03030303u) | (((h0 >> sb) & 0x01010101u) << 2));
            int q1 = (int)(((w1 >> j_shift) & 0x03030303u) | (((h1 >> sb) & 0x01010101u) << 2));

            const block_q8_1* xb = &x_ptr[i * 8 + sb];
            int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs + pos8));
            int dot = __dp4a(q0, x8.x, __dp4a(q1, x8.y, 0))
                    - 4 * __dp4a(0x01010101, x8.x, __dp4a(0x01010101, x8.y, 0));
            acc = fmaf(dl * __ldg(&xb->ds.x), (float)dot, acc);
        }
        total = fmaf(ctrl->weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}

extern "C" __global__ void moe_indirect_down_add_q4_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int n_jobs = ctrl->n_jobs;
    int b = blockIdx.y;
    if (n_jobs <= 0 || b >= ctrl->batch_b) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int sb_lane = lane & 7;
    int blk_off = lane >> 3;
    int chunk   = sb_lane >> 1;
    int half_c  = sb_lane & 1;
    int sb_lo   = chunk * 2;
    int sb_hi   = sb_lo + 1;

    float total = 0.0f;
    for (int job = 0; job < n_jobs; ++job) {
        if (ctrl->tok_bi[job] != b) continue;
        const block_q4_K* W = reinterpret_cast<const block_q4_K*>(ctrl->down[job]);
        const block_q4_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = blk_off; i < nb_k; i += 4) {
            const block_q4_K* wb = &w_row[i];
            uint4 w16 = __ldg(((const uint4*)wb->qs) + sb_lane);
            uint4 hdr = __ldg((const uint4*)wb);
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);

            const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
            int2 x0a = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16));
            int2 x0b = __ldg(reinterpret_cast<const int2*>(xb0->qs + half_c * 16 + 8));
            int2 x1a = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16));
            int2 x1b = __ldg(reinterpret_cast<const int2*>(xb1->qs + half_c * 16 + 8));

            int d0 = __dp4a((int)(w16.x & 0x0F0F0F0Fu), x0a.x, __dp4a((int)(w16.y & 0x0F0F0F0Fu), x0a.y,
                     __dp4a((int)(w16.z & 0x0F0F0F0Fu), x0b.x, __dp4a((int)(w16.w & 0x0F0F0F0Fu), x0b.y, 0))));
            int d1 = __dp4a((int)((w16.x >> 4) & 0x0F0F0F0Fu), x1a.x, __dp4a((int)((w16.y >> 4) & 0x0F0F0F0Fu), x1a.y,
                     __dp4a((int)((w16.z >> 4) & 0x0F0F0F0Fu), x1b.x, __dp4a((int)((w16.w >> 4) & 0x0F0F0F0Fu), x1b.y, 0))));

            float2 xds0 = __ldg(&xb0->ds);
            float2 xds1 = __ldg(&xb1->ds);
            acc = fmaf(d * (float)sc0 * xds0.x, (float)d0, acc);
            acc = fmaf(d * (float)sc1 * xds1.x, (float)d1, acc);
            if (half_c == 0) {
                acc = fmaf(-dmin * (float)m0, xds0.y, acc);
                acc = fmaf(-dmin * (float)m1, xds1.y, acc);
            }
        }
        total = fmaf(ctrl->weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}

extern "C" __global__ void moe_indirect_down_add_q5_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int n_jobs = ctrl->n_jobs;
    int b = blockIdx.y;
    if (n_jobs <= 0 || b >= ctrl->batch_b) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int chunk = lane >> 3;
    int pos4  = lane & 7;
    int sb_lo = chunk * 2;
    int sb_hi = sb_lo + 1;

    float total = 0.0f;
    for (int job = 0; job < n_jobs; ++job) {
        if (ctrl->tok_bi[job] != b) continue;
        const block_q5_K* W = reinterpret_cast<const block_q5_K*>(ctrl->down[job]);
        const block_q5_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q5_K* wb = &w_row[i];
            uint32_t w4 = __ldg(((const uint32_t*)wb->qs) + lane);
            uint32_t h4 = __ldg(((const uint32_t*)wb->qh) + pos4);
            uint4 hdr = __ldg(reinterpret_cast<const uint4*>(wb));
            __half2 dd = *reinterpret_cast<const __half2*>(&hdr.x);
            float d = __low2float(dd), dmin = __high2float(dd);
            uint32_t sc0, m0, sc1, m1;
            get_scale_min_k4_chunk(chunk, hdr.y, hdr.z, hdr.w, &sc0, &m0, &sc1, &m1);
            uint32_t hb0 = ((h4 >> sb_lo) & 0x01010101u) << 4;
            uint32_t hb1 = ((h4 >> sb_hi) & 0x01010101u) << 4;
            const block_q8_1* xb0 = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb1 = &x_ptr[i * 8 + sb_hi];
            int dot0 = __dp4a((int)((w4 & 0x0F0F0F0Fu) | hb0), __ldg(((const int*)xb0->qs) + pos4), 0);
            int dot1 = __dp4a((int)(((w4 >> 4) & 0x0F0F0F0Fu) | hb1), __ldg(((const int*)xb1->qs) + pos4), 0);
            float2 xds0 = __ldg(&xb0->ds);
            float2 xds1 = __ldg(&xb1->ds);
            acc = fmaf(d * (float)sc0 * xds0.x, (float)dot0, acc);
            acc = fmaf(d * (float)sc1 * xds1.x, (float)dot1, acc);
            if (pos4 == 0) {
                acc = fmaf(-dmin * (float)m0, xds0.y, acc);
                acc = fmaf(-dmin * (float)m1, xds1.y, acc);
            }
        }
        total = fmaf(ctrl->weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}

extern "C" __global__ void moe_indirect_down_add_q6_K_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int n_jobs = ctrl->n_jobs;
    int b = blockIdx.y;
    if (n_jobs <= 0 || b >= ctrl->batch_b) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb_k = K >> 8;
    int nb_8 = K >> 5;
    int half_idx = lane >> 4;
    int hl       = lane & 15;
    int sub_half = hl >> 3;
    int pos4     = hl & 7;
    int is_hi16  = pos4 >> 2;
    int sb_lo    = half_idx * 4 + sub_half;
    int sb_hi    = sb_lo + 2;
    int qh_sh_lo = sub_half * 2;
    int qh_sh_hi = (sub_half + 2) * 2;
    int sc_lo_i  = half_idx * 8 + sub_half * 2 + is_hi16;
    int sc_hi_i  = half_idx * 8 + (sub_half + 2) * 2 + is_hi16;
    int ql_off   = half_idx * 64 + sub_half * 32 + pos4 * 4;
    int qh_off   = half_idx * 32 + pos4 * 4;

    float total = 0.0f;
    for (int job = 0; job < n_jobs; ++job) {
        if (ctrl->tok_bi[job] != b) continue;
        const block_q6_K* W = reinterpret_cast<const block_q6_K*>(ctrl->down[job]);
        const block_q6_K* w_row = W + (size_t)row * nb_k;
        const block_q8_1* x_ptr = MidQ8 + (size_t)job * nb_8;
        float acc = 0.0f;
        for (int i = 0; i < nb_k; ++i) {
            const block_q6_K* wb = &w_row[i];
            float d = __half2float(__ldg(&wb->d));
            float sc_lo = (float)__ldg(&wb->scales[sc_lo_i]);
            float sc_hi = (float)__ldg(&wb->scales[sc_hi_i]);
            uint32_t l4 = load_u32_2b(wb->ql + ql_off);
            uint32_t h4 = load_u32_2b(wb->qh + qh_off);
            int q_lo = (int)((l4 & 0x0F0F0F0Fu) | (((h4 >> qh_sh_lo) & 0x03030303u) << 4));
            int q_hi = (int)(((l4 >> 4) & 0x0F0F0F0Fu) | (((h4 >> qh_sh_hi) & 0x03030303u) << 4));
            const block_q8_1* xb_lo = &x_ptr[i * 8 + sb_lo];
            const block_q8_1* xb_hi = &x_ptr[i * 8 + sb_hi];
            int x_lo = __ldg(((const int*)xb_lo->qs) + pos4);
            int x_hi = __ldg(((const int*)xb_hi->qs) + pos4);
            int dot_lo = __dp4a(q_lo, x_lo, 0) - 32 * __dp4a(0x01010101, x_lo, 0);
            int dot_hi = __dp4a(q_hi, x_hi, 0) - 32 * __dp4a(0x01010101, x_hi, 0);
            acc = fmaf(d * sc_lo * __ldg(&xb_lo->ds.x), (float)dot_lo, acc);
            acc = fmaf(d * sc_hi * __ldg(&xb_hi->ds.x), (float)dot_hi, acc);
        }
        total = fmaf(ctrl->weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}

extern "C" __global__ void moe_indirect_down_add_q8_0_q8_1(
    const MoeIndirectCtrl* __restrict__ ctrl,
    const block_q8_1* __restrict__ MidQ8,
    float* __restrict__ X_res,
    int N,
    int K
) {
    int n_jobs = ctrl->n_jobs;
    int b = blockIdx.y;
    if (n_jobs <= 0 || b >= ctrl->batch_b) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) return;

    int nb = K >> 5;
    float total = 0.0f;
    for (int job = 0; job < n_jobs; ++job) {
        if (ctrl->tok_bi[job] != b) continue;
        const block_q8_0* W = reinterpret_cast<const block_q8_0*>(ctrl->down[job]);
        const block_q8_0* w_row = W + (size_t)row * nb;
        const block_q8_1* x_vec = MidQ8 + (size_t)job * nb;
        float acc = 0.0f;
        if ((nb & 7) == 0 && ((((size_t)w_row) & 3u) == 0)) {
            int b_id = lane >> 2;
            int q8 = lane & 3;
            for (int i = 0; i < nb; i += 8) {
                float wd; int w0, w1;
                q8_0_load_8blks_branchless(w_row + i, b_id, q8, wd, w0, w1);
                const block_q8_1* xb = &x_vec[i + b_id];
                int2 x8 = __ldg(reinterpret_cast<const int2*>(xb->qs) + q8);
                acc = fmaf(wd * __ldg(&xb->ds.x), (float)__dp4a(w0, x8.x, __dp4a(w1, x8.y, 0)), acc);
            }
        } else {
            for (int i = lane; i < nb; i += 32) {
                const block_q8_0* wb = &w_row[i];
                const block_q8_1* xb = &x_vec[i];
                float wd = __half2float(__ldg(&wb->d));
                float xd = __ldg(&xb->ds.x);
                const int2* x2 = reinterpret_cast<const int2*>(xb->qs);
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int2 xv = __ldg(&x2[j]);
                    int w0 = (int)load_u32_2b(&wb->qs[j * 8]);
                    int w1 = (int)load_u32_2b(&wb->qs[j * 8 + 4]);
                    sumi = __dp4a(w0, xv.x, __dp4a(w1, xv.y, sumi));
                }
                acc = fmaf(wd * xd, (float)sumi, acc);
            }
        }
        total = fmaf(ctrl->weight[job], acc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) X_res[(size_t)b * N + row] += total;
}
