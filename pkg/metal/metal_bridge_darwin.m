#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_bridge.h"

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;

static id<MTLComputePipelineState> g_pipeline_f32        = nil;
static id<MTLComputePipelineState> g_pipeline_f16        = nil;
static id<MTLComputePipelineState> g_pipeline_q4_0       = nil;
static id<MTLComputePipelineState> g_pipeline_q8_0       = nil;
static id<MTLComputePipelineState> g_pipeline_q4_k       = nil;
static id<MTLComputePipelineState> g_pipeline_q6_k       = nil;
static id<MTLComputePipelineState> g_pipeline_q2_k       = nil;
static id<MTLComputePipelineState> g_pipeline_q3_k       = nil;

static id<MTLComputePipelineState> g_pipeline_gemm_q4_0  = nil;
static id<MTLComputePipelineState> g_pipeline_gemm_q8_0  = nil;
static id<MTLComputePipelineState> g_pipeline_gemm_q4_k  = nil;
static id<MTLComputePipelineState> g_pipeline_gemm_q6_k  = nil;
static id<MTLComputePipelineState> g_pipeline_gemm_fused_gate_up_q4_k = nil;

static id<MTLComputePipelineState> g_pipeline_fused_gate_up_q4_0 = nil;
static id<MTLComputePipelineState> g_pipeline_fused_gate_up_q8_0 = nil;
static id<MTLComputePipelineState> g_pipeline_fused_gate_up_q4_k = nil;
static id<MTLComputePipelineState> g_pipeline_fused_gate_up_q6_k = nil;
static id<MTLComputePipelineState> g_pipeline_sample_argmax      = nil;
static id<MTLComputePipelineState> g_pipeline_sample_argmax_s1   = nil;
static id<MTLComputePipelineState> g_pipeline_sample_argmax_s2   = nil;

static id<MTLComputePipelineState> g_pipeline_rmsnorm    = nil;
static id<MTLComputePipelineState> g_pipeline_rope       = nil;
static id<MTLComputePipelineState> g_pipeline_attn       = nil;
static id<MTLComputePipelineState> g_pipeline_kv_write   = nil;
static id<MTLComputePipelineState> g_pipeline_swiglu     = nil;
static id<MTLComputePipelineState> g_pipeline_residual   = nil;
static id<MTLComputePipelineState> g_pipeline_residual_rmsnorm = nil;

static id<MTLComputePipelineState> g_pipeline_conv1d_step         = nil;
static id<MTLComputePipelineState> g_pipeline_ssm_step            = nil;
static id<MTLComputePipelineState> g_pipeline_qwen35_split_q_gate = nil;
static id<MTLComputePipelineState> g_pipeline_qwen35_attn_gate     = nil;
static id<MTLComputePipelineState> g_pipeline_qwen35_norm_rope    = nil;
static id<MTLComputePipelineState> g_pipeline_embed_lookup_q4_k = nil;
static id<MTLComputePipelineState> g_pipeline_qwen35_fused_split_norm_rope = nil;

static id<MTLComputePipelineState> g_pipeline_conv1d_batch          = nil;
static id<MTLComputePipelineState> g_pipeline_ssm_batch             = nil;
static id<MTLComputePipelineState> g_pipeline_attention_gqa_batch   = nil;
static id<MTLComputePipelineState> g_pipeline_kv_write_batch        = nil;
static id<MTLComputePipelineState> g_pipeline_split_q_gate_batch    = nil;
static id<MTLComputePipelineState> g_pipeline_rope_norm_batch       = nil;
static id<MTLComputePipelineState> g_pipeline_rmsnorm_batch         = nil;
static id<MTLComputePipelineState> g_pipeline_residual_rmsnorm_batch = nil;
static id<MTLComputePipelineState> g_pipeline_embed_lookup_q4_k_batch = nil;

static id<MTLBuffer> g_k_cache = nil;
static id<MTLBuffer> g_v_cache = nil;

static id<MTLBuffer> g_buf_x = nil;
static id<MTLBuffer> g_buf_xb = nil;
static id<MTLBuffer> g_buf_q = nil;
static id<MTLBuffer> g_buf_k = nil;
static id<MTLBuffer> g_buf_v = nil;
static id<MTLBuffer> g_buf_attn_out = nil;
static id<MTLBuffer> g_buf_attn_proj = nil;
static id<MTLBuffer> g_buf_gate = nil;
static id<MTLBuffer> g_buf_up = nil;
static id<MTLBuffer> g_buf_down = nil;
static id<MTLBuffer> g_buf_logits = nil;
static id<MTLBuffer> g_buf_token  = nil;
static id<MTLBuffer> g_buf_argmax_vals = nil;
static id<MTLBuffer> g_buf_argmax_idxs = nil;

static id<MTLBuffer> g_buf_ssm_gate         = nil;
static id<MTLBuffer> g_buf_ssm_qkv          = nil;
static id<MTLBuffer> g_buf_ssm_conv_out     = nil;
static id<MTLBuffer> g_buf_ssm_alpha        = nil;
static id<MTLBuffer> g_buf_ssm_beta         = nil;
static id<MTLBuffer> g_buf_ssm_out          = nil;
static id<MTLBuffer> g_buf_q_raw            = nil;
static id<MTLBuffer> g_buf_qwen35_attn_gate = nil;
static id<MTLBuffer> g_ssm_conv_state       = nil;
static id<MTLBuffer> g_ssm_state            = nil;

static id<MTLCommandBuffer> g_batch_cmd = nil;
static id<MTLComputeCommandEncoder> g_batch_encoder = nil;

static const char* METAL_SOURCE = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct block_q4_0 {
    half d;
    uint8_t qs[16];
};

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct block_q4_k {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct block_q6_k {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};

struct block_q2_k {
    uint8_t scales[16];
    uint8_t qs[64];
    half    d;
    half    dmin;
};

struct block_q3_k {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half    d;
};

static inline void get_scale_min_k4(int j, device const uint8_t* q, thread float& d_val, thread float& m_val, float d, float dmin) {
    if (j < 4) {
        d_val = float(q[j] & 63) * d;
        m_val = float(q[j + 4] & 63) * dmin;
    } else {
        d_val = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) * d;
        m_val = float((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4)) * dmin;
    }
}

// --- 128-Thread Cooperative 8-Row SIMD Vectorized GEMV Kernels ---

// 128-Thread 8-Row Vectorized F32 GEMV (128-bit Vector Loads)
kernel void gemv_f32(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const float* w            [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= rows) return;

    threadgroup float tg_sums[4][8];

    uint cols4 = cols / 4;
    device const float4* w4 = (device const float4*)w;
    device const float4* r_ptrs4[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint r = r0 + i;
        r_ptrs4[i] = (r < rows) ? (w4 + r * cols4) : (w4 + r0 * cols4);
    }

    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint c = tid; c < cols4; c += 128) {
        uint col = c * 4;
        float4 x_val = float4(x[col], x[col+1], x[col+2], x[col+3]);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            sums[i] += dot(r_ptrs4[i][c], x_val);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums[i] = simd_sum(sums[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_sums[simd_id][i] = sums[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float total = tg_sums[0][i] + tg_sums[1][i] + tg_sums[2][i] + tg_sums[3][i];
            if (r0 + i < rows) y[r0 + i] = total;
        }
    }
}

// 128-Thread 8-Row Vectorized F16 GEMV (64-bit/128-bit Vector Loads)
kernel void gemv_f16(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const half* w             [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= rows) return;

    threadgroup float tg_sums[4][8];

    uint cols4 = cols / 4;
    device const half4* w4 = (device const half4*)w;
    device const half4* r_ptrs4[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint r = r0 + i;
        r_ptrs4[i] = (r < rows) ? (w4 + r * cols4) : (w4 + r0 * cols4);
    }

    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint c = tid; c < cols4; c += 128) {
        uint col = c * 4;
        float4 x_val = float4(x[col], x[col+1], x[col+2], x[col+3]);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float4 w_val = float4(r_ptrs4[i][c]);
            sums[i] += dot(w_val, x_val);
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums[i] = simd_sum(sums[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_sums[simd_id][i] = sums[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float total = tg_sums[0][i] + tg_sums[1][i] + tg_sums[2][i] + tg_sums[3][i];
            if (r0 + i < rows) y[r0 + i] = total;
        }
    }
}

// 128-Thread 8-Row Vectorized Q4_0 GEMV
kernel void gemv_q4_0(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q4_0* w       [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= rows) return;

    threadgroup float tg_sums[4][8];

    uint num_blocks = cols / 32;
    device const block_q4_0* r_blocks[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint r = r0 + i;
        r_blocks[i] = (r < rows) ? (w + r * num_blocks) : (w + r0 * num_blocks);
    }

    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = tid; b < num_blocks; b += 128) {
        uint x_off = b * 32;
        float x_low[16], x_high[16];
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            x_low[j]  = x[x_off + j];
            x_high[j] = x[x_off + j + 16];
        }

        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < rows) {
                device const block_q4_0& blk = r_blocks[i][b];
                float d = float(blk.d);
                device const uint8_t* qs = blk.qs;
                float b_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; j++) {
                    uint8_t val = qs[j];
                    b_sum += float(int(val & 0x0F) - 8) * x_low[j] + float(int((val >> 4) & 0x0F) - 8) * x_high[j];
                }
                sums[i] += b_sum * d;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums[i] = simd_sum(sums[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_sums[simd_id][i] = sums[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float total = tg_sums[0][i] + tg_sums[1][i] + tg_sums[2][i] + tg_sums[3][i];
            if (r0 + i < rows) y[r0 + i] = total;
        }
    }
}

// 128-Thread 8-Row Vectorized Q8_0 GEMV
kernel void gemv_q8_0(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q8_0* w       [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= rows) return;

    threadgroup float tg_sums[4][8];

    uint num_blocks = cols / 32;
    device const block_q8_0* r_blocks[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint r = r0 + i;
        r_blocks[i] = (r < rows) ? (w + r * num_blocks) : (w + r0 * num_blocks);
    }

    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = tid; b < num_blocks; b += 128) {
        uint x_off = b * 32;
        float x_vals[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            x_vals[j] = x[x_off + j];
        }

        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < rows) {
                device const block_q8_0& blk = r_blocks[i][b];
                float d = float(blk.d);
                device const int8_t* qs = blk.qs;
                float b_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; j++) {
                    b_sum += float(qs[j]) * x_vals[j];
                }
                sums[i] += b_sum * d;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums[i] = simd_sum(sums[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_sums[simd_id][i] = sums[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            float total = tg_sums[0][i] + tg_sums[1][i] + tg_sums[2][i] + tg_sums[3][i];
            if (r0 + i < rows) y[r0 + i] = total;
        }
    }
}

// High-bandwidth branchless Q4_K GEMV (4 SIMDgroups x 4 rows = 16 rows/TG, 128 threads, ~293 GB/s on M1 Max)
kernel void gemv_q4_k(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q4_k* w       [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const short NSG = 4;
    const short NR0 = 4;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short sgitg = tid >> 5;
    const short tiisg = tid & 31;

    const short ix = tiisg >> 3;  // 0..3 (4 blocks per SG)
    const short it = tiisg & 7;   // 0..7
    const short iq = it >> 2;     // 0 or 1
    const short ir = it & 3;      // 0..3

    const uint nb = cols >> 8;
    const uint first_row = (tg_idx * NSG + sgitg) * NR0;
    if (first_row >= rows) return;

    // Pre-clamp row pointers once before the loop so inner row loop is 100% branchless
    device const block_q4_k* rw[4];
    #pragma unroll
    for (short r = 0; r < 4; r++) {
        uint rr = (first_row + r < rows) ? (first_row + r) : first_row;
        rw[r] = w + rr * nb;
    }

    float sumf[4] = {0.f, 0.f, 0.f, 0.f};
    device const float* y4 = x + ix * 256 + 64 * iq + 8 * ir;

    for (uint ib = ix; ib < nb; ib += 4) {
        float4 v0 = *(device const float4*)(y4 + 0);
        float4 v1 = *(device const float4*)(y4 + 4);
        float4 v2 = *(device const float4*)(y4 + 32);
        float4 v3 = *(device const float4*)(y4 + 36);
        float4 v4 = *(device const float4*)(y4 + 128);
        float4 v5 = *(device const float4*)(y4 + 132);
        float4 v6 = *(device const float4*)(y4 + 160);
        float4 v7 = *(device const float4*)(y4 + 164);

        float4 s01 = v0 + v1;
        float4 s23 = v2 + v3;
        float4 s45 = v4 + v5;
        float4 s67 = v6 + v7;
        float4 sumy = {
            s01.x + s01.y + s01.z + s01.w,
            s23.x + s23.y + s23.z + s23.w,
            s45.x + s45.y + s45.z + s45.w,
            s67.x + s67.y + s67.z + s67.w
        };

        float4 a0 = float4(v0.x, v0.z, v1.x, v1.z);
        float4 a1 = float4(v0.y, v0.w, v1.y, v1.w) * (1.f / 256.f);
        float4 a2 = float4(v2.x, v2.z, v3.x, v3.z) * (1.f / 16.f);
        float4 a3 = float4(v2.y, v2.w, v3.y, v3.w) * (1.f / 4096.f);
        float4 b0 = float4(v4.x, v4.z, v5.x, v5.z);
        float4 b1 = float4(v4.y, v4.w, v5.y, v5.w) * (1.f / 256.f);
        float4 b2 = float4(v6.x, v6.z, v7.x, v7.z) * (1.f / 16.f);
        float4 b3 = float4(v6.y, v6.w, v7.y, v7.w) * (1.f / 4096.f);

        #pragma unroll
        for (short r = 0; r < 4; r++) {
            device const block_q4_k* bp = rw[r] + ib;
            device const uint16_t* sc = (device const uint16_t*)bp->scales + iq;
            uint16_t sc16[4];
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            thread const uint8_t* sc8 = (thread const uint8_t*)sc16;

            device const uint16_t* q1 = (device const uint16_t*)bp->qs + 16 * iq + 4 * ir;
            ushort4 qv1 = *(device const ushort4*)q1;
            ushort4 qv2 = *(device const ushort4*)(q1 + 32);

            sumf[r] += float(bp->d) * (
                (dot(a0, float4(qv1 & 0x000Fu)) + dot(a1, float4(qv1 & 0x0F00u))) * float(sc8[0]) +
                (dot(a2, float4(qv1 & 0x00F0u)) + dot(a3, float4(qv1 & 0xF000u))) * float(sc8[1]) +
                (dot(b0, float4(qv2 & 0x000Fu)) + dot(b1, float4(qv2 & 0x0F00u))) * float(sc8[4]) +
                (dot(b2, float4(qv2 & 0x00F0u)) + dot(b3, float4(qv2 & 0xF000u))) * float(sc8[5])
            ) - float(bp->dmin) * (
                sumy.x * float(sc8[2]) + sumy.y * float(sc8[3]) +
                sumy.z * float(sc8[6]) + sumy.w * float(sc8[7])
            );
        }
        y4 += 4 * 256;
    }

    #pragma unroll
    for (short r = 0; r < 4; r++) {
        float sum_all = simd_sum(sumf[r]);
        if (tiisg == 0 && first_row + r < rows) {
            y[first_row + r] = sum_all;
        }
    }
}

// High-bandwidth vectorized Q6_K GEMV (4 SIMDgroups x 2 rows = 8 rows/TG, 128 threads, ~315 GB/s on M1 Max)
kernel void gemv_q6_k(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q6_k* w       [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint NSG = 4;
    const uint NR0 = 2;
    uint sgitg = tid >> 5;
    uint tiisg = tid & 31;

    uint first_row = (tg_idx * NSG + sgitg) * NR0;
    if (first_row >= rows) return;

    const uint nb = cols >> 8;
    float sumf0 = 0.0f, sumf1 = 0.0f;

    const short ix    = tiisg >> 4;
    const short s_tid = tiisg & 15;
    const short ip    = s_tid >> 3;
    const short il    = s_tid & 7;
    const short l0    = il << 2;
    const short is    = (ip << 3) + (l0 >> 4);
    const short y_offset   = (ip << 7) + l0;
    const short q_offset_l = (ip << 6) + l0;
    const short q_offset_h = (ip << 5) + l0;

    device const block_q6_k* r_w0 = w + (first_row + 0) * nb;
    device const block_q6_k* r_w1 = (first_row + 1 < rows) ? (w + (first_row + 1) * nb) : r_w0;

    for (uint i = ix; i < nb; i += 2) {
        device const float* y_vec = x + (i << 8) + y_offset;
        float4 vy0 = *(device const float4*)(y_vec + 0);
        float4 vy1 = *(device const float4*)(y_vec + 32);
        float4 vy2 = *(device const float4*)(y_vec + 64);
        float4 vy3 = *(device const float4*)(y_vec + 96);

        float4 s32 = float4(
            vy0.x + vy0.y + vy0.z + vy0.w,
            vy1.x + vy1.y + vy1.z + vy1.w,
            vy2.x + vy2.y + vy2.z + vy2.w,
            vy3.x + vy3.y + vy3.z + vy3.w
        ) * 32.0f;

        // Row 0
        {
            device const block_q6_k* bp = r_w0 + i;
            uchar4 val_q1 = *(device const packed_uchar4*)(bp->ql + q_offset_l);
            uchar4 val_q2 = *(device const packed_uchar4*)(bp->ql + q_offset_l + 32);
            uchar4 val_qh = *(device const packed_uchar4*)(bp->qh + q_offset_h);
            device const int8_t* sc = bp->scales + is;
            float d = float(bp->d);

            float4 q0 = float4((val_q1 & 0x0Fu) | ((val_qh & 0x03u) << 4));
            float4 q1 = float4((val_q2 & 0x0Fu) | ((val_qh & 0x0Cu) << 2));
            float4 q2 = float4((val_q1 >> 4)    | ((val_qh & 0x30u)));
            float4 q3 = float4((val_q2 >> 4)    | ((val_qh & 0xC0u) >> 2));

            float4 sums = float4(dot(vy0, q0), dot(vy1, q1), dot(vy2, q2), dot(vy3, q3)) - s32;
            sumf0 += d * (sums.x * float(sc[0]) + sums.y * float(sc[2]) + sums.z * float(sc[4]) + sums.w * float(sc[6]));
        }

        // Row 1
        {
            device const block_q6_k* bp = r_w1 + i;
            uchar4 val_q1 = *(device const packed_uchar4*)(bp->ql + q_offset_l);
            uchar4 val_q2 = *(device const packed_uchar4*)(bp->ql + q_offset_l + 32);
            uchar4 val_qh = *(device const packed_uchar4*)(bp->qh + q_offset_h);
            device const int8_t* sc = bp->scales + is;
            float d = float(bp->d);

            float4 q0 = float4((val_q1 & 0x0Fu) | ((val_qh & 0x03u) << 4));
            float4 q1 = float4((val_q2 & 0x0Fu) | ((val_qh & 0x0Cu) << 2));
            float4 q2 = float4((val_q1 >> 4)    | ((val_qh & 0x30u)));
            float4 q3 = float4((val_q2 >> 4)    | ((val_qh & 0xC0u) >> 2));

            float4 sums = float4(dot(vy0, q0), dot(vy1, q1), dot(vy2, q2), dot(vy3, q3)) - s32;
            sumf1 += d * (sums.x * float(sc[0]) + sums.y * float(sc[2]) + sums.z * float(sc[4]) + sums.w * float(sc[6]));
        }
    }

    float total0 = simd_sum(sumf0);
    float total1 = simd_sum(sumf1);

    if (tiisg == 0) {
        y[first_row + 0] = total0;
        if (first_row + 1 < rows) y[first_row + 1] = total1;
    }
}

// --- Batched 2D GEMM Kernels for Prompt Prefill ---

kernel void gemm_q4_0_batched(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q4_0* w       [[buffer(2)]],
    constant uint& batch_size        [[buffer(3)]],
    constant uint& rows              [[buffer(4)]],
    constant uint& cols              [[buffer(5)]],
    uint3 threadgroup_pos            [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint batch_idx = threadgroup_pos.x;
    uint row_idx   = threadgroup_pos.y;
    if (batch_idx >= batch_size || row_idx >= rows) return;

    device const float* cur_x = x + batch_idx * cols;
    uint num_blocks = cols / 32;
    device const block_q4_0* row_blocks = w + row_idx * num_blocks;

    float sum = 0.0f;
    for (uint b = tid; b < num_blocks; b += 32) {
        device const block_q4_0& blk = row_blocks[b];
        float d = float(blk.d);
        uint x_off = b * 32;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint8_t val = blk.qs[j];
            int v0 = int(val & 0x0F) - 8;
            int v1 = int((val >> 4) & 0x0F) - 8;
            block_sum += float(v0) * cur_x[x_off + j] + float(v1) * cur_x[x_off + j + 16];
        }
        sum += block_sum * d;
    }
    sum = simd_sum(sum);
    if (tid == 0) {
        y[batch_idx * rows + row_idx] = sum;
    }
}

kernel void gemm_q8_0_batched(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q8_0* w       [[buffer(2)]],
    constant uint& batch_size        [[buffer(3)]],
    constant uint& rows              [[buffer(4)]],
    constant uint& cols              [[buffer(5)]],
    uint3 threadgroup_pos            [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint batch_idx = threadgroup_pos.x;
    uint row_idx   = threadgroup_pos.y;
    if (batch_idx >= batch_size || row_idx >= rows) return;

    device const float* cur_x = x + batch_idx * cols;
    uint num_blocks = cols / 32;
    device const block_q8_0* row_blocks = w + row_idx * num_blocks;

    float sum = 0.0f;
    for (uint b = tid; b < num_blocks; b += 32) {
        device const block_q8_0& blk = row_blocks[b];
        float d = float(blk.d);
        uint x_off = b * 32;
        float block_sum = 0.0f;
        for (int j = 0; j < 32; j++) {
            block_sum += float(blk.qs[j]) * cur_x[x_off + j];
        }
        sum += block_sum * d;
    }
    sum = simd_sum(sum);
    if (tid == 0) {
        y[batch_idx * rows + row_idx] = sum;
    }
}

// Hardware simdgroup_half8x8 -> float8x8 tiled Q4_K GEMM (BM=32 tokens x BN=64 rows x BK=32, 128 threads = 4 SGs)
kernel void gemm_q4_k_batched(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q4_k* w       [[buffer(2)]],
    constant uint& batch_size        [[buffer(3)]],
    constant uint& rows              [[buffer(4)]],
    constant uint& cols              [[buffer(5)]],
    uint3 threadgroup_pos            [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint t0 = threadgroup_pos.x * 32;
    const uint r0 = threadgroup_pos.y * 64;
    if (t0 >= batch_size || r0 >= rows) return;

    const uint nb = cols >> 8;
    const uint sg = tid >> 5;
    const uint sg_t = sg >> 1; // 0 or 1 (16 tokens)
    const uint sg_r = sg & 1;  // 0 or 1 (32 rows)

    const uint lt = tid >> 2;         // 0..31
    const uint lc = (tid & 3) << 3;   // 0, 8, 16, 24

    threadgroup half sb[32 * 40]; // 32 tokens x 32 cols (stride 40 halfs = 80B)
    threadgroup half sa[64 * 40]; // 64 rows x 32 cols

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool valid_t  = (t0 + lt < batch_size);
    const bool valid_r0 = (r0 + lt < rows);
    const bool valid_r1 = (r0 + lt + 32 < rows);
    device const float* x_row = valid_t ? (x + (t0 + lt) * cols) : x;
    device const block_q4_k* w_row0 = valid_r0 ? (w + (r0 + lt) * nb) : w;
    device const block_q4_k* w_row1 = valid_r1 ? (w + (r0 + lt + 32) * nb) : w;
    threadgroup half* sb_dst  = sb + lt * 40 + lc;
    threadgroup half* sa_dst0 = sa + lt * 40 + lc;
    threadgroup half* sa_dst1 = sa + (lt + 32) * 40 + lc;

    for (uint b = 0; b < nb; b++) {
        device const block_q4_k& blk0 = w_row0[b];
        device const block_q4_k& blk1 = w_row1[b];
        float d0 = valid_r0 ? float(blk0.d) : 0.0f;
        float dm0 = valid_r0 ? float(blk0.dmin) : 0.0f;
        float d1 = valid_r1 ? float(blk1.d) : 0.0f;
        float dm1 = valid_r1 ? float(blk1.dmin) : 0.0f;

        for (uint s = 0; s < 8; s++) {
            uint k_base = b * 256 + s * 32 + lc;
            if (valid_t) {
                float4 xv0 = *(device const float4*)(x_row + k_base);
                float4 xv1 = *(device const float4*)(x_row + k_base + 4);
                *(threadgroup half4*)(sb_dst + 0) = half4(xv0);
                *(threadgroup half4*)(sb_dst + 4) = half4(xv1);
            } else {
                *(threadgroup half4*)(sb_dst + 0) = half4(0.0h);
                *(threadgroup half4*)(sb_dst + 4) = half4(0.0h);
            }

            uint pair = s >> 1;
            uint shift = (s & 1) ? 4u : 0u;

            if (valid_r0) {
                float scf, mf;
                get_scale_min_k4(int(s), blk0.scales, scf, mf, d0, dm0);
                half sc = half(scf), m = half(mf);
                uint2 q2 = *(device const uint2*)(blk0.qs + pair * 32 + lc);
                uint32_t w0 = q2.x >> shift;
                uint32_t w1 = q2.y >> shift;
                *(threadgroup half4*)(sa_dst0 + 0) = half4(half((w0>>0)&15u), half((w0>>8)&15u), half((w0>>16)&15u), half((w0>>24)&15u)) * sc - m;
                *(threadgroup half4*)(sa_dst0 + 4) = half4(half((w1>>0)&15u), half((w1>>8)&15u), half((w1>>16)&15u), half((w1>>24)&15u)) * sc - m;
            } else {
                *(threadgroup half4*)(sa_dst0 + 0) = half4(0.0h);
                *(threadgroup half4*)(sa_dst0 + 4) = half4(0.0h);
            }

            if (valid_r1) {
                float scf, mf;
                get_scale_min_k4(int(s), blk1.scales, scf, mf, d1, dm1);
                half sc = half(scf), m = half(mf);
                uint2 q2 = *(device const uint2*)(blk1.qs + pair * 32 + lc);
                uint32_t w0 = q2.x >> shift;
                uint32_t w1 = q2.y >> shift;
                *(threadgroup half4*)(sa_dst1 + 0) = half4(half((w0>>0)&15u), half((w0>>8)&15u), half((w0>>16)&15u), half((w0>>24)&15u)) * sc - m;
                *(threadgroup half4*)(sa_dst1 + 4) = half4(half((w1>>0)&15u), half((w1>>8)&15u), half((w1>>16)&15u), half((w1>>24)&15u)) * sc - m;
            } else {
                *(threadgroup half4*)(sa_dst1 + 0) = half4(0.0h);
                *(threadgroup half4*)(sa_dst1 + 4) = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mx0, mx1, mw0, mw1, mw2, mw3;
                simdgroup_load(mx0, sb + (sg_t * 16 + 0) * 40 + kk, 40);
                simdgroup_load(mx1, sb + (sg_t * 16 + 8) * 40 + kk, 40);
                simdgroup_load(mw0, sa + (sg_r * 32 +  0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mw1, sa + (sg_r * 32 +  8) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mw2, sa + (sg_r * 32 + 16) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mw3, sa + (sg_r * 32 + 24) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, mx0, mw0, acc00);
                simdgroup_multiply_accumulate(acc01, mx0, mw1, acc01);
                simdgroup_multiply_accumulate(acc02, mx0, mw2, acc02);
                simdgroup_multiply_accumulate(acc03, mx0, mw3, acc03);
                simdgroup_multiply_accumulate(acc10, mx1, mw0, acc10);
                simdgroup_multiply_accumulate(acc11, mx1, mw1, acc11);
                simdgroup_multiply_accumulate(acc12, mx1, mw2, acc12);
                simdgroup_multiply_accumulate(acc13, mx1, mw3, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* stage = (threadgroup float*)sa; // sa is 5120B >= 32*32*4 (4096B)
    if (sg_r == 0) {
        simdgroup_store(acc00, stage + (sg_t * 16 + 0) * 32 +  0, 32);
        simdgroup_store(acc01, stage + (sg_t * 16 + 0) * 32 +  8, 32);
        simdgroup_store(acc02, stage + (sg_t * 16 + 0) * 32 + 16, 32);
        simdgroup_store(acc03, stage + (sg_t * 16 + 0) * 32 + 24, 32);
        simdgroup_store(acc10, stage + (sg_t * 16 + 8) * 32 +  0, 32);
        simdgroup_store(acc11, stage + (sg_t * 16 + 8) * 32 +  8, 32);
        simdgroup_store(acc12, stage + (sg_t * 16 + 8) * 32 + 16, 32);
        simdgroup_store(acc13, stage + (sg_t * 16 + 8) * 32 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_t) {
        device float* y_row = y + (t0 + lt) * rows + r0 + lc;
        #pragma unroll
        for (uint j = 0; j < 8; j++) if (r0 + lc + j < rows) y_row[j] = stage[lt * 32 + lc + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_r == 1) {
        simdgroup_store(acc00, stage + (sg_t * 16 + 0) * 32 +  0, 32);
        simdgroup_store(acc01, stage + (sg_t * 16 + 0) * 32 +  8, 32);
        simdgroup_store(acc02, stage + (sg_t * 16 + 0) * 32 + 16, 32);
        simdgroup_store(acc03, stage + (sg_t * 16 + 0) * 32 + 24, 32);
        simdgroup_store(acc10, stage + (sg_t * 16 + 8) * 32 +  0, 32);
        simdgroup_store(acc11, stage + (sg_t * 16 + 8) * 32 +  8, 32);
        simdgroup_store(acc12, stage + (sg_t * 16 + 8) * 32 + 16, 32);
        simdgroup_store(acc13, stage + (sg_t * 16 + 8) * 32 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_t) {
        device float* y_row = y + (t0 + lt) * rows + r0 + 32 + lc;
        #pragma unroll
        for (uint j = 0; j < 8; j++) if (r0 + 32 + lc + j < rows) y_row[j] = stage[lt * 32 + lc + j];
    }
}

// Hardware simdgroup_half8x8 -> float8x8 tiled Q6_K GEMM (BM=32 tokens x BN=64 rows x BK=32, 128 threads = 4 SGs)
kernel void gemm_q6_k_batched(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q6_k* w       [[buffer(2)]],
    constant uint& batch_size        [[buffer(3)]],
    constant uint& rows              [[buffer(4)]],
    constant uint& cols              [[buffer(5)]],
    uint3 threadgroup_pos            [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint t0 = threadgroup_pos.x * 32;
    const uint r0 = threadgroup_pos.y * 64;
    if (t0 >= batch_size || r0 >= rows) return;

    const uint nb = cols >> 8;
    const uint sg = tid >> 5;
    const uint sg_t = sg >> 1;
    const uint sg_r = sg & 1;

    const uint lt = tid >> 2;
    const uint lc = (tid & 3) << 3;

    threadgroup half sb[32 * 40];
    threadgroup half sa[64 * 40];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool valid_t  = (t0 + lt < batch_size);
    const bool valid_r0 = (r0 + lt < rows);
    const bool valid_r1 = (r0 + lt + 32 < rows);
    device const float* x_row = valid_t ? (x + (t0 + lt) * cols) : x;
    device const block_q6_k* w_row0 = valid_r0 ? (w + (r0 + lt) * nb) : w;
    device const block_q6_k* w_row1 = valid_r1 ? (w + (r0 + lt + 32) * nb) : w;
    threadgroup half* sb_dst  = sb + lt * 40 + lc;
    threadgroup half* sa_dst0 = sa + lt * 40 + lc;
    threadgroup half* sa_dst1 = sa + (lt + 32) * 40 + lc;
    const uint sc_half = lc >> 4;

    for (uint b = 0; b < nb; b++) {
        device const block_q6_k& blk0 = w_row0[b];
        device const block_q6_k& blk1 = w_row1[b];
        float d0 = valid_r0 ? float(blk0.d) : 0.0f;
        float d1 = valid_r1 ? float(blk1.d) : 0.0f;

        for (uint s = 0; s < 8; s++) {
            uint k_base = b * 256 + s * 32 + lc;
            if (valid_t) {
                float4 xv0 = *(device const float4*)(x_row + k_base);
                float4 xv1 = *(device const float4*)(x_row + k_base + 4);
                *(threadgroup half4*)(sb_dst + 0) = half4(xv0);
                *(threadgroup half4*)(sb_dst + 4) = half4(xv1);
            } else {
                *(threadgroup half4*)(sb_dst + 0) = half4(0.0h);
                *(threadgroup half4*)(sb_dst + 4) = half4(0.0h);
            }

            uint n = s >> 2;
            uint qp = s & 3;
            uint ql_off = n * 64 + ((qp & 1) ? 32u : 0u) + lc;
            uint ql_sh  = (qp & 2) ? 4u : 0u;
            uint qh_off = n * 32 + lc;
            uint qh_sh  = qp * 2u;
            uint sc_idx = n * 8 + qp * 2 + sc_half;

            if (valid_r0) {
                half sc = half(d0 * float(blk0.scales[sc_idx]));
                uchar4 ql0 = *(device const packed_uchar4*)(blk0.ql + ql_off);
                uchar4 ql1 = *(device const packed_uchar4*)(blk0.ql + ql_off + 4);
                uchar4 qh0 = *(device const packed_uchar4*)(blk0.qh + qh_off);
                uchar4 qh1 = *(device const packed_uchar4*)(blk0.qh + qh_off + 4);
                short4 v0 = short4(((ql0 >> ql_sh) & 0x0Fu) | (((qh0 >> qh_sh) & 0x03u) << 4)) - short4(32);
                short4 v1 = short4(((ql1 >> ql_sh) & 0x0Fu) | (((qh1 >> qh_sh) & 0x03u) << 4)) - short4(32);
                *(threadgroup half4*)(sa_dst0 + 0) = half4(v0) * sc;
                *(threadgroup half4*)(sa_dst0 + 4) = half4(v1) * sc;
            } else {
                *(threadgroup half4*)(sa_dst0 + 0) = half4(0.0h);
                *(threadgroup half4*)(sa_dst0 + 4) = half4(0.0h);
            }

            if (valid_r1) {
                half sc = half(d1 * float(blk1.scales[sc_idx]));
                uchar4 ql0 = *(device const packed_uchar4*)(blk1.ql + ql_off);
                uchar4 ql1 = *(device const packed_uchar4*)(blk1.ql + ql_off + 4);
                uchar4 qh0 = *(device const packed_uchar4*)(blk1.qh + qh_off);
                uchar4 qh1 = *(device const packed_uchar4*)(blk1.qh + qh_off + 4);
                short4 v0 = short4(((ql0 >> ql_sh) & 0x0Fu) | (((qh0 >> qh_sh) & 0x03u) << 4)) - short4(32);
                short4 v1 = short4(((ql1 >> ql_sh) & 0x0Fu) | (((qh1 >> qh_sh) & 0x03u) << 4)) - short4(32);
                *(threadgroup half4*)(sa_dst1 + 0) = half4(v0) * sc;
                *(threadgroup half4*)(sa_dst1 + 4) = half4(v1) * sc;
            } else {
                *(threadgroup half4*)(sa_dst1 + 0) = half4(0.0h);
                *(threadgroup half4*)(sa_dst1 + 4) = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mx0, mx1, mw0, mw1, mw2, mw3;
                simdgroup_load(mx0, sb + (sg_t * 16 + 0) * 40 + kk, 40);
                simdgroup_load(mx1, sb + (sg_t * 16 + 8) * 40 + kk, 40);
                simdgroup_load(mw0, sa + (sg_r * 32 +  0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mw1, sa + (sg_r * 32 +  8) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mw2, sa + (sg_r * 32 + 16) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mw3, sa + (sg_r * 32 + 24) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, mx0, mw0, acc00);
                simdgroup_multiply_accumulate(acc01, mx0, mw1, acc01);
                simdgroup_multiply_accumulate(acc02, mx0, mw2, acc02);
                simdgroup_multiply_accumulate(acc03, mx0, mw3, acc03);
                simdgroup_multiply_accumulate(acc10, mx1, mw0, acc10);
                simdgroup_multiply_accumulate(acc11, mx1, mw1, acc11);
                simdgroup_multiply_accumulate(acc12, mx1, mw2, acc12);
                simdgroup_multiply_accumulate(acc13, mx1, mw3, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* stage = (threadgroup float*)sa;
    if (sg_r == 0) {
        simdgroup_store(acc00, stage + (sg_t * 16 + 0) * 32 +  0, 32);
        simdgroup_store(acc01, stage + (sg_t * 16 + 0) * 32 +  8, 32);
        simdgroup_store(acc02, stage + (sg_t * 16 + 0) * 32 + 16, 32);
        simdgroup_store(acc03, stage + (sg_t * 16 + 0) * 32 + 24, 32);
        simdgroup_store(acc10, stage + (sg_t * 16 + 8) * 32 +  0, 32);
        simdgroup_store(acc11, stage + (sg_t * 16 + 8) * 32 +  8, 32);
        simdgroup_store(acc12, stage + (sg_t * 16 + 8) * 32 + 16, 32);
        simdgroup_store(acc13, stage + (sg_t * 16 + 8) * 32 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_t) {
        device float* y_row = y + (t0 + lt) * rows + r0 + lc;
        #pragma unroll
        for (uint j = 0; j < 8; j++) if (r0 + lc + j < rows) y_row[j] = stage[lt * 32 + lc + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_r == 1) {
        simdgroup_store(acc00, stage + (sg_t * 16 + 0) * 32 +  0, 32);
        simdgroup_store(acc01, stage + (sg_t * 16 + 0) * 32 +  8, 32);
        simdgroup_store(acc02, stage + (sg_t * 16 + 0) * 32 + 16, 32);
        simdgroup_store(acc03, stage + (sg_t * 16 + 0) * 32 + 24, 32);
        simdgroup_store(acc10, stage + (sg_t * 16 + 8) * 32 +  0, 32);
        simdgroup_store(acc11, stage + (sg_t * 16 + 8) * 32 +  8, 32);
        simdgroup_store(acc12, stage + (sg_t * 16 + 8) * 32 + 16, 32);
        simdgroup_store(acc13, stage + (sg_t * 16 + 8) * 32 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_t) {
        device float* y_row = y + (t0 + lt) * rows + r0 + 32 + lc;
        #pragma unroll
        for (uint j = 0; j < 8; j++) if (r0 + 32 + lc + j < rows) y_row[j] = stage[lt * 32 + lc + j];
    }
}

// Hardware simdgroup_float8x8 fused Gate + Up + SwiGLU Q4_K GEMM (BM=32 x BN=32 x BK=32, 128 threads = 4 SGs)
kernel void gemm_fused_gate_up_swiglu_q4_k_batched(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q4_k* gate_w  [[buffer(2)]],
    device const block_q4_k* up_w    [[buffer(3)]],
    constant uint& batch_size        [[buffer(4)]],
    constant uint& rows              [[buffer(5)]],
    constant uint& cols              [[buffer(6)]],
    uint3 threadgroup_pos            [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const uint t0 = threadgroup_pos.x * 32;
    const uint r0 = threadgroup_pos.y * 32;
    if (t0 >= batch_size || r0 >= rows) return;

    const uint nb = cols / 256;
    const uint sg = tid >> 5;
    const uint sg_t = sg >> 1;
    const uint sg_r = sg & 1;

    const uint lt = tid >> 2;
    const uint lc = (tid & 3) << 3;

    threadgroup float sb[32 * 36];
    threadgroup float sa[32 * 36];

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool valid_t = (t0 + lt < batch_size);
    const bool valid_r = (r0 + lt < rows);
    device const float* x_row = valid_t ? (x + (t0 + lt) * cols) : x;
    device const block_q4_k* g_row = valid_r ? (gate_w + (r0 + lt) * nb) : gate_w;
    device const block_q4_k* u_row = valid_r ? (up_w + (r0 + lt) * nb) : up_w;
    threadgroup float* sb_dst = sb + lt * 36 + lc;
    threadgroup float* sa_dst = sa + lt * 36 + lc;

    for (uint b = 0; b < nb; b++) {
        device const block_q4_k& bg = g_row[b];
        device const block_q4_k& bu = u_row[b];
        float dg = valid_r ? float(bg.d) : 0.0f;
        float dmg = valid_r ? float(bg.dmin) : 0.0f;
        float du = valid_r ? float(bu.d) : 0.0f;
        float dmu = valid_r ? float(bu.dmin) : 0.0f;

        for (uint s = 0; s < 8; s++) {
            uint k_base = b * 256 + s * 32 + lc;
            if (valid_t) {
                float4 xv0 = *(device const float4*)(x_row + k_base);
                float4 xv1 = *(device const float4*)(x_row + k_base + 4);
                sb_dst[0] = xv0.x; sb_dst[1] = xv0.y; sb_dst[2] = xv0.z; sb_dst[3] = xv0.w;
                sb_dst[4] = xv1.x; sb_dst[5] = xv1.y; sb_dst[6] = xv1.z; sb_dst[7] = xv1.w;
            } else {
                sb_dst[0] = 0.0f; sb_dst[1] = 0.0f; sb_dst[2] = 0.0f; sb_dst[3] = 0.0f;
                sb_dst[4] = 0.0f; sb_dst[5] = 0.0f; sb_dst[6] = 0.0f; sb_dst[7] = 0.0f;
            }

            uint pair = s >> 1;
            uint shift = (s & 1) ? 4u : 0u;

            // Gate tile -> sa
            if (valid_r) {
                float sc, m;
                get_scale_min_k4(int(s), bg.scales, sc, m, dg, dmg);
                uint2 q2 = *(device const uint2*)(bg.qs + pair * 32 + lc);
                uint32_t w0 = q2.x >> shift;
                uint32_t w1 = q2.y >> shift;
                sa_dst[0] = float((w0 >>  0) & 0x0Fu) * sc - m;
                sa_dst[1] = float((w0 >>  8) & 0x0Fu) * sc - m;
                sa_dst[2] = float((w0 >> 16) & 0x0Fu) * sc - m;
                sa_dst[3] = float((w0 >> 24) & 0x0Fu) * sc - m;
                sa_dst[4] = float((w1 >>  0) & 0x0Fu) * sc - m;
                sa_dst[5] = float((w1 >>  8) & 0x0Fu) * sc - m;
                sa_dst[6] = float((w1 >> 16) & 0x0Fu) * sc - m;
                sa_dst[7] = float((w1 >> 24) & 0x0Fu) * sc - m;
            } else {
                sa_dst[0] = 0.0f; sa_dst[1] = 0.0f; sa_dst[2] = 0.0f; sa_dst[3] = 0.0f;
                sa_dst[4] = 0.0f; sa_dst[5] = 0.0f; sa_dst[6] = 0.0f; sa_dst[7] = 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 mx0, mx1, mw0, mw1;
                simdgroup_load(mx0, sb + (sg_t * 16 + 0) * 36 + kk, 36);
                simdgroup_load(mx1, sb + (sg_t * 16 + 8) * 36 + kk, 36);
                simdgroup_load(mw0, sa + (sg_r * 16 + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(mw1, sa + (sg_r * 16 + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g00, mx0, mw0, g00);
                simdgroup_multiply_accumulate(g01, mx0, mw1, g01);
                simdgroup_multiply_accumulate(g10, mx1, mw0, g10);
                simdgroup_multiply_accumulate(g11, mx1, mw1, g11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Up tile -> sa (sb still holds X!)
            if (valid_r) {
                float sc, m;
                get_scale_min_k4(int(s), bu.scales, sc, m, du, dmu);
                uint2 q2 = *(device const uint2*)(bu.qs + pair * 32 + lc);
                uint32_t w0 = q2.x >> shift;
                uint32_t w1 = q2.y >> shift;
                sa_dst[0] = float((w0 >>  0) & 0x0Fu) * sc - m;
                sa_dst[1] = float((w0 >>  8) & 0x0Fu) * sc - m;
                sa_dst[2] = float((w0 >> 16) & 0x0Fu) * sc - m;
                sa_dst[3] = float((w0 >> 24) & 0x0Fu) * sc - m;
                sa_dst[4] = float((w1 >>  0) & 0x0Fu) * sc - m;
                sa_dst[5] = float((w1 >>  8) & 0x0Fu) * sc - m;
                sa_dst[6] = float((w1 >> 16) & 0x0Fu) * sc - m;
                sa_dst[7] = float((w1 >> 24) & 0x0Fu) * sc - m;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 mx0, mx1, mw0, mw1;
                simdgroup_load(mx0, sb + (sg_t * 16 + 0) * 36 + kk, 36);
                simdgroup_load(mx1, sb + (sg_t * 16 + 8) * 36 + kk, 36);
                simdgroup_load(mw0, sa + (sg_r * 16 + 0) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_load(mw1, sa + (sg_r * 16 + 8) * 36 + kk, 36, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u00, mx0, mw0, u00);
                simdgroup_multiply_accumulate(u01, mx0, mw1, u01);
                simdgroup_multiply_accumulate(u10, mx1, mw0, u10);
                simdgroup_multiply_accumulate(u11, mx1, mw1, u11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(g00, sa + (sg_t * 16 + 0) * 36 + (sg_r * 16 + 0), 36);
    simdgroup_store(g01, sa + (sg_t * 16 + 0) * 36 + (sg_r * 16 + 8), 36);
    simdgroup_store(g10, sa + (sg_t * 16 + 8) * 36 + (sg_r * 16 + 0), 36);
    simdgroup_store(g11, sa + (sg_t * 16 + 8) * 36 + (sg_r * 16 + 8), 36);

    simdgroup_store(u00, sb + (sg_t * 16 + 0) * 36 + (sg_r * 16 + 0), 36);
    simdgroup_store(u01, sb + (sg_t * 16 + 0) * 36 + (sg_r * 16 + 8), 36);
    simdgroup_store(u10, sb + (sg_t * 16 + 8) * 36 + (sg_r * 16 + 0), 36);
    simdgroup_store(u11, sb + (sg_t * 16 + 8) * 36 + (sg_r * 16 + 8), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_t) {
        device float* y_row = y + (t0 + lt) * rows + r0 + lc;
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            if (r0 + lc + j < rows) {
                float gv = sa_dst[j];
                y_row[j] = (gv / (1.0f + exp(-gv))) * sb_dst[j];
            }
        }
    }
}

// --- Fused Transformer Math Kernels ---

// Fused Residual Add (x += proj) + RMSNorm (out_norm = rmsnorm(x, weight, eps))
// Vectorized float4 path when dim%4==0 (caches loaded values in registers for 1-pass DRAM read)
kernel void kernel_residual_rmsnorm(
    device float* x                  [[buffer(0)]],
    device const float* proj         [[buffer(1)]],
    device float* out_norm           [[buffer(2)]],
    device const float* weight       [[buffer(3)]],
    constant uint& dim               [[buffer(4)]],
    constant float& eps              [[buffer(5)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tpg                         [[threads_per_threadgroup]]
) {
    threadgroup float tg_sums[8];
    float sum_sq = 0.0f;
    if ((dim & 3u) == 0u) {
        uint dim4 = dim >> 2;
        device float4* x4 = (device float4*)x;
        device const float4* p4 = (device const float4*)proj;
        device float4* o4 = (device float4*)out_norm;
        device const float4* w4 = (device const float4*)weight;
        for (uint i = tid; i < dim4; i += tpg) {
            float4 v = x4[i] + p4[i];
            x4[i] = v;
            sum_sq += dot(v, v);
        }
        sum_sq = simd_sum(sum_sq);
        uint simd_id = tid >> 5;
        uint lane_id = tid & 31;
        uint n_simds = tpg >> 5;
        if (lane_id == 0) tg_sums[simd_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_sq = 0.0f;
        for (uint s = 0; s < n_simds; s++) total_sq += tg_sums[s];
        float scale = rsqrt((total_sq / float(dim)) + eps);
        for (uint i = tid; i < dim4; i += tpg) {
            o4[i] = x4[i] * scale * w4[i];
        }
        return;
    }
    for (uint i = tid; i < dim; i += tpg) {
        float v = x[i] + proj[i];
        x[i] = v;
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    uint simd_id = tid >> 5;
    uint lane_id = tid & 31;
    uint n_simds = tpg >> 5;
    if (lane_id == 0) {
        tg_sums[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0; s < n_simds; s++) {
        total_sq += tg_sums[s];
    }
    float scale = rsqrt((total_sq / float(dim)) + eps);

    for (uint i = tid; i < dim; i += tpg) {
        out_norm[i] = x[i] * scale * weight[i];
    }
}

kernel void kernel_rmsnorm(
    device float* out                [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const float* weight       [[buffer(2)]],
    constant uint& dim               [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tpg                         [[threads_per_threadgroup]]
) {
    threadgroup float tg_sums[8];
    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float v = x[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    uint simd_id = tid >> 5;
    uint lane_id = tid & 31;
    uint n_simds = tpg >> 5;
    if (lane_id == 0) {
        tg_sums[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0; s < n_simds; s++) {
        total_sq += tg_sums[s];
    }
    float scale = rsqrt((total_sq / float(dim)) + eps);

    for (uint i = tid; i < dim; i += tpg) {
        out[i] = x[i] * scale * weight[i];
    }
}

kernel void kernel_rmsnorm_batch(
    device float* out                [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const float* weight       [[buffer(2)]],
    constant uint& dim               [[buffer(3)]],
    constant float& eps              [[buffer(4)]],
    constant uint& batch_size        [[buffer(5)]],
    uint b                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tpg                         [[threads_per_threadgroup]]
) {
    if (b >= batch_size) return;
    threadgroup float tg_sums[8];
    device const float* x_b = x + b * dim;
    device float* out_b = out + b * dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float v = x_b[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    uint simd_id = tid >> 5;
    uint lane_id = tid & 31;
    uint n_simds = tpg >> 5;
    if (lane_id == 0) tg_sums[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0; s < n_simds; s++) total_sq += tg_sums[s];
    float scale = rsqrt((total_sq / float(dim)) + eps);

    for (uint i = tid; i < dim; i += tpg) {
        out_b[i] = x_b[i] * scale * weight[i];
    }
}

kernel void kernel_residual_rmsnorm_batch(
    device float* x                  [[buffer(0)]],
    device const float* proj         [[buffer(1)]],
    device float* out_norm           [[buffer(2)]],
    device const float* weight       [[buffer(3)]],
    constant uint& dim               [[buffer(4)]],
    constant float& eps              [[buffer(5)]],
    constant uint& batch_size        [[buffer(6)]],
    uint b                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tpg                         [[threads_per_threadgroup]]
) {
    if (b >= batch_size) return;
    threadgroup float tg_sums[8];
    device float* x_b = x + b * dim;
    device const float* proj_b = proj + b * dim;
    device float* out_b = out_norm + b * dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < dim; i += tpg) {
        float v = x_b[i] + proj_b[i];
        x_b[i] = v;
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    uint simd_id = tid >> 5;
    uint lane_id = tid & 31;
    uint n_simds = tpg >> 5;
    if (lane_id == 0) tg_sums[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0; s < n_simds; s++) total_sq += tg_sums[s];
    float scale = rsqrt((total_sq / float(dim)) + eps);

    for (uint i = tid; i < dim; i += tpg) {
        out_b[i] = x_b[i] * scale * weight[i];
    }
}

kernel void kernel_rope(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    constant uint& pos               [[buffer(2)]],
    constant uint& num_heads         [[buffer(3)]],
    constant uint& num_kv_heads      [[buffer(4)]],
    constant uint& head_dim          [[buffer(5)]],
    constant float& theta            [[buffer(6)]],
    uint tid                         [[thread_position_in_grid]]
) {
    uint total_q_elems = num_heads * (head_dim / 2);
    uint total_kv_elems = num_kv_heads * (head_dim / 2);

    if (tid < total_q_elems) {
        uint h = tid / (head_dim / 2);
        uint i = tid % (head_dim / 2);
        uint half_dim = head_dim / 2;

        float freq = 1.0f / pow(theta, float(2 * i) / float(head_dim));
        float val = float(pos) * freq;
        float cos_val = cos(val);
        float sin_val = sin(val);

        uint base = h * head_dim;
        float v0 = q[base + i];
        float v1 = q[base + i + half_dim];
        q[base + i]            = v0 * cos_val - v1 * sin_val;
        q[base + i + half_dim] = v0 * sin_val + v1 * cos_val;
    }

    if (tid < total_kv_elems) {
        uint h = tid / (head_dim / 2);
        uint i = tid % (head_dim / 2);
        uint half_dim = head_dim / 2;

        float freq = 1.0f / pow(theta, float(2 * i) / float(head_dim));
        float val = float(pos) * freq;
        float cos_val = cos(val);
        float sin_val = sin(val);

        uint base = h * head_dim;
        float v0 = k[base + i];
        float v1 = k[base + i + half_dim];
        k[base + i]            = v0 * cos_val - v1 * sin_val;
        k[base + i + half_dim] = v0 * sin_val + v1 * cos_val;
    }
}

// Fused Multi-Head / Grouped-Query FlashAttention Kernel (zero-spill float4 register fast paths for head_dim=64/128/256)
kernel void kernel_attention_gqa(
    device float* attn_out           [[buffer(0)]],
    device const float* q            [[buffer(1)]],
    device const float* k_cache      [[buffer(2)]],
    device const float* v_cache      [[buffer(3)]],
    constant uint& num_heads         [[buffer(4)]],
    constant uint& num_kv_heads      [[buffer(5)]],
    constant uint& head_dim          [[buffer(6)]],
    constant uint& active_context    [[buffer(7)]],
    constant float& attn_scale       [[buffer(8)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (h >= num_heads) return;

    uint kv_mul = num_heads / num_kv_heads;
    uint kv_head = h / kv_mul;
    uint kv_dim = num_kv_heads * head_dim;

    device const float* q_h = q + h * head_dim;
    device float* out_h = attn_out + h * head_dim;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    if (head_dim == 256u) {
        device const float4* q4 = (device const float4*)q_h;
        float4 q0 = q4[tid];
        float4 q1 = q4[tid + 32u];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        uint kv_dim4 = kv_dim >> 2;
        uint kv_off4 = (kv_head * 256u) >> 2;
        device const float4* kc4 = (device const float4*)k_cache + kv_off4;
        device const float4* vc4 = (device const float4*)v_cache + kv_off4;

        for (uint t = 0; t < active_context; t++) {
            device const float4* k4 = kc4 + t * kv_dim4;
            device const float4* v4 = vc4 + t * kv_dim4;
            float s = dot(q0, k4[tid]) + dot(q1, k4[tid + 32u]);
            float score = simd_sum(s) * attn_scale;

            float prev_max = max_score;
            max_score = max(max_score, score);
            float exp_val = exp(score - max_score);
            float scale_prev = exp(prev_max - max_score);
            sum_exp = sum_exp * scale_prev + exp_val;

            acc0 = acc0 * scale_prev + exp_val * v4[tid];
            acc1 = acc1 * scale_prev + exp_val * v4[tid + 32u];
        }
        float inv_sum = 1.0f / (sum_exp + 1e-8f);
        device float4* out4 = (device float4*)out_h;
        out4[tid]       = acc0 * inv_sum;
        out4[tid + 32u] = acc1 * inv_sum;
        return;
    }

    if (head_dim == 128u) {
        device const float4* q4 = (device const float4*)q_h;
        float4 q0 = q4[tid];
        float4 acc0 = float4(0.0f);
        uint kv_dim4 = kv_dim >> 2;
        uint kv_off4 = (kv_head * 128u) >> 2;
        device const float4* kc4 = (device const float4*)k_cache + kv_off4;
        device const float4* vc4 = (device const float4*)v_cache + kv_off4;

        for (uint t = 0; t < active_context; t++) {
            device const float4* k4 = kc4 + t * kv_dim4;
            device const float4* v4 = vc4 + t * kv_dim4;
            float score = simd_sum(dot(q0, k4[tid])) * attn_scale;

            float prev_max = max_score;
            max_score = max(max_score, score);
            float exp_val = exp(score - max_score);
            float scale_prev = exp(prev_max - max_score);
            sum_exp = sum_exp * scale_prev + exp_val;

            acc0 = acc0 * scale_prev + exp_val * v4[tid];
        }
        float inv_sum = 1.0f / (sum_exp + 1e-8f);
        ((device float4*)out_h)[tid] = acc0 * inv_sum;
        return;
    }

    if (head_dim == 64u) {
        device const float2* q2 = (device const float2*)q_h;
        float2 q0 = q2[tid];
        float2 acc0 = float2(0.0f);
        uint kv_dim2 = kv_dim >> 1;
        uint kv_off2 = (kv_head * 64u) >> 1;
        device const float2* kc2 = (device const float2*)k_cache + kv_off2;
        device const float2* vc2 = (device const float2*)v_cache + kv_off2;

        for (uint t = 0; t < active_context; t++) {
            device const float2* k2 = kc2 + t * kv_dim2;
            device const float2* v2 = vc2 + t * kv_dim2;
            float score = simd_sum(dot(q0, k2[tid])) * attn_scale;

            float prev_max = max_score;
            max_score = max(max_score, score);
            float exp_val = exp(score - max_score);
            float scale_prev = exp(prev_max - max_score);
            sum_exp = sum_exp * scale_prev + exp_val;

            acc0 = acc0 * scale_prev + exp_val * v2[tid];
        }
        float inv_sum = 1.0f / (sum_exp + 1e-8f);
        ((device float2*)out_h)[tid] = acc0 * inv_sum;
        return;
    }

    thread float thread_accum[8] = {0.0f};
    for (uint t = 0; t < active_context; t++) {
        device const float* k_t = k_cache + t * kv_dim + kv_head * head_dim;
        device const float* v_t = v_cache + t * kv_dim + kv_head * head_dim;

        float score = 0.0f;
        for (uint d = tid; d < head_dim; d += 32) {
            score += q_h[d] * k_t[d];
        }
        score = simd_sum(score) * attn_scale;

        float prev_max = max_score;
        max_score = max(max_score, score);
        float exp_val = exp(score - max_score);
        float scale_prev = exp(prev_max - max_score);
        sum_exp = sum_exp * scale_prev + exp_val;

        uint step = 0;
        for (uint d = tid; d < head_dim; d += 32) {
            thread_accum[step] = thread_accum[step] * scale_prev + exp_val * v_t[d];
            step++;
        }
    }

    float inv_sum = 1.0f / (sum_exp + 1e-8f);
    uint step = 0;
    for (uint d = tid; d < head_dim; d += 32) {
        out_h[d] = thread_accum[step] * inv_sum;
        step++;
    }
}

kernel void kernel_swiglu(
    device float* gate               [[buffer(0)]],
    device const float* up           [[buffer(1)]],
    constant uint& hidden_dim        [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid < hidden_dim) {
        float g = gate[tid];
        float silu = g / (1.0f + exp(-g));
        gate[tid] = silu * up[tid];
    }
}

kernel void kernel_add_residual(
    device float* x                  [[buffer(0)]],
    device const float* proj         [[buffer(1)]],
    constant uint& dim               [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid < dim) {
        x[tid] += proj[tid];
    }
}

// --- Fused Gate-Up SwiGLU Kernels (Unified Activation Streaming) ---

kernel void gemv_fused_gate_up_swiglu_q4_0(
    device float* out_gate_swiglu    [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q4_0* w_gate  [[buffer(2)]],
    device const block_q4_0* w_up    [[buffer(3)]],
    constant uint& hidden_dim        [[buffer(4)]],
    constant uint& dim               [[buffer(5)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= hidden_dim) return;

    threadgroup float tg_gate[4][8];
    threadgroup float tg_up[4][8];

    uint num_blocks = dim / 32;
    device const block_q4_0* gate_blocks[8];
    device const block_q4_0* up_blocks[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint r = r0 + i;
        gate_blocks[i] = (r < hidden_dim) ? (w_gate + r * num_blocks) : (w_gate + r0 * num_blocks);
        up_blocks[i]   = (r < hidden_dim) ? (w_up + r * num_blocks)   : (w_up + r0 * num_blocks);
    }

    float sums_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sums_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = tid; b < num_blocks; b += 128) {
        uint x_off = b * 32;
        float x_low[16], x_high[16];
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            x_low[j]  = x[x_off + j];
            x_high[j] = x[x_off + j + 16];
        }

        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < hidden_dim) {
                // Gate
                {
                    device const block_q4_0& blk = gate_blocks[i][b];
                    float d = float(blk.d);
                    device const uint8_t* qs = blk.qs;
                    float b_sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        uint8_t val = qs[j];
                        b_sum += float(int(val & 0x0F) - 8) * x_low[j] + float(int((val >> 4) & 0x0F) - 8) * x_high[j];
                    }
                    sums_g[i] += b_sum * d;
                }
                // Up
                {
                    device const block_q4_0& blk = up_blocks[i][b];
                    float d = float(blk.d);
                    device const uint8_t* qs = blk.qs;
                    float b_sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        uint8_t val = qs[j];
                        b_sum += float(int(val & 0x0F) - 8) * x_low[j] + float(int((val >> 4) & 0x0F) - 8) * x_high[j];
                    }
                    sums_u[i] += b_sum * d;
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums_g[i] = simd_sum(sums_g[i]);
        sums_u[i] = simd_sum(sums_u[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_gate[simd_id][i] = sums_g[i];
            tg_up[simd_id][i]   = sums_u[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < hidden_dim) {
                float total_g = tg_gate[0][i] + tg_gate[1][i] + tg_gate[2][i] + tg_gate[3][i];
                float total_u = tg_up[0][i]   + tg_up[1][i]   + tg_up[2][i]   + tg_up[3][i];
                float silu = total_g / (1.0f + exp(-total_g));
                out_gate_swiglu[r0 + i] = silu * total_u;
            }
        }
    }
}

kernel void gemv_fused_gate_up_swiglu_q8_0(
    device float* out_gate_swiglu    [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q8_0* w_gate  [[buffer(2)]],
    device const block_q8_0* w_up    [[buffer(3)]],
    constant uint& hidden_dim        [[buffer(4)]],
    constant uint& dim               [[buffer(5)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= hidden_dim) return;

    threadgroup float tg_gate[4][8];
    threadgroup float tg_up[4][8];

    uint num_blocks = dim / 32;
    device const block_q8_0* gate_blocks[8];
    device const block_q8_0* up_blocks[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint r = r0 + i;
        gate_blocks[i] = (r < hidden_dim) ? (w_gate + r * num_blocks) : (w_gate + r0 * num_blocks);
        up_blocks[i]   = (r < hidden_dim) ? (w_up + r * num_blocks)   : (w_up + r0 * num_blocks);
    }

    float sums_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sums_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = tid; b < num_blocks; b += 128) {
        uint x_off = b * 32;
        float x_vals[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) {
            x_vals[j] = x[x_off + j];
        }

        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < hidden_dim) {
                // Gate
                {
                    device const block_q8_0& blk = gate_blocks[i][b];
                    float d = float(blk.d);
                    device const int8_t* qs = blk.qs;
                    float b_sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; j++) {
                        b_sum += float(qs[j]) * x_vals[j];
                    }
                    sums_g[i] += b_sum * d;
                }
                // Up
                {
                    device const block_q8_0& blk = up_blocks[i][b];
                    float d = float(blk.d);
                    device const int8_t* qs = blk.qs;
                    float b_sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; j++) {
                        b_sum += float(qs[j]) * x_vals[j];
                    }
                    sums_u[i] += b_sum * d;
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums_g[i] = simd_sum(sums_g[i]);
        sums_u[i] = simd_sum(sums_u[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_gate[simd_id][i] = sums_g[i];
            tg_up[simd_id][i]   = sums_u[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < hidden_dim) {
                float total_g = tg_gate[0][i] + tg_gate[1][i] + tg_gate[2][i] + tg_gate[3][i];
                float total_u = tg_up[0][i]   + tg_up[1][i]   + tg_up[2][i]   + tg_up[3][i];
                float silu = total_g / (1.0f + exp(-total_g));
                out_gate_swiglu[r0 + i] = silu * total_u;
            }
        }
    }
}

// High-efficiency Fused Gate-Up + SwiGLU Q4_K Kernel (2 SIMDgroups, 4 rows/SIMDgroup = 8 rows/TG)
kernel void gemv_fused_gate_up_swiglu_q4_k(
    device float* out_gate_swiglu    [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q4_k* w_gate  [[buffer(2)]],
    device const block_q4_k* w_up    [[buffer(3)]],
    constant uint& hidden_dim        [[buffer(4)]],
    constant uint& dim               [[buffer(5)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    const short NSG = 2;
    const short nr0 = 2;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short sgitg = tid / 32;
    const short tiisg = tid % 32;

    const short ix = tiisg / 8;  // 0...3 (which block)
    const short it = tiisg % 8;  // 0...7 (which 32-element chunk)
    const short iq = it / 4;     // 0 or 1
    const short ir = it % 4;     // 0...3

    const int nb = dim / 256;

    const int first_row = (tg_idx * NSG + sgitg) * nr0;
    if (first_row >= hidden_dim) return;

    device const block_q4_k * g_ptr = w_gate + first_row * nb;
    device const block_q4_k * u_ptr = w_up   + first_row * nb;
    device const float      * y     = x;

    float yl[16];
    float yh[16];

    float sum_g[2] = {0.f, 0.f};
    float sum_u[2] = {0.f, 0.f};

    device const float * y4 = y + ix * 256 + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 v0 = *(device const float4*)(y4 + 0);
        float4 v1 = *(device const float4*)(y4 + 4);
        float4 v2 = *(device const float4*)(y4 + 32);
        float4 v3 = *(device const float4*)(y4 + 36);
        float4 v4 = *(device const float4*)(y4 + 128);
        float4 v5 = *(device const float4*)(y4 + 132);
        float4 v6 = *(device const float4*)(y4 + 160);
        float4 v7 = *(device const float4*)(y4 + 164);

        yl[0]=v0.x; yl[1]=v0.y; yl[2]=v0.z; yl[3]=v0.w;
        yl[4]=v1.x; yl[5]=v1.y; yl[6]=v1.z; yl[7]=v1.w;
        yl[8]=v2.x; yl[9]=v2.y; yl[10]=v2.z; yl[11]=v2.w;
        yl[12]=v3.x; yl[13]=v3.y; yl[14]=v3.z; yl[15]=v3.w;
        yh[0]=v4.x; yh[1]=v4.y; yh[2]=v4.z; yh[3]=v4.w;
        yh[4]=v5.x; yh[5]=v5.y; yh[6]=v5.z; yh[7]=v5.w;
        yh[8]=v6.x; yh[9]=v6.y; yh[10]=v6.z; yh[11]=v6.w;
        yh[12]=v7.x; yh[13]=v7.y; yh[14]=v7.z; yh[15]=v7.w;

        float4 s01 = v0 + v1;
        float4 s23 = v2 + v3;
        float4 s45 = v4 + v5;
        float4 s67 = v6 + v7;
        float4 sumy = {
            s01.x + s01.y + s01.z + s01.w,
            s23.x + s23.y + s23.z + s23.w,
            s45.x + s45.y + s45.z + s45.w,
            s67.x + s67.y + s67.z + s67.w
        };

        device const uint16_t * sc_g = (device const uint16_t *)g_ptr[ib].scales + iq;
        device const uint16_t * q1_g = (device const uint16_t *)g_ptr[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh_g = &g_ptr[ib].d;

        device const uint16_t * sc_u = (device const uint16_t *)u_ptr[ib].scales + iq;
        device const uint16_t * q1_u = (device const uint16_t *)u_ptr[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh_u = &u_ptr[ib].d;

        for (short row = 0; row < nr0; row++) {
            if (first_row + row >= hidden_dim) break;

            // --- Gate Row ---
            sc16[0] = sc_g[0] & kmask1;
            sc16[1] = sc_g[2] & kmask1;
            sc16[2] = ((sc_g[4] >> 0) & kmask2) | ((sc_g[0] & kmask3) >> 2);
            sc16[3] = ((sc_g[4] >> 4) & kmask2) | ((sc_g[2] & kmask3) >> 2);

            uint2 qv1 = *(device const uint2*)q1_g;
            uint2 qv2 = *(device const uint2*)(q1_g + 32);
            uint16_t a1[4] = { uint16_t(qv1.x), uint16_t(qv1.x >> 16), uint16_t(qv1.y), uint16_t(qv1.y >> 16) };
            uint16_t a2[4] = { uint16_t(qv2.x), uint16_t(qv2.x >> 16), uint16_t(qv2.y), uint16_t(qv2.y >> 16) };

            float4 acc1_g = {0.f, 0.f, 0.f, 0.f};
            float4 acc2_g = {0.f, 0.f, 0.f, 0.f};

            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                uint16_t v1 = a1[i];
                uint16_t v2 = a2[i];
                acc1_g[0] += yl[2*i + 0] * (v1 & 0x000F);
                acc1_g[1] += yl[2*i + 1] * (v1 & 0x0F00);
                acc1_g[2] += yl[2*i + 8] * (v1 & 0x00F0);
                acc1_g[3] += yl[2*i + 9] * (v1 & 0xF000);
                acc2_g[0] += yh[2*i + 0] * (v2 & 0x000F);
                acc2_g[1] += yh[2*i + 1] * (v2 & 0x0F00);
                acc2_g[2] += yh[2*i + 8] * (v2 & 0x00F0);
                acc2_g[3] += yh[2*i + 9] * (v2 & 0xF000);
            }

            sum_g[row] += float(dh_g[0]) * ((acc1_g[0] + (1.f/256.f) * acc1_g[1]) * sc8[0] +
                                            (acc1_g[2] + (1.f/256.f) * acc1_g[3]) * sc8[1] * (1.f/16.f) +
                                            (acc2_g[0] + (1.f/256.f) * acc2_g[1]) * sc8[4] +
                                            (acc2_g[2] + (1.f/256.f) * acc2_g[3]) * sc8[5] * (1.f/16.f)) -
                          float(dh_g[1]) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1_g += (nb * sizeof(block_q4_k)) / 2;
            sc_g += (nb * sizeof(block_q4_k)) / 2;
            dh_g += (nb * sizeof(block_q4_k)) / 2;

            // --- Up Row ---
            sc16[0] = sc_u[0] & kmask1;
            sc16[1] = sc_u[2] & kmask1;
            sc16[2] = ((sc_u[4] >> 0) & kmask2) | ((sc_u[0] & kmask3) >> 2);
            sc16[3] = ((sc_u[4] >> 4) & kmask2) | ((sc_u[2] & kmask3) >> 2);

            uint2 qu1 = *(device const uint2*)q1_u;
            uint2 qu2 = *(device const uint2*)(q1_u + 32);
            uint16_t b1[4] = { uint16_t(qu1.x), uint16_t(qu1.x >> 16), uint16_t(qu1.y), uint16_t(qu1.y >> 16) };
            uint16_t b2[4] = { uint16_t(qu2.x), uint16_t(qu2.x >> 16), uint16_t(qu2.y), uint16_t(qu2.y >> 16) };

            float4 acc1_u = {0.f, 0.f, 0.f, 0.f};
            float4 acc2_u = {0.f, 0.f, 0.f, 0.f};

            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                uint16_t v1 = b1[i];
                uint16_t v2 = b2[i];
                acc1_u[0] += yl[2*i + 0] * (v1 & 0x000F);
                acc1_u[1] += yl[2*i + 1] * (v1 & 0x0F00);
                acc1_u[2] += yl[2*i + 8] * (v1 & 0x00F0);
                acc1_u[3] += yl[2*i + 9] * (v1 & 0xF000);
                acc2_u[0] += yh[2*i + 0] * (v2 & 0x000F);
                acc2_u[1] += yh[2*i + 1] * (v2 & 0x0F00);
                acc2_u[2] += yh[2*i + 8] * (v2 & 0x00F0);
                acc2_u[3] += yh[2*i + 9] * (v2 & 0xF000);
            }

            sum_u[row] += float(dh_u[0]) * ((acc1_u[0] + (1.f/256.f) * acc1_u[1]) * sc8[0] +
                                            (acc1_u[2] + (1.f/256.f) * acc1_u[3]) * sc8[1] * (1.f/16.f) +
                                            (acc2_u[0] + (1.f/256.f) * acc2_u[1]) * sc8[4] +
                                            (acc2_u[2] + (1.f/256.f) * acc2_u[3]) * sc8[5] * (1.f/16.f)) -
                          float(dh_u[1]) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1_u += (nb * sizeof(block_q4_k)) / 2;
            sc_u += (nb * sizeof(block_q4_k)) / 2;
            dh_u += (nb * sizeof(block_q4_k)) / 2;
        }

        y4 += 4 * 256;
    }

    for (int row = 0; row < nr0; ++row) {
        if (first_row + row >= hidden_dim) break;
        float g = simd_sum(sum_g[row]);
        float u = simd_sum(sum_u[row]);
        if (tiisg == 0) {
            out_gate_swiglu[first_row + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

kernel void gemv_fused_gate_up_swiglu_q6_k(
    device float* out_gate_swiglu    [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q6_k* w_gate  [[buffer(2)]],
    device const block_q6_k* w_up    [[buffer(3)]],
    constant uint& hidden_dim        [[buffer(4)]],
    constant uint& dim               [[buffer(5)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= hidden_dim) return;

    threadgroup float tg_gate[4][8];
    threadgroup float tg_up[4][8];

    uint num_blocks = dim / 256;
    device const block_q6_k* gate_blocks[8];
    device const block_q6_k* up_blocks[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint r = r0 + i;
        gate_blocks[i] = (r < hidden_dim) ? (w_gate + r * num_blocks) : (w_gate + r0 * num_blocks);
        up_blocks[i]   = (r < hidden_dim) ? (w_up + r * num_blocks)   : (w_up + r0 * num_blocks);
    }

    float sums_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sums_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = tid; b < num_blocks; b += 128) {
        uint x_off = b * 256;

        for (int n = 0; n < 2; n++) {
            device const float* x_sub = x + x_off + n * 128;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float x0 = x_sub[l + 0];
                float x1 = x_sub[l + 32];
                float x2 = x_sub[l + 64];
                float x3 = x_sub[l + 96];

                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (r0 + i < hidden_dim) {
                        // Gate
                        {
                            device const block_q6_k& blk = gate_blocks[i][b];
                            device const uint8_t* ql_sub = blk.ql + n * 64;
                            device const uint8_t* qh_sub = blk.qh + n * 32;
                            device const int8_t*  sc_sub = blk.scales + n * 8;
                            float d = float(blk.d);

                            int q1 = int((ql_sub[l] & 0x0F) | (((qh_sub[l] >> 0) & 3) << 4)) - 32;
                            int q2 = int((ql_sub[l + 32] & 0x0F) | (((qh_sub[l] >> 2) & 3) << 4)) - 32;
                            int q3 = int(((ql_sub[l] >> 4) & 0x0F) | (((qh_sub[l] >> 4) & 3) << 4)) - 32;
                            int q4 = int(((ql_sub[l + 32] >> 4) & 0x0F) | (((qh_sub[l] >> 6) & 3) << 4)) - 32;

                            float s1 = d * float(sc_sub[is + 0]);
                            float s2 = d * float(sc_sub[is + 2]);
                            float s3 = d * float(sc_sub[is + 4]);
                            float s4 = d * float(sc_sub[is + 6]);

                            sums_g[i] += (float(q1) * s1) * x0
                                       + (float(q2) * s2) * x1
                                       + (float(q3) * s3) * x2
                                       + (float(q4) * s4) * x3;
                        }

                        // Up
                        {
                            device const block_q6_k& blk = up_blocks[i][b];
                            device const uint8_t* ql_sub = blk.ql + n * 64;
                            device const uint8_t* qh_sub = blk.qh + n * 32;
                            device const int8_t*  sc_sub = blk.scales + n * 8;
                            float d = float(blk.d);

                            int q1 = int((ql_sub[l] & 0x0F) | (((qh_sub[l] >> 0) & 3) << 4)) - 32;
                            int q2 = int((ql_sub[l + 32] & 0x0F) | (((qh_sub[l] >> 2) & 3) << 4)) - 32;
                            int q3 = int(((ql_sub[l] >> 4) & 0x0F) | (((qh_sub[l] >> 4) & 3) << 4)) - 32;
                            int q4 = int(((ql_sub[l + 32] >> 4) & 0x0F) | (((qh_sub[l] >> 6) & 3) << 4)) - 32;

                            float s1 = d * float(sc_sub[is + 0]);
                            float s2 = d * float(sc_sub[is + 2]);
                            float s3 = d * float(sc_sub[is + 4]);
                            float s4 = d * float(sc_sub[is + 6]);

                            sums_u[i] += (float(q1) * s1) * x0
                                       + (float(q2) * s2) * x1
                                       + (float(q3) * s3) * x2
                                       + (float(q4) * s4) * x3;
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums_g[i] = simd_sum(sums_g[i]);
        sums_u[i] = simd_sum(sums_u[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_gate[simd_id][i] = sums_g[i];
            tg_up[simd_id][i]   = sums_u[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < hidden_dim) {
                float total_g = tg_gate[0][i] + tg_gate[1][i] + tg_gate[2][i] + tg_gate[3][i];
                float total_u = tg_up[0][i]   + tg_up[1][i]   + tg_up[2][i]   + tg_up[3][i];
                float silu = total_g / (1.0f + exp(-total_g));
                out_gate_swiglu[r0 + i] = silu * total_u;
            }
        }
    }
}

// 128-Thread 8-Row SIMD Vectorized Q2_K GEMV
kernel void gemv_q2_k(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q2_k* w       [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= rows) return;

    threadgroup float tg_sums[4][8];

    uint blocks_per_row = cols / 256;
    device const block_q2_k* r_ptrs[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        r_ptrs[i] = w + (r0 + i) * blocks_per_row;
    }

    float sums[8] = {0.0f};

    for (uint b = tid; b < blocks_per_row; b += 128) {
        uint x_base = b * 256;

        #pragma unroll
        for (int row_i = 0; row_i < 8; row_i++) {
            if (r0 + row_i >= rows) continue;
            device const block_q2_k& blk = r_ptrs[row_i][b];
            float d = (float)blk.d;
            float dmin = (float)blk.dmin;

            float blk_sum = 0.0f;
            for (int sb = 0; sb < 16; sb++) {
                float sc = (float)(blk.scales[sb] & 0x0F) * d;
                float m  = (float)(blk.scales[sb] >> 4) * dmin;
                for (int j = 0; j < 16; j++) {
                    int idx = sb * 16 + j;
                    int byte_idx = idx / 4;
                    int shift = (idx % 4) * 2;
                    float q = (float)((blk.qs[byte_idx] >> shift) & 3);
                    blk_sum += (q * sc - m) * x[x_base + idx];
                }
            }
            sums[row_i] += blk_sum;
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums[i] = simd_sum(sums[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_sums[simd_id][i] = sums[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < rows) {
                y[r0 + i] = tg_sums[0][i] + tg_sums[1][i] + tg_sums[2][i] + tg_sums[3][i];
            }
        }
    }
}

// 128-Thread 8-Row SIMD Vectorized Q3_K GEMV
kernel void gemv_q3_k(
    device float* y                  [[buffer(0)]],
    device const float* x            [[buffer(1)]],
    device const block_q3_k* w       [[buffer(2)]],
    constant uint& rows              [[buffer(3)]],
    constant uint& cols              [[buffer(4)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint r0 = tg_idx * 8;
    if (r0 >= rows) return;

    threadgroup float tg_sums[4][8];

    uint blocks_per_row = cols / 256;
    device const block_q3_k* r_ptrs[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        r_ptrs[i] = w + (r0 + i) * blocks_per_row;
    }

    float sums[8] = {0.0f};

    for (uint b = tid; b < blocks_per_row; b += 128) {
        uint x_base = b * 256;

        #pragma unroll
        for (int row_i = 0; row_i < 8; row_i++) {
            if (r0 + row_i >= rows) continue;
            device const block_q3_k& blk = r_ptrs[row_i][b];
            float d = (float)blk.d;

            float blk_sum = 0.0f;
            for (int sb = 0; sb < 16; sb++) {
                float sc = (float)((int8_t)blk.scales[sb % 12]) * d;
                for (int j = 0; j < 16; j++) {
                    int idx = sb * 16 + j;
                    int byte_idx = idx / 4;
                    int shift = (idx % 4) * 2;
                    int low2 = (blk.qs[byte_idx] >> shift) & 3;

                    int h_byte = idx / 8;
                    int h_shift = idx % 8;
                    int high1 = (blk.hmask[h_byte] >> h_shift) & 1;

                    int q = low2 | (high1 << 2) - 4;
                    blk_sum += ((float)q * sc) * x[x_base + idx];
                }
            }
            sums[row_i] += blk_sum;
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        sums[i] = simd_sum(sums[i]);
    }

    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            tg_sums[simd_id][i] = sums[i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (r0 + i < rows) {
                y[r0 + i] = tg_sums[0][i] + tg_sums[1][i] + tg_sums[2][i] + tg_sums[3][i];
            }
        }
    }
}

kernel void kernel_kv_write(
    device float* k_cache            [[buffer(0)]],
    device float* v_cache            [[buffer(1)]],
    device const float* k            [[buffer(2)]],
    device const float* v            [[buffer(3)]],
    constant uint& layer             [[buffer(4)]],
    constant uint& slot              [[buffer(5)]],
    constant uint& max_seq           [[buffer(6)]],
    constant uint& kv_dim            [[buffer(7)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid < kv_dim) {
        uint offset = layer * max_seq * kv_dim + slot * kv_dim + tid;
        k_cache[offset] = k[tid];
        v_cache[offset] = v[tid];
    }
}

kernel void kernel_sample_argmax_s1(
    device const float* logits       [[buffer(0)]],
    device float* partial_vals       [[buffer(1)]],
    device uint32_t* partial_idxs    [[buffer(2)]],
    constant uint& vocab_size        [[buffer(3)]],
    uint tg_idx                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint num_tgs                     [[threadgroups_per_grid]]
) {
    threadgroup float tg_max[256];
    threadgroup uint  tg_idx_arr[256];

    float local_max = -INFINITY;
    uint  local_idx = 0;

    uint stride = num_tgs * 256u;
    for (uint i = tg_idx * 256u + tid; i < vocab_size; i += stride) {
        float val = logits[i];
        if (val > local_max) {
            local_max = val;
            local_idx = i;
        }
    }

    tg_max[tid] = local_max;
    tg_idx_arr[tid] = local_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (tg_max[tid + s] > tg_max[tid]) {
                tg_max[tid] = tg_max[tid + s];
                tg_idx_arr[tid] = tg_idx_arr[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        partial_vals[tg_idx] = tg_max[0];
        partial_idxs[tg_idx] = tg_idx_arr[0];
    }
}

kernel void kernel_sample_argmax_s2(
    device const float* partial_vals [[buffer(0)]],
    device const uint32_t* partial_idxs [[buffer(1)]],
    device uint32_t* result_token    [[buffer(2)]],
    constant uint& count             [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_max[64];
    threadgroup uint  tg_idx_arr[64];

    if (tid < count) {
        tg_max[tid] = partial_vals[tid];
        tg_idx_arr[tid] = partial_idxs[tid];
    } else {
        tg_max[tid] = -INFINITY;
        tg_idx_arr[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            if (tg_max[tid + s] > tg_max[tid]) {
                tg_max[tid] = tg_max[tid + s];
                tg_idx_arr[tid] = tg_idx_arr[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        result_token[0] = tg_idx_arr[0];
    }
}

kernel void kernel_sample_argmax(
    device const float* logits       [[buffer(0)]],
    device uint32_t* result_token    [[buffer(1)]],
    constant uint& vocab_size        [[buffer(2)]],
    uint t_idx                       [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_max[1024];
    threadgroup uint  tg_idx_arr[1024];

    float local_max = -INFINITY;
    uint  local_idx = 0;

    for (uint i = t_idx; i < vocab_size; i += 1024) {
        float val = logits[i];
        if (val > local_max) {
            local_max = val;
            local_idx = i;
        }
    }

    tg_max[t_idx] = local_max;
    tg_idx_arr[t_idx] = local_idx;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 512; s > 0; s >>= 1) {
        if (t_idx < s) {
            if (tg_max[t_idx + s] > tg_max[t_idx]) {
                tg_max[t_idx] = tg_max[t_idx + s];
                tg_idx_arr[t_idx] = tg_idx_arr[t_idx + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t_idx == 0) {
        result_token[0] = tg_idx_arr[0];
    }
}

// --- Qwen 3.5 Hybrid SSM & Attention Kernels ---

// 1D Depthwise Causal Convolution step with in-place SiLU activation and history shift
kernel void kernel_conv1d_step(
    device float* out                [[buffer(0)]],
    device const float* in           [[buffer(1)]],
    device float* state              [[buffer(2)]],
    device const float* conv_weight  [[buffer(3)]],
    constant uint& kernel_size       [[buffer(4)]],
    constant uint& channels          [[buffer(5)]],
    uint c                           [[thread_position_in_grid]]
) {
    if (c >= channels) return;
    uint hist_len = kernel_size - 1;
    float sum = 0.0f;
    for (uint k = 0; k < hist_len; k++) {
        sum += conv_weight[c * kernel_size + k] * state[k * channels + c];
    }
    sum += conv_weight[c * kernel_size + hist_len] * in[c];

    // SiLU activation: sum / (1.0f + exp(-sum))
    out[c] = sum / (1.0f + exp(-sum));

    // Shift state history
    for (uint k = 0; k < hist_len - 1; k++) {
        state[k * channels + c] = state[(k + 1) * channels + c];
    }
    if (hist_len > 0) {
        state[(hist_len - 1) * channels + c] = in[c];
    }
}

// Gated DeltaNet Recurrent SSM Step across 48 heads:
// Fused Q & K per-head L2-normalization (with 1/sqrt(d) scaling on Q),
// softplus dt & decay calculation, Delta Rule update with beta gate:
//   kv_mem = S * k
//   delta = (v - kv_mem) * sigmoid(beta)
//   S = decay * S + delta * k^T
//   y = S * q
// followed by head RMSNorm and SiLU output gating y *= silu(gate).
kernel void kernel_ssm_step(
    device float* ssm_out            [[buffer(0)]],
    device const float* conv_out     [[buffer(1)]],
    device const float* ssm_alpha    [[buffer(2)]],
    device const float* ssm_beta     [[buffer(3)]],
    device const float* dt_bias      [[buffer(4)]],
    device const float* ssm_a        [[buffer(5)]],
    device const float* ssm_norm_w   [[buffer(6)]],
    device const float* ssm_gate     [[buffer(7)]],
    device float* ssm_state          [[buffer(8)]],
    constant uint& ssm_inner         [[buffer(9)]],
    constant uint& ssm_state_size    [[buffer(10)]],
    constant uint& ssm_groups        [[buffer(11)]],
    constant uint& ssm_rank          [[buffer(12)]],
    constant float& eps              [[buffer(13)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint i                           [[thread_index_in_threadgroup]]
) {
    if (h >= ssm_rank || i >= ssm_state_size) return;

    // Head parameters: Q and K heads are mapped modulo ssm_groups (matches llama.cpp kernel_gated_delta_net_impl)
    uint g = h % ssm_groups;

    // Base offsets into conv_out:
    // Q: [0 .. ssm_groups * ssm_state_size) (2048)
    // K: [ssm_groups * ssm_state_size .. 2 * ssm_groups * ssm_state_size) (2048)
    // V: [2 * ssm_groups * ssm_state_size .. 2 * ssm_groups * ssm_state_size + ssm_inner) (6144)
    uint q_base = 0;
    uint k_base = ssm_groups * ssm_state_size;
    uint v_base = 2 * ssm_groups * ssm_state_size;

    device const float* q_head = conv_out + q_base + g * ssm_state_size;
    device const float* k_head = conv_out + k_base + g * ssm_state_size;
    device const float* v_head = conv_out + v_base + h * ssm_state_size;

    float my_q = q_head[i];
    float my_k = k_head[i];
    float my_v = v_head[i];

    // Threadgroup storage for Q and K L2-normalization
    threadgroup float tg_k[128];
    threadgroup float tg_q[128];
    threadgroup float tg_q_sq[4];
    threadgroup float tg_k_sq[4];

    uint simd_id = i / 32;
    uint lane_id = i % 32;

    float q_sq_simd = simd_sum(my_q * my_q);
    float k_sq_simd = simd_sum(my_k * my_k);
    if (lane_id == 0) {
        tg_q_sq[simd_id] = q_sq_simd;
        tg_k_sq[simd_id] = k_sq_simd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_sq_total = tg_q_sq[0] + tg_q_sq[1] + tg_q_sq[2] + tg_q_sq[3];
    float k_sq_total = tg_k_sq[0] + tg_k_sq[1] + tg_k_sq[2] + tg_k_sq[3];

    // Q L2-norm with 1/sqrt(ssm_state_size) scaling; K L2-norm
    float inv_q_norm = rsqrt(q_sq_total + 1e-6f) * (1.0f / sqrt(float(ssm_state_size)));
    float inv_k_norm = rsqrt(k_sq_total + 1e-6f);

    tg_q[i] = my_q * inv_q_norm;
    tg_k[i] = my_k * inv_k_norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Decay calculation: dt = softplus(alpha[h] + dt_bias[h])
    float alpha_val = ssm_alpha[h];
    if (dt_bias != nullptr) {
        alpha_val += dt_bias[h];
    }
    float dt = (alpha_val > 20.0f) ? alpha_val : log(1.0f + exp(alpha_val));
    float a_val = (ssm_a != nullptr) ? ssm_a[h] : 0.0f;
    float decay = exp(dt * a_val);

    // Beta: sigmoid(ssm_beta[h])
    float b_val = (ssm_beta != nullptr) ? ssm_beta[h] : 0.0f;
    float beta_val = 1.0f / (1.0f + exp(-b_val));

    // DeltaNet Recurrent Update: S_T[j, i] layout gives 100% coalesced SIMDgroup reads/writes with ~16 regs/thread
    device float* state_head = ssm_state + h * ssm_state_size * ssm_state_size;

    float kv_mem = 0.0f;
    for (uint j = 0; j < ssm_state_size; j++) {
        kv_mem += (state_head[j * ssm_state_size + i] * decay) * tg_k[j];
    }
    float delta = (my_v - kv_mem) * beta_val;

    float y_val = 0.0f;
    for (uint j = 0; j < ssm_state_size; j++) {
        uint idx = j * ssm_state_size + i;
        float sv = state_head[idx] * decay + delta * tg_k[j];
        state_head[idx] = sv;
        y_val += sv * tg_q[j];
    }

    // Threadgroup RMS reduction across 128 threads (4 SIMD groups of 32 threads)
    threadgroup float tg_y_sq[4];
    float y_sq_simd = simd_sum(y_val * y_val);
    if (lane_id == 0) {
        tg_y_sq[simd_id] = y_sq_simd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_y_sq = tg_y_sq[0] + tg_y_sq[1] + tg_y_sq[2] + tg_y_sq[3];
    float rms = rsqrt(total_y_sq / float(ssm_state_size) + eps);

    // Apply ssm_norm
    float normed_y = y_val * rms;
    if (ssm_norm_w != nullptr) {
        normed_y *= ssm_norm_w[i];
    }

    // Gate with SiLU(gate)
    device const float* gate_head = ssm_gate + h * ssm_state_size;
    float g_val = gate_head[i];
    float silu_g = g_val / (1.0f + exp(-g_val));

    device float* out_head = ssm_out + h * ssm_state_size;
    out_head[i] = normed_y * silu_g;
}

// Deinterleave Q and Gate from 12288 raw projection (24 heads x (256 Q + 256 Gate))
kernel void kernel_qwen35_split_q_gate(
    device float* q_out              [[buffer(0)]],
    device float* gate_out           [[buffer(1)]],
    device const float* q_gate_in    [[buffer(2)]],
    constant uint& total_elements    [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid < total_elements) {
        uint h = tid / 256;
        uint d = tid % 256;
        q_out[tid] = q_gate_in[h * 512 + d];
        gate_out[tid] = q_gate_in[h * 512 + 256 + d];
    }
}

// Post-attention output gating: attn_out[i] *= sigmoid(gate[i])
kernel void kernel_qwen35_attn_gate(
    device float* attn_out           [[buffer(0)]],
    device const float* gate         [[buffer(1)]],
    constant uint& total_elements    [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]
) {
    if (tid < total_elements) {
        float g = gate[tid];
        float sig = 1.0f / (1.0f + exp(-g));
        attn_out[tid] *= sig;
    }
}

// Fuses per-head RMSNorm (256-dim) and partial RoPE (first 64-dim)
kernel void kernel_qwen35_head_norm_rope(
    device float* x                  [[buffer(0)]],
    device const float* norm_w       [[buffer(1)]],
    constant uint& num_heads         [[buffer(2)]],
    constant uint& head_dim          [[buffer(3)]],
    constant uint& rope_dim          [[buffer(4)]],
    constant uint& pos               [[buffer(5)]],
    constant float& theta            [[buffer(6)]],
    constant float& eps              [[buffer(7)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (h >= num_heads) return;

    device float* head_ptr = x + h * head_dim;

    // head_dim = 256. 256 threads per threadgroup (8 SIMD groups of 32 threads)
    float val = (tid < head_dim) ? head_ptr[tid] : 0.0f;
    float my_sq = val * val;
    float simd_sq = simd_sum(my_sq);

    threadgroup float tg_sq[8];
    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        tg_sq[simd_id] = simd_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3] +
                     tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
    float rms = rsqrt(total_sq / float(head_dim) + eps);

    if (tid < head_dim) {
        float w = (norm_w != nullptr) ? norm_w[tid] : 1.0f;
        val = val * rms * w;
        head_ptr[tid] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apply RoPE on first rope_dim dimensions (rope_dim = 64, half_dim = 32)
    uint half_dim = rope_dim / 2;
    if (tid < half_dim) {
        float freq = 1.0f / pow(theta, float(2 * tid) / float(rope_dim));
        float angle = float(pos) * freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);

        float v0 = head_ptr[tid];
        float v1 = head_ptr[tid + half_dim];
        head_ptr[tid]            = v0 * cos_val - v1 * sin_val;
        head_ptr[tid + half_dim] = v0 * sin_val + v1 * cos_val;
    }
}

// --- Batched Prefill Kernels for Qwen 3.5 Hybrid SSM & Attention ---

kernel void kernel_conv1d_batch(
    device float* out                [[buffer(0)]],
    device const float* in           [[buffer(1)]],
    device float* state              [[buffer(2)]],
    device const float* conv_weight  [[buffer(3)]],
    constant uint& kernel_size       [[buffer(4)]],
    constant uint& channels          [[buffer(5)]],
    constant uint& batch_size        [[buffer(6)]],
    uint c                           [[thread_position_in_grid]]
) {
    if (c >= channels) return;

    if (state == nullptr) {
        for (uint b = 0; b < batch_size; b++) {
            float u = in[b * channels + c];
            out[b * channels + c] = u / (1.0f + exp(-u));
        }
        return;
    }

    float s0 = state[0 * channels + c];
    float s1 = state[1 * channels + c];
    float s2 = state[2 * channels + c];

    float w0 = conv_weight[c * kernel_size + 0];
    float w1 = conv_weight[c * kernel_size + 1];
    float w2 = conv_weight[c * kernel_size + 2];
    float w3 = conv_weight[c * kernel_size + 3];

    for (uint b = 0; b < batch_size; b++) {
        float u = in[b * channels + c];
        float sum = w0 * s0 + w1 * s1 + w2 * s2 + w3 * u;
        out[b * channels + c] = sum / (1.0f + exp(-sum));
        s0 = s1;
        s1 = s2;
        s2 = u;
    }

    state[0 * channels + c] = s0;
    state[1 * channels + c] = s1;
    state[2 * channels + c] = s2;
}

kernel void kernel_ssm_batch(
    device float* ssm_out            [[buffer(0)]],
    device const float* conv_out     [[buffer(1)]],
    device const float* ssm_alpha    [[buffer(2)]],
    device const float* ssm_beta     [[buffer(3)]],
    device const float* dt_bias      [[buffer(4)]],
    device const float* ssm_a        [[buffer(5)]],
    device const float* ssm_norm_w   [[buffer(6)]],
    device const float* ssm_gate     [[buffer(7)]],
    device float* ssm_state          [[buffer(8)]],
    constant uint& ssm_inner         [[buffer(9)]],
    constant uint& ssm_state_size    [[buffer(10)]],
    constant uint& ssm_groups        [[buffer(11)]],
    constant uint& ssm_rank          [[buffer(12)]],
    constant float& eps              [[buffer(13)]],
    constant uint& batch_size        [[buffer(14)]],
    constant uint& ssm_channels      [[buffer(15)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (h >= ssm_rank || tid >= ssm_state_size * 4u) return;

    const uint i = tid % ssm_state_size;
    const uint p = tid / ssm_state_size; // 0..3
    const uint j_per_part = (ssm_state_size + 3u) >> 2;
    const uint j_start = p * j_per_part;
    const uint j_end = min(j_start + j_per_part, ssm_state_size);

    uint g = h % ssm_groups;
    uint q_base = 0;
    uint k_base = ssm_groups * ssm_state_size;
    uint v_base = 2 * ssm_groups * ssm_state_size;

    threadgroup float tg_k[128];
    threadgroup float tg_q[128];
    threadgroup float tg_v[128];
    threadgroup float tg_part[4][128];
    threadgroup float tg_q_sq[4];
    threadgroup float tg_k_sq[4];
    threadgroup float tg_y_sq[4];

    uint simd_id = i >> 5;
    uint lane_id = i & 31u;

    device float* state_head = ssm_state + h * ssm_state_size * ssm_state_size;

    float dt_b = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;
    float a_val = (ssm_a != nullptr) ? ssm_a[h] : 0.0f;
    float norm_w_val = (ssm_norm_w != nullptr) ? ssm_norm_w[i] : 1.0f;

    // Coalesced load of S_T[j, i] into 32 registers per thread (zero register spilling)
    float s_local[32];
    for (uint j = j_start; j < j_end; j++) {
        s_local[j - j_start] = state_head[j * ssm_state_size + i];
    }

    for (uint b = 0; b < batch_size; b++) {
        float my_q = 0.0f, my_k = 0.0f;
        if (p == 0) {
            device const float* cur_conv = conv_out + b * ssm_channels;
            my_q = cur_conv[q_base + g * ssm_state_size + i];
            my_k = cur_conv[k_base + g * ssm_state_size + i];
            tg_v[i] = cur_conv[v_base + h * ssm_state_size + i];

            float q_sq_simd = simd_sum(my_q * my_q);
            float k_sq_simd = simd_sum(my_k * my_k);
            if (lane_id == 0) {
                tg_q_sq[simd_id] = q_sq_simd;
                tg_k_sq[simd_id] = k_sq_simd;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p == 0) {
            float q_sq_total = tg_q_sq[0] + tg_q_sq[1] + tg_q_sq[2] + tg_q_sq[3];
            float k_sq_total = tg_k_sq[0] + tg_k_sq[1] + tg_k_sq[2] + tg_k_sq[3];
            float inv_q_norm = rsqrt(q_sq_total + 1e-6f) * (1.0f / sqrt(float(ssm_state_size)));
            float inv_k_norm = rsqrt(k_sq_total + 1e-6f);
            tg_q[i] = my_q * inv_q_norm;
            tg_k[i] = my_k * inv_k_norm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha_val = ssm_alpha[b * ssm_rank + h] + dt_b;
        float dt = (alpha_val > 20.0f) ? alpha_val : log(1.0f + exp(alpha_val));
        float decay = exp(dt * a_val);

        float b_val = (ssm_beta != nullptr) ? ssm_beta[b * ssm_rank + h] : 0.0f;
        float beta_val = 1.0f / (1.0f + exp(-b_val));

        float kv_p = 0.0f;
        for (uint j = j_start; j < j_end; j++) {
            float sv = s_local[j - j_start] * decay;
            s_local[j - j_start] = sv;
            kv_p += sv * tg_k[j];
        }
        tg_part[p][i] = kv_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = tg_part[0][i] + tg_part[1][i] + tg_part[2][i] + tg_part[3][i];
        float delta = (tg_v[i] - kv_mem) * beta_val;

        float y_p = 0.0f;
        for (uint j = j_start; j < j_end; j++) {
            float sv = s_local[j - j_start] + delta * tg_k[j];
            s_local[j - j_start] = sv;
            y_p += sv * tg_q[j];
        }
        tg_part[p][i] = y_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float y_val = 0.0f;
        if (p == 0) {
            y_val = tg_part[0][i] + tg_part[1][i] + tg_part[2][i] + tg_part[3][i];
            float y_sq_simd = simd_sum(y_val * y_val);
            if (lane_id == 0) {
                tg_y_sq[simd_id] = y_sq_simd;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p == 0) {
            float total_y_sq = tg_y_sq[0] + tg_y_sq[1] + tg_y_sq[2] + tg_y_sq[3];
            float rms = rsqrt(total_y_sq / float(ssm_state_size) + eps);
            float normed_y = y_val * rms * norm_w_val;

            device const float* cur_gate = ssm_gate + b * ssm_inner;
            float g_val = cur_gate[h * ssm_state_size + i];
            float silu_g = g_val / (1.0f + exp(-g_val));

            device float* cur_out = ssm_out + b * ssm_inner;
            cur_out[h * ssm_state_size + i] = normed_y * silu_g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced store of S_T[j, i]
    for (uint j = j_start; j < j_end; j++) {
        state_head[j * ssm_state_size + i] = s_local[j - j_start];
    }
}

kernel void kernel_attention_gqa_batch(
    device float* attn_out           [[buffer(0)]],
    device const float* q            [[buffer(1)]],
    device const float* k_cache      [[buffer(2)]],
    device const float* v_cache      [[buffer(3)]],
    constant uint& num_heads         [[buffer(4)]],
    constant uint& num_kv_heads      [[buffer(5)]],
    constant uint& head_dim          [[buffer(6)]],
    constant uint& start_pos         [[buffer(7)]],
    constant uint& max_seq           [[buffer(8)]],
    constant float& attn_scale       [[buffer(9)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint h = tg_pos.x;
    uint b = tg_pos.y;
    if (h >= num_heads) return;

    uint active_context = start_pos + b + 1;
    if (active_context > max_seq) active_context = max_seq;

    uint kv_mul = num_heads / num_kv_heads;
    uint kv_head = h / kv_mul;
    uint kv_dim = num_kv_heads * head_dim;

    device const float* q_h = q + (b * num_heads + h) * head_dim;
    device float* out_h = attn_out + (b * num_heads + h) * head_dim;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    if (head_dim == 256u) {
        device const float4* q4 = (device const float4*)q_h;
        float4 q0 = q4[tid];
        float4 q1 = q4[tid + 32u];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        uint kv_dim4 = kv_dim >> 2;
        uint kv_off4 = (kv_head * 256u) >> 2;
        device const float4* kc4 = (device const float4*)k_cache + kv_off4;
        device const float4* vc4 = (device const float4*)v_cache + kv_off4;

        for (uint t = 0; t < active_context; t++) {
            device const float4* k4 = kc4 + t * kv_dim4;
            device const float4* v4 = vc4 + t * kv_dim4;
            float score = simd_sum(dot(q0, k4[tid]) + dot(q1, k4[tid + 32u])) * attn_scale;

            float prev_max = max_score;
            max_score = max(max_score, score);
            float exp_val = exp(score - max_score);
            float scale_prev = exp(prev_max - max_score);
            sum_exp = sum_exp * scale_prev + exp_val;

            acc0 = acc0 * scale_prev + exp_val * v4[tid];
            acc1 = acc1 * scale_prev + exp_val * v4[tid + 32u];
        }
        float inv_sum = 1.0f / (sum_exp + 1e-8f);
        device float4* out4 = (device float4*)out_h;
        out4[tid]       = acc0 * inv_sum;
        out4[tid + 32u] = acc1 * inv_sum;
        return;
    }

    if (head_dim == 128u) {
        device const float4* q4 = (device const float4*)q_h;
        float4 q0 = q4[tid];
        float4 acc0 = float4(0.0f);
        uint kv_dim4 = kv_dim >> 2;
        uint kv_off4 = (kv_head * 128u) >> 2;
        device const float4* kc4 = (device const float4*)k_cache + kv_off4;
        device const float4* vc4 = (device const float4*)v_cache + kv_off4;

        for (uint t = 0; t < active_context; t++) {
            device const float4* k4 = kc4 + t * kv_dim4;
            device const float4* v4 = vc4 + t * kv_dim4;
            float score = simd_sum(dot(q0, k4[tid])) * attn_scale;

            float prev_max = max_score;
            max_score = max(max_score, score);
            float exp_val = exp(score - max_score);
            float scale_prev = exp(prev_max - max_score);
            sum_exp = sum_exp * scale_prev + exp_val;

            acc0 = acc0 * scale_prev + exp_val * v4[tid];
        }
        float inv_sum = 1.0f / (sum_exp + 1e-8f);
        ((device float4*)out_h)[tid] = acc0 * inv_sum;
        return;
    }

    thread float thread_accum[8] = {0.0f};
    for (uint t = 0; t < active_context; t++) {
        device const float* k_t = k_cache + t * kv_dim + kv_head * head_dim;
        device const float* v_t = v_cache + t * kv_dim + kv_head * head_dim;

        float score = 0.0f;
        for (uint d = tid; d < head_dim; d += 32) {
            score += q_h[d] * k_t[d];
        }
        score = simd_sum(score) * attn_scale;

        float prev_max = max_score;
        max_score = max(max_score, score);
        float exp_val = exp(score - max_score);
        float scale_prev = exp(prev_max - max_score);
        sum_exp = sum_exp * scale_prev + exp_val;

        uint step = 0;
        for (uint d = tid; d < head_dim; d += 32) {
            thread_accum[step] = thread_accum[step] * scale_prev + exp_val * v_t[d];
            step++;
        }
    }

    float inv_sum = 1.0f / (sum_exp + 1e-8f);
    uint step = 0;
    for (uint d = tid; d < head_dim; d += 32) {
        out_h[d] = thread_accum[step] * inv_sum;
        step++;
    }
}

kernel void kernel_kv_write_batch(
    device float* k_cache            [[buffer(0)]],
    device float* v_cache            [[buffer(1)]],
    device const float* k            [[buffer(2)]],
    device const float* v            [[buffer(3)]],
    constant uint& start_pos         [[buffer(4)]],
    constant uint& max_seq           [[buffer(5)]],
    constant uint& kv_dim            [[buffer(6)]],
    constant uint& batch_size        [[buffer(7)]],
    uint tid                         [[thread_position_in_grid]]
) {
    uint total_elems = batch_size * kv_dim;
    if (tid < total_elems) {
        uint b = tid / kv_dim;
        uint d = tid % kv_dim;
        uint slot = (start_pos + b) % max_seq;
        k_cache[slot * kv_dim + d] = k[tid];
        v_cache[slot * kv_dim + d] = v[tid];
    }
}

kernel void kernel_qwen35_split_q_gate_batch(
    device float* q_out              [[buffer(0)]],
    device float* gate_out           [[buffer(1)]],
    device const float* q_gate_in    [[buffer(2)]],
    constant uint& num_tokens        [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]
) {
    uint total_elems = num_tokens * 24 * 256;
    if (tid < total_elems) {
        uint tok = tid / (24 * 256);
        uint in_tok = tid % (24 * 256);
        uint h = in_tok / 256;
        uint d = in_tok % 256;
        q_out[tid] = q_gate_in[tok * 12288 + h * 512 + d];
        gate_out[tid] = q_gate_in[tok * 12288 + h * 512 + 256 + d];
    }
}

kernel void kernel_rope_norm_batch(
    device float* q                  [[buffer(0)]],
    device float* k                  [[buffer(1)]],
    device const float* q_norm_w     [[buffer(2)]],
    device const float* k_norm_w     [[buffer(3)]],
    constant uint& start_pos         [[buffer(4)]],
    constant uint& num_heads         [[buffer(5)]],
    constant uint& num_kv_heads      [[buffer(6)]],
    constant uint& head_dim          [[buffer(7)]],
    constant uint& rope_dim          [[buffer(8)]],
    constant float& theta            [[buffer(9)]],
    constant float& eps              [[buffer(10)]],
    constant uint& batch_size        [[buffer(11)]],
    uint2 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint b = tg_pos.y;
    uint h = tg_pos.x;
    if (b >= batch_size) return;
    uint pos = start_pos + b;

    // Head Q norm + RoPE
    if (h < num_heads) {
        device float* q_h = q + (b * num_heads + h) * head_dim;

        float sum_sq = 0.0f;
        for (uint d = tid; d < head_dim; d += 32) {
            float v = q_h[d];
            sum_sq += v * v;
        }
        sum_sq = simd_sum(sum_sq);
        float scale = rsqrt(sum_sq / float(head_dim) + eps);

        for (uint d = tid; d < head_dim; d += 32) {
            q_h[d] = q_h[d] * scale * q_norm_w[d];
        }

        // RoPE on Q
        uint half_rope = rope_dim / 2;
        for (uint d = tid; d < half_rope; d += 32) {
            float freq = 1.0f / pow(theta, float(2 * d) / float(rope_dim));
            float val = float(pos) * freq;
            float cos_val = cos(val);
            float sin_val = sin(val);
            float v0 = q_h[d];
            float v1 = q_h[d + half_rope];
            q_h[d]              = v0 * cos_val - v1 * sin_val;
            q_h[d + half_rope]  = v0 * sin_val + v1 * cos_val;
        }
    }

    // Head K norm + RoPE
    if (h < num_kv_heads) {
        device float* k_h = k + (b * num_kv_heads + h) * head_dim;

        float sum_sq = 0.0f;
        for (uint d = tid; d < head_dim; d += 32) {
            float v = k_h[d];
            sum_sq += v * v;
        }
        sum_sq = simd_sum(sum_sq);
        float scale = rsqrt(sum_sq / float(head_dim) + eps);

        for (uint d = tid; d < head_dim; d += 32) {
            k_h[d] = k_h[d] * scale * k_norm_w[d];
        }

        // RoPE on K
        uint half_rope = rope_dim / 2;
        for (uint d = tid; d < half_rope; d += 32) {
            float freq = 1.0f / pow(theta, float(2 * d) / float(rope_dim));
            float val = float(pos) * freq;
            float cos_val = cos(val);
            float sin_val = sin(val);
            float v0 = k_h[d];
            float v1 = k_h[d + half_rope];
            k_h[d]              = v0 * cos_val - v1 * sin_val;
            k_h[d + half_rope]  = v0 * sin_val + v1 * cos_val;
        }
    }
}

kernel void kernel_embed_lookup_q4_k(
    device float* out_x                     [[buffer(0)]],
    device const block_q4_k* w_embd         [[buffer(1)]],
    constant uint& token_id                 [[buffer(2)]],
    constant uint& dim                      [[buffer(3)]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    uint nb = dim / 256;
    device const block_q4_k* tok_blocks = w_embd + token_id * nb;

    for (uint sb = tid; sb < nb * 8; sb += 64) {
        uint b = sb / 8;
        uint s = sb % 8;
        device const block_q4_k& blk = tok_blocks[b];
        float d, m;
        get_scale_min_k4(s, blk.scales, d, m, float(blk.d), float(blk.dmin));

        uint pair = s / 2;
        bool is_high = (s % 2) != 0;
        device const uint8_t* qs_pair = blk.qs + pair * 32;

        if (!is_high) {
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                out_x[b * 256 + pair * 64 + i] = float(qs_pair[i] & 0x0F) * d - m;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                out_x[b * 256 + pair * 64 + 32 + i] = float(qs_pair[i] >> 4) * d - m;
            }
        }
    }
}

kernel void kernel_embed_lookup_q4_k_batch(
    device float* out_x                     [[buffer(0)]],
    device const block_q4_k* w_embd         [[buffer(1)]],
    device const uint32_t* token_ids        [[buffer(2)]],
    constant uint& dim                      [[buffer(3)]],
    constant uint& batch_size               [[buffer(4)]],
    uint b_idx                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    if (b_idx >= batch_size) return;
    uint token_id = token_ids[b_idx];
    uint nb = dim / 256;
    device const block_q4_k* tok_blocks = w_embd + token_id * nb;
    device float* out_cur = out_x + b_idx * dim;

    for (uint sb = tid; sb < nb * 8; sb += 64) {
        uint b = sb / 8;
        uint s = sb % 8;
        device const block_q4_k& blk = tok_blocks[b];
        float d, m;
        get_scale_min_k4(s, blk.scales, d, m, float(blk.d), float(blk.dmin));

        uint pair = s / 2;
        bool is_high = (s % 2) != 0;
        device const uint8_t* qs_pair = blk.qs + pair * 32;

        if (!is_high) {
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                out_cur[b * 256 + pair * 64 + i] = float(qs_pair[i] & 0x0F) * d - m;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                out_cur[b * 256 + pair * 64 + 32 + i] = float(qs_pair[i] >> 4) * d - m;
            }
        }
    }
}

kernel void kernel_qwen35_fused_split_norm_rope(
    device float* out_q              [[buffer(0)]],
    device float* out_gate           [[buffer(1)]],
    device const float* q_raw        [[buffer(2)]],
    device const float* norm_w       [[buffer(3)]],
    constant uint& num_heads         [[buffer(4)]],
    constant uint& head_dim          [[buffer(5)]],
    constant uint& rope_dim          [[buffer(6)]],
    constant uint& pos               [[buffer(7)]],
    constant float& theta            [[buffer(8)]],
    constant float& eps              [[buffer(9)]],
    uint h                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (h >= num_heads) return;

    device const float* head_raw = q_raw + h * 512;
    device float* head_q = out_q + h * head_dim;
    device float* head_g = out_gate + h * head_dim;

    if (tid < head_dim) {
        head_g[tid] = head_raw[head_dim + tid];
    }

    float val = (tid < head_dim) ? head_raw[tid] : 0.0f;
    float my_sq = val * val;
    float simd_sq = simd_sum(my_sq);

    threadgroup float tg_sq[8];
    uint simd_id = tid / 32;
    uint lane_id = tid % 32;
    if (lane_id == 0) {
        tg_sq[simd_id] = simd_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3] +
                     tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
    float rms = rsqrt(total_sq / float(head_dim) + eps);

    if (tid < head_dim) {
        float w = (norm_w != nullptr) ? norm_w[tid] : 1.0f;
        val = val * rms * w;
        head_q[tid] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_dim = rope_dim / 2;
    if (tid < half_dim) {
        float freq = 1.0f / pow(theta, float(2 * tid) / float(rope_dim));
        float angle = float(pos) * freq;
        float cos_val = cos(angle);
        float sin_val = sin(angle);
        float v0 = head_q[tid];
        float v1 = head_q[tid + half_dim];
        head_q[tid]            = v0 * cos_val - v1 * sin_val;
        head_q[tid + half_dim] = v0 * sin_val + v1 * cos_val;
    }
}

)";

int metal_init(void) {
    if (g_device != nil) {
        return 0;
    }

    g_device = MTLCreateSystemDefaultDevice();
    if (!g_device) {
        return -1;
    }

    g_queue = [g_device newCommandQueue];
    if (!g_queue) {
        return -2;
    }

    id<MTLLibrary> library = nil;
    NSError* error = nil;

    // 1. Try loading pre-compiled kernels.metallib only from trusted bundle path or explicit opt-in env var.
    // Security: Do not load shaders from relative CWD paths to prevent untrusted directory shader hijacking.
    NSFileManager* fm = [NSFileManager defaultManager];
    NSMutableArray* possiblePaths = [NSMutableArray array];
    const char* envLib = getenv("GO_INFER_METALLIB_PATH");
    if (envLib && envLib[0] != '\0') {
        [possiblePaths addObject:[NSString stringWithUTF8String:envLib]];
    }
    NSString* bundlePath = [[[NSBundle mainBundle] bundlePath] stringByAppendingPathComponent:@"kernels.metallib"];
    if (bundlePath) {
        [possiblePaths addObject:bundlePath];
    }

    for (NSString* path in possiblePaths) {
        if ([fm fileExistsAtPath:path]) {
            NSURL* url = [NSURL fileURLWithPath:path];
            library = [g_device newLibraryWithURL:url error:&error];
            if (library) break;
        }
    }

    // 2. Fallback to JIT runtime compilation
    if (!library) {
        NSString* src = [NSString stringWithUTF8String:METAL_SOURCE];
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = YES;
#pragma clang diagnostic pop
        library = [g_device newLibraryWithSource:src options:options error:&error];
    }

    if (!library) {
        NSLog(@"Metal shader compilation failed: %@", error);
        return -3;
    }

    id<MTLFunction> fn_f32      = [library newFunctionWithName:@"gemv_f32"];
    id<MTLFunction> fn_f16      = [library newFunctionWithName:@"gemv_f16"];
    id<MTLFunction> fn_q4_0     = [library newFunctionWithName:@"gemv_q4_0"];
    id<MTLFunction> fn_q8_0     = [library newFunctionWithName:@"gemv_q8_0"];
    id<MTLFunction> fn_q4_k     = [library newFunctionWithName:@"gemv_q4_k"];
    id<MTLFunction> fn_q6_k     = [library newFunctionWithName:@"gemv_q6_k"];
    id<MTLFunction> fn_q2_k     = [library newFunctionWithName:@"gemv_q2_k"];
    id<MTLFunction> fn_q3_k     = [library newFunctionWithName:@"gemv_q3_k"];

    id<MTLFunction> fn_gemm_q4_0 = [library newFunctionWithName:@"gemm_q4_0_batched"];
    id<MTLFunction> fn_gemm_q8_0 = [library newFunctionWithName:@"gemm_q8_0_batched"];
    id<MTLFunction> fn_gemm_q4_k = [library newFunctionWithName:@"gemm_q4_k_batched"];
    id<MTLFunction> fn_gemm_q6_k = [library newFunctionWithName:@"gemm_q6_k_batched"];
    id<MTLFunction> fn_gemm_fused = [library newFunctionWithName:@"gemm_fused_gate_up_swiglu_q4_k_batched"];

    id<MTLFunction> fn_rmsnorm  = [library newFunctionWithName:@"kernel_rmsnorm"];
    id<MTLFunction> fn_rope     = [library newFunctionWithName:@"kernel_rope"];
    id<MTLFunction> fn_attn     = [library newFunctionWithName:@"kernel_attention_gqa"];
    id<MTLFunction> fn_kv_write = [library newFunctionWithName:@"kernel_kv_write"];
    id<MTLFunction> fn_swiglu   = [library newFunctionWithName:@"kernel_swiglu"];
    id<MTLFunction> fn_residual = [library newFunctionWithName:@"kernel_add_residual"];
    id<MTLFunction> fn_res_norm = [library newFunctionWithName:@"kernel_residual_rmsnorm"];

    g_pipeline_f32      = [g_device newComputePipelineStateWithFunction:fn_f32 error:&error];
    g_pipeline_f16      = [g_device newComputePipelineStateWithFunction:fn_f16 error:&error];
    g_pipeline_q4_0     = [g_device newComputePipelineStateWithFunction:fn_q4_0 error:&error];
    g_pipeline_q8_0     = [g_device newComputePipelineStateWithFunction:fn_q8_0 error:&error];
    g_pipeline_q4_k     = [g_device newComputePipelineStateWithFunction:fn_q4_k error:&error];
    g_pipeline_q6_k     = [g_device newComputePipelineStateWithFunction:fn_q6_k error:&error];
    if (fn_gemm_fused) g_pipeline_gemm_fused_gate_up_q4_k = [g_device newComputePipelineStateWithFunction:fn_gemm_fused error:&error];
    if (fn_q2_k) g_pipeline_q2_k = [g_device newComputePipelineStateWithFunction:fn_q2_k error:&error];
    if (fn_q3_k) g_pipeline_q3_k = [g_device newComputePipelineStateWithFunction:fn_q3_k error:&error];

    g_pipeline_gemm_q4_0 = [g_device newComputePipelineStateWithFunction:fn_gemm_q4_0 error:&error];
    g_pipeline_gemm_q8_0 = [g_device newComputePipelineStateWithFunction:fn_gemm_q8_0 error:&error];
    g_pipeline_gemm_q4_k = [g_device newComputePipelineStateWithFunction:fn_gemm_q4_k error:&error];
    g_pipeline_gemm_q6_k = [g_device newComputePipelineStateWithFunction:fn_gemm_q6_k error:&error];

    id<MTLFunction> fn_fused_q4_0 = [library newFunctionWithName:@"gemv_fused_gate_up_swiglu_q4_0"];
    id<MTLFunction> fn_fused_q8_0 = [library newFunctionWithName:@"gemv_fused_gate_up_swiglu_q8_0"];
    id<MTLFunction> fn_fused_q4_k = [library newFunctionWithName:@"gemv_fused_gate_up_swiglu_q4_k"];
    id<MTLFunction> fn_fused_q6_k = [library newFunctionWithName:@"gemv_fused_gate_up_swiglu_q6_k"];
    id<MTLFunction> fn_argmax     = [library newFunctionWithName:@"kernel_sample_argmax"];
    id<MTLFunction> fn_argmax_s1  = [library newFunctionWithName:@"kernel_sample_argmax_s1"];
    id<MTLFunction> fn_argmax_s2  = [library newFunctionWithName:@"kernel_sample_argmax_s2"];

    if (fn_fused_q4_0) g_pipeline_fused_gate_up_q4_0 = [g_device newComputePipelineStateWithFunction:fn_fused_q4_0 error:&error];
    if (fn_fused_q8_0) g_pipeline_fused_gate_up_q8_0 = [g_device newComputePipelineStateWithFunction:fn_fused_q8_0 error:&error];
    if (fn_fused_q4_k) g_pipeline_fused_gate_up_q4_k = [g_device newComputePipelineStateWithFunction:fn_fused_q4_k error:&error];
    if (fn_fused_q6_k) g_pipeline_fused_gate_up_q6_k = [g_device newComputePipelineStateWithFunction:fn_fused_q6_k error:&error];
    if (fn_argmax)     g_pipeline_sample_argmax      = [g_device newComputePipelineStateWithFunction:fn_argmax error:&error];
    if (fn_argmax_s1)  g_pipeline_sample_argmax_s1   = [g_device newComputePipelineStateWithFunction:fn_argmax_s1 error:&error];
    if (fn_argmax_s2)  g_pipeline_sample_argmax_s2   = [g_device newComputePipelineStateWithFunction:fn_argmax_s2 error:&error];

    g_pipeline_rmsnorm  = [g_device newComputePipelineStateWithFunction:fn_rmsnorm error:&error];
    g_pipeline_rope     = [g_device newComputePipelineStateWithFunction:fn_rope error:&error];
    if (fn_attn) {
        g_pipeline_attn = [g_device newComputePipelineStateWithFunction:fn_attn error:&error];
    }
    if (fn_kv_write) {
        g_pipeline_kv_write = [g_device newComputePipelineStateWithFunction:fn_kv_write error:&error];
    }
    g_pipeline_swiglu   = [g_device newComputePipelineStateWithFunction:fn_swiglu error:&error];
    g_pipeline_residual = [g_device newComputePipelineStateWithFunction:fn_residual error:&error];
    if (fn_res_norm) {
        g_pipeline_residual_rmsnorm = [g_device newComputePipelineStateWithFunction:fn_res_norm error:&error];
    }

    id<MTLFunction> fn_conv1d_step = [library newFunctionWithName:@"kernel_conv1d_step"];
    id<MTLFunction> fn_ssm_step    = [library newFunctionWithName:@"kernel_ssm_step"];
    id<MTLFunction> fn_split_q_gate = [library newFunctionWithName:@"kernel_qwen35_split_q_gate"];
    id<MTLFunction> fn_attn_gate   = [library newFunctionWithName:@"kernel_qwen35_attn_gate"];
    id<MTLFunction> fn_norm_rope   = [library newFunctionWithName:@"kernel_qwen35_head_norm_rope"];
    id<MTLFunction> fn_embed_q4k   = [library newFunctionWithName:@"kernel_embed_lookup_q4_k"];
    id<MTLFunction> fn_fused_split = [library newFunctionWithName:@"kernel_qwen35_fused_split_norm_rope"];

    if (fn_conv1d_step) g_pipeline_conv1d_step         = [g_device newComputePipelineStateWithFunction:fn_conv1d_step error:&error];
    if (fn_ssm_step)    g_pipeline_ssm_step            = [g_device newComputePipelineStateWithFunction:fn_ssm_step error:&error];
    if (fn_split_q_gate) g_pipeline_qwen35_split_q_gate = [g_device newComputePipelineStateWithFunction:fn_split_q_gate error:&error];
    if (fn_attn_gate)    g_pipeline_qwen35_attn_gate     = [g_device newComputePipelineStateWithFunction:fn_attn_gate error:&error];
    if (fn_norm_rope)   g_pipeline_qwen35_norm_rope    = [g_device newComputePipelineStateWithFunction:fn_norm_rope error:&error];
    if (fn_embed_q4k)   g_pipeline_embed_lookup_q4_k   = [g_device newComputePipelineStateWithFunction:fn_embed_q4k error:&error];
    if (fn_fused_split) g_pipeline_qwen35_fused_split_norm_rope = [g_device newComputePipelineStateWithFunction:fn_fused_split error:&error];


    id<MTLFunction> fn_conv1d_b    = [library newFunctionWithName:@"kernel_conv1d_batch"];
    id<MTLFunction> fn_ssm_b       = [library newFunctionWithName:@"kernel_ssm_batch"];
    id<MTLFunction> fn_attn_b      = [library newFunctionWithName:@"kernel_attention_gqa_batch"];
    id<MTLFunction> fn_kv_w_b      = [library newFunctionWithName:@"kernel_kv_write_batch"];
    id<MTLFunction> fn_split_b     = [library newFunctionWithName:@"kernel_qwen35_split_q_gate_batch"];
    id<MTLFunction> fn_rope_b      = [library newFunctionWithName:@"kernel_rope_norm_batch"];

    if (fn_conv1d_b) g_pipeline_conv1d_batch        = [g_device newComputePipelineStateWithFunction:fn_conv1d_b error:&error];
    if (fn_ssm_b)    g_pipeline_ssm_batch           = [g_device newComputePipelineStateWithFunction:fn_ssm_b error:&error];
    if (fn_attn_b)   g_pipeline_attention_gqa_batch = [g_device newComputePipelineStateWithFunction:fn_attn_b error:&error];
    if (fn_kv_w_b)   g_pipeline_kv_write_batch      = [g_device newComputePipelineStateWithFunction:fn_kv_w_b error:&error];
    if (fn_split_b)  g_pipeline_split_q_gate_batch  = [g_device newComputePipelineStateWithFunction:fn_split_b error:&error];
    if (fn_rope_b)   g_pipeline_rope_norm_batch     = [g_device newComputePipelineStateWithFunction:fn_rope_b error:&error];

    id<MTLFunction> fn_norm_b     = [library newFunctionWithName:@"kernel_rmsnorm_batch"];
    id<MTLFunction> fn_res_norm_b = [library newFunctionWithName:@"kernel_residual_rmsnorm_batch"];
    id<MTLFunction> fn_embed_b    = [library newFunctionWithName:@"kernel_embed_lookup_q4_k_batch"];

    if (fn_norm_b)     g_pipeline_rmsnorm_batch          = [g_device newComputePipelineStateWithFunction:fn_norm_b error:&error];
    if (fn_res_norm_b) g_pipeline_residual_rmsnorm_batch = [g_device newComputePipelineStateWithFunction:fn_res_norm_b error:&error];
    if (fn_embed_b)    g_pipeline_embed_lookup_q4_k_batch = [g_device newComputePipelineStateWithFunction:fn_embed_b error:&error];

    if (!g_pipeline_f32 || !g_pipeline_q4_0 || !g_pipeline_rmsnorm) {
        return -4;
    }

    return 0;
}

bool metal_is_available(void) {
    return g_device != nil && g_queue != nil && g_pipeline_q4_0 != nil;
}

int metal_alloc_buffers(uint32_t dim, uint32_t hidden_dim, uint32_t kv_dim,
                        uint32_t vocab_size, uint32_t num_layers, uint32_t max_seq) {
    if (!metal_is_available()) return -1;

    size_t kv_cache_bytes = (size_t)num_layers * max_seq * kv_dim * sizeof(float);
    g_k_cache = [g_device newBufferWithLength:kv_cache_bytes options:MTLResourceStorageModeShared];
    g_v_cache = [g_device newBufferWithLength:kv_cache_bytes options:MTLResourceStorageModeShared];

    g_buf_x         = [g_device newBufferWithLength:dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_xb        = [g_device newBufferWithLength:dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_q         = [g_device newBufferWithLength:dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_k         = [g_device newBufferWithLength:kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_v         = [g_device newBufferWithLength:kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_attn_out  = [g_device newBufferWithLength:dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_attn_proj = [g_device newBufferWithLength:dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_gate      = [g_device newBufferWithLength:hidden_dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_up        = [g_device newBufferWithLength:hidden_dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_down      = [g_device newBufferWithLength:dim * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_logits    = [g_device newBufferWithLength:vocab_size * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_token     = [g_device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    g_buf_argmax_vals = [g_device newBufferWithLength:64 * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_argmax_idxs = [g_device newBufferWithLength:64 * sizeof(uint32_t) options:MTLResourceStorageModeShared];

    if (!g_k_cache || !g_v_cache || !g_buf_x || !g_buf_logits || !g_buf_token) return -2;
    return 0;
}

int metal_alloc_qwen35_buffers(
    uint32_t dim,
    uint32_t hidden_dim,
    uint32_t ssm_inner,
    uint32_t ssm_channels,
    uint32_t ssm_rank,
    uint32_t ssm_state_size,
    uint32_t kv_dim,
    uint32_t vocab_size,
    uint32_t num_layers,
    uint32_t max_seq
) {
    if (!metal_is_available()) return -1;

    // Allocate standard transformer buffers with properly scaled dims
    uint32_t alloc_dim = dim;
    if (ssm_channels > alloc_dim) alloc_dim = ssm_channels;
    if (12288 > alloc_dim) alloc_dim = 12288;

    int ret = metal_alloc_buffers(alloc_dim, hidden_dim, kv_dim, vocab_size, num_layers, max_seq);
    if (ret != 0) return ret;

    // Allocate specialized SSM working buffers
    g_buf_ssm_gate         = [g_device newBufferWithLength:ssm_inner * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_ssm_qkv          = [g_device newBufferWithLength:ssm_channels * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_ssm_conv_out     = [g_device newBufferWithLength:ssm_channels * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_ssm_alpha        = [g_device newBufferWithLength:ssm_rank * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_ssm_beta         = [g_device newBufferWithLength:ssm_rank * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_ssm_out          = [g_device newBufferWithLength:ssm_inner * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_q_raw            = [g_device newBufferWithLength:12288 * sizeof(float) options:MTLResourceStorageModeShared];
    g_buf_qwen35_attn_gate = [g_device newBufferWithLength:6144 * sizeof(float) options:MTLResourceStorageModeShared];

    // Allocate persistent recurrent SSM states across all layers
    size_t conv_bytes = (size_t)num_layers * 3 * ssm_channels * sizeof(float);
    size_t ssm_bytes  = (size_t)num_layers * ssm_rank * ssm_state_size * ssm_state_size * sizeof(float);

    g_ssm_conv_state = [g_device newBufferWithLength:conv_bytes options:MTLResourceStorageModeShared];
    g_ssm_state      = [g_device newBufferWithLength:ssm_bytes  options:MTLResourceStorageModeShared];

    if (!g_buf_ssm_gate || !g_buf_ssm_qkv || !g_buf_ssm_conv_out || !g_buf_ssm_alpha || !g_buf_ssm_beta ||
        !g_buf_ssm_out || !g_buf_q_raw || !g_buf_qwen35_attn_gate || !g_ssm_conv_state || !g_ssm_state) {
        return -3;
    }

    memset(g_ssm_conv_state.contents, 0, conv_bytes);
    memset(g_ssm_state.contents, 0, ssm_bytes);

    return 0;
}

void metal_reset_ssm_state(void) {
    if (g_ssm_conv_state) {
        memset(g_ssm_conv_state.contents, 0, g_ssm_conv_state.length);
    }
    if (g_ssm_state) {
        memset(g_ssm_state.contents, 0, g_ssm_state.length);
    }
}

void metal_reset_kv_cache(void) {
    if (g_k_cache) {
        memset(g_k_cache.contents, 0, g_k_cache.length);
    }
    if (g_v_cache) {
        memset(g_v_cache.contents, 0, g_v_cache.length);
    }
}

int metal_kv_write(const float* k, const float* v, uint32_t layer, uint32_t slot, uint32_t max_seq, uint32_t kv_dim) {
    if (!metal_is_available() || !g_pipeline_kv_write || !g_k_cache || !g_v_cache) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_k = [g_device newBufferWithBytesNoCopy:(void*)k length:kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_v = [g_device newBufferWithBytesNoCopy:(void*)v length:kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        if (!buf_k || !buf_v) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_kv_write];
        [enc setBuffer:g_k_cache offset:0 atIndex:0];
        [enc setBuffer:g_v_cache offset:0 atIndex:1];
        [enc setBuffer:buf_k offset:0 atIndex:2];
        [enc setBuffer:buf_v offset:0 atIndex:3];
        [enc setBytes:&layer length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&slot length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&max_seq length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:7];

        MTLSize tgs = MTLSizeMake((kv_dim + 31) / 32, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

void metal_begin_batch(void) {
    if (!g_batch_cmd && g_queue) {
        g_batch_cmd = [g_queue commandBuffer];
        g_batch_encoder = [g_batch_cmd computeCommandEncoder];
    }
}

void metal_end_batch(void) {
    if (g_batch_encoder) {
        [g_batch_encoder endEncoding];
        g_batch_encoder = nil;
    }
    if (g_batch_cmd) {
        [g_batch_cmd commit];
        [g_batch_cmd waitUntilCompleted];
        g_batch_cmd = nil;
    }
}

static inline int run_gemv(id<MTLComputePipelineState> pipeline,
                          float* y, const float* x, const void* w,
                          size_t w_bytes, uint32_t rows, uint32_t cols) {
    if (!metal_is_available()) {
        return -1;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_y = [g_device newBufferWithBytesNoCopy:y
                                                          length:rows * sizeof(float)
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        id<MTLBuffer> buf_x = [g_device newBufferWithBytesNoCopy:(void*)x
                                                          length:cols * sizeof(float)
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        id<MTLBuffer> buf_w = [g_device newBufferWithBytesNoCopy:(void*)w
                                                          length:w_bytes
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        if (!buf_y || !buf_x || !buf_w) {
            return -2;
        }

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmdBuffer = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = is_batched ? g_batch_encoder : [cmdBuffer computeCommandEncoder];

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buf_y offset:0 atIndex:0];
        [encoder setBuffer:buf_x offset:0 atIndex:1];
        [encoder setBuffer:buf_w offset:0 atIndex:2];
        [encoder setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [encoder setBytes:&cols length:sizeof(uint32_t) atIndex:4];

        MTLSize threadgroups, threadsPerGroup;
        if (pipeline == g_pipeline_q4_k) {
            threadgroups = MTLSizeMake((rows + 15) / 16, 1, 1);
            threadsPerGroup = MTLSizeMake(128, 1, 1);
        } else if (pipeline == g_pipeline_q6_k) {
            threadgroups = MTLSizeMake((rows + 7) / 8, 1, 1);
            threadsPerGroup = MTLSizeMake(128, 1, 1);
        } else {
            threadgroups = MTLSizeMake((rows + 7) / 8, 1, 1);
            threadsPerGroup = MTLSizeMake(128, 1, 1);
        }

        [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadsPerGroup];

        if (!is_batched) {
            [encoder endEncoding];
            [cmdBuffer commit];
            [cmdBuffer waitUntilCompleted];
        }
    }
    return 0;
}

static inline id<MTLBuffer> wrap_readonly_buffer(const void* ptr, size_t bytes) {
    if (!g_device || !ptr || bytes == 0) return nil;
    // Prefer zero-copy when pointer & size meet Apple Silicon page-alignment requirements;
    // fall back to shared copy for unaligned slices (e.g. 1D norm weights or Go heap slices).
    id<MTLBuffer> buf = [g_device newBufferWithBytesNoCopy:(void*)ptr
                                                    length:bytes
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
    if (!buf) {
        buf = [g_device newBufferWithBytes:ptr
                                    length:bytes
                                   options:MTLResourceStorageModeShared];
    }
    return buf;
}

metal_buffer_t metal_create_buffer(const void* ptr, size_t bytes) {
    if (!metal_is_available() || !ptr || bytes == 0) return NULL;
    id<MTLBuffer> buf = wrap_readonly_buffer(ptr, bytes);
    return (__bridge_retained void*)buf;
}

int metal_read_final_xb(float* dst, uint32_t dim) {
    if (!metal_is_available() || !g_buf_xb || !dst || dim == 0) return -1;
    size_t nbytes = (size_t)dim * sizeof(float);
    if ([g_buf_xb length] < nbytes) return -2;
    memcpy(dst, g_buf_xb.contents, nbytes);
    return 0;
}

void metal_release_buffer(metal_buffer_t buf) {
    if (buf) {
        id<MTLBuffer> mtl_buf = (__bridge_transfer id<MTLBuffer>)buf;
        mtl_buf = nil;
    }
}

int metal_gemv_buf(int quant_type, float* y, const float* x, metal_buffer_t w_buf, uint32_t rows, uint32_t cols) {
    if (!metal_is_available() || !w_buf) return -1;

    id<MTLComputePipelineState> pipeline = nil;
    switch (quant_type) {
        case 0: pipeline = g_pipeline_f32; break;
        case 1: pipeline = g_pipeline_f16; break;
        case 2: pipeline = g_pipeline_q4_0; break;
        case 3: pipeline = g_pipeline_q8_0; break;
        case 10: pipeline = g_pipeline_q2_k; break;
        case 11: pipeline = g_pipeline_q3_k; break;
        case 12: pipeline = g_pipeline_q4_k; break;
        case 14: pipeline = g_pipeline_q6_k; break;
        default: return -2;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_y = [g_device newBufferWithBytesNoCopy:y
                                                          length:rows * sizeof(float)
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        id<MTLBuffer> buf_x = [g_device newBufferWithBytesNoCopy:(void*)x
                                                          length:cols * sizeof(float)
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        id<MTLBuffer> buf_w = (__bridge id<MTLBuffer>)w_buf;

        if (!buf_y || !buf_x || !buf_w) return -3;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmdBuffer = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = is_batched ? g_batch_encoder : [cmdBuffer computeCommandEncoder];

        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buf_y offset:0 atIndex:0];
        [encoder setBuffer:buf_x offset:0 atIndex:1];
        [encoder setBuffer:buf_w offset:0 atIndex:2];
        [encoder setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [encoder setBytes:&cols length:sizeof(uint32_t) atIndex:4];

        MTLSize threadgroups, threadsPerGroup;
        if (pipeline == g_pipeline_q4_k) {
            threadgroups = MTLSizeMake((rows + 15) / 16, 1, 1);
            threadsPerGroup = MTLSizeMake(128, 1, 1);
        } else if (pipeline == g_pipeline_q6_k) {
            threadgroups = MTLSizeMake((rows + 7) / 8, 1, 1);
            threadsPerGroup = MTLSizeMake(128, 1, 1);
        } else {
            threadgroups = MTLSizeMake((rows + 7) / 8, 1, 1);
            threadsPerGroup = MTLSizeMake(128, 1, 1);
        }

        [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadsPerGroup];

        if (!is_batched) {
            [encoder endEncoding];
            [cmdBuffer commit];
            [cmdBuffer waitUntilCompleted];
        }
    }
    return 0;
}

int metal_gemv_f32(float* y, const float* x, const float* w, uint32_t rows, uint32_t cols) {
    return run_gemv(g_pipeline_f32, y, x, w, rows * cols * sizeof(float), rows, cols);
}

int metal_gemv_f16(float* y, const float* x, const void* w, uint32_t rows, uint32_t cols) {
    return run_gemv(g_pipeline_f16, y, x, w, rows * cols * 2, rows, cols);
}

int metal_gemv_q4_0(float* y, const float* x, const void* w, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 32) * 18);
    return run_gemv(g_pipeline_q4_0, y, x, w, w_bytes, rows, cols);
}

int metal_gemv_q8_0(float* y, const float* x, const void* w, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 32) * 34);
    return run_gemv(g_pipeline_q8_0, y, x, w, w_bytes, rows, cols);
}

int metal_gemv_q4_k(float* y, const float* x, const void* w, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 256) * 144);
    return run_gemv(g_pipeline_q4_k, y, x, w, w_bytes, rows, cols);
}

int metal_gemv_q6_k(float* y, const float* x, const void* w, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 256) * 210);
    return run_gemv(g_pipeline_q6_k, y, x, w, w_bytes, rows, cols);
}

static inline int run_gemm(id<MTLComputePipelineState> pipeline,
                           float* y, const float* x, const void* w,
                           size_t w_bytes, uint32_t batch_size, uint32_t rows, uint32_t cols) {
    if (!metal_is_available()) {
        return -1;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_y = [g_device newBufferWithBytesNoCopy:y length:batch_size * rows * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_x = [g_device newBufferWithBytesNoCopy:(void*)x length:batch_size * cols * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_w = [g_device newBufferWithBytesNoCopy:(void*)w length:w_bytes options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_y || !buf_x || !buf_w) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_y offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_w offset:0 atIndex:2];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:5];

        uint32_t batch_dim = batch_size;
        uint32_t row_dim = rows;
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        if (pipeline == g_pipeline_gemm_q4_k || pipeline == g_pipeline_gemm_q6_k) {
            batch_dim = (batch_size + 31) / 32;
            row_dim = (rows + 63) / 64;
            tpg = MTLSizeMake(128, 1, 1);
        }
        MTLSize tgs = MTLSizeMake(batch_dim, row_dim, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_gemm_buf(int quant_type, float* y, const float* x, metal_buffer_t w_buf, uint32_t batch_size, uint32_t rows, uint32_t cols) {
    if (!metal_is_available() || !w_buf) return -1;
    id<MTLComputePipelineState> pipeline = nil;
    switch (quant_type) {
        case 2: pipeline = g_pipeline_gemm_q4_0; break;
        case 8: pipeline = g_pipeline_gemm_q8_0; break;
        case 12: pipeline = g_pipeline_gemm_q4_k; break;
        case 14: pipeline = g_pipeline_gemm_q6_k; break;
        default: return -2;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_y = [g_device newBufferWithBytesNoCopy:y length:batch_size * rows * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_x = [g_device newBufferWithBytesNoCopy:(void*)x length:batch_size * cols * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_w = (__bridge id<MTLBuffer>)w_buf;

        if (!buf_y || !buf_x || !buf_w) return -3;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_y offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_w offset:0 atIndex:2];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:5];

        uint32_t batch_dim = batch_size;
        uint32_t row_dim = rows;
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        if (pipeline == g_pipeline_gemm_q4_k || pipeline == g_pipeline_gemm_q6_k) {
            batch_dim = (batch_size + 31) / 32;
            row_dim = (rows + 63) / 64;
            tpg = MTLSizeMake(128, 1, 1);
        }
        MTLSize tgs = MTLSizeMake(batch_dim, row_dim, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_gemm_fused_gate_up_buf(int quant_type, float* y, const float* x, metal_buffer_t gate_buf, metal_buffer_t up_buf, uint32_t batch_size, uint32_t rows, uint32_t cols) {
    if (!metal_is_available() || !gate_buf || !up_buf) return -1;
    if (quant_type != 12 || !g_pipeline_gemm_fused_gate_up_q4_k) return -2;

    @autoreleasepool {
        id<MTLBuffer> buf_y = [g_device newBufferWithBytesNoCopy:y length:batch_size * rows * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_x = [g_device newBufferWithBytesNoCopy:(void*)x length:batch_size * cols * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_gate = (__bridge id<MTLBuffer>)gate_buf;
        id<MTLBuffer> buf_up   = (__bridge id<MTLBuffer>)up_buf;

        if (!buf_y || !buf_x || !buf_gate || !buf_up) return -3;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_gemm_fused_gate_up_q4_k];
        [enc setBuffer:buf_y offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_gate offset:0 atIndex:2];
        [enc setBuffer:buf_up offset:0 atIndex:3];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:6];

        uint32_t batch_dim = (batch_size + 31) / 32;
        uint32_t row_dim = (rows + 31) / 32;
        MTLSize tgs = MTLSizeMake(batch_dim, row_dim, 1);
        MTLSize tpg = MTLSizeMake(128, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_gemm_q4_0(float* y, const float* x, const void* w, uint32_t batch_size, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 32) * 18);
    return run_gemm(g_pipeline_gemm_q4_0, y, x, w, w_bytes, batch_size, rows, cols);
}

int metal_gemm_q8_0(float* y, const float* x, const void* w, uint32_t batch_size, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 32) * 34);
    return run_gemm(g_pipeline_gemm_q8_0, y, x, w, w_bytes, batch_size, rows, cols);
}

int metal_gemm_q4_k(float* y, const float* x, const void* w, uint32_t batch_size, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 256) * 144);
    return run_gemm(g_pipeline_gemm_q4_k, y, x, w, w_bytes, batch_size, rows, cols);
}

int metal_gemm_q6_k(float* y, const float* x, const void* w, uint32_t batch_size, uint32_t rows, uint32_t cols) {
    size_t w_bytes = (size_t)rows * ((cols / 256) * 210);
    return run_gemm(g_pipeline_gemm_q6_k, y, x, w, w_bytes, batch_size, rows, cols);
}

int metal_rmsnorm(float* out, const float* x, const float* weight, uint32_t dim, float eps) {
    if (!metal_is_available()) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_out = [g_device newBufferWithBytesNoCopy:out length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_x   = [g_device newBufferWithBytesNoCopy:(void*)x length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_w   = [g_device newBufferWithBytesNoCopy:(void*)weight length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_rmsnorm];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_w offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];

        MTLSize tgs = MTLSizeMake(1, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_rmsnorm_batch(float* out, const float* x, const float* weight, uint32_t dim, float eps, uint32_t batch_size) {
    if (!metal_is_available() || !g_pipeline_rmsnorm_batch || batch_size == 0) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_out = [g_device newBufferWithBytesNoCopy:out length:batch_size * dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_x   = [g_device newBufferWithBytesNoCopy:(void*)x length:batch_size * dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_w   = [g_device newBufferWithBytesNoCopy:(void*)weight length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_out || !buf_x || !buf_w) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_rmsnorm_batch];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_w offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:5];

        MTLSize tgs = MTLSizeMake(batch_size, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_residual_rmsnorm_batch(float* x, const float* proj, float* out_norm, const float* weight, uint32_t dim, float eps, uint32_t batch_size) {
    if (!metal_is_available() || !g_pipeline_residual_rmsnorm_batch || batch_size == 0) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_x    = [g_device newBufferWithBytesNoCopy:x length:batch_size * dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_proj = [g_device newBufferWithBytesNoCopy:(void*)proj length:batch_size * dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_out  = [g_device newBufferWithBytesNoCopy:out_norm length:batch_size * dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_w    = [g_device newBufferWithBytesNoCopy:(void*)weight length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_x || !buf_proj || !buf_out || !buf_w) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_residual_rmsnorm_batch];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_proj offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBuffer:buf_w offset:0 atIndex:3];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&eps length:sizeof(float) atIndex:5];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:6];

        MTLSize tgs = MTLSizeMake(batch_size, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_embed_lookup_q4_k_batch(float* out_x, metal_buffer_t w_embd, const uint32_t* token_ids, uint32_t dim, uint32_t batch_size) {
    if (!metal_is_available() || !g_pipeline_embed_lookup_q4_k_batch || !w_embd || batch_size == 0) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_out = [g_device newBufferWithBytesNoCopy:out_x length:batch_size * dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_tokens = [g_device newBufferWithBytesNoCopy:(void*)token_ids length:batch_size * sizeof(uint32_t) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_embd = (__bridge id<MTLBuffer>)w_embd;

        if (!buf_out || !buf_tokens || !buf_embd) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_embed_lookup_q4_k_batch];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_embd offset:0 atIndex:1];
        [enc setBuffer:buf_tokens offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:4];

        MTLSize tgs = MTLSizeMake(batch_size, 1, 1);
        MTLSize tpg = MTLSizeMake(64, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_attention_gqa(float* attn_out, const float* q, const float* k_cache, const float* v_cache,
                        uint32_t num_heads, uint32_t num_kv_heads, uint32_t head_dim,
                        uint32_t active_context, float attn_scale) {
    if (!metal_is_available() || !g_pipeline_attn) return -1;

    @autoreleasepool {
        uint32_t q_size = num_heads * head_dim * sizeof(float);
        uint32_t kv_size = active_context * num_kv_heads * head_dim * sizeof(float);

        id<MTLBuffer> buf_out = [g_device newBufferWithBytesNoCopy:attn_out length:q_size options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_q   = [g_device newBufferWithBytesNoCopy:(void*)q length:q_size options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_k   = g_k_cache ? g_k_cache : [g_device newBufferWithBytesNoCopy:(void*)k_cache length:kv_size options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_v   = g_v_cache ? g_v_cache : [g_device newBufferWithBytesNoCopy:(void*)v_cache length:kv_size options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_out || !buf_q || !buf_k || !buf_v) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_attn];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_q offset:0 atIndex:1];
        [enc setBuffer:buf_k offset:0 atIndex:2];
        [enc setBuffer:buf_v offset:0 atIndex:3];
        [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&active_context length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:&attn_scale length:sizeof(float) atIndex:8];

        MTLSize tgs = MTLSizeMake(num_heads, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_rope(float* q, float* k, uint32_t pos, uint32_t num_heads, uint32_t num_kv_heads, uint32_t head_dim, float theta) {
    if (!metal_is_available()) return -1;

    @autoreleasepool {
        uint32_t q_size = num_heads * head_dim * sizeof(float);
        uint32_t k_size = num_kv_heads * head_dim * sizeof(float);

        id<MTLBuffer> buf_q = [g_device newBufferWithBytesNoCopy:q length:q_size options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_k = [g_device newBufferWithBytesNoCopy:k length:k_size options:MTLResourceStorageModeShared deallocator:nil];

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_rope];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:buf_k offset:0 atIndex:1];
        [enc setBytes:&pos length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&theta length:sizeof(float) atIndex:6];

        uint total_threads = (num_heads > num_kv_heads ? num_heads : num_kv_heads) * (head_dim / 2);
        MTLSize tgs = MTLSizeMake((total_threads + 31) / 32, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_swiglu(float* gate, const float* up, uint32_t hidden_dim) {
    if (!metal_is_available()) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_g = [g_device newBufferWithBytesNoCopy:gate length:hidden_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_u = [g_device newBufferWithBytesNoCopy:(void*)up length:hidden_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_swiglu];
        [enc setBuffer:buf_g offset:0 atIndex:0];
        [enc setBuffer:buf_u offset:0 atIndex:1];
        [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:2];

        MTLSize tgs = MTLSizeMake((hidden_dim + 31) / 32, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_add_residual(float* x, const float* proj, uint32_t dim) {
    if (!metal_is_available()) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_x = [g_device newBufferWithBytesNoCopy:x length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_p = [g_device newBufferWithBytesNoCopy:(void*)proj length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_residual];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_p offset:0 atIndex:1];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:2];

        MTLSize tgs = MTLSizeMake((dim + 31) / 32, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

static inline id<MTLComputePipelineState> get_pipeline(int quant_type) {
    switch (quant_type) {
        case 0: return g_pipeline_f32;
        case 1: return g_pipeline_f16;
        case 2: return g_pipeline_q4_0;
        case 3:
        case 8: return g_pipeline_q8_0;
        case 12: return g_pipeline_q4_k;
        case 14: return g_pipeline_q6_k;
        default: return nil;
    }
}

static inline id<MTLComputePipelineState> get_fused_gate_up_pipeline(int quant_type) {
    switch (quant_type) {
        case 2: return g_pipeline_fused_gate_up_q4_0;
        case 3:
        case 8: return g_pipeline_fused_gate_up_q8_0;
        case 12: return g_pipeline_fused_gate_up_q4_k;
        case 14: return g_pipeline_fused_gate_up_q6_k;
        default: return nil;
    }
}

static inline void encode_gemv_buf(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline,
                                  id<MTLBuffer> buf_y, id<MTLBuffer> buf_x, id<MTLBuffer> buf_w,
                                  uint32_t rows, uint32_t cols) {
    if (!pipeline || !buf_y || !buf_x || !buf_w) return;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:buf_y offset:0 atIndex:0];
    [enc setBuffer:buf_x offset:0 atIndex:1];
    [enc setBuffer:buf_w offset:0 atIndex:2];
    [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];

    MTLSize threadgroups, threadsPerGroup;
    if (pipeline == g_pipeline_q4_k) {
        threadgroups = MTLSizeMake((rows + 15) / 16, 1, 1);
        threadsPerGroup = MTLSizeMake(128, 1, 1);
    } else if (pipeline == g_pipeline_q6_k) {
        threadgroups = MTLSizeMake((rows + 7) / 8, 1, 1);
        threadsPerGroup = MTLSizeMake(128, 1, 1);
    } else {
        threadgroups = MTLSizeMake((rows + 7) / 8, 1, 1);
        threadsPerGroup = MTLSizeMake(128, 1, 1);
    }
    [enc dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadsPerGroup];
}

int metal_forward_transformer(
    const float* initial_x,
    float* out_logits,
    uint32_t* out_token,
    const metal_layer_weights_t* layers,
    metal_buffer_t output_norm_buf,
    metal_buffer_t output_weight_buf,
    int output_weight_type,
    uint32_t num_layers,
    uint32_t dim,
    uint32_t hidden_dim,
    uint32_t kv_dim,
    uint32_t vocab_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t pos,
    uint32_t slot,
    uint32_t max_seq,
    uint32_t active_context,
    float norm_eps,
    float rope_theta,
    float attn_scale
) {
    if (!metal_is_available() || !initial_x || (!out_logits && !out_token) || !layers) return -1;
    if (!g_buf_x || !g_buf_logits || !output_norm_buf || !output_weight_buf) return -2;

    @autoreleasepool {
        memcpy(g_buf_x.contents, initial_x, dim * sizeof(float));

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        uint32_t total_rope_threads = (num_heads > num_kv_heads ? num_heads : num_kv_heads) * (head_dim / 2);
        const uint32_t norm_threads = (dim >= 256) ? 128 : 32;

        // Initial RMSNorm for layer 0 (subsequent layers fuse AddResidual + Attn RMSNorm)
        if (num_layers > 0) {
            id<MTLBuffer> buf_attn_norm0 = (__bridge id<MTLBuffer>)layers[0].attn_norm;
            [enc setComputePipelineState:g_pipeline_rmsnorm];
            [enc setBuffer:g_buf_xb offset:0 atIndex:0];
            [enc setBuffer:g_buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_attn_norm0 offset:0 atIndex:2];
            [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        for (uint32_t l = 0; l < num_layers; l++) {
            const metal_layer_weights_t* lw = &layers[l];
            id<MTLBuffer> buf_ffn_norm  = (__bridge id<MTLBuffer>)lw->ffn_norm;

            // 2. Q, K, V Projections (concurrent on GPU)
            encode_gemv_buf(enc, get_pipeline(lw->wq_type), g_buf_q, g_buf_xb, (__bridge id<MTLBuffer>)lw->wq, dim, dim);
            encode_gemv_buf(enc, get_pipeline(lw->wk_type), g_buf_k, g_buf_xb, (__bridge id<MTLBuffer>)lw->wk, kv_dim, dim);
            encode_gemv_buf(enc, get_pipeline(lw->wv_type), g_buf_v, g_buf_xb, (__bridge id<MTLBuffer>)lw->wv, kv_dim, dim);

            // Add Q, K, V biases if present (barrier required before bias add in concurrent encoder)
            if (lw->bq || lw->bk || lw->bv) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (lw->bq) {
                    [enc setComputePipelineState:g_pipeline_residual];
                    [enc setBuffer:g_buf_q offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lw->bq offset:0 atIndex:1];
                    [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (lw->bk) {
                    [enc setComputePipelineState:g_pipeline_residual];
                    [enc setBuffer:g_buf_k offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lw->bk offset:0 atIndex:1];
                    [enc setBytes:(void*)&kv_dim length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                if (lw->bv) {
                    [enc setComputePipelineState:g_pipeline_residual];
                    [enc setBuffer:g_buf_v offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lw->bv offset:0 atIndex:1];
                    [enc setBytes:(void*)&kv_dim length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 3. RoPE
            [enc setComputePipelineState:g_pipeline_rope];
            [enc setBuffer:g_buf_q offset:0 atIndex:0];
            [enc setBuffer:g_buf_k offset:0 atIndex:1];
            [enc setBytes:(void*)&pos length:sizeof(uint32_t) atIndex:2];
            [enc setBytes:(void*)&num_heads length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:(void*)&num_kv_heads length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:(void*)&head_dim length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:(void*)&rope_theta length:sizeof(float) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((total_rope_threads + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 4. KVWrite to GPU resident cache
            [enc setComputePipelineState:g_pipeline_kv_write];
            [enc setBuffer:g_k_cache offset:0 atIndex:0];
            [enc setBuffer:g_v_cache offset:0 atIndex:1];
            [enc setBuffer:g_buf_k offset:0 atIndex:2];
            [enc setBuffer:g_buf_v offset:0 atIndex:3];
            [enc setBytes:(void*)&l length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:(void*)&slot length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:(void*)&max_seq length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:(void*)&kv_dim length:sizeof(uint32_t) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 5. FlashAttention (GQA)
            size_t layer_kv_offset = (size_t)l * max_seq * kv_dim * sizeof(float);
            [enc setComputePipelineState:g_pipeline_attn];
            [enc setBuffer:g_buf_attn_out offset:0 atIndex:0];
            [enc setBuffer:g_buf_q offset:0 atIndex:1];
            [enc setBuffer:g_k_cache offset:layer_kv_offset atIndex:2];
            [enc setBuffer:g_v_cache offset:layer_kv_offset atIndex:3];
            [enc setBytes:(void*)&num_heads length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:(void*)&num_kv_heads length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:(void*)&head_dim length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:(void*)&active_context length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:(void*)&attn_scale length:sizeof(float) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 6. WO Projection
            encode_gemv_buf(enc, get_pipeline(lw->wo_type), g_buf_attn_proj, g_buf_attn_out, (__bridge id<MTLBuffer>)lw->wo, dim, dim);

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 7+8. Fused AddResidual (x += attn_proj) + FFN RMSNorm (x -> xb)
            if (g_pipeline_residual_rmsnorm) {
                [enc setComputePipelineState:g_pipeline_residual_rmsnorm];
                [enc setBuffer:g_buf_x offset:0 atIndex:0];
                [enc setBuffer:g_buf_attn_proj offset:0 atIndex:1];
                [enc setBuffer:g_buf_xb offset:0 atIndex:2];
                [enc setBuffer:buf_ffn_norm offset:0 atIndex:3];
                [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
            } else {
                [enc setComputePipelineState:g_pipeline_residual];
                [enc setBuffer:g_buf_x offset:0 atIndex:0];
                [enc setBuffer:g_buf_attn_proj offset:0 atIndex:1];
                [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:g_pipeline_rmsnorm];
                [enc setBuffer:g_buf_xb offset:0 atIndex:0];
                [enc setBuffer:g_buf_x offset:0 atIndex:1];
                [enc setBuffer:buf_ffn_norm offset:0 atIndex:2];
                [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:3];
                [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
            }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 9. Fused Gate-Up + SwiGLU in 1 kernel pass directly into g_buf_gate
            id<MTLComputePipelineState> fused_gate_up = get_fused_gate_up_pipeline(lw->ffn_gate_type);
            if (fused_gate_up && lw->ffn_gate_type == lw->ffn_up_type) {
                [enc setComputePipelineState:fused_gate_up];
                [enc setBuffer:g_buf_gate offset:0 atIndex:0];
                [enc setBuffer:g_buf_xb offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ffn_gate offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ffn_up offset:0 atIndex:3];
                [enc setBytes:(void*)&hidden_dim length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:5];
                MTLSize tgs, tpg;
                if (fused_gate_up == g_pipeline_fused_gate_up_q4_k) {
                    tgs = MTLSizeMake((hidden_dim + 3) / 4, 1, 1);
                    tpg = MTLSizeMake(64, 1, 1);
                } else {
                    tgs = MTLSizeMake((hidden_dim + 7) / 8, 1, 1);
                    tpg = MTLSizeMake(128, 1, 1);
                }
                [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];
            } else {
                encode_gemv_buf(enc, get_pipeline(lw->ffn_gate_type), g_buf_gate, g_buf_xb, (__bridge id<MTLBuffer>)lw->ffn_gate, hidden_dim, dim);
                encode_gemv_buf(enc, get_pipeline(lw->ffn_up_type), g_buf_up, g_buf_xb, (__bridge id<MTLBuffer>)lw->ffn_up, hidden_dim, dim);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:g_pipeline_swiglu];
                [enc setBuffer:g_buf_gate offset:0 atIndex:0];
                [enc setBuffer:g_buf_up offset:0 atIndex:1];
                [enc setBytes:(void*)&hidden_dim length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((hidden_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 11. FFN Down Projection
            encode_gemv_buf(enc, get_pipeline(lw->ffn_down_type), g_buf_down, g_buf_gate, (__bridge id<MTLBuffer>)lw->ffn_down, dim, hidden_dim);

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 12. Fused AddResidual (x += ffn_down) + next layer's Attn RMSNorm (or Final Output RMSNorm)
            id<MTLBuffer> next_norm_buf = (l + 1 < num_layers)
                ? (__bridge id<MTLBuffer>)layers[l + 1].attn_norm
                : (__bridge id<MTLBuffer>)output_norm_buf;
            if (g_pipeline_residual_rmsnorm) {
                [enc setComputePipelineState:g_pipeline_residual_rmsnorm];
                [enc setBuffer:g_buf_x offset:0 atIndex:0];
                [enc setBuffer:g_buf_down offset:0 atIndex:1];
                [enc setBuffer:g_buf_xb offset:0 atIndex:2];
                [enc setBuffer:next_norm_buf offset:0 atIndex:3];
                [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
            } else {
                [enc setComputePipelineState:g_pipeline_residual];
                [enc setBuffer:g_buf_x offset:0 atIndex:0];
                [enc setBuffer:g_buf_down offset:0 atIndex:1];
                [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:g_pipeline_rmsnorm];
                [enc setBuffer:g_buf_xb offset:0 atIndex:0];
                [enc setBuffer:g_buf_x offset:0 atIndex:1];
                [enc setBuffer:next_norm_buf offset:0 atIndex:2];
                [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:3];
                [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (num_layers == 0) {
            id<MTLBuffer> buf_out_norm = (__bridge id<MTLBuffer>)output_norm_buf;
            [enc setComputePipelineState:g_pipeline_rmsnorm];
            [enc setBuffer:g_buf_xb offset:0 atIndex:0];
            [enc setBuffer:g_buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_out_norm offset:0 atIndex:2];
            [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(norm_threads, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Final Output Logits Projection
        encode_gemv_buf(enc, get_pipeline(output_weight_type), g_buf_logits, g_buf_xb, (__bridge id<MTLBuffer>)output_weight_buf, vocab_size, dim);

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (out_token && g_buf_token) {
            if (g_pipeline_sample_argmax_s1 && g_pipeline_sample_argmax_s2 && g_buf_argmax_vals && g_buf_argmax_idxs) {
                uint32_t num_tgs = 64u;
                [enc setComputePipelineState:g_pipeline_sample_argmax_s1];
                [enc setBuffer:g_buf_logits offset:0 atIndex:0];
                [enc setBuffer:g_buf_argmax_vals offset:0 atIndex:1];
                [enc setBuffer:g_buf_argmax_idxs offset:0 atIndex:2];
                [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:g_pipeline_sample_argmax_s2];
                [enc setBuffer:g_buf_argmax_vals offset:0 atIndex:0];
                [enc setBuffer:g_buf_argmax_idxs offset:0 atIndex:1];
                [enc setBuffer:g_buf_token offset:0 atIndex:2];
                [enc setBytes:&num_tgs length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if (g_pipeline_sample_argmax) {
                [enc setComputePipelineState:g_pipeline_sample_argmax];
                [enc setBuffer:g_buf_logits offset:0 atIndex:0];
                [enc setBuffer:g_buf_token offset:0 atIndex:1];
                [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            printf("Metal command buffer failed! status=%lu, error=%s\n",
                   (unsigned long)[cmd status],
                   [cmd error] ? [[[cmd error] localizedDescription] UTF8String] : "none");
            fflush(stdout);
            return -3;
        }

        if (g_buf_logits && out_logits) {
            memcpy(out_logits, g_buf_logits.contents, vocab_size * sizeof(float));
        }
        if (out_token && g_buf_token) {
            *out_token = *(uint32_t*)g_buf_token.contents;
        }
    }
    return 0;
}

int metal_forward_qwen35(
    const float* initial_x,
    metal_buffer_t token_embd_buf,
    int32_t token_id,
    float* out_logits,
    uint32_t* out_token,
    const metal_qwen35_layer_weights_t* layers,
    metal_buffer_t output_norm_buf,
    metal_buffer_t output_weight_buf,
    int output_weight_type,
    uint32_t num_layers,
    uint32_t dim,
    uint32_t hidden_dim,
    uint32_t ssm_inner,
    uint32_t ssm_channels,
    uint32_t ssm_state_size,
    uint32_t ssm_groups,
    uint32_t ssm_rank,
    uint32_t kv_dim,
    uint32_t vocab_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t pos,
    uint32_t slot,
    uint32_t max_seq,
    uint32_t active_context,
    float norm_eps,
    float rope_theta,
    float attn_scale
) {
    if (!metal_is_available() || (!initial_x && (!token_embd_buf || token_id < 0)) || !layers) return -1;
    if (!g_buf_x || !g_buf_logits || !output_norm_buf || !output_weight_buf || !g_ssm_state) return -2;
    bool compute_logits = (out_logits != NULL || out_token != NULL);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        if (token_embd_buf && token_id >= 0 && g_pipeline_embed_lookup_q4_k) {
            uint32_t u_tok = (uint32_t)token_id;
            [enc setComputePipelineState:g_pipeline_embed_lookup_q4_k];
            [enc setBuffer:g_buf_x offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)token_embd_buf offset:0 atIndex:1];
            [enc setBytes:&u_tok length:sizeof(uint32_t) atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else if (initial_x) {
            memcpy(g_buf_x.contents, initial_x, dim * sizeof(float));
        }

        id<MTLBuffer> buf_out_norm = (__bridge id<MTLBuffer>)output_norm_buf;

        // Initial RMSNorm on x -> xb for Layer 0
        id<MTLBuffer> first_attn_norm = (__bridge id<MTLBuffer>)layers[0].attn_norm;
        [enc setComputePipelineState:g_pipeline_rmsnorm];
        [enc setBuffer:g_buf_xb offset:0 atIndex:0];
        [enc setBuffer:g_buf_x offset:0 atIndex:1];
        [enc setBuffer:first_attn_norm offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&norm_eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (uint32_t l = 0; l < num_layers; l++) {
            const metal_qwen35_layer_weights_t* lw = &layers[l];
            id<MTLBuffer> buf_ffn_norm  = (__bridge id<MTLBuffer>)lw->ffn_norm;

            if (lw->is_ssm) {
                // SSM Branch
                // 2. Gate, QKV, Alpha, Beta GEMVs execute concurrently!
                encode_gemv_buf(enc, get_pipeline(lw->ssm_gate_type), g_buf_ssm_gate, g_buf_xb, (__bridge id<MTLBuffer>)lw->ssm_gate, ssm_inner, dim);
                encode_gemv_buf(enc, get_pipeline(lw->ssm_qkv_type), g_buf_ssm_qkv, g_buf_xb, (__bridge id<MTLBuffer>)lw->ssm_qkv, ssm_channels, dim);
                encode_gemv_buf(enc, get_pipeline(lw->ssm_alpha_type), g_buf_ssm_alpha, g_buf_xb, (__bridge id<MTLBuffer>)lw->ssm_alpha, ssm_rank, dim);
                encode_gemv_buf(enc, get_pipeline(lw->ssm_beta_type), g_buf_ssm_beta, g_buf_xb, (__bridge id<MTLBuffer>)lw->ssm_beta, ssm_rank, dim);

                // conv1d needs ssm_qkv
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 3. 1D Causal Convolution
                uint32_t conv_kernel = 4;
                size_t conv_offset = (size_t)l * 3 * ssm_channels * sizeof(float);
                [enc setComputePipelineState:g_pipeline_conv1d_step];
                [enc setBuffer:g_buf_ssm_conv_out offset:0 atIndex:0];
                [enc setBuffer:g_buf_ssm_qkv offset:0 atIndex:1];
                [enc setBuffer:g_ssm_conv_state offset:conv_offset atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_conv1d offset:0 atIndex:3];
                [enc setBytes:&conv_kernel length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&ssm_channels length:sizeof(uint32_t) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((ssm_channels + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // ssm_step needs conv_out, alpha, beta, gate
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 5. DeltaNet Recurrent SSM Step
                size_t ssm_offset = (size_t)l * ssm_rank * ssm_state_size * ssm_state_size * sizeof(float);
                [enc setComputePipelineState:g_pipeline_ssm_step];
                [enc setBuffer:g_buf_ssm_out offset:0 atIndex:0];
                [enc setBuffer:g_buf_ssm_conv_out offset:0 atIndex:1];
                [enc setBuffer:g_buf_ssm_alpha offset:0 atIndex:2];
                [enc setBuffer:g_buf_ssm_beta offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_dt_bias offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_a offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_norm offset:0 atIndex:6];
                [enc setBuffer:g_buf_ssm_gate offset:0 atIndex:7];
                [enc setBuffer:g_ssm_state offset:ssm_offset atIndex:8];
                [enc setBytes:&ssm_inner length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&ssm_state_size length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&ssm_groups length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&ssm_rank length:sizeof(uint32_t) atIndex:12];
                [enc setBytes:&norm_eps length:sizeof(float) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake(ssm_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(ssm_state_size, 1, 1)];

                // ssm_out needs ssm_out buffer
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 6. SSM Out GEMV
                encode_gemv_buf(enc, get_pipeline(lw->ssm_out_type), g_buf_attn_proj, g_buf_ssm_out, (__bridge id<MTLBuffer>)lw->ssm_out, dim, ssm_inner);
            } else {
                // Attention Branch
                uint32_t qwen35_attn_dim = num_heads * head_dim;
                // 2. Q (12288), K (1024), V (1024) GEMVs execute concurrently!
                encode_gemv_buf(enc, get_pipeline(lw->wq_type), g_buf_q_raw, g_buf_xb, (__bridge id<MTLBuffer>)lw->wq, 12288, dim);
                encode_gemv_buf(enc, get_pipeline(lw->wk_type), g_buf_k, g_buf_xb, (__bridge id<MTLBuffer>)lw->wk, kv_dim, dim);
                encode_gemv_buf(enc, get_pipeline(lw->wv_type), g_buf_v, g_buf_xb, (__bridge id<MTLBuffer>)lw->wv, kv_dim, dim);

                // split_norm_rope needs q_raw, norm_rope needs k
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (g_pipeline_qwen35_fused_split_norm_rope) {
                    // 3. Fused Split Q/Gate + RMSNorm + RoPE on Q
                    [enc setComputePipelineState:g_pipeline_qwen35_fused_split_norm_rope];
                    [enc setBuffer:g_buf_q offset:0 atIndex:0];
                    [enc setBuffer:g_buf_qwen35_attn_gate offset:0 atIndex:1];
                    [enc setBuffer:g_buf_q_raw offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lw->q_norm offset:0 atIndex:3];
                    [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:4];
                    [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:5];
                    [enc setBytes:&rope_dim length:sizeof(uint32_t) atIndex:6];
                    [enc setBytes:&pos length:sizeof(uint32_t) atIndex:7];
                    [enc setBytes:&rope_theta length:sizeof(float) atIndex:8];
                    [enc setBytes:&norm_eps length:sizeof(float) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

                    // Concurrent RMSNorm & RoPE on K
                    [enc setComputePipelineState:g_pipeline_qwen35_norm_rope];
                    [enc setBuffer:g_buf_k offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lw->k_norm offset:0 atIndex:1];
                    [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:2];
                    [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:3];
                    [enc setBytes:&rope_dim length:sizeof(uint32_t) atIndex:4];
                    [enc setBytes:&pos length:sizeof(uint32_t) atIndex:5];
                    [enc setBytes:&rope_theta length:sizeof(float) atIndex:6];
                    [enc setBytes:&norm_eps length:sizeof(float) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
                } else {
                    // Fallback unfused
                    [enc setComputePipelineState:g_pipeline_qwen35_split_q_gate];
                    [enc setBuffer:g_buf_q offset:0 atIndex:0];
                    [enc setBuffer:g_buf_qwen35_attn_gate offset:0 atIndex:1];
                    [enc setBuffer:g_buf_q_raw offset:0 atIndex:2];
                    [enc setBytes:&qwen35_attn_dim length:sizeof(uint32_t) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((qwen35_attn_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:g_pipeline_qwen35_norm_rope];
                    [enc setBuffer:g_buf_q offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lw->q_norm offset:0 atIndex:1];
                    [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:2];
                    [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:3];
                    [enc setBytes:&rope_dim length:sizeof(uint32_t) atIndex:4];
                    [enc setBytes:&pos length:sizeof(uint32_t) atIndex:5];
                    [enc setBytes:&rope_theta length:sizeof(float) atIndex:6];
                    [enc setBytes:&norm_eps length:sizeof(float) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

                    [enc setComputePipelineState:g_pipeline_qwen35_norm_rope];
                    [enc setBuffer:g_buf_k offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)lw->k_norm offset:0 atIndex:1];
                    [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:2];
                    [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:3];
                    [enc setBytes:&rope_dim length:sizeof(uint32_t) atIndex:4];
                    [enc setBytes:&pos length:sizeof(uint32_t) atIndex:5];
                    [enc setBytes:&rope_theta length:sizeof(float) atIndex:6];
                    [enc setBytes:&norm_eps length:sizeof(float) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(num_kv_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
                }

                // kv_write and FlashAttention need k, v, q
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 5. KVWrite
                [enc setComputePipelineState:g_pipeline_kv_write];
                [enc setBuffer:g_k_cache offset:0 atIndex:0];
                [enc setBuffer:g_v_cache offset:0 atIndex:1];
                [enc setBuffer:g_buf_k offset:0 atIndex:2];
                [enc setBuffer:g_buf_v offset:0 atIndex:3];
                [enc setBytes:&l length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&slot length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&max_seq length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // FlashAttention needs k_cache written
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 6. FlashAttention (GQA)
                size_t layer_kv_offset = (size_t)l * max_seq * kv_dim * sizeof(float);
                [enc setComputePipelineState:g_pipeline_attn];
                [enc setBuffer:g_buf_attn_out offset:0 atIndex:0];
                [enc setBuffer:g_buf_q offset:0 atIndex:1];
                [enc setBuffer:g_k_cache offset:layer_kv_offset atIndex:2];
                [enc setBuffer:g_v_cache offset:layer_kv_offset atIndex:3];
                [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&active_context length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&attn_scale length:sizeof(float) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // attn_gate needs attn_out
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 7. Post-attention output gating: attn_out *= sigmoid(gate)
                [enc setComputePipelineState:g_pipeline_qwen35_attn_gate];
                [enc setBuffer:g_buf_attn_out offset:0 atIndex:0];
                [enc setBuffer:g_buf_qwen35_attn_gate offset:0 atIndex:1];
                [enc setBytes:&qwen35_attn_dim length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((qwen35_attn_dim + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // wo needs gated attn_out
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 8. Output GEMV
                encode_gemv_buf(enc, get_pipeline(lw->wo_type), g_buf_attn_proj, g_buf_attn_out, (__bridge id<MTLBuffer>)lw->wo, dim, ssm_inner);
            }

            // residual_rmsnorm needs attn_proj
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Residual add (x += attn_proj) + FFN RMSNorm (x -> xb)
            [enc setComputePipelineState:g_pipeline_residual_rmsnorm];
            [enc setBuffer:g_buf_x offset:0 atIndex:0];
            [enc setBuffer:g_buf_attn_proj offset:0 atIndex:1];
            [enc setBuffer:g_buf_xb offset:0 atIndex:2];
            [enc setBuffer:buf_ffn_norm offset:0 atIndex:3];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&norm_eps length:sizeof(float) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // FFN needs new xb
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // FFN Gate-Up + SwiGLU (concurrent high-bandwidth Q4_K gate+up beats fused due to 2x lower register pressure)
            id<MTLComputePipelineState> fused_gate_up = get_fused_gate_up_pipeline(lw->ffn_gate_type);
            if (fused_gate_up && lw->ffn_gate_type == lw->ffn_up_type && lw->ffn_gate_type != 12) {
                [enc setComputePipelineState:fused_gate_up];
                [enc setBuffer:g_buf_gate offset:0 atIndex:0];
                [enc setBuffer:g_buf_xb offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ffn_gate offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ffn_up offset:0 atIndex:3];
                [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:5];
                MTLSize tgs = MTLSizeMake((hidden_dim + 7) / 8, 1, 1);
                MTLSize tpg = MTLSizeMake(128, 1, 1);
                [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];
            } else {
                encode_gemv_buf(enc, get_pipeline(lw->ffn_gate_type), g_buf_gate, g_buf_xb, (__bridge id<MTLBuffer>)lw->ffn_gate, hidden_dim, dim);
                encode_gemv_buf(enc, get_pipeline(lw->ffn_up_type), g_buf_up, g_buf_xb, (__bridge id<MTLBuffer>)lw->ffn_up, hidden_dim, dim);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:g_pipeline_swiglu];
                [enc setBuffer:g_buf_gate offset:0 atIndex:0];
                [enc setBuffer:g_buf_up offset:0 atIndex:1];
                [enc setBytes:&hidden_dim length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((hidden_dim + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // ffn_down needs g_buf_gate
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // FFN Down GEMV
            encode_gemv_buf(enc, get_pipeline(lw->ffn_down_type), g_buf_down, g_buf_gate, (__bridge id<MTLBuffer>)lw->ffn_down, dim, hidden_dim);

            // residual_rmsnorm needs g_buf_down
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Residual add (x += ffn_down) + Next Norm (x -> xb)
            id<MTLBuffer> next_norm = (l + 1 < num_layers) ? (__bridge id<MTLBuffer>)layers[l + 1].attn_norm : buf_out_norm;
            [enc setComputePipelineState:g_pipeline_residual_rmsnorm];
            [enc setBuffer:g_buf_x offset:0 atIndex:0];
            [enc setBuffer:g_buf_down offset:0 atIndex:1];
            [enc setBuffer:g_buf_xb offset:0 atIndex:2];
            [enc setBuffer:next_norm offset:0 atIndex:3];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&norm_eps length:sizeof(float) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Next layer (or output GEMV) needs new xb
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (compute_logits) {
            // Final Output Logits GEMV
            encode_gemv_buf(enc, get_pipeline(output_weight_type), g_buf_logits, g_buf_xb, (__bridge id<MTLBuffer>)output_weight_buf, vocab_size, dim);

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (out_token && g_buf_token) {
                if (g_pipeline_sample_argmax_s1 && g_pipeline_sample_argmax_s2 && g_buf_argmax_vals && g_buf_argmax_idxs) {
                    uint32_t num_tgs = 64u;
                    [enc setComputePipelineState:g_pipeline_sample_argmax_s1];
                    [enc setBuffer:g_buf_logits offset:0 atIndex:0];
                    [enc setBuffer:g_buf_argmax_vals offset:0 atIndex:1];
                    [enc setBuffer:g_buf_argmax_idxs offset:0 atIndex:2];
                    [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:g_pipeline_sample_argmax_s2];
                    [enc setBuffer:g_buf_argmax_vals offset:0 atIndex:0];
                    [enc setBuffer:g_buf_argmax_idxs offset:0 atIndex:1];
                    [enc setBuffer:g_buf_token offset:0 atIndex:2];
                    [enc setBytes:&num_tgs length:sizeof(uint32_t) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (g_pipeline_sample_argmax) {
                    [enc setComputePipelineState:g_pipeline_sample_argmax];
                    [enc setBuffer:g_buf_logits offset:0 atIndex:0];
                    [enc setBuffer:g_buf_token offset:0 atIndex:1];
                    [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                }
            }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            printf("Metal Qwen35 command buffer failed! status=%lu, error=%s\n",
                   (unsigned long)[cmd status],
                   [cmd error] ? [[[cmd error] localizedDescription] UTF8String] : "none");
            fflush(stdout);
            return -3;
        }

        if (g_buf_logits && out_logits) {
            memcpy(out_logits, g_buf_logits.contents, vocab_size * sizeof(float));
        }
        if (out_token && g_buf_token) {
            *out_token = *(uint32_t*)g_buf_token.contents;
        }
    }
    return 0;
}

static inline id<MTLComputePipelineState> get_gemm_pipeline(int quant_type) {
    switch (quant_type) {
        case 2:  return g_pipeline_gemm_q4_0;
        case 3:
        case 8:  return g_pipeline_gemm_q8_0;
        case 12: return g_pipeline_gemm_q4_k;
        case 14: return g_pipeline_gemm_q6_k;
        default: return nil;
    }
}

static inline void encode_gemm_buf_b(
    id<MTLComputeCommandEncoder> enc,
    int quant_type,
    id<MTLBuffer> buf_y,
    id<MTLBuffer> buf_x,
    id<MTLBuffer> buf_w,
    uint32_t batch_size,
    uint32_t rows,
    uint32_t cols
) {
    id<MTLComputePipelineState> pipeline = get_gemm_pipeline(quant_type);
    if (!pipeline || !buf_y || !buf_x || !buf_w) return;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:buf_y offset:0 atIndex:0];
    [enc setBuffer:buf_x offset:0 atIndex:1];
    [enc setBuffer:buf_w offset:0 atIndex:2];
    [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&rows length:sizeof(uint32_t) atIndex:4];
    [enc setBytes:&cols length:sizeof(uint32_t) atIndex:5];

    uint32_t batch_dim = batch_size;
    uint32_t row_dim = rows;
    MTLSize tpg = MTLSizeMake(32, 1, 1);
    if (pipeline == g_pipeline_gemm_q4_k || pipeline == g_pipeline_gemm_q6_k) {
        batch_dim = (batch_size + 31) / 32;
        row_dim = (rows + 63) / 64;
        tpg = MTLSizeMake(128, 1, 1);
    }
    [enc dispatchThreadgroups:MTLSizeMake(batch_dim, row_dim, 1) threadsPerThreadgroup:tpg];
}

static uint32_t      gb35_cap          = 0;
static id<MTLBuffer> gb35_tok_ids      = nil;
static id<MTLBuffer> gb35_x            = nil;
static id<MTLBuffer> gb35_xb           = nil;
static id<MTLBuffer> gb35_ssm_gate     = nil;
static id<MTLBuffer> gb35_ssm_qkv      = nil;
static id<MTLBuffer> gb35_ssm_conv_out = nil;
static id<MTLBuffer> gb35_ssm_alpha    = nil;
static id<MTLBuffer> gb35_ssm_beta     = nil;
static id<MTLBuffer> gb35_ssm_out      = nil;
static id<MTLBuffer> gb35_q_raw        = nil;
static id<MTLBuffer> gb35_q            = nil;
static id<MTLBuffer> gb35_attn_gate    = nil;
static id<MTLBuffer> gb35_k            = nil;
static id<MTLBuffer> gb35_v            = nil;
static id<MTLBuffer> gb35_attn_out     = nil;
static id<MTLBuffer> gb35_attn_proj    = nil;
static id<MTLBuffer> gb35_gate         = nil;
static id<MTLBuffer> gb35_up           = nil;
static id<MTLBuffer> gb35_down         = nil;

static void ensure_qwen35_batch_buffers(
    uint32_t B, uint32_t dim, uint32_t hidden_dim,
    uint32_t ssm_inner, uint32_t ssm_channels, uint32_t ssm_rank,
    uint32_t attn_dim, uint32_t kv_dim
) {
    if (B <= gb35_cap) return;
    uint32_t cap = B < 32u ? 32u : B;
    gb35_tok_ids      = [g_device newBufferWithLength:(size_t)cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    gb35_x            = [g_device newBufferWithLength:(size_t)cap * dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_xb           = [g_device newBufferWithLength:(size_t)cap * dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_ssm_gate     = [g_device newBufferWithLength:(size_t)cap * ssm_inner * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_ssm_qkv      = [g_device newBufferWithLength:(size_t)cap * ssm_channels * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_ssm_conv_out = [g_device newBufferWithLength:(size_t)cap * ssm_channels * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_ssm_alpha    = [g_device newBufferWithLength:(size_t)cap * ssm_rank * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_ssm_beta     = [g_device newBufferWithLength:(size_t)cap * ssm_rank * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_ssm_out      = [g_device newBufferWithLength:(size_t)cap * ssm_inner * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_q_raw        = [g_device newBufferWithLength:(size_t)cap * (attn_dim * 2u) * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_q            = [g_device newBufferWithLength:(size_t)cap * attn_dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_attn_gate    = [g_device newBufferWithLength:(size_t)cap * attn_dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_k            = [g_device newBufferWithLength:(size_t)cap * kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_v            = [g_device newBufferWithLength:(size_t)cap * kv_dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_attn_out     = [g_device newBufferWithLength:(size_t)cap * attn_dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_attn_proj    = [g_device newBufferWithLength:(size_t)cap * dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_gate         = [g_device newBufferWithLength:(size_t)cap * hidden_dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_up           = [g_device newBufferWithLength:(size_t)cap * hidden_dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_down         = [g_device newBufferWithLength:(size_t)cap * dim * sizeof(float) options:MTLResourceStorageModeShared];
    gb35_cap          = cap;
}

int metal_forward_qwen35_batch(
    const float* initial_x,
    metal_buffer_t token_embd_buf,
    const uint32_t* token_ids,
    uint32_t batch_size,
    bool compute_logits,
    float* out_logits,
    const metal_qwen35_layer_weights_t* layers,
    metal_buffer_t output_norm_buf,
    metal_buffer_t output_weight_buf,
    int output_weight_type,
    uint32_t num_layers,
    uint32_t dim,
    uint32_t hidden_dim,
    uint32_t ssm_inner,
    uint32_t ssm_channels,
    uint32_t ssm_state_size,
    uint32_t ssm_groups,
    uint32_t ssm_rank,
    uint32_t kv_dim,
    uint32_t vocab_size,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t start_pos,
    uint32_t max_seq,
    float norm_eps,
    float rope_theta,
    float attn_scale
) {
    if (!metal_is_available() || !layers || batch_size == 0) return -1;
    if (!g_buf_logits || !output_norm_buf || !output_weight_buf || !g_ssm_state || !g_k_cache || !g_v_cache) return -2;

    uint32_t attn_dim = num_heads * head_dim;
    @autoreleasepool {
        ensure_qwen35_batch_buffers(batch_size, dim, hidden_dim, ssm_inner, ssm_channels, ssm_rank, attn_dim, kv_dim);

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        if (token_embd_buf && token_ids && g_pipeline_embed_lookup_q4_k_batch) {
            memcpy(gb35_tok_ids.contents, token_ids, (size_t)batch_size * sizeof(uint32_t));
            [enc setComputePipelineState:g_pipeline_embed_lookup_q4_k_batch];
            [enc setBuffer:gb35_x offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)token_embd_buf offset:0 atIndex:1];
            [enc setBuffer:gb35_tok_ids offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else if (initial_x) {
            memcpy(gb35_x.contents, initial_x, (size_t)batch_size * dim * sizeof(float));
        } else {
            [enc endEncoding];
            return -3;
        }

        id<MTLBuffer> buf_out_norm = (__bridge id<MTLBuffer>)output_norm_buf;

        // Initial RMSNorm for Layer 0
        [enc setComputePipelineState:g_pipeline_rmsnorm_batch];
        [enc setBuffer:gb35_xb offset:0 atIndex:0];
        [enc setBuffer:gb35_x offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)layers[0].attn_norm offset:0 atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&norm_eps length:sizeof(float) atIndex:4];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (uint32_t l = 0; l < num_layers; l++) {
            const metal_qwen35_layer_weights_t* lw = &layers[l];
            id<MTLBuffer> buf_ffn_norm = (__bridge id<MTLBuffer>)lw->ffn_norm;

            if (lw->is_ssm) {
                encode_gemm_buf_b(enc, lw->ssm_gate_type,  gb35_ssm_gate,  gb35_xb, (__bridge id<MTLBuffer>)lw->ssm_gate,  batch_size, ssm_inner,    dim);
                encode_gemm_buf_b(enc, lw->ssm_qkv_type,   gb35_ssm_qkv,   gb35_xb, (__bridge id<MTLBuffer>)lw->ssm_qkv,   batch_size, ssm_channels, dim);
                encode_gemm_buf_b(enc, lw->ssm_alpha_type, gb35_ssm_alpha, gb35_xb, (__bridge id<MTLBuffer>)lw->ssm_alpha, batch_size, ssm_rank,     dim);
                encode_gemm_buf_b(enc, lw->ssm_beta_type,  gb35_ssm_beta,  gb35_xb, (__bridge id<MTLBuffer>)lw->ssm_beta,  batch_size, ssm_rank,     dim);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t conv_kernel = 4;
                size_t conv_offset = (size_t)l * 3 * ssm_channels * sizeof(float);
                [enc setComputePipelineState:g_pipeline_conv1d_batch];
                [enc setBuffer:gb35_ssm_conv_out offset:0 atIndex:0];
                [enc setBuffer:gb35_ssm_qkv offset:0 atIndex:1];
                [enc setBuffer:g_ssm_conv_state offset:conv_offset atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_conv1d offset:0 atIndex:3];
                [enc setBytes:&conv_kernel length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&ssm_channels length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((ssm_channels + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                size_t ssm_offset = (size_t)l * ssm_rank * ssm_state_size * ssm_state_size * sizeof(float);
                [enc setComputePipelineState:g_pipeline_ssm_batch];
                [enc setBuffer:gb35_ssm_out offset:0 atIndex:0];
                [enc setBuffer:gb35_ssm_conv_out offset:0 atIndex:1];
                [enc setBuffer:gb35_ssm_alpha offset:0 atIndex:2];
                [enc setBuffer:gb35_ssm_beta offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_dt_bias offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_a offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->ssm_norm offset:0 atIndex:6];
                [enc setBuffer:gb35_ssm_gate offset:0 atIndex:7];
                [enc setBuffer:g_ssm_state offset:ssm_offset atIndex:8];
                [enc setBytes:&ssm_inner length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&ssm_state_size length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&ssm_groups length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&ssm_rank length:sizeof(uint32_t) atIndex:12];
                [enc setBytes:&norm_eps length:sizeof(float) atIndex:13];
                [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:14];
                [enc setBytes:&ssm_channels length:sizeof(uint32_t) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(ssm_rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(ssm_state_size * 4u, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemm_buf_b(enc, lw->ssm_out_type, gb35_attn_proj, gb35_ssm_out, (__bridge id<MTLBuffer>)lw->ssm_out, batch_size, dim, ssm_inner);
            } else {
                encode_gemm_buf_b(enc, lw->wq_type, gb35_q_raw, gb35_xb, (__bridge id<MTLBuffer>)lw->wq, batch_size, attn_dim * 2u, dim);
                encode_gemm_buf_b(enc, lw->wk_type, gb35_k,     gb35_xb, (__bridge id<MTLBuffer>)lw->wk, batch_size, kv_dim,        dim);
                encode_gemm_buf_b(enc, lw->wv_type, gb35_v,     gb35_xb, (__bridge id<MTLBuffer>)lw->wv, batch_size, kv_dim,        dim);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t total_q = batch_size * attn_dim;
                [enc setComputePipelineState:g_pipeline_split_q_gate_batch];
                [enc setBuffer:gb35_q offset:0 atIndex:0];
                [enc setBuffer:gb35_attn_gate offset:0 atIndex:1];
                [enc setBuffer:gb35_q_raw offset:0 atIndex:2];
                [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((total_q + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:g_pipeline_rope_norm_batch];
                [enc setBuffer:gb35_q offset:0 atIndex:0];
                [enc setBuffer:gb35_k offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->q_norm offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)lw->k_norm offset:0 atIndex:3];
                [enc setBytes:&start_pos length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&rope_dim length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&rope_theta length:sizeof(float) atIndex:9];
                [enc setBytes:&norm_eps length:sizeof(float) atIndex:10];
                [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(num_heads, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                size_t layer_kv_offset = (size_t)l * max_seq * kv_dim * sizeof(float);
                uint32_t total_kv = batch_size * kv_dim;
                [enc setComputePipelineState:g_pipeline_kv_write_batch];
                [enc setBuffer:g_k_cache offset:layer_kv_offset atIndex:0];
                [enc setBuffer:g_v_cache offset:layer_kv_offset atIndex:1];
                [enc setBuffer:gb35_k offset:0 atIndex:2];
                [enc setBuffer:gb35_v offset:0 atIndex:3];
                [enc setBytes:&start_pos length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&max_seq length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((total_kv + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:g_pipeline_attention_gqa_batch];
                [enc setBuffer:gb35_attn_out offset:0 atIndex:0];
                [enc setBuffer:gb35_q offset:0 atIndex:1];
                [enc setBuffer:g_k_cache offset:layer_kv_offset atIndex:2];
                [enc setBuffer:g_v_cache offset:layer_kv_offset atIndex:3];
                [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&start_pos length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&max_seq length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&attn_scale length:sizeof(float) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(num_heads, batch_size, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:g_pipeline_qwen35_attn_gate];
                [enc setBuffer:gb35_attn_out offset:0 atIndex:0];
                [enc setBuffer:gb35_attn_gate offset:0 atIndex:1];
                [enc setBytes:&total_q length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total_q + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemm_buf_b(enc, lw->wo_type, gb35_attn_proj, gb35_attn_out, (__bridge id<MTLBuffer>)lw->wo, batch_size, dim, ssm_inner);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Residual add + FFN RMSNorm
            [enc setComputePipelineState:g_pipeline_residual_rmsnorm_batch];
            [enc setBuffer:gb35_x offset:0 atIndex:0];
            [enc setBuffer:gb35_attn_proj offset:0 atIndex:1];
            [enc setBuffer:gb35_xb offset:0 atIndex:2];
            [enc setBuffer:buf_ffn_norm offset:0 atIndex:3];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&norm_eps length:sizeof(float) atIndex:5];
            [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // FFN Gate-Up + SwiGLU (concurrent FP16 simdgroup_half8x8 BM=32 BN=64 gate + up + SwiGLU)
            encode_gemm_buf_b(enc, lw->ffn_gate_type, gb35_gate, gb35_xb, (__bridge id<MTLBuffer>)lw->ffn_gate, batch_size, hidden_dim, dim);
            encode_gemm_buf_b(enc, lw->ffn_up_type,   gb35_up,   gb35_xb, (__bridge id<MTLBuffer>)lw->ffn_up,   batch_size, hidden_dim, dim);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                uint32_t total_ffn = batch_size * hidden_dim;
                [enc setComputePipelineState:g_pipeline_swiglu];
                [enc setBuffer:gb35_gate offset:0 atIndex:0];
                [enc setBuffer:gb35_up offset:0 atIndex:1];
                [enc setBytes:&total_ffn length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total_ffn + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // FFN Down
            encode_gemm_buf_b(enc, lw->ffn_down_type, gb35_down, gb35_gate, (__bridge id<MTLBuffer>)lw->ffn_down, batch_size, dim, hidden_dim);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Residual add + Next Norm
            id<MTLBuffer> next_norm = (l + 1 < num_layers) ? (__bridge id<MTLBuffer>)layers[l + 1].attn_norm : buf_out_norm;
            [enc setComputePipelineState:g_pipeline_residual_rmsnorm_batch];
            [enc setBuffer:gb35_x offset:0 atIndex:0];
            [enc setBuffer:gb35_down offset:0 atIndex:1];
            [enc setBuffer:gb35_xb offset:0 atIndex:2];
            [enc setBuffer:next_norm offset:0 atIndex:3];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&norm_eps length:sizeof(float) atIndex:5];
            [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (compute_logits) {
            id<MTLComputePipelineState> out_pipe = get_pipeline(output_weight_type);
            if (out_pipe) {
                size_t last_xb_off = (size_t)(batch_size - 1u) * dim * sizeof(float);
                [enc setComputePipelineState:out_pipe];
                [enc setBuffer:g_buf_logits offset:0 atIndex:0];
                [enc setBuffer:gb35_xb offset:last_xb_off atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)output_weight_buf offset:0 atIndex:2];
                [enc setBytes:&vocab_size length:sizeof(uint32_t) atIndex:3];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
                MTLSize tgs, tpg;
                if (out_pipe == g_pipeline_q6_k) {
                    tgs = MTLSizeMake((vocab_size + 7) / 8, 1, 1);
                    tpg = MTLSizeMake(128, 1, 1);
                } else if (out_pipe == g_pipeline_q4_k) {
                    tgs = MTLSizeMake((vocab_size + 15) / 16, 1, 1);
                    tpg = MTLSizeMake(128, 1, 1);
                } else {
                    tgs = MTLSizeMake((vocab_size + 7) / 8, 1, 1);
                    tpg = MTLSizeMake(128, 1, 1);
                }
                [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];
            }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return -4;
        }
        if (compute_logits && out_logits && g_buf_logits) {
            memcpy(out_logits, g_buf_logits.contents, (size_t)vocab_size * sizeof(float));
        }
    }
    return 0;
}

int metal_forward_layer(
    float* x, float* xnorm, float* q, float* k, float* v,
    float* attn_out, float* attn_proj, float* gate_act, float* up_act, float* ffn_down_act,
    const float* attn_norm, const float* ffn_norm,
    metal_buffer_t wq, int wq_type,
    metal_buffer_t wk, int wk_type,
    metal_buffer_t wv, int wv_type,
    metal_buffer_t wo, int wo_type,
    metal_buffer_t ffn_gate, int ffn_gate_type,
    metal_buffer_t ffn_up, int ffn_up_type,
    metal_buffer_t ffn_down, int ffn_down_type,
    uint32_t layer_idx, uint32_t dim, uint32_t hidden_dim, uint32_t kv_dim,
    uint32_t num_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t pos, uint32_t slot, uint32_t max_seq, uint32_t active_context,
    float norm_eps, float rope_theta, float attn_scale
) {
    if (!metal_is_available()) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_x         = [g_device newBufferWithBytesNoCopy:x length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_xnorm     = [g_device newBufferWithBytesNoCopy:xnorm length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_q         = [g_device newBufferWithBytesNoCopy:q length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_k         = [g_device newBufferWithBytesNoCopy:k length:kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_v         = [g_device newBufferWithBytesNoCopy:v length:kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_attn_out  = [g_device newBufferWithBytesNoCopy:attn_out length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_attn_proj = [g_device newBufferWithBytesNoCopy:attn_proj length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_ffn_gate  = [g_device newBufferWithBytesNoCopy:gate_act length:hidden_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_ffn_up    = [g_device newBufferWithBytesNoCopy:up_act length:hidden_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_ffn_down  = [g_device newBufferWithBytesNoCopy:ffn_down_act length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        id<MTLBuffer> buf_attn_norm = [g_device newBufferWithBytesNoCopy:(void*)attn_norm length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_ffn_norm  = [g_device newBufferWithBytesNoCopy:(void*)ffn_norm length:dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        // 1. RMSNorm on input x -> xnorm
        [enc setComputePipelineState:g_pipeline_rmsnorm];
        [enc setBuffer:buf_xnorm offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_attn_norm offset:0 atIndex:2];
        [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 2. Q, K, V Projections
        encode_gemv_buf(enc, get_pipeline(wq_type), buf_q, buf_xnorm, (__bridge id<MTLBuffer>)wq, dim, dim);
        encode_gemv_buf(enc, get_pipeline(wk_type), buf_k, buf_xnorm, (__bridge id<MTLBuffer>)wk, kv_dim, dim);
        encode_gemv_buf(enc, get_pipeline(wv_type), buf_v, buf_xnorm, (__bridge id<MTLBuffer>)wv, kv_dim, dim);

        // 3. RoPE
        [enc setComputePipelineState:g_pipeline_rope];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:buf_k offset:0 atIndex:1];
        [enc setBytes:(void*)&pos length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:(void*)&num_heads length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:(void*)&num_kv_heads length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:(void*)&head_dim length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:(void*)&rope_theta length:sizeof(float) atIndex:6];
        uint32_t total_rope_threads = (num_heads > num_kv_heads ? num_heads : num_kv_heads) * (head_dim / 2);
        [enc dispatchThreadgroups:MTLSizeMake((total_rope_threads + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 4. KVWrite to GPU resident cache
        [enc setComputePipelineState:g_pipeline_kv_write];
        [enc setBuffer:g_k_cache offset:0 atIndex:0];
        [enc setBuffer:g_v_cache offset:0 atIndex:1];
        [enc setBuffer:buf_k offset:0 atIndex:2];
        [enc setBuffer:buf_v offset:0 atIndex:3];
        [enc setBytes:(void*)&layer_idx length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:(void*)&slot length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:(void*)&max_seq length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:(void*)&kv_dim length:sizeof(uint32_t) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((kv_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 5. FlashAttention (GQA)
        size_t layer_kv_offset = (size_t)layer_idx * max_seq * kv_dim * sizeof(float);
        [enc setComputePipelineState:g_pipeline_attn];
        [enc setBuffer:buf_attn_out offset:0 atIndex:0];
        [enc setBuffer:buf_q offset:0 atIndex:1];
        [enc setBuffer:g_k_cache offset:layer_kv_offset atIndex:2];
        [enc setBuffer:g_v_cache offset:layer_kv_offset atIndex:3];
        [enc setBytes:(void*)&num_heads length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:(void*)&num_kv_heads length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:(void*)&head_dim length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:(void*)&active_context length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:(void*)&attn_scale length:sizeof(float) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(num_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 6. WO Projection
        encode_gemv_buf(enc, get_pipeline(wo_type), buf_attn_proj, buf_attn_out, (__bridge id<MTLBuffer>)wo, dim, dim);

        // 7. AddResidual (x += attn_proj)
        [enc setComputePipelineState:g_pipeline_residual];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_attn_proj offset:0 atIndex:1];
        [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 8. FFN RMSNorm (x -> xnorm)
        [enc setComputePipelineState:g_pipeline_rmsnorm];
        [enc setBuffer:buf_xnorm offset:0 atIndex:0];
        [enc setBuffer:buf_x offset:0 atIndex:1];
        [enc setBuffer:buf_ffn_norm offset:0 atIndex:2];
        [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:(void*)&norm_eps length:sizeof(float) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 9. FFN Gate & Up Projections
        encode_gemv_buf(enc, get_pipeline(ffn_gate_type), buf_ffn_gate, buf_xnorm, (__bridge id<MTLBuffer>)ffn_gate, hidden_dim, dim);
        encode_gemv_buf(enc, get_pipeline(ffn_up_type), buf_ffn_up, buf_xnorm, (__bridge id<MTLBuffer>)ffn_up, hidden_dim, dim);

        // 10. SwiGLU (gate = silu(gate) * up)
        [enc setComputePipelineState:g_pipeline_swiglu];
        [enc setBuffer:buf_ffn_gate offset:0 atIndex:0];
        [enc setBuffer:buf_ffn_up offset:0 atIndex:1];
        [enc setBytes:(void*)&hidden_dim length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((hidden_dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 11. FFN Down Projection
        encode_gemv_buf(enc, get_pipeline(ffn_down_type), buf_ffn_down, buf_ffn_gate, (__bridge id<MTLBuffer>)ffn_down, dim, hidden_dim);

        // 12. AddResidual (x += ffn_down)
        [enc setComputePipelineState:g_pipeline_residual];
        [enc setBuffer:buf_x offset:0 atIndex:0];
        [enc setBuffer:buf_ffn_down offset:0 atIndex:1];
        [enc setBytes:(void*)&dim length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_conv1d_batch(float* out, const float* in, float* state, const float* conv_weight,
                       uint32_t kernel_size, uint32_t channels, uint32_t batch_size) {
    if (!metal_is_available() || !g_pipeline_conv1d_batch) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_out = [g_device newBufferWithBytesNoCopy:out length:batch_size * channels * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_in  = [g_device newBufferWithBytesNoCopy:(void*)in length:batch_size * channels * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_st  = state ? [g_device newBufferWithBytesNoCopy:state length:(kernel_size - 1) * channels * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil] : nil;
        id<MTLBuffer> buf_w   = [g_device newBufferWithBytesNoCopy:(void*)conv_weight length:channels * kernel_size * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_out || !buf_in || !buf_w) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_conv1d_batch];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_in offset:0 atIndex:1];
        [enc setBuffer:buf_st offset:0 atIndex:2];
        [enc setBuffer:buf_w offset:0 atIndex:3];
        [enc setBytes:&kernel_size length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&channels length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:6];

        MTLSize tgs = MTLSizeMake((channels + 63) / 64, 1, 1);
        MTLSize tpg = MTLSizeMake(64, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_ssm_recurrence_batch(
    float* ssm_out, const float* conv_out, const float* ssm_alpha, const float* ssm_beta,
    const float* dt_bias, const float* ssm_a, const float* ssm_norm_w, const float* ssm_gate,
    float* ssm_state, uint32_t ssm_inner, uint32_t ssm_state_size, uint32_t ssm_groups,
    uint32_t ssm_rank, float eps, uint32_t batch_size, uint32_t ssm_channels) {
    if (!metal_is_available() || !g_pipeline_ssm_batch) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_out   = [g_device newBufferWithBytesNoCopy:ssm_out length:batch_size * ssm_inner * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_conv  = [g_device newBufferWithBytesNoCopy:(void*)conv_out length:batch_size * ssm_channels * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_alpha = [g_device newBufferWithBytesNoCopy:(void*)ssm_alpha length:batch_size * ssm_rank * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_beta  = ssm_beta ? [g_device newBufferWithBytesNoCopy:(void*)ssm_beta length:batch_size * ssm_rank * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil] : nil;
        id<MTLBuffer> buf_dt    = dt_bias ? [g_device newBufferWithBytesNoCopy:(void*)dt_bias length:ssm_rank * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil] : nil;
        id<MTLBuffer> buf_a     = ssm_a ? [g_device newBufferWithBytesNoCopy:(void*)ssm_a length:ssm_rank * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil] : nil;
        id<MTLBuffer> buf_norm  = ssm_norm_w ? [g_device newBufferWithBytesNoCopy:(void*)ssm_norm_w length:ssm_state_size * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil] : nil;
        id<MTLBuffer> buf_gate  = [g_device newBufferWithBytesNoCopy:(void*)ssm_gate length:batch_size * ssm_inner * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_st    = [g_device newBufferWithBytesNoCopy:ssm_state length:ssm_rank * ssm_state_size * ssm_state_size * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_out || !buf_conv || !buf_alpha || !buf_gate || !buf_st) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_ssm_batch];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_conv offset:0 atIndex:1];
        [enc setBuffer:buf_alpha offset:0 atIndex:2];
        [enc setBuffer:buf_beta offset:0 atIndex:3];
        [enc setBuffer:buf_dt offset:0 atIndex:4];
        [enc setBuffer:buf_a offset:0 atIndex:5];
        [enc setBuffer:buf_norm offset:0 atIndex:6];
        [enc setBuffer:buf_gate offset:0 atIndex:7];
        [enc setBuffer:buf_st offset:0 atIndex:8];
        [enc setBytes:&ssm_inner length:sizeof(uint32_t) atIndex:9];
        [enc setBytes:&ssm_state_size length:sizeof(uint32_t) atIndex:10];
        [enc setBytes:&ssm_groups length:sizeof(uint32_t) atIndex:11];
        [enc setBytes:&ssm_rank length:sizeof(uint32_t) atIndex:12];
        [enc setBytes:&eps length:sizeof(float) atIndex:13];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:14];
        [enc setBytes:&ssm_channels length:sizeof(uint32_t) atIndex:15];

        MTLSize tgs = MTLSizeMake(ssm_rank, 1, 1);
        MTLSize tpg = MTLSizeMake(ssm_state_size * 4u, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_attention_gqa_batch(
    float* attn_out, const float* q, const float* k_cache, const float* v_cache,
    uint32_t num_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t start_pos, uint32_t max_seq, float attn_scale, uint32_t batch_size) {
    if (!metal_is_available() || !g_pipeline_attention_gqa_batch) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_out = [g_device newBufferWithBytesNoCopy:attn_out length:batch_size * num_heads * head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_q   = [g_device newBufferWithBytesNoCopy:(void*)q length:batch_size * num_heads * head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_kc  = [g_device newBufferWithBytesNoCopy:(void*)k_cache length:max_seq * num_kv_heads * head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_vc  = [g_device newBufferWithBytesNoCopy:(void*)v_cache length:max_seq * num_kv_heads * head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_out || !buf_q || !buf_kc || !buf_vc) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_attention_gqa_batch];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_q offset:0 atIndex:1];
        [enc setBuffer:buf_kc offset:0 atIndex:2];
        [enc setBuffer:buf_vc offset:0 atIndex:3];
        [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&start_pos length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:&max_seq length:sizeof(uint32_t) atIndex:8];
        [enc setBytes:&attn_scale length:sizeof(float) atIndex:9];

        MTLSize tgs = MTLSizeMake(num_heads, batch_size, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_kv_write_batch(
    float* k_cache, float* v_cache, const float* k, const float* v,
    uint32_t start_pos, uint32_t max_seq, uint32_t kv_dim, uint32_t batch_size) {
    if (!metal_is_available() || !g_pipeline_kv_write_batch) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_kc = [g_device newBufferWithBytesNoCopy:k_cache length:max_seq * kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_vc = [g_device newBufferWithBytesNoCopy:v_cache length:max_seq * kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_k  = [g_device newBufferWithBytesNoCopy:(void*)k length:batch_size * kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_v  = [g_device newBufferWithBytesNoCopy:(void*)v length:batch_size * kv_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_kc || !buf_vc || !buf_k || !buf_v) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_kv_write_batch];
        [enc setBuffer:buf_kc offset:0 atIndex:0];
        [enc setBuffer:buf_vc offset:0 atIndex:1];
        [enc setBuffer:buf_k offset:0 atIndex:2];
        [enc setBuffer:buf_v offset:0 atIndex:3];
        [enc setBytes:&start_pos length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&max_seq length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&kv_dim length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:7];

        uint32_t total_elems = batch_size * kv_dim;
        MTLSize tgs = MTLSizeMake((total_elems + 31) / 32, 1, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_qwen35_split_q_gate_batch(
    float* q_out, float* gate_out, const float* q_gate_in, uint32_t num_tokens) {
    if (!metal_is_available() || !g_pipeline_split_q_gate_batch) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_q    = [g_device newBufferWithBytesNoCopy:q_out length:num_tokens * 6144 * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_gate = [g_device newBufferWithBytesNoCopy:gate_out length:num_tokens * 6144 * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_in   = [g_device newBufferWithBytesNoCopy:(void*)q_gate_in length:num_tokens * 12288 * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_q || !buf_gate || !buf_in) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_split_q_gate_batch];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:buf_gate offset:0 atIndex:1];
        [enc setBuffer:buf_in offset:0 atIndex:2];
        [enc setBytes:&num_tokens length:sizeof(uint32_t) atIndex:3];

        uint32_t total_elems = num_tokens * 6144;
        MTLSize tgs = MTLSizeMake((total_elems + 255) / 256, 1, 1);
        MTLSize tpg = MTLSizeMake(256, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_rope_norm_batch(
    float* q, float* k, const float* q_norm_w, const float* k_norm_w,
    uint32_t start_pos, uint32_t num_heads, uint32_t num_kv_heads,
    uint32_t head_dim, uint32_t rope_dim, float theta, float eps, uint32_t batch_size) {
    if (!metal_is_available() || !g_pipeline_rope_norm_batch) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_q  = [g_device newBufferWithBytesNoCopy:q length:batch_size * num_heads * head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_k  = [g_device newBufferWithBytesNoCopy:k length:batch_size * num_kv_heads * head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_qw = [g_device newBufferWithBytesNoCopy:(void*)q_norm_w length:head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_kw = [g_device newBufferWithBytesNoCopy:(void*)k_norm_w length:head_dim * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_q || !buf_k || !buf_qw || !buf_kw) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_rope_norm_batch];
        [enc setBuffer:buf_q offset:0 atIndex:0];
        [enc setBuffer:buf_k offset:0 atIndex:1];
        [enc setBuffer:buf_qw offset:0 atIndex:2];
        [enc setBuffer:buf_kw offset:0 atIndex:3];
        [enc setBytes:&start_pos length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&num_heads length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&num_kv_heads length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:&rope_dim length:sizeof(uint32_t) atIndex:8];
        [enc setBytes:&theta length:sizeof(float) atIndex:9];
        [enc setBytes:&eps length:sizeof(float) atIndex:10];
        [enc setBytes:&batch_size length:sizeof(uint32_t) atIndex:11];

        uint32_t max_heads = (num_heads > num_kv_heads) ? num_heads : num_kv_heads;
        MTLSize tgs = MTLSizeMake(max_heads, batch_size, 1);
        MTLSize tpg = MTLSizeMake(32, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

int metal_qwen35_attn_gate(float* attn_out, const float* gate, uint32_t total_elements) {
    if (!metal_is_available() || !g_pipeline_qwen35_attn_gate) return -1;

    @autoreleasepool {
        id<MTLBuffer> buf_out  = [g_device newBufferWithBytesNoCopy:attn_out length:total_elements * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> buf_gate = [g_device newBufferWithBytesNoCopy:(void*)gate length:total_elements * sizeof(float) options:MTLResourceStorageModeShared deallocator:nil];

        if (!buf_out || !buf_gate) return -2;

        bool is_batched = (g_batch_encoder != nil);
        id<MTLCommandBuffer> cmd = is_batched ? g_batch_cmd : [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = is_batched ? g_batch_encoder : [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_pipeline_qwen35_attn_gate];
        [enc setBuffer:buf_out offset:0 atIndex:0];
        [enc setBuffer:buf_gate offset:0 atIndex:1];
        [enc setBytes:&total_elements length:sizeof(uint32_t) atIndex:2];

        MTLSize tgs = MTLSizeMake((total_elements + 255) / 256, 1, 1);
        MTLSize tpg = MTLSizeMake(256, 1, 1);
        [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tpg];

        if (!is_batched) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
    return 0;
}

