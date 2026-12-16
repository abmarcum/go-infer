//go:build darwin && cgo

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include <string.h>
#include "qwen4_metal.h"

static id<MTLDevice>       q4_device = nil;
static id<MTLCommandQueue> q4_queue  = nil;

static id<MTLComputePipelineState> p_q4_gemv_mxfp8          = nil;
static id<MTLComputePipelineState> p_q4_gemv_bf16           = nil;
static id<MTLComputePipelineState> p_q4_tile_embed          = nil;
static id<MTLComputePipelineState> p_q4_grouped_rmsnorm     = nil;
static id<MTLComputePipelineState> p_q4_silu_scale          = nil;
static id<MTLComputePipelineState> p_q4_hc_combine          = nil;
static id<MTLComputePipelineState> p_q4_hc_inject           = nil;
static id<MTLComputePipelineState> p_q4_ple_gate            = nil;
static id<MTLComputePipelineState> p_q4_ple_conv_add        = nil;
static id<MTLComputePipelineState> p_q4_lin_conv_silu       = nil;
static id<MTLComputePipelineState> p_q4_lin_norm_qk         = nil;
static id<MTLComputePipelineState> p_q4_lin_delta_step      = nil;
static id<MTLComputePipelineState> p_q4_full_attn_prep      = nil;
static id<MTLComputePipelineState> p_q4_qsa_update_block    = nil;
static id<MTLComputePipelineState> p_q4_qsa_select_blocks   = nil;
static id<MTLComputePipelineState> p_q4_full_attn_gqa_gate  = nil;
static id<MTLComputePipelineState> p_q4_moe_topk_softmax    = nil;
static id<MTLComputePipelineState> p_q4_moe_gate_up_nvfp4   = nil;
static id<MTLComputePipelineState> p_q4_moe_down_nvfp4      = nil;
static id<MTLComputePipelineState> p_q4_shared_gate_up_mxfp8 = nil;
static id<MTLComputePipelineState> p_q4_shared_add_inject   = nil;
static id<MTLComputePipelineState> p_q4_argmax_stage1       = nil;
static id<MTLComputePipelineState> p_q4_argmax_stage2       = nil;

// Batched prefill pipelines
static id<MTLComputePipelineState> p_q4_gemm_mxfp8           = nil;
static id<MTLComputePipelineState> p_q4_gemm_bf16            = nil;
static id<MTLComputePipelineState> p_q4_tile_embed_batch     = nil;
static id<MTLComputePipelineState> p_q4_grouped_rmsnorm_b    = nil;
static id<MTLComputePipelineState> p_q4_hc_combine_batch     = nil;
static id<MTLComputePipelineState> p_q4_hc_inject_batch      = nil;
static id<MTLComputePipelineState> p_q4_ple_gate_batch       = nil;
static id<MTLComputePipelineState> p_q4_ple_conv_add_batch   = nil;
static id<MTLComputePipelineState> p_q4_lin_conv_silu_batch  = nil;
static id<MTLComputePipelineState> p_q4_lin_norm_qk_batch    = nil;
static id<MTLComputePipelineState> p_q4_lin_delta_batch      = nil;
static id<MTLComputePipelineState> p_q4_full_attn_prep_batch = nil;
static id<MTLComputePipelineState> p_q4_qsa_update_batch     = nil;
static id<MTLComputePipelineState> p_q4_full_attn_gqa_batch  = nil;
static id<MTLComputePipelineState> p_q4_moe_topk_batch       = nil;
static id<MTLComputePipelineState> p_q4_moe_group_experts    = nil;
static id<MTLComputePipelineState> p_q4_moe_gate_up_batch    = nil;
static id<MTLComputePipelineState> p_q4_moe_down_batch       = nil;
static id<MTLComputePipelineState> p_q4_moe_gate_up_grouped  = nil;
static id<MTLComputePipelineState> p_q4_moe_down_grouped     = nil;
static id<MTLComputePipelineState> p_q4_shared_gu_batch      = nil;
static id<MTLComputePipelineState> p_q4_shared_add_inj_batch = nil;
static id<MTLComputePipelineState> p_q4_moe_red_sh_inj_batch = nil;

// Persistent GPU activation & state buffers
static id<MTLBuffer> g4_h              = nil; // [hc_count * dim]
static id<MTLBuffer> g4_hc_normed      = nil; // [hc_count * dim]
static id<MTLBuffer> g4_hc_down        = nil; // [hc_lowrank]
static id<MTLBuffer> g4_hc_up          = nil; // [hc_count * dim]
static id<MTLBuffer> g4_hc_inject      = nil; // [hc_count]
static id<MTLBuffer> g4_x              = nil; // [dim]
static id<MTLBuffer> g4_block_out      = nil; // [dim]
static id<MTLBuffer> g4_logits         = nil; // [vocab_size]
static id<MTLBuffer> g4_ple_emb        = nil; // [dim]
static id<MTLBuffer> g4_ple_key        = nil; // [hc_count * dim]
static id<MTLBuffer> g4_ple_val        = nil; // [dim]
static id<MTLBuffer> g4_ple_query      = nil; // [hc_count * dim]
static id<MTLBuffer> g4_ple_gated      = nil; // [hc_count * dim]
static id<MTLBuffer> g4_ple_conv_in    = nil; // [hc_count * dim]
static id<MTLBuffer> g4_ple_conv_state = nil; // [ple_state_len * hc_count * dim]
static uint32_t      g4_ple_conv_head  = 0;
static uint32_t      g4_ple_state_len  = 9;

// Linear attention scratch & state
static id<MTLBuffer> g4_qkv            = nil; // [conv_dim]
static id<MTLBuffer> g4_conv_out       = nil; // [conv_dim]
static id<MTLBuffer> g4_z              = nil; // [val_dim]
static id<MTLBuffer> g4_a              = nil; // [lin_nv]
static id<MTLBuffer> g4_b              = nil; // [lin_nv]
static id<MTLBuffer> g4_ssm_y          = nil; // [val_dim]
static id<MTLBuffer> g4_lin_conv_state = nil; // [num_lin * (k-1) * conv_dim]
static id<MTLBuffer> g4_lin_ssm_state  = nil; // [num_lin * lin_nv * lin_dv * lin_dk]
static uint32_t*     g4_lin_conv_heads = NULL;
static uint32_t      g4_num_lin_layers = 0;

// Full attention + QSA scratch & state
static id<MTLBuffer> g4_qgate          = nil; // [n_heads * head_dim * 2]
static id<MTLBuffer> g4_q              = nil; // [n_heads * head_dim]
static id<MTLBuffer> g4_gate           = nil; // [n_heads * head_dim]
static id<MTLBuffer> g4_k              = nil; // [kv_dim]
static id<MTLBuffer> g4_v              = nil; // [kv_dim]
static id<MTLBuffer> g4_attn_out       = nil; // [n_heads * head_dim]
static id<MTLBuffer> g4_k_cache        = nil; // [num_full * max_seq * kv_dim]
static id<MTLBuffer> g4_v_cache        = nil; // [num_full * max_seq * kv_dim]
static id<MTLBuffer> g4_idx_qk         = nil; // [(idx_n_heads + 1) * idx_head_dim]
static id<MTLBuffer> g4_idx_raw_k      = nil; // [num_full * max_seq * idx_head_dim]
static id<MTLBuffer> g4_idx_block_k    = nil; // [num_full * max_blocks * idx_head_dim]
static id<MTLBuffer> g4_idx_sel_pos    = nil; // [idx_budget + idx_compress]
static id<MTLBuffer> g4_idx_sel_count  = nil; // [1] uint32

// Sparse MoE scratch
static id<MTLBuffer> g4_router         = nil; // [num_experts]
static id<MTLBuffer> g4_top_idx        = nil; // [top_k] uint32
static id<MTLBuffer> g4_top_w          = nil; // [top_k] float
static id<MTLBuffer> g4_moe_act        = nil; // [top_k * moe_inter]
static id<MTLBuffer> g4_sh_gate        = nil; // [shared_inter]
static id<MTLBuffer> g4_sh_up          = nil; // [shared_inter]
static id<MTLBuffer> g4_sh_out         = nil; // [dim]

// GPU argmax scratch
static id<MTLBuffer> g4_argmax_val     = nil; // [1024] float
static id<MTLBuffer> g4_argmax_idx     = nil; // [1024] uint32
static id<MTLBuffer> g4_out_token      = nil; // [1] uint32

// Batched prefill scratch (lazily allocated for B_MAX = 32)
static uint32_t      g4b_cap           = 0;
static id<MTLBuffer> g4b_h             = nil;
static id<MTLBuffer> g4b_hc_normed     = nil;
static id<MTLBuffer> g4b_hc_down       = nil;
static id<MTLBuffer> g4b_hc_up         = nil;
static id<MTLBuffer> g4b_hc_inject     = nil;
static id<MTLBuffer> g4b_x             = nil;
static id<MTLBuffer> g4b_block_out     = nil;
static id<MTLBuffer> g4b_exp_offsets   = nil;
static id<MTLBuffer> g4b_exp_counts    = nil;
static id<MTLBuffer> g4b_exp_pairs     = nil;
static id<MTLBuffer> g4b_moe_down_slots = nil;
static id<MTLBuffer> g4b_ple_emb       = nil;
static id<MTLBuffer> g4b_ple_key       = nil;
static id<MTLBuffer> g4b_ple_val       = nil;
static id<MTLBuffer> g4b_ple_query     = nil;
static id<MTLBuffer> g4b_ple_gated     = nil;
static id<MTLBuffer> g4b_ple_conv_in   = nil;
static id<MTLBuffer> g4b_qkv           = nil;
static id<MTLBuffer> g4b_conv_out      = nil;
static id<MTLBuffer> g4b_z             = nil;
static id<MTLBuffer> g4b_a             = nil;
static id<MTLBuffer> g4b_b             = nil;
static id<MTLBuffer> g4b_ssm_y         = nil;
static id<MTLBuffer> g4b_qgate         = nil;
static id<MTLBuffer> g4b_q             = nil;
static id<MTLBuffer> g4b_gate          = nil;
static id<MTLBuffer> g4b_k             = nil;
static id<MTLBuffer> g4b_v             = nil;
static id<MTLBuffer> g4b_attn_out      = nil;
static id<MTLBuffer> g4b_idx_qk        = nil;
static id<MTLBuffer> g4b_router        = nil;
static id<MTLBuffer> g4b_top_idx       = nil;
static id<MTLBuffer> g4b_top_w         = nil;
static id<MTLBuffer> g4b_moe_act       = nil;
static id<MTLBuffer> g4b_sh_gate       = nil;
static id<MTLBuffer> g4b_sh_out        = nil;

static NSString* const kQwen4MetalSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float FP4_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant float FP8_E4M3_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

inline float fp8_e4m3_to_float(uchar b) {
    return FP8_E4M3_LUT[b];
}

inline float e8m0_to_float(uchar s) {
    return (s == 0u) ? as_type<float>(0x00400000u) : ((s == 255u) ? 0.0f : as_type<float>(uint(s) << 23));
}

inline float bf16_to_float(ushort u) {
    return as_type<float>(uint(u) << 16);
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

// 1. MXFP8 GEMV: y[rows] = W[rows, cols] @ x[cols] (optional fused silu(y * silu_scale))
//    4 simdgroups (128 threads) per TG, 2 rows per simdgroup = 8 rows per TG.
//    64-bit uint2 loads (8 FP8 weights + 2x float4 x per lane), covering 8 groups (256 elements) per iteration!
kernel void q4_gemv_mxfp8(
    device const uint2* w          [[buffer(0)]],
    device const uchar* scales     [[buffer(1)]],
    device const float* x          [[buffer(2)]],
    device float*       y          [[buffer(3)]],
    constant uint&      rows       [[buffer(4)]],
    constant uint&      cols       [[buffer(5)]],
    constant float&     silu_scale [[buffer(6)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + simd_id) * 2u;
    if (row0 >= rows) return;
    bool has1 = (row0 + 1u) < rows;

    uint cols8    = cols >> 3;
    uint n_groups = cols >> 5;
    device const uint2* w0 = w + (ulong)row0 * cols8;
    device const uint2* w1 = has1 ? (w0 + cols8) : w0;
    device const uchar* s0 = scales + (ulong)row0 * n_groups;
    device const uchar* s1 = has1 ? (s0 + n_groups) : s0;
    device const float4* x4 = (device const float4*)x;

    uint sub_g = lane >> 2; // 0..7 (8 MXFP8 groups per iteration)
    uint v_off = lane & 3u; // 0..3 (4 uint2s = 32 bytes per MXFP8 group)

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g0 = 0; g0 < n_groups; g0 += 8u) {
        uint g = g0 + sub_g;
        if (g < n_groups) {
            uint idx8 = (g << 2) + v_off;
            float4 xa = x4[idx8 << 1];
            float4 xb = x4[(idx8 << 1) + 1u];

            uint2 wp0 = w0[idx8];
            float sc0 = e8m0_to_float(s0[g]);
            acc0 += (xa.x * FP8_E4M3_LUT[wp0.x & 0xFFu]
                   + xa.y * FP8_E4M3_LUT[(wp0.x >> 8) & 0xFFu]
                   + xa.z * FP8_E4M3_LUT[(wp0.x >> 16) & 0xFFu]
                   + xa.w * FP8_E4M3_LUT[wp0.x >> 24]
                   + xb.x * FP8_E4M3_LUT[wp0.y & 0xFFu]
                   + xb.y * FP8_E4M3_LUT[(wp0.y >> 8) & 0xFFu]
                   + xb.z * FP8_E4M3_LUT[(wp0.y >> 16) & 0xFFu]
                   + xb.w * FP8_E4M3_LUT[wp0.y >> 24]) * sc0;

            uint2 wp1 = w1[idx8];
            float sc1 = e8m0_to_float(s1[g]);
            acc1 += (xa.x * FP8_E4M3_LUT[wp1.x & 0xFFu]
                   + xa.y * FP8_E4M3_LUT[(wp1.x >> 8) & 0xFFu]
                   + xa.z * FP8_E4M3_LUT[(wp1.x >> 16) & 0xFFu]
                   + xa.w * FP8_E4M3_LUT[wp1.x >> 24]
                   + xb.x * FP8_E4M3_LUT[wp1.y & 0xFFu]
                   + xb.y * FP8_E4M3_LUT[(wp1.y >> 8) & 0xFFu]
                   + xb.z * FP8_E4M3_LUT[(wp1.y >> 16) & 0xFFu]
                   + xb.w * FP8_E4M3_LUT[wp1.y >> 24]) * sc1;
        }
    }
    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    if (lane == 0) {
        if (silu_scale != 0.0f) {
            sum0 = silu_f(sum0 * silu_scale);
            sum1 = silu_f(sum1 * silu_scale);
        }
        y[row0] = sum0;
        if (has1) y[row0 + 1u] = sum1;
    }
}

// 2. BF16 GEMV: y[rows] = W_bf16[rows, cols] @ x[cols]
//    2 rows per simdgroup (8 rows per TG), 64-bit uint2 loads (4 BF16s per load), branchless row 1.
kernel void q4_gemv_bf16(
    device const uint2* w    [[buffer(0)]],
    device const float* x    [[buffer(1)]],
    device float*       y    [[buffer(2)]],
    constant uint&      rows [[buffer(3)]],
    constant uint&      cols [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint simd_id             [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + simd_id) * 2u;
    if (row0 >= rows) return;
    bool has1 = (row0 + 1u) < rows;

    uint cols4 = cols >> 2;
    device const uint2*  w0 = w + (ulong)row0 * cols4;
    device const uint2*  w1 = has1 ? (w0 + cols4) : w0;
    device const float4* x4 = (device const float4*)x;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint k4 = lane; k4 < cols4; k4 += 32u) {
        float4 xv = x4[k4];
        uint2 p0 = w0[k4];
        acc0 += xv.x * as_type<float>((p0.x & 0xFFFFu) << 16)
              + xv.y * as_type<float>(p0.x & 0xFFFF0000u)
              + xv.z * as_type<float>((p0.y & 0xFFFFu) << 16)
              + xv.w * as_type<float>(p0.y & 0xFFFF0000u);
        uint2 p1 = w1[k4];
        acc1 += xv.x * as_type<float>((p1.x & 0xFFFFu) << 16)
              + xv.y * as_type<float>(p1.x & 0xFFFF0000u)
              + xv.z * as_type<float>((p1.y & 0xFFFFu) << 16)
              + xv.w * as_type<float>(p1.y & 0xFFFF0000u);
    }
    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    if (lane == 0) {
        y[row0] = sum0;
        if (has1) y[row0 + 1u] = sum1;
    }
}

// 3. Tile input embedding [dim] into h [hc_count * dim]
kernel void q4_tile_embed(
    device const float* emb      [[buffer(0)]],
    device float*       h        [[buffer(1)]],
    constant uint&      dim      [[buffer(2)]],
    constant uint&      hc_count [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint total = dim * hc_count;
    if (gid >= total) return;
    h[gid] = emb[gid % dim];
}

// 4. Grouped RMSNorm: each threadgroup normalizes one stream of size group_size
kernel void q4_grouped_rmsnorm(
    device const float* src        [[buffer(0)]],
    device const float* weight     [[buffer(1)]],
    device float*       dst        [[buffer(2)]],
    constant uint&      group_size [[buffer(3)]],
    constant float&     eps        [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tpg                       [[threads_per_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint off = tgid * group_size;
    float ss = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) {
        float v = src[off + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = tpg >> 5;
    float total_ss = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_ss += sh[s];
    float inv = rsqrt(total_ss / float(group_size) + eps);

    for (uint i = tid; i < group_size; i += tpg) {
        dst[off + i] = src[off + i] * inv * weight[off + i];
    }
}

// 5. SiLU(x * scale) in-place (used for GatedResidual down_mix / hc_count)
kernel void q4_silu_scale(
    device float*   x     [[buffer(0)]],
    constant uint&  n     [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    uint gid              [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    x[gid] = silu_f(x[gid] * scale);
}

// 6. GatedResidual combine: x[j] = mean_c(sigmoid(up[c*d+j]) * normed[c*d+j])
//    and optionally inject[c] = 2 * sigmoid(inject[c] / hc_count)
kernel void q4_hc_combine(
    device const float* normed   [[buffer(0)]],
    device const float* up       [[buffer(1)]],
    device float*       x        [[buffer(2)]],
    device float*       inject   [[buffer(3)]],
    constant uint&      dim      [[buffer(4)]],
    constant uint&      hc_count [[buffer(5)]],
    constant uint&      do_inj   [[buffer(6)]],
    uint gid                     [[thread_position_in_grid]]
) {
    float inv_hc = 1.0f / float(hc_count);
    if (gid < dim) {
        float sum = 0.0f;
        for (uint c = 0; c < hc_count; c++) {
            uint idx = c * dim + gid;
            sum += sigmoid_f(up[idx]) * normed[idx];
        }
        x[gid] = sum * inv_hc;
    }
    if (do_inj != 0u && gid < hc_count) {
        inject[gid] = 2.0f * sigmoid_f(inject[gid] * inv_hc);
    }
}

// 7. HyperConnection residual injection: h[c*d+j] += block_out[j] * inject[c]
kernel void q4_hc_inject(
    device float*       h         [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* inject    [[buffer(2)]],
    constant uint&      dim       [[buffer(3)]],
    constant uint&      hc_count  [[buffer(4)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint total = dim * hc_count;
    if (gid >= total) return;
    uint c = gid / dim;
    uint j = gid - c * dim;
    h[gid] += block_out[j] * inject[c];
}

// 8. PLE per-stream gate: computes gated[c, j] = sigmoid(sign(dot)*sqrt(max(|dot|,1e-6))) * val[j]
//    4 threadgroups (one per stream c), 256 threads each.
kernel void q4_ple_gate(
    device const float* key   [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device const float* val   [[buffer(2)]],
    device float*       gated [[buffer(3)]],
    constant uint&      dim   [[buffer(4)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tpg                  [[threads_per_threadgroup]],
    uint simd_id              [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint off = tgid * dim;
    float dot = 0.0f;
    for (uint j = tid; j < dim; j += tpg) {
        dot += key[off + j] * query[off + j];
    }
    dot = simd_sum(dot);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = tpg >> 5;
    float total_dot = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_dot += sh[s];
    total_dot *= rsqrt(float(dim));

    float g = 0.0f;
    if (total_dot > 0.0f) {
        g = sqrt(max(total_dot, 1e-6f));
    } else if (total_dot < 0.0f) {
        g = -sqrt(max(-total_dot, 1e-6f));
    }
    float sg = sigmoid_f(g);
    for (uint j = tid; j < dim; j += tpg) {
        gated[off + j] = sg * val[j];
    }
}

// 9. PLE dilated depthwise conv1d + residual add to h
kernel void q4_ple_conv_add(
    device float*       h          [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device float*       conv_state [[buffer(3)]],
    device const float* conv_w     [[buffer(4)]],
    constant uint&      hc_dim     [[buffer(5)]],
    constant uint&      state_len  [[buffer(6)]],
    constant uint&      dilation   [[buffer(7)]],
    constant uint&      head       [[buffer(8)]],
    uint ch                        [[thread_position_in_grid]]
) {
    if (ch >= hc_dim) return;
    uint i0 = ((head + 0u) % state_len) * hc_dim + ch;
    uint i1 = ((head + dilation) % state_len) * hc_dim + ch;
    uint i2 = ((head + 2u * dilation) % state_len) * hc_dim + ch;
    device const float* w = conv_w + ch * 4u;
    float cin = conv_in[ch];
    float acc = w[0] * conv_state[i0] + w[1] * conv_state[i1] + w[2] * conv_state[i2] + w[3] * cin;
    h[ch] += gated[ch] + silu_f(acc);
    conv_state[i0] = cin;
}

// 10. LinearAttn depthwise conv1d (kernel=4, state_len=3) + SiLU
kernel void q4_lin_conv_silu(
    device const float* qkv        [[buffer(0)]],
    device float*       conv_state [[buffer(1)]],
    device const float* conv_w     [[buffer(2)]],
    device float*       conv_out   [[buffer(3)]],
    constant uint&      conv_dim   [[buffer(4)]],
    constant uint&      k_state    [[buffer(5)]],
    constant uint&      head       [[buffer(6)]],
    uint ch                        [[thread_position_in_grid]]
) {
    if (ch >= conv_dim) return;
    uint i0 = ((head + 0u) % k_state) * conv_dim + ch;
    uint i1 = ((head + 1u) % k_state) * conv_dim + ch;
    uint i2 = ((head + 2u) % k_state) * conv_dim + ch;
    device const float* w = conv_w + ch * 4u;
    float x = qkv[ch];
    float acc = w[0] * conv_state[i0] + w[1] * conv_state[i1] + w[2] * conv_state[i2] + w[3] * x;
    conv_out[ch] = silu_f(acc);
    conv_state[i0] = x;
}

// 11. LinearAttn L2-normalize Q (with dK^-0.5 scale) and K
//     Grid: n_k threadgroups, 128 threads each (1 per dK=128)
kernel void q4_lin_norm_qk(
    device float* conv_out [[buffer(0)]],
    constant uint& key_dim [[buffer(1)]],
    constant uint& dk      [[buffer(2)]],
    uint hk                [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint simd_id           [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (tid >= dk) return;
    uint q_idx = hk * dk + tid;
    uint k_idx = key_dim + q_idx;
    float qv = conv_out[q_idx];
    float kv = conv_out[k_idx];

    float sq = simd_sum(qv * qv);
    float sk = simd_sum(kv * kv);
    threadgroup float sh_q[8];
    threadgroup float sh_k[8];
    if (lane == 0) { sh_q[simd_id] = sq; sh_k[simd_id] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = dk >> 5;
    float tq = 0.0f, tk = 0.0f;
    for (uint s = 0; s < n_sg; s++) { tq += sh_q[s]; tk += sh_k[s]; }
    conv_out[q_idx] = qv * rsqrt(tq + 1e-6f) * rsqrt(float(dk));
    conv_out[k_idx] = kv * rsqrt(tk + 1e-6f);
}

// 12. LinearAttn Gated Delta Rule step + RMSNormGated
//     Grid: n_v (32) threadgroups, d_v (128) threads each (1 thread per state row r).
kernel void q4_lin_delta_step(
    device const float* conv_out   [[buffer(0)]],
    device const float* z          [[buffer(1)]],
    device const float* a          [[buffer(2)]],
    device const float* b          [[buffer(3)]],
    device const float* a_log      [[buffer(4)]],
    device const float* dt_bias    [[buffer(5)]],
    device const float* norm_w     [[buffer(6)]],
    device float*       ssm_state  [[buffer(7)]],
    device float*       y_out      [[buffer(8)]],
    constant uint&      key_dim    [[buffer(9)]],
    constant uint&      dk         [[buffer(10)]],
    constant uint&      dv         [[buffer(11)]],
    constant uint&      repeat_fac [[buffer(12)]],
    constant float&     eps        [[buffer(13)]],
    constant uint&      gate_sigm  [[buffer(14)]],
    uint hv                        [[threadgroup_position_in_grid]],
    uint r                         [[thread_index_in_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (r >= dv) return;
    uint hk = hv / repeat_fac;
    device const float* qh = conv_out + hk * dk;
    device const float* kh = conv_out + key_dim + hk * dk;
    float vr = conv_out[2u * key_dim + hv * dv + r];

    float sp = softplus_f(a[hv] + dt_bias[hv]);
    float decay = exp(-exp(a_log[hv]) * sp);
    float beta = sigmoid_f(b[hv]);

    device float4* row4 = (device float4*)(ssm_state + ((ulong)hv * dv + r) * dk);
    threadgroup float4 sh_q4[32];
    threadgroup float4 sh_k4[32];
    uint dk4 = dk >> 2;
    if (r < dk4) {
        sh_q4[r] = ((device const float4*)qh)[r];
        sh_k4[r] = ((device const float4*)kh)[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 kv_mem4 = float4(0.0f);
    for (uint c = 0; c < dk4; c++) {
        float4 v = row4[c] * decay;
        row4[c] = v;
        kv_mem4 += v * sh_k4[c];
    }
    float kv_mem = kv_mem4.x + kv_mem4.y + kv_mem4.z + kv_mem4.w;
    float delta = (vr - kv_mem) * beta;
    float4 y_val4 = float4(0.0f);
    for (uint c = 0; c < dk4; c++) {
        float4 v = row4[c] + delta * sh_k4[c];
        row4[c] = v;
        y_val4 += v * sh_q4[c];
    }
    float y_val = y_val4.x + y_val4.y + y_val4.z + y_val4.w;

    // RMSNormGated across dv=128
    float ss = simd_sum(y_val * y_val);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = dv >> 5;
    float total_ss = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_ss += sh[s];
    float inv = rsqrt(total_ss / float(dv) + eps);
    float zv = z[hv * dv + r];
    float g = (gate_sigm != 0u) ? sigmoid_f(zv) : silu_f(zv);
    y_out[hv * dv + r] = (y_val * inv * norm_w[r]) * g;
}

// 13. FullAttn prep: split q_gate -> q & gate, apply q_norm/k_norm + partial RoPE, write KV cache.
//     Grid: (n_heads + n_kv_heads) threadgroups, head_dim (256) threads per TG.
kernel void q4_full_attn_prep(
    device const float* q_gate   [[buffer(0)]],
    device const float* k_in     [[buffer(1)]],
    device const float* v_in     [[buffer(2)]],
    device const float* q_norm   [[buffer(3)]],
    device const float* k_norm   [[buffer(4)]],
    device const float* rope_cos [[buffer(5)]],
    device const float* rope_sin [[buffer(6)]],
    device float*       q_out    [[buffer(7)]],
    device float*       gate_out [[buffer(8)]],
    device float*       k_cache  [[buffer(9)]],
    device float*       v_cache  [[buffer(10)]],
    constant uint&      n_heads  [[buffer(11)]],
    constant uint&      n_kv     [[buffer(12)]],
    constant uint&      head_dim [[buffer(13)]],
    constant uint&      rot_dim  [[buffer(14)]],
    constant uint&      pos      [[buffer(15)]],
    constant float&     eps      [[buffer(16)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (tid >= head_dim) return;
    threadgroup float sh_vec[256];
    threadgroup float sh_ss[8];

    bool is_q = (tgid < n_heads);
    uint h = is_q ? tgid : (tgid - n_heads);

    float val;
    if (is_q) {
        val = q_gate[h * 2u * head_dim + tid];
        gate_out[h * head_dim + tid] = q_gate[h * 2u * head_dim + head_dim + tid];
    } else {
        val = k_in[h * head_dim + tid];
        uint kv_dim = n_kv * head_dim;
        v_cache[(ulong)pos * kv_dim + h * head_dim + tid] = v_in[h * head_dim + tid];
    }

    float ss = simd_sum(val * val);
    if (lane == 0) sh_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = head_dim >> 5;
    float total_ss = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_ss += sh_ss[s];
    float inv = rsqrt(total_ss / float(head_dim) + eps);
    float nw = is_q ? q_norm[tid] : k_norm[tid];
    sh_vec[tid] = val * inv * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh_vec[tid];
    uint half_rot = rot_dim >> 1;
    if (tid < rot_dim) {
        uint base = pos * half_rot;
        if (tid < half_rot) {
            float c = rope_cos[base + tid];
            float s = rope_sin[base + tid];
            out_v = sh_vec[tid] * c - sh_vec[tid + half_rot] * s;
        } else {
            uint i = tid - half_rot;
            float c = rope_cos[base + i];
            float s = rope_sin[base + i];
            out_v = sh_vec[i] * s + sh_vec[tid] * c;
        }
    }

    if (is_q) {
        q_out[h * head_dim + tid] = out_v;
    } else {
        uint kv_dim = n_kv * head_dim;
        k_cache[(ulong)pos * kv_dim + h * head_dim + tid] = out_v;
    }
}

// 14. QSA Indexer cache update: write raw_k[pos], and every compress_ratio tokens pool+norm+RoPE block_k
//     Grid: 1 threadgroup, idx_head_dim (128) threads.
kernel void q4_qsa_update_block(
    device const float* idx_qk      [[buffer(0)]],
    device const float* idx_k_norm  [[buffer(1)]],
    device const float* rope_cos    [[buffer(2)]],
    device const float* rope_sin    [[buffer(3)]],
    device float*       idx_raw_k   [[buffer(4)]],
    device float*       idx_block_k [[buffer(5)]],
    constant uint&      idx_n_heads [[buffer(6)]],
    constant uint&      idx_d       [[buffer(7)]],
    constant uint&      rot_dim     [[buffer(8)]],
    constant uint&      compress_r  [[buffer(9)]],
    constant uint&      pos         [[buffer(10)]],
    constant float&     eps         [[buffer(11)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (tid >= idx_d) return;
    float rk = idx_qk[idx_n_heads * idx_d + tid];
    idx_raw_k[(ulong)pos * idx_d + tid] = rk;
    threadgroup_barrier(mem_flags::mem_device);

    if (((pos + 1u) % compress_r) != 0u) return;

    uint blk = pos / compress_r;
    float sum = 0.0f;
    for (uint t = blk * compress_r; t < (blk + 1u) * compress_r; t++) {
        sum += idx_raw_k[(ulong)t * idx_d + tid];
    }
    float pooled = sum / float(compress_r);

    float ss = simd_sum(pooled * pooled);
    threadgroup float sh_ss[8];
    threadgroup float sh_v[128];
    if (lane == 0) sh_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = idx_d >> 5;
    float total_ss = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_ss += sh_ss[s];
    sh_v[tid] = pooled * rsqrt(total_ss / float(idx_d) + eps) * idx_k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh_v[tid];
    uint half_rot = rot_dim >> 1;
    if (tid < rot_dim) {
        uint base = (blk * compress_r) * half_rot;
        if (tid < half_rot) {
            float c = rope_cos[base + tid];
            float s = rope_sin[base + tid];
            out_v = sh_v[tid] * c - sh_v[tid + half_rot] * s;
        } else {
            uint i = tid - half_rot;
            float c = rope_cos[base + i];
            float s = rope_sin[base + i];
            out_v = sh_v[i] * s + sh_v[tid] * c;
        }
    }
    idx_block_k[(ulong)blk * idx_d + tid] = out_v;
}

// 15. QSA sparse block selection (only dispatched when kv_len > idx_budget)
//     Grid: 1 threadgroup, 256 threads.
kernel void q4_qsa_select_blocks(
    device const float* idx_qk      [[buffer(0)]],
    device const float* idx_q_norm  [[buffer(1)]],
    device const float* rope_cos    [[buffer(2)]],
    device const float* rope_sin    [[buffer(3)]],
    device const float* idx_block_k [[buffer(4)]],
    device uint*        sel_pos     [[buffer(5)]],
    device uint*        sel_count   [[buffer(6)]],
    constant uint&      idx_n_heads [[buffer(7)]],
    constant uint&      idx_d       [[buffer(8)]],
    constant uint&      rot_dim     [[buffer(9)]],
    constant uint&      compress_r  [[buffer(10)]],
    constant uint&      budget      [[buffer(11)]],
    constant uint&      pos         [[buffer(12)]],
    constant float&     eps         [[buffer(13)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    // Normalize & RoPE idx_q [4, 128] in threadgroup memory
    threadgroup float q_sh[512];
    threadgroup float scores[2048];
    threadgroup uchar picked[2048];

    uint half_rot = rot_dim >> 1;
    uint kv_len = pos + 1u;
    uint n_complete = kv_len / compress_r;

    if (tid < idx_n_heads) {
        device const float* src = idx_qk + tid * idx_d;
        float ss = 0.0f;
        for (uint j = 0; j < idx_d; j++) {
            float v = src[j];
            ss += v * v;
        }
        float inv = rsqrt(ss / float(idx_d) + eps);
        for (uint j = 0; j < idx_d; j++) {
            q_sh[tid * idx_d + j] = src[j] * inv * idx_q_norm[j];
        }
        uint base = pos * half_rot;
        for (uint j = 0; j < half_rot; j++) {
            float x0 = q_sh[tid * idx_d + j];
            float x1 = q_sh[tid * idx_d + j + half_rot];
            float c = rope_cos[base + j];
            float s = rope_sin[base + j];
            q_sh[tid * idx_d + j] = x0 * c - x1 * s;
            q_sh[tid * idx_d + j + half_rot] = x0 * s + x1 * c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sqrt_d = rsqrt(float(idx_d));
    for (uint b = tid; b < n_complete; b += 256u) {
        device const float* kb = idx_block_k + (ulong)b * idx_d;
        float sc = 0.0f;
        for (uint h = 0; h < idx_n_heads; h++) {
            float dot = 0.0f;
            for (uint j = 0; j < idx_d; j++) {
                dot += q_sh[h * idx_d + j] * kb[j];
            }
            if (dot > 0.0f) sc += dot;
        }
        scores[b] = sc * inv_sqrt_d;
        picked[b] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint block_topk = min(budget / compress_r, n_complete);
        uint out_n = 0;
        for (uint k = 0; k < block_topk; k++) {
            uint best_b = 0;
            float best_s = -1e38f;
            for (uint b = 0; b < n_complete; b++) {
                if (!picked[b] && scores[b] > best_s) {
                    best_s = scores[b];
                    best_b = b;
                }
            }
            picked[best_b] = 1;
            for (uint off = 0; off < compress_r; off++) {
                sel_pos[out_n++] = best_b * compress_r + off;
            }
        }
        for (uint t = n_complete * compress_r; t < kv_len; t++) {
            sel_pos[out_n++] = t;
        }
        sel_count[0] = out_n;
    }
}

// 16. FullAttn online FlashAttention GQA + sigmoid output gate
//     Grid: n_heads (16) threadgroups, head_dim (256) threads per TG.
kernel void q4_full_attn_gqa_gate(
    device const float* q         [[buffer(0)]],
    device const float* gate      [[buffer(1)]],
    device const float* k_cache   [[buffer(2)]],
    device const float* v_cache   [[buffer(3)]],
    device const uint*  sel_pos   [[buffer(4)]],
    device const uint*  sel_count [[buffer(5)]],
    device float*       out       [[buffer(6)]],
    constant uint&      n_kv      [[buffer(7)]],
    constant uint&      kv_mul    [[buffer(8)]],
    constant uint&      head_dim  [[buffer(9)]],
    constant uint&      kv_len    [[buffer(10)]],
    constant uint&      use_sel   [[buffer(11)]],
    constant float&     scale     [[buffer(12)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (tid >= head_dim) return;
    uint kvh = h / kv_mul;
    uint kv_dim = n_kv * head_dim;
    float qv = q[h * head_dim + tid];
    uint count = (use_sel != 0u) ? sel_count[0] : kv_len;

    float m_val = -1e38f;
    float l_val = 0.0f;
    float acc = 0.0f;
    threadgroup float sh_sg[8];
    uint n_sg = head_dim >> 5;

    for (uint i = 0; i < count; i++) {
        uint t = (use_sel != 0u) ? sel_pos[i] : i;
        ulong base = (ulong)t * kv_dim + kvh * head_dim;
        float prod = qv * k_cache[base + tid];
        float sg_s = simd_sum(prod);
        if (lane == 0) sh_sg[simd_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = 0.0f;
        for (uint s = 0; s < n_sg; s++) dot += sh_sg[s];
        dot *= scale;

        float new_max = max(m_val, dot);
        float exp_old = exp(m_val - new_max);
        float exp_new = exp(dot - new_max);
        acc = acc * exp_old + exp_new * v_cache[base + tid];
        l_val = l_val * exp_old + exp_new;
        m_val = new_max;
    }

    float g = sigmoid_f(gate[h * head_dim + tid]);
    out[h * head_dim + tid] = (acc / l_val) * g;
}

// 17. Sparse MoE Top-K selection & renormalized softmax (1 threadgroup, 1 thread: 256 experts takes <2us)
kernel void q4_moe_topk_softmax(
    device const float* logits      [[buffer(0)]],
    device uint*        top_idx     [[buffer(1)]],
    device float*       top_w       [[buffer(2)]],
    constant uint&      num_experts [[buffer(3)]],
    constant uint&      top_k       [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (tid != 0) return;
    uint  idx[16];
    float val[16];
    for (uint i = 0; i < top_k; i++) {
        idx[i] = 0;
        val[i] = -1e38f;
    }
    for (uint e = 0; e < num_experts; e++) {
        float v = logits[e];
        if (v > val[top_k - 1u]) {
            uint p = top_k - 1u;
            while (p > 0 && v > val[p - 1u]) {
                val[p] = val[p - 1u];
                idx[p] = idx[p - 1u];
                p--;
            }
            val[p] = v;
            idx[p] = e;
        }
    }
    float m = val[0];
    float sum_e = 0.0f;
    for (uint i = 0; i < top_k; i++) {
        val[i] = exp(val[i] - m);
        sum_e += val[i];
    }
    float inv = 1.0f / sum_e;
    for (uint i = 0; i < top_k; i++) {
        top_idx[i] = idx[i];
        top_w[i] = val[i] * inv;
    }
}

// 18. Fused MoE Gate+Up+SiLU NVFP4 across all top_k active experts in ONE dispatch!
//     Grid: ((moe_inter + 3)/4, top_k, 1), 128 threads (4 simdgroups) per TG.
//     2 lanes per 16-element NVFP4 group -> each lane loads 1x uint (8 FP4 nibbles) + 2x float4 x!
//     32 lanes cover 16 groups = 256 elements per loop iteration (only 8 iterations for cols=2048!).
kernel void q4_moe_gate_up_nvfp4(
    device const uint*  w_all     [[buffer(0)]],
    device const uchar* s_all     [[buffer(1)]],
    device const float* gs_all    [[buffer(2)]],
    device const float* x         [[buffer(3)]],
    device const uint*  top_idx   [[buffer(4)]],
    device float*       act_out   [[buffer(5)]],
    constant uint&      moe_inter [[buffer(6)]],
    constant uint&      cols      [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    if (row >= moe_inter) return;
    uint slot = tgid.y;
    uint exp_idx = top_idx[slot];

    uint row_u32  = cols >> 3;
    uint n_groups = cols >> 4;
    ulong exp_w_off = (ulong)exp_idx * (2u * moe_inter) * row_u32;
    ulong exp_s_off = (ulong)exp_idx * (2u * moe_inter) * n_groups;

    device const uint*  wg = w_all + exp_w_off + (ulong)row * row_u32;
    device const uint*  wu = w_all + exp_w_off + (ulong)(moe_inter + row) * row_u32;
    device const uchar* sg = s_all + exp_s_off + (ulong)row * n_groups;
    device const uchar* su = s_all + exp_s_off + (ulong)(moe_inter + row) * n_groups;
    device const float4* x4 = (device const float4*)x;
    float gs = gs_all[exp_idx];

    uint sub_g = lane >> 1; // 0..15 (16 groups per iter)
    uint half_g = lane & 1u; // 0 or 1 (first 8 or second 8 elements of group)
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g0 = 0; g0 < n_groups; g0 += 16u) {
        uint g = g0 + sub_g;
        if (g < n_groups) {
            uint u_idx = (g << 1) + half_g;
            float4 xa = x4[u_idx << 1];
            float4 xb = x4[(u_idx << 1) + 1u];

            uint pg = wg[u_idx];
            float sc_g = FP8_E4M3_LUT[sg[g]] * gs;
            acc_g += (xa.x * FP4_LUT[pg & 0xFu]
                    + xa.y * FP4_LUT[(pg >> 4) & 0xFu]
                    + xa.z * FP4_LUT[(pg >> 8) & 0xFu]
                    + xa.w * FP4_LUT[(pg >> 12) & 0xFu]
                    + xb.x * FP4_LUT[(pg >> 16) & 0xFu]
                    + xb.y * FP4_LUT[(pg >> 20) & 0xFu]
                    + xb.z * FP4_LUT[(pg >> 24) & 0xFu]
                    + xb.w * FP4_LUT[pg >> 28]) * sc_g;

            uint pu = wu[u_idx];
            float sc_u = FP8_E4M3_LUT[su[g]] * gs;
            acc_u += (xa.x * FP4_LUT[pu & 0xFu]
                    + xa.y * FP4_LUT[(pu >> 4) & 0xFu]
                    + xa.z * FP4_LUT[(pu >> 8) & 0xFu]
                    + xa.w * FP4_LUT[(pu >> 12) & 0xFu]
                    + xb.x * FP4_LUT[(pu >> 16) & 0xFu]
                    + xb.y * FP4_LUT[(pu >> 20) & 0xFu]
                    + xb.z * FP4_LUT[(pu >> 24) & 0xFu]
                    + xb.w * FP4_LUT[pu >> 28]) * sc_u;
        }
    }
    float gsum = simd_sum(acc_g);
    float usum = simd_sum(acc_u);
    if (lane == 0) {
        act_out[slot * moe_inter + row] = silu_f(gsum) * usum;
    }
}

// 19. Fused MoE Down + Weighted Sum across all top_k active experts in ONE dispatch!
//     Grid: ((dim + 7)/8, 1, 1), 128 threads (4 simdgroups), 2 rows per simdgroup = 8 rows/TG.
//     2 lanes per 16-element NVFP4 group -> only 2 loop iterations per expert for moe_inter=512!
kernel void q4_moe_down_nvfp4(
    device const uint*  w_all     [[buffer(0)]],
    device const uchar* s_all     [[buffer(1)]],
    device const float* gs_all    [[buffer(2)]],
    device const float* act_all   [[buffer(3)]],
    device const uint*  top_idx   [[buffer(4)]],
    device const float* top_w     [[buffer(5)]],
    device float*       out       [[buffer(6)]],
    constant uint&      dim       [[buffer(7)]],
    constant uint&      moe_inter [[buffer(8)]],
    constant uint&      top_k     [[buffer(9)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + simd_id) * 2u;
    if (row0 >= dim) return;
    bool has1 = (row0 + 1u) < dim;

    uint row_u32  = moe_inter >> 3;
    uint n_groups = moe_inter >> 4;
    uint sub_g  = lane >> 1;
    uint half_g = lane & 1u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint slot = 0; slot < top_k; slot++) {
        uint exp_idx = top_idx[slot];
        float wt = top_w[slot];
        float gs_wt = gs_all[exp_idx] * wt;
        device const uint*  w0 = w_all + ((ulong)exp_idx * dim + row0) * row_u32;
        device const uint*  w1 = has1 ? (w0 + row_u32) : w0;
        device const uchar* s0 = s_all + ((ulong)exp_idx * dim + row0) * n_groups;
        device const uchar* s1 = has1 ? (s0 + n_groups) : s0;
        device const float4* a4 = (device const float4*)(act_all + slot * moe_inter);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint g0 = 0; g0 < n_groups; g0 += 16u) {
            uint g = g0 + sub_g;
            if (g < n_groups) {
                uint u_idx = (g << 1) + half_g;
                float4 aa = a4[u_idx << 1];
                float4 ab = a4[(u_idx << 1) + 1u];

                uint p0 = w0[u_idx];
                float sc0 = FP8_E4M3_LUT[s0[g]] * gs_wt;
                acc0 += (aa.x * FP4_LUT[p0 & 0xFu]
                       + aa.y * FP4_LUT[(p0 >> 4) & 0xFu]
                       + aa.z * FP4_LUT[(p0 >> 8) & 0xFu]
                       + aa.w * FP4_LUT[(p0 >> 12) & 0xFu]
                       + ab.x * FP4_LUT[(p0 >> 16) & 0xFu]
                       + ab.y * FP4_LUT[(p0 >> 20) & 0xFu]
                       + ab.z * FP4_LUT[(p0 >> 24) & 0xFu]
                       + ab.w * FP4_LUT[p0 >> 28]) * sc0;

                uint p1 = w1[u_idx];
                float sc1 = FP8_E4M3_LUT[s1[g]] * gs_wt;
                acc1 += (aa.x * FP4_LUT[p1 & 0xFu]
                       + aa.y * FP4_LUT[(p1 >> 4) & 0xFu]
                       + aa.z * FP4_LUT[(p1 >> 8) & 0xFu]
                       + aa.w * FP4_LUT[(p1 >> 12) & 0xFu]
                       + ab.x * FP4_LUT[(p1 >> 16) & 0xFu]
                       + ab.y * FP4_LUT[(p1 >> 20) & 0xFu]
                       + ab.z * FP4_LUT[(p1 >> 24) & 0xFu]
                       + ab.w * FP4_LUT[p1 >> 28]) * sc1;
            }
        }
        total0 += acc0;
        total1 += acc1;
    }
    float sum0 = simd_sum(total0);
    float sum1 = simd_sum(total1);
    if (lane == 0) {
        out[row0] = sum0;
        if (has1) out[row0 + 1u] = sum1;
    }
}

// 20. Fused Shared Expert Gate+Up+SiLU MXFP8 (64-bit uint2 loads, 8 groups = 256 elems/iter)
kernel void q4_shared_gate_up_mxfp8(
    device const uint2* wg      [[buffer(0)]],
    device const uchar* sg      [[buffer(1)]],
    device const uint2* wu      [[buffer(2)]],
    device const uchar* su      [[buffer(3)]],
    device const float* x       [[buffer(4)]],
    device float*       act_out [[buffer(5)]],
    constant uint&      rows    [[buffer(6)]],
    constant uint&      cols    [[buffer(7)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + simd_id;
    if (row >= rows) return;

    uint cols8    = cols >> 3;
    uint n_groups = cols >> 5;
    device const uint2* wg_r = wg + (ulong)row * cols8;
    device const uint2* wu_r = wu + (ulong)row * cols8;
    device const uchar* sg_r = sg + (ulong)row * n_groups;
    device const uchar* su_r = su + (ulong)row * n_groups;
    device const float4* x4  = (device const float4*)x;

    uint sub_g = lane >> 2;
    uint v_off = lane & 3u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g0 = 0; g0 < n_groups; g0 += 8u) {
        uint g = g0 + sub_g;
        if (g < n_groups) {
            uint idx8 = (g << 2) + v_off;
            float4 xa = x4[idx8 << 1];
            float4 xb = x4[(idx8 << 1) + 1u];

            uint2 pg = wg_r[idx8];
            float scg = e8m0_to_float(sg_r[g]);
            acc_g += (xa.x * FP8_E4M3_LUT[pg.x & 0xFFu]
                    + xa.y * FP8_E4M3_LUT[(pg.x >> 8) & 0xFFu]
                    + xa.z * FP8_E4M3_LUT[(pg.x >> 16) & 0xFFu]
                    + xa.w * FP8_E4M3_LUT[pg.x >> 24]
                    + xb.x * FP8_E4M3_LUT[pg.y & 0xFFu]
                    + xb.y * FP8_E4M3_LUT[(pg.y >> 8) & 0xFFu]
                    + xb.z * FP8_E4M3_LUT[(pg.y >> 16) & 0xFFu]
                    + xb.w * FP8_E4M3_LUT[pg.y >> 24]) * scg;

            uint2 pu = wu_r[idx8];
            float scu = e8m0_to_float(su_r[g]);
            acc_u += (xa.x * FP8_E4M3_LUT[pu.x & 0xFFu]
                    + xa.y * FP8_E4M3_LUT[(pu.x >> 8) & 0xFFu]
                    + xa.z * FP8_E4M3_LUT[(pu.x >> 16) & 0xFFu]
                    + xa.w * FP8_E4M3_LUT[pu.x >> 24]
                    + xb.x * FP8_E4M3_LUT[pu.y & 0xFFu]
                    + xb.y * FP8_E4M3_LUT[(pu.y >> 8) & 0xFFu]
                    + xb.z * FP8_E4M3_LUT[(pu.y >> 16) & 0xFFu]
                    + xb.w * FP8_E4M3_LUT[pu.y >> 24]) * scu;
        }
    }
    float gsum = simd_sum(acc_g);
    float usum = simd_sum(acc_u);
    if (lane == 0) {
        act_out[row] = silu_f(gsum) * usum;
    }
}

// 21. Fused Shared Expert Gated Add + HyperConnection Inject:
//     h[c*dim + j] += (block_out[j] + sigmoid(dot(sh_gate_w, x)) * sh_out[j]) * inject[c]
//     1 threadgroup, 256 threads.
kernel void q4_shared_add_inject(
    device float*       h         [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* sh_out    [[buffer(2)]],
    device const float* sh_gate_w [[buffer(3)]],
    device const float* x         [[buffer(4)]],
    device const float* inject    [[buffer(5)]],
    constant uint&      dim       [[buffer(6)]],
    constant uint&      hc_count  [[buffer(7)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tpg                      [[threads_per_threadgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    float dot = 0.0f;
    for (uint j = tid; j < dim; j += tpg) {
        dot += sh_gate_w[j] * x[j];
    }
    dot = simd_sum(dot);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tpg >> 5;
    float total_dot = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_dot += sh[s];
    float sc = sigmoid_f(total_dot);

    for (uint j = tid; j < dim; j += tpg) {
        float val = block_out[j] + sc * sh_out[j];
        for (uint c = 0; c < hc_count; c++) {
            h[c * dim + j] += val * inject[c];
        }
    }
}

// 22. Two-stage GPU argmax over vocab_size logits
kernel void q4_argmax_stage1(
    device const float* logits   [[buffer(0)]],
    device float*       part_val [[buffer(1)]],
    device uint*        part_idx [[buffer(2)]],
    constant uint&      vocab    [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint n_tgs                   [[threadgroups_per_grid]]
) {
    float best_v = -1e38f;
    uint  best_i = 0;
    uint stride = n_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < vocab; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float sv[256];
    threadgroup uint  si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0; off >>= 1) {
        if (tid < off && sv[tid + off] > sv[tid]) {
            sv[tid] = sv[tid + off];
            si[tid] = si[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        part_val[tgid] = sv[0];
        part_idx[tgid] = si[0];
    }
}

kernel void q4_argmax_stage2(
    device const float* part_val [[buffer(0)]],
    device const uint*  part_idx [[buffer(1)]],
    device uint*        out_tok  [[buffer(2)]],
    constant uint&      count    [[buffer(3)]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    float best_v = -1e38f;
    uint  best_i = 0;
    for (uint i = tid; i < count; i += 256u) {
        float v = part_val[i];
        if (v > best_v) {
            best_v = v;
            best_i = part_idx[i];
        }
    }
    threadgroup float sv[256];
    threadgroup uint  si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0; off >>= 1) {
        if (tid < off && sv[tid + off] > sv[tid]) {
            sv[tid] = sv[tid + off];
            si[tid] = si[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_tok[0] = si[0];
    }
}

// =========================================================================
// BATCHED PREFILL KERNELS (up to 8 tokens register-tiled per weight read)
// =========================================================================

// B1. Batched MXFP8 GEMM: Y[B, rows] = X[B, cols] @ W[rows, cols]^T (64-bit uint2 loads, 8-token tiled)
//     Grid: ((rows + 3)/4, (B + 7)/8, 1), 128 threads (4 simdgroups, 1 row/simdgroup).
kernel void q4_gemm_mxfp8(
    device const uint2* w          [[buffer(0)]],
    device const uchar* scales     [[buffer(1)]],
    device const float* x          [[buffer(2)]],
    device float*       y          [[buffer(3)]],
    constant uint&      rows       [[buffer(4)]],
    constant uint&      cols       [[buffer(5)]],
    constant uint&      B          [[buffer(6)]],
    constant float&     silu_scale [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    if (row >= rows) return;
    uint t0 = tgid.y * 8u;
    if (t0 >= B) return;
    uint tn = min(8u, B - t0);

    uint cols4    = cols >> 2;
    uint cols8    = cols >> 3;
    uint n_groups = cols >> 5;
    device const uint2*  w_row = w + (ulong)row * cols8;
    device const uchar*  s_row = scales + (ulong)row * n_groups;
    device const float4* x4    = (device const float4*)x;

    uint sub_g = lane >> 2;
    uint v_off = lane & 3u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint g0 = 0; g0 < n_groups; g0 += 8u) {
        uint g = g0 + sub_g;
        if (g < n_groups) {
            uint idx8 = (g << 2) + v_off;
            uint idx4a = idx8 << 1;
            uint2 wp = w_row[idx8];
            float sc = e8m0_to_float(s_row[g]);
            float4 wfa = float4(
                FP8_E4M3_LUT[wp.x & 0xFFu],
                FP8_E4M3_LUT[(wp.x >> 8) & 0xFFu],
                FP8_E4M3_LUT[(wp.x >> 16) & 0xFFu],
                FP8_E4M3_LUT[wp.x >> 24]
            ) * sc;
            float4 wfb = float4(
                FP8_E4M3_LUT[wp.y & 0xFFu],
                FP8_E4M3_LUT[(wp.y >> 8) & 0xFFu],
                FP8_E4M3_LUT[(wp.y >> 16) & 0xFFu],
                FP8_E4M3_LUT[wp.y >> 24]
            ) * sc;
            for (uint ti = 0; ti < tn; ti++) {
                ulong xbase = (ulong)(t0 + ti) * cols4 + idx4a;
                acc[ti] += dot(x4[xbase], wfa) + dot(x4[xbase + 1u], wfb);
            }
        }
    }
    for (uint ti = 0; ti < tn; ti++) {
        float s = simd_sum(acc[ti]);
        if (lane == 0) {
            if (silu_scale != 0.0f) s = silu_f(s * silu_scale);
            y[(ulong)(t0 + ti) * rows + row] = s;
        }
    }
}

// B2. Batched BF16 GEMM: Y[B, rows] = X[B, cols] @ W[rows, cols]^T (8-token register-tiled)
kernel void q4_gemm_bf16(
    device const uint2* w    [[buffer(0)]],
    device const float* x    [[buffer(1)]],
    device float*       y    [[buffer(2)]],
    constant uint&      rows [[buffer(3)]],
    constant uint&      cols [[buffer(4)]],
    constant uint&      B    [[buffer(5)]],
    constant uint&      y_stride [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint simd_id             [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    if (row >= rows) return;
    uint t0 = tgid.y * 8u;
    if (t0 >= B) return;
    uint tn = min(8u, B - t0);

    uint cols4 = cols >> 2;
    device const uint2*  w_row = w + (ulong)row * cols4;
    device const float4* x4    = (device const float4*)x;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint k4 = lane; k4 < cols4; k4 += 32u) {
        uint2 p = w_row[k4];
        float4 wf = float4(
            as_type<float>((p.x & 0xFFFFu) << 16),
            as_type<float>(p.x & 0xFFFF0000u),
            as_type<float>((p.y & 0xFFFFu) << 16),
            as_type<float>(p.y & 0xFFFF0000u)
        );
        for (uint ti = 0; ti < tn; ti++) {
            float4 xv = x4[(ulong)(t0 + ti) * cols4 + k4];
            acc[ti] += dot(xv, wf);
        }
    }
    for (uint ti = 0; ti < tn; ti++) {
        float s = simd_sum(acc[ti]);
        if (lane == 0) {
            y[(ulong)(t0 + ti) * y_stride + row] = s;
        }
    }
}

// B3. Tile B embeddings [B, dim] -> [B, hc_count * dim]
kernel void q4_tile_embed_batch(
    device const float* embs     [[buffer(0)]],
    device float*       h        [[buffer(1)]],
    constant uint&      dim      [[buffer(2)]],
    constant uint&      hc_count [[buffer(3)]],
    constant uint&      B        [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint idx = gid.x;
    uint t   = gid.y;
    uint hc_dim = dim * hc_count;
    if (idx >= hc_dim || t >= B) return;
    h[(ulong)t * hc_dim + idx] = embs[(ulong)t * dim + (idx % dim)];
}

// B4. Batched Grouped RMSNorm: Grid (hc_count, B, 1), 256 threads
kernel void q4_grouped_rmsnorm_batch(
    device const float* src        [[buffer(0)]],
    device const float* weight     [[buffer(1)]],
    device float*       dst        [[buffer(2)]],
    constant uint&      group_size [[buffer(3)]],
    constant uint&      hc_count   [[buffer(4)]],
    constant float&     eps        [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint2 tpg2                     [[threads_per_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint tpg = tpg2.x;
    uint c = tgid.x;
    uint t = tgid.y;
    ulong w_off = (ulong)c * group_size;
    ulong x_off = ((ulong)t * hc_count + c) * group_size;

    float ss = 0.0f;
    for (uint i = tid; i < group_size; i += tpg) {
        float v = src[x_off + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tpg >> 5;
    float total_ss = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_ss += sh[s];
    float inv = rsqrt(total_ss / float(group_size) + eps);
    for (uint i = tid; i < group_size; i += tpg) {
        dst[x_off + i] = src[x_off + i] * inv * weight[w_off + i];
    }
}

// B5. Batched HC combine: Grid (((dim+255)/256), B, 1), 256 threads
kernel void q4_hc_combine_batch(
    device const float* normed   [[buffer(0)]],
    device const float* up       [[buffer(1)]],
    device float*       x        [[buffer(2)]],
    device float*       inject   [[buffer(3)]],
    constant uint&      dim      [[buffer(4)]],
    constant uint&      hc_count [[buffer(5)]],
    constant uint&      do_inj   [[buffer(6)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    uint hc_dim = dim * hc_count;
    float inv_hc = 1.0f / float(hc_count);
    if (j < dim) {
        float sum = 0.0f;
        ulong base = (ulong)t * hc_dim;
        for (uint c = 0; c < hc_count; c++) {
            ulong idx = base + c * dim + j;
            sum += sigmoid_f(up[idx]) * normed[idx];
        }
        x[(ulong)t * dim + j] = sum * inv_hc;
    }
    if (do_inj != 0u && j < hc_count) {
        ulong iidx = (ulong)t * hc_count + j;
        inject[iidx] = 2.0f * sigmoid_f(inject[iidx] * inv_hc);
    }
}

// B6. Batched HC inject: Grid (((hc_dim+255)/256), B, 1), 256 threads
kernel void q4_hc_inject_batch(
    device float*       h         [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* inject    [[buffer(2)]],
    constant uint&      dim       [[buffer(3)]],
    constant uint&      hc_count  [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint idx = gid.x;
    uint t   = gid.y;
    uint hc_dim = dim * hc_count;
    if (idx >= hc_dim) return;
    uint c = idx / dim;
    uint j = idx - c * dim;
    h[(ulong)t * hc_dim + idx] += block_out[(ulong)t * dim + j] * inject[(ulong)t * hc_count + c];
}

// B7. Batched PLE gate: Grid (hc_count, B, 1), 256 threads
kernel void q4_ple_gate_batch(
    device const float* key   [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device const float* val   [[buffer(2)]],
    device float*       gated [[buffer(3)]],
    constant uint&      dim   [[buffer(4)]],
    constant uint&      hc    [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint2 tpg2                [[threads_per_threadgroup]],
    uint simd_id              [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    uint tpg = tpg2.x;
    uint c = tgid.x;
    uint t = tgid.y;
    ulong off = ((ulong)t * hc + c) * dim;
    ulong voff = (ulong)t * dim;
    float dot = 0.0f;
    for (uint j = tid; j < dim; j += tpg) {
        dot += key[off + j] * query[off + j];
    }
    dot = simd_sum(dot);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tpg >> 5;
    float total_dot = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_dot += sh[s];
    total_dot *= rsqrt(float(dim));

    float g = 0.0f;
    if (total_dot > 0.0f) g = sqrt(max(total_dot, 1e-6f));
    else if (total_dot < 0.0f) g = -sqrt(max(-total_dot, 1e-6f));
    float sg = sigmoid_f(g);
    for (uint j = tid; j < dim; j += tpg) {
        gated[off + j] = sg * val[voff + j];
    }
}

// B8. Batched PLE dilated conv1d + add (sequential over B per channel)
kernel void q4_ple_conv_add_batch(
    device float*       h          [[buffer(0)]],
    device const float* gated      [[buffer(1)]],
    device const float* conv_in    [[buffer(2)]],
    device float*       conv_state [[buffer(3)]],
    device const float* conv_w     [[buffer(4)]],
    constant uint&      hc_dim     [[buffer(5)]],
    constant uint&      state_len  [[buffer(6)]],
    constant uint&      dilation   [[buffer(7)]],
    constant uint&      head0      [[buffer(8)]],
    constant uint&      B          [[buffer(9)]],
    uint ch                        [[thread_position_in_grid]]
) {
    if (ch >= hc_dim) return;
    device const float* w = conv_w + ch * 4u;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    uint head = head0;
    for (uint t = 0; t < B; t++) {
        uint i0 = ((head + 0u) % state_len) * hc_dim + ch;
        uint i1 = ((head + dilation) % state_len) * hc_dim + ch;
        uint i2 = ((head + 2u * dilation) % state_len) * hc_dim + ch;
        ulong off = (ulong)t * hc_dim + ch;
        float cin = conv_in[off];
        float acc = w0 * conv_state[i0] + w1 * conv_state[i1] + w2 * conv_state[i2] + w3 * cin;
        h[off] += gated[off] + silu_f(acc);
        conv_state[i0] = cin;
        head = (head + 1u) % state_len;
    }
}

// B9. Batched LinearAttn conv1d + SiLU (sequential over B per channel)
kernel void q4_lin_conv_silu_batch(
    device const float* qkv        [[buffer(0)]],
    device float*       conv_state [[buffer(1)]],
    device const float* conv_w     [[buffer(2)]],
    device float*       conv_out   [[buffer(3)]],
    constant uint&      conv_dim   [[buffer(4)]],
    constant uint&      k_state    [[buffer(5)]],
    constant uint&      head0      [[buffer(6)]],
    constant uint&      B          [[buffer(7)]],
    uint ch                        [[thread_position_in_grid]]
) {
    if (ch >= conv_dim) return;
    device const float* w = conv_w + ch * 4u;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    uint head = head0;
    for (uint t = 0; t < B; t++) {
        uint i0 = ((head + 0u) % k_state) * conv_dim + ch;
        uint i1 = ((head + 1u) % k_state) * conv_dim + ch;
        uint i2 = ((head + 2u) % k_state) * conv_dim + ch;
        ulong off = (ulong)t * conv_dim + ch;
        float x = qkv[off];
        float acc = w0 * conv_state[i0] + w1 * conv_state[i1] + w2 * conv_state[i2] + w3 * x;
        conv_out[off] = silu_f(acc);
        conv_state[i0] = x;
        head = (head + 1u) % k_state;
    }
}

// B10. Batched LinearAttn normalize_qk: Grid (lin_nk, B, 1), dk (128) threads
kernel void q4_lin_norm_qk_batch(
    device float*  conv_out [[buffer(0)]],
    constant uint& key_dim  [[buffer(1)]],
    constant uint& conv_dim [[buffer(2)]],
    constant uint& dk       [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint simd_id            [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    if (tid >= dk) return;
    uint hk = tgid.x;
    uint t  = tgid.y;
    ulong base = (ulong)t * conv_dim;
    ulong q_idx = base + hk * dk + tid;
    ulong k_idx = base + key_dim + hk * dk + tid;
    float qv = conv_out[q_idx];
    float kv = conv_out[k_idx];

    float sq = simd_sum(qv * qv);
    float sk = simd_sum(kv * kv);
    threadgroup float sh_q[8];
    threadgroup float sh_k[8];
    if (lane == 0) { sh_q[simd_id] = sq; sh_k[simd_id] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = dk >> 5;
    float tq = 0.0f, tk = 0.0f;
    for (uint s = 0; s < n_sg; s++) { tq += sh_q[s]; tk += sh_k[s]; }
    conv_out[q_idx] = qv * rsqrt(tq + 1e-6f) * rsqrt(float(dk));
    conv_out[k_idx] = kv * rsqrt(tk + 1e-6f);
}

// B11. Batched LinearAttn Gated Delta Rule: Grid (lin_nv=32, 1, 1), dv (128) threads.
//      Loops t = 0..B-1 keeping each thread's 128-float state row hot in registers/L1!
kernel void q4_lin_delta_batch(
    device const float* conv_out   [[buffer(0)]],
    device const float* z          [[buffer(1)]],
    device const float* a          [[buffer(2)]],
    device const float* b          [[buffer(3)]],
    device const float* a_log      [[buffer(4)]],
    device const float* dt_bias    [[buffer(5)]],
    device const float* norm_w     [[buffer(6)]],
    device float*       ssm_state  [[buffer(7)]],
    device float*       y_out      [[buffer(8)]],
    constant uint&      key_dim    [[buffer(9)]],
    constant uint&      conv_dim   [[buffer(10)]],
    constant uint&      val_dim    [[buffer(11)]],
    constant uint&      dk         [[buffer(12)]],
    constant uint&      dv         [[buffer(13)]],
    constant uint&      lin_nv     [[buffer(14)]],
    constant uint&      repeat_fac [[buffer(15)]],
    constant float&     eps        [[buffer(16)]],
    constant uint&      gate_sigm  [[buffer(17)]],
    constant uint&      B          [[buffer(18)]],
    uint hv                        [[threadgroup_position_in_grid]],
    uint r                         [[thread_index_in_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (r >= dv) return;
    uint hk = hv / repeat_fac;
    uint dk4 = dk >> 2;
    float exp_alog = exp(a_log[hv]);
    float dtb = dt_bias[hv];
    float nw = norm_w[r];

    // Load 128-float state row into registers once for the entire B-token batch!
    device float4* row4 = (device float4*)(ssm_state + ((ulong)hv * dv + r) * dk);
    float4 st[32];
    for (uint c = 0; c < dk4; c++) st[c] = row4[c];

    threadgroup float4 sh_q4[32];
    threadgroup float4 sh_k4[32];
    threadgroup float sh_ss[8];
    uint n_sg = dv >> 5;

    for (uint t = 0; t < B; t++) {
        ulong cbase = (ulong)t * conv_dim;
        device const float4* qh4 = (device const float4*)(conv_out + cbase + hk * dk);
        device const float4* kh4 = (device const float4*)(conv_out + cbase + key_dim + hk * dk);
        if (r < dk4) {
            sh_q4[r] = qh4[r];
            sh_k4[r] = kh4[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vr = conv_out[cbase + 2u * key_dim + hv * dv + r];
        float sp = softplus_f(a[(ulong)t * lin_nv + hv] + dtb);
        float decay = exp(-exp_alog * sp);
        float beta = sigmoid_f(b[(ulong)t * lin_nv + hv]);

        float4 kv_mem4 = float4(0.0f);
        for (uint c = 0; c < dk4; c++) {
            st[c] *= decay;
            kv_mem4 += st[c] * sh_k4[c];
        }
        float kv_mem = kv_mem4.x + kv_mem4.y + kv_mem4.z + kv_mem4.w;
        float delta = (vr - kv_mem) * beta;

        float4 y_val4 = float4(0.0f);
        for (uint c = 0; c < dk4; c++) {
            st[c] += delta * sh_k4[c];
            y_val4 += st[c] * sh_q4[c];
        }
        float y_val = y_val4.x + y_val4.y + y_val4.z + y_val4.w;

        float ss = simd_sum(y_val * y_val);
        if (lane == 0) sh_ss[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_ss = 0.0f;
        for (uint s = 0; s < n_sg; s++) total_ss += sh_ss[s];
        float inv = rsqrt(total_ss / float(dv) + eps);
        ulong zidx = (ulong)t * val_dim + hv * dv + r;
        float zv = z[zidx];
        float g = (gate_sigm != 0u) ? sigmoid_f(zv) : silu_f(zv);
        y_out[zidx] = (y_val * inv * nw) * g;
    }

    // Write final updated state row back once!
    for (uint c = 0; c < dk4; c++) row4[c] = st[c];
}

// B12. Batched FullAttn prep: Grid (n_heads + n_kv, B, 1), head_dim (256) threads
kernel void q4_full_attn_prep_batch(
    device const float* q_gate    [[buffer(0)]],
    device const float* k_in      [[buffer(1)]],
    device const float* v_in      [[buffer(2)]],
    device const float* q_norm    [[buffer(3)]],
    device const float* k_norm    [[buffer(4)]],
    device const float* rope_cos  [[buffer(5)]],
    device const float* rope_sin  [[buffer(6)]],
    device float*       q_out     [[buffer(7)]],
    device float*       gate_out  [[buffer(8)]],
    device float*       k_cache   [[buffer(9)]],
    device float*       v_cache   [[buffer(10)]],
    constant uint&      n_heads   [[buffer(11)]],
    constant uint&      n_kv      [[buffer(12)]],
    constant uint&      head_dim  [[buffer(13)]],
    constant uint&      rot_dim   [[buffer(14)]],
    constant uint&      start_pos [[buffer(15)]],
    constant float&     eps       [[buffer(16)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (tid >= head_dim) return;
    threadgroup float sh_vec[256];
    threadgroup float sh_ss[8];

    uint t = tgid.y;
    uint pos = start_pos + t;
    bool is_q = (tgid.x < n_heads);
    uint h = is_q ? tgid.x : (tgid.x - n_heads);
    uint attn_dim = n_heads * head_dim;
    uint kv_dim   = n_kv * head_dim;

    float val;
    if (is_q) {
        ulong qg_base = (ulong)t * (2u * attn_dim) + h * 2u * head_dim;
        val = q_gate[qg_base + tid];
        gate_out[(ulong)t * attn_dim + h * head_dim + tid] = q_gate[qg_base + head_dim + tid];
    } else {
        ulong kv_in = (ulong)t * kv_dim + h * head_dim + tid;
        val = k_in[kv_in];
        v_cache[(ulong)pos * kv_dim + h * head_dim + tid] = v_in[kv_in];
    }

    float ss = simd_sum(val * val);
    if (lane == 0) sh_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = head_dim >> 5;
    float total_ss = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_ss += sh_ss[s];
    float inv = rsqrt(total_ss / float(head_dim) + eps);
    float nw = is_q ? q_norm[tid] : k_norm[tid];
    sh_vec[tid] = val * inv * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = sh_vec[tid];
    uint half_rot = rot_dim >> 1;
    if (tid < rot_dim) {
        uint base = pos * half_rot;
        if (tid < half_rot) {
            float c = rope_cos[base + tid];
            float s = rope_sin[base + tid];
            out_v = sh_vec[tid] * c - sh_vec[tid + half_rot] * s;
        } else {
            uint i = tid - half_rot;
            float c = rope_cos[base + i];
            float s = rope_sin[base + i];
            out_v = sh_vec[i] * s + sh_vec[tid] * c;
        }
    }

    if (is_q) {
        q_out[(ulong)t * attn_dim + h * head_dim + tid] = out_v;
    } else {
        k_cache[(ulong)pos * kv_dim + h * head_dim + tid] = out_v;
    }
}

// B13. Batched QSA cache update: 1 TG, idx_d (128) threads, loops t = 0..B-1
kernel void q4_qsa_update_batch(
    device const float* idx_raw_in  [[buffer(0)]],
    device const float* idx_k_norm  [[buffer(1)]],
    device const float* rope_cos    [[buffer(2)]],
    device const float* rope_sin    [[buffer(3)]],
    device float*       idx_raw_k   [[buffer(4)]],
    device float*       idx_block_k [[buffer(5)]],
    constant uint&      idx_d       [[buffer(6)]],
    constant uint&      rot_dim     [[buffer(7)]],
    constant uint&      compress_r  [[buffer(8)]],
    constant uint&      start_pos   [[buffer(9)]],
    constant uint&      B           [[buffer(10)]],
    constant float&     eps         [[buffer(11)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (tid >= idx_d) return;
    threadgroup float sh_ss[8];
    threadgroup float sh_v[128];
    uint n_sg = idx_d >> 5;
    uint half_rot = rot_dim >> 1;

    for (uint ti = 0; ti < B; ti++) {
        uint pos = start_pos + ti;
        idx_raw_k[(ulong)pos * idx_d + tid] = idx_raw_in[(ulong)ti * idx_d + tid];
        threadgroup_barrier(mem_flags::mem_device);

        if (((pos + 1u) % compress_r) == 0u) {
            uint blk = pos / compress_r;
            float sum = 0.0f;
            for (uint t = blk * compress_r; t < (blk + 1u) * compress_r; t++) {
                sum += idx_raw_k[(ulong)t * idx_d + tid];
            }
            float pooled = sum / float(compress_r);
            float ss = simd_sum(pooled * pooled);
            if (lane == 0) sh_ss[simd_id] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total_ss = 0.0f;
            for (uint s = 0; s < n_sg; s++) total_ss += sh_ss[s];
            sh_v[tid] = pooled * rsqrt(total_ss / float(idx_d) + eps) * idx_k_norm[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float out_v = sh_v[tid];
            if (tid < rot_dim) {
                uint base = (blk * compress_r) * half_rot;
                if (tid < half_rot) {
                    float c = rope_cos[base + tid];
                    float s = rope_sin[base + tid];
                    out_v = sh_v[tid] * c - sh_v[tid + half_rot] * s;
                } else {
                    uint i = tid - half_rot;
                    float c = rope_cos[base + i];
                    float s = rope_sin[base + i];
                    out_v = sh_v[i] * s + sh_v[tid] * c;
                }
            }
            idx_block_k[(ulong)blk * idx_d + tid] = out_v;
        }
    }
}

// B14. Batched causal FullAttn GQA + sigmoid output gate (when start_pos + B <= idx_budget)
//      Grid: (n_heads, B, 1), head_dim (256) threads.
kernel void q4_full_attn_gqa_batch(
    device const float* q         [[buffer(0)]],
    device const float* gate      [[buffer(1)]],
    device const float* k_cache   [[buffer(2)]],
    device const float* v_cache   [[buffer(3)]],
    device float*       out       [[buffer(4)]],
    constant uint&      n_heads   [[buffer(5)]],
    constant uint&      n_kv      [[buffer(6)]],
    constant uint&      kv_mul    [[buffer(7)]],
    constant uint&      head_dim  [[buffer(8)]],
    constant uint&      start_pos [[buffer(9)]],
    constant float&     scale     [[buffer(10)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (tid >= head_dim) return;
    uint h  = tgid.x;
    uint ti = tgid.y;
    uint kvh = h / kv_mul;
    uint attn_dim = n_heads * head_dim;
    uint kv_dim   = n_kv * head_dim;
    uint kv_len   = start_pos + ti + 1u;

    ulong q_off = (ulong)ti * attn_dim + h * head_dim + tid;
    float qv = q[q_off];

    float m_val = -1e38f;
    float l_val = 0.0f;
    float acc = 0.0f;
    threadgroup float sh_sg[8];
    uint n_sg = head_dim >> 5;

    for (uint t = 0; t < kv_len; t++) {
        ulong base = (ulong)t * kv_dim + kvh * head_dim;
        float prod = qv * k_cache[base + tid];
        float sg_s = simd_sum(prod);
        if (lane == 0) sh_sg[simd_id] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot = 0.0f;
        for (uint s = 0; s < n_sg; s++) dot += sh_sg[s];
        dot *= scale;

        float new_max = max(m_val, dot);
        float exp_old = exp(m_val - new_max);
        float exp_new = exp(dot - new_max);
        acc = acc * exp_old + exp_new * v_cache[base + tid];
        l_val = l_val * exp_old + exp_new;
        m_val = new_max;
    }

    out[q_off] = (acc / l_val) * sigmoid_f(gate[q_off]);
}

// B15. Batched MoE Top-K selection: Grid (B, 1, 1), 1 thread per TG
kernel void q4_moe_topk_batch(
    device const float* logits      [[buffer(0)]],
    device uint*        top_idx     [[buffer(1)]],
    device float*       top_w       [[buffer(2)]],
    constant uint&      num_experts [[buffer(3)]],
    constant uint&      top_k       [[buffer(4)]],
    uint t                          [[threadgroup_position_in_grid]]
) {
    device const float* l_row = logits + (ulong)t * num_experts;
    uint  idx[16];
    float val[16];
    for (uint i = 0; i < top_k; i++) { idx[i] = 0; val[i] = -1e38f; }
    for (uint e = 0; e < num_experts; e++) {
        float v = l_row[e];
        if (v > val[top_k - 1u]) {
            uint p = top_k - 1u;
            while (p > 0 && v > val[p - 1u]) {
                val[p] = val[p - 1u];
                idx[p] = idx[p - 1u];
                p--;
            }
            val[p] = v;
            idx[p] = e;
        }
    }
    float m = val[0];
    float sum_e = 0.0f;
    for (uint i = 0; i < top_k; i++) {
        val[i] = exp(val[i] - m);
        sum_e += val[i];
    }
    float inv = 1.0f / sum_e;
    for (uint i = 0; i < top_k; i++) {
        top_idx[(ulong)t * top_k + i] = idx[i];
        top_w[(ulong)t * top_k + i]   = val[i] * inv;
    }
}

// B16. Batched MoE Gate+Up+SiLU NVFP4: Grid ((moe_inter+3)/4, top_k, B), 128 threads
kernel void q4_moe_gate_up_batch(
    device const uint*  w_all     [[buffer(0)]],
    device const uchar* s_all     [[buffer(1)]],
    device const float* gs_all    [[buffer(2)]],
    device const float* x_all     [[buffer(3)]],
    device const uint*  top_idx   [[buffer(4)]],
    device float*       act_out   [[buffer(5)]],
    constant uint&      moe_inter [[buffer(6)]],
    constant uint&      cols      [[buffer(7)]],
    constant uint&      top_k     [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    if (row >= moe_inter) return;
    uint slot = tgid.y;
    uint t    = tgid.z;
    uint exp_idx = top_idx[(ulong)t * top_k + slot];

    uint row_u32  = cols >> 3;
    uint n_groups = cols >> 4;
    ulong exp_w_off = (ulong)exp_idx * (2u * moe_inter) * row_u32;
    ulong exp_s_off = (ulong)exp_idx * (2u * moe_inter) * n_groups;

    device const uint*   wg = w_all + exp_w_off + (ulong)row * row_u32;
    device const uint*   wu = w_all + exp_w_off + (ulong)(moe_inter + row) * row_u32;
    device const uchar*  sg = s_all + exp_s_off + (ulong)row * n_groups;
    device const uchar*  su = s_all + exp_s_off + (ulong)(moe_inter + row) * n_groups;
    device const float4* x4 = (device const float4*)(x_all + (ulong)t * cols);
    float gs = gs_all[exp_idx];

    uint sub_g  = lane >> 1;
    uint half_g = lane & 1u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g0 = 0; g0 < n_groups; g0 += 16u) {
        uint g = g0 + sub_g;
        if (g < n_groups) {
            uint u_idx = (g << 1) + half_g;
            float4 xa = x4[u_idx << 1];
            float4 xb = x4[(u_idx << 1) + 1u];
            uint pg = wg[u_idx];
            float sc_g = FP8_E4M3_LUT[sg[g]] * gs;
            acc_g += (xa.x * FP4_LUT[pg & 0xFu] + xa.y * FP4_LUT[(pg >> 4) & 0xFu]
                    + xa.z * FP4_LUT[(pg >> 8) & 0xFu] + xa.w * FP4_LUT[(pg >> 12) & 0xFu]
                    + xb.x * FP4_LUT[(pg >> 16) & 0xFu] + xb.y * FP4_LUT[(pg >> 20) & 0xFu]
                    + xb.z * FP4_LUT[(pg >> 24) & 0xFu] + xb.w * FP4_LUT[pg >> 28]) * sc_g;
            uint pu = wu[u_idx];
            float sc_u = FP8_E4M3_LUT[su[g]] * gs;
            acc_u += (xa.x * FP4_LUT[pu & 0xFu] + xa.y * FP4_LUT[(pu >> 4) & 0xFu]
                    + xa.z * FP4_LUT[(pu >> 8) & 0xFu] + xa.w * FP4_LUT[(pu >> 12) & 0xFu]
                    + xb.x * FP4_LUT[(pu >> 16) & 0xFu] + xb.y * FP4_LUT[(pu >> 20) & 0xFu]
                    + xb.z * FP4_LUT[(pu >> 24) & 0xFu] + xb.w * FP4_LUT[pu >> 28]) * sc_u;
        }
    }
    float gsum = simd_sum(acc_g);
    float usum = simd_sum(acc_u);
    if (lane == 0) {
        act_out[((ulong)t * top_k + slot) * moe_inter + row] = silu_f(gsum) * usum;
    }
}

// B17. Batched MoE Down+WeightedSum NVFP4: Grid ((dim+7)/8, B, 1), 128 threads
kernel void q4_moe_down_batch(
    device const uint*  w_all     [[buffer(0)]],
    device const uchar* s_all     [[buffer(1)]],
    device const float* gs_all    [[buffer(2)]],
    device const float* act_all   [[buffer(3)]],
    device const uint*  top_idx   [[buffer(4)]],
    device const float* top_w     [[buffer(5)]],
    device float*       out       [[buffer(6)]],
    constant uint&      dim       [[buffer(7)]],
    constant uint&      moe_inter [[buffer(8)]],
    constant uint&      top_k     [[buffer(9)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + simd_id) * 2u;
    if (row0 >= dim) return;
    bool has1 = (row0 + 1u) < dim;
    uint t = tgid.y;

    uint row_u32  = moe_inter >> 3;
    uint n_groups = moe_inter >> 4;
    uint sub_g  = lane >> 1;
    uint half_g = lane & 1u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint slot = 0; slot < top_k; slot++) {
        uint exp_idx = top_idx[(ulong)t * top_k + slot];
        float gs_wt = gs_all[exp_idx] * top_w[(ulong)t * top_k + slot];
        device const uint*   w0 = w_all + ((ulong)exp_idx * dim + row0) * row_u32;
        device const uint*   w1 = has1 ? (w0 + row_u32) : w0;
        device const uchar*  s0 = s_all + ((ulong)exp_idx * dim + row0) * n_groups;
        device const uchar*  s1 = has1 ? (s0 + n_groups) : s0;
        device const float4* a4 = (device const float4*)(act_all + ((ulong)t * top_k + slot) * moe_inter);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint g0 = 0; g0 < n_groups; g0 += 16u) {
            uint g = g0 + sub_g;
            if (g < n_groups) {
                uint u_idx = (g << 1) + half_g;
                float4 aa = a4[u_idx << 1];
                float4 ab = a4[(u_idx << 1) + 1u];
                uint p0 = w0[u_idx];
                float sc0 = FP8_E4M3_LUT[s0[g]] * gs_wt;
                acc0 += (aa.x * FP4_LUT[p0 & 0xFu] + aa.y * FP4_LUT[(p0 >> 4) & 0xFu]
                       + aa.z * FP4_LUT[(p0 >> 8) & 0xFu] + aa.w * FP4_LUT[(p0 >> 12) & 0xFu]
                       + ab.x * FP4_LUT[(p0 >> 16) & 0xFu] + ab.y * FP4_LUT[(p0 >> 20) & 0xFu]
                       + ab.z * FP4_LUT[(p0 >> 24) & 0xFu] + ab.w * FP4_LUT[p0 >> 28]) * sc0;
                if (has1) {
                    uint p1 = w1[u_idx];
                    float sc1 = FP8_E4M3_LUT[s1[g]] * gs_wt;
                    acc1 += (aa.x * FP4_LUT[p1 & 0xFu] + aa.y * FP4_LUT[(p1 >> 4) & 0xFu]
                           + aa.z * FP4_LUT[(p1 >> 8) & 0xFu] + aa.w * FP4_LUT[(p1 >> 12) & 0xFu]
                           + ab.x * FP4_LUT[(p1 >> 16) & 0xFu] + ab.y * FP4_LUT[(p1 >> 20) & 0xFu]
                           + ab.z * FP4_LUT[(p1 >> 24) & 0xFu] + ab.w * FP4_LUT[p1 >> 28]) * sc1;
                }
            }
        }
        total0 += acc0;
        total1 += acc1;
    }
    float sum0 = simd_sum(total0);
    float sum1 = simd_sum(total1);
    if (lane == 0) {
        out[(ulong)t * dim + row0] = sum0;
        if (has1) out[(ulong)t * dim + row0 + 1u] = sum1;
    }
}

// B18. Batched Shared Expert Gate+Up+SiLU MXFP8 (64-bit uint2 loads, 8-token tiled)
kernel void q4_shared_gu_batch(
    device const uint2* wg      [[buffer(0)]],
    device const uchar* sg      [[buffer(1)]],
    device const uint2* wu      [[buffer(2)]],
    device const uchar* su      [[buffer(3)]],
    device const float* x       [[buffer(4)]],
    device float*       act_out [[buffer(5)]],
    constant uint&      rows    [[buffer(6)]],
    constant uint&      cols    [[buffer(7)]],
    constant uint&      B       [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    if (row >= rows) return;
    uint t0 = tgid.y * 8u;
    if (t0 >= B) return;
    uint tn = min(8u, B - t0);

    uint cols4    = cols >> 2;
    uint cols8    = cols >> 3;
    uint n_groups = cols >> 5;
    device const uint2*  wg_r = wg + (ulong)row * cols8;
    device const uint2*  wu_r = wu + (ulong)row * cols8;
    device const uchar*  sg_r = sg + (ulong)row * n_groups;
    device const uchar*  su_r = su + (ulong)row * n_groups;
    device const float4* x4   = (device const float4*)x;

    uint sub_g = lane >> 2;
    uint v_off = lane & 3u;
    float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint g0 = 0; g0 < n_groups; g0 += 8u) {
        uint g = g0 + sub_g;
        if (g < n_groups) {
            uint idx8 = (g << 2) + v_off;
            uint idx4a = idx8 << 1;
            uint2 pg = wg_r[idx8];
            float scg = e8m0_to_float(sg_r[g]);
            float4 wfga = float4(FP8_E4M3_LUT[pg.x & 0xFFu], FP8_E4M3_LUT[(pg.x >> 8) & 0xFFu],
                                 FP8_E4M3_LUT[(pg.x >> 16) & 0xFFu], FP8_E4M3_LUT[pg.x >> 24]) * scg;
            float4 wfgb = float4(FP8_E4M3_LUT[pg.y & 0xFFu], FP8_E4M3_LUT[(pg.y >> 8) & 0xFFu],
                                 FP8_E4M3_LUT[(pg.y >> 16) & 0xFFu], FP8_E4M3_LUT[pg.y >> 24]) * scg;
            uint2 pu = wu_r[idx8];
            float scu = e8m0_to_float(su_r[g]);
            float4 wfua = float4(FP8_E4M3_LUT[pu.x & 0xFFu], FP8_E4M3_LUT[(pu.x >> 8) & 0xFFu],
                                 FP8_E4M3_LUT[(pu.x >> 16) & 0xFFu], FP8_E4M3_LUT[pu.x >> 24]) * scu;
            float4 wfub = float4(FP8_E4M3_LUT[pu.y & 0xFFu], FP8_E4M3_LUT[(pu.y >> 8) & 0xFFu],
                                 FP8_E4M3_LUT[(pu.y >> 16) & 0xFFu], FP8_E4M3_LUT[pu.y >> 24]) * scu;
            for (uint ti = 0; ti < tn; ti++) {
                ulong xbase = (ulong)(t0 + ti) * cols4 + idx4a;
                float4 xa = x4[xbase];
                float4 xb = x4[xbase + 1u];
                acc_g[ti] += dot(xa, wfga) + dot(xb, wfgb);
                acc_u[ti] += dot(xa, wfua) + dot(xb, wfub);
            }
        }
    }
    for (uint ti = 0; ti < tn; ti++) {
        float gs = simd_sum(acc_g[ti]);
        float us = simd_sum(acc_u[ti]);
        if (lane == 0) {
            act_out[(ulong)(t0 + ti) * rows + row] = silu_f(gs) * us;
        }
    }
}

// B20. Group B*top_k token-slot assignments by expert ID (0..num_experts-1) in 1 TG (256 threads, zero atomics)
kernel void q4_moe_group_experts(
    device const uint* top_idx     [[buffer(0)]],
    device uint*       exp_offsets [[buffer(1)]],
    device uint*       exp_counts  [[buffer(2)]],
    device uint*       exp_pairs   [[buffer(3)]],
    constant uint&     B           [[buffer(4)]],
    constant uint&     top_k       [[buffer(5)]],
    constant uint&     num_experts [[buffer(6)]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup uint sh_top[1024];
    threadgroup uint sh_off[256];

    uint total = B * top_k;
    for (uint i = tid; i < total; i += 256u) {
        sh_top[i] = top_idx[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = 0u;
    if (tid < num_experts) {
        for (uint i = 0; i < total; i++) {
            c += (sh_top[i] == tid) ? 1u : 0u;
        }
    }
    sh_off[tid] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < 256u; step <<= 1) {
        uint v = (tid >= step) ? sh_off[tid - step] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh_off[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint off = sh_off[tid] - c;
    if (tid < num_experts) {
        exp_offsets[tid] = off;
        exp_counts[tid]  = c;
        if (c > 0u) {
            uint pos = off;
            for (uint i = 0; i < total; i++) {
                if (sh_top[i] == tid) {
                    uint tok  = i / top_k;
                    uint slot = i - tok * top_k;
                    exp_pairs[pos++] = (tok << 4) | slot;
                }
            }
        }
    }
}

// B21. Expert-grouped MoE Gate+Up+SiLU NVFP4: loads each active expert's weights ONCE across up to 8 tokens!
//      Grid: ((moe_inter + 3)/4, num_experts, 1), 128 threads (4 simdgroups).
kernel void q4_moe_gate_up_grouped(
    device const uint*  w_all       [[buffer(0)]],
    device const uchar* s_all       [[buffer(1)]],
    device const float* gs_all      [[buffer(2)]],
    device const float* x_all       [[buffer(3)]],
    device const uint*  exp_offsets [[buffer(4)]],
    device const uint*  exp_counts  [[buffer(5)]],
    device const uint*  exp_pairs   [[buffer(6)]],
    device float*       act_out     [[buffer(7)]],
    constant uint&      moe_inter   [[buffer(8)]],
    constant uint&      cols        [[buffer(9)]],
    constant uint&      top_k       [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint exp_idx = tgid.y;
    uint cnt = exp_counts[exp_idx];
    if (cnt == 0u) return;
    uint row = tgid.x * 4u + simd_id;
    if (row >= moe_inter) return;

    uint base     = exp_offsets[exp_idx];
    uint row_u32  = cols >> 3;
    uint cols4    = cols >> 2;
    uint n_groups = cols >> 4;
    ulong exp_w_off = (ulong)exp_idx * (2u * moe_inter) * row_u32;
    ulong exp_s_off = (ulong)exp_idx * (2u * moe_inter) * n_groups;

    device const uint*   wg = w_all + exp_w_off + (ulong)row * row_u32;
    device const uint*   wu = w_all + exp_w_off + (ulong)(moe_inter + row) * row_u32;
    device const uchar*  sg = s_all + exp_s_off + (ulong)row * n_groups;
    device const uchar*  su = s_all + exp_s_off + (ulong)(moe_inter + row) * n_groups;
    device const float4* x4 = (device const float4*)x_all;
    float gs = gs_all[exp_idx];

    uint sub_g  = lane >> 1;
    uint half_g = lane & 1u;

    for (uint k0 = 0; k0 < cnt; k0 += 8u) {
        uint kn = min(8u, cnt - k0);
        uint toks[8];
        uint slots[8];
        for (uint ki = 0; ki < kn; ki++) {
            uint p = exp_pairs[base + k0 + ki];
            toks[ki]  = p >> 4;
            slots[ki] = p & 0xFu;
        }
        float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint g0 = 0; g0 < n_groups; g0 += 16u) {
            uint g = g0 + sub_g;
            if (g < n_groups) {
                uint u_idx = (g << 1) + half_g;
                uint x_idx = u_idx << 1;

                uint pg = wg[u_idx];
                float sc_g = FP8_E4M3_LUT[sg[g]] * gs;
                float4 wga = float4(FP4_LUT[pg & 0xFu], FP4_LUT[(pg >> 4) & 0xFu],
                                    FP4_LUT[(pg >> 8) & 0xFu], FP4_LUT[(pg >> 12) & 0xFu]) * sc_g;
                float4 wgb = float4(FP4_LUT[(pg >> 16) & 0xFu], FP4_LUT[(pg >> 20) & 0xFu],
                                    FP4_LUT[(pg >> 24) & 0xFu], FP4_LUT[pg >> 28]) * sc_g;

                uint pu = wu[u_idx];
                float sc_u = FP8_E4M3_LUT[su[g]] * gs;
                float4 wua = float4(FP4_LUT[pu & 0xFu], FP4_LUT[(pu >> 4) & 0xFu],
                                    FP4_LUT[(pu >> 8) & 0xFu], FP4_LUT[(pu >> 12) & 0xFu]) * sc_u;
                float4 wub = float4(FP4_LUT[(pu >> 16) & 0xFu], FP4_LUT[(pu >> 20) & 0xFu],
                                    FP4_LUT[(pu >> 24) & 0xFu], FP4_LUT[pu >> 28]) * sc_u;

                for (uint ki = 0; ki < kn; ki++) {
                    ulong xb = (ulong)toks[ki] * cols4 + x_idx;
                    float4 va = x4[xb];
                    float4 vb = x4[xb + 1u];
                    acc_g[ki] += dot(va, wga) + dot(vb, wgb);
                    acc_u[ki] += dot(va, wua) + dot(vb, wub);
                }
            }
        }
        for (uint ki = 0; ki < kn; ki++) {
            float gsum = simd_sum(acc_g[ki]);
            float usum = simd_sum(acc_u[ki]);
            if (lane == 0) {
                act_out[((ulong)toks[ki] * top_k + slots[ki]) * moe_inter + row] = silu_f(gsum) * usum;
            }
        }
    }
}

// B22. Expert-grouped MoE Down NVFP4: loads each active expert's weights ONCE across up to 8 tokens!
//      Writes weighted output to down_slots[(tok*top_k + slot)*dim + row].
//      Grid: ((dim + 7)/8, num_experts, 1), 128 threads (4 simdgroups, 2 rows/SG = 8 rows/TG).
kernel void q4_moe_down_grouped(
    device const uint*  w_all       [[buffer(0)]],
    device const uchar* s_all       [[buffer(1)]],
    device const float* gs_all      [[buffer(2)]],
    device const float* act_all     [[buffer(3)]],
    device const float* top_w       [[buffer(4)]],
    device const uint*  exp_offsets [[buffer(5)]],
    device const uint*  exp_counts  [[buffer(6)]],
    device const uint*  exp_pairs   [[buffer(7)]],
    device float*       down_slots  [[buffer(8)]],
    constant uint&      dim         [[buffer(9)]],
    constant uint&      moe_inter   [[buffer(10)]],
    constant uint&      top_k       [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint exp_idx = tgid.y;
    uint cnt = exp_counts[exp_idx];
    if (cnt == 0u) return;
    uint row0 = (tgid.x * 4u + simd_id) * 2u;
    if (row0 >= dim) return;
    bool has1 = (row0 + 1u) < dim;

    uint base     = exp_offsets[exp_idx];
    uint row_u32  = moe_inter >> 3;
    uint inter4   = moe_inter >> 2;
    uint n_groups = moe_inter >> 4;
    device const uint*   w0 = w_all + ((ulong)exp_idx * dim + row0) * row_u32;
    device const uint*   w1 = has1 ? (w0 + row_u32) : w0;
    device const uchar*  s0 = s_all + ((ulong)exp_idx * dim + row0) * n_groups;
    device const uchar*  s1 = has1 ? (s0 + n_groups) : s0;
    device const float4* a4 = (device const float4*)act_all;
    float gs = gs_all[exp_idx];

    uint sub_g  = lane >> 1;
    uint half_g = lane & 1u;

    for (uint k0 = 0; k0 < cnt; k0 += 8u) {
        uint kn = min(8u, cnt - k0);
        uint flat_slots[8];
        float wts[8];
        for (uint ki = 0; ki < kn; ki++) {
            uint p = exp_pairs[base + k0 + ki];
            uint fs = (p >> 4) * top_k + (p & 0xFu);
            flat_slots[ki] = fs;
            wts[ki] = top_w[fs];
        }
        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint g0 = 0; g0 < n_groups; g0 += 16u) {
            uint g = g0 + sub_g;
            if (g < n_groups) {
                uint u_idx = (g << 1) + half_g;
                uint a_idx = u_idx << 1;

                uint p0 = w0[u_idx];
                float sc0 = FP8_E4M3_LUT[s0[g]] * gs;
                float4 w0a = float4(FP4_LUT[p0 & 0xFu], FP4_LUT[(p0 >> 4) & 0xFu],
                                    FP4_LUT[(p0 >> 8) & 0xFu], FP4_LUT[(p0 >> 12) & 0xFu]) * sc0;
                float4 w0b = float4(FP4_LUT[(p0 >> 16) & 0xFu], FP4_LUT[(p0 >> 20) & 0xFu],
                                    FP4_LUT[(p0 >> 24) & 0xFu], FP4_LUT[p0 >> 28]) * sc0;

                uint p1 = w1[u_idx];
                float sc1 = FP8_E4M3_LUT[s1[g]] * gs;
                float4 w1a = float4(FP4_LUT[p1 & 0xFu], FP4_LUT[(p1 >> 4) & 0xFu],
                                    FP4_LUT[(p1 >> 8) & 0xFu], FP4_LUT[(p1 >> 12) & 0xFu]) * sc1;
                float4 w1b = float4(FP4_LUT[(p1 >> 16) & 0xFu], FP4_LUT[(p1 >> 20) & 0xFu],
                                    FP4_LUT[(p1 >> 24) & 0xFu], FP4_LUT[p1 >> 28]) * sc1;

                for (uint ki = 0; ki < kn; ki++) {
                    ulong ab = (ulong)flat_slots[ki] * inter4 + a_idx;
                    float4 va = a4[ab];
                    float4 vb = a4[ab + 1u];
                    acc0[ki] += dot(va, w0a) + dot(vb, w0b);
                    acc1[ki] += dot(va, w1a) + dot(vb, w1b);
                }
            }
        }
        for (uint ki = 0; ki < kn; ki++) {
            float sum0 = simd_sum(acc0[ki]) * wts[ki];
            float sum1 = simd_sum(acc1[ki]) * wts[ki];
            if (lane == 0) {
                ulong ob = (ulong)flat_slots[ki] * dim;
                down_slots[ob + row0] = sum0;
                if (has1) down_slots[ob + row0 + 1u] = sum1;
            }
        }
    }
}

// B23. Fused MoE Slot Reduction + Shared Expert Gated Add + HC Inject: Grid (B, 1, 1), 256 threads
kernel void q4_moe_reduce_shared_add_inj_batch(
    device float*       h          [[buffer(0)]],
    device const float* down_slots [[buffer(1)]],
    device const float* sh_out     [[buffer(2)]],
    device const float* sh_gate_w  [[buffer(3)]],
    device const float* x          [[buffer(4)]],
    device const float* inject     [[buffer(5)]],
    constant uint&      dim        [[buffer(6)]],
    constant uint&      hc_count   [[buffer(7)]],
    constant uint&      top_k      [[buffer(8)]],
    uint t                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tpg                       [[threads_per_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    ulong base = (ulong)t * dim;
    float dot_v = 0.0f;
    for (uint j = tid; j < dim; j += tpg) {
        dot_v += sh_gate_w[j] * x[base + j];
    }
    dot_v = simd_sum(dot_v);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = dot_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tpg >> 5;
    float total_dot = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_dot += sh[s];
    float sc = sigmoid_f(total_dot);

    ulong hbase = (ulong)t * (hc_count * dim);
    ulong ibase = (ulong)t * hc_count;
    ulong sbase = (ulong)t * top_k * dim;
    for (uint j = tid; j < dim; j += tpg) {
        float moe_sum = 0.0f;
        for (uint s = 0; s < top_k; s++) {
            moe_sum += down_slots[sbase + (ulong)s * dim + j];
        }
        float val = moe_sum + sc * sh_out[base + j];
        for (uint c = 0; c < hc_count; c++) {
            h[hbase + c * dim + j] += val * inject[ibase + c];
        }
    }
}

// B19. Batched Shared Expert Add + HC Inject: Grid (B, 1, 1), 256 threads
kernel void q4_shared_add_inj_batch(
    device float*       h         [[buffer(0)]],
    device const float* block_out [[buffer(1)]],
    device const float* sh_out    [[buffer(2)]],
    device const float* sh_gate_w [[buffer(3)]],
    device const float* x         [[buffer(4)]],
    device const float* inject    [[buffer(5)]],
    constant uint&      dim       [[buffer(6)]],
    constant uint&      hc_count  [[buffer(7)]],
    uint t                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tpg                      [[threads_per_threadgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    ulong base = (ulong)t * dim;
    float dot_v = 0.0f;
    for (uint j = tid; j < dim; j += tpg) {
        dot_v += sh_gate_w[j] * x[base + j];
    }
    dot_v = simd_sum(dot_v);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = dot_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = tpg >> 5;
    float total_dot = 0.0f;
    for (uint s = 0; s < n_sg; s++) total_dot += sh[s];
    float sc = sigmoid_f(total_dot);

    ulong hbase = (ulong)t * (hc_count * dim);
    ulong ibase = (ulong)t * hc_count;
    for (uint j = tid; j < dim; j += tpg) {
        float val = block_out[base + j] + sc * sh_out[base + j];
        for (uint c = 0; c < hc_count; c++) {
            h[hbase + c * dim + j] += val * inject[ibase + c];
        }
    }
}
)MSL";

static id<MTLComputePipelineState> compile_pipe(id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        NSLog(@"qwen4 metal: missing kernel %@", name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [q4_device newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        NSLog(@"qwen4 metal: pipeline %@ error: %@", name, err);
    }
    return p;
}

int metal_qwen4_init(void) {
    if (p_q4_gemv_mxfp8 != nil) return 0;
    @autoreleasepool {
        q4_device = MTLCreateSystemDefaultDevice();
        if (!q4_device) return -1;
        q4_queue = [q4_device newCommandQueue];
        if (!q4_queue) return -2;

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [q4_device newLibraryWithSource:kQwen4MetalSource options:opts error:&err];
        if (!lib) {
            NSLog(@"qwen4 metal compile error: %@", err);
            return -3;
        }

        p_q4_gemv_mxfp8         = compile_pipe(lib, @"q4_gemv_mxfp8");
        p_q4_gemv_bf16          = compile_pipe(lib, @"q4_gemv_bf16");
        p_q4_tile_embed         = compile_pipe(lib, @"q4_tile_embed");
        p_q4_grouped_rmsnorm    = compile_pipe(lib, @"q4_grouped_rmsnorm");
        p_q4_silu_scale         = compile_pipe(lib, @"q4_silu_scale");
        p_q4_hc_combine         = compile_pipe(lib, @"q4_hc_combine");
        p_q4_hc_inject          = compile_pipe(lib, @"q4_hc_inject");
        p_q4_ple_gate           = compile_pipe(lib, @"q4_ple_gate");
        p_q4_ple_conv_add       = compile_pipe(lib, @"q4_ple_conv_add");
        p_q4_lin_conv_silu      = compile_pipe(lib, @"q4_lin_conv_silu");
        p_q4_lin_norm_qk        = compile_pipe(lib, @"q4_lin_norm_qk");
        p_q4_lin_delta_step     = compile_pipe(lib, @"q4_lin_delta_step");
        p_q4_full_attn_prep     = compile_pipe(lib, @"q4_full_attn_prep");
        p_q4_qsa_update_block   = compile_pipe(lib, @"q4_qsa_update_block");
        p_q4_qsa_select_blocks  = compile_pipe(lib, @"q4_qsa_select_blocks");
        p_q4_full_attn_gqa_gate = compile_pipe(lib, @"q4_full_attn_gqa_gate");
        p_q4_moe_topk_softmax   = compile_pipe(lib, @"q4_moe_topk_softmax");
        p_q4_moe_gate_up_nvfp4   = compile_pipe(lib, @"q4_moe_gate_up_nvfp4");
        p_q4_moe_down_nvfp4      = compile_pipe(lib, @"q4_moe_down_nvfp4");
        p_q4_shared_gate_up_mxfp8 = compile_pipe(lib, @"q4_shared_gate_up_mxfp8");
        p_q4_shared_add_inject   = compile_pipe(lib, @"q4_shared_add_inject");
        p_q4_argmax_stage1       = compile_pipe(lib, @"q4_argmax_stage1");
        p_q4_argmax_stage2       = compile_pipe(lib, @"q4_argmax_stage2");

        p_q4_gemm_mxfp8           = compile_pipe(lib, @"q4_gemm_mxfp8");
        p_q4_gemm_bf16            = compile_pipe(lib, @"q4_gemm_bf16");
        p_q4_tile_embed_batch     = compile_pipe(lib, @"q4_tile_embed_batch");
        p_q4_grouped_rmsnorm_b    = compile_pipe(lib, @"q4_grouped_rmsnorm_batch");
        p_q4_hc_combine_batch     = compile_pipe(lib, @"q4_hc_combine_batch");
        p_q4_hc_inject_batch      = compile_pipe(lib, @"q4_hc_inject_batch");
        p_q4_ple_gate_batch       = compile_pipe(lib, @"q4_ple_gate_batch");
        p_q4_ple_conv_add_batch   = compile_pipe(lib, @"q4_ple_conv_add_batch");
        p_q4_lin_conv_silu_batch  = compile_pipe(lib, @"q4_lin_conv_silu_batch");
        p_q4_lin_norm_qk_batch    = compile_pipe(lib, @"q4_lin_norm_qk_batch");
        p_q4_lin_delta_batch      = compile_pipe(lib, @"q4_lin_delta_batch");
        p_q4_full_attn_prep_batch = compile_pipe(lib, @"q4_full_attn_prep_batch");
        p_q4_qsa_update_batch     = compile_pipe(lib, @"q4_qsa_update_batch");
        p_q4_full_attn_gqa_batch  = compile_pipe(lib, @"q4_full_attn_gqa_batch");
        p_q4_moe_topk_batch       = compile_pipe(lib, @"q4_moe_topk_batch");
        p_q4_moe_group_experts    = compile_pipe(lib, @"q4_moe_group_experts");
        p_q4_moe_gate_up_batch    = compile_pipe(lib, @"q4_moe_gate_up_batch");
        p_q4_moe_down_batch       = compile_pipe(lib, @"q4_moe_down_batch");
        p_q4_moe_gate_up_grouped  = compile_pipe(lib, @"q4_moe_gate_up_grouped");
        p_q4_moe_down_grouped     = compile_pipe(lib, @"q4_moe_down_grouped");
        p_q4_shared_gu_batch      = compile_pipe(lib, @"q4_shared_gu_batch");
        p_q4_shared_add_inj_batch = compile_pipe(lib, @"q4_shared_add_inj_batch");
        p_q4_moe_red_sh_inj_batch = compile_pipe(lib, @"q4_moe_reduce_shared_add_inj_batch");

        if (!p_q4_gemv_mxfp8 || !p_q4_gemv_bf16 || !p_q4_ple_gate || !p_q4_ple_conv_add ||
            !p_q4_moe_gate_up_nvfp4 || !p_q4_moe_down_nvfp4 ||
            !p_q4_shared_gate_up_mxfp8 || !p_q4_shared_add_inject ||
            !p_q4_lin_delta_step || !p_q4_full_attn_gqa_gate) {
            return -4;
        }
    }
    return 0;
}

bool metal_qwen4_is_available(void) {
    return q4_device != nil && q4_queue != nil && p_q4_gemv_mxfp8 != nil;
}

metal_buffer_t metal_qwen4_wrap_blob(const void* ptr, size_t bytes) {
    if (!q4_device || !ptr || bytes == 0) return NULL;
    @autoreleasepool {
        size_t page = (size_t)getpagesize();
        id<MTLBuffer> buf = nil;
        if (((uintptr_t)ptr & (page - 1)) == 0) {
            size_t aligned = (bytes + page - 1) & ~(page - 1);
            buf = [q4_device newBufferWithBytesNoCopy:(void*)ptr
                                               length:aligned
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
        }
        if (!buf) {
            buf = [q4_device newBufferWithBytes:ptr
                                         length:bytes
                                        options:MTLResourceStorageModeShared];
        }
        return (__bridge_retained void*)buf;
    }
}

static id<MTLBuffer> alloc_shared(size_t bytes) {
    if (bytes == 0) bytes = 64;
    id<MTLBuffer> b = [q4_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b) memset(b.contents, 0, bytes);
    return b;
}

int metal_qwen4_alloc_state(
    uint32_t num_lin_layers,
    uint32_t num_full_layers,
    uint32_t dim,
    uint32_t hc_count,
    uint32_t hc_lowrank,
    uint32_t moe_inter,
    uint32_t shared_inter,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t lin_nk,
    uint32_t lin_nv,
    uint32_t lin_dk,
    uint32_t lin_dv,
    uint32_t lin_conv_k,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t idx_n_heads,
    uint32_t idx_head_dim,
    uint32_t idx_budget,
    uint32_t idx_compress,
    uint32_t vocab_size,
    uint32_t max_seq,
    uint32_t ple_state_len
) {
    if (!metal_qwen4_is_available()) return -1;
    @autoreleasepool {
        if (!p_q4_ple_conv_add) return -2;

        uint32_t hc_dim   = hc_count * dim;
        uint32_t key_dim  = lin_nk * lin_dk;
        uint32_t val_dim  = lin_nv * lin_dv;
        uint32_t conv_dim = key_dim * 2u + val_dim;
        uint32_t k_state  = (lin_conv_k > 1u) ? (lin_conv_k - 1u) : 3u;
        uint32_t kv_dim   = n_kv_heads * head_dim;
        uint32_t max_blks = (max_seq + idx_compress - 1u) / idx_compress;

        g4_h              = alloc_shared((size_t)hc_dim * sizeof(float));
        g4_hc_normed      = alloc_shared((size_t)hc_dim * sizeof(float));
        g4_hc_down        = alloc_shared((size_t)hc_lowrank * sizeof(float));
        g4_hc_up          = alloc_shared((size_t)hc_dim * sizeof(float));
        g4_hc_inject      = alloc_shared((size_t)hc_count * sizeof(float));
        g4_x              = alloc_shared((size_t)dim * sizeof(float));
        g4_block_out      = alloc_shared((size_t)dim * sizeof(float));
        g4_logits         = alloc_shared((size_t)vocab_size * sizeof(float));
        g4_ple_emb        = alloc_shared((size_t)dim * sizeof(float));
        g4_ple_key        = alloc_shared((size_t)hc_dim * sizeof(float));
        g4_ple_val        = alloc_shared((size_t)dim * sizeof(float));
        g4_ple_query      = alloc_shared((size_t)hc_dim * sizeof(float));
        g4_ple_gated      = alloc_shared((size_t)hc_dim * sizeof(float));
        g4_ple_conv_in    = alloc_shared((size_t)hc_dim * sizeof(float));
        g4_ple_state_len  = ple_state_len > 0 ? ple_state_len : 9;
        g4_ple_conv_state = alloc_shared((size_t)g4_ple_state_len * hc_dim * sizeof(float));
        g4_ple_conv_head  = 0;

        g4_qkv            = alloc_shared((size_t)conv_dim * sizeof(float));
        g4_conv_out       = alloc_shared((size_t)conv_dim * sizeof(float));
        g4_z              = alloc_shared((size_t)val_dim * sizeof(float));
        g4_a              = alloc_shared((size_t)lin_nv * sizeof(float));
        g4_b              = alloc_shared((size_t)lin_nv * sizeof(float));
        g4_ssm_y          = alloc_shared((size_t)val_dim * sizeof(float));
        g4_lin_conv_state = alloc_shared((size_t)num_lin_layers * k_state * conv_dim * sizeof(float));
        g4_lin_ssm_state  = alloc_shared((size_t)num_lin_layers * lin_nv * lin_dv * lin_dk * sizeof(float));
        if (g4_lin_conv_heads) free(g4_lin_conv_heads);
        g4_num_lin_layers = num_lin_layers;
        g4_lin_conv_heads = (uint32_t*)calloc(num_lin_layers, sizeof(uint32_t));

        g4_qgate          = alloc_shared((size_t)n_heads * head_dim * 2u * sizeof(float));
        g4_q              = alloc_shared((size_t)n_heads * head_dim * sizeof(float));
        g4_gate           = alloc_shared((size_t)n_heads * head_dim * sizeof(float));
        g4_k              = alloc_shared((size_t)kv_dim * sizeof(float));
        g4_v              = alloc_shared((size_t)kv_dim * sizeof(float));
        g4_attn_out       = alloc_shared((size_t)n_heads * head_dim * sizeof(float));
        g4_k_cache        = alloc_shared((size_t)num_full_layers * max_seq * kv_dim * sizeof(float));
        g4_v_cache        = alloc_shared((size_t)num_full_layers * max_seq * kv_dim * sizeof(float));
        g4_idx_qk         = alloc_shared((size_t)(idx_n_heads + 1u) * idx_head_dim * sizeof(float));
        g4_idx_raw_k      = alloc_shared((size_t)num_full_layers * max_seq * idx_head_dim * sizeof(float));
        g4_idx_block_k    = alloc_shared((size_t)num_full_layers * max_blks * idx_head_dim * sizeof(float));
        g4_idx_sel_pos    = alloc_shared((size_t)(idx_budget + idx_compress + 8u) * sizeof(uint32_t));
        g4_idx_sel_count  = alloc_shared(sizeof(uint32_t));

        g4_router         = alloc_shared((size_t)num_experts * sizeof(float));
        g4_top_idx        = alloc_shared((size_t)top_k * sizeof(uint32_t));
        g4_top_w          = alloc_shared((size_t)top_k * sizeof(float));
        g4_moe_act        = alloc_shared((size_t)top_k * moe_inter * sizeof(float));
        g4_sh_gate        = alloc_shared((size_t)shared_inter * sizeof(float));
        g4_sh_up          = alloc_shared((size_t)shared_inter * sizeof(float));
        g4_sh_out         = alloc_shared((size_t)dim * sizeof(float));

        g4_argmax_val     = alloc_shared(1024 * sizeof(float));
        g4_argmax_idx     = alloc_shared(1024 * sizeof(uint32_t));
        g4_out_token      = alloc_shared(sizeof(uint32_t));
    }
    return 0;
}

void metal_qwen4_reset_state(void) {
    if (g4_ple_conv_state) memset(g4_ple_conv_state.contents, 0, g4_ple_conv_state.length);
    g4_ple_conv_head = 0;
    if (g4_lin_conv_state) memset(g4_lin_conv_state.contents, 0, g4_lin_conv_state.length);
    if (g4_lin_ssm_state)  memset(g4_lin_ssm_state.contents, 0, g4_lin_ssm_state.length);
    if (g4_lin_conv_heads && g4_num_lin_layers > 0) {
        memset(g4_lin_conv_heads, 0, g4_num_lin_layers * sizeof(uint32_t));
    }
    if (g4_k_cache)     memset(g4_k_cache.contents, 0, g4_k_cache.length);
    if (g4_v_cache)     memset(g4_v_cache.contents, 0, g4_v_cache.length);
    if (g4_idx_raw_k)   memset(g4_idx_raw_k.contents, 0, g4_idx_raw_k.length);
    if (g4_idx_block_k) memset(g4_idx_block_k.contents, 0, g4_idx_block_k.length);
}

void metal_qwen4_free_state(void) {
    g4_h = nil; g4_hc_normed = nil; g4_hc_down = nil; g4_hc_up = nil; g4_hc_inject = nil;
    g4_x = nil; g4_block_out = nil; g4_logits = nil;
    g4_ple_emb = nil; g4_ple_key = nil; g4_ple_val = nil; g4_ple_query = nil;
    g4_ple_gated = nil; g4_ple_conv_in = nil; g4_ple_conv_state = nil;
    g4_qkv = nil; g4_conv_out = nil; g4_z = nil; g4_a = nil; g4_b = nil; g4_ssm_y = nil;
    g4_lin_conv_state = nil; g4_lin_ssm_state = nil;
    if (g4_lin_conv_heads) { free(g4_lin_conv_heads); g4_lin_conv_heads = NULL; }
    g4_num_lin_layers = 0;
    g4_qgate = nil; g4_q = nil; g4_gate = nil; g4_k = nil; g4_v = nil; g4_attn_out = nil;
    g4_k_cache = nil; g4_v_cache = nil; g4_idx_qk = nil; g4_idx_raw_k = nil;
    g4_idx_block_k = nil; g4_idx_sel_pos = nil; g4_idx_sel_count = nil;
    g4_router = nil; g4_top_idx = nil; g4_top_w = nil; g4_moe_act = nil;
    g4_sh_gate = nil; g4_sh_up = nil; g4_sh_out = nil;
    g4_argmax_val = nil; g4_argmax_idx = nil; g4_out_token = nil;
    g4b_cap = 0;
    g4b_h = nil; g4b_hc_normed = nil; g4b_hc_down = nil; g4b_hc_up = nil; g4b_hc_inject = nil;
    g4b_x = nil; g4b_block_out = nil;
    g4b_ple_emb = nil; g4b_ple_key = nil; g4b_ple_val = nil; g4b_ple_query = nil;
    g4b_ple_gated = nil; g4b_ple_conv_in = nil;
    g4b_qkv = nil; g4b_conv_out = nil; g4b_z = nil; g4b_a = nil; g4b_b = nil; g4b_ssm_y = nil;
    g4b_qgate = nil; g4b_q = nil; g4b_gate = nil; g4b_k = nil; g4b_v = nil; g4b_attn_out = nil;
    g4b_idx_qk = nil; g4b_router = nil; g4b_top_idx = nil; g4b_top_w = nil; g4b_moe_act = nil;
    g4b_sh_gate = nil; g4b_sh_out = nil;
}

static inline void encode_gemv_ex(
    id<MTLComputeCommandEncoder> enc,
    const q4_tensor_ref_t* t,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    size_t y_off,
    float silu_scale
) {
    uint32_t rows = t->rows;
    uint32_t cols = t->cols;
    MTLSize grid = MTLSizeMake((rows + 7u) / 8u, 1, 1);
    MTLSize tg   = MTLSizeMake(128, 1, 1);

    if (t->kind == Q4_KIND_MXFP8) {
        [enc setComputePipelineState:p_q4_gemv_mxfp8];
        [enc setBuffer:(__bridge id<MTLBuffer>)t->w_buf offset:t->w_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)t->s_buf offset:t->s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:y_buf offset:y_off atIndex:3];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&silu_scale length:sizeof(float) atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    } else if (t->kind == Q4_KIND_BF16) {
        [enc setComputePipelineState:p_q4_gemv_bf16];
        [enc setBuffer:(__bridge id<MTLBuffer>)t->w_buf offset:t->w_off atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
}

static inline void encode_gemv(
    id<MTLComputeCommandEncoder> enc,
    const q4_tensor_ref_t* t,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf
) {
    encode_gemv_ex(enc, t, x_buf, y_buf, 0, 0.0f);
}

static inline void encode_grouped_rmsnorm(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src,
    metal_buffer_t weight,
    id<MTLBuffer> dst,
    uint32_t hc_count,
    uint32_t dim,
    float eps
) {
    [enc setComputePipelineState:p_q4_grouped_rmsnorm];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weight offset:0 atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&eps length:sizeof(float) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(hc_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void encode_gated_residual(
    id<MTLComputeCommandEncoder> enc,
    const q4_hc_weights_t* hc,
    uint32_t dim,
    uint32_t hc_count,
    uint32_t hc_lowrank,
    float eps
) {
    (void)hc_lowrank;
    encode_grouped_rmsnorm(enc, g4_h, hc->hc_norm, g4_hc_normed, hc_count, dim, eps);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // down_proj (with fused silu(x / hc_count)) and inject_proj execute CONCURRENTLY!
    float inv_hc = 1.0f / (float)hc_count;
    encode_gemv_ex(enc, &hc->down_proj, g4_hc_normed, g4_hc_down, 0, inv_hc);
    uint32_t do_inj = hc->use_combine ? 1u : 0u;
    if (hc->use_combine) {
        encode_gemv(enc, &hc->inject_proj, g4_hc_normed, g4_hc_inject);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    encode_gemv(enc, &hc->up_proj, g4_hc_down, g4_hc_up);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:p_q4_hc_combine];
    [enc setBuffer:g4_hc_normed offset:0 atIndex:0];
    [enc setBuffer:g4_hc_up offset:0 atIndex:1];
    [enc setBuffer:g4_x offset:0 atIndex:2];
    [enc setBuffer:g4_hc_inject offset:0 atIndex:3];
    [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
    [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:5];
    [enc setBytes:&do_inj length:sizeof(uint32_t) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline void encode_hc_inject(
    id<MTLComputeCommandEncoder> enc,
    uint32_t dim,
    uint32_t hc_count
) {
    uint32_t total = dim * hc_count;
    [enc setComputePipelineState:p_q4_hc_inject];
    [enc setBuffer:g4_h offset:0 atIndex:0];
    [enc setBuffer:g4_block_out offset:0 atIndex:1];
    [enc setBuffer:g4_hc_inject offset:0 atIndex:2];
    [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

int metal_qwen4_forward(
    const float* emb,
    const float* ple_emb,
    int32_t pos,
    bool compute_logits,
    float* out_logits,
    uint32_t* out_token,
    const q4_model_weights_t* m
) {
    if (!metal_qwen4_is_available() || !g4_h || !emb || !m) return -1;

    const uint32_t dim          = m->dim;
    const uint32_t hc_count     = m->hc_count;
    const uint32_t hc_dim       = dim * hc_count;
    const uint32_t hc_lowrank   = m->hc_lowrank;
    const uint32_t moe_inter    = m->moe_inter;
    const uint32_t shared_inter = m->shared_inter;
    const uint32_t num_experts  = m->num_experts;
    const uint32_t top_k        = m->top_k;
    const uint32_t lin_nk       = m->lin_nk;
    const uint32_t lin_nv       = m->lin_nv;
    const uint32_t lin_dk       = m->lin_dk;
    const uint32_t lin_dv       = m->lin_dv;
    const uint32_t key_dim      = lin_nk * lin_dk;
    const uint32_t val_dim      = lin_nv * lin_dv;
    const uint32_t conv_dim     = key_dim * 2u + val_dim;
    const uint32_t k_state      = (m->lin_conv_k > 1u) ? (m->lin_conv_k - 1u) : 3u;
    const uint32_t n_heads      = m->n_heads;
    const uint32_t n_kv         = m->n_kv_heads;
    const uint32_t head_dim     = m->head_dim;
    const uint32_t kv_dim       = n_kv * head_dim;
    const uint32_t kv_mul       = n_heads / n_kv;
    const uint32_t rot_dim      = m->rotary_dim;
    const uint32_t idx_nh       = m->idx_n_heads;
    const uint32_t idx_d        = m->idx_head_dim;
    const uint32_t idx_budget   = m->idx_budget;
    const uint32_t idx_comp     = m->idx_compress;
    const uint32_t max_seq      = m->max_seq;
    const uint32_t max_blks     = (max_seq + idx_comp - 1u) / idx_comp;
    const uint32_t vocab        = m->vocab_size;
    const float    eps          = m->eps;
    const uint32_t gate_sigm    = m->gate_is_sigmoid ? 1u : 0u;
    const uint32_t upos         = (uint32_t)pos;
    const uint32_t kv_len       = upos + 1u;

    // Copy tiny CPU-computed embeddings (8 KB each) into shared GPU buffers
    memcpy(g4_x.contents, emb, (size_t)dim * sizeof(float));
    if (ple_emb) {
        memcpy(g4_ple_emb.contents, ple_emb, (size_t)dim * sizeof(float));
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [q4_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1. Tile emb [dim] -> h [hc_count * dim]
        [enc setComputePipelineState:p_q4_tile_embed];
        [enc setBuffer:g4_x offset:0 atIndex:0];
        [enc setBuffer:g4_h offset:0 atIndex:1];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. 40 hybrid decoder layers
        for (uint32_t l = 0; l < m->num_layers; l++) {
            const q4_layer_weights_t* layer = &m->layers[l];

            // 2a. Optional PLE layer (key_proj, value_proj, norm_query run concurrently!)
            if (layer->ple.present && ple_emb) {
                encode_gemv(enc, &layer->ple.key_proj, g4_ple_emb, g4_ple_key);
                encode_gemv(enc, &layer->ple.value_proj, g4_ple_emb, g4_ple_val);
                encode_grouped_rmsnorm(enc, g4_h, layer->ple.norm_query, g4_ple_query, hc_count, dim, eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_grouped_rmsnorm(enc, g4_ple_key, layer->ple.norm_key, g4_ple_key, hc_count, dim, eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_ple_gate];
                [enc setBuffer:g4_ple_key offset:0 atIndex:0];
                [enc setBuffer:g4_ple_query offset:0 atIndex:1];
                [enc setBuffer:g4_ple_val offset:0 atIndex:2];
                [enc setBuffer:g4_ple_gated offset:0 atIndex:3];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hc_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_grouped_rmsnorm(enc, g4_ple_gated, layer->ple.norm_conv, g4_ple_conv_in, hc_count, dim, eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t p_head = g4_ple_conv_head;
                uint32_t p_slen = layer->ple.state_len;
                uint32_t p_dil  = layer->ple.dilation;
                [enc setComputePipelineState:p_q4_ple_conv_add];
                [enc setBuffer:g4_h offset:0 atIndex:0];
                [enc setBuffer:g4_ple_gated offset:0 atIndex:1];
                [enc setBuffer:g4_ple_conv_in offset:0 atIndex:2];
                [enc setBuffer:g4_ple_conv_state offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->ple.conv_w offset:0 atIndex:4];
                [enc setBytes:&hc_dim length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&p_slen length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&p_dil length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&p_head length:sizeof(uint32_t) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                g4_ple_conv_head = (g4_ple_conv_head + 1u) % p_slen;
            }

            // 2b. Attention HyperConnection
            encode_gated_residual(enc, &layer->attn_hc, dim, hc_count, hc_lowrank, eps);

            // 2c. Sequence mixer
            if (layer->is_linear) {
                uint32_t sidx = (uint32_t)layer->state_idx;
                size_t conv_off = (size_t)sidx * k_state * conv_dim * sizeof(float);
                size_t ssm_off  = (size_t)sidx * lin_nv * lin_dv * lin_dk * sizeof(float);
                uint32_t l_head = g4_lin_conv_heads[sidx];
                uint32_t repeat_fac = lin_nv / lin_nk;

                // All 4 input projections execute CONCURRENTLY!
                encode_gemv(enc, &layer->in_proj_qkv, g4_x, g4_qkv);
                encode_gemv(enc, &layer->in_proj_z,   g4_x, g4_z);
                encode_gemv(enc, &layer->in_proj_a,   g4_x, g4_a);
                encode_gemv(enc, &layer->in_proj_b,   g4_x, g4_b);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_lin_conv_silu];
                [enc setBuffer:g4_qkv offset:0 atIndex:0];
                [enc setBuffer:g4_lin_conv_state offset:conv_off atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->conv_w offset:0 atIndex:2];
                [enc setBuffer:g4_conv_out offset:0 atIndex:3];
                [enc setBytes:&conv_dim length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&k_state length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&l_head length:sizeof(uint32_t) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                g4_lin_conv_heads[sidx] = (l_head + 1u) % k_state;
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_lin_norm_qk];
                [enc setBuffer:g4_conv_out offset:0 atIndex:0];
                [enc setBytes:&key_dim length:sizeof(uint32_t) atIndex:1];
                [enc setBytes:&lin_dk length:sizeof(uint32_t) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(lin_nk, 1, 1) threadsPerThreadgroup:MTLSizeMake(lin_dk, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_lin_delta_step];
                [enc setBuffer:g4_conv_out offset:0 atIndex:0];
                [enc setBuffer:g4_z offset:0 atIndex:1];
                [enc setBuffer:g4_a offset:0 atIndex:2];
                [enc setBuffer:g4_b offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->a_log offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->dt_bias offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->lin_norm_w offset:0 atIndex:6];
                [enc setBuffer:g4_lin_ssm_state offset:ssm_off atIndex:7];
                [enc setBuffer:g4_ssm_y offset:0 atIndex:8];
                [enc setBytes:&key_dim length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&lin_dk length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&lin_dv length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&repeat_fac length:sizeof(uint32_t) atIndex:12];
                [enc setBytes:&eps length:sizeof(float) atIndex:13];
                [enc setBytes:&gate_sigm length:sizeof(uint32_t) atIndex:14];
                [enc dispatchThreadgroups:MTLSizeMake(lin_nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(lin_dv, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemv(enc, &layer->lin_out_proj, g4_ssm_y, g4_block_out);
            } else {
                uint32_t fidx = (uint32_t)layer->state_idx;
                size_t kv_off    = (size_t)fidx * max_seq * kv_dim * sizeof(float);
                size_t raw_k_off = (size_t)fidx * max_seq * idx_d * sizeof(float);
                size_t blk_k_off = (size_t)fidx * max_blks * idx_d * sizeof(float);
                uint32_t use_sel = (idx_budget > 0 && kv_len > idx_budget) ? 1u : 0u;

                // Q, K, V, and QSA Indexer projections execute CONCURRENTLY!
                encode_gemv(enc, &layer->q_proj, g4_x, g4_qgate);
                encode_gemv(enc, &layer->k_proj, g4_x, g4_k);
                encode_gemv(enc, &layer->v_proj, g4_x, g4_v);
                if (use_sel) {
                    encode_gemv(enc, &layer->idx_qk_proj, g4_x, g4_idx_qk);
                } else {
                    // Only compute raw_k rows (last idx_d rows) when within budget
                    q4_tensor_ref_t raw_k_ref = layer->idx_qk_proj;
                    size_t row_bytes = (size_t)raw_k_ref.cols * 2u; // BF16
                    raw_k_ref.w_off += (size_t)(idx_nh * idx_d) * row_bytes;
                    raw_k_ref.rows = idx_d;
                    encode_gemv_ex(enc, &raw_k_ref, g4_x, g4_idx_qk, (size_t)(idx_nh * idx_d) * sizeof(float), 0.0f);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Full attn prep and QSA cache update run CONCURRENTLY!
                [enc setComputePipelineState:p_q4_full_attn_prep];
                [enc setBuffer:g4_qgate offset:0 atIndex:0];
                [enc setBuffer:g4_k offset:0 atIndex:1];
                [enc setBuffer:g4_v offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->q_norm offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->k_norm offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_cos offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_sin offset:0 atIndex:6];
                [enc setBuffer:g4_q offset:0 atIndex:7];
                [enc setBuffer:g4_gate offset:0 atIndex:8];
                [enc setBuffer:g4_k_cache offset:kv_off atIndex:9];
                [enc setBuffer:g4_v_cache offset:kv_off atIndex:10];
                [enc setBytes:&n_heads length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&n_kv length:sizeof(uint32_t) atIndex:12];
                [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:13];
                [enc setBytes:&rot_dim length:sizeof(uint32_t) atIndex:14];
                [enc setBytes:&upos length:sizeof(uint32_t) atIndex:15];
                [enc setBytes:&eps length:sizeof(float) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads + n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

                [enc setComputePipelineState:p_q4_qsa_update_block];
                [enc setBuffer:g4_idx_qk offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->idx_k_norm offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_cos offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_sin offset:0 atIndex:3];
                [enc setBuffer:g4_idx_raw_k offset:raw_k_off atIndex:4];
                [enc setBuffer:g4_idx_block_k offset:blk_k_off atIndex:5];
                [enc setBytes:&idx_nh length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&idx_d length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&rot_dim length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&idx_comp length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&upos length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&eps length:sizeof(float) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_d, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (use_sel) {
                    [enc setComputePipelineState:p_q4_qsa_select_blocks];
                    [enc setBuffer:g4_idx_qk offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)layer->idx_q_norm offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_cos offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_sin offset:0 atIndex:3];
                    [enc setBuffer:g4_idx_block_k offset:blk_k_off atIndex:4];
                    [enc setBuffer:g4_idx_sel_pos offset:0 atIndex:5];
                    [enc setBuffer:g4_idx_sel_count offset:0 atIndex:6];
                    [enc setBytes:&idx_nh length:sizeof(uint32_t) atIndex:7];
                    [enc setBytes:&idx_d length:sizeof(uint32_t) atIndex:8];
                    [enc setBytes:&rot_dim length:sizeof(uint32_t) atIndex:9];
                    [enc setBytes:&idx_comp length:sizeof(uint32_t) atIndex:10];
                    [enc setBytes:&idx_budget length:sizeof(uint32_t) atIndex:11];
                    [enc setBytes:&upos length:sizeof(uint32_t) atIndex:12];
                    [enc setBytes:&eps length:sizeof(float) atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                float attn_scale = 1.0f / sqrtf((float)head_dim);
                [enc setComputePipelineState:p_q4_full_attn_gqa_gate];
                [enc setBuffer:g4_q offset:0 atIndex:0];
                [enc setBuffer:g4_gate offset:0 atIndex:1];
                [enc setBuffer:g4_k_cache offset:kv_off atIndex:2];
                [enc setBuffer:g4_v_cache offset:kv_off atIndex:3];
                [enc setBuffer:g4_idx_sel_pos offset:0 atIndex:4];
                [enc setBuffer:g4_idx_sel_count offset:0 atIndex:5];
                [enc setBuffer:g4_attn_out offset:0 atIndex:6];
                [enc setBytes:&n_kv length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&kv_mul length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&kv_len length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&use_sel length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&attn_scale length:sizeof(float) atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemv(enc, &layer->o_proj, g4_attn_out, g4_block_out);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_hc_inject(enc, dim, hc_count);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2d. MLP HyperConnection
            encode_gated_residual(enc, &layer->mlp_hc, dim, hc_count, hc_lowrank, eps);

            // 2e. Sparse MoE + Shared Expert: moe_gate and fused shared_gate_up run CONCURRENTLY!
            encode_gemv(enc, &layer->moe_gate, g4_x, g4_router);
            [enc setComputePipelineState:p_q4_shared_gate_up_mxfp8];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_gate.w_buf offset:layer->shared_gate.w_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_gate.s_buf offset:layer->shared_gate.s_off atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_up.w_buf offset:layer->shared_up.w_off atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_up.s_buf offset:layer->shared_up.s_off atIndex:3];
            [enc setBuffer:g4_x offset:0 atIndex:4];
            [enc setBuffer:g4_sh_gate offset:0 atIndex:5];
            [enc setBytes:&shared_inter length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((shared_inter + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Top-K selection AND shared_down run CONCURRENTLY!
            [enc setComputePipelineState:p_q4_moe_topk_softmax];
            [enc setBuffer:g4_router offset:0 atIndex:0];
            [enc setBuffer:g4_top_idx offset:0 atIndex:1];
            [enc setBuffer:g4_top_w offset:0 atIndex:2];
            [enc setBytes:&num_experts length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            encode_gemv(enc, &layer->shared_down, g4_sh_gate, g4_sh_out);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_q4_moe_gate_up_nvfp4];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.w_buf offset:layer->moe_experts_gate_up.w_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.s_buf offset:layer->moe_experts_gate_up.s_off atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.gs_buf offset:layer->moe_experts_gate_up.gs_off atIndex:2];
            [enc setBuffer:g4_x offset:0 atIndex:3];
            [enc setBuffer:g4_top_idx offset:0 atIndex:4];
            [enc setBuffer:g4_moe_act offset:0 atIndex:5];
            [enc setBytes:&moe_inter length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((moe_inter + 3u) / 4u, top_k, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_q4_moe_down_nvfp4];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.w_buf offset:layer->moe_experts_down.w_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.s_buf offset:layer->moe_experts_down.s_off atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.gs_buf offset:layer->moe_experts_down.gs_off atIndex:2];
            [enc setBuffer:g4_moe_act offset:0 atIndex:3];
            [enc setBuffer:g4_top_idx offset:0 atIndex:4];
            [enc setBuffer:g4_top_w offset:0 atIndex:5];
            [enc setBuffer:g4_block_out offset:0 atIndex:6];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&moe_inter length:sizeof(uint32_t) atIndex:8];
            [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Fused shared expert gated add + HC residual inject!
            [enc setComputePipelineState:p_q4_shared_add_inject];
            [enc setBuffer:g4_h offset:0 atIndex:0];
            [enc setBuffer:g4_block_out offset:0 atIndex:1];
            [enc setBuffer:g4_sh_out offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_expert_gate offset:0 atIndex:3];
            [enc setBuffer:g4_x offset:0 atIndex:4];
            [enc setBuffer:g4_hc_inject offset:0 atIndex:5];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (compute_logits) {
            // 3. Final hyper-connection mixer -> g4_x
            encode_gated_residual(enc, &m->final_mixer, dim, hc_count, hc_lowrank, eps);

            // 4. LM Head -> g4_logits
            encode_gemv(enc, &m->lm_head, g4_x, g4_logits);

            // 5. Optional GPU argmax
            if (out_token != NULL) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t n_tgs = 256u;
                [enc setComputePipelineState:p_q4_argmax_stage1];
                [enc setBuffer:g4_logits offset:0 atIndex:0];
                [enc setBuffer:g4_argmax_val offset:0 atIndex:1];
                [enc setBuffer:g4_argmax_idx offset:0 atIndex:2];
                [enc setBytes:&vocab length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_argmax_stage2];
                [enc setBuffer:g4_argmax_val offset:0 atIndex:0];
                [enc setBuffer:g4_argmax_idx offset:0 atIndex:1];
                [enc setBuffer:g4_out_token offset:0 atIndex:2];
                [enc setBytes:&n_tgs length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    if (compute_logits) {
        if (out_token != NULL) {
            *out_token = *(const uint32_t*)g4_out_token.contents;
        }
        if (out_logits != NULL) {
            memcpy(out_logits, g4_logits.contents, (size_t)vocab * sizeof(float));
        }
    }
    return 0;
}

static void ensure_q4_batch_buffers(uint32_t B, const q4_model_weights_t* m) {
    if (B <= g4b_cap) return;
    uint32_t cap = B < 32u ? 32u : B;
    uint32_t dim = m->dim;
    uint32_t hc_dim = m->hc_count * dim;
    uint32_t key_dim = m->lin_nk * m->lin_dk;
    uint32_t val_dim = m->lin_nv * m->lin_dv;
    uint32_t conv_dim = key_dim * 2u + val_dim;
    uint32_t attn_dim = m->n_heads * m->head_dim;
    uint32_t kv_dim = m->n_kv_heads * m->head_dim;

    g4b_h           = alloc_shared((size_t)cap * hc_dim * sizeof(float));
    g4b_hc_normed   = alloc_shared((size_t)cap * hc_dim * sizeof(float));
    g4b_hc_down     = alloc_shared((size_t)cap * m->hc_lowrank * sizeof(float));
    g4b_hc_up       = alloc_shared((size_t)cap * hc_dim * sizeof(float));
    g4b_hc_inject   = alloc_shared((size_t)cap * m->hc_count * sizeof(float));
    g4b_x           = alloc_shared((size_t)cap * dim * sizeof(float));
    g4b_block_out   = alloc_shared((size_t)cap * dim * sizeof(float));
    g4b_ple_emb     = alloc_shared((size_t)cap * dim * sizeof(float));
    g4b_ple_key     = alloc_shared((size_t)cap * hc_dim * sizeof(float));
    g4b_ple_val     = alloc_shared((size_t)cap * dim * sizeof(float));
    g4b_ple_query   = alloc_shared((size_t)cap * hc_dim * sizeof(float));
    g4b_ple_gated   = alloc_shared((size_t)cap * hc_dim * sizeof(float));
    g4b_ple_conv_in = alloc_shared((size_t)cap * hc_dim * sizeof(float));
    g4b_qkv         = alloc_shared((size_t)cap * conv_dim * sizeof(float));
    g4b_conv_out    = alloc_shared((size_t)cap * conv_dim * sizeof(float));
    g4b_z           = alloc_shared((size_t)cap * val_dim * sizeof(float));
    g4b_a           = alloc_shared((size_t)cap * m->lin_nv * sizeof(float));
    g4b_b           = alloc_shared((size_t)cap * m->lin_nv * sizeof(float));
    g4b_ssm_y       = alloc_shared((size_t)cap * val_dim * sizeof(float));
    g4b_qgate       = alloc_shared((size_t)cap * attn_dim * 2u * sizeof(float));
    g4b_q           = alloc_shared((size_t)cap * attn_dim * sizeof(float));
    g4b_gate        = alloc_shared((size_t)cap * attn_dim * sizeof(float));
    g4b_k           = alloc_shared((size_t)cap * kv_dim * sizeof(float));
    g4b_v           = alloc_shared((size_t)cap * kv_dim * sizeof(float));
    g4b_attn_out    = alloc_shared((size_t)cap * attn_dim * sizeof(float));
    g4b_idx_qk      = alloc_shared((size_t)cap * m->idx_head_dim * sizeof(float));
    g4b_router      = alloc_shared((size_t)cap * m->num_experts * sizeof(float));
    g4b_top_idx     = alloc_shared((size_t)cap * m->top_k * sizeof(uint32_t));
    g4b_top_w       = alloc_shared((size_t)cap * m->top_k * sizeof(float));
    g4b_moe_act     = alloc_shared((size_t)cap * m->top_k * m->moe_inter * sizeof(float));
    g4b_sh_gate     = alloc_shared((size_t)cap * m->shared_inter * sizeof(float));
    g4b_sh_out      = alloc_shared((size_t)cap * dim * sizeof(float));
    g4b_exp_offsets = alloc_shared((size_t)(m->num_experts + 1u) * sizeof(uint32_t));
    g4b_exp_counts  = alloc_shared((size_t)m->num_experts * sizeof(uint32_t));
    g4b_exp_pairs   = alloc_shared((size_t)cap * m->top_k * sizeof(uint32_t));
    g4b_moe_down_slots = alloc_shared((size_t)cap * m->top_k * dim * sizeof(float));
    g4b_cap         = cap;
}

static inline void encode_gemm_b(
    id<MTLComputeCommandEncoder> enc,
    const q4_tensor_ref_t* t,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> y_buf,
    uint32_t B,
    float silu_scale
) {
    uint32_t rows = t->rows;
    uint32_t cols = t->cols;
    MTLSize grid = MTLSizeMake((rows + 3u) / 4u, (B + 7u) / 8u, 1);
    MTLSize tg   = MTLSizeMake(128, 1, 1);
    if (t->kind == Q4_KIND_MXFP8) {
        [enc setComputePipelineState:p_q4_gemm_mxfp8];
        [enc setBuffer:(__bridge id<MTLBuffer>)t->w_buf offset:t->w_off atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)t->s_buf offset:t->s_off atIndex:1];
        [enc setBuffer:x_buf offset:0 atIndex:2];
        [enc setBuffer:y_buf offset:0 atIndex:3];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&B length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&silu_scale length:sizeof(float) atIndex:7];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    } else if (t->kind == Q4_KIND_BF16) {
        uint32_t y_stride = rows;
        [enc setComputePipelineState:p_q4_gemm_bf16];
        [enc setBuffer:(__bridge id<MTLBuffer>)t->w_buf offset:t->w_off atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:y_buf offset:0 atIndex:2];
        [enc setBytes:&rows length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cols length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&B length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&y_stride length:sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
}

static inline void encode_grouped_rmsnorm_b(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src,
    metal_buffer_t weight,
    id<MTLBuffer> dst,
    uint32_t hc_count,
    uint32_t dim,
    uint32_t B,
    float eps
) {
    [enc setComputePipelineState:p_q4_grouped_rmsnorm_b];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)weight offset:0 atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
    [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:4];
    [enc setBytes:&eps length:sizeof(float) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(hc_count, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void encode_gated_residual_b(
    id<MTLComputeCommandEncoder> enc,
    const q4_hc_weights_t* hc,
    uint32_t dim,
    uint32_t hc_count,
    uint32_t B,
    float eps
) {
    encode_grouped_rmsnorm_b(enc, g4b_h, hc->hc_norm, g4b_hc_normed, hc_count, dim, B, eps);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    float inv_hc = 1.0f / (float)hc_count;
    encode_gemm_b(enc, &hc->down_proj, g4b_hc_normed, g4b_hc_down, B, inv_hc);
    uint32_t do_inj = hc->use_combine ? 1u : 0u;
    if (hc->use_combine) {
        encode_gemm_b(enc, &hc->inject_proj, g4b_hc_normed, g4b_hc_inject, B, 0.0f);
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    encode_gemm_b(enc, &hc->up_proj, g4b_hc_down, g4b_hc_up, B, 0.0f);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:p_q4_hc_combine_batch];
    [enc setBuffer:g4b_hc_normed offset:0 atIndex:0];
    [enc setBuffer:g4b_hc_up offset:0 atIndex:1];
    [enc setBuffer:g4b_x offset:0 atIndex:2];
    [enc setBuffer:g4b_hc_inject offset:0 atIndex:3];
    [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
    [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:5];
    [enc setBytes:&do_inj length:sizeof(uint32_t) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

int metal_qwen4_prefill_batch(
    const float* embs,
    const float* ple_embs,
    int32_t start_pos,
    uint32_t batch_size,
    bool compute_logits,
    float* out_logits,
    const q4_model_weights_t* m
) {
    if (!metal_qwen4_is_available() || !p_q4_gemm_mxfp8 || !embs || !m || batch_size == 0) return -1;
    // Sparse QSA path (pos >= idx_budget) falls back to single-token exact QSA forward
    if (m->idx_budget > 0 && (uint32_t)start_pos + batch_size > m->idx_budget) {
        return -2;
    }

    const uint32_t B            = batch_size;
    const uint32_t dim          = m->dim;
    const uint32_t hc_count     = m->hc_count;
    const uint32_t hc_dim       = dim * hc_count;
    const uint32_t hc_lowrank   = m->hc_lowrank;
    const uint32_t moe_inter    = m->moe_inter;
    const uint32_t shared_inter = m->shared_inter;
    const uint32_t num_experts  = m->num_experts;
    const uint32_t top_k        = m->top_k;
    const uint32_t lin_nk       = m->lin_nk;
    const uint32_t lin_nv       = m->lin_nv;
    const uint32_t lin_dk       = m->lin_dk;
    const uint32_t lin_dv       = m->lin_dv;
    const uint32_t key_dim      = lin_nk * lin_dk;
    const uint32_t val_dim      = lin_nv * lin_dv;
    const uint32_t conv_dim     = key_dim * 2u + val_dim;
    const uint32_t k_state      = (m->lin_conv_k > 1u) ? (m->lin_conv_k - 1u) : 3u;
    const uint32_t n_heads      = m->n_heads;
    const uint32_t n_kv         = m->n_kv_heads;
    const uint32_t head_dim     = m->head_dim;
    const uint32_t kv_dim       = n_kv * head_dim;
    const uint32_t kv_mul       = n_heads / n_kv;
    const uint32_t rot_dim      = m->rotary_dim;
    const uint32_t idx_nh       = m->idx_n_heads;
    const uint32_t idx_d        = m->idx_head_dim;
    const uint32_t idx_comp     = m->idx_compress;
    const uint32_t max_seq      = m->max_seq;
    const uint32_t max_blks     = (max_seq + idx_comp - 1u) / idx_comp;
    const uint32_t vocab        = m->vocab_size;
    const float    eps          = m->eps;
    const uint32_t gate_sigm    = m->gate_is_sigmoid ? 1u : 0u;
    const uint32_t upos0        = (uint32_t)start_pos;

    @autoreleasepool {
        ensure_q4_batch_buffers(B, m);
        memcpy(g4b_x.contents, embs, (size_t)B * dim * sizeof(float));
        if (ple_embs) {
            memcpy(g4b_ple_emb.contents, ple_embs, (size_t)B * dim * sizeof(float));
        }

        id<MTLCommandBuffer> cmd = [q4_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1. Tile B embeddings -> g4b_h
        [enc setComputePipelineState:p_q4_tile_embed_batch];
        [enc setBuffer:g4b_x offset:0 atIndex:0];
        [enc setBuffer:g4b_h offset:0 atIndex:1];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. 40 hybrid decoder layers
        for (uint32_t l = 0; l < m->num_layers; l++) {
            const q4_layer_weights_t* layer = &m->layers[l];

            // 2a. Optional PLE layer
            if (layer->ple.present && ple_embs) {
                encode_gemm_b(enc, &layer->ple.key_proj, g4b_ple_emb, g4b_ple_key, B, 0.0f);
                encode_gemm_b(enc, &layer->ple.value_proj, g4b_ple_emb, g4b_ple_val, B, 0.0f);
                encode_grouped_rmsnorm_b(enc, g4b_h, layer->ple.norm_query, g4b_ple_query, hc_count, dim, B, eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_grouped_rmsnorm_b(enc, g4b_ple_key, layer->ple.norm_key, g4b_ple_key, hc_count, dim, B, eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_ple_gate_batch];
                [enc setBuffer:g4b_ple_key offset:0 atIndex:0];
                [enc setBuffer:g4b_ple_query offset:0 atIndex:1];
                [enc setBuffer:g4b_ple_val offset:0 atIndex:2];
                [enc setBuffer:g4b_ple_gated offset:0 atIndex:3];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(hc_count, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_grouped_rmsnorm_b(enc, g4b_ple_gated, layer->ple.norm_conv, g4b_ple_conv_in, hc_count, dim, B, eps);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t p_head = g4_ple_conv_head;
                uint32_t p_slen = layer->ple.state_len;
                uint32_t p_dil  = layer->ple.dilation;
                [enc setComputePipelineState:p_q4_ple_conv_add_batch];
                [enc setBuffer:g4b_h offset:0 atIndex:0];
                [enc setBuffer:g4b_ple_gated offset:0 atIndex:1];
                [enc setBuffer:g4b_ple_conv_in offset:0 atIndex:2];
                [enc setBuffer:g4_ple_conv_state offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->ple.conv_w offset:0 atIndex:4];
                [enc setBytes:&hc_dim length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&p_slen length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&p_dil length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&p_head length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                g4_ple_conv_head = (g4_ple_conv_head + B) % p_slen;
            }

            // 2b. Attention HyperConnection
            encode_gated_residual_b(enc, &layer->attn_hc, dim, hc_count, B, eps);

            // 2c. Sequence mixer
            if (layer->is_linear) {
                uint32_t sidx = (uint32_t)layer->state_idx;
                size_t conv_off = (size_t)sidx * k_state * conv_dim * sizeof(float);
                size_t ssm_off  = (size_t)sidx * lin_nv * lin_dv * lin_dk * sizeof(float);
                uint32_t l_head = g4_lin_conv_heads[sidx];
                uint32_t repeat_fac = lin_nv / lin_nk;

                encode_gemm_b(enc, &layer->in_proj_qkv, g4b_x, g4b_qkv, B, 0.0f);
                encode_gemm_b(enc, &layer->in_proj_z,   g4b_x, g4b_z,   B, 0.0f);
                encode_gemm_b(enc, &layer->in_proj_a,   g4b_x, g4b_a,   B, 0.0f);
                encode_gemm_b(enc, &layer->in_proj_b,   g4b_x, g4b_b,   B, 0.0f);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_lin_conv_silu_batch];
                [enc setBuffer:g4b_qkv offset:0 atIndex:0];
                [enc setBuffer:g4_lin_conv_state offset:conv_off atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->conv_w offset:0 atIndex:2];
                [enc setBuffer:g4b_conv_out offset:0 atIndex:3];
                [enc setBytes:&conv_dim length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&k_state length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&l_head length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                g4_lin_conv_heads[sidx] = (l_head + B) % k_state;
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_lin_norm_qk_batch];
                [enc setBuffer:g4b_conv_out offset:0 atIndex:0];
                [enc setBytes:&key_dim length:sizeof(uint32_t) atIndex:1];
                [enc setBytes:&conv_dim length:sizeof(uint32_t) atIndex:2];
                [enc setBytes:&lin_dk length:sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(lin_nk, B, 1) threadsPerThreadgroup:MTLSizeMake(lin_dk, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_lin_delta_batch];
                [enc setBuffer:g4b_conv_out offset:0 atIndex:0];
                [enc setBuffer:g4b_z offset:0 atIndex:1];
                [enc setBuffer:g4b_a offset:0 atIndex:2];
                [enc setBuffer:g4b_b offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->a_log offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->dt_bias offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->lin_norm_w offset:0 atIndex:6];
                [enc setBuffer:g4_lin_ssm_state offset:ssm_off atIndex:7];
                [enc setBuffer:g4b_ssm_y offset:0 atIndex:8];
                [enc setBytes:&key_dim length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&conv_dim length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&val_dim length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&lin_dk length:sizeof(uint32_t) atIndex:12];
                [enc setBytes:&lin_dv length:sizeof(uint32_t) atIndex:13];
                [enc setBytes:&lin_nv length:sizeof(uint32_t) atIndex:14];
                [enc setBytes:&repeat_fac length:sizeof(uint32_t) atIndex:15];
                [enc setBytes:&eps length:sizeof(float) atIndex:16];
                [enc setBytes:&gate_sigm length:sizeof(uint32_t) atIndex:17];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:18];
                [enc dispatchThreadgroups:MTLSizeMake(lin_nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(lin_dv, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemm_b(enc, &layer->lin_out_proj, g4b_ssm_y, g4b_block_out, B, 0.0f);
            } else {
                uint32_t fidx = (uint32_t)layer->state_idx;
                size_t kv_off    = (size_t)fidx * max_seq * kv_dim * sizeof(float);
                size_t raw_k_off = (size_t)fidx * max_seq * idx_d * sizeof(float);
                size_t blk_k_off = (size_t)fidx * max_blks * idx_d * sizeof(float);

                q4_tensor_ref_t raw_k_ref = layer->idx_qk_proj;
                raw_k_ref.w_off += (size_t)(idx_nh * idx_d) * (size_t)raw_k_ref.cols * 2u;
                raw_k_ref.rows = idx_d;

                encode_gemm_b(enc, &layer->q_proj, g4b_x, g4b_qgate,  B, 0.0f);
                encode_gemm_b(enc, &layer->k_proj, g4b_x, g4b_k,      B, 0.0f);
                encode_gemm_b(enc, &layer->v_proj, g4b_x, g4b_v,      B, 0.0f);
                encode_gemm_b(enc, &raw_k_ref,     g4b_x, g4b_idx_qk, B, 0.0f);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_full_attn_prep_batch];
                [enc setBuffer:g4b_qgate offset:0 atIndex:0];
                [enc setBuffer:g4b_k offset:0 atIndex:1];
                [enc setBuffer:g4b_v offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->q_norm offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->k_norm offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_cos offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_sin offset:0 atIndex:6];
                [enc setBuffer:g4b_q offset:0 atIndex:7];
                [enc setBuffer:g4b_gate offset:0 atIndex:8];
                [enc setBuffer:g4_k_cache offset:kv_off atIndex:9];
                [enc setBuffer:g4_v_cache offset:kv_off atIndex:10];
                [enc setBytes:&n_heads length:sizeof(uint32_t) atIndex:11];
                [enc setBytes:&n_kv length:sizeof(uint32_t) atIndex:12];
                [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:13];
                [enc setBytes:&rot_dim length:sizeof(uint32_t) atIndex:14];
                [enc setBytes:&upos0 length:sizeof(uint32_t) atIndex:15];
                [enc setBytes:&eps length:sizeof(float) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads + n_kv, B, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];

                [enc setComputePipelineState:p_q4_qsa_update_batch];
                [enc setBuffer:g4b_idx_qk offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->idx_k_norm offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_cos offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)m->rope_sin offset:0 atIndex:3];
                [enc setBuffer:g4_idx_raw_k offset:raw_k_off atIndex:4];
                [enc setBuffer:g4_idx_block_k offset:blk_k_off atIndex:5];
                [enc setBytes:&idx_d length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&rot_dim length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&idx_comp length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&upos0 length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&eps length:sizeof(float) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_d, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                float attn_scale = 1.0f / sqrtf((float)head_dim);
                [enc setComputePipelineState:p_q4_full_attn_gqa_batch];
                [enc setBuffer:g4b_q offset:0 atIndex:0];
                [enc setBuffer:g4b_gate offset:0 atIndex:1];
                [enc setBuffer:g4_k_cache offset:kv_off atIndex:2];
                [enc setBuffer:g4_v_cache offset:kv_off atIndex:3];
                [enc setBuffer:g4b_attn_out offset:0 atIndex:4];
                [enc setBytes:&n_heads length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&n_kv length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&kv_mul length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&head_dim length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&upos0 length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&attn_scale length:sizeof(float) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, B, 1) threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemm_b(enc, &layer->o_proj, g4b_attn_out, g4b_block_out, B, 0.0f);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_q4_hc_inject_batch];
            [enc setBuffer:g4b_h offset:0 atIndex:0];
            [enc setBuffer:g4b_block_out offset:0 atIndex:1];
            [enc setBuffer:g4b_hc_inject offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2d. MLP HyperConnection
            encode_gated_residual_b(enc, &layer->mlp_hc, dim, hc_count, B, eps);

            // 2e. Sparse MoE + Shared Expert
            encode_gemm_b(enc, &layer->moe_gate, g4b_x, g4b_router, B, 0.0f);
            [enc setComputePipelineState:p_q4_shared_gu_batch];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_gate.w_buf offset:layer->shared_gate.w_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_gate.s_buf offset:layer->shared_gate.s_off atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_up.w_buf offset:layer->shared_up.w_off atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_up.s_buf offset:layer->shared_up.s_off atIndex:3];
            [enc setBuffer:g4b_x offset:0 atIndex:4];
            [enc setBuffer:g4b_sh_gate offset:0 atIndex:5];
            [enc setBytes:&shared_inter length:sizeof(uint32_t) atIndex:6];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:7];
            [enc setBytes:&B length:sizeof(uint32_t) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((shared_inter + 3u) / 4u, (B + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_q4_moe_topk_batch];
            [enc setBuffer:g4b_router offset:0 atIndex:0];
            [enc setBuffer:g4b_top_idx offset:0 atIndex:1];
            [enc setBuffer:g4b_top_w offset:0 atIndex:2];
            [enc setBytes:&num_experts length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            encode_gemm_b(enc, &layer->shared_down, g4b_sh_gate, g4b_sh_out, B, 0.0f);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (p_q4_moe_group_experts && p_q4_moe_gate_up_grouped && p_q4_moe_down_grouped && p_q4_moe_red_sh_inj_batch &&
                num_experts <= 256u && (B * top_k) <= 1024u) {
                [enc setComputePipelineState:p_q4_moe_group_experts];
                [enc setBuffer:g4b_top_idx offset:0 atIndex:0];
                [enc setBuffer:g4b_exp_offsets offset:0 atIndex:1];
                [enc setBuffer:g4b_exp_counts offset:0 atIndex:2];
                [enc setBuffer:g4b_exp_pairs offset:0 atIndex:3];
                [enc setBytes:&B length:sizeof(uint32_t) atIndex:4];
                [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&num_experts length:sizeof(uint32_t) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_moe_gate_up_grouped];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.w_buf offset:layer->moe_experts_gate_up.w_off atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.s_buf offset:layer->moe_experts_gate_up.s_off atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.gs_buf offset:layer->moe_experts_gate_up.gs_off atIndex:2];
                [enc setBuffer:g4b_x offset:0 atIndex:3];
                [enc setBuffer:g4b_exp_offsets offset:0 atIndex:4];
                [enc setBuffer:g4b_exp_counts offset:0 atIndex:5];
                [enc setBuffer:g4b_exp_pairs offset:0 atIndex:6];
                [enc setBuffer:g4b_moe_act offset:0 atIndex:7];
                [enc setBytes:&moe_inter length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((moe_inter + 3u) / 4u, num_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_moe_down_grouped];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.w_buf offset:layer->moe_experts_down.w_off atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.s_buf offset:layer->moe_experts_down.s_off atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.gs_buf offset:layer->moe_experts_down.gs_off atIndex:2];
                [enc setBuffer:g4b_moe_act offset:0 atIndex:3];
                [enc setBuffer:g4b_top_w offset:0 atIndex:4];
                [enc setBuffer:g4b_exp_offsets offset:0 atIndex:5];
                [enc setBuffer:g4b_exp_counts offset:0 atIndex:6];
                [enc setBuffer:g4b_exp_pairs offset:0 atIndex:7];
                [enc setBuffer:g4b_moe_down_slots offset:0 atIndex:8];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:9];
                [enc setBytes:&moe_inter length:sizeof(uint32_t) atIndex:10];
                [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 7u) / 8u, num_experts, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_moe_red_sh_inj_batch];
                [enc setBuffer:g4b_h offset:0 atIndex:0];
                [enc setBuffer:g4b_moe_down_slots offset:0 atIndex:1];
                [enc setBuffer:g4b_sh_out offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_expert_gate offset:0 atIndex:3];
                [enc setBuffer:g4b_x offset:0 atIndex:4];
                [enc setBuffer:g4b_hc_inject offset:0 atIndex:5];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                [enc setComputePipelineState:p_q4_moe_gate_up_batch];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.w_buf offset:layer->moe_experts_gate_up.w_off atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.s_buf offset:layer->moe_experts_gate_up.s_off atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_gate_up.gs_buf offset:layer->moe_experts_gate_up.gs_off atIndex:2];
                [enc setBuffer:g4b_x offset:0 atIndex:3];
                [enc setBuffer:g4b_top_idx offset:0 atIndex:4];
                [enc setBuffer:g4b_moe_act offset:0 atIndex:5];
                [enc setBytes:&moe_inter length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((moe_inter + 3u) / 4u, top_k, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_moe_down_batch];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.w_buf offset:layer->moe_experts_down.w_off atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.s_buf offset:layer->moe_experts_down.s_off atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->moe_experts_down.gs_buf offset:layer->moe_experts_down.gs_off atIndex:2];
                [enc setBuffer:g4b_moe_act offset:0 atIndex:3];
                [enc setBuffer:g4b_top_idx offset:0 atIndex:4];
                [enc setBuffer:g4b_top_w offset:0 atIndex:5];
                [enc setBuffer:g4b_block_out offset:0 atIndex:6];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:7];
                [enc setBytes:&moe_inter length:sizeof(uint32_t) atIndex:8];
                [enc setBytes:&top_k length:sizeof(uint32_t) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 7u) / 8u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_q4_shared_add_inj_batch];
                [enc setBuffer:g4b_h offset:0 atIndex:0];
                [enc setBuffer:g4b_block_out offset:0 atIndex:1];
                [enc setBuffer:g4b_sh_out offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)layer->shared_expert_gate offset:0 atIndex:3];
                [enc setBuffer:g4b_x offset:0 atIndex:4];
                [enc setBuffer:g4b_hc_inject offset:0 atIndex:5];
                [enc setBytes:&dim length:sizeof(uint32_t) atIndex:6];
                [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        if (compute_logits) {
            // Run final_mixer + lm_head ONLY on the last token (t = B - 1)
            size_t last_h_off = (size_t)(B - 1u) * hc_dim * sizeof(float);
            [enc setComputePipelineState:p_q4_grouped_rmsnorm];
            [enc setBuffer:g4b_h offset:last_h_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)m->final_mixer.hc_norm offset:0 atIndex:1];
            [enc setBuffer:g4_hc_normed offset:0 atIndex:2];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
            [enc setBytes:&eps length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(hc_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            float inv_hc = 1.0f / (float)hc_count;
            encode_gemv_ex(enc, &m->final_mixer.down_proj, g4_hc_normed, g4_hc_down, 0, inv_hc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_gemv(enc, &m->final_mixer.up_proj, g4_hc_down, g4_hc_up);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t do_inj = 0u;
            [enc setComputePipelineState:p_q4_hc_combine];
            [enc setBuffer:g4_hc_normed offset:0 atIndex:0];
            [enc setBuffer:g4_hc_up offset:0 atIndex:1];
            [enc setBuffer:g4_x offset:0 atIndex:2];
            [enc setBuffer:g4_hc_inject offset:0 atIndex:3];
            [enc setBytes:&dim length:sizeof(uint32_t) atIndex:4];
            [enc setBytes:&hc_count length:sizeof(uint32_t) atIndex:5];
            [enc setBytes:&do_inj length:sizeof(uint32_t) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_gemv(enc, &m->lm_head, g4_x, g4_logits);
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    if (compute_logits && out_logits != NULL) {
        memcpy(out_logits, g4_logits.contents, (size_t)vocab * sizeof(float));
    }
    return 0;
}
