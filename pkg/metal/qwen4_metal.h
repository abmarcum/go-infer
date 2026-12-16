#ifndef QWEN4_METAL_H
#define QWEN4_METAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "metal_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

// Tensor kind tags matching engine q4Kind
#define Q4_KIND_BF16  0
#define Q4_KIND_F32   1
#define Q4_KIND_F16   2
#define Q4_KIND_MXFP8 3
#define Q4_KIND_NVFP4 4

typedef struct {
    metal_buffer_t w_buf;
    size_t         w_off;
    metal_buffer_t s_buf;
    size_t         s_off;
    metal_buffer_t gs_buf;
    size_t         gs_off;
    int            kind;
    uint32_t       rows;
    uint32_t       cols;
} q4_tensor_ref_t;

typedef struct {
    metal_buffer_t  hc_norm;
    q4_tensor_ref_t down_proj;
    q4_tensor_ref_t up_proj;
    q4_tensor_ref_t inject_proj;
    bool            use_combine;
} q4_hc_weights_t;

typedef struct {
    bool            present;
    q4_tensor_ref_t key_proj;
    q4_tensor_ref_t value_proj;
    metal_buffer_t  norm_key;
    metal_buffer_t  norm_query;
    metal_buffer_t  norm_conv;
    metal_buffer_t  conv_w;
    uint32_t        dilation;
    uint32_t        state_len;
} q4_ple_weights_t;

typedef struct {
    bool            is_linear;
    int32_t         state_idx; // index into linear_attn state pool or full_attn KV pool
    q4_ple_weights_t ple;
    q4_hc_weights_t  attn_hc;

    // Linear attention (GatedDeltaNet)
    q4_tensor_ref_t in_proj_qkv;
    q4_tensor_ref_t in_proj_z;
    q4_tensor_ref_t in_proj_a;
    q4_tensor_ref_t in_proj_b;
    metal_buffer_t  conv_w;
    metal_buffer_t  a_log;
    metal_buffer_t  dt_bias;
    metal_buffer_t  lin_norm_w;
    q4_tensor_ref_t lin_out_proj;

    // Full attention + QSA Indexer
    q4_tensor_ref_t q_proj;
    q4_tensor_ref_t k_proj;
    q4_tensor_ref_t v_proj;
    q4_tensor_ref_t o_proj;
    metal_buffer_t  q_norm;
    metal_buffer_t  k_norm;
    q4_tensor_ref_t idx_qk_proj;
    metal_buffer_t  idx_q_norm;
    metal_buffer_t  idx_k_norm;

    // MLP hyper-connection & Sparse MoE
    q4_hc_weights_t mlp_hc;
    q4_tensor_ref_t moe_gate;
    q4_tensor_ref_t moe_experts_gate_up;
    q4_tensor_ref_t moe_experts_down;
    q4_tensor_ref_t shared_gate;
    q4_tensor_ref_t shared_up;
    q4_tensor_ref_t shared_down;
    metal_buffer_t  shared_expert_gate;
} q4_layer_weights_t;

typedef struct {
    const q4_layer_weights_t* layers;
    uint32_t        num_layers;
    q4_hc_weights_t final_mixer;
    q4_tensor_ref_t lm_head;
    metal_buffer_t  rope_cos;
    metal_buffer_t  rope_sin;

    uint32_t dim;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t moe_inter;
    uint32_t shared_inter;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t lin_nk;
    uint32_t lin_nv;
    uint32_t lin_dk;
    uint32_t lin_dv;
    uint32_t lin_conv_k;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t idx_budget;
    uint32_t idx_compress;
    uint32_t vocab_size;
    uint32_t max_seq;
    float    eps;
    bool     gate_is_sigmoid;
} q4_model_weights_t;

int metal_qwen4_init(void);
bool metal_qwen4_is_available(void);

// Zero-copy wraps a page-aligned mmap'd safetensors blob into an MTLBuffer.
metal_buffer_t metal_qwen4_wrap_blob(const void* ptr, size_t bytes);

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
);

void metal_qwen4_reset_state(void);
void metal_qwen4_free_state(void);

int metal_qwen4_forward(
    const float* emb,
    const float* ple_emb,
    int32_t pos,
    bool compute_logits,
    float* out_logits,
    uint32_t* out_token,
    const q4_model_weights_t* model
);

int metal_qwen4_prefill_batch(
    const float* embs,
    const float* ple_embs,
    int32_t start_pos,
    uint32_t batch_size,
    bool compute_logits,
    float* out_logits,
    const q4_model_weights_t* model
);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_METAL_H
