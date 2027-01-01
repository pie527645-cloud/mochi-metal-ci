// Standalone Metal 3.0 post-GEMM kernels for Qwen4-35B-A3B EP=2 worker mode.
// Kept separate from ws_q4_gemm.metal so libllama_ds4.a CI cache keys stay warm.
//
// Kernels:
//   1. kernel_q4_swiglu_clamp_f32: exact asymmetric SwiGLU + optional clamp
//      matching q4_silu_clamp() in mep2_q4_worker.c (upper-only on gate,
//      symmetric on up, FP32 throughout).
//   2. kernel_q4_weighted_reduce_f32: FP32 FMA weighted reduction over each
//      token's routed (local_k, weight) pairs into y_out[tok, d_model].

#include <metal_stdlib>
using namespace metal;

struct q4_ep2_swiglu_args {
    uint32_t n_elems;
    float    clamp_f32;
    uint32_t pad0;
    uint32_t pad1;
};

struct q4_ep2_reduce_args {
    uint32_t n_tok;
    uint32_t ne20;
    uint32_t d_model;
    uint32_t accum;
};

struct q4_ep2_tok_reduce {
    uint32_t count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    float    weights[16];
};

static_assert(sizeof(q4_ep2_swiglu_args) == 16, "q4_ep2_swiglu_args size mismatch");
static_assert(sizeof(q4_ep2_reduce_args) == 16, "q4_ep2_reduce_args size mismatch");
static_assert(sizeof(q4_ep2_tok_reduce) == 80, "q4_ep2_tok_reduce size mismatch");

// Dispatch: ceil(n_elems / 256) threadgroups of 256.
kernel void kernel_q4_swiglu_clamp_f32(
        constant q4_ep2_swiglu_args & args [[buffer(0)]],
        device const float * gate          [[buffer(1)]],
        device const float * up            [[buffer(2)]],
        device float * mid                 [[buffer(3)]],
        uint tid                           [[thread_position_in_grid]]) {
    if (tid >= args.n_elems) {
        return;
    }
    float g = gate[tid];
    float u = up[tid];
    if (args.clamp_f32 > 0.0f) {
        if (g > args.clamp_f32) {
            g = args.clamp_f32;
        }
        if (u > args.clamp_f32) {
            u = args.clamp_f32;
        } else if (u < -args.clamp_f32) {
            u = -args.clamp_f32;
        }
    }
    const float ng = clamp(-g, -80.0f, 80.0f);
    mid[tid] = (g / (1.0f + precise::exp(ng))) * u;
}

// Dispatch: grid = (ceil(d_model / 64), n_tok, 1) threadgroups of (64, 1, 1).
// When accum == 0 and count == 0, cleanly writes 0.0f.
kernel void kernel_q4_weighted_reduce_f32(
        constant q4_ep2_reduce_args & args    [[buffer(0)]],
        device const float * down_out         [[buffer(1)]],
        constant q4_ep2_tok_reduce * tok_meta [[buffer(2)]],
        device float * y_out                  [[buffer(3)]],
        uint2 gid                             [[thread_position_in_grid]]) {
    if (gid.x >= args.d_model || gid.y >= args.n_tok) {
        return;
    }
    const uint32_t tok = gid.y;
    const uint32_t r = gid.x;
    const uint32_t max_k = min(args.ne20, 16u);
    const uint32_t cnt = min(tok_meta[tok].count, max_k);
    const uint64_t out_idx = (uint64_t)tok * (uint64_t)args.d_model + (uint64_t)r;
    float acc = (args.accum != 0u) ? y_out[out_idx] : 0.0f;
    const uint64_t base = (uint64_t)tok * (uint64_t)args.ne20 * (uint64_t)args.d_model + (uint64_t)r;
    for (uint32_t k = 0u; k < cnt; ++k) {
        const float w = tok_meta[tok].weights[k];
        const float v = down_out[base + (uint64_t)k * (uint64_t)args.d_model];
        acc = fma(w, v, acc);
    }
    y_out[out_idx] = acc;
}
