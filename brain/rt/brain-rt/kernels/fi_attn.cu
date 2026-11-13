// FlashInfer's prefill attention for the VLM prefix (feature `flashinfer`, FlashInfer v0.7.2.post1, Apache-2.0):
// the 8 query heads share pi0.5's one key/value head, head dim 256, no mask (after Anvil's trim every prefix token is
// real and the prefix attends to itself both ways). Scores and softmax stay in registers (online softmax, f32), so the
// (heads x tokens x tokens) score matrix never goes to memory, unlike the matmul + softmax + matmul path.
// Layouts are Anvil's own: q token-major (T, H, D) as `Rope::apply_token_major` writes it, k/v (S, 1, D) as the
// projections write them, out (T, H, D) = (T, H*D). Runs on the caller's stream (candle's).
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>

using namespace flashinfer;

template <class T>
static int prefill(const void* q, const void* k, const void* v, void* o, unsigned int qo_len, unsigned int kv_len,
                   unsigned int num_qo_heads, float sm_scale, void* stream) {
    using Params = SinglePrefillParams<T, T, T>;
    constexpr unsigned int D = 256;
    Params p;
    p.q = static_cast<T*>(const_cast<void*>(q));
    p.k = static_cast<T*>(const_cast<void*>(k));
    p.v = static_cast<T*>(const_cast<void*>(v));
    p.o = static_cast<T*>(o);
    p.lse = nullptr;
    p.num_qo_heads = num_qo_heads;
    p.num_kv_heads = 1;
    p.group_size = uint_fastdiv(num_qo_heads);
    p.qo_len = qo_len;
    p.kv_len = kv_len;
    p.q_stride_n = num_qo_heads * D;
    p.q_stride_h = D;
    p.k_stride_n = D;
    p.k_stride_h = D;
    p.v_stride_n = D;
    p.v_stride_h = D;
    p.head_dim = D;
    p.window_left = -1;
    p.logits_soft_cap = 0.f;
    p.sm_scale = sm_scale;
    p.rope_rcp_scale = 1.f;
    p.rope_rcp_theta = 1.f / 10000.f;
    p.partition_kv = false;
    cudaError_t st = SinglePrefillWithKVCacheDispatched<D, D, PosEncodingMode::kNone, /*use_fp16_qk_reduction=*/false,
                                                        MaskMode::kNone, DefaultAttention<false, false, false, false>,
                                                        Params>(p, /*tmp=*/nullptr, static_cast<cudaStream_t>(stream));
    return st == cudaSuccess ? 0 : static_cast<int>(st);
}

extern "C" int brain_fi_prefill_bf16(const void* q, const void* k, const void* v, void* o, unsigned int qo_len,
                                     unsigned int kv_len, unsigned int num_qo_heads, float sm_scale, void* stream) {
    return prefill<nv_bfloat16>(q, k, v, o, qo_len, kv_len, num_qo_heads, sm_scale, stream);
}

// The same for Anvil's f16 path.
extern "C" int brain_fi_prefill_f16(const void* q, const void* k, const void* v, void* o, unsigned int qo_len,
                                    unsigned int kv_len, unsigned int num_qo_heads, float sm_scale, void* stream) {
    return prefill<half>(q, k, v, o, qo_len, kv_len, num_qo_heads, sm_scale, stream);
}
