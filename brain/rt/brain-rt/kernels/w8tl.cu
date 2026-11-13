// TensorRT-LLM's fine-grained int8 weight-only GEMM for Anvil's 8-bit VLM layers (feature `w8tl`; TensorRT-LLM
// v0.15.0 `fpA_intB_gemm`, Apache-2.0, on CUTLASS 19b4c5e). out (M, N) bf16 = x (M, K) bf16 @ dequant(W) with W int8
// (K, N) and one bf16 scale per 128 inputs per column: the int8 tile is dequantized inside the tensor-core loop, so
// the bf16 weight never goes to memory (Anvil's own path dequantizes each weight to a bf16 copy before cuBLAS).
// Weights are converted once at load (`brain_w8tl_preprocess`: Anvil's u8 = q + 128 -> int8, then TensorRT-LLM's
// interleaved layout). The first call for each (M, N, K) times every CUTLASS config and keeps the fastest
// (TensorRT's tactic selection); later calls reuse it. Runs on the caller's stream.
#include "tensorrt_llm/kernels/cutlass_kernels/cutlass_preprocessors.h"
#include "tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm.h"

#include <cstdio>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

using namespace tensorrt_llm::kernels::cutlass_kernels;
namespace tkc = tensorrt_llm::cutlass_extensions;
using T = __nv_bfloat16;
using Runner = CutlassFpAIntBGemmRunner<T, uint8_t, cutlass::WeightOnlyQuantOp::FINEGRAINED_SCALE_ONLY>;

static Runner& runner() {
    static Runner r;
    return r;
}

extern "C" int brain_w8tl_preprocess(const uint8_t* qt, int K, int N, int8_t* out) {
    try {
        std::vector<int8_t> s((size_t)K * N);
        for (size_t i = 0; i < s.size(); i++) s[i] = (int8_t)((int)qt[i] - 128);
        preprocess_weights_for_mixed_gemm(out, s.data(), {(size_t)K, (size_t)N}, QuantType::W8_A16);
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" size_t brain_w8tl_workspace(int M, int N, int K) { return runner().getWorkspaceSize(M, N, K); }

extern "C" int brain_w8tl_gemm(const void* x, const void* w, const void* scales, void* out, int M, int N, int K,
                               int group, void* ws, size_t ws_bytes, void* stream) {
    static std::map<std::tuple<int, int, int>, tkc::CutlassGemmConfig> best;
    static std::mutex mu;
    auto s = static_cast<cudaStream_t>(stream);
    try {
        std::lock_guard<std::mutex> lock(mu);
        auto key = std::make_tuple(M, N, K);
        auto it = best.find(key);
        if (it == best.end()) {
            // Tactic selection: time each config (2 warm, 3 timed runs) on this stream, keep the fastest.
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            float best_ms = 1e30f;
            tkc::CutlassGemmConfig pick;
            bool any = false;
            for (auto& cfg : runner().getConfigs()) {
                try {
                    for (int i = 0; i < 2; i++) runner().gemm(x, w, scales, nullptr, nullptr, out, M, N, K, group, cfg, (char*)ws, ws_bytes, s);
                    cudaEventRecord(a, s);
                    for (int i = 0; i < 3; i++) runner().gemm(x, w, scales, nullptr, nullptr, out, M, N, K, group, cfg, (char*)ws, ws_bytes, s);
                    cudaEventRecord(b, s);
                    cudaEventSynchronize(b);
                    if (cudaGetLastError() != cudaSuccess) continue;
                    float ms;
                    cudaEventElapsedTime(&ms, a, b);
                    if (ms < best_ms) { best_ms = ms; pick = cfg; any = true; }
                } catch (...) {
                    cudaGetLastError();
                }
            }
            cudaEventDestroy(a);
            cudaEventDestroy(b);
            if (!any) return 2;
            it = best.emplace(key, pick).first;
        }
        runner().gemm(x, w, scales, nullptr, nullptr, out, M, N, K, group, it->second, (char*)ws, ws_bytes, s);
        return cudaGetLastError() == cudaSuccess ? 0 : 3;
    } catch (...) {
        return 1;
    }
}
