// Anvil's matmul through cuBLASLt with the kernel picked by timing (feature `ltune`, `BRAIN_LTUNE=1`): for each
// (shape, dtype, epilogue) the first call times every candidate algorithm cuBLASLt's heuristic offers (up to 16) and
// keeps the fastest, as TensorRT's tactic selection does; later calls reuse it. The bias, GELU and residual add can
// run inside the matmul (cuBLASLt epilogues) instead of as separate passes.
//   out (M, N) = epi(x (M, K) @ wt (K, N) [+ res (M, N)] [+ bias (N)]), row-major, f16 (f16 accumulate, as Anvil's
//   f16 path) or bf16 (f32 accumulate). epi: 0 none, 1 bias, 2 bias + GELU (tanh form).
// Row-major x @ wt is, column-major, out^T (N, M) = wt^T (N, K) @ x^T (K, M): the buffers as they are, no transposes.
// Runs on the caller's stream. The first call per key synchronizes to time; Anvil makes it in the warm-up run, before
// any CUDA graph capture.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>

namespace {
cublasLtHandle_t handle(int dev) {
    static std::map<int, cublasLtHandle_t> hs;
    auto it = hs.find(dev);
    if (it != hs.end()) return it->second;
    cublasLtHandle_t x = nullptr;
    cublasLtCreate(&x);
    hs.emplace(dev, x);
    return x;
}

constexpr size_t WS_BYTES = 32 << 20;
void* workspace(int dev) {
    static std::map<int, void*> wss;
    auto it = wss.find(dev);
    if (it != wss.end()) return it->second;
    void* p = nullptr;
    cudaMalloc(&p, WS_BYTES);
    wss.emplace(dev, p);
    return p;
}

struct Plan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
};
}  // namespace

extern "C" int brain_lt_gemm(const void* x, const void* wt, const void* bias, const void* res, void* out, int M, int N,
                             int K, int epi, int f16, void* stream) {
    using Key = std::tuple<int, int, int, int, int, int, int>;
    static std::map<Key, Plan> plans;
    static std::mutex mu;
    auto s = static_cast<cudaStream_t>(stream);
    const bool has_res = res != nullptr;
    std::lock_guard<std::mutex> lock(mu);
    int dev = 0;
    cudaGetDevice(&dev);
    cublasLtHandle_t lt = handle(dev);
    void* ws_ptr = workspace(dev);
    Key key{dev, M, N, K, epi, f16, has_res};
    auto it = plans.find(key);
    const cudaDataType_t t = f16 ? CUDA_R_16F : CUDA_R_16BF;
    if (it == plans.end()) {
        Plan p;
        const cublasComputeType_t ct = f16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
        const cudaDataType_t st = f16 ? CUDA_R_16F : CUDA_R_32F;
        if (cublasLtMatmulDescCreate(&p.op, ct, st) != CUBLAS_STATUS_SUCCESS) return 1;
        cublasLtEpilogue_t e = epi == 2 ? CUBLASLT_EPILOGUE_GELU_BIAS : epi == 1 ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e));
        if (epi) cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &t, sizeof(t));
        cublasLtMatrixLayoutCreate(&p.a, t, N, K, N);
        cublasLtMatrixLayoutCreate(&p.b, t, K, M, K);
        cublasLtMatrixLayoutCreate(&p.c, t, N, M, N);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        cublasLtMatmulHeuristicResult_t r[16];
        int n = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, 16, r, &n);
        cublasLtMatmulPreferenceDestroy(pref);
        if (n == 0) return 2;
        if (epi) cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        // Time each candidate on this stream (2 warm-up, 5 timed) with the real inputs; keep the fastest.
        const __half h1 = __float2half(1.f), h0 = __float2half(0.f), hb = has_res ? h1 : h0;
        const float f1 = 1.f, fb = has_res ? 1.f : 0.f;
        const void* alpha = f16 ? (const void*)&h1 : (const void*)&f1;
        const void* beta = f16 ? (const void*)&hb : (const void*)&fb;
        const void* cbuf = has_res ? res : out;
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        float best = 1e30f;
        int pick = -1;
        // BRAIN_LTUNE_NOSPLITK=1: skip algorithms that split the K sum (with f16 accumulation each partial sum is
        // rounded to f16, which costs accuracy). BRAIN_LTUNE_EPI=0 is handled on the Rust side.
        const char* ns = getenv("BRAIN_LTUNE_NOSPLITK");
        const bool no_splitk = ns && ns[0] == '1';
        // Shapes whose every candidate splits K keep all of them (no unsplit choice exists).
        int unsplit = 0;
        auto splits = [&](int i) {
            int split = 1;
            size_t w = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &w);
            return split > 1;
        };
        for (int i = 0; i < n; i++) unsplit += !splits(i);
        for (int i = 0; i < n; i++) {
            if (no_splitk && unsplit > 0 && splits(i)) continue;
            auto run = [&] {
                return cublasLtMatmul(lt, p.op, alpha, wt, p.a, x, p.b, beta, cbuf, p.c, out, p.c, &r[i].algo, ws_ptr, WS_BYTES, s);
            };
            bool ok = true;
            for (int j = 0; j < 2 && ok; j++) ok = run() == CUBLAS_STATUS_SUCCESS;
            if (!ok) continue;
            cudaEventRecord(a, s);
            for (int j = 0; j < 5; j++) run();
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            if (ms < best) {
                best = ms;
                pick = i;
            }
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        if (pick < 0) return 3;
        p.algo = r[pick].algo;
        it = plans.emplace(key, p).first;
    }
    Plan& p = it->second;
    if (epi) cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    const __half h1 = __float2half(1.f), hb = has_res ? h1 : __float2half(0.f);
    const float f1 = 1.f, fb = has_res ? 1.f : 0.f;
    const void* alpha = f16 ? (const void*)&h1 : (const void*)&f1;
    const void* beta = f16 ? (const void*)&hb : (const void*)&fb;
    const cublasStatus_t st = cublasLtMatmul(lt, p.op, alpha, wt, p.a, x, p.b, beta, has_res ? res : out, p.c, out, p.c,
                                             &p.algo, ws_ptr, WS_BYTES, s);
    return st == CUBLAS_STATUS_SUCCESS ? 0 : 4;
}
