// The smallest C surface over the TensorRT 10 runtime that brain-rt needs (src/trt.rs): load a serialized engine,
// run it on the caller's CUDA stream with the caller's device buffers. No allocation of inputs or outputs here and no
// stream of its own: candle owns the memory and the stream, so ordering stays candle's single-stream ordering.
#include <NvInfer.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>

namespace {
struct Logger : nvinfer1::ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) fprintf(stderr, "tensorrt: %s\n", msg);
    }
} logger;

struct Engine {
    nvinfer1::IRuntime* runtime;
    nvinfer1::ICudaEngine* engine;
    nvinfer1::IExecutionContext* context;
};
}  // namespace

extern "C" {

// Deserializes the engine at `path`; null on failure (the reason goes to stderr). The plan is memory-mapped, not
// copied: an 830 MB heap buffer on top of the weights TensorRT uploads would be a load-time peak beside Gemma 4.
void* brain_trt_load(const char* path) {
    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        fprintf(stderr, "tensorrt: cannot open %s\n", path);
        if (fd >= 0) close(fd);
        return nullptr;
    }
    void* plan = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (plan == MAP_FAILED) {
        fprintf(stderr, "tensorrt: cannot map %s\n", path);
        return nullptr;
    }
    auto* runtime = nvinfer1::createInferRuntime(logger);
    auto* engine = runtime ? runtime->deserializeCudaEngine(plan, st.st_size) : nullptr;
    munmap(plan, st.st_size);
    auto* context = engine ? engine->createExecutionContext() : nullptr;
    if (!context) {
        delete engine;
        delete runtime;
        return nullptr;
    }
    return new Engine{runtime, engine, context};
}

// Shape of IO tensor `name` into dims (up to `max`); returns the rank, or -1 if there is no such tensor.
int brain_trt_dims(void* e, const char* name, long long* dims, int max) {
    auto d = static_cast<Engine*>(e)->engine->getTensorShape(name);
    if (d.nbDims < 0) return -1;
    for (int i = 0; i < d.nbDims && i < max; i++) dims[i] = d.d[i];
    return d.nbDims;
}

// Binds `input` and `output` (device pointers) to the engine's tensors of those names and queues one run on
// `stream` (a CUstream / cudaStream_t). Returns 0 when queued.
int brain_trt_run(void* e, const char* in_name, const void* input, const char* out_name, void* output, void* stream) {
    auto* c = static_cast<Engine*>(e)->context;
    if (!c->setTensorAddress(in_name, const_cast<void*>(input)) || !c->setTensorAddress(out_name, output)) return 1;
    return c->enqueueV3(static_cast<cudaStream_t>(stream)) ? 0 : 2;
}

void brain_trt_free(void* e) {
    auto* p = static_cast<Engine*>(e);
    delete p->context;
    delete p->engine;
    delete p->runtime;
    delete p;
}
}
