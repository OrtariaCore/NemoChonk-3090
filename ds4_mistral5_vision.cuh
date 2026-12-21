/* Mistral 5 Nano, bidirectional Pixtral ViT. Included by ds4_cuda.cu. */
#include "ds4_mistral5_vision.h"

namespace m5vit {
constexpr int D = 2048, F = 6144, E = 3072, H = 16, HD = D / H;

template<typename T>
static __global__ void norm(T *dst, const float *x, const float *g, float eps) {
    __shared__ float part[256];
    int i = blockIdx.x * D + threadIdx.x;
    float ss = 0;
    for (int j = 0; j < D; j += 256) ss += x[i+j] * x[i+j];
    float scale = rsqrtf(block_sum_f32_256(ss, part) / D + eps);
    for (int j = 0; j < D; j += 256) dst[i+j] = x[i+j] * scale * g[threadIdx.x+j];
}

static __global__ void angles(float2 *table, int width, float theta) {
    int j = threadIdx.x;
    int pos = j < 32 ? blockIdx.x / width : blockIdx.x % width;
    int freq = (j % 32) * 2 + (j >= 32);
    float a = pos * powf(theta, -2.0f * freq / HD);
    table[blockIdx.x * 64 + j] = make_float2(cosf(a), sinf(a));
}

template<class T>
static __global__ void rotate(T *q, T *k, const float2 *table) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float2 r = table[(i / (D/2)) * 64 + i % 64];
    float2 a = {float(q[i*2]),float(q[i*2+1])}, b = {float(k[i*2]),float(k[i*2+1])};
    q[i*2] = a.x*r.x - a.y*r.y;
    q[i*2+1] = a.x*r.y + a.y*r.x;
    k[i*2] = b.x*r.x - b.y*r.y;
    k[i*2+1] = b.x*r.y + b.y*r.x;
}

template<class T>
static __global__ void swiglu(T *gate, const T *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float x = gate[i];
    gate[i] = x / (1.0f + expf(-x)) * float(up[i]);
}

template<class T>
static __global__ void merge(T *dst, const float *src, int width) {
    int m = blockIdx.x;
    int p = (m / (width/2) * width + m % (width/2)) * 2;
    for (int j = threadIdx.x; j < D; j += 256) {
        T *d = dst + (m*D + j)*4;
        d[0] = src[p*D+j];
        d[1] = src[(p+1)*D+j];
        d[2] = src[(p+width)*D+j];
        d[3] = src[(p+width+1)*D+j];
    }
}

template<class T>
static __global__ void gelu(T *dst, const float *src, const float *bias, bool approx) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float x = src[i] + (bias ? bias[i % E] : 0.0f);
    float t = approx ? tanhf(0.79788456f * (x + 0.044715f*x*x*x)) : erff(0.70710678f*x);
    dst[i] = 0.5f * x * (1.0f + t);
}

static __global__ void add_bias(float *x, const float *bias) {
    int i = blockIdx.x * 256 + threadIdx.x;
    x[i] += bias[i % E];
}

template<int R, class T>
static __global__ void softmax(T *scores, int n) {
    __shared__ float part[256];
    int t = threadIdx.x;
    scores += blockIdx.x * n;
    float x[R], mx = -INFINITY;
    #pragma unroll
    for (int j = 0; j < R; j++) {
        int i = t + j*256;
        x[j] = i < n ? float(scores[i]) : -INFINITY;
        mx = fmaxf(mx, x[j]);
    }
    mx = warp_max_f32(mx);
    if (!(t % 32)) part[t/32] = mx;
    __syncthreads();
    mx = warp_max_f32(t % 32 < 8 ? part[t%32] : -INFINITY);
    mx = __shfl_sync(0xffffffff, mx, 0);
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < R; j++) {
        x[j] = expf(x[j] - mx);
        sum += x[j];
    }
    float inv = 1.0f / block_sum_f32_256(sum, part);
    #pragma unroll
    for (int j = 0; j < R; j++)
        if (t + j*256 < n) scores[t+j*256] = x[j] * inv;
}

/* Slice only queries. Every softmax sees the entire patch grid. Write
 * the output over Q after its last read, so scores can reuse the norm
 * buffer on large grids (128 queries x 16 heads = D). */
constexpr int max_ff_rows = 6912;
static int scratch_rows(int n) {
    return n <= max_ff_rows ? 7*n : std::max(4*n, 7*max_ff_rows);
}
template<class T>
static bool attention(cublasHandle_t handle, cudaStream_t stream, int n,
                      T *out, T *q, T *k, T *v, T *scores) {
    constexpr auto dtype = sizeof(T) == 2 ? CUDA_R_16F : CUDA_R_32F;
    const float scale = 1.0f / sqrtf(HD), zero = 0, one = 1;
    const int chunk = n <= max_ff_rows ? 384 : 128;
    for (int i = 0; i < n; i += chunk) {
        int rows = std::min(n-i, chunk);
        if (cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                n, rows, HD, &scale, k, dtype, D, HD, q+i*D, dtype, D, HD,
                &zero, scores, dtype, n, rows*n, H,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
        if (n <= 1024) softmax<4><<<rows*H,256,0,stream>>>(scores,n);
        else if (n <= 4096) softmax<16><<<rows*H,256,0,stream>>>(scores,n);
        else if (n <= 6144) softmax<24><<<rows*H,256,0,stream>>>(scores,n);
        else softmax<48><<<rows*H,256,0,stream>>>(scores,n);
        if (cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                HD, rows, n, &one, v, dtype, D, HD, scores, dtype, n, rows*n,
                &zero, out+i*D, dtype, D, HD, H,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

/* Overlap pageable GGUF uploads with the preceding GEMM. Only the
 * dequantizer needs to finish reading the compressed staging buffer. */
struct Upload {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, consumed = nullptr;

    bool init() {
        return cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"ViT upload stream") &&
               cuda_ok(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"ViT ready") &&
               cuda_ok(cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming),"ViT consumed");
    }
    ~Upload() {
        if (stream) cudaStreamDestroy(stream);
        if (ready) cudaEventDestroy(ready);
        if (consumed) cudaEventDestroy(consumed);
    }
};

template<class T>
static bool encode(const void *map, const ds4_m5_vit &w, const float *patches,
                   int width, int height, float *result, T *work) {
    constexpr auto dtype = sizeof(T) == 2 ? CUDA_R_16F : CUDA_R_32F;
    const int n = width*height, m = n/4, size = n*D;
    cudaStream_t stream = cuda_decode_stream();
    cublasHandle_t handle = cuda_cublas_for_tier(0);
    // Keep residuals in FP32. The FFN reuses the attention buffers.
    // scratch_rows covers Q,K,V plus X, and one chunk of X,gate,up.
    float *h = (float *)work;
    T *x = (T *)(h + size), *q = x+size, *k = q+size, *v = k+size, *scores = v+size;
    T *weight = x + scratch_rows(n)*D;
    float2 *table = (float2 *)(weight + 4*D*D);
    unsigned char *stage = (unsigned char *)(table + n*64);
    Upload upload;
    if (!upload.init()) return false;
    auto vec = [&](uint64_t off, int count = D) -> const float * {
        if (off == UINT64_MAX) return nullptr;
        size_t bytes = count*sizeof(float);
        if (cuda_model_range_is_cached(map,off,bytes))
            return (const float *)cuda_model_range_ptr(map,off,bytes,"ViT vector");
        // Patch matrix and norm vectors never overlap a dequantized GEMM.
        float *dst = (float *)(weight + 2*D*D);
        if (!cuda_ok(cudaMemcpyAsync(dst,(const char *)map+off,bytes,cudaMemcpyHostToDevice,stream),
                     "ViT vector upload")) return nullptr;
        return dst;
    };
    auto rms = [&](auto *dst, float *src, uint64_t off, int rows) {
        const float *g = vec(off);
        if (!g) return false;
        norm<<<rows,256,0,stream>>>(dst,src,g,w.eps);
        return true;
    };
    auto mm = [&](uint64_t off, int rows, int in, int out, T *src, void *dst,
                  cudaDataType type = sizeof(T) == 2 ? CUDA_R_16F : CUDA_R_32F, float beta = 0.0f) {
        int count = in*out;
        const void *mat = weight;
        if (off == w.patch) {
            const float *p = vec(off, count);
            if (!p) return false;
            if (sizeof(T) == 4) mat = p;
            else f32_to_f16_kernel<<<count/256,256,0,stream>>>((half *)weight,p,count);
        } else {
            size_t bytes = count/32*34;
            const unsigned char *p = stage;
            if (cuda_model_range_is_cached(map,off,bytes)) {
                p = (const unsigned char *)cuda_model_range_ptr(map,off,bytes,"ViT Q8");
                if (!p) return false;
            } else {
                if (!cuda_ok(cudaStreamWaitEvent(upload.stream,upload.consumed),"ViT wait for dequant") ||
                    !cuda_ok(cudaMemcpyAsync(stage,(const char *)map+off,bytes,
                                cudaMemcpyHostToDevice,upload.stream),"ViT upload") ||
                    !cuda_ok(cudaEventRecord(upload.ready,upload.stream),"ViT uploaded") ||
                    !cuda_ok(cudaStreamWaitEvent(stream,upload.ready),"ViT wait for upload")) return false;
            }
            if (sizeof(T) == 4)
                dequant_q8_0_to_f32_kernel<<<count/256,256,0,stream>>>((float *)weight,p,in,out,in/32);
            else
                dequant_q8_0_to_f16_kernel<<<count/256,256,0,stream>>>((half *)weight,p,in,out,in/32);
            if (p == stage && !cuda_ok(cudaEventRecord(upload.consumed,stream),"ViT dequant")) return false;
        }
        const float one = 1;
        return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in,
                &one, mat, dtype, in, src, dtype, in, &beta, dst, type, out,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    };
    if (!cuda_ok(cudaMemcpyAsync(sizeof(T) == 4 ? x : q,patches,n*588*sizeof(float),cudaMemcpyHostToDevice,stream),
                 "ViT patches")) return false;
    if (sizeof(T) == 2) f32_to_f16_kernel<<<(n*588+255)/256,256,0,stream>>>((half *)x,(float *)q,n*588);
    if (!mm(w.patch,n,588,D,x,h,CUDA_R_32F)) return false;
    if (w.pre != UINT64_MAX && !rms(h,h,w.pre,n)) return false;
    angles<<<n,64,0,stream>>>(table,width,w.theta);
    for (int i = 0; i < w.layers; i++) {
        const auto &l = w.layer[i];
        if (!rms(x,h,l.attn_norm,n)) return false;
        if (!mm(l.q,n,D,D,x,q) || !mm(l.k,n,D,D,x,k) || !mm(l.v,n,D,D,x,v)) return false;
        rotate<<<size/512,256,0,stream>>>(q,k,table);
        if (!attention(handle,stream,n,q,q,k,v,n <= max_ff_rows ? scores : x) ||
            !mm(l.out,n,D,D,q,h,CUDA_R_32F,1)) return false;
        for (int start = 0; start < n; start += max_ff_rows) {
            int rows = std::min(n-start, max_ff_rows);
            float *residual = h + start*D;
            T *gate = x + rows*D, *up = gate + rows*F;
            if (!rms(x,residual,l.ffn_norm,rows)) return false;
            if (!mm(l.gate,rows,D,F,x,gate) || !mm(l.up,rows,D,F,x,up)) return false;
            swiglu<<<rows*F/256,256,0,stream>>>(gate,up);
            if (!mm(l.down,rows,F,D,gate,residual,CUDA_R_32F,1)) return false;
        }
    }
    if (w.post != UINT64_MAX && !rms(h,h,w.post,n)) return false;
    merge<<<m,256,0,stream>>>(x,h,width);
    if (!mm(w.merger,m,4*D,D,x,q) || !mm(w.proj0,m,D,E,q,h,CUDA_R_32F)) return false;
    const float *bias = vec(w.bias0,E);
    if (!bias && w.bias0 != UINT64_MAX) return false;
    gelu<<<m*E/256,256,0,stream>>>(x,h,bias,w.gelu_tanh);
    if (!mm(w.proj2,m,E,E,x,h,CUDA_R_32F)) return false;
    if (w.bias2 != UINT64_MAX) {
        bias = vec(w.bias2,E);
        if (!bias) return false;
        add_bias<<<m*E/256,256,0,stream>>>(h,bias);
    }
    return cuda_ok(cudaGetLastError(), "ViT launch") &&
           cuda_ok(cudaMemcpyAsync(result,h,m*E*sizeof(float),cudaMemcpyDeviceToHost,stream),
                   "ViT embeddings") && cuda_ok(cudaStreamSynchronize(stream), "ViT sync");
}
} // namespace m5vit

extern "C" int ds4_gpu_m5_vit_encode(const void *map, const ds4_m5_vit *weights,
                                     const float *patches, int width, int height, float *embedding) {
    using namespace m5vit;
    if (!map || !weights || !patches || !embedding || width < 2 || height < 2 ||
        width > 110 || height > 110 || (width | height) & 1) return 0;
    size_t n = width*height;
    const char *fp16 = getenv("DS4_M5_VISION_FP16");
    bool fast = fp16 && atoi(fp16) != 0;
    size_t bytes = n*D*sizeof(float) + (scratch_rows(n)*D + 4*D*D)*(fast ? sizeof(half) : sizeof(float))
                 + n*64*sizeof(float2) + 4*D*D/32*34;
    void *work = nullptr;
    if (!cuda_ok(cudaMalloc(&work,bytes), "Mistral 5 vision workspace")) return 0;
    // TF32 rounding in the text handle can amplify through 30 ViT layers.
    cublasHandle_t handle = cuda_cublas_for_tier(0);
    cublasMath_t saved;
    if (!cublas_ok(cublasGetMathMode(handle,&saved), "ViT math mode") ||
        !cublas_ok(cublasSetMathMode(handle,CUBLAS_DEFAULT_MATH), "ViT FP32")) {
        cudaFree(work);
        return 0;
    }
    bool ok = fast ? encode(map,*weights,patches,width,height,embedding,(half *)work)
                   : encode(map,*weights,patches,width,height,embedding,(float *)work);
    bool restored = cublas_ok(cublasSetMathMode(handle,saved), "ViT restore math mode");
    return cuda_ok(cudaFree(work), "ViT free") && restored && ok;
}

extern "C" int ds4_gpu_m5_vit_pin(const void *start, uint64_t bytes) {
    cudaError_t rc = cudaHostRegister(const_cast<void *>(start), bytes, cudaHostRegisterReadOnly);
    if (rc == cudaSuccess) return 1;
    fprintf(stderr, "ds4: using pageable Mistral 5 vision weights (%s)\n", cudaGetErrorString(rc));
    (void)cudaGetLastError();
    return 0;
}
