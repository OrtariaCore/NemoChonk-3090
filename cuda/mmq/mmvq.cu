#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id);
    constexpr int rows_per_cuda_block = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    sample_dst = blockIdx.z;
    channel_x  = ncols_dst == 1 && ids ? ids[sample_dst * ids_stride + channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;

    // ds4 task #23 (same guard as mul_mat_vec_q_moe): a -1 router id cast to
    // uint32 is a wild weight-channel offset.  Redirect to channel 0 and skip
    // the dot loop below so the output is a clean 0.
    const bool invalid_id = ncols_dst == 1 && ids && (int32_t)channel_x < 0;
    if (invalid_id) channel_x = 0;

    const uint32_t sample_x    = (ncols_dst == 1 && ids) ? 0u : fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
    }


    float x_biases[ncols_dst]    = { 0.0f };
    float gate_biases[ncols_dst] = { 0.0f };
    if constexpr (has_fusion) {
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias = x_bias + sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0;
            // 1. Hide latency by prefetching bias and gate here
            // 2. load only on threads that won't die after partial sum calculation
            if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
                uint32_t(row0 + threadIdx.x) < nrows_x) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
        }
        if (use_gate_bias) {
            gate_bias = gate_bias + sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0;
            if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
                uint32_t(row0 + threadIdx.x) < nrows_x) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                // Routed output strides include other experts, not just rows.
                if (uint32_t(row0 + i) >= nrows_x) continue;
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    if constexpr (!has_fusion) {
        (void) tmp_shared_gate;
    } else if (!use_gate) {
        (void) tmp_shared_gate;
    }

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }
        }

        if (threadIdx.x < rows_per_cuda_block && uint32_t(row0 + threadIdx.x) < nrows_x) {
            float result = tmp[j][threadIdx.x];
            if constexpr (has_fusion) {
                if (use_bias) {
                    result += x_biases[j];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[j][threadIdx.x];
                    if (use_gate_bias) {
                        gate_value += gate_biases[j];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI: {
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        }
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst[j*stride_col_dst + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, gate_bias, x_bias, tmp_gate);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool exact_add = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    // ds4 task #23: the router's NaN path emits -1 expert ids by design; cast
    // to uint32 that becomes a wild weight-channel offset (cuda-gdb-convicted
    // Warp Illegal Address in vec_dot_q4_K_q8_1 on sm_100).  Redirect the
    // pointer math to expert 0 and skip the dot loop so the row writes a
    // clean 0 through the unchanged reduction/write-back.  Warp-uniform:
    // token_idx is constant across a warp's lanes.
    const int32_t  id_raw     = ids[channel_dst + token_idx * ids_stride];
    const bool     invalid_id = id_raw < 0;
    const uint32_t channel_x  = invalid_id ? 0u : (uint32_t)id_raw;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (uint32_t(row0 + i) >= nrows_x) continue;
            const float dot = vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (exact_add) {
                tmp[i] = __fadd_rn(tmp[i], dot);
            } else {
                tmp[i] += dot;
            }
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = tmp[threadIdx.x];
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    const int rpb = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            mul_mat_vec_q<type, c_ncols_dst, true, small_k><<<block_nums, block_dims, nbytes_shared, stream>>>
                (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    mul_mat_vec_q<type, c_ncols_dst, false, small_k><<<block_nums, block_dims, nbytes_shared, stream>>>
        (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type, bool exact_add = false>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst);
    const dim3 block_dims(warp_size, ncols_dst);

    mul_mat_vec_q_moe<type, rows_per_block, exact_add><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
        stride_row_x, stride_col_y, stride_col_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        ncols_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const bool has_ids = ids != nullptr;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
        constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr                   = get_vdr_mmvq(type);
        const int     blocks_per_row_x      = ncols_x / qk;
        const int     blocks_per_iter_1warp = vdr * warp_size / qi;
        const int     nwarps                = calc_nwarps(type, c_ncols_dst, table_id);
        bool          use                   = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            constexpr int c_ncols_dst = 1;

            bool use_small_k = should_use_small_k(c_ncols_dst);

            if (use_small_k) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id, true);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            } else {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }

    GGML_UNUSED(has_fusion);
}
// ds4: was `static` in upstream. Exposed here so ds4_mmq.cu can call mmvq
// directly without going through the ggml_tensor dispatch entries below.
void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_exact_case(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int ids_stride, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    const int blocks_per_row_x = ncols_x / qk;
    const int blocks_per_iter_1warp = vdr * warp_size / qi;
    const int nwarps_1 = calc_nwarps(type, 1, table_id);
    const int col_cap = get_mmvq_mmid_max_batch(type, ggml_cuda_highest_compiled_arch(cc));

    if (blocks_per_row_x <= nwarps_1 * blocks_per_iter_1warp && ncols_dst <= col_cap) {
        /* Every warp in the T=1 nwarps_1 kernel executes <= 1 K-block iteration, so the
         * fast 1-warp-per-token MoE kernel with __fadd_rn (no FMA across K-iters) has the
         * exact same floating-point reduction order as T=1 decode at full MoE speed. */
        const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
        mul_mat_vec_q_moe_launch<type, true>(
            vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    ggml_cuda_mm_fusion_args_device fusion = {};
    mul_mat_vec_q_switch_ncols_dst<type>(
        vx, vy, ids, fusion, dst,
        ncols_x, nrows_x, /*ncols_dst=*/1,
        stride_row_x, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst,
        /*nsamples_x=*/1, /*nsamples_dst=*/ncols_dst,
        /*stride_sample_x=*/0, /*stride_sample_y=*/stride_col_y, /*stride_sample_dst=*/stride_col_dst,
        ids_stride, stream);
}

void mul_mat_vec_q_moe_exact_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_moe_exact_case<GGML_TYPE_Q3_K>(
                vx, vy, ids, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_moe_exact_case<GGML_TYPE_MXFP4>(
                vx, vy, ids, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                ids_stride, stream);
            break;
        default: {
            ggml_cuda_mm_fusion_args_device fusion = {};
            mul_mat_vec_q_switch_type(
                vx, type_x, vy, ids, fusion, dst, ncols_x, nrows_x, 1,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                1, ncols_dst, 0, stride_col_y, stride_col_dst, ids_stride, stream);
            break;
        }
    }
}

static __device__ __forceinline__ float mmvq_clamp_sqreluf(float x, float clamp_scale) {
    if (!isfinite(x)) return 0.0f;
    if (clamp_scale > 0.0f) x = clamp_scale * tanhf(x / clamp_scale);
    return x > 0.0f ? x * x : 0.0f;
}

static __device__ __forceinline__ void q3_K_load_decode(
        const block_q3_K * __restrict__ bq, int iqs, int bq8_offset, int scale_offset,
        float & d3, int vi[QR3_K], int sc[QR3_K]) {
    d3 = (float)bq->d;
    const int vl = get_int_b2(bq->qs, iqs);
    const int vh = ~get_int_b2(bq->hmask, iqs & 7) >> bq8_offset;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % (QK_K / 32);
        const int sc_shift_low = 4 * (isc / (QK_K / 32));
        const int sc_low = (bq->scales[isc_low] >> sc_shift_low) & 0xF;
        const int isc_high = isc % (QK_K / 64);
        const int sc_shift_high = 2 * (isc / (QK_K / 64));
        const int sc_high = ((bq->scales[(QK_K / 32) + isc_high] >> sc_shift_high) & 3) << 4;
        sc[i] = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        vi[i] = __vsubss4(vil, vih);
    }
}

static __device__ __forceinline__ float q3_K_dot_decoded(
        const block_q8_1 * __restrict__ bq8_1, int iqs, int bq8_offset,
        float d3, const int vi[QR3_K], const int sc[QR3_K]) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int u = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
        const float d8 = __low2float(bq8_1[bq8_offset + i].ds);
        sumf += d8 * (ggml_cuda_dp4a(vi[i], u, 0) * sc[i]);
    }
    return d3 * sumf;
}

/* High-occupancy 16-thread half-warp Q3_K MoE UP + fused clamped ReLU^2 kernel for K == 768 (3 blocks).
 * Block: (32, 4) = 4 warps = 8 half-warps = 8 rows per block. Zero idle threads, zero smem, zero barriers.
 * Deduplicates shared experts across T=1..4 via umap while preserving bit-exact T=1 reduction order. */
__launch_bounds__(128, 6)
static __global__ void mul_mat_vec_q3_K_moe_up_k768_umap_kernel(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ umap, float * __restrict__ dst,
        const uint32_t nrows_x, const uint32_t stride_row_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_dst,
        const float clamp_scale) {
    const uint32_t u = blockIdx.y;
    if (u >= (uint32_t)umap[0]) return;
    const uint32_t hw  = (threadIdx.y << 1u) | (threadIdx.x >> 4u); /* 0..7 */
    const uint32_t row = blockIdx.x * 8u + hw;
    if (row >= nrows_x) return;

    const int iqs = (int)(threadIdx.x & 15u);
    const int32_t vslot = umap[1u + u * 2u];
    const uint32_t packed = (uint32_t)umap[1u + u * 2u + 1u];
    const uint32_t tok_mask = packed & 0xFu;

    if (vslot < 0) {
        if (iqs == 0) {
#pragma unroll
            for (uint32_t t = 0; t < 4u; t++) {
                if (tok_mask & (1u << t)) {
                    const uint32_t slot = (packed >> (4u + 4u * t)) & 0xFu;
                    dst[t * stride_col_dst + slot * stride_channel_dst + row] = 0.0f;
                }
            }
        }
        return;
    }

    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
    const block_q3_K *bw = (const block_q3_K *)vx + (size_t)vslot * stride_channel_x + (size_t)row * stride_row_x;
    const block_q8_1 *y_base = (const block_q8_1 *)vy;

    /* Stream 1 Q3_K block at a time in exact (0 -> 2 -> 1) order so live weight
     * registers drop from 27 to 9 (raising sm_86 occupancy +33%) while preserving
     * exact T=1 4-warp mul_mat_vec_q reduction order: ((p0 + p2) + p1). */
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float d;
    int vi[QR3_K], sc[QR3_K];

    q3_K_load_decode(&bw[0], iqs, bq8_offset, scale_offset, d, vi, sc);
    if (tok_mask & 1u) s0 = q3_K_dot_decoded(y_base + (size_t)0 * stride_col_y + 0,  iqs, bq8_offset, d, vi, sc);
    if (tok_mask & 2u) s1 = q3_K_dot_decoded(y_base + (size_t)1 * stride_col_y + 0,  iqs, bq8_offset, d, vi, sc);
    if (tok_mask & 4u) s2 = q3_K_dot_decoded(y_base + (size_t)2 * stride_col_y + 0,  iqs, bq8_offset, d, vi, sc);
    if (tok_mask & 8u) s3 = q3_K_dot_decoded(y_base + (size_t)3 * stride_col_y + 0,  iqs, bq8_offset, d, vi, sc);

    q3_K_load_decode(&bw[2], iqs, bq8_offset, scale_offset, d, vi, sc);
    if (tok_mask & 1u) s0 = __fadd_rn(s0, q3_K_dot_decoded(y_base + (size_t)0 * stride_col_y + 16, iqs, bq8_offset, d, vi, sc));
    if (tok_mask & 2u) s1 = __fadd_rn(s1, q3_K_dot_decoded(y_base + (size_t)1 * stride_col_y + 16, iqs, bq8_offset, d, vi, sc));
    if (tok_mask & 4u) s2 = __fadd_rn(s2, q3_K_dot_decoded(y_base + (size_t)2 * stride_col_y + 16, iqs, bq8_offset, d, vi, sc));
    if (tok_mask & 8u) s3 = __fadd_rn(s3, q3_K_dot_decoded(y_base + (size_t)3 * stride_col_y + 16, iqs, bq8_offset, d, vi, sc));

    q3_K_load_decode(&bw[1], iqs, bq8_offset, scale_offset, d, vi, sc);
    if (tok_mask & 1u) {
        float sum = __fadd_rn(s0, q3_K_dot_decoded(y_base + (size_t)0 * stride_col_y + 8, iqs, bq8_offset, d, vi, sc));
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (iqs == 0) {
            const uint32_t slot = (packed >> 4u) & 0xFu;
            dst[0u * stride_col_dst + slot * stride_channel_dst + row] = mmvq_clamp_sqreluf(sum, clamp_scale);
        }
    }
    if (tok_mask & 2u) {
        float sum = __fadd_rn(s1, q3_K_dot_decoded(y_base + (size_t)1 * stride_col_y + 8, iqs, bq8_offset, d, vi, sc));
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (iqs == 0) {
            const uint32_t slot = (packed >> 8u) & 0xFu;
            dst[1u * stride_col_dst + slot * stride_channel_dst + row] = mmvq_clamp_sqreluf(sum, clamp_scale);
        }
    }
    if (tok_mask & 4u) {
        float sum = __fadd_rn(s2, q3_K_dot_decoded(y_base + (size_t)2 * stride_col_y + 8, iqs, bq8_offset, d, vi, sc));
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (iqs == 0) {
            const uint32_t slot = (packed >> 12u) & 0xFu;
            dst[2u * stride_col_dst + slot * stride_channel_dst + row] = mmvq_clamp_sqreluf(sum, clamp_scale);
        }
    }
    if (tok_mask & 8u) {
        float sum = __fadd_rn(s3, q3_K_dot_decoded(y_base + (size_t)3 * stride_col_y + 8, iqs, bq8_offset, d, vi, sc));
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (iqs == 0) {
            const uint32_t slot = (packed >> 16u) & 0xFu;
            dst[3u * stride_col_dst + slot * stride_channel_dst + row] = mmvq_clamp_sqreluf(sum, clamp_scale);
        }
    }
}

/* High-occupancy 1-warp-per-row Q3_K MoE DOWN kernel with shared-expert deduplication via umap.
 * Block: (32, 4) = 4 warps = 4 rows per block. Single launch for all T*top_k assignments.
 * Bit-identical reduction order to mul_mat_vec_q_moe. */
__launch_bounds__(128, 6)
static __global__ void mul_mat_vec_q3_K_moe_down_umap_kernel(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ umap, float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t top_k,
        const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_channel_x) {
    const uint32_t u = blockIdx.y;
    if (u >= (uint32_t)umap[0]) return;
    const uint32_t row = blockIdx.x * 4u + threadIdx.y;
    if (row >= nrows_x) return;

    const int lane = (int)threadIdx.x;
    const int iqs  = lane & 15;
    const int kb0  = lane >> 4; /* 0 for lanes 0..15, 1 for lanes 16..31 */
    const int32_t vslot = umap[1u + u * 2u];
    const uint32_t packed = (uint32_t)umap[1u + u * 2u + 1u];
    const uint32_t tok_mask = packed & 0xFu;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    int n_act = 0;
    if (tok_mask & 1u) { a0 = 0u * top_k + ((packed >> 4u) & 0xFu); n_act = 1; }
    if (tok_mask & 2u) { const uint32_t v = 1u * top_k + ((packed >> 8u) & 0xFu);  if (n_act == 0) a0 = v; else a1 = v; n_act++; }
    if (tok_mask & 4u) { const uint32_t v = 2u * top_k + ((packed >> 12u) & 0xFu); if (n_act == 0) a0 = v; else if (n_act == 1) a1 = v; else a2 = v; n_act++; }
    if (tok_mask & 8u) { const uint32_t v = 3u * top_k + ((packed >> 16u) & 0xFu); if (n_act == 0) a0 = v; else if (n_act == 1) a1 = v; else if (n_act == 2) a2 = v; else a3 = v; n_act++; }

    if (vslot < 0) {
        if (lane == 0) {
            if (n_act > 0) dst[(size_t)a0 * nrows_x + row] = 0.0f;
            if (n_act > 1) dst[(size_t)a1 * nrows_x + row] = 0.0f;
            if (n_act > 2) dst[(size_t)a2 * nrows_x + row] = 0.0f;
            if (n_act > 3) dst[(size_t)a3 * nrows_x + row] = 0.0f;
        }
        return;
    }

    const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
    const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
    const block_q3_K *bw = (const block_q3_K *)vx + (size_t)vslot * stride_channel_x + (size_t)row * stride_row_x;
    const block_q8_1 *y_base = (const block_q8_1 *)vy;
    const int blocks_per_row_x = (int)(ncols_x / QK_K);

    if (n_act == 1) {
        float acc0 = 0.0f;
        const block_q8_1 *y0 = y_base + (size_t)a0 * stride_col_y;
        for (int kb = kb0; kb < blocks_per_row_x; kb += 2) {
            float d3;
            int vi[QR3_K], sc[QR3_K];
            q3_K_load_decode(&bw[kb], iqs, bq8_offset, scale_offset, d3, vi, sc);
            acc0 += q3_K_dot_decoded(y0 + kb * (QK_K / QK8_1), iqs, bq8_offset, d3, vi, sc);
        }
        acc0 = warp_reduce_sum<32>(acc0);
        if (lane == 0) dst[(size_t)a0 * nrows_x + row] = isfinite(acc0) ? acc0 : 0.0f;
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const block_q8_1 *y0 = y_base + (size_t)a0 * stride_col_y;
    const block_q8_1 *y1 = y_base + (size_t)a1 * stride_col_y;
    const block_q8_1 *y2 = (n_act > 2) ? (y_base + (size_t)a2 * stride_col_y) : y0;
    const block_q8_1 *y3 = (n_act > 3) ? (y_base + (size_t)a3 * stride_col_y) : y0;
    for (int kb = kb0; kb < blocks_per_row_x; kb += 2) {
        float d3;
        int vi[QR3_K], sc[QR3_K];
        q3_K_load_decode(&bw[kb], iqs, bq8_offset, scale_offset, d3, vi, sc);
        const int kby = kb * (QK_K / QK8_1);
        acc0 += q3_K_dot_decoded(y0 + kby, iqs, bq8_offset, d3, vi, sc);
        acc1 += q3_K_dot_decoded(y1 + kby, iqs, bq8_offset, d3, vi, sc);
        if (n_act > 2) acc2 += q3_K_dot_decoded(y2 + kby, iqs, bq8_offset, d3, vi, sc);
        if (n_act > 3) acc3 += q3_K_dot_decoded(y3 + kby, iqs, bq8_offset, d3, vi, sc);
    }

    acc0 = warp_reduce_sum<32>(acc0);
    acc1 = warp_reduce_sum<32>(acc1);
    if (lane == 0) {
        dst[(size_t)a0 * nrows_x + row] = isfinite(acc0) ? acc0 : 0.0f;
        dst[(size_t)a1 * nrows_x + row] = isfinite(acc1) ? acc1 : 0.0f;
    }
    if (n_act > 2) {
        acc2 = warp_reduce_sum<32>(acc2);
        if (lane == 0) dst[(size_t)a2 * nrows_x + row] = isfinite(acc2) ? acc2 : 0.0f;
    }
    if (n_act > 3) {
        acc3 = warp_reduce_sum<32>(acc3);
        if (lane == 0) dst[(size_t)a3 * nrows_x + row] = isfinite(acc3) ? acc3 : 0.0f;
    }
}

void mul_mat_vec_q3_K_moe_up_umap_launch(
        const void * vx, const void * vy, const int32_t * umap, float * dst,
        const int ncols_x, const int nrows_x, const int n_tokens, const int top_k,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int stride_channel_x, const int stride_channel_dst,
        const float clamp_scale, cudaStream_t stream) {
    (void)ncols_x;
    const dim3 grid((nrows_x + 7) / 8, n_tokens * top_k, 1);
    const dim3 blk(32, 4, 1);
    mul_mat_vec_q3_K_moe_up_k768_umap_kernel<<<grid, blk, 0, stream>>>(
        vx, vy, umap, dst, (uint32_t)nrows_x, (uint32_t)stride_row_x,
        (uint32_t)stride_col_y, (uint32_t)stride_col_dst,
        (uint32_t)stride_channel_x, (uint32_t)stride_channel_dst, clamp_scale);
}

void mul_mat_vec_q3_K_moe_down_umap_launch(
        const void * vx, const void * vy, const int32_t * umap, float * dst,
        const int ncols_x, const int nrows_x, const int n_tokens, const int top_k,
        const int stride_row_x, const int stride_col_y,
        const int stride_channel_x, cudaStream_t stream) {
    const dim3 grid((nrows_x + 3) / 4, n_tokens * top_k, 1);
    const dim3 blk(32, 4, 1);
    mul_mat_vec_q3_K_moe_down_umap_kernel<<<grid, blk, 0, stream>>>(
        vx, vy, umap, dst, (uint32_t)ncols_x, (uint32_t)nrows_x, (uint32_t)top_k,
        (uint32_t)stride_row_x, (uint32_t)stride_col_y, (uint32_t)stride_channel_x);
}

static __device__ __forceinline__ void q8_0_load_v01(
        const block_q8_0 * __restrict__ bq, int iqs, bool odd_kb,
        float & dw, int & v0, int & v1) {
    dw = __half2float(bq->d);
    if (odd_kb) {
        /* sizeof(block_q8_0)=34; odd kb => bq->qs at +36 (4-byte aligned when vx is 4-byte aligned) */
        const int *p = (const int *)bq->qs + iqs;
        v0 = p[0];
        v1 = p[1];
    } else {
        /* even kb => bq is 4-byte aligned; K % 256 == 0 => blocks_per_row is even so kb+1 < blocks_per_row */
        const uint32_t *p = (const uint32_t *)((const char *)bq + iqs * 4);
        const uint32_t w0 = p[0];
        const uint32_t w1 = p[1];
        const uint32_t w2 = p[2];
        v0 = (int)__funnelshift_r(w0, w1, 16);
        v1 = (int)__funnelshift_r(w1, w2, 16);
    }
}

/* High-bandwidth 1-warp-per-row-group Q8_0 dense matvec for T = 1..4.
 * Loads each Q8_0 weight block ONCE into registers and dots against all N_TOK tokens
 * (zero shared memory, zero __syncthreads(), bit-identical across T=1..4!). */
template <int N_TOK, int ROWS_PER_WARP, int NWARPS>
__launch_bounds__(32 * NWARPS, 6)
static __global__ void mul_mat_vec_q8_0_dense_fast_kernel(
        const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const uint32_t blocks_per_row, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst) {
    const uint32_t row0 = (blockIdx.x * NWARPS + threadIdx.y) * ROWS_PER_WARP;
    if (row0 >= nrows_x) return;

    const int lane = (int)threadIdx.x;
    const int iqs  = (lane & 3) * 2; /* 0, 2, 4, 6 */
    const int kb0  = lane >> 2;      /* 0..7 */
    const bool odd_kb = (kb0 & 1) != 0;

    const block_q8_0 *w_base = (const block_q8_0 *)vx + (size_t)row0 * stride_row_x;
    const block_q8_1 *y_base = (const block_q8_1 *)vy;

    float acc[ROWS_PER_WARP][N_TOK];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) {
#pragma unroll
        for (int t = 0; t < N_TOK; t++) acc[r][t] = 0.0f;
    }

    for (uint32_t kb = (uint32_t)kb0; kb < blocks_per_row; kb += 8u) {
        int u0[N_TOK], u1[N_TOK];
        float d8[N_TOK];
#pragma unroll
        for (int t = 0; t < N_TOK; t++) {
            const block_q8_1 *yt = y_base + (size_t)t * stride_col_y + kb;
            u0[t] = get_int_b4(yt->qs, iqs);
            u1[t] = get_int_b4(yt->qs, iqs + 1);
            d8[t] = __low2float(yt->ds);
        }

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            if (ROWS_PER_WARP > 1 && row0 + (uint32_t)r >= nrows_x) continue;
            const block_q8_0 *bq = w_base + (size_t)r * stride_row_x + kb;
            float dw;
            int v0, v1;
            q8_0_load_v01(bq, iqs, odd_kb, dw, v0, v1);
#pragma unroll
            for (int t = 0; t < N_TOK; t++) {
                int sumi = ggml_cuda_dp4a(v0, u0[t], 0);
                sumi = ggml_cuda_dp4a(v1, u1[t], sumi);
                acc[r][t] += (float)sumi * (dw * d8[t]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; r++) {
        if (ROWS_PER_WARP > 1 && row0 + (uint32_t)r >= nrows_x) continue;
#pragma unroll
        for (int t = 0; t < N_TOK; t++) {
            const float s = warp_reduce_sum<32>(acc[r][t]);
            if (lane == 0) {
                dst[(size_t)t * stride_col_dst + row0 + (uint32_t)r] = s;
            }
        }
    }
}

template <int N_TOK>
static void mul_mat_vec_q8_0_dense_fast_dispatch(
        const void * vx, const void * vy, float * dst,
        const uint32_t blocks_per_row, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        cudaStream_t stream) {
    if (nrows_x >= 4096u) {
        const dim3 grid((nrows_x + 7u) / 8u, 1, 1);
        const dim3 blk(32, 4, 1);
        mul_mat_vec_q8_0_dense_fast_kernel<N_TOK, 2, 4><<<grid, blk, 0, stream>>>(
            vx, vy, dst, blocks_per_row, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
    } else if (nrows_x >= 256u) {
        const dim3 grid((nrows_x + 3u) / 4u, 1, 1);
        const dim3 blk(32, 4, 1);
        mul_mat_vec_q8_0_dense_fast_kernel<N_TOK, 1, 4><<<grid, blk, 0, stream>>>(
            vx, vy, dst, blocks_per_row, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
    } else {
        const dim3 grid(nrows_x, 1, 1);
        const dim3 blk(32, 1, 1);
        mul_mat_vec_q8_0_dense_fast_kernel<N_TOK, 1, 1><<<grid, blk, 0, stream>>>(
            vx, vy, dst, blocks_per_row, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
    }
}

struct ds4_q8_multi_desc {
    int n_projs;
    uint32_t total_rows;
    uint32_t row_off[7];
    const void * W[6];
    float * dst[6];
    uint32_t stride_dst[6];
};

/* Multi-projection fused Q8_0 dense matvec for T = 1..4 (up to 6 matrices sharing vy).
 * Eliminates launch overhead & small-M wave quantization on GDP (q,k,v,dec,beta,gate)
 * and Attention (q,k,v,idx_wk,idx_wi). Bit-identical to per-projection fast kernel! */
template <int N_TOK>
__launch_bounds__(128, 6)
static __global__ void mul_mat_vec_q8_0_dense_multi_kernel(
        const ds4_q8_multi_desc desc, const void * __restrict__ vy,
        const uint32_t blocks_per_row, const uint32_t stride_row_x, const uint32_t stride_col_y) {
    const uint32_t g_row = blockIdx.x * 4u + threadIdx.y;
    if (g_row >= desc.total_rows) return;

    int p = 0;
#pragma unroll
    for (int j = 1; j < 6; j++) {
        if (j < desc.n_projs && g_row >= desc.row_off[j]) p = j;
    }
    const uint32_t row = g_row - desc.row_off[p];

    const int lane = (int)threadIdx.x;
    const int iqs  = (lane & 3) * 2;
    const int kb0  = lane >> 2;
    const bool odd_kb = (kb0 & 1) != 0;

    const block_q8_0 *w_base = (const block_q8_0 *)desc.W[p] + (size_t)row * stride_row_x;
    const block_q8_1 *y_base = (const block_q8_1 *)vy;
    float *dst_p = desc.dst[p];
    const uint32_t sd_p = desc.stride_dst[p];

    float acc[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; t++) acc[t] = 0.0f;

    for (uint32_t kb = (uint32_t)kb0; kb < blocks_per_row; kb += 8u) {
        float dw;
        int v0, v1;
        q8_0_load_v01(w_base + kb, iqs, odd_kb, dw, v0, v1);
#pragma unroll
        for (int t = 0; t < N_TOK; t++) {
            const block_q8_1 *yt = y_base + (size_t)t * stride_col_y + kb;
            const int u0 = get_int_b4(yt->qs, iqs);
            const int u1 = get_int_b4(yt->qs, iqs + 1);
            const float d8 = __low2float(yt->ds);
            int sumi = ggml_cuda_dp4a(v0, u0, 0);
            sumi = ggml_cuda_dp4a(v1, u1, sumi);
            acc[t] += (float)sumi * (dw * d8);
        }
    }

#pragma unroll
    for (int t = 0; t < N_TOK; t++) {
        const float s = warp_reduce_sum<32>(acc[t]);
        if (lane == 0) {
            dst_p[(size_t)t * sd_p + row] = s;
        }
    }
}

void mul_mat_vec_q8_0_dense_multi_launch(
        int n_projs, const void * const * vx, const void * vy, float * const * dst,
        const int * nrows_x, const int ncols_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, cudaStream_t stream) {
    ds4_q8_multi_desc desc = {};
    desc.n_projs = n_projs;
    uint32_t off = 0u;
    for (int i = 0; i < n_projs; i++) {
        desc.row_off[i] = off;
        desc.W[i] = vx[i];
        desc.dst[i] = dst[i];
        desc.stride_dst[i] = (uint32_t)nrows_x[i];
        off += (uint32_t)nrows_x[i];
    }
    desc.row_off[n_projs] = off;
    desc.total_rows = off;
    const uint32_t bpr = (uint32_t)(ncols_x / QK8_0);
    const dim3 grid((off + 3u) / 4u, 1, 1);
    const dim3 blk(32, 4, 1);
    switch (ncols_dst) {
        case 1: mul_mat_vec_q8_0_dense_multi_kernel<1><<<grid, blk, 0, stream>>>(desc, vy, bpr, (uint32_t)stride_row_x, (uint32_t)stride_col_y); break;
        case 2: mul_mat_vec_q8_0_dense_multi_kernel<2><<<grid, blk, 0, stream>>>(desc, vy, bpr, (uint32_t)stride_row_x, (uint32_t)stride_col_y); break;
        case 3: mul_mat_vec_q8_0_dense_multi_kernel<3><<<grid, blk, 0, stream>>>(desc, vy, bpr, (uint32_t)stride_row_x, (uint32_t)stride_col_y); break;
        case 4: mul_mat_vec_q8_0_dense_multi_kernel<4><<<grid, blk, 0, stream>>>(desc, vy, bpr, (uint32_t)stride_row_x, (uint32_t)stride_col_y); break;
        default: break;
    }
}

void mul_mat_vec_q8_0_dense_fast_launch(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    const uint32_t bpr = (uint32_t)(ncols_x / QK8_0);
    switch (ncols_dst) {
        case 1: mul_mat_vec_q8_0_dense_fast_dispatch<1>(vx, vy, dst, bpr, (uint32_t)nrows_x, (uint32_t)stride_row_x, (uint32_t)stride_col_y, (uint32_t)stride_col_dst, stream); break;
        case 2: mul_mat_vec_q8_0_dense_fast_dispatch<2>(vx, vy, dst, bpr, (uint32_t)nrows_x, (uint32_t)stride_row_x, (uint32_t)stride_col_y, (uint32_t)stride_col_dst, stream); break;
        case 3: mul_mat_vec_q8_0_dense_fast_dispatch<3>(vx, vy, dst, bpr, (uint32_t)nrows_x, (uint32_t)stride_row_x, (uint32_t)stride_col_y, (uint32_t)stride_col_dst, stream); break;
        case 4: mul_mat_vec_q8_0_dense_fast_dispatch<4>(vx, vy, dst, bpr, (uint32_t)nrows_x, (uint32_t)stride_row_x, (uint32_t)stride_col_y, (uint32_t)stride_col_dst, stream); break;
        default: break;
    }
}

/* Indexed Q8_0 T=1 matvec for adaptive MTP draft vocabulary: reads W[row_ids[r]] for r in 0..M_sub-1.
 * Sorted row_ids preserve streaming GDDR6X bandwidth (identical to contiguous dense_fast). */
__launch_bounds__(128, 6)
static __global__ void mul_mat_vec_q8_0_indexed_kernel(
        const void * __restrict__ vx, const void * __restrict__ vy,
        const int32_t * __restrict__ row_ids, float * __restrict__ dst,
        const uint32_t blocks_per_row, const uint32_t nrows_sub, const uint32_t stride_row_x) {
    const uint32_t row0 = (blockIdx.x * 4u + threadIdx.y) * 2u;
    if (row0 >= nrows_sub) return;

    const int lane = (int)threadIdx.x;
    const int iqs  = (lane & 3) * 2;
    const int kb0  = lane >> 2;
    const bool odd_kb = (kb0 & 1) != 0;

    const uint32_t wr0 = (uint32_t)row_ids[row0];
    const bool has1 = (row0 + 1u < nrows_sub);
    const uint32_t wr1 = has1 ? (uint32_t)row_ids[row0 + 1u] : wr0;

    const block_q8_0 *w0 = (const block_q8_0 *)vx + (size_t)wr0 * stride_row_x;
    const block_q8_0 *w1 = (const block_q8_0 *)vx + (size_t)wr1 * stride_row_x;
    const block_q8_1 *y_base = (const block_q8_1 *)vy;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t kb = (uint32_t)kb0; kb < blocks_per_row; kb += 8u) {
        const block_q8_1 *yt = y_base + kb;
        const int u0 = get_int_b4(yt->qs, iqs);
        const int u1 = get_int_b4(yt->qs, iqs + 1);
        const float d8 = __low2float(yt->ds);

        float dw;
        int v0, v1;
        q8_0_load_v01(w0 + kb, iqs, odd_kb, dw, v0, v1);
        int sumi = ggml_cuda_dp4a(v0, u0, 0);
        sumi = ggml_cuda_dp4a(v1, u1, sumi);
        acc0 += (float)sumi * (dw * d8);

        if (has1) {
            q8_0_load_v01(w1 + kb, iqs, odd_kb, dw, v0, v1);
            int sumi1 = ggml_cuda_dp4a(v0, u0, 0);
            sumi1 = ggml_cuda_dp4a(v1, u1, sumi1);
            acc1 += (float)sumi1 * (dw * d8);
        }
    }

    const float s0 = warp_reduce_sum<32>(acc0);
    const float s1 = has1 ? warp_reduce_sum<32>(acc1) : 0.0f;
    if (lane == 0) {
        dst[row0] = s0;
        if (has1) dst[row0 + 1u] = s1;
    }
}

extern "C" int ds4_mmvq_q8_0_indexed(
        const void * W, const float * X_f32, const int32_t * row_ids, float * out_f32,
        int M_sub, int K, cudaStream_t stream) {
    if (!W || !X_f32 || !row_ids || !out_f32 || M_sub <= 0 || K <= 0 || (K % 256) != 0) return -1;
    static void *g_idx_y = nullptr;
    static size_t g_idx_y_cap = 0;
    const size_t need = (size_t)(K / QK8_1) * sizeof(block_q8_1);
    if (need > g_idx_y_cap) {
        const size_t alloc_b = need < 65536u ? 65536u : need;
        void *np = nullptr;
        if (cudaMalloc(&np, alloc_b) != cudaSuccess) {
            (void)cudaGetLastError();
            return -2;
        }
        if (g_idx_y) (void)cudaFree(g_idx_y);
        g_idx_y = np;
        g_idx_y_cap = alloc_b;
    }
    quantize_row_q8_1_cuda(X_f32, nullptr, g_idx_y, GGML_TYPE_Q8_0,
                           (int64_t)K, (int64_t)K, (int64_t)K, (int64_t)K,
                           (int64_t)K, 1, 1, 1, stream);
    const uint32_t bpr = (uint32_t)(K / QK8_0);
    const dim3 grid(((uint32_t)M_sub + 7u) / 8u, 1, 1);
    const dim3 blk(32, 4, 1);
    mul_mat_vec_q8_0_indexed_kernel<<<grid, blk, 0, stream>>>(
        W, g_idx_y, row_ids, out_f32, bpr, (uint32_t)M_sub, bpr);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

// ds4: ggml-graph entry points elided.  ds4 calls mul_mat_vec_q_switch_type
// (above) directly through ds4_mmq.cu and never builds ggml_tensor structs.
// Re-enable with DS4_MMVQ_INCLUDE_GGML_ENTRIES if the full upstream entries
// are needed for parity comparisons against llama.cpp.
#ifdef DS4_MMVQ_INCLUDE_GGML_ENTRIES
void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1.get(), ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
#endif // DS4_MMVQ_INCLUDE_GGML_ENTRIES
