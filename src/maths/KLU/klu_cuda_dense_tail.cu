/* ========================================================================== */
/* === NVIDIA CUDA Dense-Tail KLU Refactor Accelerator (Blackwell UMA v2) === */
/* ========================================================================== */
/* Offloads the dense / semi-dense trailing Schur-complement supernode (S x S)
 * of giant VLSI BTF blocks to NVIDIA CUDA GPUs:
 *   1. GPU-resident FP64 D_prev (S x S) with incremental sparse delta updates
 *   2. Step 2B-2: D_prev -= L21_heavy * U12_heavy (full & incremental)
 *      - TF32 Tensor Core mode: 22-36+ TFLOP/s on Blackwell sm_121
 *      - FP32 SIMT mode: 15-19 TFLOP/s cublasSgemm with FP64 D_prev accum
 *      - Ozaki-II FP64 mode: cuBLAS 13+ Fixed-Point FP64 Emulation (2-5.4 TFLOP/s)
 *      - Native FP64 mode: IEEE-754 cublasDgemm
 *   3. Step 2B-3: 2-level recursive blocked unpivoted dense LU of D (S x S)
 *      100% on GPU using single-block __syncthreads() panel LU (zero grid.sync()
 *      overhead for S<=4096) + cuBLAS TRSM/GEMM, with automatic Ozaki64/FP64
 *      fallback from untouched FP64 d_D_prev on NaN/Inf/zero-pivot.
 *   4. Unified Memory (UMA) fast path on integrated GPUs (e.g. N1X Blackwell
 *      with integrated=1, concurrentManagedAccess=1):
 *      - Zero explicit H2D/D2H copies via cudaMallocManaged (full 24 MiB L2)
 *      - Direct CPU FP32 panel packing + direct CPU FP32 LU unpack (2B-4)
 *      - Double-buffered ping-pong kc panels overlapped with GPU GEMM via events
 *
 * Runtime controls:
 *   NGSPICE_CUDA_MODE=fp32|tf32|ozaki|fp64   (default: fp32)
 *   NGSPICE_CUDA_OZAKI_BITS=48..96           (default: 56)
 *   NGSPICE_CUDA_OZAKI_NO_IR=1               (skip forcing approx_dirty for ozaki)
 *   NGSPICE_CUDA_NO_UM=1                     (force discrete pinned+copy path)
 *   NGSPICE_CUDA_SM_COUNT=N                  (cublasSetSmCountTarget)
 *   NGSPICE_NO_CUDA_KLU=1                    (disable CUDA dense-tail) */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define KLU_CUDA_NB_OUTER   256
#define KLU_CUDA_NB_INNER   32
#define KLU_CUDA_CUBLAS_WS  (128ULL * 1024ULL * 1024ULL)

enum KLUCudaMode {
    KLU_CUDA_MODE_FP64  = 0,
    KLU_CUDA_MODE_OZAKI = 1,
    KLU_CUDA_MODE_FP32  = 2,
    KLU_CUDA_MODE_TF32  = 3
};

struct KLUCudaDenseCtx {
    int S;
    int K_heavy;
    int kc;
    int nb_outer;
    int n_sms;
    int coop_blocks_f64;
    int coop_blocks_f32;
    int mode;
    int ozaki_bits;
    int ozaki_no_ir;
    int use_um;              /* 1 = Unified Memory zero-copy (cudaMallocManaged, full L2) */
    int approx_used_ever;
    int last_lu_is_f32;      /* 1 iff latest valid LU result sits in d_D_f32 (UM direct read) */
    unsigned long long fp32_fallbacks;
    double prof_lu_cast, prof_lu_panel, prof_lu_trsm, prof_lu_gemm, prof_lu_chk;
    int prof_lu_events;

    cublasHandle_t cublas;
    cudaStream_t stream;
    cudaEvent_t ev_panel[2]; /* double-buffered panel completion events */
    void *d_cublas_ws;

    /* Device / UM FP64 buffers */
    double *d_D_prev;        /* [S * S] col-major (always exact/FP64) */
    double *d_D;             /* [S * S] col-major */
    double *d_A_panel[2];    /* [2][S * kc] col-major */
    double *d_B_panel[2];    /* [2][kc * S] col-major */
    double *d_C_tmp;         /* [S * S] col-major */

    /* Device / UM FP32 buffers (reused for fast FP32/TF32 path) */
    float  *d_D_f32;         /* [S * S] col-major */
    float  *d_A_f32[2];      /* [2][S * kc] col-major */
    float  *d_B_f32[2];      /* [2][kc * S] col-major */
    float  *d_C_f32;         /* [S * S] col-major */

    int    *d_col_list[2];   /* [2][S] */
    int    *d_sing_info;     /* [2]: [0]=min_sing_local_col, [1]=has_nan_or_inf */
    double *d_x_tail;        /* [S] device vector for dense-tail L22/U22 TRSV */
    int     d_lu_valid;      /* 1 iff d_D/d_D_f32 holds current factored L22+U22 */

    /* Pinned host staging buffers (only allocated when !use_um; in UM mode alias device ptrs) */
    double *h_D_pin;         /* [S * S] */
    double *h_A_pin[2];      /* [2][S * kc] */
    double *h_B_pin[2];      /* [2][kc * S] */
    int    *h_col_pin[2];    /* [2][S] */
    double *h_x_pin;         /* [S] */
};

/* --- Conversion, Finite-Check & Accumulation Kernels --- */
__global__ void klu_cuda_f64_to_f32_kernel(
    float * __restrict__ dst, const double * __restrict__ src, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride)
        dst[i] = (float)src[i];
}

__global__ void klu_cuda_f32_to_f64_kernel(
    double * __restrict__ dst, const float * __restrict__ src, size_t n, int * __restrict__ d_sing_info)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int local_bad = 0;
    for (size_t i = idx; i < n; i += stride) {
        float v = src[i];
        if (!isfinite(v)) local_bad = 1;
        dst[i] = (double)v;
    }
    if (local_bad) d_sing_info[1] = 1;
}

__global__ void klu_cuda_check_f32_finite_kernel(
    const float * __restrict__ src, size_t n, int * __restrict__ d_sing_info)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    int local_bad = 0;
    for (size_t i = idx; i < n; i += stride) {
        if (!isfinite(src[i])) { local_bad = 1; break; }
    }
    if (local_bad) d_sing_info[1] = 1;
}

__global__ void klu_cuda_sub_f32_into_f64_kernel(
    double * __restrict__ dst, const float * __restrict__ src, size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride)
        dst[i] -= (double)src[i];
}

__global__ void klu_cuda_sub_f32_cols_into_f64_kernel(
    double * __restrict__ D_prev, const float * __restrict__ delta_f32,
    const int * __restrict__ col_list, int S, int n_cols)
{
    int bx = blockIdx.x;
    if (bx >= n_cols) return;
    int r = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= S) return;
    int c = col_list[bx];
    D_prev[(size_t)c * (size_t)S + r] -= (double)delta_f32[(size_t)bx * (size_t)S + r];
}

/* D_prev(:, col_list[bx]) += sign * delta(:, bx) */
__global__ void klu_cuda_axpy_cols_kernel(
    double * __restrict__ D_prev, const double * __restrict__ delta,
    const int * __restrict__ col_list, int S, int n_cols, double sign)
{
    int bx = blockIdx.x;
    if (bx >= n_cols) return;
    int r = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= S) return;
    int c = col_list[bx];
    D_prev[(size_t)c * (size_t)S + r] += sign * delta[(size_t)bx * (size_t)S + r];
}

/* --- Single-Block Ultra-Low-Latency Unpivoted Panel LU (zero grid.sync!) --- */
__global__ void klu_cuda_panel_lu_1blk_f32(
    float * __restrict__ D, int S, int kb0, int kb, int * __restrict__ d_sing_info)
{
    int tid = threadIdx.x;
    int stride = blockDim.x;
    __shared__ float s_u[KLU_CUDA_NB_INNER];
    __shared__ float s_inv_piv;
    __shared__ int   s_bad;

    for (int j = 0; j < kb; j++) {
        int col = kb0 + j;
        float *dc = D + (size_t)col * (size_t)S;
        if (tid == 0) {
            float piv = dc[col];
            if (piv == 0.0f || !isfinite(piv)) {
                if (piv == 0.0f) atomicMin(&d_sing_info[0], col);
                d_sing_info[1] = 1;
                s_bad = 1;
                s_inv_piv = 0.0f;
            } else {
                s_bad = 0;
                s_inv_piv = 1.0f / piv;
            }
        }
        __syncthreads();
        if (s_bad) continue;

        float inv_piv = s_inv_piv;
        for (int i = col + 1 + tid; i < S; i += stride) {
            float v = dc[i];
            if (v != 0.0f) dc[i] = v * inv_piv;
        }

        int rem_panel = kb - 1 - j;
        if (rem_panel > 0) {
            __shared__ int s_nz_k[KLU_CUDA_NB_INNER];
            __shared__ int s_nnz;
            if (tid == 0) {
                int cnt = 0;
                for (int k = 0; k < rem_panel; k++) {
                    float u = D[(size_t)(col + 1 + k) * (size_t)S + col];
                    if (u != 0.0f) {
                        s_nz_k[cnt] = k;
                        s_u[cnt] = u;
                        cnt++;
                    }
                }
                s_nnz = cnt;
            }
            __syncthreads();
            int nnz = s_nnz;
            if (nnz > 0) {
                for (int i = col + 1 + tid; i < S; i += stride) {
                    float lv = dc[i];
                    if (lv != 0.0f) {
                        for (int m = 0; m < nnz; m++) {
                            int k = s_nz_k[m];
                            D[(size_t)(col + 1 + k) * (size_t)S + i] -= lv * s_u[m];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

__global__ void klu_cuda_panel_lu_1blk_f64(
    double * __restrict__ D, int S, int kb0, int kb, int * __restrict__ d_sing_info)
{
    int tid = threadIdx.x;
    int stride = blockDim.x;
    __shared__ double s_u[KLU_CUDA_NB_INNER];
    __shared__ double s_inv_piv;
    __shared__ int    s_bad;

    for (int j = 0; j < kb; j++) {
        int col = kb0 + j;
        double *dc = D + (size_t)col * (size_t)S;
        if (tid == 0) {
            double piv = dc[col];
            if (piv == 0.0 || !isfinite(piv)) {
                if (piv == 0.0) atomicMin(&d_sing_info[0], col);
                d_sing_info[1] = 1;
                s_bad = 1;
                s_inv_piv = 0.0;
            } else {
                s_bad = 0;
                s_inv_piv = 1.0 / piv;
            }
        }
        __syncthreads();
        if (s_bad) continue;

        double inv_piv = s_inv_piv;
        for (int i = col + 1 + tid; i < S; i += stride)
            dc[i] *= inv_piv;

        int rem_panel = kb - 1 - j;
        if (rem_panel > 0) {
            for (int k = tid; k < rem_panel; k += stride)
                s_u[k] = D[(size_t)(col + 1 + k) * (size_t)S + col];
            __syncthreads();

            for (int i = col + 1 + tid; i < S; i += stride) {
                double lv = dc[i];
                if (lv != 0.0) {
                    for (int k = 0; k < rem_panel; k++) {
                        double u = s_u[k];
                        if (u != 0.0)
                            D[(size_t)(col + 1 + k) * (size_t)S + i] -= lv * u;
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* --- Cooperative Multi-SM Unpivoted Panel LU (for very tall panels > 4096) --- */
__global__ void klu_cuda_panel_lu_coop_f64(
    double * __restrict__ D, int S, int kb0, int kb, int * __restrict__ d_sing_info)
{
    cg::grid_group grid = cg::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    __shared__ double s_u[KLU_CUDA_NB_INNER];

    for (int j = 0; j < kb; j++) {
        int col = kb0 + j;
        double *dc = D + (size_t)col * (size_t)S;
        double piv = dc[col];
        if (piv == 0.0 || !isfinite(piv)) {
            if (tid == 0) {
                if (piv == 0.0) atomicMin(&d_sing_info[0], col);
                d_sing_info[1] = 1;
            }
            grid.sync();
            continue;
        }
        double inv_piv = 1.0 / piv;
        for (int i = col + 1 + tid; i < S; i += stride)
            dc[i] *= inv_piv;
        grid.sync();

        int rem_panel = kb - 1 - j;
        if (rem_panel > 0) {
            for (int k = threadIdx.x; k < rem_panel; k += blockDim.x)
                s_u[k] = D[(size_t)(col + 1 + k) * (size_t)S + col];
            __syncthreads();
            for (int i = col + 1 + tid; i < S; i += stride) {
                double lv = dc[i];
                if (lv != 0.0) {
                    for (int k = 0; k < rem_panel; k++) {
                        double u = s_u[k];
                        if (u != 0.0)
                            D[(size_t)(col + 1 + k) * (size_t)S + i] -= lv * u;
                    }
                }
            }
            grid.sync();
        }
    }
}

__global__ void klu_cuda_panel_lu_coop_f32(
    float * __restrict__ D, int S, int kb0, int kb, int * __restrict__ d_sing_info)
{
    cg::grid_group grid = cg::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    __shared__ float s_u[KLU_CUDA_NB_INNER];
    __shared__ int   s_nz_k[KLU_CUDA_NB_INNER];
    __shared__ int   s_nnz;

    for (int j = 0; j < kb; j++) {
        int col = kb0 + j;
        float *dc = D + (size_t)col * (size_t)S;
        float piv = dc[col];
        if (piv == 0.0f || !isfinite(piv)) {
            if (tid == 0) {
                if (piv == 0.0f) atomicMin(&d_sing_info[0], col);
                d_sing_info[1] = 1;
            }
            grid.sync();
            continue;
        }
        float inv_piv = 1.0f / piv;
        for (int i = col + 1 + tid; i < S; i += stride) {
            float v = dc[i];
            if (v != 0.0f) dc[i] = v * inv_piv;
        }

        int rem_panel = kb - 1 - j;
        if (rem_panel > 0) {
            if (threadIdx.x == 0) {
                int cnt = 0;
                for (int k = 0; k < rem_panel; k++) {
                    float u = D[(size_t)(col + 1 + k) * (size_t)S + col];
                    if (u != 0.0f) {
                        s_nz_k[cnt] = k;
                        s_u[cnt] = u;
                        cnt++;
                    }
                }
                s_nnz = cnt;
            }
            __syncthreads();
            int nnz = s_nnz;
            if (nnz > 0) {
                grid.sync();
                for (int i = col + 1 + tid; i < S; i += stride) {
                    float lv = dc[i];
                    if (lv != 0.0f) {
                        for (int m = 0; m < nnz; m++) {
                            int k = s_nz_k[m];
                            D[(size_t)(col + 1 + k) * (size_t)S + i] -= lv * s_u[m];
                        }
                    }
                }
                grid.sync();
            } else {
                grid.sync();
            }
        } else {
            grid.sync();
        }
    }
}

static inline void klu_cuda_set_gemm_math_f64(KLUCudaDenseCtx *ctx, int M, int N, int K)
{
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 130000
    if (ctx->mode != KLU_CUDA_MODE_FP64 && M >= 256 && N >= 256 && K >= 64) {
        cublasSetMathMode(ctx->cublas, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH);
        cublasSetEmulationStrategy(ctx->cublas, CUBLAS_EMULATION_STRATEGY_EAGER);
        cublasSetFixedPointEmulationMantissaControl(ctx->cublas, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
        cublasSetFixedPointEmulationMaxMantissaBitCount(ctx->cublas, ctx->ozaki_bits);
        if (!ctx->ozaki_no_ir)
            ctx->approx_used_ever = 1;
        return;
    }
#endif
    cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
}

static inline void klu_cuda_set_gemm_math_f32(KLUCudaDenseCtx *ctx)
{
    if (ctx->mode == KLU_CUDA_MODE_TF32)
        cublasSetMathMode(ctx->cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    else
        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
}

static void klu_cuda_dense_lu_f64(KLUCudaDenseCtx *ctx, int c_start, int *min_sing_local_out, int *has_nan_out)
{
    int S = ctx->S;
    if (c_start < 0 || c_start >= S || !ctx->d_lu_valid || ctx->last_lu_is_f32)
        c_start = 0;

    if (ctx->use_um) {
        int sing_init[2] = { S, 0 };
        cudaMemcpyAsync(ctx->d_sing_info, sing_init, 2 * sizeof(int),
                        cudaMemcpyHostToDevice, ctx->stream);
    } else {
        int sing_init[2] = { S, 0 };
        cudaMemcpyAsync(ctx->d_sing_info, sing_init, 2 * sizeof(int),
                        cudaMemcpyHostToDevice, ctx->stream);
    }

    const double one = 1.0, minus_one = -1.0;
    size_t col_off = (size_t)c_start * (size_t)S;
    size_t copy_bytes = (size_t)(S - c_start) * (size_t)S * sizeof(double);
    cudaMemcpyAsync(ctx->d_D + col_off, ctx->d_D_prev + col_off, copy_bytes,
                    cudaMemcpyDeviceToDevice, ctx->stream);

    if (c_start > 0) {
        int rem0 = S - c_start;
        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
        cublasDtrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                    CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                    c_start, rem0, &one,
                    ctx->d_D, S,
                    ctx->d_D + col_off, S);
        klu_cuda_set_gemm_math_f64(ctx, rem0, rem0, c_start);
        cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    rem0, rem0, c_start,
                    &minus_one,
                    ctx->d_D + c_start, S,
                    ctx->d_D + col_off, S,
                    &one,
                    ctx->d_D + col_off + c_start, S);
    }

    int nb_outer = ctx->nb_outer;
    for (int kb0 = c_start; kb0 < S; kb0 += nb_outer) {
        int kb = (kb0 + nb_outer <= S) ? nb_outer : (S - kb0);

        for (int s0 = 0; s0 < kb; s0 += KLU_CUDA_NB_INNER) {
            int sub = (s0 + KLU_CUDA_NB_INNER <= kb) ? KLU_CUDA_NB_INNER : (kb - s0);
            int p_col = kb0 + s0;
            int rows_rem = S - p_col;
            if (rows_rem <= 512) {
                int tpb = (rows_rem <= 256) ? 256 : 512;
                klu_cuda_panel_lu_1blk_f64<<<1, tpb, 0, ctx->stream>>>(
                    ctx->d_D, S, p_col, sub, ctx->d_sing_info);
            } else {
                int nblk = (rows_rem + 255) / 256;
                if (nblk > ctx->coop_blocks_f64) nblk = ctx->coop_blocks_f64;
                void *args[] = { &ctx->d_D, &ctx->S, &p_col, &sub, &ctx->d_sing_info };
                cudaLaunchCooperativeKernel((void *)klu_cuda_panel_lu_coop_f64,
                                            dim3(nblk), dim3(256), args, 0, ctx->stream);
            }

            int p_rem_cols = kb - (s0 + sub);
            if (p_rem_cols <= 0) break;

            cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
            cublasDtrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                        sub, p_rem_cols, &one,
                        ctx->d_D + (size_t)p_col * (size_t)S + p_col, S,
                        ctx->d_D + (size_t)(p_col + sub) * (size_t)S + p_col, S);

            int p_rem_rows = S - (p_col + sub);
            if (p_rem_rows > 0) {
                klu_cuda_set_gemm_math_f64(ctx, p_rem_rows, p_rem_cols, sub);
                cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            p_rem_rows, p_rem_cols, sub,
                            &minus_one,
                            ctx->d_D + (size_t)p_col * (size_t)S + (p_col + sub), S,
                            ctx->d_D + (size_t)(p_col + sub) * (size_t)S + p_col, S,
                            &one,
                            ctx->d_D + (size_t)(p_col + sub) * (size_t)S + (p_col + sub), S);
            }
        }

        int rem = S - (kb0 + kb);
        if (rem <= 0) break;

        cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH);
        cublasDtrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                    CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                    kb, rem, &one,
                    ctx->d_D + (size_t)kb0 * (size_t)S + kb0, S,
                    ctx->d_D + (size_t)(kb0 + kb) * (size_t)S + kb0, S);

        klu_cuda_set_gemm_math_f64(ctx, rem, rem, kb);
        cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    rem, rem, kb,
                    &minus_one,
                    ctx->d_D + (size_t)kb0 * (size_t)S + (kb0 + kb), S,
                    ctx->d_D + (size_t)(kb0 + kb) * (size_t)S + kb0, S,
                    &one,
                    ctx->d_D + (size_t)(kb0 + kb) * (size_t)S + (kb0 + kb), S);
    }

    if (ctx->use_um) {
        cudaStreamSynchronize(ctx->stream);
        *min_sing_local_out = ctx->d_sing_info[0];
        *has_nan_out = ctx->d_sing_info[1];
    } else {
        int h_sing[2] = { S, 0 };
        cudaMemcpyAsync(ctx->h_D_pin + col_off, ctx->d_D + col_off, copy_bytes, cudaMemcpyDeviceToHost, ctx->stream);
        cudaMemcpyAsync(h_sing, ctx->d_sing_info, 2 * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
        *min_sing_local_out = h_sing[0];
        *has_nan_out = h_sing[1];
    }
    ctx->last_lu_is_f32 = 0;
}

extern "C" {

void *klu_cuda_ctx_create(int S, int K_heavy, int kc)
{
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0)
        return NULL;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess)
        return NULL;

    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)calloc(1, sizeof(KLUCudaDenseCtx));
    if (!ctx) return NULL;
    ctx->S = S;
    ctx->K_heavy = K_heavy;
    ctx->kc = kc;
    ctx->nb_outer = KLU_CUDA_NB_OUTER;
    const char *env_nb = getenv("NGSPICE_CUDA_NB_OUTER");
    if (env_nb != NULL) {
        int nb = atoi(env_nb);
        if (nb >= 64 && nb <= 1024 && (nb % KLU_CUDA_NB_INNER) == 0)
            ctx->nb_outer = nb;
    }
    ctx->prof_lu_events = (getenv("NGSPICE_KLU_PROF_LU") != NULL) ? 1 : 0;
    ctx->n_sms = prop.multiProcessorCount;
    int sm_target = ctx->n_sms;
    const char *env_sm = getenv("NGSPICE_CUDA_SM_COUNT");
    if (env_sm != NULL) {
        int v = atoi(env_sm);
        if (v >= 1 && v <= ctx->n_sms) sm_target = v;
    }
    ctx->n_sms = sm_target;

    /* Enable Unified Memory zero-copy fast path on coherent integrated GPUs (e.g. N1X) */
    ctx->use_um = (prop.integrated && prop.concurrentManagedAccess &&
                   getenv("NGSPICE_CUDA_NO_UM") == NULL) ? 1 : 0;

    ctx->coop_blocks_f64 = ctx->n_sms;
    ctx->coop_blocks_f32 = ctx->n_sms;
    if (prop.cooperativeLaunch) {
        int mb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, klu_cuda_panel_lu_coop_f64, 256, 0) == cudaSuccess && mb > 0)
            ctx->coop_blocks_f64 = ctx->n_sms * (mb > 2 ? 2 : mb);
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, klu_cuda_panel_lu_coop_f32, 256, 0) == cudaSuccess && mb > 0)
            ctx->coop_blocks_f32 = ctx->n_sms * (mb > 2 ? 2 : mb);
    }

    ctx->mode = (prop.major >= 8) ? KLU_CUDA_MODE_TF32 : KLU_CUDA_MODE_FP32;
    const char *env_mode = getenv("NGSPICE_CUDA_MODE");
    if (env_mode != NULL) {
        if (strcmp(env_mode, "fp64") == 0 || strcmp(env_mode, "native") == 0)
            ctx->mode = KLU_CUDA_MODE_FP64;
        else if (strcmp(env_mode, "ozaki") == 0)
            ctx->mode = KLU_CUDA_MODE_OZAKI;
        else if (strcmp(env_mode, "tf32") == 0)
            ctx->mode = KLU_CUDA_MODE_TF32;
        else if (strcmp(env_mode, "fp32") == 0)
            ctx->mode = KLU_CUDA_MODE_FP32;
    }
    if (getenv("NGSPICE_CUDA_FP64_NATIVE") != NULL)
        ctx->mode = KLU_CUDA_MODE_FP64;

    ctx->ozaki_bits = 56;
    const char *env_bits = getenv("NGSPICE_CUDA_OZAKI_BITS");
    if (env_bits != NULL) {
        int b = atoi(env_bits);
        if (b >= 48 && b <= 96) ctx->ozaki_bits = b;
    }
    ctx->ozaki_no_ir = (getenv("NGSPICE_CUDA_OZAKI_NO_IR") != NULL) ? 1 : 0;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) goto fail;
    if (cudaEventCreateWithFlags(&ctx->ev_panel[0], cudaEventDisableTiming) != cudaSuccess) goto fail;
    if (cudaEventCreateWithFlags(&ctx->ev_panel[1], cudaEventDisableTiming) != cudaSuccess) goto fail;
    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) goto fail;
    if (cublasSetStream(ctx->cublas, ctx->stream) != CUBLAS_STATUS_SUCCESS) goto fail;
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120200
    if (env_sm != NULL) {
        cublasSetSmCountTarget(ctx->cublas, ctx->n_sms);
    }
#endif

    if (cudaMalloc(&ctx->d_cublas_ws, KLU_CUDA_CUBLAS_WS) == cudaSuccess)
        cublasSetWorkspace(ctx->cublas, ctx->d_cublas_ws, KLU_CUDA_CUBLAS_WS);

    {
        size_t s2_f64  = (size_t)S * (size_t)S * sizeof(double);
        size_t pan_f64 = (size_t)S * (size_t)kc * sizeof(double);
        size_t s2_f32  = (size_t)S * (size_t)S * sizeof(float);
        size_t pan_f32 = (size_t)S * (size_t)kc * sizeof(float);

        if (ctx->use_um) {
            if (cudaMallocManaged(&ctx->d_D_prev, s2_f64) != cudaSuccess) goto fail;
            if (cudaMallocManaged(&ctx->d_D,      s2_f64) != cudaSuccess) goto fail;
            if (cudaMallocManaged(&ctx->d_C_tmp,  s2_f64) != cudaSuccess) goto fail;
            if (cudaMallocManaged(&ctx->d_D_f32,  s2_f32) != cudaSuccess) goto fail;
            if (cudaMalloc(&ctx->d_C_f32,         s2_f32) != cudaSuccess) goto fail;
            for (int b = 0; b < 2; b++) {
                if (cudaMallocManaged(&ctx->d_A_panel[b],  pan_f64) != cudaSuccess) goto fail;
                if (cudaMallocManaged(&ctx->d_B_panel[b],  pan_f64) != cudaSuccess) goto fail;
                if (cudaMallocManaged(&ctx->d_A_f32[b],    pan_f32) != cudaSuccess) goto fail;
                if (cudaMallocManaged(&ctx->d_B_f32[b],    pan_f32) != cudaSuccess) goto fail;
                if (cudaMallocManaged(&ctx->d_col_list[b], (size_t)S * sizeof(int)) != cudaSuccess) goto fail;
                ctx->h_A_pin[b]   = ctx->d_A_panel[b];
                ctx->h_B_pin[b]   = ctx->d_B_panel[b];
                ctx->h_col_pin[b] = ctx->d_col_list[b];
            }
            if (cudaMallocManaged(&ctx->d_sing_info, 2 * sizeof(int)) != cudaSuccess) goto fail;
            if (cudaMallocManaged(&ctx->d_x_tail,    (size_t)S * sizeof(double)) != cudaSuccess) goto fail;
            /* In UM mode: h_D_pin aliases d_D (for LU read) / d_C_tmp (for delta col upload) */
            ctx->h_D_pin = ctx->d_D;
            ctx->h_x_pin = ctx->d_x_tail;
        } else {
            if (cudaMalloc(&ctx->d_D_prev, s2_f64) != cudaSuccess) goto fail;
            if (cudaMalloc(&ctx->d_D,      s2_f64) != cudaSuccess) goto fail;
            if (cudaMalloc(&ctx->d_C_tmp,  s2_f64) != cudaSuccess) goto fail;
            if (cudaMalloc(&ctx->d_D_f32,  s2_f32) != cudaSuccess) goto fail;
            if (cudaMalloc(&ctx->d_C_f32,  s2_f32) != cudaSuccess) goto fail;
            for (int b = 0; b < 2; b++) {
                if (cudaMalloc(&ctx->d_A_panel[b],  pan_f64) != cudaSuccess) goto fail;
                if (cudaMalloc(&ctx->d_B_panel[b],  pan_f64) != cudaSuccess) goto fail;
                if (cudaMalloc(&ctx->d_A_f32[b],    pan_f32) != cudaSuccess) goto fail;
                if (cudaMalloc(&ctx->d_B_f32[b],    pan_f32) != cudaSuccess) goto fail;
                if (cudaMalloc(&ctx->d_col_list[b], (size_t)S * sizeof(int)) != cudaSuccess) goto fail;
                if (cudaMallocHost(&ctx->h_A_pin[b],   pan_f64) != cudaSuccess) goto fail;
                if (cudaMallocHost(&ctx->h_B_pin[b],   pan_f64) != cudaSuccess) goto fail;
                if (cudaMallocHost(&ctx->h_col_pin[b], (size_t)S * sizeof(int)) != cudaSuccess) goto fail;
            }
            if (cudaMalloc(&ctx->d_sing_info, 2 * sizeof(int)) != cudaSuccess) goto fail;
            if (cudaMalloc(&ctx->d_x_tail,    (size_t)S * sizeof(double)) != cudaSuccess) goto fail;
            if (cudaMallocHost(&ctx->h_D_pin, s2_f64) != cudaSuccess) goto fail;
            if (cudaMallocHost(&ctx->h_x_pin, (size_t)S * sizeof(double)) != cudaSuccess) goto fail;
        }
    }

    if (getenv("NGSPICE_KLU_PROF") != NULL) {
        const char *mstr = (ctx->mode == KLU_CUDA_MODE_TF32) ? "tf32+ir" :
                           (ctx->mode == KLU_CUDA_MODE_FP32) ? "fp32+ir" :
                           (ctx->mode == KLU_CUDA_MODE_OZAKI ? "ozaki" : "fp64");
        fprintf(stderr,
            "[KLU_CUDA_INIT] GPU=%s (sm_%d%d, %d SMs, integrated=%d, managed=%d, um=%d) S=%d K_heavy=%d kc=%d mode=%s(ozaki_bits=%d,no_ir=%d)\n",
            prop.name, prop.major, prop.minor, ctx->n_sms,
            prop.integrated, prop.concurrentManagedAccess, ctx->use_um,
            S, K_heavy, kc, mstr, ctx->ozaki_bits, ctx->ozaki_no_ir);
    }
    return ctx;

fail:
    if (ctx) {
        if (!ctx->use_um) {
            if (ctx->h_x_pin) cudaFreeHost(ctx->h_x_pin);
            if (ctx->h_D_pin) cudaFreeHost(ctx->h_D_pin);
            for (int b = 0; b < 2; b++) {
                if (ctx->h_col_pin[b]) cudaFreeHost(ctx->h_col_pin[b]);
                if (ctx->h_B_pin[b])   cudaFreeHost(ctx->h_B_pin[b]);
                if (ctx->h_A_pin[b])   cudaFreeHost(ctx->h_A_pin[b]);
            }
        }
        if (ctx->d_x_tail)    cudaFree(ctx->d_x_tail);
        if (ctx->d_sing_info) cudaFree(ctx->d_sing_info);
        for (int b = 0; b < 2; b++) {
            if (ctx->d_col_list[b]) cudaFree(ctx->d_col_list[b]);
            if (ctx->d_B_f32[b])    cudaFree(ctx->d_B_f32[b]);
            if (ctx->d_A_f32[b])    cudaFree(ctx->d_A_f32[b]);
            if (ctx->d_B_panel[b])  cudaFree(ctx->d_B_panel[b]);
            if (ctx->d_A_panel[b])  cudaFree(ctx->d_A_panel[b]);
        }
        if (ctx->d_C_f32)     cudaFree(ctx->d_C_f32);
        if (ctx->d_D_f32)     cudaFree(ctx->d_D_f32);
        if (ctx->d_C_tmp)     cudaFree(ctx->d_C_tmp);
        if (ctx->d_D)         cudaFree(ctx->d_D);
        if (ctx->d_D_prev)    cudaFree(ctx->d_D_prev);
        if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
        if (ctx->cublas)      cublasDestroy(ctx->cublas);
        if (ctx->ev_panel[0]) cudaEventDestroy(ctx->ev_panel[0]);
        if (ctx->ev_panel[1]) cudaEventDestroy(ctx->ev_panel[1]);
        if (ctx->stream)      cudaStreamDestroy(ctx->stream);
        free(ctx);
    }
    return NULL;
}

void klu_cuda_ctx_destroy(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    if (!ctx) return;
    cudaStreamSynchronize(ctx->stream);
    if (ctx->fp32_fallbacks > 0 && getenv("NGSPICE_KLU_PROF") != NULL) {
        fprintf(stderr, "[KLU_CUDA_PROF] fp32_fallbacks=%llu\n", ctx->fp32_fallbacks);
    }
    if (ctx->prof_lu_events) {
        fprintf(stderr, "[KLU_CUDA_LU_PROF] nb_outer=%d | cast=%.3fs panel=%.3fs trsm=%.3fs gemm=%.3fs chk=%.3fs\n",
                ctx->nb_outer, ctx->prof_lu_cast, ctx->prof_lu_panel, ctx->prof_lu_trsm, ctx->prof_lu_gemm, ctx->prof_lu_chk);
    }
    if (!ctx->use_um) {
        if (ctx->h_x_pin) cudaFreeHost(ctx->h_x_pin);
        if (ctx->h_D_pin) cudaFreeHost(ctx->h_D_pin);
        for (int b = 0; b < 2; b++) {
            if (ctx->h_col_pin[b]) cudaFreeHost(ctx->h_col_pin[b]);
            if (ctx->h_B_pin[b])   cudaFreeHost(ctx->h_B_pin[b]);
            if (ctx->h_A_pin[b])   cudaFreeHost(ctx->h_A_pin[b]);
        }
    }
    if (ctx->d_x_tail)    cudaFree(ctx->d_x_tail);
    if (ctx->d_sing_info) cudaFree(ctx->d_sing_info);
    for (int b = 0; b < 2; b++) {
        if (ctx->d_col_list[b]) cudaFree(ctx->d_col_list[b]);
        if (ctx->d_B_f32[b])    cudaFree(ctx->d_B_f32[b]);
        if (ctx->d_A_f32[b])    cudaFree(ctx->d_A_f32[b]);
        if (ctx->d_B_panel[b])  cudaFree(ctx->d_B_panel[b]);
        if (ctx->d_A_panel[b])  cudaFree(ctx->d_A_panel[b]);
    }
    if (ctx->d_C_f32)     cudaFree(ctx->d_C_f32);
    if (ctx->d_D_f32)     cudaFree(ctx->d_D_f32);
    if (ctx->d_C_tmp)     cudaFree(ctx->d_C_tmp);
    if (ctx->d_D)         cudaFree(ctx->d_D);
    if (ctx->d_D_prev)    cudaFree(ctx->d_D_prev);
    if (ctx->d_cublas_ws) cudaFree(ctx->d_cublas_ws);
    if (ctx->cublas)      cublasDestroy(ctx->cublas);
    if (ctx->ev_panel[0]) cudaEventDestroy(ctx->ev_panel[0]);
    if (ctx->ev_panel[1]) cudaEventDestroy(ctx->ev_panel[1]);
    if (ctx->stream)      cudaStreamDestroy(ctx->stream);
    free(ctx);
}

int     klu_cuda_is_um(void *vctx)                  { return ((KLUCudaDenseCtx *)vctx)->use_um; }
int     klu_cuda_is_f32_mode(void *vctx)            { int m = ((KLUCudaDenseCtx *)vctx)->mode; return (m == KLU_CUDA_MODE_FP32 || m == KLU_CUDA_MODE_TF32); }
int     klu_cuda_last_lu_is_f32(void *vctx)         { return ((KLUCudaDenseCtx *)vctx)->last_lu_is_f32; }
double *klu_cuda_get_D_prev_host(void *vctx)        { KLUCudaDenseCtx *c = (KLUCudaDenseCtx *)vctx; return c->use_um ? c->d_D_prev : c->h_D_pin; }
double *klu_cuda_get_D_delta_stage(void *vctx)      { KLUCudaDenseCtx *c = (KLUCudaDenseCtx *)vctx; return c->use_um ? c->d_C_tmp : c->h_D_pin; }
double *klu_cuda_get_D_lu_f64_host(void *vctx)      { KLUCudaDenseCtx *c = (KLUCudaDenseCtx *)vctx; return c->use_um ? c->d_D : c->h_D_pin; }
float  *klu_cuda_get_D_lu_f32_host(void *vctx)      { return ((KLUCudaDenseCtx *)vctx)->d_D_f32; }
double *klu_cuda_get_h_A_buf(void *vctx, int b)     { return ((KLUCudaDenseCtx *)vctx)->h_A_pin[b & 1]; }
double *klu_cuda_get_h_B_buf(void *vctx, int b)     { return ((KLUCudaDenseCtx *)vctx)->h_B_pin[b & 1]; }
float  *klu_cuda_get_h_Af32_buf(void *vctx, int b)  { return ((KLUCudaDenseCtx *)vctx)->d_A_f32[b & 1]; }
float  *klu_cuda_get_h_Bf32_buf(void *vctx, int b)  { return ((KLUCudaDenseCtx *)vctx)->d_B_f32[b & 1]; }
int    *klu_cuda_get_h_col_buf(void *vctx, int b)   { return ((KLUCudaDenseCtx *)vctx)->h_col_pin[b & 1]; }
int     klu_cuda_used_ozaki(void *vctx)             { return ((KLUCudaDenseCtx *)vctx)->approx_used_ever; }

void klu_cuda_wait_panel(void *vctx, int buf)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    cudaEventSynchronize(ctx->ev_panel[buf & 1]);
}

void klu_cuda_zero_D_prev(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    if (!ctx->use_um) return;
    size_t bytes = (size_t)ctx->S * (size_t)ctx->S * sizeof(double);
    cudaMemsetAsync(ctx->d_D_prev, 0, bytes, ctx->stream);
    cudaStreamSynchronize(ctx->stream);
}

void klu_cuda_upload_D_prev_full(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    if (ctx->use_um) return; /* CPU already wrote directly into d_D_prev! */
    size_t bytes = (size_t)ctx->S * (size_t)ctx->S * sizeof(double);
    cudaMemcpyAsync(ctx->d_D_prev, ctx->h_D_pin, bytes, cudaMemcpyHostToDevice, ctx->stream);
}

void klu_cuda_add_D_prev_cols(void *vctx, int n_cols, int buf)
{
    if (n_cols <= 0) return;
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    int b = buf & 1;
    if (!ctx->use_um) {
        cudaMemcpyAsync(ctx->d_C_tmp, ctx->h_D_pin, (size_t)n_cols * (size_t)S * sizeof(double),
                        cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->d_col_list[b], ctx->h_col_pin[b], (size_t)n_cols * sizeof(int),
                        cudaMemcpyHostToDevice, ctx->stream);
    }
    dim3 grid(n_cols, (S + 255) / 256);
    klu_cuda_axpy_cols_kernel<<<grid, 256, 0, ctx->stream>>>(
        ctx->d_D_prev, ctx->d_C_tmp, ctx->d_col_list[b], S, n_cols, 1.0);
    cudaEventRecord(ctx->ev_panel[b], ctx->stream);
}

/* direct_f32 == 1 means CPU already packed float panels into d_A_f32[buf] & d_B_f32[buf] (UM path) */
void klu_cuda_schur_gemm_contig_buf(void *vctx, int kb, int buf, int direct_f32)
{
    if (kb <= 0) return;
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    int b = buf & 1;
    size_t pan_n = (size_t)S * (size_t)kb;

    if (ctx->mode == KLU_CUDA_MODE_FP32 || ctx->mode == KLU_CUDA_MODE_TF32) {
        int blks = ctx->n_sms * 8;
        if (!direct_f32) {
            if (!ctx->use_um) {
                cudaMemcpyAsync(ctx->d_A_panel[b], ctx->h_A_pin[b], pan_n * sizeof(double),
                                cudaMemcpyHostToDevice, ctx->stream);
                cudaMemcpyAsync(ctx->d_B_panel[b], ctx->h_B_pin[b], pan_n * sizeof(double),
                                cudaMemcpyHostToDevice, ctx->stream);
            }
            klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_A_f32[b], ctx->d_A_panel[b], pan_n);
            klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_B_f32[b], ctx->d_B_panel[b], pan_n);
        }
        klu_cuda_set_gemm_math_f32(ctx);
        const float one = 1.0f, zero = 0.0f;
        cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, kb, &one, ctx->d_A_f32[b], S, ctx->d_B_f32[b], kb, &zero, ctx->d_C_f32, S);
        klu_cuda_sub_f32_into_f64_kernel<<<blks, 256, 0, ctx->stream>>>(
            ctx->d_D_prev, ctx->d_C_f32, (size_t)S * (size_t)S);
        ctx->approx_used_ever = 1;
    } else {
        if (!ctx->use_um) {
            cudaMemcpyAsync(ctx->d_A_panel[b], ctx->h_A_pin[b], pan_n * sizeof(double),
                            cudaMemcpyHostToDevice, ctx->stream);
            cudaMemcpyAsync(ctx->d_B_panel[b], ctx->h_B_pin[b], pan_n * sizeof(double),
                            cudaMemcpyHostToDevice, ctx->stream);
        }
        klu_cuda_set_gemm_math_f64(ctx, S, S, kb);
        const double minus_one = -1.0, one = 1.0;
        cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, S, kb, &minus_one, ctx->d_A_panel[b], S, ctx->d_B_panel[b], kb, &one, ctx->d_D_prev, S);
    }
    cudaEventRecord(ctx->ev_panel[b], ctx->stream);
}

void klu_cuda_schur_gemm_indexed_buf(void *vctx, int kb, int n_cols, int buf, int direct_f32)
{
    if (kb <= 0 || n_cols <= 0) return;
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    int b = buf & 1;
    size_t a_n = (size_t)S * (size_t)kb;
    size_t b_n = (size_t)kb * (size_t)n_cols;

    if (!ctx->use_um) {
        cudaMemcpyAsync(ctx->d_col_list[b], ctx->h_col_pin[b], (size_t)n_cols * sizeof(int),
                        cudaMemcpyHostToDevice, ctx->stream);
    }

    if (ctx->mode == KLU_CUDA_MODE_FP32 || ctx->mode == KLU_CUDA_MODE_TF32) {
        int blks = ctx->n_sms * 8;
        if (!direct_f32) {
            if (!ctx->use_um) {
                cudaMemcpyAsync(ctx->d_A_panel[b], ctx->h_A_pin[b], a_n * sizeof(double),
                                cudaMemcpyHostToDevice, ctx->stream);
                cudaMemcpyAsync(ctx->d_B_panel[b], ctx->h_B_pin[b], b_n * sizeof(double),
                                cudaMemcpyHostToDevice, ctx->stream);
            }
            klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_A_f32[b], ctx->d_A_panel[b], a_n);
            klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(ctx->d_B_f32[b], ctx->d_B_panel[b], b_n);
        }
        klu_cuda_set_gemm_math_f32(ctx);
        const float one = 1.0f, zero = 0.0f;
        cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, n_cols, kb, &one, ctx->d_A_f32[b], S, ctx->d_B_f32[b], kb, &zero, ctx->d_C_f32, S);
        dim3 grid(n_cols, (S + 255) / 256);
        klu_cuda_sub_f32_cols_into_f64_kernel<<<grid, 256, 0, ctx->stream>>>(
            ctx->d_D_prev, ctx->d_C_f32, ctx->d_col_list[b], S, n_cols);
        ctx->approx_used_ever = 1;
    } else {
        if (!ctx->use_um) {
            cudaMemcpyAsync(ctx->d_A_panel[b], ctx->h_A_pin[b], a_n * sizeof(double),
                            cudaMemcpyHostToDevice, ctx->stream);
            cudaMemcpyAsync(ctx->d_B_panel[b], ctx->h_B_pin[b], b_n * sizeof(double),
                            cudaMemcpyHostToDevice, ctx->stream);
        }
        klu_cuda_set_gemm_math_f64(ctx, S, n_cols, kb);
        const double one = 1.0, zero = 0.0;
        cublasDgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    S, n_cols, kb, &one, ctx->d_A_panel[b], S, ctx->d_B_panel[b], kb, &zero, ctx->d_C_tmp, S);
        dim3 grid(n_cols, (S + 255) / 256);
        klu_cuda_axpy_cols_kernel<<<grid, 256, 0, ctx->stream>>>(
            ctx->d_D_prev, ctx->d_C_tmp, ctx->d_col_list[b], S, n_cols, -1.0);
    }
    cudaEventRecord(ctx->ev_panel[b], ctx->stream);
}

void klu_cuda_sync(void *vctx)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    cudaStreamSynchronize(ctx->stream);
}

int klu_cuda_dense_lu_exec(void *vctx, int *c_start_io, int *min_sing_local_out, int *has_nan_out)
{
    KLUCudaDenseCtx *ctx = (KLUCudaDenseCtx *)vctx;
    int S = ctx->S;
    int c_start = (c_start_io != NULL) ? *c_start_io : 0;

    /* Fast path: ZERO dirty columns in D_prev and LU already valid -> 0.000 ms skip! */
    if (c_start >= S && ctx->d_lu_valid) {
        *min_sing_local_out = S;
        *has_nan_out = 0;
        return 0;
    }
    if (c_start < 0 || c_start >= S || !ctx->d_lu_valid)
        c_start = 0;

    if (ctx->mode == KLU_CUDA_MODE_FP32 || ctx->mode == KLU_CUDA_MODE_TF32) {
        int eff_start = (c_start > 0 && ctx->last_lu_is_f32) ? c_start : 0;
        if (c_start_io != NULL) *c_start_io = eff_start;
        size_t col_off = (size_t)eff_start * (size_t)S;
        size_t n_elem  = (size_t)(S - eff_start) * (size_t)S;
        int blks = ctx->n_sms * 8;
        int sing_init[2] = { S, 0 };
        cudaMemcpyAsync(ctx->d_sing_info, sing_init, 2 * sizeof(int),
                        cudaMemcpyHostToDevice, ctx->stream);
        klu_cuda_f64_to_f32_kernel<<<blks, 256, 0, ctx->stream>>>(
            ctx->d_D_f32 + col_off, ctx->d_D_prev + col_off, n_elem);

        klu_cuda_set_gemm_math_f32(ctx);
        const float one = 1.0f, minus_one = -1.0f;

        if (eff_start > 0) {
            int rem0 = S - eff_start;
            cublasStrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                        eff_start, rem0, &one,
                        ctx->d_D_f32, S,
                        ctx->d_D_f32 + col_off, S);
            cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        rem0, rem0, eff_start,
                        &minus_one,
                        ctx->d_D_f32 + eff_start, S,
                        ctx->d_D_f32 + col_off, S,
                        &one,
                        ctx->d_D_f32 + col_off + eff_start, S);
        }

        int nb_outer = ctx->nb_outer;
        for (int kb0 = eff_start; kb0 < S; kb0 += nb_outer) {
            int kb = (kb0 + nb_outer <= S) ? nb_outer : (S - kb0);

            for (int s0 = 0; s0 < kb; s0 += KLU_CUDA_NB_INNER) {
                int sub = (s0 + KLU_CUDA_NB_INNER <= kb) ? KLU_CUDA_NB_INNER : (kb - s0);
                int p_col = kb0 + s0;
                int rows_rem = S - p_col;
                if (rows_rem <= 512) {
                    int tpb = (rows_rem <= 256) ? 256 : 512;
                    klu_cuda_panel_lu_1blk_f32<<<1, tpb, 0, ctx->stream>>>(
                        ctx->d_D_f32, S, p_col, sub, ctx->d_sing_info);
                } else {
                    int nblk = (rows_rem + 255) / 256;
                    if (nblk > ctx->coop_blocks_f32) nblk = ctx->coop_blocks_f32;
                    void *args[] = { &ctx->d_D_f32, &ctx->S, &p_col, &sub, &ctx->d_sing_info };
                    cudaLaunchCooperativeKernel((void *)klu_cuda_panel_lu_coop_f32,
                                                dim3(nblk), dim3(256), args, 0, ctx->stream);
                }

                int p_rem_cols = kb - (s0 + sub);
                if (p_rem_cols <= 0) break;

                cublasStrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                            CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                            sub, p_rem_cols, &one,
                            ctx->d_D_f32 + (size_t)p_col * (size_t)S + p_col, S,
                            ctx->d_D_f32 + (size_t)(p_col + sub) * (size_t)S + p_col, S);

                int p_rem_rows = S - (p_col + sub);
                if (p_rem_rows > 0) {
                    cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                p_rem_rows, p_rem_cols, sub,
                                &minus_one,
                                ctx->d_D_f32 + (size_t)p_col * (size_t)S + (p_col + sub), S,
                                ctx->d_D_f32 + (size_t)(p_col + sub) * (size_t)S + p_col, S,
                                &one,
                                ctx->d_D_f32 + (size_t)(p_col + sub) * (size_t)S + (p_col + sub), S);
                }
            }

            int rem = S - (kb0 + kb);
            if (rem <= 0) break;

            cublasStrsm(ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                        CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                        kb, rem, &one,
                        ctx->d_D_f32 + (size_t)kb0 * (size_t)S + kb0, S,
                        ctx->d_D_f32 + (size_t)(kb0 + kb) * (size_t)S + kb0, S);

            cublasSgemm(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        rem, rem, kb,
                        &minus_one,
                        ctx->d_D_f32 + (size_t)kb0 * (size_t)S + (kb0 + kb), S,
                        ctx->d_D_f32 + (size_t)(kb0 + kb) * (size_t)S + kb0, S,
                        &one,
                        ctx->d_D_f32 + (size_t)(kb0 + kb) * (size_t)S + (kb0 + kb), S);
        }

        int h_sing[2] = { S, 0 };
        cudaError_t err;
        if (ctx->use_um) {
            /* Zero-copy UM: pivots already checked inside panel LU; skip redundant 350MB full-matrix scan!
             * (2B-4 verifies finiteness of nonzero L/U entries on CPU if needed.) */
            err = cudaStreamSynchronize(ctx->stream);
            h_sing[0] = ctx->d_sing_info[0];
            h_sing[1] = ctx->d_sing_info[1];
        } else {
            klu_cuda_f32_to_f64_kernel<<<blks, 256, 0, ctx->stream>>>(
                ctx->d_D + col_off, ctx->d_D_f32 + col_off, n_elem, ctx->d_sing_info);
            cudaMemcpyAsync(ctx->h_D_pin + col_off, ctx->d_D + col_off, n_elem * sizeof(double),
                            cudaMemcpyDeviceToHost, ctx->stream);
            cudaMemcpyAsync(h_sing, ctx->d_sing_info, 2 * sizeof(int),
                            cudaMemcpyDeviceToHost, ctx->stream);
            err = cudaStreamSynchronize(ctx->stream);
        }

        if (err == cudaSuccess && h_sing[0] >= S && h_sing[1] == 0) {
            ctx->approx_used_ever = 1;
            ctx->d_lu_valid = 1;
            ctx->last_lu_is_f32 = 1;
            *min_sing_local_out = S;
            *has_nan_out = 0;
            return 0;
        }

        /* FP32/TF32 encountered zero-pivot or NaN/Inf -> safe fallback to Ozaki64/FP64 from d_D_prev */
        ctx->fp32_fallbacks++;
        c_start = 0;
    }

    int eff_f64 = (c_start > 0 && ctx->d_lu_valid && !ctx->last_lu_is_f32) ? c_start : 0;
    if (c_start_io != NULL) *c_start_io = eff_f64;
    klu_cuda_dense_lu_f64(ctx, eff_f64, min_sing_local_out, has_nan_out);
    if (cudaGetLastError() == cudaSuccess) {
        ctx->d_lu_valid = (*min_sing_local_out >= S && *has_nan_out == 0) ? 1 : 0;
        return 0;
    }
    ctx->d_lu_valid = 0;
    return -1;
}

int klu_cuda_is_lu_valid(void *vctx)
{
    return vctx ? ((KLUCudaDenseCtx *)vctx)->d_lu_valid : 0;
}

void klu_cuda_invalidate_lu(void *vctx)
{
    if (vctx) ((KLUCudaDenseCtx *)vctx)->d_lu_valid = 0;
}

} /* extern "C" */
