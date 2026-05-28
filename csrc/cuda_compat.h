#pragma once

#ifdef USE_ROCM
  #include <hip/hip_runtime.h>
#endif

#ifdef USE_ROCM
struct Utils {
  static __host__ int get_warp_size() {
    static bool is_cached = false;
    static int result;

    if (!is_cached) {
      int device_id;
      cudaDeviceProp deviceProp;
      cudaGetDevice(&device_id);
      cudaGetDeviceProperties(&deviceProp, device_id);

      result = deviceProp.warpSize;
      is_cached = true;
    }

    return result;
  }

  static __device__ constexpr int get_warp_size() {
  #ifdef __GFX9__
    return 64;
  #else
    return 32;
  #endif
  }
};

  #define WARP_SIZE Utils::get_warp_size()
#else
  #define WARP_SIZE 32
#endif

#ifndef USE_ROCM
  #define VLLM_LDG(arg) __ldg(arg)
#else
  #define VLLM_LDG(arg) *(arg)
#endif

#ifndef USE_ROCM
  #define VLLM_SHFL_XOR_SYNC(var, lane_mask) \
    __shfl_xor_sync(uint32_t(-1), var, lane_mask)
  #define VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, width) \
    __shfl_xor_sync(uint32_t(-1), var, lane_mask, width)
#else
  #define VLLM_SHFL_XOR_SYNC(var, lane_mask) __shfl_xor(var, lane_mask)
  #define VLLM_SHFL_XOR_SYNC_WIDTH(var, lane_mask, width) \
    __shfl_xor(var, lane_mask, width)
#endif

#ifndef USE_ROCM
  #define VLLM_SHFL_SYNC(var, src_lane) __shfl_sync(uint32_t(-1), var, src_lane)
#else
  #define VLLM_SHFL_SYNC(var, src_lane) __shfl(var, src_lane)
#endif

#ifndef USE_ROCM
  #define VLLM_SHFL_DOWN_SYNC(var, lane_delta) \
    __shfl_down_sync(uint32_t(-1), var, lane_delta)
#else
  #define VLLM_SHFL_DOWN_SYNC(var, lane_delta) __shfl_down(var, lane_delta)
#endif

#ifndef USE_ROCM
  #define VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(FUNC, VAL) \
    cudaFuncSetAttribute(FUNC, cudaFuncAttributeMaxDynamicSharedMemorySize, VAL)
#else
  #define VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(FUNC, VAL) \
    hipFuncSetAttribute(FUNC, hipFuncAttributeMaxDynamicSharedMemorySize, VAL)
#endif

// =====================================================================
// CUDA math intrinsic compatibility for HIP/ROCm
// On Windows, MSVC CRT declares expf/logf etc as __host__ only.
// Use Clang builtins to provide __device__ callable versions.
// =====================================================================
#ifdef USE_ROCM

#ifndef __expf
#define __expf(x) __builtin_expf(x)
#endif
#ifndef __logf
#define __logf(x) __builtin_logf(x)
#endif
#ifndef __log2f
#define __log2f(x) __builtin_log2f(x)
#endif
#ifndef __powf
#define __powf(x, y) __builtin_powf(x, y)
#endif
#ifndef __fdividef
#define __fdividef(x, y) ((x) / (y))
#endif
#ifndef __fmul_rn
#define __fmul_rn(x, y) ((x) * (y))
#endif
#ifndef __fadd_rn
#define __fadd_rn(x, y) ((x) + (y))
#endif
#ifndef __fmaf_rn
#define __fmaf_rn(x, y, z) __builtin_fmaf(x, y, z)
#endif
#ifndef __sinf
#define __sinf(x) __builtin_sinf(x)
#endif
#ifndef __cosf
#define __cosf(x) __builtin_cosf(x)
#endif
#ifndef __tanf
#define __tanf(x) __builtin_tanf(x)
#endif

// HIP device math wrappers for functions that conflict with MSVC CRT
// These provide __device__ callable versions of standard math functions
#ifdef _WIN32
#define expf(x) __builtin_expf(x)
#define logf(x) __builtin_logf(x)
#define log2f(x) __builtin_log2f(x)
#define exp2f(x) __builtin_exp2f(x)
#define sqrtf(x) __builtin_sqrtf(x)
#define rsqrtf(x) (1.0f / __builtin_sqrtf(x))
#define ceilf(x) __builtin_ceilf(x)
#define fabsf(x) __builtin_fabsf(x)
#define floorf(x) __builtin_floorf(x)
#define fmaxf(a, b) ((a) > (b) ? (a) : (b))
#define fminf(a, b) ((a) < (b) ? (a) : (b))
#define log1pf(x) __builtin_log1pf(x)
#define nearbyintf(x) __builtin_nearbyintf(x)
#define rintf(x) __builtin_rintf(x)
#define roundf(x) __builtin_roundf(x)
#define powf(x, y) __builtin_powf(x, y)
#define sinf(x) __builtin_sinf(x)
#define cosf(x) __builtin_cosf(x)
#define tanf(x) __builtin_tanf(x)
#define fmaf(x, y, z) __builtin_fmaf(x, y, z)
#endif // _WIN32

#endif // USE_ROCM


// VLLM_MAX/VLLM_MIN macros for cross-platform use
#ifdef USE_ROCM
  #define VLLM_MAX(a, b) ((a) > (b) ? (a) : (b))
  #define VLLM_MIN(a, b) ((a) < (b) ? (a) : (b))
#else
  #define VLLM_MAX(a, b) max(a, b)
  #define VLLM_MIN(a, b) min(a, b)
#endif

