// =====================================================================
// HIP math compatibility for Windows + ROCm
// =====================================================================
#ifndef VLLM_HIP_MATH_COMPAT_H
#define VLLM_HIP_MATH_COMPAT_H

#ifdef USE_ROCM
#include <hip/hip_runtime.h>

// Template max/min for CUDA compatibility
template <typename T, typename U>
__device__ __host__ inline auto max(T a, U b) -> decltype(a > b ? a : b) { return a > b ? a : b; }

template <typename T, typename U>
__device__ __host__ inline auto min(T a, U b) -> decltype(a < b ? a : b) { return a < b ? a : b; }

#ifdef _WIN32
// f-suffix function macros using Clang builtins
#define expf(x) __builtin_expf(x)
#define logf(x) __builtin_logf(x)
#define log2f(x) __builtin_log2f(x)
#define exp2f(x) __builtin_exp2f(x)
#define sqrtf(x) __builtin_sqrtf(x)
#define rsqrtf(x) (1.0f / __builtin_sqrtf(x))
#define ceilf(x) __builtin_ceilf(x)
#define floorf(x) __builtin_floorf(x)
#define rintf(x) ((float)((int)((x) >= 0 ? (x) + 0.5f : (x) - 0.5f)))
#define roundf(x) ((float)((int)((x) >= 0 ? (x) + 0.5f : (x) - 0.5f)))
#define powf(x, y) __builtin_powf(x, y)
#define sinf(x) __builtin_sinf(x)
#define cosf(x) __builtin_cosf(x)
#define tanf(x) __builtin_tanf(x)
#define fmaf(x, y, z) ((x) * (y) + (z))
#define fabsf(x) ((x) < 0 ? -(x) : (x))
#define fmaxf(a, b) ((a) > (b) ? (a) : (b))
#define fminf(a, b) ((a) < (b) ? (a) : (b))
#define nearbyintf(x) __builtin_nearbyintf(x)
#define tanhf(x) ((2.0f / (1.0f + __builtin_expf(-2.0f * (x)))) - 1.0f)

// Declare OCML device functions
extern "C" {
__device__ float __ocml_fabs_f32(float);
__device__ float __ocml_fma_f32(float, float, float);
__device__ float __ocml_fmax_f32(float, float);
__device__ float __ocml_fmin_f32(float, float);
__device__ float __ocml_nearbyint_f32(float);
__device__ float __ocml_erf_f32(float);
__device__ int __ocml_isinf_f32(float);
__device__ int __ocml_isnan_f32(float);
}

// Device wrappers for <cmath> C++ float overloads
__device__ inline float fabs(float a) { return __ocml_fabs_f32(a); }
__device__ inline float fma(float a, float b, float c) { return __ocml_fma_f32(a, b, c); }
__device__ inline float fmax(float a, float b) { return __ocml_fmax_f32(a, b); }
__device__ inline float fmin(float a, float b) { return __ocml_fmin_f32(a, b); }
__device__ inline float nearbyint(float a) { return __ocml_nearbyint_f32(a); }
__device__ inline float erf(float a) { return __ocml_erf_f32(a); }
__device__ inline bool isinf(float a) { return __ocml_isinf_f32(a) != 0; }
// Use a macro for isnan to intercept UCRT definition
__device__ inline bool __vllm_isnan_f(float a) { return __ocml_isnan_f32(a) != 0; }
#define isnan(x) __vllm_isnan_f(x)

#endif // _WIN32

#endif // USE_ROCM

#endif // VLLM_HIP_MATH_COMPAT_H
