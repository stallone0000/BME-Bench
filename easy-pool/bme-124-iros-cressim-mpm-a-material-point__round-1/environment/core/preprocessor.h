// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#ifndef CR_PREPROCESSOR_H
#define CR_PREPROCESSOR_H

/**
 * CUDA preprocessors
 */
#ifdef __CUDACC__
#define CR_CUDA_GLOBAL __global__
#define CR_CUDA_DEVICE __device__
#define CR_CUDA_HOST __host__
#else
#define CR_CUDA_GLOBAL
#define CR_CUDA_DEVICE
#define CR_CUDA_HOST
#endif

#if defined(__CUDACC__) // NVCC
#define CR_ALIGN(n) __align__(n)
#elif defined(__GNUC__) // GCC
#define CR_ALIGN(n) __attribute__((aligned(n)))
#elif defined(_MSC_VER) // MSVC
#define CR_ALIGN(n) __declspec(align(n))
#else
#error "No align for compiler!"
#endif

/**
 * Hint inline
 */
#if defined(__CUDACC__)
#define CR_INLINE __inline__
#elif defined(_MSC_VER)
#define CR_INLINE inline
#elif defined(__GNUC__) || defined(__clang__)
#define CR_INLINE inline __attribute__((gnu_inline))
#else
#define CR_INLINE inline
#endif


/**
 * Force inline
 */
#if defined(__CUDACC__)
#define CR_FORCE_INLINE __forceinline__
#elif defined(_MSC_VER)
#define CR_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define CR_FORCE_INLINE inline __attribute__((always_inline))
#else
#define CR_FORCE_INLINE inline
#endif

/**
 * Restrict keyward
 */
#if defined(_MSC_VER)
#define CR_RESTRICT __restrict
#elif defined(__CUDACC__) || defined(__GNUC__) || defined(__clang__)
#define CR_RESTRICT __restrict__
#else
#define CR_RESTRICT
#endif

#endif // !CR_PREPROCESSOR_H
