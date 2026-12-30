// BSD-3-Clause. Full notice in the accompanying UPSTREAM-LICENSE.
#ifndef CR_CUDA_COMPAT_H
#define CR_CUDA_COMPAT_H

/**
 * If using cuda_runtime.h, this file must be included after it.
 * Otherwise, this file defines the structs and helper functions
 * for compatibility with CUDA code on host.
 */

#include "preprocessor.h"

#if defined(__CUDACC__)
#include <vector_types.h>     // defines float4, int4
#include <vector_functions.h> // defines make_float4, make_int4
#else

/* If not using NVCC, bring in common math intrinsics for host compiler */

#include <cmath>
#include "math.h"

/* math intrinsics */

CR_FORCE_INLINE float rsqrtf(float v) { return 1.0f / std::sqrt(v); }

/* this should work for most compilers. */
using ::isnan;
using ::sqrtf;
using ::fminf;
using ::fmaxf;
using ::fabsf;
using ::signbit;

/**
 * This is only for compatibilty, not for actual multi-threading usage.
 */
CR_FORCE_INLINE float atomicAdd(float *address, float val)
{
    float old = *address;
    *address = old + val;
    return old;
}
#endif // __CUDACC__

#ifndef CUDART_VERSION

/* If not using cuda_runtime.h, define CUDA built-in struct and helpers for host */

#include <cmath>
#include "math.h"

struct CR_ALIGN(16) float4
{
    float x, y, z, w;
};

struct CR_ALIGN(16) int4
{
    int x, y, z, w;
};

struct float3
{
    float x, y, z;
};

struct int3
{
    int x, y, z;
};

/* constructor helpers */

CR_FORCE_INLINE float4 make_float4(float x, float y, float z, float w)
{
    return float4{x, y, z, w};
}
CR_FORCE_INLINE int4 make_int4(int x, int y, int z, int w)
{
    return int4{x, y, z, w};
}

CR_FORCE_INLINE float3 make_float3(float x, float y, float z)
{
    return float3{x, y, z};
}
CR_FORCE_INLINE int3 make_int3(int x, int y, int z)
{
    return int3{x, y, z};
}

#endif  // CUDART_VERSION

#endif // !CR_CUDA_COMPAT_H
