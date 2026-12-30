#include <cuda_runtime.h>
using scalar_t = float;

// One thread per detector sample. Channels share the same cameras.
template<bool transpose>
__global__ void dp_trilinear_cuda_forward_kernel(
  const float *input, float *out, unsigned long long *sum,
  const float *RAY_MAT, const float *RAY,
  int nx, int ny, int nz, int dh, int dw, int bs,
  float step, float vx, float vy, float vz) {
  int udx = threadIdx.x + blockIdx.x * blockDim.x;
  int vdx = threadIdx.y + blockIdx.y * blockDim.y;
  int idx = blockIdx.z * dw * dh + udx * dw + vdx;

  if (udx >= dh || vdx >= dw) { return; }

  const scalar_t* ray_mat = RAY_MAT + (blockIdx.z % bs) * 9;
  const scalar_t* ray = RAY + (blockIdx.z % bs) * 3;
  scalar_t u = (scalar_t) udx + 0.5f;
  scalar_t v = (scalar_t) vdx + 0.5f;
  scalar_t sx = ray[0];
  scalar_t sy = ray[1];
  scalar_t sz = ray[2];

  // compute ray direction
  scalar_t rx = ray_mat[2] + v * ray_mat[1] + u * ray_mat[0];
  scalar_t ry = ray_mat[5] + v * ray_mat[4] + u * ray_mat[3];
  scalar_t rz = ray_mat[8] + v * ray_mat[7] + u * ray_mat[6];

  // normalize ray direction
  scalar_t nf = 1.0f / (sqrt((rx * rx) + (ry * ry) + (rz * rz)));
  rx *= nf;
  ry *= nf;
  rz *= nf;

  //calculate projections
  // Step 1: compute alpha value at entry and exit point of the volume
  scalar_t minAlpha, maxAlpha;
  scalar_t alpha0, alpha1;

  minAlpha = 0.0f;
  maxAlpha = INFINITY;

  if (0.0f != rx)
  {
    alpha0 = -sx / rx;
    alpha1 = (nx - sx) / rx;
    minAlpha = fmax(0.f, fmin(alpha0, alpha1));
    maxAlpha = fmax(alpha0, alpha1);
  } else if (0.0f > sx || sx > nx) {
    return;
  }

  if (0.0f != ry)
  {
    alpha0 = -sy / ry;
    alpha1 = (ny - sy) / ry;
    minAlpha = fmax(minAlpha, fmin(alpha0, alpha1));
    maxAlpha = fmin(maxAlpha, fmax(alpha0, alpha1));
  } else if (0.0f > sy || sy > ny) {
    return;
  }

  if (0.0f != rz)
  {
    alpha0 = - sz / rz;
    alpha1 = (nz - sz) / rz;
    minAlpha = fmax(minAlpha, fmin(alpha0, alpha1));
    maxAlpha = fmin(maxAlpha, fmax(alpha0, alpha1));
  } else if (0.0f > sz || sz > nz) {
    return;
  }

  // Step 2: Cast ray if it intersects the volume
  int nyz = ny * nz;
  scalar_t tx0,ty0,tz0,tx1,ty1,tz1;
  int ix0,iy0,iz0,ix1,iy1,iz1;
  const int offset = (blockIdx.z / bs) * nx * nyz;
  scalar_t scale = sqrtf((rx*vx)*(rx*vx)+(ry*vy)*(ry*vy)+(rz*vz)*(rz*vz));
  scalar_t acc = 0;
  while (minAlpha < maxAlpha) {
    scalar_t width = fminf(step, maxAlpha-minAlpha);
    scalar_t mid = minAlpha + 0.5f*width;
    scalar_t px = sx + mid * rx - 0.5f;
    scalar_t py = sy + mid * ry - 0.5f;
    scalar_t pz = sz + mid * rz - 0.5f;
    ix0 = __float2int_rd(px);
    iy0 = __float2int_rd(py);
    iz0 = __float2int_rd(pz);
    if (ix0 >= 0 && ix0 < nx - 1 && iy0 >= 0 && iy0 < ny - 1 && iz0 >= 0 && iz0 < nz - 1) {
      tx0 = px - ix0;
      ty0 = py - iy0;
      tz0 = pz - iz0;

      ix1 = ix0 + 1;
      iy1 = iy0 + 1;
      iz1 = iz0 + 1;

      tx1 = ix1 - px;
      ty1 = iy1 - py;
      tz1 = iz1 - pz;


      int base = offset + nyz*ix0 + nz*iy0 + iz0;
      #pragma unroll
      for(int b=0; b<8; ++b) {
        int j = base + ((b&4)?nyz:0) + ((b&2)?nz:0) + (b&1);
        float w = (b&4?tx0:tx1)*(b&2?ty0:ty1)*(b&1?tz0:tz1)*width*scale;
        if (transpose) {
          // Signed fixed point accumulated modulo 2^64 for repeatable sums.
          atomicAdd(sum+j,(unsigned long long)__double2ll_rn((double)input[idx]*w*0x1p38));
        } else acc += w*input[j];
      }
    }
    minAlpha += step;
  }
  if (!transpose) out[idx] = acc;
}
__global__ void unpack(long long *sum, float *out, int n) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i<n) out[i] = (float)sum[i]*0x1p-38f;
}
extern "C" int trace(bool transpose, const float *input, float *out, long long *sum,
                     const float *mat, const float *src, int c, int bs, int n,
                     int d, float step, float spacing, cudaStream_t stream) {
  dim3 block(8,16);
  dim3 grid((d+7)/8,(d+15)/16,c*bs);
  if(transpose) {
    dp_trilinear_cuda_forward_kernel<true><<<grid,block,0,stream>>>(
      input,out,(unsigned long long*)sum,mat,src,n,n,n,d,d,bs,step,spacing,spacing,spacing);
    int count=c*n*n*n;
    unpack<<<(count+255)/256,256,0,stream>>>(sum,out,count);
  } else {
    dp_trilinear_cuda_forward_kernel<false><<<grid,block,0,stream>>>(
      input,out,nullptr,mat,src,n,n,n,d,d,bs,step,spacing,spacing,spacing);
  }
  return cudaGetLastError();
}
