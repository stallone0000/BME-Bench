from pathlib import Path
a=Path(__file__).parent
r=a/'upstream-repo'
g=r/'lib/model/nets/generator'
e=a.parents[1]/'tasks'/a.name/'environment'
s=(r/'drr_projector/dp_trilinear_cuda.cu').read_text()
body=s[s.index('  int udx'):s.index('      v000 = volume')]
body=body.replace('int idx = blockIdx.z * dw * dh + udx * dw + vdx;', '''int idx = blockIdx.z * dw * dh + udx * dw + vdx;''')
body=body.replace('scalar_t* ray_mat','const scalar_t* ray_mat').replace('scalar_t* ray =','const scalar_t* ray =')
body=body.replace('minAlpha = fmin(alpha0, alpha1);','minAlpha = fmax(0.f, fmin(alpha0, alpha1));')
body=body[:body.index('  // Trapezoidal')] + '''  int nyz = ny * nz;
  scalar_t px,py,pz,tx0,ty0,tz0,tx1,ty1,tz1;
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
''' + body[body.index('    if (ix0 >= 0'):]
code='''#include <cuda_runtime.h>
using scalar_t = float;

// One thread per detector sample. Channels share the same cameras.
template<bool transpose>
__global__ void dp_trilinear_cuda_forward_kernel(
  const float *input, float *out, unsigned long long *sum,
  const float *RAY_MAT, const float *RAY,
  int nx, int ny, int nz, int dh, int dw, int bs,
  float step, float vx, float vy, float vz) {
''' + body + '''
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
'''
(e/'rays.cu').write_text(code.replace('  scalar_t px,py,pz,tx0','  scalar_t tx0'))
s=(g/'drr_projector_new.py').read_text()
s=s[s.index('class DRRProjector'):s.index('        if self.mode == "forward"')]
s=s.replace("mode='forward', ","").replace("interp='nearest'","interp='trilinear'").replace('        self.mode = mode','')
s=s.replace('def forward(self, input_data, transform_param=None):','def rays(self, input_data, transform_param):')
(e/'geometry.py').write_text('''import ctypes as ct
import numpy as np
import torch
from torch import nn

_trace = ct.CDLL('/opt/rays.so').trace
_trace.argtypes = ([ct.c_bool] + [ct.c_void_p]*5 + [ct.c_int]*4 +
                   [ct.c_float]*2 + [ct.c_void_p])

class DRRProject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, volume, camera):
        ctx.camera = camera
        return camera.trace(volume, False)

    @staticmethod
    def backward(ctx, grad_projection):
        return ctx.camera.trace(grad_projection, True), None


''' + s + '''        return ray_mat.contiguous(), source.contiguous()

    def setup(self, poses):
        self.n, self.d = int(self.volume_shape[0]), int(self.detector_shape[0])
        assert self.volume_shape.tolist() == [self.n]*3 and self.detector_shape.tolist() == [self.d]*2
        assert self.voxel_size.unique().numel() == 1 and self.interp == "trilinear"
        self.views = len(poses)
        self.mat, self.source = self.rays(poses, poses)
        return self

    def trace(self, x, reverse):
        shape = (self.views,self.d,self.d) if reverse else (self.n,)*3
        assert x.ndim == 4 and x.shape[1:] == shape and x.dtype == torch.float32
        assert x.is_cuda and x.device == self.mat.device and 0 < len(x)*self.views < 65536
        x = x.contiguous()
        out = x.new_zeros((len(x),self.n,self.n,self.n) if reverse else
                          (len(x),self.views,self.d,self.d))
        sums = torch.zeros_like(out, dtype=torch.long) if reverse else None
        code = _trace(reverse,x.data_ptr(),out.data_ptr(),sums.data_ptr() if reverse else None,
                      self.mat.data_ptr(),self.source.data_ptr(),len(x),self.views,self.n,self.d,
                      self.step_size.item(),self.voxel_size[0].item(),torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f"Ray kernel error {code}")
        return out

    def forward(self, volume):
        return DRRProject.apply(volume, self)

    def adjoint(self, projection):
        return self.trace(projection, True)


def camera(n, d, poses):
    return DRRProjector(volume_shape=n, detector_shape=d, voxel_size=3.5,
                        pixel_size=3.7, step_size=0.65, isocenter_distance=780.,
                        source_to_detector_distance=1020.).to(poses.device).setup(poses)
''')
