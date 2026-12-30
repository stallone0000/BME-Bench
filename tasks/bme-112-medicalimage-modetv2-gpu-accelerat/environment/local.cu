#include <cuda_runtime.h>
using scalar_t = float;

// Contiguous float views, last dimension runs fastest.
__global__ void local_kernel(
    const float *query, const float *key, const float *rpb, float *attn,
    int height, int width, int length, int batch_size, int heads, int dim)
{
    constexpr int KERNEL_SIZE = 3;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (z < batch_size * heads)
    {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        if (x < height * width * length)
        {
            const int y = blockIdx.y * blockDim.y + threadIdx.y;
            if (y < KERNEL_SIZE * KERNEL_SIZE* KERNEL_SIZE)
            {
                const int b = z / heads;
                const int h = z - b * heads;

                int indtmp1 = y/KERNEL_SIZE;
                const int kk = y - indtmp1 * KERNEL_SIZE;

                int indtmp2 = indtmp1/KERNEL_SIZE;
                const int kj = indtmp1 - indtmp2 * KERNEL_SIZE;

                indtmp1 = indtmp2;
                indtmp2 = indtmp1/KERNEL_SIZE;
                const int ki = indtmp1 - indtmp2 * KERNEL_SIZE;

                indtmp1 = x/length;
                const int k = x - indtmp1 * length;

                indtmp2 = indtmp1/width;
                const int j = indtmp1 - indtmp2 * width;

                indtmp1 = indtmp2;
                indtmp2 = indtmp1/height;
                const int i = indtmp1 - indtmp2 * height;

                scalar_t updt = scalar_t(0);
                const int queryOffset = (z*height*width*length+x)*dim;
                const int keyOffset = (((z*(height+2)+ki+i)*(width+2)+kj+j)*(length+2)+kk+k)*dim;
                #pragma unroll
                for (int dimOffset = 0; dimOffset < dim; dimOffset++)
                    updt += query[queryOffset + dimOffset] * key[keyOffset + dimOffset];
                const int index = (z*height*width*length+x)*27+y;
                updt += rpb[h*27+y];
                attn[index] = updt;
            }
        }
    }
}

extern "C" int launch(const float *q, const float *k, const float *bias, float *out,
                      int b, int heads, int d, int h, int w, int c, cudaStream_t stream) {
    dim3 blocks((d*h*w+31)/32, 1, b*heads), threads(32,27,1);
    local_kernel<<<blocks,threads,0,stream>>>(q,k,bias,out,d,h,w,b,heads,c);
    return cudaGetLastError();
}
