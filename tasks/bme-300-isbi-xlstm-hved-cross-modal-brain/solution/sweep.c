#include <math.h>
#include <stdint.h>

// Gauss-Seidel mean field. Field holds the backprojected signal residual.
// Only the active voxels are updated. The arrays have a three-voxel halo.
void sweep(int nz, int ny, int nx, int channels, int length,
           const int32_t *list, float *post, const float *prior,
           const float *signature, const float *weight, float *field,
           const float *autocorrelation) {
    const int n = nz*ny*nx;
    int offset[343], count=0;
    float kernel[343];
    float diag = autocorrelation[171];
    for (int z=-3; z<=3; z++)
        for (int y=-3; y<=3; y++)
            for (int x=-3; x<=3; x++) {
                int k = (z+3)*49+(y+3)*7+x+3;
                if (autocorrelation[k] > .008f*diag) {
                    offset[count] = (z*ny+y)*nx+x;
                    kernel[count++] = autocorrelation[k];
                }
            }
    int adj[3]={1,nx,nx*ny};
    for (int iter=0; iter<10; iter++) {
        float smooth = iter<3 ? .42f : .68f;
        for (int j=0; j<length; j++) {
            int i=list[(iter&1) ? length-j-1 : j];
            float score[5], now[4]={0}, peak=-1e20f, sum=0;
            for (int m=0; m<channels; m++)
                for (int c=0; c<5; c++)
                    now[m]+=post[i+c*n]*signature[c*channels+m];
            for (int c=0; c<5; c++) {
                int idx=i+c*n;
                float val=prior[idx];
                for (int a=0; a<3; a++)
                    val+=smooth*(post[idx-adj[a]]+post[idx+adj[a]]);
                for (int m=0; m<channels; m++) {
                    float s=signature[c*channels+m];
                    val+=weight[m]*s*(field[i+m*n]+diag*(now[m]-.5f*s));
                }
                score[c]=val;
                peak=fmaxf(val,peak);
            }
            float temp = iter<3 ? 1.55f : 1.f;
            for (int c=0; c<5; c++)
                sum+=(score[c]=expf((score[c]-peak)/temp));
            float delta[4]={0};
            for (int c=0; c<5; c++) {
                float dp=.82f*(score[c]/sum-post[i+c*n]);
                post[i+c*n]+=dp;
                for (int m=0; m<channels; m++)
                    delta[m]+=dp*signature[c*channels+m];
            }
            for (int m=0; m<channels; m++)
                if (fabsf(delta[m])>1.e-6f) {
                    float *f=field+i+m*n;
                    for (int k=0; k<count; k++)
                        f[offset[k]]-=delta[m]*kernel[k];
                }
        }
    }
}
