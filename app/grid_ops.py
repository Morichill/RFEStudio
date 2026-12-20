"""Sparse gather on the host or the shared OpenCL scratch buffers."""
import numpy as np

KERNELS = r"""
__kernel void poisson_step(__global const double *mat,__global const double *rhs,
                           __global const double *src,__global double *dst,int n,int k){
    int t=get_global_id(0),i=t/k,col=t%k;
    __global const double *index=mat+n+1;
    __global const double *a=index+(int)mat[n];
    double sum=rhs[t];
    for(int j=(int)mat[i];j<(int)mat[i+1];j++)
        sum+=a[j]*src[k*(int)index[j]+col];
    dst[t]=sum;
}
__kernel void gather_map(__global const double *x,__global double *out,
                         double rows, double width, double nz){
    int id=get_global_id(0), r=id/(int)width, c=id%(int)width;
    __global const double *cols=x+(int)rows+1, *weights=cols+(int)nz, *data=weights+(int)nz;
    double v=0.;
    for(int j=(int)x[r];j<(int)x[r+1];j++) v+=weights[j]*data[(int)cols[j]*(int)width+c];
    out[id]=v;
}
__kernel void paint_leaves(__global const double *box,__global double *ids,double nx0,double ny0){
    int i=get_global_id(0), nx=(int)nx0,ny=(int)ny0;
    int4 cell=convert_int4(vload4(i,box));
    for(int z=cell.z;z<cell.z+cell.w;z++)
        for(int y=cell.y;y<cell.y+cell.w;y++)
            for(int x=cell.x;x<cell.x+cell.w;x++) ids[(z*ny+y)*nx+x]=i;
}
__kernel void refine_score(__global const double *x,__global double *out,
                           double nx0,double ny0,double nz0){
    int i=get_global_id(0), nx=(int)nx0,ny=(int)ny0,nz=(int)nz0;
    int p[3]={i%nx,(i/nx)%ny,i/(nx*ny)}, limit[3]={nx,ny,nz}, stride[3]={1,nx,nx*ny};
    __global const double *values=x+nx*ny*nz;
    int a=(int)x[i];
    double result=0.;
    for(int k=0;k<3;k++)for(int d=-1;d<=1;d+=2){
        if(p[k]+d<0 || p[k]+d>=limit[k]) continue;
        int b=(int)x[i+d*stride[k]];
        result=fmax(result,fmax(fabs(values[2*a]-values[2*b]),fabs(values[2*a+1]-values[2*b+1])));
    }
    out[i]=result;
}
"""


def gather(matrix, data, gpu):
    n, w = matrix.shape[0], data.shape[1]
    if gpu is None or (n+1+2*matrix.nnz+data.size)*8 > gpu.sizes[0] or 8*n*w > gpu.sizes[1]:
        return matrix@data
    return gpu.run('gather_map', n*w, [n,w,matrix.nnz],
                   [matrix.indptr,matrix.indices,matrix.data,data],n*w).reshape(n,w)
