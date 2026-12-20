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
// One root per worker, Morton order matches the recursive CPU path.
// Marks are breadth-first flags for up to three refinement levels.
inline void do_expand_tree(__global const double *input,__global double *out,
                          double nx0,double ny0,double factor0,double stride0){
    int id=get_global_id(0),nx=(int)nx0,ny=(int)ny0,f=(int)factor0;
    int base=id*(int)stride0,row=(int)input[base++];
    int3 origin=f*(int3)(id%nx,(id/nx)%ny,id/(nx*ny));
    for(int m=0;m<f*f*f;){
        int width=f,key=0;
        int3 p=origin;
        while(width>1&&input[base+key]){
            width/=2;
            int child=(m/(width*width*width))%8;
            p+=width*(int3)(child&1,(child>>1)&1,child>>2);
            key=8*key+1+child;
        }
        int at=5*row++;
        out[at]=p.x;out[at+1]=p.y;out[at+2]=p.z;out[at+3]=width;out[at+4]=id;
        m+=width*width*width;
    }
}
__kernel void expand_tree(__global const double *input,__global double *out,double nx0,double ny0,double factor0,double stride0){do_expand_tree(input,out,nx0,ny0,factor0,stride0);}
__kernel void paint_leaves(__global const double *box,__global double *ids,double nx0,double ny0){
    int i=get_global_id(0), nx=(int)nx0,ny=(int)ny0;
    int4 cell=convert_int4(vload4(i,box));
    for(int z=cell.z;z<cell.z+cell.w;z++)
        for(int y=cell.y;y<cell.y+cell.w;y++)
            for(int x=cell.x;x<cell.x+cell.w;x++) ids[(z*ny+y)*nx+x]=i;
}
// Consume paint_leaves inputs and outputs in place. A balanced positive
// face has at most four neighbours, ordered by leaf id to match CPU CSR.
inline void do_leaf_faces(__global const double *box,__global const double *ids,
                         __global double *out,int nx,int ny,int nz,int stride){
    int t=get_global_id(0),i=t/3,d=t%3;
    int4 b=convert_int4(vload4(0,box+stride*i));
    int3 n=(int3)(nx,ny,nz),p=b.xyz;
    int neighbours[4]={-1,-1,-1,-1},amount[4]={0,0,0,0};
    int count=0;
    p[d]+=b.w;
    if(p[d]<n[d]){
        for(int j=0;j<b.w;j++)for(int k=0;k<b.w;k++){
            p[(d+1)%3]=b[(d+1)%3]+j;
            p[(d+2)%3]=b[(d+2)%3]+k;
            int id=(int)ids[(p.z*ny+p.y)*nx+p.x],at=0;
            while(at<count&&neighbours[at]<id)at++;
            if(at==count||neighbours[at]!=id){
                if(count==4){out[t*8]=-2.;return;}
                for(int q=count;q>at;q--){neighbours[q]=neighbours[q-1];amount[q]=amount[q-1];}
                count++;neighbours[at]=id;amount[at]=0;
            }
            amount[at]++;
        }
    }
    for(int j=0;j<4;j++){out[8*t+j]=neighbours[j];out[8*t+4+j]=amount[j];}
}
__kernel void leaf_faces(__global const double *box,__global const double *ids,__global double *out,int nx,int ny,int nz,int stride){do_leaf_faces(box,ids,out,nx,ny,nz,stride);}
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
    if hasattr(matrix,'apply'):
        return matrix.apply(data)
    n, w = matrix.shape[0], data.shape[1]
    if gpu is None or (n+1+2*matrix.nnz+data.size)*8 > gpu.sizes[0] or 8*n*w > gpu.sizes[1]:
        return matrix@data
    return gpu.run('gather_map', n*w, [n,w,matrix.nnz],
                   [matrix.indptr,matrix.indices,matrix.data,data],n*w).reshape(n,w)
