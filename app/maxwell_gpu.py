"""Batched real-space Drude and complex spectral Maxwell operators for OpenCL FP64."""
KERNELS = r"""
__kernel void mw_local(__global double *state,__global double2 *wave,int n,int after){
    int i=get_global_id(0);
    __global double *p=state+11*i;
    __global double *m=state+11*n+14*i;
    __global double2 *w=wave+6*i;
    for(int j=0;j<3;j++){
        double E=after?w[j].x:p[j], Q=p[6+j], kick=m[j+6];
        double work=2.*kick*(m[3]*E-m[4]*Q+m[5]*kick);
        p[10]+=work;
        double e1=m[0]*E-m[1]*Q+m[3]*kick, q1=m[1]*E+m[2]*Q+m[4]*kick;
        p[9]+=fmax(0.,E*E+Q*Q+work-e1*e1-q1*q1);
        p[6+j]=q1;
        if(after){
            p[j]=e1;
            p[j+3]=w[j+3].x;
        }else{
            w[j]=(double2)(e1,0.);
            w[j+3]=(double2)(p[j+3],0.);
        }
    }
}
__kernel void mw_dft(__global const double2 *src,__global double2 *dst,
                     __global const double *table,int length,int stride,int inverse,int offset){
    int id=get_global_id(0), index=(id/stride)%length;
    int start=id-index*stride;
    double2 v=0.;
    for(int j=0;j<length;j++){
        double2 z=src[start+j*stride];
        double2 t=vload2((index*j)%length,table+offset);
        v+=z*t.x+(double2)(-z.y,z.x)*(inverse?t.y:-t.y);
    }
    dst[id]=inverse?v/(double)length:v;
}
__kernel void mw_mode(__global const double *state,__global double2 *wave,int n){
    int i=get_global_id(0);
    __global const double *m=state+11*n+14*i+9;
    __global double2 *w=wave+6*i;
    double2 v[6];
    for(int f=0;f<2;f++){
        double2 dotv=m[0]*w[3*f]+m[1]*w[3*f+1]+m[2]*w[3*f+2];
        for(int j=0;j<3;j++){
            int a=(j+1)%3,b=(j+2)%3,k=3*(1-f);
            double2 r=m[a]*w[k+b]-m[b]*w[k+a];
            v[3*f+j]=m[3]*w[3*f+j]+(1.-m[3])*m[j]*dotv+
                (f?-m[4]:m[4])*(double2)(-r.y,r.x);
        }
    }
    for(int j=0;j<6;j++) w[j]=v[j];
}
"""

KERNELS += r'''
inline double leaf_sum(__global const double *u,int i,int d) {
    if(i<0) return 0.;
    int p=i*18+d;
    return u[p]+u[p+6]+u[p+12];
}
__kernel void leaf_stage(__global const double *mesh,__global const double *u,
    __global const double *base,__global double *out,int n,double dt,int correct) {
    int r=get_global_id(0),i=r/3,d=r%3;
    int j=(d+1)%3,k=(d+2)%3;
    int a[4]={j,k,j+3,k+3};
    double s[4]={-1,1,1,-1},v[4],rhs[4]={0,0,0,0};
    for(int m=0;m<4;m++) v[m]=leaf_sum(u,i,a[m]);
    for(int f=(int)mesh[r];f<(int)mesh[r+1];f++){
        int p=6*n+1+3*f,b=abs((int)mesh[p])-1;
        double w=mesh[p+1],sign=mesh[p+2],dv[4];
        for(int m=0;m<4;m++) dv[m]=leaf_sum(u,b,a[m])-v[m];
        for(int m=0;m<4;m++) rhs[m]+=w*(dv[m]+sign*s[m]*dv[3-m]);
    }
    out[6*r+d]=out[6*r+d+3]=0.;
    for(int m=0;m<4;m++){
        int q=6*r+a[m];
        double y=u[q]+dt*(rhs[m]-mesh[3*n+1+r]*u[q]);
        out[q]=correct?.5*(base[q]+y):y;
    }
}
'''
