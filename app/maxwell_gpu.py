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
