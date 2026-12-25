"""Analytic rectangle Fourier integrals for RCWA convolution matrices."""

KERNELS=r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
double rcwa_sinc(double x){
    return x==0. ? 1. : sin(M_PI*x)/(M_PI*x);
}
__kernel void rcwa_coefficients(__global const double *rect, __global double4 *output,
                                double boxes, double mx, double my){
    size_t i=get_global_id(0);
    int ny=4*(int)my+1;
    int m=(int)i/ny-2*(int)mx, n=(int)i%ny-2*(int)my;
    double4 total=(m==0 && n==0) ? (double4)(1.,0.,1.,0.) : (double4)(0.);
    for (int j=0; j<(int)boxes; ++j){
        __global const double *p=rect+6*j;
        double x=p[4], y=p[5], e=1.+x, denominator=e*e+y*y;
        double a=p[2]*p[3]*rcwa_sinc(m*p[2])*rcwa_sinc(n*p[3]);
        double phase=-2.*M_PI*(m*p[0]+n*p[1]);
        double s=a*sin(phase), c=a*cos(phase);
        double xd=e/denominator-1., yd=-y/denominator;
        total+=(double4)(c*x-s*y,s*x+c*y,c*xd-s*yd,s*xd+c*yd);
    }
    output[i]=total;
}
"""
