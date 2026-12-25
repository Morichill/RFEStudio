"""Fourier integrals of material rectangles and the RCWA boundary projector."""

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

__kernel void rcwa_projector(__global const double *weights, __global double2 *output,
                             double width, double height, double mx, double my, double fields){
    size_t i=get_global_id(0);
    int nx=(int)width, ny=(int)height, stride=4*(int)my+1;
    int m=(int)i/stride-2*(int)mx, n=(int)i%stride-2*(int)my;
    double ax=-2.*M_PI*m/width, ay=-2.*M_PI*n/height;
    double cy, sy=sincos(ay,&cy);
    double2 total=(double2)(0.,0.), cross=(double2)(0.,0.);
    size_t cells=(size_t)nx*ny;
    for (int x=0; x<nx; ++x){
        double c, s=sincos(ax*(x+.5-width/2.)+ay*(.5-height/2.),&c);
        for (int y=0; y<ny; ++y){
            size_t cell=(size_t)x*ny+y;
            double2 phase=(double2)(c,s);
            total+=weights[cell]*phase;
            if (fields==2.) cross+=weights[cell+cells]*phase;
            double next=c*cy-s*sy;
            s=s*cy+c*sy;
            c=next;
        }
    }
    double scale=rcwa_sinc(m/width)*rcwa_sinc(n/height)/(width*height);
    output[i*(int)fields]=total*scale;
    if (fields==2.) output[2*i+1]=cross*scale;
}
"""
