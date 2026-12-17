"""OpenCL FP64 Voigt functions for monochromatic beams and band averages."""
import numpy as np

# Weideman's Fourier coefficients on the mapped real axis (N=40).
N = 40
L = np.sqrt(N/np.sqrt(2.))
_t = L*np.tan(np.pi*np.arange(-2*N+1, 2*N)/(4*N))
_f = np.r_[0., np.exp(-_t*_t)*(L*L+_t*_t)]
COEFF = (np.fft.fft(np.fft.fftshift(_f)).real/(4*N))[N:0:-1].copy()

KERNELS = r"""
double2 product_w(double2 a, double2 b){
    return (double2)(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}
double voigt_w(double x, double sigma, double gamma, double L, __global const double *coef){
    if(sigma==0.) return gamma/(PI*(x*x+gamma*gamma));
    double scale=1.4142135623730951*sigma;
    if(hypot(x,gamma)>10.*scale){
        // Large complex arguments: expansion in sigma^2/(x+i gamma)^2.
        double2 inv=(double2)(x,-gamma)/(x*x+gamma*gamma);
        double2 z=product_w(inv,inv)*(sigma*sigma);
        double2 sum=inv, term=inv;
        for(int j=1;j<=11;j++){
            term=(2.*j-1.)*product_w(term,z);
            sum+=term;
        }
        return -sum.y/PI;
    }
    double u=x/scale,v=gamma/scale;
    double2 d=(double2)(L+v,u)/((L+v)*(L+v)+u*u);
    double2 z=2.*L*d-(double2)(1.,0.);
    double2 p=(double2)(0.,0.);
    for(int j=0;j<40;j++) p=product_w(p,z)+(double2)(coef[j],0.);
    double real=2.*product_w(p,product_w(d,d)).x+0.5641895835477563*d.x;
    return fmax(real,0.)*0.5641895835477563/scale;
}
__kernel void profile_w(__global const double *src, __global double *dst,
                        double n, double nb, double L, double normalize){
    int i=get_global_id(0), cells=(int)n, bins=(int)nb;
    __global const double *x=src+40, *width=x+bins, *s=width+bins;
    double sum=0.;
    for(int j=0;j<bins;j++){
        double f=voigt_w(x[j],s[i],.5*s[cells+i],L,src);
        dst[j*cells+i]=f;
        sum+=width[j]*f;
    }
    if(normalize) for(int j=0;j<bins;j++) dst[j*cells+i]/=sum;
}
"""


def profile(gpu, offsets, widths, sigma, fwhm, normalize=True):
    n, bins = len(sigma), len(offsets)
    return gpu.run('profile_w', n, [n, bins, L, normalize],
                   [COEFF, offsets, widths, sigma, np.broadcast_to(fwhm, (n,))],
                   n*bins).reshape(bins, n)
