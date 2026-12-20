"""FP64 reductions over time-depth sources and particle sizes using shared scratch."""
KERNELS = r"""
__kernel void acoustic(__global const double *src, __global double *out,
                       double n, double dt) {
    int i = get_global_id(0);
    double t = i*dt, pressure = 0.;
    for (int a = 0; a < (int)n; ++a) {
        double4 s = vload4(a, src);
        double x = t-s.x;
        pressure += fmax(0., fmin(x,s.y)-fmax(0.,x-s.z))*s.w;
    }
    out[i] = pressure;
}

__kernel void dipoles(__global const double *src, __global double *out,
                      double n, double eps, double plasma2) {
    int i = get_global_id(0), off = get_global_size(0);
    double w = src[i];
    double2 b = (double2)(0.);
    for (int a = 0; a < (int)n; ++a) {
        double g = src[off+a], weight = src[off+(int)n+a];
        double d = plasma2/(w*w+g*g);
        double x = eps+2.-d, y = d*g/w;
        double f = 3./(x*x+y*y);
        b += weight*(double2)(1.-x*f,y*f);
    }
    vstore2(b, i, out);
}
"""
