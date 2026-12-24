"""Power balance of port 1, one work item per Touchstone frequency."""

KERNELS = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void rf_power(__global const double4 *s, __global double *output){
    size_t i = get_global_id(0);
    double4 row = s[i];
    double r = dot(row.xy,row.xy);
    double t = dot(row.zw,row.zw);
    output[3*i] = r;
    output[3*i+1] = t;
    output[3*i+2] = 1.-r-t;
}
"""
