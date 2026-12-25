"""Normalized electric field intensity and dielectric dissipation per voxel."""

KERNELS = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void dielectric_loss(__global const double *field, __global double2 *output, double factor){
    size_t i = get_global_id(0);
    __global const double *p = field + 7*i;
    double3 real_part = vload3(0, p);
    double3 imag_part = vload3(0, p+3);
    double intensity = dot(real_part,real_part)+dot(imag_part,imag_part);
    output[i] = (double2)(intensity, intensity*p[6]*factor);
}
"""
