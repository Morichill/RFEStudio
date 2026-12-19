"""OpenCL 1.2 packet propagation. One work item owns a leaf and a band."""
import ctypes as ct

import numpy as np

from particle_gpu import P, S, check

_TRANSPORT = r"""
// Packed constants: mu, upward weights, phase, D, sigma, bottom inverse
// depth, alpha, emission, surface, reflectance, face offsets and links.
// Each queue barrier between kernels makes the complete previous hop visible.
__kernel void collide_COUNT(__global const double *src, __global double *state,
                      __global double *flight, int n, int b, int hg, int init){
    const int m=COUNT;
    int t=get_global_id(0), cell=t/b, nb=n*b, count=nb*m;
    __global const double *up=src+3*m, *phase=up+m, *rate=phase+m*m;
    __global const double *sigma=rate+m*n, *bottom=sigma+n, *alpha=bottom+n;
    double lengths[COUNT], inv[COUNT], sum=0., escape=0., down=0., s=sigma[cell];
    for(int j=0;j<m;j++){
        int id=t+j*nb;
        double f=rate[j*n+cell]+alpha[t];
        double p=init?alpha[nb+t]/m+up[j]*alpha[2*nb+t]:state[id];
        inv[j]=1./(f+s);
        lengths[j]=p*inv[j];
        sum+=lengths[j];
        escape+=f*inv[j];
    }
    for(int j=0;j<m;j++){
        int id=t+j*nb;
        if(!hg)lengths[j]+=inv[j]*sum*s/escape;
        flight[id]=lengths[j];
        state[count+id]=(init?0.:state[count+id])+lengths[j];
        down+=max(0.,-src[3*j+2])*bottom[cell]*lengths[j];
    }
    for(int j=0;j<m;j++){
        double q=0.;
        if(hg && s>0.)
            for(int k=0;k<m;k++)q+=phase[j*m+k]*lengths[k];
        state[t+j*nb]=s*q+up[j]*down*alpha[3*nb+t];
    }
}

__kernel void gather_faces_COUNT(__global const double *src, __global double *state,
                           __global double *flight, int n, int b){
    const int m=COUNT;
    int t=get_global_id(0), cell=t/b, nb=n*b;
    __global const double *ptr=src+4*m+m*m+m*n+2*n+4*nb, *links=ptr+n+1;
    double residual=0.;
    // Each octant occurs once per group of eight ordinates. Load each
    // face only once per group and keep the partial sums in registers.
    for(int start=0;start<m;start+=8){
        double p[8];
        #pragma unroll
        for(int j=0;j<8;j++)p[j]=state[t+(start+j)*nb];
        for(int a=(int)ptr[cell];a<(int)ptr[cell+1];a++){
            int other=(int)links[3*a], axis=(int)links[3*a+1];
            double area=links[3*a+2];
            #pragma unroll
            for(int j=0;j<8;j++){
                double mu=src[3*(start+j)+abs(axis)-1]*(axis>0?1.:-1.);
                if(mu>0.)p[j]+=mu*area*flight[t+(start+j)*nb+(other-cell)*b];
            }
        }
        #pragma unroll
        for(int j=0;j<8;j++){
            state[t+(start+j)*nb]=p[j];
            residual+=p[j];
        }
    }
    flight[m*nb+t]=residual;
}
"""


# Fixed loop bounds let OpenCL scalarize the per-direction private arrays.
KERNELS = ''.join(_TRANSPORT.replace('COUNT', str(m)) for m in (8, 24))


def march(op, alpha, scatter, emitted, surface, eps, cover, progress):
    from angular import FAILURE
    n, bands = emitted.shape
    m, gpu = op.count, op.gpu
    cl, queue = gpu.cl, gpu.queue
    size = n*bands
    total = emitted.sum(axis=0)+surface.sum(axis=0)
    path = np.zeros((m, n, bands))
    if not total.any():
        return path, 0
    boundary = np.zeros(n)
    boundary[op.bottom] = op.area/op.volume[op.bottom]
    wall, reflect = np.zeros((2, n, bands))
    wall[op.bottom] = surface
    reflect[op.bottom] = (1-eps)*cover[:, None]
    src = np.concatenate([a.ravel() for a in (op.mu, op.up, op.phase, op.rate, scatter, boundary,
                                              alpha, emitted, wall, reflect, op.ptr, op.links)])
    residual = np.empty((n, bands))
    sizes = (src.nbytes, 2*path.nbytes, path.nbytes+residual.nbytes)
    if any(a > b for a, b in zip(sizes, gpu.sizes, strict=True)):
        raise ValueError('Превышена память буферов углового переноса OpenCL.')
    buffers = [P(x) for x in gpu.scratch]
    check(cl.clEnqueueWriteBuffer(queue, buffers[0], 1, 0, src.nbytes, src.ctypes.data,
                                  0, None, None), 'angular input')
    collide, gather = (gpu.kernels[f'{key}_{m}'] for key in ('collide', 'gather_faces'))
    def bind(kernel, i, arg):
        check(cl.clSetKernelArg(kernel, i, ct.sizeof(arg), ct.byref(arg)), 'angular args')
    for kernel in (collide, gather):
        for i, arg in enumerate(buffers+[ct.c_int(x) for x in (n, bands)]):
            bind(kernel, i, arg)
    bind(collide, 5, ct.c_int(int(bool(op.g))))
    bind(collide, 6, ct.c_int(1))
    work = S(size)
    for step in range(1, 257):
        if step == 2:
            bind(collide, 6, ct.c_int(0))
        for kernel in (collide, gather):
            check(cl.clEnqueueNDRangeKernel(queue, kernel, 1, None, ct.byref(work),
                                            None, 0, None, None), 'angular hop')
        if step % 8 == 0:
            check(cl.clEnqueueReadBuffer(queue, buffers[2], 1, path.nbytes, residual.nbytes,
                                         residual.ctypes.data, 0, None, None), 'angular residual')
            if progress:
                progress()
            if np.all(residual.sum(axis=0) <= 1e-11*total):
                check(cl.clEnqueueReadBuffer(queue, buffers[1], 1, path.nbytes, path.nbytes,
                                             path.ctypes.data, 0, None, None), 'angular path')
                if not np.isfinite(path).all() or np.any(path < 0):
                    raise ArithmeticError('Недопустимый поток излучения на GPU.')
                return path, step
    raise ArithmeticError(FAILURE)
