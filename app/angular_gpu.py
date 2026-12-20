"""OpenCL 1.2 packet propagation. One work item owns a leaf and a band."""
import ctypes as ct

import numpy as np

from particle_gpu import P, S, check

_TRANSPORT = r"""
// Resident: directions, upper weights, phase, rates, boundary, wall index,
// exit offsets, adjacency and exit faces. Dynamic: sigma, alpha, emission,
// compact wall power and reflectance (only for the bottom leaves).
// Each queue barrier between kernels makes the complete previous hop visible.
inline void incoming_COUNT(__global const double *src, __global const double *state,
                           __global const double *flight, int n, int b, double *incoming){
    const int m=COUNT;
    int t=get_global_id(0), cell=t/b, nb=n*b;
    __global const double *ptr=src+4*m+m*m+m*n+2*n+4, *links=ptr+n+1;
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
            incoming[start+j]=p[j];
        }
    }
}

__kernel void collide_COUNT(__global const double *src, __global double *state,
                      __global double *flight, int n, int b, __global double *data, int walls, int hg, int mode){
    const int m=COUNT;
    int t=get_global_id(0), cell=t/b, nb=n*b, count=nb*m;
    __global const double *up=src+3*m, *phase=up+m, *rate=phase+m*m;
    __global const double *sigma=data, *bottom=rate+m*n, *alpha=data+n;
    int wall=(int)bottom[n+cell], w=wall*b+t%b;
    int init=mode==0;
#if COUNT == 8
    // Step one writes the tail of data. Subsequent steps alternate
    // destinations so neighbours always see a complete previous flight.
    __global double *tail=data+n+2*nb+2*walls*b;
    __global double *next=mode==2?flight:tail;
    double incoming[COUNT];
    if(mode>=2)incoming_COUNT(src,state,mode==2?tail:flight,n,b,incoming);
#else
    // At 24 ordinates the extra register pressure costs more than the
    // saved dispatches on the reference device. Keep the separate gather.
    __global double *next=flight;
#endif
    double source=init && wall>=0?alpha[2*nb+w]:0.;
    double reflect=wall>=0?alpha[2*nb+walls*b+w]:0.;
    double lengths[COUNT], inv[COUNT], sum=0., escape=0., down=0., s=sigma[cell];
    for(int j=0;j<m;j++){
        int id=t+j*nb;
        double f=rate[j*n+cell]+alpha[t];
#if COUNT == 8
        double p=init?alpha[nb+t]/m+up[j]*source:(mode>=2?incoming[j]:state[id]);
#else
        double p=init?alpha[nb+t]/m+up[j]*source:state[id];
#endif
        inv[j]=1./(f+s);
        lengths[j]=p*inv[j];
        sum+=lengths[j];
        escape+=f*inv[j];
    }
    for(int j=0;j<m;j++){
        int id=t+j*nb;
        if(!hg)lengths[j]+=inv[j]*sum*s/escape;
        next[id]=lengths[j];
        state[count+id]=(init?0.:state[count+id])+lengths[j];
        down+=max(0.,-src[3*j+2])*bottom[cell]*lengths[j];
    }
    for(int j=0;j<m;j++){
        double q=0.;
        if(hg && s>0.)
            for(int k=0;k<m;k++)q+=phase[j*m+k]*lengths[k];
        state[t+j*nb]=s*q+up[j]*down*reflect;
    }
}

__kernel void gather_faces_COUNT(__global const double *src, __global double *state,
                           __global double *flight, int n, int b){
    const int m=COUNT;
    int t=get_global_id(0), cell=t/b, nb=n*b;
    double incoming[COUNT], residual=0.;
    incoming_COUNT(src,state,flight,n,b,incoming);
    for(int j=0;j<m;j++){
        state[t+j*nb]=incoming[j];
        residual+=incoming[j];
    }
    flight[m*nb+t]=residual;
}
"""


# Fixed loop bounds let OpenCL scalarize the per-direction private arrays.
KERNELS = ''.join(_TRANSPORT.replace('COUNT', str(m)) for m in (8, 24))


KERNELS += r"""
// Work per band, in the same cell order as the host reduction.
__kernel void residual_sum(__global const double *flight, __global double *out,
                           int n, int b, int m){
    int k=get_global_id(0);
    double sum=0.;
    for(int i=0;i<n;i++)sum+=flight[m*n*b+i*b+k];
    out[k]=sum;
}

__kernel void summarize(__global const double *src, __global const double *state,
                        __global double *out, int n, int b, int m, int walls){
    int t=get_global_id(0), cell=t/b, band=t%b, nb=n*b;
    __global const double *path=state+m*nb;
    __global const double *bottom=src+4*m+m*m+m*n, *offset=bottom+2*n;
    if(cell<n){
        double total=0., down=0.;
        int wall=(int)bottom[n+cell];
        for(int j=0;j<m;j++){
            double p=path[j*nb+t];
            if(!isfinite(p) || p<0.)p=NAN;
            total+=p;
            down+=max(0.,-src[3*j+2])*bottom[cell]*p;
        }
        out[t]=total;
        if(wall>=0)out[nb+wall*b+band]=down;
    }else{
        int axis=cell-n;
        __global const double *ptr=offset+4, *faces=ptr+n+1+3*(int)ptr[n];
        double leak=0.;
        for(int j=0;j<m;j++){
            double mu=src[3*j+axis];
            for(int i=(int)offset[axis];i<(int)offset[axis+1];i++)
                leak+=max(0.,mu*faces[2*i+1])*path[j*nb+(int)faces[2*i]*b+band];
        }
        out[t+walls*b]=leak;
    }
}
"""


def geometry(op):
    depth = np.zeros(len(op.volume))
    depth[op.bottom] = op.area/op.volume[op.bottom]
    index = np.full(len(depth), -1.)
    index[op.bottom] = np.arange(len(op.bottom))
    offsets = np.cumsum([0]+[len(x) for x in op.boundaries])
    return np.concatenate([a.ravel() for a in (op.mu, op.up, op.phase, op.rate, depth, index,
                                               offsets, op.ptr, op.links, *op.boundaries)])


def march(op, alpha, scatter, emitted, surface, eps, cover, progress):
    from angular import FAILURE
    n, bands = emitted.shape
    m, gpu = op.count, op.gpu
    cl, queue = gpu.cl, gpu.queue
    size, walls = n*bands, len(op.bottom)
    total = emitted.sum(axis=0)+surface.sum(axis=0)
    if not total.any():
        return np.zeros_like(emitted), np.zeros_like(surface), np.zeros((3, bands)), 0
    reflect = (1-eps)*cover[:, None]
    src = np.concatenate([a.ravel() for a in (scatter, alpha, emitted, surface, reflect)])
    residual = np.empty(bands)
    result = np.empty((n+walls+3, bands))
    sizes = (src.nbytes+(8*m*size if m == 8 else 0), 16*m*size, max(8*(m+1)*size, result.nbytes))
    if any(a > b for a, b in zip(sizes, gpu.sizes, strict=True)):
        raise ValueError('Превышена память буферов углового переноса OpenCL.')
    data, state, flight = (P(x) for x in gpu.scratch)
    grid = gpu.resident('ordinates', op, lambda: geometry(op))
    gpu.upload(data, src, 'angular input')

    def bind(kernel, i, arg):
        check(cl.clSetKernelArg(kernel, i, ct.sizeof(arg), ct.byref(arg)), 'angular args')

    def prepare(name, *args):
        kernel = gpu.kernels[name]
        for i, arg in enumerate(args):
            bind(kernel, i, ct.c_int(arg) if isinstance(arg, int) else arg)
        return kernel

    def launch(kernel, count):
        check(cl.clEnqueueNDRangeKernel(queue, kernel, 1, None, ct.byref(S(count)),
                                        None, 0, None, None), 'angular hop')

    # Independent kernel handles keep argument bindings stable for all hops.
    args = (grid, state, flight, n, bands, data, walls, int(bool(op.g)))
    first, resume = [prepare(f'collide_{m}_{mode}', *args, mode) for mode in (0, 1)]
    gather = prepare(f'gather_faces_{m}', grid, state, flight, n, bands)
    if m == 8:
        even, odd = [prepare(f'collide_{m}_{mode}', *args, mode) for mode in (2, 3)]
        hops = (even, odd)*3+(even, gather)
    else:
        hops = (gather, resume)*7+(gather,)
    # The tail of flight stores one residual per leaf and band. The full path
    # stays in state until the last hop. Never alias the dynamic inputs.
    reduce = prepare('residual_sum', flight, flight, n, bands, m)
    for step in range(8, 257, 8):
        launch(first if step == 8 else resume, size)
        for kernel in hops:
            launch(kernel, size)
        # Gather has consumed the first m*n*b entries of flight, so
        # the reduction can reuse its head without a new allocation.
        launch(reduce, bands)
        gpu.read(flight, 0, residual, 'angular residual')
        if progress:
            progress()
        if np.all(residual <= 1e-11*total):
            launch(prepare('summarize', grid, state, flight, n, bands, m, walls), (n+3)*bands)
            gpu.read(flight, 0, result, 'angular moments')
            if not np.isfinite(result).all() or np.any(result < 0):
                raise ArithmeticError('Недопустимый поток излучения на GPU.')
            return result[:n], result[n:n+walls], result[-3:], step
    raise ArithmeticError(FAILURE)
