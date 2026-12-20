"""Resident STARK-B rows and per-leaf electron widths on OpenCL."""
import numpy as np

KERNELS = r"""
__kernel void stark_eval(__global const double *table,__global const double *input,
                         __global double *field,int L){
    int i=get_global_id(0),j=i%L;
    double density=input[2*(i/L)],T=input[2*(i/L)+1];
    __global const double *meta=table+3*j;
    int a=(int)meta[0],b=(int)meta[1]-1;
    double w=meta[2],ratio=0.;
    if(b>=a){
        __global const double *rows=table+3*L;
        while(b-a>1){
            int m=(a+b)/2;
            if(rows[4*m]>T)b=m;else a=m;
        }
        double4 x=vload4(a,rows),y=vload4(b,rows);
        double t=a==b?0.:clamp((T-x.x)/(y.x-x.x),0.,1.);
        double4 value=x+(y-x)*t;
        w=value.y;
        if(value.w>0.)ratio=density*1.e-6*value.z/value.w;
    }
    field[2*i]=w*density;
    field[2*i+1]=ratio;
}
__kernel void stark_bounds(__global const double *field,__global double *out,int n,int L){
    int j=get_global_id(0);
    double lo=1.e300,hi=0.,ratio=0.,bad=0.;
    for(int i=j;i<n*L;i+=L){
        lo=fmin(lo,field[2*i]);hi=fmax(hi,field[2*i]);
        ratio=fmax(ratio,field[2*i+1]);
        if(field[2*i+1]>=1.)bad+=1.;
    }
    vstore4((double4)(lo,hi,ratio,bad),j,out);
}
"""


def pack(spec):
    rows,head = [],[]
    for i,coef in enumerate(spec.params[:,5]):
        start = len(rows)
        if i in spec.stark:
            temp,w = spec.stark[i]
            _,raw,C = spec.isolation.get(i,(None,np.zeros_like(w),np.zeros_like(w)))
            rows.extend(zip(temp,w,raw,C))
        head.append([start,len(rows),coef])
    return np.concatenate((np.ravel(head),np.ravel(rows)))


def evaluate(spec,card,density,T):
    from kinetic_gpu import launch,P,I
    if not hasattr(spec,'packed_stark'):
        spec.packed_stark = pack(spec)
    n,L = len(density),len(spec.centres)
    table = card.resident('stark_rows',spec.packed_stark,lambda:spec.packed_stark)
    src,dst = map(P,card.scratch[:2])
    field = P(card.static['stark_field'])
    data = np.column_stack((density,np.broadcast_to(T,(n,))))
    if data.nbytes>card.sizes[0]:
        raise ValueError('Недостаточно места для полей STARK-B.')
    card.upload(src,data,'stark_eval')
    launch(card,'stark_eval',n*L,table,src,field,I(L))
    launch(card,'stark_bounds',L,field,dst,I(n),I(L))
    result = np.empty((L,4))
    card.read(dst,0,result,'stark_bounds')
    spec.stark_limits = result[:,:2]
    spec.max_ratio = np.maximum(spec.max_ratio,result[:,2])
    spec.violations += result[:,3].astype(int)
    # Only the initial laboratory window needs cellwise sums on the host.
    if not spec.grid_ready:
        first = np.empty((n,L,2))
        card.read(field,0,first,'stark_eval')
        spec.electric = first[:,:,0]
