"""Advected, time-dependent partial redistribution. All spectral coordinates are cm^-1."""
import numpy as np
import local_lines
from scipy.constants import c,h
from scipy.special import voigt_profile

UNIT = 100*h*c
SAMPLES = 4096


def widths(s,edges,masses):
    # Fixed laboratory grid for the whole run. Extra independent Gaussian
    # contributions add in quadrature, Lorentzian half widths add linearly.
    L = len(edges)
    sigma = np.array(s.get('gas_widths') or [0.]*L,dtype=float)
    gamma = np.array(s.get('gas_gamma') or [0.]*L,dtype=float)
    extra = np.asarray(s.get('_centroid_sigma_cm',np.zeros(L)))
    sigma = np.hypot(sigma,extra)
    if s.get('gas_auto'):
        from scipy.constants import k
        decay = {}
        for _,_,u,_,_,_,A in edges:
            decay[u] = decay.get(u,0.)+A
        for i,(j,l,u,gap,*_) in enumerate(edges):
            gas = s['neutral_gases'][j]
            T = gas[10] if len(gas)>10 else 300.
            thermal = (gap/UNIT)*np.sqrt(k*T/masses[j])/c
            sigma[i] = np.hypot(sigma[i],thermal)
            gamma[i] += (decay.get(l,0.)+decay[u])/(4*np.pi*c*100)
            if not 0<4*np.hypot(sigma[i],gamma[i])<gap/UNIT:
                raise ValueError('Недопустимая температура или ширина спектрального окна.')
    if extra.any() and any(not 0<4*np.hypot(a,b)<edge[3]/UNIT for a,b,edge in zip(sigma,gamma,edges)):
        raise ValueError('Ковариация уровней задаёт слишком широкое спектральное окно.')
    return dict(s,gas_widths=sigma.tolist(),gas_gamma=gamma.tolist())


def profiles(s,centres,nodes):
    sigma = np.asarray(s['gas_widths'])
    gamma = np.asarray(s.get('gas_gamma') or np.zeros_like(sigma))
    scale = np.hypot(sigma,gamma)
    # The tabulation also resolves absorption outside the truncated emission grid.
    offset = np.linspace(0.,16.,SAMPLES+1)
    table = voigt_profile(offset*scale[:,None],sigma[:,None],gamma[:,None])
    table /= table[:,:1]
    x = np.linspace(-4.,4.,nodes)
    nu = (centres[:,None]+scale[:,None]*x).ravel()
    delta = nu[:,None]-centres
    shape = voigt_profile(delta,sigma,gamma)/voigt_profile(0.,sigma,gamma)
    weight = voigt_profile(scale[:,None]*x,sigma[:,None],gamma[:,None])
    weight[:,[0,-1]] *= .5
    weight /= weight.sum(axis=1,keepdims=True)
    return scale,np.column_stack((nu,weight.ravel(),shape,delta*UNIT)),np.column_stack((centres,scale,table))


def lookup(table,x):
    # Linear interpolation followed by a matched inverse square far wing.
    u = np.abs(x)*256
    i = np.minimum(u,SAMPLES-1).astype(int)
    a,b = table[i],table[i+1]
    return np.where(u>=SAMPLES,table[-1]*(SAMPLES/np.maximum(SAMPLES,u))**2,a+(b-a)*(u-i))


def prepare(spec,g,upper,velocity):
    n,L = g.n,len(spec.centres)
    shift = np.zeros((n,L,3))
    if spec.doppler:
        for j,species in enumerate(spec.species):
            shift[:,j] = velocity[species]*(spec.centres[j]/c/spec.scale[j])
        if not np.isfinite(shift).all() or np.max(abs(shift))>=3:
            raise ValueError('Доплеровский сдвиг выходит за рабочую область. Расширьте спектральное окно.')
    factor = np.zeros((n,L))
    if spec.prd and spec.history is not None:
        tagged = spec.previous
        if spec.lifetime:
            levels = spec.rates[:,0]
            # Reduce the lines of each upper level directly. Small dense
            # GEMM gave wrong rows on the emulated aarch64 BLAS backend.
            shared = np.empty_like(tagged)
            for level in np.unique(levels):
                group = levels==level
                shared[:,group] = tagged[:,group].sum(axis=1,keepdims=True)
            tagged = shared
            spec.limit = np.divide(upper,tagged,out=np.ones_like(upper),where=tagged>upper)
        factor = np.divide(spec.prd*spec.decor,np.maximum(upper,tagged),
                           out=factor,where=(spec.previous>0)&(upper>0))
    return shift,factor


def directional(spec,g,source,opacity,shift,factor,values,matrix,out,progress):
    n,L = source.shape
    N = spec.nodes
    history = spec.history
    fresh = np.zeros((n,L,spec.directions,N)) if spec.prd else None
    if spec.lifetime and history is not None:
        survival = spec.limit*spec.decor*np.exp(-spec.dt*spec.rates[:,1])
        np.multiply(history,survival[:,:,None,None],out=fresh)
    x = np.linspace(-4.,4.,N)
    volume = 6*g.cells[:,3]**3
    for d in range(3):
        ids = np.moveaxis(g.ids,2-d,0)
        for side,sweep in enumerate((ids,ids[::-1])):
            off = (1-2*side)*shift[:,:,d]
            for j in range(L):
                if not source[:,j].any():
                    continue
                step = int(spec.strides[j])
                if spec.local:
                    rate = local_lines.shape(x[::step]-off[:,j,None],spec.ratio[:,j,None],spec.mix[:,j,None])
                else:
                    rate = lookup(spec.tables[j,2:],x-off[:,j,None])
                rate[:,[0,-1]] *= .5
                rate /= rate.sum(axis=1,keepdims=True)
                if not (spec.doppler or spec.local):
                    rate[:] = spec.bands[j*N:j*N+N,1]
                if history is not None:
                    rate *= 1-factor[:,j,None]*spec.previous[:,j,None]
                    profile = history[:,j,:,::step].sum(axis=1)
                    if spec.angle:
                        ray = 2*d+(side if spec.angle>0 else 1-side)
                        profile += abs(spec.angle)*(6*history[:,j,ray,::step]-profile)
                    rate += factor[:,j,None]*profile
                for k in range(0,N,step):
                    if progress and k%8==0:
                        progress()
                    index = j*N+k
                    nu = spec.bands[index,0]
                    emitted = source[:,j]*rate[:,k//step]
                    values[:,2,j] += emitted*((nu-spec.centres[j])*UNIT/6)
                    z = (nu-spec.centres)/spec.scale-off
                    if spec.local:
                        partial = opacity*local_lines.shape(z,spec.ratio,spec.mix)
                    else:
                        partial = np.column_stack([opacity[:,l]*lookup(spec.tables[l,2:],z[:,l]) for l in range(L)])
                    if not (spec.doppler or spec.local):
                        partial = opacity*spec.bands[index,2:2+L]
                    total = partial.sum(axis=1)
                    tau = total*g.spacing[d]/g.factor
                    a = -np.expm1(-tau)
                    src = emitted/volume
                    own = src*np.where(tau<1.e-5,tau*(.5-tau/6.),1-a/np.maximum(tau,1.e-100))
                    light = np.zeros(ids.shape[1:])
                    lost = np.zeros(n)
                    for layer in sweep:
                        loss = light*a[layer]+own[layer]
                        np.add.at(lost,layer,loss)
                        light += src[layer]-loss
                    out[index] += light.sum()
                    spec.angular[2*d+side] += light.sum()
                    count = partial*np.divide(lost,total,out=np.zeros(n),where=total>0)[:,None]
                    values[:,0] += count
                    values[:,1] += count*((nu-spec.centres)*UNIT)
                    matrix[j] += count.sum(axis=0)
                    if fresh is not None:
                        # Retain the laboratory frequency for the next interval.
                        u = np.clip(((nu-spec.centres)/spec.scale+4)*(spec.counts-1)/8,0,spec.counts-1)
                        lo = np.minimum(u.astype(int),spec.counts-2)
                        for m in range(L):
                            t = u[m]-lo[m]
                            ray = 2*d+side if spec.angle else 0
                            fresh[:,m,ray,lo[m]*spec.strides[m]] += count[:,m]*(1-t)
                            fresh[:,m,ray,(lo[m]+1)*spec.strides[m]] += count[:,m]*t
    spec.history = fresh


KERNELS = local_lines.KERNELS + r"""
__kernel void gas_zero(__global double *v){v[get_global_id(0)]=0.;}

inline double profile_at(__global const double *t,double x){
    double u=fabs(x)*256.;
    if(u>=4096.)return t[4096]*(4096./u)*(4096./u);
    int i=(int)u;
    return t[i]+(t[i+1]-t[i])*(u-i);
}

// Normalise both propagation directions independently on the finite grid.
__kernel void gas_norm(__global const double *src,__global const double *tab,
                       __global double *norm,int L,int N,int variable,
                       __global const double *v,__global const double *field,__global const int *strides,int independent){
    int id=get_global_id(0),i=id/6,d=id%6;
    double shift=src[6*i+2+d/2]*(d%2?-1.:1.),sum=0.;
    __global const double *t=tab+4099*(i%L)+2;
    for(int k=0;k<N;k+=(independent?strides[i%L]:1)){
        double x=k*8./(N-1)-4.-shift;
        sum+=(k==0||k==N-1?.5:1.)*(variable?variable_voigt(v,field+6*i,x):profile_at(t,x));
    }
    norm[id]=1./sum;
}
"""
