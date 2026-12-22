"""Local Voigt profiles on a fixed laboratory frequency grid, SI gas inputs."""
from functools import lru_cache
import numpy as np
from scipy.constants import c,k
from scipy.special import voigt_profile

TABLE_BYTES = 8*257*2049


@lru_cache(maxsize=1)
def kernels():
    # Exact Voigt limits at the pure Gaussian and Lorentzian endpoints.
    y = np.linspace(0.,1.,257)[:,None]
    scale = np.hypot(y,1.-y)
    v = voigt_profile(np.linspace(0.,16.,2049), (1.-y)/scale,y/scale)
    v /= v[:,:1]
    return v


def shape(x,ratio,mix):
    table = kernels()
    a = abs(x*ratio)*128.
    y = mix*256.
    j = np.minimum(y.astype(int),255)
    i = np.minimum(a,2047.).astype(int)
    t = np.minimum(a,2048.)-i
    r = table[j,i]*(1-t)+table[j,i+1]*t
    s = table[j+1,i]*(1-t)+table[j+1,i+1]*t
    return (r+(s-r)*(y-j))*(2048./np.maximum(2048.,a))**2


def constants(spec,settings,masses):
    n = len(spec.centres)
    extra = settings.get('gas_widths') or [0.]*n
    centroid = settings.get('_centroid_sigma_cm',np.zeros(n))
    broad = settings.get('gas_broadening') or [[0.,0.]]*n
    return np.array([[j,extra[i]**2+centroid[i]**2,(x/c)**2*k/masses[j],spec.widths[i][1],
                      broad[i][0]/(2*np.pi*100*c),broad[i][1]/1.e22,spec.scale[i]]
                     for i,(j,x) in enumerate(zip(spec.species,spec.centres))],float)


def gas_fields(f):
    from multifluid import primitive
    p = f.p
    ne = p.electrons/p.grid.volume
    state = [primitive(q) for q in f.q]
    result = [ne]
    for j,(v,pressure,_) in enumerate(state):
        q = f.q[j]
        temperature = pressure*p.masses[j]/(k*q[:,0])
        flux = np.zeros_like(ne)
        for m,(u,P,_) in enumerate(state):
            r = f.q[m][:,0]
            # Maxwellian mean relative speed with a drift correction.
            rel = np.sqrt(8/np.pi*(P/r+pressure/q[:,0])+np.sum((v-u)**2,axis=1))
            flux += r/p.masses[m]*rel
        result.extend((temperature,flux))
    if f.spectrum.electric is not None:
        result.append(f.spectrum.electric)
    return np.column_stack(result)


def components(spec,fields,device_extreme=None):
    j,base,thermal,natural,impact,stark,scale = spec.params.T
    col = 1+2*j.astype(int)
    sigma = np.sqrt(base+thermal*fields[:,col])
    coll = impact*fields[:,col+1]
    electric = fields[:,-len(j):] if spec.electric is not None else stark*fields[:,:1]
    if device_extreme is not None:
        electric = device_extreme[None,:]
    gamma = natural+coll+electric
    return sigma,gamma,coll,electric,scale


def evaluate(spec,fields,device_extreme=None):
    sigma,gamma,coll,electric,scale = components(spec,fields,device_extreme)
    bounds = np.column_stack((sigma.min(0),sigma.max(0),gamma.min(0),gamma.max(0),
                              coll.max(0),electric.max(0)))
    return scale/np.hypot(sigma,gamma),gamma/(sigma+gamma),bounds


def device(spec,card,g,fields,result):
    from kinetic_gpu import launch,I,P
    n,L = g.n,len(spec.centres)
    param = card.resident('line_params',spec.params,lambda:spec.params)
    table = card.resident('line_voigt',kernels(),kernels)
    data = P(card.static['line_fields'])
    # The third scratch buffer is reused for the angular normalisation afterwards.
    gas = P(card.scratch[2])
    if fields.nbytes>card.sizes[2]:
        raise ValueError('Недостаточно места для локальных ширин.')
    card.upload(gas,fields,'line_local')
    resolved = spec.stark_limits is not None
    electric = P(card.static['stark_field']) if resolved else gas
    launch(card,'line_local',n*L,param,gas,data,I(fields.shape[1]),I(L),I(int(resolved)),electric)
    launch(card,'line_bounds',L,data,result,I(n),I(L))
    return table,data


KERNELS = r"""
__kernel void line_local(__global const double *constants,__global const double *gas,
                         __global double *dst,int width,int L,int resolved,__global const double *stark){
    int i=get_global_id(0);
    __global const double *p=constants+7*(i%L);
    __global const double *q=gas+width*(i/L);
    int j=1+2*(int)p[0];
    double sigma=sqrt(p[1]+p[2]*q[j]),coll=p[4]*q[j+1],electric=resolved?stark[2*i]:p[5]*q[0];
    double gamma=p[3]+coll+electric;
    dst[6*i]=p[6]/hypot(sigma,gamma);
    dst[6*i+1]=gamma/(sigma+gamma);
    dst[6*i+2]=sigma;dst[6*i+3]=gamma;
    dst[6*i+4]=coll;dst[6*i+5]=electric;
}
__kernel void line_bounds(__global const double *src,__global double *out,int n,int L){
    int j=get_global_id(0);
    __global double *r=out+3*n*L+L*L+L+6+6*j;
    r[0]=r[2]=1.e300;
    for(int i=0;i<n;i++){
        __global const double *q=src+6*(i*L+j);
        r[0]=fmin(r[0],q[2]);r[1]=fmax(r[1],q[2]);
        r[2]=fmin(r[2],q[3]);r[3]=fmax(r[3],q[3]);
        r[4]=fmax(r[4],q[4]);r[5]=fmax(r[5],q[5]);
    }
}
inline double variable_voigt(__global const double *v,__global const double *field,double x){
    double a=fabs(x*field[0])*128.,y=256.*field[1];
    int i=(int)fmin(a,2047.),j=min(255,(int)y);
    double t=fmin(a,2048.)-i;
    __global const double *p=v+2049*j+i;
    double u=p[0]*(1.-t)+p[1]*t,w=p[2049]*(1.-t)+p[2050]*t;
    double f=2048./fmax(2048.,a);
    return (u+(w-u)*(y-j))*f*f;
}
"""
