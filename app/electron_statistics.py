"""Weighted central moments and empirical electron-neutral rate integrals."""
import numpy as np
from scipy.constants import e,k,m_e

KERNELS = r"""
__kernel void kinetic_stats(__global const double *D,__global const double *G,
    __global const double *mom,__global const double *xs,__global const double *params,
    __global double *out,int channels,int gases,double mass){
    int id=get_global_id(0);
    __global const double *p=D+16*id;
    if(!p[6])return;
    int i=cell_of(G,vload3(0,p));
    __global const double *a=mom+5*i;
    __global double *r=out+(8+2*channels)*i;
    double3 v=vload3(1,p),d=v-vload3(0,a+1)/a[0];
    double w=p[15],q=dot(d,d);
    accumulate(r,w*w);
    accumulate(r+1,w*d.x*d.x);accumulate(r+2,w*d.y*d.y);accumulate(r+3,w*d.z*d.z);
    accumulate(r+4,w*d.x*d.y);accumulate(r+5,w*d.x*d.z);accumulate(r+6,w*d.y*d.z);
    accumulate(r+7,w*q*q);
    for(int j=0;j<channels;j++){
        __global const double *b=params+5*j;
        double3 u=v-vload3(i*gases+(int)b[0],params+5*channels);
        double speed=length(u),E=.5*mass*speed*speed;
        int kind=(int)b[1];
        double sigma=kind<3?section(xs+(int)b[2],kind,E/QE):
            (kind==3&&E<=b[3]?0.:b[4]/fmax(E,1.e-60));
        double value=sigma*speed;
        accumulate(r+8+2*j,w*value);
        accumulate(r+9+2*j,w*value*value);
    }
}
"""


def channels(p):
    # label, (gas, cross-section type, LXCat offset, gap, collision constant),
    # and initial-state density. Never sample a second collision here.
    f = p.fluids
    for j,q in enumerate(f.q):
        n = q[:,0]/p.masses[j]
        off = int(p.targets[j,0])
        ground = q[:,5] if p.edges else n
        yield f'G{j+1} elastic',(j,0,off,0.,0.),n
        yield f'G{j+1} impact',(j,2,off,0.,0.),ground if p.feedback else n
        if not p.edges or p.xs[off+5]:
            low = ground if p.edges else n*(1-p.targets[j,2])
            yield f'G{j+1} excitation',(j,1,off,0.,0.),low
    for i,(j,l,u,gap,up,down,_) in enumerate(p.edges):
        q = f.q[j]
        first = f.indices[j][0]
        yield f'G{j+1} CR{i+1} up',(j,3,0,gap,up),q[:,5+l-first]
        yield f'G{j+1} CR{i+1} down',(j,4,0,gap,down),q[:,5+u-first]


def cpu(p,cell,v,w,dv,params,gas,raw):
    import lxcat
    def add(col,weight):
        raw[:,col] = np.bincount(cell,weight,minlength=len(raw))
    add(0,w*w)
    for col,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)),1):
        add(col,w*dv[:,a]*dv[:,b])
    add(7,w*np.sum(dv*dv,axis=1)**2)
    for j,(g,kind,offset,gap,coef) in enumerate(params):
        speed = np.linalg.norm(v-gas[cell,g],axis=1)
        energy = .5*m_e*speed**2
        if kind<3:
            sigma = lxcat.sigma(p.xs[offset:],kind,energy/e)
        else:
            sigma = np.where((kind==4)|(energy>gap),coef/np.maximum(energy,1.e-60),0.)
        value = speed*sigma
        add(8+2*j,w*value)
        add(9+2*j,w*value**2)


def measure(p,mom,with_rates,cpu_state):
    rows = list(channels(p)) if with_rates else []
    params = [x[1] for x in rows]
    n = p.grid.n
    raw = np.zeros((n,8+2*len(rows)))
    gas = np.stack([q[:,1:4]/q[:,:1] for q in p.fluids.q],axis=1) if rows else None
    if p.gpu:
        from kinetic_gpu import launch,geometry,P,I,ct
        card = p.gpu
        dst = P(card.static['kinetic_stats'])
        src = P(card.static['rate_input'])
        if rows:
            card.upload(src,np.concatenate((np.ravel(params),gas.ravel())),'kinetic_stats')
        xs = card.resident('pic_xs',p.xs,lambda:p.xs)
        launch(card,'gas_zero',raw.size,dst)
        launch(card,'kinetic_stats',len(p.data),P(card.static['pic_pairs']),geometry(p),
               P(card.static['electron_fields']),xs,src,dst,I(len(rows)),
               I(gas.shape[1] if rows else 0),ct.c_double(m_e))
        card.read(dst,0,raw,'kinetic_stats')
    else:
        cpu(p,*cpu_state,params,gas,raw)
    if not np.isfinite(raw).all():
        raise ArithmeticError('Недопустимый момент ФРЭЭ.')
    w = mom[:,0]
    neff = np.divide(w*w,raw[:,0],out=np.zeros(n),where=raw[:,0]>0)
    raw[:,1:] /= np.where(w>0,w,1.)[:,None]
    tensor = raw[:,1:7]*(m_e/k)
    T = tensor[:,:3].sum(1)/3
    matrix = tensor[:,[0,3,4,3,1,5,4,5,2]].reshape(-1,3,3)
    eig = np.maximum(0.,np.linalg.eigvalsh(matrix))
    trace = eig.sum(1)
    valid = neff>1.+1.e-9
    anis = np.divide(eig[:,2]-eig[:,0],trace,out=np.zeros(n),where=valid&(trace>1.e-16))
    def se(mean,square):
        variance = square-mean**2
        # Roundoff in the two raw moments can mimic scatter for monoenergetic samples.
        variance = np.where(variance>64*np.finfo(float).eps*square,variance,0.)
        return np.sqrt(variance/np.maximum(neff-1.,1.e-9))
    def nullable(x):
        return [float(a) if ok else None for a,ok in zip(x,valid)]
    result = dict(tensor_K=tensor.tolist(),principal_K=eig.tolist(),anisotropy=anis.tolist(),
                  effective=neff.tolist(),temperature_se_K=nullable(se(T,raw[:,7]*(m_e/(3*k))**2)))
    if rows:
        rates = []
        for j,(label,_,density) in enumerate(rows):
            mean,square = raw[:,8+2*j:10+2*j].T
            R = mean*density*(w/p.grid.volume)
            rates.append(dict(channel=label,coefficient_m3s=mean.tolist(),se_m3s=nullable(se(mean,square)),
                              rate_m3s=R.tolist(),events_s=float(np.sum(R*p.grid.volume))))
        result['rates'] = rates
    return result
