"""Weighted central moments and empirical electron-neutral rate integrals."""
import numpy as np
from scipy.constants import e,k,m_e

KERNELS = r"""
// Cyclic Jacobi rotations avoid cancellation near repeated eigenvalues.
__kernel void principal_temperature(__global double *raw,int pitch,int cells){
    int i=get_global_id(0);
    __global double *r=raw+i*pitch;
    double a[9]={r[1],r[4],r[5],r[4],r[2],r[6],r[5],r[6],r[3]};
    for(int sweep=0;sweep<10;sweep++){
        int changed=0;
        for(int p=0;p<2;p++)for(int q=p+1;q<3;q++){
            int k=3-p-q;
            double b=a[3*p+q],x=a[4*p],y=a[4*q];
            if(fabs(b)<=2.e-16*(fabs(x)+fabs(y)))continue;
            double delta=.5*(y-x),t=b/(delta+copysign(hypot(delta,b),delta));
            double c=1./sqrt(1.+t*t),s=c*t;
            a[4*p]=x-t*b;a[4*q]=y+t*b;
            a[3*p+q]=a[3*q+p]=0.;
            double u=a[3*k+p],v=a[3*k+q];
            a[3*k+p]=a[3*p+k]=c*u-s*v;
            a[3*k+q]=a[3*q+k]=s*u+c*v;
            changed=1;
        }
        if(!changed)break;
    }
    double lo=fmin(a[0],a[4]),hi=fmax(a[0],a[4]);
    vstore3((double3)(fmin(lo,a[8]),fmax(lo,fmin(hi,a[8])),fmax(hi,a[8])),i,raw+cells*pitch);
}
__kernel void cr_rescale(__global double *D,__global const double *G,__global const double *state){
    __global double *particle=D+16*get_global_id(0);
    if(!particle[6])return;
    double4 row=vload4(cell_of(G,vload3(0,particle)),state);
    if(row.w!=1.)vstore3(row.xyz+row.w*(vload3(1,particle)-row.xyz),1,particle);
}
__kernel void kinetic_stats(__global const double *D,__global const double *G,
    __global const double *mom,__global const double *xs,__global const double *params,
    __global double *out,int channels,int gases,double mass,int variance){
    int id=get_global_id(0);
    __global const double *p=D+16*id;
    if(!p[6])return;
    int i=cell_of(G,vload3(0,p));
    __global const double *a=mom+5*i;
    __global double *r=out+(8+2*channels)*i;
    double3 v=vload3(1,p),d=v-vload3(0,a+1)/a[0];
    double w=p[15],q=dot(d,d);
    if(!variance){
        accumulate(r,w*w);
        accumulate(r+1,w*d.x*d.x);accumulate(r+2,w*d.y*d.y);accumulate(r+3,w*d.z*d.z);
        accumulate(r+4,w*d.x*d.y);accumulate(r+5,w*d.x*d.z);accumulate(r+6,w*d.y*d.z);
    }else{
        double diff=q-a[4]/a[0];
        accumulate(r+7,w*diff*diff);
    }
    for(int j=0;j<channels;j++){
        __global const double *b=params+5*j;
        double3 u=v-vload3(i*gases+(int)b[0],params+5*channels);
        double speed=length(u),E=.5*mass*speed*speed;
        int kind=(int)b[1];
        double sigma=kind<3?section(xs+(int)b[2],kind,E/QE):
            (kind==3&&E<=b[3]?0.:b[4]/fmax(E,1.e-60));
        double value=sigma*speed;
        if(!variance)accumulate(r+8+2*j,w*value);
        else{
            double diff=value-r[8+2*j]/a[0];
            accumulate(r+9+2*j,w*diff*diff);
        }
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


def cpu(p,cell,v,w,dv,params,gas,raw,mom):
    import lxcat
    def add(col,weight):
        raw[:,col] = np.bincount(cell,weight,minlength=len(raw))
    add(0,w*w)
    for col,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)),1):
        add(col,w*dv[:,a]*dv[:,b])
    add(7,w*(np.sum(dv*dv,axis=1)-mom[cell,4]/mom[cell,0])**2)
    for j,(g,kind,offset,gap,coef) in enumerate(params):
        speed = np.linalg.norm(v-gas[cell,g],axis=1)
        energy = .5*m_e*speed**2
        if kind<3:
            sigma = lxcat.sigma(p.xs[offset:],kind,energy/e)
        else:
            sigma = np.where((kind==4)|(energy>gap),coef/np.maximum(energy,1.e-60),0.)
        value = speed*sigma
        add(8+2*j,w*value)
        add(9+2*j,w*(value-raw[cell,8+2*j]/mom[cell,0])**2)


def measure(p,mom,with_rates,cpu_state,kinetics_only=False):
    rows = list(channels(p)) if with_rates else []
    if kinetics_only:
        rows = rows[-2*len(p.edges):]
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
        for variance in ((0,) if kinetics_only else (0,1)):
            launch(card,'kinetic_stats',len(p.data),P(card.static['pic_pairs']),geometry(p),
                   P(card.static['electron_fields']),xs,src,dst,I(len(rows)),
                   I(gas.shape[1] if rows else 0),ct.c_double(m_e),I(variance))
        p.cr_pitch = pitch = raw.shape[1]
        if kinetics_only:
            launch(card,'cr_weights',n,dst,I(pitch),I(n))
            weights = np.empty(n)
            card.read(dst,8*n*pitch,weights,'cr_weights')
            effective = np.divide(mom[:,0]**2,weights,out=np.zeros(n),where=weights>0)
            return dict(effective=effective)
        launch(card,'principal_temperature',n,dst,I(pitch),I(n))
        packed = np.empty(raw.size+3*n)
        card.read(dst,0,packed,'kinetic_stats')
        raw = packed[:-3*n].reshape(n,pitch)
    else:
        cpu(p,*cpu_state,params,gas,raw,mom)
    if not np.isfinite(raw).all():
        raise ArithmeticError('Недопустимый момент ФРЭЭ.')
    w = mom[:,0]
    neff = np.divide(w*w,raw[:,0],out=np.zeros(n),where=raw[:,0]>0)
    raw[:,1:] /= np.where(w>0,w,1.)[:,None]
    if kinetics_only:
        return dict(effective=neff,rates=[dict(coefficient_m3s=col) for col in raw[:,8::2].T])
    tensor = raw[:,1:7]*(m_e/k)
    T = tensor[:,:3].sum(1)/3
    if p.gpu:
        eig = packed[-3*n:].reshape(n,3)*(m_e/k)/np.where(w>0,w,1.)[:,None]
        if not np.isfinite(eig).all():
            raise ArithmeticError('Ошибка диагонализации тензора на GPU.')
    else:
        matrix = tensor[:,[0,3,4,3,1,5,4,5,2]].reshape(-1,3,3)
        eig = np.linalg.eigvalsh(matrix)
    eig = np.maximum(0.,eig)
    trace = eig.sum(1)
    valid = neff>1.+1.e-9
    anis = np.divide(eig[:,2]-eig[:,0],trace,out=np.zeros(n),where=valid&(trace>1.e-16))
    def se(mean,variance):
        variance = np.where(variance>(64*np.finfo(float).eps*mean)**2,variance,0.)
        return np.sqrt(variance/np.maximum(neff-1.,1.e-9))
    def nullable(x):
        return [float(a) if ok else None for a,ok in zip(x,valid)]
    result = dict(tensor_K=tensor.tolist(),principal_K=eig.tolist(),anisotropy=anis.tolist(),
                  effective=neff.tolist(),temperature_se_K=nullable(se(T,raw[:,7]*(m_e/(3*k))**2)))
    field = getattr(p,'magnetic_T',None)
    if field is not None:
        norm = np.linalg.norm(field,axis=1)
        x,y,z = np.divide(field,norm[:,None],out=np.zeros_like(field,dtype=float),where=norm[:,None]>0).T
        projected = (tensor*np.column_stack((x*x,y*y,z*z,2*x*y,2*x*z,2*y*z))).sum(1)
        pressure = k*w/p.grid.volume
        def defined(values):
            return [float(max(0.,v)) if ok else None for v,ok in zip(values,valid&(norm>0))]
        # Swisdak Q from the residual relative to the gyrotropic tensor.
        # Avoid subtracting two nearly equal rotational invariants.
        perp = np.maximum(0.,.5*(tensor[:,:3].sum(1)-projected))
        bb = np.column_stack((x*x,y*y,z*z,x*y,x*z,y*z))
        residual = tensor-(projected-perp)[:,None]*bb
        residual[:,:3] -= perp[:,None]
        denom = perp*(perp+2*projected)
        good = valid&(norm>0)&(denom>1.e-14*trace**2)
        num = .5*(residual[:,:3]**2).sum(1)+(residual[:,3:]**2).sum(1)
        Q = np.clip(np.divide(num,denom,out=np.zeros_like(num),where=good),0.,1.)
        # Leading isotropic Gaussian null bias (four noisy shear modes).
        bias = 4./(3.*np.maximum(neff-1.,1.))
        result.update(Q_bias=[float(v) if ok else None for v,ok in zip(bias,good&(neff>=10.))],
                      agyrotropy_Q=[float(v) if ok else None for v,ok in zip(Q,good)],
                      B_T=field.tolist(),parallel_Pa=defined(pressure*projected),
                      perpendicular_Pa=defined(.5*pressure*(tensor[:,:3].sum(1)-projected)))
    if rows:
        rates = []
        for j,(label,_,density) in enumerate(rows):
            mean,variance = raw[:,8+2*j:10+2*j].T
            R = mean*density*(w/p.grid.volume)
            rates.append(dict(channel=label,coefficient_m3s=mean.tolist(),se_m3s=nullable(se(mean,variance)),
                              rate_m3s=R.tolist(),events_s=float(np.sum(R*p.grid.volume))))
        result['rates'] = rates
    return result
