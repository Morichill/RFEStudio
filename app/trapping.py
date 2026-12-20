"""Six axial characteristics, cell-integrated emission and zero incoming intensity."""
import numpy as np


KERNELS = r"""
__kernel void gas_photons(__global const double *ids,__global const double *box,
        __global const double *src,__global double *out,int nx,int ny,int nz,
        double dx,double dy,double dz,int rays,int cells){
    int t=get_global_id(0)%rays,group=get_global_id(0)/rays;
    src+=2*cells*group;
    out+=cells*group;
    int3 n=(int3)(nx,ny,nz);
    for(int d=0;d<3;d++){
        int u=(d+1)%3,v=(d+2)%3;
        if(t>=n[u]*n[v])continue;
        int3 p=(int3)(0);
        p[u]=t%n[u];p[v]=t/n[u];
        double length_step=d==0?dx:(d==1?dy:dz);
        for(int side=0;side<2;side++){
            double photons=0.;
            for(int z=0;z<n[d];z++){
                p[d]=side?n[d]-1-z:z;
                int i=(int)ids[(p.z*ny+p.y)*nx+p.x];
                double w=box[5*i+3],tau=src[2*i+1]*length_step;
                double source=src[2*i]/(6*w*w*w),a=-expm1(-tau);
                double lost=photons*a+source*(tau<1.e-5?tau*(.5-tau/6.):1.-a/tau);
                photons+=source-lost;
                if(lost>0.)accumulate(out+i,lost);
            }
        }
    }
}
"""


def absorb(g,emitted,opacity,card=None):
    if card:
        result = batch(g,emitted[None,:],opacity[None,:],card)[0]
    else:
        result = np.zeros(g.n)
        source = emitted/(6.*g.cells[:,3]**3)
        for axis in range(3):
            ids = np.moveaxis(g.ids,2-axis,0)
            tau = opacity*(g.spacing[axis]/g.factor)
            a = -np.expm1(-tau)
            local = source*np.where(tau<1.e-5,tau*(.5-tau/6.),1-a/np.maximum(tau,1.e-100))
            for sweep in (ids,ids[::-1]):
                light = np.zeros(ids.shape[1:])
                for layer in sweep:
                    loss = light*a[layer]+local[layer]
                    np.add.at(result,layer,loss)
                    light += source[layer]-loss
    if not np.isfinite(result).all() or result.sum()>emitted.sum()*(1+1.e-10):
        raise ArithmeticError('Нарушен баланс фотонов нейтралов.')
    return result


def batch(g,emitted,opacity,card):
    from kinetic_gpu import launch,ct,P,I
    if card.amr_owner() is not g.ids:
        raise RuntimeError('Для переноса фотонов требуется текущая сетка AMR.')
    src,dst = map(P,card.scratch[:2])
    result = np.empty_like(emitted,dtype=float)
    data = np.stack((emitted,opacity),axis=-1).astype(float,order='C',copy=False)
    if data.nbytes>card.sizes[0] or result.nbytes>card.sizes[1]:
        raise ValueError('Недостаточно памяти для переноса континуума.')
    card.upload(src,data,'gas_photons')
    launch(card,'gas_zero',result.size,dst)
    rays = g.ids.size//min(g.ids.shape)
    launch(card,'gas_photons',rays*len(result),P(card.static['amr_ids']),
           P(card.static['amr_cells']),src,dst,*map(I,g.ids.shape[::-1]),
           *map(ct.c_double,g.spacing/g.factor),I(rays),I(g.n))
    card.read(dst,0,result,'gas_photons')
    return result


def deposit_continuum(f,emit,cross):
    # Narrow free-bound groups at the binding threshold of each selected branch.
    from multifluid import primitive
    g = f.p.grid
    density = np.column_stack([q[:,0]/m for q,m in zip(f.q,f.p.masses)])
    # At most four gases. Sum opacity per species without a small GEMM.
    kappa = np.zeros_like(emit)
    for j in range(len(f.q)):
        kappa += cross[:,j,None]*density[:,j]
    photo = f.p.s.get('gas_photo')
    if photo:
        from scipy.constants import e
        from photo_pairs import ionize
        threshold = np.array([row[3]*e for row in f.p.s['neutral_gases']])
        photons = np.array([threshold[j]-f.energy[target] for j,target,_ in f.capture_levels])
        sigma = np.asarray(photo)*(photons[:,None]>=threshold[None,:])
        ground = np.maximum(0.,np.column_stack([f.p.bath[:,20+ids[0]] for ids in f.indices]))/g.volume[:,None]
        for j in range(len(f.q)):
            kappa += sigma[:,j,None]*ground[:,j]
    if f.progress:
        f.progress()
    if f.card:
        lost = batch(g,emit,kappa,f.card)
    else:
        lost = np.empty_like(emit)
        for i,(src,opacity) in enumerate(zip(emit,kappa)):
            if f.progress:
                f.progress()
            lost[i] = absorb(g,src,opacity)
    if not np.isfinite(lost).all() or np.any(lost<0) or np.any(lost.sum(axis=1)>emit.sum(axis=1)*(1+1.e-9)):
        raise ArithmeticError('Нарушен баланс переноса континуума.')
    heat = np.zeros_like(cross,dtype=float)
    for j,q in enumerate(f.q):
        share = np.divide(cross[:,j,None]*density[:,j],kappa,out=np.zeros_like(kappa),where=kappa>0)
        energy = lost*share
        heat[:,j] = energy.sum(axis=1)
        q[:,4] += energy.sum(axis=0)/g.volume
        if photo:
            portion = np.divide(sigma[:,j,None]*ground[:,j],kappa,out=np.zeros_like(kappa),where=kappa>0)
            ionize(f,j,lost*portion,photons,threshold[j])
        primitive(q)
    return heat
