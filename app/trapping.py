"""Six axial characteristics, cell-integrated emission and zero incoming intensity."""
import numpy as np


KERNELS = r"""
__kernel void gas_photons(__global const double *ids,__global const double *box,
        __global const double *src,__global double *out,int nx,int ny,int nz,
        double dx,double dy,double dz){
    int t=get_global_id(0);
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
        from kinetic_gpu import launch,ct,P,I
        if card.amr_owner() is not g.ids:
            raise RuntimeError('Для переноса фотонов требуется текущая сетка AMR.')
        src,dst = map(P,card.scratch[:2])
        result = np.zeros(g.n)
        card.upload(src,np.column_stack((emitted,opacity)),'gas_photons')
        card.upload(dst,result.copy(),'gas_photons')
        launch(card,'gas_photons',g.ids.size//min(g.ids.shape),P(card.static['amr_ids']),
               P(card.static['amr_cells']),src,dst,*map(I,g.ids.shape[::-1]),
               *map(ct.c_double,g.spacing/g.factor))
        card.read(dst,0,result,'gas_photons')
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
