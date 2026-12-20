"""Complete redistribution in independent Gaussian emitters sharing an opacity."""
import numpy as np
from scipy.constants import h,c

UNIT = 100*h*c

KERNELS = r"""
// One work item per transverse ray and spectral sample. The leaf inventory,
// spectral coefficients and integrated rates are shared across the sweeps.
__kernel void gas_spectrum(__global const double *ids,__global const double *box,
        __global const double *src,__global const double *bands,__global double *out,
        int nx,int ny,int nz,double dx,double dy,double dz,int cells,int lines,
        int rays,int nodes,int first){
    int id=get_global_id(0),t=id%rays,b=first+id/rays,j=b/nodes;
    __global const double *r=bands+b*(2+2*lines);
    int3 n=(int3)(nx,ny,nz);
    for(int d=0;d<3;d++){
        int u=(d+1)%3,v=(d+2)%3;
        if(t>=n[u]*n[v])continue;
        int3 p=(int3)(0);
        p[u]=t%n[u];p[v]=t/n[u];
        double ds=d==0?dx:(d==1?dy:dz);
        for(int side=0;side<2;side++){
            double photons=0.;
            for(int z=0;z<n[d];z++){
                p[d]=side?n[d]-1-z:z;
                int i=(int)ids[(p.z*ny+p.y)*nx+p.x];
                double w=box[5*i+3];
                __global const double *q=src+2*i*lines;
                double source=q[j]*r[1]/(6*w*w*w),kappa=0.;
                for(int m=0;m<lines;m++)kappa+=q[lines+m]*r[2+m];
                if(kappa<=0.){photons+=source;continue;}
                double tau=kappa*ds,a=-expm1(-tau);
                double lost=photons*a+source*(tau<1.e-5?tau*(.5-tau/6.):1.-a/tau);
                photons+=source-lost;
                if(lost<=0.)continue;
                for(int m=0;m<lines;m++){
                    double amount=lost*(q[lines+m]*r[2+m]/kappa);
                    if(amount<=0.)continue;
                    accumulate(out+2*i*lines+m,amount);
                    accumulate(out+(2*i+1)*lines+m,amount*r[2+lines+m]);
                    accumulate(out+2*cells*lines+j*lines+m,amount);
                }
            }
            accumulate(out+2*cells*lines+lines*lines+b,photons);
        }
    }
}
"""


class Spectrum:
    def __init__(self,s,edges):
        self.centres = np.array([row[3] for row in edges])/UNIT
        self.nodes = s.get('gas_nodes',17)
        widths = np.array(s['gas_widths'])
        x = np.linspace(-4.,4.,self.nodes)
        weight = np.exp(-.5*x*x)
        weight[[0,-1]] *= .5
        weight /= weight.sum()
        nu = (self.centres[:,None]+widths[:,None]*x).ravel()
        delta = nu[:,None]-self.centres
        profile = np.exp(-.5*(delta/widths)**2)
        self.bands = np.column_stack((nu,np.tile(weight,len(widths)),profile,delta*UNIT))
        self.restart()

    def restart(self):
        self.escaped = np.zeros(len(self.bands))
        self.transfer = np.zeros((len(self.centres),)*2)
        self.heat = np.zeros(len(self.centres))

    def summary(self):
        return dict(transfer=self.transfer.tolist(),heat_J=self.heat.tolist(),
                    spectrum=np.column_stack((self.bands[:,0],self.escaped)).tolist(),
                    nodes=self.nodes)

    def solve(self,g,source,opacity,card,progress):
        L = len(self.centres)
        output = np.zeros(2*g.n*L+L*L+len(self.bands))
        values = output[:2*g.n*L].reshape(g.n,2,L)
        received,thermal = values[:,0],values[:,1]
        matrix = output[2*g.n*L:2*g.n*L+L*L].reshape(L,L)
        out = output[-len(self.bands):]
        if card:
            from kinetic_gpu import launch,P,I,ct
            if card.amr_owner() is not g.ids:
                raise RuntimeError('Для спектра нужна текущая сетка AMR.')
            src,dst = map(P,card.scratch[:2])
            data = np.column_stack((source,opacity))
            if data.nbytes>card.sizes[0] or output.nbytes>card.sizes[1]:
                raise ValueError('Недостаточно места для спектра газа.')
            coeff = card.resident('gas_bands',self.bands,lambda:self.bands)
            card.upload(src,data,'gas_spectrum')
            card.upload(dst,output.copy(),'gas_spectrum')
            rays = g.ids.size//min(g.ids.shape)
            for first in range(0,len(out),32):
                if progress:
                    progress()
                launch(card,'gas_spectrum',rays*min(32,len(out)-first),P(card.static['amr_ids']),
                       P(card.static['amr_cells']),src,coeff,dst,*map(I,g.ids.shape[::-1]),
                       *map(ct.c_double,g.spacing/g.factor),I(g.n),I(L),I(rays),I(self.nodes),I(first))
            card.read(dst,0,output,'gas_spectrum')
        else:
            from trapping import absorb
            for b,row in enumerate(self.bands):
                if b%8==0 and progress:
                    progress()
                j = b//self.nodes
                if not source[:,j].any():
                    continue
                emitted = source[:,j]*row[1]
                partial = opacity*row[2:2+L]
                total = partial.sum(axis=1)
                absorbed = absorb(g,emitted,total)
                share = np.divide(partial,total[:,None],out=np.zeros_like(partial),where=total[:,None]>0)
                count = share*absorbed[:,None]
                received += count
                thermal += count*row[2+L:]
                matrix[j] += count.sum(axis=0)
                out[b] = max(0.,emitted.sum()-absorbed.sum())
        balance = matrix.sum(axis=1)+out.reshape(L,-1).sum(axis=1)
        if not np.isfinite(output).all() or not np.allclose(balance,source.sum(axis=0),rtol=1.e-9,atol=1.e-30):
            raise ArithmeticError('Не замыкается спектральный баланс фотонов.')
        self.transfer += matrix
        self.escaped += out
        self.heat += thermal.sum(axis=0)
        return received,thermal,float(out@self.bands[:,0]*UNIT)
