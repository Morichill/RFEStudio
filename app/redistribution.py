"""Transport of overlapping neutral lines with complete or partial redistribution."""
import numpy as np
from line_transfer import UNIT,profiles,directional,prepare,KERNELS

import photon_memory

KERNELS += photon_memory.KERNELS
KERNELS += r"""
__kernel void gas_spectrum(__global const double *ids,__global const double *box,
        __global const double *src,__global const double *bands,__global double *out,
        int nx,int ny,int nz,double dx,double dy,double dz,int cells,int lines,
        int rays,int nodes,int first,__global const double *tab,__global const double *norm,
        __global const double *old,__global double *next,int moving,int prd,int remember,double angle){
    int dirs=angle==0.?1:6;
    int id=get_global_id(0),t=id%rays,b=first+id/rays,j=b/nodes,k=b%nodes;
    __global const double *r=bands+b*(2+2*lines);
    int3 n=(int3)(nx,ny,nz);
    for(int d=0;d<3;d++){
        int u=(d+1)%3,v=(d+2)%3;
        if(t>=n[u]*n[v])continue;
        int3 p=(int3)(0);
        p[u]=t%n[u];p[v]=t/n[u];
        double ds=d==0?dx:(d==1?dy:dz);
        for(int side=0;side<2;side++){
            double photons=0.,sgn=side?-1.:1.;
            for(int z=0;z<n[d];z++){
                p[d]=side?n[d]-1-z:z;
                int i=(int)ids[(p.z*ny+p.y)*nx+p.x],ij=i*lines+j;
                double w=box[5*i+3],weight=r[1];
                __global const double *q=src+(moving||prd?6:2)*i*lines;
                if(moving){
                    double x=k*8./(nodes-1)-4.-sgn*q[6*j+2+d];
                    weight=(k==0||k==nodes-1?.5:1.)*profile_at(tab+4099*j+2,x)*norm[6*ij+2*d+side];
                }
                if(remember){
                    __global const double *mix=norm+6*cells*lines+2*ij;
                    __global const double *h=old+ij*nodes*dirs+k;
                    double total=h[0];
                    if(dirs==6){
                        for(int a=1;a<6;a++)total+=h[a*nodes];
                        int ray=2*d+(angle>0.?side:1-side);
                        total+=fabs(angle)*(6*h[ray*nodes]-total);
                    }
                    weight=weight*(1.-mix[1])+mix[0]*total;
                }
                double source=(moving||prd?q[6*j]:q[j])*weight/(6*w*w*w);
                if(source==0.&&photons==0.)continue;
                if((moving||prd)&&source>0.)accumulate(out+(3*i+2)*lines+j,source*r[2+lines+j]);
                double partial[16],kappa=0.;
                for(int m=0;m<lines;m++){
                    double a=r[2+m];
                    if(moving){
                        __global const double *line=tab+4099*m;
                        a=profile_at(line+2,(r[0]-line[0])/line[1]-sgn*q[6*m+2+d]);
                    }
                    partial[m]=(moving||prd?q[6*m+1]:q[lines+m])*a;
                    kappa+=partial[m];
                }
                if(kappa<=0.){photons+=source;continue;}
                double tau=kappa*ds,a=-expm1(-tau);
                double lost=photons*a+source*(tau<1.e-5?tau*(.5-tau/6.):1.-a/tau);
                photons+=source-lost;
                if(lost<=0.)continue;
                for(int m=0;m<lines;m++){
                    double amount=lost*(partial[m]/kappa);
                    if(amount<=0.)continue;
                    accumulate(out+3*i*lines+m,amount);
                    accumulate(out+(3*i+1)*lines+m,amount*r[2+lines+m]);
                    accumulate(out+3*cells*lines+j*lines+m,amount);
                    if(prd){
                        __global const double *line=tab+4099*m;
                        double ix=clamp(((r[0]-line[0])/line[1]+4.)*(nodes-1)/8.,0.,(double)(nodes-1));
                        int lo=min((int)ix,nodes-2);
                        __global double *dst=next+((i*lines+m)*dirs+(dirs==6?2*d+side:0))*nodes+lo;
                        accumulate(dst,amount*(1.-(ix-lo)));
                        if(ix>lo)accumulate(dst+1,amount*(ix-lo));
                    }
                }
            }
            int base=3*cells*lines+lines*lines+lines;
            accumulate(out+base+2*d+side,photons);
            accumulate(out+base+6+b,photons);
        }
    }
}
"""


class Spectrum:
    def __init__(self,s,edges,masses=None):
        from line_transfer import widths
        s = widths(s,edges,masses)
        self.widths = np.column_stack((s['gas_widths'],s['gas_gamma'])).tolist()
        self.angle = s.get('gas_angle',0.)
        self.directions = 6 if self.angle else 1
        self.centres = np.array([row[3] for row in edges])/UNIT
        self.species = [row[0] for row in edges]
        self.nodes = s.get('gas_nodes',17)
        self.bins = self.nodes*self.directions
        self.prd = s.get('gas_prd',0.)
        self.doppler = s.get('gas_doppler',False)
        self.scale,self.bands,self.tables = profiles(s,self.centres,self.nodes)
        self.forget()
        self.restart()

    def forget(self):
        self.previous = self.history = None
        self.slot = 0

    def restart(self):
        self.angular = np.zeros(6)
        self.remaps = 0
        self.escaped = np.zeros(len(self.bands))
        self.transfer = np.zeros((len(self.centres),)*2)
        self.heat = np.zeros(len(self.centres))
        self.coherent = np.zeros_like(self.heat)

    def summary(self):
        return dict(transfer=self.transfer.tolist(),heat_J=self.heat.tolist(),
                    spectrum=np.column_stack((self.bands[:,0],self.escaped)).tolist(),
                    nodes=self.nodes,widths_cm=self.widths,memory_remaps=self.remaps,
                    directional_escape=self.angular.tolist() if self.doppler or self.prd else [],
                    coherent_photons=self.coherent.tolist())

    def solve(self,g,source,opacity,card,progress,velocity=None,upper=None):
        L = len(self.centres)
        if self.prd:
            if getattr(self,'geometry',None) is not g.ids or getattr(self,'device',None) is not card:
                self.forget()
            self.geometry,self.device = g.ids,card
            self.vol = g.volume
        output = np.zeros(3*g.n*L+L*L+L+6+len(self.bands))
        values = output[:3*g.n*L].reshape(g.n,3,L)
        received,thermal = values[:,0],values[:,1]
        matrix = output[3*g.n*L:3*g.n*L+L*L].reshape(L,L)
        out = output[-len(self.bands):]
        dynamic = bool(self.doppler or self.prd)
        if dynamic:
            shift,factor = prepare(self,g,upper,velocity)
            if self.history is not None:
                self.coherent += (factor*self.previous*source).sum(axis=0)
        if card:
            from kinetic_gpu import launch,P,I,ct
            if card.amr_owner() is not g.ids:
                raise RuntimeError('Для спектра нужна текущая сетка AMR.')
            src,dst,norm = map(P,card.scratch[:3])
            data = np.dstack((source,opacity,shift,source if upper is None else upper)) if dynamic else np.column_stack((source,opacity))
            if data.nbytes>card.sizes[0] or output.nbytes>card.sizes[1] or 64*g.n*L>card.sizes[2]:
                raise ValueError('Недостаточно места для спектра газа.')
            coeff = card.resident('gas_bands',self.bands,lambda:self.bands)
            tab = card.resident('gas_shape',self.tables,lambda:self.tables) if dynamic else coeff
            card.upload(src,data,'gas_spectrum')
            launch(card,'gas_zero',output.size,dst)
            if self.doppler:
                launch(card,'gas_norm',6*g.n*L,src,tab,norm,I(L),I(self.nodes))
            old = new = norm
            if self.prd:
                old,new = photon_memory.buffers(self,card)
                launch(card,'gas_zero',g.n*L*self.bins,new)
                if self.previous is not None:
                    launch(card,'hist_mix',g.n*L,src,old,norm,dst,I(g.n),I(L),I(self.bins),ct.c_double(self.prd))
            rays = g.ids.size//min(g.ids.shape)
            for first in range(0,len(out),32):
                if progress:
                    progress()
                launch(card,'gas_spectrum',rays*min(32,len(out)-first),P(card.static['amr_ids']),
                       P(card.static['amr_cells']),src,coeff,dst,*map(I,g.ids.shape[::-1]),
                       *map(ct.c_double,g.spacing/g.factor),I(g.n),I(L),I(rays),I(self.nodes),I(first),
                       tab,norm,old,new,I(int(self.doppler)),I(int(bool(self.prd))),I(int(self.previous is not None)),ct.c_double(self.angle))
            card.read(dst,0,output,'gas_spectrum')
            offset = 3*g.n*L+L*L
            self.coherent += output[offset:offset+L]
            self.angular += output[offset+L:offset+L+6]
            self.slot = 1-self.slot
        elif dynamic:
            directional(self,g,source,opacity,shift,factor,values,matrix,out,progress)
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
        if self.prd:
            self.previous = True if card else received.copy()
        self.emission = values[:,2].sum(axis=0)
        thermal -= values[:,2]
        self.transfer += matrix
        self.escaped += out
        self.heat += thermal.sum(axis=0)
        return received,thermal,float(out@self.bands[:,0]*UNIT)
