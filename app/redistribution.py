"""Transport of overlapping neutral lines with complete or partial redistribution."""
import numpy as np
from line_transfer import UNIT,profiles,directional,prepare,KERNELS

import photon_memory
import local_lines
import spectral_window
import stark_device

KERNELS += stark_device.KERNELS + photon_memory.KERNELS + spectral_window.KERNELS
KERNELS += r"""
__kernel void gas_spectrum(__global const double *ids,__global const double *box,
        __global const double *src,__global const double *bands,__global double *out,
        int nx,int ny,int nz,double dx,double dy,double dz,int cells,int lines,
        int rays,int nodes,int first,__global const double *tab,__global const double *norm,
        __global const double *old,__global double *next,int moving,int prd,int remember,double angle,
        int variable,__global const double *voigt,__global const double *field,__global const int *strides,int independent){
    int dirs=angle==0.?1:6;
    int id=get_global_id(0),t=id%rays,b=first+id/rays,j=b/nodes,k=b%nodes;
    __global const double *r=bands+b*(2+2*lines);
    if(independent){
        // Packed coefficient index -> source line and laboratory grid index.
        j=0;
        while(j+1<lines&&b>=strides[lines+j+1])j++;
        k=(b-strides[lines+j])*strides[j];
        b=j*nodes+k;
    }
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
                    double shape=variable?variable_voigt(voigt,field+6*ij,x):profile_at(tab+4099*j+2,x);
                    weight=(k==0||k==nodes-1?.5:1.)*shape*norm[6*ij+2*d+side];
                }
                if(remember){
                    __global const double *mix=norm+6*cells*lines+2*ij;
                    int step=independent?strides[j]:1,count=(nodes-1)/step+1;
                    int at=independent?i*strides[2*lines]+strides[lines+j]:ij*nodes;
                    __global const double *h=old+at*dirs+k/step;
                    double total=h[0];
                    if(dirs==6){
                        for(int a=1;a<6;a++)total+=h[a*count];
                        int ray=2*d+(angle>0.?side:1-side);
                        total+=fabs(angle)*(6*h[ray*count]-total);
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
                        double x=(r[0]-line[0])/line[1]-sgn*q[6*m+2+d];
                        a=variable?variable_voigt(voigt,field+6*(i*lines+m),x):profile_at(line+2,x);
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
                        int step=independent?strides[m]:1,last=(nodes-1)/step;
                        double ix=clamp(((r[0]-line[0])/line[1]+4.)*last/8.,0.,(double)last);
                        int lo=min((int)ix,last-1);
                        int at=independent?i*strides[2*lines]+strides[lines+m]:(i*lines+m)*nodes;
                        __global double *dst=next+at*dirs+(dirs==6?2*d+side:0)*(last+1)+lo;
                        accumulate(dst,amount*(1.-(ix-lo)));
                        if(ix>lo)accumulate(dst+1,amount*(ix-lo));
                    }
                }
            }
            int base=3*cells*lines+lines*lines+lines;
            accumulate(out+base+2*d+side,photons);
            accumulate(out+base+6+6*lines+b,photons);
        }
    }
}
"""


class Spectrum:
    def __init__(self,s,edges,masses=None,covariance=None):
        from line_transfer import widths
        from spectral_uncertainty import settings
        self.detector = settings(s,covariance)
        self.centre_covariance = covariance if self.detector and '_gas_line_shift_cm' not in s else None
        self.calibration_derivative = bool(s.get('gas_measured_spectrum') and '_gas_line_shift_cm' in s)
        self.calibration_pivot = None
        if self.calibration_derivative and self.detector and s.get('gas_detector_slope_ppm'):
            axis = self.detector[0]
            self.calibration_pivot = s.get('gas_detector_pivot_cm',.5*(axis[0]+axis[-1]))
        self.centroid_sigma = np.zeros(len(edges))
        if s.get('gas_cov_spectrum'):
            from scipy.constants import e
            for i,line in enumerate(covariance['lines']):
                self.centroid_sigma[line-1] = np.sqrt(max(0.,covariance['matrix_eV2'][i][i]))*e/UNIT
        original = dict(s,_centroid_sigma_cm=self.centroid_sigma)
        s = widths(original,edges,masses)
        self.widths = np.column_stack((s['gas_widths'],s['gas_gamma'])).tolist()
        self.laboratory_widths = np.asarray(self.widths)
        self.angle = s.get('gas_angle',0.)
        self.directions = 6 if self.angle else 1
        self.centres = np.array([row[3] for row in edges])/UNIT
        self.centre_shift = np.asarray(s.get('_gas_line_shift_cm',np.zeros(len(edges))),dtype=float)
        if self.centre_shift.shape!=self.centres.shape or not np.isfinite(self.centre_shift).all():
            raise ValueError('Недопустимый сдвиг спектральных центров.')
        self.centres += self.centre_shift
        if self.centre_shift.any() and np.any(self.centres<=4*np.linalg.norm(self.laboratory_widths,axis=1)):
            raise ValueError('Сдвиг выводит спектральное окно за нулевую частоту.')
        self.species = [row[0] for row in edges]
        self.nodes = s.get('gas_nodes',17)
        self.bins = self.nodes*self.directions
        self.prd = s.get('gas_prd',0.)
        self.doppler = s.get('gas_doppler',False)
        self.scale,self.bands,self.tables = profiles(s,self.centres,self.nodes)
        self.lifetime = s.get('gas_memory_ns',0.)*1.e-9
        if self.lifetime:
            self.rates = np.array([(u,sum(r[6] for r in edges if r[2]==u)) for _,_,u,*_ in edges],float)
        self.adaptive = s.get('gas_adaptive',False)
        self.stark = spectral_window.tables(s.get('gas_stark',[]))
        self.isolation = spectral_window.isolation(s.get('gas_stark',[]))
        self.stark_limits = None
        self.electric = None
        self.independent = s.get('gas_independent',False)
        self.counts = np.full(len(edges),self.nodes,dtype=int)
        self.strides = np.ones(len(edges),dtype=np.int32)
        self.minimum = self.nodes
        self.maximum = s.get('gas_max_nodes',0)
        self.te = s.get('gas_te_K',0.)
        self.local = s.get('gas_local',False)
        if self.local:
            self.params = local_lines.constants(self,original,masses)
            self.grid_ready = False
        self.forget()
        self.restart()

    def forget(self):
        self.previous = self.history = None
        self.slot = 0

    def restart(self):
        self.angular = np.zeros(6)
        self.remaps = 0
        self.bounds = None
        self.memory_steps = 0
        self.expansions = np.zeros(len(self.centres),dtype=int)
        self.clamped = np.zeros_like(self.expansions)
        self.max_ratio = np.zeros(len(self.centres))
        self.violations = np.zeros_like(self.expansions)
        self.line_limited = np.zeros_like(self.expansions)
        self.line_resizes = np.zeros_like(self.expansions)
        self.resizes = self.limited = 0
        self.temperatures = [np.inf,0.]
        self.escaped = np.zeros(len(self.bands))
        self.transfer = np.zeros((len(self.centres),)*2)
        self.heat = np.zeros(len(self.centres))
        self.coherent = np.zeros_like(self.heat)

    def summary(self):
        active = (np.arange(self.nodes)%self.strides[:,None]==0).ravel()
        detector = None
        if self.detector:
            from spectral_uncertainty import evaluate
            detector = evaluate(*self.detector,self.bands[:,0].reshape(len(self.centres),-1),
                                self.escaped.reshape(len(self.centres),-1),self.centre_covariance,self.calibration_derivative,self.calibration_pivot)
        return dict(transfer=self.transfer.tolist(),heat_J=self.heat.tolist(),detector=detector,
                    history_bytes_per_leaf=8*self.directions*int(self.counts.sum()) if self.prd else 0,
                    line_nodes=self.counts.tolist(),line_node_changes=self.line_resizes.tolist(),
                    line_limit_steps=self.line_limited.tolist(),
                    spectrum=np.column_stack((self.bands[:,0],self.escaped))[active].tolist(),
                    nodes=self.nodes,widths_cm=self.widths,centroid_sigma_cm=self.centroid_sigma.tolist(),memory_remaps=self.remaps,
                    node_changes=self.resizes,node_limit_steps=self.limited,
                    isolation=[dict(line=i+1,max_ratio=self.max_ratio[i],violations=int(self.violations[i]))
                               for i in self.isolation],
                    expansions=self.expansions.tolist() if self.adaptive else [],
                    stark_clamped=self.clamped.tolist() if self.stark else [],
                    electron_K=self.temperatures if np.isfinite(self.temperatures[0]) else [],
                    memory_steps=self.memory_steps,local_widths_cm=[] if self.bounds is None else self.bounds.tolist(),
                    directional_escape=self.angular.tolist() if self.doppler or self.local or self.prd else [],
                    coherent_photons=self.coherent.tolist())

    def opacity_scale(self,fields):
        """Conserve integrated opacity when a Gaussian centroid shift is averaged."""
        from scipy.special import voigt_profile
        if self.local:
            sigma,gamma,*_ = local_lines.components(self,fields)
        else:
            sigma,gamma = self.laboratory_widths.T
        variance = self.centroid_sigma**2
        base = np.sqrt(np.maximum(0.,sigma*sigma-variance))
        ratio = voigt_profile(0.,sigma,gamma)/voigt_profile(0.,base,gamma)
        return np.where(variance>0,ratio,1.)

    def solve(self,g,source,opacity,card,progress,velocity=None,upper=None,dt=0.,fields=None):
        L = len(self.centres)
        if self.prd:
            if getattr(self,'geometry',None) is not g.ids or getattr(self,'device',None) is not card:
                self.forget()
            self.geometry,self.device = g.ids,card
            self.vol = g.volume
        self.dt = dt
        self.decor = np.exp(-dt/self.lifetime) if self.lifetime else 1.
        if self.lifetime and self.previous is not None:
            self.memory_steps += 1
        variable = self.doppler or self.local
        dynamic = bool(variable or self.prd)
        if self.local and not self.grid_ready:
            # Freeze the laboratory grid only after including pressure broadening.
            _,_,limits = local_lines.evaluate(self,fields)
            sigma,gamma = limits[:,1],limits[:,3]
            if np.any(4*np.hypot(sigma,gamma)>=self.centres):
                raise ValueError('Уширение выводит спектральное окно за нулевую частоту.')
            window = dict(gas_widths=sigma,gas_gamma=gamma.tolist())
            self.scale,self.bands,self.tables = profiles(window,self.centres,self.nodes)
            self.params[:,6] = self.scale
            self.widths = np.column_stack((sigma,gamma)).tolist()
            self.grid_ready = True
        if self.centroid_sigma.any():
            opacity = opacity*self.opacity_scale(fields)
        if self.adaptive:
            spectral_window.adjust(self,g,card,fields,velocity)
        output = np.zeros(3*g.n*L+L*L+L+6+6*L+len(self.bands))
        values = output[:3*g.n*L].reshape(g.n,3,L)
        received,thermal = values[:,0],values[:,1]
        matrix = output[3*g.n*L:3*g.n*L+L*L].reshape(L,L)
        out = output[-len(self.bands):]
        if self.local and not card:
            self.ratio,self.mix,bounds = local_lines.evaluate(self,fields)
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
            bins = int(self.counts.sum())
            card.spectral_buffer('gas_bands',bins*(2+2*L)*8)
            def pack_bands():
                if bins==len(self.bands):
                    return self.bands
                active = (np.arange(self.nodes)%self.strides[:,None]==0).ravel()
                return self.bands[active]
            coeff = card.resident('gas_bands',self.bands,pack_bands)
            tab = card.resident('gas_shape',self.tables,lambda:self.tables) if dynamic else coeff
            card.upload(src,data,'gas_spectrum')
            launch(card,'gas_zero',output.size,dst)
            v,field = local_lines.device(self,card,g,fields,dst) if self.local else (tab,tab)
            stride = card.resident('line_stride',self.strides,lambda:np.r_[self.strides,photon_memory.prefix(self.counts)]) if self.independent else tab
            if variable:
                launch(card,'gas_norm',6*g.n*L,src,tab,norm,I(L),I(self.nodes),I(int(self.local)),v,field,stride,I(int(self.independent)))
            old = new = norm
            if self.prd:
                old,new = photon_memory.buffers(self,card,g.n)
                launch(card,'gas_zero',g.n*int(self.counts.sum())*self.directions,new)
                if self.previous is not None:
                    rates = card.resident('line_rates',self.rates,lambda:self.rates) if self.lifetime else tab
                    launch(card,'hist_mix',g.n*L,src,old,norm,dst,I(g.n),I(L),photon_memory.layout(self,card),ct.c_double(self.prd),
                           new,rates,I(int(bool(self.lifetime))),ct.c_double(dt),ct.c_double(self.decor))
            rays = g.ids.size//min(g.ids.shape)
            for first in range(0,bins,32):
                if progress:
                    progress()
                launch(card,'gas_spectrum',rays*min(32,bins-first),P(card.static['amr_ids']),
                       P(card.static['amr_cells']),src,coeff,dst,*map(I,g.ids.shape[::-1]),
                       *map(ct.c_double,g.spacing/g.factor),I(g.n),I(L),I(rays),I(self.nodes),I(first),
                       tab,norm,old,new,I(int(variable)),I(int(bool(self.prd))),I(int(self.previous is not None)),ct.c_double(self.angle),
                       I(int(self.local)),v,field,stride,I(int(self.independent)))
            card.read(dst,0,output,'gas_spectrum')
            offset = 3*g.n*L+L*L
            self.coherent += output[offset:offset+L]
            self.angular += output[offset+L:offset+L+6]
            if self.local:
                bounds = output[offset+L+6:offset+L+6+6*L].reshape(L,6)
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
        if self.local:
            if self.bounds is None:
                self.bounds = bounds.copy()
            else:
                self.bounds[:,[0,2]] = np.minimum(self.bounds[:,[0,2]],bounds[:,[0,2]])
                self.bounds[:,[1,3,4,5]] = np.maximum(self.bounds[:,[1,3,4,5]],bounds[:,[1,3,4,5]])
        if self.prd:
            self.previous = True if card else self.history.sum(axis=(2,3))
        if self.centre_shift.any():
            # Transport profiles measure detuning from the sampled radiative
            # centre. CR populations still carry their nominal level energy.
            offset = self.centre_shift*UNIT
            thermal += received*offset
            values[:,2] += source*offset
        self.emission = values[:,2].sum(axis=0)
        thermal -= values[:,2]
        self.transfer += matrix
        self.escaped += out
        self.heat += thermal.sum(axis=0)
        return received,thermal,float(out@self.bands[:,0]*UNIT)
