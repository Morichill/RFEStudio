"""Batched OpenCL implicit population solve and conservative PIC energy update."""
import numpy as np
from scipy.constants import m_e

KERNELS = r"""
// Each thread owns an augmented matrix. I-dt*M is a column diagonally
// dominant M-matrix, so all exact elimination pivots are positive.
inline void backward(__global double *a,__global double *b,__global const double *data,
        __global const double *xs,__global const double *rates,int n,int lines,double dtv){
    int ld=n+1;
    for(int j=0;j<n;j++){
        for(int k=0;k<n;k++)a[j*ld+k]=(j==k);
        a[j*ld+n]=data[j];
    }
    for(int j=0;j<lines;j++){
        __global const double *edge=xs+7*j;
        int l=(int)edge[1],u=(int)edge[2];
        double up=rates[4*j]*dtv,down=rates[4*j+2]*dtv;

        a[l*ld+l]+=up;a[u*ld+l]-=up;
        a[u*ld+u]+=down;a[l*ld+u]-=down;
    }
    for(int j=0;j<n;j++){
        double pivot=a[j*ld+j];
        if(!(pivot>0.)){b[0]=NAN;return;}
        for(int k=j+1;k<n;k++){
            double t=a[k*ld+j]/pivot;
            if(t!=0.)for(int r=j+1;r<=n;r++)a[k*ld+r]-=t*a[j*ld+r];
        }
    }
    for(int j=n-1;j>=0;j--){
        double v=a[j*ld+n];
        for(int k=j+1;k<n;k++)v-=a[j*ld+k]*b[k];
        b[j]=v/a[j*ld+j];
    }
}

// queue = count, pending, compact ids[n], ticks[n], heads[n], next[particles].
__kernel void cr_queue(__global int *queue,__global const double *fields,
        __global const double *stats,int pitch,int n,int initial,double Tmin,int refresh){
    int i=get_global_id(0);
    __global int *left=queue+2+n+i;
    if(refresh)queue[2+2*n+i]=-1;
    double w=fields[5*i];
    int ticks=initial?initial:*left;
    if(w*w<=(1.+1.e-9)*stats[i*pitch]||fields[5*i+4]<=Tmin*w)ticks=0;
    *left=ticks;
    if(ticks)queue[2+atomic_inc(queue)]=i;
}
__kernel void cr_index(__global int *queue,__global const double *D,__global const double *G,int n){
    int i=get_global_id(0);
    __global const double *p=D+16*i;
    if(!p[6])return;
    int cell=cell_of(G,vload3(0,p));
    queue[2+3*n+i]=atomic_xchg(queue+2+2*n+cell,i);
}

__kernel void cr_activity(__global const double *pop,__global const double *stats,
    __global const double *xs,__global double *out,int n,int lines,int gases,int pitch,int off,int actual){
    int cell=get_global_id(0);
    pop+=n*cell;out+=gases*cell;xs+=off;
    stats+=(cell+1)*pitch-4*lines;
    for(int g=0;g<gases;g++)out[g]=0.;
    for(int j=0;j<lines;j++){
        __global const double *q=xs+7*j;
        out[(int)q[0]]+=pop[(int)q[1]]*(actual?stats[4*j]:q[4])
                       +pop[(int)q[2]]*(actual?stats[4*j+2]:q[5]);
    }
}

// Use the same trial energy correction as cr_shape. Each leaf owns its list.
inline double4 cr_predict(__global const double *D,__global const double *xs,
    __global const double *state,__global const double *mid,__global const int *queue,
    __global double *vel,int cells,int cell,int lines,double dt,double mass,double3 u,double weight){
    double3 sum=(double3)(0.);
    double second=0.;
    for(int id=queue[2+2*cells+cell];id>=0;id=queue[2+3*cells+id]){
        __global const double *p=D+16*id;
        double3 v=vload3(1,p),d=v-u;
        double loss=0.;
        for(int j=0;j<lines;j++){
            __global const double *q=xs+7*j;
            double speed=length(v-vload3(0,state+6*(int)q[0]));
            double E=.5*mass*speed*speed;
            loss+=q[3]*speed/fmax(E,1.e-60)*((E>q[3]?q[4]*mid[(int)q[1]]:0.)-q[5]*mid[(int)q[2]]);
        }
        double en=.5*mass*dot(d,d);
        double3 y=en>0.?d*sqrt(fmax(0.,1.-dt*loss/en)):d;
        vstore3(y,id,vel);
        sum+=p[15]*y;second+=p[15]*dot(y,y);
    }
    return (double4)(sum,second)/weight;
}

// The trial loop is local to this leaf. Never commit a rejected solution.
__kernel void cr_matrix(__global double *work,__global double *rows,
        __global const double *input,__global const double *stats,int pitch,
        __global const double *xs,int off,int n,int lines,double eta,double tol,
        __global int *queue,int start,int cells,int levels,int gases,
        __global const double *D,__global const double *state,__global double *trial,double mass,
        __global double *population,__global const double *weights,__global double *compact,
        __global const double *mom,__global double *vel,__global double *hazards,int resident,int selective,double tick,double etol,int components,int individual,double t0,double t1,double t2,double t3){
    int i=get_global_id(0);
    __global double *a=work+i*n*(n+1),*b=rows+i*(3*n+2*lines+3);
    __global double *avg=b+n,*mid=b+2*n,*events=mid+n;
    __global const double *args=input+(resident?4*i:i*(n+4)+n);
    int cell=start<0?(int)args[0]:queue[2+start+i];
    __global const double *data=resident?population+n*cell:input+i*(n+4);
    __global const double *rates=stats+(cell+1)*pitch-4*lines;
    xs+=off;
    int step=start<0?(int)args[2]:queue[2+cells+cell],retries=0;
    uint causes=0;
    for(;;){
        double dtv=args[1]*step,err=0.,need=0.,whole=0.,energy_err=0.;
        double balance[4]={0.,0.,0.,0.};
        backward(a,b,data,xs,rates,n,lines,dtv);
        if(tol>0.||etol>0.){
            if(etol>0.)for(int j=0;j<lines;j++){
                __global const double *q=xs+7*j;
                double direct=q[3]*dtv*(b[(int)q[1]]*rates[4*j]-b[(int)q[2]]*rates[4*j+2]);
                whole+=direct;
                if(components)balance[(int)q[0]]-=direct;
            }
            backward(a,mid,data,xs,rates,n,lines,.5*dtv);
            __global const double *second=rates;
            if(gases){
                __global double *r=trial+4*lines*i;
                double loss=0.;
                for(int j=0;j<lines;j++){
                    __global const double *q=xs+7*j;
                    events[2*j]=mid[(int)q[1]]*rates[4*j]*.5*dtv;
                    events[2*j+1]=mid[(int)q[2]]*rates[4*j+2]*.5*dtv;
                    loss+=q[3]*(events[2*j]-events[2*j+1]);
                    r[4*j]=r[4*j+2]=0.;
                }
                double change=sqrt(fmax(0.,1.-loss/args[3]))-1.;
                double3 u=(double3)(0.),centre=(double3)(0.);
                double norm=-1.;
                if(selective){
                    __global const double *m=mom+5*cell;
                    u=vload3(0,m+1)/m[0];
                    double4 y=cr_predict(D,xs,state+6*cell*gases,mid,queue,vel,cells,cell,
                                         lines,.5*tick*step,mass,u,m[0]);
                    centre=y.xyz;
                    double var=y.w-dot(centre,centre);
                    if(var>1.e-13*y.w)norm=sqrt(m[4]/m[0]/var);
                }
                for(int id=queue[2+2*cells+cell];id>=0;id=queue[2+3*cells+id]){
                    __global const double *p=D+16*id;
                    double3 v=vload3(1,p),offset=(double3)(0.);
                    if(norm>=0.)offset=(1.+change)*((vload3(id,vel)-centre)*norm-(v-u));
                    for(int j=0;j<lines;j++){
                        __global const double *q=xs+7*j,*s=state+6*(cell*gases+(int)q[0]);
                        double speed=length(v-vload3(0,s)+change*(v-vload3(1,s))+offset);
                        double E=.5*mass*speed*speed,flux=p[15]*speed/fmax(E,1.e-60);
                        if(E>q[3])r[4*j]+=flux*q[4];
                        r[4*j+2]+=flux*q[5];
                    }
                }
                second=r;
            }
            backward(a,avg,mid,xs,second,n,lines,.5*dtv);
            if(gases)for(int j=0;j<lines;j++){
                __global const double *q=xs+7*j;
                events[2*j]+=avg[(int)q[1]]*second[4*j]*.5*dtv;
                events[2*j+1]+=avg[(int)q[2]]*second[4*j+2]*.5*dtv;
            }
            double diff=0.,total=0.;
            for(int j=0;j<n;j++)total+=data[j];
            total=fmax(total,1.e-100);
            for(int j=0;j<n;j++){
                double gap=fabs(avg[j]-b[j]);
                diff+=gap;
                if(levels)err=fmax(err,(resident?weights[j]:1.)*gap/fmax(1.e-12*total,fmax(avg[j],b[j])));
                b[j]=avg[j];avg[j]=.5*(mid[j]+b[j]);
            }
            err=fmax(err,diff/total);
        }else for(int j=0;j<n;j++)avg[j]=b[j];
        for(int j=0;j<lines;j++){
            __global const double *q=xs+7*j;
            if(!gases)events[2*j]=avg[(int)q[1]]*rates[4*j]*dtv;
            if(!gases)events[2*j+1]=avg[(int)q[2]]*rates[4*j+2]*dtv;
            double part=(events[2*j]-events[2*j+1])*q[3];
            need+=part;
            if(components)balance[(int)q[0]]+=part;
        }
        double usage=0.;
        if(etol>0.){
            energy_err=fabs(need-whole);
            if(individual){
                double4 limits=(double4)(t0,t1,t2,t3);
                usage=energy_err/args[3]/etol;
                for(int k=0;k<4;k++)usage=fmax(usage,fabs(balance[k])/args[3]/limits[k]);
            }
            if(components)for(int k=0;k<4;k++)energy_err=fmax(energy_err,fabs(balance[k]));
            energy_err/=args[3];
        }
        if(step>1&&((eta>0.&&need>eta*args[3])||(tol>0.&&err>tol)||(individual?usage>1.:energy_err>etol))){
            // Seven base-eight counters, at most five halvings per cell.
            if(eta>0.&&need>eta*args[3])causes+=1u;
            if(tol>0.&&err>tol)causes+=8u;
            if(etol>0.&&fabs(need-whole)/args[3]>etol)causes+=64u;
            if(components&&etol>0.){
                double4 bounds=(double4)(t0,t1,t2,t3);
                for(int k=0;k<4;k++)
                    if(fabs(balance[k])/args[3]>(individual?bounds[k]:etol))causes+=1u<<(9+3*k);
            }
            step/=2;retries++;continue;
        }
        if(start>=0){
            int left=queue[2+cells+cell]-step;
            queue[2+cells+cell]=left;
            if(left)atomic_inc(queue+1);
        }
        if(resident){
            // Commit only after the local retry loop. Transfer event counts,
            // and diagnostics. Integrated hazards are consumed by cr_shape.
            double before=0.,after=0.;
            double factor=need>args[3]?args[3]/need:1.;
            for(int j=0;j<n;j++){
                before+=data[j];after+=b[j];
                if(!isfinite(b[j])||b[j]<0.)err=NAN;
                population[n*cell+j]=factor*b[j]+(1.-factor)*data[j];
            }
            if(fabs(after-before)>1.e-10*before)err=NAN;
            __global double *out=compact+i*(2*lines+4);
            for(int j=0;j<2*lines;j++)out[j]=events[j];
            if(selective)for(int j=0;j<lines;j++){
                int base=2*(cell*lines+j);
                hazards[base]=avg[(int)xs[7*j+1]]*(tick*step*factor);
                hazards[base+1]=avg[(int)xs[7*j+2]]*(tick*step*factor);
            }
            out+=2*lines;
            // Keep the fixed stride. All fields together occupy 30 bits.
            out[0]=step+64*retries+512.*causes;out[1]=usage;out[2]=err;out[3]=energy_err;
            return;
        }
        events[2*lines]=step;events[2*lines+1]=retries;events[2*lines+2]=err;
        return;
    }
}

__kernel void cr_shift(__global double *D,__global const double *G,__global const double *shift){
    __global double *p=D+16*get_global_id(0);
    if(p[6])vstore3(vload3(1,p)+vload3(cell_of(G,vload3(0,p)),shift),1,p);
}
// Propose a per-particle change using transition hazards. Store trial
// peculiar velocities and their weighted moments, never download particles.
__kernel void cr_shape(__global double *D,__global const double *G,
    __global const double *xs,int off,int lines,int gases,__global const double *cell,
    __global double *trial,__global double *sums,__global const double *hazards,double mass,int apply){
    int id=get_global_id(0);
    __global double *p=D+16*id;
    if(!p[6])return;
    int i=cell_of(G,vload3(0,p));
    __global const double *row=cell+i*(7+3*gases);
    if(!row[5])return;
    double3 v=vload3(1,p),u=vload3(0,row),d=v-u;
    __global double *r=sums+4*i;
    if(apply){
        double3 mean=vload3(0,r)/row[3];
        double var=r[3]/row[3]-dot(mean,mean);
        double3 corrected=var>1.e-13*r[3]/row[3]?
            (vload3(id,trial)-mean)*sqrt(row[4]/var):d*row[6+3*gases];
        vstore3(u+corrected,1,p);
        return;
    }
    double loss=0.;
    for(int j=0;j<lines;j++){
        __global const double *q=xs+off+7*j;
        double speed=length(v-vload3((int)q[0],row+6));
        double E=.5*mass*speed*speed;
        int t=2*(i*lines+j);
        loss+=q[3]*speed/fmax(E,1.e-60)*((E>q[3]?q[4]*hazards[t]:0.)-q[5]*hazards[t+1]);
    }
    double en=.5*mass*dot(d,d);
    double3 y=en>0.?d*sqrt(fmax(0.,1.-loss/en)):d;
    vstore3(y,id,trial);
    for(int a=0;a<3;a++)accumulate(r+a,p[15]*y[a]);
    accumulate(r+3,p[15]*dot(y,y));
}
"""


def batch(levels):
    return min(512,max(1,2**20//(levels*(levels+1))))


def reserve(s,leaves,pairs,levels):
    lines = len(s['gas_lines'])
    n = min(leaves,batch(levels))
    buffers = dict(cr_inputs=8*n*(levels+4),cr_matrix=8*n*levels*(levels+1),cr_rhs=8*n*(3*levels+2*lines+3))
    buffers.update(cr_population=8*leaves*levels,cr_amr=8*leaves*levels,cr_weights=8*levels,
                   cr_compact=8*n*(2*lines+4))
    if s.get('gas_amr_wls'):
        buffers['cr_wls'] = 24*leaves*levels
    if s.get('gas_cr_species'):
        buffers['cr_activity'] = 8*leaves*len(s['neutral_gases'])
    buffers['cr_queue'] = 4*(2+3*leaves+(pairs if s.get('gas_cr_mid') else 0))
    if s.get('gas_cr_mid'):
        buffers.update(cr_state=48*leaves*len(s['neutral_gases']),cr_rates=32*n*lines)
    if s.get('gas_cr_selective'):
        buffers.update(cr_shape=8*leaves*(7+3*len(s['neutral_gases'])),cr_hazards=16*leaves*lines,
                       cr_trial=24*pairs,cr_sums=32*leaves)
    return buffers


def queue(p,initial,state):
    from kinetic_gpu import launch,geometry,P,I,ct
    from scipy.constants import k
    card,n = p.gpu,p.grid.n
    q = P(card.static['cr_queue'])
    mid = state is not None
    if 4*(2+3*n+(len(p.data) if mid else 0))>card.static_sizes['cr_queue']:
        raise ValueError('Превышен резерв очереди CR.')
    card.upload(q,np.zeros(2,np.int32),'cr_queue')
    launch(card,'cr_queue',n,q,P(card.static['electron_fields']),P(card.static['kinetic_stats']),
           I(p.cr_pitch),I(n),I(initial),ct.c_double(3*k/m_e*1.e-12),I(mid))
    if mid:
        if state.nbytes>card.static_sizes['cr_state']:
            raise ValueError('Превышен резерв ФРЭЭ.')
        card.upload(P(card.static['cr_state']),state,'cr_queue')
        launch(card,'cr_index',len(p.data),q,P(card.static['pic_pairs']),geometry(p),I(n))
    count = np.empty(1,np.int32)
    card.read(q,0,count,'cr_queue')
    ids = np.empty(count[0],np.int32)
    if ids.size:
        card.read(q,8,ids,'cr_queue')
    return ids


def pending(p):
    from kinetic_gpu import P
    left = np.empty(1,np.int32)
    p.gpu.read(P(p.gpu.static['cr_queue']),4,left,'cr_queue')
    return left[0]


def begin(f,weights):
    from kinetic_gpu import P
    card = f.p.gpu
    uploads = [('cr_weights',weights)]
    if getattr(f,'amr_ready',None) is card:
        f.cr_reuse += 1
    else:
        uploads.append(('cr_population',np.column_stack([q[:,5:] for q in f.q])))
    f.amr_ready = None
    for key,buf in uploads:
        if buf.nbytes>card.static_sizes[key]:
            raise ValueError('Превышен резерв населённостей CR.')
        card.upload(P(card.static[key]),buf,key)


def finish(f):
    from kinetic_gpu import P
    card = f.p.gpu
    pop = np.empty((f.p.grid.n,len(f.levels)))
    card.read(P(card.static['cr_population']),0,pop,'cr_population')
    if not np.isfinite(pop).all() or (pop<0).any():
        raise ArithmeticError('Недопустимые населённости CR на GPU.')
    for q,ids in zip(f.q,f.indices):
        q[:,5:] = pop[:,ids]
    f.cr_syncs += 1


def activity(p,actual):
    from kinetic_gpu import launch,P,I
    card = p.gpu
    n,L,g = len(p.fluids.levels),len(p.edges),len(p.fluids.q)
    out = np.empty((p.grid.n,g))
    if out.nbytes>card.static_sizes['cr_activity']:
        raise ValueError('Превышен резерв отдачи CR.')
    dest = P(card.static['cr_activity'])
    xs = card.resident('pic_xs',p.xs,lambda:p.xs)
    launch(card,'cr_activity',p.grid.n,P(card.static['cr_population']),P(card.static['kinetic_stats']),
           xs,dest,I(n),I(L),I(g),I(p.cr_pitch),I(len(p.xs)-7*L),I(actual))
    card.read(dest,0,out,'cr_activity')
    return out


def solve(p,pop,idx,tick,step,energy,eta,tol,start=-1,levels=False,mid=False,time_tick=0.,etol=0.):
    import ctypes as ct
    from kinetic_gpu import launch,P,I
    card = p.gpu
    resident = pop is None
    selective = resident and p.s.get('gas_cr_selective',False)
    n,L = len(p.fluids.levels) if resident else pop.shape[1],len(p.edges)
    rows = np.column_stack((idx,tick,step,energy))
    if not resident:
        rows = np.column_stack((pop,rows))
    if rows.nbytes>card.static_sizes['cr_inputs'] or 8*len(idx)*(3*n+2*L+3)>card.static_sizes['cr_rhs'] or 8*len(idx)*n*(n+1)>card.static_sizes['cr_matrix']:
        raise ValueError('Превышен резерв матрицы CR.')
    matrix,rhs = (P(card.static[name]) for name in ('cr_matrix','cr_rhs'))
    xs = card.resident('pic_xs',p.xs,lambda:p.xs)
    src = P(card.static['cr_inputs'])
    card.upload(src,rows,'cr_matrix')
    limits = p.s.get('gas_energy_tols',[]) if resident else []
    width = (2*L+4) if resident else 3*n+2*L+3
    if resident and 8*len(idx)*width>card.static_sizes['cr_compact']:
        raise ValueError('Превышен резерв результатов CR.')
    out = np.empty((len(idx),width))
    def buffer(name):
        return P(card.static[name]) if resident else src
    launch(card,'cr_matrix',len(idx),matrix,rhs,src,P(card.static['kinetic_stats']),
           I(p.cr_pitch),xs,I(len(p.xs)-7*L),I(n),I(L),ct.c_double(eta),ct.c_double(tol),
           P(card.static['cr_queue']) if start>=0 else src,I(start),I(p.grid.n if start>=0 else 0),
           I(levels),I(len(p.fluids.q) if mid else 0),P(card.static['pic_pairs']) if mid else src,
           P(card.static['cr_state']) if mid else src,P(card.static['cr_rates']) if mid else src,ct.c_double(m_e),
           buffer('cr_population'),buffer('cr_weights'),buffer('cr_compact'),buffer('electron_fields'),
           buffer('cr_trial') if selective else src,buffer('cr_hazards') if selective else src,
           I(resident),I(selective),ct.c_double(time_tick),ct.c_double(etol),I(bool(getattr(p,'s',{}).get('gas_cr_components'))),
           I(bool(limits)),*map(ct.c_double,(limits+[1.]*4)[:4]))
    if resident:
        card.read(buffer('cr_compact'),0,out,'cr_matrix')
        encoded,usage,err,energy_err = out[:,2*L:].T
        counters,packed = np.divmod(encoded,512.)
        retries,ticks = np.divmod(packed,64.)
        if not np.all((ticks>=1)&(ticks<=32)&(retries<=5)):
            raise ArithmeticError('Недопустимый шаг в очереди CR на GPU.')
        counts = (counters.astype(np.uint32)[None,:] >> np.arange(0,21,3,dtype=np.uint32)[:,None]) & 7
        if np.any(counts>retries):
            raise ArithmeticError('Повреждены счётчики причин дробления CR.')
        meta = np.vstack((ticks,retries,err,energy_err,usage,counts))
        return None,None,out[:,:2*L].reshape(len(idx),L,2),meta
    card.read(rhs,0,out,'cr_matrix')
    return out[:,:n],out[:,n:2*n],out[:,3*n:-3].reshape(len(pop),L,2),out[:,-3:].T


def reshape(p,state):
    from kinetic_gpu import launch,geometry,P,I,ct
    card = p.gpu
    data,trial,sums,D = (P(card.static[name]) for name in ('cr_shape','cr_trial','cr_sums','pic_pairs'))
    if state.nbytes>card.static_sizes['cr_shape']:
        raise ValueError('Превышен резерв кинетики CR.')
    card.upload(data,state,'cr_shape')
    launch(card,'gas_zero',4*p.grid.n,sums)
    L = len(p.edges)
    xs = card.resident('pic_xs',p.xs,lambda:p.xs)
    for apply in (0,1):
        launch(card,'cr_shape',len(p.data),D,geometry(p),xs,I(len(p.xs)-7*L),I(L),
               I(len(p.fluids.q)),data,trial,sums,P(card.static['cr_hazards']),ct.c_double(m_e),I(apply))
