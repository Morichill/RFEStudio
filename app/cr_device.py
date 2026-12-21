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

// The trial loop is local to this leaf. Never commit a rejected solution.
__kernel void cr_matrix(__global double *work,__global double *rows,
        __global const double *input,__global const double *stats,int pitch,
        __global const double *xs,int off,int n,int lines,double eta,double tol,
        __global int *queue,int start,int cells,int levels,int gases,
        __global const double *D,__global const double *state,__global double *trial,double mass){
    int i=get_global_id(0);
    __global double *a=work+i*n*(n+1),*b=rows+i*(3*n+2*lines+3);
    __global double *avg=b+n,*mid=b+2*n,*events=mid+n;
    __global const double *data=input+i*(n+4);
    int cell=start<0?(int)data[n]:queue[2+start+i];
    __global const double *rates=stats+(cell+1)*pitch-4*lines;
    xs+=off;
    int step=start<0?(int)data[n+2]:queue[2+cells+cell],retries=0;
    for(;;){
        double dtv=data[n+1]*step,err=0.,need=0.;
        backward(a,b,data,xs,rates,n,lines,dtv);
        if(tol>0.){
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
                double change=sqrt(fmax(0.,1.-loss/data[n+3]))-1.;
                for(int id=queue[2+2*cells+cell];id>=0;id=queue[2+3*cells+id]){
                    __global const double *p=D+16*id;
                    double3 v=vload3(1,p);
                    for(int j=0;j<lines;j++){
                        __global const double *q=xs+7*j,*s=state+6*(cell*gases+(int)q[0]);
                        double speed=length(v-vload3(0,s)+change*(v-vload3(1,s)));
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
                if(levels)err=fmax(err,gap/fmax(1.e-12*total,fmax(avg[j],b[j])));
                b[j]=avg[j];avg[j]=.5*(mid[j]+b[j]);
            }
            err=fmax(err,diff/total);
        }else for(int j=0;j<n;j++)avg[j]=b[j];
        for(int j=0;j<lines;j++){
            __global const double *q=xs+7*j;
            if(!gases)events[2*j]=avg[(int)q[1]]*rates[4*j]*dtv;
            if(!gases)events[2*j+1]=avg[(int)q[2]]*rates[4*j+2]*dtv;
            need+=(events[2*j]-events[2*j+1])*q[3];
        }
        if(step>1&&((eta>0.&&need>eta*data[n+3])||(tol>0.&&err>tol))){
            step/=2;retries++;continue;
        }
        if(start>=0){
            int left=queue[2+cells+cell]-step;
            queue[2+cells+cell]=left;
            if(left)atomic_inc(queue+1);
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
    __global double *trial,__global double *sums,double mass,int apply){
    int id=get_global_id(0);
    __global double *p=D+16*id;
    if(!p[6])return;
    int i=cell_of(G,vload3(0,p));
    __global const double *row=cell+i*(7+3*gases+2*lines);
    if(!row[5])return;
    double3 v=vload3(1,p),u=vload3(0,row),d=v-u;
    __global double *r=sums+4*i;
    if(apply){
        double3 mean=vload3(0,r)/row[3];
        double var=r[3]/row[3]-dot(mean,mean);
        double3 corrected=var>1.e-13*r[3]/row[3]?
            (vload3(id,trial)-mean)*sqrt(row[4]/var):d*row[6+3*gases+2*lines];
        vstore3(u+corrected,1,p);
        return;
    }
    double loss=0.;
    for(int j=0;j<lines;j++){
        __global const double *q=xs+off+7*j;
        double speed=length(v-vload3((int)q[0],row+6));
        double E=.5*mass*speed*speed;
        int t=6+3*gases+2*j;
        loss+=q[3]*speed/fmax(E,1.e-60)*((E>q[3]?q[4]*row[t]:0.)-q[5]*row[t+1]);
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
    buffers['cr_queue'] = 4*(2+3*leaves+(pairs if s.get('gas_cr_mid') else 0))
    if s.get('gas_cr_mid'):
        buffers.update(cr_state=48*leaves*len(s['neutral_gases']),cr_rates=32*n*lines)
    if s.get('gas_cr_selective'):
        buffers.update(cr_shape=8*leaves*(7+3*len(s['neutral_gases'])+2*lines),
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


def solve(p,pop,idx,tick,step,energy,eta,tol,start=-1,levels=False,mid=False):
    import ctypes as ct
    from kinetic_gpu import launch,P,I
    card = p.gpu
    n,L = pop.shape[1],len(p.edges)
    rows = np.column_stack((pop,idx,tick,step,energy))
    if rows.nbytes>card.static_sizes['cr_inputs'] or 8*len(pop)*(3*n+2*L+3)>card.static_sizes['cr_rhs'] or 8*len(pop)*n*(n+1)>card.static_sizes['cr_matrix']:
        raise ValueError('Превышен резерв матрицы CR.')
    matrix,rhs = (P(card.static[name]) for name in ('cr_matrix','cr_rhs'))
    xs = card.resident('pic_xs',p.xs,lambda:p.xs)
    src = P(card.static['cr_inputs'])
    card.upload(src,rows,'cr_matrix')
    out = np.empty((len(pop),3*n+2*L+3))
    launch(card,'cr_matrix',len(pop),matrix,rhs,src,P(card.static['kinetic_stats']),
           I(p.cr_pitch),xs,I(len(p.xs)-7*L),I(n),I(L),ct.c_double(eta),ct.c_double(tol),
           P(card.static['cr_queue']) if start>=0 else src,I(start),I(p.grid.n if start>=0 else 0),
           I(levels),I(len(p.fluids.q) if mid else 0),P(card.static['pic_pairs']) if mid else src,
           P(card.static['cr_state']) if mid else src,P(card.static['cr_rates']) if mid else src,ct.c_double(m_e))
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
               I(len(p.fluids.q)),data,trial,sums,ct.c_double(m_e),I(apply))
