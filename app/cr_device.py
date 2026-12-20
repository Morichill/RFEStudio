"""Batched OpenCL implicit population solve and conservative PIC energy update."""
import numpy as np
from scipy.constants import m_e

KERNELS = r"""
// Each thread owns an augmented matrix. I-dt*M is a column diagonally
// dominant M-matrix, so all exact elimination pivots are positive.
__kernel void cr_weights(__global double *stats,int pitch,int n){
    int i=get_global_id(0);
    stats[n*pitch+i]=stats[i*pitch];
}
__kernel void cr_matrix(__global double *work,__global double *rows,
                        __global const double *input,__global const double *stats,int pitch,
                        __global const double *xs,int off,int n,int lines){
    int i=get_global_id(0),ld=n+1;
    __global double *a=work+i*n*ld,*b=rows+i*(n+2*lines);
    __global const double *data=input+i*(n+2);
    // Last channels are the ordered CR up/down pairs. Raw sums equal W*K.
    __global const double *rates=stats+((int)data[n]+1)*pitch-4*lines;
    for(int j=0;j<n;j++){
        for(int k=0;k<n;k++)a[j*ld+k]=(j==k);
        a[j*ld+n]=data[j];
    }
    for(int j=0;j<lines;j++){
        __global const double *edge=xs+off+7*j;
        int l=(int)edge[1],u=(int)edge[2];
        double up=rates[4*j]*data[n+1],down=rates[4*j+2]*data[n+1];
        b[n+2*j]=up;b[n+2*j+1]=down;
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
    for(int j=0;j<lines;j++){
        __global const double *edge=xs+off+7*j;
        b[n+2*j]*=b[(int)edge[1]];
        b[n+2*j+1]*=b[(int)edge[2]];
    }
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
    buffers = dict(cr_inputs=8*n*(levels+2),cr_matrix=8*n*levels*(levels+1),cr_rhs=8*n*(levels+2*lines))
    if s.get('gas_cr_selective'):
        buffers.update(cr_shape=8*leaves*(7+3*len(s['neutral_gases'])+2*lines),
                       cr_trial=24*pairs,cr_sums=32*leaves)
    return buffers


def solve(p,pop,idx,h_over_volume):
    from kinetic_gpu import launch,P,I
    card = p.gpu
    n,L = pop.shape[1],len(p.edges)
    rows = np.column_stack((pop,idx,h_over_volume))
    if rows.nbytes>card.static_sizes['cr_inputs'] or 8*len(pop)*(n+2*L)>card.static_sizes['cr_rhs'] or 8*len(pop)*n*(n+1)>card.static_sizes['cr_matrix']:
        raise ValueError('Превышен резерв матрицы CR.')
    matrix,rhs = (P(card.static[name]) for name in ('cr_matrix','cr_rhs'))
    xs = card.resident('pic_xs',p.xs,lambda:p.xs)
    src = P(card.static['cr_inputs'])
    card.upload(src,rows,'cr_matrix')
    out = np.empty((len(pop),n+2*L))
    launch(card,'cr_matrix',len(pop),matrix,rhs,src,P(card.static['kinetic_stats']),
           I(p.cr_pitch),xs,I(len(p.xs)-7*L),I(n),I(L))
    card.read(rhs,0,out,'cr_matrix')
    return out[:,:n],out[:,n:].reshape(len(pop),L,2)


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
