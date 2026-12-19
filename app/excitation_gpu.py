"""OpenCL 1.2 CR update. One work item per AMR leaf, at most four transitions."""
import numpy as np
from scipy.constants import k

KERNELS = r"""
// Tables store T, U[lines], electron-impact FWHM[lines] in each row.
__kernel void levels(__global const double *src, __global double *dst,
                     double nlev, double nline, double ntab, double dt, double kb, double num, double pauli,
                     __global const double *fd){
    int n=(int)nlev, m=(int)nline, nt=(int)ntab, s=1+2*m, cell=get_global_id(0);
    __global const double *edge=src+2*n, *table=edge+6*m;
    __global const double *in=table+nt*s+cell*(n+4);
    __global double *out=dst+cell*(n+1);
    double ne=in[n], ee=in[n+1], capacity=in[n+2], low=0., high=ee;
    for(int i=0;i<n;i++) high+=in[i]*src[i];
    double a[64], x[8];
    for(int it=0;it<(capacity>0.?44:1);it++){
        double trial=.5*(low+high), t=capacity>0.?fmax(1.,trial/capacity):1.;
        if(num && capacity>0.) t=fmax(1.,fd_temp(fd,(int)num,in[n+3],trial/capacity));
        double common=8.629e-12*ne/sqrt(t);
        int l=0;
        while(l+1<nt && table[(l+1)*s]<=t) l++;
        double f=0.;
        if(l+1<nt) f=fmax(0.,(log(t)-log(table[l*s]))/(log(table[(l+1)*s])-log(table[l*s])));
        for(int i=0;i<n;i++){
            x[i]=in[i];
            for(int j=0;j<n;j++) a[i*8+j]=i==j?1.:0.;
        }
        for(int r=0;r<m;r++){
            __global const double *p=edge+6*r;
            int i=(int)p[0], j=(int)p[1];
            double u=nt?table[l*s+1+r]:p[5];
            if(f>0.) u+=f*(table[(l+1)*s+1+r]-u);
            if(pauli && in[n+3]>0.){
                double mu=reduced_mu(fd+(int)num,(int)num,t/in[n+3]);
                u*=collision_factor(mu,in[n+3]/t,(src[j]-src[i])/(kb*t));
            }
            double up=dt*(common*u/p[2]*exp(-(src[j]-src[i])/(kb*t)));
            double down=dt*(common*u/p[3]+p[4]);
            a[8*i+i]+=up; a[8*j+i]-=up;
            a[8*j+j]+=down; a[8*i+j]-=down;
        }
        if(m==1){
            double total=in[0]+in[1];
            x[1]=(in[1]-total*a[8])/(a[9]-a[8]);
            x[0]=total-x[1];
        }else{
            // I-dt R is a strictly column diagonally dominant M-matrix.
            for(int i=0;i<n;i++){
                for(int j=i+1;j<n;j++){
                    double d=a[8*j+i]/a[8*i+i];
                    for(int b=i+1;b<n;b++) a[8*j+b]-=d*a[8*i+b];
                    x[j]-=d*x[i];
                }
            }
            for(int i=n-1;i>=0;i--){
                for(int j=i+1;j<n;j++) x[i]-=a[8*i+j]*x[j];
                x[i]/=a[8*i+i];
            }
            for(int z=0;z<4;z++){
                double before=0., after=0.;
                for(int i=0;i<n;i++) if(src[n+i]==z){
                    before+=in[i]; after+=x[i];
                }
                for(int i=0;i<n;i++) if(src[n+i]==z) x[i]*=before/fmax(after,1.e-300);
            }
        }
        double cost=0.;
        for(int i=0;i<n;i++) cost+=(x[i]-in[i])*src[i];
        for(int r=0;r<m;r++){
            __global const double *p=edge+6*r;
            int i=(int)p[0], j=(int)p[1];
            cost+=dt*p[4]*x[j]*(src[j]-src[i]);
        }
        if(trial+cost>ee) high=trial; else low=trial;
        out[n]=trial;
    }
    for(int i=0;i<n;i++) out[i]=x[i];
}

// Photon counts are limited by transport. Incoming ions enter the ground state.
__kernel void photons(__global const double *src, __global double *dst, double nlev, double channels){
    int n=(int)nlev, m=(int)channels, cell=get_global_id(0);
    __global const double *in=src+3*m+cell*(n+4+m);
    __global double *out=dst+cell*(n+4);
    for(int i=0;i<n+4;i++) out[i]=in[i];
    for(int r=0;r<m;r++){
        int z=(int)src[3*r], from=(int)src[3*r+1], to=(int)src[3*r+2];
        double count=in[n+4+r];
        if(z>=0){ out[n+z]-=count; out[n+z+1]+=count; }
        if(from>=0) out[from]-=count;
        if(to>=0) out[to]+=count;
    }
}
"""


def solve(gpu, cr, plume, capacity, dt):
    cells, n = cr.values.shape
    from dense_gpu import table
    from dense import FERMI
    logs, _ = table(cr.continuum.fermi)
    tf = FERMI*plume.ne**(2/3) if len(logs) else np.zeros_like(capacity)
    inputs = np.column_stack((cr.values, plume.ne, plume.ee, capacity, tf))
    result = gpu.run('levels', cells, [n, len(cr.edges), len(cr.table), dt, k, len(logs), cr.continuum.quantum.pauli],
                     [cr.energy, [z for z, _ in cr.index], cr.edges, cr.table, inputs],
                     cells*(n+1), gpu.fermi_table(len(logs))).reshape(cells, n+1)
    if np.any(result[:, :n] < 0):
        raise ArithmeticError('Отрицательные населённости OpenCL. Уменьшите шаг кинетики.')
    return result[:, :n].copy(), result[:, n]


def absorb(gpu, cr, plume, events):
    cells, n = cr.values.shape
    targets = [(z, 0., 0.) for z in range(3)]+cr.continuum.excited
    channels = [(z, cr.index.get((z, level), -1), cr.index.get((z+1, 0.), -1))
                for z, level, _ in targets]+[(-1, i, u) for i, u, *_ in cr.photo_edges]
    inputs = np.column_stack((cr.values, plume.pop, events.T))
    result = gpu.run('photons', cells, [n, len(channels)], [channels, inputs],
                     cells*(n+4)).reshape(cells, n+4)
    cr.values, plume.pop = result[:, :n].copy(), result[:, n:].copy()
