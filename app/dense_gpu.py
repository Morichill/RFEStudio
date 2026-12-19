"""OpenCL 1.2 FP64. Same thermal EOS, charge hazards and ray order as on CPU."""
import numpy as np
from scipy.constants import k, e
import dense


def table(enabled):
    return dense.eos() if enabled else ([], [])


def screen(gas, temperature, model, top, nuclear):
    size = len(gas.ne)
    return gas.gpu.run('screening', size, [{None: 0, 'sp': 1, 'mek': 2, 'ek': 3}[model],
                        dense.COULOMB, e**2/(dense.epsilon_0*k), e, nuclear, k/e],
                       [gas.threshold-top, np.column_stack((gas.ne, gas.pop.sum(axis=1),
                                                           temperature, gas.length, gas.eh))],
                       size*4).reshape(size, 4)


def capture(gas, dt, axes, table, t):
    size = len(t)
    x, y, rates = axes if axes else ([], [], np.zeros((0,)))
    out = gas.gpu.run('capture', size, [len(x), len(y), len(rates), len(table), dt, k/e],
                      [x, y, rates, table, np.column_stack((gas.ne, t, gas.pop, gas.ee))],
                      12*size).reshape(size, 12)
    gas.stiff |= bool(out[:, 11].any())
    gas.pop = out[:, 6:10].copy()
    gas.ee = out[:, 10].copy()
    return out[:, :6].T.reshape(2, 3, size)


KERNELS = r"""
inline int bracket(__global const double *x, int n, double v, int step){
    int lo=0, hi=n-1;
    while(hi-lo>1){
        int mid=(hi+lo)/2;
        if(x[mid*step]>v) hi=mid; else lo=mid;
    }
    return lo;
}
inline double fd_temp(__global const double *tab, int n, double tf, double t){
    if(!n || tf<=0. || t<=0.) return t;
    double u=1.5*t/tf, v=log(u);
    if(v<tab[0]) return tf*(2./PI)*sqrt(u);
    if(v>tab[n-1]) return t+.4*tf;
    int i=bracket(tab,n,v,1);
    return tf*mix(tab[n+i],tab[n+i+1],(v-tab[i])/(tab[i+1]-tab[i]));
}

__kernel void screening(__global const double *src, __global double *dest,
                        double model, double K, double d, double e, double nuclear, double kt){
    int id=get_global_id(0);
    __global const double *p=src+3+5*id;
    __global double *out=dest+4*id;
    double ne=p[0], ni=p[1]/p[3], inv=sqrt(ne*d/fmax(p[2],1.));
    double base=K*inv;
    if(model==1. && ne>0.){
        inv*=sqrt(1.+ne/ni);
        double r=cbrt(4.*PI/3.*ni), x=r/inv;
        double shape=x>1.?x*x*expm1((2./3.)*log1p(1./(x*x*x))):pow(1.+x*x*x,2./3.)-x*x;
        base=1.5*K*r*shape;
    }
    if(model==2. && ne>0.) base=K*cbrt(4.*PI/3.*(ni+ne));
    if(model==3. && ne>0.){
        double r=cbrt(4.*PI/3.*(ni+ne)), t=kt*fmax(p[2],1.);
        base=K*(r<=t/(K*nuclear*nuclear)?sqrt(4.*PI*K*(ni+ne)/t):sqrt(3.)*r/nuclear);
    }
    double budget=p[1]>0.?fmax(0.,.25*p[4]/(p[1]*e)):0.;
    out[3]=base;
    for(int z=0;z<3;z++) out[z]=fmin((z+1)*base,fmin(budget,.5*src[z]));
}

__kernel void capture(__global const double *src, __global double *dest,
                      double nx, double ny, double charges, double rows, double dt, double kt){
    int id=get_global_id(0), n=(int)nx, m=(int)ny, q=(int)charges;
    __global const double *y=src+n, *coeff=y+m, *table=coeff+n*m*q;
    __global const double *p=table+7*(int)rows+7*id;
    __global double *out=dest+12*id;
    double ne=p[0], t=p[1], f=0., g=0.;
    int i=0, j=0;
    if(n){
        double a=log10(fmax(ne,1.e-300))-6., b=log10(t*kt);
        i=bracket(src,n,a,1); j=bracket(y,m,b,1);
        f=clamp((a-src[i])/(src[i+1]-src[i]),0.,1.);
        g=clamp((b-y[j])/(y[j+1]-y[j]),0.,1.);
    }else{
        i=7*bracket(table,(int)rows,t,7);
        f=clamp(log(t/table[i])/log(table[i+7]/table[i]),0.,1.);
    }
    double removed=0., electrons=p[3]+2.*p[4]+3.*p[5];
    out[11]=0.;
    for(int z=0;z<4;z++) out[6+z]=p[z+2];
    for(int z=0;z<3;z++){
        double a=0., b=0.;
        if(!n){
            a=mix(table[i+1+z],table[i+8+z],f);
            b=mix(table[i+4+z],table[i+11+z],f);
        }else if(z<q){
            __global const double *v=coeff+(z*m+j)*n+i;
            a=pow(10.,mix(mix(v[0],v[1],f),mix(v[n],v[n+1],f),g)-6.);
        }
        double hazard=dt*ne*(a+b), count=p[3+z]*(-expm1(-hazard));
        if(hazard>1.) out[11]=1.;
        out[z]=(a+b)>0.?count*(a/(a+b)):0.;
        out[3+z]=(a+b)>0.?count*(b/(a+b)):0.;
        out[6+z]+=count; out[7+z]-=count;
        removed+=count;
    }
    out[10]=p[6]*(electrons>0.?fmax(0.,1.-removed/electrons):1.);
}

__kernel void gas_optics(__global const double *src, __global double *dest,
                         double factor, double nu, double scale){
    int id=get_global_id(0);
    __global const double *p=src+4*id;
    double a=factor*p[0], real=1.-a, imag=a*nu, mod=hypot(real,imag);
    double n=sqrt(.5*(mod+real)), k=n>0.?imag/(2.*n):sqrt(.5*(mod-real));
    dest[id*3]=((n-1.)*(n-1.)+k*k)/((n+1.)*(n+1.)+k*k);
    dest[id*3+1]=k*scale*p[1];
    dest[id*3+2]=k*scale*p[1]+p[2]*(1.-p[3]);
}

__kernel void gas_rays(__global const double *src, __global double *dest,
                       double nr, double nz, double cells, __global const int *ids){
    int i=get_global_id(0), rays=(int)nr;
    __global const double *s=src+rays;
    double peak=0.;
    for(int z=0;z<(int)nz;z++) peak=fmax(peak,s[3*(int)ids[z*rays+i]]);
    double flux=src[i]*(1.-peak);
    dest[i]=src[i]*peak;
    for(int z=0;z<(int)nz;z++){
        int j=z*rays+i, r=3*(int)ids[j];
        double loss=flux*(-expm1(-s[r+1]/s[r+2]));
        dest[2*rays+j]=loss;
        flux-=loss;
    }
    dest[rays+i]=flux;
}
"""
