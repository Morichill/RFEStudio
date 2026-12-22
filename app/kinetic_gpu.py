"""OpenCL 1.2 PIC. Persistent particle pairs, signed face transfers, volume currents."""
import ctypes as ct
import numpy as np
from scipy.constants import c,e,m_e,epsilon_0
from particle_gpu import I,P,S,U,check

from photo_pairs import KERNELS as PHOTO_KERNELS

import dcs

NAMES = ('cr_activity','cr_queue','cr_index','cr_shift','cr_matrix','cr_shape','principal_temperature','cr_rescale','kinetic_stats','stark_eval','stark_bounds','electron_mean','electron_variance','photo_add','hist_expand','photo_count','photo_scan','line_local','line_bounds','pic_photo','pic_bath_init','hist_move','hist_flux','hist_mix','gas_zero','gas_norm','pic_sources','pic_reduce','gas_spectrum','gas_photons','pic_attenuate','pic_moments','pic_stokes','pic_reconstruct','pic_group','pic_pairs_step','pic_clear','pic_bin','pic_push','pic_kick','pic_residual','pic_correct')
KERNELS = PHOTO_KERNELS + dcs.KERNELS + r"""
// Upload only densities, level populations and the neutral velocity moments.
// Collision counters and reservation slots always start at zero after prepare().
__kernel void pic_bath_init(__global const double *packed,__global double *bath,
                            int stride,int levels,int gases){
    int i=get_global_id(0);
    __global const double *q=packed+i*(4+levels+6*gases);
    __global double *b=bath+i*stride;
    for(int l=0;l<stride;l++)b[l]=0.;
    for(int l=0;l<levels+4;l++)b[16+l]=q[l];
    for(int j=0;j<gases;j++){
        int k=stride-48+12*j;
        for(int l=0;l<6;l++)b[k+(l<2?l:l+4)]=q[4+levels+6*j+l];
    }
}

// Only changing counters and reaction terms are needed by the fluid solver.
__kernel void pic_sources(__global const double *bath,__global double *out,
                          int stride,int levels,int lines,int gases){
    int i=get_global_id(0);
    __global const double *q=bath+i*stride;
    __global double *r=out+i*(13+2*lines+6*gases);
    r[0]=q[0];
    for(int k=0;k<12;k++)r[1+k]=q[4+k];
    for(int k=0;k<2*lines;k++)r[13+k]=q[20+2*levels+k];
    for(int j=0;j<gases;j++){
        int k=stride-48+12*j;
        for(int l=0;l<6;l++)r[13+2*lines+6*j+l]=q[k+(l<4?l+2:l+6)];
    }
}
// Retain spatial fields, sum inventory and energy counters on device.
__kernel void pic_reduce(__global const double *rows,__global const double *stats,
                         __global double *out,int n){
    int k=get_global_id(0);
    if(k<65){
        double sum=0.;
        for(int i=0;i<n;i++)sum+=k<32?rows[32*i+k]:stats[33*i+k-32];
        out[k]=sum;
    }
    if(k>=n)return;
    int col[10]={0,1,2,3,4,6,7,24,25,31};
    for(int j=0;j<10;j++)out[65+12*k+j]=rows[32*k+col[j]];
    out[65+12*k+10]=stats[33*k+12];
    out[65+12*k+11]=stats[33*k+13];
}

#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#define QE 1.602176634e-19
#define ME 9.1093837139e-31
#define EP 8.8541878188e-12
#define LIGHT 299792458.
inline void accumulate(volatile __global double *p, double x){
    volatile __global ulong *a=(volatile __global ulong*)p;
    ulong old=atom_cmpxchg(a,0UL,0UL);
    for(;;){
        ulong next=atom_cmpxchg(a,old,as_ulong(as_double(old)+x));
        if(next==old) return;
        old=next;
    }
}
inline double luck(uint id,uint step,uint k,uint seed){
    uint x=id^(seed+step*0x9e3779b9U+k*0x85ebca6bU);
    x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;
    return ((double)x+.5)/4294967296.;
}
// G: inverse finest widths, lattice extents, box size, n, then xyzw bounds and volume.
inline int cell_of(__global const double *G,double3 x){
    int3 shape=convert_int3(vload3(1,G));
    int3 i=clamp(convert_int3(x*vload3(0,G)),(int3)(0),shape-1);
    return (int)G[10+5*(int)G[9]+(i.z*shape.y+i.y)*shape.x+i.x];
}
inline double section(__global const double *xs,int type,double ev){
    int p=4*type,first=(int)xs[p],hi=(int)xs[p+1]-1,lo=0;
    if(type&&ev<=xs[p+2])return 0.;
    if(hi<0)return xs[p+3];
    if(ev<xs[first]||ev>xs[first+2*hi])return 0.;
    while(hi-lo>1){
        int mid=(lo+hi)/2;
        if(xs[first+2*mid]>ev)hi=mid;else lo=mid;
    }
    int a=first+2*lo,b=first+2*hi;
    return xs[a+1]+(ev-xs[a])/(xs[b]-xs[a])*(xs[b+1]-xs[a+1]);
}
inline int edge_base(__global const double *G){
    return 10+5*(int)G[9]+(int)(G[3]*G[4]*G[5]);
}
inline int face_index(__global const double *G,int i,int j,int axis,int sign){
    int r=edge_base(G),b=r+(int)G[9]+1;
    for(int f=(int)G[r+i];f<(int)G[r+i+1];f++){
        int p=b+4*f;
        if((int)G[p]==j&&(int)G[p+1]==axis&&(int)G[p+2]==sign)return (int)G[p+3];
    }
    return 0;
}
__kernel void pic_group(__global const double *D,__global int *lists,__global const double *G){
    int i=get_global_id(0),n=(int)G[9];
    for(int t=0;t<2;t++){
        __global const double *p=D+16*i+8*t;
        if(p[6]){
            int cell=cell_of(G,vload3(0,p));
            lists[2*n+2*i+t]=atomic_xchg(lists+2*cell+t,i);
        }
    }
}
inline int ordered(__global int *lists,int head,int t,int n,uint tick,uint seed){
    // Bottom-up linked-list mergesort. Keep the state in its stable slot.
    __global int *next=lists+2*n+t;
    for(int width=1;head>=0;width*=2){
        int src=head,last=-1,blocks=0;
        while(src>=0){
            blocks++;
            int a=src,b=a,na=0,nb=width;
            while(na<width&&b>=0){b=next[2*b];na++;}
            while(na||(b>=0&&nb)){
                int v;
                if(!na||(b>=0&&nb&&luck(b,tick,8+t,seed)<luck(a,tick,8+t,seed))){
                    v=b;b=next[2*b];nb--;
                }else{v=a;a=next[2*a];na--;}
                if(last<0)head=v;else next[2*last]=v;
                last=v;
            }
            src=b;
        }
        if(last>=0)next[2*last]=-1;
        if(blocks<2)break;
    }
    return head;
}
inline int species_id(__global const double *cfg,int i){
    return i>=(int)cfg[19]?(cfg[56]?(int)cfg[92+i]:0):((i/2)%((int)cfg[20]/2))%(int)cfg[21];
}
inline double ion_mass(__global const double *cfg,int i){return cfg[22+species_id(cfg,i)];}
inline double pic_vacancy(double3 v,double ef,double kt){
    return 1./(1.+exp(fmin(700.,(ef-.5*ME*dot(v,v))/kt)));
}
inline void return_atom(__global double *bath,__global const double *cfg,int cell,
        int j,double weight,double3 ve,double3 vi,double energy){
    int stride=-(int)cfg[57];
    __global double *out=bath+(cell+1)*stride-48+12*species_id(cfg,j);
    double3 impulse=weight*(ME*ve+ion_mass(cfg,j)*vi);
    for(int d=0;d<3;d++)accumulate(out+3+d,impulse[d]);
    accumulate(out+10,energy);
    accumulate(out+11,weight);
}
__kernel void pic_pairs_step(__global double *D,__global int *lists,__global const double *G,
    __global const double *cfg,__global const double *xs,__global const double *A,
    __global double *stats,uint tick,uint seed,double h,__global const double *fd,int nt,__global double *bath){
    int cell=get_global_id(0),n=(int)G[9];
    __global int *next=lists+2*n;
    __global const double *a=A+32*cell;
    __global double *s=stats+33*cell;
    double V=G[14+5*cell];
    int heads[2];
    for(int t=0;t<2;t++)heads[t]=ordered(lists,lists[2*cell+t],t,n,tick,seed);
    for(int mode=0;mode<3;mode++){
        if(!cfg[14]&&mode!=2)continue;
        int l=mode==1,r=mode!=0;
        int i=heads[l],j=mode==2?heads[1]:(i<0?-1:next[2*i+l]);
        while(i>=0&&j>=0){
            __global double *p=D+16*i+8*l,*q=D+16*j+8*r;
            double3 v=vload3(1,p),w=vload3(1,q);
            double wi=D[16*i+15-8*l],wj=D[16*j+15-8*r];
            if(cfg[14]){
                double ma=l?ion_mass(cfg,i):ME,mb=r?ion_mass(cfg,j):ME;
                double density=(mode==0?a[3]:(mode==1?a[27]:fmin(a[3],a[27])))/V;
                double3 u=v-w;
                double speed=length(u),safe=fmax(speed,1.e-12);
                double factor=p[6]*q[6]*QE*QE*(1/ma+1/mb);
                double ln=cfg[15],kt=cfg[30],ef=0.;
                if(cfg[29]){
                    double ne=a[3]/V,mu=ma*mb/(ma+mb),hb=1.0545718176461565e-34;
                    ef=hb*hb*pow(3*PI*PI*ne,2./3.)/(2*ME);
                    double d2=EP*hypot(kt,2*ef/3)/(fmax(ne,1.)*QE*QE);
                    double bmin=fmax(factor/(4*PI*EP*safe*safe),hb/(2*mu*safe));
                    ln=.5*log1p(d2/(bmin*bmin));
                    ef=ef>0.?kt*reduced_mu(fd+nt,nt,kt/ef):-1.e20;
                }
                double variance=density*ln*h*factor*factor/(8*PI*EP*EP*safe*safe*safe);
                double normal=sqrt(-2*log(luck(i,tick,11+mode*8,seed)))*cos(2*PI*luck(i,tick,12+mode*8,seed));
                double delta=sqrt(variance)*normal,phi=2*PI*luck(i,tick,13+mode*8,seed);
                double3 dir=u/fmax(speed,1.e-100);
                double3 ref=fabs(dir.z)<.9?(double3)(0.,0.,1.):(double3)(1.,0.,0.);
                double3 t=cross(dir,ref);t/=fmax(length(t),1.e-100);
                double3 tangent=cos(phi)*t+sin(phi)*cross(dir,t);
                double3 turn=(2*delta/(1+delta*delta))*(speed*tangent-delta*u);
                v+=(mb*wj/(ma*wi+mb*wj))*turn;
                w-=(ma*wi/(ma*wi+mb*wj))*turn;
                if(cfg[29]&&mode!=1&&luck(i,tick,16+mode*8,seed)>=pic_vacancy(v,ef,kt)*(mode?1.:pic_vacancy(w,ef,kt))){
                    s[22]+=1.;v=vload3(1,p);w=vload3(1,q);
                }else{vstore3(v,1,p);vstore3(w,1,q);}
                s[mode]+=1.;if(variance>.1)s[3]+=1.;
            }
            if(mode==2&&cfg[16]){
                int z=(int)q[6];
                double energy=.5*ME*dot(v,v),ni=a[27]/V;
                if(wi>=wj*(1.-1.e-13)&&luck(i,tick,30,seed)<-expm1(-h*cfg[4]*ni)){
                    p[15]=wi-wj>1.e-13*wj?wi-wj:0.;p[6]=p[15]>0.;q[6]-=1.;
                    s[14]+=1.;if(i!=j)s[5]+=1.;
                    double released=wj*(energy+(z==1?.5*ion_mass(cfg,j)*dot(w,w):0.));
                    if(cfg[59]<0&&z==1)return_atom(bath,cfg,cell,j,wj,v,w,released);
                    else{
                        s[19]+=released;
                        if(cfg[18])s[12]+=released;
                    }
                }else if(z<(int)cfg[17]){
                    int pos=32+6*species_id(cfg,j)+2*(z-1);
                    double loss=QE*(cfg[pos]?cfg[pos]:xs[4*(2+z)+2]);
                    double sigma_z=cfg[pos]?(energy>loss?cfg[pos+1]:0.):section(xs,2+z,energy/QE);
                    if(wi*energy>wj*loss&&luck(i,tick,31,seed)<-expm1(-h*ni*sigma_z*sqrt(2*energy/ME))){
                        v*=sqrt((wi*energy-wj*loss)/((wi+wj)*energy));
                        vstore3(v,1,p);p[15]+=wj;q[6]+=1.;
                        s[4]+=1.;s[6]+=wj*loss;
                    }
                }
            }
            i=next[2*(mode==2?i:j)+l];
            j=mode==2?next[2*j+r]:(i<0?-1:next[2*i+l]);
        }
    }
}

__kernel void pic_clear(__global double *A,__global double *stats,__global int *lists,__global double *flux,int n,int nf,__global const double *ext,int first,__global double *bath,int linked){
    int i=get_global_id(0);
    for(int f=i;f<nf;f+=n)flux[f]=0.;
    lists[2*i]=lists[2*i+1]=-1;
    for(int z=24;z<32;z++)stats[33*i+z]=0.;
    for(int z=8;z<12;z++)stats[33*i+z]=0.;

    __global double *a=A+32*get_global_id(0);
    if(first){
        for(int j=12;j<28;j++)a[j]=0.;
        if(!linked)for(int j=0;j<16;j++)bath[16*i+j]=0.;
        for(int j=0;j<33;j++)stats[33*i+j]=0.;
        for(int j=0;j<3;j++)a[28+j]=ext[3*i+j];
    }
    for(int j=0;j<12;j++)a[j]=0.;
    a[27]=a[31]=0.;
}
__kernel void pic_bin(__global double *D,__global double *A,__global const double *G,int initial,__global const double *cfg,__global double *stats){
    __global double *p=D+16*get_global_id(0);
    for(int t=0;t<2;t++){
        __global double *s=p+8*t;
        if(!s[6])continue;
        int i=cell_of(G,vload3(0,s));
        __global double *a=A+32*i;
        double weight=p[15-8*t];
        accumulate(a+(initial?3:6)+t,weight*s[6]);
        if(t)accumulate(a+(initial?27:31),weight);
        if(t&&!initial)accumulate(stats+33*i+7+(int)s[6],1.);
        if(!initial){
            double3 v=vload3(1,s);
            accumulate(a+8+t,1.);
            int id=get_global_id(0);
            double mi=ion_mass(cfg,id);
            if(t){
                int kind=species_id(cfg,id);
                accumulate(stats+33*i+24+kind,weight);
                accumulate(stats+33*i+28+kind,weight*s[6]);
            }
            accumulate(a+10+t,.5*(t?mi:ME)*weight*dot(v,v));
        }
    }
}
inline int reserve_level(volatile __global double *p,double cap,double weight){
    volatile __global ulong *a=(volatile __global ulong*)p;
    ulong old=atom_cmpxchg(a,0UL,0UL);
    for(;;){
        double value=as_double(old)+weight;
        if(value>cap)return 0;
        ulong next=atom_cmpxchg(a,old,as_ulong(value));
        if(next==old)return 1;
        old=next;
    }
}
inline int bath_size(__global const double *cfg){return max(16,-(int)cfg[57]);}
inline int pic_levels(__global const double *cfg){return (int)(cfg[59]<0?-1-cfg[59]:cfg[59]);}
inline int line_count(__global const double *cfg){return (bath_size(cfg)-20-(cfg[59]<0?48:0))/2-pic_levels(cfg);}
inline void recoil(__global double *out,double3 impulse,double energy){
    for(int d=0;d<3;d++)accumulate(out+3+d,impulse[d]);
    if(energy)accumulate(out+10,energy);
}
inline int ion_reserve(__global double *pool,__global double *out,int N,double weight){
    int at=(int)out[0];
    if(!reserve_level(out+2,nextafter(out[1],0.),weight))return 0;
    if(at&&!reserve_level(pool+at+N,pool[at],weight)){
        accumulate(out+2,-weight);
        return 0;
    }
    return 1;
}
inline double density_at(__global const double *cfg,__global const double *pool,int j){
    return cfg[57]<0?pool[16+j]:cfg[61+8*j];
}
inline double4 channels(__global const double *cfg,__global const double *xs,
    __global const double *pool,int j,double en,double V,int finite_mass){
    double relative=finite_mass?en/(1.+ME/cfg[22+j]):en;
    __global const double *b=cfg+60+8*j;
    __global const double *x=xs+(int)b[0];
    double density=density_at(cfg,pool,j);
    if(cfg[57]<0&&line_count(cfg)>0){
        double up=0.,down=0.,scale=1./(V*fmax(en,1.e-60));
        for(int r=0;cfg[58]>=0&&r<line_count(cfg);r++){
            __global const double *q=xs+(int)cfg[58]+7*r;
            if((int)q[0]!=j)continue;
            if(relative>q[3])up+=pool[20+(int)q[1]]*q[4]*scale;
            down+=pool[20+(int)q[2]]*q[5]*scale;
        }
        double ground=cfg[59]<0?pool[(int)pool[bath_size(cfg)-48+12*j]]/V:density;
        return (double4)(ground*section(x,2,en/QE),up,down,density*section(x,0,en/QE));
    }
    double low=density*(1-b[2]),high=density*b[2],ratio=b[3],gap=QE*x[6];
    if(cfg[57]>0&&!j){low=pool[0]/V;high=pool[1]/V;gap=cfg[58];ratio=cfg[59];}
    double rev=high?high*ratio*section(x,1,(en+gap)/QE)*(en+gap)/fmax(en,1.e-60):0.;
    return (double4)(density*section(x,2,en/QE),relative>gap?low*section(x,1,en/QE):0.,rev,density*section(x,0,en/QE));
}
inline double3 heavy_channels(__global const double *cfg,__global const double *pool,int j,int ion,double m,double v2){
    __global const double *b=cfg+60+8*j;
    double mb=cfg[22+j],mu=m*mb/(m+mb);
    return density_at(cfg,pool,j)*(double3)((ion==j||!cfg[56])?b[4]:0.,b[5],.5*mu*v2>b[7]?b[6]:0.);
}

inline double3 sample_atom(__global const double *cfg,__global const double *pool,
        int j,int ix,uint tick,uint seed,int offset){
    __global const double *g=pool+bath_size(cfg)-48+12*j;
    double3 mean=vload3(0,g+6);
    int base=offset+4*j;
    double a=sqrt(-2*log(luck(ix,tick,base,seed))),p=2*PI*luck(ix,tick,base+1,seed);
    double z=sqrt(-2*log(luck(ix,tick,base+2,seed)))*cos(2*PI*luck(ix,tick,base+3,seed));
    return mean+sqrt(fmax(0.,g[9]-dot(mean,mean))/3)*(double3)(a*cos(p),a*sin(p),z);
}
__kernel void pic_push(__global double *D,__global double *A,__global const double *G,
    __global const double *field,__global double *cfg,int n,uint tick,uint seed,double dt,
    __global const double *xs,__global double *stats,__global double *flux,__global double *bath,int moving,double phase_g,int dcs_off,int finite_mass,int ion_recoil,double constant_corr,__global const double *corr_table,int corr_header){
    int ng=max(1,(int)cfg[56]);
    int id=get_global_id(0);
    __global double *root=D+16*id;
    uint vacant=0,created=0;
    for(int l=1;l<(int)cfg[11];l++){
        __global double *kid=root+16*n*l;
        if(!kid[6]&&!kid[14])vacant|=1U<<l;
    }
    for(int l=0;l<(int)cfg[11];l++){
        __global double *p=root+16*n*l;
        int ix=id+l*n;
        if(p[6]&&!(created&(1U<<l))&&cfg[12]){
            int i=cell_of(G,vload3(0,p));
            __global double *a=A+32*i;
            double3 v=vload3(1,p);
            double speed=length(v),en=.5*ME*speed*speed;
            if(!cfg[16]&&p[14]&&cell_of(G,vload3(0,p+8))==i&&
                luck(ix,tick,0,seed)<-expm1(-dt*cfg[4]*a[4]/G[14+5*i])){
                double3 iv=vload3(1,p+8);
                double released=p[15]*en+.5*ion_mass(cfg,ix)*p[7]*dot(iv,iv);
                if(cfg[59]<0)return_atom(bath,cfg,i,ix,p[7],v,iv,released);
                else{
                    accumulate(stats+33*i+19,released);
                    if(cfg[18])accumulate(stats+33*i+12,released);
                }
                p[6]=p[14]=0.;
                accumulate(a+16,1.);
            }else{
                __global double *pool=bath+bath_size(cfg)*i;
                double V=G[14+5*i],total=0.;
                double4 rates[4];
                for(int j=0;j<ng;j++){
                    double3 dv=moving?v-sample_atom(cfg,pool,j,ix,tick,seed,40):v;
                    double rel=length(dv);
                    double4 w=channels(cfg,xs,pool,j,moving?.5*ME*rel*rel:en,V,finite_mass)*(moving?rel:1.);
                    if(ion_recoil&&w.x>0.){
                        double3 u=v-dv,offset=dv-u;
                        double available=.5*ME*(dot(dv,dv)+dot(u,u)-ME/(cfg[22+j]+2*ME)*dot(offset,offset));
                        if(available<=QE*xs[(int)cfg[60+8*j]+10])w.x=0.;
                    }
                    rates[j]=w;total+=w.x+w.y+w.z+w.w;
                }
                if(luck(ix,tick,1,seed)<-expm1(-dt*total*(moving?1.:speed))){
                    int kind=0;
                    double choice=luck(ix,tick,2,seed)*total;
                    for(;kind+1<ng;kind++){
                        double4 w=rates[kind];
                        double size=w.x+w.y+w.z+w.w;
                        if(choice<size)break;
                        choice-=size;
                    }
                    double3 drift=moving?sample_atom(cfg,pool,kind,ix,tick,seed,40):(double3)(0.);
                    if(moving){
                        v-=drift;speed=length(v);en=.5*ME*speed*speed;
                        choice/=speed;rates[kind]/=speed;
                    }
                    double ion=rates[kind].x,excite=rates[kind].y,reverse=rates[kind].z;
                    __global const double *xsec=xs+(int)cfg[60+8*kind];
                    int linked=cfg[57]>0&&!kind;
                    double gap=linked?cfg[58]:QE*xsec[6];
                    int level=choice<ion+excite?0:1,transition=-1;
                    int accepted=1;
                    if(choice>=ion&&choice<ion+excite+reverse){
                        if(cfg[57]<0&&line_count(cfg)>0){
                            linked=1;accepted=0;
                            int N=pic_levels(cfg);
                            double ticket=choice-ion-(level?excite:0.),scale=1./(V*fmax(en,1.e-60));
                            for(int r=0;cfg[58]>=0&&r<line_count(cfg);r++){
                                __global const double *q=xs+(int)cfg[58]+7*r;
                                if((int)q[0]!=kind||(!level&&en<=q[3]*(finite_mass?1.+ME/cfg[22+kind]:1.)))continue;
                                int src=20+(int)q[1+level];
                                ticket-=pool[src]*q[4+level]*scale;
                                if(ticket<0.){
                                    gap=q[3];transition=r;
                                    accepted=reserve_level(pool+src+N,pool[src],p[15]);
                                    if(accepted)accumulate(pool+20+2*N+2*r+level,p[15]);
                                    break;
                                }
                            }
                        }else if(linked)accepted=reserve_level(pool+2+level,pool[level],p[15]);
                    }
                    if(!accepted){
                        accumulate(pool+11,1.);
                    }else{
                    accumulate(pool+4+kind,1.);
                    double z=2*luck(ix,tick,3,seed)-1,phi=2*PI*luck(ix,tick,4,seed);
                    double r=sqrt(1-z*z);
                    double3 dir=(double3)(r*cos(phi),r*sin(phi),z);
                    __global double *out=pool+(cfg[59]<0?bath_size(cfg)-48+12*kind:0);
                    int channel=choice<ion?0:choice<ion+excite?1:choice<ion+excite+reverse?2:3;
                    double mu=2.;
                    if(dcs_off>=0){
                        if(transition>=0)mu=dcs_mu(xs+dcs_off,16+2*transition+level,en/QE,.5*(z+1.));
                        if(mu>1.)mu=dcs_mu(xs+dcs_off,4*kind+channel,en/QE,.5*(z+1.));
                    }
                    if(phase_g!=0.||mu<=1.){
                        double3 axis=v/speed;
                        double3 ref=fabs(axis.z)>.9?(double3)(1,0,0):(double3)(0,0,1);
                        double3 tangent=normalize(cross(axis,ref));
                        double t=(1.-phase_g*phase_g)/(1.+phase_g*z);
                        if(mu>1.)mu=clamp((1.+phase_g*phase_g-t*t)/(2.*phase_g),-1.,1.);
                        dir=mu*axis+sqrt(1.-mu*mu)*(cos(phi)*tangent+sin(phi)*cross(axis,tangent));
                        if(choice>=ion)v=speed*dir;
                    }
                    double3 initial_v=vload3(1,p);
                    int born=0;
                    if(choice<ion){
                        if(!vacant)accumulate(a+17,1.);
                        else if(cfg[59]<0&&!ion_reserve(pool,out,pic_levels(cfg),p[15])){
                            accumulate(pool,1.);accumulate(pool+4+kind,-1.);
                        }
                        else{
                            uint bit=vacant&(-vacant);
                            vacant^=bit;
                            created|=bit;
                            __global double *kid=root+16*n*(31-clz(bit));
                            if(cfg[56])cfg[92+id+n*(31-clz(bit))]=kind;
                            accumulate(pool+12+kind,1.);
                            double available=en-QE*xsec[10];
                            double M=cfg[22+kind];
                            double3 offset=initial_v-2.*drift;
                            if(ion_recoil)available+=.5*ME*(dot(drift,drift)-ME/(M+2*ME)*dot(offset,offset));
                            double sec=.5*available;
                            if(cfg[28])sec=cfg[28]*tan(luck(ix,tick,6,seed)*atan(sec/cfg[28]));
                            accumulate(stats+33*i+17,QE*xsec[10]*p[15]);
                            double3 ion_v=(double3)(0.);
                            if(ion_recoil){
                                double3 center=offset*(ME/(M+2.*ME));
                                double a1=sqrt(2*(available-sec)/ME),a2=sqrt(2*sec/ME);
                                double3 other=-dir;
                                double corr=constant_corr;
                                int lo=corr_header?(int)corr_table[kind]:0;
                                int end=corr_header?(int)corr_table[kind+1]:0;
                                if(lo<end){
                                    int hi=end-1;
                                    __global const double *curve=corr_table+corr_header;
                                    double energy=en/QE;
                                    while(hi-lo>1){
                                        int m=(lo+hi)/2;
                                        if(energy<curve[2*m])hi=m;else lo=m;
                                    }
                                    double a=curve[2*lo],b=curve[2*hi];
                                    corr=mix(curve[2*lo+1],curve[2*hi+1],
                                             clamp((energy-a)/(b-a),0.,1.));
                                }
                                if(corr!=-1.){
                                    double z2=2.*luck(ix,tick,60,seed)-1.,az=2.*PI*luck(ix,tick,61,seed);
                                    double t=1.+corr*z2;
                                    double cosine=clamp((2.*z2+corr*(3.+z2*z2+corr*(2.*z2+corr*(z2*z2-1.))))/(2.*t*t),-1.,1.);
                                    double3 axis=normalize(dir);
                                    double3 ref=fabs(axis.z)>.9?(double3)(1,0,0):(double3)(0,0,1);
                                    double3 tangent=normalize(cross(axis,ref));
                                    other=cosine*axis+sqrt(1.-cosine*cosine)*(cos(az)*tangent+sin(az)*cross(axis,tangent));
                                }
                                double3 pair=a1*dir+a2*other;
                                double scale=sqrt(available/(available+.5*ME*(ME/M)*dot(pair,pair)));
                                vstore3(center+(a1*scale)*dir,1,p);
                                v=-(a2*scale)*other-center;
                                ion_v=drift+center-(ME/M)*scale*pair;
                                sec*=scale*scale;
                            }else{
                                v=dir*sqrt(2*sec/ME);
                                vstore3(dir*sqrt(2*(available-sec)/ME),1,p);
                            }
                            accumulate(stats+33*i+21,sec*p[15]);
                            vstore3(vload3(0,p),0,kid);
                            vstore3(vload3(0,p),0,kid+8);
                            vstore3(drift-v,1,kid);
                            vstore3((double3)(0.),1,kid+8);
                            if(cfg[59]<0){
                                double z1=2*luck(ix,tick,38,seed)-1,angle=2*PI*luck(ix,tick,39,seed);
                                double r1=sqrt(1-z1*z1),mw=cfg[22+kind]*p[15];
                                double3 mean=vload3(0,out+6);
                                double3 vi=mean+sqrt(fmax(0.,out[9]-dot(mean,mean)))*(double3)(r1*cos(angle),r1*sin(angle),z1);
                                if(moving||ion_recoil)vi=drift;
                                vstore3(ion_recoil?ion_v:vi,1,kid+8);
                                recoil(out,-mw*vi,-.5*mw*dot(vi,vi));
                                initial_v+=v-drift;born=1;
                            }
                            kid[7]=kid[15]=p[15];kid[6]=kid[14]=1.;
                            accumulate(a+15,1.);
                        }
                    }else if(choice<ion+excite){
                        vstore3(v*sqrt(1-gap/en),1,p);
                        if(cfg[18]&&!linked)accumulate(stats+33*i+12,p[15]*gap);
                        accumulate(stats+33*i+7,1.);
                        if(!linked)accumulate(stats+33*i+18,p[15]*gap);
                    }else if(choice<ion+excite+reverse){
                        vstore3(v*sqrt(1+gap/en),1,p);
                        accumulate(stats+33*i+15,1.);
                        if(!linked)accumulate(stats+33*i+32,p[15]*gap);
                        if(!linked)accumulate(stats+33*i+18,-p[15]*gap);
                    }else{
                        vstore3(speed*dir,1,p);accumulate(a+13,1.);
                    }
                    if(finite_mass&&channel){
                        double b=1./(1.+ME/cfg[22+kind]);
                        double loss=channel==1?gap:channel==2?-gap:0.;
                        double factor=sqrt(fmax(0.,b*(b*en-loss))/fmax(en-loss,1.e-300));
                        vstore3((1.-b)*(initial_v-drift)+factor*vload3(1,p),1,p);
                    }
                    if(moving&&(born||choice>=ion))vstore3(vload3(1,p)+drift,1,p);
                    if(cfg[59]<0&&!(born&&ion_recoil)){
                        double3 dp=ME*p[15]*(initial_v-vload3(1,p));
                        double heat=finite_mass&&channel?dot(dp,dp)/(2.*cfg[22+kind]*p[15]):0.;
                        recoil(out,dp,heat+dot(dp,drift)+.5*ME*p[15]*born*dot(drift,drift));
                    }
                    }
                }
            }
        }
        for(int t=0;t<=(int)cfg[10];t++){
            __global double *s=p+8*t;
            if(!s[6])continue;
            double3 x=vload3(0,s),v=vload3(1,s);
            int i=cell_of(G,x);
            double mass=t?ion_mass(cfg,ix):ME;
            if(t&&cfg[12]){
                __global double *pool=bath+bath_size(cfg)*i;
                int kind=species_id(cfg,ix);
                double v2=dot(v,v),speed=sqrt(v2),cx=0.,hard=0.;
                for(int j=0;j<ng;j++){
                    double3 dv=moving?v-sample_atom(cfg,pool,j,ix,tick,seed,60):v;
                    double3 w=heavy_channels(cfg,pool,j,kind,mass,dot(dv,dv))*(moving?length(dv):1.);
                    cx+=w.x;hard+=w.y+w.z;
                }
                if(luck(ix,tick,5,seed)<-expm1(-dt*(cx+hard)*(moving?1.:speed))){
                    double3 old_v=v;
                    int recipient=kind;
                    double select=luck(ix,tick,35,seed)*(cx+hard)-cx;
                    if(select<0.){
                        v=moving?sample_atom(cfg,pool,kind,ix,tick,seed,60):(double3)(0.);accumulate(A+32*i+14,1.);
                    }else for(int j=0;j<ng;j++){
                        double3 target=moving?sample_atom(cfg,pool,j,ix,tick,seed,60):(double3)(0.);
                        double rel2=dot(v-target,v-target);
                        double3 w=heavy_channels(cfg,pool,j,kind,mass,rel2)*(moving?sqrt(rel2):1.);
                        if(select<w.y+w.z){
                            recipient=j;
                            int inelastic=select>=w.y;
                            double mb=cfg[22+j],mu=mass*mb/(mass+mb);
                            double loss=inelastic?cfg[67+8*j]:0.;
                            double z=2*luck(ix,tick,36,seed)-1,phi=2*PI*luck(ix,tick,37,seed);
                            double r=sqrt(1-z*z);
                            double3 dir=(double3)(r*cos(phi),r*sin(phi),z);
                            v=(mass*v+mb*(target+sqrt(fmax(0.,rel2-2*loss/mu))*dir))/(mass+mb);
                            accumulate(pool+8+inelastic,1.);
                            accumulate(pool+10,p[7]*loss);
                            break;
                        }
                        select-=w.y+w.z;
                    }
                    double released=.5*mass*p[7]*(v2-dot(v,v));
                    if(cfg[59]<0)recoil(pool+bath_size(cfg)-48+12*recipient,mass*p[7]*(old_v-v),released);
                    else{
                        accumulate(stats+33*i+19,released);
                        if(cfg[18])accumulate(stats+33*i+12,released);
                    }
                }
            }
            double3 E=vload3(2,cfg),B=(double3)(0.,0.,cfg[9]);
            for(int d=0;d<3;d++){
                E[d]+=leaf_sum(field,i,d);
                B[d]+=leaf_sum(field,i,d+3)/LIGHT;
            }
            double q=t?QE*s[6]:-QE,f=.5*dt*q/mass;
            double3 oldv=v,u=v+f*E,b=f*B;
            v=u+cross(u+cross(u,b),2*b/(1+dot(b,b)))+f*E;
            if(!(length(v)<=.3*LIGHT)){accumulate(A+18,1.);continue;}
            double3 dq=.5*dt*q*p[15-8*t]*(oldv+v);
            accumulate(stats+33*i+16,dot(dq,E));
            accumulate(stats+33*i+23,dot(dq,vload3(2,cfg)));
            vstore3(v,1,s);
            for(int d=0;d<3;d++){
                double start=x[d],dx=dt*v[d],value=q*p[15-8*t],part=1.;
                x[d]+=dx;
                int j=(x[d]<0.||x[d]>=G[6+d])?-1:cell_of(G,x);
                if(i!=j){
                    double wall=(G[10+5*i+d]+(dx>0.?G[13+5*i]:0.))/G[d];
                    part=clamp((wall-start)/dx,0.,1.);
                    accumulate(A+32*i+12,1.);
                    int face=face_index(G,i,j,d,dx>0.?1:-1);
                    if(!face)accumulate(A+18,1.);
                    else accumulate(flux+abs(face)-1,face>0?value:-value);
                    if(j<0)accumulate(stats+33*i+20,.5*mass*p[15-8*t]*dot(v,v));
                    if(cfg[18]&&d==2&&x.z<0.)accumulate(stats+33*i+13,.5*mass*p[15-8*t]*dot(v,v));
                    if(j>=0){
                        accumulate(A+32*j+d,(1-part)*value*v[d]);
                    }
                }
                accumulate(A+32*i+d,part*value*v[d]);
                if(j<0){s[6]=0.;break;}
                i=j;
            }
            if(s[6])vstore3(x,0,s);
        }
    }
}
__kernel void pic_moments(__global double *D,__global double *out,int apply,
                            double x,double y,double z,double scale){
    __global double *p=D+16*get_global_id(0);
    if(!p[6])return;
    double m=ME*p[15];
    double3 v=vload3(1,p);
    if(apply){
        double3 mean=(double3)(x,y,z);
        v=mean+scale*(v-mean);
        if(!(length(v)<=.3*LIGHT))accumulate(out+5,1.);
        vstore3(v,1,p);
        accumulate(out+4,.5*m*dot(v,v));
    }else{
        accumulate(out,m);
        for(int d=0;d<3;d++)accumulate(out+1+d,m*v[d]);
    }
}
__kernel void pic_attenuate(__global const double *G,__global double *A,__global double *field,
                            __global const double *sigma,double h){
    int i=get_global_id(0);
    double loss=0.;
    for(int d=0;d<3;d++){
        double old=leaf_sum(field,i,d+3);
        for(int k=0;k<3;k++)field[18*i+6*k+d+3]*=exp(-h*sigma[3*i+k]);
        double next=leaf_sum(field,i,d+3);
        loss+=old*old-next*next;
    }
    A[32*i+26]+=.5*EP*G[14+5*i]*loss;
}
// A segment shared by incident faces always samples the same four fine neighbours.
// adjoint=1 scatters -C^T L E. The forward pass gathers C(cB) and applies Ampere.
__kernel void pic_stokes(__global const double *G,__global double *D,__global double *field,
    __global const double *flux,__global const double *A,double h,int adjoint,int first,int stride){
    int f=get_global_id(0);
    __global double *s=D+stride*f;
    int a=(int)s[0],b=(int)s[1],d=(int)s[2];
    int4 l=convert_int4(vload4(0,G+10+5*a));
    int4 r=convert_int4(vload4(0,G+10+5*(b<0?a:b)));
    int4 cell=l.w<=r.w?l:r;
    cell[d]=l[d]+(s[3]>0.?l.w:0);
    int3 dims=convert_int3(vload3(1,G));
    double sum=0.,firstPart=0.;
    for(int turn=0;turn<2;turn++){
        int u=(d+1+turn)%3,v=(d+2-turn)%3;
        for(int side=0;side<2;side++){
            double dl=(1-2*turn)*(1-2*side)*s[3]/(4*G[u]);
            for(int t=0;t<cell.w;t++)for(int corner=0;corner<4;corner++){
                int3 p=cell.xyz;
                p[u]+=t;p[v]+=side*cell.w-(corner>>1);p[d]-=corner&1;
                p=clamp(p,(int3)(0),dims-1);
                int j=(int)G[10+5*(int)G[9]+(p.z*dims.y+p.y)*dims.x+p.x];
                if(adjoint)accumulate(field+18*j+(stride==15?6*v+3:15)+u,-h*LIGHT*dl*s[5]*s[6]/G[14+5*j]);
                else{double term=dl*leaf_sum(field,j,3+u);sum+=term;if(!turn)firstPart+=term;}
            }
        }
    }
    if(!adjoint){
        double ext=.5*s[3]*(A[32*a+28+d]+A[32*(b<0?a:b)+28+d]);
        double pred=s[6]+h*LIGHT*sum/s[4],delta=(flux[f]/s[4]+h*ext)/EP;
        if(first)s[7]=s[8]=s[9]=s[10]=0.;
        if(stride==15){
            double part=s[11]+h*LIGHT*firstPart/s[4];
            double decayed=part*exp(-h*s[12]);
            double damped=decayed+(pred-part)*exp(-h*s[13]);
            s[11]=decayed-.5*delta;
            if(first)s[14]=0.;
            s[14]+=.5*EP*s[4]*s[5]*(pred*pred-damped*damped);
            s[7]+=EP*(pred-damped);
            pred=damped;
        }
        double end=pred-delta;
        s[10]-=.5*h*s[4]*s[5]*ext*(pred+end);
        s[7]+=h*ext;
        s[8]+=.5*EP*s[4]*s[5]*(end*end-pred*pred);
        s[9]+=.5*EP*s[4]*s[5]*(s[6]*s[6]-pred*pred);
        s[6]=end;
    }
}
__kernel void pic_reconstruct(__global const double *G,__global const double *D,__global double *field,
    __global const double *flux,__global double *A,int before,int stride,int last){
    int i=get_global_id(0);
    int r=edge_base(G),b=r+(int)G[9]+1;
    __global double *a=A+32*i;
    double V=G[14+5*i],mag=0.;
    for(int d=0;d<3;d++){
        double x=leaf_sum(field,i,3+d);
        mag+=x*x;
    }
    if(before){a[21]=mag;return;}
    a[20]+=.5*EP*V*(a[21]-mag);
    double3 E=(double3)(0.);
    double outward=0.,charge=0.,ext=0.,energy=0.,work=0.,dust=0.,vacuum=0.,pml=0.;
    for(int j=(int)G[r+i];j<(int)G[r+i+1];j++){
        int edge=(int)G[b+4*j+3],f=abs(edge)-1;
        __global const double *s=D+stride*f;
        E[(int)s[2]]+=.5*s[4]*s[3]*s[6];
        outward+=(edge>0?1.:-1.)*flux[f];
        if(last){
            double oriented=edge>0?s[4]:-s[4];
            charge+=EP*oriented*s[6];ext-=oriented*s[7];
            if(edge>0){
                energy+=.5*EP*s[4]*s[5]*s[6]*s[6];
                work+=s[8];vacuum+=s[9];dust+=s[10];
                if(stride==15)pml+=s[14];
            }
        }
    }
    a[22]=fmax(a[22],fabs(QE*(a[7]-a[6]-a[4]+a[3])+outward));
    if(last){
        // The initial charge counters are no longer needed after the continuity check.
        a[3]=charge;a[4]=ext;a[5]=energy;a[19]=work;a[20]+=vacuum;a[23]=dust;a[26]+=pml;
    }
    for(int d=0;d<3;d++)for(int k=0;k<3;k++)
        field[18*i+6*k+d]=k==d?0.:.5*E[d]*G[13+5*i]/(V*G[d]);
}

inline double amplitude(__global const double *field,int i){
    double sum=0.;
    for(int d=0;d<6;d++){double v=leaf_sum(field,i,d);sum+=v*v;}
    return sum;
}
__kernel void pic_kick(__global double *A,__global const double *G,
    __global double *field,double h,int second,__global const double *flux){
    int i=get_global_id(0);
    __global double *a=A+32*i;
    double V=G[14+5*i];
    double start=amplitude(field,i);
    if(second)a[20]+=.5*EP*V*(a[21]-start);
    else{
        int r=edge_base(G),b=r+(int)G[9]+1;
        double outward=0.;
        for(int f=(int)G[r+i];f<(int)G[r+i+1];f++){
            int edge=(int)G[b+4*f+3];
            outward+=(edge>0?1.:-1.)*flux[abs(edge)-1];
        }
        a[22]=fmax(a[22],fabs(QE*(a[7]-a[6]-a[4]+a[3])+outward));
    }
    for(int d=0;d<3;d++){
        double kick=-.25*h/EP*(a[d]/V+a[28+d]);
        for(int k=0;k<3;k++)if(k!=d)field[18*i+6*k+d]+=kick;
    }
    a[21]=amplitude(field,i);
    a[19]+=.5*EP*V*(a[21]-start);
}
__kernel void pic_residual(__global double *A,__global const double *G,__global const double *mesh,
        __global const double *field,int n,int first,int last){
    int i=get_global_id(0);
    __global double *a=A+32*i;
    double div=0.;
    for(int d=0;d<3;d++){
        int r=3*i+d;
        for(int f=(int)mesh[r];f<(int)mesh[r+1];f++){
            int p=6*n+1+3*f,b=abs((int)mesh[p])-1;
            div+=mesh[p+1]*mesh[p+2]*leaf_sum(field,b,d)/LIGHT;
        }
    }
    double V=G[14+5*i];
    a[23]=div-QE*(a[7]-a[6])/(EP*V);
    if(first)a[24]=a[23];
    if(last){
        a[25]=a[23];
        a[26]+=.5*EP*V*(amplitude(field,i)-a[21]);
    }
}
__kernel void pic_correct(__global const double *A,__global const double *mesh,__global double *field,int n,double scale){
    int i=get_global_id(0);
    for(int d=0;d<3;d++){
        int r=3*i+d;
        double sum=0.;
        for(int f=(int)mesh[r];f<(int)mesh[r+1];f++){
            int p=6*n+1+3*f,b=abs((int)mesh[p])-1;
            if(b>=0)sum+=mesh[p+1]*mesh[p+2]*A[32*b+23]/LIGHT;
        }
        for(int k=0;k<3;k++)if(k!=d)field[18*i+6*k+d]+=.5*scale*sum;
    }
}
"""



import electron_spectra
import electron_statistics
import cr_device
KERNELS += cr_device.KERNELS + electron_spectra.KERNELS + electron_statistics.KERNELS


def launch(card,name,count,*args):
    fn = card.kernels[name]
    for slot,arg in enumerate(args):
        check(card.cl.clSetKernelArg(fn,slot,ct.sizeof(arg),ct.byref(arg)),name)
    check(card.cl.clEnqueueNDRangeKernel(card.queue,fn,1,None,ct.byref(S(count)),
                                         None,0,None,None),name)


def geometry(p):
    g = p.grid
    def pack():
        mask = ~g.open
        src = np.r_[g.a,g.b[mask]]
        index = 1+np.arange(len(g.a))
        edges = np.column_stack((np.r_[g.b,g.a[mask]],np.r_[g.axis,g.axis[mask]],
                                 np.r_[g.sign,-g.sign[mask]],np.r_[index,-index[mask]]))
        return np.concatenate((g.factor/g.spacing,np.array(g.ids.shape[::-1]),
            np.array(g.shape[::-1])*g.spacing,[g.n],np.column_stack((g.cells,g.volume)).ravel(),
            g.ids.ravel(),np.r_[0,np.bincount(src,minlength=g.n).cumsum()],
            edges[np.argsort(src)].ravel()))
    return p.gpu.resident('pic_grid',g.cells,pack)


def collect(p,rows,stats):
    p.stats += stats[:,:8].sum(axis=0)
    p.ledger[:9] += stats[:,15:24].sum(axis=0)
    p.ledger[9] += stats[:,6].sum()
    p.ledger[10] += stats[:,32].sum()
    p.inventory = stats[:,24:32].sum(axis=0).reshape(2,4).T[:len(p.labels)]
    p.histogram = stats[:,8:12].sum(axis=0).astype(int).tolist()
    p.release += stats[:,12]
    p.wall += stats[:,13]
    p.events[3] += stats[:,14].sum()
    p.ions_n = rows[:,31].copy()
    p.electrons = rows[:,6].copy()
    p.background = rows[:,7].copy()
    p.charge = e*(p.background-p.electrons)
    p.count,p.ion_count = map(int,rows[:,8:10].sum(axis=0))
    p.ke,p.ki = rows[:,10:12].sum(axis=0)
    p.crossings += int(rows[:,12].sum())
    p.events += rows[:,13:18].sum(axis=0)
    if rows[:,18].any() or not np.isfinite(rows).all() or not np.isfinite(stats).all():
        raise ValueError('PIC OpenCL: скорость выше 0,3c или неустойчивое поле.')
    p.error = max(p.error,float(rows[:,22].sum()/(e*p.total)))


def read_moments(card,p,A,X,rows,stats):
    g = p.grid
    tmp = P(card.scratch[2])
    if g.n>1:
        buf = np.empty(65+12*g.n)
        launch(card,'pic_reduce',max(65,g.n),A,X,tmp,I(g.n))
        card.read(tmp,0,buf,'pic_reduce')
        rows[0],stats[0] = buf[:32],buf[32:65]
        local = buf[65:].reshape(-1,12)
        rows[:,[0,1,2,3,4,6,7,24,25,31]] = local[:,:10]
        stats[:,12:14] = local[:,10:]
    else:
        card.read(A,0,rows,'pic_push')
        card.read(X,0,stats,'pic_bin')
    collect(p,rows,stats)


def refresh(p):
    card = p.gpu
    D,A = (P(card.static[k]) for k in ('pic_pairs','pic_rows'))
    rows = np.zeros((p.grid.n,32))
    launch(card,'gas_zero',rows.size,A)
    X = P(card.static['pic_stats'])
    stats = np.zeros((p.grid.n,33))
    launch(card,'gas_zero',stats.size,X)
    launch(card,'pic_bin',len(p.data),D,A,geometry(p),I(0),P(card.static['pic_args']),X)
    read_moments(card,p,A,X,rows,stats)


def batch_size(leaves,pairs,groups,gauss,faces):
    # Bound outstanding work on large meshes. Small windows need only the final read.
    cost = max(1,pairs+leaves*(16+2*gauss)+faces*32)
    target = min(256,max(4,2**20//cost))
    return min(groups,1<<(target.bit_length()-1))


def advance(wave,card,cloud,h,groups,external):
    g,p = wave.g,wave.pic
    D,A,L = (P(card.static[k]) for k in ('pic_pairs','pic_rows','pic_args'))
    if p.gpu is None:
        if p.data.nbytes>card.static_sizes['pic_pairs']:
            raise ValueError('Превышен резерв макрочастиц PIC.')
        card.upload(D,p.data,'pic_push')
        p.gpu = card
    fv = wave.stokes
    if fv:
        stride = I(fv.faces.shape[1])
        if fv.layers:
            sigma = card.resident('pic_sigma',wave.faces,lambda:wave.faces.sigma)
        normal = card.resident('pic_normal',fv.faces,lambda:fv.faces)
    else:
        mesh = card.resident('poisson',wave.faces,wave.faces.pack)
    G = geometry(p)
    xs = card.resident('pic_xs',p.xs,lambda:p.xs)
    table = p.corr_pack
    corr_buffer = card.resident('pic_corr',table,lambda:table) if len(table) else xs
    X,H,F = (P(card.static[k]) for k in ('pic_stats','pic_bins','pic_flux'))
    stats = np.zeros((g.n,33))
    bath = P(card.static['pic_bath'])
    if p.fluids:
        count = len(p.fluids.q) if p.feedback else 0
        levels = len(p.fluids.levels)
        width = 4+levels+6*count
        if g.n*width*8<=card.sizes[2]:
            packet = np.empty((g.n,width))
            packet[:,:4+levels] = p.bath[:,16:20+levels]
            for j in range(count):
                off = 4+levels+6*j
                packet[:,off:off+6] = p.fluids.pool(j)[:,[0,1,6,7,8,9]]
            scratch = P(card.scratch[2])
            card.upload(scratch,packet,'pic_bath_init')
            launch(card,'pic_bath_init',g.n,scratch,bath,I(p.stride),I(levels),I(count))
        else:
            card.upload(bath,p.bath.copy(),'pic_bath')
    elif p.line:
        card.upload(bath,p.bath.copy(),'pic_bath')
    d = ct.c_double
    ext = cloud.opt
    cfg = np.r_[p.rates,p.threshold,ext['Ex'],ext['Ey'],ext['Ez'],ext['Bz'],
                float(p.mobile),float(p.slots),float(p.mcc),p.mass,float(p.s.get('coulomb',False)),
                p.s.get('ln_lambda',8.),float(p.local),p.s.get('z_max',1),float(p.s.get('pic_heat',False)),
                p.n,p.ppc,len(p.labels),np.pad(p.masses,(0,4-len(p.labels))),p.fraction,p.ratio,
                p.opal,float(p.s.get('dense_pairs',False)),1.380649e-23*max(1.,p.s.get('pic_K',300.)),
                float(p.s.get('face_ampere',False)),p.ladder.ravel(),len(p.s.get('neutral_gases',[])),
                p.line,p.gap,p.ratio_cr,p.targets.ravel()]
    if p.fluids:
        cfg[57:60] = -p.stride,len(p.xs)-7*len(p.edges),len(p.fluids.levels)
        if p.s.get('gas_eedf_cr'):
            cfg[58] = -1
        if p.feedback:
            cfg[59] = -1-cfg[59]
    rows = np.zeros((g.n,32))
    a,b,tmp = map(P,card.scratch[:3])
    card.upload(L,cfg,'pic_push')
    card.upload(b,np.ascontiguousarray(external),'pic_clear')
    if fv:
        a = card.resident('pic_live',wave.u,lambda:np.ascontiguousarray(wave.u))
    else:
        card.upload(a,np.ascontiguousarray(wave.u),'pic_push')
    from dense import eos
    fd = card.fermi_table(p.s.get('dense_pairs',False))
    nt = len(eos()[1]) if p.s.get('dense_pairs') else 0
    passes = p.s.get('gauss_steps',0)
    alpha = .8/np.sum((g.factor/g.spacing)**2)
    batch = batch_size(g.n,len(p.data),groups,passes,len(g.a) if fv else 0)
    wave.gpu_batch = batch
    for step in range(groups):
        if step%min(32,batch)==0 and cloud.progress:
            cloud.progress()
        if step and step%batch==0:
            check(card.cl.clFinish(card.queue),'pic_push')
        launch(card,'pic_clear',g.n,A,X,H,F,I(g.n),I(len(g.a)),b,I(step==0),bath,I(p.line or int(bool(p.fluids))))
        launch(card,'pic_bin',len(p.data),D,A,G,I(1),L,X)
        if p.local or p.s.get('coulomb'):
            launch(card,'pic_group',len(p.data),D,H,G)
            launch(card,'pic_pairs_step',g.n,D,H,G,L,xs,A,X,U(p.tick),U(p.seed),d(h),fd,I(nt),bath)
        launch(card,'pic_push',p.n,D,A,G,a,L,I(p.n),U(p.tick),U(p.seed),d(h),xs,X,F,bath,I(p.moving),d(p.s.get('gas_scatter_g',0.)),
               I(len(p.xs)-7*len(p.edges)-p.dcs.size if p.dcs.size else -1),I(bool(p.s.get('gas_finite_mass'))),I(bool(p.s.get('gas_ion_recoil'))),d(p.s.get('gas_ion_cos',-1.)),corr_buffer,I(len(p.corr_tables)+1 if len(table) else 0))
        launch(card,'pic_bin',len(p.data),D,A,G,I(0),L,X)
        if fv:
            launch(card,'pic_reconstruct',g.n,G,normal,a,F,A,I(1),stride,I(0))
            for adj in (1,0):
                launch(card,'pic_stokes',len(g.a),G,normal,a,F,A,d(h),I(adj),I(step==0),stride)
                if adj and fv.layers:
                    launch(card,'pic_attenuate',g.n,G,A,a,sigma,d(h))
            launch(card,'pic_reconstruct',g.n,G,normal,a,F,A,I(0),stride,I(step==groups-1))
            p.tick += 1
            continue
        launch(card,'pic_kick',g.n,A,G,a,d(h),I(0),F)
        launch(card,'leaf_stage',3*g.n,mesh,a,a,tmp,I(g.n),d(h),I(0))
        launch(card,'leaf_stage',3*g.n,mesh,tmp,a,b,I(g.n),d(h),I(1))
        a,b = b,a
        launch(card,'pic_kick',g.n,A,G,a,d(h),I(1),F)
        for it in range(passes+1):
            if passes or step==groups-1:
                launch(card,'pic_residual',g.n,A,G,mesh,a,I(g.n),I(it==0),I(it==passes))
            if it<passes:
                launch(card,'pic_correct',g.n,A,mesh,a,I(g.n),d(alpha))
        p.tick += 1
    wave.u = np.empty_like(wave.u,order='C')
    card.read(a,0,wave.u,'pic_push')
    if fv:
        import weakref
        card.owners['pic_live'] = weakref.ref(wave.u)
    read_moments(card,p,A,X,rows,stats)
    if p.mcc:
        species = len(p.fluids.q) if p.feedback else 0
        edges = len(p.edges)
        width = 13+2*edges+6*species
        if p.fluids and width*g.n*8<=card.sizes[2]:
            nlevels = len(p.fluids.levels)
            packet = np.empty((g.n,width))
            launch(card,'pic_sources',g.n,bath,tmp,I(p.stride),I(nlevels),I(edges),I(species))
            card.read(tmp,0,packet,'pic_sources')
            p.bath[:,0] = packet[:,0]
            p.bath[:,4:16] = packet[:,1:13]
            p.bath[:,20+2*nlevels:20+2*nlevels+2*edges] = packet[:,13:13+2*edges]
            for j in range(species):
                off = 13+2*edges+6*j
                p.fluids.pool(j)[:,[2,3,4,5,10,11]] = packet[:,off:off+6]
        else:
            card.read(bath,0,p.bath,'pic_bath')
    p.pending_current = h
    wave.j = rows[:,:3]/g.volume[:,None]
    wave.work += rows[:,19].sum()
    wave.wave_loss += rows[:,20].sum()
    if not fv:
        wave.correction += rows[:,26].sum()
    if fv:
        fv.flux_charge = rows[:,3].copy()
        fv.external += rows[:,4]
        fv.electric_J = rows[:,5].sum()
        wave.dust_work += rows[:,23].sum()
        wave.pml_J += rows[:,26].sum()
        p.before = p.after = np.sqrt(g.volume@((fv.rho()-p.charge/g.volume)**2)/g.volume.sum())
        return
    p.before,p.after = epsilon_0*np.sqrt(g.volume@(rows[:,24:26]**2)/g.volume.sum())


def electron_moments(p):
    c = p.gpu
    out = np.zeros(6)
    ptr = P(c.scratch[0])
    c.upload(ptr,out.copy(),'pic_moments')
    launch(c,'pic_moments',len(p.data),P(c.static['pic_pairs']),ptr,I(0),*map(ct.c_double,[0.]*4))
    c.read(ptr,0,out,'pic_moments')
    return out[:4]


def rescale(p,mean,factor):
    c = p.gpu
    ptr = P(c.scratch[0])
    out = np.zeros(6)
    c.upload(ptr,out.copy(),'pic_moments')
    launch(c,'pic_moments',len(p.data),P(c.static['pic_pairs']),ptr,I(1),*map(ct.c_double,(*mean,factor)))
    c.read(ptr,0,out,'pic_moments')
    if out[5] or not np.isfinite(out[4]):
        raise ValueError('После проекции PIC скорость выше 0,3c.')
    p.ke = out[4]
