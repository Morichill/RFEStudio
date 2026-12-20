"""OpenCL 1.2 PIC. Persistent particle pairs, signed face transfers, volume currents."""
import ctypes as ct
import numpy as np
from scipy.constants import c,e,m_e,epsilon_0
from particle_gpu import I,P,S,U,check

NAMES = ('pic_moments','pic_stokes','pic_reconstruct','pic_group','pic_pairs_step','pic_clear','pic_bin','pic_push','pic_kick','pic_residual','pic_correct')
KERNELS = r"""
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
    return i>=(int)cfg[19]?0:((i/2)%((int)cfg[20]/2))%(int)cfg[21];
}
inline double ion_mass(__global const double *cfg,int i){return cfg[22+species_id(cfg,i)];}
inline double pic_vacancy(double3 v,double ef,double kt){
    return 1./(1.+exp(fmin(700.,(ef-.5*ME*dot(v,v))/kt)));
}
__kernel void pic_pairs_step(__global double *D,__global int *lists,__global const double *G,
    __global const double *cfg,__global const double *xs,__global const double *A,
    __global double *stats,uint tick,uint seed,double h,__global const double *fd,int nt){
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
                    s[19]+=released;
                    if(cfg[18])s[12]+=released;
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

__kernel void pic_clear(__global double *A,__global double *stats,__global int *lists,__global double *flux,int n,int nf,__global const double *ext,int first){
    int i=get_global_id(0);
    for(int f=i;f<nf;f+=n)flux[f]=0.;
    lists[2*i]=lists[2*i+1]=-1;
    for(int z=24;z<32;z++)stats[33*i+z]=0.;
    for(int z=8;z<12;z++)stats[33*i+z]=0.;

    __global double *a=A+32*get_global_id(0);
    if(first){
        for(int j=12;j<28;j++)a[j]=0.;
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
__kernel void pic_push(__global double *D,__global double *A,__global const double *G,
    __global const double *field,__global const double *cfg,int n,uint tick,uint seed,double dt,
    __global const double *xs,__global double *stats,__global double *flux){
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
                accumulate(stats+33*i+19,released);
                if(cfg[18])accumulate(stats+33*i+12,released);
                p[6]=p[14]=0.;
                accumulate(a+16,1.);
            }else{
                double ion=section(xs,2,en/QE),excite=section(xs,1,en/QE);
                double reverse=cfg[26]?cfg[26]*cfg[27]*section(xs,1,(en+QE*xs[6])/QE)*(en+QE*xs[6])/fmax(en,1.e-60):0.;
                excite*=1.-cfg[26];
                double total=section(xs,0,en/QE)+excite+ion+reverse;
                if(luck(ix,tick,1,seed)<-expm1(-dt*cfg[0]*total*speed)){
                    double z=2*luck(ix,tick,3,seed)-1,phi=2*PI*luck(ix,tick,4,seed);
                    double r=sqrt(1-z*z);
                    double3 dir=(double3)(r*cos(phi),r*sin(phi),z);
                    double choice=luck(ix,tick,2,seed)*total;
                    if(choice<ion){
                        if(!vacant)accumulate(a+17,1.);
                        else{
                            uint bit=vacant&(-vacant);
                            vacant^=bit;
                            created|=bit;
                            __global double *kid=root+16*n*(31-clz(bit));
                            double available=en-QE*xs[10],sec=.5*available;
                            if(cfg[28])sec=cfg[28]*tan(luck(ix,tick,6,seed)*atan(sec/cfg[28]));
                            accumulate(stats+33*i+17,QE*xs[10]*p[15]);
                            accumulate(stats+33*i+21,sec*p[15]);
                            v=dir*sqrt(2*sec/ME);
                            vstore3(dir*sqrt(2*(available-sec)/ME),1,p);
                            vstore3(vload3(0,p),0,kid);
                            vstore3(vload3(0,p),0,kid+8);
                            vstore3(-v,1,kid);
                            vstore3((double3)(0.),1,kid+8);
                            kid[7]=kid[15]=p[15];kid[6]=kid[14]=1.;
                            accumulate(a+15,1.);
                        }
                    }else if(choice<ion+excite){
                        vstore3(v*sqrt(1-QE*xs[6]/en),1,p);
                        if(cfg[18])accumulate(stats+33*i+12,p[15]*QE*xs[6]);
                        accumulate(stats+33*i+7,1.);
                        accumulate(stats+33*i+18,p[15]*QE*xs[6]);
                    }else if(choice<ion+excite+reverse){
                        vstore3(v*sqrt(1+QE*xs[6]/en),1,p);
                        accumulate(stats+33*i+15,1.);
                        accumulate(stats+33*i+32,p[15]*QE*xs[6]);
                        accumulate(stats+33*i+18,-p[15]*QE*xs[6]);
                    }else{
                        vstore3(speed*dir,1,p);accumulate(a+13,1.);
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
            if(t&&luck(ix,tick,5,seed)<-expm1(-dt*cfg[0]*cfg[2]*length(v))){
                accumulate(stats+33*i+19,.5*mass*p[7]*dot(v,v));
                if(cfg[18])accumulate(stats+33*i+12,.5*mass*p[7]*dot(v,v));
                v=(double3)(0.);accumulate(A+32*i+14,1.);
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
// A segment shared by incident faces always samples the same four fine neighbours.
// adjoint=1 scatters -C^T L E. The forward pass gathers C(cB) and applies Ampere.
__kernel void pic_stokes(__global const double *G,__global double *D,__global double *field,
    __global const double *flux,__global const double *A,double h,int adjoint,int first){
    int f=get_global_id(0);
    __global double *s=D+11*f;
    int a=(int)s[0],b=(int)s[1],d=(int)s[2];
    int4 l=convert_int4(vload4(0,G+10+5*a));
    int4 r=convert_int4(vload4(0,G+10+5*(b<0?a:b)));
    int4 cell=l.w<=r.w?l:r;
    cell[d]=l[d]+(s[3]>0.?l.w:0);
    int3 dims=convert_int3(vload3(1,G));
    double sum=0.;
    for(int turn=0;turn<2;turn++){
        int u=(d+1+turn)%3,v=(d+2-turn)%3;
        for(int side=0;side<2;side++){
            double dl=(1-2*turn)*(1-2*side)*s[3]/(4*G[u]);
            for(int t=0;t<cell.w;t++)for(int corner=0;corner<4;corner++){
                int3 p=cell.xyz;
                p[u]+=t;p[v]+=side*cell.w-(corner>>1);p[d]-=corner&1;
                p=clamp(p,(int3)(0),dims-1);
                int j=(int)G[10+5*(int)G[9]+(p.z*dims.y+p.y)*dims.x+p.x];
                if(adjoint)accumulate(field+18*j+15+u,-h*LIGHT*dl*s[5]*s[6]/G[14+5*j]);
                else sum+=dl*leaf_sum(field,j,3+u);
            }
        }
    }
    if(!adjoint){
        double ext=.5*s[3]*(A[32*a+28+d]+A[32*(b<0?a:b)+28+d]);
        double pred=s[6]+h*LIGHT*sum/s[4],end=pred-(flux[f]/s[4]+h*ext)/EP;
        if(first)s[7]=s[8]=s[9]=s[10]=0.;
        s[10]-=.5*h*s[4]*s[5]*ext*(pred+end);
        s[7]+=h*ext;
        s[8]+=.5*EP*s[4]*s[5]*(end*end-pred*pred);
        s[9]+=.5*EP*s[4]*s[5]*(s[6]*s[6]-pred*pred);
        s[6]=end;
    }
}
__kernel void pic_reconstruct(__global const double *G,__global const double *D,__global double *field,
    __global const double *flux,__global double *A,int before){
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
    double outward=0.;
    for(int j=(int)G[r+i];j<(int)G[r+i+1];j++){
        int edge=(int)G[b+4*j+3],f=abs(edge)-1;
        __global const double *s=D+11*f;
        E[(int)s[2]]+=.5*s[4]*s[3]*s[6];
        outward+=(edge>0?1.:-1.)*flux[f];
    }
    a[22]=fmax(a[22],fabs(QE*(a[7]-a[6]-a[4]+a[3])+outward));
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


def refresh(p):
    card = p.gpu
    D,A = (P(card.static[k]) for k in ('pic_pairs','pic_rows'))
    rows = np.zeros((p.grid.n,32))
    card.upload(A,rows.copy(),'pic_bin')
    X = P(card.static['pic_stats'])
    stats = np.zeros((p.grid.n,33))
    card.upload(X,stats.copy(),'pic_bin')
    launch(card,'pic_bin',len(p.data),D,A,geometry(p),I(0),P(card.static['pic_args']),X)
    card.read(A,0,rows,'pic_bin')
    card.read(X,0,stats,'pic_bin')
    collect(p,rows,stats)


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
        normal = card.resident('pic_normal',fv.faces,lambda:fv.faces)
    else:
        mesh = card.resident('poisson',wave.faces,wave.faces.pack)
    G = geometry(p)
    xs = card.resident('pic_xs',p.xs,lambda:p.xs)
    X,H,F = (P(card.static[k]) for k in ('pic_stats','pic_bins','pic_flux'))
    stats = np.zeros((g.n,33))
    d = ct.c_double
    ext = cloud.opt
    cfg = np.r_[p.rates,p.threshold,ext['Ex'],ext['Ey'],ext['Ez'],ext['Bz'],
                float(p.mobile),float(p.slots),float(p.mcc),p.mass,float(p.s.get('coulomb',False)),
                p.s.get('ln_lambda',8.),float(p.local),p.s.get('z_max',1),float(p.s.get('pic_heat',False)),
                p.n,p.ppc,len(p.labels),np.pad(p.masses,(0,4-len(p.labels))),p.fraction,p.ratio,
                p.opal,float(p.s.get('dense_pairs',False)),1.380649e-23*max(1.,p.s.get('pic_K',300.)),
                float(p.s.get('face_ampere',False)),p.ladder.ravel()]
    rows = np.zeros((g.n,32))
    a,b,tmp = map(P,card.scratch[:3])
    card.upload(L,cfg,'pic_push')
    card.upload(b,np.ascontiguousarray(external),'pic_clear')
    card.upload(a,np.ascontiguousarray(wave.u),'pic_push')
    from dense import eos
    fd = card.fermi_table(p.s.get('dense_pairs',False))
    nt = len(eos()[1]) if p.s.get('dense_pairs') else 0
    passes = p.s.get('gauss_steps',0)
    alpha = .8/np.sum((g.factor/g.spacing)**2)
    for step in range(groups):
        if step%32==0 and cloud.progress:
            cloud.progress()
        if step and step%256==0:
            check(card.cl.clFinish(card.queue),'pic_push')
        launch(card,'pic_clear',g.n,A,X,H,F,I(g.n),I(len(g.a)),b,I(step==0))
        launch(card,'pic_bin',len(p.data),D,A,G,I(1),L,X)
        if p.local or p.s.get('coulomb'):
            launch(card,'pic_group',len(p.data),D,H,G)
            launch(card,'pic_pairs_step',g.n,D,H,G,L,xs,A,X,U(p.tick),U(p.seed),d(h),fd,I(nt))
        launch(card,'pic_push',p.n,D,A,G,a,L,I(p.n),U(p.tick),U(p.seed),d(h),xs,X,F)
        launch(card,'pic_bin',len(p.data),D,A,G,I(0),L,X)
        if fv:
            launch(card,'pic_reconstruct',g.n,G,normal,a,F,A,I(1))
            for adj in (1,0):
                launch(card,'pic_stokes',len(g.a),G,normal,a,F,A,d(h),I(adj),I(step==0))
            launch(card,'pic_reconstruct',g.n,G,normal,a,F,A,I(0))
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
    card.read(A,0,rows,'pic_push')
    card.read(X,0,stats,'pic_bin')
    collect(p,rows,stats)
    card.read(F,0,p.current,'pic_kick')
    p.current /= g.face_area*h
    wave.j = rows[:,:3]/g.volume[:,None]
    wave.work += rows[:,19].sum()
    wave.wave_loss += rows[:,20].sum()
    wave.correction += rows[:,26].sum()
    if fv:
        card.read(normal,0,fv.faces,'pic_stokes')
        fv.external += g.incidence@fv.faces[:,7]
        wave.work += fv.faces[:,8].sum()
        wave.dust_work += fv.faces[:,10].sum()
        wave.wave_loss += fv.faces[:,9].sum()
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
