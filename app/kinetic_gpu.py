"""OpenCL 1.2 PIC. Persistent particle pairs, signed face transfers, volume currents."""
import ctypes as ct
import numpy as np
from scipy.constants import c,e,m_e,epsilon_0
from particle_gpu import I,P,S,U,check

NAMES = ('pic_clear','pic_bin','pic_push','pic_kick','pic_residual','pic_correct')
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
__kernel void pic_clear(__global double *A){
    __global double *a=A+32*get_global_id(0);
    for(int j=0;j<12;j++)a[j]=0.;
}
__kernel void pic_bin(__global double *D,__global double *A,__global const double *G,int initial,double mi){
    __global double *p=D+16*get_global_id(0);
    for(int t=0;t<2;t++){
        __global double *s=p+8*t;
        if(!s[6])continue;
        __global double *a=A+32*cell_of(G,vload3(0,s));
        accumulate(a+(initial?3:6)+t,p[7]);
        if(!initial){
            double3 v=vload3(1,s);
            accumulate(a+8+t,1.);
            accumulate(a+10+t,.5*(t?mi:ME)*p[7]*dot(v,v));
        }
    }
}
__kernel void pic_push(__global double *D,__global double *A,__global const double *G,
    __global const double *field,__global const double *cfg,int n,uint tick,uint seed,double dt){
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
            if(p[14]&&cell_of(G,vload3(0,p+8))==i&&
                luck(ix,tick,0,seed)<-expm1(-dt*cfg[4]*a[4]/G[14+5*i])){
                p[6]=p[14]=0.;
                accumulate(a+16,1.);
            }else{
                double ion=en>cfg[5]?cfg[3]:0.;
                if(luck(ix,tick,1,seed)<-expm1(-dt*cfg[0]*(cfg[1]+ion)*speed)){
                    double z=2*luck(ix,tick,3,seed)-1,phi=2*PI*luck(ix,tick,4,seed);
                    double r=sqrt(1-z*z);
                    double3 dir=(double3)(r*cos(phi),r*sin(phi),z);
                    if(luck(ix,tick,2,seed)*(cfg[1]+ion)<ion){
                        if(!vacant)accumulate(a+17,1.);
                        else{
                            uint bit=vacant&(-vacant);
                            vacant^=bit;
                            created|=bit;
                            __global double *kid=root+16*n*(31-clz(bit));
                            v=dir*sqrt((en-cfg[5])/ME);
                            vstore3(v,1,p);
                            vstore3(vload3(0,p),0,kid);
                            vstore3(vload3(0,p),0,kid+8);
                            vstore3(-v,1,kid);
                            vstore3((double3)(0.),1,kid+8);
                            kid[7]=p[7];kid[6]=kid[14]=1.;
                            accumulate(a+15,1.);
                        }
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
            if(t&&luck(ix,tick,5,seed)<-expm1(-dt*cfg[0]*cfg[2]*length(v))){
                v=(double3)(0.);accumulate(A+32*i+14,1.);
            }
            double3 E=vload3(2,cfg),B=(double3)(0.,0.,cfg[9]);
            for(int d=0;d<3;d++){
                E[d]+=leaf_sum(field,i,d);
                B[d]+=leaf_sum(field,i,d+3)/LIGHT;
            }
            double q=t?QE:-QE,f=.5*dt*q/(t?cfg[13]:ME);
            double3 u=v+f*E,b=f*B;
            v=u+cross(u+cross(u,b),2*b/(1+dot(b,b)))+f*E;
            if(!(length(v)<=.3*LIGHT)){accumulate(A+18,1.);continue;}
            vstore3(v,1,s);
            for(int d=0;d<3;d++){
                double start=x[d],dx=dt*v[d],value=q*p[7],part=1.;
                x[d]+=dx;
                int j=(x[d]<0.||x[d]>=G[6+d])?-1:cell_of(G,x);
                if(i!=j){
                    double wall=(G[10+5*i+d]+(dx>0.?G[13+5*i]:0.))/G[d];
                    part=clamp((wall-start)/dx,0.,1.);
                    accumulate(A+32*i+12,1.);
                    accumulate(A+32*i+5,-value);
                    if(j>=0){
                        accumulate(A+32*j+5,value);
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
inline double amplitude(__global const double *field,int i){
    double sum=0.;
    for(int d=0;d<6;d++){double v=leaf_sum(field,i,d);sum+=v*v;}
    return sum;
}
__kernel void pic_kick(__global double *A,__global const double *G,
    __global double *field,double h,int second){
    int i=get_global_id(0);
    __global double *a=A+32*i;
    double V=G[14+5*i];
    double start=amplitude(field,i);
    if(second)a[20]+=.5*EP*V*(a[21]-start);
    else a[22]=fmax(a[22],fabs(QE*(a[7]-a[6]-a[4]+a[3])-a[5]));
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
        return np.concatenate((g.factor/g.spacing,np.array(g.ids.shape[::-1]),
            np.array(g.shape[::-1])*g.spacing,[g.n],np.column_stack((g.cells,g.volume)).ravel(),
            g.ids.ravel()))
    return p.gpu.resident('pic_grid',g.cells,pack)


def collect(p,rows):
    p.electrons = rows[:,6].copy()
    p.background = rows[:,7].copy()
    p.charge = e*(p.background-p.electrons)
    p.count,p.ion_count = map(int,rows[:,8:10].sum(axis=0))
    p.ke,p.ki = rows[:,10:12].sum(axis=0)
    p.crossings += int(rows[:,12].sum())
    p.events += rows[:,13:18].sum(axis=0)
    if rows[:,18].any() or not np.isfinite(rows).all():
        raise ValueError('PIC OpenCL: скорость выше 0,3c или неустойчивое поле.')
    p.error = max(p.error,float(rows[:,22].sum()/(e*p.total)))


def refresh(p):
    card = p.gpu
    D,A = (P(card.static[k]) for k in ('pic_pairs','pic_rows'))
    rows = np.zeros((p.grid.n,32))
    card.upload(A,rows.copy(),'pic_bin')
    launch(card,'pic_bin',len(p.data),D,A,geometry(p),I(0),ct.c_double(p.mass))
    card.read(A,0,rows,'pic_bin')
    collect(p,rows)


def advance(wave,card,cloud,h,groups,external):
    g,p = wave.g,wave.pic
    D,A,L = (P(card.static[k]) for k in ('pic_pairs','pic_rows','pic_args'))
    if p.gpu is None:
        if p.data.nbytes>card.static_sizes['pic_pairs']:
            raise ValueError('Превышен резерв макрочастиц PIC.')
        card.upload(D,p.data,'pic_push')
        p.gpu = card
    mesh = card.resident('poisson',wave.faces,wave.faces.pack)
    G = geometry(p)
    d = ct.c_double
    ext = cloud.opt
    cfg = np.r_[p.rates,p.threshold,ext['Ex'],ext['Ey'],ext['Ez'],ext['Bz'],
                float(p.mobile),float(p.slots),float(p.mcc),p.mass]
    rows = np.zeros((g.n,32))
    rows[:,28:31] = external
    a,b,tmp = map(P,card.scratch[:3])
    card.upload(L,cfg,'pic_push')
    card.upload(A,rows.copy(),'pic_clear')
    card.upload(a,np.ascontiguousarray(wave.u),'pic_push')
    passes = p.s.get('gauss_steps',0)
    alpha = .8/np.sum((g.factor/g.spacing)**2)
    for step in range(groups):
        if step%32==0 and cloud.progress:
            cloud.progress()
        if step and step%256==0:
            check(card.cl.clFinish(card.queue),'pic_push')
        launch(card,'pic_clear',g.n,A)
        launch(card,'pic_bin',len(p.data),D,A,G,I(1),d(p.mass))
        launch(card,'pic_push',p.n,D,A,G,a,L,I(p.n),U(p.tick),U(p.seed),d(h))
        launch(card,'pic_bin',len(p.data),D,A,G,I(0),d(p.mass))
        launch(card,'pic_kick',g.n,A,G,a,d(h),I(0))
        launch(card,'leaf_stage',3*g.n,mesh,a,a,tmp,I(g.n),d(h),I(0))
        launch(card,'leaf_stage',3*g.n,mesh,tmp,a,b,I(g.n),d(h),I(1))
        a,b = b,a
        launch(card,'pic_kick',g.n,A,G,a,d(h),I(1))
        for it in range(passes+1):
            if passes or step==groups-1:
                launch(card,'pic_residual',g.n,A,G,mesh,a,I(g.n),I(it==0),I(it==passes))
            if it<passes:
                launch(card,'pic_correct',g.n,A,mesh,a,I(g.n),d(alpha))
        p.tick += 1
    wave.u = np.empty_like(wave.u,order='C')
    card.read(a,0,wave.u,'pic_push')
    card.read(A,0,rows,'pic_push')
    collect(p,rows)
    wave.j = rows[:,:3]/g.volume[:,None]
    wave.work += rows[:,19].sum()
    wave.wave_loss += rows[:,20].sum()
    wave.correction += rows[:,26].sum()
    p.before,p.after = epsilon_0*np.sqrt(g.volume@(rows[:,24:26]**2)/g.volume.sum())
