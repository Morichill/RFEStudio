"""Finite volumes with compression-positive stresses and normal/shear Riemann states."""
import numpy as np
from laser import _num


def validate(cfg, layers):
    if 'shear' not in cfg:
        return
    values = cfg['shear']
    if 'wave3d' not in cfg or not isinstance(values,list) or len(values)!=layers:
        raise ValueError('Нужна скорость поперечной волны каждого слоя.')
    for s,p in zip(values,cfg['wave3d']['speeds']):
        _num(s,'Скорость S, м/с',1,p*.86)


def face(left,right,vl,vr,zl,zr):
    v = (left-right+zl*vl+zr*vr)/(zl+zr)
    return left+zl*(vl-v),v


def cpu(src,rho,cp,cs,dz,d,dt,front,rear,side):
    shape = (side,side,len(dz))
    state = np.zeros((*shape,10))
    mu = rho*cs**2
    lam = rho*cp**2-2*mu
    peak = np.zeros(shape)
    rec = [[0.,0.]]
    for heat in src:
        nxt = state.copy()
        for axis,width in enumerate((d,d,dz)):
            # Memory order y,x,z. Field components x,y,z.
            dim = (1,0,2)[axis]
            for comp in range(3):
                normal = axis==comp
                if not normal and not mu.any():
                    continue
                idx = axis if normal else 6-axis-comp
                p, v = state[...,idx],state[...,6+comp]
                z = rho*(cp if normal else cs)
                pr,vr = face(p,np.roll(p,-1,dim),v,np.roll(v,-1,dim),z,
                             np.roll(z,-1) if axis==2 else z)
                pl,vl = np.roll(pr,1,dim), np.roll(vr,1,dim)
                if axis==2:
                    a,b = (front,rear) if normal else (0.,0.)
                    vr[...,-1] = (p[...,-1]+z[-1]*v[...,-1])/(z[-1]+b)
                    pr[...,-1] = b*vr[...,-1]
                    vl[...,0] = (z[0]*v[...,0]-p[...,0])/(z[0]+a)
                    pl[...,0] = -a*vl[...,0]
                strain = dt*(vr-vl)/width
                nxt[...,6+comp] -= dt*(pr-pl)/(rho*width)
                if normal:
                    nxt[...,:3] -= (lam*strain)[...,None]
                nxt[...,idx] -= (2 if normal else 1)*mu*strain
        nxt[...,:3] += heat[...,None]
        state = nxt
        peak = np.maximum(peak,abs(state[...,2]))
        u = state[side//2,side//2,0]
        z = rho[0]*cp[0]
        rec.append([front*(u[2]-z*u[8])/(z+front),np.linalg.norm(u[6:8])])
    return peak,np.asarray(rec)


def solve(cfg,times,heat,rho,dz,layer,d,report,gpu):
    w, a = cfg['wave3d'], cfg['acoustic']
    cp = np.asarray(w['speeds'])[layer]
    cs = np.asarray(cfg.get('shear',[0.]*len(w['speeds'])))[layer]
    side = cfg['side']
    end = times[-1]+w['echo_ns']*1e-9
    steps = max(1,int(np.ceil(end*np.max(cp*(2/d+1/dz))/.75)))
    if steps>8192:
        raise ValueError('Более 8192 шагов. Сократите запись акустики.')
    dt = end/steps
    front,rear = a['medium']*1e6,w['rear']*1e6
    def source():
        j = 0
        for i in range(steps):
            if i%64==0:
                report(99,'3D · напряжения и скорости')
            q = np.zeros(heat.shape[1:])
            while j<len(heat) and times[j]<(i+1)*dt:
                overlap = min(times[j+1],(i+1)*dt)-max(times[j],i*dt)
                q += heat[j]*(max(0.,overlap)/(times[j+1]-times[j]))
                if times[j+1]>(i+1)*dt:
                    break
                j += 1
            yield q*a['gamma']/(d*d*dz)
    if gpu:
        peak,rec = gpu.waves(source(),np.column_stack((rho,cp,cs,dz)),side,steps,
                             [dt,d,front,rear])
    else:
        peak,rec = cpu(source(),rho,cp,cs,dz,d,dt,front,rear,side)
    if not np.isfinite(peak).all() or not np.isfinite(rec).all():
        raise ArithmeticError('Неустойчивое решение волновой задачи.')
    t = (np.arange(steps+1)*dt+a['range_mm']*1e-3/a['speed'])*1e9
    power = abs(np.fft.rfft(rec[:,0]))**2
    if power.max():
        power /= power.max()
    return dict(wave=np.column_stack((t,rec[:,0])).tolist(), transverse=np.column_stack((t,rec[:,1])).tolist(),
                peak=peak.tolist(),dz_nm=(dz*1e9).tolist(),dx_nm=d*1e9,steps=steps,
                spectrum=np.column_stack((np.fft.rfftfreq(len(t),dt)*1e-6,power)).tolist(),
                peak_Pa=float(abs(rec[:,0]).max()), backend='OpenCL' if gpu else 'CPU')


KERNELS = r"""
__kernel void solid_wave(__global const double *input,__global double *out,
                         int side,int depth,int step,int local_step,
                         double dt,double d,double front,double rear){
    int i=get_global_id(0),n=get_global_size(0),z=i%depth;
    __global const double *m=input+4*z;
    double rho=m[0], cp=m[1], cs=m[2], mu=rho*cs*cs, lam=rho*cp*cp-2.*mu;
    __global const double *state=out+10*n*(step%2);
    __global const double *s=state+10*i;
    __global double *dst=out+10*(n*((step+1)%2)+i);
    double next[10];
    for(int j=0;j<10;j++) next[j]=s[j];
    for(int a=0;a<3;a++){
        int stride=a==0?depth:(a==1?side*depth:1);
        int len=a==2?depth:side, pos=(i/stride)%len;
        double h=a==2?m[3]:d;
        for(int b=0;b<3;b++){
            int normal=a==b, idx=normal?a:6-a-b;
            if(!normal && cs==0.) continue;
            double imp=rho*(normal?cp:cs),dp=0.,dv=0.;
            for(int dir=-1;dir<=1;dir+=2){
                int end=pos+dir<0 || pos+dir>=len;
                double v,p;
                if(end && a==2){
                    double load=normal?(dir>0?rear:front):0.;
                    v=(imp*s[6+b]+dir*s[idx])/(imp+load);
                    p=dir*load*v;
                }else{
                    int k=i+dir*stride*(end?1-len:1);
                    __global const double *q=state+10*k;
                    __global const double *mat=input+4*(k%depth);
                    double other=mat[0]*mat[normal?1:2];
                    v=(dir*(s[idx]-q[idx])+imp*s[6+b]+other*q[6+b])/(imp+other);
                    p=s[idx]+dir*imp*(s[6+b]-v);
                }
                dp+=dir*p; dv+=dir*v;
            }
            double strain=dt*dv/h;
            next[6+b]-=dt*dp/(rho*h);
            if(normal)for(int j=0;j<3;j++)next[j]-=lam*strain;
            next[idx]-=(normal?2.:1.)*mu*strain;
        }
    }
    for(int j=0;j<3;j++)next[j]+=input[4*depth+local_step*n+i];
    next[9]=fmax(next[9],fabs(next[2]));
    for(int j=0;j<10;j++) dst[j]=next[j];
    if(i==((side/2)*side+side/2)*depth){
        out[20*n+2*step]=front*(next[2]-rho*cp*next[8])/(rho*cp+front);
        out[20*n+2*step+1]=hypot(next[6],next[7]);
    }
}
"""
