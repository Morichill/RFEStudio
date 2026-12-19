"""OpenCL FP64 for ray sweeps and local charge/energy equations.

Each kernel receives a packed input and a separate output. Dimensions are
passed as doubles by GPU.run, then converted to indices in the kernels.
"""
KERNELS = r"""
__kernel void laser(__global const double *src, __global double *dest,
                    double rays, double wavelength){
    int i=get_global_id(0), nr=(int)rays;
    double flux=src[i], reflected=0.;
    int start=(int)src[nr+i], size=(int)src[2*nr+i];
    for(int j=start;j<start+size;j++){
        __global const double *p=src+3*nr+6*j;
        double n=p[0], k=p[1], width=p[2], free_abs=p[3], sat=p[4], beta=p[5];
        if(j==start){
            reflected=flux*((n-1)*(n-1)+k*k)/((n+1)*(n+1)+k*k);
            flux-=reflected;
        }
        double alpha=(4.*PI/wavelength)*k/(sat>0.?1.+flux/sat:1.)+free_abs;
        double delta=-expm1(-alpha*width);
        double path=alpha>0.?delta/alpha:width;
        double u=beta*path*flux, loss=flux*(delta+u)/(1.+u);
        dest[2*nr+2*j]=loss;
        dest[2*nr+2*j+1]=max(0.,loss-alpha*path*flux*(u>0.?log1p(u)/u:1.));
        flux=max(0.,flux-loss);
    }
    dest[i]=reflected;
    dest[nr+i]=flux;
}

__kernel void shield(__global const double *src, __global double *dest,
                     double rays, double layers, double factor, double nu, double scale){
    int i=get_global_id(0), nr=(int)rays, nz=(int)layers, count=nr*nz;
    double peak=0.;
    for(int z=0;z<nz;z++){
        int j=i+z*nr;
        double a=factor*src[nr+j], real=1.-a, imag=a*nu;
        double mod=hypot(real,imag);
        double n=sqrt(.5*(mod+real)), k=n>0.?imag/(2.*n):sqrt(.5*(mod-real));
        peak=max(peak,((n-1.)*(n-1.)+k*k)/((n+1.)*(n+1.)+k*k));
        dest[2*nr+j]=k*scale*src[nr+2*count+j];
    }
    double flux=src[i]*(1.-peak);
    for(int z=nz-1;z>=0;z--){
        int j=i+z*nr;
        double alpha=dest[2*nr+j], tau=alpha+src[nr+count+j];
        double loss=flux*(-expm1(-tau));
        dest[2*nr+j]=loss;
        dest[2*nr+count+j]=tau>0.?loss*(alpha/tau):0.;
        flux-=loss;
    }
    dest[i]=src[i]*peak;
    dest[nr+i]=flux;
}

__kernel void react(__global const double *src, __global double *dest,
                    double dt, double dz, double exchange, double impact, double recombine,
                    double e, double t1, double t2, double t3, double ntab, double kb, double cold, double pauli,
                    __global const double *fd){
    int id=get_global_id(0);
    __global const double *a=src+id*11;
    dz=a[6];
    __global double *out=dest+id*8;
    double n=a[0]+a[1]+a[2]+a[3], ne=a[1]+2*a[2]+3*a[3];
    if(n<=0.){for(int i=0;i<8;i++)out[i]=0.;return;}
    double ee=a[4], eh=a[5];
    double equil=(ee+eh)*(ne/(ne+n));
    if(ntab && ne>0.){
        double lo=0., hi=ee+eh;
        for(int j=0;j<44;j++){
            equil=.5*(lo+hi);
            if(fd_temp(fd,(int)ntab,a[10],equil/(1.5*kb*ne))>(ee+eh-equil)/(1.5*kb*n))
                hi=equil;
            else lo=equil;
        }
    }
    double delta=(equil-ee)*(-expm1(-dt/exchange));
    ee+=delta;eh-=delta;
    double t=ne>0.?max(ee/(1.5*e*ne),1.e-6):1.e-6;
    if(ntab && ne>0.) t=fmax(1.e-6,fd_temp(fd,(int)ntab,a[10],ee/(1.5*kb*ne))*kb/e);
    double root=sqrt(t), chi[3]={a[7],a[8],a[9]};
    double lower[4]={0.}, upper[4]={0.}, diag[4]={1.,1.,1.,1.}, f[4];
    double potential[4]={0.,t1*e,(t1+t2)*e,(t1+t2+t3)*e};
    if(pauli && ne>0.) impact*=impact_factor(reduced_mu(fd+(int)ntab,(int)ntab,t*e/kb/a[10]));
    double stiff=0.;
    for(int i=0;i<3;i++){
        double up=dt*impact*(ne/dz)*root*exp(-chi[i]/t);
        double down=dt*recombine*(ne/dz)*(i+1)*(i+1)/root;
        if(up+down>1.)stiff=1.;
        lower[i+1]=-up; upper[i]=-down;
        diag[i]+=up;diag[i+1]+=down;
    }
    // Backward Euler birth-death chain. Tridiagonal elimination per cell.
    f[0]=a[0]/n;
    for(int i=1;i<4;i++){
        double factor=lower[i]/diag[i-1];
        diag[i]-=factor*upper[i-1];
        f[i]=a[i]/n-factor*f[i-1];
    }
    f[3]/=diag[3];
    for(int i=2;i>=0;i--)f[i]=(f[i]-upper[i]*f[i+1])/diag[i];
    double sum=0.,cost=0.;
    for(int i=0;i<4;i++){f[i]=max(0.,f[i]);sum+=f[i];}
    for(int i=0;i<4;i++){f[i]=f[i]/sum-a[i]/n;cost+=f[i]*potential[i];}
    cost*=n;
    double initial=0., binding=cost;
    if(cold){
        initial=ground_energy(ne,dz,cold);
        double end=ne+n*(f[1]+2.*f[2]+3.*f[3]);
        cost+=ground_energy(end,dz,cold)-initial;
    }
    double limit=cost>0.?min(1.,.95*ee/cost):1.;
    ne=0.;
    for(int i=0;i<4;i++){
        out[i]=n*(a[i]/n+limit*f[i]);
        ne+=out[i]*i;
    }
    cost=binding*limit;
    if(cold) cost+=ground_energy(ne,dz,cold)-initial;
    ee-=max(cost,0.);
    double release=max(-cost,0.), share=ne/(n+ne);
    ee+=release*share;
    eh+=release*(1.-share);
    if(ne<1.e-20*n){eh+=ee;ee=0.;}
    out[4]=ee; out[5]=eh; out[6]=limit<1.?1.:0.; out[7]=stiff;
}

__kernel void spectrum(__global const double *src, __global double *dest,
                       double layers, double rays, double groups){
    int id=get_global_id(0), nz=(int)layers,nr=(int)rays,nb=(int)groups;
    int b=id/nr, i=id%nr, count=nb*nr*nz;
    double eps=src[12+b], surface=src[12+nb+i], down=0.;
    __global const double *emitted=src+12+nb+nr;
    __global const double *tau=emitted+nr*nb;
    __global const double *source=tau+count;
    int base=b*nz*nr+i;
    for(int z=0;z<nz;z++)dest[base+z*nr]=0.;
    for(int a=0;a<6;a++){
        double flux=0.;
        for(int z=nz-1;z>=0;z--){
            int j=base+z*nr;
            double q=(-expm1(-tau[j]/src[a]))*(flux-source[j]);
            dest[j]+=q*src[6+a];
            flux-=q;
        }
        down+=flux*src[6+a];
    }
    double escape=(1.-surface)*down;
    for(int a=0;a<6;a++){
        double flux=emitted[id]+(1.-eps)*down*surface;
        for(int z=0;z<nz;z++){
            int j=base+z*nr;
            double q=(-expm1(-tau[j]/src[a]))*(flux-source[j]);
            dest[j]+=q*src[6+a];
            flux-=q;
        }
        escape+=flux*src[6+a];
    }
    dest[count+id]=eps*down*surface;
    dest[count+nr*nb+id]=escape;
}
"""
