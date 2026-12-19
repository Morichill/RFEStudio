"""OpenCL FP64 zero-point energy, final-state occupations and autoionization."""
KERNELS = r"""
inline double ground_energy(double column, double dz, double coef){
    return coef*column*pow(fmax(0.,column/dz),2./3.);
}
__kernel void sea(__global const double *src, __global double *dst, double coef){
    int i=get_global_id(0);
    dst[i]=ground_energy(src[i],src[i+get_global_size(0)],coef);
}
inline double reduced_mu(__global const double *theta,int n,double v){
    v=fmax(v,1.e-100);
    if(v<theta[0]) return 1./v-PI*PI*v/12.;
    if(v>theta[n-1]) return log(4./(3.*sqrt(PI)))-1.5*log(v);
    int j=bracket(theta,n,v,1);
    return 80.-100.*(j+(v-theta[j])/(theta[j+1]-theta[j]))/(n-1);
}
inline double availability(double x){
    double y=exp(-fabs(x));
    return x>0.?1./(1.+y):y/(1.+y);
}
inline double impact_factor(double mu){
    if(mu < -10.) return 1.-4./3.*exp(mu);
    double a=exp(fmin(350.,mu));
    return 2.*(log1p(a)-a/(1.+a))/a/a;
}
inline double collision_factor(double mu, double ratio, double jump){
    if(mu < -16.) return 1.;
    double diff=fmin(fmax(0.,mu),jump)+log1p(exp(-fabs(mu)))-log1p(exp(-fabs(mu-jump)));
    return diff/((4./(3.*sqrt(PI)))*pow(ratio,1.5)*(-expm1(-jump)));
}
__kernel void vacancy(__global const double *src,__global double *out,
                      double cells, double ntab, double kb, __global const double *fd){
    int id=get_global_id(0), n=(int)cells, m=(int)ntab, i=id%n;
    double tf=src[i], t=src[n+i];
    out[id]=tf>0.?availability(src[2*n+id]/(kb*t)-reduced_mu(fd+m,m,t/tf)):1.;
}
__kernel void resonances(__global const double *src, __global double *dst,
                         double levels, double rows, double ntab, double dt, double kb, double fugacity,
                         __global const double *fd){
    int id=get_global_id(0), n=(int)levels, r=(int)rows, nt=(int)ntab;
    __global const double *spec=src, *in=spec+12*r+(n+6)*id;
    __global double *out=dst+(n+5*r)*id;
    double t=in[n], tf=in[n+1], mu=tf>0. && nt?reduced_mu(fd+nt,nt,t/tf):-1.e20;
    double a[64], x[8], rates[40], total=0.;
    int from[40];
    for(int i=0;i<n;i++){
        x[i]=in[i];total+=x[i];
        for(int j=0;j<n;j++) a[8*i+j]=(i==j)?1.:0.;
    }
    for(int i=0;i<r;i++){
        __global const double *p=spec+12*i;
        int u=(int)p[0], parent=(int)p[1], b=(int)p[2];
        double energy=(fmax(0.,p[6])+in[n+3+(int)p[11]])/(kb*t);
        double f=nt?availability(mu-energy):fugacity*pow(tf/t,1.5)*exp(-energy);
        double dc=dt*p[4]*p[3]*f, ai=dt*p[4]*(nt?availability(energy-mu):1.), ar=dt*p[5];
        a[8*parent+parent]+=dc; a[8*u+parent]-=dc;
        a[8*u+u]+=ai+ar; a[8*parent+u]-=ai; a[8*b+u]-=ar;
        double d=p[7]/(kb*t), common=dt*p[8]*8.629e-12*in[n+2]/sqrt(t);
        if(nt && tf>0.) common*=collision_factor(mu,tf/t,d);
        double up=common*exp(-d)/p[9], down=common/p[10];
        a[8*b+b]+=up; a[8*u+b]-=up;
        a[8*u+u]+=down; a[8*b+u]-=down;
        rates[5*i]=dc; rates[5*i+1]=ai; rates[5*i+2]=ar;
        rates[5*i+3]=up; rates[5*i+4]=down;
        from[5*i]=parent; from[5*i+1]=u; from[5*i+2]=u;
        from[5*i+3]=b; from[5*i+4]=u;
    }
    for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
        double d=a[j*8+i]/a[i*8+i];
        for(int b=i+1;b<n;b++) a[j*8+b]-=d*a[i*8+b];
        x[j]-=d*x[i];
    }
    double sum=0.;
    for(int i=n-1;i>=0;i--){
        for(int j=i+1;j<n;j++) x[i]-=a[i*8+j]*x[j];
        x[i]/=a[i*8+i];
        sum+=x[i];
    }
    for(int i=0;i<n;i++) out[i]=x[i]*(total/fmax(sum,1.e-300));
    for(int i=0;i<5*r;i++) out[n+i]=out[from[i]]*rates[i];
}
"""
