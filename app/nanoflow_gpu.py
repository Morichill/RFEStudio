"""Particle growth, charging, Brownian mobility and subface transport, FP64."""
KERNELS = r"""
__kernel void nano_growth(__global const double *in, __global double *out,
    double dt, double atom, double rho, double tb, double latent, double sigma,
    double alpha, double mu, double stick, double charging,
    double ex, double ey, double ez, double bz, int offset, int coupled) {
    int i=get_global_id(0);
    __global const double *s=in+(coupled?19:15)*i;
    ex=s[12]; ey=s[13]; ez=s[14];
    __global double *y=out+4*i;
    const double kb=1.380649e-23, qe=1.602176634e-19, em=9.1093837139e-31, eps=8.8541878188e-12;
    double vol=s[0], temp=s[2], ne=s[3], te=s[4], mass=s[5], count=s[6];
    double kt=kb*temp, v=atom/rho;
    double sat=101325.*exp(clamp(latent*atom/kb*(1./tb-1./temp),-600.,100.));
    double p=s[1]*kt/(vol*atom), ls=log(fmax(1.,p/sat));
    double rc=2.*sigma*v/(kt*fmax(1.e-15,ls));
    double j=alpha*v*(p/kt)*(p/kt)*sqrt(2.*sigma/(PI*atom))*exp(-4.*PI*sigma*rc*rc/(3.*kt));
    double births=ls>0. ? j*vol*dt : 0.;
    double r=count>0. ? cbrt(mass/count*3./(4.*PI*rho)) : 0.;
    double dr=dt*alpha*fmax(0.,p-sat)*sqrt(atom/(2.*PI*kt))/rho;
    double demand=4.*PI*rho/3.*(births*fmax(rc*rc*rc,3.*v/(4.*PI))+count*dr*(3.*r*r+3.*r*dr+dr*dr));
    double gain=fmin(demand,fmax(0.,(p-sat)*vol*atom/kt));
    gain=fmin(.99*s[1],gain);
    if(gain<=1.e-80) gain=0.;
    double number=count+(demand>0.? births*(gain/demand):0.);
    double n=number/(1.+stick*4.*kt*dt*number/(3.*mu*vol));
    r=n>0.? cbrt(3.*((mass+gain)/n)/(4.*PI*rho)):0.;
    double q=0.;
    if(charging && r>0.){
        q=s[7]/n;
        double lo=0.,hi=20.,ratio=sqrt(te*atom/(temp*em));
        for(int u=0;u<24;u++){
            double x=(lo+hi)*.5;
            if(ratio*exp(-x)>1.+x*te/temp) lo=x; else hi=x;
        }
        double unit=4.*PI*eps*r*kb*te/qe;
        double current=qe*ne*PI*r*r*sqrt(8.*kb*te/(PI*em));
        q+=(-unit*(lo+hi)*.5-q)*(-expm1(-dt*current/unit));
    }
    double m=r>0.?1./(6.*PI*mu*r):0., h=m*q*bz, scale=1./(1.+h*h);
    double vx=s[8]+m*q*ex, vy=s[9]+m*q*ey;
    y[0]=gain; y[1]=n; y[2]=n*q; y[3]=number-n;
    // Keep mobility fields in the tail of the output buffer for the face pass.
    __global double *vout=out+offset+6*i;
    vout[0]=(vx+h*vy)*scale; vout[1]=(vy-h*vx)*scale; vout[2]=s[10]+m*q*ez;
    if(coupled){
        double md=mass+gain, mg=fmax(0.,s[18]-gain), qtot=n*q;
        double3 u=vload3(0,s+8), kick=.5*dt*qtot*(double3)(ex,ey,ez);
        double3 p0=vload3(0,s+15)+gain*u+kick;
        double t=md>0.?.5*dt*bz*qtot/md:0.;
        p0.xy=((1.-t*t)*p0.xy+2.*t*(double2)(p0.y,-p0.x))/(1.+t*t);
        p0+=kick;
        double3 slip=md>0.?p0/md-u:(double3)(0.);
        double red=md>0.?md/(md+mg)*mg:0.;
        double w=red>0.?-expm1(-dt*6.*PI*mu*r*n/red):0.;
        double3 impulse=red*w*slip;
        __global double *resp=out+offset-7*get_global_size(0)+7*i;
        vstore3(p0-impulse,0,resp);
        vstore3(impulse,0,resp+3);
        resp[6]=.5*red*w*(2.-w)*dot(slip,slip);
        vstore3(md>0.?(p0-impulse)/md:(double3)(0.),0,vout);
    }
    vout[3]=kt*m*scale; vout[4]=kt*m; vout[5]=s[11];
}
__kernel void nano_flux(__global double *out, __global const int4 *links, int n,
                        double deposit, double dx, double dz, int offset) {
    int f=get_global_id(0);
    int4 s=links[f];
    int i=s.x, j=s.y, a=s.z;
    __global const double *rates=out+offset;
    __global const double *l=rates+6*i;
    __global double *y=out+4*n+2*f;
    if(j<0){
        y[0]=fmax(0.,s.w*l[a])+(a==2 && s.w<0?deposit:0.);
        y[1]=0.;
        return;
    }
    __global const double *r=rates+6*j;
    double width=(l[5]+r[5])*(a==2?dz:dx);
    double u=.5*(l[a]+r[a]), d=(l[3+(a==2)]+r[3+(a==2)])/width;
    y[0]=fmax(0.,u)+d;
    y[1]=fmax(0.,-u)+d;
}
"""
