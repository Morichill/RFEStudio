"""GPU parcel growth. One workgroup shares the finite supply of vapor."""
KERNELS = r"""
inline double r_cube(double r){return r*r*r;}
inline double grown_radius(double r,double dr,double fraction){
    if(dr==0.) return r;
    double old=r_cube(r);
    return cbrt(old+fraction*(r_cube(r+dr)-old));
}

// Each lane owns every 64th birth cohort. The compact growth history
// lets the binning pass replay all arrivals without an N-by-N array.
__kernel void parcel(__global const double *cfg, __global double *state, int first, int steps){
    int lane=get_local_id(0);
    __global double *cohort=state+10*steps;
    __global double *bounds=cohort+2*steps;
    __local double4 sums[64];
    __local double ratio, vapor, deposited;
    double mass=cfg[0], area=cfg[1], atom=cfg[2], rho=cfg[3], tb=cfg[4], latent=cfg[5], ambient=cfg[6];
    double dt=cfg[7], height=cfg[8], expansion=cfg[9], cooling=cfg[10], alpha=cfg[11], sigma=cfg[12];
    double small=first?bounds[lane]:1.e100, big=first?bounds[64+lane]:0.;
    double v=atom/rho, factor=4.*PI*rho/3., kb=1.380649e-23;
    if(lane==0){
        vapor=first?state[10*(first-1)+1]:mass;
        deposited=first?state[10*(first-1)+3]:0.;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int i=first;i<first+64;i++){
        __global double *row=state+i*10;
        double t=(i+.5)*dt, depth=height+expansion*t, cell=depth*area;
        double temp=ambient+(tb-ambient)*exp(-t/cooling);
        double kt=kb*temp, log_sat=latent*atom/kb*(1./tb-1./temp);
        double sat=101325.*exp(log_sat), p=vapor*kt/(atom*cell);
        double dr=0., births=0., r0=0., available=0.;
        if(p>sat && alpha>0. && vapor>1.e-230){
            double ls=log(p)-log(101325.)-log_sat;
            double rc=2.*sigma*v/(kt*fmax(ls,1.e-20));
            double rate=alpha*v*(p/kt)*(p/kt)*sqrt(2.*sigma/(PI*atom))*exp(-4.*PI*sigma*rc*rc/(3.*kt));
            r0=fmax(rc,cbrt(3.*v/(4.*PI)));
            births=rate*cell*dt;
            if(births<1.e-200)births=0.;
            dr=dt*alpha*(p-sat)*sqrt(atom/(2.*PI*kt))/rho;
            available=vapor*(1.-sat/p);
        }
        double need=0.;
        for(int j=lane;j<i;j+=64){
            double r=cohort[2*j];
            need+=cohort[2*j+1]*(r_cube(r+dr)-r_cube(r));
        }
        sums[lane].x=need;
        barrier(CLK_LOCAL_MEM_FENCE);
        for(int stride=32;stride;stride>>=1){
            if(lane<stride)sums[lane].x+=sums[lane+stride].x;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if(lane==0){
            double demand=factor*(sums[0].x+births*r_cube(r0));
            ratio=demand>0.?fmin(1.,available/demand):1.;
            vapor=fmax(0.,vapor-ratio*demand);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        double sink=-expm1(-cfg[13]*dt/depth);
        double2 part=(double2)(0.);
        for(int j=lane;j<=i;j+=64){
            double r=j==i?r0:grown_radius(cohort[2*j],dr,ratio);
            double n=j==i?births*ratio:cohort[2*j+1];
            double caught=n*sink;
            if(caught>1.e-240){small=fmin(small,r);big=fmax(big,r);}
            cohort[2*j]=r;
            cohort[2*j+1]=n-caught;
            part+=(double2)(n-caught,caught)*r_cube(r);
        }
        sums[lane].xy=part;
        barrier(CLK_LOCAL_MEM_FENCE);
        for(int stride=32;stride;stride>>=1){
            if(lane<stride)sums[lane].xy+=sums[lane+stride].xy;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if(lane==0){
            deposited+=factor*sums[0].y;
            row[0]=temp;row[1]=vapor;row[2]=factor*sums[0].x;row[3]=deposited;
            row[4]=r0;row[5]=births*ratio;row[6]=dr;row[7]=ratio;row[8]=sink;
            row[9]=ratio<1.?1.:0.;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    bounds[lane]=small;
    bounds[64+lane]=big;
}
__kernel void parcel_bins(__global const double *state, __global double *out, int steps){
    int lane=get_local_id(0);
    __global const double *bounds=state+12*steps;
    double lo=1.e100, hi=0.;
    for(int j=0;j<64;j++){lo=fmin(lo,bounds[j]);hi=fmax(hi,bounds[j+64]);}
    __global double *bins=out+256*lane;
    for(int b=0;b<256;b++)bins[b]=0.;
    if(hi==0.)return;
    double lower=log(lo*.999), delta=128./(log(hi*1.001)-lower);
    for(int j=lane;j<steps;j+=64){
        double r=state[10*j+4], count=state[10*j+5];
        for(int i=j;i<steps && count>1.e-240;i++){
            __global const double *row=state+10*i;
            if(j!=i)r=grown_radius(r,row[6],row[7]);
            double arrived=count*row[8];
            count-=arrived;
            if(arrived>1.e-240){
                int b=clamp((int)((log(r)-lower)*delta),0,127);
                bins[b]+=arrived;
                bins[128+b]+=arrived*r_cube(r);
            }
        }
    }
}
"""
