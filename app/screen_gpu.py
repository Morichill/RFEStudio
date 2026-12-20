"""Free film in air, average complex dipole response by metal volume."""
KERNELS = r"""
inline double2 screen_mul(double2 z,double2 w){
    return (double2)(z.x*w.x-z.y*w.y,z.x*w.y+z.y*w.x);
}
inline double2 screen_div(double2 z,double2 w){
    return screen_mul(z,(double2)(w.x,-w.y))/dot(w,w);
}
__kernel void screen_optics(__global const double *input,__global double *output,
                             double bands,double bins,double bg,double plasma2){
    int id=get_global_id(0), n=(int)bands, count=(int)bins;
    __global const double *film=input+2*n+(id/n)*(1+2*count);
    double energy=input[2*(id%n)],phase=input[2*(id%n)+1]*film[0];
    double2 b=(double2)(0.),one=(double2)(1.,0.);
    for(int i=0;i<count;i++){
        double w=film[1+2*i],g=film[2+2*i];
        if(w==0.)continue;
        double delta=plasma2/(energy*energy+g*g);
        double2 eps=(double2)(bg-delta,delta*g/energy);
        b+=w*screen_div(eps-one,eps+2.*one);
    }
    double2 eps=screen_div(one+2.*b,one-b);
    double real=sqrt(.5*(length(eps)+eps.x));
    double2 index=(double2)(real,eps.y/(2.*real));
    double2 p=exp(-index.y*phase)*(double2)(cos(index.x*phase),sin(index.x*phase));
    double2 r=screen_div(one-index,one+index), r2=screen_mul(r,r), p2=screen_mul(p,p);
    double2 den=one-screen_mul(r2,p2);
    double2 ref=screen_div(screen_mul(r,one-p2),den),trans=screen_div(screen_mul(p,one-r2),den);
    double R=dot(ref,ref),T=dot(trans,trans);
    output[3*id]=R;output[3*id+1]=T;output[3*id+2]=fmax(0.,1.-R-T);
}
"""
