"""OpenCL finite-volume Euler transport on a rectilinear mesh."""
KERNELS = r"""
// u carries ten inventories per unit horizontal area. Convert to volume
// densities at each face, then scale the divergence by the local cell depth.
inline double2 primitive(__global const double *u, int axis, double *p) {
    double rho=u[0]+u[1]+u[2]+u[3];
    if(rho<=0.){*p=0.;return (double2)(0.);}
    double v=u[4+axis]/rho;
    *p=(2./3.)*max(0.,u[7]-.5*(u[4]*u[4]+u[5]*u[5]+u[6]*u[6])/rho);
    return (double2)(v,fabs(v)+sqrt((5./3.)*(*p)/rho));
}
inline double physical(__global const double *u,int j,int axis,double speed,double p){
    return speed*u[j]+(j==4+axis?p:(j==7?speed*p:0.));
}
__kernel void euler(__global const double *src, __global double *dest,
                    double side, double layers, double dt){
    int n=(int)side,nz=(int)layers,i=get_global_id(0);
    int xyz[3]={i%n,(i/n)%n,i/(n*n)}, stride[3]={1,n,n*n}, size[3]={n,n,nz};
    __global const double *u=src+2*n+nz+10*i;
    __global double *out=dest+15*i;
    double dz=src[2*n+xyz[2]];
    double delta[10]={0.};
    for(int j=10;j<15;j++)out[j]=0.;
    for(int axis=0;axis<3;axis++){
        int pos=xyz[axis];
        double pa;
        double2 va=primitive(u,axis,&pa);
        double dt_dx=dt/src[axis*n+pos];
        for(int sign=-1;sign<=1;sign+=2){
            int other=pos+sign;
            if(other<0&&axis==2){
                delta[6]+=dt_dx*(physical(u,6,axis,va.x,pa)-va.y*u[6]);
                continue;
            }
            int openFace=other<0||other>=size[axis];
            __global const double *b=openFace?u:u+10*sign*stride[axis];
            double pb=0.;
            double2 vb=openFace?(double2)(0.):primitive(b,axis,&pb);
            double rel=openFace?0.:(axis==2?dz/src[2*n+other]:1.);
            double speed=max(va.y,vb.y);
            for(int j=0;j<10;j++){
                double f=physical(u,j,axis,va.x,pa)+rel*physical(b,j,axis,vb.x,pb);
                double flux=.5*dt_dx*(sign*f-speed*(rel*b[j]-u[j]));
                delta[j]-=flux;
                if(openFace&&(j<4||j==7))out[10+(j==7?4:j)]+=flux;
            }
        }
    }
    for(int j=0;j<10;j++)out[j]=u[j]+delta[j];
}

// One outward Rusanov flux per shared AMR subface. The host applies
// opposite signs and the SAME physical area to both adjacent leaves.
__kernel void subfaces(__global const double *src, __global double *out, double cells, double columns, __global const int *faces){
    int stride=(int)columns;
    int i=get_global_id(0);
    __global const int *f=faces+4*i;
    int a=(int)f[0], b=(int)f[1], axis=(int)f[2];
    double pa, pb=0., s=f[3];
    __global const double *u=src+stride*a;
    __global const double *v=b<0?u:src+stride*b;
    double2 va=primitive(u,axis,&pa);
    double2 vb=b<0?(double2)(0.):primitive(v,axis,&pb);
    for(int j=0;j<stride;j++){
        double left=physical(u,j,axis,va.x,pa);
        double right=b<0?0.:physical(v,j,axis,vb.x,pb);
        double flux=.5*(s*(left+right)-max(va.y,vb.y)*((b<0?0.:v[j])-u[j]));
        if(axis==2 && s<0.)flux=j==6?va.y*u[j]-left:0.;
        out[stride*i+j]=flux;
    }
}

// One pair of opposed streams per line along an axis and per wavelength bin.
// Output has disjoint cells for each direction pair, no atomic operations.
__kernel void rays3(__global const double *src, __global double *out,
                    double side, double layers, double groups){
    int n=(int)side,nz=(int)layers,nb=(int)groups;
    int nr=n*n,nv=nr*nz,lines=2*n*nz+nr;
    int id=get_global_id(0),b=id/lines,line=id%lines;
    int axis=line/(n*nz);
    if(axis>2)axis=2;
    int r=line-axis*n*nz;
    int len=axis==2?nz:n,step=axis==2?nr:(axis==1?n:1);
    int start=axis==2?r:(r/n)*nr+(r%n)*(axis==0?n:1);
    __global const double *eps=src+2*n+nz;
    __global const double *present=eps+nb;
    __global const double *emit=present+nr;
    __global const double *alpha=emit+nb*nr+b*nv;
    __global const double *source=alpha+nb*nv;
    __global double *gas=out+(axis*nb+b)*nv;
    double flux=0.;
    for(int j=len-1;j>=0;j--){
        int cell=start+j*step;
        double atten=-expm1(-alpha[cell]*src[axis*n+j]);
        double q=(flux-source[cell])*atten;
        gas[cell]=q;
        flux-=q;
    }
    double leak=flux;
    if(axis==2){
        out[3*nb*nv+id+nb*lines]=eps[b]*flux;
        leak*=1.-present[r];
        flux=emit[b*nr+r]+(1.-eps[b])*flux*present[r];
    }else{
        out[3*nb*nv+id+nb*lines]=0.;
        flux=0.;
    }
    for(int j=0;j<len;j++){
        int cell=start+j*step;
        double atten=-expm1(-alpha[cell]*src[axis*n+j]);
        double q=(flux-source[cell])*atten;
        gas[cell]+=q;
        flux-=q;
    }
    out[3*nb*nv+id]=leak+flux;
}
"""
