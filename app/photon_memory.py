"""Cell-integrated absorption tags, transported as passive scalar populations."""
import numpy as np

KERNELS = r"""
// Each new leaf intersects old leaves in integer finest-grid voxels.
__kernel void hist_move(__global const double *old,__global const double *previous,
        __global const double *box,__global const double *src,__global double *dst,
        int nx,int ny,int cols){
    int t=get_global_id(0),i=t/cols,col=t%cols;
    int4 b=convert_int4(vload4(0,box+5*i));
    double sum=0.;
    for(int z=b.z;z<b.z+b.w;z++)for(int y=b.y;y<b.y+b.w;y++)
        for(int x=b.x;x<b.x+b.w;x++){
            int j=(int)old[(z*ny+y)*nx+x];
            double w=previous[5*j+3];
            sum+=src[j*cols+col]/(w*w*w);
        }
    dst[t]=sum;
}

inline double hist_sound(__global const double *q){
    double3 v=vload3(0,q+1)/q[0];
    return sqrt((10./9.)*(q[4]/q[0]-.5*dot(v,v)));
}
// Use exactly the same Rusanov face speeds as amr_fluid.
__kernel void hist_flux(__global const double *src,__global double *dst,
        __global const double *fluid,__global const double *offset,
        __global const double *csr,__global const int *faces,__global const double *G,
        int n,int width,int cols,int bins,double dt){
    int t=get_global_id(0),i=t/cols,col=t%cols;
    __global const double *base=fluid+(int)offset[col/bins];
    __global const double *x=base+i*width;
    double a0=hist_sound(x),rho=src[t]/G[14+5*i],sum=0.;
    for(int k=(int)csr[i];k<(int)csr[i+1];k++){
        int pos=2*n+1+2*k,f=(int)csr[pos],a=faces[4*f],b=faces[4*f+1],d=faces[4*f+2];
        if(b<0)continue;
        int j=i==a?b:a;
        __global const double *y=base+j*width;
        double sign=i==a?faces[4*f+3]:-1.;
        double v=sign*x[1+d]/x[0],u=sign*y[1+d]/y[0];
        double speed=fmax(fabs(v)+a0,fabs(u)+hist_sound(y));
        sum+=fabs(csr[pos+1])*((v+speed)*rho+(u-speed)*src[j*cols+col]/G[14+5*j]);
    }
    dst[t]=src[t]-.5*dt*sum;
}

// Local count and coherent fraction never need a separate readback.
__kernel void hist_mix(__global const double *src,__global const double *hist,
        __global double *norm,__global double *out,int cells,int L,int bins,double p,
        __global double *next,__global const double *rates,int retain,double dt,double decor){

    int i=get_global_id(0);
    double total=0.;
    for(int b=0;b<bins;b++)total+=hist[i*bins+b];
    double available=src[6*i+5],tagged=total;
    if(retain){
        for(int j=0;j<L;j++){
            if(j==i%L||rates[2*j]!=rates[2*(i%L)])continue;
            int start=(i/L*L+j)*bins;
            for(int b=0;b<bins;b++)tagged+=hist[start+b];
        }
        double survival=decor*exp(-dt*rates[2*(i%L)+1])*(tagged>available?available/tagged:1.);
        for(int b=0;b<bins;b++)next[i*bins+b]=hist[i*bins+b]*survival;
    }
    double f=total>0.&&available>0.?p*decor/fmax(available,tagged):0.;
    norm[6*cells*L+2*i]=f;
    norm[6*cells*L+2*i+1]=f*total;
    accumulate(out+3*cells*L+L*L+i%L,src[6*i]*f*total);
}
"""


def buffers(spec,card):
    from kinetic_gpu import P
    return [P(card.static['gas_hist'+str(i)]) for i in (spec.slot,1-spec.slot)]


def remap_device(spec,g,card,old):
    if spec.previous is None:
        return
    from kinetic_gpu import launch,P,I
    cols = len(spec.centres)*spec.bins
    launch(card,'hist_move',g.n*cols,old,P(card.static['amr_prev']),P(card.static['amr_cells']),
           *buffers(spec,card),*map(I,g.ids.shape[:0:-1]),I(cols))
    spec.geometry = g.ids
    spec.slot = 1-spec.slot
    spec.remaps += 1


def remap(spec,g,move):
    if spec.history is None:
        return
    # move() transfers densities. Convert back to counts using new leaf volumes.
    h = spec.history
    spec.history = move(h/spec.vol[:,None,None,None])*g.volume[:,None,None,None]
    spec.vol = g.volume
    spec.geometry = g.ids
    spec.previous = spec.history.sum(axis=(2,3))
    spec.remaps += 1


def device_step(spec,g,card,fluid,csr,faces,grid,width,dt):
    if spec.previous is None:
        return
    from kinetic_gpu import launch,I,ct
    cols = len(spec.centres)*spec.bins
    offsets = card.resident('gas_offsets',spec.offsets,lambda:spec.offsets)
    launch(card,'hist_flux',g.n*cols,*buffers(spec,card),fluid,offsets,csr,faces,grid,
           I(g.n),I(width),I(cols),I(spec.bins),ct.c_double(dt))
    spec.slot = 1-spec.slot


def advect(spec,g,state,dt,progress):
    if spec.history is None:
        return
    keep = ~g.open
    a,b,d = g.a[keep],g.b[keep],g.axis[keep]
    sign = g.sign[keep]
    incidence = g.incidence[:,keep]
    for j,species in enumerate(spec.species):
        v,_,sound = state[species]
        left,right = sign*v[a,d],sign*v[b,d]
        speed = np.maximum(abs(left)+sound[a],abs(right)+sound[b])
        tags = spec.history[:,j].reshape(g.n,spec.bins)
        for k in range(0,spec.bins,16):
            if progress:
                progress()
            block = tags[:,k:k+16]
            density = block/g.volume[:,None]
            flux = (left+speed)[:,None]*density[a]+(right-speed)[:,None]*density[b]
            block += (.5*dt)*(incidence@flux)
    spec.previous = spec.history.sum(axis=(2,3))
