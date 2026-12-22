"""OpenCL octree selection, balance, topology and conservative transfers.

Two persistent finest-lattice maps alternate generations. The host mirrors
the accepted mesh for the gas/diagnostic API, never the ranking or trials.
"""
import ctypes as ct
import numpy as np
from particle_gpu import P,I
from kinetic_gpu import launch

NAMES = ('amr_expand','amr_neighbours','amr_input','amr_lift','amr_relax','amr_defect','amr_fluid','amr_species','amr_divergence','amr_summary','amr_snapshot','amr_rays','amr_absorb','amr_small_sort','amr_graph','amr_metric','amr_clear','amr_norm','amr_wave','amr_score','amr_sort','amr_mark','amr_offsets',
         'amr_paint','amr_links','amr_wls','amr_levels','amr_move')
KERNELS = r"""
__kernel void amr_expand(__global const double *input,__global double *out,
        __global const int *active,double nx,double ny,double factor,double stride){
    if(*active)do_expand_tree(input,out,nx,ny,factor,stride);
}
__kernel void amr_neighbours(__global const double *box,__global const double *ids,
        __global double *out,__global const int *active,int nx,int ny,int nz){
    if(get_global_id(0)<3*(*active))do_leaf_faces(box,ids,out,nx,ny,nz,5);
}
__kernel void amr_input(__global double *v,__global const double *field,
        __global const double *box,double dz,double area,int pic,int wave){
    int i=get_global_id(0);
    double width=box[5*i+3];
    v[10*i]/=dz*width;
    if(pic)v[10*i+2]/=area*width*width*dz*width;
    if(wave)for(int j=0;j<6;j++)
        v[10*i+4+j]=field[18*i+j]+field[18*i+6+j]+field[18*i+12+j];
}
__kernel void amr_clear(__global double *v){v[get_global_id(0)]=0.;}
inline int amr_at(int3 p,int3 n){return (p.z*n.y+p.y)*n.x+p.x;}
inline int3 amr_pos(int i,int3 n){return (int3)(i%n.x,(i/n.x)%n.y,i/(n.x*n.y));}
__kernel void amr_norm(__global const double *v,__global double *a,int n){
    int d=get_global_id(0);
    double peak=1.e-99;
    for(int i=0;i<n;i++){
        __global const double *r=v+10*i;
        double x=0.;
        if(d<2)x=r[d];
        else for(int k=4;k<10;k++)x+=r[k]*r[k];
        peak=fmax(peak,x);
    }
    a[d]=peak;
}
__kernel void amr_wave(__global const double *v,__global double *a,__global const double *ids,
        __global const double *box,int nx,int ny,int nz,double th,double debye){
    int i=get_global_id(0);
    int4 b=convert_int4(vload4(0,box+5*i));
    int3 n=(int3)(nx,ny,nz);
    double score=0.;
    if(debye>0.){
        double ratio=debye*b.w*sqrt(v[10*i+2]/fmax(1.,v[10*i+3]));
        if(ratio>1.)score=th+ratio/(1.+ratio);
        for(int d=0;d<3;d++)for(int side=-1;side<=1;side+=2){
            int3 p=b.xyz;
            p[d]+=side<0?-1:b.w;
            if(p[d]<0||p[d]>=n[d])continue;
            for(int j=0;j<b.w;j++)for(int k=0;k<b.w;k++){
                p[(d+1)%3]=b[(d+1)%3]+j;p[(d+2)%3]=b[(d+2)%3]+k;
                int nb=(int)ids[amr_at(p,n)];
                double dist=0.;
                for(int c=4;c<10;c++){double diff=v[10*i+c]-v[10*nb+c];dist+=diff*diff;}
                score=fmax(score,sqrt(dist/a[2]));
            }
        }
    }
    a[3+i]=score;
}
__kernel void amr_species(__global const double *q,__global const double *csr,
        __global const int *faces,__global double *out,int n,int count){
    int i=get_global_id(0);
    double best=out[3+i];
    for(int t=(int)csr[i];t<(int)csr[i+1];t++){
        int f=(int)csr[2*n+1+2*t],a=faces[4*f],b=faces[4*f+1];
        if(b<0)continue;
        for(int j=0;j<count;j++){
            double x=q[count*a+j],y=q[count*b+j];
            best=fmax(best,fabs(x-y)/fmax(x,y));
        }
    }
    out[3+i]=best;
}
__kernel void amr_score(__global const double *v,__global const double *a,__global const double *ids,
        __global const double *box,__global double2 *order,int nx,int ny,int nz,
        int stable,int f,double th){
    int t=get_global_id(0);
    int3 n=(int3)(nx,ny,nz);
    double score=-1.;
    if(t<nx*ny*nz/8){
        int3 b=2*amr_pos(t,n/2);
        int root=(int)ids[amr_at(b,n)];
        for(int k=0;k<8;k++){
            int3 p=b+(int3)(k&1,(k>>1)&1,k>>2);
            int i=(int)ids[amr_at(p,n)];
            score=fmax(score,a[3+i]);
            for(int d=0;d<3;d++)for(int s=-1;s<=1;s+=2){
                int3 q=p;q[d]+=s;
                if(q[d]<0||q[d]>=n[d])continue;
                int j=(int)ids[amr_at(q,n)];
                for(int c=0;c<2;c++)
                    score=fmax(score,fabs(v[10*i+c]/a[c]-v[10*j+c]/a[c]));
            }
        }
        if(stable&&box[root*5+3]==1.)score*=1.25;
        double key=rint(score*1.e12)/1.e12;
        if(f==2){if(stable)score=key;}
        else if(score>=th)score=fmax(key,th);
        if(score<th)score=-1.;
    }
    order[t]=(double2)(score,-(double)t);
}
__kernel void amr_sort(__global double2 *order,int width,int stride){
    int a=get_global_id(0),b=a^stride;
    if(a>b)return;
    double2 x=order[a],y=order[b];
    if(((x.x<y.x)||(x.x==y.x&&x.y<y.y))!=((a&width)!=0)){
        order[a]=y;order[b]=x;
    }
}
inline int amr_key(int3 p,int w,int3 n,int f,int stride){
    int base=amr_at(p/f,n/f)*stride+1,key=0;
    while(f>w){
        f/=2;
        int3 q=(p/f)&1;
        key=8*key+1+q.x+2*q.y+4*q.z;
    }
    return base+key;
}
// Only the budget commit is ordered. At depth <=3 a trial visits at most 1+7+49 nodes.
__kernel void amr_mark(__global const double2 *order,__global double *flags,
        __global int *marks,__global const double *ids,__global const double *box,int nx,int ny,int nz,int f,int stride,int limit,int count,int previous){
    int3 n=(int3)(nx,ny,nz);
    int used=0,changed=0;
    for(int i=0;i<count&&used<limit&&order[i].x>=0.;i++){
        int3 origin=2*amr_pos((int)(-order[i].y),n/2);
        for(int w=2;w<=f;w*=2){
            int4 nodes[57];int keys[57];
            int end=1,len=0;
            nodes[0]=(int4)((origin/w)*w,w);
            for(int j=0;j<end;j++){
                int4 b=nodes[j];
                int key=amr_key(b.xyz,b.w,n,f,stride);
                if(flags[key])continue;
                int seen=0;
                for(int k=0;k<len;k++)if(keys[k]==key)seen=1;
                if(seen)continue;
                keys[len]=key;
                nodes[len++]=b;
                if(b.w==f)continue;
                int step=2*b.w;
                for(int side=0;side<7;side++){
                    int3 q=b.xyz;
                    if(side)q[(side-1)/2]+=side%2?-1:b.w;
                    if(all(q>=0)&&all(q<n))nodes[end++]=(int4)((q/step)*step,step);
                }
            }
            if(used+len<=limit){
                for(int j=0;j<len;j++){
                    flags[keys[j]]=1.;
                    int4 node=nodes[j];
                    if(box[5*(int)ids[amr_at(node.xyz,n)]+3]>=node.w)changed=1;
                    used++;
                }
                break;
            }
        }
    }
    int leaves=(nx/f)*(ny/f)*(nz/f)+7*used;
    marks[0]=(changed||leaves!=previous)?leaves:0;
}
__kernel void amr_offsets(__global double *flags,int roots,int stride){
    int offset=0;
    for(int i=0;i<roots;i++){
        flags[i*stride]=offset;
        offset++;
        for(int j=1;j<stride;j++)offset+=7*(int)flags[i*stride+j];
    }
}
__kernel void amr_paint(__global const double *box,__global double *ids,__global const int *active,int nx,int ny){
    if(get_global_id(0)>=*active)return;
    int4 b=convert_int4(vload4(0,box+5*get_global_id(0)));
    for(int z=b.z;z<b.z+b.w;z++)for(int y=b.y;y<b.y+b.w;y++)
        for(int x=b.x;x<b.x+b.w;x++)ids[(z*ny+y)*nx+x]=get_global_id(0);
}
__kernel void amr_links(__global const double *box,__global const double *nb,
    __global double *links,__global const int *active,int nx,int ny,int nz,double area,int f,double dx,double dy,double dz){
    int n=*active;if(!n)return;
    int3 shape=(int3)(nx,ny,nz);
    double3 spacing=(double3)(dx,dy,dz);
    int at=1;
    for(int d=0;d<3;d++)for(int block=0;block<3;block++)for(int i=0;i<n;i++){
        int4 b=convert_int4(vload4(0,box+5*i));
        if(block==1&&b[d])continue;
        if(block==2&&b[d]+b.w<shape[d])continue;
        for(int j=0;j<(block?1:4);j++){
            int pos=8*(3*i+d)+j;
            int dst=block?-1:(int)nb[pos];
            if(!block&&dst<0)break;
            double copies=block?b.w*b.w:nb[pos+4];
            links[at++]=i;links[at++]=dst;links[at++]=d;links[at++]=block==1?-1.:1.;
            links[at++]=copies*area*dz/(f*f*spacing[d]);
        }
    }
    links[0]=(at-1)/5;
}
// Build incidence in face order and pack the particle lookup without a host round trip.
__kernel void amr_graph(__global const double *links,__global double *G,__global double *csr,
                         __global const int *active,int m,__global int *subfaces){
    int n=*active;if(!n)return;
    int count=(int)links[0],at=10+5*n+m;
    __global double *ptr=G+at,*rows=ptr+n+1;
    __global double *cursor=csr+n+1,*pairs=cursor+n;
    for(int i=0;i<=n;i++)ptr[i]=0.;
    for(int f=0;f<count;f++){
        __global const double *x=links+1+5*f;
        for(int k=0;k<4;k++)subfaces[4*f+k]=(int)x[k];
        ptr[1+(int)x[0]]++;
        if(x[1]>=0.)ptr[1+(int)x[1]]++;
    }
    for(int i=0;i<n;i++){
        ptr[i+1]+=ptr[i];
        csr[i]=cursor[i]=ptr[i];
    }
    csr[n]=ptr[n];
    for(int f=0;f<count;f++){
        __global const double *x=links+1+5*f;
        for(int k=0;k<=1&&x[k]>=0.;k++){
            int i=(int)x[k],j=(int)cursor[i]++;
            rows[4*j]=x[1-k];rows[4*j+1]=x[2];
            rows[4*j+2]=k?-x[3]:x[3];rows[4*j+3]=k?-(f+1):f+1;
            pairs[2*j]=f;pairs[2*j+1]=k?x[4]:-x[4];
        }
    }
}
__kernel void amr_metric(__global const double *box,__global const double *ids,
        __global double *G,__global const int *active,int nx,int ny,int nz,int f,double dx,double dy,double dz){
    int n=*active;if(!n)return;
    int i=get_global_id(0);
    if(!i){
        G[0]=f/dx;G[1]=f/dy;G[2]=f/dz;
        G[3]=nx;G[4]=ny;G[5]=nz;
        G[6]=(nx/f)*dx;G[7]=(ny/f)*dy;G[8]=(nz/f)*dz;G[9]=n;
    }
    if(i<n){
        double4 b=vload4(0,box+5*i);
        vstore4(b,0,G+10+5*i);
        double scale=b.w/f;
        G[14+5*i]=(dx*dy)*(scale*scale)*(dz*scale);
    }
    G[10+5*n+i]=ids[i];
}

// Matrix-free Gauss projection after changing the tree. Ground outside the mesh.
__kernel void amr_relax(__global const double *csr,__global const int *faces,
        __global double *data,__global const double *x,__global double *y,int n,int m,int first){
    int i=get_global_id(0);
    double rhs=data[i],diagonal=0.,sum=0.;
    for(int t=(int)csr[i];t<(int)csr[i+1];t++){
        int pos=2*n+1+2*t,f=(int)csr[pos];
        int a=faces[4*f],b=faces[4*f+1],j=a==i?b:a;
        double value=csr[pos+1],weight=fabs(value)/data[n+f];
        if(first)rhs-=value*data[n+m+f];
        diagonal+=weight;
        if(!first&&j>=0)sum+=weight*x[j];
    }
    if(first)data[i]=rhs;
    y[i]=(rhs+sum)/diagonal;
    data[n+2*m+i]=first?rhs:rhs+sum-x[i]*diagonal;
}
__kernel void amr_defect(__global double *data,int n,int m){
    double a=0.,b=0.;
    for(int i=0;i<n;i++){
        double x=data[i],y=data[n+2*m+i];
        a+=x*x;b+=y*y;
    }
    data[2*n+2*m]=b/fmax(a,1.e-280);
}
__kernel void amr_lift(__global const int *faces,__global double *data,__global const double *x,int n,int m){
    int f=get_global_id(0),a=faces[4*f],b=faces[4*f+1];
    data[n+m+f]+=((b<0?0.:x[b])-x[a])/data[n+f];
}
// Snapshot for CPU consumers. Neither map, trial flags nor incidence rows cross here.
__kernel void amr_snapshot(__global const double *box,__global const double *links,
        __global int *dst,__global const int *active,int f){
    int n=*active;if(!n)return;
    int i=get_global_id(0);
    if(!i)dst[0]=(int)links[0];
    if(i<n){
        int key=(int)box[5*i+4]*f*f*f;
        for(int j=0;j<5;j++)dst[1+6*i+j]=(int)box[5*i+j];
        for(int b=1;b<f;b*=2)for(int j=0;j<3;j++)
            if((int)box[5*i+j]&b)key+=(1<<j)*b*b*b;
        dst[1+6*i+5]=key;
    }
    if(i<links[0]){
        __global const double *f=links+1+5*i;
        int at=1+6*n+6*i;
        for(int j=0;j<4;j++)dst[at+j]=(int)f[j];
        vstore2(as_int2(f[4]),0,dst+at+4);
    }
}
// One thread per fluid and leaf, outward normal chosen from signed CSR area.
inline double gas_p(__global const double *x){
    double3 m=vload3(0,x+1);
    return (2./3.)*(x[4]-.5*dot(m,m)/x[0]);
}
__kernel void amr_fluid(__global const double *src,__global double *dst,
        __global const double *csr,__global const int *faces,__global const double *G,
        int n,int width,int count,double dt){
    int tid=get_global_id(0),i=tid/count,j=tid%count;
    int off=(int)src[j],end=(int)src[j+1];
    __global const double *q=src+count+1;
    __global const double *x=q+i*width;
    __global double *y=dst+i*width;
    double p=gas_p(x+off),sound=sqrt((5./3.)*p/x[off]);
    for(int k=off;k<end;k++)y[k]=0.;
    for(int t=(int)csr[i];t<(int)csr[i+1];t++){
        int pos=2*n+1+2*t,f=(int)csr[pos],a=faces[4*f],b=faces[4*f+1],d=faces[4*f+2];
        double area=fabs(csr[pos+1]),s=i==a?faces[4*f+3]:-1.;
        double v=s*x[off+d+1]/x[off],speed=fabs(v)+sound;
        if(b<0){
            y[off+d+1]-=s*area*(p+x[off]*v*(v+speed));
            continue;
        }
        __global const double *z=q+(i==a?b:a)*width;
        double r=gas_p(z+off),u=s*z[off+d+1]/z[off];
        speed=fmax(speed,fabs(u)+sqrt((5./3.)*r/z[off]));
        for(int k=off;k<end;k++)y[k]-=.5*area*((v+speed)*x[k]+(u-speed)*z[k]);
        y[off+d+1]-=.5*area*s*(p+r);
        y[off+4]-=.5*area*(v*p+u*r);
    }
    for(int k=off;k<end;k++)y[k]=x[k]+dt*y[k]/G[14+5*i];
}
__kernel void amr_divergence(__global const double *csr,__global const double *flux,
        __global double *delta,int n,int width){
    int t=get_global_id(0),i=t/width;
    double sum=0.;
    for(int j=(int)csr[i];j<(int)csr[i+1];j++){
        int pos=2*n+1+2*j;
        sum+=csr[pos+1]*flux[(int)csr[pos]*width+t%width];
    }
    delta[t]=sum;
}
__kernel void amr_summary(__global const double *csr,__global const double *flux,
        __global const int *faces,__global double *delta,int n,int width){
    int k=get_global_id(0);
    double sum=0.;
    for(int j=0;j<(int)csr[n];j++){
        int pos=2*n+1+2*j,f=(int)csr[pos];
        if(faces[4*f+1]<0)sum-=csr[pos+1]*flux[f*width+k];
    }
    delta[n*width+k]=sum;
}
__kernel void amr_rays(__global const double *x,__global const double *ids,
    __global double *out,int rays,int nz){
    int i=get_global_id(0);
    __global const double *s=x+rays;
    double peak=0.;
    for(int z=0;z<nz;z++)peak=fmax(peak,s[3*(int)ids[z*rays+i]]);
    double light=x[i]*(1.-peak);
    out[rays+i]=x[i]*peak;
    for(int z=nz-1;z>=0;z--){
        int j=z*rays+i,r=3*(int)ids[j];
        double q=light*(-expm1(-s[r+1]/s[r+2]));
        out[2*rays+j]=q;light-=q;
    }
    out[i]=light;
}
__kernel void amr_absorb(__global const double *out,__global const double *box,
    __global double *dest,int nx,int ny,int nz){
    int i=get_global_id(0),nr=nx*ny;
    int4 b=convert_int4(vload4(0,box+5*i));
    double absorbed=0.,reflected=0.;
    for(int y=b.y;y<b.y+b.w;y++)for(int x=b.x;x<b.x+b.w;x++){
        int j=y*nx+x;
        if(b.z+b.w==nz)reflected+=out[nr+j];
        for(int z=b.z;z<b.z+b.w;z++)absorbed+=out[(2+z)*nr+j];
    }
    dest[2*i]=absorbed;dest[2*i+1]=reflected;
}
__kernel void amr_small_sort(__global double2 *v,int n){
    for(int i=1;i<n;i++){
        double2 item=v[i];
        int j=i;
        while(j>0&&v[j-1].x<item.x){v[j]=v[j-1];j--;}
        v[j]=item;
    }
}

// Conservative transfer of per-volume level densities. An octree leaf
// either lies within one old cell or is tiled by finer old cells.
// Only parents that were refined need a slope. One owner per gas writes
// all limited level gradients before the gather kernel runs.
__kernel void amr_wls(__global const double *old,__global const double *next,
        __global const double *previous,__global const double *box,
        __global const double *src,__global double *gradient,
        int nx,int ny,int nz,int levels,int n0,int n1,int n2,int n3){
    int t=get_global_id(0),i=t/levels,l=t%levels;
    int n=l==0?n0:l==n0?n1:l==n0+n1?n2:l==n0+n1+n2?n3:0;
    if(!n)return;
    int4 parent=convert_int4(vload4(0,previous+5*i));
    int3 size=(int3)(nx,ny,nz),stride=(int3)(1,nx,nx*ny);
    int center=(parent.z*ny+parent.y)*nx+parent.x;
    int w=parent.w,base=t;
    if(box[5*(int)next[center]+3]>=w)return;
    double total=0.;
    for(int k=0;k<n;k++)total+=src[base+k];
    double3 row0=0.,row1=0.,row2=0.,inv0=0.,inv1=0.,inv2=0.,ground=0.;
    double alpha=1.;
    for(int start=1;start<n;start+=8){
        double3 rhs[8];
        int count=min(8,n-start);
        for(int k=0;k<count;k++)rhs[k]=0.;
        for(int h=0;h<3;h++)for(int r=0;r<2;r++){
            int pos=parent[h]+(r?w:-1);
            if(pos<0||pos>=size[h])continue;
            int origin=center+(r?w:-1)*stride[h];
            int candidate=(int)old[origin];
            int span=previous[5*candidate+3]>=w?1:w;
            double area=span==1?w*w:1.;
            for(int u=0;u<span;u++)for(int v=0;v<span;v++){
                int id=(int)old[origin+u*stride[(h+1)%3]+v*stride[(h+2)%3]];
                int4 neighbor=convert_int4(vload4(0,previous+5*id));
                int offset=id*levels+l;
                double den=0.;
                for(int k=0;k<n;k++)den+=src[offset+k];
                if(den<=0.)continue;
                double3 dx=(convert_double3(neighbor.xyz-parent.xyz)+.5*(neighbor.w-w))/w;
                double3 weight=dx*(area/dot(dx,dx));
                if(start==1){
                    row0+=dx.x*weight;row1+=dx.y*weight;row2+=dx.z*weight;
                }
                double factor=total/den;
                for(int k=0;k<count;k++)
                    rhs[k]+=(src[offset+start+k]*factor-src[base+start+k])*weight;
            }
        }
        if(start==1){
            double3 col0=cross(row1,row2),col1=cross(row2,row0),col2=cross(row0,row1);
            double det=dot(row0,col0);
            if(det>1.e-12){inv0=col0/det;inv1=col1/det;inv2=col2/det;}
        }
        for(int k=0;k<count;k++){
            double3 slope=rhs[k].x*inv0+rhs[k].y*inv1+rhs[k].z*inv2;
            double bound=.5*(fabs(slope.x)+fabs(slope.y)+fabs(slope.z));
            if(bound>0.)alpha=fmin(alpha,src[base+start+k]/bound);
            ground-=slope;
            vstore3(slope,base+start+k,gradient);
        }
    }
    double bound=.5*(fabs(ground.x)+fabs(ground.y)+fabs(ground.z));
    if(bound>0.)alpha=fmin(alpha,src[base]/bound);
    vstore3(alpha*ground,base,gradient);
    for(int k=1;k<n;k++)vstore3(alpha*vload3(base+k,gradient),base+k,gradient);
}

__kernel void amr_levels(__global const double *old,__global const double *previous,
        __global const double *box,__global const double *src,__global double *dst,
        __global const double *gradient,int nx,int ny,int nz,int levels,int n0,int n1,int n2,int n3){
    int t=get_global_id(0),i=t/levels,l=t%levels;
    int4 b=convert_int4(vload4(0,box+5*i));
    int first=(int)old[(b.z*ny+b.y)*nx+b.x];
    if(previous[5*first+3]>=b.w){
        int4 parent=convert_int4(vload4(0,previous+5*first));
        int weighted=n0<0; n0=abs(n0);
        if(!n0 || parent.w==b.w){dst[t]=src[first*levels+l];return;}
        if(weighted){
            double3 shift=(convert_double3(b.xyz-parent.xyz)+.5*(b.w-parent.w))/parent.w;
            dst[t]=src[first*levels+l]+dot(vload3(first*levels+l,gradient),shift);
            return;
        }
        // One owner per species writes all of its levels, including the ground state.
        int n=l==0?n0:l==n0?n1:l==n0+n1?n2:l==n0+n1+n2?n3:0;
        if(!n)return;
        int base=first*levels+l,w=parent.w;
        double total=0.;
        for(int k=0;k<n;k++)total+=src[base+k];
        int3 size=(int3)(nx,ny,nz),stride=(int3)(1,nx,nx*ny);
        int center=(parent.z*ny+parent.y)*nx+parent.x;
        // A nonconforming face is integrated tile by tile only on the fine side.
        int side[6];
        double scale[6];
        for(int h=0;h<3;h++){
            for(int r=0;r<2;r++){
                int m=2*h+r;
                side[m]=base;scale[m]=1.;
                if(parent[h]==0||parent[h]+w==size[h])continue;
                int id=(int)old[center+(r?w:-1)*stride[h]];
                int width=(int)previous[5*id+3];
                if(width>w){side[m]=-2-id;continue;}
                if(width<w){side[m]=-1;continue;}
                double sum=0.;
                for(int k=0;k<n;k++)sum+=src[id*levels+l+k];
                if(sum>0.){side[m]=id*levels+l;scale[m]=total/sum;}
            }
        }
        double3 shift=(convert_double3(b.xyz-parent.xyz)+.5*(b.w-w))/w,ground=(double3)(0.);
        double alpha=1.;
        for(int k=n-1;k>=0;k--){
            double3 slope=ground;
            if(k){
                for(int h=0;h<3;h++){
                    double diff[2]={0.,0.};
                    for(int r=0;r<2;r++){
                        int m=2*h+r;
                        if(side[m]>=0)diff[r]=src[side[m]+k]*scale[m]-src[base+k];
                        if(side[m]<=-2){
                            int id=-2-side[m];
                            int4 coarse=convert_int4(vload4(0,previous+5*id));
                            double3 dx=(convert_double3(coarse.xyz-parent.xyz)+.5*(coarse.w-w))/w;
                            double den=0.;
                            for(int j=0;j<n;j++)den+=src[id*levels+l+j];
                            double value=den>0.?src[id*levels+l+k]*(total/den)-src[base+k]:0.;
                            int valid=den>0.;
                            for(int d=0;d<3;d++){
                                if(d==h||dx[d]==0.)continue;
                                int point=parent[d]^w;
                                if(point>=size[d]){valid=0;break;}
                                int sign=point>parent[d]?1:-1;
                                int origin=center+sign*w*stride[d],neighbor=(int)old[origin];
                                if(previous[5*neighbor+3]>w){valid=0;break;}
                                // One read on conforming stencils. Integrate the virtual sibling otherwise.
                                int span=previous[5*neighbor+3]==w?1:w;
                                double sibling=0.;
                                for(int iz=0;iz<span;iz++)for(int iy=0;iy<span;iy++)
                                    for(int ix=0;ix<span;ix++){
                                        int cell=(int)old[origin+ix+nx*(iy+ny*iz)];
                                        int pos=cell*levels+l;
                                        den=0.;
                                        for(int j=0;j<n;j++)den+=src[pos+j];
                                        if(den<=0.){valid=0;continue;}
                                        sibling+=src[pos+k]*(total/den);
                                    }
                                value-=dx[d]*sign*(sibling/(span*span*span)-src[base+k]);
                            }
                            diff[r]=valid?value/fabs(dx[h]):NAN;
                        }
                        if(side[m]==-1){
                            int start=center+(r?w:-1)*stride[h];
                            double sum=0.,distance=0.;
                            int empty=0;
                            for(int y=0;y<w;y++)for(int x=0;x<w;x++){
                                int id=(int)old[start+x*stride[(h+1)%3]+y*stride[(h+2)%3]];
                                int offset=id*levels+l;
                                double den=0.;
                                for(int j=0;j<n;j++)den+=src[offset+j];
                                if(den<=0.){empty=1;continue;}
                                sum+=src[offset+k]*(total/den)-src[base+k];
                                distance+=.5*(1.+previous[5*id+3]/w);
                            }
                            if(!empty)diff[r]=sum/distance;
                        }
                    }
                    double u=-diff[0],v=diff[1];
                    if(isnan(u))u=v;
                    if(isnan(v))v=u;
                    slope[h]=u*v>0.?copysign(fmin(fabs(u),fabs(v)),u):0.;
                }
                ground-=slope;
            }
            double bound=.5*(fabs(slope.x)+fabs(slope.y)+fabs(slope.z));
            if(bound>0.)alpha=fmin(alpha,src[base+k]/bound);
            dst[t+k]=dot(slope,shift);
        }
        for(int k=0;k<n;k++)dst[t+k]=src[base+k]+alpha*dst[t+k];
        return;
    }
    double sum=0.;
    for(int z=b.z;z<b.z+b.w;z++)for(int y=b.y;y<b.y+b.w;y++)
        for(int x=b.x;x<b.x+b.w;x++){
            int j=(int)old[(z*ny+y)*nx+x];
            sum+=src[j*levels+l];
        }
    dst[t]=sum/(b.w*b.w*b.w);
}

// Mode 0: integral over the leaf. 1: density. 2: column. 3: peak.
__kernel void amr_move(__global const double *old,__global const double *previous,
        __global const double *box,__global const double *src,__global double *dst,
        int nx,int ny,int cols){
    int t=get_global_id(0),i=t/cols,col=t%cols,mode=(int)src[col];
    int4 b=convert_int4(vload4(0,box+5*i));
    double sum=0.;
    for(int z=b.z;z<b.z+b.w;z++)for(int y=b.y;y<b.y+b.w;y++)
        for(int x=b.x;x<b.x+b.w;x++){
            int j=(int)old[(z*ny+y)*nx+x];
            double val=src[(j+1)*cols+col],w=previous[5*j+3];
            if(mode==0)val/=w*w*w;
            if(mode==2)val/=w;
            sum=mode==3?fmax(sum,val):sum+val;
        }
    if(mode==1)sum/=b.w*b.w*b.w;
    if(mode==2)sum/=b.w*b.w;
    dst[t]=sum;
}
"""



class LeafIndex:
    """Point queries via Morton starts. No host mirror of the finest lattice."""
    def __init__(self,g,keys=None):
        self.shape = g.ids.shape
        self.size = int(np.prod(self.shape))
        self.f = g.factor
        self.keys = self.code(*g.cells[:,:3].T) if keys is None else keys
        self.box = g.cells

    def code(self,x,y,z):
        f = self.f
        base = ((z//f*(self.shape[1]//f)+y//f)*(self.shape[2]//f)+x//f)*f**3
        for j in range(f.bit_length()-1):
            base = base+(((x>>j)&1)+2*((y>>j)&1)+4*((z>>j)&1))*(8**j)
        return base

    def __getitem__(self,key):
        if isinstance(key,tuple) and len(key)==3 and not any(isinstance(k,slice) for k in key):
            return np.searchsorted(self.keys,self.code(*key[::-1]),side='right')-1
        return np.asarray(self)[key]

    def __array__(self,dtype=None,copy=None):
        # Explicit export or reference check only.
        result = np.empty(self.shape,dtype=dtype or np.int32)
        for i,(x,y,z,w) in enumerate(self.box):
            result[z:z+w,y:y+w,x:x+w] = i
        return result

    def astype(self,dtype):
        return np.asarray(self,dtype=dtype)

    def ravel(self):
        return np.asarray(self).ravel()


def rays(g,card,light,r,tau):
    nz,ny,nx = g.ids.shape
    x,y,z = map(P,card.scratch[:3])
    state = np.r_[light.ravel(),np.column_stack((r,tau,g.cells[:,3])).ravel()]
    if state.nbytes>card.sizes[0] or 8*(nz+2)*ny*nx>card.sizes[1]:
        raise ValueError('Недостаточно памяти для трассировки AMR.')
    card.upload(x,state,'amr_rays')
    launch(card,'amr_rays',nx*ny,x,P(card.static['amr_ids']),y,I(nx*ny),I(nz))
    launch(card,'amr_absorb',g.n,y,P(card.static['amr_cells']),z,I(nx),I(ny),I(nz))
    sums = np.empty((g.n,2))
    card.read(y,0,light,'amr_rays')
    card.read(z,0,sums,'amr_absorb')
    if not (np.isfinite(light).all() and np.isfinite(sums).all()):
        raise ArithmeticError('Неустойчивая оптика AMR.')
    return light,sums[:,0],sums[:,1]


class DeviceMap:
    def __init__(self,g,card,old):
        self.g,self.card,self.old = g,card,old

    def levels(self,f,volume):
        g,c = self.g,self.card
        n = len(f.levels)
        old = np.column_stack([q[:,5:] for q in f.q])
        new = np.empty((g.n,n))
        if max(old.nbytes,new.nbytes)>c.static_sizes['cr_population']:
            raise ValueError('Превышен резерв переноса населённостей AMR.')
        src,dst = 'cr_population','cr_amr'
        if getattr(f,'amr_ready',None) is not c:
            c.upload(c.static[src],old,'amr_levels')
        counts = [len(ids) for ids in f.indices] if f.p.s.get('gas_amr_linear') else []
        gradient = P(c.static[dst])
        if counts and f.p.s.get('gas_amr_wls'):
            if 3*old.nbytes>c.static_sizes['cr_wls']:
                raise ValueError('Превышен резерв градиентов AMR.')
            gradient = P(c.static['cr_wls'])
            launch(c,'amr_wls',old.size,self.old,P(c.static['amr_ids']),P(c.static['amr_prev']),
                   P(c.static['amr_cells']),P(c.static[src]),gradient,*map(I,g.ids.shape[::-1]),
                   I(n),*map(I,(counts+[0]*4)[:4]))
            counts[0] *= -1
        launch(c,'amr_levels',new.size,self.old,P(c.static['amr_prev']),P(c.static['amr_cells']),
               P(c.static[src]),P(c.static[dst]),gradient,*map(I,g.ids.shape[::-1]),I(n),*map(I,(counts+[0]*4)[:4]))
        c.read(c.static[dst],0,new,'amr_levels')
        if (not np.isfinite(new).all() or (new<0).any() or
                not np.allclose(volume@old,g.volume@new,rtol=1.e-10,atol=0.)):
            raise ArithmeticError('При переносе AMR нарушен баланс населённостей.')
        c.static[src],c.static[dst] = c.static[dst],c.static[src]
        f.amr_ready = c
        f.cr_amr += 1
        return new

    def transfer(self,gas):
        # One packed pass for all state carried across the same change of topology.
        # Wide CR inventories are tiled to fit the existing scratch allocation.
        g,c = self.g,self.card
        arrays,modes,targets = [],[],[]
        def add(obj,key,mode,values=None):
            x = getattr(obj,key) if values is None else values
            arrays.append(x.reshape(len(x),-1))
            modes.extend([mode]*arrays[-1].shape[1])
            targets.append((obj,key,x.shape[1:]))
        add(gas,'pop',2)
        add(gas,'momentum',2)
        add(gas,'ee',2,gas.ee+gas.sea() if gas.cold_enabled else gas.ee)
        add(gas,'eh',2,gas.eh+.5*gas.mass*gas.speed**2)
        for key in ('absorbed','reflected','injected','escaped','radiation'):
            add(gas,key,2)
        for key in ('peaks','max_z'):
            x = getattr(gas,key)
            add(gas,key,3,x.T)
        if gas.cr is not None:
            add(gas.cr,'values',2)
        cloud = getattr(gas,'cloud',None)
        wave = moved_levels = None
        if cloud is not None:
            add(cloud,'mom',0)
            if cloud.dust is not None:
                add(cloud,'dust',0)
            if cloud.pop is not None:
                add(cloud.pop,'data',0)
                if cloud.pop.momentum is not None:
                    add(cloud.pop,'momentum',0)
                if cloud.pop.s.get('leaf_wave'):
                    wave = cloud.maxwell
                    before = wave.energy()
                    for key in ('u','q','j'):
                        add(wave,key,1)
                    if wave.stokes:
                        add(wave.stokes,'external',0)
                    if wave.pic and wave.pic.fluids:
                        if wave.pic.fluids.spectrum:
                            from photon_memory import remap_device
                            remap_device(wave.pic.fluids.spectrum,g,c,self.old)
                        f = wave.pic.fluids
                        if f.levels and 'cr_amr' in c.static:
                            moved_levels = self.levels(f,wave.vol)
                        for j,x in enumerate(f.q):
                            add(f.q,j,1,x if moved_levels is None else x[:,:5])
        state = np.column_stack(arrays)
        dest = np.empty((g.n,len(modes)))
        width = min(c.sizes[0]//(8*(len(state)+1)),c.sizes[1]//(8*g.n))
        for i in range(0,len(modes),width):
            src = np.vstack((modes[i:i+width],state[:,i:i+width]))
            out = np.empty((g.n,src.shape[1]))
            c.upload(c.scratch[0],src,'amr_move')
            launch(c,'amr_move',out.size,self.old,P(c.static['amr_prev']),P(c.static['amr_cells']),
                   *map(P,c.scratch[:2]),*map(I,g.ids.shape[:0:-1]),I(src.shape[1]))
            c.read(c.scratch[1],0,out,'amr_move')
            dest[:,i:i+width] = out
        if not np.isfinite(dest).all():
            raise ArithmeticError('Нарушен перенос AMR.')
        at = 0
        for (obj,key,shape),x in zip(targets,arrays):
            size = x.shape[1]
            result = dest[:,at:at+size].reshape(g.n,*shape).copy()
            if isinstance(obj,list):
                obj[key] = result
            else:
                setattr(obj,key,result.T if key=='peaks' else result)
            at += size
        if moved_levels is not None:
            f.q = [np.column_stack((q,moved_levels[:,ids])) for q,ids in zip(f.q,f.indices)]
        if wave is not None:
            wave.restore_mesh(before,wave.stokes.external if wave.stokes else None)
        gas.length,gas.area = g.length,g.weight*g.area
        gas.mass = gas.pop.sum(axis=1)*gas.atom
        from plume import ratio
        gas.speed = ratio(np.linalg.norm(gas.momentum,axis=1),gas.mass)
        if gas.cold_enabled:
            gas.ee = np.maximum(0.,gas.ee-gas.sea())
        gas.eh = np.maximum(0.,gas.eh-.5*gas.mass*gas.speed**2)
        gas.pending,gas.light_e = np.zeros((2,g.n))
        gas.state()


def select(g,gas,wave):
    from scipy.constants import epsilon_0,k,e
    import weakref
    c = gas.gpu
    d = ct.c_double
    f = g.factor
    dims = list(map(I,g.ids.shape[::-1]))
    cells = P(c.static['amr_cells'])
    old,new = (P(c.static[x]) for x in ('amr_ids','amr_next'))
    # Seed only on first use, explicit host rebuild or switch of grids.
    if getattr(c,'amr_owner',lambda:None)() is not g.ids:
        if g.ids.size*8>c.static_sizes['amr_ids']:
            raise ValueError('Превышен резерв карты AMR.')
        c.upload(old,g.ids.astype(float),'amr_seed')
        c.upload(cells,np.column_stack((g.cells,g.parent)).astype(float),'amr_seed')
        c.amr_owner = weakref.ref(g.ids)
    v,a,order = map(P,c.scratch[:3])
    data = np.zeros((g.n,10))
    data[:,0],data[:,1] = gas.mass,gas.pressure
    debye = 0.
    if wave is not None:
        if getattr(c,"owners",{}).get("pic_live",lambda:None)() is wave.u:
            order_field = P(c.static["pic_live"])
        else:
            order_field = order
            c.upload(order,np.ascontiguousarray(wave.u),"amr_field")
        if wave.pic:
            data[:,2],data[:,3] = wave.pic.electrons,wave.opt.get('pic_K',300.)
        else:
            data[:,2],data[:,3] = gas.ne,gas.temp
        debye = max(g.spacing)/f*e/np.sqrt(epsilon_0*k)
    c.upload(v,data,'amr_norm')
    launch(c,'amr_input',g.n,v,order_field if wave is not None else order,cells,d(g.spacing[2]/f),d(g.area/(f*f)),
           I(int(wave is not None and bool(wave.pic))),I(wave is not None))
    launch(c,'amr_norm',3,v,a,I(g.n))
    launch(c,'amr_wave',g.n,v,a,old,cells,*dims,d(g.threshold),d(debye))
    fluids = getattr(getattr(getattr(getattr(gas,'cloud',None),'maxwell',None),'pic',None),'fluids',None)
    if fluids:
        c.upload(order,np.column_stack([q[:,0] for q in fluids.q]),'amr_species')
        launch(c,'amr_species',g.n,order,P(c.static['amr_csr']),P(c.static['subfaces']),a,I(g.n),I(len(fluids.q)))
    n = g.ids.size//8
    size = 1<<(n-1).bit_length()
    launch(c,'amr_score',size,v,a,old,cells,order,*dims,I(getattr(g,'stable',False)),I(f),d(g.threshold))
    if size<=128:
        launch(c,'amr_small_sort',1,order,I(size))
    for level in range(1,size.bit_length() if size>128 else 1):
        for j in reversed(range(level)):
            launch(c,'amr_sort',size,order,I(1<<level),I(1<<j))
    stride = 1+(f**3-1)//7
    active = P(c.static['amr_active'])
    launch(c,'amr_clear',stride*g.parents,v)
    launch(c,'amr_mark',1,order,v,active,old,cells,*dims,I(f),I(stride),I(g.limit),I(n),I(g.n))
    return assemble(g,c)


def initial(g,card):
    from types import SimpleNamespace
    g.ids = SimpleNamespace(shape=tuple(g.factor*x for x in g.shape),size=g.factor**3*g.parents)
    stride = 1+(g.factor**3-1)//7
    launch(card,'amr_clear',stride*g.parents,P(card.scratch[0]))
    card.upload(card.static['amr_active'],np.array([g.parents],np.int32),'amr_initial')
    assemble(g,card)


def assemble(g,c):
    import weakref
    d,f = ct.c_double,g.factor
    dims = list(map(I,g.ids.shape[::-1]))
    cells,old,new = (P(c.static[x]) for x in ('amr_prev','amr_ids','amr_next'))
    stride = 1+(f**3-1)//7
    v,a,order = map(P,c.scratch[:3])
    n = g.parents+7*min(g.limit,g.parents*((f**3-1)//7))
    active = P(c.static['amr_active'])
    if (40*n>c.static_sizes['amr_cells'] or (1+26*n)*8>c.static_sizes['amr_csr'] or
            g.ids.size*8>c.static_sizes['amr_ids'] or g.ids.size*8>c.static_sizes['amr_next'] or
            (11+54*n+g.ids.size)*8>c.static_sizes.get('pic_grid',c.sizes[0]) or
            6*n*16>c.static_sizes['subfaces']):
        raise ValueError('Превышен резерв листьев AMR.')
    launch(c,'amr_offsets',1,v,I(g.parents),I(stride))
    launch(c,'amr_expand',g.parents,v,cells,active,*map(d,(*g.shape[:0:-1],f,stride)))
    launch(c,'amr_paint',n,cells,new,active,*dims[:2])
    launch(c,'amr_neighbours',3*n,cells,new,a,active,*dims)
    launch(c,'amr_links',1,cells,a,order,active,*dims,d(g.area),I(f),*map(d,g.spacing))
    packed = P(c.static.get('pic_grid',c.scratch[0]))
    launch(c,'amr_metric',g.ids.size,cells,new,packed,active,*dims,I(f),*map(d,g.spacing))
    graph = P(c.static['amr_csr'])
    launch(c,'amr_graph',1,order,packed,graph,active,I(g.ids.size),P(c.static['subfaces']))
    launch(c,'amr_snapshot',6*n,cells,order,a,active,I(f))
    # Only after all topology kernels have run do host consumers see this epoch.
    result = np.empty(1,np.int32)
    c.read(active,0,result,'amr_epoch')
    if not result[0]:
        return None
    if not g.parents<=result[0]<=n:
        raise ArithmeticError('Ошибка бюджета AMR.')
    n = int(result[0])
    view = np.empty(1+42*n,np.int32)
    c.read(a,0,view,'amr_snapshot')
    box = view[1:1+6*n].reshape(n,6)
    info = view[1+6*n:1+6*n+6*view[0]].reshape(-1,6)
    faces = np.column_stack((info[:,:4],info[:,4:].copy().view(np.float64)))
    g._marks = None
    g.cells,g.parent = box[:,:4].astype(int),box[:,4].astype(int)
    g.ids = LeafIndex(g,box[:,5].copy())
    c.static['amr_cells'],c.static['amr_prev'] = c.static['amr_prev'],c.static['amr_cells']
    c.static['amr_ids'],c.static['amr_next'] = c.static['amr_next'],c.static['amr_ids']
    c.amr_owner = weakref.ref(g.ids)
    g.finish(None,faces,DeviceIncidence(c,n,len(faces),g.ids))
    c.owners['subfaces'] = weakref.ref(g.links)
    if 'pic_grid' in c.static:
        c.owners['pic_grid'] = weakref.ref(g.cells)
    return DeviceMap(g,c,old)


class DeviceIncidence:
    def __init__(self,c,n,m,owner):
        self.card,self.n,self.m,self.owner = c,n,m,owner

    def snapshot(self):
        from scipy.sparse import csr_matrix
        if self.card.amr_owner() is not self.owner:
            raise RuntimeError('Устаревшая матрица связей AMR.')
        n = self.n
        csr = np.empty(1+26*n)
        self.card.read(self.card.static['amr_csr'],0,csr,'amr_graph')
        ptr = csr[:n+1].astype(np.int32)
        pairs = csr[2*n+1:2*n+1+2*ptr[-1]].reshape(-1,2)
        return csr_matrix((pairs[:,1].copy(),pairs[:,0].astype(np.int32),ptr),shape=(n,self.m))


def transport(g,card,density):
    n,width = density.shape
    src,flux,dst = map(P,card.scratch[:3])
    graph,faces = (P(card.static[x]) for x in ('amr_csr','subfaces'))
    out = np.empty((n+1,width))
    if any(a>b for a,b in zip((density.nbytes,len(g.a)*width*8,out.nbytes),card.sizes)):
        raise ValueError('Недостаточно места для потоков AMR.')
    card.upload(src,np.ascontiguousarray(density),'subfaces')
    launch(card,'subfaces',len(g.a),src,flux,ct.c_double(n),ct.c_double(width),faces)
    launch(card,'amr_divergence',n*width,graph,flux,dst,I(n),I(width))
    launch(card,'amr_summary',width,graph,flux,faces,dst,I(n),I(width))
    card.read(dst,0,out,'amr_divergence')
    if not np.isfinite(out).all():
        raise ArithmeticError('Ошибка суммирования потоков на GPU.')
    return out[:-1],out[-1]


def project(g,rhs,distance,E):
    card = g._incidence.card
    n,m = len(rhs),len(E)
    data,x,y = map(P,card.scratch[:3])
    graph,faces = (P(card.static[name]) for name in ('amr_csr','subfaces'))
    if card.amr_owner() is not g.ids or (2*n+2*m+1)*8>card.sizes[0]:
        raise ValueError('Проверьте поколение сетки и резерв проекции AMR.')
    card.upload(data,np.r_[rhs,distance,E],'amr_relax')
    norm = np.empty(1)
    for step in range(2048):
        launch(card,'amr_relax',n,graph,faces,data,x,y,I(n),I(m),I(not step))
        x,y = y,x
        if step in (0,3,7,15) or (step+1)%32==0:
            launch(card,'amr_defect',1,data,I(n),I(m))
            card.read(data,(2*n+2*m)*8,norm,'amr_defect')
            if norm[0]<=1.e-20:
                launch(card,'amr_lift',m,faces,data,x,I(n),I(m))
                card.read(data,(n+m)*8,E,'amr_lift')
                return
    raise ArithmeticError('После изменения AMR проекция Гаусса не сошлась.')
