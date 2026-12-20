"""OpenCL octree selection, balance, topology and conservative transfers.

Two persistent finest-lattice maps alternate generations. The host mirrors
the accepted mesh for the gas/diagnostic API, never the ranking or trials.
"""
import ctypes as ct
import numpy as np
from particle_gpu import P,I
from kinetic_gpu import launch

NAMES = ('amr_rays','amr_absorb','amr_small_sort','amr_graph','amr_metric','amr_clear','amr_norm','amr_wave','amr_score','amr_sort','amr_mark','amr_offsets',
         'amr_paint','amr_links','amr_move')
KERNELS = r"""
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
        __global int *marks,int nx,int ny,int nz,int f,int stride,int limit,int count){
    int3 n=(int3)(nx,ny,nz);
    int used=0;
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
                    vstore4(nodes[j],used++,marks+1);
                }
                break;
            }
        }
    }
    marks[0]=used;
}
__kernel void amr_offsets(__global double *flags,int roots,int stride){
    int offset=0;
    for(int i=0;i<roots;i++){
        flags[i*stride]=offset;
        offset++;
        for(int j=1;j<stride;j++)offset+=7*(int)flags[i*stride+j];
    }
}
__kernel void amr_paint(__global const double *box,__global double *ids,int nx,int ny){
    int4 b=convert_int4(vload4(0,box+5*get_global_id(0)));
    for(int z=b.z;z<b.z+b.w;z++)for(int y=b.y;y<b.y+b.w;y++)
        for(int x=b.x;x<b.x+b.w;x++)ids[(z*ny+y)*nx+x]=get_global_id(0);
}
__kernel void amr_links(__global const double *box,__global const double *nb,
    __global double *links,int n,int nx,int ny,int nz,double area,int f,double dx,double dy,double dz){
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
                         int n,int m,__global int *subfaces){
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
        __global double *G,int n,int nx,int ny,int nz,int f,double dx,double dy,double dz){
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

__kernel void amr_move(__global const double *old,__global const double *box,
        __global const double *src,__global double *dst,int nx,int ny,int cols,double dz,int peaks){
    int t=get_global_id(0),i=t/cols;
    int4 b=convert_int4(vload4(0,box+5*i));
    double sum=0.;
    for(int z=b.z;z<b.z+b.w;z++)for(int y=b.y;y<b.y+b.w;y++)
        for(int x=b.x;x<b.x+b.w;x++){
            double val=src[(int)old[(z*ny+y)*nx+x]*cols+t%cols];
            sum=peaks?fmax(sum,val):sum+val;
        }
    dst[t]=peaks?sum:sum*dz/(b.w*b.w);
}
"""



class LeafIndex:
    """Point queries via Morton starts. No host mirror of the finest lattice."""
    def __init__(self,g):
        self.shape = g.ids.shape
        self.size = int(np.prod(self.shape))
        self.f = g.factor
        self.keys = self.code(*g.cells[:,:3].T)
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

    def apply(self,values,peaks=False):
        g,c = self.g,self.card
        dest = np.empty((g.n,values.shape[1]))
        width = min(c.sizes[0]//(8*len(values)),c.sizes[1]//(8*g.n))
        for i in range(0,values.shape[1],width):
            src = np.ascontiguousarray(values[:,i:i+width],float)
            out = np.empty((g.n,src.shape[1]))
            c.upload(c.scratch[0],src,'amr_move')
            launch(c,'amr_move',out.size,self.old,P(c.static['amr_cells']),*map(P,c.scratch[:2]),
                   *map(I,g.ids.shape[:0:-1]),I(src.shape[1]),ct.c_double(g.spacing[2]/g.factor),I(peaks))
            c.read(c.scratch[1],0,out,'amr_move')
            dest[:,i:i+width] = out
        if not np.isfinite(dest).all():
            raise ArithmeticError('Нарушен перенос AMR.')
        return dest

    def __matmul__(self,x):
        return self.apply(x)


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
    data[:,0],data[:,1] = gas.mass/g.length,gas.pressure
    debye = 0.
    if wave is not None:
        data[:,4:] = wave.u.sum(axis=1)
        if wave.pic:
            data[:,2],data[:,3] = wave.pic.electrons/g.volume,wave.opt.get('pic_K',300.)
        else:
            data[:,2],data[:,3] = gas.ne,gas.temp
        debye = max(g.spacing)/f*e/np.sqrt(epsilon_0*k)
    c.upload(v,data,'amr_norm')
    launch(c,'amr_norm',3,v,a,I(g.n))
    launch(c,'amr_wave',g.n,v,a,old,cells,*dims,d(g.threshold),d(debye))
    n = g.ids.size//8
    size = 1<<(n-1).bit_length()
    launch(c,'amr_score',size,v,a,old,cells,order,*dims,I(getattr(g,'stable',False)),I(f),d(g.threshold))
    if size<=128:
        launch(c,'amr_small_sort',1,order,I(size))
    for level in range(1,size.bit_length() if size>128 else 1):
        for j in reversed(range(level)):
            launch(c,'amr_sort',size,order,I(1<<level),I(1<<j))
    stride = 1+(f**3-1)//7
    marks = np.empty(1+4*g.limit,np.int32)
    launch(c,'amr_clear',stride*g.parents,v)
    launch(c,'amr_mark',1,order,v,a,*dims,I(f),I(stride),I(g.limit),I(n))
    c.read(a,0,marks,'amr_mark')
    if not 0<=marks[0]<=g.limit:
        raise ArithmeticError('Ошибка бюджета AMR.')
    chosen = {tuple(map(int,row[::-1])) for row in marks[1:1+4*marks[0]].reshape(-1,4)}
    if chosen==g.marks:
        return None
    n = g.parents+7*len(chosen)
    if 40*n>c.static_sizes['amr_cells']:
        raise ValueError('Превышен резерв листьев AMR.')
    launch(c,'amr_offsets',1,v,I(g.parents),I(stride))
    launch(c,'expand_tree',g.parents,v,cells,*map(d,(*g.shape[:0:-1],f,stride)))
    launch(c,'amr_paint',n,cells,new,*dims[:2])
    launch(c,'leaf_faces',3*n,cells,new,a,*dims,I(5))
    launch(c,'amr_links',1,cells,a,order,I(n),*dims,d(g.area),I(f),*map(d,g.spacing))
    packed = P(c.static.get('pic_grid',c.scratch[0]))
    launch(c,'amr_metric',g.ids.size,cells,new,packed,I(n),*dims,I(f),*map(d,g.spacing))
    launch(c,'amr_graph',1,order,packed,a,I(n),I(g.ids.size),P(c.static['subfaces']))
    csr = np.empty(1+26*n)
    c.read(a,0,csr,'amr_graph')
    ptr = csr[:n+1].astype(np.int32)
    pairs = csr[2*n+1:2*n+1+2*ptr[-1]].reshape(-1,2)
    box,links = np.empty((n,5)),np.empty(1+30*n)
    c.read(cells,0,box,'amr_paint')
    c.read(order,0,links,'amr_links')
    g.marks = chosen
    g.cells,g.parent = box[:,:4].astype(int),box[:,4].astype(int)
    g.ids = LeafIndex(g)
    c.static['amr_ids'],c.static['amr_next'] = c.static['amr_next'],c.static['amr_ids']
    c.amr_owner = weakref.ref(g.ids)
    from scipy.sparse import csr_matrix
    faces = links[1:1+5*int(links[0])].reshape(-1,5)
    incidence = csr_matrix((pairs[:,1].copy(),pairs[:,0].astype(np.int32),ptr),shape=(n,len(faces)))
    g.finish(None,faces,incidence)
    c.owners['subfaces'] = weakref.ref(g.links)
    if 'pic_grid' in c.static:
        c.owners['pic_grid'] = weakref.ref(g.cells)
    return DeviceMap(g,c,old)
