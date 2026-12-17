"""CAD field monitors, periodic radiation, heat and design studies. Coordinates XYZ in nm."""
import math
import numpy as np
import volume

def check(c,ws):
    a=c['lab']
    if c['axes'] or len(ws)!=1:raise ValueError('Для анализа выберите одну длину волны без осей серии.')
    if a['kind']=='inverse':
        i=a['index']
        if not 0<=i<len(c['objects']) or not c['objects'][i]['enabled'] or a['metric'] not in ('A','R','T') or a['key'] not in ('a','b','h','x','y','z','rz'):raise ValueError('Выберите активный объект и параметр.')
        if not 3<=a['budget']<=40 or not volume.number(a['lo'])<volume.number(a['hi']) or not 0<=a['target']<=1:raise ValueError('Проверьте границы, цель и бюджет поиска.')
        return
    dims=volume.bounds(c)
    if a['kind'] not in ('field','heat','charge') or math.prod(dims)>120000 or min(dims)<2:raise ValueError('Карта поля требует 2 или более узлов по каждой оси и до 120 000 в сцене.')
    if not 0<volume.number(a['I']):raise ValueError('Задайте интенсивность в Вт/м².')
    if a['kind']!='field':
        if not 0<volume.number(a['K']) or not 0<a['T0']<1200 or not 0<=a['yield']<=1:raise ValueError('Проверьте теплопроводность, температуру и квантовый выход.')
        if math.prod(map(len,refinement(c)))>180000:raise ValueError('Слишком мелкая тепловая сетка. Допускается 180 000 ячеек.')

def mesh(o,xyz,R):
    tri=np.asarray(o['tri'],float).reshape(-1,3,3)*[o['a']/2,o['b']/2,o['h']/2]@R.T
    x,y,z=[u.ravel() for u in xyz]
    hit=np.zeros((len(x)+1,len(y),len(z)),bool)
    # Parallel +X rays, infinitesimal off-edge perturbation.
    y=y+o['b']*1.23e-10;z=z+o['h']*2.39e-10
    for A,B,C in tri:
        u=B-A;v=C-A;det=u[1]*v[2]-u[2]*v[1]
        if abs(det)<1e-20:continue
        j,k=np.searchsorted(y,[min(A[1],B[1],C[1]),max(A[1],B[1],C[1])])
        l,m=np.searchsorted(z,[min(A[2],B[2],C[2]),max(A[2],B[2],C[2])])
        if j==k or l==m:continue
        Y,Z=y[j:k,None]-A[1],z[l:m]-A[2]
        s=(Y*v[2]-Z*v[1])/det;t=(Z*u[1]-Y*u[2])/det
        J,L=np.nonzero((s>=0)&(t>=0)&(s+t<1))
        hit[np.searchsorted(x,A[0]+s[J,L]*u[0]+t[J,L]*v[0]),J+j,L+l]^=True
    return np.bitwise_xor.accumulate(hit[:-1].astype(np.int32),axis=0).astype(bool)

def poly(o,x,y):
    mask=np.zeros(x.shape,bool)
    for points in o['paths']:
        part=np.zeros_like(mask)
        for (u,v),(r,s) in zip(points,points[1:]+points[:1]):
            if s!=v:part^=((y>=v)!=(y>=s))&(x<u+(y-v)*(r-u)/(s-v))
        mask|=part
    return mask

class Probes:
    def __init__(self,mp,s,f,z,r,t):
        self.mp=mp;self.s=s;self.c=s['illum'];self.f=f;self.z=z
        self.ports=[r,t];self.xyz=[(np.arange(n)+.5)*self.c['dx']/1000 for n in volume.bounds(self.c)]
        self.xyz[0]-=s['px']/2000;self.xyz[1]-=s['py']/2000;self.xyz[2]+=z
    def add(self,sim,sample):
        mp=self.mp;self.components=[mp.Ex,mp.Ey,mp.Ez];d=self.c['depth']/1000
        self.probes=[sim.add_dft_fields(self.components,self.f,0,1,center=mp.Vector3(z=h),size=mp.Vector3(self.s['px']/1000,self.s['py']/1000,length),decimation_factor=1)
            for h,length in [(self.ports[0],0),(self.ports[1],0)]+([(self.z+d/2,d)] if sample else [])]
    def read(self,sim,sample):
        arrays=[]
        for i,p in enumerate(self.probes):
            meta=sim.get_array_metadata(dft_cell=p)
            ids=[np.searchsorted((np.asarray(grid)[1:]+np.asarray(grid)[:-1])/2,v) for grid,v in zip(meta,self.xyz[:3 if i==2 else 2])]
            E=np.stack([sim.get_dft_array(p,k,0) for k in self.components])
            if i==2:
                # The Yee readout can straddle the CAD centres by half a step.
                for axis,(raw,v) in enumerate(zip(meta,self.xyz),1):
                    raw=np.asarray(raw)
                    hi=np.clip(np.searchsorted(raw,v),1,len(raw)-1)
                    shape=[1]*4;shape[axis]=-1
                    w=np.clip((v-raw[hi-1])/(raw[hi]-raw[hi-1]),0,1).reshape(shape)
                    E=E.take(hi-1,axis)*(1-w)+E.take(hi,axis)*w
                arrays.append(E)
            else:arrays.append(E[(slice(None),*np.ix_(*ids))])
            if i==0:self.xy=[np.asarray(meta[j])[ids[j]] for j in (0,1)]
        if not sample:self.blank=arrays;return
        c=self.c;w=self.s['wavelengths'][0];d=volume.direction(c,w)
        x,y=self.xy
        phase=np.exp(-2j*np.pi*(x[:,None]*d['kx']+y*d['ky']))
        def coeff(E):return np.fft.fft2(E*phase)/(len(x)*len(y))
        energy=lambda F:(abs(F)**2).sum(axis=0)
        ref=[energy(coeff(E))[0,0] for E in self.blank]
        if min(ref)<1.e-24:raise ValueError('Нулевой опорный сигнал на экране.')
        self.s['E']=arrays[2]/np.sqrt(ref[0])
        R=energy(coeff(arrays[0]-self.blank[0]))/ref[0];T=energy(coeff(arrays[1]))/ref[1]
        orders=[]
        for m in np.rint(np.fft.fftfreq(len(x))*len(x)).astype(int):
            for n in np.rint(np.fft.fftfreq(len(y))*len(y)).astype(int):
                u=(d['kx']+m*1000/c['px'])/self.f;v=(d['ky']+n*1000/c['py'])/self.f
                q=math.hypot(u,v)
                if q>=1:continue
                factor=math.sqrt(1-q*q)/math.cos(math.radians(d['theta']))
                orders.append([int(m),int(n),math.degrees(math.asin(q)),math.degrees(math.atan2(v,u)),float(R[m,n]*factor),float(T[m,n]*factor)])
        self.s['orders']=orders

def refinement(c):
    a=c['lab'];ratio=a['factor']
    if ratio not in (1,2,3):raise ValueError('Уточнение ×1, ×2 или ×3.')
    o=c['objects'][a['index']] if ratio>1 else None
    return [np.where(abs((np.arange(n)+.5)*c['dx']-offset-o[k])<=o[L]/2,ratio,1) if o else np.ones(n,int)
            for n,k,L,offset in zip(volume.bounds(c),'xyz','abh',[c['px']/2,c['py']/2,0])]

def thermal(c,Q):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import cg,LinearOperator
    a=c['lab'];width=[];pos=[];source=Q
    for axis,rep in enumerate(refinement(c)):
        source=np.repeat(source,rep,axis=axis)
        h=np.repeat(c['dx']/rep,rep)
        width.append(h*1e-9);pos.append((h.cumsum()-h/2-[c['px']/2,c['py']/2,0][axis]).tolist())
    dx,dy,dz=np.ix_(*width);cell=dx*dy*dz
    ids=np.arange(source.size).reshape(source.shape)
    rows=[];cols=[];vals=[]
    for axis,h in enumerate((dx,dy,dz)):
        g=a['K']*cell/h*2/(h+np.roll(h,-1,axis))
        peer=np.roll(ids,-1,axis)
        if axis==2:g[:,:,-1]=0
        for u,v in [(ids,peer),(peer,ids)]:
            rows.extend([u.ravel()]*2);cols.extend([u.ravel(),v.ravel()]);vals.extend([g.ravel(),-g.ravel()])
    floor=ids[:,:,-1].ravel()
    rows.append(floor);cols.append(floor);sink=(2*a['K']*cell[:,:,-1]/dz.ravel()[-1]**2).ravel();vals.append(sink)
    M=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(ids.size,ids.size)).tocsr()
    b=(source*cell).ravel();diag=M.diagonal()
    sol,err=cg(M,b,M=LinearOperator(M.shape,lambda u:u/diag),maxiter=3000,**({'rtol':1e-9} if 'rtol' in __import__('inspect').signature(cg).parameters else {'tol':1e-9}))
    if err:raise ValueError('Тепловой расчёт не сошёлся.')
    return pos,sol.reshape(source.shape)+a['T0'],float(np.average(sol,weights=cell.ravel())+a['T0']),float(sol[floor]@sink)

def finish(s,row,notes):
    c=s['illum'];a=c['lab'];E=s['E'];w=s['wavelengths'][0]
    tags=volume.solid(c)[0];loss=np.zeros(tags.shape)
    for j,nk in s['media'].items():
        n,k=nk[0];loss[tags==j+1]=2*n*k
    power=(abs(E)**2).sum(axis=0)
    Q=power*loss*2*np.pi/(w*1e-9)*a['I']
    data={'F':power,'Q':Q}
    for j,axis in enumerate('xyz'):
        data['E'+axis]=abs(E[j]);data['φ'+axis]=np.angle(E[j])
    out=dict(orders=s['orders'],maps={k:v.ravel().tolist() for k,v in data.items()},volumeA=float(Q.mean()*c['depth']*1e-9/a['I']/math.cos(math.radians(row['theta']))))
    if abs(out['volumeA']-row['A'])>.02:notes.append('Объёмное поглощение и баланс потоков различаются более чем на 0,02. Уточните сетку.')
    for j,k in enumerate('RT'):
        if abs(sum(v[4+j] for v in out['orders'])-row[k])>.01:notes.append('Сумма порядков '+k+' отклоняется от потока более чем на 0,01.')
    if a['kind']!='field':
        pos,temp,mean,sink=thermal(c,Q)
        out.update(pos=pos,mean=mean,sink=sink);out['maps']['T']=temp.ravel().tolist()
        if a['kind']=='charge':
            import charge
            G=Q.mean(axis=(0,1))*a['yield']*w*1e-9/1.98644586e-25/1e6
            result=charge.run(dict(temperature=mean,ni=a['ni'],eps_r=a['eps'],mu_n=a['mn'],mu_p=a['mp'],tau_n=a['tau'],tau_p=a['tau'],g=0,alpha=0,nodes=121,generation=G,zones=[dict(nm=c['depth']/2,dop=-a['NA']),dict(nm=c['depth']/2,dop=a['ND'])],vmin=0,vmax=.4,count=5,sample=0))
            out.update(jsc=result['jsc'],jgen=result['jgen'],G=G.tolist(),iv=result['iv']);notes.extend(result['warnings'])
    return out

def inverse(spec,c,report):
    check(c,spec['wavelengths'])
    a=c['lab'];i=a['index'];key=a['key'];budget=a['budget'];lo=a['lo'];hi=a['hi']
    history=[];best=None;notes=[]
    for j in range(budget):
        if j<3:v=[lo,hi,(lo+hi)/2][j]
        else:
            pts=sorted(history)
            left,right=max(zip(pts,pts[1:]),key=lambda pair:(pair[1][0]-pair[0][0])/(.05+min(p[2] for p in pair)))
            v=(left[0]+right[0])/2
        trial={**c,'objects':c['objects'].copy()};trial.pop('lab')
        trial['objects'][i]={**c['objects'][i],key:v}
        res=volume.solve(spec,trial,lambda pct,msg,*_:report((100*j+pct)/budget,f'Поиск {j+1}/{budget} · '+msg))
        row=res['rows'][0];value=row[a['metric']];error=abs(value-a['target'])
        history.append([v,value,error]);notes.extend(res['warnings'])
        if best is None or error<best[0]:best=(error,v,row)
    return dict(rows=[best[2]],warnings=list(dict.fromkeys(notes)),analysis=dict(history=history,key=key,index=i,best=best[1],metric=a['metric']))

