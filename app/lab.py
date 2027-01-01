"""CAD field monitors, periodic radiation, heat and design studies. Coordinates XYZ in nm."""
import math
import numpy as np
import volume
import floquet
from solver import yee_boundary

def check(c,ws):
    a=c['lab']
    offsets,smooth=yee_boundary(a)
    registrations=floquet.origin_offsets(a,offsets)
    spectra_only=a.get('floquet_spectra_only',False)
    if type(spectra_only) is not bool or spectra_only and a['kind']!='floquet':
        raise ValueError('Режим без карты подходит для спектра Флоке.')
    if a['kind']!='floquet' and (any(offsets) or smooth):
        raise ValueError('Настройки границ Йи доступны в расчёте порядков Флоке.')
    if a.get('loss_gpu') is not None and (type(a['loss_gpu'])!=int or not 0<=a['loss_gpu']<=1024):
        raise ValueError('Выберите адаптер OpenCL для карты потерь.')
    if spectra_only and a.get('loss_gpu') is not None:
        raise ValueError('Для спектра без карты потерь работает Meep на CPU.')
    if a['kind']=='floquet':
        axes = c.get('axes',[])
        if any(axis['index']!=-1 or axis['key'] not in ('theta','phi') for axis in axes):
            raise ValueError('Для спектра Флоке используйте оси угла падения и азимута.')
        if len(registrations)*len(ws)*math.prod(axis['count'] for axis in axes)>floquet.MAX_RUNS:
            raise ValueError('Серия Флоке допускает до 128 прогонов с учётом сдвигов сетки.')
    elif c['axes'] or len(ws)!=1:
        raise ValueError('Для анализа выберите одну длину волны без осей серии.')
    if a['kind']=='inverse':
        i=a['index']
        if not 0<=i<len(c['objects']) or not c['objects'][i]['enabled'] or a['metric'] not in ('A','R','T') or a['key'] not in ('a','b','h','x','y','z','rz'):raise ValueError('Выберите активный объект и параметр.')
        if not 3<=a['budget']<=40 or not volume.number(a['lo'])<volume.number(a['hi']) or not 0<=a['target']<=1:raise ValueError('Проверьте границы, цель и бюджет поиска.')
        return
    dims=volume.bounds(c)
    if a['kind'] not in ('field','floquet','heat','charge') or not spectra_only and (
            math.prod(dims)>120000 or min(dims)<2):
        raise ValueError('Карта поля требует от двух узлов по оси и до 120 000 ячеек в сцене. Для спектра Флоке можно отключить карту.')
    if not 0<volume.number(a['I']):raise ValueError('Задайте интенсивность в Вт/м².')
    if a['kind'] in ('heat','charge'):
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
    def __init__(self,mp,s,f,z,r,t,index=0,capture_volume=True):
        self.mp=mp;self.s=s;self.c=s['illum'];self.f=f;self.z=z
        dims=volume.bounds(self.c) if capture_volume else volume.lattice_shape(self.c)
        self.ports=[r,t];self.xyz=[(np.arange(n)+.5)*self.c['dx']/1000 for n in dims]
        self.xyz[0]-=s['px']/2000;self.xyz[1]-=s['py']/2000;self.xyz[2]+=z
        # Port sampling follows Maxwell's lattice. Keep volume sampling on the
        # CAD centres so field maps and integrals still align with material tags.
        self.monitor_xy=[((np.arange(round(s[axis]/s['dx']))+.5)*s['dx']-s[axis]/2)/1000
                         for axis in ('px','py')]
        offsets,_=yee_boundary(self.c.get('lab',{}))
        self.offset=tuple(o*s['dx']/1000 for o in offsets)
        self.xyz=[axis+shift for axis,shift in zip(self.xyz,self.offset)]
        self.index,self.capture_volume = index,capture_volume
        self.reference_carrier=None
    def add(self,sim,sample):
        mp=self.mp;self.components=[mp.Ex,mp.Ey,mp.Ez];d=self.c['depth']/1000
        self.probes=[sim.add_dft_fields(self.components,self.f,0,1,center=mp.Vector3(z=h),size=mp.Vector3(self.s['px']/1000,self.s['py']/1000,length),decimation_factor=1)
            for h,length in [(self.ports[0],0),(self.ports[1],0)]+([(self.z+self.offset[2]+d/2,d)] if sample and self.capture_volume else [])]
    def volume_field(self,sim,probe,meta):
        interpolation=[]
        # Yee readout can straddle the CAD centres by half a step.
        for axis,(raw,v) in enumerate(zip(meta,self.xyz)):
            raw=np.asarray(raw)
            hi=np.clip(np.searchsorted(raw,v),1,len(raw)-1)
            shape=[1]*3
            shape[axis]=-1
            weight=np.clip((v-raw[hi-1])/(raw[hi]-raw[hi-1]),0,1).reshape(shape)
            interpolation.append((hi,weight))
        field=np.empty((len(self.components),*(len(v) for v in self.xyz)),dtype=np.complex128)
        for index,component in enumerate(self.components):
            value=sim.get_dft_array(probe,component,0)
            for axis,(hi,weight) in enumerate(interpolation):
                value=value.take(hi-1,axis)*(1-weight)+value.take(hi,axis)*weight
            field[index]=value
        return field

    def read(self,sim,sample):
        arrays=[]
        volume_field=None
        for i,p in enumerate(self.probes):
            meta=sim.get_array_metadata(dft_cell=p)
            if i==2:
                volume_field=self.volume_field(sim,p,meta)
                continue
            ids=[np.searchsorted((np.asarray(grid)[1:]+np.asarray(grid)[:-1])/2,v) for grid,v in zip(meta,self.monitor_xy)]
            port=np.ix_(*ids)
            arrays.append(np.stack([sim.get_dft_array(p,k,0)[port] for k in self.components]))
            if i==0:self.xy=[np.asarray(meta[j])[ids[j]] for j in (0,1)]
        if not sample:self.blank=arrays;return
        c=self.c;w=self.s['wavelengths'][self.index];d=volume.direction(c,w)
        if self.reference_carrier is not None:
            x,y=self.xy
            phase=np.exp(2j*np.pi*(x[:,None]*d['kx']+y*d['ky']))
            self.blank=[a[:,None,None]*phase for a in self.reference_carrier]
        orders,reference = floquet.amplitudes(*self.xy,c['px']/1000,c['py']/1000,self.f,d,c['pol'],
                                              self.blank,arrays,offset=self.offset)
        self.s['orders']=orders
        self.s['planes_nm']=[1000*(p-self.z) for p in self.ports]
        if volume_field is not None:
            volume_field/=reference
            self.s['E']=volume_field

    def use_folded_reference(self,probe):
        """Expand a vacuum Bloch carrier from its smaller periodic cross-section."""
        d=volume.direction(self.c,self.s['wavelengths'][self.index])
        x,y=probe.xy
        phase=np.exp(-2j*np.pi*(x[:,None]*d['kx']+y*d['ky']))
        self.reference_carrier=[np.mean(field*phase,axis=(1,2)) for field in probe.blank]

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

def loss_maps(field,loss,factor,gpu_index=None):
    if gpu_index is None:
        strength=(abs(field)**2).sum(axis=0)
        return strength,strength*loss*factor,'CPU'
    from particle_gpu import GPU
    n=loss.size
    gpu=GPU(gpu_index,1,loss_rows=n)
    try:
        components=field.reshape(3,n).T
        packed=np.column_stack((components.real,components.imag,loss.ravel()))
        maps=gpu.run('dielectric_loss',n,[factor],[packed],2*n).reshape(n,2).T
        return maps[0].reshape(loss.shape),maps[1].reshape(loss.shape),gpu.name
    finally:
        gpu.close()


def material_losses(c,media,tags,index):
    """Keep one map of material IDs, shared by every filtered loss map."""
    identifiers=np.zeros(tags.shape,dtype=np.int32)
    loss=np.zeros(tags.shape)
    materials={}
    for j,nk in media.items():
        n,k=nk[index]
        obj=c['objects'][j]
        key=obj.get('mat') or (n,k)
        if key not in materials:
            label=obj.get('mat') or f'n={n:g}, k={k:g}'
            materials[key]=dict(id=len(materials)+1,label=label,n=n,k=k,objects=[])
        material=materials[key]
        material['objects'].append(obj.get('name',str(j+1)))
        mask=tags==j+1
        identifiers[mask]=material['id']
        loss[mask]=2*n*k
    return identifiers,loss,list(materials.values())


def finish(s,row,notes):
    c=s['illum'];a=c['lab'];E=s['E'];w=s['wavelengths'][0]
    tags=volume.solid(c)[0]
    ids,loss,materials=material_losses(c,s['media'],tags,0)
    power,Q,device=loss_maps(E,loss,2*np.pi/(w*1e-9)*a['I'],a.get('loss_gpu'))
    data={'F':power,'Q':Q}
    for j,axis in enumerate('xyz'):
        data['E'+axis]=abs(E[j]);data['φ'+axis]=np.angle(E[j])
    incoming=a['I']*c['px']*c['py']*1.e-18*math.cos(math.radians(row['theta']))
    integrated=np.bincount(ids.ravel(),weights=Q.ravel(),minlength=len(materials)+1)*(c['dx']*1.e-9)**3
    for material in materials:
        watts=float(integrated[material['id']])
        material.update(watts=watts,A=watts/incoming)
    volume_a=float(integrated.sum()/incoming)
    out=dict(orders=[order[:6] for order in s['orders']],complex_orders=s['orders'],
             order_columns=floquet.ORDER_COLUMNS,planes_nm=s['planes_nm'],wavelength=w,
             maps={k:v.ravel().tolist() for k,v in data.items()},volumeA=volume_a,loss_device=device,
             material_ids=ids.ravel().tolist(),materials=materials,
             balance={**floquet.power_balance(s['orders'],row),'flux_a':row['A'],'residual':row['A']-volume_a})
    if abs(out['volumeA']-row['A'])>.02:notes.append('Объёмное поглощение и баланс потоков различаются более чем на 0,02. Уточните сетку.')
    for j,k in enumerate('RT'):
        if abs(sum(v[4+j] for v in out['orders'])-row[k])>.01:notes.append('Сумма порядков '+k+' отклоняется от потока более чем на 0,01.')
    if a['kind'] in ('heat','charge'):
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

