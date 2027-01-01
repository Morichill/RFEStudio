"""Finite-volume CSG front end for the paired, periodic Meep solver."""
import math, itertools
import solver

SHAPES=('box','cylinder','ellipsoid','cone','pyramid','ring')
KEYS=('x','y','z','a','b','h','rx','ry','rz','wall','n','k')
GLOBAL=('theta','phi','kx','ky','px','py','dx','r','t','pad','pml','depth','decay')

def number(v):
    if type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1e8:
        raise ValueError('Нужно конечное число в допустимом диапазоне.')
    return v

def frames(cfg):
    axes=cfg.get('axes',[])
    if not isinstance(axes,list) or len(axes)>2:raise ValueError('Задайте до двух осей серии.')
    ranges=[];targets=[]
    for a in axes:
        n=a['count'];j=a['index'];key=a['key']
        if type(n)!=int or not 1<=n<=10000:raise ValueError('Проверьте число точек серии.')
        if type(j)!=int or not -1<=j<len(cfg['objects']) or key not in (GLOBAL if j==-1 else KEYS) or (j,key) in targets:
            raise ValueError('Укажите разные параметры серии.')
        if j==-1 and key in (('theta','phi') if cfg['fixed'] else ('kx','ky')):
            raise ValueError('Параметр не используется в выбранном режиме Блоха.')
        if j>=0:
            o=cfg['objects'][j]
            if not o['enabled'] or (key in ('n','k') and (o.get('mat') or o['op']!='add')) or (key=='wall' and o['shape']!='ring'):
                raise ValueError('Этот параметр объекта не участвует в расчёте.')
        x,y=number(a['start']),number(a['end'])
        targets.append((j,key));ranges.append([x+(y-x)*i/max(1,n-1) for i in range(n)])
    if math.prod(map(len,ranges))>10000:raise ValueError('Разбейте серию на части до 10 000 вариантов.')
    for values in itertools.product(*ranges):
        f={**cfg,'objects':cfg['objects'].copy()}
        for (j,key),v in zip(targets,values):
            if j<0:f[key]=v
            else:f['objects'][j]={**f['objects'][j],key:v}
        yield f,values

def direction(c,w):
    if c['fixed']:
        u,v=c['kx']*w/1000,c['ky']*w/1000
        if math.hypot(u,v)>=1:raise ValueError('Заданный вектор Блоха не соответствует распространяющейся волне в воздухе.')
        theta=math.degrees(math.asin(math.hypot(u,v)))
        phi=math.atan2(v,u) if u or v else math.radians(c['phi'])
    else:
        theta=c['theta'];phi=math.radians(c['phi'])
        u,v=math.sin(math.radians(theta))*math.cos(phi),math.sin(math.radians(theta))*math.sin(phi)
    if not 0<=theta<=75:raise ValueError('Допустимый угол падения от 0 до 75°.')
    x,y=math.cos(phi),math.sin(phi)
    return dict(theta=theta,phi=math.degrees(phi),kx=u*1000/w,ky=v*1000/w,
                currents=[-y,x] if c['pol']=='s' else [x,y])

def lattice_shape(c):
    for k in GLOBAL:number(c[k])
    d=c['dx']
    if d<=0 or c['pol'] not in ('s','p') or type(c['fixed'])!=bool:raise ValueError('Проверьте шаг, режим и поляризацию.')
    dims=[]
    for key in ('px','py','depth'):
        q=c[key]/d
        if not (1<=q<=100000 and abs(q-round(q))<1e-6):raise ValueError('Размеры области X, Y, Z должны быть кратны шагу.')
        dims.append(round(q))
    if min(dims[:2])<4:raise ValueError('Требуется ≥ 4 ячеек по X и Y.')
    return dims

def bounds(c):
    dims=lattice_shape(c)
    if math.prod(dims)>4_000_000:raise ValueError('Требуется ≤ 4 млн вокселей внутри сцены.')
    return dims

def yee_refinement(study):
    value=study.get('yee_refinement',1)
    if type(value) is not int or value not in (1,2,4) or value!=1 and study.get('kind')!='floquet':
        raise ValueError('Уточнение сетки Йи для Флоке должно быть 1, 2 или 4.')
    return value


def proxy(c,ws,*,native_geometry=False,refinement=1):
    (lattice_shape if native_geometry else bounds)(c)
    for w in ws:direction(c,w)
    p={k:c[k] for k in ('px','py','r','t','pml','pad','decay','dx')}
    p['dx']/=refinement
    p.update(mode='meep',pol='Ex',wavelengths=ws,layers=[dict(shape='circle',x=c['dx'],thickness=c['depth'],nk=[[1,0]]*len(ws))])
    solver.validate(p)
    return p

def estimate(p,opts):
    ws=p['wavelengths']
    if not ws or len(ws)>5001:raise ValueError('Проверьте спектр.')
    if opts.get('lab'):
        import lab
        lab.check(opts,ws)
    angular=opts.get('lab',{}).get('kind')=='floquet'
    refinement=yee_refinement(opts.get('lab',{}))
    if angular:
        import floquet
        study=opts['lab']
        repeats=len(floquet.origin_offsets(study,solver.yee_boundary(study)[0]))
    upper=None;size=0;orders=0
    for i,(c,_) in enumerate(frames(opts)):
        if (i+1)*len(ws)>10000:raise ValueError('До 10 000 пар запусков на серию.')
        s=proxy(c,ws,refinement=refinement)
        n=round(s['px']/s['dx'])*round(s['py']/s['dx'])*solver._cells_z(s)
        if angular:
            nx,ny,_=bounds(c)
            for w in ws:
                orders+=repeats*len(floquet.channels(nx*refinement,ny*refinement,c['px']/1000,
                                                    c['py']/1000,1000/w,direction(c,w))[0])
                if orders>floquet.MAX_ORDERS:
                    raise ValueError('Уменьшите число пар угол–длина волны. Допускается до 24 000 порядков в отчёте.')
        if n>size:upper,size=s,n
    return upper

def rotation(o):
    import numpy as np
    u,v,w=map(math.radians,(o['rx'],o['ry'],o['rz']))
    C,S=math.cos,math.sin
    return (np.array([[C(w),-S(w),0],[S(w),C(w),0],[0,0,1]])
            @ np.array([[C(v),0,S(v)],[0,1,0],[-S(v),0,C(v)]])
            @ np.array([[1,0,0],[0,C(u),-S(u)],[0,S(u),C(u)]]))


def solid(c):
    import numpy as np
    dims=bounds(c);d=c['dx']
    grid=np.zeros(dims,dtype=np.int32);notes=[]
    for i,o in enumerate(c['objects']):
        if not o['enabled']:continue
        for k in KEYS:number(o[k])
        a,b,h=o['a'],o['b'],o['h']
        kind=o['shape'];op=o['op']
        if kind not in SHAPES+('mesh','polygon') or op not in ('add','cut','keep') or min(a,b,h)<=0:
            raise ValueError(f'Проверьте форму и размеры объекта {i+1}.')
        if kind=='ring' and not 0<2*o['wall']<min(a,b):raise ValueError('Толщина стенки должна быть меньше обоих радиусов.')
        if min(a,b,h)<3*d or kind=='ring' and o['wall']<2*d:notes.append(f'Объект {i+1} содержит детали менее трёх шагов сетки.')
        R=rotation(o)
        mid=np.array([o['x']+c['px']/2,o['y']+c['py']/2,o['z']])
        r=np.abs(R)@np.array([a,b,h])/2
        if np.any(mid-r < -1e-7) or np.any(mid+r>np.array(dims)*d+1e-7):
            notes.append(f'Объект {i+1} может быть обрезан границей ячейки.')
        lo=np.clip(np.floor((mid-r)/d),0,dims).astype(int);hi=np.clip(np.ceil((mid+r)/d),0,dims).astype(int)
        section=tuple(map(slice,lo,hi))
        xyz=np.ix_(*[(np.arange(l,t)+.5)*d-m for l,t,m in zip(lo,hi,mid)])
        x,y,z=[sum(k*f for k,f in zip(col,xyz))*2/L for col,L in zip(R.T,(a,b,h))]
        mask=(z>=-1)&(z<1)
        if kind=='mesh':
            import lab
            mask=lab.mesh(o,xyz,R)
        elif kind=='polygon':
            import lab
            mask &= lab.poly(o,x,y)
        elif kind in ('box','pyramid'):
            f=1 if kind=='box' else (1+z)/2
            mask&=(x>=-f)&(x<f)&(y>=-f)&(y<f)
        elif kind=='ellipsoid':mask&=x*x+y*y+z*z<=1
        else:
            mask&=x*x+y*y<=(((1+z)/2)**2 if kind=='cone' else 1)
            if kind=='ring':mask&=(x/(1-2*o['wall']/a))**2+(y/(1-2*o['wall']/b))**2>=1
        if not mask.any():notes.append(f'В объект {i+1} не попал ни один центр ячейки.')
        if op=='keep':
            new=np.zeros_like(grid);new[section]=grid[section]*mask;grid=new
        else:grid[section][mask]=i+1 if op=='add' else 0
    return grid,notes

def blocks(g,d):
    """Merge contiguous identical x runs along y and then z."""
    import numpy as np
    active={};out=[]
    for k in range(g.shape[2]+1):
        rectangles={};lines={}
        if k<g.shape[2]:
            plane=g[:,:,k]
            for j in range(g.shape[1]+1):
                runs={}
                if j<g.shape[1]:
                    line=plane[:,j]
                    edges=np.r_[0,np.flatnonzero(line[1:]!=line[:-1])+1,len(line)]
                    for a,b in zip(edges,edges[1:]):
                        tag=int(line[a])
                        if tag:
                            key=(tag,int(a),int(b));runs[key]=lines.pop(key,j)
                for key,start in lines.items():
                    rect=(*key,start,j);rectangles[rect]=active.pop(rect,k)
                lines=runs
        for (tag,a,b,l,m),start in active.items():
            out.append([tag-1,((a+b)-g.shape[0])*d/2,((l+m)-g.shape[1])*d/2,(start+k)*d/2,(b-a)*d,(m-l)*d,(k-start)*d])
        if len(out)>60000:raise ValueError('Более 60 000 блоков после разбиения. Укрупните шаг или упростите сцену.')
        active=rectangles
    return out

def preview(c):
    g,notes=solid(c)
    return dict(blocks=blocks(g,c['dx']),warnings=notes,filled=int((g!=0).sum()))

def geometry(mp,s,i,z):
    result=[];cache={}
    offsets,_=solver.yee_boundary(s['illum'].get('lab',{}))
    dx,dy,dz=(offset*s['dx'] for offset in offsets)
    for j,x,y,t,a,b,h in s['bricks']:
        if j not in cache:cache[j]=solver._medium(mp,*s['media'][j][i],1000/s['wavelengths'][i])
        result.append(mp.Block(material=cache[j],center=mp.Vector3((x+dx)/1000,(y+dy)/1000,z+(t+dz)/1000),
            size=mp.Vector3(a/1000,b/1000,h/1000)))
    return result

def material_data(c,used,ws,notes,cache):
    from optics import sample,ri
    media={}
    for j in used:
        obj=c['objects'][j];key=obj.get('mat')
        if not key:
            nk=sample(dict(id='constant',n=obj['n'],k=obj['k']),ws)
        else:
            if key not in cache:
                if not key.startswith(('ec:','user:')) and not ri.details(key)['has_k']:notes.append(key+' — нет k, принято k = 0')
                cache[key]=sample(c.get('custom',{}).get(key,{'id':key}),ws)
            nk=cache[key]
        media[j]=nk
    return media


def prepare(c,ws,notes,cache,case=1):
    s=proxy(c,ws,refinement=yee_refinement(c.get('lab',{})))
    v=preview(c)
    notes.extend(v['warnings'])
    if not v['filled']:notes.append(f'Вариант {case} пуст. Рассчитывается воздух.')
    media=material_data(c,sorted({b[0] for b in v['blocks']}),ws,notes,cache)
    s.update(bricks=v['blocks'],media=media,illum=c)
    nmax=max([1]+[math.hypot(*p) for arr in media.values() for p in arr])
    if any(k>0 for arr in media.values() for _,k in arr):notes.append('Потери заданы на отдельных частотах. Проверьте сходимость A.')
    s['layers'][0].update(nk=[[nmax,0]]*len(ws),shape='film')
    notes.extend(solver.validate(s))
    return s

def gpu(c,ws):
    estimate(dict(wavelengths=ws),c)
    if c['axes'] or c.get('lab',{}).get('kind') not in (None,'field') or any(direction(c,w)['theta'] or direction(c,w)['phi'] for w in ws):
        raise ValueError('GPU поддерживает спектр и карту поля одной сцены при θ = φ = 0. Для других задач выберите CPU.')
    notes=['GPU · ступенчатые границы на сетке CAD. Проверьте сходимость при уменьшении шага.']
    s=prepare(c,ws,notes,{})
    s.pop('illum')
    s.update(pol='Ey' if c['pol']=='s' else 'Ex',capture=bool(c.get('lab')),intensity=c.get('lab',{}).get('I',1))
    return s,notes

def solve(spec,opts,report,*,reuse_origin_reference=True):
    if opts.get('lab',{}).get('kind')=='rcwa':
        import rcwa
        return rcwa.solve(spec,opts,report)
    import lab
    if opts.get('lab',{}).get('kind')=='inverse':return lab.inverse(spec,opts,report)

    import meep as mp
    from optics import sample,ri
    mp.verbosity(0)
    ws=spec['wavelengths'];estimate(spec,opts)
    total=math.prod(a['count'] for a in opts.get('axes',[]))*len(ws)
    study=opts.get('lab',{});angular=study.get('kind')=='floquet'
    spectra_only=angular and study.get('floquet_spectra_only',False)
    rows=[];notes=[];cache={};spectra=[];analysis=None
    shifts,smooth=solver.yee_boundary(study)
    offsets=lab.floquet.origin_offsets(study,shifts) if angular else (shifts,)
    repeats=len(offsets)
    for case,(c,values) in enumerate(frames(opts),1):
        s=prepare(c,ws,notes,cache,case)
        if smooth and any(k>0 for media in s['media'].values() for _,k in media):
            notes.append('Субпиксельное усреднение Meep не усредняет диссипацию материала. Сравните потоки и объёмный интеграл.')
        if opts.get('lab'):s['capture']=True
        for i,w in enumerate(ws):
            s['capture_volume']=not angular or not (spectra_only or rows)
            direction0=direction(c,w)
            reference = {} if repeats>1 and reuse_origin_reference else None
            def update(_,phase,t):
                done=len(rows)*repeats+run_index
                label=f'Вариант {case} · {w:g} нм · '
                if repeats>1:label+=f'Сдвиг {run_index+1}/{repeats} · '
                report(100*(done+(phase+t)/2)/(total*repeats),label+('Структура' if phase else 'Нормировка'))
            run_index=0
            row,warns=solver._point(mp,s,i,update,reference_cache=reference)
            notes.extend(warns)
            spectral_row=dict(**row,**{k:direction0[k] for k in ('theta','phi','kx','ky')},case=case,values=values)
            if angular:
                balance = lab.floquet.power_balance(s['orders'],row)
                point=dict(row=spectral_row,orders=s['orders'],planes_nm=s['planes_nm'],balance=balance)
                point['yee_courant']=solver._courant(s,i)
                spectra.append(point)
                if max(abs(balance[k]) for k in ('delta_r','delta_t'))>.01:
                    notes.append(f'Вариант {case} · {w:g} нм — порядки Флоке и поток различаются более чем на 0,01.')
                if analysis is None:
                    if spectra_only:
                        analysis=dict(order_columns=lab.floquet.ORDER_COLUMNS)
                    else:
                        analysis=lab.finish(s,spectral_row,notes)
                        del s['E']
                if repeats>1:
                    neighbours=[]
                    for run_index,offset in enumerate(offsets[1:],1):
                        options={**study,**dict(zip(('yee_x','yee_y','yee_z'),offset))}
                        probe=dict(s,illum=dict(c,lab=options),capture_volume=False)
                        flux,warnings=solver._point(mp,probe,i,update,reference_cache=reference)
                        if probe['planes_nm']!=point['planes_nm']:
                            raise ArithmeticError('Сдвиг сетки изменил плоскости отсчёта.')
                        notes.extend(warnings)
                        neighbours.append((flux,probe['orders']))
                    point['origin_sensitivity']=lab.floquet.origin_sensitivity(row,point['orders'],neighbours)
            rows.append(spectral_row)
            report(len(rows)*100/total,f'Готово {len(rows)} из {total}',rows[-1])
    result=dict(rows=rows,warnings=list(dict.fromkeys(notes)))
    if angular:
        analysis['spectra']=spectra
        if spectra_only:analysis['spectra_only']=True
        analysis['yee']={**dict(zip('xyz',shifts)), 'smoothing':smooth,
                         'step_nm':opts['dx']/yee_refinement(study), 'cad_step_nm':opts['dx']}
        if repeats>1:
            analysis['yee_origins']=dict(axis=study['yee_origin_axis'], offsets=offsets)
        result['analysis']=analysis
    elif study:
        result['analysis']=lab.finish(s,rows[0],result['warnings'])
    return result
