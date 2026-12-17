"""Normal incidence in air. Lengths in nm except the public RI catalogue API."""
import bisect, cmath, json, math
from pathlib import Path
from catalog_src import ri

BASE = Path(__file__).resolve().parent
EC=json.JSONDecoder().raw_decode((BASE/'ui/ec.html').read_text('utf8').split('<script>const D=')[1])[0]
EC_NAMES={'glass':'Оконное стекло · Rubin','water':'Вода','baf':'BaF₂ · без потерь','silica':'SiO₂ · Franta','ito':'ITO · Hillier 2','ito2':'ITO · Hillier 1','sa':'PEDOT:PSS · SA 655201'}
for code,desc in [('w','LiₓWO₃ · LBNL'),('h','HₓWO₃ · Pascual, ИК'),('li','LiₓWO₃ · DeVries, ИК'),('p','PEDOT:PSS · PH1000'),('pa','ПАНИ · Lu'),('ko','ПАНИ · Ko'),('pro','HₓWO₃ · оценка Atak'),('pe','PEDOT:PSS · Dingler'),('pm','PEDOT:PSS · частичное восстановление'),('cs','ПАНИ–CSA · фиксированная')]:
    for j in ('0','1'):
        EC_NAMES[code+j]=desc+' · '+'AB'[int(j)]
EC_META=[]
for key,desc in EC_NAMES.items():
    valid=[u for u,v in zip(EC['lambda'],EC[key]) if v is not None]
    EC_META.append(dict(id='ec:'+key,book='ЭХ-окно',shelf='EC',name=desc,lo=min(valid),hi=max(valid),has_n=True,has_k=True))

def positive(v, zero=False):
    if type(v) not in (int,float) or not math.isfinite(v) or v<0 or (not zero and not v):
        raise ValueError('Проверьте размер, длину волны или оптические константы')
    return v

def material(m):
    key=m['id']
    if key=='constant':
        nk=positive(m['n']),positive(m['k'],True)
        return lambda w:nk
    if key.startswith('ec:'):
        if key[3:] not in EC_NAMES: raise ValueError('Неизвестный материал ЭХ')
        xs=[round(x*1000,7) for x in EC['lambda']]
        ys=EC[key[3:]]
    elif key.startswith('user:'):
        if not 2<=len(m['rows'])<=100000: raise ValueError('Ожидается от 2 до 100 000 строк n,k')
        xs,ys=[],[]
        for x,n,k in m['rows']:
            if xs and x<=xs[-1]: raise ValueError('Длины волн должны возрастать')
            xs.append(positive(x))
            ys.append((positive(n),positive(k,True)))
    else:
        def lookup(w):
            a,b=ri.nk(key,w/1000.)
            return positive(float(a)),positive(float(b),True)
        return lookup
    def interp(w):
        j=bisect.bisect_left(xs,w)
        if j<len(xs) and xs[j]==w and ys[j] is not None: return ys[j]
        if j==0 or j>=len(xs) or not ys[j-1] or not ys[j]:
            raise ValueError('нет данных на этой длине волны')
        a=(w-xs[j-1])/(xs[j]-xs[j-1])
        return [v+(u-v)*a for v,u in zip(ys[j-1],ys[j])]
    return interp

def sample(m,ws,strict=True):
    fn=material(m)
    result=[]
    for w in ws:
        try: result.append(fn(positive(w)))
        except (ValueError, ArithmeticError, KeyError) as e:
            if strict: raise ValueError(f"{m['id']} • {w:g} нм — {e}") from e
            result.append(None)
    return result

def spec(p, materials):
    ws=p['wavelengths']
    if not 1<=len(ws)<=5001 or not 1<=len(p['layers'])<=100:
        raise ValueError('Допустимо 1–5001 точек, 1–100 слоёв')
    out={k:p[k] for k in ('wavelengths','px','py','dx','r','t','pol','pad','pml')}
    out['layers']=[]
    out['decay']=positive(p.get('decay',24))
    notes=[]
    cache={}
    for layer in p['layers']:
        m=layer['mat']
        if isinstance(m,str): m=materials.get(m,{'id':m})
        key=m['id']
        if key not in cache or key=='constant':
            if not key.startswith(('ec:','user:')) and key!='constant':
                meta=ri.details(key)
                if not meta['has_k']: notes.append(key+' — нет k, принято k = 0')
            cache[key]=sample(m,ws)
        l={k:layer[k] for k in ('shape','name','thickness','x','y')}
        if l['shape'] != 'film':
            l.update({k:layer.get(k,0) for k in ('cx','cy','angle')})
        positive(l['thickness'])
        l.update(nk=cache[key],incoherent=bool(layer.get('incoherent')))
        out['layers'].append(l)
    return out, notes

def one_way(a,layers,b,w):
    r,t=0j,1.
    end=b
    for z,d in list(reversed(layers))+[(a,0.)]:
        f=(z-end)/(z+end)
        den=1.+f*r
        phase=cmath.exp(2j*math.pi*z*d/w)
        t*=abs((1.+f)/den*phase)**2
        r=(f+r)/den*phase**2
        end=z
    return abs(r)**2,t*b.real/a.real

def film_series(s,idx,w):
    # Cascade directional intensities at optically thick spacers.
    a=1+0j
    total=None
    films=[]
    atten=1.
    for layer in s['layers']+[None]:
        b=complex(*layer['nk'][idx]) if layer else 1+0j
        if layer and not layer['incoherent']:
            films.append((b,layer['thickness']))
            continue
        r,t=one_way(a,films,b,w)
        rb,tb=one_way(b,films[::-1],a,w)
        if total is None: total=r,t,rb,tb
        else:
            R,T,B,U=total
            den=1.-B*atten**2*r
            total=(R+T*U*r*atten**2/den,T*atten*t/den,
                   rb+t*tb*B*atten**2/den,U*atten*tb/den)
        if layer: atten=math.exp(-4*math.pi*b.imag*layer['thickness']/w)
        a,films=b,[]
    R,T=total[:2]
    return dict(wavelength=w,R=R,T=T,A=1-R-T)

def tmm(s,notes):
    if any(v['shape']!='film' for v in s['layers']): raise ValueError('Для островков выберите Meep 3D')
    if any(l['incoherent'] and any(k>1e-4 for n,k in l['nk']) for l in s['layers']):
        notes.append('Непрозрачная или поглощающая толстая среда. Суммирование интенсивностей на её границах приближённое.')
    rows=[film_series(s,i,w) for i,w in enumerate(s['wavelengths'])]
    if any(min(r['R'],r['T'],r['A']) < -1e-6 for r in rows):
        notes.append('Обнаружен отрицательный коэффициент. Проверьте разделение на когерентные и толстые слои.')
    return dict(rows=rows,warnings=notes,done=True,error='')
