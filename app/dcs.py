"""Azimuthally symmetric differential cross sections, SI per steradian."""
import numpy as np


def slot(s,g,t,line):
    if not (g in (1,2,3,4) and t in (1,2,3,4)):
        raise ValueError('Неверный номер газа или канала ДС.')
    if not line:
        return int(4*(g-1)+t-1)
    lines = s.get('gas_lines',[])
    if (t not in (2,3) or not 1<=line<=len(lines) or int(line)!=line
            or lines[int(line)-1][0]!=g):
        raise ValueError('Для ДС перехода укажите канал 2 или 3 и номер строки переходов этого газа.')
    return int(16+2*(line-1)+t-2)


def moments(mu,y,exact=False):
    area = np.pi*(y[1:]+y[:-1])*np.diff(mu)
    mt = area@(1.-.5*(mu[1:]+mu[:-1]))
    if exact:
        mt -= np.pi/6*(np.diff(y)@np.diff(mu)**2)
    return np.array([area.sum(),mt])


def partial_measurements(rows):
    data = np.asarray(rows,dtype=float)
    if (data.ndim!=2 or data.shape[1]!=3 or len(data)>20000 or not np.isfinite(data).all()
        or np.any(data[:,0]<=0) or np.any((data[:,1]<0)|(data[:,1]>180)) or np.any(data[:,2]<0)):
        raise ValueError('Нужны строки E (эВ), угол (°), ДС (м²/ср).')
    data = data[np.lexsort((data[:,1],data[:,0]))]
    result = []
    for group in np.split(data,np.flatnonzero(np.diff(data[:,0]))+1):
        angle = group[:,1]
        if len(angle)<2 or np.any(np.diff(angle)<=0):
            raise ValueError('Для каждой энергии нужны минимум два разных угла.')
        integral = moments(np.cos(np.deg2rad(angle[::-1])),group[::-1,2],True)
        result.append([group[0,0],angle[0],angle[-1],len(angle),*integral])
    return result


def experimental_convergence():
    """NF3 measured interval only. Common holdouts for both coarsened meshes."""
    from pathlib import Path
    raw = np.loadtxt(Path(__file__).with_name('nf3-elastic.csv'),delimiter=',')
    angle = raw[:,0]
    x = np.cos(np.deg2rad(angle))
    check = np.arange(1,len(x)-1,2)
    rows = []
    for E,y in zip((10,20,50,100),raw[:,1:].T*1.e-20):
        integrals = []
        errors = []
        for stride in (4,2,1):
            use = np.unique(np.r_[np.arange(0,len(x),stride),len(x)-1])[::-1]
            integrals.append(moments(x[use],y[use],True))
            if stride>1:
                prediction = np.interp(x[check],x[use],y[use])
                errors.append(float(np.sqrt(np.mean(((prediction-y[check])/y[check])**2))))
        delta = np.abs(np.asarray(integrals[:2])/integrals[2]-1.)
        rows.append(dict(energy_eV=E,partial_m2=np.asarray(integrals).tolist(),
                         relative_to_fine=delta.tolist(),held_out_rms=errors))
    return dict(target='NF3',doi='10.1088/0953-4075/29/22/022',table_doi='10.1063/1.5000687',
                range_deg=[20,130],held_out_deg=angle[check].tolist(),dcs_uncertainty=.15,rows=rows)


def angular_check(mu,y,exact=False):
    fine = moments(mu,y,exact)
    if len(mu)<3:
        return (*fine,None,None,None,None)
    keep = np.unique(np.r_[np.arange(0,len(mu),2),len(mu)-1])
    coarse = moments(mu[keep],y[keep],exact)
    change = np.abs(fine-coarse)/np.maximum(fine,1.e-300)
    order = [None,None]
    if (len(mu)-1)%4==0:
        # Only quote a Richardson order for a uniform angle or cosine grid.
        regular = any(np.allclose(np.diff(x),x[1]-x[0],rtol=1.e-7,atol=1.e-13)
                      for x in (mu,np.arccos(mu)))
        if regular:
            rough = moments(mu[::4],y[::4],exact)
            for i,(a,b) in enumerate(zip(rough-coarse,coarse-fine)):
                if a*b>0 and min(abs(a),abs(b))>1.e-12*fine[i]:
                    order[i] = float(np.log2(abs(a/b)))
    return (*fine,*change,*order)


def windows(s):
    rows = s.get('gas_level_errors',[])
    if not isinstance(rows,list) or len(rows)>512:
        raise ValueError('Ожидается до 512 погрешностей уровней.')
    out = {}
    if rows:
        known = {(r[0],x) for r in s.get('gas_lines',[]) for x in r[1:3]}
        for row in rows:
            if (not isinstance(row,list) or len(row)!=3 or any(type(x) not in (float,int) for x in row)
                    or tuple(row[:2]) not in known or tuple(row[:2]) in out or not 0<=row[2]<=1.e9):
                raise ValueError('Проверьте газ, модельный уровень и его погрешность в см⁻¹. Повторы запрещены.')
            out[tuple(row[:2])] = row[2]
    return out


def resolve(s,g,t,lower,upper,errors=None):
    if errors is None:
        errors = windows(s)
    tol = s.get('gas_level_uncertainty',0.)
    if not 0<=lower<upper or not np.isfinite(upper):
        raise ValueError('Ожидаются два конечных возрастающих уровня в см⁻¹.')
    matches = [i for i,row in enumerate(s.get('gas_lines',[]),1)
               if row[0]==g and abs(row[1]-lower)<=errors.get((g,row[1]),tol)
               and abs(row[2]-upper)<=errors.get((g,row[2]),tol)]
    if t not in (2,3) or len(matches)!=1:
        raise ValueError('Укажите единственный переход этого газа по уровням в см⁻¹ для канала 2 или 3.')
    return matches[0]


def refine(mu,values):
    # Max midpoint CDF error of the piecewise-constant sampler vs linear DCS.
    # Common power-of-two subdivision for all incident energies.
    w = np.diff(mu)
    area = (values[:,1:]+values[:,:-1])@w
    if np.any(area<=0):
        raise ValueError('Нулевой интеграл ДС.')
    error = (.25*np.abs(np.diff(values,axis=1))*w/area[:,None]).max(0)
    parts = np.ones(len(w),int)
    for _ in range(3):
        parts[error>1.e-3*parts**2] *= 2
    i = np.repeat(np.arange(len(w)),parts)
    offset = np.arange(len(i))-np.repeat(parts.cumsum()-parts,parts)
    x = np.r_[mu[i]+w[i]*offset/parts[i],mu[-1]]
    if np.any(np.diff(x)<=0):
        raise ValueError('Слишком близкие углы для уточнения ДС.')
    return x,np.array([np.interp(x,mu,y) for y in values])


def pack(s,integrals=None,grids=None):
    exact = s.get('gas_dcs_exact',False)
    errors = windows(s)
    if type(exact)!=bool or type(s.get('gas_dcs_refine',False))!=bool:
        raise ValueError('Проверьте переключатель уточнения ДС.')
    tol = s.get('gas_level_uncertainty',0.)
    if type(tol) not in (int,float) or not 0<=tol<=1.e9:
        raise ValueError('Погрешность уровней в см⁻¹ должна быть в диапазоне 0…10⁹.')
    rows = s.get('gas_dcs',[])
    if not isinstance(rows,list) or len(rows)>16384 or (rows and not s.get('mcc')):
        raise ValueError('Для таблицы ДС включите MCC. Допустимо до 16384 строк.')
    if not rows:
        return np.empty(0)
    groups = {}
    for row in rows:
        if not isinstance(row,list) or len(row) not in (5,6,7) or not all(type(x) in (float,int) for x in row):
            raise ValueError('Ожидаются газ, канал, энергия, угол и dσ/dΩ.')
        g,t,E,a,y = row[:5]
        line = row[5] if len(row)==6 else 0
        if not (1<=g<=min(4,len(s.get('neutral_gases') or [0])) and g==int(g)
                and t in (1,2,3,4) and 0<E<=1.e9 and 0<=a<=180 and 0<=y<=1):
            raise ValueError('Проверьте газ, канал 1…4, энергию в эВ, угол в градусах и сечение в м²/ср.')
        if len(row)==7:
            line = resolve(s,g,t,*row[5:],errors)
        groups.setdefault(slot(s,g,t,line),{}).setdefault(E,[]).append((a,y))
    data = [0.]*(16+2*len(s.get('gas_lines',[])))
    for key,table in groups.items():
        data[key] = len(data)
        angles = sorted(a for a,y in table[min(table)])
        if angles[0]!=0 or angles[-1]!=180 or len(table)<2:
            raise ValueError('Нужны углы от 0 до 180° и не менее двух энергий для каждого канала.')
        mu = np.cos(np.deg2rad(angles[::-1]))
        if np.any(np.diff(mu)<=0):
            raise ValueError('Повторяющиеся углы ДС.')
        original = len(mu)
        values = []
        for points in (table[E] for E in sorted(table)):
            if sorted(a for a,y in points)!=angles:
                raise ValueError('Угловая сетка должна совпадать для всех энергий канала.')
            y = np.array([v for a,v in sorted(points,reverse=True)])
            values.append(y)
        if s.get('gas_dcs_refine') and not exact:
            mu,values = refine(mu,np.asarray(values))
        if grids is not None:
            y = np.asarray(values)
            w = np.diff(mu)
            norm = (y[:,1:]+y[:,:-1])@w
            if np.any(norm<=0):
                raise ValueError('Нулевой интеграл ДС.')
            residual = (.25*np.abs(np.diff(y,axis=1))*w/norm[:,None]).max(1)
            grids[key] = (original,len(mu),np.zeros_like(residual) if exact else residual)
        data.extend([-len(mu) if exact else len(mu),len(table),*mu])
        for energy,y in zip(sorted(table),values):
            cdf = np.cumsum((y[1:]+y[:-1])*np.diff(mu))
            if not cdf[-1]>0:
                raise ValueError('Нулевой интеграл ДС.')
            if integrals is not None:
                check = angular_check(mu,y,exact)
                if len(mu)!=original:
                    check = (*check[:4],None,None)
                integrals.setdefault(key,[]).append((energy,*check))
            data.extend([energy,0.,*(cdf/cdf[-1])])
            if exact:
                data.extend(y/cdf[-1])
    return np.array(data,dtype=float)


def scatter(data,gas,event,line,E,u):
    if line and event in (2,3):
        value = cosine(data,16+2*(line-1)+event-2,E,u)
        if value is not None:
            return value
    return cosine(data,4*gas+event-1,E,u)


def cosine(data,key,E,u):
    off = int(data[key])
    if not off:
        return None
    n,m = map(int,data[off:off+2])
    exact = n<0
    n = abs(n)
    stride = 1+n*(2 if exact else 1)
    mu = data[off+2:off+2+n]
    rows = data[off+2+n:off+2+n+m*stride].reshape(m,stride)
    if E<rows[0,0] or E>rows[-1,0]:
        return None
    j = max(1,np.searchsorted(rows[:,0],E))
    a,b = rows[j-1:j+1]
    t = (E-a[0])/(b[0]-a[0])
    c = (1-t)*a[1:n+1]+t*b[1:n+1]
    u = min(max(u,0.),np.nextafter(1.,0.))
    i = np.searchsorted(c,u,side='right')
    q = (u-c[i-1])/(c[i]-c[i-1])
    if exact and q>0:
        l,r = (1-t)*a[n+i:n+i+2]+t*b[n+i:n+i+2]
        q *= (l+r)/(l+np.sqrt((1-q)*l*l+q*r*r))
    return np.clip(mu[i-1]+(mu[i]-mu[i-1])*q,-1.,1.)


KERNELS = r"""
inline double dcs_mu(__global const double *d,int key,double E,double u){
    int off=(int)d[key];
    if(!off)return 2.;
    int exact=d[off]<0.,n=(int)fabs(d[off]),m=(int)d[off+1];
    int stride=1+n*(1+exact);
    __global const double *mu=d+off+2,*rows=mu+n;
    if(E<rows[0]||E>rows[(m-1)*stride])return 2.;
    int l=0,h=m-1;
    while(h-l>1){
        int j=(l+h)/2;
        if(E>rows[j*stride])l=j;else h=j;
    }
    __global const double *a=rows+l*stride,*b=a+stride;
    double t=(E-a[0])/(b[0]-a[0]);
    u=clamp(u,0.,0x1.fffffffffffffp-1);
    l=0;h=n-1;
    while(h-l>1){
        int j=(l+h)/2;
        if(u>=mix(a[j+1],b[j+1],t))l=j;else h=j;
    }
    double v=mix(a[l+1],b[l+1],t),w=mix(a[h+1],b[h+1],t);
    double q=clamp((u-v)/(w-v),0.,1.);
    if(exact&&q>0.){
        double x=mix(a[n+1+l],b[n+1+l],t),y=mix(a[n+1+h],b[n+1+h],t);
        q*=(x+y)/(x+sqrt((1.-q)*x*x+q*y*y));
    }
    return mix(mu[l],mu[h],q);
}
"""


def audit(s):
    """Compare the *unnormalized* solid-angle integral at each imported energy."""
    import lxcat
    tol = s.get('gas_dcs_tol',.05)
    strict = s.get('gas_dcs_strict',False)
    if type(tol) not in (int,float) or not 0<=tol<=1 or type(strict)!=bool:
        raise ValueError('Допуск сравнения сечений должен быть от 0 до 1.')
    tables = {}
    grids = {}
    pack(s,tables,grids)
    errors = windows(s)
    refs = s.get('gas_mt',[])
    if not isinstance(refs,list) or len(refs)>16384:
        raise ValueError('Для транспортных сечений укажите до 16384 строк.')
    mt = {}
    for row in refs:
        if not isinstance(row,list) or len(row) not in (5,6) or any(type(x) not in (int,float) for x in row):
            raise ValueError('Эталон σmt — газ, канал, переход, эВ и м².')
        if len(row)==6:
            g,t,lower,upper,E,sigma = row
            line = resolve(s,g,t,lower,upper,errors)
        else:
            g,t,line,E,sigma = row
        key = slot(s,g,t,line)
        if key not in tables or not 0<E<=1.e9 or not 0<sigma<=1 or E in mt.setdefault(key,{}):
            raise ValueError('Проверьте соответствие σmt таблице ДС, энергии и положительные сечения.')
        mt[key][E] = sigma
    result = []
    for key,points in tables.items():
        line = 0
        if key>=16:
            from multifluid import layout
            line = (key-16)//2+1
            j,_,_,delta,up,down,_ = layout(s)[1][line-1]
            t = key%2+1
        else:
            j,t = divmod(key,4)
        energy,integral,transport,coarse,coarse_mt,order,order_mt = np.array(points,float).T
        ratio = s.get('g_ratio',1.)
        if s.get('neutral_gases'):
            row = s['neutral_gases'][j]
            ratio = row[9]
            gases = s.get('neutral_tables',[])
            x = lxcat.pack(dict(elastic_m2=row[1],impact_m2=row[2],threshold_eV=row[3],
                                lxcat=gases[j] if j<len(gases) else {}))
        else:
            x = lxcat.pack(s)
        finite = s.get('gas_finite_mass',False)
        b = 1.
        if finite:
            from scipy.constants import m_e,atomic_mass
            mass = s['species'][j][1] if s.get('species') else s.get('ion_u',40.)
            b = 1./(1.+m_e/(mass*atomic_mass))
        channel = (2,1,1,0)[t]
        offset,count,gap,_ = x[4*channel:4*channel+4]
        query = energy+gap if t==2 else energy
        valid = np.ones(energy.size,bool)
        if count:
            valid &= (query>=x[int(offset)])&(query<=x[int(offset+2*count-2)])
        if t in (1,2) and (not count or s.get('gas_lines') or (j==0 and s.get('cr_transition'))):
            valid[:] = False
        ref = lxcat.sigma(x,channel,query)
        if t==2:
            ref *= ratio*query/energy
        if line:
            from scipy.constants import e
            ref = (up if t==1 else down)/(energy*e)
            valid = (b*energy*e>delta) if t==1 else np.ones(energy.size,bool)
        valid &= np.isfinite(ref)&(ref>0)
        err = np.divide(abs(integral-ref),ref,out=np.zeros_like(ref),where=valid)
        worst = int(np.argmax(np.where(valid,err,-1.)))
        missing = int((~valid).sum())
        bad = int((err>tol).sum())
        mref = np.full_like(energy,np.nan)
        if key in mt:
            xp = sorted(mt[key])
            mref = np.interp(energy,xp,[mt[key][x] for x in xp],left=np.nan,right=np.nan)
        checked = np.isfinite(mref)
        merr = np.divide(abs(transport-mref),mref,out=np.zeros_like(energy),where=checked)
        mbad = int((merr>tol).sum())
        mmissing = int((~checked).sum()) if key in mt else 0
        mw = int(np.argmax(np.where(checked,merr,-1.)))
        longitudinal = []
        if finite and t==3:
            longitudinal = [[float(x),float(b*y)] for x,y in zip(energy,transport)]
        if line:
            # Signed momentum lost along the incident direction in units of p_in.
            outgoing = b*energy+(-1 if t==1 else 1)*delta/e
            sigma_p = b*integral-np.sqrt(b*np.maximum(outgoing,0.)/energy)*(integral-transport)
            longitudinal = [[float(x),float(y) if z>0 else None]
                            for x,y,z in zip(energy,sigma_p,outgoing)]
        residual = grids[key][2]
        result.append(dict(exact_sampling=s.get('gas_dcs_exact',False),cdf_error=float(residual.max()),cdf_energy_eV=float(energy[residual.argmax()]),
                           cdf_above=int((residual>1.e-3).sum()),finite_mass=finite,input_nodes=grids[key][0],angular_nodes=grids[key][1],
                           longitudinal_m2=longitudinal,
                           levels_cm1=list(s['gas_lines'][line-1][1:3]) if line else None,
                           gas=j+1,channel=t+1,line=line,checked=int(valid.sum()),missing=missing,
                           discrete=not (t in (1,2) and s.get('gas_eedf_cr',False)),
                           mt_checked=int(checked.sum()),mt_mismatch=mbad,mt_missing=mmissing,
                           mt_relative=float(merr[mw]) if checked.any() else None,
                           mt_energy_eV=float(energy[mw]),mt_m2=float(transport[mw]),
                           mt_reference_m2=float(mref[mw]) if checked.any() else None,
                           angular_change=float(coarse.max()) if np.isfinite(coarse).all() else None,
                           angular_mt_change=float(coarse_mt.max()) if np.isfinite(coarse_mt).all() else None,
                           angular_order=float(order.min()) if np.isfinite(order).all() else None,
                           angular_mt_order=float(order_mt.min()) if np.isfinite(order_mt).all() else None,
                           angular_over=int((np.maximum(coarse,coarse_mt)>tol).sum()),
                           transport=[[float(x),float(y)] for x,y in zip(energy,transport)],
                           mismatch=bad,energy_eV=float(energy[worst]) if valid.any() else None,
                           integral_m2=float(integral[worst]) if valid.any() else None,
                           reference_m2=float(ref[worst]) if valid.any() else None,
                           relative=float(err[worst]) if valid.any() else None))
        if strict and (mbad or mmissing):
            raise ValueError(f'Газ {j+1}, канал {t+1}, переход {line}. Расхождений σmt — {mbad}, вне диапазона — {mmissing}.')
        if strict and (bad or missing):
            raise ValueError(f'Газ {j+1}, канал {t+1}, переход {line}. Выше допуска ДС — {bad}, без положительного эталона — {missing}.')
    return result
