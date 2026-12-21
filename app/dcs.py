"""Azimuthally symmetric differential cross sections, SI per steradian."""
import numpy as np


def pack(s,integrals=None):
    rows = s.get('gas_dcs',[])
    if not isinstance(rows,list) or len(rows)>16384 or (rows and not s.get('mcc')):
        raise ValueError('Для таблицы ДС включите MCC. Допустимо до 16384 строк.')
    if not rows:
        return np.empty(0)
    groups = {}
    for row in rows:
        if not isinstance(row,list) or len(row)!=5 or not all(type(x) in (float,int) for x in row):
            raise ValueError('Ожидаются газ, канал, энергия, угол и dσ/dΩ.')
        g,t,E,a,y = row
        if not (1<=g<=min(4,len(s.get('neutral_gases') or [0])) and g==int(g)
                and t in (1,2,3,4) and 0<E<=1.e9 and 0<=a<=180 and 0<=y<=1):
            raise ValueError('Проверьте газ, канал 1…4, энергию в эВ, угол в градусах и сечение в м²/ср.')
        groups.setdefault(int(4*(g-1)+t-1),{}).setdefault(E,[]).append((a,y))
    data = [0.]*16
    for key,table in groups.items():
        data[key] = len(data)
        angles = sorted(a for a,y in table[min(table)])
        if angles[0]!=0 or angles[-1]!=180 or len(table)<2:
            raise ValueError('Нужны углы от 0 до 180° и не менее двух энергий для каждого канала.')
        mu = np.cos(np.deg2rad(angles[::-1]))
        if np.any(np.diff(mu)<=0):
            raise ValueError('Повторяющиеся углы ДС.')
        data.extend([len(mu),len(table),*mu])
        for energy,points in sorted(table.items()):
            if sorted(a for a,y in points)!=angles:
                raise ValueError('Угловая сетка должна совпадать для всех энергий канала.')
            y = np.array([v for a,v in sorted(points,reverse=True)])
            cdf = np.cumsum((y[1:]+y[:-1])*np.diff(mu))
            if not cdf[-1]>0:
                raise ValueError('Нулевой интеграл ДС.')
            if integrals is not None:
                integrals.setdefault(key,[]).append((energy,float(np.pi*cdf[-1])))
            data.extend([energy,0.,*(cdf/cdf[-1])])
    return np.array(data,dtype=float)


def cosine(data,key,E,u):
    off = int(data[key])
    if not off:
        return None
    n,m = map(int,data[off:off+2])
    mu = data[off+2:off+2+n]
    rows = data[off+2+n:off+2+n+m*(n+1)].reshape(m,n+1)
    if E<rows[0,0] or E>rows[-1,0]:
        return None
    j = max(1,np.searchsorted(rows[:,0],E))
    a,b = rows[j-1:j+1]
    t = (E-a[0])/(b[0]-a[0])
    c = a[1:]+t*(b[1:]-a[1:])
    i = np.searchsorted(c,u,side='right')
    return np.clip(mu[i-1]+(mu[i]-mu[i-1])*(u-c[i-1])/(c[i]-c[i-1]),-1.,1.)


KERNELS = r"""
inline double dcs_mu(__global const double *d,int key,double E,double u){
    int off=(int)d[key];
    if(!off)return 2.;
    int n=(int)d[off],m=(int)d[off+1];
    __global const double *mu=d+off+2,*rows=mu+n;
    if(E<rows[0]||E>rows[(m-1)*(n+1)])return 2.;
    int l=0,h=m-1;
    while(h-l>1){
        int j=(l+h)/2;
        if(E>rows[j*(n+1)])l=j;else h=j;
    }
    __global const double *a=rows+l*(n+1),*b=a+n+1;
    double t=(E-a[0])/(b[0]-a[0]);
    l=0;h=n-1;
    while(h-l>1){
        int j=(l+h)/2;
        if(u>=mix(a[j+1],b[j+1],t))l=j;else h=j;
    }
    double v=mix(a[l+1],b[l+1],t),w=mix(a[h+1],b[h+1],t);
    return mix(mu[l],mu[h],(u-v)/(w-v));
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
    pack(s,tables)
    result = []
    for key,points in tables.items():
        j,t = divmod(key,4)
        energy,integral = np.array(points).T
        ratio = s.get('g_ratio',1.)
        if s.get('neutral_gases'):
            row = s['neutral_gases'][j]
            ratio = row[9]
            gases = s.get('neutral_tables',[])
            x = lxcat.pack(dict(elastic_m2=row[1],impact_m2=row[2],threshold_eV=row[3],
                                lxcat=gases[j] if j<len(gases) else {}))
        else:
            x = lxcat.pack(s)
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
        valid &= np.isfinite(ref)&(ref>0)
        err = np.divide(abs(integral-ref),ref,out=np.zeros_like(ref),where=valid)
        worst = int(np.argmax(np.where(valid,err,-1.)))
        missing = int((~valid).sum())
        bad = int((err>tol).sum())
        result.append(dict(gas=j+1,channel=t+1,checked=int(valid.sum()),missing=missing,
                           mismatch=bad,energy_eV=float(energy[worst]) if valid.any() else None,
                           integral_m2=float(integral[worst]) if valid.any() else None,
                           reference_m2=float(ref[worst]) if valid.any() else None,
                           relative=float(err[worst]) if valid.any() else None))
        if strict and (bad or missing):
            raise ValueError(f'Газ {j+1}, канал {t+1}. Выше допуска ДС — {bad}, без положительного эталона — {missing}.')
    return result
