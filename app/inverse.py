"""Optical-constant retrieval for homogeneous samples. Lengths in nm.
See docs/Inverse.md for input conventions, equations and limitations.
"""
import math
import numpy as np
from optics import sample


def val(data,key,default,lo,hi):
    x=data.get(key,default)
    if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:
        raise ValueError(f'Параметр {key} должен быть от {lo:g} до {hi:g}.')
    return x


def require(mask,wl,message):
    bad=np.flatnonzero(~np.asarray(mask,dtype=bool))
    if bad.size: raise ValueError(f'{wl[bad[0]]:g} нм. {message} Всего таких точек — {bad.size}.')


def reflect(n,k):
    return ((n-1)**2+k*k)/((n+1)**2+k*k)


def index_from_reflection(r,k,lower):
    # Stable form of the smaller Fresnel root.
    discr=4*r/(1-r)**2-k*k
    high=(1+r)/(1-r)+np.sqrt(np.maximum(discr,0.))
    return ((1+k*k)/high if lower else high),discr


def slab_rt(w,n,k,d):
    r=reflect(n,k)
    p=np.exp(-4*math.pi*d*k/w)
    # Product of complex-interface amplitude transmission factors squared.
    T=(1-r)**2*(1+(k/n)**2)*p/(1-(r*p)**2)
    return T,r*(1+T*p)


def slab(w,T,R,d,lower,notes):
    require(T>1e-12,w,'Слишком малое T. Измерьте отражение передней грани и α или исключите непрозрачный диапазон.')
    require(T+R<=1+1e-9,w,'T + R выше единицы. Проверьте фон и нормировку.')
    # R = r(1+T exp(-tau)). Bisect in tau instead of k so that thin
    # transparent plates with k around 10^-8 retain their dynamic range.
    lo=np.zeros_like(w)
    hi=np.full_like(w,80.)
    for _ in range(63):
        tau=(lo+hi)/2
        p=np.exp(-tau)
        k=tau*w/(4*math.pi*d)
        r=R/(1+T*p)
        n,disc=index_from_reflection(r,k,lower)
        tf=(1-r)**2*(1+(k/n)**2)*p/(1-(r*p)**2)
        left=(tf>=T)&(disc>=0)
        lo=np.where(left,tau,lo)
        hi=np.where(left,hi,tau)
    k=lo*w/(4*math.pi*d)
    k=np.where(abs(1-T-R)<1e-13,0.,k)
    n,disc=index_from_reflection(R/(1+T*np.exp(-4*math.pi*d*k/w)),k,lower)
    tf,rf=slab_rt(w,n,k,d)
    require((abs(T-tf)<1e-8)&(abs(R-rf)<1e-8)&(disc>=-1e-12),w,'Нет допустимого решения для пластины. Проверьте толщину и измерения.')
    if d<10*max(w):
        notes.append('Пластина тоньше 10 максимальных длин волн. При видимых полосах интерференции выберите плёнку с воздухом вместо подложки.')
    if any(k>0.01): notes.append('Проверьте применимость усреднения фазы и чувствительность к засветке при сильном поглощении.')
    return n,k,tf,rf


def film_model(w,d,s,ds):
    """Vectorized, one coherent film, optional thick plane-parallel substrate."""
    q=2j*math.pi*d/w
    sr=s.real
    if ds:
        rback=np.abs((s-1)/(s+1))**2
        tback=np.abs(2*s/(s+1))**2/sr
        p=np.exp(-4*math.pi*ds*s.imag/w)
        br=rback*p*p
        bt=tback*p
        ratio=abs(s)**2/sr**2
    def rt(n,k):
        z=n+1j*k
        a=(1-z)/(1+z)
        b=(z-s)/(z+s)
        u=np.exp(q*z)
        u2=u*u
        den=1.+a*b*u2
        rf=np.abs((a+b*u2)/den)**2
        tf=np.abs((1+a)*(1+b)*u/den)**2*sr
        if not ds:return tf,rf
        rb=np.abs((b+a*u2)/den)**2
        denom=1.-br*rb
        return tf*bt/denom,rf+tf**2*ratio*br/denom
    return rt


def derivatives(rt,n,k,t,r):
    h=1e-6
    tn,rn=rt(n+h,k)
    tk,rk=rt(n,k+h)
    return (tn-t)/h,(rn-r)/h,(tk-t)/h,(rk-r)/h


def regularize(rt,w,T,R,n,k,tolerance,curvature,limits):
    """Second-order Tikhonov correction within an already selected branch.

    The normalized second difference becomes the ordinary Δ² on uniform
    grids. Data and curvature are measured in units of their input scales.
    """
    from scipy.sparse import diags
    from scipy.linalg import solve_banded
    nmin,nmax,kmax=limits
    count=len(w)
    step=np.diff(w)
    # Interpolate endpoints to middle sample and compare with its value.
    a=2*step[1:]/(step[:-1]+step[1:])
    c=2-a
    D=diags((a,np.full(count-2,-2.),c),(0,1,2),shape=(count-2,count),format='csr')
    L=(D.T@D)*(tolerance/curvature)**2
    constant=np.zeros((9,2*count))
    for j in range(-2,3):
        constant[4-2*j,2*max(j,0):2*(count+min(0,j))]=np.repeat(L.diagonal(j),2)
    def score(n,k,t,r):
        return float(np.sum((t-T)**2+(r-R)**2)+(tolerance/curvature)**2*(np.sum((D@n)**2)+np.sum((D@k)**2)))
    t,r=rt(n,k)
    cost=score(n,k,t,r)
    mu=.001
    for _ in range(24):
        a,b,c,g=derivatives(rt,n,k,t,r)
        lhs=constant.copy()
        lhs[4,::2]+=a*a+b*b+mu
        lhs[4,1::2]+=c*c+g*g+mu
        lhs[3,1::2]=lhs[5,::2]=a*c+b*g
        rhs=np.empty(2*count)
        rhs[::2]=a*(T-t)+b*(R-r)-L@n
        rhs[1::2]=c*(T-t)+g*(R-r)-L@k
        delta=solve_banded((4,4),lhs,rhs,check_finite=True)
        nn=np.clip(n+delta[::2],nmin,nmax)
        kk=np.clip(k+delta[1::2],0,kmax)
        tt,rr=rt(nn,kk)
        val=score(nn,kk,tt,rr)
        if val<cost:
            mu=max(mu*.25,1e-10)
            improvement=cost-val
            n,k,t,r,cost=nn,kk,tt,rr,val
            if improvement<1e-11*cost+1e-24:break
        else:
            mu*=8
            if mu>1e8:break
    return n,k


def film(w,T,R,d,data,notes):
    nmin=val(data,'nmin',1.,.001,99)
    nmax=val(data,'nmax',4.,.002,100)
    kmax=val(data,'kmax',3.,.00001,100)
    if nmin>=nmax: raise ValueError('Нижняя граница n должна быть меньше верхней.')
    n0=val(data,'n0',1.8,nmin,nmax)
    k0=val(data,'k0',.03,0,kmax)
    ds=val(data,'substrateThickness',0,0,1e10)
    smooth=val(data,'smooth',.2,0,10)
    tol=val(data,'tolerance',.002,1e-6,.5)
    sub=data.get('substrate') or dict(id='constant',n=1.,k=0.)
    if not isinstance(sub,dict):raise ValueError('Нужны оптические параметры подложки.')
    s=np.array([complex(*a) for a in sample(sub,w.tolist())])
    if ds and any(s.imag>1e-4):
        notes.append('Поглощающая подложка. Учёт её задней грани по интенсивностям имеет ограниченную точность.')
    if ds and ds<10*max(w):
        notes.append('Проверьте, что интерференция от задней грани подложки усредняется в измерении.')
    require(s.real>0,w,'У подложки должно быть n > 0.')
    rt=film_model(w,d,s,ds)
    # 19 simultaneous seeds per wavelength, including prior and loss estimate.
    span=nmax-nmin
    seeds=np.linspace(nmin,nmax,9)
    n=np.broadcast_to(np.r_[n0,seeds,seeds][:,None],(19,len(w))).copy()
    loss=np.clip(-np.log(np.clip(T/np.maximum(1.-R,1e-9),1e-9,1.))*w/(4*math.pi*d),0,kmax)
    k=np.full_like(n,k0)
    k[10:]=loss
    t,r=rt(n,k)
    lm=np.full_like(n,.001)
    # Damped, bounded Gauss–Newton. Every seed accepts only downhill steps.
    for _ in range(42):
        a,b,c,g=derivatives(rt,n,k,t,r)
        u=a*a+b*b+lm
        v=c*c+g*g+lm
        z=a*c+b*g
        x=a*(T-t)+b*(R-r)
        y=c*(T-t)+g*(R-r)
        det=np.maximum(u*v-z*z,1e-28)
        dn=np.clip((x*v-y*z)/det,-w/(4*d),w/(4*d))
        nk=np.clip(k+(y*u-x*z)/det,0,kmax)
        nn=np.clip(n+dn,nmin,nmax)
        tn,rn=rt(nn,nk)
        better=(tn-T)**2+(rn-R)**2 < (t-T)**2+(r-R)**2
        lm=np.clip(np.where(better,lm*.25,lm*8),1e-14,1e9)
        n,k,t,r=(np.where(better,p,q) for p,q in ((nn,n),(nk,k),(tn,t),(rn,r)))
    # Shortest path through candidate branches. Pointwise fitting remains
    # unconstrained by neighbors. Continuity influences branch choice only.
    mis=((t-T)**2+(r-R)**2)/tol**2
    prior=((n-n0)/.25)**2+((k-k0)/.25)**2
    cost=mis[:,0]+prior[:,0]
    prev=np.zeros(n.shape,dtype=int)
    for i in range(1,len(w)):
        dn=n[:,i,None]-n[None,:,i-1]
        dk=k[:,i,None]-k[None,:,i-1]
        link=cost[None,:]+smooth*(dn*dn+dk*dk)/.05**2
        prev[:,i]=np.argmin(link,axis=1)
        cost=np.min(link,axis=1)+mis[:,i]+.001*prior[:,i]
    path=np.empty(len(w),dtype=int)
    path[-1]=np.argmin(cost)
    for i in range(len(w)-1,0,-1):path[i-1]=prev[path[i],i]
    idx=(path,np.arange(len(w)))
    nn,kk=n[idx],k[idx]
    kk=np.where(kk<1e-12,0.,kk)
    alt=(((n-nn)**2+(k-kk)**2)>.02**2)&(mis<=2.)
    alt=np.any(alt,axis=0)
    curvature=val(data,'curvature',0,0,1.)
    if curvature:
        if curvature<1e-7: raise ValueError('Масштаб второй разности должен быть ≥ 10⁻⁷. Чтобы отключить регуляризацию, введите 0.')
        if len(w)<3: raise ValueError('Для регуляризации нужны минимум три длины волны.')
        nn,kk=regularize(rt,w,T,R,nn,kk,tol,curvature,(nmin,nmax,kmax))
        notes.append('Включена регуляризация. Сравните с расчётом без неё, чтобы проверить сохранность узких полос.')
    tf,rf=rt(nn,kk)
    bound=(nn<nmin+1e-6)|(nn>nmax-1e-6)|(kk>kmax-1e-6)
    a,b,c,g=derivatives(rt,nn,kk,tf,rf)
    # Weakest singular value of d(T,R)/d(n,k). The noise setting is a
    # scale diagnostic, not a statistical confidence interval.
    jacnorm=np.sqrt(a*a+b*b+c*c+g*g)
    jacdet=abs(a*g-b*c)
    largest=np.sqrt((jacnorm**2+np.sqrt(np.maximum(jacnorm**4-4*jacdet**2,0)))/2)
    weak=jacdet<=tol*np.maximum(largest,1e-15)/.1
    if alt.any():notes.append(f'Альтернативные решения у {int(alt.sum())} точек. Повторите подбор с другим начальным n или сузьте физически допустимый интервал.')
    if weak.any():notes.append(f'Слабая чувствительность у {int(weak.sum())} точек. Малая ошибка T или R может сильно изменить n и k.')
    if bound.any():notes.append(f'Границы поиска достигнуты у {int(bound.sum())} точек. Проверьте диапазоны n и k.')
    if d*span/min(w)>1:notes.append('В интервале n помещается несколько интерференционных порядков. Могут существовать пропущенные ветви.')
    if (T<=tol).any():notes.append('Есть T на уровне заданной погрешности. Определение k по таким точкам ненадёжно.')
    return nn,kk,tf,rf,alt,weak,bound


def solve(data):
    """Return n,k rows, predictions, residuals and branch diagnostics."""
    mode=data.get('mode','slab')
    if mode not in ('slab','film','alpha','ellipsometry'):
        raise ValueError('Неизвестный метод восстановления.')
    rows=data.get('rows')
    if not isinstance(rows,list) or not 2<=len(rows)<=5001:
        raise ValueError('Требуется от 2 до 5001 спектральной точки.')
    if any(not isinstance(r,(list,tuple)) or len(r)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in r) for r in rows):
        raise ValueError('Нужны три числовых столбца без пропусков.')
    w,x,y=np.array(sorted(rows),dtype=float).T
    if min(w)<=0 or max(w)>1e10 or np.any(np.diff(w)<=0):raise ValueError('Длины волн должны быть положительными и разными.')
    lower=data.get('branch','high')=='low'
    alt=weak=bound=np.zeros(len(w),dtype=bool)
    notes=[]
    tol=val(data,'tolerance',.002,1e-6,.5)
    if mode=='ellipsometry':
        angle=math.radians(val(data,'angle',70,1,89.9))
        require((x>=0)&(x<90)&(abs(y)<=720),w,'Для Ψ укажите от 0 до 90° без верхней границы, для Δ — градусы в пределах ±720°.')
        rho=np.tan(np.deg2rad(x))*np.exp(1j*np.deg2rad(y))
        require(abs(1+rho)>1e-8,w,'Сингулярная величина ρ ≈ −1. Используйте другой угол падения.')
        eps=math.sin(angle)**2*(1+math.tan(angle)**2*((1-rho)/(1+rho))**2)
        z=np.sqrt(eps)
        n,k=z.real,abs(z.imag)
        k=np.where(k<1e-12,0.,k)
        notes.append('Псевдоконстанты однородного полупространства. Взята пассивная ветвь k ≥ 0 с учётом возможных соглашений о знаке Δ. Для плёнок эта формула неприменима.')
        if np.any(z.imag>1e-8) and np.any(z.imag< -1e-8):notes.append('Знак мнимой части меняется. Проверьте фазовую калибровку и модель образца.')
        xf=yf=None
    elif mode=='alpha':
        require((x>=0)&(x<=1e15)&(y>=0)&(y<1),w,'Требуются α ≥ 0 в см⁻¹ и 0 ≤ R < 1.')
        k=x*w*1e-7/(4*math.pi)
        n,disc=index_from_reflection(y,k,lower)
        require(disc>=-1e-12,w,'Измеренные α и R не дают действительного n. Проверьте единицы и вклад задней грани.')
        xf,yf=4*math.pi*k/(w*1e-7),reflect(n,k)
    else:
        d=val(data,'thickness',None,1e-4,1e10)
        require((x>=0)&(x<=1)&(y>=0)&(y<1),w,'Укажите T в диапазоне 0…1 и R в диапазоне 0…1 без единицы.')
        require(x+y<=1+2*tol,w,'T + R выше единицы с учётом заданного допуска. Проверьте нормировку.')
        if mode=='slab':n,k,xf,yf=slab(w,x,y,d,lower,notes)
        else:
            if np.any(x+y>1+1e-9):notes.append('Некоторые T + R выше единицы в пределах допуска. Измерения сохранены без нормировки.')
            n,k,xf,yf,alt,weak,bound=film(w,x,y,d,data,notes)
    require(np.isfinite(n)&np.isfinite(k)&(n>0)&(k>=0),w,'Нет физической пары n > 0 и k ≥ 0.')
    if mode in ('slab','alpha'):
        notes.append('Уравнение Френеля имеет две ветви. Выбран '+('меньший' if lower else 'больший')+' корень для n. Обоснуйте выбор независимыми данными.')
    result={'rows':np.column_stack([w,n,k]).tolist(),'warnings':notes,'mode':mode,
            'alternative':alt.tolist(),'weak':weak.tolist(),'boundary':bound.tolist()}
    if xf is not None:
        dy=yf-y
        result.update(prediction=np.column_stack([w,xf,yf]).tolist(),rmseR=float(np.sqrt(np.mean(dy**2))))
        if mode in ('slab','film'):
            dx=xf-x
            result.update(rmseT=float(np.sqrt(np.mean(dx**2))),maxResidual=float(max(abs(dx).max(),abs(dy).max())))
            if result['maxResidual']>tol: notes.append('Максимальный остаток превышает допуск. Проверьте толщину, подложку и ветвь решения.')
    return result
