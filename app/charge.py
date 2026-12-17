"""Steady 1-D drift-diffusion, ohmic contacts, one homogeneous semiconductor.

Public inputs are in the units shown in docs/Charge.md. Internal lengths are
cm, densities cm^-3, currents A/cm^2. Potential and quasi-Fermi voltages are
scaled by kT/q. Fluxes live on links and all sources in nodal control volumes.
"""
import math
import numpy as np
from scipy.linalg import solve_banded
from scipy.special import exprel

Q = 1.602176634e-19
KB = 1.380649e-23
E0 = 8.8541878128e-14  # F/cm


def _value(d, key, lo, hi, integer=False):
    x = d.get(key)
    if type(x) not in (int, float) or not lo <= x <= hi or integer and x != int(x):
        raise ValueError(f'Параметр {key} должен быть {"целым " if integer else ""}в диапазоне от {lo:g} до {hi:g}.')
    return int(x) if integer else float(x)


def _coeff(x):
    """B(x) = x / expm1(x), and its logarithmic derivative."""
    b = 1/exprel(x)
    small = np.abs(x)<.001
    u = np.where(small,1.,x)
    l = np.where(small,-.5-x/12+x*x*x/720,1/u+1/np.expm1(-u))
    return b, l


def _grid(zones, nodes):
    if not isinstance(zones, list) or not 1<=len(zones)<=12:
        raise ValueError('Укажите от 1 до 12 областей легирования.')
    lengths = np.array([_value(z, 'nm', 1, 1.e6) for z in zones])*1.e-7
    concentrations = [_value(z,'dop',-1.e20,1.e20) for z in zones]
    # Allocate at least four intervals per zone, then distribute the rest
    # according to physical length. Interfaces fall exactly on mesh nodes.
    counts=4+np.diff(np.rint(np.r_[0,np.cumsum(lengths)]/sum(lengths)*(nodes-1-4*len(zones)))).astype(int)
    h=np.repeat(lengths/counts,counts)
    c=np.repeat(concentrations,counts)
    doping=np.r_[c[0],(h[:-1]*c[:-1]+h[1:]*c[1:])/(h[:-1]+h[1:]),c[-1]]
    return np.r_[0,np.cumsum(h)],h,doping


def _source(x,h,g,alpha):
    # Cell-average the prescribed attenuation profile over the whole device.
    # Generation in the half cells at ideal contacts is immediately quenched.
    if not alpha: return np.full_like(x,g)
    edges = np.r_[0,x[:-1]+h/2,x[-1]]
    return g*x[-1]/(-np.expm1(-alpha*x[-1]))*np.exp(-alpha*edges[:-1])*(-np.expm1(-alpha*np.diff(edges)))/np.diff(edges)


def _initial_shift(conductance, source):
    """Exact no-recombination linear transport in the equilibrium potential.

    Use the 1-D Green function of a chain with ideal contacts on both ends.
    This avoids subtracting two very large, nearly equal contact contributions.
    """
    r=1/conductance
    left=np.cumsum(r)[:-1]
    right=np.cumsum(r[::-1])[-2::-1]
    sub=left*source
    add=right*source
    increment=right/r.sum()*np.cumsum(sub)+left/r.sum()*np.r_[np.cumsum(add[::-1])[-2::-1],0.]
    return np.log1p(increment)


class _Failed(Exception):
    pass


class Device:
    def __init__(self,d):
        self.vt=KB*_value(d,'temperature',100,1200)/Q
        self.ni=_value(d,'ni',1e-40,1.e20)
        self.eps=E0*_value(d,'eps_r',1.,500.)
        self.mun=_value(d,'mu_n',1.e-6,1.e6)
        self.mup=_value(d,'mu_p',1.e-6,1.e6)
        self.tn=_value(d,'tau_n',1.e-6,1.e10)*1.e-9
        self.tp=_value(d,'tau_p',1.e-6,1.e10)*1.e-9
        self.g=_value(d,'g',0,1e32)
        self.alpha=_value(d,'alpha',0,1.e8)
        self.nodes=_value(d,'nodes',61,2001,True)
        self.x,self.h,self.dop=_grid(d.get('zones'),self.nodes)
        self.w=(self.h[:-1]+self.h[1:])/2
        self.gen=_source(self.x,self.h,self.g,self.alpha)
        if 'generation' in d:
            profile=np.asarray(d['generation'],float)
            if profile.ndim!=1 or not profile.size or not np.isfinite(profile).all() or min(profile)<0:raise ValueError('Проверьте G(z).')
            edges=np.r_[0,(self.x[:-1]+self.x[1:])/2,self.x[-1]]
            integral=np.interp(edges,np.linspace(0,self.x[-1],len(profile)+1),np.r_[0,profile.cumsum()]*self.x[-1]/len(profile))
            self.gen=np.diff(integral)/np.diff(edges)
        self.dist=self.gen[1:-1]*self.w
        self.q0=np.arcsinh(self.dop/(2*self.ni))
        self.acoef=self.eps*self.vt/Q/self.h
        self.col=3*np.arange(self.nodes-2)
        self.init=self.equilibrium()

    def equilibrium(self):
        phi=self.q0.copy()
        a=self.acoef
        mat=np.zeros((3,self.nodes-2))
        mat[0,1:]=mat[2,:-1]=-a[1:-1]
        for _ in range(160):
            n,p=self.ni*np.exp(phi[1:-1]),self.ni*np.exp(-phi[1:-1])
            mat[1,:]=a[1:]+a[:-1]+self.w*(n+p)
            f=np.diff(a*np.diff(phi))+self.w*(self.dop[1:-1]+p-n)
            delta=solve_banded((1,1),mat,f)
            phi[1:-1]+=np.clip(delta,-3.,3.)
            if np.max(np.abs(delta))<1e-10: break
        else: raise _Failed('уравнение Пуассона в равновесии')
        state=np.array([phi,np.zeros_like(phi),np.zeros_like(phi)])
        if self.g:
            b,_=_coeff(np.diff(phi))
            # At f_n = f_p = 0 the edge coefficients simplify.
            fn=_initial_shift(self.vt*self.mun/self.h*self.ni*np.exp(phi[1:])*b,self.dist)
            fp=_initial_shift(self.vt*self.mup/self.h*self.ni*np.exp(-phi[:-1])*b,self.dist)
            state[1,1:-1]=-fn
            state[2,1:-1]=fp
        return state

    def fields(self,s):
        u,v,w=s
        a=self.ni
        n=a*np.exp(u-v)
        p=a*np.exp(w-u)
        den=self.tp*(n+a)+self.tn*(p+a)
        recomb=(a*a)*np.expm1(w-v)/den
        dv,dw=np.diff(v),np.diff(w)
        b,l=_coeff(np.diff(u))
        # Electron and hole flux per unit charge. expm1 preserves tiny
        # quasi-Fermi voltage differences near equilibrium.
        cn=self.vt*self.mun/self.h*n[1:]*b
        cp=self.vt*self.mup/self.h*p[:-1]*b
        jn=-cn*np.expm1(dv)
        jp=-cp*np.expm1(dw)
        return n,p,recomb,den,cn,cp,jn,jp,l

    def step(self,s):
        n,p,r,den,cn,cp,jn,jp,l=self.fields(s)
        a=self.acoef
        nt,pt=n[1:-1],p[1:-1]
        rhs=np.empty((self.nodes-2,3))
        rhs[:,0]=np.diff(a*np.diff(s[0]))+self.w*(self.dop[1:-1]+pt-nt)
        net=r[1:-1]*self.w-self.dist
        rhs[:,1]=np.diff(jn)-net
        rhs[:,2]=np.diff(jp)+net
        # Assemble dF_i/dstate_j, with 3×3 nearest-neighbour blocks.
        bands=np.zeros((11,3*(self.nodes-2)))
        def add(e,var,left,mid,right):
            delta=e-var
            j=self.col+var
            bands[5+delta,j]=mid
            bands[8+delta,j[:-1]]=left[1:]
            bands[2+delta,j[1:]]=right[:-1]
        add(0,0,a[:-1],-a[:-1]-a[1:]-self.w*(nt+pt),a[1:])
        bands[4,self.col+1]=self.w*nt
        bands[3,self.col+2]=self.w*pt
        # Derivatives of link currents wrt the left/right potentials.
        for edge,(ji,di,dj) in enumerate(((jn,-jn*l,jn*(1+l)),(jp,-jp*(1+l),jp*l)),1):
            add(edge,0,-di[:-1],di[1:]-dj[:-1],dj[1:])
        cl=cn*np.exp(np.diff(s[1]))
        cr=cp*np.exp(np.diff(s[2]))
        add(1,1,-cl[:-1],cl[1:]+cn[:-1],-cn[1:])
        add(2,2,-cp[:-1],cp[1:]+cr[:-1],-cr[1:])
        # SRH derivatives at the nodes.
        ri=r[1:-1]
        for j,q in enumerate((-ri*(self.tp*nt-self.tn*pt),-nt*(pt-ri*self.tp),pt*(nt-ri*self.tn))):
            deriv=self.w*q/den[1:-1]
            bands[6-j,self.col+j]-=deriv
            bands[7-j,self.col+j]+=deriv
        # Scale equations prior to pivoting. Carrier densities can differ
        # by many decades between p and n contacts.
        scale=np.abs(bands[5]).clip(1e-160)
        for k in range(11):
            start=max(0,5-k)
            end=bands.shape[1]-max(0,k-5)
            bands[k,start:end]/=scale[start+k-5:end+k-5]
        delta=solve_banded((5,5),bands,-rhs.ravel()/scale,overwrite_ab=True).reshape((-1,3))
        return delta.T

    def point(self,initial,bias):
        s=initial.copy()
        change=bias/self.vt-s[1,0]
        if change:
            # Interpolate bias between the contacts as Newton predictor.
            s+=change*(1-self.x/self.x[-1])
        s[:,0]=[self.q0[0]+bias/self.vt,bias/self.vt,bias/self.vt]
        s[:,-1]=[self.q0[-1],0.,0.]
        for _ in range(85):
            delta=self.step(s)
            err=np.max(np.abs(delta))
            if not np.isfinite(err): break
            s[:,1:-1]+=delta*min(1.,2.8/max(err,1e-15))
            if err<2.e-8: return s
        raise _Failed(f'смещение {bias:g} В')

    def advance(self,previous,v0,v):
        # Continuation from zero, halving only failed voltage steps.
        step=max(1,int(math.ceil(abs(v-v0)/(.075 if self.vt>.018 else .035))))
        for b in np.linspace(v0,v,step+1)[1:]:
            try: previous=self.point(previous,b)
            except (_Failed,np.linalg.LinAlgError,FloatingPointError):
                previous=self.point(previous,(v0+b)/2)
                previous=self.point(previous,b)
            v0=b
        return previous

    def inspect(self,s,bias,full):
        n,p,recomb,den,cn,cp,jn,jp,l=self.fields(s)
        current=Q*(jn+jp)
        # Reconstruct J from the minority-carrier contacts on each side.
        # This is much better conditioned than the majority-carrier flux in
        # the neutral bulk of an unbiased or reverse-biased diode.
        net=Q*np.sum(self.w*recomb[1:-1]-self.dist)
        if self.dop[0]<0<self.dop[-1]: j=Q*(jn[0]+jp[-1])+net
        elif self.dop[0]>0>self.dop[-1]: j=Q*(jp[0]+jn[-1])-net
        else: j=np.median(current)
        e=-self.vt*np.diff(s[0])/self.h
        out=dict(V=float(bias),J=float(j),spread=float(np.max(np.abs(current-j))),maxE=float(np.max(abs(e))))
        if full:
            sigma=Q*(n*self.mun+p*self.mup)
            out.update(z_nm=(self.x*1e7).tolist(),potential=(s[0]*self.vt).tolist(),n=n.tolist(),p=p.tolist(),
                       vn=(s[1]*self.vt).tolist(),vp=(s[2]*self.vt).tolist(),sigma=sigma.tolist(),
                       G=self.gen.tolist(),SRH=recomb.tolist(),dop=self.dop.tolist(),
                       mid_nm=((self.x[:-1]+self.h/2)*1e7).tolist(),
                       E=e.tolist(),Jn=(Q*jn).tolist(),Jp=(Q*jp).tolist())
        return out


def _drude(d):
    """Effective dielectric perturbation, relative to a user-specified dark spectrum."""
    from optics import sample
    lo=_value(d,'lo',1,1e8)
    hi=_value(d,'hi',1,1e8)
    if lo>=hi: raise ValueError('Верхняя граница спектра должна превышать нижнюю.')
    count=_value(d,'count',2,5001,True)
    wave=np.linspace(lo,hi,count)
    base=np.array(sample(d['mat'],wave.tolist()))
    index=base[:,0]+1j*base[:,1]
    eps=index*index
    omega=2*math.pi*299792458/(wave*1e-9)
    for carrier in ['n','p']:
        excess=_value(d,'delta_'+carrier,-1e26,1e26)*1e6
        m=9.1093837139e-31*_value(d,'mass_'+carrier,.0001,2000.)
        mu=_value(d,'mu_'+carrier,1e-6,1.e6)*1e-4
        eps-=excess*Q**2/(E0*100*m)/(omega*(omega+1j*Q/(mu*m)))
    corrected=np.sqrt(eps)
    if np.any(corrected.imag<0) or np.any(corrected.real<=0):
        raise ValueError('Результат не соответствует пассивному материалу. Проверьте потери в опорном спектре и концентрации.')
    diff=corrected-index
    return dict(rows=np.column_stack((wave,corrected.real,corrected.imag,diff.real,diff.imag)).tolist())


def run(d):
    if d.get('action')=='drude':
        return _drude(d)
    vmin=_value(d,'vmin',-5,5)
    vmax=_value(d,'vmax',-5,5)
    count=_value(d,'count',1,121,True)
    if count>1 and vmax<=vmin: raise ValueError('Укажите возрастающий диапазон напряжений.')
    sample=_value(d,'sample',-5,5)
    voltages=np.linspace(vmin,vmax,count)
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            dev=Device(d)
            initial=dev.point(dev.init,0.)
            points={0.:dev.inspect(initial,0.,True)}
            for direction in [-1,1]:
                last=0.
                state=initial
                for voltage in sorted(set([sample,*voltages]),key=abs):
                    if voltage*direction<=0: continue
                    state=dev.advance(state,last,voltage)
                    points[voltage]=dev.inspect(state,voltage,voltage==sample)
                    last=voltage
    except (_Failed,np.linalg.LinAlgError,FloatingPointError,OverflowError) as e:
        raise ValueError('Нет устойчивого решения. Проверьте концентрации, уменьшите напряжение или генерацию, уточните сетку. '+str(e)) from e
    warn=[]
    if max(max(points[sample]['n']),max(points[sample]['p']))>1e18:
        warn.append('При высоких концентрациях носителей проверьте вырождение и оже-рекомбинацию. При высоком уровне инжекции стационарная оценка может быть недостоверной.')
    if np.max(abs(dev.dop))>1.e18:
        warn.append('При сильном легировании проверьте применимость невырожденной статистики и постоянных подвижностей.')
    if np.max(dev.h)>2*np.sqrt(dev.eps*dev.vt/Q/max(max(abs(dev.dop)),dev.ni)):
        warn.append('Шаг превышает удвоенную минимальную дебаевскую длину. Проверьте сходимость по сетке.')
    if max(pt['maxE'] for pt in points.values())>1e4:
        warn.append('В сильном поле возможны насыщение скорости и ударная ионизация. Модель их не учитывает.')
    if any(pt['spread']>max(1e-7*abs(pt['J']),1e-7) for pt in points.values()):
        warn.append('Распределение суммарного тока заметно зависит от координаты. Проверьте сетку и разрядность.')
    if dev.g and 1-dev.dist.sum()/(dev.g*dev.x[-1])>.02:
        warn.append('Свыше 2 % генерации приходится на полуячейки контактов. Увеличьте число узлов или уменьшите шаг у поверхности.')
    return dict(iv=[{k:points[v][k] for k in ('V','J','spread','maxE')} for v in voltages],
                builtin=float((dev.q0[-1]-dev.q0[0])*dev.vt),profile=points[sample],
                eqn=points[0.]['n'],eqp=points[0.]['p'],warnings=warn,jgen=float(Q*dev.dist.sum()),jsc=points[0.]['J'])
