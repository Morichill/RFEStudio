"""Symmetric GaAs RTD, Pozdnyakov, Borzdov, Komarov (2004), FTP 38, 1097.

Input dimensions in nm, doping in cm^-3, internal energy in eV. See docs/RTD.md.
"""
import numpy as np
from scipy.constants import e, hbar, m_e, k as kB
from scipy.special import expit, roots_legendre
from scipy.optimize import brentq
from scipy.integrate import quad, trapezoid

C = hbar**2/(2*m_e*e)*1e18  # eV nm^2
LIMITS = dict(dim=(3,1,3), x=(1,.05,1), a=(5,2,15), b=(2.26,.5,5),
              temp=(77,20,400), contact=(5e18,1e16,1e19), well=(1e16,0,1e18),
              width=(6,2,15), height=(6,2,15), rough=(.3,0,2), phonon=(36,10,60),
              mass=(.067,.04,.2), barrierMass=(.15,.04,.2), vmax=(.7,.05,1.2),
              count=(141,11,401), points=(801,101,2001))
CHANNELS = ('thermal','optical','impurity','interface')


def _settings(d):
    out = {}
    for key,(default,lo,hi) in LIMITS.items():
        v = d.get(key,default)
        if type(v) not in (int,float) or not lo <= v <= hi:
            raise ValueError(f'{key} — допустимы значения от {lo:g} до {hi:g}.')
        if key in ('dim','count','points'):
            if int(v) != v:
                raise ValueError(f'{key} должно быть целым числом.')
            v = int(v)
        out[key] = v
    for key in CHANNELS:
        out[key] = d.get(key,True)
        if type(out[key]) is not bool:
            raise ValueError('Механизм декогеренции задаётся флажком.')
    out['scheme'] = d.get('scheme','paper')
    if out['scheme'] not in ('paper','flux'):
        raise ValueError('Выберите схему paper или flux.')
    out['bias'] = d.get('bias','centered')
    if out['bias'] not in ('centered','printed'):
        raise ValueError('Выберите вариант отсчёта энергии.')
    return out


def _fermi(s):
    """Fixed contact density including spin, lowest transverse subband."""
    n = s['contact']*1e-21
    dim, width, height = s['dim'],s['width'],s['height']
    if dim==3:
        kf = (3*np.pi**2*n)**(1/3)
    elif dim==2:
        kf = np.sqrt(2*np.pi*n*width)
    else:
        kf = np.pi*n*width*height/2
    zero = C*kf*kf/s['mass']
    t = kB*s['temp']/e
    if zero > 0.6:
        raise ValueError('Энергия Ферми превышает 600 мэВ. Уменьшите концентрацию или сечение.')
    if dim==2:
        ef = t*np.log(np.expm1(zero/t))
    else:
        target = (zero/t)**(dim/2)/dim
        def density(eta):
            top = np.sqrt(max(0.,eta)+45)
            # k/sqrt(2mkT/hbar²) avoids a singular 1-D density of states.
            value = quad(lambda x: x**(dim-1)*expit(eta-x*x),0,top,
                         epsabs=1e-14,points=[np.sqrt(max(eta,0))])[0]
            return value-target
        ef = t*brentq(density,-80,zero/t+30)
    return zero, ef


def _supply(s, ef):
    """Eq. (4), per longitudinal eV, output in A/(cm² eV)."""
    kt = kB*s['temp']
    m = m_e*s['mass']
    t = kt/e
    w, h = s['width']*1e-9, s['height']*1e-9
    scale = e*e/1e4
    if s['dim']==3:
        fac = scale*m*kt/(2*np.pi**2*hbar**3)
        return lambda x: fac*np.logaddexp(0,x/t)
    if s['dim']==1:
        fac = scale/(np.pi*hbar*w*h)
        return lambda x: fac*expit(x/t)
    fac = scale*np.sqrt(2*m*kt)/(np.pi**2*hbar**2*w)
    # Tabulate F_{-1/2} (unnormalized) on the support of both contact terms.
    xmax = max(120.,(ef+s['vmax']/2)/t)
    axis = np.linspace(-45,60,3001)
    z,weights = roots_legendre(144)
    z = (z+1)*np.sqrt(axis[-1]+45)/2
    integ = np.sum(expit(axis[:,None]-z*z)*weights,axis=1)*np.sqrt(axis[-1]+45)/2
    if xmax > axis[-1]:
        extra = np.linspace(axis[-1]+.01,xmax+1,2500)
        # Sommerfeld expansion beyond eta=60.
        integ = np.r_[integ,np.sqrt(extra)*(1-np.pi**2/(24*extra**2)-7*np.pi**4/(384*extra**4))]
        axis = np.r_[axis,extra]
    return lambda x: fac*np.interp(x/t,axis,integ,left=0.)


def _layer(k, mass, length):
    """Propagation of (psi, psi'/mass) with a regular k=0 limit."""
    c = np.cos(k*length)
    b = mass*length*np.sinc(k*length/np.pi)
    return c,b,-k*k/mass**2*b,c


def _mul(a,b):
    A,B,C1,D = a
    p,q,r,s = b
    return A*p+B*r,A*q+B*s,C1*p+D*r,C1*q+D*s


class Device:
    def __init__(self,s):
        self.s = s
        self.t = kB*s['temp']/e
        self.zero, self.ef = _fermi(s)
        self.delta = (self.zero+self.t)*np.exp(-2*self.t/self.zero)
        self.barrier = .693*s['x']+.222*s['x']**2
        self.m = s['mass']
        self.loss = (s['thermal'] or s['optical'] or s['impurity'] and s['well']>0
                     or s['interface'] and s['rough']>0)

    def lengths(self, wave):
        s = self.s
        inv = np.zeros((4,len(wave)))
        pos = wave > 0
        z = wave[pos]
        if s['thermal']:
            inv[0,pos] = self.m*self.t/(2*C*z)
        if s['optical']:
            inv[1,pos] = self.m*(s['phonon']/1000)/(6*np.pi*C*z)
        if s['impurity']:
            inv[2,pos] = (s['well']*1e-21)**(1/3)/3
        if s['interface'] and s['rough']>0:
            y = (np.pi/(2*s['rough']*z))**2
            inv[3,pos] = 1/(s['a']*(y+3*np.exp(-.4*y)))
        return np.vstack([inv.sum(axis=0),inv])

    def barriers(self, energy, slices=32):
        # Left ramp in Fig. 1. Its mirror is obtained by exchanging M11 and M22.
        mb = self.s['barrierMass']
        step = self.s['b']/slices
        matrix = (1,0,0,1)
        for i in range(slices):
            pot = self.barrier+self.delta*(i+.5)/slices
            k = np.sqrt((energy-pot)*mb/C+0j)
            matrix = _mul(_layer(k,mb,step),matrix)
        return matrix

    def solve(self, energy, roots_only=False, slices=32):
        E = np.atleast_1d(energy)
        y = np.sqrt(E/(self.m*C))
        left = self.barriers(E,slices)
        right = left[3],left[1],left[2],left[0]
        wave = np.sqrt((E-self.delta)*self.m/C+0j)
        inv = self.lengths(wave.real)
        def scatter(z):
            well = _layer(z,self.m,self.s['a'])
            a,b,c,d = _mul(right,_mul(well,left))
            numerator = y*y*b+c
            if roots_only:
                return numerator.real
            denominator = 1j*y*(a+d)+y*y*b-c
            T = np.abs(2j*y/denominator)**2
            R = np.abs((numerator+1j*y*(d-a))/denominator)**2
            return np.clip(T,0.,1.),np.clip(R,0.,1.)
        ideal = scatter(wave)
        if roots_only:
            return ideal
        T,R = ideal
        if self.loss:
            # A very short coherence length can overflow complex trig functions
            # right above the well threshold. Attenuation exp(-60) is sufficient.
            Tg,Rg = scatter(wave+1j*np.minimum(.5*inv[0],60/self.s['a']))
            effective = (1-Rg+(Tg if self.s['scheme']=='flux' else 0))/2
        else:
            Tg,Rg,effective = T,R,T
        return T,R,Tg,Rg,effective,inv

    def grid(self):
        stop = max(.45,self.ef+self.s['vmax']+34*self.t,self.delta+.35, self.s['vmax']/2+0.1)
        grid = np.linspace(0,stop,4609)
        f = self.solve(grid,True)
        intervals = np.where(np.signbit(f[1:]) != np.signbit(f[:-1]))[0]
        roots, extra = [],[]
        def numerator(x):
            return self.solve(x,True)[0]
        for j in intervals[:32]:
            root = brentq(numerator,grid[j],grid[j+1],xtol=1e-15,rtol=1e-14)
            if root<=self.delta:
                continue
            roots.append(root)
            slope = abs(numerator(root+1e-7)-numerator(root-1e-7))/2e-7
            scale = min(.005,max(1e-15,2*np.sqrt(root/(self.m*C))/max(slope,1e-30)))
            offset = np.geomspace(.01*scale,.04,250)
            extra.extend([root-offset,root+offset,[root]])
        return stop,roots,extra


def _peak(v,j):
    maxima = np.flatnonzero((j[1:-1]>j[:-2]) & (j[1:-1]>=j[2:]))+1
    out = dict(v=None,j=None,valleyV=None,valleyJ=None,pvcr=None)
    if not len(maxima):
        return out
    i = maxima[0]
    out.update(v=v[i],j=j[i])
    minima = np.flatnonzero((j[1:-1]<j[:-2]) & (j[1:-1]<=j[2:]))+1
    after = minima[minima>i]
    if len(after):
        k=after[0]
        out.update(valleyV=v[k],valleyJ=j[k],pvcr=j[i]/j[k] if j[k]>0 else None)
    return out


def run(d):
    s = _settings(d)
    dev = Device(s)
    stop,roots,extra = dev.grid()
    volts = np.linspace(0,s['vmax'],s['count'])
    regular = np.linspace(0,stop,max(5201,int(10*stop/dev.t)+1))
    # Include every moving integration endpoint as well as near-resonance nodes.
    E = np.unique(np.concatenate([regular,volts/2,[dev.delta],*extra]))
    E = E[(E>=0)&(E<=stop)]
    T,_,Tg,Rg,Teff,_ = dev.solve(E)
    supply = _supply(s,dev.ef)
    printed = s['bias']=='printed'
    collector = supply(dev.ef-E)
    j,jc = np.zeros_like(volts),np.zeros_like(volts)
    for i,v in enumerate(volts[1:],1):
        ind = np.searchsorted(E,v/2)
        en = E[ind:]
        # en = E+U/2. Keep the printed arguments available separately.
        f = (supply(dev.ef+v-en)-collector[ind:] if printed else
             supply(dev.ef+v/2-en)-supply(dev.ef-v/2-en))
        j[i] = trapezoid(Teff[ind:]*f,en)
        jc[i] = trapezoid(T[ind:]*f,en)
    derivative = np.gradient(j,volts)
    peak,peak0 = _peak(volts,j),_peak(volts,jc)
    warnings = []
    if printed:
        warnings.append('Энергетические аргументы взяты буквально из (3). Положение пика может существенно отличаться от рисунка 2.')
    else:
        warnings.append('Общий нуль энергии в R и f. Это вариант модели с изменённым аргументом f по сравнению с печатной формулой (3).')
    if not dev.loss:
        warnings.append('Декогеренция отключена. Для обеих кривых взято когерентное прохождение T.')
    elif s['scheme']=='paper':
        warnings.append('Формула (3) предполагает Tg ≪ 1−Rg. При слабой декогеренции сравните с вариантом сохранения потока.')
    if s['dim']<3:
        w = max(s['width'],s['height'] if s['dim']==1 else 0)
        if dev.ef+4*dev.t > 3*np.pi**2*C/(s['mass']*w*w):
            warnings.append('Возможно заполнение следующих поперечных подзон. Учтена только основная.')
    if peak['v'] is None or peak['valleyV'] is None:
        warnings.append('Пара пик–долина не найдена. Проверьте диапазон и шаг по напряжению.')
    # Provide an energy trace with the same exact resonance locations as the integral.
    smooth = np.linspace(0,stop,s['points'])
    for root in roots:
        near = np.argmin(abs(smooth-root))
        if 0<near<len(smooth)-1:
            smooth[near] = root
    T,R,Tg,Rg,Teff,inv = dev.solve(smooth)
    spec = []
    for i,en in enumerate(smooth):
        lengths = [1/u if u>0 else None for u in inv[:,i]]
        spec.append(dict(energy=en*1000,T=T[i],R=R[i],Tg=Tg[i],Rg=Rg[i],Teff=Teff[i],
                         L=lengths[0],L1=lengths[1],L2=lengths[2],L3=lengths[3],L4=lengths[4]))
    iv = [dict(v=v,j=value,coherent=c,derivative=g) for v,value,c,g in zip(volts,j,jc,derivative)]
    return dict(settings=s,iv=iv,spectrum=spec,peak=peak,coherentPeak=peak0,
                E0=dev.zero*1000,Ef=dev.ef*1000,delta=dev.delta*1000,barrier=dev.barrier*1000,
                resonance=roots[0]*1000 if roots else None,warnings=warnings)
