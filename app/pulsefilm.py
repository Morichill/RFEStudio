"""Repeated exposures of one target. SI internally, per-pixel film optics."""
import numpy as np
from scipy.constants import e, k, hbar, c
from laser import _num
from nanoflow import divide
import grains


def validate(cfg):
    if 'series' not in cfg:
        return
    s = cfg['series']
    if not isinstance(s, dict) or 'nano' not in cfg:
        raise ValueError('Для серии с покрытием включите перенос частиц в AMR.')
    for key, low, high in [('shots',1,32),('bins',3,16),('tracers',0,128)]:
        if type(s.get(key)) is not int or not low <= s[key] <= high:
            raise ValueError(f'{key} — целое от {low} до {high}.')
    for name in ('continue_plume','feedback','backheat','recycle','separate','em','burst','gpu_field','coherent','maxwell','leaf_wave','pic','wall_diffusion','ions','mcc','field_amr','wall_fitted'):
        if type(s.get(name,False)) is not bool:
            raise ValueError('Проверьте параметры переноса факела и обратной связи.')
    if 'powers' in s:
        if not isinstance(s['powers'],list) or len(s['powers']) != s['shots']:
            raise ValueError('Укажите по одному множителю мощности на импульс.')
        for factor in s['powers']:
            _num(factor,'Множитель мощности',1e-8,100)
    for key, low, high in [('gap_ns',0,1e12),('relax_ns',1e-4,1e12),('sinter_Hz',0,1e16),
                           ('activation_eV',0,30),('fracture_Jkg',1,1e12),('screen_nm',0,1e6)]:
        _num(s.get(key),key,low,high)
    if s.get('separate') and not s.get('feedback'):
        raise ValueError('Для отдельных скоростей включите обратное влияние взвеси.')
    if s.get('em') and not (s.get('separate') and cfg['nano']['charge'] and (s['screen_nm'] or s.get('maxwell'))):
        raise ValueError('Для связи полей нужны отдельные скорости, обратное влияние, зарядка и длина экранирования.')
    if s.get('coherent'):
        if not s.get('burst'):
            raise ValueError('Для интерференции включите общую шкалу.')
        for key in ('phase_deg','polar_deg'):
            if not isinstance(s.get(key),list) or len(s[key])!=s['shots']:
                raise ValueError('Укажите фазу и угол поляризации для каждого импульса.')
            for x in s[key]:
                _num(x,key,-360000,360000)
    if s.get('wall_fitted') and not s.get('wall_diffusion'):
        raise ValueError('Для уточнённого потока включите диффузию у стенки.')
    import lxcat
    lxcat.validate(s.get('lxcat',{}))
    for flag in ('coulomb','local_pairs','pic_heat'):
        if type(s.get(flag,False)) is not bool:
            raise ValueError('Проверьте переключатели PIC.')
    if s.get('coulomb') and not s.get('ions'):
        raise ValueError('Для кулоновских столкновений включите подвижные ионы PIC.')
    import mixture
    z = s.get('z_max',1)
    if type(z) is not int or not 1<=z<=4:
        raise ValueError('Допустимы зарядовые состояния от 1 до 4.')
    mixture.validate(s)
    import neutral_gas
    neutral_gas.validate(s,cfg)
    if type(s.get('closed_energy',False))!=bool or (s.get('closed_energy') and
            not (s.get('energy_projection') and s.get('pic_heat'))):
        raise ValueError('Для общего замыкания включите проекцию энергии и передачу тепла PIC.')
    if (z>1 or s.get('local_pairs') or s.get('pic_heat') or s.get('lxcat')) and not s.get('mcc'):
        raise ValueError('Включите PIC-MCC для реакций, импорта и теплового обмена.')
    _num(s.get('ln_lambda',8.),'Кулоновский логарифм',1,40)
    for key,lo,hi in [('ion_thresholds',.001,1e6),('ion_cross',0.,1e-14)]:
        if key in s:
            if not isinstance(s[key],list) or len(s[key])!=3:
                raise ValueError('Задайте по три значения для ступеней ионизации.')
            for x in s[key]:
                _num(x,key,lo,hi)
    if s.get('field_amr') and not s.get('leaf_wave'):
        raise ValueError('Уточнение по полю требует волн на AMR.')
    if (s.get('ions') or s.get('mcc')) and not s.get('pic'):
        raise ValueError('Для ионов и столкновений включите PIC.')
    if s.get('mcc') and not s.get('ions'):
        raise ValueError('Для PIC-MCC включите подвижные ионы.')
    if s.get('wall_diffusion') and not s.get('separate'):
        raise ValueError('Для пристеночной диффузии нужны отдельные скорости.')
    if s.get('pic') and not s.get('leaf_wave'):
        raise ValueError('Для PIC включите волновой решатель на AMR.')
    if s.get('leaf_wave'):
        if not s.get('maxwell'):
            raise ValueError('Для волн на AMR включите динамику Максвелла.')
        layers = s.get('pml',0)
        if (type(layers) is not int or type(cfg['volume'].get('nz')) is not int
                or not 0<=2*layers<min(cfg['side'],cfg['volume']['nz'])):
            raise ValueError('Толщина PML в ячейках должна быть меньше половины минимального размера сетки.')
        if s.get('pic'):
            if type(s.get('ppc',8)) is not int or s.get('ppc',8) not in range(2,65,2):
                raise ValueError('PIC требует от 2 до 64 макрочастиц на ячейку, чётное число.')
            for key,default,lo,hi in [('ion_u',40.,1,300),('ion_K',300.,0,1e7),
                    ('neutral_m3',0.,0,1e29),('elastic_m2',0.,0,1e-14),('cx_m2',0.,0,1e-14),
                    ('impact_m2',0.,0,1e-14),('alpha_m3s',0.,0,1e-8),('threshold_eV',15.,.01,1e4)]:
                _num(s.get(key,default),key,lo,hi)
            if type(s.get('pic_slots',8)) is not int or not 2<=s.get('pic_slots',8)<=16:
                raise ValueError('Резерв PIC требует от 2 до 16 мест на исходную пару.')
            for key,default,bound in [('pic_seed',271828,2147483647),('pic_initial_seed',271828,2147483647),('gauss_steps',0,64)]:
                if type(s.get(key,default)) is not int or not 0<=s.get(key,default)<=bound:
                    raise ValueError('Проверьте число коррекций и начальное состояние PIC-MCC.')
            _num(s.get('pic_K',300.),'Температура PIC',0,1e6)
            _num(s.get('seed_ne',0.),'Начальная концентрация PIC',0,1e27)
    if s.get('maxwell'):
        if not s.get('em'):
            raise ValueError('Для динамики Максвелла включите связь полей E и B.')
        _num(s.get('probe_Vm',0.),'Пробное поле',0.,1e7)
        if type(s.get('em_steps',1)) is not int or not 1<=s.get('em_steps',1)<=64:
            raise ValueError('Число подшагов Максвелла должно быть от 1 до 64.')
    if s.get('burst'):
        _num(s.get('period_ns'),'Период серии',0,1e9)
    elif s.get('continue_plume') and s['shots']>1:
        step = _num(s.get('gap_step_ns',.01),'Шаг факела в паузе',1e-6,1e3)
        from interpulse import schedule
        _num(s.get('regrid_ns',.01),'Интервал AMR',1e-6,1e6)
        ticks,substeps = schedule(s)
        if ticks*substeps>4096:
            raise ValueError('Более 4096 шагов факела в паузе. Сократите паузу или измените шаг.')


def timeline(s,tau,gaussian,cool,mesh):
    """Sum integrated intensities on a shared clock, including fractional shifts."""
    from scipy.special import erf,erfc
    from laser import _time_steps
    span = tau*(6 if gaussian else 1)
    starts = np.arange(s['shots'])*s['period_ns']*1e-9
    powers = np.asarray(s.get('powers',[1.]*len(starts)))
    duration = span+starts[-1]
    n = int(np.ceil(duration/span*(200 if gaussian else 100)*mesh))
    if n>4000:
        raise ValueError('Слишком длинная общая шкала. Уменьшите период или число импульсов.')
    times = np.linspace(0.,duration,n+1)
    edges = np.unique(np.r_[times,starts,starts+span])
    times = edges[np.r_[np.diff(edges)>1e-12*tau,True]]
    if cool:
        tail,_ = _time_steps(tau,gaussian,cool,mesh)
        times = np.r_[times,duration+(tail[tail>span]-span)]
    if len(times)>4097:
        raise ValueError('Общая шкала превышает 4096 интервалов.')
    t = np.clip((times[:,None]-starts)/span,0,1)
    if gaussian:
        z = 2*np.sqrt(np.log(2))*(6*t-3)
        # Use the smaller tail for differences far from the pulse maximum.
        parts = np.where(z[:-1]>=0,-np.diff(erfc(z),axis=0),
                         np.where(z[1:]<=0,np.diff(erfc(-z),axis=0),np.diff(erf(z),axis=0)))
    else:
        parts = np.diff(t,axis=0)
    parts = np.maximum(0.,parts)
    parts *= powers/parts.sum(axis=0)
    return times,parts


def coherent_weights(s,times,parts,tau,gaussian):
    """Common carrier, absolute phase at a shared reference plane, linear Jones vectors."""
    if not s.get('coherent'):
        return parts.sum(axis=1)
    phase = np.deg2rad(np.remainder(s['phase_deg'],360))
    angle = np.deg2rad(np.remainder(s['polar_deg'],360))
    jones = np.exp(1j*phase[:,None])*np.column_stack((np.cos(angle),np.sin(angle)))
    # All pulse edges are time nodes. Normalise each quadrature envelope to
    # its analytic integral before adding fields, including truncated tails.
    x,w = np.polynomial.legendre.leggauss(8 if gaussian else 1)
    delays = np.arange(len(angle))*s['period_ns']*1e-9
    total = np.empty(len(parts))
    for first in range(0,len(parts),128):
        chunk = slice(first,first+128)
        t = times[1:][chunk,None]+.5*(x-1)*np.diff(times)[chunk,None]
        if gaussian:
            q = (t[:,:,None]-delays)/tau-3
            amp = np.exp(-2*np.log(2)*q*q)
        else:
            amp = np.ones((*t.shape,len(angle)))
        norm = np.einsum('ijk,j,ijk->ik',amp,w,amp)
        amp *= np.sqrt(divide(parts[chunk],norm))[:,None,:]
        field = np.einsum('ijk,kl->ijl',amp,jones)
        total[chunk] = np.einsum('ijk,j->i',abs(field)**2,w)
    total[total<1e-28*parts.sum(axis=1)] = 0.
    return total


def optics(a, sections, area, rho, wavelengths, gpu=None):
    """A freestanding screen in front of the existing target reflection model."""
    mass, count = sections[...,0], sections[...,1]
    total = mass.sum(axis=1)
    radii = np.cbrt(3*divide(mass,count)/(4*np.pi*rho))*1e9
    size = total/(area*rho*a['fill'])*1e9
    wl = np.asarray(wavelengths).reshape(1,-1)
    if gpu:
        factors = np.column_stack((2*np.pi*hbar*c/e*1e9/wl.ravel(),2*np.pi/wl.ravel()))
        pack = np.stack((a['fill']*divide(mass,total[:,None]),
                         a['damping']+hbar/e*a['surface']*1e9/np.maximum(radii,1e-9)),axis=-1)
        data = np.column_stack((size,pack.reshape(len(mass),-1)))
        n = len(mass)*wl.size
        out = gpu.run('screen_optics',n,[wl.size,mass.shape[1],a['eps'],a['plasma']**2],
                      [factors,data],3*n).reshape(len(mass),wl.size,3)
        if np.max(out.sum(axis=-1))>1+1e-9:
            raise ArithmeticError('Нарушена пассивность экрана на GPU.')
        return out
    b = np.zeros((len(mass),wl.size), complex)
    for m,r in zip(mass.T,radii.T):
        if not m.any():
            continue
        eps = grains.metal(a, np.maximum(r[:,None],1e-9), wl)**2
        b += divide(m,total)[:,None]*(eps-1)/(eps+2)
    b *= a['fill']
    n = np.sqrt((1+2*b)/(1-b))
    phase = np.exp(2j*np.pi*n*size[:,None]/wl)
    r = (1-n)/(1+n)
    den = 1-r*r*phase**2
    R = abs(r*(1-phase**2)/den)**2
    T = abs((1-r*r)*phase/den)**2
    if not np.isfinite(R+T).all() or np.max(R+T)>1+1e-9:
        raise ArithmeticError('Нарушена пассивность экрана.')
    return np.stack((R,T,np.maximum(0.,1-R-T)),axis=-1)


class Film:
    def __init__(self, c, area):
        self.cfg, self.opt, self.area = c['series'], c['aerosol'], area
        self.layer = np.zeros((c['side']**2,self.cfg['bins'],3))
        self.gas = None
        self.mass = self.position = self.heat = None
        self.rows, self.maps, self.spectra, self.fdtd = [], [], [], []
        self.dose = np.zeros(len(self.layer))
        self.refl = 0.
        self.warnings, self.records, self.paths = [], [], []

    def start(self, wavelength, rho, gpu):
        self.rta = optics(self.opt,self.layer,self.area,rho,[wavelength],gpu)[:,0]
        self.entry = self.rta.copy()
        self.old = self.layer[:,:,0].sum(axis=1)
        self.added = np.zeros_like(self.layer)
        self.evaporated = np.zeros_like(self.old)
        self.enthalpy = np.zeros_like(self.old)
        self.dose.fill(0.)
        self.refl = 0.

    def expose(self, light, dt):
        q = light*(self.area*dt)
        self.refl += q@self.rta[:,0]
        self.dose += q*self.rta[:,2]
        self.enthalpy += q*self.rta[:,2]
        return light*self.rta[:,1]

    def ablate(self, p, ambient):
        m = self.layer[:,:,0].sum(axis=1)
        boil = (p['tb'][0]-ambient)*p['cp'][0]+p['fusion'][0]
        amount = np.minimum(m,np.maximum(0.,self.enthalpy-boil*m)/p['vapor'][0])
        self.enthalpy = np.maximum(0.,self.enthalpy-amount*(boil+p['vapor'][0]))
        self.evaporated += amount
        self.layer *= (1-divide(amount,m))[:,None,None]
        self.enthalpy[amount>=m] = 0.
        return amount, amount*boil

    def refresh(self,cloud,wavelength,gpu,changed):
        if self.cfg.get('burst') and not np.array_equal(cloud.pop.deposit,self.added):
            self.layer += cloud.pop.deposit-self.added
            self.added[:] = cloud.pop.deposit
            changed = True
        if changed:
            self.rta = optics(self.opt,self.layer,self.area,cloud.rho,[wavelength],gpu)[:,0]

    def finish(self, cloud, gas, p, duration, ambient, wavelength, coverage, absorbed, report):
        from populations import regroup
        self.rho = cloud.rho
        if cloud.pop.paths:
            self.paths = cloud.pop.paths
            self.last_track = len(self.rows)+1
        s = self.cfg
        old = self.layer[:,:,0].sum(axis=1)
        # The shared clock already includes deposits transferred at each step.
        specific = divide(self.enthalpy if s.get("recycle") or s.get("burst") else self.dose,old)
        hot = np.minimum(p['tb'][0],ambient+specific/p['cp'][0])
        boil = (p['tb'][0]-ambient)*p['cp'][0]+p['fusion'][0]
        lost = np.clip((specific-boil)/p['vapor'][0],0.,1.)
        evap = old@lost+self.evaporated.sum()
        self.layer *= (1-lost)[:,None,None]
        count = self.layer[:,:,1]
        before = count.copy()
        sinter = s['sinter_Hz']*np.exp(-s['activation_eV']*e/(k*hot))
        count /= 1+duration*sinter[:,None]
        merged = (before-count).sum()
        before = count.copy()
        split = np.clip(specific/s['fracture_Jkg']-1,0.,1.)
        count[:] = np.minimum(count*(1+split[:,None]), self.layer[:,:,0]/gas.atom)
        fragments = np.maximum(0.,count-before).sum()
        self.layer += cloud.pop.deposit-self.added
        self.layer = regroup(self.layer,cloud.rho)
        mass = self.layer[:,:,0].sum(axis=1)
        old = self.old
        residual = abs(old.sum()+cloud.surface[:,0].sum()-evap-mass.sum())
        err = residual/max(old.sum()+cloud.surface[:,0].sum(),1e-300)
        if not np.isfinite(err) or err>1e-8:
            raise ArithmeticError('Нарушен баланс накопленного покрытия.')
        weights = coverage/coverage.sum()
        wl = np.unique(np.r_[np.arange(350.,1001.,5.),wavelength])
        average = np.zeros((len(wl),3))
        for j in range(0,len(wl),32):
            report(99,'Оптика накопленного покрытия')
            rta = optics(self.opt,self.layer,self.area,cloud.rho,wl[j:j+32],gas.gpu)
            average[j:j+32] = np.einsum('i,ijk->jk',weights,rta)
        post = optics(self.opt,self.layer,self.area,cloud.rho,[wavelength],gas.gpu)[:,0]
        thickness = mass*1e9/(self.area*cloud.rho*self.opt['fill'])
        self.maps.append(np.column_stack((thickness,post)).tolist())
        self.spectra.append(np.column_stack((wl,average)).tolist())
        self.rows.append([len(self.rows)+1,cloud.surface[:,0].sum()*1e15,evap*1e15,
                          mass.sum()*1e15,thickness.mean(),*(weights@post),
                          absorbed*1e6,self.dose.sum()*1e6,merged,fragments,err,
                          *(weights@self.entry),self.mass.sum()*1e15])

    def result(self):
        return dict(paths=self.paths,track_shot=getattr(self,"last_track",None),records=self.records,rows=self.rows,maps=self.maps,spectra=self.spectra,fdtd=self.fdtd,
                    sections=self.layer.tolist(),step_um=np.sqrt(self.area)*1e6)
