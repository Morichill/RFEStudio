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
    for name in ('continue_plume','feedback'):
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
    if s.get('continue_plume') and s['shots']>1:
        step = _num(s.get('gap_step_ns',.01),'Шаг факела в паузе',1e-6,1e3)
        if s['gap_ns']/step>4096:
            raise ValueError('Более 4096 шагов факела в паузе. Сократите паузу или измените шаг.')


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
        self.dose.fill(0.)
        self.refl = 0.

    def expose(self, light, dt):
        q = light*(self.area*dt)
        self.refl += q@self.rta[:,0]
        self.dose += q*self.rta[:,2]
        return light*self.rta[:,1]

    def finish(self, cloud, gas, p, duration, ambient, wavelength, coverage, absorbed, report):
        from populations import regroup
        self.rho = cloud.rho
        if cloud.pop.paths:
            self.paths = cloud.pop.paths
            self.last_track = len(self.rows)+1
        s = self.cfg
        old = self.layer[:,:,0].sum(axis=1)
        # Only the pre-existing layer intercepts this pulse. New deposits join at the end.
        specific = divide(self.dose,old)
        hot = np.minimum(p['tb'][0],ambient+specific/p['cp'][0])
        boil = (p['tb'][0]-ambient)*p['cp'][0]+p['fusion'][0]
        lost = np.clip((specific-boil)/p['vapor'][0],0.,1.)
        evap = old@lost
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
        self.layer += cloud.pop.deposit
        self.layer = regroup(self.layer,cloud.rho)
        mass = self.layer[:,:,0].sum(axis=1)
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
                          *(weights@self.rta),self.mass.sum()*1e15])

    def result(self):
        return dict(paths=self.paths,track_shot=getattr(self,"last_track",None),records=self.records,rows=self.rows,maps=self.maps,spectra=self.spectra,fdtd=self.fdtd,
                    sections=self.layer.tolist(),step_um=np.sqrt(self.area)*1e6)
