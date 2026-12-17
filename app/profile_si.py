"""One-dimensional boron implant and optical response after thermal exposure.

Units at API boundary: nm, cm^-3, cm^-2, cm^2/(V s), °C, s, keV.
Methods, publication-specific inputs and their limits are in docs/Doping.md.
"""
import math
import numpy as np
from scipy.special import ndtr
from scipy.fft import dct, idct
from optics import sample

QE=1.602176634e-19
EPS0=8.8541878128e-12
M0=9.1093837015e-31
C=299792458.
SI='main/Si/Franta-300K'
OX='main/SiO2/Malitson'
# Staskov et al. (2025), solution B, Tables 1 and 2. First layer faces air.
KDB=np.array([[403.8,5.567,.042],[422.4,5.102,.00005],[457.7,4.599,0],
              [497.9,4.291,0],[573.9,3.992,0],[632.8,3.865,0],[742.4,3.727,0]])
WIDTHS=[.4,23.6,25.2,22.2]
FRACTIONS=np.array([1.,.84,.619,.242])


def bruggeman(csi,bg,f):
    a,b=csi**2,bg**2
    c=(3*f-1)*a+(2-3*f)*b
    r=np.sqrt(c**2+8*a*b+0j)
    eps=np.where((c+r).imag<0,c-r,c+r)/4
    return np.sqrt(eps)

# Projected range and longitudinal straggle in unmasked Si.
# Gibbons et al., via Illinois ECE 444, Table GT15 (converted µm -> nm).
E=np.arange(10.,151.,10.)
RP=np.array([33.3,66.2,98.7,130.2,160.8,190.3,218.8,246.5,273.3,299.4,324.8,349.6,373.7,397.4,420.5])
STRAGGLE=np.array([17.1,28.3,37.1,44.3,50.4,55.6,60.1,64.1,67.7,71.,73.9,76.6,79.,81.3,83.4])
DEFAULTS=dict(energy=60,dose=1e15,background=1e15,depth=800,cells=200,
              activeBefore=.05,activeAfter=.8,temp=1025,time=7,
              preTemp=850,preTime=0,rampUp=0,rampDown=0,
              d0=10.5,eaK=42800,boost=1,mass=.37,mu=0,cap=0,
              oxide=1.1,wafer=500,angle=70,probe=632.8,at=190,
              lo=400,hi=1600,count=121,rp=190.3,straggle=55.6)
LIMITS=dict(energy=(10,150),dose=(0,5e16),background=(1e11,1e21),
            depth=(1,1e6),cells=(20,800),activeBefore=(0,1),activeAfter=(0,1),
            temp=(20,1400),time=(0,1e6),preTemp=(20,1400),preTime=(0,1e6),
            rampUp=(0,1e5),rampDown=(0,1e5),d0=(1e-10,1e5),eaK=(100,150000),boost=(.001,1e4),
            mass=(.01,5),mu=(0,5e4),cap=(0,1e22),oxide=(0,5000),wafer=(.01,1e5),
            angle=(0,89.9),probe=(30,1e6),at=(0,1e6),lo=(30,1e6),hi=(30,1e6),
            count=(2,801),rp=(0,1e5),straggle=(.1,1e5))


def settings(d):
    if not isinstance(d,dict):raise ValueError('Ожидается описание пластины.')
    p={}
    for k,(lo,hi) in LIMITS.items():
        v=d.get(k,DEFAULTS[k])
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:
            raise ValueError(f'Параметр {k} должен быть от {lo:g} до {hi:g}.')
        if k in ('cells','count'):
            if not float(v).is_integer():raise ValueError('Число ячеек и точек должно быть целым.')
            v=int(v)
        p[k]=v
    if p['at']>p['depth']:raise ValueError('Точка отбора должна находиться внутри профиля.')
    if p['hi']<=p['lo']:raise ValueError('Верхняя граница спектра должна быть больше нижней.')
    if 1000*p['wafer']<=p['depth']:raise ValueError('Укажите толщину пластины больше глубины расчёта.')
    for k in ('rear','manualRange','pack','kdb'):
        p[k]=d.get(k,False)
        if not isinstance(p[k],bool):raise ValueError(f'Проверьте переключатель {k}.')
    p['base']=d.get('base',{'id':SI})
    if not isinstance(p['base'],dict) or not isinstance(p['base'].get('id'),str):
        raise ValueError('Укажите исходную оптическую модель кремния.')
    if p['base']['id']=='constant':
        p['base'].setdefault('k',0)
    if p['kdb']:
        if p['dose'] or d.get('rawProfile') is not None or p['depth']!=71.4 or p['cells']!=714:
            raise ValueError('Для модели КДБ-12 используйте пример без имплантации и сетку 714 ячеек на 71,4 нм.')
        if min(p['lo'],p['probe'])<403.8 or max(p['hi'],p['probe'])>742.4:
            raise ValueError('Табличная модель B охватывает только диапазон 403,8–742,4 нм.')
    return p


def thermal(p):
    def diffusivity(temp):
        return p['boost']*p['d0']*np.exp(-p['eaK']/(273.15+temp))
    D=diffusivity(p['temp'])
    start=p['preTemp'] if p['preTime'] else 25.
    def ramp(a,b,t):
        if not t:return 0.
        v=diffusivity(np.linspace(a,b,513))
        return t*(.5*(v[0]+v[-1])+sum(v[1:-1]))/512
    budget=(p['preTime']*diffusivity(p['preTemp'])+ramp(start,p['temp'],p['rampUp'])+
            p['time']*D+ramp(p['temp'],25.,p['rampDown']))
    return float(D),float(budget),float(1e7*math.sqrt(2*budget))


def _measured(raw,edges,blur):
    if not isinstance(raw,list) or not 2<=len(raw)<=5001:
        raise ValueError('Нужно от 2 до 5001 точек исходного профиля.')
    for r in raw:
        if not isinstance(r,list) or len(r)!=2 or not all(type(v) in (float,int) and math.isfinite(v) for v in r):
            raise ValueError('Профиль содержит некорректную строку.')
    x,y=np.array(raw,dtype=float).T
    if (x[0]!=0 or x[-1]!=edges[-1] or np.any(np.diff(x)<=0)
        or np.any(y<0) or np.any(y>1e23)):
        raise ValueError('Профиль должен охватывать всю глубину от 0 до последней границы, z строго возрастает, 0 ≤ C ≤ 10²³ см⁻³.')
    # Cell averages of a linear interpolant, integrating across each knot.
    grid=np.union1d(edges,x)
    v=np.interp(grid,x,y)
    integ=np.r_[0,np.cumsum(.5*(v[:-1]+v[1:])*np.diff(grid))]
    initial=np.diff(integ[np.searchsorted(grid,edges)])/np.diff(edges)
    # Exact exponential of the conservative finite-volume Neumann Laplacian.
    q=2*np.sin(np.pi*np.arange(len(initial))/(2*len(initial)))/(edges[1]-edges[0])
    final=idct(dct(initial,norm='ortho')*np.exp(-.5*(q*blur)**2),norm='ortho') if blur else initial.copy()
    final=np.maximum(final,0.)
    return initial,final


def profiles(p,raw,blur,notes):
    edges=np.linspace(0,p['depth'],p['cells']+1)
    z=.5*(edges[1:]+edges[:-1])
    dz=edges[1]
    if raw is not None:
        a,b=_measured(raw,edges,blur)
        dose=float(np.sum(a)*dz*1e-7)
        rp=straggle=None
        if blur>p['depth']/5 or b[-1]>.005*max(b):
            notes.append('Проверьте нижнюю границу измеренного профиля. При диффузии поток через обе границы принят нулевым.')
    else:
        rp=p['rp'] if p['manualRange'] else float(np.interp(p['energy'],E,RP))
        straggle=p['straggle'] if p['manualRange'] else float(np.interp(p['energy'],E,STRAGGLE))
        dose=p['dose']
        spread=math.hypot(straggle,blur)
        if dose and rp+4*spread>p['depth']:
            raise ValueError(f'Профиль не помещается. Задайте глубину не менее {math.ceil(rp+4*spread)} нм и проверьте толщину пластины.')
        if dose and straggle<3*dz:
            notes.append('Меньше трёх ячеек на начальное ΔRp. Увеличьте число ячеек или уменьшите глубину.')
        # Mirror extension gives a zero-flux boundary at the free surface.
        def averaged(s):
            def bins(u):
                v=(edges-u)/s
                return np.where(v[:-1]>=0,ndtr(-v[:-1])-ndtr(-v[1:]),np.diff(ndtr(v)))
            return dose*(bins(rp)+bins(-rp))/(dz*1e-7)
        a,b=averaged(straggle),averaged(spread)
    if np.max(a)>2e21:notes.append('Очень высокая локальная доза. Повреждение решётки, кластеры бора и аморфизация могут преобладать.')
    return z,dz,a,b,dose,rp,straggle


def mobility(p,mu):
    return np.full_like(p,mu) if mu else 54.3+407./(1.+(p/2.35e17)**.88)


def transport(p,conc,f):
    active=conc*f
    if p['cap']>0:active=np.minimum(active,p['cap'])
    holes=active+p['background']
    mu=mobility(holes,p['mu'])
    sigma=QE*holes*mu
    return holes,mu,sigma


def drude(host,wavelength,holes,mu,mass):
    """Broadcast host and wavelengths in nm with hole concentration in cm^-3."""
    m=mass*M0
    omega=2*math.pi*C/(wavelength*1e-9)
    gamma=QE/(m*mu*1e-4)
    plasma2=holes*1e6*QE**2/(EPS0*m)
    return np.sqrt(host**2-plasma2/(omega*(omega+1j*gamma)))


def _path(layers,thickness,w,angle,reverse=False):
    """Tangential E admittances, vectorized over s,p and wavelength/angle."""
    sine2=np.sin(np.deg2rad(angle))**2
    def adm(n):
        q=np.sqrt(n**2-sine2+0j)
        return q,np.stack([q,n**2/q])
    indices=range(len(layers)) if reverse else range(len(layers)-1,-1,-1)
    it=iter(indices)
    last=next(it)
    q2,ya=adm(layers[last])
    y=ya
    r,t=0j,1.+0j
    for j in it:
        q1,y1=adm(layers[j])
        f=(y1-y)/(y1+y)
        u=np.exp((2j*np.pi*thickness[j]/w)*q1) if thickness[j] else 1.
        denom=1.+f*r
        t=t*(1.+f)*u/denom
        r=(r+f)*u*u/denom
        y=y1
    return r,np.abs(t)**2*ya.real/y.real,ya,q2,y


def optical(w,angle,film,bulk,oxide,do,dz,rear=None):
    """Directional R,T; ellipsometry refers to the specular front only."""
    air=np.ones_like(bulk,dtype=complex)
    layers=[air]+([oxide] if do else [])+list(film)+[bulk]
    widths=dz if isinstance(dz,list) else [dz]*len(film)
    thickness=[0.]+([do] if do else [])+widths+[0.]
    r,t,ys,qs,yi=_path(layers,thickness,w,angle)
    R=abs(r)**2
    if rear is not None:
        rrev,trev,*_=_path(layers,thickness,w,angle,True)
        br=np.abs((ys-yi)/(ys+yi))**2
        bt=abs(2*ys/(ys+yi))**2*yi.real/ys.real
        att=np.exp(-4*np.pi*qs.imag*rear/w)
        den=1.-abs(rrev)**2*br*att**2
        R+=t*trev*br*att**2/den
        t=t*bt*att/den
    psi=np.rad2deg(np.arctan2(abs(r[1]),abs(r[0])))
    # Standard ellipsometric rp includes a sign reversal on reflection.
    delta=np.mod(np.angle(-r[1]*np.conj(r[0]),deg=True),360.)
    return np.stack((R[0],R[1],t[0],t[1],1.-(R[0]+R[1]+t[0]+t[1])*.5,psi,delta),axis=-1)


def lookup(m,w):
    return np.array([complex(a,b) for a,b in sample(m,w.tolist())])


def run(d):
    p=settings(d)
    notes=[]
    D,budget,blur=thermal(p)
    z,dz,a,b,dose,rp,sd=profiles(p,d.get('rawProfile'),blur,notes)
    before=transport(p,a,p['activeBefore'])
    after=transport(p,b,p['activeAfter'])
    bkg=transport(p,np.array([0.]),0.)
    if not p['mu'] and (max(max(before[0]),max(after[0]))>1e20 or p['background']<1e13):
        notes.append('Часть концентраций вне области 10¹³–10²⁰ см⁻³. Подвижность по формуле Ароры здесь экстраполирована.')
    if any(v<900 and t>0 for v,t in [(p['temp'],p['time']),(p['preTemp'],p['preTime'])]):
        notes.append('Диффузия ниже 900 °C оценена экстраполяцией зависимости для кремния.')
    if p['cap'] and p['cap']<max(max(a)*p['activeBefore'],max(b)*p['activeAfter']):
        notes.append('Использовано заданное ограничение концентрации активного бора.')
    if p['base']['id']!=SI and not p['kdb']:
        notes.append('Убедитесь, что исходные n, k относятся к кремнию без заметного вклада свободных носителей. Иначе он может быть учтён дважды.')
    if p['lo']<1000 and not p['kdb']:
        notes.append('Друде описывает свободные дырки. В УФ и видимой области существенны межзонные переходы и дефекты, их изменение при отжиге не учитывается.')
    w=np.linspace(p['lo'],p['hi'],p['count'])
    x=np.r_[w,p['probe']]
    host=lookup(p['base'],x)
    ox=lookup({'id':OX},x) if p['oxide'] else np.ones_like(host)
    mass=p['mass']
    bulk=drude(host,x,bkg[0][0],bkg[1][0],mass)
    rear=p['wafer']*1000-p['depth'] if p['rear'] else None
    if p['rear'] and p['hi']*10>rear:
        notes.append('Подложка тонкая по сравнению с длиной волны. Проверьте допустимость усреднения фазы на её задней грани.')
    def response(transport_data):
        h,mu,_=transport_data
        film=drude(host[None,:-1],w[None,:],h[:,None],mu[:,None],mass)
        return optical(w,p['angle'],film,bulk[:-1],ox[:-1],p['oxide'],dz,rear)
    if p['kdb']:
        notes.append('Сравниваются однородная и слоистая гипотезы после БТО. Оптика фиксирована по модели B без дополнительной поправки Друде. Между семью узлами таблицы применена линейная интерполяция.')
        bulk=np.interp(x,KDB[:,0],KDB[:,1])+1j*np.interp(x,KDB[:,0],KDB[:,2])
        graded=bruggeman(host,bulk,FRACTIONS[:,None])
        zones=np.searchsorted(np.cumsum(WIDTHS),z)
        f0=optical(w,p['angle'],[bulk[:-1]],bulk[:-1],ox[:-1],p['oxide'],p['depth'],rear)
        f1=optical(w,p['angle'],graded[:,:-1],bulk[:-1],ox[:-1],p['oxide'],WIDTHS,rear)
    else:
        f0=response(before)
        f1=response(after)
    if min(f0[:,4].min(),f1[:,4].min())<-1e-6:
        notes.append('Получено отрицательное поглощение. Проверьте использование некогерентной задней поверхности и толщину пластины.')
    if p['angle']==0:
        notes.append('При нормальном падении Ψ и Δ не дают независимых сведений о подложке.')
    # A separate angular scan at the specified wavelength. Probe without
    # surface oxide uses the same incident-side stack and rear convention.
    angles=np.linspace(20,88,273)
    n0=np.full(z.shape,bulk[-1]) if p['kdb'] else drude(host[-1],x[-1],*before[:2],mass)
    n1=graded[zones,-1] if p['kdb'] else drude(host[-1],x[-1],*after[:2],mass)
    ang=optical(x[-1],angles,n1,bulk[-1],ox[-1],p['oxide'],dz,rear)
    nox=optical(x[-1],angles,n1,bulk[-1],ox[-1],0,dz,rear) if p['oxide'] else ang
    j=int(np.argmin(abs(z-p['at'])))
    select=graded[zones[j],:-1] if p['kdb'] else drude(host[:-1],w,after[0][j],after[1][j],mass)
    def sheet(u):
        sheet_conductance=float(np.sum(u[2]-bkg[2][0])*dz*1e-7)
        return 1./sheet_conductance if sheet_conductance>1e-300 else None
    peak=int(np.argmax(b))
    result=dict(
        stats=dict(D=D,budget=budget,diffusion=blur,step=dz,rp=rp,sd=sd,dose=dose,
                   integrated=float(np.sum(b)*dz*1e-7),active=float(np.sum(after[0]-p['background'])*dz*1e-7),
                   peak=float(b[peak]),zPeak=float(z[peak]) if dose else None,
                   sheet=sheet(after),sheetBefore=sheet(before),at=float(z[j]),
                   psiMin=float(angles[np.argmin(ang[:,5])]),rpMin=float(angles[np.argmin(ang[:,1])])),
        warnings=notes,
        depth=np.column_stack([z,a,b,*before,*after,n0.real,n0.imag,n1.real,n1.imag]).tolist(),
        spectrum=np.column_stack([w,f0,f1]).tolist(),
        angular=np.column_stack([angles,ang,nox]).tolist(),
        local=np.column_stack([w,select.real,select.imag]).tolist())
    if p['kdb']:
        result['fractions']=FRACTIONS[zones].tolist()
    if p['pack'] and p['kdb']:
        stacks=graded[:,:-1]
        result['pack']=dict(widths=WIDTHS,layers=np.stack((stacks.real,stacks.imag),axis=-1).tolist(),
                            bulk=np.column_stack((bulk[:-1].real,bulk[:-1].imag)).tolist())
    elif p['pack']:
        count=min(40,len(z))
        # Average the active-carrier concentration in equal depth bins,
        # preserving sheet dose, then recompute mobility and optical data.
        step=p['depth']/count
        cum=np.r_[0.,np.cumsum(after[0])*dz]
        density=np.diff(np.interp(np.linspace(0,p['depth'],count+1),np.linspace(0,p['depth'],len(z)+1),cum))/step
        stacks=drude(host[None,:-1],w[None,:],density[:,None],mobility(density,p['mu'])[:,None],mass)
        # Preserve the integrated lateral sheet conductance in the reduced stack.
        cs=np.r_[0.,np.cumsum(after[2])*dz]
        sigma=np.diff(np.interp(np.linspace(0,p['depth'],count+1),np.linspace(0,p['depth'],len(z)+1),cs))/step
        electrical=np.column_stack((density,sigma*100.,sigma/(QE*density)*1.e-4))
        substrate=[float(bkg[0][0]),float(bkg[2][0])*100,float(bkg[1][0])*1.e-4]
        result['pack']=dict(step=step,electrical=electrical.tolist(),substrate=substrate,layers=np.stack((stacks.real,stacks.imag),axis=-1).tolist(),
                            bulk=np.column_stack((bulk[:-1].real,bulk[:-1].imag)).tolist())
    return result
