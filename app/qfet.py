"""One-channel ballistic AlGaAs nanowire, Pozdnyakov et al. (2023).
See docs/QFET.md. Lengths in nm, potentials in V, energies in eV.
"""
import numpy as np
from scipy.constants import e, h as PLANCK, hbar, m_e, k
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import j0, expit

GQ = 2*e**2/PLANCK*1e6  # microSiemens
C = hbar**2/(2*m_e*e)*1e18  # eV nm²
BETA = (2.404825558, 3.831705970, 5.520078110)
LIMITS = dict(d=(10,6,16), H=(40,20,80), W=(10,3,20), h=(15,3,35),
              vg0=(.5,0,.65), scale=(1,0,1.5), vg=(.5,0,.8), vd=(.25,0,.8),
              vmax_g=(.6,.01,.8), vmax_d=(.5,.01,.8), ef=(.2,.05,.3),
              temp=(300,100,400), count=(31,3,61), nodes=(161,81,321),
              energies=(320,128,768))


def _settings(d):
    if not isinstance(d, dict) or set(d)-set(LIMITS):
        raise ValueError('Проверьте параметры квантового транзистора.')
    out = {}
    for key, (default, low, high) in LIMITS.items():
        value = d.get(key, default)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f'{key} · допустимо от {low} до {high}.')
        if key in ('count','nodes','energies'):
            if value != int(value):
                raise ValueError(f'{key} · укажите целое число.')
            value = int(value)
        out[key] = value
    if out['nodes'] % 2 == 0:
        raise ValueError('Число узлов вдоль канала должно быть нечётным.')
    if out['H'] - 2*out['h'] < 2:
        raise ValueError('Длина затвора H − 2h должна быть не менее 2 нм.')
    return out


def _bands(x, radius, beta=BETA[0]):
    eg = 1.424 + x*(1.697 + x*(-1.445 + 1.327*x))
    mass = .067 + .083*x
    energy = .5*eg*(np.sqrt(1 + 4*C*beta**2/(mass*radius**2*eg)) - 1)
    return eg, mass, energy


def _electrodes(p, z):
    """Two unit-bias Laplace solves on a cylindrical finite volume grid."""
    H, gap, r, h = p['H'], p['W'], p['d']/2, p['h']
    # Mesh follows all metal corners independently of the transport grid.
    def mesh(limits, counts):
        return np.r_[0., np.concatenate([np.linspace(a,b,n+1)[1:]
                     for a,b,n in zip(limits, limits[1:], counts)])]

    zz = mesh([0,h,H-h,H],[round(120*h/H)+6,round(120*(H-2*h)/H)+6,
                            round(120*h/H)+6])
    # Fig. 2 shows the H by H cross-section. Extend this box for wide
    # structures, retaining at least 1 nm of radial gate width.
    outer = max(H/2,r+gap+1.)
    rr = mesh([0,r,r+gap,outer],[20,36,24])
    a, b = np.meshgrid(rr, zz)
    metal = (a>=r+gap) & (b>=h) & (b<=H-h)
    fixed = (b==0) | (b==H) | metal
    index = np.full(a.shape,-1,dtype=int)
    index[~fixed] = np.arange((~fixed).sum())
    i,j = np.nonzero(~fixed)
    size = len(i)
    target = np.arange(size)
    rhs = np.zeros((size,2))
    diag = np.zeros(size)
    rows, cols, data = [],[],[]
    # Radial finite volumes include the axis disk, with zero flux at r=0.
    mids = .5*(rr[1:]+rr[:-1])
    rm,rp = np.r_[0.,mids][j],np.r_[mids,rr[-1]][j]
    volume = .5*(rp**2-rm**2)
    for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
        valid = (j+dj>=0) & (j+dj<len(rr))
        ids = target[valid]
        m,n = i[valid]+di,j[valid]+dj
        if di:
            g = 2/((zz[i+1]-zz[i-1])*abs(zz[i+di]-zz[i]))
        else:
            g = (rp if dj>0 else rm)[valid]/volume[valid]/abs(rr[n]-rr[j[valid]])
        diag[ids] += g
        rhs[ids,0] += g*metal[m,n]
        rhs[ids,1] += g*(zz[m]==H)
        free = index[m,n]>=0
        rows.append(ids[free]); cols.append(index[m,n][free]); data.append(-g[free])
    A = coo_matrix((np.concatenate(data+[diag]),
                    (np.concatenate(rows+[target]),np.concatenate(cols+[target]))),
                   shape=(size,size)).tocsc()
    v = np.zeros((*a.shape,2))
    v[~fixed] = splu(A).solve(rhs)
    v[-1,:,1] = 1
    weight = j0(BETA[0]*rr[:21]/r)**2*rr[:21]
    avg = np.einsum('ijk,j->ik',v[:,:21,:],weight)/weight.sum()
    avg[0], avg[-1] = (0.,0.), (0.,1.)  # exact reservoir values
    return tuple(np.interp(z,zz,x) for x in avg.T)


def _composition(p, gate):
    radius = p['d']/2
    ref = _bands(0.,radius)[2]
    target = p['vg0']*gate
    def offset(x):
        eg, _, en = _bands(x, radius)
        return eg - 1.424 - .587*x + en - ref
    if target.max() > offset(1.):
        raise ValueError('Нельзя снять барьер при x ≤ 1. Уменьшите опорное напряжение.')
    lo, hi = np.zeros_like(gate), np.ones_like(gate)
    for _ in range(46):
        mid = (lo+hi)/2
        smaller = offset(mid) < target
        lo, hi = np.where(smaller, mid, lo), np.where(smaller, hi, mid)
    x = np.where(target>0,(lo+hi)*.5*p['scale'],0.)
    if x.max() > 1:
        raise ValueError('Доля Al превысила единицу. Уменьшите множитель состава.')
    return x


def _transmission(ek, potential, bands, dz):
    """Flux transmission for piecewise constant U, rows are bias points.

    Real propagation in the continuous (psi, psi'/m*) basis, from D to S.
    This is equivalent to wave matching in (7)-(10) but regular at k=0.
    """
    eg, mass, level = bands
    def wave(j):
        v = ek - potential[j,:,None]
        k2 = mass[j]/C * v * (1 + (2*level[j]+v)/eg[j])
        me = mass[j] * (1+2*(level[j]+v)/eg[j])
        return k2, me

    a, b, c, d = 1., 0., 0., 1.
    for j in range(len(eg)-2,0,-1):
        k2, me = wave(j)
        theta = np.sqrt(np.abs(k2))*dz
        evan = k2<0
        co = np.cos(theta)
        si = np.sin(theta)
        if evan.any():
            u = theta[evan]
            co[evan] = np.cosh(u)
            si[evan] = np.sinh(u)
        # Exact limit sin(theta)/theta = 1 for a turning point.
        si[theta==0] = 1
        theta[theta==0] = 1
        si *= dz/theta
        upper, lower = -si*me, si*k2/me
        a, b, c, d = co*a+upper*c, co*b+upper*d, lower*a+co*c, lower*b+co*d
    ks,ms = wave(0)
    kd,md = wave(-1)
    ys,yd = np.sqrt(ks)/ms, np.sqrt(kd)/md
    t = 4*ys*yd/((ys*a+yd*d)**2+(ys*yd*b-c)**2)
    if not np.all(np.isfinite(t)) or t.max()>1.00001:
        raise ValueError('Нарушена нормировка потока. Проверьте геометрию и состав.')
    return t.clip(0,1)


def run(d):
    p = _settings(d)
    z = np.linspace(0,p['H'],p['nodes'])
    dz = z[1]
    gate, drain = _electrodes(p,z)
    x = _composition(p,gate)
    bands = _bands(x,p['d']/2)
    eg, mass, level = bands
    e10,e11,e20 = [float(_bands(0.,p['d']/2,b)[2]) for b in BETA]
    delta = eg-1.424-.587*x
    bare = delta + (level-e10)
    vg, vd, ref = p['vg'],p['vd'],p['vg0']
    field = -vg*gate-vd*drain
    profile = np.column_stack((z,x,bare+field,field,delta,level))
    mu, vt = p['ef']-e10, k*p['temp']/e
    # Uniform midpoint quadrature in sqrt(E) resolves the band edge.
    n = p['energies']
    limit = max(.35, mu+25*vt, bare.max()+12*vt)
    u = (np.arange(n)+.5)/n
    ek = limit*u**2
    weights = 2*limit*u/n
    fs = expit((mu-ek)/vt)
    fd = expit((mu-vd-ek)/vt)
    def occupation(bias):
        # fS - fD, avoiding cancellation for small VD.
        return fs*expit((ek-mu+bias)/vt)*(-np.expm1(-bias/vt))
    def transmission(points):
        voltages=np.asarray(points)
        U = bare[:,None] - gate[:,None]*voltages[:,0] - drain[:,None]*voltages[:,1]
        return _transmission(ek,U,bands,dz)
    chosen = transmission([(vg,vd),(ref,0.)])
    energy = np.column_stack((ek,chosen[0],1-chosen[0],fs,fd,GQ*chosen[0]*occupation(vd)))
    g0 = float(np.sum(GQ*chosen[1]*fs*(1-fs)*weights/vt))
    imax = float(GQ*vt*np.logaddexp(0.,mu/vt))
    dv = np.linspace(0,p['vmax_d'],p['count'])
    gv = np.linspace(0,p['vmax_g'],p['count'])
    drain_pairs = [[(g,dv_i) for g in (vg,0.,ref)] for dv_i in dv]
    gate_pairs = [[(gv_i,bias) for bias in (vd,.08,.5)] for gv_i in gv]
    ss_step = .001
    requested = [(vg,vd),(ref,vd),(0.,vd),(ss_step,vd)]
    for row in drain_pairs+gate_pairs:
        requested.extend(row)
    cache = {point:0. for point in requested if point[1]==0}
    todo = list(dict.fromkeys(point for point in requested if point[1]!=0))
    for start in range(0,len(todo),32):
        points = todo[start:start+32]
        t = transmission(points)
        v = np.asarray(points)[:,1,None]
        current = np.sum(GQ*weights*t*occupation(v),axis=1)
        cache.update(zip(points,current.tolist()))
    ion,ioff = cache[ref,vd],cache[0.,vd]
    ss = (1000*ss_step/np.log10(cache[ss_step,vd]/ioff)
          if cache[ss_step,vd]>ioff>0 else None)
    warnings = []
    if p['ef'] < e10:
        warnings.append('Уровень Ферми ниже основной подзоны. Инжекция электронов термически ограничена.')
    if p['ef']+3*vt >= e11:
        warnings.append('На истоке могут быть заняты высшие подзоны. Учтена только E₁₀.')
    if p['ef']+3*vt >= .283:
        warnings.append('Энергетическое окно истока достигает L-долины GaAs.')
    if x.max()>.45:
        warnings.append('При большой доле Al вклад боковых долин может быть существенен. Перенос рассчитан только в Γ-долине.')
    if p['temp']!=300:
        warnings.append('Температура меняет распределение Ферми. Параметры зон сохранены при 300 К.')
    if np.max(bare)>mu+20*vt:
        warnings.append('Высокий барьер. Проверьте сходимость малых токов по числу узлов и энергий.')
    return dict(params=p,w=p['H']-2*p['h'],warnings=warnings,current=cache[vg,vd],
                ion=ion,ioff=ioff,ratio=ion/ioff if ioff else None,
                ss=float(ss) if ss is not None else None, g0=g0,imax=imax,
                e10=e10,e11=e11,e20=e20,xmax=float(x.max()),barrier=float(profile[:,2].max()),
                drain=[[float(v),*(cache[x] for x in row)] for v,row in zip(dv,drain_pairs)],
                gate=[[float(v),*(cache[x] for x in row)] for v,row in zip(gv,gate_pairs)],
                profile=profile.tolist(),energy=energy.tolist())
