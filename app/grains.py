"""Independent-sphere Mie cross sections and periodic PyMeep patches, dimensions in nm."""
import numpy as np
from scipy.constants import hbar, e, c
from scipy.special import spherical_jn, spherical_yn
from laser import _num


def validate(cfg):
    if 'grains' not in cfg:
        return
    o = cfg['grains']
    if 'aerosol' not in cfg or not isinstance(o, dict) or type(o.get('fdtd')) is not bool:
        raise ValueError('Для геометрии покрытия включите осаждение.')
    for name, lo, hi in [('pitch', 4, 2000), ('dx', .25, 30), ('wave', 350, 1000)]:
        _num(o.get(name), name, lo, hi)
    if o['fdtd'] and not 4 <= o['pitch']/o['dx'] <= 48:
        raise ValueError('Для MEEP требуется от 4 до 48 ячеек по ширине участка.')


def metal(opt, radius, wavelength):
    energy = 2*np.pi*hbar*c/e*1e9/wavelength
    damping = opt['damping']+hbar/e*opt['surface']*1e9/radius
    return np.sqrt(opt['eps']-opt['plasma']**2/(energy*(energy+1j*damping)))


class MieRangeError(ValueError):
    pass


def mie(x, index):
    """Bohren-Huffman convention exp(-i omega t), outgoing Hankel h1."""
    nmax = int(np.ceil(x.max()+4*np.cbrt(x.max())+2))
    if nmax > 120 or np.max(abs(index*x)) > 400:
        raise MieRangeError('Размер за диапазоном ряда Ми. Уменьшите размер частиц.')
    ext, sca = np.zeros((2, len(x)))
    z = x*index
    for n in range(1, nmax+1):
        j = spherical_jn(n, x)
        h = j+1j*spherical_yn(n, x)
        p = x*spherical_jn(n-1, x)-n*j
        q = p+1j*(x*spherical_yn(n-1, x)-n*spherical_yn(n, x))
        m = spherical_jn(n, z)
        u = z*spherical_jn(n-1, z)-n*m
        a = (index*z*m*p-x*j*u)/(index*z*m*q-x*h*u)
        b = (z*m*p-index*x*j*u)/(z*m*q-index*x*h*u)
        ext += (2*n+1)*(a+b).real
        sca += (2*n+1)*(abs(a)**2+abs(b)**2)
    if not np.isfinite(sca+ext).all() or np.any(sca > ext+1e-10):
        raise ArithmeticError('Проверьте сходимость ряда Ми.')
    return 2*ext/x**2, 2*sca/x**2


def patch(radii, density, pitch, seed=42):
    """Sample the number CDF. Drop spheres vertically onto a periodic substrate."""
    expected = density.sum()*pitch**2*1e-18
    size = int(round(expected))
    if size > 256 or size < 1:
        return [], 'Ожидаемое число сфер на участке вне 0,5…256. Измените период.'
    rng = np.random.default_rng(seed)
    ids = np.searchsorted(np.cumsum(density/density.sum()), (np.arange(size)+.5)/size)
    result = []
    for radius in rng.permutation(radii[ids]):
        if radius*2 > pitch:
            return [], 'Диаметр больше периода. Увеличьте участок.'
        x, y = rng.uniform(-pitch/2, pitch/2, 2)
        z = radius
        for a, b, height, r in result:
            dx, dy = abs(a-x), abs(b-y)
            sq = (r+radius)**2-min(dx,pitch-dx)**2-min(dy,pitch-dy)**2
            if sq > 0:
                z = max(z, height+np.sqrt(sq))
        result.append([float(x), float(y), float(z), float(radius)])
    return result, None


def fdtd(spheres, opt, cfg, report):
    """Real sphere geometry on a semi-infinite dielectric substrate."""
    import solver
    pitch, wavelength = cfg['pitch'], cfg['wave']
    dx = pitch/round(pitch/cfg['dx'])
    depth = max(z+r for x,y,z,r in spheres)
    if min(2*r for x,y,z,r in spheres) < 2*dx:
        return None, ['Для MEEP нужны минимум две ячейки на наименьший диаметр. Уменьшите шаг.']
    if depth > 2*wavelength:
        return None, ['Высота участка больше двух длин волн. Уменьшите толщину осадка.']
    layers = []
    for x,y,z,r in spheres:
        m = metal(opt, r, wavelength)
        layers.append(dict(shape='sphere', x=2*r, thickness=0., cx=x, cy=y, nk=[[float(m.real),float(m.imag)]]))
    layers[0]['thickness'] = depth
    spec = dict(wavelengths=[wavelength], layers=layers, px=pitch, py=pitch, dx=dx,
                r=.25*wavelength, t=.25*wavelength, pad=.25*wavelength,
                pml=.5*wavelength, decay=16)
    cells = solver._cells_z(spec)*round(pitch/dx)**2
    if cells > 450000 or cells*wavelength/dx/solver._courant(spec, 0) > 8e7:
        return None, ['Участок превышает лимит MEEP. Уменьшите период или увеличьте шаг.']
    import meep as mp
    mp.verbosity(0)

    def geometry(front):
        base = front+depth/1000
        items = [mp.Block(size=mp.Vector3(mp.inf, mp.inf, 4*wavelength/1000),
                          center=mp.Vector3(z=base+2*wavelength/1000),
                          material=mp.Medium(index=opt['substrate']))]
        for (x,y,z,r), layer in zip(spheres, layers):
            medium = solver._medium(mp, *layer['nk'][0], 1000/wavelength)
            for a in (x-pitch, x, x+pitch):
                for b in (y-pitch, y, y+pitch):
                    if max(abs(a), abs(b)) < pitch/2+r:
                        items.append(mp.Sphere(radius=r/1000, center=mp.Vector3(a/1000,b/1000,base-z/1000),
                                               material=medium))
        return items

    def update(i, phase, fraction):
        report(99, 'MEEP · покрытие · '+str(int((phase+fraction)*50))+' %')

    row, notes = solver._point(mp, spec, 0, update, patch=geometry)
    if min(2*r for x,y,z,r in spheres) < 8*dx:
        notes.append('Менее восьми ячеек на диаметр. Проверьте сходимость MEEP по шагу.')
    if min(row['R'], row['T'], row['A']) < -.002:
        return None, notes+['Спектр MEEP отклонён из-за нарушения пассивности.']
    row.update(dx_nm=dx, cells=cells)
    return row, notes


def solve(cfg, extra, warnings, report, film=None):
    o, opt = cfg['grains'], cfg['aerosol']
    pixel = None
    if film is not None:
        idx = int(film.layer[:,:,0].sum(axis=1).argmax())
        pixel = [idx%cfg['side'],idx//cfg['side']]
        selected = film.layer[idx]
        mass, number, _ = selected[selected[:,1]>0].T
        # An effectively empty tail can have an arbitrarily large ratio m/N.
        # Ignore it only in the optical sample, never in the mass balance.
        eps = np.finfo(float).eps
        keep = (number>eps*number.sum()) | (mass>eps*mass.sum())
        mass,number = mass[keep],number[keep]
        radii = 1e9*np.cbrt(3*mass/(4*np.pi*film.rho*number))
        density = number/film.area
    elif 'cloud' in extra:
        cloud = extra['cloud']
        x, y, mass, number, charge, diameter, thickness = max(cloud['surface'], key=lambda row:row[2])
        pixel = [int(x), int(y)]
        radii = np.array([diameter/2])
        density = np.array([number/(cloud['step_um']*1e-6)**2])
    else:
        bins = np.asarray(extra['aerosol']['histogram']).reshape(-1,3)
        radii, density = bins[:,0]/2, bins[:,1]
    if not density.sum():
        warnings.append('В выбранном осадке нет частиц для расчёта Ми и MEEP.')
        return
    # Number-weighted cross sections, not effective-medium R,T.
    wl = np.arange(350., 1001., 5.)
    ext, sca = np.zeros((2, len(wl)))
    for i, (r, weight) in enumerate(zip(radii, density/density.sum())):
        if i%8 == 0:
            report(99, 'Сечения Ми · сферы в воздухе')
        try:
            a,b = mie(2*np.pi*r/wl, metal(opt, r, wl))
        except MieRangeError:
            warnings.append(f'Радиус {r:.4g} нм вне диапазона ряда Ми. Участок Ми и MEEP пропущен.')
            return
        ext += weight*np.pi*r*r*a
        sca += weight*np.pi*r*r*b
    spheres, message = patch(radii, density, o['pitch'])
    result = dict(pixel=pixel, pitch_nm=o['pitch'], spheres=spheres, density_m2=density.sum(),
                  mie=np.column_stack((wl, ext, sca, np.maximum(0.,ext-sca))).tolist())
    extra['grains'] = result
    if spheres:
        represented = sum(r**3 for _,_,_,r in spheres)
        expected = float(density@(radii**3))*o['pitch']**2*1e-18
        result['volume_ratio'] = represented/expected
        if abs(result['volume_ratio']-1)>.25:
            warnings.append('Объём сфер отличается от среднего более чем на 25 %. Проверьте размер участка.')
    if message:
        warnings.append(message)
    elif o['fdtd']:
        row, notes = fdtd(spheres, opt, o, report)
        if row:
            result['fdtd'] = row
        warnings.extend(notes)
