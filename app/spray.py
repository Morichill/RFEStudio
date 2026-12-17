"""Three-dimensional, Lagrangian WCSPH continuation of a resolved melt pool."""
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MAX_PARTICLES = 4096
MAX_PAIRS = 140000
MAX_STEPS = 2400


def neighbours(x, radius):
    tree = cKDTree(x)
    if tree.count_neighbors(tree, radius) > 2*MAX_PAIRS+len(x):
        raise ValueError('Превышен бюджет соседей SPH. Проверьте сжатие и скорость.')
    return tree.query_pairs(radius, output_type='ndarray').T


def strain_viscosity(gradient, length, cs):
    s = .5*(gradient+gradient.transpose(0, 2, 1))
    s -= np.eye(3)*np.trace(s, axis1=1, axis2=2)[:, None, None]/3
    return (cs*length)**2*np.sqrt(2*np.sum(s*s, axis=(1, 2)))


def derivatives(x, v, mass, density, rho, cfg, d):
    """Symmetric pressure, dissipative viscosity and finite-range cohesion."""
    n, radius = len(x), 2.2*d
    a, b = neighbours(x, radius)
    dx, dv = x[b]-x[a], v[b]-v[a]
    distance = np.linalg.norm(dx, axis=1)
    if np.any(distance < 1e-6*d):
        raise ArithmeticError('Совпали частицы расплава. Уменьшите возбуждение.')
    q = distance/radius
    direction = dx/distance[:, None]
    grad = (210/(np.pi*radius**4))*q*(1-q)**3
    volume = mass/density
    # Each pair contributes equal and opposite force. Bincount keeps temporary
    # arrays bounded by the number of pairs rather than the square of N.
    def total(i, y):
        return np.bincount(i, y, minlength=n).astype(float)
    g = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(3):
            y = dv[:, i]*direction[:, j]*grad
            g[:, i, j] = total(a, volume[b]*y)+total(b, volume[a]*y)
    nut = strain_viscosity(g, d, cfg['cs'])
    drho = -density*np.trace(g, axis1=1, axis2=2)
    pressure = rho*cfg['sph_sound']**2/7*np.maximum((density/rho)**7-1, 0.)
    compress = mass[a]*mass[b]*(pressure[a]/density[a]**2+pressure[b]/density[b]**2)*grad
    cohesion = (480/np.pi*cfg['gamma']/radius**5)*(mass[a]*mass[b]/rho**2)*q*(1-q*q)**2
    eta = cfg['eta']+rho*nut
    visc = volume[a]*volume[b]*(eta[a]+eta[b])*grad*distance/(distance**2+.01*d*d)
    force = (cohesion-compress)[:, None]*direction+visc[:, None]*dv
    accel = np.column_stack([total(a, f)-total(b, f) for f in force.T])/mass[:, None]
    return accel, drho, nut


def clusters(x, v, mass, rho, spacing, base):
    """Detached components must have no wall contact and no fluid bridge."""
    a, b = neighbours(x, 2.2*spacing)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(x), len(x)))
    count, label = connected_components(graph, directed=False)
    wet = np.bincount(label, x[:, 2]-base <= .8*spacing, minlength=count)
    tags = np.zeros(len(x), dtype=int)
    droplets = []
    for group in np.flatnonzero(wet == 0):
        mask = label == group
        if mask.sum() < 4:
            tags[mask] = -1
            continue
        weights = mass[mask]
        tags[mask] = len(droplets)+1
        droplets.append(dict(id=len(droplets)+1, particles=int(mask.sum()),
                              mass_pg=float(weights.sum()*1e15),
                              diameter_um=float((6*np.sum(weights/np.broadcast_to(rho, mass.shape)[mask])/np.pi)**(1/3)*1e6),
                              xyz_um=(np.average(x[mask], axis=0, weights=weights)*1e6).tolist(),
                              velocity=np.average(v[mask], axis=0, weights=weights).tolist()))
    return tags, droplets


class Spray:
    def __init__(self, cfg, rho, dz, nz, radii, area):
        self.cfg, self.rho, self.nz = cfg, rho, nz
        self.r, self.area, self.depth = radii, area, dz.sum()
        self.clock, self.best = 0., 0.
        self.snapshot = None

    def observe(self, dt, mass, liquid, velocity):
        self.clock += dt
        if not liquid.any():
            return
        front = np.argmax(mass > 0, axis=1)
        layer = front//self.nz
        mobile = (liquid >= 1-1e-12) & (mass > 0)
        mobile &= (np.arange(mass.shape[1])//self.nz == layer[:, None])
        mobile &= np.logical_and.accumulate(mobile | (mass == 0), axis=1)
        width = mass/self.rho
        pool = width*mobile
        volumes = np.bincount(layer, self.area*pool.sum(axis=1))
        selected = int(np.argmax(volumes))
        if volumes[selected] <= self.best:
            return
        self.best = float(volumes[selected])
        pool[layer != selected] = 0.
        self.snapshot = (self.clock, selected, pool, width.sum(axis=1)-self.depth, velocity.copy())

    def seed(self):
        _, layer, pool, top, velocity = self.snapshot
        d = self.cfg['spacing_nm']*1e-9
        rho = self.rho[layer*self.nz]
        height = pool.sum(axis=1)
        bottom = top-height
        positions, velocities, masses = [], [], []
        size = 0
        for i in np.flatnonzero(height >= .4*d):
            nr = max(1, round((self.r[i+1]-self.r[i])/d))
            nz = max(1, round(height[i]/d))
            if nr*nz > MAX_PARTICLES:
                raise ValueError('Слишком мелкая сетка SPH. Увеличьте шаг частиц.')
            edges = np.linspace(self.r[i], self.r[i+1], nr+1)
            for lo, hi in zip(edges[:-1], edges[1:]):
                r = (hi+lo)/2
                na = max(1, round(2*np.pi*r/d))
                size += nz*na
                if size > MAX_PARTICLES:
                    raise ValueError('Нужно более 4096 частиц. Увеличьте шаг SPH или уменьшите пятно.')
                for j in range(nz):
                    phi = (np.arange(na)+.5*((j+i) % 2))*2*np.pi/na
                    z = (j+.5)*height[i]/nz
                    k = np.searchsorted(np.cumsum(pool[i]), z)
                    radial, axial = velocity[:, i, k]
                    positions.append(np.column_stack((r*np.cos(phi), r*np.sin(phi),
                                                       np.full(na, top[i]-z))))
                    velocities.append(np.column_stack((radial*np.cos(phi), radial*np.sin(phi),
                                                        np.full(na, -axial))))
                    masses.append(np.full(na, rho*np.pi*(hi**2-lo**2)*height[i]/(na*nz)))
        if size < 8:
            return None
        x, v, m = map(np.concatenate, (positions, velocities, masses))
        # Optional independent localized release velocity. Its energy is reported
        # separately; it is never inferred from laser absorption.
        initial = .5*m@np.sum(v*v, axis=1)
        radius = self.cfg['spot_um']*1e-6
        r2 = (x[:, 0]-self.cfg['offset_um']*1e-6)**2+x[:, 1]**2
        v[:, 2] += self.cfg['lift']*np.exp(-2*r2/radius**2)
        added = .5*m@np.sum(v*v, axis=1)-initial
        return x, v, m, rho, bottom, float(added)

    def run(self, warnings, report):
        seeded = self.seed() if self.snapshot else None
        if seeded is None:
            warnings.append('Для 3D нужно не менее восьми частиц поверхностного расплава. Проверьте шаг и нагрев.')
            return None
        x, v, mass, rho, floor, added = seeded
        time, layer, pool, _, _ = self.snapshot
        d = self.cfg['spacing_nm']*1e-9
        c = self.cfg['sph_sound']
        density = np.full_like(mass, rho)
        span = self.cfg['span_ns']*1e-9
        dr = self.r[1]
        # Wall offset equals half the initial local particle height.
        initial_h = pool.sum(axis=1)
        dz = initial_h/np.maximum(1, np.rint(initial_h/d))
        def wall():
            ring = np.minimum((np.hypot(x[:, 0], x[:, 1])/dr).astype(int), len(floor)-1)
            return floor[ring]+.5*np.where(dz[ring] > 0, dz[ring], d)
        frames, steps = [], 0
        t = drift = peak_nut = speed = 0.
        for stop in np.linspace(0., span, 13):
            while t < stop:
                if steps >= MAX_STEPS:
                    raise ValueError('Превышен предел 2400 шагов SPH. Укоротите 3D-интервал или увеличьте шаг частиц.')
                acc, rate, nut = derivatives(x, v, mass, density, rho, self.cfg, d)
                peak_nut = max(peak_nut, float(nut.max()))
                vmax = np.linalg.norm(v, axis=1).max()
                speed = max(speed, float(vmax))
                visc = self.cfg['eta']/rho+nut.max()
                dt = min(stop-t, .2*d/(c+vmax), .06*d*d/visc,
                         .2*math.sqrt(d/(1e-30+np.linalg.norm(acc, axis=1).max())))
                if self.cfg['gamma']:
                    dt = min(dt, .15*math.sqrt(rho*d**3/self.cfg['gamma']))
                v += dt*acc
                density += dt*rate
                # Pressure vanishes below rest density at a free interface.
                density = np.maximum(density, rho)
                drift = max(drift, float(np.max(density/rho)-1))
                if not np.isfinite(v).all() or not np.isfinite(density).all() or drift > .35:
                    raise ValueError('Слишком сильное сжатие SPH. Увеличьте скорость звука или уменьшите возбуждение.')
                x += dt*v
                base = wall()
                hit = x[:, 2] <= base
                x[hit, 2] = base[hit]
                v[hit, 2] = np.maximum(v[hit, 2], 0.)
                v[hit, :2] *= math.exp(-dt*4*self.cfg['eta']/(rho*d*d))
                t += dt
                steps += 1
            tags, drops = clusters(x, v, mass, rho, d, wall()-.5*d)
            frames.append(dict(time_ns=t*1e9, xyz_um=np.round(x*1e6, 6).tolist(),
                               tags=tags.tolist(), count=len(drops),
                               detached_pg=float(mass[tags > 0].sum()*1e15)))
            report(90+10*t/span, '3D · частицы расплава и отделение капель')
        if drift > .05 or speed > .1*c:
            warnings.append('Проверьте сжимаемость SPH и скорость звука. Сжатие выше 5 % или число Маха выше 0,1.')
        if time+span > self.clock:
            warnings.append('3D-продолжение выходит за тепловое окно. Остывание и разрушение после снимка в 3D не передаются.')
        if added:
            warnings.append('Для 3D задан дополнительный импульс скорости. Его энергию не вносит лазерный решатель.')
        fraction = float(mass.sum()/(rho*self.best))
        if fraction < .95 or np.max(initial_h) < 3*d:
            warnings.append('Часть плёнки тоньше шага SPH или по толщине меньше трёх частиц. Уточните разрешение.')
        if abs(mass.sum()-mass[tags == 0].sum()-mass[tags < 0].sum()-mass[tags > 0].sum()) > 1e-10*mass.sum():
            raise ArithmeticError('Нарушен баланс частиц SPH.')
        return dict(start_ns=time*1e9, layer=layer+1, frames=frames, drops=drops,
                    mass_pg=float(mass.sum()*1e15), coverage=fraction,
                    attached_pg=float(mass[tags == 0].sum()*1e15),
                    unresolved_pg=float(mass[tags < 0].sum()*1e15),
                    particles=len(mass), steps=steps, max_compression=drift,
                    max_eddy_m2_s=peak_nut, added_uJ=added*1e6,
                    max_speed_m_s=speed, particle_mass_pg=(mass*1e15).tolist(),
                    velocity_m_s=v.tolist())
