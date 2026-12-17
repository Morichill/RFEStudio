"""CPU reference for the FP64 particle kernel. All quantities in SI."""
import numpy as np

from spray import neighbours, strain_viscosity


def evaluate(p, cfg, d):
    x, v = p[:, :3], p[:, 4:7]
    volume, pressure, temp, k, density, liquid, rest, rho, _, mass = (p[:, 3], *p[:, 7:].T)
    n, radius = len(x), 2.2*d
    a, b = neighbours(x, radius)
    dx, dv = x[b]-x[a], v[b]-v[a]
    distance = np.linalg.norm(dx, axis=1)
    if np.any(distance < 1e-7*d):
        raise ArithmeticError('Совпали частицы расплава. Уменьшите возбуждение.')
    q = distance/radius
    direction = dx/distance[:, None]
    grad = (210/(np.pi*radius**4))*q*(1-q)**3
    # Each pair contributes equal and opposite force. Bincount keeps temporary
    # arrays bounded by the number of pairs rather than the square of N.
    def total(i, y):
        return np.bincount(i, y, minlength=n).astype(float)
    g = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(3):
            y = dv[:, i]*direction[:, j]*grad
            g[:, i, j] = total(a, volume[b]*y)+total(b, volume[a]*y)
    nut = strain_viscosity(g, d, cfg['cs'])*liquid
    drho = -density*np.trace(g, axis1=1, axis2=2)
    compress = mass[a]*mass[b]*(pressure[a]/density[a]**2+pressure[b]/density[b]**2)*grad
    cohesion = (480/np.pi*cfg['gamma']/radius**5)*rest[a]*rest[b]*q*(1-q*q)**2
    f = volume[a]*volume[b]*grad*distance/(distance**2+.01*d*d)
    eta = cfg['eta']+rho*nut
    visc = f*(eta[a]+eta[b])
    visc_force = visc[:, None]*dv
    visc_accel = np.column_stack([total(a, y)-total(b, y) for y in visc_force.T])/mass[:, None]
    visc_accel[liquid <= 0] = 0.
    power = .5*visc*np.sum(dv**2, axis=1)
    force = (cohesion*np.minimum(liquid[a], liquid[b])-compress)[:, None]*direction+visc[:, None]*dv
    accel = np.column_stack([total(a, y)-total(b, y) for y in force.T])/mass[:, None]
    accel[liquid <= 0] = 0.
    link = 4*k[a]*k[b]*f/np.where(k[a]+k[b] > 0, k[a]+k[b], 1.)
    heat = link*(temp[b]-temp[a])
    return np.column_stack((accel, drho, total(a, heat)-total(b, heat),
                            total(a, link)+total(b, link), nut, visc_accel,
                            total(a, power)+total(b, power), (total(a, visc)+total(b, visc))/mass))
