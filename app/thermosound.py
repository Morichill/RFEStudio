"""Linear acoustic first-order Godunov solver in a layered Cartesian solid."""
import numpy as np
from laser import _num


def validate(cfg, layers):
    if 'wave3d' not in cfg:
        return
    opt = cfg['wave3d']
    if not isinstance(opt, dict) or 'acoustic' not in cfg:
        raise ValueError('Для 3D включите фотоакустику.')
    speeds = opt.get('speeds')
    if not isinstance(speeds, list) or len(speeds) != layers:
        raise ValueError('Введите скорость звука для каждого слоя сверху вниз.')
    for v in speeds:
        _num(v, 'Скорость звука, м/с', 100, 30000)
    _num(opt.get('rear'), 'Тыльный импеданс, МРэйл', 0, 500)
    _num(opt.get('echo_ns'), 'После нагрева, нс', 0, 1000)


def interface(pl, pr, ul, ur, zl, zr):
    """Continuity of pressure and normal velocity at a material face."""
    velocity = (pl-pr+zl*ul+zr*ur)/(zl+zr)
    return pl+zl*(ul-velocity), velocity


def solve(cfg, times, heat, rho, dz, layer, d, report):
    # heat[time,y,x,z] is net thermalization in joules per material cell.
    opt, src = cfg['wave3d'], cfg['acoustic']
    speed = np.array(opt['speeds'])[layer]
    impedance = rho*speed
    bulk = rho*speed**2
    end = times[-1]+opt['echo_ns']*1e-9
    steps = max(1, int(np.ceil(end*np.max(speed*(2/d+1/dz))/.75)))
    if steps > 8192:
        raise ValueError('Более 8192 шагов акустики. Сократите запись или укрупните сетку.')
    dt = end/steps
    side = cfg['side']
    pressure = np.zeros(heat.shape[1:])
    velocity = np.zeros((3, *pressure.shape))
    peak = np.zeros_like(pressure)
    wave = np.zeros(steps+1)
    receiver = src['medium']*1e6
    rear = opt['rear']*1e6
    offset = src['range_mm']*1e-3/src['speed']
    scale = src['gamma']/(d*d*dz)
    j = 0
    for i in range(steps):
        if i % 64 == 0:
            report(99, 'Фотоакустика 3D · распространение и отражения')
        change = np.zeros_like(pressure)
        for axis, width in enumerate((d, d, dz)):
            u = velocity[axis]
            # Periodic lateral boundaries, two acoustic impedance loads in z.
            zright = np.roll(impedance, -1) if axis == 2 else impedance
            pf, uf = interface(pressure, np.roll(pressure, -1, axis), u,
                               np.roll(u, -1, axis), impedance, zright)
            pb, ub = np.roll(pf, 1, axis), np.roll(uf, 1, axis)
            if axis == 2:
                uf[..., -1] = (pressure[..., -1]+impedance[-1]*u[..., -1])/(impedance[-1]+rear)
                pf[..., -1] = rear*uf[..., -1]
                ub[..., 0] = (impedance[0]*u[..., 0]-pressure[..., 0])/(impedance[0]+receiver)
                pb[..., 0] = -receiver*ub[..., 0]
            change -= dt*bulk*(uf-ub)/width
            u -= dt*(pf-pb)/(rho*width)
        pressure += change
        # Exact overlap of source and wave time intervals.
        while j < len(heat) and times[j] < (i+1)*dt:
            duration = min(times[j+1], (i+1)*dt)-max(times[j], i*dt)
            pressure += scale*heat[j]*(max(duration, 0.)/(times[j+1]-times[j]))
            if times[j+1] > (i+1)*dt:
                break
            j += 1
        peak = np.maximum(peak, abs(pressure))
        wave[i+1] = receiver*(pressure[side//2, side//2, 0]-impedance[0]*velocity[2, side//2, side//2, 0])/(impedance[0]+receiver)
    if not np.isfinite(peak).all():
        raise ArithmeticError('Неустойчивое решение уравнений акустики.')
    power = abs(np.fft.rfft(wave))**2
    freq = np.fft.rfftfreq(len(wave), dt)
    if power.max():
        power /= power.max()
    return dict(wave=np.column_stack(((offset+dt*np.arange(len(wave)))*1e9, wave)).tolist(),
                spectrum=np.column_stack((freq*1e-6, power)).tolist(), peak=peak.tolist(),
                dz_nm=(dz*1e9).tolist(), dx_nm=d*1e9, steps=steps, peak_Pa=float(abs(wave).max()))
