"""One local integration check in the ARM64 environment. No network or writes."""
import json
import math
from pathlib import Path
import platform
import sys

app = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(app))


def close(value, target, atol=1e-8):
    if not math.isclose(value, target, abs_tol=atol, rel_tol=0.):
        raise AssertionError(f'Expected {target} ± {atol}, got {value}')


def main():
    if platform.machine().lower() not in ('aarch64', 'arm64'):
        raise SystemExit('Запустите проверку внутри среды ARM64.')
    import numpy as np
    import scipy
    import sqlite3
    import meep
    from catalog_src import ri
    from glass_src import glass
    import inverse
    import charge
    import laser
    import solver
    import physics_data
    meep.verbosity(0)
    print(platform.machine(), sys.version.split()[0], 'Meep', meep.__version__,
          'NumPy', np.__version__, 'SciPy', scipy.__version__, 'SQLite', sqlite3.sqlite_version)
    print('RI', ri.count(), 'glass', glass.count())
    close(ri.nk('main/SiO2/Malitson', .55)[0], 1.45991088647)
    rows = [[w, 4*math.pi*.05/(w*1e-7), (.7**2+.05**2)/(2.7**2+.05**2)] for w in range(400,801,40)]
    fit = inverse.solve({'mode':'alpha', 'rows':rows})
    for _, n, k in fit['rows']:
        close(n, 1.7)
        close(k, .05)
    print('Inverse', len(fit['rows']), 'points, R RMS', fit['rmseR'])
    diode = dict(temperature=300, ni=1e10, eps_r=11.7, mu_n=1400, mu_p=450, tau_n=100,
                 tau_p=100, g=0, alpha=0, nodes=101, zones=[dict(nm=500,dop=-1e16),
                 dict(nm=500,dop=1e16)], vmin=-.2, vmax=.2, count=5, sample=0)
    r = charge.run(diode)
    close(r['builtin'], .714317, 1e-4)
    close(r['iv'][2]['J'], 0, 1e-8)
    print('PN built-in V', r['builtin'])
    diode['g']=1e19
    r = charge.run(diode)
    if not 0 < abs(r['jsc']) < r['jgen']:
        raise AssertionError('Check generated current.')
    print('PN under illumination, A/cm^2', r['jsc'])
    cfg = dict(wavelength=532, mode='energy', power=.01, duration=10, temporal='gaussian',
               radius=1000, m2=1, defocus=0, f=100, profile='gaussian', rear='insulated',
               ambient=300, cool=100, mesh=1)
    data = dict(laser=cfg, physics=[physics_data.get('si')], project={'layers': [
        dict(name='Si', mat='main/Si/Green-2008', shape='film', thickness=1000)]}, materials={})
    for profile in ['gaussian','flat','ring','anti','super']:
        cfg['profile']=profile
        res = laser.run(data)
        print(profile, 'peak K', round(res['peak_K'], 6), 'energy residual', res['energy_error'])
        close(res['R'] + res['T'] + res['A'], 1.)
        if res['peak_K']<=300 or res['energy_error']>.0001:
            raise AssertionError('Check thermal balance.')
    spec = dict(wavelengths=[600], dx=20, px=240, py=240, r=200, t=200, pad=180, pml=420,
                pol='Ex', decay=24, layers=[dict(name='Disk', shape='circle',
                x=120, y=120, thickness=120, nk=[[1.5,0]])])
    solver.validate(spec)
    row, warnings = solver._point(meep, spec, 0, lambda *_:None)
    close(row['T'], .99326844, 1e-4)
    close(row['A'], 0., 1e-4)
    print('3D Meep', json.dumps(row), warnings)
    print('OK')


if __name__ == '__main__':
    main()
