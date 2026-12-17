"""Replay the README runs with the packaged Python and compare the exported curves."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'app'))
import numpy as np
import optics
import studies


def reproduce(name, key):
    base = ROOT/'media'
    record = json.loads((base/f'{name}-inputs.json').read_text(encoding='utf-8'))
    options = record['options']
    project = dict(record['project'], wavelengths=[options['laser']['wavelength']])
    spec, _ = optics.spec(project, {})
    result = studies.run(record['kind'], spec, options, lambda *_: None)
    with (base/f'{name}.csv').open(encoding='utf-8-sig', newline='') as handle:
        data = csv.reader(handle, delimiter=';')
        next(data)
        reference = np.array(list(data), dtype=float)
    values = result[key]
    if name in ('coupled','volume','spatial'):
        gas = result['plasma']
        values = np.column_stack((values, np.array(gas['history'])[:, 2:],
                                  np.array(gas['kinetic']['history'])[:, 2:]))
        if name in ('volume', 'spatial'):
            with (base/f'{name}-spectrum.csv').open(encoding='utf-8-sig', newline='') as handle:
                spectrum = np.loadtxt(handle, delimiter=';', skiprows=1)
            np.testing.assert_allclose(gas['spectrum']['bands'], spectrum, rtol=1e-7, atol=1e-15)
            assert gas['volume']['mass_error'] < 1e-9 and gas['energy_error'] < 1e-9
        if name == 'spatial':
            lines = [[l['center_nm'], l['charge'], *row] for l in gas['spectrum']['lines'] for row in l['samples']]
            for key, data in [('lines', lines), ('grid', gas['volume']['grid']['history'])]:
                sample = np.loadtxt(base/f'spatial-{key}.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose(data, sample, rtol=1e-7, atol=1e-14)
            assert gas['spectrum']['error'] < 1e-9
        assert result['energy_error'] < 1e-9 and result['mass_error'] < 1e-9
    if name == 'dynamic':
        effects = result['effects']
        bond = effects['stack']
        values = np.column_stack((values, bond['cut_ns'], bond['plane_cell'], bond['bond_peak_MPa']))
        with (base/'dynamic-time.csv').open(encoding='utf-8-sig', newline='') as handle:
            data = csv.reader(handle, delimiter=';')
            next(data)
            time = np.array(list(data), dtype=float)
        history = np.column_stack((effects['plume']['history'], np.array(effects['melt']['history'])[:, 1]))
        np.testing.assert_allclose(history, time, rtol=1e-6, atol=1e-8)
        print(f'dynamic-time: {len(time)} matching rows')
    np.testing.assert_allclose(values, reference, rtol=1e-6, atol=1e-8)
    print(f'{name}: {len(reference)} matching rows')
    if name in ('crater', 'surface', 'dynamic'):
        print('depth (nm), base mesh:', result['crater_nm'])
        options['laser']['mesh'] = 2
        fine = studies.run(record['kind'], spec, options, lambda *_: None)
        print('depth (nm), refined mesh:', fine['crater_nm'])
        if name == 'dynamic':
            for item in (result, fine):
                f = item['effects']
                print('melt (m/s), contact (MPa):', f['melt']['speed_m_s'], f['stack']['bonds'][0]['peak_MPa'])
        for warning in fine['warnings']:
            print(warning)


def spray_demo():
    base = ROOT/'media'
    record = json.loads((base/'spray-inputs.json').read_text(encoding='utf-8'))
    options = record['options']
    project = dict(record['project'], wavelengths=[options['laser']['wavelength']])
    spec, _ = optics.spec(project, {})
    def check(name, rows):
        with (base/f'{name}.csv').open(encoding='utf-8-sig', newline='') as handle:
            reference = np.loadtxt(handle, delimiter=';', skiprows=1, ndmin=2)
        np.testing.assert_allclose(rows, reference, rtol=1e-6, atol=1e-8)
        print(f'{name}: {len(rows)} matching rows')
    for velocity, spacing in [(380, 800), (0, 800), (380, 720)]:
        options['effects']['flow'].update(lift=velocity, spacing_nm=spacing)
        result = studies.run(record['kind'], spec, options, lambda *_: None)
        effects = result['effects']
        cloud = effects['spray']
        print('Added velocity (m/s), spacing (nm), drops, mass (pg):', velocity, spacing,
              len(cloud['drops']), cloud['frames'][-1]['detached_pg'])
        if (velocity, spacing) != (380, 800):
            continue
        check('drops', [[d['id'], d['particles'], d['mass_pg'], d['diameter_um'],
                         *d['xyz_um'], *d['velocity']] for d in cloud['drops']])
        check('spalls', [[d['ring']+1, result['profile'][d['ring']][0], d['number'], d['time_ns'],
                          d['plane'], d['bond'], d['thickness_nm'], d['mass_pg'], d['tension_MPa']]
                         for d in effects['stack']['events']])
        gas = effects['plume']
        check('spray-time', np.column_stack((gas['history'], np.array(effects['melt']['history'])[:, 1],
                                             np.array(gas['kinetic']['history'])[:, 1:])))


def grey_slab():
    """Check the hemispherical absorption against the exponential integral."""
    from scipy.special import expn
    from radiation import MU, WEIGHTS
    tau = np.geomspace(1e-7, 100., 30000)
    exact = 1-2*expn(3, tau)
    numerical = -np.expm1(-tau[:, None]/MU)@WEIGHTS
    error = abs(numerical-exact)
    print('grey slab: max absolute and relative error', error.max(), (error/exact).max())
    np.testing.assert_allclose(numerical, exact, rtol=.005, atol=0.)


if __name__ == '__main__':
    grey_slab()
    reproduce('convergence', 'curves')
    reproduce('crater', 'profile')
    reproduce('surface', 'profile')
    reproduce('dynamic', 'profile')
    spray_demo()
    reproduce('coupled', 'history')
    reproduce('volume', 'history')
    reproduce('spatial', 'history')
