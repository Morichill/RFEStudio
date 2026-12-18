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
    # Successive gallery cases add diagnostics while retaining the preceding ones.
    series = ('coupled', 'volume', 'spatial', 'angular', 'multilevel', 'photo', 'atomic', 'dense', 'quantum')
    if name in series:
        features = series[:series.index(name)+1]
        gas = result['plasma']
        values = np.column_stack((values, np.array(gas['history'])[:, 2:],
                                  np.array(gas['kinetic']['history'])[:, 2:]))
        if 'volume' in features:
            with (base/f'{name}-spectrum.csv').open(encoding='utf-8-sig', newline='') as handle:
                spectrum = np.loadtxt(handle, delimiter=';', skiprows=1)
            np.testing.assert_allclose(gas['spectrum']['bands'], spectrum, rtol=1e-7, atol=1e-15)
            assert gas['volume']['mass_error'] < 1e-9 and gas['energy_error'] < 1e-9
        if 'spatial' in features:
            lines = [[l['center_nm'], l['charge'], *row] for l in gas['spectrum']['lines'] for row in l['samples']]
            for key, data in [('lines', lines), ('grid', gas['volume']['grid']['history'])]:
                sample = np.loadtxt(base/f'{name}-{key}.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose(data, sample, rtol=1e-7, atol=1e-14)
            assert gas['spectrum']['error'] < 1e-9
            if 'quantum' in features:
                events = np.loadtxt(base/'quantum-reactions.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose(gas['kinetic']['excitation']['continuum']['quantum']['history'],
                                           events, rtol=1e-7, atol=1e-12)
            if 'dense' in features:
                expected = np.loadtxt(base/f'{name}-results.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose(gas['kinetic']['excitation']['continuum']['dense']['history'],
                                           expected, rtol=1e-7, atol=1e-12)
            if 'atomic' in features:
                continuum = np.loadtxt(base/f'{name}-continuum.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose(gas['kinetic']['excitation']['continuum']['history'], continuum,
                                           rtol=1e-7, atol=1e-12)
            if 'photo' in features:
                events = np.loadtxt(base/f'{name}-events.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose(gas['kinetic']['excitation']['photons']['history'], events,
                                           rtol=1e-7, atol=1e-12)
            if 'multilevel' in features:
                history = np.loadtxt(base/f'{name}-history.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose(gas['kinetic']['excitation']['history'], history,
                                           rtol=1e-7, atol=1e-12)
            if 'angular' in features:
                line = next(item for item in gas['spectrum']['lines'] if 'transition' in item)
                ref = np.loadtxt(base/f'{name}-levels.csv', delimiter=';', skiprows=1)
                np.testing.assert_allclose([line['center_nm'], *line['transition'], line['lower_count'],
                                            line['upper_count'], line['peak_W'], line['spontaneous_pJ']],
                                           ref, rtol=1e-7, atol=1e-14)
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


def angular_study():
    """Repeat the angular, mesh and scattering sensitivity controls from the README."""
    record = json.loads((ROOT/'media/angular-inputs.json').read_text(encoding='utf-8'))
    options = record['options']
    spec, _ = optics.spec(dict(record['project'], wavelengths=[options['laser']['wavelength']]), {})
    controls = options['coupled']['volume']['spatial']['angular']
    for directions, parents, scatter, energy, escape, peak in [
            (8, 6, 500, 671.136703, 487.202354, 5.3785504),
            (24, 6, 500, 671.193552, 477.989531, 5.1348835),
            (8, 0, 500, 682.496731, 468.294751, 5.0832311),
            (8, 6, 0, 671.122759, 491.425728, 5.3785371)]:
        controls.update(directions=directions, parents=parents, scatter=scatter)
        result = studies.run(record['kind'], spec, options, lambda *_: None)
        spectrum = result['plasma']['spectrum']
        line = spectrum['lines'][0]
        values = [line['spontaneous_pJ'], sum(spectrum['leakage_uJ'])*1e6,
                  max(sample[-1] for sample in line['samples'])]
        print(directions, parents, scatter, *values)
        np.testing.assert_allclose(values, [energy, escape, peak], rtol=1e-6)
        assert max(result['energy_error'], spectrum['error']) < 1e-9


def multilevel_study():
    """Change one control at a time on identical beam, mesh and atomic inputs."""
    record = json.loads((ROOT/'media/multilevel-inputs.json').read_text(encoding='utf-8'))
    options = record['options']
    spec, _ = optics.spec(dict(record['project'], wavelengths=[options['laser']['wavelength']]), {})
    controls = options['coupled']['volume']['spatial']['angular']
    upsilon = controls.pop('upsilon')
    print('populations;depth;g;spontaneous_pJ;escape_pJ;center_pJ_nm;balance')
    for depth, g, cr in [(2, .55, False), (2, .55, True), (2, 0., True), (1, .55, True)]:
        if cr:
            controls['upsilon'] = upsilon
        controls.update(g=g, depth=depth)
        result = studies.run(record['kind'], spec, options, lambda *_: None)
        spectrum = result['plasma']['spectrum']
        line = spectrum['lines'][0]
        center = min(line['samples'], key=lambda row: abs(row[0]-line['center_nm']))
        print(spectrum['angular']['populations'], depth, g, line['spontaneous_pJ'],
              sum(spectrum['leakage_uJ'])*1e6, center[-1], spectrum['error'], sep=';', flush=True)
        assert max(result['energy_error'], spectrum['error']) < 1e-9


def photo_study():
    """Compare the full model with each channel disabled in turn."""
    from copy import deepcopy
    record = json.loads((ROOT/'media/photo-inputs.json').read_text(encoding='utf-8'))
    spec, _ = optics.spec(dict(record['project'], wavelengths=[record['options']['laser']['wavelength']]), {})
    print('case;line_pJ;center_pJ_nm;ionized_Z0;pumped;electron_pJ;peak_stark_nm;bins;balance')
    for key in ('full', 'no_pump', 'no_photo', 'no_stark', 'constant_upsilon'):
        options = deepcopy(record['options'])
        cfg = options['coupled']['volume']['spatial']['angular']
        if key == 'no_pump':
            cfg['pump'] = False
        if key == 'no_photo':
            del cfg['photo']
        if key == 'no_stark':
            for row in cfg['rates']:
                row[2] = 0.
        if key == 'constant_upsilon':
            for row in cfg['rates']:
                row[1] = cfg['upsilon'][0]
        result = studies.run(record['kind'], spec, options, lambda *_: None)
        gas = result['plasma']
        spectrum = gas['spectrum']
        line = spectrum['lines'][0]
        center = min(line['samples'], key=lambda row: abs(row[0]-line['center_nm']))
        ph = gas['kinetic']['excitation']['photons']
        balance = max(result['energy_error'], gas['energy_error'], spectrum['error'])
        print(key, line['spontaneous_pJ'], center[-1], ph['ionized'][0], ph['pumped'][0],
              ph['electron_pJ'], ph['stark_nm'][0], spectrum['bins'], balance, sep=';', flush=True)
        assert balance < 1e-9
        assert (ph['pumped'][0] > 0) == (key != 'no_pump')
        assert (ph['ionized'][0] > 0) == (key != 'no_photo')
        assert (ph['stark_nm'][0] > 0) == (key != 'no_stark')


def atomic_study():
    """Vary capture channels while keeping thresholds, sources and spectral bins fixed."""
    from copy import deepcopy
    record = json.loads((ROOT/'media/atomic-inputs.json').read_text(encoding='utf-8'))
    spec, _ = optics.spec(dict(record['project'], wavelengths=[record['options']['laser']['wavelength']]), {})
    print('case;line_pJ;RR_pJ;DR_pJ;photo_excited;IPD0_eV;escape_pJ;bins;balance')
    for rr, dr in [(True, True), (True, False), (False, True), (False, False)]:
        options = deepcopy(record['options'])
        cfg = options['coupled']['volume']['spatial']['angular']
        for row in cfg['capture']:
            if not rr:
                row[1:4] = [0.]*3
            if not dr:
                row[4:] = [0.]*3
        result = studies.run(record['kind'], spec, options, lambda *_: None)
        gas = result['plasma']
        spectrum = gas['spectrum']
        line = spectrum['lines'][0]
        last = gas['kinetic']['excitation']['continuum']['history'][-1]
        balance = max(result['energy_error'], gas['energy_error'], spectrum['error'])
        label = ('RR' if rr else '')+('DR' if dr else '')
        print(label or 'none', line['spontaneous_pJ'], last[7], last[8], last[12], last[9],
              sum(spectrum['leakage_uJ'])*1e6, spectrum['bins'], balance, sep=';', flush=True)
        assert balance < 1e-9 and (last[7] > 0) == rr and (last[8] > 0) == dr


if __name__ == '__main__':
    if sys.argv[1:] == ['--atomic-study']:
        atomic_study()
        sys.exit(0)
    if sys.argv[1:] == ['--photo-study']:
        photo_study()
        sys.exit(0)
    if sys.argv[1:] == ['--multilevel-study']:
        multilevel_study()
        sys.exit(0)
    if sys.argv[1:] == ['--angular-study']:
        angular_study()
        sys.exit(0)
    grey_slab()
    reproduce('convergence', 'curves')
    reproduce('crater', 'profile')
    reproduce('surface', 'profile')
    reproduce('dynamic', 'profile')
    spray_demo()
    reproduce('coupled', 'history')
    reproduce('volume', 'history')
    reproduce('spatial', 'history')
    reproduce('angular', 'history')
    reproduce('multilevel', 'history')
    reproduce('photo', 'history')
    reproduce('atomic', 'history')
    reproduce('dense', 'history')
    reproduce('quantum', 'history')
