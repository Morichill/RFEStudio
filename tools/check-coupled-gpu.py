"""Explicit hardware comparison. Run with the RFE Python and an OpenCL GPU."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
import particle_cpu
import particle_gpu
import processing
from tests.test_coupled import case


def compare(adapter, side, volume=False, spatial=False, angular=False, multilevel=False, stress=False, photo=False, atomic=False, dense=False, quantum=False):
    dense = dense or quantum
    atomic = atomic or dense
    photo = photo or atomic
    multilevel = multilevel or stress or photo
    angular = angular or multilevel
    spatial = spatial or angular
    volume = volume or spatial
    if stress:
        from tests.test_multilevel import case as stress_case
        spec, options, controls = stress_case()
        controls.update(depth=3, parents=28, directions=24, g=-.6)
    elif volume:
        import optics
        modes = dict(quantum=quantum, dense=dense, atomic=atomic, photo=photo, multilevel=multilevel,
                     angular=angular, spatial=spatial, volume=volume)
        name = next(key for key, enabled in modes.items() if enabled)
        path = Path(__file__).resolve().parents[1]/'media'/f'{name}-inputs.json'
        record = json.loads(path.read_text(encoding='utf8'))
        options = record['options']
        spec, _ = optics.spec(dict(record['project'], wavelengths=[options['laser']['wavelength']]), {})
        if side is not None:
            options['coupled']['side'] = side
    else:
        spec, options = case(25 if side is None else side)
        options['laser']['cool'] = 10.
    options['coupled']['adapter'] = adapter
    flow = options['effects']['flow']
    # Compare all twelve fields away from a symmetric lattice. Include
    # pinned solids, mixed conductivities and partially liquid particles.
    rng = np.random.default_rng(231)
    p = rng.uniform(.1, 1., size=(256, 16))
    p[:, :3] *= 10
    p[::3, 11] = 0.
    gpu = particle_gpu.GPU(adapter, len(p))
    try:
        print(gpu.name)
        for stage in ('initial', 'same bins', 'changed bins'):
            if stage == 'same bins':
                p[:, 4:7] *= .8
            elif stage == 'changed bins':
                p[[0, -1]] = p[[-1, 0]]
            np.testing.assert_allclose(gpu.evaluate(p, flow, 1.), particle_cpu.evaluate(p, flow, 1.),
                                       rtol=1e-10, atol=1e-11, err_msg=stage)
    finally:
        gpu.close()
    runs = []
    for device in ('GPU', 'CPU'):
        options['coupled']['device'] = device
        start = time.perf_counter()
        r = processing.solve(spec, options, lambda *_: None)
        elapsed = time.perf_counter()-start
        print(r['device'], r['spray']['particles'], 'particles,', r['steps'], 'steps,',
              round(elapsed, 3), 's, residual', r['energy_error'])
        runs.append(r)
    for get in (lambda r: r['history'], lambda r: r['plasma']['history'],
                lambda r: r['spray']['velocity_m_s'], lambda r: r['spray']['frames'][-1]['xyz_um'],
                lambda r: list(r['budget_uJ'].values())):
        np.testing.assert_allclose(*map(get, runs), rtol=1e-8, atol=1e-8, equal_nan=False)
    if volume:
        for get in (lambda r: r['plasma']['volume']['fields'], lambda r: r['plasma']['spectrum']['bands'],
                    lambda r: r['plasma']['kinetic']['history']):
            np.testing.assert_allclose(*map(get, runs), rtol=1e-8, atol=1e-10, equal_nan=False)
        for r in runs:
            if not (r['plasma']['absorbed_uJ'] > 0 and r['history'][-1][-1] > 0):
                raise AssertionError('Expected both plasma absorption and viscous heat')
    if spatial:
        for get in (lambda r: r['plasma']['spectrum']['leakage_uJ'],
                    lambda r: r['plasma']['volume']['grid']['history'],
                    lambda r: [line['samples'] for line in r['plasma']['spectrum']['lines']]):
            for a, b in zip(*map(get, runs), strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-12, equal_nan=False)
        if angular:
            a, b = [r['plasma'] for r in runs]
            if (a['spectrum']['angular']['backend'], b['spectrum']['angular']['backend']) != ('OpenCL FP64', 'CPU'):
                raise AssertionError('Expected the GPU angular solver and CPU reference')
            if multilevel:
                cr = [p['kinetic']['excitation'] for p in (a, b)]
                if [v['backend'] for v in cr] != ['OpenCL FP64', 'CPU']:
                    raise AssertionError('Unexpected CR backend')
                if dense:
                    np.testing.assert_allclose(*(v['continuum']['dense']['history'] for v in cr),
                                               rtol=1e-8, atol=1e-12)
                    if quantum:
                        np.testing.assert_allclose(*(v['continuum']['quantum']['history'] for v in cr),
                                                   rtol=1e-8, atol=1e-12)
                        print('Resonance history', cr[0]['continuum']['quantum']['history'][-1])
                        assert all(x > 0 for x in cr[0]['continuum']['quantum']['history'][-1][1:])
                    else:
                        assert all(x > 0 for x in cr[0]['continuum']['dense']['history'][-1][1:6])
                if atomic:
                    np.testing.assert_allclose(*(v['continuum']['history'] for v in cr), rtol=1e-8, atol=1e-12)
                if photo:
                    np.testing.assert_allclose(*(v['photons']['history'] for v in cr), rtol=1e-8, atol=1e-12)
                np.testing.assert_allclose(a['kinetic']['excitation']['history'],
                                           b['kinetic']['excitation']['history'], rtol=1e-8, atol=1e-10)
            np.testing.assert_equal(a['volume']['grid']['amr'], b['volume']['grid']['amr'])
            for key in ('lower_count', 'upper_count', 'peak_W', 'spontaneous_pJ'):
                np.testing.assert_allclose(*(next(l for l in p['spectrum']['lines'] if 'transition' in l)[key]
                                             for p in (a, b)), rtol=1e-8)
        for d in range(3):
            np.testing.assert_allclose(*(r['plasma']['volume']['grid']['edges_um'][d] for r in runs),
                                       rtol=1e-8, atol=1e-10)
    print('CPU/OpenCL comparison passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=int, required=True)
    parser.add_argument('--side', type=int)
    parser.add_argument('--volume', action='store_true', help='3D plume and spectral radiation example')
    parser.add_argument('--spatial', action='store_true', help='Adaptive plume, 3D streams and resolved lines')
    parser.add_argument('--angular', action='store_true', help='Octree AMR, scattering and atomic transitions')
    parser.add_argument('--multilevel', action='store_true', help='Nested AMR, anisotropic GPU transfer and CR kinetics')
    parser.add_argument('--stress', action='store_true', help='Three levels, 24 ordinates, g=-0.6 and CR')
    parser.add_argument('--photo', action='store_true', help='Pumping, photoionization, Stark widths and CR tables')
    parser.add_argument('--atomic', action='store_true', help='Excited states, RR, DR, IPD and Voigt on GPU')
    parser.add_argument('--dense', action='store_true', help='Dense plasma, FD, SP, cascades, gas rays and continuum')
    parser.add_argument('--quantum', action='store_true', help='Cold pressure, Pauli and resonant kinetics')
    args = parser.parse_args()
    if sum((args.photo, args.stress, args.atomic, args.quantum, args.dense)) > 1:
        parser.error('Select --photo, --atomic, --dense, --quantum or --stress separately')
    compare(args.adapter, args.side, args.volume, args.spatial, args.angular, args.multilevel, args.stress, args.photo, args.atomic, args.dense, args.quantum)
