"""Explicit hardware comparison. Run with the RFE Python and an OpenCL GPU."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import numpy as np
import particle_cpu
import particle_gpu
import processing
from tests.test_coupled import case


def compare(adapter, side):
    spec, options = case(side)
    options['laser']['cool'] = 10.
    options['coupled']['adapter'] = adapter
    flow = options['effects']['flow']
    # Compare all seven fields away from a symmetric lattice. Include
    # pinned solids, mixed conductivities and partially liquid particles.
    rng = np.random.default_rng(231)
    p = rng.uniform(.1, 1., size=(256, 16))
    p[:, :3] *= 10
    p[::3, 11] = 0.
    gpu = particle_gpu.GPU(adapter, len(p))
    try:
        print(gpu.name)
        np.testing.assert_allclose(gpu.evaluate(p, flow, 1.), particle_cpu.evaluate(p, flow, 1.),
                                   rtol=1e-10, atol=1e-11)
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
    print('CPU/OpenCL comparison passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=int, required=True)
    parser.add_argument('--side', type=int, default=25)
    args = parser.parse_args()
    compare(args.adapter, args.side)
