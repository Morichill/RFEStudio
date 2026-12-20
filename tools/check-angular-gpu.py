"""Compare isolated CPU and OpenCL transport at both ends of the phase range."""
import argparse
from unittest.mock import patch
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from angular import Ordinates
from octree import Octree
from particle_gpu import GPU
from tests.test_multilevel import case
from tests.test_volume_plume import gas


def measure(op, inputs, repeats):
    result = op.solve(*inputs)
    if repeats:
        elapsed = []
        for _ in range(repeats):
            start = perf_counter()
            result = op.solve(*inputs)
            elapsed.append(1000*(perf_counter()-start))
        print('GPU' if op.gpu else 'CPU', 'median (ms)', round(np.median(elapsed), 3))
    return result, op.path_sum


def check(adapter, repeats=0):
    plume = gas()
    _, _, cfg = case()
    cfg.update(parents=32, depth=3)
    mesh = Octree(plume.shape, plume.spacing, cfg, 4)
    plume.pop[62, 0] = 1e16
    plume.mass = plume.pop.sum(axis=1)*plume.atom
    plume.eh[62] = 1.
    plume.state()
    mesh.adapt(plume)
    rng = np.random.default_rng(100)
    card = GPU(adapter, 125, extended=True, spatial=True, angular=True)
    try:
        print(card.name, card.bytes, 'bytes,', mesh.n, 'leaves')
        for count in (8, 24):
            for phase in (-.95, 0., .95):
                # Five bands, mixed wall emissivities, holes and open boundaries.
                inputs = (rng.random((mesh.n, 5))*2e5, rng.random(mesh.n)*3e5,
                          rng.random((mesh.n, 5)), rng.random((len(mesh.bottom), 5)),
                          np.linspace(0, 1, 5), rng.random(len(mesh.bottom)) > .3)
                cpu, reference = measure(Ordinates(mesh, count, phase), inputs, repeats)
                op = Ordinates(mesh, count, phase, card)
                gpu, actual = measure(op, inputs, repeats)
                # Change only the sources. The geometry must survive and
                # neither path lengths nor wall fluxes may leak across calls.
                scaled = (*inputs[:2], .5*inputs[2], .5*inputs[3], *inputs[4:])
                with patch.object(card.cl, 'clEnqueueNDRangeKernel',
                                  wraps=card.cl.clEnqueueNDRangeKernel) as enqueue:
                    second = op.solve(*scaled)
                blocks = second[-1]//8
                assert enqueue.call_count == blocks*(10 if count == 8 else 17)+1  # final moments
                np.testing.assert_allclose(op.path_sum, .5*reference, rtol=1e-10, atol=1e-18)
                for x, y in zip(cpu[:3], second[:3], strict=True):
                    np.testing.assert_allclose(.5*x, y, rtol=1e-10, atol=1e-12)
                assert second[-1] == cpu[-1]
                np.testing.assert_allclose(reference, actual, rtol=1e-10, atol=1e-18, equal_nan=False)
                for x, y in zip(cpu, gpu, strict=True):
                    np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12, equal_nan=False)
                error = max(np.max(abs(x-y)) for x, y in zip(cpu[:3], gpu[:3]))
                print(count, 'directions, g =', phase, cpu[-1], 'hops,', enqueue.call_count,
                      'dispatches, max difference (J)', error)
    finally:
        card.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=int, required=True)
    parser.add_argument('--repeat', type=int, default=0, help='Timed solves after a warm-up per case')
    args = parser.parse_args()
    if args.repeat < 0:
        parser.error('--repeat must be nonnegative')
    check(args.adapter, args.repeat)
