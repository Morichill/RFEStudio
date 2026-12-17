"""Compare isolated CPU and OpenCL transport at both ends of the phase range."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from angular import Ordinates
from octree import Octree
from particle_gpu import GPU
from tests.test_multilevel import case
from tests.test_volume_plume import gas


def check(adapter):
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
                cpu = Ordinates(mesh, count, phase).solve(*inputs)
                gpu = Ordinates(mesh, count, phase, card).solve(*inputs)
                for x, y in zip(cpu, gpu, strict=True):
                    np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12, equal_nan=False)
                error = max(np.max(abs(x-y)) for x, y in zip(cpu[:3], gpu[:3]))
                print(count, 'directions, g =', phase, cpu[-1], 'hops, max difference (J)', error)
    finally:
        card.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=int, required=True)
    check(parser.parse_args().adapter)
