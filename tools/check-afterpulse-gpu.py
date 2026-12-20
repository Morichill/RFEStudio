"""Compare the full coupled run and both downstream reductions on a selected GPU."""
import argparse
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import capacity
import processing
from tests.test_afterpulse import controls, volume_case, ignore


def run(adapter):
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    results = []
    for device in ('CPU', 'GPU'):
        spec, opt = volume_case()
        opt['coupled'].update(controls(), device=device, adapter=adapter)
        need = capacity.estimate('processing', dict(project=spec, options=opt))
        _, token = scheduler.check(need, hold=True)
        try:
            start = perf_counter()
            r = processing.solve(spec, opt, ignore)
            print(r['device'], round(perf_counter()-start, 3), 's', r['buffer_bytes'], 'bytes')
            print(r['acoustic']['peak_Pa'], 'Pa', r['aerosol']['deposited_pg'], 'pg',
                  r['aerosol']['thickness_nm'], 'nm', r['aerosol']['mass_error'], 'mass residual')
            assert r['aerosol']['deposited_pg'] > 0 and r['acoustic']['peak_Pa'] > 0
            results.append(r)
        finally:
            scheduler.release(token)
    for group, keys in [('acoustic', ['wave','spectrum']), ('aerosol', ['history','histogram','optics'])]:
        for key in keys:
            a, b = (np.asarray(r[group][key]) for r in results)
            np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-8)
            print(key, 'max abs difference per column', abs(a-b).max(axis=0))


def measure(adapter):
    import afterpulse
    import particle_gpu

    scheduler = capacity.Scheduler(tempfile.gettempdir())
    need = dict(kind='processing', limits=[], ram=400*capacity.MiB,
                disk=8*capacity.MiB, vram=particle_gpu.RESERVE)
    _, ticket = scheduler.check(need, hold=True)
    gpu = None
    try:
        gpu = particle_gpu.GPU(adapter, 125, extended=True)
        cfg = controls()
        for n in (5, 80):
            heat = np.random.default_rng(42).random((100, n))
            for card in (None, gpu):
                dt = []
                for _ in range(6):
                    start = perf_counter()
                    signal = afterpulse.acoustic(cfg['acoustic'], np.linspace(0, 1e-9, 101),
                                                 np.full(n, 1e-6), heat, card, ignore)
                    dt.append(1000*(perf_counter()-start))
                print(n, 'depths, ms', 'GPU' if card else 'CPU', np.median(dt[1:]), signal['integral_error'])
        for card in (None, gpu):
            dt = []
            for _ in range(11):
                start = perf_counter()
                afterpulse.coating(cfg['aerosol'], np.linspace(1, 30, 128)*1e-9,
                                   np.full(128, 1/128), 20e-9, card)
                dt.append(1000*(perf_counter()-start))
            print('optics, ms', 'GPU' if card else 'CPU', np.median(dt[1:]))
    finally:
        if gpu is not None:
            gpu.close()
        scheduler.release(ticket)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', type=int, required=True)
    parser.add_argument('--timing', action='store_true')
    args = parser.parse_args()
    run(args.adapter)
    if args.timing:
        measure(args.adapter)
