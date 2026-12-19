"""Measure host OpenCL traffic and full solver time with the same project across builds."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=int, required=True)
    parser.add_argument('--app', type=Path, default=ROOT/'app', help='Trusted source or installed app directory')
    parser.add_argument('--compare', type=Path, help='Alternate a trusted old app directory with --app')
    parser.add_argument('--once', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('positive repeat count required')
    if args.compare:
        # Separate Python processes avoid sharing module state between revisions.
        elapsed = {'before': [], 'after': []}
        builds = [('before', args.compare), ('after', args.app)]
        for i in range(args.repeat+1):
            for name, folder in (builds if i % 2 else builds[::-1]):
                output = subprocess.check_output([sys.executable, '-X', 'utf8', '-B', __file__,
                                                  '--adapter', str(args.adapter), '--app', str(folder),
                                                  '--once'], encoding='utf8')
                line = next(line for line in output.splitlines() if line.startswith('sample '))
                print(i or 'warmup', name, line, flush=True)
                if i:
                    elapsed[name].append(float(line.split()[1]))
        for name, values in elapsed.items():
            print(name, 'median seconds', statistics.median(values))
        return
    sys.path.insert(0, str(args.app.resolve()))
    import capacity
    import tempfile
    import optics
    import particle_gpu
    import processing
    import numpy as np
    record = json.loads((ROOT/'media/quantum-inputs.json').read_text(encoding='utf8'))
    options = record['options']
    options['coupled'].update(device='GPU', adapter=args.adapter)
    spec, _ = optics.spec(dict(record['project'], wavelengths=[options['laser']['wavelength']]), {})
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    need = capacity.estimate('processing', dict(project=spec, options=options))
    library = particle_gpu.library
    counts = {}

    def instrument():
        cl = library()
        def wrap(name, fn):
            def transfer(queue, buf, blocking, offset, size, *rest):
                counts[name] += size
                counts[name+'_calls'] += 1
                counts['blocking'] += int(blocking)
                return fn(queue, buf, blocking, offset, size, *rest)
            return transfer
        for name in ('Read', 'Write'):
            attr = 'clEnqueue'+name+'Buffer'
            setattr(cl, attr, wrap(name, getattr(cl, attr)))
        return cl

    times = []
    reference = np.loadtxt(ROOT/'media/quantum-reactions.csv', delimiter=';', skiprows=1)
    particle_gpu.library = instrument
    try:
        for i in ([1] if args.once else range(args.repeat+1)):
            counts.update(Read=0, Write=0, Read_calls=0, Write_calls=0, blocking=0)
            _, token = scheduler.check(need, hold=True)
            try:
                start = time.perf_counter()
                result = processing.solve(spec, options, lambda *_: None)
                dt = time.perf_counter()-start
            finally:
                scheduler.release(token)
            history = result['plasma']['kinetic']['excitation']['continuum']['quantum']['history']
            np.testing.assert_allclose(history, reference, rtol=1e-8, atol=1e-12)
            assert result['energy_error'] < 1e-9 and counts['Read'] and counts['Write']
            if i:
                times.append(dt)
            print('sample' if args.once else i or 'warmup', round(dt, 3), result['device'], result['steps'], counts, flush=True)
    finally:
        particle_gpu.library = library
    print('median seconds', round(statistics.median(times), 3))


if __name__ == '__main__':
    main()
