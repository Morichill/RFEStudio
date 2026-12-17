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
    np.testing.assert_allclose(result[key], reference, rtol=1e-6, atol=1e-8)
    print(f'{name}: {len(reference)} matching rows')
    if name in ('crater', 'surface'):
        print('depth (nm), base mesh:', result['crater_nm'])
        options['laser']['mesh'] = 2
        fine = studies.run(record['kind'], spec, options, lambda *_: None)
        print('depth (nm), refined mesh:', fine['crater_nm'])
        for warning in fine['warnings']:
            print(warning)


if __name__ == '__main__':
    reproduce('convergence', 'curves')
    reproduce('crater', 'profile')
    reproduce('surface', 'profile')
