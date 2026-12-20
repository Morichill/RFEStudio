"""Reproduce the README periodic Meep mesh study, or use a saved coupled experiment."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import capacity
import grains
from tests.test_afterpulse import controls


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells', type=int, nargs='+', default=[4,6,8],
                        help='transverse cells per period, 4 to 48')
    parser.add_argument('--file', type=Path, help='saved 3D study JSON with reconstructed spheres')
    args = parser.parse_args()
    if not 1 <= len(args.cells) <= 12 or not all(4 <= n <= 48 for n in args.cells):
        parser.error('Choose up to 12 meshes of 4 to 48 cells.')
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    need = dict(kind='processing', ram=1024*capacity.MiB, disk=16*capacity.MiB, vram=0, limits=[])
    _, ticket = scheduler.check(need,hold=True)
    try:
        if args.file:
            if args.file.stat().st_size > 32*capacity.MiB:
                parser.error('Maximum JSON file size is 32 MiB.')
            d = json.loads(args.file.read_text(encoding='utf-8-sig'))
            cfg = d['options']['coupled']
            import afterpulse
            afterpulse.validate(cfg)
            grains.validate(cfg)
            opt = cfg['aerosol']
            pitch, wave = cfg['grains']['pitch'], cfg['grains']['wave']
            spheres = np.asarray(d['result']['grains']['spheres'],dtype=float)
            if (spheres.ndim != 2 or spheres.shape[1] != 4 or not 1 <= len(spheres) <= 256 or
                    not np.isfinite(spheres).all() or np.any(spheres[:,3] <= 0) or
                    np.any(spheres[:,3] > pitch/2) or np.any(spheres[:,2] < spheres[:,3]) or
                    np.any(abs(spheres[:,:2]) > pitch/2)):
                parser.error('Invalid periodic patch.')
            spheres = spheres.tolist()
        else:
            opt = controls()['aerosol']
            pitch, wave = 8., 400.
            spheres, _ = grains.patch(np.array([2.084657658398501]),np.array([5e18/pitch**2]),pitch)
        for n in args.cells:
            if not .25 <= pitch/n <= 30:
                parser.error('Requested grid step outside 0.25 to 30 nm.')
            row, warnings = grains.fdtd(spheres,opt,dict(pitch=pitch,wave=wave,dx=pitch/n),lambda *_: None)
            print(json.dumps(dict(cells_per_period=n, result=row, warnings=warnings),ensure_ascii=False),flush=True)
    finally:
        scheduler.release(ticket)


if __name__ == '__main__':
    run()
