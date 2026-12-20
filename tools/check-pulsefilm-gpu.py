"""Three coupled shots plus isolated warmed FP64 tests for 3D waves and spectra."""
from pathlib import Path
import argparse
import sys
import tempfile
from time import perf_counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from tests.test_pulsefilm import train,ignore
import capacity
import processing
import pulsefilm
import solidwave
import particle_gpu


def run(adapter):
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    spec,opt = train(3)
    c = opt['coupled']
    c['volume']['spatial']['angular']['depth'] = 2
    c.update(device='GPU',adapter=adapter)
    c['series']['powers'] = [1.,1.,.001]
    need = capacity.estimate('processing',dict(project=spec,options=opt))
    _,token = scheduler.check(need,hold=True)
    card = None
    try:
        results = []
        for dev in ('CPU','GPU'):
            c['device'] = dev
            start = perf_counter()
            r = processing.solve(spec,opt,ignore)
            print(r['device'],perf_counter()-start)
            results.append(r)
            for row in r['series']['rows']:
                print(*row)
        for mode,key in [('series','spectra'),('series','rows'),('series','maps'),
                         ('wave3d','wave'),('wave3d','transverse'),('wave3d','peak')]:
            a,b = [np.asarray(r[mode][key]) for r in results]
            np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
            print(mode,key,'max absolute difference',np.max(abs(a-b)))
        card = particle_gpu.GPU(adapter,4096,extended=True,spatial=True,angular=True)
        rng = np.random.default_rng(8)
        sections = rng.random((1024,8,3))*[1e-17,1e3,0.]
        def screen(gpu):
            return pulsefilm.optics(c['aerosol'],sections,4e-12,2000.,np.arange(400,720,10),gpu)
        c['side'] = 16
        heat = rng.random((10,16,16,16))*1e-12
        def wave(gpu):
            return np.asarray(solidwave.solve(c,np.linspace(0,1e-9,11),heat,np.full(16,2000.),
                np.full(16,2e-6),np.arange(16)//8,2e-6,ignore,gpu)['wave'])
        for fn in [screen,wave]:
            np.testing.assert_allclose(fn(None),fn(card),rtol=1e-7,atol=1e-7)
            timings = [[],[]]
            for i in range(6):
                for j in ((0,1) if i%2 else (1,0)):
                    start = perf_counter()
                    fn(card if j else None)
                    timings[j].append(1000*(perf_counter()-start))
            print(fn.__name__,'CPU/GPU median ms',np.median(timings,axis=1))
    finally:
        if card is not None:
            card.close()
        scheduler.release(token)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter',type=int,required=True)
    run(parser.parse_args().adapter)
