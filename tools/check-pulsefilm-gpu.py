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
import populations
from tests.test_angular import tree
import solidwave
import particle_gpu


def run(adapter):
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    spec,opt = train(3)
    c = opt['coupled']
    c['volume']['spatial']['angular']['depth'] = 2
    c.update(device='GPU',adapter=adapter)
    c['series'].update(powers=[1.,1.,.001],continue_plume=True,gap_ns=.05,feedback=True)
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
            for rec in r['series']['records']:
                print({k:v for k,v in rec.items() if k.endswith(('_pg','_J','_Ns','_error'))})
        for mode,key in [('series','spectra'),('series','rows'),('series','maps'),
                         ('wave3d','wave'),('wave3d','transverse'),('wave3d','peak')]:
            a,b = [np.asarray(r[mode][key]) for r in results]
            np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
            print(mode,key,'max absolute difference',np.max(abs(a-b)))
        for a,b in zip(*(r['series']['records'] for r in results)):
            for key in ('in_gas_pg','out_gas_pg','out_dust_pg','drag_heat_J','drag_impulse_Ns','peak_field'):
                np.testing.assert_allclose(a[key],b[key],rtol=1e-6,atol=1e-28)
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
        g = tree(13)
        g.build(np.arange(g.n)%29==0)
        charge = rng.normal(size=g.n)*1e-17
        def field(gpu):
            # Benchmark the alternate GPU gradient path, not enabled in production.
            if gpu is None:
                return populations.solve_field(g,charge,1000.)
            from grid_ops import gather
            _,_,matrix,pre,grad = g.field_cache
            scale = np.max(np.abs(charge))
            phi,info = populations.cg(matrix,charge/scale,M=pre,rtol=1e-10,atol=0.,maxiter=1000)
            assert not info
            return gather(grad,(phi*(scale/populations.epsilon_0))[:,None],gpu).reshape(-1,3)
        for fn in [screen,wave,field]:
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
