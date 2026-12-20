"""Resident OpenCL matrix across four RHS, AMR motion and different screening lengths."""
from pathlib import Path
import argparse,sys,tempfile
from time import perf_counter
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import capacity,particle_gpu,populations
from tests.test_angular import tree


def run(adapter):
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    need = dict(kind='processing',limits=[],ram=320<<20,disk=16<<20,vram=particle_gpu.RESERVE)
    _,token = scheduler.check(need,hold=True)
    card = None
    try:
        card = particle_gpu.GPU(adapter,125,extended=True,spatial=True,angular=True)
        rng = np.random.default_rng(17)
        for side in (5,13):
            g = tree(side)
            for offset in (0,1):
                g.build(np.arange(g.parents)%29==offset)
                for length in (1.,1000.):
                    samples = [[],[]]
                    for j in range(7):
                        x = rng.normal(size=(g.n,4))
                        values = [None,None]
                        for dev in ((0,1) if j%2 else (1,0)):
                            start = perf_counter()
                            values[dev] = populations.potentials(g,x,length,card if dev else None)
                            if j:
                                samples[dev].append((perf_counter()-start)*1e3)
                        error = np.linalg.norm(values[0]-values[1])/np.linalg.norm(values[0])
                        assert error < 1.e-8,error
                        if not j:
                            owner = card.owners['poisson']()
                            assert owner is g.field_cache[2]
                        else:
                            assert owner is card.owners['poisson']()
                    print(g.n,offset,length,'nm CPU/GPU ms',np.median(samples,axis=1),'relative error',error)
    finally:
        if card is not None:
            card.close()
        scheduler.release(token)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter',type=int,required=True)
    run(parser.parse_args().adapter)
