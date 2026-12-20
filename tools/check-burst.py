"""Exercise shared and separated pulses, multi-grain transport and OpenCL."""
from pathlib import Path
import argparse,sys,tempfile
import numpy as np
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from tests.test_pulsefilm import train,ignore
import capacity,processing


def run(adapter):
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    spec,opt = train()
    c = opt['coupled']
    c.update(device='GPU',adapter=adapter)
    for burst in (True,False):
        c['series'].update(burst=burst,period_ns=.05,continue_plume=True,gap_ns=.05,
                           separate=True,feedback=True,em=True,gpu_field=True,backheat=True,recycle=True)
        c['device'] = 'GPU'
        need = capacity.estimate('processing',dict(project=spec,options=opt))
        _,token = scheduler.check(need,hold=True)
        try:
            results = []
            for dev in ('CPU','GPU'):
                c['device'] = dev
                start = perf_counter()
                result = processing.solve(spec,opt,ignore)
                results.append(result['series'])
                print(burst,result['device'],perf_counter()-start)
                for r in results[-1]['records']:
                    print({k:r[k] for k in ('recycled_pg','peak_field','peak_B_T','backheat_pJ','energy_error','mass_error')})
            for a,b in zip(*(r['records'] for r in results)):
                for name in ('recycled_pg','peak_field','peak_B_T','backheat_pJ','velocity_m_s','timeline'):
                    np.testing.assert_allclose(a[name],b[name],rtol=1e-6,atol=1e-12)
            for key in ('rows','spectra','maps'):
                a,b = [np.asarray(s[key]) for s in results]
                np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
                print(key,np.max(abs(a-b)))
        finally:
            scheduler.release(token)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter',type=int,required=True)
    run(parser.parse_args().adapter)
