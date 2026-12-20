"""Check coherent Maxwell–Drude on CPU and OpenCL, including an isolated benchmark."""
from pathlib import Path
import argparse,sys,tempfile
import numpy as np
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from tests.test_pulsefilm import train,ignore
import capacity,processing


def compare_fields(adapter):
    from particle_gpu import GPU
    from maxwell import Maxwell
    card = GPU(adapter,125,extended=True,spatial=True,angular=True)
    try:
        for side in (5,12):
            m = Maxwell((side,)*3,(2e-6,)*3,1000.)
            start_state = m.state.copy()
            ne = np.linspace(1e18,1e23,side**3)
            current = np.zeros_like(m.j)
            times = [[],[]]
            for j in range(7):
                values = [None,None]
                for dev in ((0,1) if j%2 else (1,0)):
                    m.state[:] = start_state
                    m.restart()
                    t = perf_counter()
                    m.step(ne,current,1.e12,1.e-14,16,card if dev else None)
                    if j:
                        times[dev].append((perf_counter()-t)*1000)
                    values[dev] = m.state[:,:9].copy()
                np.testing.assert_allclose(*values,rtol=1.e-8,atol=1.e-9)
            print('16 Maxwell substeps',side**3,'cells CPU/GPU ms',np.median(times,axis=1))
    finally:
        card.close()


def run(adapter):
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    spec,opt = train()
    c = opt['coupled']
    c.update(device='GPU',adapter=adapter)
    for burst in (True,False):
        c['series'].update(burst=burst,period_ns=.05,continue_plume=True,gap_ns=.05,
                           separate=True,feedback=True,em=True,maxwell=True,probe_Vm=1.e3,em_steps=2,coherent=burst,phase_deg=[0.,60.],polar_deg=[0.,20.],gpu_field=False,backheat=True,recycle=True)
        c['device'] = 'GPU'
        need = capacity.estimate('processing',dict(project=spec,options=opt))
        _,token = scheduler.check(need,hold=True)
        try:
            if burst:
                compare_fields(adapter)
            results = []
            for dev in ('CPU','GPU'):
                c['device'] = dev
                start = perf_counter()
                result = processing.solve(spec,opt,ignore)
                results.append(result['series'])
                print(burst,result['device'],perf_counter()-start)
                for r in results[-1]['records']:
                    print(r["maxwell"]["error"],r["maxwell"]["heat_J"],r["interference_uJ"])
                    print({k:r[k] for k in ('recycled_pg','peak_field','peak_B_T','backheat_pJ','energy_error','mass_error')})
            for a,b in zip(*(r['records'] for r in results)):
                for key in ('fields','history'):
                    ref = np.asarray(a['maxwell'][key])
                    diff = np.linalg.norm(ref-np.asarray(b['maxwell'][key]))/np.linalg.norm(ref)
                    print(key,'relative L2 difference',diff)
                    assert diff<1.e-6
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
