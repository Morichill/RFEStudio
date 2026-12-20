"""Full AMR CPU/OpenCL comparison and paired parcel/transport timings."""
from pathlib import Path
import argparse
import sys
from time import perf_counter
import tempfile

import numpy as np
from scipy.constants import atomic_mass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import capacity
import processing
import afterpulse
import nanoflow
from particle_gpu import GPU
from tests.test_nanoflow import experiment, ignore, tree


def compare(adapter):
    spec, opt = experiment()
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    c = opt['coupled']
    c.update(adapter=adapter, device='GPU')
    need = capacity.estimate('processing', dict(project=spec, options=opt))
    _, token = scheduler.check(need, hold=True)
    card = None
    try:
        results = []
        for device in ('CPU', 'GPU'):
            spec, opt = experiment()
            opt['coupled'].update(adapter=adapter, device=device)
            start = perf_counter()
            result = processing.solve(spec,opt,ignore)
            print(result['device'], perf_counter()-start, result['cloud']['history'][-1])
            results.append(result)
        for group, keys in [('wave3d',['wave','peak']), ('cloud',['surface','history','leaves']),
                            ('grains',['spheres','mie']), ('aerosol',['history','optics'])]:
            for key in keys:
                a,b = (np.asarray(item[group][key]) for item in results)
                print(key, 'max abs difference',np.max(abs(a-b)))
                np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
        card = GPU(adapter,125,extended=True,spatial=True,angular=True)
        for steps in (256,512,1024):
            parcel = dict(c['aerosol'],steps=steps)
            def growth(device):
                return afterpulse.aerosol(parcel,1e-14,1e-10,28*atomic_mass,2000.,2400.,3e6,300.,device,ignore)
            a,b = growth(None), growth(card)
            for key in ('history','histogram','optics'):
                np.testing.assert_allclose(a[key],b[key],rtol=1e-7,atol=1e-9)
            measure('growth and coating '+str(steps),card,growth)
        params = [1.e-11,28*atomic_mass,2000.,2400.,3e6,.5,.5,1.8e-5,1.,1.,500.,0.,-1e4,.2]
        for side in (5, 10, 16):
            g = tree(side)
            rng = np.random.default_rng(42)
            data = np.ones((g.n,11))
            data[:,:8] = np.column_stack((g.volume,rng.uniform(1e-18,1e-15,g.n),rng.uniform(500,5000,g.n),
                                        np.full(g.n,1e20),np.full(g.n,8000.),np.full(g.n,1e-17),
                                        np.full(g.n,1e4),np.zeros(g.n)))
            def coefficients(device):
                if device:
                    return device.nano(g,data,params,20.)
                y = nanoflow.rates(data,params)
                return y[:,[0,1,2,8]], nanoflow.face_rates(np.column_stack((y[:,3:8],*g.width)),g.links,20.)
            for a,b in zip(coefficients(None),coefficients(card)):
                np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-28)
            measure('growth and flux '+str(g.n),card,coefficients)
            dust = rng.normal(size=(g.n,3))*1e-15
            gas_mass = 1.15*data[:,1]
            field = np.broadcast_to(params[10:13],dust.shape)
            def coupled(device):
                if device:
                    return device.nano(g,data,params,20.,dust,gas_mass)
                y = nanoflow.rates(data,params)
                dm = y[:,0]
                m = data[:,5]+dm
                response = nanoflow.exchange(dust,dm,m,y[:,1],y[:,2],data[:,8:11],field,
                                             gas_mass-dm,params[0],params[2],params[7],params[-1])
                faces = np.column_stack((response[:,:3]/m[:,None],y[:,6:8],*g.width))
                return y[:,[0,1,2,8]], nanoflow.face_rates(faces,g.links,20.), response
            for a,b in zip(coupled(None),coupled(card)):
                np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-28)
            measure('growth, feedback and flux '+str(g.n),card,coupled)
    finally:
        if card is not None:
            card.close()
        scheduler.release(token)


def measure(label,card,fn):
    elapsed = [[],[]]
    for i in range(10):
        for j in ((0,1) if i%2 else (1,0)):
            start = perf_counter()
            fn(card if j else None)
            elapsed[j].append(1000*(perf_counter()-start))
    print(label,'CPU, GPU median ms',np.median(elapsed,axis=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter',type=int,required=True)
    compare(parser.parse_args().adapter)
