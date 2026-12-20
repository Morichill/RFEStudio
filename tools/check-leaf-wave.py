"""Manufactured time refinement and optional OpenCL batch benchmark."""
from pathlib import Path
from time import perf_counter
import argparse,sys,tempfile
import numpy as np
from scipy.constants import c
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from leaf_wave import Faces,SPLIT,geometry
from octree import Octree
import capacity


def case(n):
    g = Octree((n,)*3,(1.e-6,)*3,dict(parents=64,threshold=.1),4)
    g.build(np.all(abs(np.indices(g.shape)-(n-1)/2)<1.6,axis=0).ravel())
    f = Faces(g,2)
    v = np.zeros((g.n,6))
    v[:,0] = v[:,4] = np.exp(-((geometry(g)[:,2]*1e6-n*.4)/1.2)**2)
    return f,v[:,None,:]*SPLIT,g.volume


def temporal():
    f,u,vol = case(6)
    t = f.dt*8
    ref = f.propagate(u,t/512,512).sum(axis=1)
    norm = lambda x: np.sqrt(vol@(x*x).sum(axis=1))
    previous = None
    for n in (8,16,32,64):
        err = norm(f.propagate(u,t/n,n).sum(axis=1)-ref)/norm(ref)
        print(n,t/n,err,np.log2(previous/err) if previous else '')
        if previous:
            assert err<previous*.31
        previous = err


def boundary(n,layers):
    g = Octree((n,)*3,(1.e-6,)*3,dict(parents=0,threshold=.1),4)
    f = Faces(g,layers)
    x,y,z = (geometry(g)*1e6-n/2).T
    r2 = x*x+y*y+z*z
    # Curl of a Gaussian potential, initially zero magnetic field.
    u = np.zeros((g.n,6))
    u[:,0] = -y*np.exp(-r2/3.)
    u[:,1] = x*np.exp(-r2/3.)
    v = u[:,None,:]*SPLIT
    trace = []
    for i in range(24):
        v = f.propagate(v,.12e-6/c,8)
        trace.append(v[r2<9].sum(axis=1))
    return np.array(trace)


def reflection():
    reference = boundary(30,0)
    for n,layers in ((14,0),(14,2),(14,4),(18,2),(22,4)):
        trace = boundary(n,layers)
        error = np.max(abs(trace[12:]-reference[12:]))/np.max(abs(reference))
        print(n,'layers',layers,'late deviation / peak',error)
        if n==14 and layers==0:
            baseline = error
        if n>14:
            assert error<baseline
            baseline = error


def coupled(adapter,kinetic=False):
    from tests.test_leaf_wave import short_case,ignore,processing
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    spec,opt = short_case()
    cfg = opt['coupled']
    if kinetic:
        cfg['series'].update(ions=True,mcc=True,ion_K=500.,ion_u=40.,neutral_m3=1.e26,
            elastic_m2=3.e-20,cx_m2=1.e-15,impact_m2=2.e-20,alpha_m3s=1.e-10,threshold_eV=5.,
            pic_K=2.e5,seed_ne=1.e23,gauss_steps=3,field_amr=True)
    cfg.update(device='GPU',adapter=adapter)
    _,token = scheduler.check(capacity.estimate('processing',dict(project=spec,options=opt)),hold=True)
    try:
        pair = []
        for device in ('CPU','GPU'):
            cfg['device'] = device
            t = perf_counter()
            m = processing.solve(spec,opt,ignore)['series']['records'][0]['maxwell']
            print(device,'seconds',perf_counter()-t,'particles',m['pic_count'],'continuity',m['continuity'],'events',m['events'],'Gauss',m['gauss_before'],m['gauss_after'])
            pair.append(m)
        for key in ('fields','history','kinetic_J','ion_J','pic_count','ion_count','crossings','cells','events'):
            a,b = [np.asarray(m[key]) for m in pair]
            np.testing.assert_allclose(a,b,atol=1.e-25 if key=='kinetic_J' else 1.e-10,rtol=1.e-7)
        diff = np.abs(np.subtract(pair[0]['fields'],pair[1]['fields']))
        print('max absolute E, B, J difference',*[diff[:,i:i+3].max() for i in (0,3,6)])
    finally:
        scheduler.release(token)


def benchmark(adapter):
    from particle_gpu import GPU
    card = GPU(adapter,125,extended=True,spatial=True,angular=True)
    try:
        f,u,_ = case(12)
        times = [[],[],[]]
        for i in range(5):
            for j in range(3):
                start = perf_counter()
                if j==0:
                    ref = f.propagate(u,f.dt,32)
                elif j==1:
                    out = u
                    for _ in range(32):
                        out = f.propagate(out,f.dt,1,card)
                else:
                    out = f.propagate(u,f.dt,32,card)
                if i:
                    times[j].append((perf_counter()-start)*1000)
                if j:
                    np.testing.assert_allclose(out,ref,rtol=1e-9,atol=1e-13)
        print(card.name,f.n,'leaves CPU / GPU separate / GPU batch ms',np.median(times,axis=1))
    finally:
        card.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter',type=int)
    parser.add_argument('--boundary',action='store_true')
    args = parser.parse_args()
    adapter = args.adapter
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    need = dict(kind='processing',limits=[],ram=512<<20,disk=16<<20,vram=0)
    if adapter is not None:
        from tests.test_pulsefilm import train
        spec,opt = train()
        opt['coupled'].update(device='GPU',adapter=adapter)
        need = capacity.estimate('processing',dict(project=spec,options=opt))
    _,token = scheduler.check(need,hold=True)
    try:
        temporal()
        if args.boundary:
            reflection()
        if adapter is not None:
            benchmark(adapter)
    finally:
        scheduler.release(token)
    if adapter is not None:
        coupled(adapter)
        coupled(adapter,True)
