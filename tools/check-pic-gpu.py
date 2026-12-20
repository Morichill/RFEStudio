"""Compare the old host pusher with resident PIC in the same GPU context."""
import argparse,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from scipy.constants import c,epsilon_0
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from leaf_wave import LeafWave,SPLIT
from electron_pic import Electrons
from kinetic_pic import Kinetic
from kinetic_gpu import advance
from tests.test_leaf_wave import grid,short_case
from particle_gpu import GPU,pic_buffers
import capacity


def run(adapter):
    spec,options = short_case()
    cfg = options['coupled']
    cfg.update(side=11,device='GPU',adapter=adapter)
    cfg['volume']['nz'] = 11
    opt = cfg['series']
    opt.update(ppc=16,probe_Vm=1.e3)
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    request = capacity.estimate('processing',dict(project=spec,options=options))
    _,token = scheduler.check(request,hold=True)
    try:
        card = GPU(adapter,121,True,True,True,pic_buffers(cfg))
        try:
            measure(card,opt)
        finally:
            card.close()
    finally:
        scheduler.release(token)


def measure(card,opt):
    g = grid(11)
    ne = np.full(g.n,1.e19)
    cloud = SimpleNamespace(opt=dict(Ex=0.,Ey=0.,Ez=0.,Bz=0.),progress=None)
    old,new = LeafWave(g,opt),LeafWave(g,opt)
    old.pic = Electrons(g,ne,np.full(g.n,300.),16)
    new.pic = Kinetic(g,ne,opt)
    zero = np.zeros((g.n,3))
    h = .8*old.faces.dt
    times = [[],[]]
    for iteration in range(6):
        for mode in ([0,1] if iteration%2 else [1,0]):
            start = perf_counter()
            if mode:
                advance(new,card,cloud,h,32,zero)
            else:
                for _ in range(32):
                    field = old.u.sum(axis=1)
                    J = old.pic.push(g,field[:,:3],field[:,3:]/c,h)
                    du = (-.5*h/epsilon_0)*J[:,None,:]*SPLIT[:,:3]
                    old.u[:,:,:3] += du
                    old.u = old.faces.propagate(old.u,h,1,card)
                    old.u[:,:,:3] += du
            if iteration:
                times[mode].append((perf_counter()-start)*1000)
        err = np.linalg.norm(old.u-new.u)/np.linalg.norm(old.u)
        assert err<1.e-8,err
        np.testing.assert_allclose(old.pic.charge,new.pic.charge,atol=1.e-29,rtol=1.e-9)
    print(card.name,g.n,'leaves',new.pic.n,'electrons, relative field error',err)
    print('32 steps, median ms host PIC / resident PIC',np.median(times,axis=1))
    print('field and diagnostics bytes, excluding fixed parameters and first upload',
          32*2*old.u.nbytes,2*new.u.nbytes+g.n*(3+32+33)*8+new.pic.current.nbytes)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter',type=int,required=True)
    run(parser.parse_args().adapter)
