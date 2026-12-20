"""Standing acoustic wave in a closed neutral gas, compared to linear acoustics."""
from pathlib import Path
from types import SimpleNamespace
import sys,tempfile
import numpy as np
from scipy.constants import atomic_mass,k
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from capacity import Scheduler
from multifluid import Fluids
from octree import Octree


def trial(n):
    length,mass,T,number = 1.e-3,4*atomic_mass,300.,1.e25
    amplitude,gamma = 1.e-6,5./3.
    g = Octree((1,1,n),(length/n,length,length),dict(parents=0,threshold=.1),1)
    rows = [[number,0.,0.,5.,0.,0.,0.,.1,0.,1.]]*2
    p = SimpleNamespace(grid=g,masses=np.array([mass,10*mass]),targets=rows,
                        s=dict(neutral_gases=rows),bath=np.zeros((n,20)))
    f = Fluids(p)
    q = f.q[0]
    x = np.pi*(np.arange(n)+.5)/n
    mode = np.cos(x)*np.sinc(.5/n)  # cell averages
    q[:,0] *= 1+amplitude*mode
    q[:,4] *= 1+gamma*amplitude*mode
    before = f.q[1].copy()
    sound = np.sqrt(gamma*k*T/mass)
    f.advance(length/sound,None)
    np.testing.assert_allclose(f.q[1],before,rtol=1.e-13,atol=1.e-16)
    numerical = (q[:,0]/(mass*number)-1)/amplitude
    return np.linalg.norm(numerical+mode)/np.linalg.norm(mode)


if __name__=='__main__':
    scheduler = Scheduler(tempfile.gettempdir())
    _,token = scheduler.check(dict(kind='processing',limits=[],ram=256<<20,disk=8<<20,vram=0),hold=True)
    try:
        previous = None
        for n in (32,64,128,256):
            error = trial(n)
            order = np.log2(previous/error) if previous else None
            print(n,'relative L2',error,'order',order)
            if previous and not .85<order<1.1:
                raise AssertionError('Expected first-order acoustic convergence')
            previous = error
    finally:
        scheduler.release(token)
