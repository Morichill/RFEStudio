"""AMR-to-Maxwell coupling against a longitudinal cold plasma oscillation."""
from pathlib import Path
from types import SimpleNamespace
import sys,tempfile
import numpy as np
from scipy.constants import epsilon_0,m_e,e
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from maxwell import Maxwell
from octree import Octree
import capacity


def error(n):
    length = 10.e-6
    g = Octree((n,)*3,(length/n,)*3,dict(parents=n**3,threshold=.1),4)
    # Slab, so that averaging never introduces transverse variations.
    i = np.indices(g.shape)[2]
    g.build(((i>=n//4)&(i<3*n//4)).ravel())
    x = (g.cells[:,0]+g.cells[:,3]/2)/(n*g.factor)
    omega = 1.e15*np.sqrt(1+.5*np.sin(2*np.pi*x))
    gas = SimpleNamespace(grid=g,ne=omega**2*(epsilon_0*m_e/e**2),gpu=None,
                          cfg=dict(collision_Hz=0.),ee=np.zeros(g.n),area=g.area,state=lambda:None)
    zeros = np.zeros((g.n,3))
    dust = SimpleNamespace(pop=SimpleNamespace(s=dict(em_steps=16)),dust=zeros,mom=zeros,progress=None)
    solver = Maxwell(g.shape,g.spacing,0.)
    solver.state[:,0] = 1.
    solver.restart()
    dt = 1.e-15
    E,B = solver.advance(gas,dust,zeros,dt)
    assert solver.phase<.5 and np.abs(B).max()<1.e-20
    exact = np.cos(omega*dt)
    return g.n,np.sqrt(g.volume@((E[:,0]-exact)**2)/(g.volume@(exact**2)))


if __name__=='__main__':
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    _,token = scheduler.check(dict(kind='processing',limits=[],ram=480<<20,disk=16<<20,vram=0),hold=True)
    try:
        print('base,leaves,relative_L2,order')
        previous = None
        for n in (4,8,16,32):
            leaves,value = error(n)
            print(n,leaves,value,np.log2(previous/value) if previous else '',sep=',',flush=True)
            if previous:
                assert value<previous
            previous = value
    finally:
        scheduler.release(token)
