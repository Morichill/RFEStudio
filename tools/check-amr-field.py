"""Manufactured Dirichlet solution on nested meshes with a refined central cube."""
import sys,tempfile
from pathlib import Path
import numpy as np
from scipy.constants import epsilon_0
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from octree import Octree
from populations import solve_field
import capacity


def field_error(n):
    size = 1e-5
    g = Octree((n,)*3,(size/n,)*3,dict(parents=n**3,threshold=.1),4)
    mid = np.indices(g.shape)
    g.build(np.all((mid>=n//4)&(mid<3*n//4),axis=0).ravel())
    k = np.pi/size
    pos = (g.cells[:,:3]+g.cells[:,3:]/2)*g.spacing/g.factor
    exact = np.prod(np.sin(k*pos),axis=1)
    field = -k*exact[:,None]/np.tan(k*pos)
    charge = epsilon_0*(3*k*k+1/size**2)*exact*g.volume
    computed = solve_field(g,charge,size*1e9)
    norm = lambda x: np.sqrt((g.volume[:,None]*x**2).sum())
    return g.n,norm(computed-field)/norm(field)


if __name__=='__main__':
    scheduler = capacity.Scheduler(tempfile.gettempdir())
    _,token = scheduler.check(dict(kind='processing',limits=[],ram=480<<20,disk=16<<20,vram=0),hold=True)
    try:
        print('base,leaves,relative_L2,order')
        prev = None
        for n in (4,8,16,32):
            leaves,error = field_error(n)
            print(n,leaves,error,np.log2(prev/error) if prev else '',sep=',',flush=True)
            if prev is not None:
                assert error<prev
            prev = error
    finally:
        scheduler.release(token)
