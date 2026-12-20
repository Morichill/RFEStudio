"""Small independent convergence and channel partition checks. Run with bundled Python."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from tests.test_feedback import grid,plasma,case,state
from local_lines import gas_fields


def refinement():
    from tests.test_spectral_window import convergence
    previous = None
    print('steps, dt_ns, memory, exact, absolute_error, order')
    for steps in (4,8,16,32,64):
        value,exact = convergence(steps)
        error = abs(value-exact)
        order = np.log2(previous/error) if previous else None
        print(steps,5/steps,value,exact,error,order)
        if previous and not .95<order<1.1:
            raise AssertionError(order)
        previous = error


def profiles():
    g = grid(3)
    values = []
    for nodes in (9,17,33):
        s = dict(case(),gas_auto=True,gas_local=True,gas_nodes=nodes,
                 gas_broadening=[[2.e-19,.001]]*4,gas_opacity=[1.e-18]*4)
        f = plasma(g,**s).fluids
        f.advance(1.e-15,None)
        src = np.zeros((g.n,4))
        src[13,0] = 1.
        opacity = np.zeros_like(src)
        opacity[:,0] = 1.e6
        received,_,_ = f.spectrum.solve(g,src,opacity,None,None,fields=gas_fields(f))
        values.append(received.sum())
        print(nodes,'nodes, absorbed fraction',values[-1])
    if not abs(values[2]-values[1]) < abs(values[1]-values[0]) < .001:
        raise AssertionError(values)


def partition():
    g = grid(3)
    for tau in (.001,1.,20.):
        # Gas 1 starts with 75% on the ground level. Each channel has
        # half the optical depth across a homogeneous 3 micrometre box.
        sigma = tau/(3.e-6*1.e23*.75*2)
        s = dict(case(),ions=True,gas_feedback=True,gas_cascade=[[2,12000,.7]],
                 gas_photo=[[sigma,0.]],gas_continuum=[[.75*sigma,0.]])
        s['neutral_gases'][1][3] = 5.
        f = plasma(g,**s).fluids
        f.advance(1.e-15,None)
        f.pool(1)[:,11] = 1.
        f.finish(state())
        ratio = np.array([f.continuum,f.photo_energy.sum(),f.continuum_heat.sum()])/f.continuum_emitted.sum()
        escaped = -np.expm1(-tau)/tau
        print('tau',tau,'escaped, ionizing, thermal',ratio)
        np.testing.assert_allclose(ratio,[escaped,(1-escaped)/2,(1-escaped)/2],rtol=1.e-5)


if __name__=='__main__':
    refinement()
    profiles()
    partition()
