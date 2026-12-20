"""Bi-Maxwellian verification with perfectly correlated groups of four PIC samples."""
from pathlib import Path
import sys
import numpy as np
from scipy.constants import k,m_e
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from tests.test_multifluid import grid,plasma,case
from electron_spectra import sample


def run():
    g = grid(3)
    p = plasma(g,**case(),gas_tensor=True,gas_local_te=True)
    p.magnetic_T = np.tile([0.,0.,1.],(g.n,1))
    density = 1.e20
    groups = 512
    samples = []
    for seed in range(128):
        rng = np.random.default_rng(seed)
        v = rng.normal(size=(groups,3))*np.sqrt(k*np.array([1.e4,1.e4,4.e4])/m_e)
        # Repetition leaves the empirical distribution unchanged.
        row = []
        for copies in (1,4):
            n = groups*copies
            p.data = np.zeros((n,16))
            p.data[:,3:6] = v.repeat(copies,axis=0)
            p.data[:,6] = 1.
            p.data[:,15] = density*g.volume[0]/n
            data = {}
            mom,_ = sample(p,(),data)
            row.append([mom[0,4],data['parallel_Pa'][0],data['perpendicular_Pa'][0],
                        data['temperature_se_K'][0]])
        samples.append(row)
    samples = np.asarray(samples)
    np.testing.assert_allclose(samples[:,0,:3],samples[:,1,:3],rtol=1.e-12)
    means = samples[:,1,:3].mean(0)
    se = samples[:,1,:3].std(0,ddof=1)/np.sqrt(len(samples))
    # Centering at the sample mean costs one degree of freedom.
    reference = (1-1/groups)*np.array([2.e4,density*k*4.e4,density*k*1.e4])
    assert np.all(abs(means-reference)<4*se)
    independent = np.sqrt(np.mean(samples[:,:,3]**2,axis=0)/len(samples))
    assert 1.99<independent[0]/independent[1]<2.01
    print('T [K], P_parallel and P_perp [Pa]',means)
    print('SE across runs',se)
    print('Independent-particle estimate of SE(T) [K], before and after repetition',independent)


if __name__=='__main__':
    run()
