"""Compare local CR energy-controlled substeps against uniform refinement."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from tests.test_anisotropy import ensemble
from electron_spectra import sample
from electron_cr import advance


def experiment(interval,steps,eta):
    # Synthetic cross sections, a nonthermal cloud and a closed homogeneous leaf.
    v = np.array([[.2,0,0],[.6,0,0],[0.,.9,0.],[-1.8,0,.2],[0.,-1.,-.3]])*1.e6
    w = np.array([3.,1.,2.,1.,2.])
    p,_ = ensemble(v,w)
    p.s.update(gas_cr_fraction=eta,gas_cr_selective=True,gas_eedf_cr=True)
    f = p.fluids
    f.progress = None
    for _ in range(steps):
        f.eedf_counts.fill(0.)
        extra = {}
        mom,_ = sample(p,(),extra)
        advance(f,mom,extra,interval/steps)
    T = sample(p,())[0][0,4]
    return T,f.cr_steps,f.cr_retries,f.cr_limited


if __name__=='__main__':
    interval = 1.e-12
    ref = experiment(interval,256,0)[0]
    print('uniform steps | fraction | T [K] | absolute error [K] | passes | retries | limits')
    for steps,eta in [(1,0),(1,.25),(1,.125),(1,.0625),(32,0),(128,0),(256,0)]:
        T,n,retries,limits = experiment(interval,steps,eta)
        print(steps,eta,T,abs(T-ref),n,retries,limits)
