"""Conservative spectral remapping, imported widths and PIC birth spectra."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.constants import e,k,m_e
from tests.test_feedback import grid,plasma,case,state,validate,momentum
from redistribution import Spectrum,UNIT
from spectral_window import redistribute,update_stark
from local_lines import gas_fields


def convergence(steps):
    # Only the neighbour absorbs, the source has no tagged atoms.
    g = grid(3)
    spec = Spectrum(dict(gas_widths=[1.],gas_prd=1.,gas_memory_ns=5.,gas_nodes=9),
                    [(0,0,1,10000*UNIT,0.,0.,1.e8)])
    src = np.zeros((g.n,1))
    src[13] = 1./steps
    opacity = np.zeros_like(src)
    opacity[14] = 1.e7
    total = 0.
    for _ in range(steps):
        rec,_,_ = spec.solve(g,src,opacity,None,None,upper=np.ones_like(src),dt=5.e-9/steps)
        total += rec.sum()
    # With a constant rate Q, H(t) = Q/lambda * (1-exp(-lambda*t)).
    exact = -np.expm1(-1.5)/1.5
    return spec.previous.sum()/total,exact


def settings(**opts):
    return dict(case(),gas_auto=True,gas_local=True,gas_opacity=[1.e-18]*4,**opts)


class SpectralWindow(unittest.TestCase):
    def test_time_refinement(self):
        errors = [abs(a-b) for a,b in map(convergence,(4,8,16))]
        for coarse,fine in zip(errors,errors[1:]):
            self.assertTrue(1.95<coarse/fine<2.2)

    def test_angular_moments(self):
        h = np.arange(3*2*6*17,dtype=float).reshape(3,2,6,17)
        ratio = np.array([.18,1.])
        r = redistribute(h,ratio)
        self.assertGreaterEqual(r.min(),0.)
        np.testing.assert_allclose(h.sum(-1),r.sum(-1))
        x = np.arange(-8,9)
        np.testing.assert_allclose((h*x).sum(-1)*ratio[:,None],(r*x).sum(-1))
        np.testing.assert_array_equal(h[:,1],r[:,1])

    def test_growing_window(self):
        g = grid(3)
        f = plasma(g,**settings(gas_adaptive=True,gas_prd=.6,gas_angle=.3,gas_memory_ns=1.)).fluids
        spec = f.spectrum
        src = np.ones((g.n,4))
        fields = gas_fields(f)
        spec.solve(g,src,src*1.e6,None,None,upper=src*100,fields=fields)
        energy = (spec.escaped*spec.bands[:,0]).sum()
        count = spec.previous.copy()
        initial = spec.scale.copy()
        fields[:,1] *= 9
        spec.solve(g,src*0,src*0,None,None,upper=src*100,fields=fields)
        self.assertGreater(spec.scale[0],initial[0]*2)
        self.assertEqual(spec.expansions.tolist(),[1,1,0,0])
        np.testing.assert_allclose(spec.previous,count)
        np.testing.assert_allclose((spec.escaped*spec.bands[:,0]).sum(),energy)
        np.testing.assert_allclose(spec.params[:,6],spec.scale)

    def test_stark(self):
        s = settings(gas_stark=[[1,1.e16,12500,5000,.1],[1,1.e16,12500,15000,.3]])
        validate(s,{})
        spec = plasma(grid(3),**s).fluids.spectrum
        p = SimpleNamespace(electrons=np.ones(2),ke=3*k*10000)
        update_stark(spec,p)
        self.assertAlmostEqual(spec.params[0,5]*1.e22,.2*5.e7/12500**2)
        spec.te = 4000.
        update_stark(spec,p)
        self.assertEqual(spec.clamped.tolist(),[1,0,0,0])
        self.assertAlmostEqual(spec.params[0,5]*1.e22,.1*5.e7/12500**2)

    def test_photogroups(self):
        g = grid(3)
        s = dict(case(),ions=True,gas_feedback=True,gas_cascade=[[2,8000,.3],[2,12000,.4]],
                 gas_photo=[[1.e-17,0.],[1.e-17,0.]],gas_photo_edges=[1.75])
        s['neutral_gases'][1][3] = 5.
        validate(s,{})
        p = plasma(g,**s)
        f = p.fluids
        f.advance(1.e-15,None)
        before = momentum(p)
        energy = p.ke+p.ki
        f.pool(1)[0,11] = 100.
        f.finish(state())
        bins = f.photo_hist[0]
        self.assertTrue(np.all(bins[:,0]>0))
        np.testing.assert_allclose(bins[:,0],f.photo_counts[::-1,0])
        a = p.data[p.n:]
        kinetic = .5*m_e*np.sum(a[:,3:6]**2,axis=1)
        np.testing.assert_allclose((kinetic*a[:,15]).sum(),bins[:,1].sum())
        np.testing.assert_allclose(momentum(p),before,atol=1.e-31)
        self.assertAlmostEqual((p.ke+p.ki-energy)/e,f.photo_excess.sum()/e)

    def test_validation(self):
        row = [1,1.e16,12500.,5000.,.2]
        for opt in (dict(gas_stark=[row,row]),dict(gas_stark=[row],gas_broadening=[[0,.1]]*4),
                    dict(gas_stark=[[1,1.e16,5000,5000,.2]]),dict(gas_photo_edges=[1.,.5]),
                    dict(gas_adaptive=1),dict(gas_te_K=-1.)):
            with self.assertRaises(ValueError):
                validate(settings(**opt),{})
