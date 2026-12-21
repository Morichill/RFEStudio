"""Step doubling, drift exchange and anisotropic electron scattering."""
import unittest
import numpy as np
from scipy.constants import m_e
from electron_cr import double_step,advance
from electron_spectra import sample
from kinetic_pic import angular
from tests.test_anisotropy import ensemble,settings,validate


class Control(unittest.TestCase):
    def test_error_order(self):
        def error(h):
            after,avg,events,err = double_step(np.array([[1.,0.]]),[(0,1)],np.array([[[h,0.]]]))
            self.assertAlmostEqual(after[0,0],(1+h/2)**-2)
            self.assertAlmostEqual(events[0,0,0],after[0,1])
            self.assertAlmostEqual(avg[0,0]*h,after[0,1])
            return err[0]
        self.assertAlmostEqual(error(.001)/error(.0005),4.,delta=.01)

    def test_angles(self):
        z = (np.arange(10000)+.5)/5000-1
        for g in [-.7,0.,.35]:
            d = angular(np.tile([0.,0.,1.],(len(z),1)),z,3*z,g)
            np.testing.assert_allclose(np.linalg.norm(d,axis=1),1.)
            self.assertAlmostEqual(d[:,2].mean(),g,places=6)
            self.assertAlmostEqual((d[:,2]**2).mean(),(1+2*g*g)/3,places=6)

    def test_drift(self):
        p,_ = ensemble([[2.e6,0,0],[-1.e6,0,0]],[1.,1.])
        p.s.update(gas_cr_drift=True,gas_cr_tol=1.e-14,gas_cr_selective=True)
        f = p.fluids
        f.progress = None
        a = {}
        mom,_ = sample(p,(),a)
        before = p.data[:2,3:6].copy()
        initial = [q[0,1:4].copy() for q in f.q]
        advance(f,mom,a,1.e-12)
        after = p.data[:2,3:6]
        self.assertGreater(f.cr_retries,0)
        self.assertLess(f.cr_min,1.)
        impulse = sum(q[0,1:4]-u for q,u in zip(f.q,initial))*p.grid.volume[0]
        np.testing.assert_allclose(impulse,m_e*(before-after).sum(0),rtol=1.e-8,atol=1.e-34)
        delta = (f.eedf_counts[:,0]-f.eedf_counts[:,1])@np.array([edge[3] for edge in f.edges])
        self.assertGreater(abs(f.cr_work),0)
        self.assertAlmostEqual(.5*m_e*np.sum(before**2-after**2)/(delta+f.cr_work),1.,places=7)

    def test_bias(self):
        p,_ = ensemble([[0.,0.,0.]],[1.])
        p.magnetic_T = np.tile([0.,0.,1.],(p.grid.n,1))
        rng = np.random.default_rng(42)
        values = []
        p.data = np.zeros((128,16))
        p.data[:,6] = p.data[:,15] = 1.
        for _ in range(256):
            p.data[:,3:6] = rng.normal(size=(128,3))*1.e6
            out = {}
            sample(p,(),out)
            values.append(out['agyrotropy_Q'][0])
        self.assertAlmostEqual(np.mean(values)/out['Q_bias'][0],1.,delta=.15)

    def test_options(self):
        for opts in [dict(gas_cr_tol=-1),dict(gas_cr_drift=True),dict(gas_scatter_g=1.)]:
            with self.assertRaises(ValueError):
                validate(settings(**opts),{})
