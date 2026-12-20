"""Field projections, nonthermal population kinetics, packed PRD layouts."""
import unittest
import numpy as np
from scipy.constants import m_e
from tests.test_anisotropy import ensemble,validate,settings
from electron_spectra import sample
from electron_cr import solve,advance
from photon_memory import prefix


class Closure(unittest.TestCase):
    def beam(self,b):
        p,_ = ensemble([[1.e6,1.e6,0],[-1.e6,-1.e6,0]],[1.,1.])
        p.magnetic_T = np.tile(b,(p.grid.n,1))
        out = {}
        sample(p,(),out)
        return out,4.e12*m_e/p.grid.volume[0]

    def test_parallel(self):
        a,P = self.beam([2.,2.,0.])
        self.assertAlmostEqual(a['parallel_Pa'][0]/P,1.)
        self.assertAlmostEqual(a['perpendicular_Pa'][0]/P,0.)
        self.assertIsNone(a['parallel_Pa'][1])

    def test_perpendicular(self):
        a,P = self.beam([1.,-1.,0.])
        self.assertAlmostEqual(a['parallel_Pa'][0]/P,0.)
        self.assertAlmostEqual(a['perpendicular_Pa'][0]/P,.5)

    def test_zero_field(self):
        a,_ = self.beam([0.,0.,0.])
        self.assertIsNone(a['parallel_Pa'][0])
        self.assertIsNone(a['perpendicular_Pa'][0])

    def test_implicit_equilibrium(self):
        pop = np.array([[3.,2.]])
        new,events = solve(pop,[(0,1)],np.array([[[200.,300.]]]))
        np.testing.assert_allclose(new,pop)
        np.testing.assert_allclose(events,[[[600.,600.]]])

    def test_convergence(self):
        errors = []
        for n in [16,32,64]:
            pop = np.array([[1.,0.]])
            for _ in range(n):
                pop,_ = solve(pop,[(0,1)],np.array([[[.6/n,.4/n]]]))
            errors.append(abs(pop[0,1]-.6*(1.-np.exp(-1.))))
        for a,b in zip(errors,errors[1:]):
            self.assertTrue(1.9<a/b<2.1)

    def test_shared_upper(self):
        pop = np.array([[0.,0.,12.,7.]])
        new,events = solve(pop,[(0,2),(1,2)],np.array([[[0.,1.],[0.,2.]]]))
        np.testing.assert_allclose(new,[[3.,6.,3.,7.]])
        np.testing.assert_allclose(events,[[[0,3],[0,6]]])

    def exchange(self,dt):
        p,_ = ensemble([[2.e6,0,0],[-1.e6,0,0]],[1.,1.])
        f = p.fluids
        f.progress = None
        a = {}
        mom,_ = sample(p,(),a)
        before = p.data[:2,3:6].copy()
        advance(f,mom,a,dt)
        after = p.data[:2,3:6]
        delta = (f.eedf_counts[:,0]-f.eedf_counts[:,1])@np.array([edge[3] for edge in f.edges])
        self.assertGreater(delta,0.)
        self.assertAlmostEqual(.5*m_e*np.sum(before**2-after**2)/delta,1.,places=6)
        np.testing.assert_allclose(before.sum(0),after.sum(0))
        return f.cr_limited

    def test_exchange(self):
        self.assertEqual(self.exchange(1.e-15),0)

    def test_limiter(self):
        self.assertEqual(self.exchange(1.e-11),1)

    def test_require_rates(self):
        with self.assertRaises(ValueError):
            validate(settings(gas_eedf_cr=True),{})

    def test_seed(self):
        from electron_pic import Electrons
        from tests.test_anisotropy import grid
        g = grid(3)
        def load(seed):
            return Electrons(g,np.ones(g.n)*1.e20,np.full(g.n,300.),4,seed).v
        np.testing.assert_array_equal(load(11),load(11))
        self.assertFalse(np.array_equal(load(11),load(12)))

    def test_offsets(self):
        np.testing.assert_array_equal(prefix([65,33,33,33]),[0,65,98,131,164])
