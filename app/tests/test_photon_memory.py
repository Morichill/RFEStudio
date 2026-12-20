"""Independent limits for transported angular tags, line widths and free-bound groups."""
import unittest
import numpy as np
from scipy.constants import k,c,e
from scipy.sparse import csr_matrix
from tests.test_feedback import grid,plasma,case,state,validate
from tests.test_line_transfer import line
from photon_memory import advect,remap


def rebuild(spec,g,refined):
    old = g.ids.ravel().copy()
    old_n = g.n
    g.build(np.arange(g.parents)==(13 if refined else -1))
    new = g.ids.ravel()
    weights = 1./np.bincount(new)[new]
    matrix = csr_matrix((weights,(new,old)),shape=(g.n,old_n))
    def move(x):
        return (matrix@x.reshape(old_n,-1)).reshape(g.n,*x.shape[1:])
    remap(spec,g,move)


def tags(g,angle):
    spec = line(gas_prd=1.,gas_angle=angle,gas_nodes=9)
    src = np.zeros((g.n,1))
    src[13] = 1.
    # A single absorber immediately to the right of a point emitter.
    cross = np.zeros_like(src)
    cross[14] = 1.e7
    absorbed,_,_ = spec.solve(g,src,cross,None,None,upper=src)
    return spec,absorbed


class PhotonMemory(unittest.TestCase):
    def test_angular_limits(self):
        g = grid(3)
        for a in (1.,-.6,.4):
            spec,absorbed = tags(g,a)
            spec.restart()
            spec.solve(g,absorbed,0*absorbed,None,None,upper=absorbed)
            expected = np.full(6,(1-abs(a))/6)
            expected[int(a<0)] += abs(a)
            np.testing.assert_allclose(spec.angular/absorbed.sum(),expected,atol=1.e-14)
            self.assertAlmostEqual(spec.angular.sum(),spec.escaped.sum())

    def test_remap_and_return(self):
        g = grid(3)
        spec,absorbed = tags(g,.8)
        # Put the tagged atoms in the parent being split.
        spec.history[[13,14]] = spec.history[[14,13]]
        before = spec.history.copy()
        rebuild(spec,g,True)
        np.testing.assert_allclose(spec.history.sum(axis=0),before.sum(axis=0))
        self.assertEqual(np.count_nonzero(spec.previous),8)
        np.testing.assert_allclose(spec.previous[spec.previous>0],absorbed.sum()/8)
        rebuild(spec,g,False)
        np.testing.assert_allclose(spec.history,before)
        self.assertEqual(spec.remaps,2)

    def test_advection(self):
        g = grid(3)
        spec,_ = tags(g,.4)
        spec.history[[13,14]] = spec.history[[14,13]]
        start = spec.history.sum(axis=0)
        v = np.zeros((g.n,3))
        v[:,0] = 100.
        advect(spec,g,[(v,None,np.full(g.n,200.))],1.e-10,None)
        self.assertGreater(spec.previous[14,0],spec.previous[12,0])
        self.assertTrue(np.all(spec.history>=0))
        np.testing.assert_allclose(spec.history.sum(axis=0),start)
        self.assertAlmostEqual((spec.previous[14,0]-spec.previous[12,0])/start.sum(),.01)

    def test_thermal_and_natural_widths(self):
        s = dict(case(),gas_auto=True,gas_opacity=[1.e-18]*4)
        validate(s,{})
        p = plasma(grid(3),**s)
        widths = np.array(p.fluids.spectrum.widths)
        self.assertAlmostEqual(widths[0,0],8000*np.sqrt(k*300/p.masses[0])/c)
        self.assertAlmostEqual(widths[0,0]/widths[2,0],np.sqrt(10.))
        self.assertAlmostEqual(widths[3,1]*4*np.pi*c*100/4.e8,1.)
        s.update(gas_widths=[1.]*4,gas_gamma=[.1]*4)
        extra = np.array(plasma(grid(3),**s).fluids.spectrum.widths)
        np.testing.assert_allclose(extra[:,0]**2,widths[:,0]**2+1.)
        np.testing.assert_allclose(extra[:,1],widths[:,1]+.1)

    def test_continuum_escape_and_partition(self):
        for tau in (0.,.01,1.,100.):
            g = grid(3)
            sigma = tau/(3.e-6*1.e23*4)
            s = dict(case(),ions=True,gas_feedback=True,gas_cascade=[[2,12000,.7]],
                     gas_continuum=[[sigma,3*sigma]])
            f = plasma(g,**s).fluids
            f.advance(1.e-15,None)
            # Infinitesimal source relative to the initial reservoir.
            f.pool(1)[:,11] = 1.e-6
            f.finish(state())
            emitted = f.continuum_emitted.sum()
            self.assertGreater(emitted,0.)
            expected = -np.expm1(-tau)/tau if tau else 1.
            self.assertAlmostEqual(f.continuum/emitted,expected,places=10)
            self.assertAlmostEqual(f.continuum_heat[0,1]/emitted,.75*(1.-expected),places=10)
            self.assertAlmostEqual((f.continuum+f.continuum_heat.sum())/emitted,1.)

    def test_capture_energy(self):
        g = grid(3)
        s = dict(case(),ions=True,gas_feedback=True,gas_cascade=[[2,12000,.7]],
                 gas_continuum=[[1.e-17,2.e-17]])
        f = plasma(g,**s).fluids
        f.advance(1.e-15,None)
        f.pool(1)[:,11] = 20.
        f.finish(state())
        self.assertAlmostEqual((sum(f.totals()-f.start)+f.radiation+f.continuum)/f.binding,1.)
        self.assertAlmostEqual(f.binding/e,2*14*g.n)

    def test_limits(self):
        s = dict(case(),ions=True,gas_feedback=True,gas_auto=True,gas_prd=.5,gas_opacity=[1.e-19]*4)
        for bad in (dict(gas_auto=1),dict(gas_angle=1.2),dict(gas_angle=-1,gas_prd=0.),
                    dict(gas_continuum=[[0.,0.]]),dict(gas_cascade=[[1,8000,.5]],gas_continuum=[[-1.,0.]])):
            with self.assertRaises(ValueError):
                validate(dict(s,**bad),{})
