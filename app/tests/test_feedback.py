"""Analytic checks for weighted neutral feedback and absorption along AMR rays."""
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.constants import e,m_e
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_multifluid import grid,plasma,case,state
from neutral_gas import validate
from trapping import absorb


def momentum(p):
    a = p.data
    return (a[:,6]*a[:,15]*m_e)@a[:,3:6]+(p.mi*a[:,7]*(a[:,14]>0))@a[:,11:14]


def collide(s,heavy=False):
    g = grid(3)
    p = plasma(g,**s)
    p.data[:p.n,3] = np.sqrt(20*e/m_e)
    if heavy:
        p.data[:p.n,11] = 3000.
    p.rebin(g)
    f = p.fluids
    f.advance(1.e-15,None)
    w = state()
    initial = p.ke+p.ki
    before = momentum(p)
    p.collide(1.e-7)
    p.rebin(g)
    f.finish(w)
    np.testing.assert_allclose(momentum(p)+f.impulse.sum(axis=0),before,rtol=1.e-10,atol=1.e-31)
    np.testing.assert_allclose(p.ke+p.ki+p.ledger[2]+w.cr_J+f.exchange_J,initial,rtol=1.e-12,atol=0.)
    return p,f


class Feedback(unittest.TestCase):
    def test_ionization(self):
        s = dict(case(),ions=True,gas_feedback=True)
        for row in s['neutral_gases']:
            row[2] = 1.e-16
        p,f = collide(s)
        self.assertTrue(min(f.ionized)>0)
        np.testing.assert_allclose(f.ionized.sum(),p.data[p.n:,7].sum())
        for j,row in enumerate(f.summary()['components']):
            self.assertAlmostEqual((row['atoms']+f.ionized[j])/2.7e6,1.)
            self.assertAlmostEqual(sum(row['populations'])/row['atoms'],1.)
        self.assertLess(f.exchange_J,0.)

    def test_collision_recoil(self):
        s = dict(case(),ions=True,gas_feedback=True)
        for row in s['neutral_gases']:
            row[1] = row[5] = 1.e-16
        p,f = collide(s,True)
        self.assertGreater(f.exchange_J,0.)
        self.assertGreater(f.impulse[:,0].sum(),0.)
        self.assertEqual(p.release.sum(),0.)

    def test_depletion_limit(self):
        s = dict(case(),ions=True,gas_feedback=True)
        s.pop('gas_lines')
        for row in s['neutral_gases']:
            row[0],row[2] = 1.e18,1.e-14
        p,f = collide(s)
        self.assertGreater(f.starved,0)
        self.assertEqual(p.events[2],0)
        self.assertEqual(f.ionized.sum(),0.)

    def test_shared_level(self):
        p = plasma(grid(3),**dict(case(),ions=True,gas_feedback=True))
        f = p.fluids
        f.advance(1.e-15,None)
        level = p.bath[0,20]
        self.assertTrue(f.reserve(0,0,.75*level))
        self.assertFalse(f.reserve(0,0,.5*level))
        self.assertEqual(p.bath[0,20+len(f.levels)],.75*level)

    def test_uniform_cube(self):
        for refined in (False,True):
            g = grid(3)
            if refined:
                g.build(np.arange(g.parents)==13)
            for tau in (0.,1.e-8,.1,3.,100.):
                loss = absorb(g,g.volume/g.volume.sum(),np.full(g.n,tau/3.e-6))
                expected = 1.+np.expm1(-tau)/tau if tau else 0.
                self.assertAlmostEqual(loss.sum(),expected,places=13)

    def test_remote_absorber(self):
        g = grid(3)
        source,opacity = np.zeros((2,g.n))
        source[13],opacity[14] = 6.,1.e6
        absorbed = absorb(g,source,opacity)
        self.assertAlmostEqual(absorbed[14],1-np.exp(-1))
        self.assertEqual(np.count_nonzero(absorbed),1)

    def test_radiative_closure(self):
        s = dict(case(),gas_opacity=[1.e-16]*4)
        f = plasma(grid(3),**s).fluids
        f.advance(1.e-10,None)
        f.finish(state())
        self.assertGreater(f.absorbed_J,0.)
        self.assertGreater(f.radiation,0.)
        self.assertAlmostEqual((f.start[1]-f.totals()[1])/f.radiation,1.)
        np.testing.assert_allclose(f.radiation+f.absorbed_J,
                                   sum(edge[3]*a[2] for edge,a in zip(f.edges,f.events)),atol=0.)

    def test_options(self):
        for patch in (dict(gas_opacity=[1.]),dict(gas_opacity=[-1.]*4),dict(gas_feedback=1),
                      dict(gas_feedback=True,ions=False)):
            with self.assertRaises(ValueError):
                validate(dict(case(),**patch),{})
