"""Limits for multi-step PRD, impact widths and free-bound photoionisation."""
import unittest
import numpy as np
from scipy.constants import c,e,k
from scipy.special import voigt_profile
from tests.test_feedback import grid,plasma,case,state,validate,momentum
from redistribution import Spectrum,UNIT
from local_lines import evaluate,shape


class LongLines(unittest.TestCase):
    def test_decay(self):
        g = grid(3)
        spec = Spectrum(dict(gas_widths=[1.],gas_prd=1.,gas_memory_ns=5.),
                        [(0,0,1,10000*UNIT,0.,0.,1.e8)])
        u = np.ones((g.n,1))
        spec.solve(g,u,u*1.e6,None,None,upper=u)
        before = spec.previous.copy()
        self.assertGreater(before.sum(),0.)
        for step in range(1,6):
            spec.solve(g,0*u,0*u,None,None,upper=10*u,dt=1.e-9)
            np.testing.assert_allclose(spec.previous,before*np.exp(-.3*step))
        spec.solve(g,0*u,0*u,None,None,upper=0*u,dt=1.e-9)
        self.assertEqual(spec.previous.sum(),0.)

    def test_shared_upper(self):
        g = grid(3)
        spec = Spectrum(dict(gas_widths=[1.,1.],gas_prd=1.,gas_memory_ns=10.),
                        [(0,i,2,(10000-i*100)*UNIT,0.,0.,1.e8) for i in range(2)])
        u = np.ones((g.n,2))
        spec.solve(g,u,u*1.e6,None,None,upper=u)
        spec.solve(g,0*u,0*u,None,None,upper=.001*u,dt=1.e-9)
        np.testing.assert_allclose(spec.previous.sum(axis=1),.001*np.exp(-.3))

    def test_local_widths(self):
        p = plasma(grid(3),**dict(case(),gas_auto=True,gas_local=True,
                   gas_opacity=[1.e-18]*4,gas_broadening=[[2.e-19,.02]]*4))
        spec = p.fluids.spectrum
        _,_,bounds = evaluate(spec,np.array([[0.,300.,0.,300.,0.],[2.e22,1200.,1.e27,300.,0.]]))
        low,high,natural,total,impact,stark = bounds[0]
        self.assertAlmostEqual(low,8000*np.sqrt(k*300/p.masses[0])/c)
        self.assertAlmostEqual(high,2*low)
        self.assertAlmostEqual(impact,2.e8/(2*np.pi*100*c))
        self.assertAlmostEqual(stark,.04)
        self.assertAlmostEqual(total,natural+impact+stark)

    def test_voigt(self):
        x = np.linspace(-16,16,2501)
        for y in (0.,.013,.3,.88,1.):
            s,t = np.array([1-y,y])/np.hypot(1-y,y)
            exact = voigt_profile(x,s,t)/voigt_profile(0.,s,t)
            np.testing.assert_allclose(shape(x,1.,np.full_like(x,y)),exact,atol=4.e-5)

    def test_photo(self):
        for threshold in (2.,5.):
            g = grid(3)
            s = dict(case(),ions=True,gas_feedback=True,gas_cascade=[[2,12000,.7]],
                     gas_photo=[[1.e-17,0.]])
            s['neutral_gases'][1][3] = threshold
            validate(s,{})
            p = plasma(g,**s)
            f = p.fluids
            f.advance(1.e-15,None)
            initial = p.ke+p.ki
            before = momentum(p)
            f.pool(1)[0,11] = 100.
            f.finish(state())
            count = f.photo_counts.sum()
            self.assertEqual(count>0,threshold==5.)
            self.assertAlmostEqual(f.photo_energy.sum()/e,2*count+f.photo_excess.sum()/e)
            self.assertAlmostEqual(f.continuum+f.photo_energy.sum(),f.continuum_emitted.sum(),delta=1.e-29)
            np.testing.assert_allclose(momentum(p)+f.impulse.sum(axis=0),before,atol=1.e-31)
            kinetic = p.ke+p.ki
            p.rebin(g)
            np.testing.assert_allclose(p.ke+p.ki,kinetic)
            self.assertAlmostEqual((sum(f.totals()-f.start)+f.radiation+f.continuum+
                                    kinetic-initial+p.ledger[2])/f.binding,1.)
            self.assertAlmostEqual(f.summary()['components'][0]['atoms']+count,2.7e6)

    def test_options(self):
        for bad in (dict(gas_local=True),dict(gas_memory_ns=3.),dict(gas_memory_ns=-1.),
                    dict(gas_broadening=[[1.e-21,.1]]),dict(gas_photo=[[1.e-20,0.]])):
            with self.assertRaises(ValueError):
                validate(dict(case(),**bad),{})
