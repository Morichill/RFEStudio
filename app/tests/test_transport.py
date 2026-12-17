"""Numerical and statistical checks of the homogeneous transport model."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.constants import e, k

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import transport as t


class ElectronTransport(unittest.TestCase):
    def test_brooks_herring_closed_form(self):
        # Integrate 2(1-u)/(1+g*u) with respect to uniform u analytically.
        g = np.geomspace(.01, 1e6, 25)
        actual = t._angular(g, np.ones_like(g))[2]
        np.testing.assert_allclose(actual, 2*((1+g)*np.log1p(g)-g)/g**2, rtol=2e-10)

    def test_equation_15(self):
        # Independently reconstruct the normalized angle integral (Eq. 5)
        # and the impact area weighting from the simulated angle.
        g = np.geomspace(.1, 2000, 40)
        lam = np.geomspace(.02, 200, 40)
        u,v = np.random.default_rng(16).random((2, len(g)))
        c = t._cos('borzdov', g, lam, u, v)
        integral = (1-c)*(1+g)/(2+g*(1-c))
        x = (1+c)/(2+g*(1-c))
        weight = (np.exp(-lam*x)-np.exp(-lam))/(1-np.exp(-lam))
        np.testing.assert_allclose(integral*weight, u*v, atol=1e-8)

    def test_sampling_matches_quadrature(self):
        g, lam = 64., 16.
        u,v = np.random.default_rng(11).random((2, 20000))
        for mode, moment in zip(t.MODELS,t._angular(g, lam)[:,0]):
            scatter = 1-t._cos(mode, g, lam, u, v)
            self.assertTrue(np.all((scatter >= 0) & (scatter <= 2)))
            self.assertLess(abs(moment-scatter.mean()), 5*scatter.std()/np.sqrt(len(u)))

    def test_rate_majorant(self):
        for density in [1e15, 1e17, 1e18]:
            for alpha in [0,.5,1.]:
                gas = t.Gas(t._settings(dict(alpha=alpha,density=density)))
                _, _, rate, bh = gas.rates(np.geomspace(1e-9,1e4,2000))
                self.assertTrue(np.all(rate <= gas.ceiling))
                self.assertTrue(np.all(rate <= bh))

    def test_parabolic_equilibrium(self):
        r=t.run(dict(field=0,alpha=0,particles=2048,count=3))
        self.assertEqual(r['mc']['drift'],0.)
        self.assertIsNone(r['mc']['mu'])
        target = 1.5*k*300/e*1000
        for model in r['reference']:
            self.assertAlmostEqual(model['energy'],target,places=7)
            self.assertEqual(model['mu0'],model['mu'])
            self.assertLessEqual(model['mu0'],1400)
        self.assertLess(abs(r['mc']['energy']-target),5*r['mc']['energy_se'])
        hist=np.asarray(r['histogram'])
        np.testing.assert_allclose(hist[:,1:].sum(axis=0)*np.pi/len(hist),1)
        json.dumps(r,allow_nan=False)

    def test_renewal_flights(self):
        for idx,mode in enumerate(t.MODELS[:2]):
            r=t.run(dict(count=3,model=mode,particles=4096))
            mc,ref=r['mc'],r['reference'][idx]
            self.assertGreater(mc['collisions'],100)
            self.assertGreater(mc['drift'],0)
            for key in ['drift','energy']:
                self.assertLess(abs(mc[key]-ref[key]), 6*mc[key+'_se'])
            self.assertAlmostEqual(mc['mu'],mc['drift']*100/700)
            self.assertAlmostEqual(ref['sigma'],e*1e23*ref['mu']*1e-4)
            self.assertGreater(r['sweep'][0]['values'][idx]['mu0'],r['sweep'][-1]['values'][idx]['mu0'])

    def test_series_energy_balance(self):
        d=dict(axis='field',particles=512,count=4)
        r=t.run(d)
        self.assertEqual(r['mc'], t.run(d)['mc'])
        for i in range(3):
            cold = r['sweep'][0]['values'][i]['energy']
            for row in r['sweep']:
                v=row['values'][i]
                self.assertAlmostEqual(v['energy']-cold,
                                       1e3*row['x']*100*v['drift']/r['lattice_rate'],places=6)
        tseries=t.run(dict(axis='temp',particles=512,count=2))['sweep']
        self.assertEqual([x['x'] for x in tseries],[200,500])

    def test_input_limits(self):
        for bad in [dict(particles=1e7),dict(count=2.1),dict(low=-1),dict(axis='other'),
                    dict(model='other'),dict(temp=None),dict(seed=True),dict(field=float('nan'))]:
            with self.assertRaises(ValueError):
                t.run(bad)


if __name__ == '__main__':
    unittest.main()
