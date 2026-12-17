"""Symmetric GaAs RTD, transfer matrices, current integrals and article examples."""
from pathlib import Path
import sys
import json
import unittest

import numpy as np
from scipy.constants import e, k, m_e, hbar
from scipy.integrate import quad
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import rtd


class ResonantDiode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = rtd.run({})

    def test_equilibrium_and_peak(self):
        r = self.base
        self.assertAlmostEqual(r['barrier'],915)
        self.assertEqual(r['iv'][0]['j'],0)
        self.assertEqual(r['iv'][0]['coherent'],0)
        self.assertTrue(any(x['derivative']<0 for x in r['iv']))
        p = r['peak']
        self.assertLess(p['v'],p['valleyV'])
        self.assertAlmostEqual(p['pvcr'],p['j']/p['valleyJ'])
        self.assertAlmostEqual(r['resonance'],257.13,delta=.1)
        self.assertAlmostEqual(p['v'],.48,delta=.006)
        self.assertAlmostEqual(p['j'],21536,delta=50)

    def test_figures_2_3_trends(self):
        # Approximate reading of Fig. 2, not experimental calibration data.
        for dim,v in ((1,.24),(2,.36),(3,.46)):
            r = rtd.run(dict(dim=dim,points=101))
            self.assertAlmostEqual(r['peak']['v'],v,delta=.04)
            self.assertAlmostEqual(r['peak']['j'],20000,delta=2500)
            hot = rtd.run(dict(dim=dim,temp=300,points=101))
            self.assertLess(hot['peak']['j'],r['peak']['j'])
            self.assertLess(hot['peak']['pvcr'],r['peak']['pvcr'])

    def test_scattering(self):
        dev = rtd.Device(rtd._settings({}))
        E = np.r_[np.linspace(0,1.1,1000),dev.delta,dev.barrier]
        t,r,tg,rg,eff,inv = dev.solve(E)
        np.testing.assert_allclose(t+r,1,atol=2e-10)
        self.assertTrue(np.all(tg+rg<=1+2e-10))
        np.testing.assert_allclose(eff,(1-rg)/2)
        np.testing.assert_allclose(inv[0],inv[1:].sum(axis=0))
        self.assertTrue(np.all(inv[:,E<=dev.delta]==0))
        self.assertGreater(max(row['T'] for row in self.base['spectrum']),.9999)
        np.testing.assert_allclose(rg,dev.solve(E,slices=48)[3],atol=2e-4)

    def test_coherent_limit(self):
        r = rtd.run({key:False for key in rtd.CHANNELS})
        self.assertEqual(r['coherentPeak'],r['peak'])
        self.assertTrue(all(x['coherent']==x['j'] for x in r['iv']))
        self.assertTrue(all(x['L'] is None and x['Teff']==x['T'] for x in r['spectrum']))
        r = rtd.run(dict(scheme='flux',rough=0,well=0))
        for x in r['spectrum']:
            self.assertAlmostEqual(x['Teff'],(1-x['Rg']+x['Tg'])/2)
            self.assertIsNone(x['L3'])
            self.assertIsNone(x['L4'])

    def test_bias_and_resolution(self):
        more = rtd.run(dict(points=2001,count=281))
        self.assertAlmostEqual(self.base['peak']['j'],more['peak']['j'],delta=60.)
        r = rtd.run(dict(bias='printed',count=31,points=101))
        self.assertEqual(len(r['iv']),31)
        self.assertEqual(len(r['spectrum']),101)
        self.assertGreater(r['iv'][-1]['j'],self.base['iv'][-1]['j'])
        json.dumps(r,allow_nan=False)

    def test_contact_integrals(self):
        s = rtd._settings(dict(dim=2))
        e0,ef = rtd._fermi(s)
        t = k*s['temp']/e
        self.assertAlmostEqual(t*np.logaddexp(0.,ef/t),e0,places=12)
        supply = rtd._supply(s,ef)
        for eta in (-2.,0.,3.,100.):
            ref = quad(lambda z: expit(eta-z*z),0,16)[0]
            ref *= e**2*np.sqrt(2*s['mass']*m_e*k*s['temp'])/(np.pi**2*hbar**2*s['width']*1e-9*1e4)
            self.assertAlmostEqual(supply(t*eta)/ref,1,delta=.0002)

    def test_length_units(self):
        r = self.base
        x = r['spectrum'][-1]
        self.assertAlmostEqual(x['L3'],3/(1.e16*1e-21)**(1/3))
        self.assertAlmostEqual(x['L2']/x['L1'],3*np.pi*k*77/(.036*e))
        self.assertAlmostEqual(1/x['L'],sum(1/x[k] for k in ('L1','L2','L3','L4')))

    def test_reject_invalid(self):
        for d in [dict(dim=0),dict(points=9999),dict(count=3),dict(rough=-1),dict(mass=np.nan),
                  dict(thermal='0'),dict(x=True),dict(scheme='x'),dict(bias=[]),dict(dim=1,width=15,height=15)]:
            with self.assertRaises(ValueError):
                rtd.run(d)


if __name__ == '__main__':
    unittest.main()
