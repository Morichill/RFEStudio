"""Physical checks for the one-channel AlGaAs transport calculation."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import qfet as q


class TestQFET(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = q.run({'count': 5})

    def test_subbands(self):
        for key,mev in [('e10',121),('e11',279),('e20',510)]:
            self.assertAlmostEqual(self.base[key]*1000,mev,delta=.5)
        self.assertLess(float(q._bands(0.,6)[2]),self.base['e10'])

    def test_electrostatic_symmetry(self):
        p = q._settings({})
        g,d = q._electrodes(p,np.linspace(0,p['H'],p['nodes']))
        np.testing.assert_allclose(g,g[::-1],atol=2e-10)
        np.testing.assert_allclose(g+d+d[::-1],1.,atol=2e-10)
        self.assertTrue(np.all((g>=0)&(g<=1)))
        self.assertEqual((g[0],g[-1],d[0],d[-1]),(0,0,0,1))

    def test_flat_band(self):
        out = q.run({'vd':0,'count':3})
        z,x,u,field,delta,e10 = np.array(out['profile']).T
        np.testing.assert_allclose(x,x[::-1],atol=2e-10)
        np.testing.assert_allclose(u,0,atol=1e-12)
        np.testing.assert_allclose(e10-e10[0]+delta+field,0,atol=1e-12)
        self.assertEqual(out['current'],0)
        self.assertIsNone(out['ratio'])
        self.assertIsNone(out['ss'])

    def test_matched_channel_and_step(self):
        ek=np.array([.01,.04,.12,.34])
        grid=np.zeros((5,1))
        bands=q._bands(np.zeros(5),5)
        t=q._transmission(ek,grid,bands,.2)
        np.testing.assert_allclose(t,1.,atol=1e-12)
        # One abrupt downhill interface, analytic velocity mismatch.
        grid[2:]=-.1
        t=q._transmission(ek,grid,bands,.2)
        eg,m,en=[v[0] for v in bands]
        def velocity(E):
            return np.sqrt(E*(1+2*en/eg+E/eg))/(1+2*(en+E)/eg)
        s,d=velocity(ek),velocity(ek+.1)
        np.testing.assert_allclose(t[0],4*s*d/(s+d)**2,atol=1e-12)
        grid[1:4]=.04
        self.assertTrue(np.isfinite(q._transmission(ek,grid,bands,.2)).all())

    def test_landauer_flux(self):
        out=self.base
        json.dumps(out,allow_nan=False)
        E,T,R,fs,fd,dI=np.array(out['energy']).T
        self.assertTrue(np.all((T>=0)&(T<=1)&(fs>=fd)))
        np.testing.assert_allclose(T+R,1.)
        np.testing.assert_allclose(dI,q.GQ*T*(fs-fd))
        self.assertAlmostEqual(np.sum(dI*(8*E[0])*(np.arange(len(E))+.5)),out['current'])
        self.assertEqual(out['drain'][0],[0.,0.,0.,0.])
        self.assertAlmostEqual(out['gate'][0][1],out['ioff'])
        self.assertAlmostEqual(out['drain'][2][1],out['current'])
        self.assertGreater(out['imax'],out['ion'])
        self.assertAlmostEqual(out['g0']/q.GQ,.954,delta=.002)

    def test_article_and_convergence(self):
        # Published current and independent implementation, different meshes.
        self.assertAlmostEqual(self.base['ion'],6.152,delta=.03)
        fine=q.run({'count':3,'nodes':321,'energies':768})
        self.assertAlmostEqual(self.base['ion']/fine['ion'],1,delta=.0005)
        self.assertAlmostEqual(self.base['ioff']/fine['ioff'],1,delta=.005)

    def test_short_spacers(self):
        x=q.run({'h':5,'W':5,'vg':.4,'vg0':.4,'vd':.2,'count':3})
        self.assertEqual(x['w'],30)
        self.assertAlmostEqual(x['ratio']/3.8e5,1,delta=.15)
        self.assertAlmostEqual(x['ss'],62.,delta=1.)

    def test_limits(self):
        for invalid in [[],{'nodes':82},{'count':62},{'energies':769},{'temp':None},
                        {'vg':np.nan},{'vd':-1},{'scale':True},{'d':np.inf},
                        {'H':30,'h':15},{'unknown':0},{'W':3,'h':3,'scale':1.5,'vg0':.65}]:
            with self.subTest(d=invalid),self.assertRaises(ValueError):
                q.run(invalid)


if __name__ == '__main__':
    unittest.main()
