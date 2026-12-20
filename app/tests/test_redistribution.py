"""Conservation laws and analytic limits for atom return and overlapping lines."""
import unittest
import numpy as np
from tests.test_feedback import grid,plasma,case,state,momentum,collide,validate
from pic_pairs import match
from redistribution import Spectrum,UNIT


def spectrum(nodes,centres=(8000.,8000.)):
    g = grid(3)
    spec = Spectrum(dict(gas_nodes=nodes,gas_widths=[500.,500.]),
                    [(0,0,1,x*UNIT) for x in centres])
    src = np.zeros((g.n,2))
    src[:,0] = 1./g.n
    return g,spec,src


class Redistribution(unittest.TestCase):
    def test_return(self):
        for local in (True,False):
            g = grid(3)
            s = dict(case(),ions=True,gas_feedback=True,alpha_m3s=1.e-8,
                     local_pairs=local,ion_K=300.,pic_K=300.)
            p = plasma(g,**s)
            f = p.fluids
            f.advance(1.e-15,None)
            before = momentum(p)
            initial = p.ke+p.ki
            if local:
                match(p,1.e-5)
            else:
                p.collide(1.e-5)
            p.rebin(g)
            f.finish(state())
            self.assertAlmostEqual(f.returned.sum()/p.total,1.)
            for j,row in enumerate(f.summary()['components']):
                self.assertAlmostEqual(row['atoms']-2.7e6,f.returned[j])
                self.assertAlmostEqual(sum(row['populations']),row['atoms'])
            np.testing.assert_allclose(f.impulse.sum(axis=0),before,atol=1.e-32)
            self.assertAlmostEqual(f.exchange_J/initial,1.)
            self.assertEqual(p.release.sum(),0.)

    def test_intermediate_charge(self):
        g = grid(3)
        p = plasma(g,**dict(case(),ions=True,gas_feedback=True,alpha_m3s=1.e-8,z_max=2))
        p.data[:p.n,14] = 2
        p.rebin(g)
        p.fluids.advance(1.e-15,None)
        match(p,1.e-5)
        p.fluids.finish(state())
        self.assertEqual(p.events[3],p.n)
        self.assertTrue((p.data[:p.n,14]==1).all())
        self.assertEqual(p.fluids.returned.sum(),0.)

    def test_moving(self):
        for channel in (1,2):
            s = dict(case(),ions=True,gas_feedback=True,gas_motion=True,
                     gas_velocity=[[300.,0.,0.],[-100.,0.,20.]])
            for row in s['neutral_gases']:
                row[channel] = row[5] = 1.e-16
            p,f = collide(s,True)
            self.assertGreater(np.linalg.norm(f.impulse),0.)

    def test_transparent(self):
        g,s,src = spectrum(17)
        count,heat,energy = s.solve(g,src,0.*src,None,None)
        self.assertEqual(count.sum(),0.)
        self.assertEqual(heat.sum(),0.)
        self.assertAlmostEqual(energy/UNIT,8000.)
        self.assertAlmostEqual(s.escaped.sum(),1.)
        self.assertAlmostEqual(s.escaped@((s.bands[:,0]-8000.)/500.)**2,1.,delta=.002)

    def test_coincident(self):
        g,s,src = spectrum(17)
        count,heat,energy = s.solve(g,src,0.*src+[1.e5,3.e5],None,None)
        np.testing.assert_allclose(count[:,1],3*count[:,0],atol=0.)
        tau = 1.2*s.bands[:17,2]
        self.assertAlmostEqual(s.escaped.sum(),s.bands[:17,1]@(-np.expm1(-tau)/tau))
        self.assertAlmostEqual(count.sum()+s.escaped.sum(),1.)

    def test_shift_and_convergence(self):
        results = []
        for n in (9,17,33):
            g,s,src = spectrum(n,(8000.,8700.))
            count,heat,energy = s.solve(g,src,0.*src+[0.,5.e5],None,None)
            self.assertLess(heat.sum(),0.)
            self.assertAlmostEqual((heat.sum()+energy)/UNIT+count.sum()*8700.,8000.)
            results.append(count.sum())
        a,b,c = results
        self.assertLess(abs(c-b),abs(b-a))

    def test_feedback_heat(self):
        s = dict(case(),gas_opacity=[1.e-16]*4,gas_widths=[500.]*4)
        f = plasma(grid(3),**s).fluids
        f.advance(1.e-10,None)
        f.finish(state())
        self.assertAlmostEqual((f.start-f.totals()).sum()/f.radiation,1.)
        f.restart()
        self.assertEqual(f.spectrum.transfer.sum(),0.)

    def test_validation(self):
        s = dict(case(),gas_opacity=[1.e-16]*4,gas_widths=[500.]*4)
        for bad in [dict(gas_nodes=8),dict(gas_widths=[500.]),dict(gas_widths=[1.e5]*4),
                    dict(gas_motion=True),dict(gas_opacity=[])]:
            with self.assertRaises(ValueError):
                validate(dict(s,**bad),{})
