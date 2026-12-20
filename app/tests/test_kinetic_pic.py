"""Kinetic limits, Monte Carlo frequency, local conservation and field refinement."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
from scipy.constants import e,m_e
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_leaf_wave import grid,short_case
from leaf_wave import LeafWave
from kinetic_pic import Kinetic,relax
from sectionflow import fitted_wall
from particle_gpu import pic_buffers
import pulsefilm


def plasma(g,**change):
    s = dict(ppc=8,ions=True,mcc=True,ion_K=0.,pic_K=0.,neutral_m3=1e24)
    s.update(change)
    return Kinetic(g,np.full(g.n,1.e20),s)


class KineticTests(unittest.TestCase):
    def test_ion_force(self):
        g = grid(3)
        p = plasma(g)
        F = np.ones((g.n,3))
        p.push(g,F,F*0.,1.e-16)
        np.testing.assert_allclose(p.data[:,11:14],e*1.e-16/p.mass,rtol=1.e-12)
        np.testing.assert_allclose(p.data[:,3:6],-e*1.e-16/m_e,rtol=1.e-12)

    def test_scattering(self):
        g = grid(8)
        p = plasma(g,ppc=32,elastic_m2=1.e-16)
        p.data[:,3] = 1.e6
        p.collide(3.e-15)
        expected = -np.expm1(-.3)
        self.assertLess(abs(p.events[0]/p.n-expected),.012)
        np.testing.assert_allclose(np.linalg.norm(p.data[:,3:6],axis=1),1.e6,rtol=1.e-14)
        self.assertLess(np.abs(p.data[p.data[:,3]!=1.e6,3:6].mean(axis=0)).max(),4.e4)

    def test_charge_exchange(self):
        g = grid(3)
        p = plasma(g,cx_m2=1.e-15)
        p.data[:,11] = 1.e5
        p.collide(1.e-12)
        self.assertEqual(p.events[1],p.n)
        self.assertFalse(p.data[:,11:14].any())

    def test_impact_energy(self):
        g = grid(3)
        p = plasma(g,impact_m2=1.e-16,threshold_eV=10.,pic_slots=2)
        p.data[:p.n,3] = np.sqrt(2*30*e/m_e)
        p.collide(1.e-12)
        p.rebin(g)
        self.assertEqual(p.count,2*p.n)
        self.assertEqual(p.ion_count,p.count)
        self.assertAlmostEqual(p.ke/(p.total*e),20.)
        self.assertLess(abs(p.charge).max(),1.e-26)
        p.data[:,3] = 4.e6
        p.collide(1.e-12)
        self.assertEqual(p.events[4],2*p.n)

    def test_secondary_birth(self):
        g = grid(3)
        p = plasma(g,impact_m2=1.e-16,threshold_eV=10.,pic_slots=4)
        p.data[:p.n,3] = np.sqrt(2*100*e/m_e)
        for _ in range(2):
            p.collide(1.e-12)
            p.tick += 1
        p.rebin(g)
        self.assertEqual(p.count,4*p.n)
        self.assertEqual(p.events[4],0)
        self.assertAlmostEqual(p.ke/(p.total*e),70.)

    def test_threshold_and_capture(self):
        g = grid(3)
        p = plasma(g,impact_m2=1.e-16)
        p.data[:p.n,3] = 1.e4
        p.collide(1.e-11)
        self.assertEqual(p.events[2],0)
        p.rates[4] = 1.e-8
        p.collide(1.e-9)
        p.rebin(g)
        self.assertEqual(p.count+p.ion_count,0)
        self.assertEqual(p.events[3],p.n)

    def test_two_species_crossings(self):
        g = grid()
        g.build(np.arange(g.parents)==62)
        p = plasma(g)
        p.data[:,0] = p.data[:,8] = 1.999e-6
        p.data[:,3] = 1.e7
        p.data[:,11] = -1.e7
        p.rebin(g)
        z = np.zeros((g.n,3))
        J = p.push(g,z,z,2.e-16)
        self.assertGreater(p.crossings,0)
        self.assertLess(p.error,1.e-13)
        self.assertAlmostEqual((g.volume@J[:,0])/(-e*p.total*2.e7),1.)

    def test_gauss_descent(self):
        g = grid()
        g.build(np.arange(g.parents)==62)
        p = plasma(g)
        wave = LeafWave(g,{})
        wave.u[:,:,:3] = np.random.default_rng(101).normal(size=wave.u[:,:,:3].shape)
        relax(wave,p,32)
        self.assertGreater(p.before,0.)
        self.assertLess(p.after,.6*p.before)

    def test_field_and_debye(self):
        g = grid()
        wave = LeafWave(g,dict(field_amr=True,pic_K=300.))
        gas = SimpleNamespace(cloud=SimpleNamespace(maxwell=wave),temp=np.ones(g.n),ne=np.zeros(g.n))
        wave.u[62,0,2] = 1.
        self.assertGreater(g.wave_score(gas)[62],g.threshold)
        wave.u.fill(0.)
        self.assertEqual(g.wave_score(gas).max(),0.)
        wave.pic = plasma(g)
        self.assertTrue(np.all(g.wave_score(gas)>g.threshold))

    def test_wall_exact(self):
        D = np.array([1.,2.,3.])
        w = np.array([1.,2.,.5])
        v = 4.
        # Integrate C' = (w C - flux)/D back from C_wall=1.
        C0 = (w+v)/w-v/w*np.exp(-.5*w/D)
        np.testing.assert_allclose(fitted_wall(v,D,.5,w)*C0,w+v)
        np.testing.assert_allclose(fitted_wall(v,D,.5,0*w),1/(1/v+.5/D))

    def test_reserve(self):
        cfg = short_case()[1]['coupled']
        opt = cfg['series']
        before = pic_buffers(cfg)
        opt.update(ions=True,mcc=True,impact_m2=1.e-20)
        self.assertEqual(pic_buffers(cfg)['pic_pairs'],8*before['pic_pairs'])
        for bad in (dict(ions=False),dict(cx_m2=-1.),dict(gauss_steps=65),dict(ion_u=0.)):
            with self.assertRaises(ValueError):
                pulsefilm.validate(dict(cfg,series=dict(opt,**bad)))
