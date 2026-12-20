"""Analytic limits of the multispecies PIC and face Maxwell paths."""
import sys,unittest
from pathlib import Path
import numpy as np
from scipy.constants import e,m_e,atomic_mass
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_kinetic_pic import grid,plasma
from tests.test_lxcat import TEXT
from tests.test_leaf_wave import short_case
from face_ampere import Stokes,circulation
from leaf_wave import LeafWave
from pic_pairs import match
import mixture,lxcat,pulsefilm


MIX = [['He',4.,3.,1],['Ar',40.,1.,2]]


class MixtureTests(unittest.TestCase):
    def test_loading(self):
        g = grid(3)
        for ppc in (4,6,10):
            p = plasma(g,ppc=ppc,species=MIX,z_max=2,ion_K=500,pic_K=10000)
            np.testing.assert_allclose(p.inventory/p.total,[[.6,.6],[.2,.4]],rtol=1e-12)
            np.testing.assert_allclose(p.charge,0.,atol=1e-30)
            for d in (0,8):
                np.testing.assert_allclose(p.data[:,15-d]@p.data[:,d+3:d+6],0.,atol=1.e-7)

    def test_specific_charge(self):
        g = grid(3)
        p = plasma(g,species=MIX,z_max=2)
        E = np.ones((g.n,3))
        p.push(g,E,0*E,1.e-16)
        np.testing.assert_allclose(p.data[:,11]*atomic_mass/(1.e-16*e),np.where(p.kind,.05,.25))

    def test_pair_energy(self):
        g = grid(3)
        p = plasma(g,species=MIX,z_max=2,coulomb=True,pic_K=4.e4,ion_K=500.)
        def momentum():
            return (p.mi*p.data[:,7])@p.data[:,11:14]+m_e*(p.data[:,15]@p.data[:,3:6])
        initial = p.ke+p.ki
        start = momentum()
        match(p,1.e-14)
        p.rebin(g)
        np.testing.assert_allclose(momentum(),start,atol=1.e-31)
        self.assertAlmostEqual((p.ke+p.ki)/initial,1.,places=13)

    def test_deexcitation(self):
        g = grid(3)
        row = lxcat.preview(dict(text=TEXT.replace('IONIZATION','EXCITATION').replace('1e-20','1e-15')))['rows'][1]
        p = plasma(g,excited_fraction=1.,lxcat=dict(excitation=row))
        p.data[:,3] = np.sqrt(4*e/m_e)
        p.collide(1.e-10)
        p.rebin(g)
        self.assertEqual(p.ledger[0],p.n)
        self.assertAlmostEqual(p.ke/(p.total*e),7.)
        self.assertAlmostEqual(p.ledger[3]/(p.total*e),-5.)

    def test_opal_median(self):
        g = grid(6)
        p = plasma(g,ppc=32,opal_eV=4.,threshold_eV=10.,impact_m2=1.e-15,pic_slots=2)
        p.data[:p.n,3] = np.sqrt(100*e/m_e)
        p.collide(1.e-10)
        p.rebin(g)
        secondary = .5*m_e*np.sum(p.data[p.n:,3:6]**2,axis=1)/e
        self.assertLessEqual(secondary.max(),20.)
        self.assertAlmostEqual(np.median(secondary),4*np.tan(.5*np.arctan(5)),delta=.16)
        self.assertAlmostEqual((p.ke+p.ledger[2])/(p.total*e),50.)

    def test_screening(self):
        ne = np.array([1.e18,1.e30])
        log,ef = mixture.screen(ne,300.,m_e,np.array([1.e6,1.e6]),1.)
        self.assertGreater(log[0],log[1])
        self.assertAlmostEqual(ef[1]/ef[0]/1.e8,1.)

    def test_blocking(self):
        g = grid(3)
        p = plasma(g,dense_pairs=True,coulomb=True,pic_K=10.,ion_K=0.)
        p.data[:,7] *= 1.e10
        p.data[:,15] *= 1.e10
        p.rebin(g)
        match(p,1.e-17)
        self.assertEqual(p.ledger[7],p.n+p.n//2)

    def test_discrete_div_curl(self):
        g = grid()
        g.build(np.arange(g.parents)==62)
        C = circulation(g)
        b = np.random.default_rng(3).normal(size=3*g.n)
        np.testing.assert_allclose(g.incidence@((C@b)/g.face_area),0.,atol=1.e-20)

    def test_face_charge(self):
        g = grid()
        g.build(np.arange(g.parents)==62)
        w = LeafWave(g,dict(face_ampere=True))
        p = w.pic = plasma(g)
        p.data[0,:3] = [1.999e-6,2.2e-6,2.2e-6]
        p.data[0,3] = 1.e7
        p.rebin(g)
        w.stokes = Stokes(w)
        h = 2.e-16
        zero = np.zeros((g.n,3))
        p.push(g,zero,zero,h)
        w.stokes.step(w,zero,h)
        self.assertLess(p.after,1.e-12)
        np.testing.assert_allclose(w.stokes.rho(),p.charge/g.volume,atol=2.e-12)

    def test_projection(self):
        g = grid(3)
        w = LeafWave(g,dict(energy_projection=True))
        p = w.pic = plasma(g,pic_K=1.e4)
        w.stokes = Stokes(w)
        w.restart()
        before = p.ke
        momentum = p.data[:,15]@p.data[:,3:6]
        w.work = .01*before
        mixture.project(w)
        self.assertAlmostEqual(p.ke/before,.99)
        np.testing.assert_allclose(p.data[:,15]@p.data[:,3:6],momentum,atol=1.e-7)
        w.work = before
        with self.assertRaises(ValueError):
            mixture.project(w)

    def test_recombination_energy(self):
        g = grid(3)
        for local in (True,False):
            p = plasma(g,local_pairs=local,pic_heat=True,ion_K=4000,pic_K=1.e4,alpha_m3s=1.e-8)
            energy = p.ke+p.ki
            zero = np.zeros((g.n,3))
            p.push(g,zero,zero,1.e-9)
            self.assertAlmostEqual(p.release.sum()/energy,1.)
            self.assertAlmostEqual(p.ledger[4]/energy,1.)
            self.assertEqual(p.ki+p.ke,0.)

    def test_species_ladder(self):
        g = grid(3)
        s = [['X',4.,1.,1,3.,1e-15,5.,0.,8.,0.],['Y',12.,1.,1]]
        p = plasma(g,species=s,z_max=2,ion_cross=[0.,0.,0.])
        p.data[:,3] = np.sqrt(40*e/m_e)
        match(p,1.e-8)
        p.rebin(g)
        self.assertEqual(p.histogram[:2],[p.n//2,p.n//2])
        np.testing.assert_array_equal(p.data[:,14],2-p.kind)
        self.assertAlmostEqual(p.ledger[9]/(p.total*e),1.5)

    def test_energy_receivers(self):
        from types import SimpleNamespace
        g = grid(3)
        w = LeafWave(g,dict(pic_heat=True))
        p = w.pic = plasma(g,pic_heat=True)
        p.data[:2,2] = 1.e-11
        p.data[:2,5] = -1.e6
        p.rebin(g)
        w.restart()
        zero = np.zeros((g.n,3))
        p.push(g,zero,zero,1.e-16)
        w.deposit(SimpleNamespace(mass=np.zeros(g.n)))
        w.absorb(np.ones(g.nr))
        report = mixture.audit(w)
        self.assertGreater(report['target_J'],0.)
        self.assertLess(report['relative'],1.e-12)
        w.target_J *= .5
        self.assertGreater(mixture.audit(w)['relative'],.4)

    def test_bad_options(self):
        cfg = short_case()[1]['coupled']
        cfg['series'].update(ions=True,mcc=True)
        for opt in (dict(species=MIX),dict(species=MIX*2,z_max=2,ppc=8),
                    dict(species=[['H',1,0,1]]),dict(excited_fraction=.5),
                    dict(dense_pairs=True),dict(energy_projection=True),dict(face_ampere=True,gauss_steps=2)):
            with self.assertRaises(ValueError):
                pulsefilm.validate(dict(cfg,series=dict(cfg['series'],**opt)))
