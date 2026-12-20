"""Synthetic cross sections, collision invariants, local current and thermal ledgers."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
from scipy.constants import e,m_e
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lxcat
from pic_pairs import scatter,match
from tests.test_kinetic_pic import plasma,grid
from tests.test_leaf_wave import short_case
from leaf_wave import LeafWave
import pulsefilm

TEXT = """DATABASE: synthetic
ELASTIC
X
2.5e-5
COLUMNS: Energy (eV) | Cross section (m2)
-----
0 2D-20
10 4e-20
-----
IONIZATION
X -> X+
5
-----
5 0
10 1e-20
-----
"""


class ExtendedPIC(unittest.TestCase):
    def test_text(self):
        rows = lxcat.preview(dict(text='\ufeff'+TEXT,name='demo.txt'))['rows']
        self.assertIn('synthetic',rows[0]['source'])
        forward = TEXT.replace('IONIZATION','EXCITATION').replace('X -> X+\n5','X <-> X*\n5 3')
        self.assertIn('forward only',lxcat.preview(dict(text=forward))['rows'][1]['target'])
        with self.assertRaises(ValueError):
            lxcat.preview(dict(text=TEXT.replace('m2','cm2')))
        xs = lxcat.pack(dict(lxcat=dict(elastic=rows[0],impact=rows[1])))
        np.testing.assert_allclose(lxcat.sigma(xs,0,np.array([0.,5.,10.,11.])),[2e-20,3e-20,4e-20,0.])
        np.testing.assert_allclose(lxcat.sigma(xs,2,np.array([1.,5.,7.5,10.,11.])),[0.,0.,5e-21,1e-20,0.])

    def test_bad_cross_sections(self):
        for change in ['0 1','10 -1','10 nan','10 1 2','inf 1','10 3e-15 cm2']:
            with self.assertRaises(ValueError):
                lxcat.preview(dict(text=TEXT.replace('10 4e-20',change)))
        with self.assertRaises(ValueError):
            lxcat.preview(dict(text=TEXT.rstrip()[:-5]))
        row = lxcat.preview(dict(text=TEXT))['rows'][0]
        with self.assertRaises(ValueError):
            lxcat.validate({'impact':row})

    def test_excitation(self):
        g = grid(3)
        row = lxcat.preview(dict(text=TEXT.replace('IONIZATION','EXCITATION').replace('1e-20','1e-15')))['rows'][1]
        p = plasma(g,pic_heat=True,lxcat=dict(excitation=row))
        p.data[:,3] = np.sqrt(2*9*e/m_e)
        p.collide(1.e-12)
        p.rebin(g)
        self.assertEqual(p.stats[7],p.n)
        self.assertAlmostEqual(p.release.sum()/(e*p.total),5.)
        self.assertAlmostEqual(p.ke/(e*p.total),4.)

    def test_coulomb_invariants(self):
        rng = np.random.default_rng(3322)
        v,w = rng.normal(size=(2,500,3))
        ma,mb = rng.uniform(.1,10.,size=(2,500))
        a,b = scatter(v,w,ma,mb,np.full(500,.08),rng.normal(size=500),rng.uniform(0,2*np.pi,500))
        self.assertGreater(np.linalg.norm(a-v),1.)
        np.testing.assert_allclose(ma[:,None]*(a-v)+mb[:,None]*(b-w),0.,atol=1.e-13)
        np.testing.assert_allclose(ma@(a*a-v*v).sum(axis=1)+mb@(b*b-w*w).sum(axis=1),0.,atol=2.e-12)

    def test_small_angles(self):
        n = 40000
        rng = np.random.default_rng(499)
        v = np.tile([0.,0.,1.],(n,1))
        a,b = scatter(v,0*v,np.ones(n),np.ones(n),np.full(n,1.e-4),
                      rng.normal(size=n),rng.uniform(0,2*np.pi,n))
        # 1 - cos(theta) approaches 2*variance at small variance.
        self.assertAlmostEqual(np.mean(1-(a-b)[:,2])/2.e-4,1.,delta=.03)

    def test_charge_ladder(self):
        g = grid(3)
        p = plasma(g,z_max=4,ion_thresholds=[2.,3.,4.],ion_cross=[1.e-15]*3)
        p.data[:,3] = np.sqrt(2*100*e/m_e)
        for z in range(2,5):
            match(p,1.e-8)
            p.rebin(g)
            self.assertEqual(p.histogram[z-1],p.n)
            self.assertAlmostEqual((p.ke+p.stats[6])/(p.total*e),100.)
            self.assertLess(abs(p.charge).sum()/(p.total*e),1.e-12)
            p.tick += 1
        p.rates[4] = 1.e-8
        for z in (3,2,1,0):
            match(p,1.e-8)
            p.rebin(g)
            self.assertEqual(p.ion_count,p.n if z else 0)
            self.assertLess(abs(p.charge).sum()/(p.total*e),1.e-12)
        self.assertEqual(p.count,0)

    def test_local_recombination(self):
        g = grid(3)
        p = plasma(g,local_pairs=True,alpha_m3s=1.e-8)
        # Every electron's original ion is in a distinct leaf.
        p.data[:,8:11] = np.roll(p.data[:,8:11],8,axis=0)
        p.rebin(g)
        match(p,1.e-8)
        self.assertEqual(p.stats[5],p.n)
        self.assertFalse(p.data[:,6].any())

    def test_multicharge_force(self):
        g = grid(3)
        p = plasma(g)
        p.data[:,14] = 3
        p.data[:,15] *= 3
        p.rebin(g)
        p.push(g,np.ones((g.n,3)),np.zeros((g.n,3)),1.e-16)
        np.testing.assert_allclose(p.data[:,11:14],3*e*1.e-16/p.mass,rtol=1.e-12)

    def test_split_face(self):
        g = grid()
        g.build(np.arange(g.parents)==62)
        p = plasma(g)
        p.data[0,:3] = [1.999e-6,2.2e-6,2.2e-6]
        p.data[0,3] = 1.e7
        p.rebin(g)
        before = p.charge
        zeros = np.zeros((g.n,3))
        h = 2.e-16
        p.push(g,zeros,zeros,h)
        self.assertEqual(np.count_nonzero(p.current),1)
        np.testing.assert_allclose(p.charge-before,h*(g.incidence@p.current),atol=1.e-30)

    def test_wall_transfer(self):
        g = grid(3)
        wave = LeafWave(g,dict(pic_heat=True))
        p = wave.pic = plasma(g,pic_heat=True)
        p.data[0,2] = 1.e-10
        p.data[0,5] = -1.e6
        p.rebin(g)
        zero = np.zeros((g.n,3))
        p.push(g,zero,zero,2.e-16)
        wave.deposit(SimpleNamespace(mass=np.zeros(g.n)))
        amount = wave.absorb(np.ones(g.nr))
        self.assertAlmostEqual(amount.sum()/(.5*m_e*1.e12*p.data[0,15]),1.)
        self.assertFalse(wave.surface.any())

    def test_gas_transfer(self):
        g = grid()
        wave = LeafWave(g,dict(pic_heat=True))
        p = wave.pic = plasma(g,pic_heat=True,cx_m2=1.e-15)
        p.data[:,11] = 1.e5
        p.rebin(g)
        energy = p.ki
        p.collide(1.e-12)
        gas = SimpleNamespace(area=g.area*g.weight,mass=np.ones(g.n),eh=np.zeros(g.n),state=lambda:None)
        wave.deposit(gas)
        self.assertAlmostEqual((gas.area@gas.eh)/energy,1.)
        self.assertAlmostEqual(wave.heat/energy,1.)

    def test_inputs(self):
        cfg = short_case()[1]['coupled']
        cfg['series'].update(ions=True,mcc=True)
        for opt in [dict(z_max=5),dict(ion_cross=[1]),dict(ln_lambda=0.),dict(lxcat={'bad':5})]:
            with self.assertRaises(ValueError):
                pulsefilm.validate(dict(cfg,series=dict(cfg['series'],**opt)))
