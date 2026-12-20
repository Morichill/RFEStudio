"""Leaf field propagation, kinetic electrons and half-cell deposition limits."""
import unittest,sys
from pathlib import Path
import numpy as np
from scipy.constants import c,e,m_e
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from octree import Octree
from leaf_wave import Faces,LeafWave,SPLIT,geometry
from electron_pic import boris,Electrons
from sectionflow import wall_velocity
from tests.test_pulsefilm import train,ignore
import processing,pulsefilm


def grid(n=5):
    return Octree((n,)*3,(1.e-6,)*3,dict(parents=8,threshold=.1),4)


def short_case():
    spec,opt = train(1)
    opt['laser'].update(duration=1.e-5,cool=0.,power=.0001)
    opt['coupled']['series'].update(separate=True,feedback=True,em=True,maxwell=True,
        probe_Vm=1.e3,em_steps=1,leaf_wave=True,pic=True,ppc=4,seed_ne=10**20,pml=1,wall_diffusion=True)
    return spec,opt


class LeafTests(unittest.TestCase):
    def test_constant(self):
        g = grid()
        g.build(np.arange(g.parents)==62)
        f = Faces(g,0)
        rhs = f.rhs(np.ones((g.n,1,6))*SPLIT)
        np.testing.assert_allclose(rhs[g.parent==62],0.,atol=.25)

    def test_upwind(self):
        g = grid()
        j = 62
        u = np.zeros((g.n,6))
        u[j,0] = u[j,4] = 1.
        dy = Faces(g,0).rhs(u[:,None,:]*SPLIT).sum(axis=1)
        np.testing.assert_allclose(dy[j+25,[0,4]],c*1e6)
        np.testing.assert_allclose(dy[j-25,[0,4]],0.)

    def test_pml(self):
        g = grid(9)
        f = Faces(g,3)
        u = np.zeros((g.n,6))
        u[:,0] = u[:,4] = 1.
        v = u[:,None,:]*SPLIT
        # Normal incidence. Only the z-split component is initialized here.
        v.fill(0.)
        v[:,2,:] = u
        i = 9**2+40
        rhs = f.rhs(v)[i].sum(axis=0)
        np.testing.assert_allclose(rhs[[0,4]],-c/(3e-6))
        self.assertEqual(f.sigma[364].max(),0.)

    def test_boris(self):
        v = np.array([[1.e5,2.e5,0.]])
        B = np.array([[0.,0.,2.]])
        h = 2*np.pi*m_e/(2*e*256)
        w = v.copy()
        for _ in range(256):
            w = boris(w,0.,B,h)
        np.testing.assert_allclose(np.linalg.norm(w),np.linalg.norm(v),rtol=2.e-14)
        self.assertLess(np.linalg.norm(w-v)/np.linalg.norm(v),.00032)
        np.testing.assert_allclose(boris(v,1.,0.*B,h),v-e*h/m_e)

    def test_crossing(self):
        g = grid()
        g.build(np.arange(g.parents)==62)
        p = Electrons(g,(np.arange(g.n)==61)*1.e19,np.zeros(g.n),2)
        p.x[:] = np.array([[1.999,2.2,2.2],[.001,2.2,2.2]])*1.e-6
        p.ions[:] = p.x
        p.rebin(g)
        p.v[:,0] = [1.e7,-1.e7]
        zeros = np.zeros((g.n,3))
        j = p.push(g,zeros,zeros,2.e-16)
        self.assertEqual(p.crossings,2)
        self.assertEqual(p.active.sum(),1)
        self.assertEqual(g.parent[p.cell[0]],62)
        self.assertLess(p.error,1.e-14)
        np.testing.assert_allclose(g.volume@j[:,0],-e*p.w[0]*.5e7)

    def test_remap(self):
        from scipy.sparse import csr_matrix
        g = grid()
        w = LeafWave(g,dict(probe_Vm=1.e3))
        energy = w.energy()
        g.build(np.arange(g.parents)==62)
        w.remap(csr_matrix((g.length,(np.arange(g.n),g.parent)),shape=(g.n,g.parents)))
        self.assertAlmostEqual(w.energy()/energy,1.)
        self.assertEqual(len(w.result()['fields']),132)

    def test_resistance(self):
        D = np.array([1.,2.,3.])
        np.testing.assert_allclose(1/wall_velocity(4.,D,.5),.25+.5/D)
        np.testing.assert_allclose(wall_velocity(0.,D,.5),0.)
        np.testing.assert_allclose(wall_velocity(4.,D,0.),4.)

    def test_validation(self):
        c = short_case()[1]['coupled']
        pulsefilm.validate(c)
        for key,value in [('pml',3),('ppc',3),('leaf_wave',False),('maxwell',False)]:
            with self.assertRaises(ValueError):
                pulsefilm.validate(dict(c,series=dict(c['series'],**{key:value})))

    def test_plasma_period(self):
        # Quiet start, no cell crossings. The uniform mode obeys d²E/dt² = -wp² E.
        from scipy.constants import epsilon_0
        g = grid(3)
        omega = 2.e14
        p = Electrons(g,np.full(g.n,omega**2*m_e*epsilon_0/e**2),np.zeros(g.n),2)
        p.x[:] = p.ions[:] = geometry(g)[p.cell]
        E = np.zeros((g.n,3))
        E[:,0] = 1.
        h = 2*np.pi/(omega*128)
        for _ in range(128):
            E -= h/epsilon_0*p.push(g,E,np.zeros_like(E),h)
        np.testing.assert_allclose(E[:,0],1.,atol=2.e-5)
        self.assertEqual(p.crossings,0)

    def test_drude_heat(self):
        from types import SimpleNamespace
        g = grid()
        wave = LeafWave(g,dict(probe_Vm=17.,em_steps=4))
        z = np.zeros_like(wave.j)
        gas = SimpleNamespace(ne=np.full(g.n,1.e24),cfg=dict(collision_Hz=2.e13),
                              state=lambda:None,area=g.area,ee=np.zeros(g.n),gpu=None)
        cloud = SimpleNamespace(progress=None,dust=z,mom=z)
        wave.advance(gas,cloud,z,1.e-15)
        m = wave.result()
        self.assertLess(m['error'],1.e-12)
        self.assertGreater(m['heat_J'],0.)
        self.assertAlmostEqual(gas.ee.sum()*g.area/m['heat_J'],1.)

    def test_coupled(self):
        spec,opt = short_case()
        m = processing.solve(spec,opt,ignore)['series']['records'][0]['maxwell']
        self.assertGreater(m['pic_count'],0)
        self.assertGreater(m['kinetic_J'],0.)
        self.assertLess(m['continuity'],1.e-12)
        self.assertLess(m['error'],1.e-8)
