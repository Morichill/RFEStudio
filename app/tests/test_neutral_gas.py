"""Synthetic neutral mixtures and closed PIC–CR energy budgets in SI."""
from pathlib import Path
from types import SimpleNamespace
import unittest,sys
import numpy as np
from scipy.constants import e,m_e,h,c,atomic_mass
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_kinetic_pic import grid,plasma
from tests.test_leaf_wave import short_case
from excitation import Excitation
from face_ampere import Stokes
from leaf_wave import LeafWave
from amr_device import LeafIndex
from kinetic_gpu import batch_size
from neutral_gas import prepare,BathTemperatures
import energy_audit,mixture,pulsefilm


def bath(n=1e23):
    return [n,0.,0.,2.,0.,0.,0.,.01,0.,1.]


def options():
    return dict(species=[['A',4.,1.,1],['B',40.,1.,1]],neutral_gases=[bath(),bath()])


def bridge(up=True,limited=False):
    g = grid(3)
    s = dict(cr_transition=1,neutral_gases=[bath()],pic_heat=True)
    gap = 2.
    cr = Excitation(dict(transitions=[[0.,gap*e/(100*h*c),1,1,1e7,0,.04]],upsilon=[.1]),g.n)
    s['neutral_tables'] = [dict(excitation=dict(kind='EXCITATION',threshold=gap,data=[[2.,0.],[3.,1e-14],[100.,1e-14]]))]
    w = LeafWave(g,s)
    p = w.pic = plasma(g,**s)
    p.data[:,3] = np.sqrt(2*e*10/m_e)
    p.rebin(g)
    w.restart()
    gas = SimpleNamespace(cr=cr,area=g.area*g.weight,mass=np.ones(g.n),state=lambda:None)
    cr.values[:,0 if up else 1] = (1e-3 if limited else 1.e5)*p.data[0,15]/gas.area
    prepare(p,gas)
    p.collide(1.e-7)
    p.rebin(g)
    w.deposit(gas)
    return w,cr


class NeutralTests(unittest.TestCase):
    def test_ion_origin(self):
        g = grid(3)
        opt = options()
        opt['neutral_gases'][1][2] = 1.e-14
        p = plasma(g,pic_slots=2,**opt)
        p.data[:p.n,3] = np.sqrt(20*e/m_e)
        p.collide(1.e-10)
        p.rebin(g)
        self.assertEqual(p.bath[:,13].sum(),p.n)
        self.assertTrue((p.kind[p.n:]==1).all())
        np.testing.assert_allclose(p.mi[p.n:]/atomic_mass,40.)
        self.assertAlmostEqual((p.ke+p.ledger[2])/(p.total*e),10.)

    def test_competing_rates(self):
        g = grid(8)
        opt = options()
        for i,row in enumerate(opt['neutral_gases']):
            row[1] = (1+2*i)*1.e-18
        p = plasma(g,ppc=32,**opt)
        p.data[:,3] = 1e6
        p.collide(2.5e-12)
        a,b = p.bath[:,4:6].sum(axis=0)
        self.assertAlmostEqual((a+b)/p.n,1-np.exp(-1.),delta=.015)
        self.assertAlmostEqual(b/(a+b),.75,delta=.015)

    def test_table_override(self):
        opt = options()
        opt['neutral_tables'] = [{},dict(elastic=dict(kind='ELASTIC',threshold=0.,data=[[0.,1.e-14],[10.,1.e-14]]))]
        p = plasma(grid(3),**opt)
        p.data[:,3] = 1.e6
        p.collide(1.e-10)
        self.assertEqual(p.bath[:,5].sum(),p.n)
        p.data[:,3] = 1.e7
        p.collide(1.e-10)
        self.assertEqual(p.bath[:,5].sum(),p.n)

    def test_ion_recoil(self):
        g = grid(4)
        opt = options()
        opt['neutral_gases'][0][5] = 1.e-14
        p = plasma(g,ppc=32,pic_heat=True,**opt)
        p.data[:,11] = 1e5
        p.rebin(g)
        before = p.ki
        p.collide(1.e-10)
        p.rebin(g)
        self.assertAlmostEqual((p.ki+p.release.sum())/before,1.)
        for i,m in enumerate((4.,40.)):
            v = p.data[p.kind==i,11:14]
            self.assertAlmostEqual((v*v).sum(axis=1).mean()/1.e10,(m*m+16)/(m+4)**2,delta=.03)

    def test_inelastic_threshold(self):
        row = bath()
        row[6:8] = 1.e-14,1.
        p = plasma(grid(3),neutral_gases=[row])
        for E,count in ((1.,0),(3.,p.n)):
            p.data[:,11] = np.sqrt(2*E*e/p.mass)
            p.collide(1.e-9)
            self.assertEqual(p.bath[:,9].sum(),count)
        self.assertAlmostEqual(p.bath[:,10].sum()/(p.total*e),1.)

    def test_cr_up(self):
        w,cr = bridge()
        self.assertAlmostEqual(w.cr_J/(e*w.pic.total),2.,places=8)
        self.assertAlmostEqual(w.pic.ke/(e*w.pic.total),8.)
        self.assertEqual(w.heat,0.)
        self.assertLess(mixture.audit(w)['relative'],1e-10)

    def test_cr_down(self):
        w,cr = bridge(False)
        self.assertAlmostEqual(w.cr_J/(e*w.pic.total),-2.,places=8)
        self.assertAlmostEqual(w.pic.ke/(e*w.pic.total),12.)
        self.assertLess(mixture.audit(w)['relative'],1e-10)

    def test_cr_guard(self):
        w,cr = bridge(limited=True)
        self.assertTrue((cr.values>=0).all())
        self.assertGreater(w.channels[7],0)
        self.assertEqual(w.cr_J,0.)

    def test_temperature_relaxation(self):
        rows = [bath()+[900.,1.e-18,0.,1.],bath()+[300.,1.e-18,0.,1.]]
        state = BathTemperatures(rows,np.array([4.,40.])*atomic_mass,1e-16)
        state.step(1e-5)
        np.testing.assert_allclose(state.temp,[600.,600.])

    def test_neutral_internal_energy(self):
        rows = [bath()+[500.,0.,1.e-18,.05]]*2
        state = BathTemperatures(rows,np.array([4.,40.])*atomic_mass,1e-16)
        state.step(1.e-9)
        self.assertGreater(state.internal,0.)
        self.assertAlmostEqual(state.summary()['thermal_change_J']/state.internal,-1.)

    def test_mechanical_conversion(self):
        rng = np.random.default_rng(2)
        m = rng.random(24)
        v,w = rng.normal(size=(2,24,3))
        heat = np.full(24,20.)
        before = energy_audit.kinetic(m,v)+heat
        energy_audit.convert(heat,m,v,w)
        np.testing.assert_allclose(energy_audit.kinetic(m,w)+heat,before)
        with self.assertRaises(ArithmeticError):
            energy_audit.convert(heat,m,v,100*w)

    def test_nonclosure_detected(self):
        report = energy_audit.combined(1.,{'gas':.45,'thermal':.4,'radiation':.15},None,True)
        self.assertLess(report['relative'],1.e-15)
        with self.assertRaises(ArithmeticError):
            energy_audit.combined(1.,{'gas':.45,'thermal':.4},None,True)

    def test_split_absorption(self):
        g = grid()
        w = LeafWave(g,dict(pml=1,face_ampere=True,probe_Vm=1000.))
        w.pic = plasma(g)
        w.stokes = Stokes(w)
        w.restart()
        for _ in range(10):
            w.stokes.step(w,np.zeros((g.n,3)),.5*w.faces.dt)
        self.assertGreater(w.pml_J,0.)
        self.assertLess(w.energy(),w.start)
        self.assertLess(w.pic.after,1.e-15)
        self.assertAlmostEqual((w.energy()+w.wave_loss)/w.start,1.)

    def test_leaf_queries(self):
        g = grid()
        g.build(np.arange(g.parents)%3==0)
        compact = LeafIndex(g)
        points = tuple(np.indices(g.ids.shape))
        np.testing.assert_array_equal(compact[points],g.ids)
        self.assertLess(compact.keys.nbytes,g.ids.nbytes)

    def test_batch_limits(self):
        self.assertEqual(batch_size(3,30,5,0,0),5)
        self.assertLess(batch_size(8000,1000000,1024,12,40000),batch_size(10,40,1024,0,0))

    def test_validation(self):
        cfg = short_case()[1]['coupled']
        s = cfg['series']
        s.update(ions=True,mcc=True,**options())
        pulsefilm.validate(cfg)
        for bad in (dict(cr_transition=1),dict(neutral_gases=[bath()]),dict(neutral_gases=[bath(),[-1]*10]),dict(closed_energy=True)):
            with self.assertRaises(ValueError):
                pulsefilm.validate(dict(cfg,series=dict(s,**bad)))
