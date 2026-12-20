"""Feedback, transport, field, particle and elastic limits."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pulsefilm
import populations
import solidwave
import thermosound
import processing
from tests.test_nanoflow import experiment,ignore,tree


def train(shots=2):
    spec,opt = experiment()
    opt['coupled'].update(shear=[2100.,2600.],series=dict(shots=shots,bins=8,tracers=16,
        gap_ns=1000.,relax_ns=100.,sinter_Hz=1e11,activation_eV=.4,
        fracture_Jkg=3e6,screen_nm=1.))
    return spec,opt


class Repeated(unittest.TestCase):
    def test_feedback(self):
        spec,opt = train()
        result = processing.solve(spec,opt,ignore)
        film = result['series']
        first,second = film['rows']
        self.assertEqual(len(film['spectra']),2)
        np.testing.assert_allclose(first[5:8],second[13:16],rtol=1e-12)
        self.assertEqual(first[9],0.)
        self.assertGreater(second[9],0.)
        self.assertGreater(second[2],0.)
        self.assertLess(second[16],first[16])
        self.assertAlmostEqual(first[3]+second[1]-second[2],second[3])
        for row in film['records']:
            self.assertLess(max(row['energy_error'], row['mass_error']),1e-7)
        self.assertGreater(film['records'][0]['peak_field'],0.)
        self.assertGreater(len(result['cloud']['population']['paths']),0)

    def test_sinter_and_split(self):
        from types import SimpleNamespace as Obj
        _,opt = train()
        c = opt['coupled']
        c['series'].update(activation_eV=0.,fracture_Jkg=1e5)
        gas = Obj(atom=4.65e-26,gpu=None)
        p = dict(tb=[2400.],cp=[1000.],fusion=[4e5],vapor=[3e6])
        for rate,dose,ratio in [(0.,2e5,2.),(1e9,0.,.5)]:
            c['series']['sinter_Hz'] = rate
            film = pulsefilm.Film(c,1e-12)
            nr = len(film.layer)
            film.layer[:,1,:2] = [1e-17,1000]
            film.mass = np.ones(nr)
            pop = Obj(paths=[],deposit=np.zeros_like(film.layer))
            cloud = Obj(rho=2000.,pop=pop,surface=np.zeros((nr,3)))
            film.start(600.,cloud.rho,None)
            film.dose.fill(1e-17*dose)
            film.finish(cloud,gas,p,1e-9,300.,600.,np.ones(nr),0.,ignore)
            np.testing.assert_allclose(film.layer[:,:,1].sum(axis=1),1000*ratio)
            np.testing.assert_allclose(film.layer[:,:,0].sum(axis=1),1e-17,atol=0.)

    def test_screen_limit(self):
        _,opt = train()
        a = opt['coupled']['aerosol']
        layer = np.zeros((5,8,3))
        np.testing.assert_array_equal(pulsefilm.optics(a,layer,1e-12,2000,[500])[:,0],
                                      np.tile([0.,1.,0.],(5,1)))
        layer[:,1,:2] = [1e-18,5000]
        x = pulsefilm.optics(a,layer,1e-12,2000,[500,600])
        np.testing.assert_allclose(x.sum(axis=-1),1.)
        self.assertTrue((x[:,:,2]>0).all())

    def test_series_limit(self):
        _,opt = train()
        for values in [dict(shots=0),dict(powers=[1.]),dict(bins=100),dict(tracers=-1)]:
            cfg = opt['coupled'].copy()
            cfg['series'] = dict(cfg['series'],**values)
            self.assertRaises(ValueError,pulsefilm.validate,cfg)

    def test_histogram(self):
        state = np.zeros((2,8,3))
        state[:,0,:] = [1e-19,1e4,-1e-15]
        state[:,1,:] = [1e-17,100,1e-16]
        new = populations.regroup(state,2000.)
        self.assertEqual(np.count_nonzero(new[0,:,0]),2)
        np.testing.assert_allclose(new.sum(axis=1),state.sum(axis=1))

    def test_contact(self):
        v = np.array([[1.,0.,0.],[-1.,0.,0.]])
        m = np.array([1.,2.])
        p = m@v
        hits = populations.contacts(np.array([[0.,0.,0.],[1.,0.,0.]]),v,np.ones(2),m)
        self.assertEqual(hits,1)
        np.testing.assert_allclose(m@v,p)
        self.assertAlmostEqual(m@(v*v).sum(axis=1),3.)

    def test_coulomb(self):
        g = tree()
        q = np.zeros(g.n)
        q[g.n//2] = 1e-15
        field = populations.solve_field(g,q,10000.)
        self.assertGreater(field[63,0],0.)
        np.testing.assert_allclose(field[61],-field[63],atol=1e-8)
        np.testing.assert_allclose(field[62],0.,atol=1e-8)
        self.assertGreater(field[63,0],populations.solve_field(g,q,1.)[63,0])

    def test_fluid_limit(self):
        cfg = train()[1]['coupled']
        cfg.pop('shear')
        heat = np.zeros((1,5,5,6))
        heat[0,2,2,1] = 1e-12
        args = (cfg,np.array([0.,1e-10]),heat,np.full(6,2000.),np.full(6,2e-6),
                np.array([0,0,1,1,1,1]),2e-6,ignore)
        ref = thermosound.solve(*args)
        result = solidwave.solve(*args,None)
        np.testing.assert_allclose(result['wave'],ref['wave'],rtol=1e-9,atol=1e-9)
        cfg['shear'] = [2100.,2600.]
        heat[0,2,2,1] = 0.
        heat[0,2,1,1] = 1e-12
        elastic = solidwave.solve(*args,None)
        self.assertGreater(np.max(np.asarray(elastic['transverse'])[:,1]),0.)
        self.assertFalse(np.allclose(elastic['wave'],result['wave']))

    def test_shear_interface(self):
        p,v = solidwave.face(1.,0.,.5,0.,2.,4.)
        self.assertAlmostEqual(p-1,1/3)
        self.assertAlmostEqual(v,1/3)
