"""Swisdak limits, adaptive kinetics and selective electron energy exchange."""
import unittest
import numpy as np
from scipy.constants import m_e
from tests.test_anisotropy import ensemble,settings,validate
from electron_spectra import sample
from electron_cr import advance
import cr_device


def tensor(v,b):
    p,_ = ensemble(np.array(v)*1.e6,np.ones(len(v)))
    p.magnetic_T = np.tile(b,(p.grid.n,1))
    out = {}
    sample(p,(),out)
    return out['agyrotropy_Q'][0]


def exchange(dt,fraction,selective):
    v = np.array([[.2,0,0],[.6,0,0],[0.,.9,0.],[-1.8,0,.2],[0.,-1.,-.3]])*1.e6
    w = np.array([3.,1.,2.,1.,2.])
    p,_ = ensemble(v,w)
    p.s.update(gas_cr_fraction=fraction,gas_cr_selective=selective,gas_eedf_cr=True)
    f = p.fluids
    f.progress = None
    data = {}
    m,_ = sample(p,(),data)
    initial = [q[0,5:].copy() for q in f.q]
    advance(f,m,data,dt)
    new = p.data[:len(v),3:6]
    np.testing.assert_allclose(w@new,w@v,rtol=1.e-10,atol=1.e-7)
    loss = .5*m_e*(w@(v*v-new*new)).sum()
    delta = (f.eedf_counts[:,0]-f.eedf_counts[:,1])@np.array([edge[3] for edge in f.edges])
    np.testing.assert_allclose(loss,delta,rtol=1.e-8,atol=1.e-30)
    for before,q in zip(initial,f.q):
        assert np.min(q[0,5:])>=0
        np.testing.assert_allclose(before.sum(),q[0,5:].sum(),rtol=1.e-10)
    return f,new


class GyroCR(unittest.TestCase):
    def test_gyrotropic_anisotropic(self):
        v = np.diag([1.,1.,3.])
        self.assertAlmostEqual(tensor(np.r_[v,-v],[0,0,1]),0.)

    def test_perpendicular_beam(self):
        self.assertAlmostEqual(tensor([[1,0,0],[-1,0,0]],[0,0,1]),1.)

    def test_undefined(self):
        for b in [[0,0,0],[1,0,0]]:
            self.assertIsNone(tensor([[1,0,0],[-1,0,0]],b))

    def test_rotation(self):
        v = np.diag([1.,2.,3.])
        b = np.array([1.,-2.,3.])
        R = np.linalg.qr([[1.,2.,3.],[2.,4.,1.],[3.,5.,1.]])[0]
        q = tensor(np.r_[v,-v],b)
        self.assertAlmostEqual(q,tensor(np.r_[v,-v]@R,b@R))
        parallel = (b**2@np.diag(v)**2)/(b@b)
        self.assertAlmostEqual(q,1.-4*49/((14-parallel)*(14+3*parallel)))

    def test_selective(self):
        a,x = exchange(1.e-13,0,False)
        b,y = exchange(1.e-13,0,True)
        np.testing.assert_allclose(a.eedf_counts,b.eedf_counts)
        self.assertGreater(np.linalg.norm(x-y),1.)

    def test_adapt(self):
        f,_ = exchange(1.e-11,.25,True)
        self.assertGreater(f.cr_retries,0)
        self.assertTrue(1/32<=f.cr_min<1.)
        self.assertTrue(1<f.cr_steps<=32)

    def test_unrestricted(self):
        a,x = exchange(1.e-16,0.,True)
        b,y = exchange(1.e-16,.5,True)
        self.assertEqual(b.cr_retries,0)
        np.testing.assert_allclose(x,y)

    def test_validation(self):
        for value in [-1,1.1,True,float('nan')]:
            with self.assertRaises(ValueError):
                validate(settings(gas_local_te=True,gas_rates=True,gas_eedf_cr=True,gas_cr_fraction=value),{})

    def test_reserve(self):
        s = settings(gas_cr_selective=True)
        a = cr_device.reserve(s,100,1600,6)
        self.assertEqual(a['cr_trial'],24*1600)
        self.assertEqual(a['cr_matrix'],8*100*6*7)
        self.assertLessEqual(cr_device.batch(260)*260*261*8,9<<20)
