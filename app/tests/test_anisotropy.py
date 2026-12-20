"""Analytic particle ensembles and independent frequency meshes."""
import unittest
import numpy as np
from scipy.constants import e,k,m_e
from tests.test_spectral_window import settings,grid,plasma,validate
from electron_spectra import sample
from local_lines import gas_fields


def ensemble(v,w,table=False):
    s = settings(gas_local_te=True,gas_tensor=True,gas_rates=True)
    s['neutral_gases'][0][2:4] = [1.e-20,2.]
    if table:
        s['neutral_tables'] = [dict(impact=dict(kind='IONIZATION',threshold=2.,data=[[2.,0.],[6.,4.e-20]])),{}]
    p = plasma(grid(3),**s)
    p.data[:,6] = 0.
    a = p.data[:len(w)]
    a[:,6] = 1.
    a[:,:3] = 0.
    a[:,15] = w
    a[:,3:6] = v
    out = {}
    sample(p,(),out)
    return p,out


class Moments(unittest.TestCase):
    def test_isotropic(self):
        _,a = ensemble(np.vstack((np.eye(3),-np.eye(3)))*1.e6+4.e6,np.ones(6))
        np.testing.assert_allclose(a['principal_K'][0],np.full(3,m_e*1.e12/(3*k)))
        self.assertAlmostEqual(a['anisotropy'][0],0.)
        self.assertEqual(a['temperature_se_K'][0],0.)

    def test_rotated(self):
        _,a = ensemble([[1.e6,-1.e6,0],[-1.e6,1.e6,0]],[1.,1.])
        np.testing.assert_allclose(a['tensor_K'][0],np.array([1.,1.,0.,-1.,0.,0.])*1.e12*m_e/k)
        self.assertAlmostEqual(a['anisotropy'][0],1.)

    def test_weights(self):
        _,a = ensemble([[0,0,0],[4.e5,0,0]],[1.,3.])
        self.assertAlmostEqual(a['effective'][0],1.6)
        self.assertAlmostEqual(a['temperature_se_K'][0],np.sqrt(12/.6)*1.e10*m_e/(3*k))

    def test_single(self):
        _,a = ensemble([[0,1.e6,0]],[3.])
        self.assertEqual(a['temperature_se_K'][:2],[None,None])
        self.assertIsNone(a['rates'][0]['se_m3s'][0])

    def check_rate(self,table):
        v = np.sqrt(2*e/m_e)
        p,a = ensemble([[v,0,0],[2*v,0,0]],[1.,3.],table)
        r = next(x for x in a['rates'] if x['channel']=='G1 impact')
        high = 2*v*(2 if table else 1)*1.e-20
        self.assertAlmostEqual(r['coefficient_m3s'][0]/high,.75)
        self.assertAlmostEqual(r['se_m3s'][0]/high,np.sqrt(.75*.25/.6))
        self.assertAlmostEqual(r['events_s']/(high*3*p.s['neutral_gases'][0][0]),1.)
        self.assertAlmostEqual(r['rate_m3s'][0]*p.grid.volume[0]/r['events_s'],1.)

    def test_threshold(self):
        self.check_rate(False)

    def test_lxcat(self):
        self.check_rate(True)

    def test_grid_requirement(self):
        with self.assertRaises(ValueError):
            validate(settings(gas_independent=True),{})

    def test_independent_memory(self):
        g = grid(3)
        f = plasma(g,**settings(gas_nodes=9,gas_max_nodes=65,gas_independent=True,
                   gas_adaptive=True,gas_prd=.6,gas_angle=.3,gas_memory_ns=1.)).fluids
        spec = f.spectrum
        fields = gas_fields(f)
        a = np.ones((g.n,4))
        spec.solve(g,a,a*1.e5,None,None,fields=fields,upper=a*100)
        before = spec.previous.copy()
        fields[0,1] *= 100
        spec.solve(g,a*0,a*0,None,None,fields=fields,upper=a*100)
        self.assertGreater(len(set(spec.counts)),1)
        np.testing.assert_allclose(spec.previous,before)
        for j,stride in enumerate(spec.strides):
            self.assertFalse(spec.history[:,j,:,np.arange(spec.nodes)%stride!=0].any())
