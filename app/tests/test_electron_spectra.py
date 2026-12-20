"""Limits for drift-free moments, sampling, node adaptation and isolated lines."""
import unittest
import numpy as np
from scipy.constants import k,m_e
from electron_spectra import Diagnostics,sample
from tests.test_spectral_window import settings,grid,plasma,validate
from spectral_window import redistribute,update_stark
from local_lines import gas_fields
from photo_pairs import levels,capacity


class ElectronSpectra(unittest.TestCase):
    def test_cold_beam(self):
        p = plasma(grid(3))
        p.data[:,3:6] = [3.e6,1.e5,0.]
        moments,h = sample(p,np.array([1.,10.,50.]))
        np.testing.assert_allclose(moments[:,4],0.,atol=1.e-20)
        np.testing.assert_allclose(h[:,2,0],p.electrons)
        np.testing.assert_allclose(h[:,:,1].sum(),.5*m_e*(9.e12+1.e10)*p.electrons.sum())

    def test_weighted_temperature(self):
        p = plasma(grid(3))
        p.data[:,6] = 0.
        p.data[:2,6] = 1.
        p.data[:2,:3] = 0.
        p.data[:2,15] = [1.,3.]
        p.data[:2,3] = [1.e6,3.e6]
        m,h = sample(p,np.array([5.]))
        self.assertAlmostEqual(m[0,1],2.5e6)
        self.assertAlmostEqual(m[0,4],m_e*.75e12/(3*k))
        self.assertEqual(m[1:].sum(),0.)
        np.testing.assert_allclose(h[0,:,0],[1.,3.])
        thermal = 1.5*k*m[0,4]*4
        np.testing.assert_allclose(h[:,:,1].sum(),thermal+2*m_e*m[0,1]**2)

    def test_temporal_history(self):
        p = plasma(grid(3))
        d = Diagnostics(dict(gas_eedf=[1.,10.],gas_sample=2))
        for i in range(10):
            p.data[:,3] = i*5.e5
            d.observe(p)
            d.step += 1
            d.time += 1.e-12
        history = d.summary(p)['frames']
        self.assertEqual([x['step'] for x in history],[0,6,8,10])
        self.assertEqual(len(d.summary(p)['frames']),4)
        self.assertAlmostEqual(history[0]['bins'][0][0],p.total)
        self.assertAlmostEqual(history[-1]['bins'][-1][0],p.total)

    def test_isolation(self):
        rows = [[1,1.e16,12500,300,.1,10**20],[1,1.e16,12500,900,.3,10**20]]
        s = settings(gas_stark=rows,gas_local_te=True)
        validate(s,{})
        p = plasma(grid(3),**s)
        spec = p.fluids.spectrum
        p.electrons[:] = 0.
        p.electrons[:2] = p.grid.volume[:2]*6.e26
        T = np.zeros(p.grid.n)
        T[:2] = [300,600]
        update_stark(spec,p,T)
        self.assertAlmostEqual(spec.max_ratio[0],1.2)
        self.assertEqual(spec.violations[0],1)
        self.assertEqual(spec.clamped[0],0)
        self.assertAlmostEqual(spec.electric[1,0]/spec.electric[0,0],2.)

    def test_repeated_node_transfer(self):
        a = np.arange(2*6*17,dtype=float).reshape(1,2,6,17)
        count = a.sum(-1)
        moment = (a*np.linspace(-1,1,17)).sum(-1)
        for N in (33,65,33,17,9):
            a = redistribute(a,np.ones(2),N)
            self.assertTrue((a>=0).all())
            np.testing.assert_allclose(a.sum(-1),count)
            np.testing.assert_allclose((a*np.linspace(-1,1,N)).sum(-1),moment)

    def test_nodes(self):
        g = grid(3)
        f = plasma(g,**settings(gas_nodes=9,gas_max_nodes=65,gas_adaptive=True,gas_prd=.5)).fluids
        spec = f.spectrum
        a = np.ones((g.n,4))
        fields = gas_fields(f)
        def run():
            spec.solve(g,a,a*1.e5,None,None,fields=fields,upper=a*100)
            self.assertEqual(spec.history.shape[-1],spec.nodes)
            self.assertEqual(len(spec.escaped),spec.nodes*4)
        run()
        self.assertEqual(spec.nodes,17)
        fields[0,1] *= 100
        run()
        self.assertEqual(spec.nodes,65)
        self.assertGreater(spec.limited,0)
        fields[:,1] = fields[0,1]
        run()
        self.assertEqual(spec.nodes,33)

    def test_scan_layout(self):
        self.assertEqual(list(levels(4097)),[(0,4097,65),(4097,65,2),(4162,2,1)])
        self.assertEqual(capacity(4097*128),4165*4)

    def test_bad_options(self):
        for option in (dict(gas_local_te=True,gas_te_K=1000),dict(gas_eedf=[1,1]),
                       dict(gas_sample=0),dict(gas_max_nodes=33),dict(gas_adaptive=True,gas_max_nodes=17),
                       dict(gas_stark=[[1,1.e16,12500,5000,.2,-1]])):
            with self.assertRaises(ValueError):
                validate(settings(**option),{})
