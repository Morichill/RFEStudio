"""Common-clock dose, regrid timing and conservative multigrain limits."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import interpulse
import populations
import processing
import pulsefilm
import sectionflow
from tests.test_pulsefilm import train,ignore,tree


class Burst(unittest.TestCase):
    def test_rectangles(self):
        s = dict(shots=2,period_ns=.373,powers=[1.,2.])
        t,w = pulsefilm.timeline(s,1e-9,False,1e-9,1)
        mid = .5*(t[1:]+t[:-1])*1e9
        ref = (mid<1).astype(float)+2*((mid>.373)&(mid<1.373))
        np.testing.assert_allclose(w.sum(axis=1)/(np.diff(t)*1e9),ref,atol=1e-10)
        np.testing.assert_allclose(w.sum(axis=0),[1.,2.])

    def test_gaussians(self):
        s = dict(shots=3,period_ns=0.,powers=[.25,.75,2.])
        t,w = pulsefilm.timeline(s,2e-10,True,0.,1)
        self.assertTrue(np.all(np.diff(t)>0))
        np.testing.assert_allclose(w.sum(axis=0),s['powers'])
        np.testing.assert_allclose(w[:,0]*8,w[:,2])
        np.testing.assert_allclose(w,w[::-1],atol=2e-15)

    def test_schedule(self):
        for step in (.01,.005,.0025,.00125,.000625):
            ticks,n = interpulse.schedule(dict(gap_ns=.05,gap_step_ns=step,regrid_ns=.01))
            self.assertEqual(ticks,5)
            self.assertAlmostEqual(n*step,.01)

    def test_drag(self):
        m = np.array([[1.,1.,0.]])
        p = np.array([[[3.,2.,0.],[3.,2.,0.],[0.,0.,0.]]])
        u = np.array([[0.,0.,0.]])
        new,impulse,heat = sectionflow.relax(m,p,np.array([2.]),u,np.array([[1.,2.,0.]]))
        self.assertGreater(new[0,0,0],new[0,1,0])
        np.testing.assert_allclose(new.sum(axis=1)+impulse,p.sum(axis=1))
        self.assertAlmostEqual(.5*(p*p).sum(),.5*(new*new).sum()+.25*(impulse**2).sum()+heat[0])

    def test_magnetic_symmetry(self):
        g = tree()
        q = np.zeros(g.n)
        q[62] = 1e-17
        p = np.zeros((g.n,3))
        p[62,2] = 1.
        cloud = SimpleNamespace(pop=SimpleNamespace(s=dict(screen_nm=1000.,em=True)),
                                dust=p,mom=np.column_stack((np.ones(g.n),np.ones(g.n),q)))
        gas = SimpleNamespace(grid=g)
        _,b = populations.fields(gas,cloud,np.zeros_like(p))
        self.assertGreater(b[63,1],0.)
        np.testing.assert_allclose(b[61],-b[63],atol=1e-25)
        _,comoving = populations.fields(gas,cloud,p)
        np.testing.assert_array_equal(comoving,0.)

    def test_overlap(self):
        spec,opt = train()
        opt['coupled']['series'].update(burst=True,period_ns=.05,separate=True,
                                       em=True,recycle=True,feedback=True)
        result = processing.solve(spec,opt,ignore)
        record, = result['series']['records']
        trace = np.asarray(record['timeline'])
        dt = np.diff(np.r_[0.,trace[:,0]])*1e-9
        self.assertTrue(np.any((trace[:,5]>0)&(trace[:,6]>0)))
        np.testing.assert_allclose(dt@trace[:,5:]*1e6,result['pulse_uJ']/2)
        self.assertGreater(record['recycled_pg'],0.)
        self.assertGreater(record['peak_B_T'],0.)
        self.assertLess(result['energy_error'],1e-7)
        self.assertEqual(record['gap'],[])

    def test_return(self):
        spec,opt = train()
        opt['coupled']['series'].update(continue_plume=True,gap_ns=.05,backheat=True,recycle=True)
        result = processing.solve(spec,opt,ignore)
        first,second = result['series']['records']
        self.assertGreater(first['backheat_pJ'],0.)
        self.assertAlmostEqual(first['budget_uJ']['gap_to_target']*1e6,first['backheat_pJ'])
        self.assertGreater(second['recycled_pg'],0.)
        self.assertAlmostEqual(second['recycled_pg'],result['series']['rows'][1][2])
        self.assertLess(max(first['energy_error'],second['energy_error']),1e-7)
