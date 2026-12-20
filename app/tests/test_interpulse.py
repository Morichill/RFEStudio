"""Two-fluid relaxation, octree electrostatics and delayed exposures."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.constants import epsilon_0

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import nanoflow
import populations
import processing
import pulsefilm
from tests.test_pulsefilm import train,tree,ignore


class Interpulse(unittest.TestCase):
    def test_drag_box(self):
        m,g = np.array([2.]),np.array([3.])
        v,u = np.array([[1.,-2.,4.]]),np.array([[2.,1.,0.]])
        z = np.zeros(1)
        # Unit radius, Stokes coefficient one, reduced mass 6/5.
        result = nanoflow.exchange(
            m*v,z,m,np.ones(1),z,u,0*u,g,1.2,1.5/np.pi,1/(6*np.pi),0.)
        dust,gas = result[:,:3],g*u+result[:,3:6]
        np.testing.assert_allclose(dust/m-gas/g,(v-u)*np.exp(-1))
        np.testing.assert_allclose(dust+gas,m*v+g*u)
        self.assertAlmostEqual(float((dust**2/m+gas**2/g).sum()/2+result[0,6]),
                               float((m*v**2+g*u**2).sum()/2))

    def test_vacuum(self):
        v = np.array([[3.,4.,5.]])
        m,z = np.ones(1),np.zeros(1)
        result = nanoflow.exchange(v,z,m,m,m,0*v,0*v,z,.1,1.,1.,3.)
        np.testing.assert_array_equal(result[:,3:],0.)
        self.assertAlmostEqual(np.linalg.norm(result[:,:3]),np.linalg.norm(v))

    def test_refined_dipole(self):
        g = tree()
        g.build(np.arange(g.n)==62)
        q = np.zeros(g.n)
        left,right = np.flatnonzero(g.parent==62)[:2]
        q[left],q[right] = 1e-17,-1e-17
        field = populations.solve_field(g,q,2000.)
        self.assertGreater(field[left,0],0.)
        self.assertGreater(np.linalg.norm(field[right]),0.)
        mat,_,_ = populations.field_operators(g,2e-6)
        np.testing.assert_allclose((mat-mat.T).data,0.)
        phi = np.linalg.solve(mat.toarray(),q/epsilon_0)
        flux = phi@g.volume/(2e-6)**2
        wall = g.open
        width = np.asarray(g.width)[g.axis[wall],g.a[wall]]
        flux += (2*g.face_area[wall]/width)@phi[g.a[wall]]
        self.assertAlmostEqual(flux,0.,places=15)

    def test_gap_limit(self):
        cfg = train()[1]['coupled']
        cfg['series'].update(continue_plume=True,gap_step_ns=.01)
        with self.assertRaises(ValueError):
            pulsefilm.validate(cfg)

    def test_carry(self):
        spec,opt = train()
        opt['coupled']['series'].update(continue_plume=True,gap_ns=.05,feedback=True)
        result = processing.solve(spec,opt,ignore)
        a,b = result['series']['records']
        self.assertGreater(a['out_gas_pg'],0.)
        self.assertGreater(a['out_dust_pg'],0.)
        self.assertGreater(a['drag_heat_J'],0.)
        self.assertGreater(a['drag_impulse_Ns'],0.)
        self.assertEqual(a['out_gas_pg'],b['in_gas_pg'])
        self.assertEqual(a['out_dust_pg'],b['in_dust_pg'])
        self.assertNotEqual(a['gap'][0][1],a['gap'][-1][1])
        self.assertAlmostEqual(a['gap'][-1][0],.05)
        self.assertEqual(b['gap'],[])
        self.assertLess(max(a['energy_error'],b['energy_error']),1e-7)
