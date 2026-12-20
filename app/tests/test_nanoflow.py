"""Analytic acoustic, optical, aerosol and AMR checks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.constants import k, atomic_mass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grains
import nanoflow
import processing
import thermosound
from tests.test_angular import angular_case, tree, ignore
from tests.test_volume_plume import gas
from tests.test_afterpulse import controls


def experiment():
    spec, opt = angular_case()
    opt['coupled'].update(controls(), wave3d=dict(speeds=[4000.,5000.],rear=1.,echo_ns=5.),
        nano=dict(viscosity=1.8e-5, slip=1., collision=1., charge=True, Ex=500., Ey=0., Ez=-1e4, Bz=.2),
        grains=dict(pitch=12., dx=2., wave=400., fdtd=False))
    return spec,opt


class NanoTests(unittest.TestCase):
    def test_reflection(self):
        p,u = thermosound.interface(1.,0.,.5,0.,2.,6.)
        self.assertEqual(p-1., .5)
        self.assertEqual(u, .25)
        self.assertEqual(thermosound.interface(1.,0.,.5,0.,2.,2.), (1.,.5))

    def test_wave(self):
        cfg = experiment()[1]['coupled']
        cfg['wave3d'].update(speeds=[5000.], rear=10., echo_ns=20.)
        cfg['acoustic'].update(medium=10., range_mm=0.)
        heat = np.zeros((1,5,5,80))
        heat[:,:,:,49] = 1e-12
        def peak(source):
            return thermosound.solve(cfg,np.array([0.,1e-11]),source,np.full(80,2000.),
                                     np.full(80,1e-6),np.zeros(80,dtype=int),1e-6,ignore)
        a = np.array(peak(heat)['wave'])
        self.assertAlmostEqual(a[a[:,1].argmax(),0],10.,delta=.35)
        np.testing.assert_allclose(np.array(peak(heat*2)['wave'])[:,1],2*a[:,1])
        heat[:] = 0.
        self.assertEqual(peak(heat)['peak_Pa'],0.)
        heat[0,2,2,5] = 1e-12
        self.assertGreater(peak(heat)['peak'][1][1][5],0.)

    def test_coagulation(self):
        row = np.array([[1e-18,0.,300.,0.,300.,1e-17,1e6,0.,2.,3.,4.]])
        params = [1e-9,28*atomic_mass,2000.,2400.,3e6,.5,.5,1e-5,1.,0,0.,0.,0.,0.]
        y = nanoflow.rates(row, params)[0]
        expected = 1e6/(1+4*k*300*1e-9*1e6/(3e-5*1e-18))
        self.assertAlmostEqual(y[1],expected)
        self.assertEqual(y[0],0.)
        self.assertAlmostEqual(y[1]+y[8],1e6)
        np.testing.assert_allclose(y[3:6], [2,3,4])
        self.assertGreater(y[6],0.)

    def test_charge_drift(self):
        data = np.array([[1e-18,0.,300.,1e21,10000.,1e-17,1e5,0.,0.,0.,0.]])
        params = [1e-8,28*atomic_mass,2000.,2400.,3e6,.5,.5,1e-5,1.,1,1e6,0.,0.,2.]
        y = nanoflow.rates(data,params)[0]
        self.assertLess(y[2],0.)
        self.assertLess(y[3],0.)
        self.assertLess(y[4],0.)
        self.assertLess(y[6],y[7])

    def test_diffusion(self):
        g = tree()
        cloud = nanoflow.Cloud(gas_with_grid(g),experiment()[1]['coupled'],2000.,2400.,3e6,300.)
        cloud.mom[62]=[1.,2.,-1.]
        faces = np.column_stack((np.zeros((125,3)), np.full((125,2),1e-6), *g.width))
        flux = nanoflow.face_rates(faces,g.links,0.)
        cloud.transport(g,1e-10,flux)
        self.assertEqual(np.count_nonzero(cloud.mom[:,0]),7)
        np.testing.assert_allclose(cloud.mom.sum(axis=0),[1.,2.,-1.])
        np.testing.assert_allclose(cloud.mom[[61,63,57,67,37,87],0],cloud.mom[61,0])

    def test_refine(self):
        g = tree()
        p = gas_with_grid(g)
        p.cloud = nanoflow.Cloud(p,experiment()[1]['coupled'],2000.,2400.,3e6,300.)
        p.cloud.mom[62] = [1e-15,42.,-1e-17]
        g.remap(p, np.arange(g.n)==62)
        self.assertEqual(np.count_nonzero(p.cloud.mom[:,0]),8)
        g.remap(p,set())
        np.testing.assert_allclose(p.cloud.mom[62],[1e-15,42.,-1e-17])

    def test_heat_return(self):
        g = tree()
        p = gas_with_grid(g)
        cloud = nanoflow.Cloud(p,experiment()[1]['coupled'],2000.,2400.,3e6,300.)
        p.pop[62,0] = 2e21
        p.mass = p.pop.sum(axis=1)*p.atom
        p.eh = 1.5*k*1200*p.pop[:,0]
        p.state()
        before = p.area@p.u
        cloud.step(p,1e-11)
        self.assertGreater(cloud.total,0.)
        self.assertGreater(p.heavy[62],1200.)
        np.testing.assert_allclose(p.area@p.u+cloud.energy,before,rtol=1e-12)

    def test_mie(self):
        x = np.array([.001,2.])
        ext,sca = grains.mie(x,np.array([1.5+0j]*2))
        np.testing.assert_allclose(ext,sca)
        self.assertAlmostEqual(sca[1],1.79841816,places=7)
        rayleigh = 8/3*x[0]**4*((1.5**2-1)/(1.5**2+2))**2
        self.assertAlmostEqual(sca[0]/rayleigh,1.,places=5)

    def test_spheres(self):
        spheres, msg = grains.patch(np.array([3.,5.]),np.array([2e16,2e16]),30.)
        self.assertIsNone(msg)
        self.assertEqual(len(spheres),36)
        for i,(x,y,z,r) in enumerate(spheres):
            self.assertGreaterEqual(z,r)
            for a,b,h,s in spheres[:i]:
                dx,dy = abs(x-a),abs(y-b)
                self.assertGreaterEqual(min(dx,30-dx)**2+min(dy,30-dy)**2+(z-h)**2+1e-9,(s+r)**2)

    def test_meep_glass(self):
        with patch('grains.metal',return_value=1.+0j):
            row,_ = grains.fdtd([[5.,4.,15.,15.]],controls()['aerosol'],
                                dict(pitch=72.,dx=8.,wave=400.),ignore)
        self.assertAlmostEqual(row['R'],.04,delta=.002)
        self.assertAlmostEqual(row['T'],.96,delta=.002)

    def test_coupling(self):
        spec, opt = experiment()
        r = processing.solve(spec,opt,ignore)
        c = r['cloud']
        v = r['plasma']['volume']
        self.assertLess(max(r['energy_error'],c['mass_error'],v['mass_error']),1e-8)
        self.assertAlmostEqual(c['condensed_pg']+v['remaining_pg']+v['escaped_pg'],r['history'][-1][4])
        self.assertGreater(c['deposited_pg'],0.)
        self.assertGreater(r['wave3d']['peak_Pa'],0.)
        self.assertTrue(r['grains']['spheres'])


def gas_with_grid(g):
    p = gas()
    p.grid = g
    p.local = True
    return p
