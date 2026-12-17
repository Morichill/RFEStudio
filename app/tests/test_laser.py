"""Check the laser/thermal module. No FDTD run or network is required."""
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import laser
from optics import one_way
import physics_data


def beam(**changes):
    cfg = dict(wavelength=532, mode='energy', power=.1, duration=10, rate=1000,
               temporal='gaussian', profile='gaussian', radius=1000, f=100, m2=1,
               defocus=0, ambient=300, rear='fixed', cool=100, mesh=1)
    cfg.update(changes)
    return cfg


def simple_case(**changes):
    thin = dict(name='Film',shape='film',thickness=50,mat=dict(id='constant',n=1.1,k=.001))
    medium = dict(rho=2000,cp=1000,kappa=20)
    return dict(laser=beam(**changes),physics=[medium],project=dict(layers=[thin]))


class LaserTests(unittest.TestCase):
    def test_profiles(self):
        for kind in ('gaussian','flat','ring','anti','super'):
            cfg = beam(profile=kind)
            out = laser.run(dict(laser=cfg,preview=True))
            b = out['beam']
            u = np.linspace(0,5,500001)
            shell = 2*np.pi*u*laser._beam_shape(u,kind)
            integral = shell.sum()*1e-5
            self.assertAlmostEqual(integral/laser._encircled(10.,kind),1,delta=.00004)
            self.assertAlmostEqual(max(f for r,f in out['profile']), b['fluence_J_cm2'])
            self.assertAlmostEqual(b['peak_W'],9.394372787,places=7)

    def test_focusing_and_modes(self):
        def q(**kw):
            return laser.run(dict(laser=beam(**kw),preview=True))['beam']
        self.assertAlmostEqual(q(f=0)['radius_um'],1000)
        self.assertAlmostEqual(q(f=10)['radius_um'],1.693405,places=4)
        self.assertGreater(q(f=300)['radius_um'],q(f=100)['radius_um'])
        self.assertAlmostEqual(q(defocus=q()['rayleigh_um']/1000)['radius_um'],
                               q()['radius_um']*math.sqrt(2))
        self.assertAlmostEqual(q(mode='average',power=.001,rate=1000)['energy_uJ'],1)
        self.assertAlmostEqual(q(mode='cw',power=5)['energy_uJ'],.05)
        self.assertAlmostEqual(q(mode='peak',temporal='flat',power=5)['energy_uJ'],.05)
        for settings in (dict(f=1),dict(f=300.1),dict(radius=-1),dict(m2=.5),dict(f=10,defocus=-20)):
            with self.assertRaises(ValueError):
                q(**settings)

    def test_layer_absorption(self):
        for nks in ([(1.5,0)],[(1.8,.12),(.45,3.8),(1.54,0)],[(1.94,.3),(.22,4)]):
            for d0 in (100e-9,1e-4):
                d = [d0]*len(nks)
                grids = [np.linspace(0,h,300) for h in d]
                R,T,layers,cells = laser._optical(nks,d,532e-9,grids)
                r,t = one_way(1.,[(complex(*v),d0) for v in nks],1.,532e-9)
                self.assertAlmostEqual(r,R,places=10)
                self.assertAlmostEqual(t,T,places=10)
                self.assertGreaterEqual(cells.min(),0)
                self.assertAlmostEqual(1,R+T+sum(layers),places=11)

    def test_zero_absorption(self):
        p = simple_case()
        p['project']['layers'][0]['mat']['k']=0.
        r = laser.run(p)
        self.assertEqual(r['peak_K'],300)
        self.assertEqual(r['absorbed_uJ'],0.)
        self.assertEqual(r['energy_error'],0.)
        self.assertIsNone(r['Rhot'])

    def test_axisymmetric_benchmark(self):
        # The thickness-averaged temperature of an insulated homogeneous film
        # under rectangular Gaussian-spot illumination has a closed form in
        # the infinite-plane limit. Convolution of two Gaussian distributions
        # yields w²(t)=w²+8Dt. Integrate the on-axis amplitude over time.
        errors=[]
        for mesh in (1,2):
            p = simple_case(mode='cw',wavelength=1000,power=.01,duration=100,
                            radius=2,f=0,cool=200,rear='insulated',mesh=mesh)
            y = laser.run(p)
            theta = 8*1e-5*100e-9/(2e-6)**2
            F = y['beam']['fluence_J_cm2']*1e4*y['A']
            exact = F/(2000*1000*50e-9)*math.log1p(theta)/theta
            simulated = y['layers'][0]['mean_K']-300
            self.assertAlmostEqual(simulated/exact,1.,delta=.005)
            self.assertAlmostEqual(y['retained_uJ'],y['absorbed_uJ'],places=11)
            errors.append(abs(simulated/exact-1))
        self.assertLess(errors[1],errors[0])

    def test_semiconductor(self):
        si = physics_data.get('si')
        p = simple_case()
        p['physics']=[si]
        p['project']['layers']=[dict(name='Si',thickness=10000,mat='main/Si/Franta-300K')]
        r = laser.run(p)
        json.dumps(r,allow_nan=False)
        layer = r['layers'][0]
        self.assertTrue(300<r['peak_K']<350)
        self.assertLess(r['energy_error'],1e-7)
        self.assertGreater(r['removed_uJ'],0)
        self.assertGreater(layer['G'],0.)
        self.assertGreater(layer['sigma_hot'],layer['sigma'])
        self.assertGreater(layer['n_hot'],layer['n'])
        self.assertGreater(layer['k_hot'],layer['k'])
        self.assertAlmostEqual(r['Rhot']+r['Thot']+r['Ahot'],1.)
        self.assertIsNone(laser.conductivity_at(dict(si,intrinsic=False),310))
        self.assertAlmostEqual(laser.conductivity_at(dict(sigma=10,Tref=300,alphaR=.004),325),10/1.1)

    def test_activated_conduction(self):
        m = physics_data.get('wo3')
        self.assertAlmostEqual(laser.conductivity_at(m,298.15),m['sigma'])
        self.assertIsNone(laser.conductivity_at(m,300))
        self.assertIsNone(laser.conductivity_at(m,505))
        expected = m['sigma']*math.exp(.97/8.617333262e-5*(1/298.15-1/350))
        self.assertAlmostEqual(laser.conductivity_at(m,350),expected)

    def test_outside_range_and_unsupported_geometry(self):
        p=simple_case()
        p['physics'][0].update(Tmax=300.,dn_dT=1e-4,alphaR=.003,sigma=10)
        out=laser.run(p)
        self.assertIsNone(out['Rhot'])
        self.assertIsNone(out['layers'][0]['sigma_hot'])
        for changes in (dict(shape='circle'),dict(shape='film',incoherent=True)):
            p['project']['layers'][0].update(changes)
            with self.assertRaises(ValueError):
                laser.run(p)


if __name__ == '__main__':
    unittest.main()
