"""Independent limits and integration checks for the laser studies."""
from pathlib import Path
import math
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import laser
import photons
import server
from tests.test_laser import beam, simple_case


def simulate(n=1., k=0., mus=0., g=0., count=12000, generator='sha256'):
    spec = dict(wavelengths=[532], layers=[
        dict(name='sample', shape='film', thickness=10000, nk=[[n,k]])])
    return photons.solve(spec, dict(laser=beam(), histories=count,
        medium=[dict(mus=mus,g=g)], generator=generator,
        seed='' if generator=='system' else 'ab'*48), lambda *_:None)


class PhotonTests(unittest.TestCase):
    def test_transparent(self):
        for generator in photons.GENERATORS:
            row = simulate(generator=generator, count=100)
            self.assertEqual(row['T'], 1)
            self.assertEqual(row['U'], 0)
            self.assertGreater(row['ci95']['A'][1], 0)

    def test_beer_lambert(self):
        k = .002
        reference = math.exp(-4*math.pi*k*10000/532)
        for algorithm in ('sha256','sha512'):
            row = simulate(k=k,generator=algorithm)
            self.assertAlmostEqual(row['T'], reference, delta=.02)
            self.assertEqual(row['A']+row['T'], 1.)
            self.assertAlmostEqual(row['layers'][0]['absorbed_uJ'], .1*row['A'])

    def test_incoherent_slab(self):
        # Geometric series of internal reflections, air/glass/air.
        r = ((1.5-1)/(1.5+1))**2
        self.assertAlmostEqual(simulate(n=1.5)['R'], 2*r/(1+r), delta=.013)

    def test_phase_moment_and_reflection(self):
        rng = photons.Uniforms('sha512', 'cd'*48)
        for g in (-.65,0.,.85):
            mu = photons.scatter(np.ones(8000),np.full(8000,g),rng.draw(8000),rng.draw(8000))
            self.assertAlmostEqual(float(mu.mean()), g, delta=.03)
        r, ct = photons.fresnel(np.array([1.5]),np.ones(1),np.array([.25]))
        self.assertEqual(r[0],1)
        self.assertEqual(ct[0],0)

    def test_replay_and_balance(self):
        for alg in ('sha256','sha512'):
            a = simulate(n=1.3,k=.001,mus=70,g=.6,count=500,generator=alg)
            self.assertEqual(a, simulate(n=1.3,k=.001,mus=70,g=.6,count=500,generator=alg))
            self.assertEqual(sum(a['hits'].values()),500)
        self.assertRaises(ValueError, photons.Uniforms, 'sha256', 'bad')
        self.assertRaises(ValueError, photons.Uniforms, 'system', 'ab'*48)

    def test_residual_not_renormalized(self):
        with patch.object(photons,'MAX_EVENTS',1):
            row=simulate(mus=1e5,count=100)
        self.assertEqual(row['U'],1.)
        self.assertEqual(row['A']+row['T']+row['R'],0.)
        self.assertTrue(row['warnings'])

    def test_two_layers(self):
        spec=dict(wavelengths=[532],layers=[dict(name=str(i),shape="film",thickness=5000,nk=[[1,.003]]) for i in range(2)])
        row=photons.solve(spec,dict(laser=beam(),histories=10000,medium=[dict(mus=0,g=0)]*2,
                                    generator='sha256',seed='ef'*48),lambda *_:None)
        t=math.exp(-4*math.pi*.003*5000/532)
        self.assertAlmostEqual(row['layers'][0]['A'],1-t,delta=.02)
        self.assertAlmostEqual(row['layers'][1]['A'],t*(1-t),delta=.02)

    def test_invalid(self):
        for args in (dict(n=1,k=.5),dict(mus=-1),dict(g=1.),dict(count=1),dict(generator='foo')):
            with self.assertRaises(ValueError):
                simulate(**args)


class TrainTests(unittest.TestCase):
    def test_timing_and_integral(self):
        for gaussian in (True,False):
            t,w=laser._pulse_train(1e-9,gaussian,1e-8,1,3,1e7)
            self.assertTrue(np.all(np.diff(t)>0))
            self.assertAlmostEqual(w.sum(),3.)
            self.assertAlmostEqual(t[-1]*1e9,210+(6 if gaussian else 1))

    def test_insulated(self):
        data=simple_case(rear='insulated',rate=1e7)
        one=laser.run(data)
        train=laser.run(data,pulses=3)
        self.assertAlmostEqual(train['absorbed_uJ']/one['absorbed_uJ'],3.)
        self.assertAlmostEqual(train['retained_uJ']/train['absorbed_uJ'],1.,delta=.0001)
        self.assertGreater(train['peak_K'],one['peak_K'])

    def test_overlap(self):
        with self.assertRaises(ValueError):
            laser.run(simple_case(rate=5e7),pulses=3)
        with self.assertRaises(ValueError):
            laser.run(simple_case(mode='cw'),pulses=2)

    def test_admission(self):
        for kind in ('photons','pulse_train'):
            data=dict(project=simple_case()['project'], options=dict(laser=beam(),histories=2500,pulses=3))
            for resource in ('ram','disk'):
                metrics=dict(ram=2**35,disk=2**35,host=None,errors=[],notes=[])
                metrics[resource]=0
                with patch.object(capacity,'metrics',return_value=metrics), patch.object(server,'launch_study') as start:
                    with self.assertRaises(capacity.Blocked):
                        server.api(kind,data)
                    start.assert_not_called()
