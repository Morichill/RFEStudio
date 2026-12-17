"""Spatial and thermodynamic references independent of the transport solver."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import math
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import deposition
import laser
import photons
import server
import two_temperature as tt
from tests.test_laser import beam
from tests.test_solver import job


def ignore(*args):
    pass


def case(**kwargs):
    spec = job(nk=(1, .01))
    spec['layers'][0]['thickness'] = 6000.
    cfg = beam(wavelength=600, f=0, radius=10, duration=.001, cool=.003, rear='insulated')
    row = dict(ce=3e4, cl=2e6, g=3e16, ke=30, kl=2)
    options = dict(laser=cfg, generator='sha256', seed='ab'*48, histories=16000, mapRadius=3,
                   medium=[dict(mus=0, g=0)], physics=[dict(rho=2000, cp=1000, kappa=20)],
                   ttm=[row])
    return spec, dict(options, **kwargs)


class DepositionTests(unittest.TestCase):
    def test_radial_profile(self):
        for kind in ('flat', 'gaussian', 'ring', 'anti', 'super'):
            spec, opt = case()
            opt['laser']['profile'] = kind
            grid = deposition.Grid(spec, opt, laser._beam(opt['laser']))
            x, y, _ = grid.launch(photons.Uniforms('sha512', '12'*48), 7000)
            prob = np.mean(np.hypot(x, y) < .7*grid.w)
            self.assertAlmostEqual(prob, laser._encircled(.7, kind)/laser._encircled(10., kind), delta=.024)

    def test_beer_gaussian_volume(self):
        row = photons.solve(*case(), ignore)
        m = row['map']
        v = math.pi*np.diff((np.array(m['r_um'])*1e-6)**2)[:, None]*np.diff(np.array(m['z_nm'])*1e-9)
        e = v*np.array(m['density_J_m3'])
        self.assertAlmostEqual(e.sum()*1e6, row['A']*row['energy_uJ'], places=12)
        # The inner 4 rings cover half a waist. The first 8 depth bins cover half the slab.
        expected = (1-math.exp(-.5))*(1-math.exp(-4*math.pi*.01*3000/600))
        self.assertAlmostEqual(e[:4,:8].sum()*1e6/row['energy_uJ'], expected, delta=.012)

    def test_map_truncation(self):
        row = photons.solve(*case(mapRadius=.5, thermal='single'), ignore)
        m = row['map']
        self.assertGreater(m['outside_uJ'], m['inside_uJ'])
        self.assertAlmostEqual(row['heat']['retained_uJ'], m['inside_uJ'], places=10)
        self.assertAlmostEqual(m['inside_uJ']+m['outside_uJ'], row['layers'][0]['absorbed_uJ'])

    def test_layer_accounting_with_scattering(self):
        spec, opt = case(mapRadius=.6)
        spec['layers'].append(dict(spec['layers'][0], nk=[[1.55,.008]]))
        opt['medium'] = [dict(mus=250, g=.4), dict(mus=800, g=-.25)]
        a = photons.solve(spec, opt, ignore)
        b = photons.solve(spec, opt, ignore)
        self.assertEqual(a['map'], b['map'])
        m = a['map']
        for j, layer in enumerate(a['layers']):
            hits = np.array(m['counts'])[:, 16*j:16*j+16].sum()
            self.assertAlmostEqual(hits*a['energy_uJ']/a['histories']+m['outside_layers_uJ'][j],
                                   layer['absorbed_uJ'], places=11)

    def test_scatter_vector(self):
        mu = np.linspace(-1, 1, 41)
        phi = np.linspace(.3, 4, 41)
        u = np.linspace(.01, .99, 41)
        v, angle = photons.scatter(mu, np.zeros_like(mu), u, 1-u, phi)
        dot = mu*v+np.sqrt((1-mu**2)*(1-v**2))*np.cos(phi-angle)
        np.testing.assert_allclose(dot, 2*u-1, atol=1e-12)

    def test_transparent_source(self):
        spec, opt = case(thermal='single')
        spec['layers'][0]['nk'] = [[1.5,0]]
        result = photons.solve(spec, opt, ignore)
        self.assertEqual(result['map']['inside_uJ'], 0)
        self.assertNotIn('heat', result)

    def test_ttm_resources(self):
        spec, opt = case(thermal='two')
        data = dict(project=spec, options=opt)
        for kind in ('photons', 'ttm'):
            metrics = dict(ram=800*2**20, disk=2**35, host=None, errors=[], notes=[])
            with patch.object(capacity, 'metrics', return_value=metrics), patch.object(server, 'launch_study') as start:
                with self.assertRaises(capacity.Blocked):
                    server.api(kind, data)
                start.assert_not_called()


def uniform(steps=200, table='', coupling=3e16):
    # One isolated cell with a nearly instantaneous initial energy input.
    row = dict(ce=3e4, cl=2e6, ke=0., kl=0., g=coupling, table=table)
    opt = dict(ttm=[row])
    props = tt.parameters(opt, np.array([0]))
    t = np.r_[0., np.linspace(1e-19, 1e-12+1e-19, steps+1)]
    radial = np.array([.5]), np.array([1.]), np.array([0.,1.]), None
    warnings = []
    result = tt.solve(radial, np.ones(1), props, np.array([[3e6]]),
                      t, np.r_[1., np.zeros(steps)], 300., 'insulated', opt, ignore, warnings)
    return result, warnings


class TwoTemperatureTests(unittest.TestCase):
    def test_relaxation_convergence(self):
        expected = 100*math.exp(-3e16*(1/3e4+1/2e6)*1e-12)
        errors = []
        for n in (50, 200):
            result, _ = uniform(n)
            _, te, tl = result['history'][-1]
            errors.append(abs(te-tl-expected))
            self.assertLess(result['energy_error'], 1e-10)
        self.assertLess(errors[1], .1)
        self.assertLess(errors[1], errors[0]/3)

    def test_integrated_table(self):
        # Ce=100*T. The analytic primitive is 50*T².
        result, _ = uniform(3, '100 10000\n500 50000', 0)
        self.assertAlmostEqual(result['electron_peak_K'], math.sqrt(300**2+3e6/50), places=7)
        self.assertEqual(result['lattice_peak_K'], 300)
        self.assertLess(result['energy_error'], 1e-10)

    def test_table_limits(self):
        _, warnings = uniform(3, '290 30000\n310 30000', 0)
        self.assertTrue(any('вне таблицы' in w for w in warnings))
        with self.assertRaises(ValueError):
            uniform(3, '300 1\n290 2')

    def test_large_exchange_limit(self):
        spec, opt = case(thermal='two', histories=3000)
        opt['ttm'][0].update(g=1e21, ke=18, kl=2, cl=1970000)
        two = photons.solve(spec, opt, ignore)['heat']
        one = photons.solve(spec, dict(opt, thermal='single'), ignore)['heat']
        self.assertAlmostEqual(two['lattice_peak_K'], one['peak_K'], delta=.003)
        self.assertLess(two['energy_error'], 1e-6)

    def test_metal_tmm(self):
        spec, opt = case()
        spec['layers'][0].update(nk=[[.4,3.]], thickness=60.)
        opt['laser'].update(rear='fixed', power=.001)
        result = deposition.coherent(spec, opt, ignore)
        heat = result['heat']
        self.assertAlmostEqual(heat['absorbed_uJ'], result['A']*result['energy_uJ'], places=11)
        self.assertGreater(heat['removed_uJ'], 0)
        self.assertLess(heat['energy_error'], 1e-8)
        self.assertGreater(heat['electron_peak_K'], heat['lattice_peak_K'])
        self.assertGreater(heat['lag_ns'], 0)
        self.assertRaises(ValueError, photons.solve, spec, opt, ignore)

    def test_negative_exchange(self):
        self.assertRaises(ValueError, uniform, coupling=-1.)
