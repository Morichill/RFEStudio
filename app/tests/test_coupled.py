"""Conservation, analytic limits, motion and admission of coupled thermal SPH."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capacity
import coupled
import particle_cpu
import particle_gpu
import processing
import radiation
from tests.test_spray import config, ignore


def case(side=5):
    spec, opt = config()
    del opt['effects']['spall']
    opt['coupled'] = dict(side=side, epsilon=.6, grey=2000, device='CPU', adapter=0)
    opt['effects']['flow'].update(spacing_nm=2000, recoil=0)
    opt['laser'].update(power=5, cool=.25)
    return spec, opt


class CoupledTests(unittest.TestCase):
    def test_vacuum_and_opaque_black_surfaces(self):
        tau = np.array([0., 1e3])
        solid, gas = np.full(2, 1000.), np.full(2, 1500.)
        cap = np.full(2, 1e12)
        qs, qg, escape, down, _ = radiation.exchange(tau, solid, gas, 300., 1., 1., cap, cap, tau >= 0)
        s, g = radiation.SIGMA*(np.array([1000., 1500.])**4-300.**4)
        np.testing.assert_allclose(down, [0., g])
        np.testing.assert_allclose(qs, [-s, g-s])
        np.testing.assert_allclose(qg, [0., s-2*g])
        np.testing.assert_allclose(escape, [s, g])

    def test_radiative_equilibrium_and_budget(self):
        tau = np.linspace(0., 10., 10)
        t = np.full_like(tau, 300.)
        for a in radiation.exchange(tau, t, t, 300., .3, .1, t, t, tau > 0):
            self.assertFalse(a.any())
        qs, qg, loss, _, _ = radiation.exchange(tau, t*5, t*10, 300., .4, 1., t, t, tau > 4)
        np.testing.assert_allclose(qs+qg+loss, 0., atol=1e-10)
        self.assertTrue((qg >= -t).all())

    def test_pair_conductance_and_impulse(self):
        p = np.ones((2, 16))
        p[:, :3] = [[0, 0, 0], [0, 1, 0]]
        p[:, 8] = [300, 600]
        p[:, 9] = [3, 6]
        p[:, 15] = [2, 3]
        q = 1/2.2
        link = 8*210/(np.pi*2.2**4)*q*(1-q)**3/1.01
        out = particle_cpu.evaluate(p, case()[1]['effects']['flow'], 1.)
        np.testing.assert_allclose(out[:, 5], link)
        np.testing.assert_allclose(out[:, 4], [300*link, -300*link])
        np.testing.assert_allclose(p[:, 15]@out[:, :3], 0., atol=1e-12)

    def test_gradient_at_vapor_hole(self):
        t = np.full((3, 3), 1000.)
        t[1, 1] = 0.
        gx, gy = coupled.tangential(t, t > 0, 1.)
        self.assertFalse(gx.any() or gy.any())
        t = np.tile(np.arange(4.)+300., (3, 1))
        gx, gy = coupled.tangential(t, t > 0, .5)
        np.testing.assert_allclose(gx, 2.)
        self.assertFalse(gy.any())

    def test_reorder_and_evaporation(self):
        x = np.array([[0., 0., -1.], [0., 0., -.5], [1., 1., -.25]])
        idx = coupled.columns(x, np.arange(3), 1., 3)
        self.assertEqual(idx[0].tolist(), [1, 0, 2])
        mass = np.ones(3)
        heat = np.array([1., 10., 0.])
        dm, carried, excess = coupled.ablate(*idx, mass, heat, np.zeros(3), np.zeros(3),
                                             np.full(3, 2.), np.full(3, 4.))
        np.testing.assert_allclose(mass, [.25, 0., 1.])
        self.assertAlmostEqual(dm.sum(), 1.75)
        self.assertAlmostEqual(heat.sum()+carried.sum()+excess, 11.)

    def test_transparent_stationary_slab(self):
        spec, opt = case()
        for l, row in zip(spec['layers'], opt['process']):
            l['nk'] = [[1., 0.]]
            row.update(beta=0, sigma=0)
        r = processing.solve(spec, opt, ignore)
        self.assertEqual(r['peak_K'], 300.)
        self.assertEqual(r['speed_m_s'], 0.)
        self.assertEqual(r['absorbed_uJ'], 0.)
        self.assertLess(r['energy_error'], 1e-11)

    def test_melt_plume_feedback(self):
        spec, opt = case()
        r = processing.solve(spec, opt, ignore)
        self.assertGreater(r['history'][-1][4], 0.)
        self.assertGreater(r['history'][-1][7], 0.)
        self.assertGreater(r['speed_m_s'], 0.)
        self.assertLess(max(r['energy_error'], r['mass_error'], r['plasma']['energy_error']), 1e-10)
        opt['coupled']['grey'] = 0.
        clear = processing.solve(spec, opt, ignore)
        self.assertEqual(clear['history'][-1][7], 0.)
        self.assertNotEqual(r['budget_uJ']['thermal'], clear['budget_uJ']['thermal'])

    def test_solidification_on_cooling(self):
        spec, opt = case()
        opt['laser'].update(power=1.5, cool=8.)
        for row in opt['process']:
            row.update(ks=500, kl=500, crystal_ns=.1)
        history = np.array(processing.solve(spec, opt, ignore)['history'])
        self.assertGreater(history[:, 2].max(), history[-1, 2])
        self.assertGreater(history[-1, 3], 0.)

    def test_resident_buffer_lifetime(self):
        from unittest.mock import Mock
        gpu = object.__new__(particle_gpu.GPU)
        gpu.cl, gpu.queue, gpu.cleanup = Mock(), 1, []
        gpu.cl.clEnqueueWriteBuffer.return_value = 0
        gpu.cl.clEnqueueReadBuffer.return_value = 0
        gpu.pending, gpu.owners = [], {}
        gpu.static, gpu.static_sizes = {'mesh': 2}, {'mesh': 16}
        first, remapped = np.arange(2), np.arange(2)[::-1].copy()
        gpu.resident('mesh', first, first.copy)
        gpu.resident('mesh', first, lambda: self.fail('duplicate upload'))
        self.assertEqual(len(gpu.pending), 1)
        self.assertEqual(gpu.cl.clEnqueueWriteBuffer.call_args.args[2], 0)
        gpu.read(2, 0, first.copy(), 'sync')
        self.assertFalse(gpu.pending)
        with self.assertRaises(ValueError):
            gpu.resident('mesh', remapped, lambda: np.arange(3, dtype=float))
        gpu.resident('mesh', remapped, remapped.copy)
        self.assertEqual(gpu.cl.clEnqueueWriteBuffer.call_count, 2)
        gpu.close()
        gpu.cl.clFinish.assert_called_once_with(1)
        self.assertFalse(gpu.pending or gpu.owners)

    def test_particle_neighbour_reuse(self):
        from unittest.mock import Mock
        gpu = object.__new__(particle_gpu.GPU)
        gpu.cl, gpu.queue, gpu.kernel = Mock(), 1, 2
        gpu.buffers, gpu.binning, gpu.limit = list(range(3, 8)), None, 192
        gpu.cl.clSetKernelArg.return_value = gpu.cl.clEnqueueNDRangeKernel.return_value = 0
        gpu.upload, gpu.read = Mock(), Mock()
        cfg = dict(cs=1., gamma=1., eta=1.)
        p = np.ones((3, 16))
        p[:, 0] = [0., 1., 4.]
        gpu.evaluate(p, cfg, 1.)
        p[1, 0] = 2.
        gpu.evaluate(p, cfg, 1.)
        self.assertEqual(gpu.upload.call_count, 4)
        p[1, 0] = 3.
        gpu.evaluate(p, cfg, 1.)
        self.assertEqual(gpu.upload.call_count, 7)
        np.testing.assert_array_equal(gpu.upload.call_args_list[-2].args[1], [0, 1, 3])

    def test_resource_admission(self):
        spec, opt = case()
        request = dict(project=spec, options=opt)
        self.assertEqual(capacity.estimate('processing', request)['vram'], 0)
        opt['coupled']['device'] = 'GPU'
        need = capacity.estimate('processing', request)
        self.assertEqual(need['vram'], particle_gpu.RESERVE)
        for key in ('vram', 'ram', 'disk'):
            budget = dict(vram=2**30, ram=2**31, disk=2**31)
            budget[key] = 0
            host = dict(gpus=[dict(is_uma=False, available_bytes=budget['vram'])])
            self.assertFalse(capacity.assess(need, dict(**budget, host=host, errors=[], notes=[]))['ok'])

    def test_release_on_interrupt(self):
        spec, opt = case()
        opt['coupled']['device'] = 'GPU'
        with patch('particle_gpu.GPU') as gpu, patch('coupled.evolve', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                processing.solve(spec, opt, ignore)
            gpu.return_value.close.assert_called_once()

    def test_invalid_grid_and_device(self):
        spec, opt = case()
        for k, value in [('side', 41), ('device', 'auto'), ('adapter', -1), ('epsilon', 1.1)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                processing.solve(spec, dict(opt, coupled={**opt['coupled'], k: value}), ignore)
        opt['effects']['spall'] = config()[1]['effects']['spall']
        with self.assertRaises(ValueError):
            processing.solve(spec, opt, ignore)
