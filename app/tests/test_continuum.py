"""Charge balance, screening, capture photons and offline atomic data."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.constants import c, h, e, k, epsilon_0

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atomic_import import preview, strengths
from continuum import debye
from excitation import Excitation
from photo import Channels
from tests.test_photo import example, sample, capacity, processing, ignore


def atomic_case():
    spec, opts, cfg = example()
    cfg.update(excited=[[0, 50566.414, 2e-22]], ipd=True,
               capture=[[100, 3e-18, 6e-18, 9e-18, 0, 0, 0],
                        [10000, 3e-19, 6e-19, 9e-19, 1e-19, 2e-19, 3e-19],
                        [1e6, 3e-20, 6e-20, 9e-20, 1e-18, 2e-18, 3e-18]])
    return spec, opts, cfg


def prepared():
    g = sample()
    g.cr = Excitation(atomic_case()[2], len(g.mass))
    g.pop[:] = [1e19, 1e19, 0., 0.]
    g.cr.reconcile(g.pop)
    g.eh.fill(50.)
    g.ee.fill(1.5*k*1e19*1e4)
    g.state()
    return g


def parse(files, charge=0):
    return preview(dict(charge=charge, files=[dict(name=name, text=value) for name, value in files.items()]))


class AtomicTests(unittest.TestCase):
    def test_nist(self):
        data = 'Ei(cm-1),Ek(cm-1),J_i,J_k,Aki(s^-1),\n"=""0""",12345,1/2,3/2,2.7e7,\n1,2,1,2,,'
        out = parse({'a.csv': data})
        self.assertEqual(out['rows'][0]['row'], [0., 12345., 2, 4, 2.7e7, 0])
        self.assertEqual(out['skipped'], 1)
        with self.assertRaises(ValueError):
            parse({'a.csv': data.replace('cm-1', 'eV')})

    def test_chianti(self):
        def level(i, j, observed, theory):
            return f'{i:7}{"config":30}{"":5}{2:5}{"S":5}{j:5.1f}{observed:15.3f}{theory:15.3f}\n'
        files = {'si_2.elvlc': level(1, .5, 0, 0)+level(2, 1.5, -1, 12345)+' -1\nreferences',
                 'si_2.wgfa': f'{1:5}{2:5}{-8100.:15.3f}{.1:15.3e}{3e7:15.3e}  note\n -1',
                 'si_2.scups': '1 2 .1 .1 -1 3 2 1\n0 .5 1\n.3 .3 .3\n -1'}
        record = parse(files, 1)['rows'][0]
        self.assertTrue(record['theory'])
        self.assertEqual(record['row'], [0, 12345, 2, 4, 3e7, 1])
        np.testing.assert_allclose(record['ups'], .3)
        with self.assertRaises(ValueError):
            parse(files)
        with self.assertRaises(ValueError):
            parse({'si_2.wgfa': '', 'si_3.elvlc': ''}, 1)

    def test_strength_types(self):
        for kind in range(1, 5):
            y = strengths(f'1 2 .2 .1 -1 2 {kind} 2\n0 1\n1 1', {(1, 2)})[1, 2]
            self.assertTrue(min(y) > 0)
            if kind == 3:
                self.assertLess(y[-1], y[0])
            elif kind != 2:
                self.assertGreater(y[-1], y[0])

    def test_debye(self):
        shift = debye(np.array([0., 1e19, 4e19]), np.full(3, 1e5))
        lam = np.sqrt(epsilon_0*k*1e5/(1e19*e**2))
        np.testing.assert_allclose(shift, np.array([0., 1., 2.])*e/(4*np.pi*epsilon_0*lam))
        g = prepared()
        g.eh.fill(.001)
        correction = g.cr.continuum.shift(g)
        self.assertTrue(g.cr.continuum.limited)
        self.assertTrue(np.all(correction[:, 0] < g.threshold[0]-g.cr.energy[1]/e))

    def test_excited_threshold_and_energy(self):
        g = prepared()
        g.cr.values[:] = [8e18, 2e18]
        g.state()
        before = g.u.copy()
        gap = g.threshold[0]-g.cr.energy[1]/e
        delta = g.cr.continuum.shift(g)[0, 0]
        wavelength = np.array([h*c*1e9/(e*(gap-.5*delta))])
        g.cr.continuum.ipd = False
        self.assertFalse(Channels(g, wavelength).parts)
        g.cr.continuum.ipd = True
        q = Channels(g, wavelength).accept(np.ones((1, len(g.mass))))
        np.testing.assert_allclose(g.u-before, q, rtol=1e-9)
        count = q/(e*(gap-.5*delta))
        np.testing.assert_allclose(g.cr.values[:, 1], 2e18-count)
        np.testing.assert_allclose(g.pop[:, 1], 1e19+count)
        np.testing.assert_allclose(g.cr.continuum.exc_events[0], g.area@count)
        self.assertFalse(g.cr.events.any())

    def test_capture_branching(self):
        g = prepared()
        model = g.cr.continuum
        model.ipd = False
        dt = 1e-8
        count = 1e19*(-np.expm1(-g.ne*4e-19*dt))
        before = g.u.copy()
        photons = model.capture(g, dt, np.array([50., 200., 0.]))
        np.testing.assert_allclose(g.pop[:, 1], 1e19-count)
        np.testing.assert_allclose(g.pop.sum(axis=1), 2e19)
        np.testing.assert_allclose(model.counts[:, 0], (g.area@count)*np.array([.75, .25]))
        np.testing.assert_allclose(photons[1], count*(g.threshold[0]*e+1.5*k*1e4))
        np.testing.assert_allclose(before-g.u, photons.sum(axis=0), rtol=1e-12)

    def test_capture_simultaneous(self):
        g = prepared()
        g.cr = Excitation(dict(transitions=[[0., 10000., 1, 3, 1e6, 1, .08]],
                               upsilon=[.05], capture=atomic_case()[2]['capture'], ipd=True), len(g.mass))
        g.pop[:] = 5e18
        g.cr.reconcile(g.pop)
        g.cr.values[:] = [4e18, 1e18]
        g.state()
        before = g.u.copy()
        photons = g.cr.continuum.capture(g, 1., np.array([50., 200., 0.]))
        np.testing.assert_allclose(g.pop, np.tile([1e19, 5e18, 5e18, 0.], (125, 1)))
        np.testing.assert_allclose(g.u+photons.sum(axis=0), before)
        np.testing.assert_allclose(g.cr.values[:, 0], g.pop[:, 1])
        self.assertFalse(g.cr.values[:, 1].any())

    def test_invalid_and_resources(self):
        spec, opts, cfg = atomic_case()
        def estimate():
            return capacity.estimate('processing', dict(project=spec, options=opts))
        before = estimate()
        for key, value in [('excited', [[0, 22, 1e-20]]), ('ipd', 1),
                           ('capture', [[1]*7, [2]*7]), ('capture', [[1]*6])]:
            old, cfg[key] = cfg[key], value
            with self.assertRaises(ValueError):
                estimate()
            cfg[key] = old
        del cfg['excited'], cfg['capture'], cfg['ipd']
        self.assertLess(estimate()['ram'], before['ram'])

    def test_coupled(self):
        spec, opts, _ = atomic_case()
        opts['coupled']['side'] = 3
        opts['coupled']['volume']['nz'] = 3
        result = processing.solve(spec, opts, ignore)
        gas = result['plasma']
        self.assertLess(max(result['energy_error'], gas['energy_error'], gas['spectrum']['error'],
                            gas['volume']['mass_error']), 1e-9)
        log = np.asarray(gas['kinetic']['excitation']['continuum']['history'])
        self.assertTrue((np.diff(log, axis=0) >= 0).all())
        self.assertTrue((log[-1, [1, 4, 7, 8, 9, 12]] > 0).all())
