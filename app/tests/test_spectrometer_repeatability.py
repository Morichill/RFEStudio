"""Exact drift and variance-component recovery on dated standards."""
import unittest
import numpy as np
from spectral_standard import analyze


def fixture(pure=False):
    rng = np.random.default_rng(42)
    rows = []
    for i,tm in enumerate(range(0,3840,60),1):
        a,b = rng.normal(0.,[.025,20.]) if not pure else (0.,0.)
        for nu in (7800.,7900.,8000.,8100.,8200.):
            u = .006
            err = float(rng.normal(0,u)) if not pure else 0.
            observed = nu+.1+.08*tm/3600.+a+(250.+100.*tm/3600.+b)*1.e-6*(nu-8000.)+err
            rows.append([i,nu,float(observed),tm,u])
    return rows


class Repeatability(unittest.TestCase):
    def test_exact_drift_and_centre_variance(self):
        d = analyze(dict(lines=fixture(pure=True),pivot=8000.))['calibration']['decomposition']
        self.assertAlmostEqual(d['zero_drift_cm_per_h'],.08,places=11)
        self.assertAlmostEqual(d['slope_drift_ppm_per_h'],100.,places=8)
        np.testing.assert_allclose(d['centroid_covariance'],[[.006**2/5,0],[0,360.]],atol=1.e-12)
        np.testing.assert_array_equal(d['repeatability_covariance'],[[0.,0.],[0.,0.]])
        self.assertTrue(d['unresolved_component'])

    def test_noisy_recovery(self):
        d = analyze(dict(lines=fixture(),pivot=8000.))['calibration']['decomposition']
        self.assertAlmostEqual(d['zero_drift_cm_per_h'],.08,delta=.025)
        self.assertAlmostEqual(d['slope_drift_ppm_per_h'],100.,delta=30.)
        self.assertAlmostEqual(np.sqrt(d['repeatability_covariance'][0][0]),.025,delta=.008)
        self.assertAlmostEqual(np.sqrt(d['repeatability_covariance'][1][1]),20.,delta=10.)
        self.assertFalse(d['unresolved_component'])
        np.testing.assert_allclose(np.asarray(d['repeatability_covariance'])+d['centroid_covariance'],
                                   d['detrended_covariance'])

    def test_pool_centres_from_repeats(self):
        rows = [r[:4] for r in fixture()]
        d = analyze(dict(lines=rows))['calibration']['decomposition']
        self.assertAlmostEqual(d['pooled_centre_sigma_cm'],.006,delta=.001)
        self.assertAlmostEqual(d['zero_drift_cm_per_h'],.08,delta=.025)

    def test_time_and_schema(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            analyze(dict(lines=[rows[0][:3],*rows[1:]]))
        bad = rows[0].copy()
        bad[3] = 60
        with self.assertRaises(ValueError):
            analyze(dict(lines=[bad,*rows[1:]]))
        old = analyze(dict(lines=[r[:3] for r in rows]))
        self.assertNotIn('decomposition',old['calibration'])
