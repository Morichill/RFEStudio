"""Independent affine and stationary-noise reference checks."""
import unittest
import numpy as np
from spectral_standard import analyze


def fixture():
    rng = np.random.default_rng(42)
    lines,noise = [],[]
    reference = np.array([7800.,7900.,8000.,8100.,8200.])
    for scan in range(1,65):
        zero = .15+rng.normal(0.,.04)
        slope = (250.+rng.normal(0.,30.))*1.e-6
        for nu in reference:
            v = zero+slope*(nu-8000.)+rng.normal(0.,.0004)
            lines.append([scan,float(nu),float(nu+v)])
        current = rng.standard_normal()
        for bin_id in range(1,13):
            noise.append([scan,bin_id,float(200.+3.*current),3.])
            current = .6*current+np.sqrt(.64)*rng.standard_normal()
    return dict(lines=lines,noise=noise,pivot=8000.,rho=0.,zero_sigma_cm=.04,slope_sigma_ppm=30.)


class SpectralStandard(unittest.TestCase):
    def test_exact_affine_withheld_lines(self):
        rows = []
        for i in range(1,9):
            for reference in (7500.,8000.,8500.):
                rows.append([i,reference,reference+.01*i+1.e-6*i*(reference-8000.)])
        c = analyze(dict(lines=rows,pivot=8000.))['calibration']
        self.assertAlmostEqual(c['mean_zero_cm'],.04,places=10)
        self.assertAlmostEqual(c['mean_slope_ppm'],4.,places=8)
        self.assertAlmostEqual(c['rho'],1.)
        self.assertLess(c['affine_rmse_cm'],1.e-10)
        self.assertGreater(c['offset_only_rmse_cm'],.001)
        self.assertEqual(c['test_lines'],12)

    def test_holdout_and_ar1(self):
        d = analyze(fixture())
        c,n = d['calibration'],d['noise']
        self.assertAlmostEqual(c['mean_slope_ppm'],250.,delta=20.)
        self.assertLess(c['affine_rmse_cm'],.002)
        self.assertAlmostEqual(n['rho'],.6,delta=.1)
        self.assertAlmostEqual(n['scale_test'],1.,delta=.15)
        self.assertLess(n['fitted_rmse'],n['configured_rmse'])
        self.assertEqual(n['lags'][0]['lag'],1)

    def test_validation(self):
        data = fixture()
        lines,noise = data['lines'],data['noise']
        for d in (dict(lines=lines[1:]),dict(lines=lines+[lines[0]]),
                  dict(noise=[[r[0],r[1]*2,r[2],r[3]] for r in noise]),
                  dict(noise=noise[:-1]+[[*noise[-1][:3],0.]])):
            with self.assertRaises(ValueError):
                analyze(d)
