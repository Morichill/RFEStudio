"""Exact quadratic drift and irregular-time holdout checks."""
import unittest
import numpy as np
from spectrometer_temporal import analyze,kernel,split_count


def fixture(noisy=True):
    rng = np.random.default_rng(814)
    time = np.cumsum(rng.integers(30,90,64)).astype(float)
    t = (time-time[0])/(time[-1]-time[0])
    path = np.column_stack((.08*t+.25*t*t,-.04*t+.12*t*t))
    if noisy:
        state = np.array([.007,-.009])
        for i in range(len(time)):
            alpha = np.exp(-(time[i]-time[i-1])/320.) if i else 0.
            state = alpha*state+.008*np.sqrt(1-alpha**2)*rng.normal(size=2)
            path[i] += state
    return time,path


class TemporalDrift(unittest.TestCase):
    def test_exact_quadratic(self):
        time,path = fixture(False)
        models = analyze(time,path,np.zeros((len(time),2,2)),np.eye(2))['models']
        np.testing.assert_allclose(models['quadratic']['prediction'],path[split_count(len(time)):],atol=1.e-13)
        self.assertGreater(models['linear']['rmse'][0],.02)

    def test_irregular_kernel_and_holdout(self):
        np.testing.assert_allclose(kernel(np.array([0.,3.]),np.array([0.,3.,5.]),2.),
                                   np.exp(-np.array([[0,3,5],[3,0,2]])/2))
        t,y = fixture()
        cov = np.broadcast_to(np.eye(2)*1.e-8,(len(t),2,2)).copy()
        a = analyze(t,y,cov,np.eye(2))
        changed = y.copy()
        changed[a['train_count']:] += 1.
        b = analyze(t,changed,cov,np.eye(2))
        for key,d in a['models'].items():
            self.assertEqual(d['prediction'],b['models'][key]['prediction'])
            self.assertEqual(d['tau_s'],b['models'][key]['tau_s'])
        self.assertGreater(a['models']['quadratic_time']['tau_s'],0.)

    def test_timed_standard_fixture(self):
        from tests.test_spectrometer_repeatability import fixture as standard
        from spectral_standard import analyze as api
        rows = [r[:4] for r in standard()]
        solved = api(dict(lines=rows))['calibration']['decomposition']['temporal']
        self.assertEqual(solved['train_count'],48)
        self.assertEqual(len(solved['models']['linear']['prediction']),16)
