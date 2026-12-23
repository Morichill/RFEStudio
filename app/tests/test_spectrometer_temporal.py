"""Exact quadratic drift and irregular-time holdout checks."""
import unittest
import numpy as np
from spectrometer_temporal import analyze,detect_change,kernel,rolling,split_count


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

    def test_exact_rolling_quadratic_on_irregular_grid(self):
        t,y = fixture(False)
        horizons = np.array([1,4,16])
        folds = list(rolling(t,y,np.zeros((len(t),2,2)),np.eye(2),horizons,32))
        self.assertEqual([fold['train_count'] for fold in folds],list(range(32,49)))
        for fold in folds:
            targets = fold['train_count']-1+horizons
            np.testing.assert_allclose(fold['models']['quadratic']['prediction'],y[targets],atol=1.e-13)
        with self.assertRaises(ValueError):
            list(rolling(t,y,np.zeros((len(t),2,2)),np.eye(2),horizons,49))

    def test_rolling_estimates_unknown_centre_variance_from_each_prefix(self):
        from tests.test_spectrometer_repeatability import fixture as standard
        from spectral_standard import analyze as api

        rows = [r[:4] for r in standard()]
        cutoff = sorted({r[3] for r in rows})[31]
        # Alter centre residuals as well as shifts after the first origin.
        first_line = min(r[1] for r in rows)
        changed = [[k,x,y+(x==first_line)*.25+.1,t] if t>cutoff else [k,x,y,t] for k,x,y,t in rows]
        def windows(data):
            return api(dict(lines=data),windows=((1,4,8,16),32))['calibration']['decomposition']['windows']

        left,right = windows(rows),windows(changed)
        next_right = next(right)['models']
        for name,model in next(left)['models'].items():
            for key in ('prediction','standard_uncertainty','tau_s'):
                self.assertEqual(model[key],next_right[name][key])
        self.assertNotEqual(next(left)['models']['linear']['prediction'],
                            next(right)['models']['linear']['prediction'])

    def test_exact_change_and_causal_suffix_forecast(self):
        clock,path = fixture(False)
        cut,origin = 17,32
        t = (clock-clock[cut])/(clock[-1]-clock[0])
        variance = np.zeros((len(clock),2,2))
        self.assertIsNone(detect_change(clock[:origin],path[:origin],variance[:origin])[0])
        shifted = path.copy()
        shifted[cut:] += np.array([.15,-.08])+t[cut:,None]*np.array([.03,.12])
        before = next(rolling(clock,shifted,variance,np.eye(2),(1,4,16),cut,adaptive=True))
        self.assertEqual(before['regime'],'stable')

        def first(data):
            return next(rolling(clock,data,variance,np.eye(2),(1,4,16),origin,adaptive=True))
        result = first(shifted)
        self.assertEqual((result['regime'],result['change_start']),('changed',cut))
        models = result['models']
        expected = shifted[origin-1+np.array([1,4,16])]
        np.testing.assert_allclose(models['recent_quadratic']['prediction'],expected,atol=1.e-13)
        altered = shifted.copy()
        altered[origin:] += .9
        self.assertEqual(first(altered)['change_start'],cut)
        self.assertEqual(first(altered)['models']['recent_quadratic']['prediction'],
                         models['recent_quadratic']['prediction'])
