"""Independent fixtures for model choice and finite-sample interval ranks."""
import unittest

from spectrometer_policy import MODELS,QUANTITIES,apply,conformal_scale,fit,fit_adaptive


def record(model,horizon,quantity,observed,predicted=0.,radius=1.):
    return dict(model=model,horizon_repeats=horizon,quantity=quantity,observed=observed,prediction=predicted,
                lower_95=predicted-radius,upper_95=predicted+radius,inside_95=abs(observed-predicted)<=radius)


class ModelPolicy(unittest.TestCase):
    def test_exact_conformal_order_statistic(self):
        rows = [record('linear',1,'zero_cm',2*i,radius=2.) for i in range(39,0,-1)]
        self.assertEqual(conformal_scale(rows),38.)
        with self.assertRaises(ValueError):
            conformal_scale(rows[:18])

    def test_model_choice_by_horizon_and_calibrated_replay(self):
        names = ('linear','linear_time','quadratic','quadratic_time')
        quantities = ('zero_cm','slope_ppm')
        selection = [record(name,h,q,0.,scale*abs(i-j))
                     for j,h in ((0,1),(3,16)) for i,name in enumerate(names)
                     for q,scale in zip(quantities,(.01,100.))]
        calibration = [record(name,h,q,2.)
                       for name in names for h in (1,16) for q in quantities for _ in range(19)]
        fitted = fit(selection,calibration,(1,16))
        self.assertEqual([fitted[h]['model'] for h in (1,16)],['linear','quadratic_time'])
        test = [record('linear',1,'zero_cm',2.),record('linear',16,'zero_cm',2.)]
        original,calibrated = list(apply(fitted,test))
        self.assertEqual([original['inside_95'],calibrated['inside_95']],[False,True])
        self.assertEqual(original['prediction'],calibrated['prediction'])
        self.assertEqual(calibrated['upper_95'],2.)

    def test_adaptive_choice_and_sparse_calibration(self):
        selection,calibration = [],[]
        for regime in ('stable','changed'):
            candidates = MODELS if regime=='stable' else MODELS+tuple('recent_'+name for name in MODELS)
            for name in candidates:
                for quantity in QUANTITIES:
                    best = 'linear' if regime=='stable' else 'recent_linear'
                    selection.extend(dict(record(name,1,quantity,0.,float(name!=best)),regime=regime) for _ in range(8))
                    calibration.extend(dict(record(name,1,quantity,2. if regime=='stable' else 5.),
                                            regime=regime,series=i) for i in range(19))
        baseline = {1:{'model':'linear'}}
        policy = fit_adaptive(selection,calibration,[1],baseline)
        self.assertEqual(policy[1]['changed']['model'],'recent_linear')
        self.assertEqual(policy[1]['changed']['interval_scale']['zero_cm'],5.)
        self.assertEqual(policy[1]['stable']['interval_scale']['zero_cm'],2.)
        sparse = [row for row in calibration if row['regime']=='stable' or row['series']!=0]
        pooled = fit_adaptive(selection,sparse,[1],baseline)
        for regime in ('stable','changed'):
            self.assertEqual(pooled[1][regime]['interval_scope'],'pooled')
            self.assertEqual(pooled[1][regime]['interval_scale']['zero_cm'],5.)
