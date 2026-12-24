"""Causality, exact structural shifts and delayed feedback."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from spectrometer_online import (ChangeTracker,OnlineScale,SmoothSwitch,TwoStageTracker,blend_forecasts,intervals,
                                 match_events,multiscale_null_peaks,null_peak,replay,threshold_quantile)
from spectrometer_weak_change import MULTISCALE_WINDOWS,WeakEvidence,WindowWeights
from spectrometer_transition import (DURATIONS,NOISE_EDGES,NOISE_STRENGTHS,NOISE_SWITCH,SWITCH_THRESHOLDS,SwitchNoise,
                                     duration_model,fit_banded_noise_strength,fit_switch_policy,fit_transition_policy,
                                     hybrid_duration,local_noise_scale,noise_band,noise_strength_at,
                                     selected_duration,step_noise_threshold,strength_candidate,switch_candidate,
                                     tuned_hybrid_duration,tuned_switch_threshold)


class OnlineDrift(unittest.TestCase):
    def test_banded_strength_fits_horizon_and_noise_and_pools_sparse_bands(self):
        rows = []
        for horizon,low,high in ((1,0.,1.5),(4,.5,2.)):
            for sample in range(32):
                ratio,best = (.7,low) if sample<16 else (1.3,high) if sample<28 else (1.,1.)
                for i,strength in enumerate(NOISE_STRENGTHS):
                    width = .1+abs(strength-best)
                    rows.append(dict(model=strength_candidate(i)+'_online',series=sample,horizon_repeats=horizon,
                                     alarm_index=1,alarm_age=0,alarm_kind='step',alarm_noise_ratio=ratio,
                                     quantity='zero_cm',chosen_duration=0,lower_95=-width,upper_95=width,observed=0.))
        fitted = fit_banded_noise_strength(rows,(1,4))
        self.assertEqual([noise_band(v) for v in (.899,.9,1.299,1.3)],['low','nominal','nominal','high'])
        self.assertEqual([noise_strength_at(fitted,h,r) for h in (1,4) for r in (.7,1.3)],[0.,1.5,.5,2.])
        for h in (1,4):
            entry = fitted['horizons'][str(h)]['step']
            self.assertEqual(entry['noise_bands']['nominal']['source'],'pooled')
            self.assertEqual(entry['noise_bands']['nominal']['series_n'],4)
            self.assertEqual(noise_strength_at(fitted,h,1.),entry['strength'])

    def test_noise_strength_fits_each_horizon_and_keeps_current_strength_on_ties(self):
        rows = []
        for horizon,count,best in ((1,6,.25),(4,6,1.5),(8,6,None),(16,5,0.)):
            for i,strength in enumerate(NOISE_STRENGTHS):
                width = .1 if best is None else .1+abs(strength-best)
                for series in range(count):
                    rows.append(dict(model=strength_candidate(i)+'_online',series=series,horizon_repeats=horizon,
                                     alarm_index=1,alarm_age=0,alarm_kind='step',quantity='zero_cm',chosen_duration=0,
                                     lower_95=-width,upper_95=width,observed=0.))
        learned = fit_switch_policy(rows,(1,4,8,16),noise_strength=True)['horizons']
        self.assertEqual([learned[str(h)]['step']['strength'] for h in (1,4,8,16)],[.25,1.5,1.,1.])
        self.assertEqual(learned['16']['step']['source'],'current_strength')

    def test_step_strength_preserves_limits_and_the_two_baseline_values(self):
        plan = dict(noise_switch=dict(NOISE_SWITCH),hybrid_switch=dict(kind='slope',min_ratio=1.4),
                    switch_policy={'horizons':{'4':dict(step=dict(min_ratio=1.2)),'8':dict(step=dict(min_ratio=None))}})
        self.assertAlmostEqual(step_noise_threshold(plan,4,'step',1.6,0.),1.2)
        self.assertAlmostEqual(step_noise_threshold(plan,4,'step',1.4,1.),1.68)
        self.assertAlmostEqual(step_noise_threshold(plan,4,'step',1.6,2.),1.92)
        self.assertEqual(step_noise_threshold(plan,4,'step',.75,2.),1.)
        self.assertEqual(step_noise_threshold(plan,4,'slope',1.6,2.),1.)
        self.assertIsNone(step_noise_threshold(plan,8,'step',1.6,2.))

    def test_step_noise_switch_uses_noise_only_for_steps(self):
        clock = np.arange(53)*60.
        values = np.zeros((len(clock),2))
        values[24:] += [.13,-.09]
        values[35:] += np.arange(len(clock)-35)[:,None]*[.02,.01]
        variance = np.broadcast_to(np.eye(2)*1.e-6,(len(clock),2,2))
        horizons = (1,4)
        plan = dict(noise_switch=dict(NOISE_SWITCH),step_noise_switch=True,
                    noise_strength_policy=dict(noise_edges=list(NOISE_EDGES),horizons={
                        str(h):dict(step=dict(strength=1.,noise_bands={'high':dict(strength=value),
                                                                    'low':dict(strength=1.)}))
                        for h,value in ((1,0.),(4,1.))}),
                    hybrid_switch=dict(kind='slope',min_ratio=1.4),
                    switch_policy={'horizons':{str(h):dict(step=dict(min_ratio=1.2),slope=dict(min_ratio=1.))
                                               for h in horizons}},
                    horizons={str(h):dict(bands={band:dict(duration=3) for band in ('near','moderate','high')})
                              for h in horizons})

        def update(tracker,times,*_):
            event = {30:(24,'step',15.),42:(35,'slope',13.)}.get(len(times))
            if event is not None:
                tracker.start,kind,score = event
                return dict(change_kind=kind,score=score)
            return None

        def estimate_noise(_,n):
            return (.64,.8) if n in (31,32) else (2.56,1.6)

        with patch.object(TwoStageTracker,'update',update), patch.object(SwitchNoise,'at',estimate_noise):
            folds = {fold['n']:fold for fold in replay(clock,values,variance,np.eye(2),horizons,24,
                     multiscale_threshold=15.,adaptive_threshold=10.,transition_plan=plan)}
        for n in (30,31,32):
            fold = folds[n]
            self.assertEqual(fold['predictions']['hybrid_noise'],fold['predictions']['hybrid_step_noise'])
            self.assertEqual(fold['transition_durations']['hybrid_step_noise'],{1:3,4:3})
            self.assertEqual(fold['alarm_switch_thresholds']['hybrid_step_noise'],{1:1.92,4:1.92})
            self.assertEqual(fold['transition_durations']['hybrid_step_tuned'],{1:0,4:3})
            self.assertEqual(fold['alarm_noise_band'],'high')
        self.assertEqual(folds[31]['local_noise_ratio'],.64)
        fold = folds[42]
        self.assertEqual(fold['transition_durations']['hybrid_noise'],{1:3,4:3})
        self.assertEqual(fold['transition_durations']['hybrid_step_noise'],{1:0,4:0})
        self.assertEqual(fold['alarm_switch_thresholds']['hybrid_step_noise'],{1:1.,4:1.})
        self.assertEqual(fold['predictions']['hybrid_step_noise'],fold['predictions']['adaptive_windows'])
        self.assertEqual(fold['predictions']['hybrid_step_tuned'],fold['predictions']['adaptive_windows'])
        np.testing.assert_allclose(fold['predictions']['hybrid_step_noise']['prediction'],[[.27,-.02],[.33,.01]],atol=1.e-9)

    def test_switch_noise_scales_with_noise_and_cancels_irregular_linear_drift(self):
        clock = np.cumsum(np.resize([30.,89.],80))
        pattern = np.resize([-1.,1.],80)
        amplitude = np.repeat([1.,2.,.5,1.], [24,24,24,8])
        values = (pattern*amplitude)[:,None]*[.02,120.]
        values += clock[:,None]*[.001,1.5]
        tracker = SwitchNoise(clock,values,24,NOISE_SWITCH)
        self.assertEqual(tracker.at(26),(1.,1.))
        np.testing.assert_allclose(tracker.at(50),(2.,math.sqrt(2.)),rtol=1.e-12)
        np.testing.assert_allclose(tracker.at(74),(.5,.75),rtol=1.e-12)
        np.testing.assert_allclose(local_noise_scale(clock,clock[:,None]*[2.,3.]),0.,atol=1.e-12)
        altered = values.copy()
        altered[48:] += 1.e6
        self.assertEqual(SwitchNoise(clock,altered,24,NOISE_SWITCH).at(50),tracker.at(50))

    def test_noise_cutoff_stays_in_detector_domain_and_preserves_always_smooth(self):
        plan = dict(hybrid_switch=dict(kind='slope',min_ratio=1.4),
                    switch_policy={'horizons':{'4':{'step':{'min_ratio':None},'slope':{'min_ratio':1.2}}}})
        self.assertIsNone(tuned_switch_threshold(plan,4,'step',1.6))
        self.assertEqual(tuned_switch_threshold(plan,4,'slope',.75),1.)
        self.assertAlmostEqual(tuned_switch_threshold(plan,4,'slope',1.6),1.92)

    def test_switch_thresholds_fit_by_kind_and_horizon_with_sparse_fallback(self):
        rows = []
        for horizon,kind in ((1,'step'),(16,'slope')):
            for series in range(8):
                ratio = (1.2 if series<4 else 1.8) if kind=='step' else (1.05 if series<4 else 1.2)
                for i,threshold in enumerate(SWITCH_THRESHOLDS):
                    abrupt = threshold is not None and ratio>=threshold
                    best_abrupt = kind=='slope' or series>=4
                    width = 1. if abrupt==best_abrupt else 4.
                    rows.append(dict(series=series,model=switch_candidate(i)+'_online',horizon_repeats=horizon,
                                     alarm_age=0,alarm_index=1,alarm_ratio=ratio,alarm_kind=kind,quantity='zero_cm',
                                     lower_95=-width,upper_95=width,observed=0.))
        learned = fit_switch_policy(rows,(1,16))
        self.assertEqual(learned['horizons']['1']['step']['min_ratio'],1.7)
        self.assertEqual(learned['horizons']['16']['slope']['min_ratio'],1.)
        self.assertIsNone(learned['horizons']['16']['step']['min_ratio'])
        self.assertEqual(learned['horizons']['1']['slope']['source'],'fixed_hybrid')
        self.assertEqual(learned['horizons']['1']['slope']['min_ratio'],1.4)

    def test_hybrid_rule_changes_only_confirmed_strong_slope_breaks(self):
        bands = ('near','moderate','high')
        plan = dict(hybrid_switch=dict(kind='slope',min_ratio=1.4),horizons={'4':dict(
                    bands={b:dict(duration=6) for b in bands},
                    kinds={kind:dict(bands={b:dict(duration=duration) for b in bands})
                           for kind,duration in (('step',3),('slope',9))})})
        self.assertEqual(hybrid_duration(plan,4,1.4,'slope'),0)
        self.assertEqual(hybrid_duration(plan,4,np.nextafter(1.4,0.),'slope'),9)
        self.assertEqual(hybrid_duration(plan,4,2.,'step'),3)
        self.assertEqual(hybrid_duration(plan,4,2.,None),6)

    def test_typed_policy_can_learn_different_transitions_for_strong_alarms(self):
        rows = []
        for kind,best in (('step',3),('slope',9)):
            for series in range(6):
                for duration in DURATIONS:
                    width = 1.+abs(duration-best)
                    for quantity in ('zero_cm','slope_ppm'):
                        rows.append(dict(series=f'{kind}-{series}',model=duration_model(duration)+'_online',
                                         horizon_repeats=8,alarm_age=0,alarm_ratio=1.6,alarm_kind=kind,
                                         quantity=quantity,lower_95=-width,upper_95=width,observed=0.))
        fitted = fit_transition_policy(rows,(8,),by_kind=True)
        self.assertEqual(selected_duration(fitted,8,1.6,'step'),3)
        self.assertEqual(selected_duration(fitted,8,1.6,'slope'),9)
        self.assertEqual(selected_duration(fitted,8,1.06,'slope'),9)
        self.assertEqual(fitted['horizons']['8']['kinds']['slope']['bands']['near']['source'],'kind_pooled')
        self.assertEqual(selected_duration(fitted,8,1.6,'unknown'),selected_duration(fitted,8,1.6))

    def test_transition_policy_learns_horizons_and_uses_pooled_fallback(self):
        rows = []
        for horizon,near_duration in ((1,0),(16,9)):
            for series in range(13):
                ratio = 1.08 if series<6 else 1.5 if series<12 else 1.3
                preferred = 12 if horizon==16 and ratio==1.5 else near_duration
                for duration in DURATIONS:
                    width = 1.+abs(duration-preferred)
                    for quantity,scale in (('zero_cm',.01),('slope_ppm',50.)):
                        rows.append(dict(series=series,model=duration_model(duration)+'_online',
                                         horizon_repeats=horizon,alarm_age=0,alarm_ratio=ratio,quantity=quantity,
                                         lower_95=-width*scale,upper_95=width*scale,observed=0.))
        fitted = fit_transition_policy(rows,(1,16))
        self.assertEqual(selected_duration(fitted,1,1.07),3)
        self.assertEqual(selected_duration(fitted,16,1.07),9)
        self.assertEqual(selected_duration(fitted,16,1.5),12)
        self.assertEqual(fitted['horizons']['16']['bands']['moderate']['source'],'pooled')
        self.assertEqual(selected_duration(fit_transition_policy([], (1,)),1,1.7),6)

    def test_replay_can_switch_different_horizons_at_different_rates(self):
        clock = np.arange(60)*60.
        values = np.zeros((len(clock),2))
        values[27:] += [.13,-.09]
        variance = np.broadcast_to(np.eye(2)*1.e-6,(len(clock),2,2))
        bands = ('near','moderate','high')
        kind_durations = {'step':3,'slope':6}
        plan = dict(alarm_kinds=list(kind_durations),hybrid_switch=dict(kind='slope',min_ratio=1.),
                    noise_switch=dict(NOISE_SWITCH),
                    switch_policy={'horizons':{str(h):{kind:{'min_ratio':1.}
                                                     for kind in kind_durations} for h in (1,4)}},
                    horizons={str(h):dict(
                    bands={band:dict(duration=duration) for band in bands},
                    kinds={kind:{'bands':{band:dict(duration=d) for band in bands}}
                           for kind,d in kind_durations.items()})
                    for h,duration in ((1,0),(4,9))})
        folds = replay(clock,values,variance,np.eye(2),(1,4),24,multiscale_threshold=15.,
                       adaptive_threshold=15.,transition_plan=plan)
        alarm = next(f for f in folds if 'adaptive_windows' in f['events'])
        self.assertEqual(alarm['tuned_weights'],{1:1.,4:0.})
        self.assertEqual(alarm['tuned_durations'],{1:0,4:9})
        self.assertEqual(alarm['predictions']['adaptive_tuned']['prediction'][0],
                         alarm['predictions']['adaptive_windows']['prediction'][0])
        self.assertEqual(alarm['predictions']['adaptive_tuned']['prediction'][1],
                         alarm['predictions']['adaptive_smooth']['prediction'][1])
        actual = alarm['events']['adaptive_windows']['change_kind']
        self.assertEqual(alarm['alarm_kind'],actual)
        self.assertEqual(alarm['transition_durations']['typed_tuned'],dict.fromkeys((1,4),kind_durations[actual]))
        duration = 0 if actual=='slope' else kind_durations[actual]
        self.assertEqual(alarm['transition_durations']['hybrid_tuned'],dict.fromkeys((1,4),duration))
        self.assertEqual(alarm['transition_durations']['hybrid_auto'],{1:0,4:0})
        self.assertEqual(alarm['transition_durations']['hybrid_noise'],{1:0,4:0})
        self.assertEqual(alarm['alarm_switch_thresholds']['hybrid_noise'],{1:1.,4:1.})
        self.assertEqual(tuned_hybrid_duration(plan,4,1.05,actual),0)
        if duration==0:
            self.assertEqual(alarm['transition_weights']['hybrid_tuned'],{1:1.,4:1.})
            self.assertEqual(alarm['predictions']['hybrid_tuned'],alarm['predictions']['adaptive_windows'])

    def test_window_weights_learn_from_arrived_measurements(self):
        clock = np.arange(60)*60.
        values = np.zeros((len(clock),2))
        values[:26] = np.array([-.10,.14])
        variance = np.broadcast_to(np.eye(2)*1.e-6,(len(clock),2,2))
        weighting = WindowWeights((16,48))
        self.assertEqual(weighting.update(clock[:16],values[:16],variance[:16],0),{0:1.})
        for n in range(17,48):
            weighting.update(clock[:n],values[:n],variance[:n],0)
        self.assertGreater(weighting.weights[0],weighting.weights[1])
        self.assertAlmostEqual(weighting.weights.sum(),1.)
        self.assertGreaterEqual(weighting.weights.min(),.175)
        weighting.reset()
        np.testing.assert_array_equal(weighting.weights,[.5,.5])

    def test_smooth_switch_preserves_previous_model_and_handles_another_alarm(self):
        switch = SmoothSwitch()
        self.assertEqual(switch.components(39),[(1.,0,39)])
        switch.switch(40,29)
        self.assertEqual(switch.components(40),[(1.,0,39)])
        midpoint = switch.components(43)
        self.assertEqual(midpoint,[(.5,0,39),(.5,29,43)])
        switch.switch(44,34)
        self.assertEqual(switch.components(44),midpoint)
        self.assertEqual(switch.components(50),[(1.,34,50)])

    def test_mixture_variance_includes_disagreement(self):
        start = dict(prediction=[[1.,1.]],standard_uncertainty=[[2.,2.]],tau_s=30.,
                     repeatability_covariance=[[4.,0.],[0.,4.]])
        end = dict(prediction=[[5.,5.]],standard_uncertainty=[[3.,3.]],tau_s=70.,
                   repeatability_covariance=[[9.,0.],[0.,9.]])
        blended = blend_forecasts([(.75,start),(.25,end)])
        np.testing.assert_allclose(blended['prediction'],[[2.,2.]])
        np.testing.assert_allclose(np.square(blended['standard_uncertainty']),[[8.25,8.25]])
        np.testing.assert_allclose(blended['repeatability_covariance'],np.eye(2)*5.25)

    def test_multiscale_does_not_count_identical_short_windows_twice(self):
        clock = np.arange(32)*60.
        values = np.zeros((len(clock),2))
        variance = np.zeros((len(clock),2,2))
        evidence = WeakEvidence(clock[:20],values[:20],MULTISCALE_WINDOWS)
        evidence.candidates = lambda *args: {(13,0):3.}
        for n in range(20,27):
            self.assertIsNone(evidence.update(clock[:n],values[:n],variance[:n],0)[0])
        self.assertEqual(evidence.update(clock[:27],values[:27],variance[:27],0),(13,6.))

    def test_multiscale_peak_matches_first_alarm_rule(self):
        clock = np.cumsum(np.resize([56.,64.,47.,72.],62))
        values = np.zeros((len(clock),2))
        values[28:] += np.array([.021,-.016])
        variance = np.broadcast_to(np.eye(2)*1.e-6,(len(clock),2,2))
        peak = multiscale_null_peaks(clock,values,variance,24)['multiscale_peak']
        self.assertGreater(peak,0.)
        for threshold,expect_alarm in ((peak,False),(np.nextafter(peak,-np.inf),True)):
            tracker = TwoStageTracker(clock[:24],values[:24],threshold,MULTISCALE_WINDOWS)
            alarms = [a for n in range(24,len(clock)+1)
                      if (a:=tracker.update(clock[:n],values[:n],variance[:n])) is not None]
            self.assertEqual(bool(alarms),expect_alarm)
            if expect_alarm:
                self.assertLessEqual(abs(alarms[0]['change_after_n']-28),2)

    def test_two_stage_detects_weak_changes_and_calibrates_first_alarm(self):
        clock = np.cumsum(np.resize([47.,63.,56.,72.],62))
        variance = np.broadcast_to(np.eye(2)*1.e-6,(len(clock),2,2))
        for kind in ('step','slope'):
            cut = 28
            values = np.zeros((len(clock),2))
            magnitude = np.ones(len(clock)-cut) if kind=='step' else (clock[cut:]-clock[cut])/600.
            values[cut:] = magnitude[:,None]*np.array([.019,-.015])
            peak = null_peak(clock,values,variance,24,two_stage=True)['weak_peak']
            self.assertGreater(peak,0.)
            for threshold,expect_alarm in ((peak,False),(np.nextafter(peak,-np.inf),True)):
                tracker = TwoStageTracker(clock[:24],values[:24],threshold)
                alarms = [a for n in range(24,len(clock)+1)
                          if (a:=tracker.update(clock[:n],values[:n],variance[:n])) is not None]
                self.assertEqual(bool(alarms),expect_alarm)
                if expect_alarm:
                    self.assertLessEqual(abs(alarms[0]['change_after_n']-cut),2)
                    self.assertGreaterEqual(alarms[0]['alarm_at_n'],cut+10)
                    self.assertEqual(alarms[0]['change_kind'],kind)

    def test_alarm_quantile_and_replay_boundary(self):
        self.assertEqual(threshold_quantile(list(range(9,18)),10),(17,9))
        with self.assertRaises(ValueError):
            threshold_quantile([12.]*8,10)
        clock = np.arange(60)*60.
        values = np.zeros((len(clock),2))
        values[27:] += [.13,-.09]
        variance = np.eye(2)[None,:,:]*np.full((len(clock),1,1),1.e-6)
        peak = null_peak(clock,values,variance,24)
        self.assertGreater(peak,8.)
        for threshold,expect_alarm in ((peak,False),(np.nextafter(peak,-np.inf),True)):
            tracker = ChangeTracker(True,threshold)
            alarm = any(tracker.update(clock[:n],values[:n],variance[:n]) is not None
                        for n in range(24,len(clock)+1))
            self.assertEqual(alarm,expect_alarm)

    def test_exact_changes_are_emitted_once(self):
        clock = np.arange(93)*60.
        values = np.zeros((len(clock),2))
        cuts = [27,49,71]
        for i,cut in enumerate(cuts):
            values[cut:] += [-.1,.18] if i%2 else [.15,-.08]
        variance = np.zeros((len(clock),2,2))
        for multiple,expected in ((False,cuts[:1]),(True,cuts)):
            tracker = ChangeTracker(multiple)
            alarms = []
            for n in range(24 if multiple else 37,len(clock)+1):
                event = tracker.update(clock[:n],values[:n],variance[:n])
                if event is not None:
                    alarms.append(event)
            matched = match_events(alarms,cuts,clock)
            self.assertEqual([event['truth_after_n'] for event in matched],expected)
            for event,cut in zip(matched,expected):
                self.assertLessEqual(abs(event['change_after_n']-cut),5)
                self.assertEqual(event['delay_s'],60.*event['delay_repeats'])

    def test_predictions_do_not_use_unseen_targets(self):
        clock = 60.*np.arange(44)
        values = np.column_stack((clock/1.e5,-clock/1.e5))
        variance = np.zeros((len(clock),2,2))
        changed = values.copy()
        changed[24:] += 1.
        def first(x):
            return next(replay(clock,x,variance,np.eye(2),(1,4,16),24))
        self.assertEqual(first(values),first(changed))

    def test_update_only_on_target_arrival(self):
        live = OnlineScale(1.)
        self.assertEqual(live.issue(8,0.,1.),(-1.,1.))
        live.observe(7,3.)
        self.assertEqual(live.resolved,0)
        live.observe(8,3.)
        next_bounds = live.issue(9,0.,1.)
        self.assertAlmostEqual(next_bounds[1],math.exp(.25*.95))
        live.observe(8,3.)
        self.assertEqual(live.resolved,1)
        live.observe(9,0.)
        self.assertEqual(live.resolved,2)
        self.assertAlmostEqual(live.issue(10,0.,1.)[1],math.exp(.25*.90))

    def test_feedback_count_respects_each_horizon(self):
        repeats = [dict(repeat=i+1,time_s=60.*i,zero_cm=1.,slope_ppm=1.) for i in range(26)]
        folds = [dict(n=n,steps=[1,4],events={},starts={'multiple':0},predictions={'multiple':
                      dict(prediction=[[0.,0.],[0.,0.]],standard_uncertainty=[[1.,1.],[1.,1.]])})
                 for n in range(20,23)]
        initial = {(h,q):1. for h in (1,4) for q in ('zero_cm','slope_ppm')}
        last,_ = list(intervals(repeats,folds,initial))[-1]
        self.assertEqual([r['feedback_n'] for r in last if r['model']=='multiple_online'],[2,2,0,0])
