"""Compare CPU and device transport for overlapping, shifted resonance lines."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from octree import Octree
from spectrometer_transition import noise_strength_at
from tests.test_spectral_ensemble import ensemble,fixture


def reference_rows(path):
    with path.open(encoding='utf-8') as stream:
        reader = csv.reader(line for line in stream if not line.startswith('#'))
        next(reader)
        return [[float(x) for x in row] for row in reader]


def compare(adapter,standard=False,repeatability=False,temporal=False,rolling=False,decision=None,policy_standard=None,
            monitor=None):
    from capacity import Scheduler
    from particle_gpu import GPU,RESERVE
    buffers = dict(amr_active=4,amr_prev=40*27,amr_csr=8*(1+26*27),
                   amr_ids=8*216,amr_next=8*216,amr_cells=40*27,
                   gas_bands=8*34*6,pic_pairs=128)
    scheduler = Scheduler(tempfile.gettempdir())
    amount = RESERVE+sum(buffers.values())
    _,token = scheduler.check(dict(kind='processing',ram=amount+64*2**20,vram=amount,disk=2**20,limits=[]),hold=True)
    try:
        examples = Path(__file__).resolve().parents[1]/'examples'
        measurements = reference_rows(examples/'spectral-measurement-synthetic.csv')
        s = dict(fixture(8.),gas_cov_samples=32,gas_measured_spectrum=measurements,
                 gas_detector_calibration_cm=.2,gas_detector_slope_ppm=10000.,
                 gas_detector_pivot_cm=7900.,gas_detector_calibration_rho=.45,gas_detector_noise_rho=.6)
        if standard or repeatability or temporal or rolling:
            from spectral_standard import analyze
            lines = 'standard-lines-synthetic.csv'
            if temporal or rolling:
                lines = 'standard-lines-temporal-synthetic.csv'
            elif repeatability:
                lines = 'standard-lines-timed-synthetic.csv'
            fitted = analyze(dict(lines=reference_rows(examples/lines),
                                  noise=reference_rows(examples/'standard-noise-synthetic.csv')))
            c,n = fitted['calibration'],fitted['noise']
            s.update(gas_detector_calibration_cm=c['zero_sigma_cm'],
                     gas_detector_slope_ppm=c['slope_sigma_ppm'],gas_detector_pivot_cm=c['pivot_cm'],
                     gas_detector_calibration_rho=c['rho'],gas_detector_noise_rho=n['rho'])
            if repeatability or temporal or rolling:
                d = c['decomposition']
                model = d['temporal']['models']['quadratic_time'] if temporal else d
                if rolling:
                    horizon,train_n,pivot,name,routes = decision or (16,32,c['pivot_cm'],'quadratic_time',None)
                    if monitor is not None:
                        path,origin,horizon,report,switch_override = monitor
                        warmup,threshold,weak_threshold,multiscale_threshold,adaptive_threshold,name = (
                            24,None,None,None,None,'multiple')
                        transition_plan = None
                        if report is not None:
                            warmup,pivot = report['min_train_n'],report['pivot_cm']
                            settings = report['alarm_calibration']
                            threshold = settings.get('threshold')
                            name = 'multiple_tuned'
                            if 'two_stage_threshold' in settings:
                                weak_threshold = settings['two_stage_threshold']
                                name = 'two_stage'
                            if 'multiscale_threshold' in settings:
                                multiscale_threshold = settings['multiscale_threshold']
                                name = 'multiscale'
                            if 'adaptive_threshold' in settings:
                                adaptive_threshold = settings['adaptive_threshold']
                                name = 'adaptive_smooth'
                            if 'transition_policy' in settings:
                                transition_plan = settings['transition_policy']
                                name = 'typed_tuned' if 'alarm_kinds' in transition_plan else 'adaptive_tuned'
                                if 'hybrid_switch' in transition_plan:
                                    name = 'hybrid_tuned'
                                if 'switch_policy' in transition_plan:
                                    name = 'hybrid_auto'
                                if 'noise_switch' in transition_plan:
                                    name = 'hybrid_noise'
                                if transition_plan.get('step_noise_switch'):
                                    name = 'hybrid_step_noise'
                                if 'noise_strength_policy' in transition_plan:
                                    name = 'hybrid_step_tuned'
                                if switch_override is not None:
                                    name = switch_override
                        windows = analyze(dict(lines=reference_rows(path),pivot=pivot),
                                          windows=((horizon,),warmup),monitor=True,
                                          alarm_threshold=threshold,weak_threshold=weak_threshold,
                                          multiscale_threshold=multiscale_threshold,adaptive_threshold=adaptive_threshold,
                                          transition_plan=transition_plan
                                          )['calibration']['decomposition']['windows']
                        fold = next((f for f in windows if f['n']==origin),None)
                        if fold is None or name not in fold['predictions']:
                            raise ValueError('Недоступная точка онлайн-прогноза.')
                        model = fold['predictions'][name]
                        selected_threshold = {'multiple_tuned':threshold,'two_stage':weak_threshold,
                                              'multiscale':multiscale_threshold,'adaptive_smooth':adaptive_threshold,
                                              'adaptive_tuned':adaptive_threshold,'typed_tuned':adaptive_threshold,
                                              'hybrid_tuned':adaptive_threshold,'hybrid_auto':adaptive_threshold,
                                              'hybrid_noise':adaptive_threshold,'hybrid_step_noise':adaptive_threshold,
                                              'hybrid_step_tuned':adaptive_threshold}.get(name)
                        print('Online temporal origin:',origin,'active after repeats',fold['starts'][name],
                              'horizon',horizon,'detector',name,'threshold',selected_threshold,'tau_s',model['tau_s'])
                        if transition_plan is not None:
                            print('Alarm kind:',fold['alarm_kind'],'chosen transition:',
                                  fold['transition_durations'][name][horizon],
                                  'new-model weight:',fold['transition_weights'][name][horizon])
                            if 'local_noise_ratio' in fold:
                                cutoff = fold['alarm_switch_thresholds'].get(name,{}).get(horizon)
                                print('Local noise ratio:',fold['local_noise_ratio'],'switch threshold at alarm:',cutoff)
                            if name=='hybrid_step_tuned' and fold.get('alarm_noise_band') and fold['alarm_kind']=='step':
                                strength = noise_strength_at(transition_plan['noise_strength_policy'],horizon,
                                                             fold['alarm_noise_ratio'])
                                print('Noise band at alarm:',fold['alarm_noise_band'],'strength:',strength)
                        elif adaptive_threshold is not None:
                            print('New-model weight:',fold['transition_weight'])
                    else:
                        windows = analyze(dict(lines=reference_rows(policy_standard or examples/lines),pivot=pivot),
                                          windows=((horizon,),train_n,routes is not None))['calibration']['decomposition']['windows']
                        fold = next(windows)
                        if routes is not None:
                            name = routes[fold['regime']]['model']
                            print('Detected regime:',fold['regime'],'change after repeats',fold['change_start'])
                        model = fold['models'][name]
                        print('Rolling temporal origin: train repeats',fold['train_count'],
                              'horizon',horizon,'model',name,'tau_s',model['tau_s'])
                    s['gas_detector_pivot_cm'] = pivot
                cov = np.asarray(model['repeatability_covariance'])
                if temporal:
                    print('Held-out temporal models:',
                          {k:(v['rmse'],v['tau_s']) for k,v in d['temporal']['models'].items()})
                zero,slope = map(float,np.sqrt(np.diag(cov)))
                rho = float(np.clip(cov[0,1]/(zero*slope),-1.,1.)) if zero and slope else 0.
                s.update(gas_detector_calibration_cm=zero,gas_detector_slope_ppm=slope,
                         gas_detector_calibration_rho=rho)
                if not rolling:
                    print('Dated standard drift:',d['zero_drift_cm_per_h'],d['slope_drift_ppm_per_h'])
                print('Repeatability:',zero,slope)
            print('Standard calibration and noise:',c['zero_sigma_cm'],c['slope_sigma_ppm'],n['rho'])
        cpu = ensemble(s)
        card = GPU(adapter,27,True,True,True,buffers)
        try:
            print('Device:',card.name)
            g = Octree((3,)*3,(1.e-6,)*3,dict(parents=0,threshold=.2),1,card)
            gpu = ensemble(s,card,g)
        finally:
            card.close()
        for result in (cpu,gpu):
            detector = result['detector']
            batch = detector['ensemble']
            print(sum(detector['photons']),sum(batch['mean_photons']),
                  max(detector['uncertainty_photons']),max(batch['uncertainty_photons']),
                  batch['relative_std_difference'],batch['mean_transfer_photons'][0])
        for k in ('mean_photons','covariance_photons2','mean_transfer_photons'):
            np.testing.assert_allclose(cpu['detector']['ensemble'][k],gpu['detector']['ensemble'][k],
                                       rtol=1.e-8,atol=1.e-11)
        for left,right in zip(cpu['detector']['comparison']['rows'],gpu['detector']['comparison']['rows']):
            np.testing.assert_allclose([left['lower'],left['upper']],[right['lower'],right['upper']],atol=1.e-10)
            assert left['inside']==right['inside']
        before,after = (x['detector']['comparison'] for x in (cpu,gpu))
        for key in ('covariance_before_photons2','covariance_photons2'):
            np.testing.assert_allclose(before[key],after[key],rtol=1.e-8,atol=1.e-10)
        for key,value in before['band'].items():
            np.testing.assert_allclose(value,after['band'][key],atol=1.e-10)
        print('Band:',after['band'])
        for bin_result in after['rows']:
            print(bin_result['lo_cm'],bin_result['hi_cm'],bin_result['observed'],
                  bin_result['before_lower'],bin_result['before_upper'],
                  bin_result['lower'],bin_result['upper'],bin_result['inside'])
    finally:
        scheduler.release(token)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--standard',action='store_true')
    parser.add_argument('--repeatability',action='store_true')
    parser.add_argument('--temporal',action='store_true')
    parser.add_argument('--rolling',action='store_true',help='use residual covariance from the first rolling origin')
    parser.add_argument('--policy-report',type=Path,help='use a selected model from an independent-series report')
    parser.add_argument('--policy-horizon',type=int,default=16)
    parser.add_argument('--policy-standard',type=Path,help='dated CSV to refit a policy decision for the GPU check')
    parser.add_argument('--monitor-standard',type=Path,help='dated CSV to replay a multiple-change stream')
    parser.add_argument('--monitor-origin',type=int,default=80)
    parser.add_argument('--monitor-report',type=Path,help='read the tuned detector threshold from an online report')
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument('--monitor-fixed-switch',dest='monitor_switch',action='store_const',const='hybrid_auto',
                          help='use the frozen cutoff from a noise-switch report')
    switches.add_argument('--monitor-noise-switch',dest='monitor_switch',action='store_const',const='hybrid_noise',
                          help='use noise adaptation for both alarm kinds')
    switches.add_argument('--monitor-step-noise-switch',dest='monitor_switch',action='store_const',const='hybrid_step_noise',
                          help='use a single strength for step noise at every horizon')
    args = parser.parse_args()
    if args.rolling and (args.standard or args.repeatability or args.temporal):
        parser.error('--rolling selects its own calibration mode.')
    decision = None
    if args.policy_standard and not args.policy_report:
        parser.error('--policy-standard requires --policy-report.')
    if args.monitor_standard and (not args.rolling or args.policy_report or args.policy_horizon<1):
        parser.error('--monitor-standard requires --rolling and a positive --policy-horizon.')
    if args.policy_report:
        if not args.rolling:
            parser.error('--policy-report requires --rolling.')
        try:
            report = json.loads(args.policy_report.read_text(encoding='utf-8'))
            horizon = args.policy_horizon
            name = report['policy'][str(horizon)]['model']
            routes = report['adaptive_policy'][str(horizon)] if 'adaptive_policy' in report else None
            decision = horizon,report['min_train_n'],report['series'][0]['pivot_cm'],name,routes
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            parser.error(f'Не удалось прочитать правило выбора для горизонта {args.policy_horizon}: {exc}')
    monitor_report = None
    if args.monitor_report:
        if not args.monitor_standard:
            parser.error('--monitor-report requires --monitor-standard.')
        try:
            monitor_report = json.loads(args.monitor_report.read_text(encoding='utf-8'))
            settings = monitor_report['alarm_calibration']
            float(settings['multiscale_threshold'] if 'multiscale_threshold' in settings else settings['threshold'])
            if 'transition_policy' in settings and str(args.policy_horizon) not in settings['transition_policy']['horizons']:
                raise ValueError('Горизонт отсутствует в настроенной политике перехода.')
        except (OSError,ValueError,TypeError,KeyError) as exc:
            parser.error(f'Не удалось прочитать порог онлайн-детектора: {exc}')
    if args.monitor_switch and (monitor_report is None or 'noise_switch' not in settings.get('transition_policy',{})):
        parser.error('Switch override requires a report with online noise adaptation.')
    if args.monitor_switch=='hybrid_step_noise' and not settings['transition_policy'].get('step_noise_switch'):
        parser.error('--monitor-step-noise-switch requires a report with step-only noise adaptation.')
    monitor = ((args.monitor_standard,args.monitor_origin,args.policy_horizon,monitor_report,args.monitor_switch)
               if args.monitor_standard else None)
    compare(args.gpu,args.standard,args.repeatability,args.temporal,args.rolling,decision,args.policy_standard,monitor)
