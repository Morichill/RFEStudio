"""Generate three disjoint sets of synthetic dated standard spectra."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from capacity import Scheduler


def generate(rng,change=None,*,multiple=None,weak=False,typed=None,count=None,noise_shifts=()):
    count = count or (96 if multiple is not None else 64)
    time = np.r_[0,np.cumsum(rng.integers(30,91,count-1))]
    clock = time/time[-1]
    drift = clock[:,None]*rng.uniform(-.15,.15,2)
    if rng.random()<.5:
        drift += clock[:,None]**2*rng.uniform(.14,.36,2)*rng.choice([-1,1],2)
    tau = rng.uniform(100.,520.)
    amplitude = rng.uniform(.006,.021)
    noise = np.full(count,amplitude)
    for cut in multiple if multiple is not None else (() if change is None else (change,)):
        # A step at the first new repeat and a new slope in scaled spectral coordinates.
        directions = rng.choice([-1,1],2)
        if typed=='step':
            drift[cut:] += directions*rng.uniform(.09,.22,2)
        elif typed=='weak_step':
            drift[cut:] += directions*rng.uniform(.035,.080,2)
        elif typed=='slope':
            drift[cut:] += directions*(clock[cut:,None]-clock[cut])*rng.uniform(1.8,3.4,2)
        elif weak:
            if rng.random()<.65:
                drift[cut:] += directions*rng.uniform(.018,.048,2)
            else:
                drift[cut:] += directions*(clock[cut:,None]-clock[cut])*rng.uniform(.10,.24,2)
        else:
            drift[cut:] += directions*(rng.uniform(.055,.15,2)
                                      +(clock[cut:,None]-clock[cut])*rng.uniform(.16,.42,2))
        if multiple is not None and not weak:
            noise[cut:] = amplitude*rng.uniform(.8,2.4)
    for cut,factor in noise_shifts:
        noise[cut:] = amplitude*factor
    innovations = rng.normal(size=(count,2)) @ np.array([[1.,.35],[0.,np.sqrt(1.-.35**2)]])
    state = amplitude*innovations[0]
    reference = np.array([7150.,7550.,7900.,8300.,8660.,9180.])
    sigma = rng.uniform(.006,.016,len(reference))
    for i,innovation in enumerate(innovations):
        if i:
            alpha = np.exp(-(time[i]-time[i-1])/tau)
            state = alpha*state+noise[i]*np.sqrt(1.-alpha**2)*innovation
        zero,scaled_tilt = drift[i]+state
        response = reference+zero+scaled_tilt*(reference-8000.)/2000.+sigma*rng.normal(size=len(reference))
        for line,value,width in zip(reference,response,sigma):
            yield i+1,line,value,time[i],width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,help='override the default seed for a fresh set of cohorts')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--regime-shifts',action='store_true')
    modes.add_argument('--multiple-shifts',action='store_true')
    modes.add_argument('--alarm-calibration',action='store_true',help='include independent stable threshold series')
    modes.add_argument('--weak-shifts',action='store_true',help='generate independent weak-change and stable threshold series')
    modes.add_argument('--multiscale-shifts',action='store_true',help='generate weak changes and a separate stable audit')
    modes.add_argument('--adaptive-window-shifts',action='store_true',help='generate an independent weak-change comparison')
    modes.add_argument('--transition-shifts',action='store_true',help='generate a separate transition-duration tuning cohort')
    modes.add_argument('--typed-transition-shifts',action='store_true',help='generate independent strong steps and slope breaks')
    modes.add_argument('--hybrid-transition-shifts',action='store_true',help='generate a new control for hybrid switching')
    modes.add_argument('--switch-threshold-shifts',action='store_true',help='generate independent immediate-switch tuning data')
    modes.add_argument('--noise-switch-shifts',action='store_true',help='stress switching on independent noise regimes')
    parser.add_argument('--noise-strength-cohort',action='store_true',help='add noisy step series for tuning correction strength')
    parser.add_argument('--weak-step-noise',action='store_true',help='expand the tuning and control cohorts of weak steps')
    args = parser.parse_args()
    if args.seed is not None and args.seed<0:
        parser.error('--seed must be nonnegative.')
    if (args.noise_strength_cohort or args.weak_step_noise) and not args.noise_switch_shifts:
        parser.error('Noise-strength cohorts require --noise-switch-shifts.')
    typed_shifts = (args.typed_transition_shifts or args.hybrid_transition_shifts or
                    args.switch_threshold_shifts or args.noise_switch_shifts)
    stable_audit = args.multiscale_shifts or args.adaptive_window_shifts or args.transition_shifts or typed_shifts
    weak_shifts = args.weak_shifts or stable_audit
    multiple_shifts = args.multiple_shifts or args.alarm_calibration or weak_shifts
    sizes = dict(selection=64,calibration=119,test=192) if args.regime_shifts else dict(selection=48,calibration=79,test=192)
    if multiple_shifts:
        sizes = dict(calibration=48,test=48)
    if args.alarm_calibration or weak_shifts:
        sizes['threshold'] = 96
    if stable_audit:
        sizes.update(threshold=128,stable_audit=128)
    if args.transition_shifts:
        sizes['transition_tune'] = 64
    if typed_shifts:
        sizes.update(test=64,threshold=96,stable_audit=64,transition_tune=128)
    if args.switch_threshold_shifts or args.noise_switch_shifts:
        sizes['switch_tune'] = 80
    if args.noise_strength_cohort:
        sizes['noise_strength_tune'] = 96
    if args.weak_step_noise:
        sizes.update(noise_strength_tune=288,test=192,stable_audit=96)
    args.out.mkdir(parents=True,exist_ok=True)
    scheduler = Scheduler(args.out)
    _,ticket = scheduler.check(dict(kind='spectral-standard',ram=8*2**20,disk=sum(sizes.values())*64*1024,
                                    vram=0,limits=[]),hold=True)
    try:
        seed_key = (282709 if args.noise_switch_shifts else
                    894217 if args.switch_threshold_shifts else 560739 if args.hybrid_transition_shifts else
                    879143 if args.typed_transition_shifts else
                    190673 if args.transition_shifts else
                    419837 if args.adaptive_window_shifts else 836907 if args.multiscale_shifts else
                    210489 if args.weak_shifts else 528491 if args.alarm_calibration else
                    794381 if multiple_shifts else 620719 if args.regime_shifts else 246037)
        seeds = np.random.SeedSequence(seed_key if args.seed is None else args.seed).spawn(len(sizes))
        manifest = []
        for (role,count),seed in zip(sizes.items(),seeds):
            folder = args.out/role
            folder.mkdir(exist_ok=True)
            if any(folder.glob('*.csv')):
                parser.error(f'Выберите пустую папку для генерации: {folder}')
            for index,child in enumerate(seed.spawn(count),1):
                with (folder/f'{role}-{index:03d}.csv').open('x',encoding='utf-8',newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('repeat','reference_cm','observed_cm','time_s','u_center_cm'))
                    rng = np.random.default_rng(child)
                    change = int(rng.integers(14,26)) if args.regime_shifts and rng.random()<.5 else None
                    changes = None
                    typed = None
                    noise_shifts = []
                    if typed_shifts:
                        changes = []
                        if role in ('test','transition_tune','switch_tune'):
                            typed = 'step' if index%2 else 'slope'
                            changes = [int(rng.integers(27,35))]
                        if args.noise_switch_shifts and role in ('test','stable_audit','noise_strength_tune'):
                            if args.weak_step_noise:
                                regime = ((.35,.65),(.85,1.2),(1.65,2.9))[(index-1)%3]
                                factor = rng.uniform(*regime)
                            else:
                                factor = rng.uniform(2.2,3.8) if (index-1)%4<2 else rng.uniform(.25,.55)
                            noise_shifts = [(int(rng.integers(24,28)),factor),(int(rng.integers(56,62)),1.)]
                            if role=='noise_strength_tune':
                                typed = 'step'
                            if role!='stable_audit':
                                changes = [int(rng.integers(38,46))]
                    elif multiple_shifts:
                        changes = []
                        if role not in ('threshold','stable_audit') and (
                                stable_audit and role in ('test','transition_tune') or rng.random()<.75):
                            changes = [int(rng.integers(start,start+7)) for start in (27,48,69)]
                    weak_step = args.weak_step_noise and role in ('test','noise_strength_tune')
                    writer.writerows(generate(rng,change,multiple=changes,weak=weak_shifts,
                                              typed='weak_step' if weak_step else typed,
                                              count=80 if typed_shifts else None,noise_shifts=noise_shifts))
                    if args.regime_shifts:
                        manifest.append((role,Path(stream.name).name,change))
                    if multiple_shifts:
                        row = role,Path(stream.name).name,' '.join(map(str,changes))
                        if typed_shifts:
                            row = (*row,'step' if weak_step else typed or '')
                        if args.noise_switch_shifts:
                            row = (*row,' '.join(str(cut) for cut,_ in noise_shifts),
                                   ' '.join(f'{factor:.9g}' for _,factor in noise_shifts))
                        manifest.append(row)
        if args.regime_shifts or multiple_shifts:
            with (args.out/'truth.csv').open('x',encoding='utf-8',newline='') as stream:
                writer = csv.writer(stream)
                fields = ('role','file','changes_after_n' if multiple_shifts else 'change_after_n')
                if typed_shifts:
                    fields = (*fields,'change_kinds')
                if args.noise_switch_shifts:
                    fields = (*fields,'noise_after_n','noise_factors')
                writer.writerow(fields)
                writer.writerows(manifest)
    finally:
        scheduler.release(ticket)


if __name__=='__main__':
    main()
