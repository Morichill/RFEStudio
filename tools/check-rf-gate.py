"""Quantify the effect of gate width, taper and band edges on synthetic echoes."""
import argparse
from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from capacity import Scheduler,estimate
from rf_time import bandpass_response,gated_response
from studies import write


def residual(result,target,centre):
    rows=np.asarray(result['rows'])
    difference=abs(rows[:,3]+1j*rows[:,4]-target)
    return dict(max_all=float(difference.max()),rms_all=float(np.sqrt((difference**2).mean())),
                max_inside_band=float(difference[centre].max()),
                rms_inside_band=float(np.sqrt((difference[centre]**2).mean())))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    result=args.out/'rf-time-gate.json'
    if result.exists():
        parser.error('Choose an output directory without a previous rf-time-gate.json.')
    f=1.e9+10.e6*np.arange(256)
    centre=slice(26,-26)
    settings=dict(start_hz=float(f[0]),step_hz=float(f[1]-f[0]),count=len(f),
                  central_points=len(f[centre]),first_amplitude=.4,second_amplitude=.15)
    scheduler=Scheduler(args.out)
    options=dict(filename='synthetic.s1p',time_domain=dict(padding=4),time_gate=True)
    _,ticket=scheduler.check(estimate('rf_network',dict(options=options),nbytes=20_000),True)
    try:
        results=[]
        for case,delays_ns in [('on_grid',(7.8125,31.25)),('off_grid',(7.64,31.07)),('overlap',(7.64,8.15))]:
            keep=.4*np.exp(-2j*np.pi*f*delays_ns[0]*1.e-9)
            omit=.15*np.exp(-2j*np.pi*f*delays_ns[1]*1.e-9)
            trace=(keep+omit)[:,None,None]
            for padding in (1,4):
                time=bandpass_response(f,trace,dict(channel='S11',window='rect',padding=padding))
                for start,stop,taper in [(0,100,0),(4,12,0),(4,12,1),(6.5,8,0),(6.5,8,.35)]:
                    gate=dict(start_ns=start,stop_ns=stop,taper_ns=taper)
                    gated=gated_response(f,trace,time,gate)
                    errors=residual(gated,keep,centre)
                    if start==0 and abs(errors['max_all']-.15)>1.e-13:
                        raise ArithmeticError('A full gate did not reproduce the original trace')
                    if case=='on_grid' and padding==1 and (start,stop)==(4,12) and errors['max_all']>1.e-13:
                        raise ArithmeticError('The on-grid echo was not isolated analytically')
                    results.append(dict(case=case,delays_ns=delays_ns,padding=padding,gate=gate,**errors))
        write(result,dict(settings=settings,cases=results))
    finally:
        scheduler.release(ticket)
    for item in results:
        if item['gate']['start_ns']==4 or item['case']=='overlap' and item['gate']['start_ns']==6.5:
            print(item['case'],f"x{item['padding']}",item['gate'],'max',f"{item['max_all']:.6g}",
                  'RMS central',f"{item['rms_inside_band']:.6g}")


if __name__=='__main__':
    main()
