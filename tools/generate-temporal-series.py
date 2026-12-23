"""Generate three disjoint sets of synthetic dated standard spectra."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from capacity import Scheduler


def generate(rng):
    time = np.r_[0,np.cumsum(rng.integers(30,91,63))]
    clock = time/time[-1]
    drift = clock[:,None]*rng.uniform(-.15,.15,2)
    if rng.random()<.5:
        drift += clock[:,None]**2*rng.uniform(.14,.36,2)*rng.choice([-1,1],2)
    tau = rng.uniform(100.,520.)
    amplitude = rng.uniform(.006,.021)
    innovations = rng.normal(size=(64,2)) @ np.array([[1.,.35],[0.,np.sqrt(1.-.35**2)]])
    state = amplitude*innovations[0]
    reference = np.array([7150.,7550.,7900.,8300.,8660.,9180.])
    sigma = rng.uniform(.006,.016,len(reference))
    for i,innovation in enumerate(innovations):
        if i:
            alpha = np.exp(-(time[i]-time[i-1])/tau)
            state = alpha*state+amplitude*np.sqrt(1.-alpha**2)*innovation
        zero,scaled_tilt = drift[i]+state
        response = reference+zero+scaled_tilt*(reference-8000.)/2000.+sigma*rng.normal(size=len(reference))
        for line,value,width in zip(reference,response,sigma):
            yield i+1,line,value,time[i],width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    sizes = dict(selection=48,calibration=79,test=192)
    args.out.mkdir(parents=True,exist_ok=True)
    scheduler = Scheduler(args.out)
    _,ticket = scheduler.check(dict(kind='spectral-standard',ram=8*2**20,disk=sum(sizes.values())*64*1024,
                                    vram=0,limits=[]),hold=True)
    try:
        seeds = np.random.SeedSequence(246037).spawn(len(sizes))
        for (role,count),seed in zip(sizes.items(),seeds):
            folder = args.out/role
            folder.mkdir(exist_ok=True)
            if any(folder.glob('*.csv')):
                parser.error(f'Выберите пустую папку для генерации: {folder}')
            for index,child in enumerate(seed.spawn(count),1):
                with (folder/f'{role}-{index:03d}.csv').open('x',encoding='utf-8',newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('repeat','reference_cm','observed_cm','time_s','u_center_cm'))
                    writer.writerows(generate(np.random.default_rng(child)))
    finally:
        scheduler.release(ticket)


if __name__=='__main__':
    main()
