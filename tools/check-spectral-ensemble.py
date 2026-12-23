"""Compare CPU and device transport for overlapping, shifted resonance lines."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from octree import Octree
from tests.test_spectral_ensemble import ensemble,fixture


def compare(adapter):
    from capacity import Scheduler
    from particle_gpu import GPU,RESERVE
    buffers = dict(amr_active=4,amr_prev=40*27,amr_csr=8*(1+26*27),
                   amr_ids=8*216,amr_next=8*216,amr_cells=40*27,
                   gas_bands=8*34*6,pic_pairs=128)
    scheduler = Scheduler(tempfile.gettempdir())
    amount = RESERVE+sum(buffers.values())
    _,token = scheduler.check(dict(kind='processing',ram=amount+64*2**20,vram=amount,disk=2**20,limits=[]),hold=True)
    try:
        reference = Path(__file__).resolve().parents[1]/'examples'/'spectral-measurement-synthetic.csv'
        with reference.open(encoding='utf-8') as stream:
            reader = csv.reader(line for line in stream if not line.startswith('#'))
            next(reader)
            measurements = [[float(x) for x in row] for row in reader]
        s = dict(fixture(8.),gas_cov_samples=32,gas_measured_spectrum=measurements,
                 gas_detector_calibration_cm=.2,gas_detector_slope_ppm=10000.,
                 gas_detector_pivot_cm=7900.,gas_detector_calibration_rho=.45,gas_detector_noise_rho=.6)
        cpu = ensemble(s)
        card = GPU(adapter,27,True,True,True,buffers)
        try:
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
    compare(parser.parse_args().gpu)
