"""Reproduce the analytic RF fixtures and compare OpenCL and CPU."""
import argparse
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from capacity import Scheduler,estimate
from rf_network import solve
from tests.test_rf_network import example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',required=True,type=int)
    args = parser.parse_args()
    tests = unittest.defaultTestLoader.loadTestsFromNames(['tests.test_rf_network','tests.test_rf_quality'])
    result = unittest.TextTestRunner().run(tests)
    if not result.wasSuccessful():
        return 1
    scheduler = Scheduler(tempfile.gettempdir())
    fit = dict(channel='S21',min_hz=9.95e9,max_hz=10.05e9,delay_s=1.8e-9,hanger=True)
    for name in ('rf-matched.s2p','rf-hanger.s2p','rf-salisbury.s1p','rf-diagnostic.s2p'):
        options = example(name,backed=name.endswith('.s1p'),fit=fit if name=='rf-hanger.s2p' else None)
        _,ticket = scheduler.check(estimate('rf_network',dict(options=options)),True)
        try:
            cpu = solve({},options,lambda *_:None)
        finally:
            scheduler.release(ticket)
        options['gpu'] = args.gpu
        _,ticket = scheduler.check(estimate('rf_network',dict(options=options)),True)
        try:
            gpu = solve({},options,lambda *_:None)
        finally:
            scheduler.release(ticket)
        baseline = np.array(cpu['rows'],dtype=float)
        accelerated = np.array(gpu['rows'],dtype=float)
        np.testing.assert_allclose(accelerated,baseline,atol=2.e-14,rtol=0.,equal_nan=True)
        assert gpu['diagnostics']==cpu['diagnostics']
        assert gpu['fit']==cpu['fit'] and gpu['fit_error']==cpu['fit_error']
        error = np.max(np.abs(accelerated[:,5:8]-baseline[:,5:8]))
        print(f'{name} | {gpu["device"]} | {len(baseline)} points | max Δ(R,T,balance) {error:.3g}')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
