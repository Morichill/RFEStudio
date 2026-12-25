"""Verify Floquet power and material-loss closure on the bundled periodic absorber."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from capacity import Scheduler,estimate
from lab import loss_maps
import volume


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int)
    args=parser.parse_args()
    demo=json.loads((ROOT/'examples'/'RFE_Floquet_Absorber.optics.json').read_text('utf-8'))
    config=demo['settings']['volume']['config']
    project=dict(wavelengths=[config['lo']])
    scheduler=Scheduler(Path(tempfile.gettempdir()))
    previous=None
    for dx in (12000,8000):
        lab=dict(kind='floquet',I=1000)
        if dx==8000 and args.gpu is not None:
            lab['loss_gpu']=args.gpu
        setup=dict(config,dx=dx,lab=lab)
        _,ticket=scheduler.check(estimate('volume',dict(project=project,options=setup)),True)
        try:
            result=volume.solve(project,setup,lambda *_:None)
        finally:
            scheduler.release(ticket)
        analysis=result['analysis']
        expected_orders=({(-1,0),(0,0),(1,0)},{(-1,0),(0,0)})
        for spectrum,expected in zip(analysis['spectra'],expected_orders,strict=True):
            balance=spectrum['balance']
            assert {tuple(row[:2]) for row in spectrum['orders']}==expected
            assert max(abs(balance[k]) for k in ('delta_r','delta_t'))<.001
            print(f'dx={dx} nm theta={spectrum["row"]["theta"]:g}° orders={len(expected)} '
                  f'R={balance["order_r"]:.6f} T={balance["order_t"]:.6f} '
                  f'dR={balance["delta_r"]:.3g} dT={balance["delta_t"]:.3g}',flush=True)
        residual=abs(analysis['balance']['residual'])
        np.testing.assert_allclose(sum(r['A'] for r in analysis['materials']),analysis['volumeA'],rtol=1.e-13)
        print(f'A_flux={analysis["balance"]["flux_a"]:.6f} A_volume={analysis["volumeA"]:.6f} '
              f'residual={residual:.6f} ({analysis["loss_device"]})',flush=True)
        if previous is not None:
            assert residual<.02 and residual<previous
        previous=residual
        if 'loss_gpu' in lab:
            # Reconstruct the same normalized complex field from the published maps.
            maps=analysis['maps']
            dims=volume.bounds(setup)
            field=np.stack([np.asarray(maps['E'+axis])*np.exp(1j*np.asarray(maps['φ'+axis]))
                            for axis in 'xyz']).reshape(3,*dims)
            ids=np.array(analysis['material_ids']).reshape(dims)
            epsilon_im=np.zeros(dims)
            for record in analysis['materials']:
                epsilon_im[ids==record['id']]=2*record['n']*record['k']
            factor=2*np.pi/(config['lo']*1.e-9)*lab['I']
            _,reference,_=loss_maps(field,epsilon_im,factor)
            gpu_q=np.asarray(maps['Q']).reshape(dims)
            np.testing.assert_allclose(gpu_q,reference,atol=1.e-6,rtol=1.e-12)
            print(f'CPU/OpenCL FP64 max voxel difference={np.max(abs(gpu_q-reference)):.3g} W/m³',flush=True)


if __name__=='__main__':
    main()
