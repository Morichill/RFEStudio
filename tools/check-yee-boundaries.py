"""Reproduce the Yee-placement and smoothing study of the lamellar absorber."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from capacity import Scheduler,estimate
import floquet
from lab import loss_maps
import solver
import volume

PLACEMENTS=((0.,0.),(.25,0.),(0.,.25),(.25,.25))


def fixture():
    path=ROOT/'examples'/'RFE_Floquet_Absorber.optics.json'
    config=json.loads(path.read_text('utf-8'))['settings']['volume']['config']
    return config,config['lo']


def output(c,project,scheduler):
    _,ticket=scheduler.check(estimate('volume',dict(project=project,options=c)),True)
    try:
        return volume.solve(project,c,lambda *_:None)
    finally:
        scheduler.release(ticket)


def reference(c,wavelength,scheduler):
    model=dict(c,lab=dict(kind='rcwa',harmonics_x=31,harmonics_y=0))
    return output(model,dict(wavelengths=[wavelength]),scheduler)['analysis']['spectra']


def lamellar(c,wavelength,step,theta,placements,*,capture=False):
    """2D x/z reduction for exactly y-invariant geometry, ky=0 and s input."""
    import meep as mp

    assert c['pol']=='s' and c['phi']==0 and all(o['b']==c['py'] and o['y']==0 for o in c['objects'])
    c=dict(c,dx=step,theta=theta,axes=[])
    s=volume.prepare(c,[wavelength],[],{})
    mp.verbosity(0)
    wave=wavelength/1000; f=1/wave; dx=step/1000
    r,t,pad,pml=[c[k]/1000 for k in ('r','t','pad','pml')]
    sx=c['px']/1000; sz=solver._cells_z(s)*dx
    shift=(.5-(pml+2*pad+r-sz/2)/dx)%1
    source=-sz/2+pml+pad+dx*shift
    front=source+pad
    z0=front+r
    back=z0+c['depth']/1000+t
    direction=volume.direction(c,wavelength)
    kx=direction['kx']
    traversal=s['layers'][0]['nk'][0][0]*c['depth']/1000+3*pad+r+t
    tail=c['decay']*wave
    end=16*wave+(traversal+tail)/math.cos(math.radians(theta))
    end_check=end-min(tail*.25,4*wave)
    targets=(np.arange(round(sx/dx))+.5)*dx-sx/2

    def create(geometry,smooth):
        src=mp.Source(mp.GaussianSource(f,fwidth=.5*f,cutoff=4),component=mp.Ez,
                      center=mp.Vector3(0,source),size=mp.Vector3(sx),
                      amp_func=lambda pos:np.exp(2j*np.pi*kx*pos.x))
        return mp.Simulation(dimensions=2,cell_size=mp.Vector3(sx,sz),resolution=1/dx,
                             Courant=solver._courant(s,0),sources=[src],geometry=geometry,
                             boundary_layers=[mp.PML(pml,direction=mp.Y)],k_point=mp.Vector3(kx),
                             force_complex_fields=True,eps_averaging=smooth)

    def monitors(sim):
        flux=[];dft=[]
        for z in (front,back):
            point=mp.Vector3(0,z)
            flux.append(sim.add_flux(f,0,1,mp.FluxRegion(center=point,size=mp.Vector3(sx),direction=mp.Y),
                                     decimation_factor=1))
            dft.append(sim.add_dft_fields([mp.Ez],f,0,1,center=point,size=mp.Vector3(sx),decimation_factor=1))
        return flux,dft

    def fields(sim,dft):
        grids=[]; arrays=[]
        for item in dft:
            x=np.asarray(sim.get_array_metadata(dft_cell=item)[0])
            index=np.searchsorted((x[1:]+x[:-1])/2,targets)
            grids.append(x[index])
            ez=sim.get_dft_array(item,mp.Ez,0).reshape(-1)[index,None]
            arrays.append(np.stack((ez*0,ez,ez*0)))
        return grids[0],arrays

    ref=create([],False)
    try:
        refinement,probes=monitors(ref)
        ref.run(until=end)
        incident=np.array([mp.get_fluxes(monitor)[0] for monitor in refinement])
        if np.any(incident<=0) or not np.isfinite(incident).all():
            raise ValueError('Неположительный опорный поток в проверке Йи.')
        x,blank=fields(ref,probes)
        original=ref.get_flux_data(refinement[0])
    finally:
        ref.reset_meep()

    for (ox,oz),smooth in placements:
        geometry=[mp.Block(material=solver._medium(mp,*s['media'][j][0],f),
                           center=mp.Vector3(x0/1000+ox*dx,z0+h0/1000+oz*dx),
                           size=mp.Vector3(width/1000,height/1000))
                  for j,x0,_,h0,width,_,height in s['bricks']]
        sample=create(geometry,smooth)
        map_fields={}
        try:
            ports,probes=monitors(sample)
            sample.load_minus_flux_data(ports[0],original)
            if capture:
                depth=c['depth']/1000
                center=mp.Vector3(0,z0+oz*dx+depth/2)
                probe=sample.add_dft_fields([mp.Ez],f,0,1,center=center,size=mp.Vector3(sx,depth),
                                            decimation_factor=1)
            sample.run(until=end_check)
            checkpoint=np.array([mp.get_fluxes(monitor)[0] for monitor in ports])/incident
            sample.run(until=end-end_check)
            _,values=fields(sample,probes)
            final=np.array([mp.get_fluxes(monitor)[0] for monitor in ports])/incident
            r_value,t_value=final*[-1,1]
            orders,normalization=floquet.amplitudes(x,np.array([0.]),sx,c['py']/1000,f,direction,'s',
                                                    blank,values,offset=(ox*dx,0.,oz*dx))
            if capture:
                gx,gz,*_=sample.get_array_metadata(dft_cell=probe)
                field=sample.get_dft_array(probe,mp.Ez,0)/normalization
                z=z0+oz*dx+(np.arange(round(depth/dx))+.5)*dx
                aligned=np.stack([np.interp(targets+ox*dx,gx,column) for column in field.T],axis=1)
                ey=np.stack([np.interp(z,gz,line) for line in aligned])[:,None,:]
                tags=volume.solid(c)[0][:,:1,:]
                eps=np.zeros(tags.shape)
                for j,table in s['media'].items():
                    n,k=table[0]
                    eps[tags==j+1]=2*n*k
                map_fields=dict(field=np.stack((ey*0,ey,ey*0)),epsilon_im=eps)
        finally:
            sample.reset_meep()
        row=dict(theta=theta,wavelength=wavelength,R=float(r_value),T=float(t_value),A=float(1-r_value-t_value))
        yield dict(dx_nm=step,theta_deg=theta,yee_x=ox,yee_z=oz,subpixel=int(smooth),row=row,orders=orders,
                   tail_change=float(np.max(abs(final-checkpoint))),**map_fields)


def score(record,ref):
    def amplitudes(orders):
        return {tuple(o[:2]):np.array(o[6::2])+1j*np.array(o[7::2]) for o in orders}

    a,b=amplitudes(record['orders']),amplitudes(ref['orders'])
    if a.keys()!=b.keys():
        raise ValueError('Распространяющиеся порядки Meep и RCWA не совпали.')
    row=record['row']
    flux=floquet.power_balance(record['orders'],row)
    return dict(**{key:record[key] for key in ('dx_nm','theta_deg','yee_x','yee_z','subpixel')},
                R=row['R'],T=row['T'],A=row['A'],A_rcwa=ref['row']['A'],delta_A=row['A']-ref['row']['A'],
                complex_error=float(max(np.max(abs(a[key]-b[key])) for key in a)),
                order_flux_error=max(abs(flux['delta_r']),abs(flux['delta_t'])),tail_change=record['tail_change'])


def estimate_2d(c,wavelength,step,gpu=None):
    bounded=dict(c,dx=step,axes=[],lab=dict(kind='floquet',I=1000))
    spec=volume.proxy(bounded,[wavelength])
    cells=round(c['px']/step)*solver._cells_z(spec)
    vram=0
    if gpu is not None:
        from particle_gpu import RESERVE
        vram=RESERVE+72*round(c['px']/step)*round(c['depth']/step)
    return dict(kind='volume',ram=320*2**20+1500*cells+vram,disk=32*2**20,vram=vram,limits=[])


def check_gpu(c,wavelength,gpu,scheduler):
    _,ticket=scheduler.check(estimate_2d(c,wavelength,4000,gpu),True)
    try:
        case=next(lamellar(c,wavelength,4000,0.,[((.25,.25),True)],capture=True))
        field,eps=case.pop('field'),case.pop('epsilon_im')
        factor=2*np.pi*1000/(wavelength*1.e-9)
        _,reference_map,_=loss_maps(field,eps,factor)
        _,q,device=loss_maps(field,eps,factor,gpu)
    finally:
        scheduler.release(ticket)
    np.testing.assert_allclose(q,reference_map,rtol=1.e-12,atol=1.e-6)
    volume_a=float(q.mean()*c['depth']*1.e-9/1000)
    return dict(device=device,difference_W_m3=float(np.max(abs(q-reference_map))),
                balance=dict(flux_A=case['row']['A'],volume_A=volume_a,residual=case['row']['A']-volume_a),
                spectrum=case)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int)
    p.add_argument('--gpu-only',action='store_true',help='check the loss map independently')
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if args.gpu_only and args.gpu is None:
        p.error('--gpu-only requires --gpu.')
    args.out.mkdir(parents=True,exist_ok=True)
    c,wavelength=fixture()
    scheduler=Scheduler(args.out)
    if args.gpu_only:
        result=check_gpu(c,wavelength,args.gpu,scheduler)
        (args.out/'gpu.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(result['device'],result['difference_W_m3'],result['balance'],flush=True)
        return
    ref={p['row']['theta']:p for p in reference(c,wavelength,scheduler)}
    rows=[]; spectra=[]
    for step in (6000,4000,3000):
        for theta in (0.,15.):
            cases=[(shift,smooth) for shift in PLACEMENTS for smooth in (False,True)]
            if step==6000:
                cases=[((0.,0.),False)]
            _,ticket=scheduler.check(estimate_2d(c,wavelength,step),True)
            try:
                for case in lamellar(c,wavelength,step,theta,cases):
                    spectra.append(case)
                    row=score(case,ref[theta])
                    rows.append(row)
                    print(step,theta,case['yee_x'],case['yee_z'],case['subpixel'],
                          f'A={row["A"]:.8f} dA={row["delta_A"]:+.6g} complex={row["complex_error"]:.6g}',flush=True)
            finally:
                scheduler.release(ticket)
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data=dict(reference=list(ref.values()),spectra=spectra)
    if args.gpu is not None:
        data['gpu']=check_gpu(c,wavelength,args.gpu,scheduler)
    (args.out/'report.json').write_text(json.dumps(data,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
