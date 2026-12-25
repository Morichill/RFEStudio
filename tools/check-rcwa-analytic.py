"""Compare raster and analytic boundary normals against 3D Meep."""
import argparse
import csv
import ctypes
import json
import math
from pathlib import Path
import runpy
import sys
import time


ROOT=Path(__file__).resolve().parents[1]
STEPS=(3000,2400)
FINE_STEP=2000


def peak_rss_bytes():
    if sys.platform!='win32':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=='darwin' else 1024)
    from ctypes import wintypes

    class ProcessMemory(ctypes.Structure):
        _fields_=[('size',wintypes.DWORD),('page_faults',wintypes.DWORD),
                  ('peak_working_set',ctypes.c_size_t),('counters',ctypes.c_size_t*7)]

    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    counters=ProcessMemory()
    counters.size=ctypes.sizeof(counters)
    query=kernel.K32GetProcessMemoryInfo
    query.argtypes=(wintypes.HANDLE,ctypes.POINTER(ProcessMemory),wintypes.DWORD)
    query.restype=wintypes.BOOL
    if not query(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.size):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak_working_set


def native_outline(c,wavelength,scheduler,common,progress=lambda *_:None):
    """Meep rotated block and converging polygonal approximation of the ellipse."""
    import meep as mp

    if any(not o['enabled'] or o['op']!='add' or o['rx'] or o['ry'] or
           o['shape'] not in ('box','cylinder') for o in c['objects']):
        raise ValueError('The outline fixture requires additive vertical boxes and elliptical cylinders.')
    solver=common['solver']
    volume=common['volume']
    c=dict(c,lab=dict(kind='floquet',I=1000,yee_smoothing=True))
    w=wavelength/1000
    spec=volume.proxy(c,[wavelength])
    nx,ny,_=volume.bounds(c)
    nz=solver._cells_z(spec)
    # One native geometry, one monochromatic port pair, no CAD map or
    # voxel bricks. Allow 640 B/cell for complex E/H, auxiliary fields,
    # dielectric tensors, conductivity and temporaries, plus a PML budget.
    pml_cells=math.ceil(c['pml']/c['dx'])
    single=mp.is_single_precision()
    # Float arrays shrink, but Python, geometry, DFT shape/metadata and allocator
    # overhead do not scale at the same rate. Keep a separate fixed allowance.
    cell_bytes,pml_bytes=(384,320) if single else (640,512)
    need=dict(kind='volume',ram=320*2**20+cell_bytes*nx*ny*nz+pml_bytes*nx*ny*(1+pml_cells),
              disk=32*2**20,vram=0,limits=[])
    _,ticket=scheduler.check(need,True)
    try:
        notes=[]
        media=volume.material_data(c,range(len(c['objects'])),[wavelength],notes,{})
        if any(v[0][1]>0 for v in media.values()):
            notes.append('Потери заданы на отдельных частотах. Проверьте сходимость A.')
        nmax=max([1.]+[math.hypot(*v[0]) for v in media.values()])
        spec['layers'][0].update(nk=[[nmax,0]],shape='film')
        spec.update(media=media,bricks=[],illum=c,capture=True,capture_volume=False)
        notes.extend(solver.validate(spec))
        mp.verbosity(0)

        def geometry(front):
            result=[]
            for j,o in enumerate(c['objects']):
                angle=math.radians(o['rz'])
                u,v=math.cos(angle),math.sin(angle)
                a,b,h=(o[key]/1000 for key in ('a','b','h'))
                x,y,z=o['x']/1000,o['y']/1000,front+o['z']/1000
                medium=solver._medium(mp,*spec['media'][j][0],1/w)
                if o['shape']=='box':
                    result.append(mp.Block(center=mp.Vector3(x,y,z),size=mp.Vector3(a,b,h),
                                           e1=mp.Vector3(u,v),e2=mp.Vector3(-v,u),
                                           material=medium))
                else:
                    vertices=[]
                    for i in range(96):
                        t=2*math.pi*i/96
                        ex,ey=a*math.cos(t)/2,b*math.sin(t)/2
                        vertices.append(mp.Vector3(x+u*ex-v*ey,y+v*ex+u*ey,z-h/2))
                    result.append(mp.Prism(vertices,height=h,material=medium))
            return result

        start=time.perf_counter()
        row,warnings=solver._point(mp,spec,0,progress,patch=geometry)
        return dict(row=row,orders=spec['orders'],planes_nm=spec['planes_nm'],warnings=notes+warnings,
                    precision='single' if single else 'double',reserved_ram_bytes=need['ram'],
                    process_peak_rss_bytes=peak_rss_bytes(),elapsed_seconds=time.perf_counter()-start)
    finally:
        scheduler.release(ticket)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--meep-only',action='store_true',help='populate the cached Meep references')
    parser.add_argument('--fine',action='store_true',help='also check RCWA and the native Meep outline at 2 µm')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    common=runpy.run_path(str(ROOT/'tools'/'check-yee-xy.py'))
    scheduler=common['Scheduler'](args.out)
    config=json.loads((ROOT/'examples'/'RFE_Floquet_Analytic_Normals.optics.json')
                      .read_text('utf-8'))['settings']['volume']['config']
    w=config['lo']
    path=args.out/'meep.json'
    saved=json.loads(path.read_text('utf-8')) if path.exists() else {'fixture':config}
    if saved.get('fixture')!=config:
        parser.error('The cached Meep data use a different geometry.')
    steps=(*STEPS,FINE_STEP) if args.fine else STEPS
    for step in steps:
        for pol in ('s','p'):
            c=dict(config,dx=step,pol=pol)
            for kind in (('voxel','outline') if step in STEPS else ('outline',)):
                key=f'{step}/{pol}/{kind}'
                if key not in saved:
                    saved[key]=(common['meep'](c,w,(0.,0.,0.),True,scheduler) if kind=='voxel'
                                else native_outline(c,w,scheduler,common))
                    common['solver']._save(path,saved)
                print(key,f'A={saved[key]["row"]["A"]:.8f}',flush=True)
    if args.meep_only:
        return
    results=dict(meep=saved,rcwa={},gpu={})
    rows=[]
    for step in steps:
        for pol in ('s','p'):
            c=dict(config,dx=step,pol=pol)
            for method in ('direct','normal','analytic'):
                for order in (3,5):
                    count=(2*order+1)**2
                    result=common['rcwa'](c,w,order,scheduler,method=method)
                    key=f'{step}/{pol}/{method}/{count}'
                    results['rcwa'][key]=result
                    references={'fine_outline':saved[f'{min(steps)}/{pol}/outline']}
                    if step in STEPS:
                        references['same_voxels']=saved[f'{step}/{pol}/voxel']
                    for ref,model in references.items():
                        rows.append(dict(step_nm=step,pol=pol,method=method,harmonics=count,reference=ref,
                                         **common['scores'](result,model,pol)))
                    if args.gpu is not None and method=='analytic' and order==5 and step==min(steps):
                        device=common['rcwa'](c,w,order,scheduler,args.gpu,method=method)
                        score=common['scores'](device,result,pol)
                        assert score['complex_error']<1.e-10 and abs(score['delta_A'])<1.e-10
                        results['gpu'][pol]=dict(device=device['device'],**score)
    common['solver']._save(args.out/'report.json',results)
    with (args.out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
