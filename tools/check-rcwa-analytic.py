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


def windows_memory_job(limit):
    """Set a hard private-commit limit for this benchmark process."""
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_=[('process_time',ctypes.c_longlong),('job_time',ctypes.c_longlong),
                  ('flags',wintypes.DWORD),('min_ws',ctypes.c_size_t),('max_ws',ctypes.c_size_t),
                  ('processes',wintypes.DWORD),('affinity',ctypes.c_size_t),
                  ('priority',wintypes.DWORD),('scheduling',wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_=[('basic',Basic),('io',ctypes.c_ulonglong*6),('process_memory',ctypes.c_size_t),
                  ('job_memory',ctypes.c_size_t),('peak_process',ctypes.c_size_t),('peak_job',ctypes.c_size_t)]

    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateJobObjectW.argtypes=(ctypes.c_void_p,wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype=wintypes.HANDLE
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes=(wintypes.HANDLE,wintypes.HANDLE)
    kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    job=kernel.CreateJobObjectW(None,None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    settings=Extended()
    settings.basic.flags=0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    settings.process_memory=limit
    if not (kernel.SetInformationJobObject(job,9,ctypes.byref(settings),ctypes.sizeof(settings))
            and kernel.AssignProcessToJobObject(job,kernel.GetCurrentProcess())):
        code=ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(code)
    return lambda: kernel.CloseHandle(job)


def native_slab_chunks(mp,c,*,isolate_interfaces=False):
    """Partition only the storage of the simulation, leaving the Yee lattice intact."""
    ranks=mp.count_processors()
    if ranks==1 and isolate_interfaces:
        xy=0
    elif ranks==2:
        xy=[(mp.X,0.),0,1]
    elif ranks==4:
        xy=[(mp.Y,0.),[(mp.X,0.),0,1],[(mp.X,0.),2,3]]
    else:
        raise ValueError('Axial chunks require two or four ranks (or one for interface bands).')
    halo=2*c['dx']/1000
    thickness=c['depth']/1000

    if isolate_interfaces:
        # Determine interfaces from the actual benchmark CAD, including the
        # shared plane between the patterned layer and homogeneous substrate.
        boundaries=sorted({(obj['z']+sign*obj['h']/2)/1000
                           for obj in c['objects'] for sign in (-1,1)})
        if any(b-a<=2*halo for a,b in zip(boundaries,boundaries[1:])):
            raise ValueError('Interface bands overlap at this Yee spacing.')
        cuts=[boundary+side*halo for boundary in boundaries for side in (-1,1)]

        def layout(front):
            tree=xy
            for cut in reversed(cuts):
                tree=[(mp.Z,front+cut),xy,tree]
            return mp.BinaryPartition(data=tree)

        return layout

    def layout(front):
        return mp.BinaryPartition(data=[(mp.Z,front-halo),xy,[(mp.Z,front+thickness+halo),xy,xy]])

    return layout


def linux_memory_limit(limit):
    import resource

    original,hard=resource.getrlimit(resource.RLIMIT_AS)
    if original!=resource.RLIM_INFINITY:
        limit=min(limit,original)
    resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
    return lambda: resource.setrlimit(resource.RLIMIT_AS,(original,hard))


def checkpoint_matches(saved,requested,extend_window=False):
    """Only the stopping time may change when extending a sampled trajectory."""
    if not extend_window:
        return saved==requested
    if not isinstance(saved,dict) or not isinstance(saved.get('config'),dict):
        return False
    prior_decay=saved['config'].get('decay')
    return (type(prior_decay) is int and prior_decay<requested['config']['decay']
            and dict(saved,config=dict(saved['config'],decay=requested['config']['decay']))==requested)


def native_outline(c,wavelength,scheduler,common,progress=lambda *_:None,*,memory_budget=None,
                   fold_reference=False,axial_chunks=False,pml_stretch=1.,extra_traversal_nm=0.,ellipse_vertices=96,
                   yee_smoothing=True,write_checkpoint=None,resume_checkpoint=None,checkpoint_fraction=.5,
                   z_offset_cells=0.,flux_planes_nm=(),reference_only=False,average_conductivity=False,
                   interface_chunks=False,memory_probe=False,extend_window=False):
    """Meep rotated block and converging polygonal approximation of the ellipse."""
    import meep as mp

    if any(not o['enabled'] or o['op']!='add' or o['rx'] or o['ry'] or
           o['shape'] not in ('box','cylinder') for o in c['objects']):
        raise ValueError('The outline fixture requires additive vertical boxes and elliptical cylinders.')
    if flux_planes_nm and (write_checkpoint is not None or resume_checkpoint is not None):
        raise ValueError('Additional flux monitors require an uninterrupted run.')
    if reference_only and (write_checkpoint is not None or resume_checkpoint is not None):
        raise ValueError('The vacuum reference does not use sample checkpoints.')
    if memory_probe and (write_checkpoint is not None or resume_checkpoint is not None or reference_only):
        raise ValueError('The memory probe requires a fresh sample.')
    if interface_chunks and axial_chunks:
        raise ValueError('Select one axial partition.')
    if extend_window and resume_checkpoint is None:
        raise ValueError('A longer window requires an existing checkpoint.')
    solver=common['solver']
    volume=common['volume']
    c=dict(c,lab=dict(kind='floquet',I=1000,yee_smoothing=yee_smoothing))
    w=wavelength/1000
    spec=volume.proxy(c,[wavelength],native_geometry=True)
    nx,ny,_=volume.lattice_shape(c)
    nz=solver._cells_z(spec)
    # One native geometry, one monochromatic port pair, no CAD map or
    # voxel bricks. Allow 640 B/cell for complex E/H, auxiliary fields,
    # dielectric tensors, conductivity and temporaries, plus a PML budget.
    pml_cells=math.ceil(c['pml']/c['dx'])
    single=mp.is_single_precision()
    # Float arrays shrink, but Python, geometry, DFT shape/metadata and allocator
    # overhead do not scale at the same rate. Keep a separate fixed allowance.
    cell_bytes,pml_bytes=(384,320) if single else (640,512)
    ranks=mp.count_processors()
    estimated=(320+96*(ranks-1))*2**20+cell_bytes*nx*ny*nz+pml_bytes*nx*ny*(1+pml_cells)
    if memory_budget is not None and (sys.platform not in ('win32','linux') or not single):
        raise ValueError('The bounded benchmark requires a single-precision Windows or Linux Meep runtime.')
    disk = 32*2**20 + (128*nx*ny*nz if write_checkpoint is not None else 0)
    if write_checkpoint is not None:
        write_checkpoint.mkdir(parents=True, exist_ok=True)
        if write_checkpoint.stat().st_dev != scheduler.state.stat().st_dev:
            raise ValueError('Checkpoint must use the same filesystem as the output directory.')
    need=dict(kind='volume',ram=memory_budget or estimated+128*nx*ny*len(flux_planes_nm),disk=disk,vram=0,limits=[])
    ticket=None
    admission_error=None
    if mp.am_master():
        try:
            _,ticket=scheduler.check(need,True)
        except (OSError,ValueError) as error:
            admission_error=error
    if not mp.broadcast(0,admission_error is None):
        if admission_error is not None:
            raise admission_error
        raise SystemExit(1)
    close_job=None
    try:
        if memory_budget is not None:
            guard_error=None
            try:
                limiter=windows_memory_job if sys.platform=='win32' else linux_memory_limit
                close_job=limiter(memory_budget//ranks)
            except (OSError,ValueError) as error:
                guard_error=error
            if not mp.and_to_all(guard_error is None):
                if guard_error is not None:
                    raise guard_error
                raise SystemExit(1)
        notes=[]
        media=volume.material_data(c,range(len(c['objects'])),[wavelength],notes,{})
        if any(v[0][1]>0 for v in media.values()):
            notes.append('Потери заданы на отдельных частотах. Проверьте сходимость A.')
        nmax=max([1.]+[math.hypot(*v[0]) for v in media.values()])
        spec['layers'][0].update(nk=[[nmax,0]],shape='film')
        spec.update(media=media,bricks=[],illum=c,capture=True,capture_volume=False)
        offset_nm = c['dx']*z_offset_cells
        spec['diagnostic_flux_nm'] = [z+offset_nm for z in flux_planes_nm]
        spec['reference_only'] = reference_only
        notes.extend(solver.validate(spec))
        mp.verbosity(0)

        def geometry(front):
            result=[]
            for j,o in enumerate(c['objects']):
                angle=math.radians(o['rz'])
                u,v=math.cos(angle),math.sin(angle)
                a,b,h=(o[key]/1000 for key in ('a','b','h'))
                x,y,z=o['x']/1000,o['y']/1000,front+(o['z']+offset_nm)/1000
                medium=solver._medium(mp,*spec['media'][j][0],1/w)
                if o['shape']=='box':
                    result.append(mp.Block(center=mp.Vector3(x,y,z),size=mp.Vector3(a,b,h),
                                           e1=mp.Vector3(u,v),e2=mp.Vector3(-v,u),
                                           material=medium))
                else:
                    vertices=[]
                    for i in range(ellipse_vertices):
                        t=2*math.pi*i/ellipse_vertices
                        ex,ey=a*math.cos(t)/2,b*math.sin(t)/2
                        vertices.append(mp.Vector3(x+u*ex-v*ey,y+v*ex+u*ey,z-h/2))
                    result.append(mp.Prism(vertices,height=h,material=medium))
            return result

        start=time.perf_counter()
        layout=(native_slab_chunks(mp,c,isolate_interfaces=interface_chunks)
                if axial_chunks or interface_chunks else None)
        partition='interface bands' if interface_chunks else 'axial bands' if axial_chunks else 'default'
        checkpoint_file = None
        history = []
        prior_decay = None
        if write_checkpoint is not None or resume_checkpoint is not None:
            parameters = dict(config=c, wavelength=wavelength, version=mp.__version__, ranks=ranks, single=single,
                              fold_reference=fold_reference, axial_chunks=axial_chunks, pml_stretch=pml_stretch,
                              extra_traversal_nm=extra_traversal_nm, ellipse_vertices=ellipse_vertices)
            if z_offset_cells:
                parameters['z_offset_cells'] = z_offset_cells
            if average_conductivity:
                parameters['average_conductivity'] = True
            if interface_chunks:
                parameters['interface_chunks'] = True
            rank_file = f'rank-{mp.my_rank()}.h5'
            read_path = resume_checkpoint/rank_file if resume_checkpoint is not None else None
            write_path = write_checkpoint/rank_file if write_checkpoint is not None else None
            compatible = True
            if read_path is not None:
                saved = None
                try:
                    saved = json.loads((resume_checkpoint/'run.json').read_text('utf-8'))
                except (OSError, ValueError):
                    pass
                compatible = (isinstance(saved,dict) and checkpoint_matches(saved.get('parameters'),parameters,extend_window)
                              and read_path.is_file() and read_path.with_suffix('.npz').is_file())
                if compatible:
                    history = saved.get('segments') or [{key: saved[key] for key in
                                                         ('elapsed_seconds', 'sum_rank_peak_rss_bytes')}]
                    prior_decay = (saved['parameters']['config']['decay'] if extend_window
                                   else saved.get('source_decay_periods'))
            if write_path is not None:
                compatible &= not (write_path.exists() or write_path.with_suffix('.npz').exists()
                                  or (write_checkpoint/'run.json').exists())
            if not mp.and_to_all(compatible):
                raise ValueError('Every MPI rank needs matching checkpoint files or an empty output directory.')
            checkpoint_file = read_path, write_path, checkpoint_fraction
        row,warnings=solver._point(mp,spec,0,progress,patch=geometry,fold_reference=fold_reference,
                                   sample_chunks=layout,pml_stretch=pml_stretch,extra_traversal_nm=extra_traversal_nm,
                                   sample_checkpoint=checkpoint_file,memory_probe=memory_probe)
        peak=peak_rss_bytes()
        aggregate=int(mp.sum_to_all(float(peak)))
        elapsed = time.perf_counter()-start
        if reference_only:
            return row
        if memory_probe:
            return dict(row=row,precision='single' if single else 'double',
                        reserved_ram_bytes=need['ram'],process_peak_rss_bytes=peak,
                        sum_rank_peak_rss_bytes=aggregate,ranks=ranks,
                        partition=partition,elapsed_seconds=elapsed,grid=[nx,ny,nz])
        if row is None:
            if mp.am_master():
                history.append(dict(elapsed_seconds=elapsed, sum_rank_peak_rss_bytes=aggregate))
                state=dict(parameters=parameters, segments=history)
                if prior_decay is not None:
                    state['source_decay_periods']=prior_decay
                solver._save(write_checkpoint/'run.json',state)
            mp.all_wait()
            return None
        return dict(row=row,orders=spec['orders'],planes_nm=spec['planes_nm'],warnings=notes+warnings,
                    precision='single' if single else 'double',reserved_ram_bytes=need['ram'],
                    process_peak_rss_bytes=peak,sum_rank_peak_rss_bytes=aggregate,ranks=ranks,
                    reference='folded' if fold_reference else 'full',courant=solver._courant(spec,0),
                    partition=partition,elapsed_seconds=elapsed,
                    **(dict(internal_flux=list(zip(flux_planes_nm, spec['diagnostic_flux'])),
                            incident_flux_ratio=spec['incident_flux_ratio']) if flux_planes_nm else {}),
                    **({'checkpoint': dict(segments=history, elapsed_seconds=sum(s['elapsed_seconds'] for s in history),
                                           sum_rank_peak_rss_bytes=max(s['sum_rank_peak_rss_bytes'] for s in history))}
                       if history else {}),
                    **({'source_decay_periods': prior_decay} if prior_decay is not None else {}))
    finally:
        if close_job is not None:
            close_job()
        if ticket is not None:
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
