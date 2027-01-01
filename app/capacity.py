"""Admission control for RFE Studio. All capacities are bytes, not pages."""
import json, math, os, shutil, tempfile, time, threading, uuid
from pathlib import Path
import solver, studies

MiB=2**20
RAM_FLOOR=256*MiB
DISK_FLOOR=256*MiB
CPU={'qfet','rtd','quantum-stack','run','selftest','laser','charge','inverse','impedance','transport','doping','pin'}
LOCAL={'ec','ec-grid','glazing','calibration','rf-compare'}
def _count(v,low=1,high=10**8):
    if type(v) not in (int,float) or not math.isfinite(v) or not low<=v<=high or int(v)!=v:
        raise ValueError('Некорректный объём расчёта. Проверьте числа точек и размеры сетки.')
    return int(v)

def grid(p):
    for k in ('dx','pad','r','t','pml'):
        solver._number(p[k],k)
    for l in p['layers']:solver._number(l['thickness'],'Толщина слоя')
    z=solver._cells_z(p)
    xy=[1,1]
    if solver._periodic(p):
        for j,k in enumerate(('px','py')):
            xy[j]=max(1,math.ceil(solver._number(p[k],k)/p['dx']-1e-10))
    return [*xy,z]

def estimate(kind,d,nbytes=0):
    """Cold-start envelope. Retain the full cell count, even with mirror planes."""
    nbytes=_count(nbytes,0,96*MiB)
    ram=192*MiB+8*nbytes
    disk=16*MiB+2*nbytes
    label=kind
    shape=None
    gpu=0
    limits=[]
    if kind in studies.LASER_STUDIES:
        options = d.get('options', {})
        if not isinstance(options,dict) or not isinstance(options.get('laser'), dict):
            raise ValueError('Проверьте параметры лазера.')
        layers = _count(len(d['project']['layers']),1,100)
        label = studies.LASER_STUDIES[kind]
        if kind == 'processing':
            from processing import MAX_LAYERS
            _count(layers, 1, MAX_LAYERS)
            mesh = _count(options['laser'].get('mesh', 1), 1, 2)
            cells = layers*32*24*mesh**2
            if 'coupled' not in options:
                ram += 256*MiB + cells*4096
                disk += 32*MiB + cells*512
            if 'coupled' in options:
                from coupled import settings
                from particle_gpu import RESERVE,pic_buffers
                controls, _, plasma = settings(options, layers)
                gpu = RESERVE+sum(pic_buffers(controls).values()) if controls['device']=='GPU' else 0
                label = 'Связанный 3D · SPH и излучение'
                # No r,z solver or pressure projection. Include 18 frames,
                # Python objects, JSON copies, sparse graph and pair scratch.
                from spray import MAX_PARTICLES, MAX_PAIRS
                ram += MAX_PARTICLES*32768 + MAX_PAIRS*512 + gpu
                if "acoustic" in controls or "aerosol" in controls:
                    ram += 128*MiB
                    disk += 8*MiB
                if controls.get("grains", {}).get("fdtd"):
                    ram += 512*MiB
                    disk += 16*MiB
                if "series" in controls:
                    ram += (512 if controls["series"].get("separate") else 352)*MiB
                    disk += 80*MiB
                    if controls["series"].get("maxwell"):
                        ram += 64*MiB+controls['series']['shots']*controls['side']**2*controls['volume']['nz']*1500
                        disk += 32*MiB+controls['series']['shots']*controls['side']**2*controls['volume']['nz']*520
                if "wave3d" in controls or "nano" in controls:
                    ram += 128*MiB
                    disk += 16*MiB
                if "volume" in controls:
                    grid3d = controls['volume']
                    voxels = grid3d['nz']*controls['side']**2
                    ram += 32*MiB + voxels*(2048+len(grid3d['bands'])*320)
                    if 'spatial' in grid3d:
                        from spatial import bins
                        thresholds = [plasma[key] for key in ('ion_eV', 'second_eV', 'third_eV')]
                        bands = len(bins(grid3d, controls['side']**2, thresholds))
                        ram += 16*MiB + voxels*(bands*192+1024)
                        disk += 2*MiB
                        spatial = grid3d['spatial']
                        if 'angular' in spatial:
                            from spatial import angular_limit
                            leaves = angular_limit(spatial, voxels)
                            series = controls.get('series',{})
                            detector = series.get('gas_cov_detector')
                            if detector:
                                bins = int(detector[2])
                                windows = series.get('shots',1)
                                ram += bins**2*(128+512*windows)+512*bins*len(series.get('gas_lines',[]))
                                disk += 64*bins**2*windows
                                if series.get('gas_cov_samples'):
                                    ram += 128*bins**2*(1+windows)
                                    disk += 64*bins**2*windows
                                    if series.get('gas_measured_spectrum'):
                                        ram += 256*bins*series['gas_cov_samples']*windows
                                        ram += 1024*bins**2*(1+windows)
                                        disk += 128*bins**2*windows+1024*len(series['gas_measured_spectrum'])
                            covariance = series.get('gas_cov_matrix')
                            if series.get('gas_cov_spectrum') and series.get('gas_local'):
                                ram += 128*leaves*len(series.get('gas_lines',[]))
                            if covariance:
                                levels = len(covariance['levels'])
                                lines = len(series.get('gas_lines',[]))
                                ram += 128*(levels**2+lines**2*series.get('shots',1))
                                disk += 32*lines**2*series.get('shots',1)
                            if series.get('gas_leaf_rates'):
                                ram += (1024*leaves+256*(controls['side']*2**spatial['angular'].get('depth',1))**2)*series.get('shots',1)
                                disk += 256*leaves*series.get('shots',1)
                            ram += 1024*len(series.get('gas_partial_dcs',[]))*series.get('shots',1)
                            if series.get('gas_cr_map'):
                                ram += 64*voxels+1024*voxels*series.get('shots',1)
                                disk += 256*voxels*series.get('shots',1)
                            ram += 2048*len(series.get('gas_lines',[]))*series.get('shots',1)
                            ram += 512*len(series.get('gas_level_errors',[]))
                            ram += (4096 if series.get('gas_dcs_refine') or series.get('gas_dcs_exact') else 2048)*len(series.get('gas_dcs',[]))+512*len(series.get('gas_mt',[]))
                            disk += 512*len(series.get('gas_dcs',[]))*series.get('shots',1)
                            if series.get('gas_eedf_cr'):
                                ram += 128*leaves*(1+len(series.get('gas_lines',[])))
                            if gpu:
                                # Combined AMR state plus tiled upload and output views.
                                ram += leaves*8*(64+6*series.get('bins',0))*4
                            if series.get('leaf_wave'):
                                import neutral_gas,multifluid
                                if series.get("gas_lines") or series.get("gas_velocity"):
                                    if series.get('gas_eedf') or series.get('gas_local_te'):
                                        cols = 13+2*len(series.get('gas_eedf',[]))
                                        if series.get('gas_rates') or series.get('gas_tensor'):
                                            cols += 28
                                        if series.get('gas_rates'):
                                            channels = 3*len(series['neutral_gases'])+2*len(series.get('gas_lines',[]))
                                            if series.get('gas_eedf_cr'):
                                                ram += 128*min(512,leaves)*(2*len(series['gas_lines'])+1)**2+leaves*channels*256+leaves*512
                                                if series.get("gas_cr_mid"):
                                                    ram += 512*leaves*(1+series.get("ppc",8)*series.get("pic_slots",8))
                                                if series.get("gas_cr_selective"):
                                                    ram += 256*leaves*series.get("ppc",8)*series.get("pic_slots",8)
                                            cols += 3*channels
                                            disk += 4096*channels*series['shots']
                                        snapshots = (leaves+1)*cols*4*series['shots']
                                        ram += 128*snapshots+leaves*cols*48
                                        disk += 40*snapshots
                                    if series.get('gas_photo_edges'):
                                        ram += leaves*len(series['gas_cascade'])*256+1024**2
                                        disk += 128*1024*series['shots']
                                    if series.get('gas_adaptive') or series.get('gas_stark'):
                                        ram += 4*1024**2
                                        disk += 16384*series['shots']
                                    if series.get('gas_continuum') or series.get('gas_photo'):
                                        ram += leaves*len(series['gas_cascade'])*384+leaves*2048
                                        disk += series['shots']*len(series['gas_cascade'])*2048
                                    if series.get('gas_widths') or series.get('gas_auto'):
                                        L = len(series['gas_lines'])
                                        bands = L*(series.get('gas_max_nodes') or series.get('gas_nodes',17))
                                        results = 160*series['shots']*(bands+L*L)
                                        ram += leaves*L*384+bands*(L+1)*128+results+L*4099*32
                                        if series.get('gas_local'):
                                            ram += 32*1024**2+leaves*L*300
                                            disk += 1024*L*series['shots']
                                        if series.get('gas_prd') or series.get('gas_doppler') or series.get('gas_local'):
                                            ram += leaves*bands*32*(6 if series.get('gas_angle') else 1)+leaves*(series.get('gas_max_nodes') or series.get('gas_nodes',17))*80
                                        disk += results
                                    if series.get('gas_opacity'):
                                        ram += 128*voxels*8**spatial['angular'].get('depth',1)
                                        disk += 128*len(series['gas_opacity'])*series['shots']
                                    disk += leaves*series["shots"]*512*len(series["neutral_gases"])
                                    ram += leaves*(256*multifluid.stride(series)+2048*series["shots"]*len(series["neutral_gases"]))
                                points = sum(len(row['data']) for table in series.get('neutral_tables',[])
                                             for row in table.values())
                                ram += points*320+leaves*512
                                disk += points*64+series['shots']*8192
                                particles = series.get('ppc',8) if series.get('pic') else 0
                                ram += leaves*(16384+particles*1024*(series.get('pic_slots',8) if series.get('mcc') and neutral_gas.births(series) else 1)+series['shots']*2800)
                                if series.get('face_ampere'):
                                    # Sparse curl triplets, normal fields and remap projection.
                                    ram += leaves*(8192 if gpu else 32768+6144*2**spatial['angular'].get('depth',1))
                                    disk += series['shots']*4096
                                disk += leaves*series['shots']*900
                            angles = spatial['angular']['directions']
                            ram += 32*MiB + leaves*(8192+angles*(512+bands*96)+bands*224)
                            if 'upsilon' in spatial['angular']:
                                ram += 8*MiB + leaves*(4096+bands*128)
                                disk += 4*MiB
                                if any(x in spatial['angular'] for x in ('ipd', 'capture', 'excited', 'dense')):
                                    ram += 8*MiB + leaves*(2048+bands*160)
                                    disk += 4*MiB
                                if 'dense' in spatial['angular']:
                                    ram += 24*MiB + leaves*(2048+bands*64)
                                    disk += 4*MiB
                                    if any(spatial['angular']['dense'].get(x) for x in ('auto', 'cold', 'pauli')):
                                        ram += 16*MiB + leaves*(4096+bands*48)
                                        if spatial['angular']['dense'].get('cold'):
                                            ram += leaves*3*8  # Cached electron column, depth, energy
                                        disk += 8*MiB
                            fine = voxels*8**spatial['angular'].get('depth', 1)
                            ram += fine*192 + leaves*4096
                            disk += 8*MiB + leaves*2304
                    disk += 8*MiB + voxels*512
                disk += 48*MiB
                if controls.get('series',{}).get('gas_cov_samples'):
                    # Nominal and one member may be live concurrently, with one OpenCL allocation.
                    ram += 4*disk
            elif options.get('effects'):
                from surface import parameters
                modes = parameters(options, layers)
                if modes.get('flow', {}).get('model') in ('ns', 'sph'):
                    # Sparse axisymmetric pressure projection, face graph and maps.
                    ram += 128*MiB + cells*12288
                    disk += 8*MiB + cells*192
                if modes.get('flow', {}).get('model') == 'sph':
                    from spray import MAX_PARTICLES, MAX_PAIRS
                    ram += MAX_PAIRS*1024 + MAX_PARTICLES*16384
                    disk += 32*MiB + MAX_PARTICLES*4096
                if modes.get('plasma', {}).get('model') == 'kinetic' or 'repeat' in modes.get('spall', {}):
                    ram += 24*MiB
                    disk += 8*MiB
                ram += 16*MiB + cells*512
                disk += 4*MiB + cells*64
        elif kind in ('photons', 'ttm', 'convergence'):
            mesh = _count(options['laser'].get('mesh', 1), 1, 2)
            cells = layers*16*24*mesh**2
            thermal = 'two' if kind == 'ttm' else options.get('thermal', 'none')
            if kind == 'convergence':
                _count(options.get('batches'), 4, 20)
                thermal = 'none'
                ram += 128*MiB + cells*1536
                disk += 16*MiB + cells*256
            if kind in ('photons', 'convergence'):
                import photons
                histories = _count(options.get('histories'),100,500000)
                ram += min(histories, photons.BATCH)*2048
            ram += 192*MiB + cells*512
            disk += 24*MiB + cells*256
            if thermal == 'single':
                ram += 256*MiB + min(230000, 192*16*mesh*layers)*512
            if thermal == 'two':
                from two_temperature import MAX_CELLS
                if cells > MAX_CELLS:
                    raise ValueError('Превышен предел 8192 ячеек двухтемпературной модели.')
                # Two coupled sparse systems, LU fill and an in-flight refactorization.
                ram += 384*MiB + MAX_CELLS*32768
                disk += MAX_CELLS*512
        else:
            pulses = _count(options.get('pulses'),2,32)
            mesh = _count(options['laser'].get('mesh',1),1,2)
            # Up to 520 time intervals per pulse and mesh level. Retain the
            # radial surface history plus the tridiagonal and field buffers.
            steps = pulses*mesh*520
            ram += (256+44*mesh+layers*2)*MiB + steps*(8*1024+1024)
            disk += 24*MiB + steps*512
    elif kind=='rf_network':
        from rf_network import MAX_BYTES,MAX_POINTS
        options=d.get('options')
        if not isinstance(options,dict) or not isinstance(options.get('filename'),str):
            raise ValueError('Укажите файл Touchstone.')
        if 'text' in options and not isinstance(options['text'],str):
            raise ValueError('Требуется текстовый файл Touchstone.')
        size = len(options['text']) if 'text' in options else nbytes
        if not 0<size<=MAX_BYTES:
            raise ValueError('Файл Touchstone должен быть непустым и не больше 24 МиБ.')
        points = min(MAX_POINTS,max(1,size//6))
        # Full S matrix, passivity/reciprocity diagnostics and JSON serialization.
        ram += 3072*points
        disk += 1024*points
        if options.get('time_domain') is not None:
            from rf_time import MAX_NFFT
            time=options['time_domain']
            if not isinstance(time,dict):
                raise ValueError('Проверьте параметры преобразования во временную область.')
            nfft=min(MAX_NFFT,points*_count(time.get('padding',1),1,4))
            ram+=nfft*1024
            disk+=nfft*128
            if options.get('time_gate') is not None:
                ram+=points*512+nfft*80
                disk+=points*512
        if options.get('gpu') is not None:
            _count(options['gpu'],0,1024)
            gpu = 68*MiB+56*points
            ram += gpu
        label='Радиочастотный спектр'
    elif kind=='volume' and d.get('options',{}).get('lab',{}).get('kind')=='rcwa':
        import rcwa,volume
        c,ws=d['options'],d['project']['wavelengths']
        mx,my,device,frames=rcwa.settings(c,ws)
        nx,ny,nz=volume.bounds(c)
        modes=(2*mx+1)*(2*my+1)
        # Dense modal and interface matrices coexist with the S cascade and
        # LAPACK scratch. Reserve them before scheduling a high-order point.
        matrix_bytes=384
        if len(frames)==1 and rcwa.geometry_method(c)=='analytic':
            import rcwa_shapes
            sections,_=rcwa_shapes.stack(c)
            if sections is not None and not any(a.shapes and b.shapes
                                                for (a,_),(b,_) in zip(sections,sections[1:])):
                # Uniform interfaces reduce the matching system from 4N to 2N.
                matrix_bytes=304
        ram+=nx*ny*nz*32+matrix_bytes*(2*modes)**2+len(ws)*len(frames)*modes*640
        disk+=len(ws)*len(frames)*modes*768
        if c['lab'].get('rcwa_jones',False):
            # At most one extra record per retained mode. Two 2×2 complex
            # matrices plus indices, Python lists, scratch and JSON copies.
            records=len(ws)*len(frames)*modes
            ram+=records*2048
            disk+=records*768
        method=rcwa.factorization(c)
        refinement=rcwa.projector_refinement(c) if rcwa.analytic_normals(c) else 2
        shapes=len(c['objects']) if rcwa.geometry_method(c)=='analytic' else 0
        ram+=256*shapes
        # A contour stack has at most two cuts per shape and may fall back
        # to voxels. solve() only keeps a table when the actual stack fits.
        layer_bound=min(rcwa.MAX_LAYERS,max(nz,2*shapes+1))
        tables=rcwa.angle_cache_bytes(mx,my,method,layer_bound,len(ws),len(frames))
        ram+=min(rcwa.MAX_ANGLE_CACHE,tables)
        if method!='direct':
            # Periodic face search, 2× quadrature and one spectrum per layer.
            ram+=512*nx*ny+16*layer_bound*(4*mx+1)*(4*my+1)
        if method=='analytic':
            ram+=512*nx*ny+16*layer_bound*(4*mx+1)*(4*my+1)
            ram+=64*max(0,refinement**2-4)*nx*ny
        if shapes and method!='direct':
            # Bound exact contour samples, their gradients and periodic tree.
            max_span=2*(c['px']+c['py'])
            ram+=96*sum(16+math.ceil(2*math.pi*min(max_span,abs(volume.number(o['a']))+
                                                abs(volume.number(o['b'])))/c['dx'])
                        for o in c['objects'] if o['enabled'] and o['shape'] in ('box','cylinder'))
        if device is not None:
            from particle_gpu import RESERVE
            gpu=RESERVE+sum(rcwa.gpu_sizes(nx,ny,mx,my,method,shapes,refinement))
            ram+=gpu
        label='RCWA · CPU'+(' + OpenCL FP64' if gpu else '')
    elif kind in studies.LABELS:
        # A refinement or search is admitted at the largest requested mesh.
        upper,pixels=studies.envelope(kind,d['project'],d.get('options',{}))
        bound=estimate('run',{'project':upper},nbytes)
        bound.update(kind=kind, label=studies.LABELS[kind]+' · '+bound['label'])
        if kind=='volume':
            # Complex Bloch fields and temporary CSG arrays.
            bound['ram']+=math.prod(bound['shape'])*950+96*MiB
            bound['disk']+=32*MiB
            if d.get('options',{}).get('lab'):
                c=d['options']
                spectra_only=c['lab'].get('kind')=='floquet' and c['lab'].get('floquet_spectra_only',False)
                if spectra_only:
                    bound['ram']+=64*MiB
                    bound['disk']+=32*MiB
                else:
                    bound['ram']+=320*MiB
                    bound['disk']+=96*MiB
                if c['lab'].get('yee_origin_axis'):
                    from floquet import MAX_ORDERS
                    bound['ram']+=1536*MAX_ORDERS
                    bound['disk']+=512*MAX_ORDERS
                if c['lab'].get('loss_gpu') is not None:
                    import volume
                    from particle_gpu import RESERVE
                    gpu_bytes=RESERVE+72*math.prod(volume.bounds(c))
                    bound.update(vram=gpu_bytes,device='CPU + OpenCL FP64')
                    bound['ram']+=gpu_bytes
        if kind=='adaptive':bound['label']='Локальная сетка МКЭ · CPU · сравнение с TMM'
        bound['ram']+=112*MiB+pixels*2500
        bound['disk']+=24*MiB+pixels*900
        return bound
    elif kind in ('run','gpu'):
        p=d['project']
        if p['mode'] not in ('meep','tmm'):raise ValueError('Неизвестный решатель оптики.')
        n=_count(len(p['wavelengths']),1,5001)
        if kind=='gpu' and d.get('cad'):
            import volume
            c=d['cad']
            volume.estimate(p,c)
            ram+=128*MiB+math.prod(volume.bounds(c))*240
            if c.get('lab'):ram+=192*MiB
        layers=_count(len(p['layers']),1,100)
        ram+=n*(layers*424+2400)
        disk+=n*(layers*240+4096)
        if p['mode']=='tmm':
            label='TMM'
            if solver._periodic(p):limits.append('TMM требует сплошных плоских слоёв.')
        else:
            shape=grid(p)
            is3d=solver._periodic(p)
            label='FDTD 3D' if is3d else 'FDTD 1D'
            cells=math.prod(shape)
            if any(l.get('incoherent') for l in p['layers']):
                limits.append('Для FDTD отключите усреднение фазы.')
            if kind=='run':
                # 8 byte fields, both field sets, conductivities, dispersive
                # polarizations, material arrays, temporary buffers and PML.
                # Time steps and wavelengths are streamed, DFTs exist on two faces.
                x,y,z=shape
                ram+=256*MiB+cells*(640+96*layers)+x*y*(512+math.ceil(p['pml']/p['dx'])*512)
                if cells>10_000_000 or solver._depth(p)/p['dx']>150000:
                    limits.append('Превышен предел Meep для этой сборки. Увеличьте шаг сетки или используйте TMM для плёнок.')
            else:
                dx=p['dx']
                z=2*math.ceil(p['pml']/dx)+3*math.ceil(p['pad']/dx)+math.ceil(solver._depth(p)/dx)+sum(math.floor(p[k]/dx+.5) for k in ('r','t'))+1
                shape[2]=z
                cells=math.prod(shape)
                if is3d:
                    if cells>1_000_000:limits.append('Превышен предел WebGPU 3D в миллион ячеек. Увеличьте шаг или выберите Meep.')
                    if min(p['wavelengths'])<=max(p['px'],p['py']):limits.append('Для WebGPU 3D требуется λ больше обоих периодов. Выберите Meep для высших порядков.')
                    if p['pml']<8*dx:limits.append('Для 3D нужен поглотитель толщиной от восьми шагов сетки.')
                    ram+=cells*160
                    gpu=32*MiB+math.ceil((64*(cells+z)+64*(shape[0]*shape[1]+1)+64)*1.35)
                else:
                    if z>32768:limits.append('Превышен предел WebGPU 1D в 32 768 узлов. Выберите TMM или Meep.')
                    batch=min(32,n,max(1,131072//z))
                    ram+=cells*batch*48
                    gpu=32*MiB+math.ceil((32+batch*(144+40*z))*1.35)
        if kind=='gpu':
            gpu=max(gpu,32*MiB+n*(layers*24+128))
            largest=_count(d.get('bytes',0),0,2**44)
            gpu=max(gpu,32*MiB+math.ceil(largest*1.35))
            # Include upload/staging and UMA allocations in system RAM.
            ram+=gpu
        label=('WebGPU ' if kind=='gpu' else 'CPU ')+label
    elif kind=='atomic-import':
        label = 'Импорт NIST, CHIANTI и ADAS'
        ram += 128*MiB + 8*nbytes
    elif kind=='selftest':
        ram+=512*MiB;disk+=128*MiB;label='Самопроверка'
    elif kind=='laser':
        label='Пучок' if d.get('preview') else 'Лазер'
        if not d.get('preview'):
            m=_count(d.get('laser',{}).get('mesh',1),1,2)
            ram+=(112+44*m+len(d['project']['layers'])*2)*MiB
            disk+=12*MiB
    elif kind=='inverse':
        ram+=96*MiB+_count(len(d['rows']),2,5001)*24576;label='Обратная задача'
    elif kind=='impedance':
        label='Импеданс';ram+=_count(d.get('count',101))*1536
    elif kind=='charge':
        label='Перенос заряда'
        ram+=96*MiB+_count(d.get('nodes',301))*16384+_count(d.get('count',31))*2048
    elif kind=='rtd':
        label='Двухбарьерная структура'
        ram+=180*MiB+_count(d.get('count',161))*_count(d.get('points',801))*280
        disk+=8*MiB
    elif kind=='qfet':
        label='Баллистический транзистор'
        n=_count(d.get('nodes',161))
        ram+=180*MiB+n*_count(d.get('energies',320))*512+_count(d.get('count',31))*n*256
        disk+=8*MiB
    elif kind=='quantum-stack':
        label='Перенос AlGaAs в TMM'
        ram+=96*MiB
        disk+=8*MiB
    elif kind=='transport':
        label='Монте-Карло';ram+=96*MiB+_count(d.get('particles',4096))*8192
    elif kind=='pin':
        label='PIN';ram+=64*MiB+(_count(d.get('count',1001))+_count(d.get('steps',501)))*8192
    elif kind=='doping':
        label='Легирование';ram+=100*MiB+_count(d.get('count',121))*_count(d.get('cells',200))*400
    elif kind=='spectral-standard':
        counts = [_count(len(d.get(key,[])),0,limit) for key,limit in (('lines',4096),('noise',32768))]
        ram += 64*MiB+sum(counts)*1024
        disk += sum(counts)*128
        label = 'Повторные измерения спектрального стандарта'
    elif kind in LOCAL:
        label={'ec':'ЭХ-окно','ec-grid':'Карта ЭХ-окна','glazing':'Стеклопакет','calibration':'После лазера',
               'rf-compare':'Сверка с Touchstone'}[kind]
        if kind=='rf-compare':
            points=_count(d.get('points',1),1,128)
            ram+=points*8192
            disk+=points*2048
        else:
            ram+=_count(d.get('points',1))*512
    else: raise ValueError('Неизвестная задача.')
    return dict(kind=kind,label=label,device='GPU' if kind=='gpu' or gpu else 'CPU',ram=math.ceil(ram*1.2),
                disk=math.ceil(disk*1.25),vram=gpu,shape=shape,limits=limits)

def available_linux():
    try:
        table={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('MemAvailable:','MemTotal:'))}
        free=table['MemAvailable'];total=table['MemTotal']
    except (OSError,ValueError,KeyError):
        page=os.sysconf('SC_PAGE_SIZE')
        free=os.sysconf('SC_AVPHYS_PAGES')*page
        total=os.sysconf('SC_PHYS_PAGES')*page
    if free<0 or total<=0:raise OSError('Не удалось определить доступную ОЗУ.')
    paths={Path('/sys/fs/cgroup')}
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            if line.startswith('0::'):
                p=Path('/sys/fs/cgroup')/line.split('::',1)[1].strip('/')
                if '..' in p.parts:continue
                while p.is_relative_to('/sys/fs/cgroup'):
                    paths.add(p);p=p.parent
    except OSError:pass
    for p in paths:
        for k,r in [('memory.max','memory.current'),('memory/memory.limit_in_bytes','memory/memory.usage_in_bytes')]:
            try:
                limit=int((p/k).read_text());used=int((p/r).read_text())
                total=min(total,limit);free=min(free,max(0,limit-used))
            except (OSError,ValueError):pass
    return free,total

def available_windows():
    """Usable bytes (physical and commit limits) and physical total."""
    import ctypes
    from ctypes import wintypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD)] + [
            (field, ctypes.c_uint64) for field in (
                'total', 'available', 'total_commit', 'available_commit',
                'total_virtual', 'available_virtual', 'extended_virtual')]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return min(status.available, status.available_commit), status.total


def metrics(state):
    errors=[];notes=[];sources=[]
    osmem=total=hostmem=hostdisk=commit=0
    h=None;vol=[]
    native = os.name == 'nt'
    try:osmem,total=available_windows() if native else available_linux()
    except Exception:errors.append('Не удалось прочитать объём ОЗУ системы.')
    sources.append(osmem)
    for label,path in [('Временные файлы',tempfile.gettempdir()),('Проекты',str(state))]:
        try:
            v=shutil.disk_usage(path)
            if not os.access(path,os.W_OK):raise OSError()
            vol.append(dict(name=label,path=path,free=v.free))
        except OSError:errors.append('Недоступен рабочий диск — '+label+'.')
    hostpath=os.environ.get('OPTICS_HOST_METRICS')
    if hostpath or os.environ.get('OPTICS_HOST_REQUIRED')=='1':
        try:
            if not hostpath:raise ValueError()
            h=json.loads(Path(hostpath).read_text('utf-8-sig'))
            if not isinstance(h,dict) or h.get('version')!=1 or not abs(time.time()-float(h['ts']))<=12:
                raise ValueError()
            hostmem=_count(h['ram_available'],0,2**63)
            hostdisk=_count(h['disk_free'],0,2**63)
            sources.append(hostmem)
            if h.get('commit_available') is not None:
                commit=_count(h['commit_available'],0,2**63);sources.append(commit)
            vol.append(dict(name='Windows · профиль' if native else 'Windows · диск среды',path=str(h.get('disk_path','')),free=hostdisk))
            notes+=list(h.get('warnings') or [])[:5]
        except (OSError,KeyError,ValueError,TypeError):
            h=None
            errors.append('Нет свежих данных Windows об ОЗУ или диске. Откройте программу через RFEStudio.exe и проверьте системные часы.')
    elif not native and ('WSL_DISTRO_NAME' in os.environ or 'microsoft' in os.uname().release.lower()):
        errors.append('Для проверки свободного места на диске Windows запустите программу через RFEStudio.exe.')
    return dict(ram=min(sources),native=native,linux=None if native else osmem,total=total,host=h,disks=vol,disk=min((a['free'] for a in vol),default=0),
                notes=notes,errors=errors,ts=time.time())

def pretty(b):
    return f'{b/2**30:.2f} ГиБ' if b>=2**30 else f'{b/MiB:.1f} МиБ'

def assess(need,system,others=()):
    held={k:sum(a[k] for a in others) for k in ('ram','disk','vram')}
    errors=[*system['errors'],*need['limits']]
    notes=list(system['notes'])
    net={}
    for k,floor,label in [('ram',RAM_FLOOR,'ОЗУ'),('disk',DISK_FLOOR,'места на диске')]:
        net[k]=max(0,system[k]-held[k]-floor)
        if net[k]<need[k]:
            errors.append(f'Недостаточно {label}. Требуется {pretty(need[k])}, доступно с учётом резерва {pretty(net[k])}.')
    if need['vram']:
        adapters=(system['host'] or {}).get('gpus') or []
        # Adapter names may be redacted by Chromium. Only enforce a DXGI
        # budget where a single discrete adapter is unambiguous.
        v=adapters[0].get('available_bytes') if len(adapters)==1 and adapters[0].get('is_uma') is False else None
        if type(v) in (float,int) and v>=0:
            net['vram']=max(0,int(v)-held['vram'])
            if net['vram']<need['vram']:(errors if need.get('kind')=='processing' else notes).append(f'Бюджет DXGI может быть недостаточным. Нужно {pretty(need["vram"])}, доступно {pretty(net["vram"])}.')
        elif need.get('kind')=='processing':
            notes.append('Бюджет адаптера недоступен. OpenCL проверит объём и выделение буферов. Общая память учтена в ОЗУ.')
        else:notes.append('Точный бюджет выбранного GPU недоступен. Проверяются лимиты WebGPU и выделение буферов. Общая память учтена в ОЗУ.')
    return dict(ok=not errors,need=need,available=net,held=held,reserve=dict(ram=RAM_FLOOR,disk=DISK_FLOOR),
                system=system,errors=errors,notes=notes)

class Blocked(ValueError):
    def __init__(self,report):
        self.report=report
        super().__init__('Расчёт не запущен. '+' '.join(report['errors']))

class Scheduler:
    """Atomic logical reservations prevent check-then-launch races between tasks."""
    def __init__(self,state):
        self.state=state;self.lock=threading.RLock();self.active={}
    def _sweep(self):
        for key,(a,stop,proc) in list(self.active.items()):
            if (stop and stop<time.monotonic()) or (proc and proc.poll() is not None):self.active.pop(key,None)
    def check(self,need,hold=False,ttl=0):
        with self.lock:
            self._sweep()
            report=assess(need,metrics(self.state),[a[0] for a in self.active.values()])
            if hold:
                if not report['ok']:raise Blocked(report)
                token=uuid.uuid4().hex
                self.active[token]=(need,time.monotonic()+ttl if ttl else 0,None)
                return report,token
            return report
    def track(self,token,proc):
        with self.lock:self.active[token]=(self.active[token][0],0,proc)
    def renew(self,token):
        with self.lock:
            self._sweep()
            if token not in self.active or not self.active[token][1]:raise ValueError('Истёк срок проверки ресурсов.')
            self.active[token]=(self.active[token][0],time.monotonic()+120,None)
    def release(self,token):
        with self.lock:self.active.pop(token,None)

