"""OpenCL 1.2 FP64 particle kernels. Uses only the OS driver, no Python bindings."""
import ctypes as ct
import sys
import weakref

import numpy as np

P, U, B, S, I = ct.c_void_p, ct.c_uint, ct.c_uint64, ct.c_size_t, ct.c_int
RESERVE = 68*2**20

# Eight double2 records per particle. The neighbour grid is sorted on the host.
SOURCE = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define PI 3.14159265358979323846
typedef struct {
    double4 pos;  // x y z volume
    double4 vel;  // vx vy vz pressure
    double4 mat;  // T k density phase
    double4 rest; // rest volume, rest density, grid index, mass
} Particle;
__kernel void pairs(__global const Particle *particles, __global const int *offsets,
                    __global const int *order, __global double *eddy,
                    __global double *out, int nx, int ny, int nz,
                    double support, double cs, double gamma, double eta, int pass){
    int i=get_global_id(0);
    Particle a=particles[i];
    int index=(int)a.rest.z;
    int3 cell=(int3)(index%nx,(index/nx)%ny,index/(nx*ny));
    double3 acceleration=(double3)(0.), gx=acceleration, gy=acceleration, gz=acceleration;
    double heat=0., conductance=0., power=0., rate=0.;
    double3 av=(double3)(0.);
    double spacing=support/2.2;
    double norm=210./(PI*support*support*support*support);
    double cap=480./PI*gamma/(support*support*support*support*support);
    for(int z=max(0,cell.z-1);z<=min(nz-1,cell.z+1);z++)
    for(int y=max(0,cell.y-1);y<=min(ny-1,cell.y+1);y++)
    for(int x=max(0,cell.x-1);x<=min(nx-1,cell.x+1);x++){
        int bin=x+nx*(y+ny*z);
        for(int n=offsets[bin];n<offsets[bin+1];n++){
            int j=order[n];
            if(i==j)continue;
            Particle b=particles[j];
            double3 dx=b.pos.xyz-a.pos.xyz;
            double rr=dot(dx,dx);
            if(rr>=support*support)continue;
            if(rr<1.e-14*spacing*spacing){heat=NAN;continue;}
            double r=sqrt(rr), q=r/support, w=1.-q;
            double grad=norm*q*w*w*w;
            double3 dir=dx/r, dv=b.vel.xyz-a.vel.xyz;
            if(!pass){
                double3 g=dir*(grad*b.pos.w);
                gx+=dv.x*g;gy+=dv.y*g;gz+=dv.z*g;
            }else{
                double f=a.pos.w*b.pos.w*grad*r/(rr+.01*spacing*spacing);
                double k=a.mat.y+b.mat.y;
                double coupling=k>0?4.*a.mat.y*b.mat.y/k*f:0.;
                heat+=coupling*(b.mat.x-a.mat.x);
                conductance+=coupling;
                double visc=f*(2.*eta+a.rest.y*eddy[i]+b.rest.y*eddy[j]);
                power+=.5*visc*dot(dv,dv);
                rate+=visc/a.rest.w;
                if(a.mat.w<=0.)continue;
                av+=visc*dv/a.rest.w;
                double pressure=a.rest.w*b.rest.w*grad*(a.vel.w/(a.mat.z*a.mat.z)+b.vel.w/(b.mat.z*b.mat.z));
                double attract=cap*a.rest.x*b.rest.x*q*(1.-q*q)*(1.-q*q)*min(a.mat.w,b.mat.w);
                acceleration+=((attract-pressure)*dir+visc*dv)/a.rest.w;
            }
        }
    }
    if(!pass){
        double trace=gx.x+gy.y+gz.z;
        double3 diag=(double3)(gx.x,gy.y,gz.z)-trace/3.;
        double3 off=(double3)(gx.y+gy.x,gx.z+gz.x,gy.z+gz.y);
        double scale=cs*spacing;
        eddy[i]=scale*scale*sqrt(2.*dot(diag,diag)+dot(off,off))*a.mat.w;
        out[12*i+3]=-trace*a.mat.z;
    }else{
        vstore3(acceleration,0,out+12*i);
        out[12*i+4]=heat;
        out[12*i+5]=conductance;
        out[12*i+6]=eddy[i];
        vstore3(av,0,out+12*i+7);
        out[12*i+10]=power;
        out[12*i+11]=rate;
    }
}
"""


def check(code, where):
    if code:
        raise RuntimeError(f'OpenCL · {where}, код {code}. Проверьте драйвер и память устройства.')


def library():
    if sys.platform == 'win32':
        cl = ct.WinDLL('OpenCL.dll', winmode=0x800)
    elif sys.platform == 'darwin':
        cl = ct.CDLL('/System/Library/Frameworks/OpenCL.framework/OpenCL')
    else:
        cl = ct.CDLL('libOpenCL.so.1')
    def bind(name, *args, ptr=False):
        f = getattr(cl, 'cl'+name)
        f.restype = P if ptr else I
        f.argtypes = args
    bind('GetPlatformIDs', U, P, P)
    bind('GetDeviceIDs', P, B, U, P, P)
    bind('GetDeviceInfo', P, U, S, P, P)
    bind('CreateContext', P, U, P, P, P, P, ptr=True)
    bind('CreateCommandQueue', P, P, B, P, ptr=True)
    bind('CreateProgramWithSource', P, U, P, P, P, ptr=True)
    bind('BuildProgram', P, U, P, P, P, P)
    bind('GetProgramBuildInfo', P, P, U, S, P, P)
    bind('CreateKernel', P, ct.c_char_p, P, ptr=True)
    bind('CreateBuffer', P, B, S, P, P, ptr=True)
    bind('Finish', P)
    bind('SetKernelArg', P, U, S, P)
    bind('EnqueueNDRangeKernel', P, P, U, P, P, P, U, P, P)
    for op in ('Read', 'Write'):
        bind('Enqueue'+op+'Buffer', P, P, U, S, S, P, U, P, P)
    for kind in ('Context', 'CommandQueue', 'Program', 'Kernel', 'MemObject'):
        bind('Release'+kind, P)
    return cl


def devices(cl):
    count = U()
    check(cl.clGetPlatformIDs(0, None, ct.byref(count)), 'платформы')
    platforms = (P*count.value)()
    check(cl.clGetPlatformIDs(count, platforms, None), 'список платформ')
    for platform in platforms:
        code = cl.clGetDeviceIDs(platform, 4, 0, None, ct.byref(count))
        if code == -1:
            continue
        check(code, 'адаптеры')
        ids = (P*count.value)()
        check(cl.clGetDeviceIDs(platform, 4, count, ids, None), 'список GPU')
        for device in ids:
            def info(key, number=False):
                value = B() if number else ct.create_string_buffer(32768)
                check(cl.clGetDeviceInfo(device, key, ct.sizeof(value), ct.byref(value), None), 'параметры')
                return value.value if number else value.value.decode('utf8', 'replace').strip()
            if info(0x1032, True) and 'cl_khr_fp64' in info(0x1030).split():
                yield device, info(0x102c)+' '+info(0x102b), info(0x101f, True), info(0x1010, True)


def pic_buffers(cfg):
    if 'angular' not in cfg.get('volume',{}).get('spatial',{}):
        return {}
    from spatial import angular_limit
    vol,s = cfg['volume'],cfg.get('series') or {}
    n = vol['nz']*cfg['side']**2
    leaves = angular_limit(vol['spatial'],n)
    import neutral_gas,multifluid
    pairs = leaves*s.get('ppc',8)*(s.get('pic_slots',8) if s.get('mcc') and neutral_gas.births(s) else 1)
    depth = vol['spatial']['angular'].get('depth',1)
    topology = dict(amr_active=4,amr_prev=40*leaves,amr_csr=8*(1+26*leaves),amr_ids=8*n*8**depth,amr_next=8*n*8**depth,amr_cells=40*leaves)
    if not s.get('pic'):
        return topology
    if s.get('gas_photo'):
        from photo_pairs import capacity as scan_capacity
        topology['photo_blocks'] = scan_capacity(pairs)
    if s.get('gas_eedf_cr'):
        import cr_device
        topology.update(cr_device.reserve(s,leaves,pairs,len(multifluid.layout(s)[0])))
    if s.get('gas_rates') or s.get('gas_tensor'):
        gases = len(s['neutral_gases'])
        channels = (3*gases+2*len(s.get('gas_lines',[]))) if s.get('gas_rates') else 0
        topology['kinetic_stats'] = 8*leaves*(11+2*channels)
        topology['rate_input'] = 8*(5*channels+max(4,3*gases)*leaves if channels else 1)
    if s.get('gas_local_te') or s.get('gas_eedf'):
        edges = len(s.get('gas_eedf',[]))
        topology['electron_fields'] = 8*leaves*(5+(2*(edges+1) if edges else 0))
        if edges:
            topology['electron_edges'] = 8*edges
    if s.get('gas_adaptive'):
        topology['line_ratio'] = 8*(3*len(s['gas_lines'])+2)
        if s.get('gas_independent'):
            topology['line_stride'] = 4*(2*len(s['gas_lines'])+1)
    if s.get('gas_lines') or s.get('gas_velocity'):
        if s.get('gas_widths') or s.get('gas_auto'):
            L = len(s['gas_lines'])
            if s.get('gas_stark'):
                topology.update(stark_rows=8*(3*L+4*len(s['gas_stark'])),stark_field=16*L*leaves)
            if s.get('gas_local'):
                from local_lines import TABLE_BYTES
                topology.update(line_voigt=TABLE_BYTES,line_params=8*L*7,line_fields=8*leaves*L*6)
            if s.get('gas_memory_ns'):
                topology['line_rates'] = 16*L
            if s.get('gas_doppler') or s.get('gas_prd') or s.get('gas_local'):
                topology['gas_shape'] = 8*L*4099
            if s.get('gas_prd'):
                topology['gas_offsets'] = 8*(2*L+1)
                topology['gas_hist0'] = topology['gas_hist1'] = 8*leaves*L*(s.get('gas_max_nodes') or s.get('gas_nodes',17))*(6 if s.get('gas_angle') else 1)
            topology['gas_bands'] = 8*L*(s.get('gas_max_nodes') or s.get('gas_nodes',17))*(2+2*L)
        width = 5*len(s['neutral_gases'])+len(multifluid.layout(s)[0])
        topology.update(fluid_in=8*(5+leaves*width),fluid_out=8*leaves*width)
    if s.get('face_ampere'):
        topology["pic_live"] = leaves*18*8
        topology['pic_normal'] = leaves*6*(120 if s.get('pml') else 88)
        if s.get('pml'):
            topology['pic_sigma'] = leaves*24
    if s.get('gas_corr_table') or s.get('gas_corr_curve') or s.get('gas_corr_gases'):
        topology['pic_corr'] = neutral_gas.pack_correlations(neutral_gas.correlation_tables(s)).nbytes
    return dict(**topology,pic_pairs=pairs*128,pic_rows=leaves*256,pic_args=(92+(pairs if s.get("neutral_gases") else 0))*8,pic_bath=8*multifluid.stride(s)*leaves,
                pic_xs=neutral_gas.parameters(s)[0].nbytes,
                pic_bins=8*(leaves+pairs),pic_stats=33*8*leaves,pic_flux=6*leaves*8,
                pic_grid=8*(11+6*leaves+n*8**depth+4*12*leaves))


class GPU:
    def __init__(self, index, maximum, extended=False, spatial=False, angular=False, pic=None, *,
                 rf_rows=0,loss_rows=0,rcwa_sizes=()):
        try:
            self.cl = library()
        except OSError as exc:
            raise ValueError('Нет системного драйвера OpenCL. Установите драйвер GPU или выберите CPU.') from exc
        cl = self.cl
        cards = list(devices(cl))
        if not 0 <= index < len(cards):
            raise ValueError('Нет выбранного GPU OpenCL с FP64. Доступно устройств: '+str(len(cards)))
        dev, self.name, total, largest = cards[index]
        self.name = 'OpenCL FP64 · '+self.name
        self.cleanup = []
        self.limit = 64*maximum
        sizes = (128*maximum, (self.limit+1)*4, 4*maximum, 8*maximum, 96*maximum)
        extra = (4*2**20, 2*2**20) if extended else ()
        if spatial:
            extra = (10*2**20, 20*2**20)
        if angular:
            # The input tail doubles as a second directional flight buffer.
            extra = (15*2**20, 20*2**20, 12*2**20)
        if rf_rows:
            sizes = ()
            extra = (32*rf_rows,24*rf_rows)
        if loss_rows:
            sizes = ()
            extra = (56*loss_rows,16*loss_rows)
        if rcwa_sizes:
            sizes = ()
            extra = rcwa_sizes
        standalone = bool(rf_rows or loss_rows or rcwa_sizes)
        # One AMR generation per device. No allocation per time step.
        self.static_sizes = dict(poisson=4<<20, ordinates=7<<20, gas_rays=4<<20, subfaces=1<<20, eos=128<<10) if angular else {}
        self.static_sizes.update(pic or {})
        self.pending = []
        self.binning = None
        self.owners = {}
        self.bytes = sum(sizes+extra)+sum(self.static_sizes.values())
        budget = RESERVE+sum((pic or {}).values())
        if max((*sizes,*extra,*self.static_sizes.values())) > largest or self.bytes > budget or budget > total:
            raise ValueError('Недостаточно памяти выбранного GPU.')
        err = I()
        def new(kind, *args, method=None):
            func = getattr(cl, 'clCreate'+(method or kind))
            obj = func(*args, ct.byref(err))
            check(err.value, kind)
            self.cleanup.append((getattr(cl, 'clRelease'+kind), obj))
            return obj
        try:
            self.context = new('Context', None, 1, ct.byref(P(dev)), None, None)
            self.queue = new('CommandQueue', self.context, dev, 0)
            code = '' if standalone else SOURCE
            if extended:
                from optical_gpu import KERNELS
                from gas_gpu import KERNELS as GAS
                from dense_gpu import KERNELS as DENSE
                from quantum_gpu import KERNELS as QUANTUM
                from afterpulse_gpu import KERNELS as AFTER
                from nanoflow_gpu import KERNELS as NANO
                from parcel_gpu import KERNELS as PARCEL
                from grid_ops import KERNELS as GRID
                from solidwave import KERNELS as SOLID
                from screen_gpu import KERNELS as SCREEN
                from maxwell_gpu import KERNELS as MAXWELL
                code += DENSE+QUANTUM+KERNELS+GAS+AFTER+NANO+PARCEL+GRID+SOLID+SCREEN+MAXWELL
                if spatial:
                    from profile_gpu import KERNELS as PROFILES
                    code += PROFILES
                if angular:
                    from angular_gpu import KERNELS as ANGULAR
                    from excitation_gpu import KERNELS as CR
                    code += ANGULAR+CR
            if angular:
                import amr_device
                code += amr_device.KERNELS
            if pic and 'pic_pairs' in pic:
                from kinetic_gpu import NAMES,KERNELS as PIC
                from trapping import KERNELS as PHOTONS
                from redistribution import KERNELS as REDISTRIBUTION
                code += PIC+PHOTONS+REDISTRIBUTION
            if rf_rows:
                from rf_gpu import KERNELS as RF
                code += RF
            if loss_rows:
                from loss_gpu import KERNELS as LOSS
                code += LOSS
            if rcwa_sizes:
                from rcwa_gpu import KERNELS as RCWA
                code += RCWA
            source = ct.c_char_p(code.encode())
            prog = new('Program', self.context, 1, ct.byref(source), None, method='ProgramWithSource')
            if cl.clBuildProgram(prog, 0, None, None, None, None):
                buf = ct.create_string_buffer(16384)
                cl.clGetProgramBuildInfo(prog, dev, 0x1183, len(buf), buf, None)
                raise RuntimeError('Сборка OpenCL: '+buf.value.decode('utf8', 'replace')[:500])
            if not standalone:
                self.kernel = new('Kernel', prog, b'pairs')
            self.buffers = [new('MemObject', self.context, 1, size, None, method='Buffer') for size in sizes]
            if extended:
                self.kernels = {name: new('Kernel', prog, name.encode())
                                for name in ('leaf_stage','mw_local','mw_dft','mw_mode','poisson_step','expand_tree','leaf_faces', 'paint_leaves', 'screen_optics', 'solid_wave', 'gather_map', 'refine_score', 'parcel', 'parcel_bins', 'nano_growth', 'nano_flux', 'acoustic', 'dipoles', 'laser', 'shield', 'react', 'spectrum', 'euler', 'rays3', 'subfaces')}
                if angular:
                    for name in amr_device.NAMES:
                        self.kernels[name] = new('Kernel',prog,name.encode())
                if pic and 'pic_pairs' in pic:
                    for name in NAMES:
                        self.kernels[name] = new('Kernel', prog, name.encode())
                if spatial:
                    self.kernels['profile_w'] = new('Kernel', prog, b'profile_w')
                if angular:
                    self.static = {name: new('MemObject', self.context, 1, size, None, method='Buffer')
                                   for name, size in self.static_sizes.items() if not name.startswith('gas_hist') and name!='gas_bands'}
                    self.spectral_sizes = {}
                    self.make_spectral = lambda size: new('MemObject', self.context, 1, size, None, method='Buffer')
                    for count in (8, 24):
                        for mode in range(4 if count == 8 else 2):
                            name = f'collide_{count}'
                            self.kernels[f'{name}_{mode}'] = new('Kernel', prog, name.encode())
                    for name in ('residual_sum', 'summarize', 'gather_faces_8', 'gather_faces_24',
                                 'levels', 'photons', 'screening', 'capture',
                                 'gas_optics', 'gas_rays', 'sea', 'vacancy', 'resonances'):
                        self.kernels[name] = new('Kernel', prog, name.encode())
            if rf_rows:
                self.kernels = {'rf_power':new('Kernel', prog, b'rf_power')}
            if loss_rows:
                self.kernels = {'dielectric_loss':new('Kernel', prog, b'dielectric_loss')}
            if rcwa_sizes:
                self.kernels = {name:new('Kernel',prog,name.encode())
                                for name in ('rcwa_coefficients','rcwa_projector','rcwa_shapes')}
            if extra:
                self.scratch = [new('MemObject', self.context, 1, size, None, method='Buffer') for size in extra]
                self.sizes = extra
        except Exception:
            self.close()
            raise

    def upload(self, buf, data, where):
        # In-order queue. Keep host storage alive through the next blocking
        # read, including exceptions or cancellation between queue operations.
        self.pending.append(data)
        check(self.cl.clEnqueueWriteBuffer(self.queue, buf, 0, 0, data.nbytes,
                                           data.ctypes.data, 0, None, None), where)

    def read(self, buf, offset, data, where):
        check(self.cl.clEnqueueReadBuffer(self.queue, buf, 1, offset, data.nbytes,
                                          data.ctypes.data, 0, None, None), where)
        self.pending.clear()

    def resident(self, name, owner, pack):
        # Identity, not dimensions: AMR may move a split without changing n.
        previous = self.owners.get(name)
        if previous is None or previous() is not owner:
            data = pack()
            if not data.flags.c_contiguous or not 0 < data.nbytes <= self.static_sizes[name]:
                raise ValueError('Превышен размер постоянного буфера OpenCL: '+name)
            self.owners.pop(name, None)
            self.upload(self.static[name], data, name)
            self.owners[name] = weakref.ref(owner)
        return P(self.static[name])

    def fermi_table(self, enabled):
        # The disabled branch never dereferences the table, including runs
        # without AMR that allocate only the shared scratch buffers.
        if not enabled:
            return P(self.scratch[0])
        from dense import eos
        logs, theta = eos()
        return self.resident('eos', logs, lambda: np.concatenate((logs, theta)))

    def spectral_buffer(self,name,size):
        # The scheduler reserves the worst case, but allocate only active bins.
        if not 0<size<=self.static_sizes[name]:
            raise ValueError('Превышен резерв памяти частотных сеток.')
        if self.spectral_sizes.get(name)!=size:
            if name in self.static:
                check(self.cl.clFinish(self.queue),'resize frequency history')
                self.owners.pop(name,None)
                obj = self.static.pop(name)
                self.spectral_sizes.pop(name)
                release = self.cl.clReleaseMemObject
                self.cleanup.remove((release,obj))
                check(release(obj),'release frequency history')
            self.static[name] = self.make_spectral(size)
            self.spectral_sizes[name] = size
        return P(self.static[name])

    def close(self):
        if self.pending:
            self.cl.clFinish(self.queue)
            self.pending.clear()
        self.owners.clear()
        self.binning = None
        while self.cleanup:
            release, obj = self.cleanup.pop()
            release(obj)

    def run(self, name, count, params, arrays, length, resident=None):
        src = np.concatenate([np.asarray(a, dtype='float64').ravel() for a in arrays])
        if not 0 < src.nbytes <= self.sizes[0] or not 0 < length*8 <= self.sizes[1]:
            raise ValueError('Недостаточно места для расчёта оптики или кинетики на GPU.')
        dest = np.empty(length)
        cl, kernel = self.cl, self.kernels[name]
        self.upload(self.scratch[0], src, name)
        args = [P(x) for x in self.scratch[:2]]+[ct.c_double(x) for x in params]
        if resident is not None:
            args.append(resident)
        for i, arg in enumerate(args):
            check(cl.clSetKernelArg(kernel, i, ct.sizeof(arg), ct.byref(arg)), name)
        check(cl.clEnqueueNDRangeKernel(self.queue, kernel, 1, None, ct.byref(S(count)),
                                        None, 0, None, None), name)
        self.read(self.scratch[1], 0, dest, name)
        if not np.isfinite(dest).all():
            raise ArithmeticError('Ошибка вычислений OpenCL в ядре '+name)
        return dest

    def leaf_faces(self,n,shape):
        # Called directly after paint_leaves, before the shared scratch is reused.
        from kinetic_gpu import launch
        dest = np.empty((n,3,8))
        if dest.nbytes>self.sizes[2]:
            raise ValueError('Недостаточно места для граней AMR.')
        launch(self,'leaf_faces',3*n,*map(P,self.scratch[:3]),*map(I,shape[::-1]),I(4))
        self.read(self.scratch[2],0,dest,'leaf_faces')
        if (dest[:,:,0]==-2).any():
            return None
        return dest.astype(np.int64)

    def leaf_wave(self,faces,u,h,count,progress):
        """Reuse the mutually exclusive Poisson slot for one octree generation."""
        if u.nbytes>min(self.sizes):
            raise ValueError('Недостаточно места для полей AMR.')
        mesh = self.resident('poisson',faces,faces.pack)
        a,b,tmp = map(P,self.scratch[:3])
        self.upload(a,u,'leaf_stage')
        kernel = self.kernels['leaf_stage']
        for step in range(count):
            if step%64==0 and progress:
                progress()
            for args in ((a,a,tmp,I(0)),(tmp,a,b,I(1))):
                for slot,arg in enumerate((mesh,*args[:3],I(faces.n),ct.c_double(h),args[3])):
                    check(self.cl.clSetKernelArg(kernel,slot,ct.sizeof(arg),ct.byref(arg)),'leaf_stage')
                check(self.cl.clEnqueueNDRangeKernel(self.queue,kernel,1,None,ct.byref(S(3*faces.n)),
                                                     None,0,None,None),'leaf_stage')
            a,b = b,a
        out = np.empty_like(u)
        self.read(a,0,out,'leaf_stage')
        if not np.isfinite(out).all():
            raise ArithmeticError('Неустойчивое поле AMR OpenCL.')
        return out

    def maxwell(self,state,shape,unit,co,si,coeff,kick,count,progress):
        """Reuse scratch through all three transforms, rotations and substeps."""
        n = len(state)
        axes = []
        stride = 6
        data = [state.ravel(),np.column_stack((coeff,kick,unit,co,si)).ravel()]
        offset = 25*n
        for length in shape[::-1]:
            phase = np.arange(length)*(2*np.pi/length)
            data.append(np.column_stack((np.cos(phase),np.sin(phase))).ravel())
            axes.append((I(length),I(stride),I(offset)))
            offset += 2*length
            stride *= length
        if offset*8>self.sizes[0] or 12*n*8>min(self.sizes[1:]):
            raise ValueError('Недостаточно места для полей Максвелла.')
        self.upload(self.scratch[0],np.concatenate(data),'mw_local')
        buf,a,b = map(P,self.scratch[:3])
        def launch(name,size,*args):
            kernel = self.kernels[name]
            for slot,arg in enumerate(args):
                check(self.cl.clSetKernelArg(kernel,slot,ct.sizeof(arg),ct.byref(arg)),name)
            check(self.cl.clEnqueueNDRangeKernel(self.queue,kernel,1,None,ct.byref(S(size)),
                                               None,0,None,None),name)
        for j in range(count):
            if j and j%8==0 and progress:
                progress()
            launch('mw_local',n,buf,a,I(n),I(0))
            for inverse in (0,1):
                for length,stride,offset in axes:
                    launch('mw_dft',6*n,a,b,buf,length,stride,I(inverse),offset)
                    a,b = b,a
                if not inverse:
                    launch('mw_mode',n,buf,a,I(n))
            launch('mw_local',n,buf,a,I(n),I(1))
        self.read(self.scratch[0],0,state,'mw_local')
        if not np.isfinite(state).all():
            raise ArithmeticError('Неустойчивое поле Максвелла OpenCL.')
        return state

    def poisson(self, matrix, rhs, progress=None):
        """Resident CSR Jacobi iteration, diagonal scaling and residual in FP64."""
        n,k = rhs.shape
        diagonal = matrix.diagonal()
        def pack():
            from scipy.sparse import diags
            a = matrix.copy()
            a.setdiag(0.)
            a.eliminate_zeros()
            a = (diags(-1./diagonal)@a).tocsr()
            return np.r_[a.indptr,a.indices,a.data]
        mat = self.resident('poisson',matrix,pack)
        if rhs.nbytes>min(self.sizes):
            raise ValueError('Недостаточно памяти для потенциалов AMR.')
        source,x,y = self.scratch[:3]
        initial = np.ascontiguousarray(rhs/diagonal[:,None])
        self.upload(source,initial,'poisson_step')
        self.upload(x,initial,'poisson_step')
        kernel = self.kernels['poisson_step']
        result = np.empty_like(initial)
        tol = np.linalg.norm(rhs,axis=0)*1e-10
        for i in range(2048):
            for slot,arg in enumerate((mat,P(source),P(x),P(y),I(n),I(k))):
                check(self.cl.clSetKernelArg(kernel,slot,ct.sizeof(arg),ct.byref(arg)),'poisson_step')
            check(self.cl.clEnqueueNDRangeKernel(self.queue,kernel,1,None,ct.byref(S(n*k)),
                                                  None,0,None,None),'poisson_step')
            x,y = y,x
            if i in (1,7,15) or (i+1)%32==0:
                self.read(x,0,result,'poisson_step')
                if np.all(np.linalg.norm(matrix@result-rhs,axis=0)<=tol):
                    return result
                if progress:
                    progress()
        raise ArithmeticError('Не сошёлся Пуассон OpenCL. Уменьшите длину экранирования или выберите CPU.')

    def waves(self, source, material, side, steps, params):
        import itertools
        depth = len(material)
        n = side*side*depth
        kernel = self.kernels['solid_wave']
        batch = min(64,(self.sizes[0]//8-material.size)//n)
        if batch < 1 or (20*n+2*steps)*8 > self.sizes[1]:
            raise ValueError('Недостаточно памяти для волнового расчёта.')
        self.upload(self.scratch[1],np.zeros(10*n),'solid_wave')
        args = [*map(P,self.scratch[:2]),I(side),I(depth),I(0),I(0),*map(ct.c_double,params)]
        for i,arg in enumerate(args):
            check(self.cl.clSetKernelArg(kernel,i,ct.sizeof(arg),ct.byref(arg)),'solid_wave')
        for start in range(0,steps,batch):
            heat = list(itertools.islice(source,batch))
            self.upload(self.scratch[0],np.r_[material.ravel(),np.asarray(heat).ravel()],'solid_wave')
            for j in range(len(heat)):
                for slot,value in ((4,start+j),(5,j)):
                    check(self.cl.clSetKernelArg(kernel,slot,ct.sizeof(I),ct.byref(I(value))),'solid_wave')
                check(self.cl.clEnqueueNDRangeKernel(self.queue,kernel,1,None,ct.byref(S(n)),
                                                      None,0,None,None),'solid_wave')
            check(self.cl.clFinish(self.queue),'solid_wave')
            self.pending.clear()
        dst = np.empty((n,10))
        trace = np.zeros((steps+1,2))
        self.read(self.scratch[1],8*10*n*(steps%2),dst,'solid_wave')
        self.read(self.scratch[1],8*20*n,trace[1:],'solid_wave')
        return dst[:,9].reshape(side,side,depth), trace

    def parcel(self, steps, params, report):
        # State and cohort history stay in shared scratch across 64-step blocks.
        cl = self.cl
        a, b = map(P, self.scratch[:2])
        if steps not in (256,512,1024) or len(params) != 14:
            raise ValueError('Неверная конфигурация роста частиц.')
        size = S(64)
        def dispatch(name, args):
            kernel = self.kernels[name]
            for i, arg in enumerate(args):
                check(cl.clSetKernelArg(kernel, i, ct.sizeof(arg), ct.byref(arg)), name)
            check(cl.clEnqueueNDRangeKernel(self.queue, kernel, 1, None, ct.byref(size),
                                             ct.byref(size), 0, None, None), name)
        self.upload(self.scratch[0], np.asarray(params, dtype=np.float64), 'parcel')
        for start in range(0, steps, 64):
            report(99, 'OpenCL · рост и осаждение наночастиц')
            dispatch('parcel', [a, b, I(start), I(steps)])
        dispatch('parcel_bins', [b, a, I(steps)])
        history = np.empty((steps,10))
        bins = np.empty((64,2,128))
        self.read(self.scratch[1], 0, history, 'parcel')
        self.read(self.scratch[0], 0, bins, 'parcel_bins')
        if not np.isfinite(history).all() or not np.isfinite(bins).all():
            raise ArithmeticError('Ошибка OpenCL при росте частиц.')
        return history, bins.sum(axis=0)

    def nano(self, grid, data, params, deposit, dust=None, gas_mass=None):
        """One upload, two in-order kernels and a single compact readback."""
        n, nf = grid.n, len(grid.links)
        coupled = int(dust is not None)
        length = 4*n+2*nf+7*n*coupled
        fields = data[:,11:] if data.shape[1]==14 else np.broadcast_to(params[10:13], (n,3))
        src = np.ascontiguousarray(np.column_stack((data[:,:11], grid.scale, fields)), dtype=np.float64)
        if coupled:
            src = np.column_stack((src,dust,gas_mass))
        if src.shape != (n, 15+4*coupled) or src.nbytes > self.sizes[0] or (length+6*n)*8 > self.sizes[1]:
            raise ValueError('Превышен размер буферов переноса частиц.')
        links = self.resident('subfaces', grid.links,
                              lambda: np.ascontiguousarray(grid.links[:, :4], dtype=np.int32))
        self.upload(self.scratch[0], src, 'nano_growth')
        dest = P(self.scratch[1])
        growth = [P(self.scratch[0]), dest, *map(ct.c_double, params), ct.c_int(length),ct.c_int(coupled)]
        flux = [dest, links, ct.c_int(n), *map(ct.c_double, (deposit, grid.spacing[0], grid.spacing[2])),ct.c_int(length)]
        for name, count, args in [('nano_growth', n, growth), ('nano_flux', nf, flux)]:
            kernel = self.kernels[name]
            for i, arg in enumerate(args):
                check(self.cl.clSetKernelArg(kernel, i, ct.sizeof(arg), ct.byref(arg)), name)
            check(self.cl.clEnqueueNDRangeKernel(self.queue, kernel, 1, None, ct.byref(S(count)),
                                                 None, 0, None, None), name)
        result = np.empty(length)
        self.read(self.scratch[1], 0, result, 'nano_flux')
        if not np.isfinite(result).all():
            raise ArithmeticError('Ошибка OpenCL в переносе частиц.')
        stop = 4*n+2*nf
        pair = result[:4*n].reshape(n,4), result[4*n:stop].reshape(nf,2)*grid.face_area[:, None]
        return (*pair,result[stop:].reshape(n,7)) if coupled else pair

    def evaluate(self, particles, cfg, d):
        radius = 2.2*d
        particles = np.array(particles, dtype='float64', order='C', copy=True)
        size = len(particles)
        if size < 1 or particles.shape != (size, 16) or size*64 > self.limit:
            raise ValueError('Превышен размер буфера частиц.')
        pos = particles[:, :3]
        pos -= pos.min(axis=0)
        if not np.isfinite(pos).all() or pos.max()/radius > self.limit:
            raise ValueError('Частицы вышли за пределы сетки OpenCL.')
        # Use the same floor operations on host and device by assigning bin
        # indices on the host. The spare input field carries the bin index.
        bins = np.floor(pos/radius).astype(np.int64)
        nx, ny, nz = map(int, bins.max(axis=0)+1)
        if nx*ny*nz > self.limit:
            raise ValueError('Область разлёта превышает размер сетки OpenCL.')
        keys = bins[:, 0]+nx*(bins[:, 1]+ny*bins[:, 2])
        particles[:, 14] = keys
        # The pair kernels only read offsets and order. Reuse both across
        # steps until a particle changes bin or the bin lattice changes.
        layout = (nx, ny, nz)
        cl = self.cl
        self.upload(self.buffers[0], particles, 'particles')
        if self.binning is None or self.binning[0] != layout or not np.array_equal(self.binning[1], keys):
            order = keys.argsort(kind='stable').astype(np.int32)
            offsets = np.r_[0, np.bincount(keys, minlength=nx*ny*nz).cumsum()].astype(np.int32)
            self.binning = None
            self.upload(self.buffers[1], offsets, 'offsets')
            self.upload(self.buffers[2], order, 'order')
            self.binning = layout, keys
        out = np.empty((size, 12))
        args = [P(x) for x in self.buffers]+[I(nx), I(ny), I(nz)]+[
            ct.c_double(x) for x in (radius, cfg['cs'], cfg['gamma'], cfg['eta'])]
        for phase in range(2):
            for i, arg in enumerate(args+[I(phase)]):
                check(cl.clSetKernelArg(self.kernel, i, ct.sizeof(arg), ct.byref(arg)), 'параметр ядра')
            check(cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 1, None, ct.byref(S(size)),
                                            None, 0, None, None), 'запуск')
        self.read(self.buffers[-1], 0, out, 'чтение')
        return out
