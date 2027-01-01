"""Vector Fourier-modal solver for finite, periodic dielectric layers in air."""
from contextlib import closing,nullcontext
from dataclasses import dataclass
import math

import numpy as np
from scipy import linalg, spatial

import floquet
import rcwa_shapes
import volume

MAX_MODES = 1849
MAX_LAYERS = 128
MAX_CELLS = 1_000_000
MAX_WORK = 12_700_000_000
MAX_ANGLE_CACHE = 16*2**20
VACUUM_IMPEDANCE = 376.730313412
# Rows are outgoing s,p components. Columns are incident s,p components.
JONES_COLUMNS = ('m','n',*(side+out+source+'_'+part for side in 'RT'
                           for out in 'sp' for source in 'sp' for part in ('re','im')))


def angle_cache_bytes(mx,my,method,layers,wavelengths,frames):
    """Upper bound before applying the per-solve memory limit."""
    if frames<2:
        return 0
    fields=2+int(method!='direct')+int(method=='analytic')
    # Complex128 ε, 1/ε, optional normal projectors and per-layer metadata.
    return wavelengths*layers*(2048+16*fields*(4*mx+1)*(4*my+1))


def factorization(c):
    method=c.get('lab',{}).get('rcwa_factorization','direct')
    if method not in ('direct','normal','analytic'):
        raise ValueError('Выберите прямую факторизацию RCWA или факторизацию по нормалям.')
    return method


def geometry_method(c):
    method=c.get('lab',{}).get('rcwa_geometry','voxel')
    if method not in ('voxel','analytic'):
        raise ValueError('Выберите воксельные или аналитические коэффициенты материалов RCWA.')
    return method


def projector_refinement(c):
    value=c.get('lab',{}).get('rcwa_projector_refinement',2)
    if type(value)!=int or value not in (1,2,4,8):
        raise ValueError('Уточнение сетки проектора RCWA должно быть ×1, ×2, ×4 или ×8.')
    return value


def analytic_normals(c):
    return (factorization(c)=='analytic'
            and not any(o['enabled'] and o['op']!='add' for o in c['objects']))


def complete_basis(mx,my,u,v,gx,gy):
    """Test the nearest omitted orders without allocating their grid."""
    i,j=round(-u/gx),round(-v/gy)
    near_x,near_y=abs(u+i*gx),abs(v+j*gy)
    outside_x=min(abs(u+min(i,-mx-1)*gx),abs(u+max(i,mx+1)*gx))
    outside_y=min(abs(v+min(j,-my-1)*gy),abs(v+max(j,my+1)*gy))
    return min(outside_x**2+near_y**2,near_x**2+outside_y**2)>=1.-1.e-12


def settings(c,ws):
    a=c['lab']
    factorization(c)
    geometry_method(c)
    projector_refinement(c)
    if type(a.get('rcwa_jones',False)) is not bool:
        raise ValueError('Режим матриц Джонса RCWA должен быть включён или выключен.')
    if type(a.get('rcwa_two_port',False)) is not bool:
        raise ValueError('Режим двухпортовой матрицы RCWA должен быть включён или выключен.')
    mx,my=a.get('harmonics_x'),a.get('harmonics_y')
    if any(type(m)!=int or m<0 for m in (mx,my)) or (2*mx+1)*(2*my+1)>MAX_MODES:
        raise ValueError(f'Укажите неотрицательные порядки по X и Y. Допускается до {MAX_MODES} гармоник.')
    device=a.get('rcwa_gpu')
    if device is not None and (type(device)!=int or not 0<=device<=1024):
        raise ValueError('Выберите адаптер OpenCL для коэффициентов RCWA.')
    axes=c.get('axes',[])
    if not isinstance(axes,list) or len(axes)>2 or any(
            not isinstance(axis,dict) or type(axis.get('count'))!=int or axis['count']<1 for axis in axes):
        raise ValueError('Проверьте оси угловой серии RCWA.')
    count=math.prod(axis['count'] for axis in axes)*len(ws)
    if (not 1<=count<=floquet.MAX_RUNS or
            any(axis['index']!=-1 or axis['key'] not in ('theta','phi') for axis in axes)):
        raise ValueError('Для RCWA допускаются только оси θ и φ и до 128 пар угол–длина волны.')
    frames=list(volume.frames(c))
    nx,ny,nz=volume.bounds(c)
    if nx*ny*nz>MAX_CELLS:
        raise ValueError('Сетка геометрии RCWA содержит более миллиона ячеек.')
    if min(c['r'],c['t'])<0:
        raise ValueError('Положения плоскостей Флоке должны лежать вне структуры.')
    for frame,_ in frames:
        for w in ws:
            if not math.isfinite(w) or not 1.e-6<=w<=1.e10:
                raise ValueError('Допустимая длина волны RCWA от 10⁻⁶ до 10¹⁰ нм.')
            # The harmonic basis and the geometric voxel grid are independent.
            direction=volume.direction(frame,w)
            u,v=(direction[k]*w/1000 for k in ('kx','ky'))
            if not complete_basis(mx,my,u,v,w/c['px'],w/c['py']):
                raise ValueError('Увеличьте число гармоник, чтобы включить все распространяющиеся порядки.')
    return mx,my,device,frames


def gpu_sizes(nx,ny,mx,my,method='direct',shapes=0,refinement=2):
    input_bytes=max(48,16*refinement**2) if method=='analytic' else 48
    return max(input_bytes*nx*ny,88*shapes),32*(4*mx+1)*(4*my+1)


def layers_of(tags):
    first=0
    for stop in range(1,tags.shape[2]+1):
        if stop==tags.shape[2] or not np.array_equal(tags[:,:,first],tags[:,:,stop]):
            yield tags[:,:,first],stop-first
            first=stop


def harmonics(mx,my):
    return np.mgrid[-mx:mx+1,-my:my+1].reshape(2,-1)


def fourier(values,m,n):
    """Analytic integration of a piecewise-constant pixel basis via a DFT."""
    nx,ny=values.shape
    phase=np.exp(-2j*np.pi*(m*(.5/nx-.5)+n*(.5/ny-.5)))
    return np.fft.fft2(values)[m%nx,n%ny]*np.sinc(m/nx)*np.sinc(n/ny)*phase/(nx*ny)


def difference_indices(m,n,mx,my):
    return (m[:,None]-m+2*mx)*(4*my+1)+n[:,None]-n+2*my


def voxel_coefficients(section,epsilon,mx,my,c,gpu):
    if gpu is None:
        # Mx, My are the field cutoffs. The convolution only needs the
        # differences of two retained orders, each integrated once.
        dm,dn=harmonics(2*mx,2*my)
        pixels=epsilon[section]
        return fourier(pixels,dm,dn),fourier(1/pixels,dm,dn)
    # Rectangles partition the same piecewise-constant section as the CPU DFT.
    bricks=volume.blocks(section[:,:,None],c['dx'])
    data=[]
    for tag,x,y,_,width,height,_ in bricks:
        contrast=epsilon[tag+1]-1
        data.append((x/c['px'],y/c['py'],width/c['px'],height/c['py'],contrast.real,contrast.imag))
    rows=(4*mx+1)*(4*my+1)
    values=gpu.run('rcwa_coefficients',rows,[len(data),mx,my],[data],4*rows).reshape(-1,4)
    return values[:,0]+1j*values[:,1],values[:,2]+1j*values[:,3]


def convolution(section,epsilon,m,n,mx,my,c,gpu):
    eps,inv=voxel_coefficients(section,epsilon,mx,my,c,gpu)
    index=difference_indices(m,n,mx,my)
    return eps[index],inv[index]


def shape_coefficients(background, shapes, epsilon, mx, my, c, gpu):
    period=(c['px'],c['py'])
    base=epsilon[background]
    if gpu is None:
        p,q=harmonics(2*mx,2*my)
        dc=(p==0)&(q==0)
        eps=base*dc
        inv=(1/base)*dc
        for shape in shapes:
            form=shape.indicator(p,q,period)
            value=epsilon[shape.tag]
            eps+=(value-base)*form
            inv+=(1/value-1/base)*form
    else:
        data=[]
        for shape in shapes:
            value=epsilon[shape.tag]
            contrast=value-base
            inverse=1/value-1/base
            data.append((*shape.center,*shape.half,shape.cosine,shape.sine,float(shape.ellipse),
                         contrast.real,contrast.imag,inverse.real,inverse.imag))
        rows=(4*mx+1)*(4*my+1)
        params=[len(data),mx,my,*period,base.real,base.imag,(1/base).real,(1/base).imag]
        batch=gpu.run('rcwa_shapes',rows,params,[data],4*rows).reshape(-1,4)
        eps=batch[:,0]+1j*batch[:,1]
        inv=batch[:,2]+1j*batch[:,3]
    return eps,inv


def shape_convolution(background, shapes, epsilon, m, n, mx, my, c, gpu):
    eps,inv=shape_coefficients(background,shapes,epsilon,mx,my,c,gpu)
    index=difference_indices(m,n,mx,my)
    return eps[index],inv[index]


def contour_projector(section,shapes,c,analytic):
    from rcwa_normals import extend_projector

    if not analytic:
        tags=rcwa_shapes.raster(section,shapes,c)
        if np.any(tags!=tags[:1,:]) and np.any(tags!=tags[:,:1]):
            return normal_projector(tags)
    dx=c['dx']
    nx,ny=round(c['px']/dx),round(c['py']/dx)
    points,normals=zip(*(shape.boundary(dx,(c['px'],c['py'])) for shape in shapes))
    xy=np.concatenate(points)/dx+np.array([nx,ny])/2
    refinement=projector_refinement(c) if analytic else 2
    projector=extend_projector(xy,np.concatenate(normals),nx,ny,refinement)
    return projector if analytic else projector[0]


def normal_projector(section):
    """Diagonal normal projector on a 2× quadrature grid of the periodic CAD cell."""
    nx,ny=section.shape
    queries=(np.indices((2*nx,2*ny),dtype=float).reshape(2,-1).T+.5)/2

    def squared_distance(axis):
        faces=section!=np.roll(section,1,axis=axis)
        tangent=1-axis
        # A subcell center projects to a quarter point on a face or to its end.
        vertices=np.argwhere(faces|np.roll(faces,1,axis=tangent))
        samples=np.argwhere(faces).astype(float)
        samples[:,tangent]+=.25
        other=samples.copy()
        other[:,tangent]+=.5
        points=np.concatenate((vertices,samples,other))
        tree=spatial.cKDTree(points,boxsize=(nx,ny))
        return tree.query(queries)[0]**2

    dx2,dy2=squared_distance(0),squared_distance(1)
    return (dy2/(dx2+dy2)).reshape(2*nx,2*ny)


def projector_coefficients(weights,mx,my,gpu):
    if weights.ndim==2:
        weights=weights[None]
    fields,nx,ny=weights.shape
    m,n=harmonics(2*mx,2*my)
    if gpu is None:
        return np.stack([fourier(w,m,n) for w in weights])
    values=gpu.run('rcwa_projector',len(m),[nx,ny,mx,my,fields],[weights],2*fields*len(m))
    values=values.reshape(len(m),fields,2)
    return (values[:,:,0]+1j*values[:,:,1]).T


def transverse_permittivity(eps,eps_inverse,uniform_x,uniform_y,projector=None,cross=None):
    if not (uniform_x or uniform_y) and projector is None:
        return eps,eps,0.
    normal=linalg.solve(eps_inverse,np.eye(len(eps)))
    if uniform_y:
        return normal,eps,0.
    if uniform_x:
        return eps,normal,0.
    delta=eps-normal
    correction=(delta@projector+projector@delta)/2
    coupling=-(delta@cross+cross@delta)/2 if cross is not None else 0.
    return eps-correction,normal+correction,coupling


def forward_root(values):
    q=np.sqrt(np.asarray(values,dtype=complex))
    return np.where((q.imag < -1.e-12)|((abs(q.imag)<=1.e-12)&(q.real<0)),-q,q)


def homogeneous(kx,ky,epsilon,azimuth):
    q=forward_root(epsilon-kx*kx-ky*ky)
    if np.min(abs(q))<1.e-9:
        raise ValueError('Точка находится на отсечке порядка. Измените угол или частоту.')
    phi=np.where(np.hypot(kx,ky)>1.e-13,np.arctan2(ky,kx),azimuth)
    cos,sin=np.cos(phi),np.sin(phi)
    index=forward_root(epsilon)
    w=np.block([[-np.diag(sin),np.diag(q/index*cos)],[np.diag(cos),np.diag(q/index*sin)]])
    v=np.block([[-np.diag(q*cos),-np.diag(index*sin)],[-np.diag(q*sin),np.diag(index*cos)]])
    return w,v,np.tile(q,2),phi


def modal_layer(kx,ky,eps,eps_x,eps_y,eps_xy):
    count=len(kx)
    eye=np.eye(count)
    ez=linalg.solve(eps,np.column_stack((np.diag(kx),np.diag(ky))))
    ex,ey=ez[:,:count],ez[:,count:]
    x,y=kx[:,None],ky[:,None]
    xy=np.diag(kx*ky)
    p=np.block([[x*ey,eye-x*ex],[y*ey-eye,-y*ex]])
    q=np.block([[-xy-eps_xy,np.diag(kx*kx)-eps_y],[eps_x-np.diag(ky*ky),xy+eps_xy]])
    operator=np.empty(q.shape,dtype=q.dtype,order='F')
    np.matmul(p,q,out=operator)
    del p
    eigen,w=linalg.eig(operator,overwrite_a=True)
    kz=forward_root(eigen)
    if np.min(abs(kz))<1.e-9:
        raise ValueError('Мода слоя находится на отсечке. Измените угол или частоту.')
    return w,(q@w)/kz,kz


def homogeneous_interface(left,right):
    """Eliminate incident and outgoing amplitudes on a uniform left side."""
    wl,vl=left[:2]
    wr,vr=right[:2]
    count=len(wl)//2
    j=np.arange(count)

    def normalized(matrix,field):
        a,b=matrix[j,j,None],matrix[j,j+count,None]
        c,d=matrix[j+count,j,None],matrix[j+count,j+count,None]
        upper,lower=field[:count],field[count:]
        det=a*d-b*c
        return np.concatenate(((d*upper-b*lower)/det,(a*lower-c*upper)/det))

    electric,magnetic=normalized(wl,wr),normalized(vl,vr)
    outgoing=np.asfortranarray(electric+magnetic)
    lu=linalg.lu_factor(outgoing,overwrite_a=True)
    identity=np.eye(len(electric),dtype=electric.dtype,order='F')
    identity*=2
    transmit_right=linalg.lu_solve(lu,identity,overwrite_b=True)
    reflect_right=linalg.lu_solve(lu,np.asfortranarray(magnetic-electric),overwrite_b=True)
    reflect_left=electric@transmit_right
    reflect_left.flat[::len(electric)+1]-=1
    transmit_left=electric@reflect_right
    transmit_left+=electric
    return reflect_left,transmit_left,transmit_right,reflect_right


def interface(left,right):
    if len(left)==4:
        return homogeneous_interface(left,right)
    if len(right)==4:
        rr,tr,tl,rl=homogeneous_interface(right,left)
        return rl,tl,tr,rr
    return dense_interface(left,right)


def dense_interface(left,right):
    wl,vl=left[:2]
    wr,vr=right[:2]
    n=len(wl)
    # Give LAPACK ownership of its contiguous work matrices at large bases.
    system=np.empty((2*n,2*n),dtype=complex,order='F')
    incident=np.empty_like(system,order='F')
    system[:n,:n],system[:n,n:]=wl,-wr
    system[n:,:n],system[n:,n:]=-vl,-vr
    incident[:n,:n],incident[:n,n:]=-wl,wr
    incident[n:,:]=system[n:,:]
    coeff=linalg.solve(system,incident,overwrite_a=True,overwrite_b=True)
    return coeff[:n,:n],coeff[:n,n:],coeff[n:,:n],coeff[n:,n:]


def cascade(a,b):
    a11,a12,a21,a22=a
    b11,b12,b21,b22=b
    n=len(a11)
    response=linalg.solve(np.eye(n)-b11@a22,np.column_stack((b11@a21,b12)),
                          overwrite_a=True,overwrite_b=True)
    x,y=response[:,:n],response[:,n:]
    return a11+a12@x,a12@y,b21@(a21+a22@x),b22+b21@a22@y


def propagate(network,kz,distance):
    a11,a12,a21,a22=network
    advance=np.exp(1j*kz*distance)
    return a11,a12*advance,advance[:,None]*a21,advance[:,None]*a22*advance


@dataclass(frozen=True,slots=True)
class _Pattern:
    epsilon: np.ndarray
    inverse: np.ndarray
    uniform_x: bool
    uniform_y: bool
    normals: np.ndarray | None

    def modes(self,kx,ky,index):
        # Release the expanded matrices before matching the next interface.
        eps,inv=self.epsilon[index],self.inverse[index]
        projector=self.normals[0,index] if self.normals is not None else None
        cross=self.normals[1,index] if self.normals is not None and len(self.normals)==2 else None
        eps_x,eps_y,eps_xy=transverse_permittivity(
            eps,inv,self.uniform_x,self.uniform_y,projector,cross)
        return modal_layer(kx,ky,eps,eps_x,eps_y,eps_xy)


def _layer_spectrum(c,labels,middle,epsilon,material,mx,my,gpu,projectors,layer_index):
    """Return a scalar ε or compact Fourier series independent of incidence."""
    exact=isinstance(labels,rcwa_shapes.Section)
    if exact:
        shapes=labels.active(material)
        if not shapes:
            return epsilon[labels.background]
        eps,inv=shape_coefficients(labels.background,shapes,epsilon,mx,my,c,gpu)
        uniform_x,uniform_y=rcwa_shapes.uniform_axes(shapes,(c['px'],c['py']))
    else:
        section=material[labels]
        if np.all(section==section.flat[0]):
            return epsilon[section.flat[0]]
        eps,inv=voxel_coefficients(section,epsilon,mx,my,c,gpu)
        uniform_x=np.all(section==section[:1,:])
        uniform_y=np.all(section==section[:,:1])
    normals=None
    if factorization(c)!='direct' and not (uniform_x or uniform_y):
        key=material.tobytes()
        cached=projectors.get(layer_index)
        if cached is None or cached[0]!=key:
            analytic=analytic_normals(c)
            if exact:
                weights=contour_projector(labels,shapes,c,analytic)
            elif analytic:
                from rcwa_normals import boundary_projector
                weights=boundary_projector(labels,material,c,middle,projector_refinement(c))
            else:
                weights=normal_projector(section)
            cached=key,projector_coefficients(weights,mx,my,gpu)
            projectors[layer_index]=cached
        normals=cached[1]
    return _Pattern(eps,inv,uniform_x,uniform_y,normals)


def specular_ports(scattering,zero,mode_count,k_z,c):
    """Raw scattering at the two planes, in Touchstone's VNA phase convention."""
    shifts = np.exp(1j*k_z*np.asarray([2*c['r'],c['r']+c['t'],c['r']+c['t'],2*c['t']]))
    ports = {}
    for pol,source in (('s',zero),('p',zero+mode_count)):
        values = np.conj(shifts*np.asarray([matrix[source,source] for matrix in scattering]))
        if not np.isfinite(values).all():
            raise ArithmeticError('Двухпортовая матрица содержит бесконечную амплитуду.')
        ports[pol] = [float(part) for value in values for part in (value.real,value.imag)]
    return ports


def point(c,wavelength,layers,epsilon,mx,my,gpu=None,*,projectors=None,internal_flux_nm=(),
          _angle_layers=None,jones_out=None,two_port_out=None):
    """Solve one incidence. Optionally collect the Jones matrices of the open orders."""
    direction=volume.direction(c,wavelength)
    m,n=harmonics(mx,my)
    kx=(direction['kx']+1000*m/c['px'])*wavelength/1000
    ky=(direction['ky']+1000*n/c['py'])*wavelength/1000
    azimuth=math.radians(direction['phi'])
    exterior=homogeneous(kx,ky,1.,azimuth)
    count=len(m)
    network=None
    previous=exterior
    scale=2*np.pi/wavelength
    if projectors is None:
        projectors={}
    reuse=bool(_angle_layers)
    if not reuse:
        _,first,group=np.unique(epsilon,return_index=True,return_inverse=True)
        material=first[group]
    index=None
    bottom=0
    for layer_index,(labels,height) in enumerate(layers):
        exact=isinstance(labels,rcwa_shapes.Section)
        thickness=height if exact else height*c['dx']
        middle=bottom+thickness/2
        bottom+=thickness
        if reuse:
            spectrum=_angle_layers[layer_index]
        else:
            spectrum=_layer_spectrum(c,labels,middle,epsilon,material,mx,my,gpu,projectors,layer_index)
            if _angle_layers is not None:
                _angle_layers.append(spectrum)
        if isinstance(spectrum,_Pattern):
            if index is None:
                index=difference_indices(m,n,mx,my)
            modes=spectrum.modes(kx,ky,index)
        else:
            modes=homogeneous(kx,ky,spectrum,azimuth)
        boundary=interface(previous,modes)
        network=boundary if network is None else cascade(network,boundary)
        network=propagate(network,modes[2],scale*thickness)
        previous=modes
    boundary=interface(previous,exterior)
    scattering=boundary if network is None else cascade(network,boundary)
    r,_,t,_=scattering
    incident=np.flatnonzero((m==0)&(n==0))[0]
    channel=incident if c['pol']=='s' else incident+count
    kz=exterior[2][:count]
    live=np.flatnonzero(kx*kx+ky*ky<1.-1.e-12)
    live=live[np.lexsort((n[live]%(2*my+1),m[live]%(2*mx+1)))]
    q0=kz[incident].real
    if two_port_out is not None:
        r_left,t_reverse,t_forward,r_right=scattering
        # Network matrices are S11, S12, S21, S22. Touchstone 1.x stores
        # S11, S21, S12, S22 with the two transmission columns exchanged.
        storage=(r_left,t_forward,t_reverse,r_right)
        two_port_out.update(specular_ports(storage,incident,count,scale*q0,c),
                            z0_ohm=dict(s=VACUUM_IMPEDANCE/q0,p=VACUUM_IMPEDANCE*q0))
    q=kz[live].real
    normal=np.sqrt(q/q0)
    reflection=normal*np.exp(1j*scale*(q+q0)*c['r'])
    transmission=normal*np.exp(1j*scale*((q-q0)*c['t']-q0*c['depth']))
    def amplitudes(source):
        return (r[live,source]*reflection,r[live+count,source]*reflection,
                t[live,source]*transmission,t[live+count,source]*transmission)

    fields=amplitudes(channel)
    orders=floquet.order_rows(m[live],n[live],np.hypot(kx[live],ky[live]),exterior[3][live],*fields)
    if jones_out is not None:
        # Both zero-order source columns already exist in the same scattering
        # matrix. Only gather open orders, without a second modal solve.
        s,p=(fields,amplitudes(incident+count)) if channel==incident else (amplitudes(incident),fields)
        components=np.column_stack([part for pair in zip(s,p) for z in pair for part in (z.real,z.imag)])
        if not np.isfinite(components).all():
            raise ArithmeticError('Матрица Джонса содержит нечисловые или бесконечные амплитуды.')
        jones_out.extend([order[0],order[1],*values.tolist()] for order,values in zip(orders,components))
    r_total=math.fsum(order[4] for order in orders)
    t_total=math.fsum(order[5] for order in orders)
    angles={k:direction[k] for k in ('theta','phi','kx','ky')}
    row=dict(wavelength=wavelength,**angles,R=r_total,T=t_total,A=1-r_total-t_total)
    if internal_flux_nm:
        if network is None or len(previous)!=4 or any(not bottom-thickness<=z<=bottom for z in internal_flux_nm):
            raise ValueError('Диагностические плоскости должны лежать в последнем однородном слое RCWA.')
        # With no incidence from the exit half-space, the diagonal terminal
        # interface determines both modal amplitudes at the back of the slab.
        forward_at_exit=t[:,channel]/boundary[2].diagonal()
        backward_at_exit=boundary[0].diagonal()*forward_at_exit
        internal=[]
        for z in internal_flux_nm:
            advance=np.exp(1j*previous[2]*scale*(bottom-z))
            forward=forward_at_exit/advance
            backward=backward_at_exit*advance
            electric=previous[0]@(forward+backward)
            magnetic=previous[1]@(forward-backward)
            flux=(np.vdot(magnetic[count:],electric[:count])-np.vdot(magnetic[:count],electric[count:])).real/q0
            internal.append([z,float(flux)])
        row['internal_flux']=internal
    return row,orders


def solve(project,c,report,*,internal_flux_nm=()):
    ws=project['wavelengths']
    mx,my,device,frames=settings(c,ws)
    with_jones=c['lab'].get('rcwa_jones',False)
    with_ports=c['lab'].get('rcwa_two_port',False)
    requested=geometry_method(c)
    layers,reason=rcwa_shapes.stack(c) if requested=='analytic' else (None,None)
    exact=layers is not None
    if exact:
        notes=[]
        patterns=[section for section,_ in layers if section.shapes]
        used=sorted({tag-1 for section,_ in layers
                     for tag in (section.background,*(s.tag for s in section.shapes)) if tag})
    else:
        tags,notes=volume.solid(c)
        layers=list(layers_of(tags))
        patterns=[section for section,_ in layers if np.any(section!=section.flat[0])]
        used=sorted(int(j)-1 for j in np.unique(tags) if j)
        if reason:
            notes.append(f'Использованы воксельные коэффициенты RCWA, поскольку {reason}.')
    if len(layers)>MAX_LAYERS:
        raise ValueError('Допускается до 128 различных последовательных слоёв RCWA.')
    media=volume.material_data(c,used,ws,notes,{})
    points=len(ws)*len(frames)
    modes=(2*mx+1)*(2*my+1)
    targets=(4*mx+1)*(4*my+1)
    method=factorization(c)
    effective_refinement=projector_refinement(c) if analytic_normals(c) else 2
    if method=='analytic':
        if any(o['enabled'] and o['op']!='add' for o in c['objects']):
            notes.append('Для сцены с операциями вычитания или пересечения RCWA использует воксельные нормали.')
        elif any(o['enabled'] and o['shape'] not in volume.SHAPES for o in c['objects']):
            notes.append('У импортированных сеток и полигонов RCWA использует нормали граней вокселей.')
    nx,ny,_=volume.bounds(c)
    table_bytes=angle_cache_bytes(mx,my,method,len(layers),len(ws),len(frames))
    reuse=0<table_bytes<=MAX_ANGLE_CACHE
    builds=len(ws) if reuse else points
    grid_work=builds*len(patterns)*nx*ny*targets
    if exact:
        quadrature=math.ceil(3*math.pi*(mx+my))+24
        gpu_work=builds*targets*sum(1+quadrature if s.ellipse else 1
                                    for section in patterns for s in section.shapes)
    else:
        gpu_work=grid_work
    if method!='direct':
        # The projector can be rebuilt if materials coincide only at some wavelengths.
        gpu_work+=(2*effective_refinement**2 if method=='analytic' else 4)*grid_work
    if (points*len(layers)*modes**3>MAX_WORK or (device is not None and gpu_work>MAX_WORK)):
        raise ValueError('Сократите спектр, число гармоник или сложность геометрии RCWA.')
    if any(abs(complex(n,k))<1.e-5 for table in media.values() for n,k in table):
        raise ValueError('RCWA требует ненулевой проницаемости материала.')
    rows,spectra=[],[]
    projectors={}
    # Each wavelength has its own layer spectra, even when two materials
    # happen to coincide at another wavelength. Only θ and φ may vary.
    tables=[[] if reuse else None for _ in ws]
    if device is None:
        context=nullcontext()
    else:
        from particle_gpu import GPU
        shapes=max((len(section.shapes) for section in patterns),default=0) if exact else 0
        context=closing(GPU(device,1,rcwa_sizes=gpu_sizes(nx,ny,mx,my,method,shapes,effective_refinement)))
    with context as gpu:
        for case,(frame,values) in enumerate(frames,1):
            for index,w in enumerate(ws):
                report(100*len(rows)/points,f'RCWA · вариант {case} · {w:g} нм')
                epsilon=np.ones(len(c['objects'])+1,dtype=complex)
                for j,table in media.items():
                    epsilon[j+1]=complex(*table[index])**2
                response=[] if with_jones else None
                ports={} if with_ports else None
                row,orders=point(frame,w,layers,epsilon,mx,my,gpu,projectors=projectors,
                                 internal_flux_nm=internal_flux_nm,_angle_layers=tables[index],
                                 jones_out=response,two_port_out=ports)
                if min(row['R'],row['T'],row['A'])<-.001:
                    notes.append(f'Вариант {case} · {w:g} нм — отрицательный остаток мощности. Проверьте сходимость RCWA.')
                row.update(case=case,values=values)
                rows.append(row)
                sample=dict(row=row,orders=orders,planes_nm=[-c['r'],c['depth']+c['t']])
                if with_jones:
                    sample['jones']=response
                if with_ports:
                    sample['two_port']=ports
                spectra.append(sample)
    analysis=dict(spectra=spectra,order_columns=floquet.ORDER_COLUMNS,harmonics=modes,
                  factorization=method,geometry='analytic' if exact else 'voxel',
                  projector_refinement=effective_refinement if method!='direct' else None,
                  coefficient_device=gpu.name if gpu is not None else 'CPU')
    if with_jones:
        analysis.update(jones_columns=JONES_COLUMNS,incident_polarization=c['pol'])
    if with_ports:
        analysis.update(two_port=True,incident_polarization=c['pol'])
    return dict(rows=rows,warnings=list(dict.fromkeys(notes)),backend='RCWA · CPU',analysis=analysis)
