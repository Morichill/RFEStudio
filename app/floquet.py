"""Power-normalized plane-wave orders on a rectangular periodic cell in air."""
import math

import numpy as np

MAX_RUNS = 128
MAX_ORDERS = 24_000
ORIGIN_DELTA = .25
ORDER_COLUMNS = ('m','n','theta_deg','phi_deg','R','T','Rs_re','Rs_im','Rp_re','Rp_im',
                 'Ts_re','Ts_im','Tp_re','Tp_im')


def channels(nx,ny,px,py,f,direction):
    """Report each propagating order once, failing if the grid cannot resolve it."""
    dx,dy = direction['kx'],direction['ky']
    if (f+abs(dx))*px >= nx/2 or (f+abs(dy))*py >= ny/2:
        raise ValueError('Уменьшите шаг сетки, чтобы разделить распространяющиеся порядки Флоке.')
    radius_x,radius_y = f*px,f*py
    mx = np.arange(math.ceil(-radius_x-dx*px),math.floor(radius_x-dx*px)+1)
    my = np.arange(math.ceil(-radius_y-dy*py),math.floor(radius_y-dy*py)+1)
    u,v = np.meshgrid((dx+mx/px)/f,(dy+my/py)/f,indexing='ij')
    propagating = u*u+v*v<1.-1.e-12
    i,j = np.nonzero(propagating)
    sort=np.lexsort((my[j]%ny,mx[i]%nx))
    i,j=i[sort],j[sort]
    return mx[i],my[j],u[i,j],v[i,j]


def _port_projector(x,y,px,py,m,n,direction):
    """Keep only the propagating Fourier coefficients needed at a port."""
    nx,ny=len(x),len(y)
    kx,ky=direction['kx'],direction['ky']
    if len(m)<=16:
        # A few orders need two thin matrices. The origin factor matches the
        # FFT convention, including a monitor not centred on the grid origin.
        phase_x=np.exp(-2j*np.pi*(kx*x[:,None]+(x[0]/px+np.arange(nx)[:,None]/nx)*m))
        phase_y=np.exp(-2j*np.pi*(ky*y[:,None]+(y[0]/py+np.arange(ny)[:,None]/ny)*n))

        def project(field):
            return np.einsum('cxi,xi->ci',field@phase_y,phase_x)/(nx*ny)

        return project
    demodulate=np.exp(-2j*np.pi*(x[:,None]*kx+y*ky))
    origin=np.exp(-2j*np.pi*(m*x[0]/px+n*y[0]/py))/(nx*ny)

    def project(field):
        return np.fft.fft2(field*demodulate)[:,m,n]*origin

    return project


def amplitudes(x,y,px,py,f,direction,polarization,blank,sample,*,offset=(0.,0.,0.),
               reference_carrier=None):
    """Complex s/p components at two monitor planes, referred to the empty cell."""
    m,n,u,v = channels(len(x),len(y),px,py,f,direction)
    transverse = np.hypot(u,v)
    cosine = np.sqrt(1.-transverse**2)
    phi0 = math.radians(direction['phi'])
    phi = np.where(transverse>1.e-13,np.arctan2(v,u),phi0)
    s = np.stack((-np.sin(phi),np.cos(phi),np.zeros_like(phi)))
    p = np.stack((cosine*np.cos(phi),cosine*np.sin(phi),transverse))
    project=_port_projector(x,y,px,py,m,n,direction)
    inc = np.flatnonzero((m==0)&(n==0))[0]
    incident_basis = s[:,inc] if polarization=='s' else p[:,inc]*[1.,1.,-1.]
    reflected=project(sample[0])
    if reference_carrier is None:
        incident=project(blank[0])
        reflected-=incident
        zero_mode=_port_projector(x,y,px,py,m[inc:inc+1],n[inc:inc+1],direction)
        input_vectors=(incident[:,inc],zero_mode(blank[1])[:,0])
    else:
        reflected[:,inc]-=reference_carrier[0]
        input_vectors=reference_carrier
    input_amplitudes = [incident_basis@field for field in input_vectors]
    if min(map(abs,input_amplitudes))<1.e-12:
        raise ValueError('Нулевой опорный сигнал на экране Флоке.')
    factor = np.sqrt(cosine/cosine[inc])
    complex_data = []
    for modes,dz,reference in zip((reflected,project(sample[1])),(1.,-1.),input_amplitudes):
        ss = (s*modes).sum(axis=0)*factor/reference
        pp = (p*np.array([[1.],[1.],[dz]])*modes).sum(axis=0)*factor/reference
        complex_data.append((ss,pp))
    (rs,rp),(ts,tp) = complex_data
    xshift,yshift,zshift=offset
    if any(offset):
        lateral=m*xshift/px+n*yshift/py
        reflection=np.exp(2j*np.pi*(lateral-f*(cosine[inc]+cosine)*zshift))
        transmission=np.exp(2j*np.pi*(lateral-f*(cosine[inc]-cosine)*zshift))
        rs,rp,ts,tp=rs*reflection,rp*reflection,ts*transmission,tp*transmission
    return order_rows(m,n,transverse,phi,rs,rp,ts,tp),abs(input_amplitudes[0])


def order_rows(m,n,transverse,phi,rs,rp,ts,tp):
    r,t = abs(rs)**2+abs(rp)**2,abs(ts)**2+abs(tp)**2
    rows = np.column_stack((m,n,np.rad2deg(np.arcsin(transverse)),np.rad2deg(phi),r,t,
                            rs.real,rs.imag,rp.real,rp.imag,ts.real,ts.imag,tp.real,tp.imag))
    if not np.isfinite(rows).all():
        raise ArithmeticError('Комплексный спектр Флоке не является конечным.')
    return [[int(row[0]),int(row[1]),*row[2:].tolist()] for row in rows]


def power_balance(orders,flux):
    r = math.fsum(order[4] for order in orders)
    t = math.fsum(order[5] for order in orders)
    return dict(order_r=r,order_t=t,order_a=1-r-t,delta_r=r-flux['R'],delta_t=t-flux['T'])


def origin_offsets(study, baseline):
    """Evaluate the same periodic scene at the selected Yee registrations."""
    axis = study.get('yee_origin_axis','')
    if axis == '':
        return (baseline,)
    if axis not in ('x','y','z') or study.get('kind') != 'floquet':
        raise ValueError('Укажите ось X, Y или Z для проверки сетки Флоке.')
    index = 'xyz'.index(axis)
    if abs(baseline[index]) > .5-ORIGIN_DELTA:
        raise ValueError('Для проверки сетки исходный сдвиг вдоль выбранной оси должен быть от −0,25 до +0,25.')
    return tuple(tuple(value+delta if i==index else value for i,value in enumerate(baseline))
                 for delta in (0,-ORIGIN_DELTA,ORIGIN_DELTA))


def origin_sensitivity(flux, orders, shifted):
    """Compare complex orders after each result is referred to the same scene."""
    reference = np.asarray(orders,float)
    variants = []
    for row, modes in shifted:
        indexed = {tuple(o[:2]):o for o in modes}
        if len(indexed) != len(reference) or any(tuple(o[:2]) not in indexed for o in orders):
            raise ValueError('Порядки распространения не совпадают после сдвига структуры.')
        values = np.asarray([indexed[tuple(o[:2])][6:14] for o in orders],float)
        delta = (values-reference[:,6:14]).reshape(-1,4,2)
        variants.append(dict(power=[row[k] for k in ('R','T','A')],
                             delta=delta.reshape(-1,8).tolist()))
    values = np.asarray([v['delta'] for v in variants]).reshape(len(variants),-1,4,2)
    departures = np.linalg.norm(values,axis=-1)
    worst = np.unravel_index(departures.argmax(),departures.shape)
    span = max(flux['A'],*(v['power'][2] for v in variants))-min(flux['A'],*(v['power'][2] for v in variants))
    return dict(variants=variants, a_span=span,
                worst_order=orders[worst[1]][:2], worst_channel=('Rs','Rp','Ts','Tp')[worst[2]],
                worst_shift=int(worst[0]), max_delta=float(departures[worst]))


def shift_vacuum_ports(orders,direction,px,py,wavelength,step,courant,reflection_nm,transmission_nm):
    """Translate reflected and transmitted coefficients outward on a vacuum Yee lattice."""
    dx=direction['kx']/1000
    dy=direction['ky']/1000
    frequency_term=(math.sin(math.pi*courant*step/wavelength)/courant)**2

    def kz(m,n):
        ax=math.sin(math.pi*step*(dx+m/px))
        ay=math.sin(math.pi*step*(dy+n/py))
        z=frequency_term-ax*ax-ay*ay
        if not 0.<=z<=1.:
            raise ValueError('Порядок не является распространяющимся на сетке Йи.')
        return 2*math.asin(math.sqrt(z))/step

    incident=kz(0,0)
    result=[]
    for row in orders:
        outgoing=kz(*row[:2])
        r=np.exp(1j*(outgoing+incident)*reflection_nm)
        t=np.exp(1j*(outgoing-incident)*transmission_nm)
        shifted=row[:6]
        for index,factor in zip((6,8,10,12),(r,r,t,t)):
            value=complex(*row[index:index+2])*factor
            shifted.extend((float(value.real),float(value.imag)))
        result.append(shifted)
    return result
