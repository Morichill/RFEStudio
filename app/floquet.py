"""Power-normalized plane-wave orders on a rectangular periodic cell in air."""
import math

import numpy as np

MAX_RUNS = 128
MAX_ORDERS = 24_000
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


def amplitudes(x,y,px,py,f,direction,polarization,blank,sample,*,offset=(0.,0.,0.)):
    """Complex s/p components at two monitor planes, referred to the empty cell."""
    m,n,u,v = channels(len(x),len(y),px,py,f,direction)
    transverse = np.hypot(u,v)
    cosine = np.sqrt(1.-transverse**2)
    phi0 = math.radians(direction['phi'])
    phi = np.where(transverse>1.e-13,np.arctan2(v,u),phi0)
    s = np.stack((-np.sin(phi),np.cos(phi),np.zeros_like(phi)))
    p = np.stack((cosine*np.cos(phi),cosine*np.sin(phi),transverse))
    demodulate = np.exp(-2j*np.pi*(x[:,None]*direction['kx']+y*direction['ky']))
    shift = np.exp(-2j*np.pi*(m*x[0]/px+n*y[0]/py))

    def coefficients(field):
        return np.fft.fft2(field*demodulate)/(len(x)*len(y))

    inc = np.flatnonzero((m==0)&(n==0))[0]
    incident_basis = s[:,inc] if polarization=='s' else p[:,inc]*[1.,1.,-1.]
    input_amplitudes = [incident_basis@coefficients(field)[:,0,0] for field in blank]
    if min(map(abs,input_amplitudes))<1.e-12:
        raise ValueError('Нулевой опорный сигнал на экране Флоке.')
    factor = np.sqrt(cosine/cosine[inc])
    complex_data = []
    for field,dz,reference in zip((sample[0]-blank[0],sample[1]),(1.,-1.),input_amplitudes):
        modes = coefficients(field)[:,m,n]*shift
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
