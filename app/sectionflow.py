"""Independent sectional momentum on the gas octree. Extensive SI quantities."""
import numpy as np
from scipy.constants import e,k
from scipy.sparse import csr_matrix
from grid_ops import gather
from nanoflow import divide


def relax(m,p,mg,u,drag_dt):
    """Implicit multi-species Stokes solve, eliminated through the gas velocity."""
    w = divide(drag_dt,m+drag_dt)*(mg[:,None]>0)
    v = divide(p,m[:,:,None])
    slip = v-u[:,None,:]
    weight = m*w
    du = divide(np.einsum('ij,ijk->ik',weight,slip),(mg+weight.sum(axis=1))[:,None])
    delta = weight[:,:,None]*(slip-du[:,None,:])
    heat = .5*mg*(du*du).sum(axis=1)
    heat += np.sum(weight*(1-.5*w)*np.sum((slip-du[:,None,:])**2,axis=2),axis=1)
    return p-delta,delta.sum(axis=1),heat


def exchange(cloud,gas,velocity,field,magnetic,dt,mu,temp):
    bins = cloud.pop
    m,n,q = bins.data.transpose(2,0,1)
    mg = gas.area*gas.mass
    radius = np.cbrt(3*divide(m,n)/(4*np.pi*cloud.rho))
    drag = 6*np.pi*mu*radius
    b = magnetic.copy()
    b[:,2] += cloud.opt['Bz']
    kick = .5*dt*q[:,:,None]*field[:,None,:]
    minus = bins.momentum+kick
    t = .5*dt*divide(q,m)[:,:,None]*b[:,None,:]
    prime = minus+np.cross(minus,t)
    rotated = minus+np.cross(prime,2*t/(1+(t*t).sum(axis=2,keepdims=True)))
    p = rotated+kick
    reaction = np.zeros_like(velocity)
    if bins.s.get('em'):
        # Mobile plasma charge compensates dust up to the available free charge.
        induced = field-[cloud.opt['Ex'],cloud.opt['Ey'],cloud.opt['Ez']]
        compensation = np.clip(-q.sum(axis=1),-e*gas.ne*gas.grid.volume,e*gas.ne*gas.grid.volume)
        reaction = dt*compensation[:,None]*(induced+np.cross(velocity,magnetic))
        bins.peak_B = max(bins.peak_B,float(np.linalg.norm(magnetic,axis=1).max()))
    u = velocity+divide(reaction,mg[:,None])
    bins.momentum,impulse,heat = relax(m,p,mg,u,drag*n*dt)
    diffusion = divide(k*temp[:,None]*np.ones_like(n),drag)
    return impulse+reaction,heat,diffusion,np.linalg.norm(impulse,axis=1).sum()


def wall_velocity(speed,diffusion,distance):
    """Film resistance in series with diffusion through half a leaf."""
    return divide(speed*diffusion,diffusion+speed*distance)


def fitted_wall(speed,diffusion,distance,outward):
    """Robin capture plus advective outflow for a steady half-cell profile."""
    distance = np.broadcast_to(distance,diffusion.shape)
    pe = divide(outward*distance,diffusion)
    resistance = divide(-np.expm1(-pe),outward)
    resistance = np.where(outward>0,resistance,divide(distance,diffusion))
    return outward+np.where(diffusion>0,speed*np.exp(-pe)/(1+speed*resistance),0.)


def transport(cloud,g,dt,diffusion):
    """One sparse block-diagonal gather for all diameters and six inventories."""
    bins = cloud.pop
    n,b,_ = bins.data.shape
    v = divide(bins.momentum,bins.data[:,:,:1])
    inside = ~g.open
    i,j,d = g.a,np.maximum(g.b,0),g.axis
    l,r = v[i,:,d],v[j,:,d]
    width = np.asarray(g.width)
    diff = (diffusion[i]+diffusion[j])/(width[d,i]+width[d,j])[:,None]
    speed = .5*(l+r)
    wall = np.maximum(0.,g.sign[:,None]*l)
    speed_wall = cloud.aero['deposit']
    if bins.s.get('wall_fitted'):
        wall[g.wall] = fitted_wall(speed_wall,diffusion[i[g.wall]],.5*g.length[i[g.wall],None],wall[g.wall])
        speed_wall = 0.
    elif bins.s.get('wall_diffusion'):
        speed_wall = wall_velocity(speed_wall,diffusion[i[g.wall]],.5*g.length[i[g.wall],None])
    wall[g.wall] += speed_wall
    out = np.where(inside[:,None],np.maximum(0.,speed)+diff,wall)
    rev = (np.maximum(0.,-speed)+diff)[inside]
    src = np.r_[g.a,g.b[inside]]
    dst = np.r_[g.b,g.a[inside]]
    dst[dst<0] = n+g.nr
    dst[np.flatnonzero(g.wall)] = n+g.parent[g.a[g.wall]]
    area = np.r_[g.face_area,g.face_area[inside]]
    f = np.vstack((out,rev))*(dt*area/g.volume[src])[:,None]
    total = np.zeros((n,b))
    np.add.at(total,src,f)
    cloud.limited += int(np.any((total>.5)&(bins.data[:,:,0]>0)))
    steps = 1
    if bins.s.get('wall_fitted'):
        fastest = np.max(total,where=bins.data[:,:,0]>0,initial=0.)
        steps = min(32,max(1,int(np.ceil(fastest/.25))))
        total /= steps
        f /= steps
    weights = f*divide(-np.expm1(-total),total)[src]
    row = np.arange(n*b)
    col = np.arange(b)
    mat = csr_matrix((np.r_[np.exp(-total.ravel()),weights.ravel()],
                     (np.r_[row,(dst[:,None]*b+col).ravel()],np.r_[row,(src[:,None]*b+col).ravel()])),
                     shape=((n+g.nr+1)*b,n*b))
    values = np.concatenate((bins.data,bins.momentum),axis=2)
    moved = gather(mat,values.reshape(-1,6),cloud.gpu).reshape(-1,b,6)
    for substep in range(1,steps):
        if substep%8==0 and cloud.progress:
            cloud.progress()
        other = gather(mat,moved[:n].reshape(-1,6),cloud.gpu).reshape(-1,b,6)
        other[n:] += moved[n:]
        moved = other
    bins.data,bins.momentum = moved[:n,:,:3].copy(),moved[:n,:,3:].copy()
    bins.deposit += moved[n:-1,:,:3]
    cloud.mom = bins.data.sum(axis=1)
    cloud.dust = bins.momentum.sum(axis=1)
    cloud.out += moved[-1,:,0].sum()
    cloud.surface = bins.deposit.sum(axis=1)
