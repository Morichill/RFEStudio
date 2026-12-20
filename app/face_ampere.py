"""Stokes/adjoint Maxwell pair. Face-normal electric field and cell-centred cB."""
import numpy as np
from scipy.constants import c,epsilon_0
from scipy.sparse import csr_matrix,diags


def circulation(g):
    # A hanging edge is always integrated as the same oriented fine segments.
    small = np.where(g.cells[g.a,3]<=g.cells[g.b,3],g.a,g.b)
    small[g.open] = g.a[g.open]
    origin = g.cells[small,:3].copy()
    width = g.cells[small,3]
    idx = np.arange(len(g.a))
    origin[idx,g.axis] = g.cells[g.a,g.axis]+(g.sign>0)*g.cells[g.a,3]
    dims = np.array(g.ids.shape[::-1])
    parts = []
    for turn in (0,1):
        u,v = (g.axis+1+turn)%3,(g.axis+2-turn)%3
        for side in (0,1):
            for t in range(g.factor):
                f = idx[width>t]
                if not len(f):
                    continue
                r = np.arange(len(f))
                pos = origin[f].copy()
                pos[r,u[f]] += t
                pos[r,v[f]] += side*width[f]
                value = (1-2*turn)*(1-2*side)*g.sign[f]*g.spacing[u[f]]/(4*g.factor)
                for corner in range(4):
                    q = pos.copy()
                    q[r,g.axis[f]] -= corner&1
                    q[r,v[f]] -= corner>>1
                    q = np.clip(q,0,dims-1)
                    parts.append((f,3*g.ids[tuple(q[:,::-1].T)]+u[f],value))
    i,j,x = [np.concatenate(a) for a in zip(*parts)]
    return csr_matrix((x,(i,j)),shape=(len(g.a),3*g.n))


class Stokes:
    def __init__(self,w,extra=None):
        g = self.g = w.g
        a,b = g.a,g.b
        normal = w.u.sum(axis=1)[:,:3]
        E = g.sign*.5*(normal[a,g.axis]+normal[np.where(g.open,a,b),g.axis])
        distance = .5*(g.cells[a,3]+np.where(g.open,0,g.cells[b,3]))*g.spacing[g.axis]/g.factor
        self.external = np.zeros(g.n) if extra is None else extra
        # Minimum electric-energy correction after loading or a change of topology.
        rhs = -(w.pic.charge+self.external)/epsilon_0
        if hasattr(getattr(g,'_incidence',None),'card'):
            from amr_device import project
            project(g,rhs,distance,E)
        elif np.any(rhs := rhs-g.incidence@E):
            from scipy.sparse.linalg import spsolve
            lift = diags(1/(g.face_area*distance))@g.incidence.T
            M = (g.incidence@lift).tocsr()
            gpu = w.pic.gpu
            potential = spsolve(M,rhs) if gpu is None else gpu.poisson(M,rhs[:,None])[:,0]
            E += lift@potential
        self.faces = np.ascontiguousarray(np.column_stack((g.links,distance,E,np.zeros((len(a),4)))))
        self.layers = bool(w.opt.get('pml'))
        if self.layers:
            # Split normal E by transverse derivative. The initial correction
            # is shared, preserving the sum even after a mesh change.
            d = (g.axis+2)%3
            j = np.where(g.open,a,b)
            split = .5*g.sign*(w.u[a,d,g.axis]+w.u[j,d,g.axis])
            split += .5*(E-.5*g.sign*(normal[a,g.axis]+normal[j,g.axis]))
            sigma = .5*(w.faces.sigma[a]+w.faces.sigma[j])
            idx = np.arange(len(a))
            self.faces = np.column_stack((self.faces,split,sigma[idx,d],sigma[idx,(g.axis+1)%3],np.zeros(len(a))))
        self.flux_charge = self.electric_J = None
        self.op = None
        self.reconstruct(w)

    def energy(self,w):
        x = self.faces
        if self.electric_J is not None:
            return self.electric_J+.5*epsilon_0*(w.vol@(w.u.sum(axis=1)[:,3:]**2).sum(axis=1))
        return .5*epsilon_0*((x[:,4]*x[:,5])@(x[:,6]**2)+w.vol@(w.u.sum(axis=1)[:,3:]**2).sum(axis=1))

    def reconstruct(self,w):
        from leaf_wave import SPLIT
        g = self.g
        E = np.zeros((g.n,3))
        vals = .5*g.face_area*g.sign*self.faces[:,6]
        np.add.at(E,(g.a,g.axis),vals)
        use = ~g.open
        np.add.at(E,(g.b[use],g.axis[use]),vals[use])
        E *= np.array(g.width).T/g.volume[:,None]
        w.u[:,:,:3] = E[:,None,:]*SPLIT[:,:3]

    def rho(self):
        g = self.g
        if self.flux_charge is not None:
            return (self.flux_charge-self.external)/g.volume
        return (-epsilon_0*(g.incidence@self.faces[:,6])-self.external)/g.volume

    def step(self,w,external,h):
        g,p = self.g,w.pic
        if self.op is None:
            self.op = circulation(g)
            if self.layers:
                mat = self.op.tocoo()
                axis = 3-g.axis[mat.row]-mat.col%3
                self.split = []
                for d in range(3):
                    use = axis==d
                    self.split.append(csr_matrix((mat.data[use],(mat.row[use],mat.col[use])),shape=mat.shape))
        old = self.energy(w)
        E,L = self.faces[:,6],self.faces[:,5]
        B = w.u.sum(axis=1)[:,3:]
        if self.layers:
            for d,op in enumerate(self.split):
                w.u[:,d,3:] -= h*c*(op.T@(L*E)).reshape(-1,3)/g.volume[:,None]
            before = self.energy(w)
            w.u[:,:,3:] *= np.exp(-h*w.faces.sigma)[:,:,None]
            w.pml_J += before-self.energy(w)
            B = w.u.sum(axis=1)[:,3:]
            first = self.faces[:,11]
            change = np.array([h*c*(op@B.ravel())/g.face_area for op in self.split])
            pred = E+change.sum(axis=0)
            first += change[(g.axis+2)%3,np.arange(len(g.a))]
            decay = np.exp(-h*self.faces[:,12:14])
            E[:] = first*decay[:,0]+(pred-first)*decay[:,1]
            first *= decay[:,0]
            self.external += epsilon_0*(g.incidence@(pred-E))
            w.pml_J += .5*epsilon_0*((g.face_area*L)@(pred**2-E**2))
        else:
            B -= h*c*(self.op.T@(L*E)).reshape(-1,3)/g.volume[:,None]
            w.u[:,:,3:] = 0.
            w.u[:,2,3:] = B
            E += h*c*(self.op@B.ravel())/g.face_area
        vacuum = self.energy(w)
        w.wave_loss += old-vacuum
        ext = g.sign*.5*(external[g.a,g.axis]+external[np.where(g.open,g.a,g.b),g.axis])
        self.external += h*(g.incidence@ext)
        delta = h*(p.current+ext)/epsilon_0
        w.dust_work -= h*((g.face_area*L*ext)@(E-.5*delta))
        if self.layers:
            first -= .5*delta
        E -= delta
        w.work += self.energy(w)-vacuum
        self.reconstruct(w)
        p.before = p.after = np.sqrt(g.volume@((self.rho()-p.charge/g.volume)**2)/g.volume.sum())
