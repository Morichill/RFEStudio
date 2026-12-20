"""Nonrelativistic NGP electrons on a gas octree. SI, stationary positive background."""
import numpy as np
from scipy.constants import c,e,m_e,k


def boris(v,E,B,h):
    a = -.5*h*e/m_e
    u = v+a*E
    t = a*B
    s = 2*t/(1+(t*t).sum(axis=1,keepdims=True))
    return u+np.cross(u+np.cross(u,t),s)+a*E


def locate(g,x):
    i = np.minimum((x/g.spacing*g.factor).astype(int),np.array(g.ids.shape[::-1])-1)
    return g.ids[tuple(i[:,::-1].T)]


class Electrons:
    def __init__(self,g,ne,temperature,ppc,seed=271828):
        rng = np.random.default_rng(seed)
        cell = np.repeat(np.flatnonzero(ne>0),ppc)
        self.w = ne[cell]*g.volume[cell]/ppc
        leaves = g.cells[cell]
        self.x = (leaves[:,:3]+leaves[:,3:]*rng.random((len(cell),3)))*g.spacing/g.factor
        self.ions = self.x.copy()
        v = rng.normal(size=(len(cell)//ppc,ppc//2,3))
        self.v = np.concatenate((v,-v),axis=1).reshape(-1,3)*np.sqrt(k*temperature[cell,None]/m_e)
        self.error = 0.
        self.crossings = 0
        self.active = np.ones(len(cell),bool)
        self.rebin(g)

    def rebin(self,g):
        self.cell = locate(g,self.x)
        self.background = np.bincount(locate(g,self.ions),self.w,minlength=g.n)
        self.charge = e*(self.background-np.bincount(self.cell,self.w*self.active,minlength=g.n))
        self.flux = np.zeros(len(g.a))
        self.lookup = {}
        for f,(i,j,d,s) in enumerate(zip(g.a,g.b,g.axis,g.sign)):
            self.lookup[i,j,d,s] = (f,1)
            if j>=0:
                self.lookup[j,i,d,-1] = (f,-1)

    def kinetic(self):
        return .5*m_e*((self.v*self.v).sum(axis=1)@(self.w*self.active))

    def push(self,g,E,B,h):
        # The wave CFL and speed bound allow at most one crossing per swept axis.
        ids = np.flatnonzero(self.active)
        cell = self.cell[ids].copy()
        v = boris(self.v[ids],E[cell],B[cell],h)
        if np.any(np.linalg.norm(v,axis=1)>.3*c):
            raise ValueError('PIC: скорость превышает 0,3c. Уменьшите температуру или поле.')
        self.v[ids] = v
        self.flux.fill(0.)
        J = np.zeros((g.n,3))
        size = g.spacing*np.array(g.shape[::-1])
        for d in range(3):
            dx = h*self.v[ids,d]
            start = self.x[ids,d]
            end = start+dx
            outside = (end<0)|(end>=size[d])
            self.x[ids,d] = np.clip(end,0.,np.nextafter(size[d],0.))
            nxt = locate(g,self.x[ids])
            nxt[outside] = -1
            crossing = np.flatnonzero(nxt!=cell)
            part = np.ones(len(ids))
            for p in crossing:
                sign = 1 if dx[p]>0 else -1
                face,orientation = self.lookup[cell[p],nxt[p],d,sign]
                self.flux[face] -= orientation*e*self.w[ids[p]]/h
                leaf = g.cells[cell[p]]
                wall = (leaf[d]+(leaf[3] if sign>0 else 0))*g.spacing[d]/g.factor
                part[p] = np.clip((wall-start[p])/dx[p],0.,1.)
            self.crossings += len(crossing)
            value = -e*self.w[ids]*self.v[ids,d]
            J[:,d] = np.bincount(cell,part*value,minlength=g.n)
            keep = ~outside
            J[:,d] += np.bincount(nxt[keep],((1-part)*value)[keep],minlength=g.n)
            self.active[ids[outside]] = False
            ids,cell = ids[keep],nxt[keep]
        self.cell[ids] = cell
        delta = h*(g.incidence@(self.flux/g.face_area))
        actual = e*(self.background-np.bincount(cell,self.w[ids],minlength=g.n))
        self.error = max(self.error,float(np.abs(actual-self.charge-delta).sum()/(e*self.w.sum())))
        self.charge = actual
        return J/g.volume[:,None]
