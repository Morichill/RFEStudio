"""One local 2:1 octree level, shared subfaces and conservative gas inventories."""
import numpy as np
from scipy.sparse import csr_matrix

from plume import ratio, drude


def reduce_cells(values, index, count):
    return np.bincount(index, weights=values, minlength=count)


class Octree:
    def __init__(self, shape, spacing, cfg, interval):
        self.shape = shape
        self.spacing = np.array(spacing)
        self.area = spacing[0]*spacing[1]
        self.parents = int(np.prod(shape))
        self.limit, self.threshold = cfg['parents'], cfg['threshold']
        self.interval, self.attempts = interval, 0
        self.history = []
        self.build(np.zeros(self.parents, bool))

    def build(self, split):
        self.split = split
        counts = np.where(split, 8, 1)
        self.parent = np.repeat(np.arange(self.parents), counts)
        self.n = len(self.parent)
        self.scale = np.where(split[self.parent], .5, 1.)
        self.weight = self.scale**2
        self.length = self.spacing[2]*self.scale
        self.volume = self.area*self.weight*self.length
        first = counts.cumsum()-counts
        # Only connectivity uses half-step voxels. Fields live on leaves.
        offsets = np.arange(8).reshape(2, 2, 2)
        ids = (first[:, None, None, None]+split[:, None, None, None]*offsets)
        self.ids = ids.reshape(*self.shape, 2, 2, 2).transpose(0, 3, 1, 4, 2, 5).reshape(
            tuple(2*s for s in self.shape))
        self.bottom = np.unique(self.ids[0])
        self.ray = self.parent[self.bottom]
        self.nr = self.shape[1]*self.shape[2]
        self.width = [d*self.scale for d in self.spacing]
        self.faces()

    def faces(self):
        # A face is oriented from left to right, or out of the domain.
        blocks = []
        for axis, d in enumerate(self.spacing):
            s = np.moveaxis(self.ids, 2-axis, 0)
            a, b = s[:-1].ravel(), s[1:].ravel()
            mask = a != b
            key, copies = np.unique(a[mask]*self.n+b[mask], return_counts=True)
            area = copies*self.area*self.spacing[2]/(4*d)
            blocks.append(np.column_stack((key//self.n, key%self.n, np.full_like(key, axis),
                                           np.ones_like(key), area)))
            for sign, layer in ((-1, s[0]), (1, s[-1])):
                idx = np.unique(layer)
                blocks.append(np.column_stack((idx, np.full_like(idx, -1), np.full_like(idx, axis),
                                               np.full_like(idx, sign), self.volume[idx]/self.width[axis][idx])))
        self.links = np.vstack(blocks)
        self.a, self.b, self.axis, self.sign = self.links[:, :4].astype(int).T
        self.face_area = self.links[:, 4]
        inside = self.b >= 0
        self.open = ~inside
        self.wall = self.open & (self.axis == 2) & (self.sign < 0)
        index = np.arange(len(self.a))
        self.incidence = csr_matrix((np.r_[-self.face_area, self.face_area[inside]],
                                    (np.r_[self.a, self.b[inside]], np.r_[index, index[inside]])),
                                    shape=(self.n, len(index)))

    def surface(self, values, reverse=False):
        if not reverse:
            return values[self.ray]
        return reduce_cells(values*self.weight[self.bottom], self.ray, self.nr)

    def adapt(self, gas):
        if not self.limit or not gas.mass.any():
            return
        self.attempts += 1
        if (self.attempts-1) % self.interval:
            return
        score = np.zeros(self.parents)
        connected = ~self.open
        a, b = self.a[connected], self.b[connected]
        for field in (gas.mass/self.length, gas.pressure):
            jump = abs(field[a]-field[b])/max(field.max(), 1e-99)
            np.maximum.at(score, self.parent[a], jump)
            np.maximum.at(score, self.parent[b], jump)
        order = np.argsort(-score, kind='stable')[:self.limit]
        flags = np.zeros_like(self.split)
        flags[order] = score[order] >= self.threshold
        if not np.array_equal(flags, self.split):
            self.remap(gas, flags)
            self.history.append([self.attempts, *[float(w.min()*1e6) for w in self.width],
                                 int(flags.sum()), self.n])

    def remap(self, gas, split):
        old = self.ids.ravel()
        names = ('absorbed', 'reflected', 'injected', 'escaped', 'radiation')
        state = np.column_stack((gas.pop, gas.momentum, gas.ee, gas.eh+.5*gas.mass*gas.speed**2,
                                 *(getattr(gas, key) for key in names)))/self.length[:, None]
        self.build(split)
        new = self.ids.ravel()
        weights = self.length[new]/np.bincount(new)[new]
        remap = csr_matrix((weights, (new, old)), shape=(self.n, len(state)))
        u = remap @ state
        gas.length, gas.area = self.length, self.weight*self.area
        gas.pop, gas.momentum = u[:, :4].copy(), u[:, 4:7].copy()
        gas.mass = gas.pop.sum(axis=1)*gas.atom
        gas.speed = ratio(np.linalg.norm(gas.momentum, axis=1), gas.mass)
        gas.ee = u[:, 7].copy()
        gas.eh = np.maximum(0., u[:, 8]-.5*gas.mass*gas.speed**2)
        for key, column in zip(names, u[:, 9:].T):
            setattr(gas, key, column.copy())
        gas.pending, gas.light_e = np.zeros((2, self.n))
        peaks = np.zeros((6, self.n))
        np.maximum.at(peaks.T, new, np.vstack((gas.peaks, gas.max_z)).T[old])
        gas.peaks, gas.max_z = peaks[:5], peaks[5]
        gas.state()

    def optics(self, gas, incident, dt):
        # Four pencil beams per base ray. Coarse cells span two half-depths.
        collision = gas.cfg['collision_Hz']
        r, alpha = drude(gas.ne, gas.omega, collision)
        tau = alpha*gas.length+gas.mass*(1-gas.x)*gas.cfg['opacity']
        ids = self.ids[::-1]
        light = incident.reshape(self.shape[1:]).repeat(2, 0).repeat(2, 1)
        reflected = light*r[ids].max(axis=0)
        light -= reflected
        gas.reflected += dt*reduce_cells(reflected.ravel(), ids[0].ravel(), self.n)/4/self.weight
        absorbed = np.zeros(self.n)
        loss = -np.expm1(-tau/(2*self.scale))
        for layer in ids:
            q = light*loss[layer]
            absorbed += reduce_cells(q.ravel(), layer.ravel(), self.n)
            light -= q
        gas.pending = dt*absorbed/4/self.weight
        gas.light_e = gas.pending*ratio(alpha*gas.length, tau)
        gas.absorbed += gas.pending
        return light.reshape(self.shape[1], 2, self.shape[2], 2).mean(axis=(1, 3)).ravel(), None

    def transport(self, u, v, pressure, sound, dt, gpu):
        density = u/self.length[:, None]
        if gpu:
            flux = gpu.run('subfaces', len(self.a), [self.n], [density, self.links[:, :4]],
                           10*len(self.a)).reshape(-1, 10)
        else:
            p = pressure/self.length
            def physical(index):
                speed = v[index, self.axis]
                flow = density[index]*speed[:, None]
                flow[np.arange(len(index)), 4+self.axis] += p[index]
                flow[:, 7] += p[index]*speed
                return flow, abs(speed)+sound[index]
            a, b = self.a, self.b
            fa, sa = physical(a)
            fb, sb = physical(b)
            fb[self.open], sb[self.open] = 0., 0.
            jump = density[b].copy()
            jump[self.open] = 0.
            flux = .5*((fa+fb)*self.sign[:, None]-np.maximum(sa, sb)[:, None]*(jump-density[a]))
            wall = self.wall
            flux[wall] = 0.
            flux[wall, 6] = sa[wall]*density[a[wall], 6]-fa[wall, 6]
        delta = self.incidence @ flux
        escaped = np.sum(flux[self.open]*self.face_area[self.open, None], axis=0)*dt/self.area
        return u+delta*(dt/self.area/self.weight[:, None]), escaped

    def result(self):
        edges = [(np.arange(n+1)-(n/2 if j < 2 else 0))*self.spacing[j]*5e5
                 for j, n in enumerate(self.ids.shape[::-1])]
        return dict(edges_um=[x.tolist() for x in edges], history=self.history, interval=self.interval,
                    amr=dict(split=np.flatnonzero(self.split).tolist(), leaves=self.n,
                             parents=self.parents, threshold=self.threshold, limit=self.limit))
