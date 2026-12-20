"""Face-balanced multilevel octrees, shared subfaces and conservative gas inventories."""
import numpy as np
from scipy.sparse import csr_matrix

from plume import ratio, drude


def reduce_cells(values, index, count):
    return np.bincount(index, weights=values, minlength=count)


class Octree:
    def __init__(self, shape, spacing, cfg, interval, gpu=None):
        self.shape = shape
        self.spacing = np.array(spacing)
        self.area = spacing[0]*spacing[1]
        self.parents = int(np.prod(shape))
        self.limit, self.threshold = cfg['parents'], cfg['threshold']
        self.interval, self.attempts = interval, 0
        self.depth = cfg.get('depth', 1)
        self.factor = 2**self.depth
        self.history = []
        if 'amr_csr' in getattr(gpu,'static',{}):
            from amr_device import initial
            initial(self,gpu)
        else:
            self.build(np.zeros(self.parents, bool))

    @property
    def marks(self):
        if self._marks is None:
            self._marks = {(s,z//s*s,y//s*s,x//s*s) for s in (2,4,8) if s<=self.factor
                           for x,y,z,w in self.cells if w<s}
        return self._marks

    @marks.setter
    def marks(self,value):
        self._marks = value

    @property
    def incidence(self):
        if hasattr(self._incidence,'snapshot'):
            self._incidence = self._incidence.snapshot()
        return self._incidence

    @incidence.setter
    def incidence(self,value):
        self._incidence = value

    def build(self, split, gpu=None):
        f = self.factor
        if isinstance(split, set):
            self.marks = split
        else:
            self.marks = {(f, *(int(x)*f for x in np.unravel_index(i, self.shape)))
                          for i in np.flatnonzero(split)}
        self.ids = np.empty(tuple(f*s for s in self.shape), dtype=np.int32)
        paint = gpu is not None and self.ids.size*8 <= gpu.sizes[1]
        leaves = []
        roots = []
        def visit(step, z, y, x):
            if (step, z, y, x) in self.marks:
                half = step//2
                for dz in (0, half):
                    for dy in (0, half):
                        for dx in (0, half):
                            visit(half, z+dz, y+dy, x+dx)
            else:
                if not paint:
                    self.ids[z:z+step, y:y+step, x:x+step] = len(leaves)
                leaves.append((x, y, z, step))
                roots.append(parent)
        if paint:
            stride = 1+(f**3-1)//7
            flags = np.zeros((self.parents,stride))
            for width,z,y,x in self.marks:
                root = np.ravel_multi_index((z//f,y//f,x//f),self.shape)
                step,key = f,0
                while step>width:
                    step //= 2
                    key = key*8+1+4*(z//step%2)+2*(y//step%2)+x//step%2
                flags[root,1+key] = 1.
            count = 1+7*flags[:,1:].sum(axis=1)
            flags[:,0] = count.cumsum()-count
            built = gpu.run('expand_tree',self.parents,[*self.shape[:0:-1],f,stride],
                            [flags],5*int(count.sum())).reshape(-1,5).astype(int)
            self.cells,self.parent = built[:,:4].copy(),built[:,4].copy()
        else:
            for parent, (z, y, x) in enumerate(np.ndindex(self.shape)):
                visit(f, f*z, f*y, f*x)
            self.cells = np.array(leaves)
            self.parent = np.array(roots)
        self.finish(gpu if paint else None)

    def finish(self,gpu,links=None,incidence=None):
        f = self.factor
        paint = gpu is not None
        self.split = np.bincount(self.parent) > 1
        self.n = len(self.cells)
        if paint:
            self.ids[:] = gpu.run('paint_leaves',self.n,list(self.ids.shape[:0:-1]),
                                  [self.cells],self.ids.size).reshape(self.ids.shape)
        self.scale = self.cells[:, 3]/f
        self.weight = self.scale**2
        self.length = self.spacing[2]*self.scale
        self.volume = self.area*self.weight*self.length
        self.bottom = np.flatnonzero(self.cells[:,2]==0)
        self.ray = self.parent[self.bottom]
        self.nr = self.shape[1]*self.shape[2]
        self.width = [d*self.scale for d in self.spacing]
        if links is None:
            self.faces(gpu.leaf_faces(self.n,self.ids.shape) if paint else None)
        else:
            self.install(links,incidence)

    def faces(self,neighbours=None):
        # A face is oriented from left to right, or out of the domain.
        blocks = []
        for axis, d in enumerate(self.spacing):
            s = np.moveaxis(self.ids, 2-axis, 0)
            if neighbours is None:
                a, b = s[:-1].ravel(), s[1:].ravel()
                mask = a != b
                key, copies = np.unique(a[mask].astype(np.int64)*self.n+b[mask], return_counts=True)
            else:
                dst = neighbours[:,axis,:4]
                left,slot = np.nonzero(dst>=0)
                key = left*self.n+dst[left,slot]
                copies = neighbours[left,axis,4+slot]
            area = copies*self.area*self.spacing[2]/(self.factor**2*d)
            blocks.append(np.column_stack((key//self.n, key%self.n, np.full_like(key, axis),
                                           np.ones_like(key), area)))
            for sign, layer in ((-1, s[0]), (1, s[-1])):
                idx = np.unique(layer)
                blocks.append(np.column_stack((idx, np.full_like(idx, -1), np.full_like(idx, axis),
                                               np.full_like(idx, sign), self.volume[idx]/self.width[axis][idx])))
        self.install(np.vstack(blocks))

    def install(self,links,incidence=None):
        self.links = links
        self.a, self.b, self.axis, self.sign = self.links[:, :4].astype(int).T
        self.face_area = self.links[:, 4]
        inside = self.b >= 0
        self.open = ~inside
        self.wall = self.open & (self.axis == 2) & (self.sign < 0)
        if incidence is not None:
            self.incidence = incidence
            return
        index = np.arange(len(self.a))
        self.incidence = csr_matrix((np.r_[-self.face_area, self.face_area[inside]],
                                    (np.r_[self.a, self.b[inside]], np.r_[index, index[inside]])),
                                    shape=(self.n, len(index)))

    def surface(self, values, reverse=False):
        if not reverse:
            return values[self.ray]
        return reduce_cells(values*self.weight[self.bottom], self.ray, self.nr)

    def wave_score(self,gas):
        from scipy.constants import epsilon_0,k,e
        wave = getattr(getattr(gas,'cloud',None),'maxwell',None)
        score = np.zeros(self.n)
        i,j = self.a[~self.open],self.b[~self.open]
        fluids = getattr(getattr(wave,'pic',None),'fluids',None)
        if fluids:
            for q in fluids.q:
                jump = abs(q[i,0]-q[j,0])/np.maximum(q[i,0],q[j,0])
                np.maximum.at(score,i,jump)
                np.maximum.at(score,j,jump)
        if not getattr(wave,'opt',{}).get('field_amr'):
            return score if fluids else None
        values = wave.u.sum(axis=1)
        size = np.linalg.norm(values,axis=1).max()
        if size>0:
            jump = np.linalg.norm(values[i]-values[j],axis=1)/size
            np.maximum.at(score,i,jump)
            np.maximum.at(score,j,jump)
        if wave.pic:
            # Thermal scale is a reference, not a temperature inferred from drift.
            T = wave.opt.get('pic_K',300.)
            density = wave.pic.electrons/self.volume
        else:
            T,density = gas.temp,gas.ne
        ratio = np.max(self.width,axis=0)*e*np.sqrt(density/(epsilon_0*k*np.maximum(T,1.)))
        # Saturate gradually so the densest regions retain priority.
        return np.maximum(score,np.where(ratio>1.,self.threshold+ratio/(1.+ratio),0.))

    def refinement(self, gas, wave_score=None):
        # Mark both sides of each jump at finest-lattice resolution. A requested
        # split requires its ancestors and at least the parent scale across faces.
        size = self.ids.shape
        scores = np.zeros(size) if wave_score is None else wave_score[self.ids]
        fields = (gas.mass/self.length, gas.pressure)
        if gas.gpu and (self.ids.size+2*self.n)*8 <= gas.gpu.sizes[0]:
            norm = np.column_stack([v/max(v.max(),1e-99) for v in fields])
            hydrodynamic = gas.gpu.run('refine_score',self.ids.size,list(size[::-1]),
                                 [self.ids,norm],self.ids.size).reshape(size)
            np.maximum(scores,hydrodynamic,out=scores)
            fields = ()
        for field in fields:
            fine = field[self.ids]/max(field.max(), 1e-99)
            for axis in range(3):
                view = np.moveaxis(scores, axis, 0)
                jump = abs(np.diff(np.moveaxis(fine, axis, 0), axis=0))
                np.maximum(view[:-1], jump, out=view[:-1])
                np.maximum(view[1:], jump, out=view[1:])
        marks = set()
        def require(step, point, trial):
            if step > self.factor:
                return
            start = tuple(int(x)//step*step for x in point)
            node = (step, *start)
            if node in trial or node in marks:
                return
            trial.add(node)
            if step == self.factor:
                return
            require(2*step, start, trial)
            for axis in range(3):
                for shift in (-1, step):
                    neighbour = list(start)
                    neighbour[axis] += shift
                    if 0 <= neighbour[axis] < size[axis]:
                        require(2*step, neighbour, trial)
        # One representative per finest splittable block. Quantize only the
        # ordering of ties so roundoff does not choose different CPU/GPU trees.
        blocks = scores.reshape(size[0]//2, 2, size[1]//2, 2, size[2]//2, 2).max(axis=(1, 3, 5))
        if getattr(self,'stable',False):
            # Retain a previously refined block down to 80% of the entry jump.
            for step,z,y,x in sorted(self.marks,reverse=True):
                if step == 2:
                    blocks[z//2,y//2,x//2] *= 1.25
        candidates = np.flatnonzero(blocks.ravel() >= self.threshold)
        order = np.argsort(-np.round(blocks.ravel()[candidates], 12), kind='stable')
        for flat in candidates[order]:
            point = tuple(2*x for x in np.unravel_index(flat, blocks.shape))
            for level in range(1, self.depth+1):
                trial = set()
                require(2**level, point, trial)
                if len(marks)+len(trial) <= self.limit:
                    marks.update(trial)
                    break
            if len(marks) == self.limit:
                break
        return marks

    def adapt(self, gas, scheduled=False):
        if not self.limit:
            return
        if getattr(self,'idle',False) and not scheduled:
            return
        if not scheduled:
            self.attempts += 1
        if not scheduled and (self.attempts-1) % self.interval:
            return
        if 'amr_cells' in getattr(gas.gpu,'static',{}):
            wave = getattr(getattr(gas,'cloud',None),'maxwell',None)
            if not getattr(wave,'opt',{}).get('field_amr'):
                wave = None
            fluids = getattr(getattr(getattr(getattr(gas,'cloud',None),'maxwell',None),'pic',None),'fluids',None)
            if wave is not None or gas.mass.any() or fluids:
                self.remap(gas,None,wave)
            return
        wave_score = self.wave_score(gas)
        if wave_score is None and not gas.mass.any():
            return
        if self.depth > 1:
            marks = self.refinement(gas,wave_score)
            if marks != self.marks:
                self.remap(gas, marks)
                self.history.append([self.attempts, *[float(w.min()*1e6) for w in self.width],
                                     len(marks), self.n])
            return
        score = np.zeros(self.parents)
        if wave_score is not None:
            np.maximum.at(score,self.parent,wave_score)
        connected = ~self.open
        a, b = self.a[connected], self.b[connected]
        for field in (gas.mass/self.length, gas.pressure):
            jump = abs(field[a]-field[b])/max(field.max(), 1e-99)
            np.maximum.at(score, self.parent[a], jump)
            np.maximum.at(score, self.parent[b], jump)
        if getattr(self,'stable',False):
            score[self.split] *= 1.25
            score = np.round(score,12)
        order = np.argsort(-score, kind='stable')[:self.limit]
        flags = np.zeros_like(self.split)
        flags[order] = score[order] >= self.threshold
        if not np.array_equal(flags, self.split):
            self.remap(gas, flags)
            self.history.append([self.attempts, *[float(w.min()*1e6) for w in self.width],
                                 int(flags.sum()), self.n])

    def remap(self, gas, split, wave=None):
        if split is not None:
            old = self.ids.ravel()
        names = ('absorbed', 'reflected', 'injected', 'escaped', 'radiation')
        electronic = gas.ee+gas.sea() if gas.cold_enabled else gas.ee
        state = np.column_stack((gas.pop, gas.momentum, electronic, gas.eh+.5*gas.mass*gas.speed**2,
                                 *(getattr(gas, key) for key in names)))/self.length[:, None]
        old_volume = self.volume
        if split is None:
            from amr_device import select
            remap = select(self,gas,wave)
            if remap is None:
                return
            self.history.append([self.attempts,*[float(w.min()*1e6) for w in self.width],(self.n-self.parents)//7,self.n])
        else:
            self.build(split,gas.gpu)
            new = self.ids.ravel()
            weights = self.length[new]/np.bincount(new)[new]
            remap = csr_matrix((weights, (new, old)), shape=(self.n, len(state)))
        from grid_ops import gather
        if gas.cr is not None:
            state = np.column_stack((state,gas.cr.values/gas.length[:,None]))
        u = gather(remap,state,gas.gpu)
        if getattr(gas, "cloud", None) is not None:
            gas.cloud.remap(remap, old_volume, self)
        if gas.cr is not None:
            gas.cr.values = u[:,9+len(names):].copy()
        gas.length, gas.area = self.length, self.weight*self.area
        gas.pop, gas.momentum = u[:, :4].copy(), u[:, 4:7].copy()
        gas.mass = gas.pop.sum(axis=1)*gas.atom
        gas.speed = ratio(np.linalg.norm(gas.momentum, axis=1), gas.mass)
        gas.ee = u[:, 7].copy()
        if gas.cold_enabled:
            gas.ee = np.maximum(0., gas.ee-gas.sea())
        gas.eh = np.maximum(0., u[:, 8]-.5*gas.mass*gas.speed**2)
        for key, column in zip(names, u[:, 9:].T):
            setattr(gas, key, column.copy())
        gas.pending, gas.light_e = np.zeros((2, self.n))
        previous = np.vstack((gas.peaks, gas.max_z)).T
        if split is None:
            peaks = remap.apply(previous,True).T
        else:
            peaks = np.zeros((6,self.n))
            np.maximum.at(peaks.T,new,previous[old])
        gas.peaks, gas.max_z = peaks[:5], peaks[5]
        gas.state()

    def optics(self, gas, incident, dt):
        f = self.factor
        collision = gas.cfg['collision_Hz']
        if gas.gpu:
            from scipy.constants import e, epsilon_0, m_e, c
            w = gas.omega
            optics = gas.gpu.run('gas_optics', self.n, [e**2/(epsilon_0*m_e)/(w*w+collision**2),
                                 collision/w, 2*w/c], [np.column_stack((gas.ne, gas.length,
                                 gas.mass*gas.cfg['opacity'], gas.x))], 3*self.n)
            r, electron, tau = optics.reshape(-1, 3).T
        else:
            r, alpha = drude(gas.ne, gas.omega, collision)
            electron = alpha*gas.length
            tau = electron+gas.mass*(1-gas.x)*gas.cfg['opacity']
        resident = getattr(gas.gpu,'amr_owner',lambda:None)() is self.ids
        if not resident:
            ids = self.ids[::-1]
        light = incident.reshape(self.shape[1:]).repeat(f, 0).repeat(f, 1)
        if not gas.gpu:
            reflected = light*r[ids].max(axis=0)
            light -= reflected
        channels = None
        if gas.cr is not None and gas.cr.optical:
            from photo import laser_channels, FAILURE
            channels = laser_channels(gas)
        base = tau
        entering = light
        for _ in range(32):
            light = entering.copy()
            if channels:
                tau = channels.opacity((base/gas.length)[None, :])[0]*gas.length
            if resident:
                from amr_device import rays
                light,absorbed,reflected_cells = rays(self,gas.gpu,light,r,tau)
            elif gas.gpu:
                nr = light.size
                result = gas.gpu.run('gas_rays', nr, [nr, len(ids), self.n],
                                     [light, np.column_stack((r, tau, f*self.scale))], 2*nr+ids.size,
                                     gas.gpu.resident('gas_rays', self.ids, lambda: np.ascontiguousarray(ids)))
                reflected, light = result[:2*nr].reshape(2, nr)
                absorbed = reduce_cells(result[2*nr:], ids.ravel(), self.n)
            else:
                absorbed = np.zeros(self.n)
                loss = -np.expm1(-tau/(f*self.scale))
                for layer in ids:
                    q = light*loss[layer]
                    absorbed += reduce_cells(q.ravel(), layer.ravel(), self.n)
                    light -= q
            raw = dt*absorbed/f**2/self.weight
            if channels:
                fluence = ratio(raw, tau)
                if channels.accept(fluence[None, :]) is None:
                    continue
                gas.pending = fluence*base
            else:
                gas.pending = raw
            if not resident:
                reflected_cells = reduce_cells(reflected.ravel(),ids[0].ravel(),self.n)
            gas.reflected += dt*reflected_cells/f**2/self.weight
            gas.light_e = raw*ratio(electron, tau)
            gas.absorbed += raw
            break
        else:
            raise ArithmeticError(FAILURE)
        return light.reshape(self.shape[1], f, self.shape[2], f).mean(axis=(1, 3)).ravel(), None

    def transport(self, u, v, pressure, sound, dt, gpu):
        density = u/self.length[:, None]
        if gpu and 'amr_csr' in getattr(gpu,'static',{}) and getattr(gpu,'amr_owner',lambda:None)() is self.ids:
            from amr_device import transport
            delta,loss = transport(self,gpu,density)
            return u+delta*(dt/self.area/self.weight[:,None]),loss*dt/self.area
        if gpu:
            faces = gpu.resident('subfaces', self.links,
                                 lambda: np.ascontiguousarray(self.links[:, :4], dtype=np.int32))
            flux = gpu.run('subfaces', len(self.a), [self.n, u.shape[1]], [density],
                           u.shape[1]*len(self.a), faces).reshape(-1, u.shape[1])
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
        edges = [(np.arange(n+1)-(n/2 if j < 2 else 0))*self.spacing[j]*1e6/self.factor
                 for j, n in enumerate(self.ids.shape[::-1])]
        return dict(edges_um=[x.tolist() for x in edges], history=self.history, interval=self.interval,
                    amr=dict(split=np.flatnonzero(self.split).tolist(), leaves=self.n,
                             parents=self.parents, threshold=self.threshold, limit=self.limit,
                             depth=self.depth, divisions=(self.n-self.parents)//7, cells=self.cells.tolist()))
