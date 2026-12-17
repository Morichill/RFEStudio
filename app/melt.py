"""Axisymmetric incompressible finite volumes. z points into the target."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def sides(width):
    """Overlapping faces of adjacent columns, measured from a common base."""
    n = width.shape[1]
    height = np.cumsum(width[:, ::-1], axis=1)
    ends = np.column_stack((height[:-1], height[1:]))
    order = ends.argsort(axis=1)
    h = np.diff(np.take_along_axis(ends, order, axis=1), axis=1, prepend=0.)
    left = (order < n).cumsum(axis=1)-(order < n)
    right = (order >= n).cumsum(axis=1)-(order >= n)
    i, k = np.nonzero((h > 0) & (left < n) & (right < n))
    # Suppress spurious connectivity through roundoff at coincident ends.
    keep = h[i, k] > 32*np.finfo(float).eps*height.max()
    i, k = i[keep], k[keep]
    return i, n-1-left[i, k], n-1-right[i, k], h[i, k]


def radial_heat(width, radii, temp, conductivity, dt, area):
    i, j, k, h = sides(width)
    a, b = conductivity[i, j], conductivity[i+1, k]
    coefficient = 2*a*b/np.where(a+b > 0, a+b, 1.)
    transfer = dt*2*np.pi*radii[i+1]*h*coefficient*(temp[i, j]-temp[i+1, k])/radii[1]
    out = np.zeros_like(temp)
    np.add.at(out, (i, j), -transfer/area[i])
    np.add.at(out, (i+1, k), transfer/area[i+1])
    return out


def divergence(a, b, q, count):
    return np.bincount(a, q, count).astype(float)-np.bincount(b, q, count)


def project(a, b, k, q, surface_k, surface_q, external):
    """Solve for cell pressures with fixed exterior stress and closed walls."""
    n = len(external)
    diagonal = np.bincount(a, k, n)+np.bincount(b, k, n)+surface_k
    graph = coo_matrix((-k, (a, b)), shape=(n, n)).tocsr()
    count, label = connected_components(graph, directed=False)
    # Fix one gauge per completely enclosed pocket, leaving open pools free.
    closed = np.bincount(label, surface_k, count) == 0
    if closed.any():
        anchors = np.unique(label, return_index=True)[1][closed]
        diagonal[anchors] += np.where(diagonal[anchors] > 0, diagonal[anchors], 1.)
    matrix = graph+graph.T
    matrix.setdiag(diagonal)
    rhs = surface_k*external-surface_q-divergence(a, b, q, n)
    p = spsolve(matrix, rhs)
    return p, q+k*(p[a]-p[b]), surface_q+surface_k*(p-external)


class Melt:
    """Cell momentum, face flux projection and moving exposed cells."""
    def __init__(self, cfg, shape, rho, dz, nz, radii, area):
        self.cfg, self.rho, self.dz, self.nz = cfg, rho, dz, nz
        self.r, self.area = radii, area
        self.velocity = np.zeros((2, *shape))
        self.peak, self.pressure = np.zeros((2, *shape))
        self.components = np.zeros_like(self.velocity)
        self.steps, self.residual, self.steep = 0, 0., False
        self.history = []
        self.merges, self.pinned = 0, False

    def advance(self, fields, liquid, temp, load, duration):
        mass = fields[0]
        wet = (liquid >= 1-1e-12) & (mass > 0)
        # A moving boundary may drain an entire cell. Merge small cut cells
        # into the liquid immediately below, or pin a subgrid film at a wall.
        while duration > 0:
            thin = wet & (mass < .1*self.dz*self.rho)
            if thin.any():
                for i, j in zip(*np.nonzero(thin)):
                    if mass[i, j] >= .1*self.dz[j]*self.rho[j]:
                        continue
                    if (j+1) % self.nz != 0 and wet[i, j+1]:
                        a, b = mass[i, j:j+2]
                        self.velocity[:, i, j+1] = (a*self.velocity[:, i, j]+b*self.velocity[:, i, j+1])/(a+b)
                        temp[i, j+1] = (a*temp[i, j]+b*temp[i, j+1])/(a+b)
                        for f in fields:
                            f[i, j+1] += f[i, j]
                            f[i, j] = 0.
                        self.merges += 1
                    else:
                        self.pinned = True
                    wet[i, j] = False
            self.velocity[:, ~wet] = 0.
            if not wet.any():
                return
            duration = self._pool(fields, wet, temp, load, duration)

    def _pool(self, fields, wet, temp, load, duration):
        mass = fields[0]
        i, j = np.nonzero(wet)
        n = len(i)
        ids = np.full(mass.shape, -1)
        ids[i, j] = np.arange(n)
        density = self.rho[j]
        eta, gamma = self.cfg['eta'], self.cfg['gamma']
        dr = self.r[1]
        r = self.r[i]+.5*dr
        area = self.area[i]
        top = np.argmax(mass > 0, axis=1)
        free = top[i] == j
        ts = temp[np.arange(len(top)), top]
        shear = self.cfg['slope']*np.gradient(ts, dr)[i]*free
        # Centered axial faces, with rigid contacts between different materials.
        z1, z2 = ids[:, :-1], ids[:, 1:]
        joint = (z1 >= 0) & (z2 >= 0) & ((np.arange(1, mass.shape[1]) % self.nz) != 0)
        up, down = z1[joint], z2[joint]
        while duration > 0:
            if self.steps >= 24000:
                raise ValueError('Гидродинамике нужно более 24 000 шагов. Уменьшите время или укрупните сетку.')
            width = mass/self.rho
            h = width[i, j]
            volume = h*area
            height = width.sum(axis=1)
            slope = np.diff(height)/dr
            self.steep |= bool(np.max(np.abs(slope)) > 1.)
            curvature = np.diff(self.r*np.r_[0., slope/np.hypot(1., slope), 0.])/(dr*(self.r[1:]-dr/2))
            external = (load-gamma*curvature)[i]*free
            ring, jl, jr, overlap = sides(width)
            left, right = ids[ring, jl], ids[ring+1, jr]
            join = (left >= 0) & (right >= 0) & (jl//self.nz == jr//self.nz)
            left, right = left[join], right[join]
            a, b = np.r_[left, up], np.r_[right, down]
            axis = (np.arange(len(a)) >= len(left)).astype(int)
            face = np.r_[2*np.pi*self.r[ring[join]+1]*overlap[join], area[up]]
            distance = np.r_[np.full(len(left), dr), .5*(h[up]+h[down])]
            conductance = face/distance
            # Missing radial/axial faces are stationary walls (no slip).
            def both(x):
                return np.bincount(a, x, n)+np.bincount(b, x, n)
            wall_r = np.maximum(0., 4*np.pi*r*h-both(face*(axis == 0)))
            wall_z = np.maximum(0., (2.-free)*area-both(face*axis))
            walls = 2*(wall_r/dr+wall_z/h)
            v = self.velocity[:, i, j]
            visc = np.array([divergence(a, b, conductance*(w[b]-w[a]), n) for w in v])
            visc -= walls*v
            visc[0] -= volume*v[0]/r**2
            accel = eta*visc/(density*volume)
            accel[0] += shear/(density*h)
            stable = .4*density*volume/(eta*(walls+both(conductance)+volume/r**2))
            dt = min(duration, float(stable.min()))
            if gamma:
                dt = min(dt, .2*np.sqrt(density.min()*dr**3/gamma))
            # Retry the predictor before committing any inventory changes.
            for _ in range(20):
                pred = v+dt*accel
                q0 = face*.5*(pred[axis, a]+pred[axis, b])
                k = dt*conductance/density[a]
                ks = free*dt*area/(.5*h*density)
                qs = -free.astype(float)*area*pred[1]
                p, q, boundary = project(a, b, k, q0, ks, qs, external)
                courant = float(np.max(dt*both(abs(q))/volume))
                if courant <= .35 and dt > 0 and np.isfinite(p).all():
                    break
                dt *= .25
            else:
                raise ValueError('Не удалось подобрать шаг течения. Проверьте параметры расплава.')
            err = dt*np.max(abs(divergence(a, b, q, n)+boundary)/volume)
            if not np.isfinite(err) or err > 1e-7:
                raise ArithmeticError('Нарушена несжимаемость расплава. Проверьте сетку.')
            self.residual = max(self.residual, float(err))
            # Correct centered velocities with the normal pressure increments.
            correction = q-q0
            pred[0] += (both(correction*(axis == 0))-wall_r*pred[0])/(4*np.pi*r*h)
            pred[1] += (both(correction*axis)-(boundary-qs)-wall_z*pred[1])/(2*area)
            src = np.where(q > 0, a, b)
            dm = dt*q*density[src]
            weight = area*mass[i, j]
            after = weight-divergence(a, b, dm, n)
            # The exposed face moves with the fluid. No inventory crosses it.
            for f in fields[1:]:
                value = area*f[i, j]
                f[i, j] = (value-divergence(a, b, dm*(value/weight)[src], n))/area
            mass[i, j] = after/area
            for d, w in enumerate(pred):
                self.velocity[d, i, j] = (weight*w-divergence(a, b, dm*w[src], n))/after
            speed = np.hypot(*self.velocity)
            faster = speed > self.peak
            self.components[:, faster] = self.velocity[:, faster]
            self.peak = np.maximum(self.peak, speed)
            self.pressure[i, j] = np.maximum(self.pressure[i, j], abs(p))
            duration -= dt
            self.steps += 1
            if np.any(mass[i, j] < .1*self.dz[j]*density):
                break
        return duration

    def sample(self, time):
        self.history.append([time*1e9, float(np.hypot(*self.velocity).max())])

    def results(self, grid, warnings):
        if self.pinned:
            warnings.append('Плёнка тоньше 10 % ячейки у твёрдой границы. Её движение ограничено сеткой.')
        if self.steep:
            warnings.append('На крутом склоне проверьте разрешение свободной поверхности и границ слоёв.')
        grid.update(speed_m_s=self.peak.tolist(), pressure_MPa=(self.pressure*1e-6).tolist(),
                    radial_m_s=self.components[0].tolist(), axial_m_s=self.components[1].tolist())
        return dict(history=self.history, merges=self.merges, pinned=self.pinned, speed_m_s=float(self.peak.max()),
                    pressure_MPa=float(self.pressure.max()*1e-6), divergence=self.residual)
