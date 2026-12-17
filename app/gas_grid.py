"""Tensor-product r-adaptation and conservative cell-average remapping."""
import numpy as np


def overlap(old, new):
    """Map old averages onto new intervals, on the same closed domain."""
    length = np.maximum(0., np.minimum(new[1:, None], old[None, 1:]) -
                        np.maximum(new[:-1, None], old[None, :-1]))
    return length/np.diff(new)[:, None]


def redistribute(edges, monitor):
    integral = np.r_[0., np.cumsum(monitor*np.diff(edges))]
    target = np.interp(np.linspace(0., integral[-1], len(edges)), integral, edges)
    result = edges+.5*(target-edges)
    result[[0, -1]] = edges[[0, -1]]
    return result


class Grid:
    def __init__(self, shape, spacing, strength, interval):
        self.shape = shape
        self.strength, self.interval = strength, interval
        self.initial = [np.arange(n+1)*d for n, d in zip(shape[::-1], spacing)]
        self.edges = self.initial
        self.area = spacing[0]*spacing[1]
        self.attempts = 0
        self.history = []
        self.update()

    def update(self):
        self.width = [np.diff(x) for x in self.edges]
        dx, dy, dz = self.width
        self.face = np.outer(dy, dx).ravel()
        self.weight = np.tile(self.face/self.area, len(dz))
        self.length = np.repeat(dz, len(self.face))
        self.into = [overlap(a, b) for a, b in zip(self.initial[:2], self.edges[:2])]
        self.back = [overlap(b, a) for a, b in zip(self.initial[:2], self.edges[:2])]

    def surface(self, values, reverse=False):
        """Project a surface flux density, optionally with a spectral axis."""
        if not self.history:
            return values
        x, y = self.back if reverse else self.into
        # Small overlap matrices. Contract each axis directly, without
        # dispatching strided/batched products to platform BLAS kernels.
        rows = np.einsum('ij,bjk->bik', y, values.reshape(-1, *self.shape[1:]))
        return np.einsum('bik,jk->bij', rows, x).reshape(values.shape)

    def adapt(self, gas):
        if not self.strength or not gas.mass.any():
            return
        self.attempts += 1
        if (self.attempts-1) % self.interval:
            return
        new = []
        for axis, edge in enumerate(self.edges):
            indicator = np.zeros(len(edge)-1)
            for values in (gas.mass/self.length, gas.pressure):
                value = np.moveaxis(values.reshape(self.shape), 2-axis, 0)
                slope = np.abs(np.diff(value, axis=0)).max(axis=(1, 2))/np.diff(.5*(edge[1:]+edge[:-1]))
                slope /= max(slope.max(), 1e-99)
                indicator = np.maximum(indicator, np.maximum(np.r_[slope, 0.], np.r_[0., slope]))
            new.append(redistribute(edge, 1+self.strength*np.sqrt(indicator)))
        if all(np.max(abs(a-b)) < .015*np.diff(a).min() for a, b in zip(self.edges, new)):
            return
        self.remap(gas, new)
        self.history.append([self.attempts, *[float(w.min()*1e6) for w in self.width]])

    def remap(self, gas, new):
        # Remap total energy before recovering thermal energy. Relative
        # kinetic energy lost by mixing stays in the heavy-particle reservoir.
        ledger = [gas.absorbed, gas.reflected, gas.injected, gas.escaped, gas.radiation]
        u = np.column_stack((gas.pop, gas.momentum, gas.ee, gas.eh+.5*gas.mass*gas.speed**2, *ledger))
        u = (u/self.length[:, None]).reshape(*self.shape, -1)
        for i, (a, b) in enumerate(zip(self.edges, new)):
            axis = 2-i
            moved = np.moveaxis(u, axis, 0)
            u = np.moveaxis(np.einsum('ij,j...->i...', overlap(a, b), moved), 0, axis)
        self.edges = new
        self.update()
        u = u.reshape(len(self.length), -1)*self.length[:, None]
        gas.length = self.length
        gas.area = self.area*self.weight
        gas.pop, gas.momentum = u[:, :4].copy(), u[:, 4:7].copy()
        gas.mass = gas.pop.sum(axis=1)*gas.atom
        gas.speed = np.divide(np.linalg.norm(gas.momentum, axis=1), gas.mass,
                              out=np.zeros_like(gas.mass), where=gas.mass > 0)
        gas.ee = u[:, 7].copy()
        gas.eh = np.maximum(0., u[:, 8]-.5*gas.mass*gas.speed**2)
        for array, value in zip(ledger, u[:, 9:].T):
            array[:] = value
        gas.state()

    def result(self):
        return dict(edges_um=[((edge-(0. if i == 2 else edge[-1]/2))*1e6).tolist()
                              for i, edge in enumerate(self.edges)], history=self.history,
                    strength=self.strength, interval=self.interval)
