"""Normal-incidence 1D pressure characteristics, layer and bond thresholds."""
import numpy as np


def scatter(a, b, reflection):
    """Incident pressures from left/right -> outgoing toward right/left."""
    change = reflection*(a-b)
    return a+change, b+change


class StackRelease:
    def __init__(self, rows, shape, dz, rho, nz):
        def expand(key):
            return np.repeat([row[key] for row in rows], nz)
        self.nz = nz
        speed = expand('sound')
        z = speed*rho
        self.reflect = (z[1:]-z[:-1])/(z[1:]+z[:-1])
        self.rate = speed/dz
        self.frequency = float(self.rate.max())
        self.transit = float((dz/speed).sum())
        self.source = expand('gruneisen')/(2*dz)
        self.threshold = expand('strength_MPa')[1:]*1e6
        self.bonds = np.arange(nz-1, shape[1]-1, nz)
        self.threshold[self.bonds] = [row['bond_MPa']*1e6 for row in rows[1:]]
        self.forward, self.backward, self.peak = [np.zeros(shape) for _ in range(3)]
        self.cut = np.zeros(shape[0], bool)
        self.bond_peak = np.zeros((shape[0], len(self.bonds)))
        self.plane = np.zeros(shape[0], int)
        self.cut_time = np.zeros(shape[0])
        self.clock = 0.

    def advance(self, heat, dt, mass, liquid):
        self.clock += dt
        c = dt*self.rate
        if c.max() > 1+1e-10:
            raise ArithmeticError('Превышен акустический шаг многослойной сетки.')
        c = np.minimum(c, 1.)
        live = (mass > 0) & ~self.cut[:, None]
        half = heat*(.5*self.source)
        a, b = (self.forward+half)*live, (self.backward+half)*live
        right, left = np.zeros_like(a), np.zeros_like(b)
        right[:, 1:], left[:, :-1] = scatter(a[:, :-1], b[:, 1:], self.reflect)
        front = np.arange(len(mass)), live.argmax(axis=1)
        right[front] = -b[front]
        self.forward = ((1-c)*a+c*right+half)*live
        self.backward = ((1-c)*b+c*left+half)*live
        self.peak = np.maximum(self.peak, -self.forward-self.backward)
        # Interface traction is continuous, including where Z jumps.
        tension = -(a[:, :-1]+left[:, :-1])
        both = live[:, :-1] & live[:, 1:]
        self.bond_peak = np.maximum(self.bond_peak, (tension*both)[:, self.bonds])
        eligible = both & (liquid[:, 1:] == 0) & (liquid[:, :-1] == 0) & (tension >= self.threshold)
        hit = eligible.any(axis=1)
        self.cut |= hit
        self.plane[hit] = eligible[hit].argmax(axis=1)+1
        self.cut_time[hit] = self.clock
        return hit[:, None] & (np.arange(mass.shape[1]) < self.plane[:, None])

    def results(self, area):
        return dict(bonds=[dict(upper_layer=int((i+1)//self.nz),
                                peak_MPa=float(self.bond_peak[:, j].max()*1e-6),
                                strength_MPa=float(self.threshold[i]*1e-6),
                                detached_um2=float(area[self.plane == i+1].sum()*1e12))
                           for j, i in enumerate(self.bonds)],
                    bond_peak_MPa=(self.bond_peak*1e-6).tolist(),
                    plane_cell=self.plane.tolist(), cut_ns=(self.cut_time*1e9).tolist())
