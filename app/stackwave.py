"""Normal-incidence 1D pressure characteristics, layer and bond thresholds."""
import numpy as np


def scatter(a, b, reflection):
    """Incident pressures from left/right -> outgoing toward right/left."""
    change = reflection*(a-b)
    return a+change, b+change


class StackRelease:
    def __init__(self, rows, shape, dz, rho, nz, repeat=None):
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
        self.repeat = repeat
        self.events = []
        self.count = np.zeros(shape[0], int)
        self.failed_bonds = np.zeros_like(self.bond_peak, dtype=bool)
        self.above = np.zeros((shape[0], shape[1]-1), bool)
        self.rho = rho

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
        if self.repeat:
            # A sustained tensile plateau may only trigger a given face once.
            loaded = both & (tension >= self.threshold)
            ready = (self.count == 0) | (self.clock-self.cut_time >= self.repeat['delay_ps']*1e-12)
            eligible &= ~self.above & ready[:, None]
            self.above = loaded
        hit = eligible.any(axis=1)
        self.count += hit
        self.cut |= self.count >= (self.repeat['limit'] if self.repeat else 1)
        self.plane[hit] = eligible[hit].argmax(axis=1)+1
        self.cut_time[hit] = self.clock
        mask = hit[:, None] & (np.arange(mass.shape[1]) < self.plane[:, None])
        if self.repeat and hit.any():
            self.failed_bonds |= eligible[:, self.bonds] & (self.plane[:, None] == self.bonds+1)
            for i in np.flatnonzero(hit):
                cell = int(self.plane[i])
                self.events.append(dict(ring=int(i), number=int(self.count[i]), time_ns=self.clock*1e9,
                                        plane=cell, bond=cell//self.nz if cell % self.nz == 0 else 0,
                                        thickness_nm=float((mass[i, :cell]/self.rho[:cell]).sum()*1e9),
                                        mass_kg_m2=float(mass[i, :cell].sum()),
                                        tension_MPa=float(tension[i, cell-1]*1e-6)))
            self.forward[mask] = self.backward[mask] = 0.
        return mask

    def results(self, area):
        extra = {}
        if self.repeat:
            events = [dict(x, mass_pg=x['mass_kg_m2']*float(area[x['ring']])*1e15) for x in self.events]
            extra = dict(events=events, counts=self.count.tolist(), limit=self.repeat['limit'])
        return dict(**extra, bonds=[dict(upper_layer=int((i+1)//self.nz),
                                peak_MPa=float(self.bond_peak[:, j].max()*1e-6),
                                strength_MPa=float(self.threshold[i]*1e-6),
                                detached_um2=float(area[self.failed_bonds[:, j] if self.repeat else self.plane == i+1].sum()*1e12))
                           for j, i in enumerate(self.bonds)],
                    bond_peak_MPa=(self.bond_peak*1e-6).tolist(),
                    plane_cell=self.plane.tolist(), cut_ns=(self.cut_time*1e9).tolist())
