"""Convergence of an isolated autoionizing level in a degenerate electron gas."""
from pathlib import Path
import sys

import numpy as np
from scipy.constants import c, e, h, m_e
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from tests.test_quantum import plasma, radiate, ROW


def check():
    # A spatially uniform box. No ionization potential depression, transport,
    # incident photons or collisions. The satellite leaves the box freely.
    n0, duration = 1.e28, 1.e-11
    row = ROW[:9]
    _, w, ga, _, gp, aa, daughter, ar, _ = row
    resonance = h*c*100*w-8.*e
    photon = h*c*100*(w-daughter)
    # Independent momentum integration, x = p/sqrt(2 m kT).
    nodes, weights = np.polynomial.legendre.leggauss(160)
    x2 = (5.*(nodes+1.))**2
    measure = 5.*weights*x2

    def moments(n, eta):
        occupied = measure*expit(eta-x2)
        kt = (n*h**3/(8*np.pi*occupied.sum()))**(2/3)/(2*m_e)
        return kt, kt*(occupied*x2).sum()/occupied.sum()

    eta0 = 1.5
    kt0, u0 = moments(n0, eta0)
    ef = h**2/(8*m_e)*(3*n0/np.pi)**(2/3)

    def rhs(time, y):
        # Particle numbers in units of the initial ion count.
        ions, excited = y
        # Each net autoionization adds one electron and its resonance energy.
        mean = (u0+resonance*(ions-1))/ions
        mu = brentq(lambda a: moments(n0*ions, a)[1]/mean-1, -18., 30.)
        kt, _ = moments(n0*ions, mu)
        f = expit(mu-resonance/kt)
        net = aa*((1-f)*excited-f*(ga/gp)*ions)
        return [net, -net-ar*excited]

    reference = solve_ivp(rhs, (0., duration), [1., .25], method='DOP853',
                          rtol=1.e-11, atol=1.e-13)
    assert reference.success
    exact = reference.y[:, -1]
    print('initial kT (eV), vacancy, cold pressure (GPa):',
          kt0/e, expit(resonance/kt0-eta0), .4*n0*ef*1.e-9)
    print('reference ion and resonance counts / initial ions:', *exact)
    print('steps;ions;resonance;max_abs_error;energy_error')
    previous = None
    for steps in (8, 16, 32, 64, 128):
        gas = plasma(cold=True, pauli=True, auto=[row])
        assert gas.threshold[0] == 8. and row == [0, 72000, 4, 0, 2, 8.e10, 50566.414, 2.e10, .06]
        column = gas.length*n0
        gas.pop[:] = column[:, None]*np.array([1., 1., 0., 0.])
        gas.mass = gas.pop.sum(axis=1)*gas.atom
        gas.cr.values.fill(0.)
        idx = gas.cr.index[0, w]
        gas.cr.values[:, idx] = .25*column
        gas.cr.values[:, gas.cr.index[0, 0]] = .75*column
        gas.cr.values[:, gas.cr.index[1, 0]] = column
        gas.ee = column*(u0-.6*ef)
        gas.state()
        np.testing.assert_allclose(gas.sea(), .6*column*ef, rtol=1.e-12)
        initial = gas.u.copy()
        light = np.zeros_like(column)
        for _ in range(steps):
            light += radiate(gas, duration/steps)
        ions, excited = gas.pop[:, 1]/column, gas.cr.values[:, idx]/column
        np.testing.assert_allclose(1.25-ions-excited, light/(column*photon), atol=1.e-12)
        error = np.max(abs(np.column_stack((ions, excited))-exact))
        balance = np.max(abs((gas.u+light-initial)/initial))
        print(steps, ions[0], excited[0], error, balance, sep=';')
        assert gas.cr.continuum.quantum.limited == 0 and balance < 1.e-11
        if previous is not None:
            assert 1.8 < previous/error < 2.3
        previous = error
    assert previous < .0002


if __name__ == '__main__':
    check()
