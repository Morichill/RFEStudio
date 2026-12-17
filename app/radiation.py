"""Quasistatic grey transfer in each plume column. Fluxes integrated in J/m²."""
import numpy as np
from scipy.constants import Stefan_Boltzmann as SIGMA

_nodes, _weights = np.polynomial.legendre.leggauss(6)
MU = (_nodes+1)/2
WEIGHTS = _weights*MU  # hemispherical flux normalized by pi


def exchange(optical_depth, surface, gas, ambient, emissivity, dt, solid_budget, gas_budget, present):
    """One isothermal gas slab over a diffuse grey surface in an ambient bath."""
    a = -np.expm1(-optical_depth[:, None]/MU)@WEIGHTS
    # Net emission above the ambient background. Limit explicit radiative
    # cooling to the available reservoirs, before reflection or reabsorption.
    def blackbody(t):
        return SIGMA*dt*np.maximum(t**4-ambient**4, 0.)
    down = np.minimum(a*blackbody(gas), .5*gas_budget)
    emitted = np.where(present, np.minimum(emissivity*blackbody(surface), solid_budget), 0.)
    up = np.where(present, emitted+(1-emissivity)*down, 0.)
    returned = np.where(present, emissivity*down, 0.)
    escape = (1-a)*up+down+np.where(present, 0., down)
    return returned-emitted, a*up-2*down, escape, returned, emitted
