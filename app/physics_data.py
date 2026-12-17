"""Offline material data and wavelength-specific thermal derivatives."""
from __future__ import annotations

import json
from pathlib import Path
from catalog_src import ri

DATABASE = Path(__file__).resolve().parent / "data" / "physics.json"


def load():
    """Return isolated working copies, never shared numerical state."""
    return json.loads(DATABASE.read_text(encoding="utf-8"))


def get(material_id):
    for material in load():
        if material["id"] == material_id:
            return material
    raise KeyError(material_id)


def optical_slopes(material, wavelength_nm):
    """Return (dn/dT, dk/dT) in K^-1, with None for unavailable derivatives.

    Supplied constants override individual derived components. References
    belong to the same optical series at distinct measurement temperatures.
    Deposition temperature, phase or film thickness are not interchangeable.
    No extrapolation beyond the common optical wavelength interval.
    """
    slopes = [material.get("dn_dT"), material.get("dk_dT")]
    pair = material.get("thermo_pair")
    if not pair or None not in slopes:
        return tuple(slopes)
    try:
        cold, hot = pair["cold"], pair["hot"]
        delta = float(pair["T2"]) - float(pair["T1"])
        if not (delta > 0):
            return tuple(slopes)
        w = float(wavelength_nm) / 1000.
        a, b = ri.nk(cold, w), ri.nk(hot, w)
        if slopes[0] is None:
            slopes[0] = (b[0] - a[0])/delta
        if slopes[1] is None and ri.details(cold)['has_k'] and ri.details(hot)['has_k']:
            slopes[1] = (b[1] - a[1])/delta
    except (ValueError, KeyError, TypeError, ArithmeticError):
        pass
    return tuple(slopes)
