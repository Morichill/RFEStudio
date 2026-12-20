"""Signed SI first-law ledger at coupled solver boundaries."""
import math
import numpy as np


def kinetic(mass,v):
    return .5*mass*np.einsum('ij,ij->i',v,v)


def convert(energy,mass,old,new):
    # Exact finite-kick work (midpoint velocity), including constraints.
    work = .5*mass*np.einsum('ij,ij->i',new-old,new+old)
    if np.any(work>np.maximum(energy,0.)+1.e-30):
        raise ArithmeticError('Работа SPH превышает тепловой запас частицы. Уменьшите шаг или нагрузку.')
    energy -= work
    return work.sum()


def combined(pulse,material,w,strict):
    # Positive terms leave the control volume or remain in its final state.
    # PIC-to-gas, PIC-to-CR and PIC-to-target transfers are internal.
    terms = dict(material,laser=-pulse)
    if w and w.pic:
        from mixture import audit
        b = audit(w)
        if w.neutral_state:
            state = getattr(w.neutral_state,'budget',w.neutral_state.summary)()
            if 'radiation_J' in state:
                terms['bath_radiation'] = state['radiation_J']
                if state.get('capture_binding_J'):
                    terms.update(free_bound=state['free_bound_J'],binding_release=-state['capture_binding_J'])
            terms.update(bath_thermal=state['thermal_change_J'],bath_excitation=state['internal_J'])
        terms.pop('maxwell_heat_input',None)
        terms.pop('pic_surface_input',None)
        terms.update(field_initial=-w.start,field_final=w.energy(),
                     kinetic_initial=-w.initial_kinetic,kinetic_final=w.pic.ke+w.pic.ki,
                     imposed_field=-b['bias_J'],dust_source=-b['dust_J'],
                     excitation_source=-b['deexcitation_J'],ionization=b['ionization_J'],
                     boundary=b['boundary_J'],unused=b['unused_J'],pending=b['pending_J'],
                     uncoupled=b['unheated_J'],pml=b['pml_J'])
        if not w.stokes:
            terms['field_transport'] = w.wave_loss+w.removed
    elif w:
        terms.pop('maxwell_heat_input',None)
        terms.update(field_initial=-w.start,field_final=w.energy(),field_drive=-w.work,
                     field_transport=w.removed+w.wave_loss,field_correction=-w.correction)
    return summarize(terms,strict)


def summarize(terms,strict):
    residual = math.fsum(terms.values())
    scale = max(1.e-200,math.fsum(-x for x in terms.values() if x<0))
    relative = abs(residual)/scale
    if not math.isfinite(relative) or (strict and relative>1.e-7):
        raise ArithmeticError('Нарушен общий баланс мишени, плазмы, излучения и PIC.')
    return dict(terms_J=terms,residual_J=residual,relative=relative,strict=strict)


def series(records):
    rows = [r['global_energy'] for r in records if 'global_energy' in r]
    if not rows:
        return {}
    keys = sorted(set().union(*(row['terms_J'] for row in rows)))
    result = summarize({k:math.fsum(row['terms_J'].get(k,0.) for row in rows) for k in keys},
                       all(row['strict'] for row in rows))
    result['worst'] = max(row['relative'] for row in rows)
    return result
