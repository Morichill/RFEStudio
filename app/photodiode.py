"""One-sided n+ / lightly p-doped Si / p+ detector, 300 K. See docs/PIN.md."""
import cmath
import math
from catalog_src import ri
from physics_data import get

Q = 1.602176634e-19
KB = 1.380649e-23
HC = 6.62607015e-34 * 299792458
EPS0 = 8.8541878128e-12
OPTICS = "main/Si/Green-2008"

# Public units follow the control panel. All calculations below use SI.
_PARAMS = {
    # initial, minimum, maximum, user-facing name
    "area": (1, 1e-6, 1000, "Площадь, мм²"),
    "rho": (1000, 20, 1e4, "Сопротивление базы, Ом·см"),
    "emitter": (.3, .02, 10, "Толщина эмиттера, мкм"),
    "nd": (1e17, 1e17, 1e18, "Доноры, см⁻³"),
    "tau_e": (10, .01, 1e5, "Время жизни в эмиттере, нс"),
    "coat": (0, 0, 2000, "Плёнка, нм"),
    "index": (2, 1, 4, "Показатель плёнки"),
    "shade": (0, 0, 100, "Затенение, %"),
    "bias": (5, 0, 100, "Рабочее напряжение, В"),
    "vmax": (20, .001, 100, "Предел напряжения, В"),
    "steps": (101, 2, 501, "Число точек по напряжению"),
    "lo": (350, 250, 1450, "Начало спектра, нм"),
    "hi": (1150, 250, 1450, "Конец спектра, нм"),
    "count": (161, 2, 1001, "Число спектральных точек"),
    "probe": (905, 250, 1450, "Рабочая длина волны, нм"),
    "power": (1, 0, 1e6, "Мощность, мкВт"),
}
_STATE = {
    "base": (200, 1, 2000, "База, мкм"),
    "tau": (10, .001, 1e5, "Время жизни в базе, мкс"),
    "tau_g": (20, .001, 1e5, "Время генерации, мкс"),
    "front": (1e4, 0, 1e7, "Рекомбинация спереди, см/с"),
    "rear": (1000, 0, 1e7, "Рекомбинация сзади, см/с"),
}
_PARAMS.update(_STATE)
for _key, (_default, _low, _high, _title) in _STATE.items():
    _PARAMS[_key + "_b"] = ({"tau": 50, "tau_g": 80}.get(_key, _default),
                            _low, _high, _title + " (Б)")


def _parse(d):
    if not isinstance(d, dict) or set(d) - set(_PARAMS) - {"compare"}:
        raise ValueError("Проверьте состав параметров фотодиода.")
    compare = d.get("compare", True)
    if type(compare) is not bool:
        raise ValueError("Флаг сравнения должен быть логическим.")
    p = {"compare": compare}
    for key, (default, low, high, title) in _PARAMS.items():
        v = d.get(key, default) if compare or not key.endswith("_b") else default
        if type(v) not in (float, int) or not low <= v <= high:
            raise ValueError(f"{title} · допустимо от {low:g} до {high:g}.")
        if key in ("count", "steps"):
            if int(v) != v:
                raise ValueError(f"{title} · укажите целое число.")
            v = int(v)
        p[key] = v
    if p["hi"] - p["lo"] < .001:
        raise ValueError("Увеличьте диапазон длин волн хотя бы до 0,001 нм.")
    if p["bias"] > p["vmax"]:
        raise ValueError("Предел напряжения ниже рабочей точки.")
    return p


def _grid(a, b, count):
    return [a + (b - a) * (j / (count - 1)) for j in range(count)]


def _optics(w, p):
    """Normal-incidence air / transparent film / absorbing Si, no return pass."""
    n, k = ri.nk(OPTICS, w * .001)
    ns = complex(n, k)
    nc = p["index"]
    r01 = (1 - nc) / (1 + nc)
    r12 = (nc - ns) / (nc + ns)
    wave = r12 * cmath.exp(4j * math.pi * nc * p["coat"] / w)
    R = abs((r01 + wave) / (1 + r01 * wave)) ** 2
    return w, R, 4 * math.pi * k / (w * 1e-9)


def _mean_exp(a, b):
    """Integral on [0,1] of exp(-a(1-x)-bx), including equal endpoints."""
    span = abs(a - b)
    return math.exp(-min(a, b)) * (-math.expm1(-span) / span if span else 1.)


def _diffusion(alpha, H, L, D, S, front=False):
    """Integral of Beer generation times adjoint collection probability.

    H is neutral thickness. The junction is last in the front layer, first
    in the rear. Scaled exponentials avoid overflow and the alpha*L=1 pole.
    """
    if H <= 0 or alpha <= 0:
        return 0.
    z, a = H / L, alpha * H
    s = S * L / D
    r = (1 - s) / (1 + s)
    if front:
        integral = _mean_exp(z, a) + r * _mean_exp(z, a + 2*z)
    else:
        integral = _mean_exp(0, a + z) + r * _mean_exp(2*z, a + z)
    value = a * integral / (1 + r * math.exp(-2*z))
    return min(-math.expm1(-a), max(0., value))


def _velocity(H, L, D, S):
    """D times magnitude of the collection-probability slope at the junction."""
    t = math.tanh(H / L)
    s = S * L / D
    return D / L * (s + t) / (1 + s * t)


def run(d):
    p = _parse(d)
    m = get("si")
    ni = m["ni"]
    eps = EPS0 * m["eps_r"]
    vt = KB * m["Tref"] / Q
    area = p["area"] * 1e-6
    na = 1 / (Q * m["mu_p"] * p["rho"] * .01)
    nd = p["nd"] * 1e6
    vbi = vt * math.log(na * nd / ni**2)
    Dn, Dp = vt * m["mu_n"], vt * m["mu_p"]
    emitter = p["emitter"] * 1e-6
    lp = math.sqrt(Dp * p["tau_e"] * 1e-9)
    spectrum = [_optics(w, p) for w in _grid(p["lo"], p["hi"], p["count"])]
    probe = _optics(p["probe"], p)
    bias = _grid(0., p["vmax"], p["steps"])
    warnings = []

    def calculate(suffix, label):
        base = p["base" + suffix] * 1e-6
        tau = p["tau" + suffix] * 1e-6
        gen = p["tau_g" + suffix] * 1e-6
        sf = p["front" + suffix] * .01
        sb = p["rear" + suffix] * .01
        ln = math.sqrt(Dn * tau)
        vp = _velocity(emitter, lp, Dp, sf)
        vfd = max(0., Q * na * base**2 / (2 * eps) - vbi)

        def width(u):
            return min(base, math.sqrt(2 * eps * (vbi + u) / (Q * na)))

        def electrical(u):
            W = width(u)
            # Fully depleted limit H -> 0 gives the specified effective rear
            # boundary velocity. No further widening in the contacts.
            vn = _velocity(base - W, ln, Dn, sb)
            diff = Q * area * ni**2 * (vn/na + vp/nd) * -math.expm1(-u / vt)
            srh = Q * area * ni * W / gen * -math.expm1(-u / (2 * vt))
            return [u, eps * area / W * 1e12, W * 1e6, (diff + srh) * 1e9,
                    srh * 1e9, diff * 1e9]

        W = width(p["bias"])
        if vfd <= p["vmax"]:
            warnings.append(f"{label} · при полном обеднении ток со стороны тыла оценён "
                            "по предельному значению S тыла. Поле в контакте не рассчитано.")
        if W**2 / (m["mu_p"] * (vbi + p["bias"])) > .05 * tau:
            warnings.append(f"{label} · оценка времени дрейфа заметна на фоне τ базы. "
                            "Идеальный сбор в обеднённой области может завысить EQE.")
        if width(p["vmax"]) * na / nd > .1 * emitter:
            warnings.append(f"{label} · обеднение эмиттера может быть существенным. "
                            "Уточните профиль в модуле переноса заряда.")

        def response(optics):
            w, R, alpha = optics
            entrance = (1 - p["shade"] / 100) * (1 - R)
            left = entrance * math.exp(-alpha * emitter)
            right = left * math.exp(-alpha * W)
            front = entrance * _diffusion(alpha, emitter, lp, Dp, sf, True)
            drift = left * -math.expm1(-alpha * W)
            rear = right * _diffusion(alpha, base - W, ln, Dn, sb)
            absorbed = entrance * -math.expm1(-alpha * (emitter + base))
            eqe = min(absorbed, front + drift + rear)
            return [w, Q * (w * 1e-9) / HC * eqe, eqe, absorbed, R, front, drift, rear,
                    alpha * .01]

        rows = [response(o) for o in spectrum]
        point = response(probe)
        return {"label": label, "spectrum": rows, "sweep": [electrical(u) for u in bias],
                "probe": point, "work": electrical(p["bias"]), "peak": max(rows, key=lambda a: a[1])[:2],
                "ln_um": ln * 1e6, "vfd": vfd, "current_uA": point[1] * p["power"],
                "base_um": base * 1e6}

    states = [calculate("", "А")]
    if p["compare"]:
        states.append(calculate("_b", "Б"))
    return {"states": states, "warnings": warnings, "na_cm3": na * 1e-6, "vbi": vbi,
            "lp_um": lp * 1e6, "temperature": m["Tref"], "source": OPTICS, "params": p}
