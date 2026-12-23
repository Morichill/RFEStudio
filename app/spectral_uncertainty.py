"""First-order covariance of detector-bin photon counts from line-centre errors."""
import numpy as np
from scipy.constants import c,e,h
from scipy.special import ndtr


def settings(s,covariance):
    grid = s.get('gas_cov_detector',[])
    if not isinstance(grid,list):
        raise ValueError('Ожидаются параметры сетки спектрометра.')
    if not grid:
        return None
    if (len(grid)!=4 or any(type(x) not in (int,float) or not np.isfinite(x) for x in grid)
        or not 0<=grid[0]<grid[1]<=1.e9 or int(grid[2])!=grid[2] or not 2<=grid[2]<=256
        or not 1.e-6<=grid[3]<=1.e8):
        raise ValueError('Задайте диапазон в пределах 0–10⁹ см⁻¹, 2–256 интервалов и σ от 10⁻⁶ до 10⁸ см⁻¹.')
    if not covariance or not covariance['lines'] or not (s.get('gas_widths') or s.get('gas_auto')):
        raise ValueError('Для спектрометра нужны профили и матрица ковариаций уровней.')
    if s.get('gas_cov_spectrum'):
        raise ValueError('Для оценки спектрометра отключите усреднение профилей по тем же ошибкам.')
    lower,upper,count,sigma = grid
    edges = np.linspace(lower,upper,int(count)+1)
    if np.any(np.diff(edges)<=0):
        raise ValueError('Слишком узкий диапазон спектрометра для выбранного числа интервалов.')
    return edges,sigma


def evaluate(edges,sigma,nodes,photons,covariance,calibration=False,pivot=None):
    # Derivatives of cumulative counts at shared bin edges.
    counts = np.zeros(len(edges)-1)
    sources = {} if covariance is None else {line-1:k for k,line in enumerate(covariance['lines'])}
    slope = np.zeros((len(edges),len(sources)))
    detector_slope = np.zeros(len(edges))
    detector_tilt = np.zeros(len(edges))
    for line,(centres,weights) in enumerate(zip(nodes,photons)):
        if not weights.any():
            continue
        z = (edges[:,None]-centres)/sigma
        lo,hi = z[:-1],z[1:]
        # Tail differences stay resolvable even when both CDFs round to one.
        probability = np.where(lo>0.,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
        counts += np.sum(probability*weights,axis=1)
        if calibration or line in sources:
            weighted = -np.exp(-.5*z*z)*weights/(sigma*np.sqrt(2*np.pi))
            derivative = weighted.sum(axis=1)
            if calibration:
                detector_slope += derivative
                if pivot is not None:
                    detector_tilt += np.sum(weighted*(centres-pivot),axis=1)
            if line in sources:
                slope[:,sources[line]] = derivative
    if not np.isfinite(counts).all():
        raise ArithmeticError('Переполнение при расчёте спектра.')
    if covariance is None:
        result = dict(photons=counts.tolist())
        if calibration:
            result['calibration_derivative'] = np.diff(detector_slope).tolist()
            if pivot is not None:
                result['calibration_tilt_derivative'] = np.diff(detector_tilt).tolist()
        return result
    jacobian = np.diff(slope,axis=0)
    centre_cov = np.asarray(covariance['matrix_eV2'])*(e/(100*h*c))**2
    counts_cov = jacobian @ centre_cov @ jacobian.T
    counts_cov = .5*(counts_cov+counts_cov.T)
    uncertainty = np.sqrt(np.maximum(0.,counts_cov.diagonal()))
    if not np.isfinite(counts_cov).all() or not np.isfinite(counts).all():
        raise ArithmeticError('Переполнение при расчёте ковариаций спектра.')
    return dict(edges_cm=edges.tolist(),sigma_cm=sigma,photons=counts.tolist(),
                uncertainty_photons=uncertainty.tolist(),covariance_photons2=counts_cov.tolist(),
                outside_photons=float(max(0.,photons.sum()-counts.sum())))
