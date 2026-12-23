"""Chronological validation of polynomial drift and continuous-time AR(1)."""
import numpy as np
from scipy.linalg import block_diag,cho_factor,cho_solve


def split_count(n):
    return min(n-3,3*n//4)


def design(t,degree):
    return np.column_stack([t**k for k in range(degree+1)])


def kernel(a,b,tau):
    distance = abs(a[:,None]-b)
    return np.exp(-distance/tau) if tau else (distance==0.).astype(float)


def fit(covariance,matrix,values):
    factor = cho_factor(covariance,lower=True,check_finite=False)
    weighted = cho_solve(factor,matrix,check_finite=False)
    normal = cho_factor(matrix.T@weighted,lower=True,check_finite=False)
    coef = cho_solve(normal,weighted.T@values,check_finite=False)
    residual = values-matrix@coef
    weights = cho_solve(factor,residual,check_finite=False)
    score = 2*np.log(factor[0].diagonal()).sum()+2*np.log(normal[0].diagonal()).sum()+residual@weights
    return factor,normal,coef,weights,score


def model(t,clock,y,covariances,transform,n,degree,correlated):
    train = design(t[:n],degree)
    residual = y[:n]-train@np.linalg.lstsq(train,y[:n],rcond=None)[0]
    leverage = np.sum(np.linalg.qr(train,mode='reduced')[0]**2,axis=1)
    dof = n-train.shape[1]
    between = (residual.T@residual-np.einsum('n,nij->ij',1-leverage,covariances[:n]))/dof
    ev,q = np.linalg.eigh(between)
    repeat = (q*np.maximum(ev,0.))@q.T
    augmented = block_diag(*covariances[:n])
    # A relative numerical floor regularizes exact or unresolved variance.
    floor = max(np.abs(augmented).max(),np.abs(repeat).max(),1.e-24)*1.e-12
    augmented.flat[::len(augmented)+1] += floor
    matrix = np.kron(train,np.eye(2))
    candidates = [0.]
    if correlated and ev[-1]>floor:
        gaps = np.diff(clock[:n])
        candidates.extend(np.geomspace(np.median(gaps)/4,2*(clock[n-1]-clock[0]),20))
    best = None
    for tau in candidates:
        cov = augmented+np.kron(kernel(clock[:n],clock[:n],tau),repeat)
        solution = fit(cov,matrix,y[:n].ravel())
        if best is None or solution[-1]<best[-1]:
            chosen,best = float(tau),solution
    factor,normal,coef,weights,_ = best
    test = np.kron(design(t[n:],degree),np.eye(2))
    cross = np.kron(kernel(clock[n:],clock[:n],chosen),repeat)
    trend = test@coef
    forecast = trend+cross@weights
    residual_design = test-cross@cho_solve(factor,matrix,check_finite=False)
    cov = np.kron(kernel(clock[n:],clock[n:],chosen),repeat)+block_diag(*covariances[n:])
    cov -= cross@cho_solve(factor,cross.T,check_finite=False)
    cov += residual_design@cho_solve(normal,residual_design.T,check_finite=False)
    # Convert the diagonal 2×2 blocks to the user's zero and tilt units.
    std = []
    for i in range(len(t)-n):
        block = transform@cov[2*i:2*i+2,2*i:2*i+2]@transform.T
        std.append(np.sqrt(np.maximum(0.,block.diagonal())))
    prediction = forecast.reshape(-1,2)@transform.T
    actual = y[n:]@transform.T
    error = actual-prediction
    std = np.asarray(std)
    bound = bool(chosen and chosen in (candidates[1],candidates[-1]))
    return dict(tau_s=chosen,tau_at_search_edge=bound,rmse=np.sqrt(np.mean(error**2,axis=0)).tolist(),
                coverage=np.count_nonzero(abs(error)<=1.959963984540054*std,axis=0).tolist(),
                trend=(design(t,degree)@coef.reshape(-1,2)@transform.T).tolist(),
                prediction=prediction.tolist(),standard_uncertainty=std.tolist(),
                repeatability_covariance=(transform@repeat@transform.T).tolist())


def forecast(clock,y,covariances,transform,n):
    # All choices of trend coefficients, residual covariance and time scale
    # are made from the earlier observations.
    t = (clock-clock[0])/(clock[n-1]-clock[0])
    if np.linalg.cond(design(t[:n],2))>1.e7:
        return dict(error='В оценочной части повторы слишком сгруппированы для устойчивого квадратичного тренда.')
    result = {}
    for label,degree,correlated in [('linear',1,False),('linear_time',1,True),
                                    ('quadratic',2,False),('quadratic_time',2,True)]:
        try:
            result[label] = model(t,clock,y,covariances,transform,n,degree,correlated)
        except np.linalg.LinAlgError:
            return dict(error='Не удалось устойчиво факторизовать ковариацию временной модели.')
    return dict(train_count=n,test_count=len(clock)-n,models=result)


def analyze(clock,y,covariances,transform):
    return forecast(clock,y,covariances,transform,split_count(len(clock)))


def rolling(clock,y,covariances,transform,horizons,min_train,centre_variance=None):
    """Refit at each origin with all requested horizons available."""
    steps = np.asarray(horizons,dtype=int)
    if min_train<9 or not len(steps) or np.any(steps<1) or np.any(np.diff(steps)<=0):
        raise ValueError('Нужны минимум 9 обучающих повторов и возрастающие положительные горизонты.')
    if min_train+steps[-1]>len(clock):
        raise ValueError('В серии недостаточно повторов для самого длинного горизонта.')
    for n in range(min_train,len(clock)-steps[-1]+1):
        targets = n-1+steps
        indices = np.r_[np.arange(n),targets]
        covariance = covariances[indices]
        if centre_variance is not None:
            covariance *= centre_variance[:n].mean()
        fold = forecast(clock[indices],y[indices],covariance,transform,n)
        if 'error' in fold:
            raise ValueError(f'После {n} повторов: {fold["error"]}')
        yield fold
