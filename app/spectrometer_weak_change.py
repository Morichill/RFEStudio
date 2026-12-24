"""Screen one-parameter drift changes and confirm persistent candidates."""
from collections import deque

import numpy as np

MIN_SIDE = 8
CONFIRM_REPEATS = 3
SINGLE_WINDOW = (48,)
MULTISCALE_WINDOWS = (24,36,48,64)


class WindowWeights:
    """Weight windows by exponentially smoothed, one-repeat prediction error."""
    def __init__(self,windows):
        self.windows = windows
        self.reset()

    def reset(self):
        self.loss = np.zeros(len(self.windows))
        self.pending = {}
        self.weights = np.full(len(self.windows),1./len(self.windows))
        self.previous_time = None

    def update(self,clock,values,noise,begin):
        n = len(clock)
        starts = [max(begin,n-window) for window in self.windows]
        for i,(centre,slope,scale) in self.pending.items():
            expected = centre+slope*(clock[-1]-self.previous_time)
            error = np.mean(((values[-1]-expected)/scale)**2)
            self.loss[i] = .8*self.loss[i]+.2*min(float(error),9.)
        strength = np.exp(-1.5*(self.loss-self.loss.min()))
        self.weights = .65*strength/strength.sum()+.35/len(strength)

        # Forecast the next observation as a function of its eventual timestamp.
        fits = {}
        for start in sorted(set(starts)):
            if n-start<16:
                continue
            time = clock[start:]-clock[-1]
            scale_t = -time[0]
            design = np.column_stack((np.ones(len(time)),time/scale_t))
            y = values[start:]
            coef = np.linalg.lstsq(design,y,rcond=None)[0]
            residual = y-design@coef
            variance = np.mean(residual**2,axis=0)+np.diagonal(noise[-1])
            # Compare noisy and noiseless series without a singular loss.
            fits[start] = coef[0],coef[1]/scale_t,np.sqrt(np.maximum(variance,1.e-24))
        self.pending = {i:fits[start] for i,start in enumerate(starts) if start in fits}
        self.previous_time = clock[-1]
        grouped = {start:float(np.mean(self.weights[np.asarray(starts)==start])) for start in sorted(set(starts))}
        total = sum(grouped.values())
        return {start:weight*len(grouped)/total for start,weight in grouped.items()}


class WeakEvidence:
    def __init__(self,clock,values,windows=SINGLE_WINDOW,*,adaptive=False):
        t = (clock-clock[0])/(clock[-1]-clock[0])
        design = np.column_stack((np.ones(len(t)),t,t*t))
        residual = values-design@np.linalg.lstsq(design,values,rcond=None)[0]
        energy = np.sum(residual**2,axis=0)
        cross = np.sum(residual[:-1]*residual[1:],axis=0)
        self.rho = float(np.clip(np.divide(cross,energy,out=np.zeros_like(cross),where=energy>0).mean(),0.,.9))
        self.reference_gap = float(np.median(np.diff(clock)))
        self.history = deque(maxlen=CONFIRM_REPEATS)
        self.windows = windows
        self.weighting = WindowWeights(windows) if adaptive else None
        self.kind = None

    def candidates(self,clock,values,noise,begin):
        n = len(clock)
        if n<2*MIN_SIDE:
            return {}
        t = (clock-clock[0])/(clock[-1]-clock[0])
        cuts = np.arange(MIN_SIDE,n-MIN_SIDE+1)
        after = np.arange(n)[:,None]>=cuts
        atoms = np.column_stack((after,after*(t[:,None]-t[cuts])))
        alpha = (self.rho**(np.diff(clock)/self.reference_gap))[:,None]

        def whiten(a):
            return np.vstack((a[:1],(a[1:]-alpha*a[:-1])/np.sqrt(1.-alpha**2)))

        design = whiten(np.column_stack((np.ones(n),t,t*t)))
        if np.linalg.cond(design)>1.e7:
            return {}
        q,_ = np.linalg.qr(design,mode='reduced')
        y = whiten(values)
        y -= q@(q.T@y)
        basis = whiten(atoms)
        basis -= q@(q.T@basis)
        squared = np.sum(basis*basis,axis=0)
        gain = np.divide((basis.T@y)**2,squared[:,None],
                         out=np.zeros((len(squared),2)),where=squared[:,None]>1.e-20)
        rss = np.sum(y*y,axis=0)
        variation = np.sum((values-values.mean(axis=0))**2,axis=0)
        floor = np.maximum(.25*np.diagonal(noise,axis1=1,axis2=2).sum(axis=0),
                           np.maximum(1.e-14*variation,np.finfo(float).tiny))
        error = np.maximum(0.,rss-gain)
        score = n*(np.log(rss+floor)-np.log(error+floor)).sum(axis=1)-2*np.log(n)-2*np.log(atoms.shape[1])
        return {(int(cut)+begin,kind):float(s) for kind,segment in enumerate(np.split(score,2))
                for cut,s in zip(cuts,segment) if s>0.}

    def update(self,clock,values,noise,begin,scans=None):
        self.kind = None
        # Truncated windows with the same start contain exactly the same data.
        starts = sorted({max(begin,len(clock)-window) for window in self.windows})
        weights = (self.weighting.update(clock,values,noise,begin) if self.weighting is not None
                   else dict.fromkeys(starts,1.))
        if scans is None:
            scans = {}
        scores,support = {},{}
        for start in starts:
            if start not in scans:
                scans[start] = self.candidates(clock[start:],values[start:],noise[start:],start)
            for key,score in scans[start].items():
                scores[key] = scores.get(key,0.)+weights[start]*score
                support[key] = support.get(key,0)+1
        minimum_support = 2 if len(self.windows)>1 else 1
        current = {key:score for key,score in scores.items() if support[key]>=minimum_support}
        self.history.append(current)
        if len(self.history)<CONFIRM_REPEATS:
            return None,-np.inf
        stable = current.keys() & self.history[0].keys() & self.history[1].keys()
        if not stable:
            return None,-np.inf
        score,cut,kind = max((sum(frame[key] for frame in self.history)/CONFIRM_REPEATS,*key) for key in stable)
        self.kind = ('step','slope')[kind]
        return cut,score

    def reset(self):
        self.history.clear()
        self.kind = None
        if self.weighting is not None:
            self.weighting.reset()
