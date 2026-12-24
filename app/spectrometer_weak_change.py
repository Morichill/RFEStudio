"""Screen one-parameter drift changes and confirm persistent candidates."""
from collections import deque

import numpy as np

MIN_SIDE = 8
CONFIRM_REPEATS = 3
SINGLE_WINDOW = (48,)
MULTISCALE_WINDOWS = (24,36,48,64)


class WeakEvidence:
    def __init__(self,clock,values,windows=SINGLE_WINDOW):
        t = (clock-clock[0])/(clock[-1]-clock[0])
        design = np.column_stack((np.ones(len(t)),t,t*t))
        residual = values-design@np.linalg.lstsq(design,values,rcond=None)[0]
        energy = np.sum(residual**2,axis=0)
        cross = np.sum(residual[:-1]*residual[1:],axis=0)
        self.rho = float(np.clip(np.divide(cross,energy,out=np.zeros_like(cross),where=energy>0).mean(),0.,.9))
        self.reference_gap = float(np.median(np.diff(clock)))
        self.history = deque(maxlen=CONFIRM_REPEATS)
        self.windows = windows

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
        # Truncated windows with the same start contain exactly the same data.
        starts = sorted({max(begin,len(clock)-window) for window in self.windows})
        if scans is None:
            scans = {}
        scores,support = {},{}
        for start in starts:
            if start not in scans:
                scans[start] = self.candidates(clock[start:],values[start:],noise[start:],start)
            for key,score in scans[start].items():
                scores[key] = scores.get(key,0.)+score
                support[key] = support.get(key,0)+1
        minimum_support = 2 if len(self.windows)>1 else 1
        current = {key:score for key,score in scores.items() if support[key]>=minimum_support}
        self.history.append(current)
        if len(self.history)<CONFIRM_REPEATS:
            return None,-np.inf
        stable = current.keys() & self.history[0].keys() & self.history[1].keys()
        if not stable:
            return None,-np.inf
        score,cut,_ = max((sum(frame[key] for frame in self.history)/CONFIRM_REPEATS,*key) for key in stable)
        return cut,score
