"""Drift-free PIC temperature and sampled laboratory energy distributions."""
import numpy as np
from scipy.constants import e,k,m_e

KERNELS = r"""
__kernel void electron_mean(__global const double *D,__global const double *G,
                            __global double *out){
    __global const double *p=D+16*get_global_id(0);
    if(!p[6])return;
    __global double *a=out+5*cell_of(G,vload3(0,p));
    accumulate(a,p[15]);
    for(int d=0;d<3;d++)accumulate(a+1+d,p[15]*p[3+d]);
}
__kernel void electron_variance(__global const double *D,__global const double *G,
    __global double *out,int n,__global const double *edges,int bins,double factor){
    __global const double *p=D+16*get_global_id(0);
    if(!p[6])return;
    int i=cell_of(G,vload3(0,p));
    __global double *a=out+5*i;
    double3 v=vload3(1,p),dv=v-vload3(0,a+1)/a[0];
    accumulate(a+4,p[15]*dot(dv,dv));
    if(!bins)return;
    double energy=factor*dot(v,v);
    int b=0;
    while(b+1<bins && energy>=edges[b])b++;
    __global double *h=out+5*n+2*(i*bins+b);
    accumulate(h,p[15]);
    accumulate(h+1,p[15]*energy);
}
"""


def validate(s):
    edges = s.get('gas_eedf',[])
    interval = s.get('gas_sample',1)
    local = s.get('gas_local_te',False)
    if any(type(s.get(name,False))!=bool for name in ('gas_tensor','gas_rates','gas_independent','gas_eedf_cr')):
        raise ValueError('Проверьте параметры диагностики электронов и сетки.')
    if (type(s.get('gas_cr_rate_recoil',False))!=bool or
            s.get('gas_cr_rate_recoil') and not s.get('gas_cr_species')):
        raise ValueError('Для отдачи по скоростям реакций включите раздельную отдачу.')
    tol = s.get('gas_cr_tol',0.)
    etol = s.get('gas_cr_energy_tol',0.)
    for flag in ('gas_cr_components','gas_amr_linear','gas_cr_map'):
        if type(s.get(flag,False))!=bool or s.get(flag) and not s.get('gas_eedf_cr'):
            raise ValueError('Для компонентного контроля и линейного переноса включите связь ФРЭЭ с CR.')
    if s.get('gas_cr_components') and not etol:
        raise ValueError('Для покомпонентного контроля задайте допуск энергии.')
    if type(etol) not in (int,float) or not 0<=etol<=1 or etol and not s.get('gas_eedf_cr'):
        raise ValueError('Для контроля энергии включите связь ФРЭЭ с CR и задайте допуск 0…1.')
    limits = s.get('gas_energy_tols',[])
    if (not isinstance(limits,list) or limits and (not s.get('gas_cr_components') or
            len(limits)!=len(s.get('neutral_gases',[])) or len(limits)>4 or
            any(type(x) not in (int,float) or not 1.e-300<=x<=1 for x in limits))):
        raise ValueError('Включите покомпонентный контроль и укажите один положительный допуск до 1 на газ.')
    drift = s.get('gas_cr_drift',False)
    for option in ('gas_cr_levels','gas_cr_mid','gas_cr_species'):
        if type(s.get(option,False))!=bool or s.get(option) and not (drift if option=='gas_cr_species' else tol or (option=='gas_cr_mid' and etol)):
            raise ValueError('Для контроля уровней и пересчёта ФРЭЭ задайте допуск CR. Для раздельной отдачи включите обмен дрейфом.')
    g = s.get('gas_scatter_g',0.)
    if (type(tol) not in (int,float) or not 0<=tol<=1 or type(drift)!=bool
            or (tol or drift) and not s.get('gas_eedf_cr') or drift and not s.get('gas_feedback')):
        raise ValueError('Для оценки ошибки нужен допуск 0…1 и связь ФРЭЭ с CR. Для дрейфа включите обратную связь газа.')
    if type(g) not in (int,float) or not -.99<=g<=.99 or g and (abs(g)<1.e-6 or not s.get('mcc')):
        raise ValueError('Для углового рассеяния включите MCC и задайте 10⁻⁶ ≤ |g| ≤ 0,99 или 0.')
    fraction = s.get('gas_cr_fraction',0.)
    selective = s.get('gas_cr_selective',False)
    if (type(fraction) not in (float,int) or not 0<=fraction<=1 or type(selective)!=bool
            or (fraction or selective) and not s.get('gas_eedf_cr')):
        raise ValueError('Для адаптации и перераспределения нужна связь ФРЭЭ с CR и доля энергии от 0 до 1.')
    if s.get('gas_eedf_cr') and not (s.get('gas_rates') and s.get('gas_lines')):
        raise ValueError('Для связи ФРЭЭ с CR нужны линии газа и расчёт скоростей реакций.')
    if (s.get('gas_tensor') or s.get('gas_rates')) and not (edges or local):
        raise ValueError('Для тензора и скоростей укажите границы ФРЭЭ или включите локальную Tₑ.')
    if s.get('gas_independent') and not s.get('gas_max_nodes'):
        raise ValueError('Укажите предел числа узлов для независимых сеток.')
    cap = s.get('gas_max_nodes',0)
    if (type(local)!=bool or local and s.get('gas_te_K')
            or type(interval)!=int or not 1<=interval<=10**9
            or not isinstance(edges,list) or len(edges)>32
            or any(type(x) not in (int,float) or not 0<x<=1.e9 for x in edges)
            or any(b<=a for a,b in zip(edges,edges[1:]))
            or (edges or local) and not (s.get('gas_lines') or s.get('gas_velocity'))):
        raise ValueError('Для диагностики PIC нужны газ, от 1 до 32 растущих границ в эВ или локальная Tₑ без фиксированной температуры.')
    if type(cap)!=int or cap and (cap not in (17,33,65) or type(s.get('gas_nodes',17))!=int or cap<=s.get('gas_nodes',17) or not s.get('gas_adaptive')):
        raise ValueError('Для автоузлов включите адаптивные окна и выберите предел выше начального числа узлов.')


def sample(p,edges,extra=None,kinetics_only=False):
    cpu_state = None
    n = p.grid.n
    bins = len(edges)+1 if len(edges) else 0
    data = np.zeros(n*(5+2*bins))
    moments = data[:5*n].reshape(n,5)
    hist = data[5*n:].reshape(n,bins,2)
    if p.gpu:
        from kinetic_gpu import P,I,ct,geometry,launch
        card = p.gpu
        dst = P(card.static['electron_fields'])
        D,G = P(card.static['pic_pairs']),geometry(p)
        bounds = card.resident('electron_edges',edges,lambda:edges) if bins else dst
        launch(card,'gas_zero',data.size,dst)
        launch(card,'electron_mean',len(p.data),D,G,dst)
        launch(card,'electron_variance',len(p.data),D,G,dst,I(n),bounds,I(bins),ct.c_double(.5*m_e/e))
        card.read(dst,0,data,'electron_variance')
    else:
        from electron_pic import locate
        a = p.data[p.data[:,6]>0]
        cell = locate(p.grid,a[:,:3])
        v,w = a[:,3:6],a[:,15]
        moments[:,0] = np.bincount(cell,w,minlength=n)
        for d in range(3):
            moments[:,1+d] = np.bincount(cell,w*v[:,d],minlength=n)
        dv = v-moments[cell,1:4]/moments[cell,:1]
        cpu_state = cell,v,w,dv
        moments[:,4] = np.bincount(cell,w*np.sum(dv*dv,axis=1),minlength=n)
        if bins:
            energy = (.5*m_e/e)*np.sum(v*v,axis=1)
            idx = np.searchsorted(edges,energy,side='right')
            np.add.at(hist[:,:,0],(cell,idx),w)
            np.add.at(hist[:,:,1],(cell,idx),w*energy)
    if not np.isfinite(data).all():
        raise ArithmeticError('Недопустимый момент распределения электронов.')
    if extra is not None:
        from electron_statistics import measure
        extra.update(measure(p,moments,p.s.get('gas_rates',False),cpu_state,kinetics_only))
    moments[:,4] *= m_e/(3*k)
    np.divide(moments[:,1:],moments[:,:1],out=moments[:,1:],where=moments[:,:1]>0)
    hist[:,:,1] *= e
    return moments,hist


class Diagnostics:
    def __init__(self,s):
        self.edges = np.array(s.get('gas_eedf',[]),float)
        self.interval = s.get('gas_sample',1)
        self.local = s.get('gas_local_te',False)
        self.time = self.step = 0
        self.frames = []

    def observe(self,p,final=False,dt=None):
        if not (self.local or self.edges.size):
            return
        save = final or self.step%self.interval==0
        coupled = dt is not None and p.s.get('gas_eedf_cr')
        if not save and not self.local and not coupled:
            return
        extra = {} if (save or coupled) and (p.s.get('gas_tensor') or p.s.get('gas_rates')) else None
        moments,hist = sample(p,self.edges if save else (),extra,kinetics_only=coupled and not save)
        if save:
            g = p.grid
            size = g.cells[:,3,None]*g.spacing/g.factor
            centre = g.cells[:,:3]*g.spacing/g.factor+.5*size
            cells = np.column_stack((centre,size,moments,hist.reshape(g.n,-1)))
            frame = dict(step=self.step,time_s=self.time,cells=cells.tolist(),bins=hist.sum(0).tolist())
            if extra:
                frame.update(extra,base_m=g.spacing.tolist(),pic_seed=p.s.get('pic_seed',271828),pic_initial_seed=p.s.get('pic_initial_seed',271828))
            if self.frames and self.frames[-1]['step']==self.step:
                self.frames[-1] = frame
            else:
                self.frames.append(frame)
            # Retain the initial state plus the three most recent samples.
            if len(self.frames)>4:
                self.frames.pop(1)
        if coupled:
            import electron_cr
            electron_cr.advance(p.fluids,moments,extra,dt)
        return moments[:,4] if self.local else None

    def summary(self,p):
        if not self.local and not self.edges.size:
            return {}
        self.observe(p,True)
        return dict(edges_eV=self.edges.tolist(),frames=list(self.frames))
