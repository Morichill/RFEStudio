"""Running laboratory windows and electron-impact FWHM from STARK-B."""
import numpy as np
from scipy.constants import c,k

KERNELS = r"""
// One worker owns one histogram. No global atomics or host download.
__kernel void hist_expand(__global const double *src,__global double *dst,
                          __global const double *ratio,int N,int M,int dirs,int L){
    int i=get_global_id(0),start=i*M,mid=N/2;
    double r=ratio[(i/dirs)%L]*(M-1)/(N-1);
    for(int j=0;j<M;j++)dst[start+j]=0.;
    for(int j=0;j<N;j++){
        double x=clamp(M/2+(j-mid)*r,0.,(double)(M-1));
        int a=min((int)x,M-2);
        double y=src[i*N+j],t=x-a;
        dst[start+a]+=y*(1.-t);
        dst[start+a+1]+=y*t;
    }
}
"""


def validate(s):
    adaptive = s.get('gas_adaptive',False)
    tables = s.get('gas_stark',[])
    temp = s.get('gas_te_K',0.)
    if (type(adaptive)!=bool or not isinstance(tables,list) or len(tables)>2048
            or type(temp) not in (float,int) or not 0<=temp<=1.e10
            or (adaptive or tables) and not s.get('gas_local') or temp and not tables):
        raise ValueError('Для адаптации и STARK-B нужны локальные профили. Проверьте температуру электронов.')
    seen = {}
    for row in tables:
        if not (isinstance(row,list) and len(row) in (5,6) and
                all(type(x) in (int,float) and 1.e-30<=x<=1.e30 for x in row)):
            raise ValueError('STARK-B требует номер линии, N в см⁻³, λ в Å, T в К и We в Å.')
        line,n,wave,T,width,*C = row
        if line!=int(line) or line>len(s['gas_lines']) or width>=wave or not 1<=n<=1.e24 or T>1.e10:
            raise ValueError('Проверьте номер линии и FWHM STARK-B.')
        index = int(line)-1
        _,lo,hi,*_ = s['gas_lines'][index]
        if abs(wave*(hi-lo)/1.e8-1.)>.01:
            raise ValueError('Длина волны STARK-B отличается от перехода более чем на 1 %.')
        if s.get('gas_broadening') and s['gas_broadening'][index][1]:
            raise ValueError('Для табличной линии обнулите ручной коэффициент Штарка.')
        ref,temps = seen.setdefault(index,((n,wave,bool(C)),set()))
        if ref!=(n,wave,bool(C)) or T in temps:
            raise ValueError('Нужны одна плотность и длина волны на линию и разные температуры.')
        temps.add(T)
    edges = s.get('gas_photo_edges',[])
    if (not isinstance(edges,list) or len(edges)>64 or edges and not s.get('gas_photo')
            or any(type(x) not in (int,float) or not 0<x<=1.e6 for x in edges)
            or any(b<=a for a,b in zip(edges,edges[1:]))):
        raise ValueError('Для спектра фотоэлектронов задайте фотоионизацию и до 64 возрастающих границ в эВ.')


def tables(rows):
    groups = {}
    for line,density,wave,temp,width,*_ in rows:
        # FWHM in Angstrom -> HWHM in cm^-1 per electron/m^3.
        groups.setdefault(int(line)-1,[]).append((temp,5.e7*width/wave**2/(density*1.e6)))
    return {i:np.array(sorted(values),dtype=float).T for i,values in groups.items()}


def isolation(rows):
    groups = {}
    for line,_,_,temp,width,*C in rows:
        if C:
            groups.setdefault(int(line)-1,[]).append((temp,width,C[0]))
    return {i:np.array(sorted(values),dtype=float).T for i,values in groups.items()}


def update_stark(spec,p,local=None):
    spec.electric = None
    if not spec.stark:
        return
    count = p.electrons.sum()
    if not count:
        return
    active = p.electrons>0
    if local is None:
        T = spec.te or 2*p.ke/(3*k*count)
        temperatures = np.array([T])
    else:
        T = local
        temperatures = T[active]
    spec.temperatures = [min(temperatures.min(),spec.temperatures[0]),
                         max(temperatures.max(),spec.temperatures[1])]
    coeff = spec.params[:,5].copy()
    if local is not None or spec.isolation:
        density = p.electrons/p.grid.volume
    if local is not None:
        spec.electric = density[:,None]*coeff
    for i,(temps,widths) in spec.stark.items():
        value = np.interp(T,temps,widths)
        if local is None:
            coeff[i] = value
        else:
            spec.electric[:,i] = density*value
        if temperatures.min()<temps[0] or temperatures.max()>temps[-1]:
            spec.clamped[i] += 1
        if i in spec.isolation:
            t,w,C = spec.isolation[i]
            ratio = density*1.e-6*np.interp(T,t,w)/np.interp(T,t,C)
            spec.max_ratio[i] = max(spec.max_ratio[i],ratio.max())
            spec.violations[i] += int(np.count_nonzero(ratio>=1))
    if not np.array_equal(coeff,spec.params[:,5]):
        spec.params = spec.params.copy()
        spec.params[:,5] = coeff


def redistribute(data,ratio,nodes=None):
    # Linear deposition conserves both mass and first frequency moment.
    N = data.shape[-1]
    mid = N//2
    nodes = nodes or N
    result = np.zeros((*data.shape[:-1],nodes))
    for j,r in enumerate(ratio):
        for t in range(N):
            x = nodes//2+(t-mid)*r*(nodes-1)/(N-1)
            a = min(int(x),nodes-2)
            result[:,j,:,a] += data[:,j,:,t]*(1.-(x-a))
            result[:,j,:,a+1] += data[:,j,:,t]*(x-a)
    return result


def adjust(spec,g,card,fields,velocity):
    from line_transfer import profiles
    from local_lines import evaluate
    # A bound from gas maxima avoids a profile readback and is exact
    # for uniform fields. Only expand: shrinking would clip stored wings.
    _,_,limits = evaluate(spec,fields.max(axis=0,keepdims=True))
    sigma,gamma = limits[:,1],limits[:,3]
    needed = np.hypot(sigma,gamma)
    if spec.doppler:
        speed = np.array([np.abs(v).max() for v in velocity])
        needed += spec.centres*speed[spec.species]/(4*c)
    change = needed>spec.scale*(1+1.e-10)
    # Leave headroom for subsequent small fluctuations.
    scale = np.where(change,needed*1.125,spec.scale)
    if np.any(4*scale>=spec.centres):
        raise ValueError('Адаптивное окно пересекает нулевую частоту.')
    nodes = spec.nodes
    if spec.maximum:
        _,_,low = evaluate(spec,fields.min(axis=0,keepdims=True))
        # Two intervals per characteristic half-width; use the most
        # demanding line on the common tensor grid. Hysteresis on removal.
        required = 16*np.max(scale/np.hypot(low[:,0],low[:,2]))
        if required>(spec.maximum-1)*(1+1.e-10):
            spec.limited += 1
        while nodes<spec.maximum and required>(nodes-1)*(1+1.e-10):
            nodes = 2*nodes-1
        while nodes>spec.minimum and required<.4*(nodes-1):
            nodes = (nodes+1)//2
    if not change.any() and nodes==spec.nodes:
        return
    factor = scale/np.hypot(sigma,gamma)
    widths = np.where(change[:,None],np.column_stack((sigma*factor,gamma*factor)),spec.widths)
    window = dict(gas_widths=widths[:,0],gas_gamma=widths[:,1].tolist())
    new,bands,table = profiles(window,spec.centres,nodes)
    ratio = np.minimum(1.,spec.scale/new)
    L = len(new)
    spec.escaped = redistribute(spec.escaped.reshape(1,L,1,-1),ratio,nodes).ravel()
    if spec.previous is not None:
        if card:
            from kinetic_gpu import launch,I,P
            from photon_memory import buffers
            buf = P(card.static['line_ratio'])
            card.upload(buf,ratio,'hist_expand')
            launch(card,'hist_expand',g.n*L*spec.directions,*buffers(spec,card),buf,
                   I(spec.nodes),I(nodes),I(spec.directions),I(L))
            spec.slot = 1-spec.slot
        else:
            spec.history = redistribute(spec.history,ratio,nodes)
            spec.previous = spec.history.sum(axis=(2,3))
    if nodes!=spec.nodes:
        spec.resizes += 1
        spec.nodes,spec.bins = nodes,nodes*spec.directions
    spec.params = spec.params.copy()
    spec.params[:,6] = new
    spec.scale,spec.bands,spec.tables = new,bands,table
    spec.widths = widths.tolist()
    spec.expansions += change
