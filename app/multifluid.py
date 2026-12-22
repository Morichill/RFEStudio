"""Finite-volume neutral Euler fluids with advected bound states. SI internally."""
import numpy as np
from scipy.constants import k, h, c, physical_constants

# sigma = coefficient / (statistical weight * kinetic energy in joules)
OMEGA_UNIT = np.pi*physical_constants['Bohr radius'][0]**2*physical_constants['Rydberg constant times hc in J'][0]


def validate(s):
    lines = s.get('gas_lines',[])
    drift = s.get('gas_velocity',[])
    if not isinstance(lines,list) or not isinstance(drift,list):
        raise ValueError('Ожидаются таблицы переходов и скоростей.')
    feedback = s.get('gas_feedback',False)
    opacity = s.get('gas_opacity',[])
    if type(feedback)!=bool or not isinstance(opacity,list) or (opacity and (len(opacity)!=len(lines)
            or any(type(x) not in (int,float) or not 0<=x<=1.e-12 for x in opacity))):
        raise ValueError('Для каждой линии укажите сечение поглощения от 0 до 10⁻¹² м².')
    if type(s.get('gas_motion',False))!=bool or (s.get('gas_motion') and not feedback):
        raise ValueError('Для движущихся мишеней включите истощение и отдачу.')
    if feedback and not (s.get('ions') and (lines or drift)):
        raise ValueError('Для отдачи нужны подвижные ионы и раздельные газы.')
    auto = s.get('gas_auto',False)
    angle = s.get('gas_angle',0.)
    if type(auto)!=bool or auto and not lines or type(angle) not in (float,int) or not -1<=angle<=1:
        raise ValueError('Для автоширины нужны переходы. Угловая корреляция задаётся от −1 до 1.')
    if angle and not s.get('gas_prd'):
        raise ValueError('Для угловой корреляции включите память частоты.')
    widths = s.get('gas_widths',[])
    if auto and isinstance(widths,list) and not widths:
        widths = [0.]*len(lines)
    nodes = s.get('gas_nodes',17)
    if not isinstance(widths,list) or type(nodes)!=int or nodes not in (9,17,33):
        raise ValueError('Для профиля задайте список ширин и 9, 17 или 33 узла.')
    if widths and not (len(widths)==len(lines)==len(opacity)<=16):
        raise ValueError('Задайте σ и сечение для каждого из не более 16 переходов.')
    gamma = s.get('gas_gamma',[])
    prd = s.get('gas_prd',0.)
    cascade = s.get('gas_cascade',[])
    if (type(prd) not in (float,int) or not 0<=prd<=1 or type(s.get('gas_doppler',False))!=bool
            or not isinstance(gamma,list) or gamma and len(gamma)!=len(widths)
            or (prd or s.get('gas_doppler')) and not widths):
        raise ValueError('Проверьте σ, полуширины γ и долю когерентного рассеяния от 0 до 1.')
    if not isinstance(cascade,list) or cascade and not (lines and feedback):
        raise ValueError('Для каскадов нужны обратная связь и таблица переходов.')
    lifetime = s.get('gas_memory_ns',0.)
    if type(lifetime) not in (int,float) or not 0<=lifetime<=1.e15 or lifetime and not prd:
        raise ValueError('Для частотной памяти требуется PRD и неотрицательное время корреляции.')
    local = s.get('gas_local',False)
    broad = s.get('gas_broadening',[])
    if (type(local)!=bool or local and not auto or not isinstance(broad,list)
            or broad and (not local or len(broad)!=len(lines)
            or any(not isinstance(row,list) or len(row)!=2
                   or any(type(x) not in (float,int) or not 0<=x<=limit
                          for x,limit in zip(row,(1.e-12,1.e6))) for row in broad))):
        raise ValueError('Локальный расчёт требует автоширин и пары коэффициентов на линию либо пустой таблицы.')
    for key in ('gas_continuum','gas_photo'):
        continuum = s.get(key,[])
        if (not isinstance(continuum,list) or continuum and (len(continuum)!=len(cascade) or len(cascade)>16
                or any(not isinstance(row,list) or len(row)!=len(s.get('neutral_gases',[]))
                       or any(type(x) not in (float,int) or not 0<=x<=1.e-12 for x in row) for row in continuum))):
            raise ValueError('Континуум требует до 16 строк захвата и по одному сечению на газ в каждой строке.')
    import spectral_window
    if not lines and not drift:
        spectral_window.validate(s)
        return
    gases = s.get('neutral_gases',[])
    if not gases or s.get('cr_transition') or not s.get('pic_heat') or not s.get('mcc'):
        raise ValueError('Для отдельных газов задайте смесь PIC-MCC, теплообмен и ноль в поле одиночного перехода CR.')
    def valid(row,n):
        return isinstance(row,list) and len(row)==n and all(type(x) in (int,float) and np.isfinite(x) for x in row)
    if not isinstance(drift,list) or drift and (len(drift)!=len(gases) or
            any(not valid(v,3) or max(map(abs,v))>1.e6 for v in drift)):
        raise ValueError('Для каждого газа нужны три компоненты скорости до 10⁶ м/с.')
    if not isinstance(lines,list) or len(lines)>256 or any(row[0]<=0 for row in gases):
        raise ValueError('Нужны положительные концентрации и до 256 переходов.')
    seen,weights = set(),{}
    for row in lines:
        if not valid(row,7):
            raise ValueError('Формат перехода газа — номер, два уровня, два веса, A, Ω.')
        j,l,u,a,b,A,omega = row
        if not (j==int(j) and 1<=j<=len(gases) and 0<=l<u<=1.e9 and
                int(a)==a and int(b)==b and 1<=min(a,b)<=max(a,b)<=1.e6 and 0<=A<=1.e18 and 0<=omega<=1.e8):
            raise ValueError('Проверьте номер газа, уровни, веса и коэффициенты CR.')
        if (j,l,u) in seen or weights.setdefault((j,l),a)!=a or weights.setdefault((j,u),b)!=b:
            raise ValueError('Повтор перехода или разные веса одного уровня.')
        seen.add((j,l,u))
    spectral_window.validate(s)
    for width,(_,l,u,*_) in zip(widths,lines):
        if type(width) not in (float,int) or not (0<=width<(u-l)/4 and (auto or width>0)):
            raise ValueError('Ширина σ должна быть положительной и меньше четверти волнового числа.')
    for w,y,(_,l,u,*_) in zip(widths,gamma,lines):
        if type(y) not in (float,int) or not 0<=y<(u-l)/4 or 4*np.hypot(w,y)>=u-l:
            raise ValueError('Проверьте полуширину γ и положительность частот профиля.')
    shares = np.zeros(len(gases))
    used = set()
    decays = {(j,l) for j,l,*_ in lines if l==0}
    for j,l,u,_,_,A,_ in sorted(lines,key=lambda row:row[2]):
        if A and (j,l) in decays:
            decays.add((j,u))
    for row in cascade:
        if not valid(row,3):
            raise ValueError('Каскад задаётся строками из номера газа, уровня и доли захвата.')
        j,x,f = row
        if (j,x) not in decays or x<=0 or (j,x) in used or not 0<f<=1:
            raise ValueError('Нужен уникальный возбуждённый уровень с путём распада и долей от 0 до 1.')
        used.add((j,x))
        idx = int(j)-1
        shares[idx] += f
        if shares[idx]>1 or x*100*h*c>=gases[idx][3]*1.602176634e-19:
            raise ValueError('Доли превышают единицу или уровень выше порога ионизации.')
    if lines and any((j,0) not in weights for j in range(1,len(gases)+1)):
        raise ValueError('Для каждого газа задайте хотя бы один переход с основного уровня 0.')
    connected = {(j,0) for j,_ in weights}
    for j,l,u in sorted(seen):
        if (j,l) not in connected:
            raise ValueError('Все уровни должны быть связаны с основным состоянием.')
        connected.add((j,u))
    if s.get("gas_cr_tolerances"):
        layout(s)


def level_weights(s,levels):
    rows = s.get('gas_cr_tolerances',[])
    if not isinstance(rows,list) or (rows and not (s.get('gas_cr_levels') and s.get('gas_cr_tol'))):
        raise ValueError('Для таблицы допусков включите контроль каждого уровня и задайте общий допуск.')
    factors = np.ones(len(levels))
    seen = set()
    for row in rows:
        if not isinstance(row,list) or len(row)!=3 or any(type(x) not in (int,float) for x in row):
            raise ValueError('Задайте номер газа, уровень в см⁻¹ и допуск.')
        g,E,t = row
        key = (g-1,E)
        if key in seen or key not in levels or not 1.e-15<=t<=1:
            raise ValueError('Для каждого уровня укажите один допуск 10⁻¹⁵…1. Проверьте газ и энергию.')
        seen.add(key)
        factors[levels.index(key)] = s['gas_cr_tol']/t
    return factors


def layout(s):
    # All edges of one species share a unique population per energy.
    levels = sorted({(int(j)-1,x) for j,l,u,*_ in s.get('gas_lines',[]) for x in (l,u)})
    idx = {x:i for i,x in enumerate(levels)}
    edges = []
    for j,l,u,a,b,A,omega in s.get('gas_lines',[]):
        j = int(j)-1
        edges.append((j,idx[j,l],idx[j,u],100*h*c*(u-l),OMEGA_UNIT*omega/a,OMEGA_UNIT*omega/b,A))
    level_weights(s,levels)
    return levels,edges


def propagated_covariance(s):
    """Propagate the labeled level matrix to transitions covered by it."""
    from scipy.constants import e
    spec = s.get('gas_cov_matrix')
    if not spec:
        return None
    if not isinstance(spec,dict) or not isinstance(spec.get('levels'),list):
        raise ValueError('Укажите уровни и матрицу ковариаций.')
    labels = [tuple(row) for row in spec['levels']]
    lines = s.get('gas_lines',[])
    known = {(gas,x) for gas,lo,hi,*_ in lines for x in (lo,hi)}
    index = {label:i for i,label in enumerate(labels)}
    n = len(index)
    matrix = np.asarray(spec.get('matrix'),dtype=float)
    if (len(labels)!=n or not 1<=n<=512 or any(label not in known for label in labels)
        or matrix.shape!=(n,n) or not np.isfinite(matrix).all()):
        raise ValueError('Матрица должна соответствовать уникальным уровням выбранных переходов.')
    scale = abs(matrix).max()
    norm = matrix/scale if scale else matrix
    if not np.allclose(norm,norm.T,rtol=0.,atol=1.e-12) or np.any(matrix.diagonal()<0):
        raise ValueError('Матрица ковариаций должна быть симметричной с неотрицательной диагональю.')
    norm = .5*(norm+norm.T)
    if np.linalg.eigvalsh(norm)[0]<-1.e-10:
        raise ValueError('Матрица ковариаций должна быть положительно полуопределённой.')
    selected,lower,upper = [],[],[]
    for i,(gas,lo,hi,*_) in enumerate(lines,1):
        a,b = index.get((gas,lo)),index.get((gas,hi))
        if a is not None and b is not None:
            selected.append(i)
            lower.append(a)
            upper.append(b)
    ll,uu = np.ix_(lower,lower),np.ix_(upper,upper)
    lu,ul = np.ix_(lower,upper),np.ix_(upper,lower)
    covariance = (norm[uu]+norm[ll]-norm[lu]-norm[ul])*((100*h*c/e)**2*scale)
    return dict(lines=selected,matrix_eV2=covariance.tolist())


def transition_intervals(s, covariance=None):
    """Absolute matching windows as conservative bounds, not standard deviations."""
    from dcs import windows
    from scipy.constants import e
    bounds = windows(s)
    common = s.get('gas_level_uncertainty',0.)
    unit = 100*h*c/e
    sigma_matrix = {} if covariance is None else {
        line: np.sqrt(max(0.,row[i]))
        for i,(line,row) in enumerate(zip(covariance['lines'],covariance['matrix_eV2']))
    }
    result = []
    for line,(gas,lo,hi,*_) in enumerate(s.get('gas_lines',[]),1):
        a,b = bounds.get((gas,lo),common),bounds.get((gas,hi),common)
        gap = (hi-lo)*unit
        width = (a+b)*unit
        sigma = None
        for index,u,v,cov in s.get('gas_line_cov',[]):
            if line==index:
                sigma = unit*np.sqrt(max(0.,u*u+v*v-2*cov))
        result.append(dict(sigma_eV=sigma_matrix.get(line,sigma),gas=gas,line=line,lower_cm1=lo,upper_cm1=hi,
                           lower_bound_cm1=a,upper_bound_cm1=b,energy_eV=gap,
                           error_bound_eV=width,min_eV=max(0.,gap-width),max_eV=gap+width,
                           unresolved=bool(hi-lo<=a+b)))
    return result


def transverse(box,ids,src,j,neighbor,axis,total):
    """Project a coarse neighbour's fraction onto the fine cell's normal."""
    parent = box[j]
    width = parent[3]
    coarse = box[neighbor]
    norm = src[neighbor].sum()
    if norm<=0:
        return None
    diff = src[neighbor,1:]*(total/norm)-src[j,1:]
    shift = (coarse[:3]-parent[:3]+.5*(coarse[3]-width))/width
    for d in range(3):
        if d==axis or shift[d]==0:
            continue
        point = parent[:3].copy()
        point[d] ^= width
        if point[d]>=ids.shape[2-d]:
            return None
        sibling = ids[tuple(point[::-1])]
        if box[sibling,3]==width:
            norm = src[sibling].sum()
            if norm<=0:
                return None
            value = src[sibling,1:]*(total/norm)
        elif box[sibling,3]<width:
            # Average fractions, not densities, over the complete virtual sibling.
            block = ids[tuple(slice(x,x+width) for x in point[::-1])]
            leaves,volumes = np.unique(block,return_counts=True)
            norms = src[leaves].sum(1)
            if np.any(norms<=0) or block.size!=width**3:
                return None
            value = volumes@(src[leaves,1:]*(total/norms[:,None]))/block.size
        else:
            return None
        side = 1 if point[d]>parent[d] else -1
        diff -= shift[d]*side*(value-src[j,1:])
    return diff/shift[axis]


def weighted_slopes(box, ids, src, j):
    parent = box[j]
    width = parent[3]
    samples, weights = [], []
    for axis, size in enumerate(ids.shape[::-1]):
        for offset in (-1, width):
            index = parent[axis]+offset
            if not 0 <= index < size:
                continue
            face = [slice(x,x+width) for x in parent[:3]]
            face[axis] = index
            neighbors, area = np.unique(ids[tuple(face[::-1])], return_counts=True)
            samples.extend(neighbors)
            weights.extend(area)
    neighbors = box[samples]
    delta = (neighbors[:,:3]-parent[:3]+.5*(neighbors[:,3:]-width))/width
    totals = src[samples].sum(1)
    valid = totals>0
    delta = delta[valid]
    weights = np.sqrt(np.asarray(weights)[valid]/np.sum(delta**2,axis=1))
    diff = src[np.asarray(samples,dtype=int)[valid],1:]*(src[j].sum()/totals[valid,None])-src[j,1:]
    gradient,_,rank,_ = np.linalg.lstsq(weights[:,None]*delta,weights[:,None]*diff,rcond=1e-10)
    return gradient.T if rank==3 else np.zeros((src.shape[1]-1,3))


def prolong(box,ids,cells,src,dst,progress=None,weighted=False):
    """Minmod of excited fractions, with the ground state closing the sum."""
    for i,child in enumerate(cells):
        if progress and i%1024==0:
            progress()
        j = ids[tuple(child[2::-1])]
        parent = box[j]
        w = parent[3]
        if w<=child[3] or src.shape[1]<2:
            continue
        total = src[j].sum()
        if total<=0:
            continue
        slopes = np.zeros((src.shape[1],3))
        if weighted:
            slopes[1:] = weighted_slopes(box,ids,src,j)
        for axis,size in enumerate(() if weighted else ids.shape[::-1]):
            if parent[axis]==0 or parent[axis]+w==size:
                continue
            sides = []
            for sign in (-1,1):
                # Integrate over the contact face. Each finest pixel has equal area.
                face = [slice(x,x+w) for x in parent[:3]]
                face[axis] = parent[axis]+(w if sign>0 else -1)
                tile = ids[tuple(face[::-1])]
                first = tile[0,0]
                if box[first,3]>w:
                    sides.append(transverse(box,ids,src,j,first,axis,total))
                    continue
                if box[first,3]==w:
                    den = src[first].sum()
                    if den<=0:
                        break
                    sides.append(sign*(src[first,1:]*(total/den)-src[j,1:]))
                    continue
                neighbors,areas = np.unique(tile,return_counts=True)
                widths = box[neighbors,3]
                sums = src[neighbors].sum(1)
                if np.any(sums<=0):
                    break
                values = src[neighbors,1:]*(total/sums[:,None])
                distance = areas@(.5*(1.+widths/w))
                sides.append(sign*(areas@(values-src[j,1:]))/distance)
            if len(sides)<2 or all(v is None for v in sides):
                continue
            u,v = sides
            if u is None:
                u = v
            if v is None:
                v = u
            slopes[1:,axis] = np.where(u*v>0,np.sign(u)*np.minimum(abs(u),abs(v)),0.)
        slopes[0] = -slopes[1:].sum(0)
        bound = .5*np.abs(slopes).sum(1)
        alpha = np.divide(src[j],bound,out=np.ones_like(bound),where=bound>0).min(initial=1.)
        shift = (child[:3]-parent[:3]+.5*(child[3]-w))/w
        dst[i] = src[j]+alpha*(slopes@shift)


def stride(s):
    levels,edges = layout(s)
    return 16 if not (edges or s.get('gas_velocity')) else 20+2*(len(levels)+len(edges))+48*int(s.get("gas_feedback",False))


def primitive(q):
    v = q[:,1:4]/q[:,:1]
    p = (2./3.)*(q[:,4]-.5*np.sum(v*q[:,1:4],axis=1))
    if np.any(p<=0) or np.any(q[:,0]<=0) or not np.isfinite(q).all():
        raise ArithmeticError('Нарушена положительность отдельного газа. Сократите шаг.')
    return v,p,np.sqrt((5./3.)*p/q[:,0])


def flux(g,q,v,p,sound):
    # Local Lax-Friedrichs with specular ghost states on all outer faces.
    a,b,d = g.a,g.b,g.axis
    b = np.where(g.open,a,b)
    va = g.sign*v[a,d]
    vb = np.where(g.open,-va,g.sign*v[b,d])
    speed = np.maximum(abs(va)+sound[a],abs(vb)+sound[b])
    F = .5*((va+speed)[:,None]*q[a]+(vb-speed)[:,None]*q[b])
    rows = np.arange(len(d))
    F[rows,1+d] += .5*g.sign*(p[a]+p[b])
    F[:,4] += .5*(va*p[a]+vb*p[b])
    wall = np.flatnonzero(g.open)
    F[wall] = 0.
    F[wall,1+d[wall]] = g.sign[wall]*(p[a[wall]]+q[a[wall],0]*va[wall]*(va[wall]+speed[wall]))
    return g.incidence@F/g.volume[:,None]


class Fluids:
    def __init__(self,p):
        self.p = p
        self.levels,self.edges = layout(p.s)
        self.indices = [np.array([i for i,(g,_) in enumerate(self.levels) if g==j],int)
                        for j in range(len(p.targets))]
        self.line_covariance = propagated_covariance(p.s)
        self.energy = np.array([x*100*h*c for _,x in self.levels])
        self.q = []
        g = p.grid
        drifts = p.s.get('gas_velocity') or [[0.,0.,0.]]*len(p.targets)
        for j,row in enumerate(p.s['neutral_gases']):
            n,T = row[0],row[10] if len(row)>10 else 300.
            v = np.array(drifts[j])
            q = np.zeros((g.n,5+len(self.indices[j])))
            q[:,0] = n*p.masses[j]
            q[:,1:4] = q[:,:1]*v
            q[:,4] = 1.5*n*k*T+.5*q[:,0]*(v@v)
            if self.edges:
                q[:,5],q[:,6] = n*(1-row[8]),n*row[8]
            self.q.append(q)
        self.capture_levels = [(int(j)-1,self.levels.index((int(j)-1,x)),f)
                               for j,x,f in p.s.get('gas_cascade',[])]
        self.spectrum = None
        if p.s.get('gas_widths') or p.s.get('gas_auto'):
            from redistribution import Spectrum
            self.spectrum = Spectrum(p.s,self.edges,p.masses,self.line_covariance)
            start = np.cumsum([len(self.q)+1]+[q.shape[1] for q in self.q])
            self.spectrum.offsets = np.array([start[j] for j in self.spectrum.species],float)
        self.restart()

    def totals(self):
        V = self.p.grid.volume
        return np.array([sum(V@q[:,4] for q in self.q),
                         sum(V@(q[:,5:]@self.energy[ids]) for q,ids in zip(self.q,self.indices))])

    def restart(self):
        if self.spectrum:
            self.spectrum.restart()
        from electron_spectra import Diagnostics
        self.electron_diag = Diagnostics(self.p.s)
        self.captured = np.zeros(len(self.capture_levels))
        self.binding = self.continuum = 0.
        self.continuum_heat = np.zeros((len(self.capture_levels),len(self.q)))
        self.photo_counts = np.zeros_like(self.continuum_heat)
        self.photo_energy = np.zeros_like(self.continuum_heat)
        self.photo_edges = np.asarray(self.p.s.get('gas_photo_edges',[]),float)
        self.photo_hist = np.zeros((len(self.q),len(self.photo_edges)+1,2))
        self.photo_excess = np.zeros(len(self.q))
        self.continuum_emitted = np.zeros(len(self.capture_levels))
        self.start = self.totals()
        self.reabsorbed = np.zeros(len(self.edges))
        self.absorbed_J = self.exchange_J = 0.
        self.ionized = np.zeros(len(self.q))
        self.returned = np.zeros(len(self.q))
        self.impulse = np.zeros((len(self.q),3))
        self.starved = 0.
        self.events = np.zeros((len(self.edges),3))
        self.leaf_trials = self.leaf_boxes = None
        self.cr_causes = np.zeros(7,np.int64)
        self.cr_map = np.zeros((self.p.grid.parents,8),np.int64) if self.p.s.get('gas_cr_map') else None
        self.cr_limited = self.cr_retries = self.cr_floor = self.cr_gpu = 0
        self.cr_work = self.cr_error = 0.
        self.cr_error_floor = 0
        self.cr_steps = self.cr_mid = self.cr_queued = 0
        self.cr_syncs = self.cr_amr = self.cr_reuse = 0
        self.amr_ready = None
        self.cr_energy_usage = self.cr_energy_error = 0.
        self.cr_energy_floor = 0
        self.cr_component_J = np.zeros(len(self.q))
        self.cr_min = 1.
        self.eedf_counts = np.zeros((len(self.edges),2))
        self.radiation = self.unresolved = 0.
        self.steps = 0

    def remap(self,move,topology=None):
        self.amr_ready = None
        if self.spectrum:
            from photon_memory import remap
            remap(self.spectrum,self.p.grid,move)
        original = self.q
        fields = move(np.column_stack(self.q))
        self.q = np.split(fields,np.cumsum([x.shape[1] for x in self.q])[:-1],axis=1)

        if topology is not None and self.p.s.get('gas_amr_linear'):
            for old,new in zip(original,self.q):
                prolong(*topology,self.p.grid.cells,old[:,5:],new[:,5:],getattr(self,'progress',None),self.p.s.get('gas_amr_wls',False))

    def exchange(self,dt):
        # Local Maxwellian closure. Each pair conserves momentum and total energy.
        rows = self.p.s['neutral_gases']
        for i,x in enumerate(self.q):
            for j,y in enumerate(self.q[:i]):
                if min(len(rows[i]),len(rows[j]))<14:
                    continue
                sigma,inelastic = np.sqrt(np.array(rows[i][11:13])*rows[j][11:13])
                if not (sigma or inelastic):
                    continue
                a,b = self.p.masses[[i,j]]
                r,s = x[:,0],y[:,0]
                u,P,_ = primitive(x)
                v,Q,_ = primitive(y)
                mu = a*b/(a+b)
                drift = ((u-v)**2).sum(axis=1)
                theta = mu*(P/r+Q/s+drift/3)
                encounters = dt*(r/a)*(s/b)*np.sqrt(8*theta/(np.pi*mu))
                rate = encounters*sigma*mu*(1/r+1/s)
                decay = -np.expm1(-rate)
                impulse = (v-u)*(decay/(1/r+1/s))[:,None]
                x[:,1:4] += impulse
                y[:,1:4] -= impulse
                dissipated = .5*drift*decay*(2-decay)/(1/r+1/s)
                cx,cy = 1.5*k*r/a,1.5*k*s/b
                transfer = (1.5*P/cx-1.5*Q/cy)*(-np.expm1(-encounters*sigma*4*k*mu/(a+b)*(1/cx+1/cy)))/(1/cx+1/cy)
                ex = 1.5*P-transfer+dissipated*b/(a+b)
                ey = 1.5*Q+transfer+dissipated*a/(a+b)
                if inelastic:
                    from scipy.constants import e
                    gap = .5*(rows[i][13]+rows[j][13])*e
                    t = gap/theta
                    loss = encounters*inelastic*gap*(1+t)*np.exp(-t)
                    if np.any(loss>=np.minimum(ex*(a+b)/b,ey*(a+b)/a)):
                        raise ArithmeticError('Уменьшите шаг неупругого обмена нейтралов.')
                    self.unresolved += self.p.grid.volume@loss
                    ex -= loss*b/(a+b)
                    ey -= loss*a/(a+b)
                x[:,4] = ex+.5*(x[:,1:4]**2).sum(axis=1)/r
                y[:,4] = ey+.5*(y[:,1:4]**2).sum(axis=1)/s

    def gpu_step(self,card,dt):
        from kinetic_gpu import launch
        from particle_gpu import P,I
        import ctypes as ct
        g = self.p.grid
        offsets = np.cumsum([0]+[q.shape[1] for q in self.q])
        fields = np.column_stack(self.q)
        data = np.r_[offsets,fields.ravel()]
        if (data.nbytes>card.static_sizes['fluid_in'] or fields.nbytes>card.static_sizes['fluid_out']
                or card.amr_owner() is not g.ids):
            raise ValueError('Проверьте резерв и сетку отдельных газов на GPU.')
        src,dst,csr,faces,grid = (P(card.static[x]) for x in ('fluid_in','fluid_out','amr_csr','subfaces','pic_grid'))
        card.upload(src,data,'amr_fluid')
        if self.spectrum:
            from photon_memory import device_step
            device_step(self.spectrum,g,card,src,csr,faces,grid,fields.shape[1],dt)
        launch(card,'amr_fluid',g.n*len(self.q),src,dst,csr,faces,grid,I(g.n),I(fields.shape[1]),I(len(self.q)),ct.c_double(dt))
        card.read(dst,0,fields,'amr_fluid')
        self.q = np.split(fields,offsets[1:-1],axis=1)

    def advance(self,dt,progress,card=None):
        g = self.p.grid
        self.card,self.progress = card,progress
        self.eedf_counts.fill(0.)
        local_te = self.electron_diag.observe(self.p,dt=dt)
        self.amr_ready = None
        self.electron_diag.step += 1
        self.electron_diag.time += dt
        time = dt
        for step in range(65536):
            if step%16==0 and progress:
                progress()
            state = [primitive(q) for q in self.q]
            rate = max(np.max(np.sum((abs(v)+a[:,None])/np.asarray(g.width).T,axis=1))
                       for v,_,a in state)
            tau = min(time,.42/rate)
            if card:
                self.gpu_step(card,tau)
            else:
                if self.spectrum:
                    from photon_memory import advect
                    advect(self.spectrum,g,state,tau,progress)
                for q,values in zip(self.q,state):
                    q += tau*flux(g,q,*values)
            self.exchange(tau)
            self.steps += 1
            time -= tau
            if time<=0:
                break
        else:
            raise ValueError('Слишком много подшагов нейтралов. Сократите шаг газа.')
        # Frozen upper states, competing spontaneous branches with a common lifetime.
        b = self.p.bath
        N = len(self.levels)
        for j,(q,ids) in enumerate(zip(self.q,self.indices)):
            primitive(q)
            b[:,16+j] = q[:,0]/self.p.masses[j]
            b[:,20+ids] = q[:,5:]*g.volume[:,None]
        total = np.zeros(N)
        for _,_,u,_,_,_,A in self.edges:
            total[u] += A
        change = np.zeros((g.n,N))
        opacity = self.p.s.get('gas_opacity',[])
        pump = np.zeros_like(change)
        source = np.zeros((g.n,len(self.edges))) if self.spectrum else None
        for i,(_,l,u,gap,_,_,A) in enumerate(self.edges):
            if A:
                number = b[:,20+u]*(-np.expm1(-total[u]*dt))*(A/total[u])
                change[:,l] += number
                change[:,u] -= number
                self.events[i,2] += number.sum()
                if self.spectrum:
                    source[:,i] = number
                    continue
                escaped = number.sum()
                if opacity and opacity[i] and escaped:
                    from trapping import absorb
                    if progress:
                        progress()
                    absorbed = absorb(g,number,b[:,20+l]/g.volume*opacity[i],card)
                    if np.any(absorbed>np.maximum(0.,b[:,20+l]+pump[:,l])*(1.+1.e-12)):
                        raise ArithmeticError('Поглощение исчерпало нижний уровень. Уменьшите шаг газа.')
                    pump[:,l] -= absorbed
                    change[:,u] += absorbed
                    self.reabsorbed[i] += absorbed.sum()
                    self.absorbed_J += absorbed.sum()*gap
                    escaped -= absorbed.sum()
                self.radiation += max(0.,escaped)*gap
        if self.spectrum and not source.any() and not self.spectrum.lifetime:
            self.spectrum.forget()
        if self.spectrum and (source.any() or self.spectrum.lifetime or self.spectrum.local):
            from local_lines import gas_fields
            from spectral_window import update_stark
            update_stark(self.spectrum,self.p,local_te,card)
            kappa = np.column_stack([b[:,20+l]/g.volume*opacity[i] for i,(_,l,*_) in enumerate(self.edges)])
            velocity = [q[:,1:4]/q[:,:1] for q in self.q]
            received,thermal,escaped = self.spectrum.solve(g,source,kappa,card,progress,
                dt=dt,fields=gas_fields(self) if self.spectrum.local else None,
                velocity=velocity,upper=b[:,[20+edge[2] for edge in self.edges]])
            self.radiation += escaped
            for i,(j,l,u,gap,*_) in enumerate(self.edges):
                amount = received[:,i]
                pump[:,l] -= amount
                change[:,u] += amount
                self.reabsorbed[i] += amount.sum()
                self.absorbed_J += amount.sum()*gap+thermal[:,i].sum()+self.spectrum.emission[i]
                self.q[j][:,4] += thermal[:,i]/g.volume
            if np.any(-pump>b[:,20:20+N]*(1.+1.e-12)):
                raise ArithmeticError('Поглощение исчерпало нижний уровень. Уменьшите шаг газа.')
            for q in self.q:
                primitive(q)
        change += pump
        b[:,20:20+N] += change
        if np.any(b[:,20:20+N]<-1.e-11*np.maximum(1.,b[:,20:20+N].sum(axis=1,keepdims=True))):
            raise ArithmeticError('Уменьшите шаг газовой кинетики для совместного распада и поглощения.')
        np.maximum(b[:,20:20+N],0.,out=b[:,20:20+N])
        if getattr(self.p,'feedback',False):
            for j,(q,ids) in enumerate(zip(self.q,self.indices)):
                pool = self.pool(j)
                pool[:,0] = 20+ids[0] if N else 0
                pool[:,1] = (q[:,0]/self.p.masses[j])*g.volume
                pool[:,6:9] = q[:,1:4]/q[:,:1]
                pool[:,9] = 2*q[:,4]/q[:,0]

    def pool(self,j):
        start = self.p.stride-48+12*j
        return self.p.bath[:,start:start+12]

    def capture(self,cell,electrons,ions):
        # Only the last captured electron creates a neutral. The consumed
        # electron weight equals the heavy-particle weight even for local pairs.
        from scipy.constants import m_e
        a = self.p.data
        for j in range(len(self.q)):
            take = self.p.kind[ions]==j
            if not take.any():
                continue
            out = self.pool(j)
            site = cell[take]
            x,y = electrons[take],ions[take]
            ve,vi = a[x,3:6],a[y,11:14]
            w,m = a[y,7],self.p.masses[j]
            np.add.at(out[:,11],site,w)
            np.add.at(out[:,3:6],site,w[:,None]*(m_e*ve+m*vi))
            np.add.at(out[:,10],site,.5*w*(m_e*(ve*ve).sum(axis=1)+m*(vi*vi).sum(axis=1)))

    def reserve(self,j,cell,weight):
        pool = self.pool(j)
        at = int(pool[cell,0])
        if at:
            v = self.p.bath[cell]
            if v[at+len(self.levels)]+weight>v[at]:
                return False
        if pool[cell,2]+weight>=pool[cell,1]:
            return False
        if at:
            v[at+len(self.levels)] += weight
        pool[cell,2] += weight
        return True

    def finish(self,w):
        self.amr_ready = None
        N = len(self.levels)
        b = self.p.bath
        for i,(_,l,u,gap,*_) in enumerate(self.edges):
            start = 20+2*N+2*i
            # Matrix events have already changed q before advection and emission.
            # Only discrete MCC events still require a population update.
            if self.p.s.get('gas_eedf_cr'):
                a = self.eedf_counts[i]
                self.events[i,:2] += a
                w.cr_counts += a
                w.cr_J += (a[0]-a[1])*gap
            counts = b[:,start:start+2]
            diff = counts[:,0]-counts[:,1]
            b[:,20+l] -= diff
            b[:,20+u] += diff
            self.events[i,:2] += counts.sum(axis=0)
            w.cr_counts += counts.sum(axis=0)
            w.cr_J += diff.sum()*gap
        if getattr(self.p,'feedback',False):
            V = self.p.grid.volume
            self.starved += b[:,0].sum()
            cross = self.p.s.get('gas_continuum')
            if not cross and self.p.s.get('gas_photo'):
                cross = [[0.]*len(self.q) for _ in self.capture_levels]
            emit = np.zeros((len(self.capture_levels),len(V))) if cross else None
            for j,(q,ids) in enumerate(zip(self.q,self.indices)):
                pool = self.pool(j)
                lost = pool[:,2]-pool[:,11]
                self.returned[j] += pool[:,11].sum()
                if N:
                    b[:,20+ids[0]] -= lost
                    for index,(species,target,share) in enumerate(self.capture_levels):
                        if species!=j:
                            continue
                        number = share*pool[:,11]
                        b[:,20+ids[0]] -= number
                        b[:,20+target] += number
                        self.captured[index] += number.sum()
                        binding = number.sum()*self.p.s['neutral_gases'][j][3]*1.602176634e-19
                        self.binding += binding
                        energy = self.p.s['neutral_gases'][j][3]*1.602176634e-19-self.energy[target]
                        self.continuum += number.sum()*energy
                        self.continuum_emitted[index] += number.sum()*energy
                        if cross:
                            emit[index] = number*energy
                self.ionized[j] += pool[:,2].sum()
                self.impulse[j] += pool[:,3:6].sum(axis=0)
                q[:,0] -= lost*self.p.masses[j]/V
                q[:,1:4] += pool[:,3:6]/V[:,None]
                q[:,4] += pool[:,10]/V
                self.exchange_J += pool[:,10].sum()
                primitive(q)
            if cross and emit.any():
                from trapping import deposit_continuum
                old_photo = self.photo_energy.sum()
                heat = deposit_continuum(self,emit,np.asarray(cross))
                self.continuum_heat += heat
                self.continuum -= heat.sum()+(self.photo_energy.sum()-old_photo)
        for q,ids in zip(self.q,self.indices):
            q[:,5:] = np.maximum(0.,b[:,20+ids])/self.p.grid.volume[:,None]

    def budget(self):
        thermal,internal = self.totals()-self.start
        return dict(thermal_change_J=thermal,internal_J=internal+self.unresolved,
                    unresolved_J=self.unresolved,radiation_J=self.radiation,
                    capture_binding_J=self.binding,free_bound_J=self.continuum)

    def record_retries(self,idx,retries,causes):
        # A leaf never crosses a base cell. Retain the original location across remeshing.
        self.cr_causes += causes.sum(1).astype(np.int64)
        self.cr_retries += int(retries.sum())
        if self.cr_map is not None:
            rows = self.p.grid.parent[idx]
            np.add.at(self.cr_map,rows,np.column_stack((retries,causes.T)).astype(np.int64))

    def retry_map(self):
        if self.cr_map is None:
            return None
        grid = self.p.grid
        if not np.array_equal(self.cr_map.sum(0),np.r_[self.cr_retries,self.cr_causes]):
            raise ArithmeticError('Карта дробления CR расходится со счётчиками.')
        return dict(shape_zyx=list(map(int,grid.shape)),spacing_m=list(map(float,grid.spacing)),
                    columns=['retries','reservoir','population','energy']+
                            ['gas_'+str(j+1) for j in range(len(self.q))],
                    counts=self.cr_map[:,:4+len(self.q)].tolist())

    def summary(self):
        g = self.p.grid
        components = []
        for j,(q,ids) in enumerate(zip(self.q,self.indices)):
            v,p,_ = primitive(q)
            n = q[:,0]/self.p.masses[j]
            components.append(dict(gas=j+1,cr_recoil_J=self.cr_component_J[j],atoms=g.volume@n,mass_kg=g.volume@q[:,0],
                levels_cm=[self.levels[i][1] for i in ids],populations=(g.volume@q[:,5:]).tolist(),
                fields=np.column_stack((n,v,p/(n*k),p)).tolist()))
        causes = dict(reservoir=int(self.cr_causes[0]),population=int(self.cr_causes[1]),
                      energy=int(self.cr_causes[2]),gas_energy=self.cr_causes[3:3+len(self.q)].tolist())
        return dict(self.budget(),leaf_pitch_m=float(self.p.grid.spacing[0]/self.p.grid.factor) if self.leaf_trials is not None else None,leaf_trials=None if self.leaf_trials is None else np.column_stack((self.leaf_boxes,self.leaf_trials)).tolist(),cr_retry_map=self.retry_map(),transition_intervals=transition_intervals(self.p.s,self.line_covariance),
                    transition_covariance=self.line_covariance,
                    cr_retry_causes=causes,cr_retries=self.cr_retries,cr_min_fraction=self.cr_min,
                    cr_error_floor=self.cr_error_floor,cr_error=self.cr_error,cr_drift_J=self.cr_work,
                    cr_population_syncs=self.cr_syncs,cr_amr_transfers=self.cr_amr,cr_amr_reuse=self.cr_reuse,
                    cr_energy_usage=self.cr_energy_usage if self.p.s.get("gas_energy_tols") else None,cr_energy_error=self.cr_energy_error,cr_energy_floor=self.cr_energy_floor,cr_mid_trials=self.cr_mid,cr_queued=self.cr_queued,cr_floor=self.cr_floor,cr_substeps=self.cr_steps,cr_gpu_systems=self.cr_gpu,
                    cr_limited=self.cr_limited,eedf_cr=bool(self.p.s.get('gas_eedf_cr')),electrons=self.electron_diag.summary(self.p),continuum_heat_J=self.continuum_heat.tolist(),
                    photo_edges_eV=self.photo_edges.tolist(),
                    photo_hist=self.photo_hist.tolist() if self.photo_edges.size else [],
                    photo_counts=self.photo_counts.tolist(),photo_energy_J=self.photo_energy.tolist(),
                    photo_excess_J=self.photo_excess.tolist(),
                    continuum_emitted_J=self.continuum_emitted.tolist(),cascade_atoms=self.captured.tolist(),redistribution=self.spectrum.summary() if self.spectrum else {},
                    reabsorbed=self.reabsorbed.tolist(),absorbed_J=self.absorbed_J,
                    ionized=self.ionized.tolist(),returned=self.returned.tolist(),impulse_Ns=self.impulse.tolist(),starved=self.starved,
                    exchange_J=self.exchange_J,components=components,events=self.events.tolist(),steps=self.steps)
