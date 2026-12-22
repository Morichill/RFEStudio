"""Upwind Maxwell finite volumes on split octree faces, Berenger PML, SI."""
import numpy as np
from scipy.constants import c,e,m_e,epsilon_0
from scipy.sparse import csr_matrix
from maxwell import material,driven
from kinetic_pic import Kinetic,relax


def geometry(g):
    return (g.cells[:,:3]+.5*g.cells[:,3:])*g.spacing/g.factor


class Faces:
    def __init__(self,g,layers):
        pos = geometry(g)
        size = g.spacing*np.array(g.shape[::-1])
        self.sigma = np.zeros_like(pos)
        if layers:
            if 2*layers>=min(g.shape):
                raise ValueError('PML занимает всю сетку. Уменьшите число слоёв.')
            depth = np.maximum(0.,1-np.minimum(pos,size-pos)/(layers*g.spacing))
            self.sigma = 8*c*depth**3/(layers*g.spacing)
        inside = ~g.open
        i,j = np.r_[g.a,g.b[inside]],np.r_[g.b,g.a[inside]]
        axis = np.r_[g.axis,g.axis[inside]]
        sign = np.r_[g.sign,-g.sign[inside]]
        w = .5*c*np.r_[g.face_area,g.face_area[inside]]/g.volume[i]
        row = 3*i+axis
        self.n = g.n
        self.dt = .62/np.max(c*np.sum(1/np.array(g.width),axis=0)+self.sigma.max(axis=1))
        # Tangential projection and n cross product applied after face sums.
        self.ops = []
        for weight in (w,w*sign):
            ok = j>=0
            self.ops.append(csr_matrix((np.r_[weight[ok],-weight],
                            (np.r_[row[ok],row],np.r_[j[ok],i])),shape=(3*g.n,g.n)))
        order = np.argsort(row,kind='stable')
        self.offset = np.r_[0,np.bincount(row,minlength=3*g.n).cumsum()]
        self.edges = np.column_stack(((j[order]+1)*sign[order],w[order],sign[order]))

    def pack(self):
        return np.concatenate((self.offset,self.sigma.ravel(),self.edges.ravel()))

    def rhs(self,u):
        total = u.sum(axis=1)
        drift,rot = [(op@total).reshape(u.shape) for op in self.ops]
        for d in range(3):
            j,k = (d+1)%3,(d+2)%3
            drift[:,d,d] = drift[:,d,d+3] = 0.
            drift[:,d,j] -= rot[:,d,k+3]
            drift[:,d,k] += rot[:,d,j+3]
            drift[:,d,j+3] += rot[:,d,k]
            drift[:,d,k+3] -= rot[:,d,j]
        return drift-self.sigma[:,:,None]*u

    def propagate(self,u,h,count,gpu=None,progress=None):
        if gpu:
            return gpu.leaf_wave(self,u,h,count,progress)
        for step in range(count):
            if step%64==0 and progress:
                progress()
            mid = u+h*self.rhs(u)
            u = .5*(u+mid+h*self.rhs(mid))
        return u


# Each component has two transverse derivatives and two split contributions.
SPLIT = .5*np.tile(1-np.eye(3),(1,2))


class LeafWave:
    def __init__(self,g,opt):
        self.g,self.opt = g,opt
        self.bias_T = 0.
        self.faces = Faces(g,opt.get('pml',0))
        self.vol = g.volume
        wave = opt.get('probe_Vm',0.)*np.cos(2*np.pi*geometry(g)[:,2]/(g.shape[0]*g.spacing[2]))
        fields = np.zeros((g.n,6))
        fields[:,0] = fields[:,4] = wave
        self.u = np.zeros((g.n,3,6))
        self.u[:,2,:] = fields
        self.q = np.zeros((g.n,3))
        self.neutral_state = self.stokes = self.pic = None
        self.restart()

    def energy(self):
        if self.stokes:
            return self.stokes.energy(self)
        return .5*epsilon_0*(self.vol@((self.u.sum(axis=1)**2).sum(axis=1)+(self.q**2).sum(axis=1)))

    def restart(self):
        self.start = self.energy()
        self.dust_work = self.projected = self.projected_abs = self.max_projection = 0.
        if self.neutral_state:
            self.neutral_state.restart()
        self.cr_J = self.pml_J = 0.
        self.channels = np.zeros(12)
        self.cr_counts = np.zeros(2)
        self.wall_in = 0.
        self.origin = self.pic.ledger.copy() if self.pic else np.zeros(11)
        self.initial_kinetic = self.pic.ke+self.pic.ki if self.pic else 0.
        self.surface = np.zeros(self.g.nr)
        self.target_J = self.unused_J = 0.
        self.heat = self.work = self.removed = self.phase = self.wave_loss = self.correction = 0.
        self.steps = 0
        self.j = np.zeros_like(self.q)
        self.history = []

    def remap(self,matrix,topology=None):
        before = self.energy()
        g = self.g
        def move(x):
            return ((matrix@x.reshape(len(x),-1))/g.length[:,None]).reshape(g.n,*x.shape[1:])
        fields = [self.u,self.q,self.j]
        if self.stokes:
            fields.append(self.stokes.external/self.vol)
        sizes = [x.reshape(len(x),-1).shape[1] for x in fields]
        moved = move(np.column_stack([x.reshape(len(x),-1) for x in fields]))
        pieces = np.split(moved,np.cumsum(sizes)[:-1],axis=1)
        self.u,self.q,self.j = [v.reshape(g.n,*x.shape[1:]).copy() for v,x in zip(pieces,fields[:3])]
        if self.stokes:
            extra = pieces[-1][:,0]*g.volume
        if self.pic and self.pic.fluids:
            self.pic.fluids.remap(move,topology)
        self.restore_mesh(before,extra if self.stokes else None)

    def restore_mesh(self,before,extra):
        g = self.g
        self.vol = g.volume
        self.faces = Faces(g,self.opt.get('pml',0))
        if self.pic:
            self.pic.rebin(g)
            self.pic.magnetic_T = self.u.sum(axis=1)[:,3:]/c+[0.,0.,self.bias_T]
            if self.stokes:
                from face_ampere import Stokes
                self.stokes = Stokes(self,extra)
        self.removed += before-self.energy()
        from mixture import project
        project(self)

    def local(self,coef,kick):
        a,b,d,f,r,l = coef
        E = self.u.sum(axis=1)[:,:3]
        Q = self.q
        after = a*E-b*Q+f*kick
        self.q = b*E+d*Q+r*kick
        self.u[:,:,:3] += (after-E)[:,None,:]*SPLIT[:,:3]
        work = 2*(kick*(f*E-r*Q+l*kick)).sum(axis=1)
        self.work += .5*epsilon_0*(self.vol@work)
        return .5*epsilon_0*self.vol*(work+(E*E+Q*Q-after*after-self.q*self.q).sum(axis=1))

    def deposit(self,gas):
        from mixture import project
        project(self)
        p = self.pic
        if p is not None:
            from neutral_gas import finish
            if p.fluids:
                p.magnetic_T = self.u.sum(axis=1)[:,3:]/c+[0.,0.,self.bias_T]
            finish(self,gas)
        if p is None or not self.opt.get('pic_heat'):
            return
        # gas.eh is J/m². Empty leaves have no heat capacity.
        accepted = np.where(gas.mass>0,p.release,0.)
        self.unused_J += (p.release-accepted).sum()
        if accepted.any():
            gas.eh += accepted/gas.area
            self.heat += accepted.sum()
            gas.state()
        self.wall_in += p.wall.sum()
        self.surface += np.bincount(self.g.parent%self.g.nr,p.wall,minlength=self.g.nr)
        p.release.fill(0.)
        p.wall.fill(0.)

    def absorb(self,mask):
        delivered = self.surface*mask
        self.target_J += delivered.sum()
        self.unused_J += self.surface.sum()-delivered.sum()
        self.surface.fill(0.)
        return delivered

    def advance(self,gas,cloud,velocity,dt):
        from nanoflow import divide
        g,s = self.g,self.opt
        pic = s.get('pic',False)
        if pic and self.pic is None:
            ne = np.full(g.n,s['seed_ne'],dtype=float) if s.get('seed_ne') else gas.ne
            if ne.any():
                self.pic = Kinetic(g,ne,s)
                self.initial_kinetic = self.pic.ke+self.pic.ki
                if s.get('face_ampere'):
                    from face_ampere import Stokes
                    initial = self.energy()
                    self.stokes = Stokes(self)
                    self.removed += initial-self.energy()
        omega = np.sqrt(gas.ne*(e**2/(m_e*epsilon_0)))
        freq = omega.max()
        if pic:
            omega.fill(0.)
            freq = 0.
            if self.pic:
                density = (self.pic.background-self.pic.charge/e)/self.vol
                freq = np.sqrt(max(0.,density.max())*e**2/(m_e*epsilon_0))
        # Drude half-steps bracket a batch of CFL-limited vacuum stages.
        groups = max(s.get('em_steps',1),int(np.ceil(dt*freq/.4)))
        if pic:
            gyro = e/m_e*(abs(cloud.opt['Bz'])+np.max(np.linalg.norm(self.u.sum(axis=1)[:,3:],axis=1))/c)
            groups = max(groups,int(np.ceil(dt/self.faces.dt)),int(np.ceil(dt*gyro/.4)))
        count = max(1,int(np.ceil(dt/groups/self.faces.dt)))
        if groups*count>65536:
            raise ValueError('AMR Максвелла требует более 65536 подшагов за шаг газа. Сократите длительность, охлаждение или шаг паузы.')
        h = dt/groups
        self.phase = max(self.phase,h*freq,h*gyro if pic else 0.)
        self.steps += groups*count
        slip = divide(cloud.dust,cloud.mom[:,0,None])-velocity
        external = slip*cloud.mom[:,2,None]/self.vol[:,None]
        if not pic:
            absent = omega==0
            self.removed += .5*epsilon_0*(self.vol[absent]@(self.q[absent]**2).sum(axis=1))
            self.q[absent] = 0.
        if self.pic:
            from neutral_gas import prepare,BathTemperatures
            rows = s.get('neutral_gases',[])
            prepare(self.pic,gas)
            if self.pic.fluids:
                self.neutral_state = self.pic.fluids
                self.bias_T = cloud.opt['Bz']
                self.pic.magnetic_T = self.u.sum(axis=1)[:,3:]/c+[0.,0.,cloud.opt['Bz']]
                self.neutral_state.advance(dt,cloud.progress,gas.gpu)
            elif any(len(row)>10 for row in rows):
                if self.neutral_state is None:
                    self.neutral_state = BathTemperatures(rows,self.pic.masses,g.volume.sum())
                self.neutral_state.step(dt)
        if self.pic and gas.gpu:
            from kinetic_gpu import advance
            advance(self,gas.gpu,cloud,h,groups,external)
            self.deposit(gas)
            field = self.u.sum(axis=1)
            if not np.isfinite(field).all():
                raise ArithmeticError('Неустойчивое поле PIC на GPU.')
            return field[:,:3].copy(),field[:,3:]/c
        nu = gas.cfg['collision_Hz']
        coeff = np.column_stack((material(omega,nu,h/2),driven(omega,nu,h/2))).T[:,:,None]
        heat = np.zeros(g.n)
        for step in range(groups):
            if step%16==0 and cloud.progress:
                cloud.progress()
            if self.pic:
                field = self.u.sum(axis=1)
                ext = cloud.opt
                self.j = self.pic.push(g,field[:,:3]+[ext['Ex'],ext['Ey'],ext['Ez']],
                                       field[:,3:]/c+[0.,0.,ext['Bz']],h,np.array([ext['Ex'],ext['Ey'],ext['Ez']]))
                if self.stokes:
                    self.stokes.step(self,external,h)
                    continue
            kick = -h/(2*epsilon_0)*(external+self.j if pic else external)
            heat += self.local(coeff,kick)
            before = self.energy()
            self.u = self.faces.propagate(self.u,h/count,count,gas.gpu,cloud.progress if count>=64 else None)
            self.wave_loss += before-self.energy()
            heat += self.local(coeff,kick)
            if self.pic:
                start = self.energy()
                relax(self,self.pic,s.get('gauss_steps',0))
                self.correction += self.energy()-start
        self.deposit(gas)
        if not pic:
            self.j = self.q*(epsilon_0*omega[:,None])
            heat = np.maximum(0.,heat)
            self.heat += heat.sum()
            gas.ee += heat/gas.area
            gas.state()
        field = self.u.sum(axis=1)
        if not np.isfinite(field).all():
            raise ArithmeticError('Неустойчивое поле на AMR.')
        return field[:,:3].copy(),field[:,3:]/c

    def sample(self,time):
        u = self.u.sum(axis=1)
        peak = lambda x: float(np.linalg.norm(x,axis=1).max())
        self.history.append([time*1e9,peak(u[:,:3]),peak(u[:,3:])/c,peak(self.j),
                             self.energy()*1e12,self.heat*1e12,self.work*1e12])

    def result(self):
        g = self.g
        u = self.u.sum(axis=1)
        E,B = u[:,:3],u[:,3:]/c
        grad = (self.faces.ops[1]@E).reshape(g.n,3,3)/c
        rho = self.stokes.rho() if self.stokes else epsilon_0*np.trace(grad,axis1=1,axis2=2)
        flux = np.cross(E,B)*(epsilon_0*c*c)
        end = self.energy()
        residual = self.start+self.work+self.correction-end-(0. if self.pic else self.heat)-self.removed-self.wave_loss
        error = abs(residual)/max(self.start+abs(self.work)+abs(self.correction),end+(0. if self.pic else self.heat)+abs(self.wave_loss)+abs(self.removed),1e-200)
        if not np.isfinite(error) or error>1e-6:
            raise ArithmeticError('Нарушен баланс электромагнитной энергии на AMR.')
        p = self.pic
        from mixture import audit
        return dict(neutrals=self.neutral_state.summary() if self.neutral_state else {},
                    gpu_batch=getattr(self,'gpu_batch',0),cr_transfer_J=self.cr_J,cr_counts=self.cr_counts.tolist(),neutral_events=self.channels.tolist(),
                    pml_J=self.pml_J,face_ampere=bool(self.stokes),balance=audit(self),species=[[name,*row] for name,row in zip(p.labels,p.inventory)] if p else [],
                    history=self.history,shape=list(g.shape),phase_step=float(self.phase),
                    initial_J=self.start,final_J=end,work_J=self.work,heat_J=self.heat,
                    removed_J=self.removed,error=error,wave_loss_J=self.wave_loss,steps=self.steps,
                    pair_events=p.stats.tolist() if p else [0]*8,charge_states=p.histogram if p else [0]*4,
                    pic_target_J=self.target_J,pic_unused_J=self.unused_J,
                    partial_dcs=getattr(p,"partial_dcs",[]),dcs_experiment=getattr(p,"dcs_experiment",None),
                    dcs_report=getattr(p,"dcs_report",[]),pic_count=p.count if p else 0,ion_count=p.ion_count if p else 0,
                    ion_J=p.ki if p else 0.,events=p.events.tolist() if p else [0]*5,
                    gauss_before=p.before if p else 0.,gauss_after=p.after if p else 0.,
                    correction_J=self.correction,pic_gpu=bool(p and p.gpu is not None),
                    continuity=p.error if p else 0.,
                    kinetic_J=p.ke if p else 0.,crossings=p.crossings if p else 0,
                    cells=np.column_stack((geometry(g),np.array(g.width).T)).tolist(),
                    fields=np.column_stack((E,B,self.j,flux,rho,p.charge/self.vol if p else np.zeros(g.n),
                                            p.electrons/self.vol if p else np.zeros(g.n),
                                            p.ions_n/self.vol if p else np.zeros(g.n))).tolist())
