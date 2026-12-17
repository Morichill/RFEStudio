/* Periodic 3D Yee cell at normal incidence. Independent WGSL solver. */
const pi=Math.PI,S=.5,shapes=['film','circle','square','ellipse','sphere','cone','pyramid']
const good=v=>Number.isFinite(v)&&v>0
const check=(signal)=>{if(signal?.aborted)throw new DOMException('Расчёт остановлен','AbortError')}

function placement(l){
 const {cx=0,cy=0,angle=0}=l
 if(![cx,cy,angle].every(Number.isFinite))throw Error('WebGPU 3D • проверьте координаты центра и угол поворота островка.')
 const theta=angle%360*pi/180,cos=Math.cos(theta),sin=Math.sin(theta)
 const c=Math.abs(cos)<1e-15?0:cos,s=Math.abs(sin)<1e-15?0:sin
 let w=l.x,h=l.x
 if(l.shape==='ellipse'){
   w=Math.hypot(l.x*c,l.y*s); h=Math.hypot(l.x*s,l.y*c)
 }else if(l.shape==='square'||l.shape==='pyramid')w=h=l.x*(Math.abs(c)+Math.abs(s))
 return {cx,cy,c,s,w,h}
}

function prep(s){
 const {wavelengths:ws,layers,dx,px,py,r,t,pad,pml,pol,decay=24}=s
 if(![dx,px,py,r,t,pad,pml,decay].every(good)||!['Ex','Ey'].includes(pol))throw Error('WebGPU 3D • проверьте параметры расчётной области и поляризацию.')
 if(!Array.isArray(ws)||!ws.length||ws.length>5001||!ws.every(good))throw Error('Укажите длины волн в нм.')
 if(!Array.isArray(layers)||!layers.length||layers.length>100)throw Error('Задайте 1–100 слоёв.')
 if(Math.min(...ws)<=Math.max(px,py))throw Error('WebGPU 3D • только нулевой порядок. Требуется λ > max(Px, Py) во всём диапазоне. Для более коротких волн используйте Meep.')
 const X=Math.round(px/dx),Y=Math.round(py/dx)
 if(Math.min(X,Y)<4||Math.max(Math.abs(px/dx-X),Math.abs(py/dx-Y))>1.e-6)throw Error('Периоды должны быть кратны шагу Δ и содержать не менее четырёх ячеек.')
 if(Math.min(pad,r,t)<dx*2||pml<dx*8)throw Error('Укажите отступы от двух шагов и толщину поглотителя от восьми шагов сетки.')
 const P=Math.ceil(pml/dx),D=Math.ceil(pad/dx)
 const src=P+D,near=src+D,front=near+Math.round(r/dx)
 let thick=0,ratio=Infinity,minfeature=Infinity
 for(const [i,l] of layers.entries()){
   if(l.incoherent||!shapes.includes(l.shape)||!good(l.thickness)||l.thickness<dx)throw Error('WebGPU 3D • проверьте геометрию когерентного слоя '+(i+1))
   let x=l.x,y=l.shape==='ellipse'?l.y:x
   if(l.shape!=='film'){
    if(!good(x)||!good(y)||Math.min(x,y)<dx||(l.shape==='sphere'&&Math.abs(x-l.thickness)>1e-7*Math.max(x,l.thickness)))throw Error('WebGPU 3D • проверьте размеры островка в слое '+(i+1))
    const frame=placement(l)
    if(Math.abs(frame.cx)+frame.w/2>px/2+1e-8||Math.abs(frame.cy)+frame.h/2>py/2+1e-8)throw Error('WebGPU 3D • островок выходит за пределы периода в слое '+(i+1))
    minfeature=Math.min(minfeature,x,y)
   }
   minfeature=Math.min(minfeature,l.thickness)
   thick+=l.thickness
   if(!Array.isArray(l.nk)||l.nk.length!==ws.length)throw Error('WebGPU 3D • нет спектра слоя '+(i+1))
   for(let j=0;j<ws.length;j++){
    const n=l.nk[j]?.[0],k=l.nk[j]?.[1]
    if(!good(n)||!Number.isFinite(k)||k<0||n*n-k*k<1)throw Error('WebGPU 3D • требуется пассивный материал с n² − k² ≥ 1. Для металлов выберите Meep.')
    ratio=Math.min(ratio,ws[j]/(Math.hypot(n,k)*dx))
   }
 }
 if(s.bricks)for(const arr of Object.values(s.media))for(const [n,k] of arr)if(!good(n)||!Number.isFinite(k)||k<0||n*n-k*k<1)throw Error('GPU CAD требует n² − k² ≥ 1 и k ≥ 0.')
 if(ratio<10)throw Error('WebGPU 3D • требуется не менее 10 шагов на λ / |n + ik|.')
 const far=front+Math.ceil(thick/dx)+Math.round(t/dx)
 const Z=far+D+P+1,xy=X*Y,N=xy*Z,K=N+Z
 if(N>1000000)throw Error('WebGPU 3D • больше миллиона ячеек. Уменьшите модель либо выберите Meep.')
 const timing=ws.map((w,j)=>{
   const path=(far-src)*dx+layers.reduce((v,l)=>v+Math.max(0,l.nk[j][0]-1)*l.thickness,0)
   const steps=Math.ceil(((12+decay)*w+path)/(dx*S))
   if(steps>40000||steps*K>12e9)throw Error('WebGPU 3D • задача превышает бюджет одной спектральной точки. Выберите Meep.')
   return {steps,prev:steps-Math.ceil(Math.min(decay/4,4)*w/(dx*S)),omega:2*pi*S*dx/w}
 })
 const warnings=['WebGPU FDTD 3D • независимый решатель. Периодичность XY, нормальное падение, нулевой порядок. По Z используется плавно нарастающее согласованное поглощение.',
 'Проверьте сходимость по шагу, времени и толщине поглотителя. Для малых островков сравните с Meep.']
 if(timing.reduce((a,t)=>a+t.steps*K,0)>2e9)warnings.push('Большая задача. Для проверки выберите одну длину волны, затем расширяйте диапазон.')
 if(minfeature<8*dx||ratio<20)warnings.push('Грубая сетка. Возможна заметная ошибка формы островка, фазы или поглощения.')
 if(Math.min(...ws)<1.15*Math.max(px,py))warnings.push('Близость к порогу дифракции. Увеличьте отступы и проверьте сходимость по Z.')
 const mb=32*(xy+1+(s.capture?N:0))
 const sizes=[64,16*K,16*K,32*K,mb,mb]
 return {X,Y,Z,xy,N,K,src,near,far,front,P,timing,warnings,sizes}
}
export function plan3D(spec){
 const p=prep(spec)
 return {bytes:p.sizes.reduce((a,b)=>a+b),maxBuffer:Math.max(...p.sizes),cells:p.N,batch:1,hostBytes:128*p.K,updates:p.timing.reduce((a,t)=>a+t.steps*p.K,0)}
}

function inside(l,frame,x,y,z){
 const a=l.x*.5,b=l.shape==='ellipse'?l.y*.5:a
 // Invert the island's rigid transform. Yee positions are in the global frame.
 x-=frame.cx;y-=frame.cy
 const u=(frame.c*x+frame.s*y)/a,v=(frame.c*y-frame.s*x)/b,f=z/l.thickness,r2=u*u+v*v
 switch(l.shape){
 case 'square':return Math.max(Math.abs(u),Math.abs(v))<=1
 case 'cone':return r2<=f*f
 case 'pyramid':return Math.max(Math.abs(u),Math.abs(v))<=f
 case 'sphere':return r2+(2*f-1)**2<=1
 default:return r2<=1
 }
}

function makeMedium(p,s,j){
 const {X,Y,Z,xy,N,K,P,front}=p,dx=s.dx
 const data=new Float32Array(8*K)
 const tan=Math.tan(.5*p.timing[j].omega)
 // Graded matched electric and magnetic conductivities in air.
 for(let z=0;z<Z;z++){
   const damp=zv=>3.5*4*S/P*Math.max(0,1-Math.min(zv,Z-1-zv)/P)**3
   const de=damp(z),dh=damp(z+.5)
   const a=(1-de)/(1+de),b=S/(1+de),c=(1-dh)/(1+dh),d=S/(1+dh)
   for(let t=0;t<=xy;t++){
     const ix=8*(t===xy?N+z:z*xy+t)
     data[ix]=data[ix+1]=data[ix+2]=a;data[ix+3]=c
     data[ix+4]=data[ix+5]=data[ix+6]=b;data[ix+7]=d
   }
 }
 if(s.bricks){
   for(const [id,x,y,z,w,h,d] of s.bricks){
    const [n,k]=s.media[id][j],real=n*n-k*k,de=2*n*k*tan
    const l=Math.round((x-w/2+s.px/2)/dx),m=Math.round((y-h/2+s.py/2)/dx),v=front+Math.round((z-d/2)/dx)
    for(let iz=v;iz<v+Math.round(d/dx);iz++)for(let iy=m;iy<m+Math.round(h/dx);iy++)for(let ix=l;ix<l+Math.round(w/dx);ix++){
     const a=8*(iz*xy+iy*X+ix)
     for(let q=0;q<3;q++){data[a+q]=(real-de)/(real+de);data[a+q+4]=S/(real+de)}
    }
   }
   return data
 }
 // Diagonal subcell correction: average permittivity tangentially and
 // inverse permittivity normally. Estimate the interface orientation from
 // the moment of the occupied subvoxels in each staggered edge cell.
 const count=Math.ceil(s.layers.reduce((n,l)=>n+l.thickness,0)/dx)+1
 const er=new Float32Array(count*xy*3).fill(1),ei=new Float32Array(er.length)
 const ir=new Float64Array(er.length).fill(1),ii=new Float64Array(er.length)
 const weight=new Float32Array(er.length),norm=new Float32Array(er.length)
 let lower=0
 for(const l of s.layers){
   const frame=l.shape==='film'?null:placement(l)
   const upper=lower+l.thickness,[n,k]=l.nk[j]
   const real=n*n-k*k-1,imag=2*n*k,eps2=(real+1)**2+imag*imag
   for(let iz=Math.floor(lower/dx)-1;iz<Math.ceil(upper/dx);iz++){
    for(let i=0;i<xy;i++)for(let q=0;q<3;q++){
     // Yee edges: centres displaced by one half-step in their direction.
     const z0=Math.max(0,(iz+(q===2 ? .5 : 0))*dx-lower)
     const z1=Math.min(l.thickness,(iz+1+(q===2 ? .5 : 0))*dx-lower)
     if(z1<=z0)continue
     let fraction=(z1-z0)/dx,normal=(q===2?1:0)
     if(l.shape!=='film'){
       const x0=i%X-X/2+(q===0 ? .5 : 0),y0=Math.floor(i/X)-Y/2+(q===1 ? .5 : 0)
       const samples=4, nz=['circle','ellipse','square'].includes(l.shape)?1:samples
       let amount=0,sx=0,sy=0,sz=0
       for(let dz=0;dz<nz;dz++)for(let dy=0;dy<samples;dy++)for(let du=0;du<samples;du++){
        let x=x0+(du+.5)/samples-.5,y=y0+(dy+.5)/samples-.5
        x-=X*Math.round(x/X);y-=Y*Math.round(y/Y)
        const z=z0+(dz+.5)/nz*(z1-z0)
        if(inside(l,frame,x*dx,y*dx,z)){
          amount++;sx+=(du+.5)/samples-.5;sy+=(dy+.5)/samples-.5
          sz+=(z+lower)/dx-iz-(q===2?1:.5)
        }
       }
       fraction*=amount/(samples*samples*nz)
       const length=sx*sx+sy*sy+sz*sz
       if(length>1e-10)normal=(q===0?sx*sx:q===1?sy*sy:sz*sz)/length
     }
     const idx=3*((iz+1)*xy+i)+q
     er[idx]+=real*fraction;ei[idx]+=imag*fraction
     ir[idx]+=((real+1)/eps2-1)*fraction;ii[idx]-=imag/eps2*fraction
     weight[idx]+=normal*fraction;norm[idx]+=fraction
    }
   }
   lower=upper
 }
 for(let i=0;i<er.length;i++){
    if(weight[i]>0){
     const boundary=weight[i]/norm[i],scale=ir[i]*ir[i]+ii[i]*ii[i]
     er[i]=er[i]*(1-boundary)+boundary*ir[i]/scale
     ei[i]=ei[i]*(1-boundary)-boundary*ii[i]/scale
    }
    const v=((front-1)*xy+Math.floor(i/3))*8+i%3,de=ei[i]*tan
    data[v]=(er[i]-de)/(er[i]+de);data[v+4]=S/(er[i]+de)
 }
 return data
}

const shader3D=`
struct Config {
 nx:u32,ny:u32,nz:u32,nxy:u32,
 n:u32,total:u32,src:u32,near:u32,
 far:u32,ey:u32,early:u32,stop:u32,
 omega:f32,reserved:f32,pad1:f32,pad2:f32
};
struct Cell {a:vec4f,b:vec4f};
@group(0) @binding(0) var<uniform> p:Config;
@group(0) @binding(1) var<storage,read_write> E:array<vec4f>;
@group(0) @binding(2) var<storage,read_write> H:array<vec4f>;
@group(0) @binding(3) var<storage,read> media:array<Cell>;
@group(0) @binding(4) var<storage,read_write> monitors:array<vec4f>;

@compute @workgroup_size(64)
fn magnetic(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;
 if(i>=p.total){return;}
 let airRef=i>=p.n;
 let x=i%p.nx; let y=(i/p.nx)%p.ny;
 let z=select(i/p.nxy,i-p.n,airRef);
 let ix=select(select(i+1u,i+1u-p.nx,x+1u==p.nx),i,airRef);
 let iy=select(select(i+p.nx,i+p.nx-p.nxy,y+1u==p.ny),i,airRef);
 let iz=i+select(p.nxy,1u,airRef);
 let e=E[i].xyz;
 let dx=E[ix].xyz-e; let dy=E[iy].xyz-e;
 var dz=-e;
 if(z+1u<p.nz){dz=E[iz].xyz-e;}
 let curl=vec3f(dy.z-dz.y,dz.x-dx.z,dx.y-dy.x);
 H[i]=vec4f(media[i].a.w*H[i].xyz-media[i].b.w*curl,0.);
}

@compute @workgroup_size(64)
fn electric(@builtin(global_invocation_id) g:vec3u){
 let i=g.x;
 if(i>=p.total){return;}
 let airRef=i>=p.n;
 let x=i%p.nx; let y=(i/p.nx)%p.ny;
 let z=select(i/p.nxy,i-p.n,airRef);
 let ix=select(select(i-1u,i-1u+p.nx,x==0u),i,airRef);
 let iy=select(select(i-p.nx,i-p.nx+p.nxy,y==0u),i,airRef);
 let iz=i-select(p.nxy,1u,airRef);
 let h=H[i].xyz;
 let dx=h-H[ix].xyz; let dy=h-H[iy].xyz;
 var dz=h;
 if(z>0u){dz=h-H[iz].xyz;}
 let curl=vec3f(dy.z-dz.y,dz.x-dx.z,dx.y-dy.x);
 let tick=E[i].w;
 var e=media[i].a.xyz*E[i].xyz+media[i].b.xyz*curl;
 let phase=tick*p.omega;
 if(z==p.src && phase<75.398223686){
   let u=phase*.15915494309-6.;
   e[p.ey]+=sin(phase)*exp(-.5*u*u);
 }
 E[i]=vec4f(e,tick+1.);
 if(p.pad1>0.5 && !airRef){
   let slot=2u*(p.nxy+1u)+2u*i;
   let ph=vec2f(cos(phase),sin(phase));
   monitors[slot]+=vec4f(e.x*ph,e.y*ph);
   monitors[slot+1u]+=vec4f(e.z*ph,0.,0.);
 }
 if(z==p.near || z==p.far){
   let slot=select(i%p.nxy,p.nxy,airRef)+select(0u,p.nxy+1u,z==p.far);
   let phasor=vec2f(cos(phase),sin(phase));
   monitors[slot]+=vec4f(e[p.ey]*phasor,e[1u-p.ey]*phasor);
 }
}`

function output(p,d,s){
 const mean=(idx,k)=>{
  let sum=0
  for(let i=0;i<p.xy;i++)sum+=d[idx+4*i+k]
  return sum/p.xy
 }
 const a=0,b=4*(p.xy+1),sq=(x,y)=>x*x+y*y
 const er=d[a+4*p.xy],ei=d[a+4*p.xy+1]
 const fr=d[b+4*p.xy],fi=d[b+4*p.xy+1]
 const r0=sq(er,ei),t0=sq(fr,fi)
 if(!(r0>1e-12&&t0>1e-12))throw Error('WebGPU 3D • опорный сигнал отсутствует.')
 // Both tangential polarizations carry power for tilted/asymmetric cells.
 const R=(sq(mean(a,0)-er,mean(a,1)-ei)+sq(mean(a,2),mean(a,3)))/r0
 const T=(sq(mean(b,0),mean(b,1))+sq(mean(b,2),mean(b,3)))/t0,A=1-R-T
 if(!Number.isFinite(A))throw Error('WebGPU 3D • расчёт расходится. Уменьшите шаг и проверьте коэффициенты.')
 let analysis
 if(s?.capture){
   const maps={F:[],Ex:[],Ey:[],Ez:[],φx:[],φy:[],φz:[],Q:[]}
   const depth=Math.round(s.layers[0].thickness/s.dx),loss=new Float64Array(p.xy*depth)
   for(const [id,x,y,z,w,h,b] of s.bricks){
    const [n,k]=s.media[id][0]
    const l=Math.round((x-w/2+s.px/2)/s.dx),m=Math.round((y-h/2+s.py/2)/s.dx),v=Math.round((z-b/2)/s.dx)
    for(let iz=v;iz<v+Math.round(b/s.dx);iz++)for(let iy=m;iy<m+Math.round(h/s.dx);iy++)for(let ix=l;ix<l+Math.round(w/s.dx);ix++)loss[iz*p.xy+iy*p.X+ix]=2*n*k
   }
   for(let x=0;x<p.X;x++)for(let y=0;y<p.Y;y++)for(let z=0;z<depth;z++){
    const i=z*p.xy+y*p.X+x,o=8*(p.xy+1+p.front*p.xy+i)
    let intensity=0
    for(let j=0;j<3;j++){
     const re=d[o+2*j],im=d[o+2*j+1],amp=Math.hypot(re,im)/Math.sqrt(r0)
     maps['E'+'xyz'[j]].push(amp);maps['φ'+'xyz'[j]].push(Math.atan2(im,re));intensity+=amp*amp
    }
    if(!Number.isFinite(intensity))throw Error('Нечисловое поле WebGPU.')
    maps.F.push(intensity);maps.Q.push(intensity*loss[i]*2*Math.PI*s.intensity/(s.wavelengths[0]*1e-9))
   }
   analysis={maps,orders:[[0,0,0,0,R,T]],volumeA:maps.Q.reduce((a,b)=>a+b,0)/loss.length*s.layers[0].thickness*1e-9/s.intensity}
 }
 return {R,T,A,ratio:r0/t0,analysis}
}

export async function gpu3D(device,spec,{progress,signal}={}){
 check(signal)
 let analysis
 const p=prep(spec),buffers=[],rows=[],warnings=p.warnings
 progress?.(0,'Подготовка трёхмерной сетки')
 const shader=device.createShaderModule({label:'Optics • periodic Yee',code:shader3D})
 if(shader.getCompilationInfo){
   const errors=(await shader.getCompilationInfo()).messages.filter(m=>m.type==='error')
   if(errors.length)throw Error('WGSL 3D • '+errors.map(x=>x.lineNum+' '+x.message).join(' / '))
 }
 const bgl=device.createBindGroupLayout({entries:['uniform','storage','storage','read-only-storage','storage'].map((type,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type}}))})
 const layout=device.createPipelineLayout({bindGroupLayouts:[bgl]})
 const [mag,electric]=await Promise.all(['magnetic','electric'].map(entryPoint=>device.createComputePipelineAsync({layout,compute:{module:shader,entryPoint}})))
 const U=GPUBufferUsage,Q=device.queue
 try{
   check(signal)
   const flags=[U.UNIFORM|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_SRC|U.COPY_DST,U.MAP_READ|U.COPY_DST]
   for(const [i,size] of p.sizes.entries())buffers.push(device.createBuffer({label:'FDTD 3D '+i,size,usage:flags[i]}))
   const group=device.createBindGroup({layout:bgl,entries:buffers.slice(0,5).map((buffer,binding)=>({binding,resource:{buffer}}))})
   const groups=Math.ceil(p.K/64),chunk=Math.max(4,Math.min(96,Math.floor(4e6/p.K)))
   for(let j=0;j<p.timing.length;j++){
    check(signal)
    const {steps,prev,omega}=p.timing[j]
    const uniform=new Uint32Array([p.X,p.Y,p.Z,p.xy,p.N,p.K,p.src,p.near,p.far,+(spec.pol==='Ey'),prev,steps,0,0,0,0])
    new Float32Array(uniform.buffer)[12]=omega
    new Float32Array(uniform.buffer)[14]=+!!spec.capture
    Q.writeBuffer(buffers[0],0,uniform)
    Q.writeBuffer(buffers[3],0,makeMedium(p,spec,j))
    // Sample the convergence checkpoint and final data with the same staging
    // buffer. This leaves both complex components available in each monitor.
    let early,final
    for(let start=0,stop;start<steps;start=stop){
      check(signal)
      stop=Math.min(start<prev?prev:steps,start+chunk)
      const enc=device.createCommandEncoder()
      if(!start)for(const i of [1,2,4])enc.clearBuffer(buffers[i])
      const pass=enc.beginComputePass()
      pass.setBindGroup(0,group)
      for(let k=start;k<stop;k++){
        pass.setPipeline(mag);pass.dispatchWorkgroups(groups)
        pass.setPipeline(electric);pass.dispatchWorkgroups(groups)
      }
      pass.end()
      const sample=stop===prev||stop===steps
      if(sample)enc.copyBufferToBuffer(buffers[4],0,buffers[5],0,p.sizes[5])
      Q.submit([enc.finish()])
      await Q.onSubmittedWorkDone()
      check(signal)
      if(sample){
        await buffers[5].mapAsync(GPUMapMode.READ)
        try{
          const value=output(p,new Float32Array(buffers[5].getMappedRange()),stop===steps?spec:null)
          if(stop===prev)early=value
          if(stop===steps)final=value
        }finally{buffers[5].unmap()}
      }
      progress?.((j+stop/steps)/p.timing.length,'WebGPU 3D · '+spec.wavelengths[j]+' нм · шаг '+stop+' из '+steps)
    }
    check(signal)
    const wavelength=spec.wavelengths[j],{R,T,A,ratio}=final
    if(Math.max(Math.abs(early.R-R),Math.abs(early.T-T))>.001)warnings.push(wavelength+' нм • заметное остаточное поле. Увеличьте время затухания.')
    if(Math.abs(ratio-1)>.001)warnings.push(wavelength+' нм • разница опорных потоков больше 0,1 %. Увеличьте поглотитель.')
    if(Math.min(R,T,A)<-.002||Math.max(R,T,A)>1.002)warnings.push(wavelength+' нм • проверьте энергетический баланс и сходимость сетки.')
    analysis=final.analysis
    if(analysis&&Math.abs(analysis.volumeA-A)>.02)warnings.push('Проверьте сходимость объёмного поглощения.')
    rows.push({wavelength,R,T,A})
   }
   return {rows,analysis,done:true,warnings,meep:'WebGPU FDTD 3D',error:''}
 }finally{for(const b of buffers)b.destroy()}
}
