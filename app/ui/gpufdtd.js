/*
 * RFE Studio. Independent 1D Yee solver, not a WebGPU build of Meep.
 * All true field updates, excitation and complex field monitors run in WGSL.
 * A workgroup owns a complete optical domain for one reference or sample.
 * Physical units: all lengths in nm, internal dx = c dt = 1, H scaled by Z0.
 */
const TAU=2*Math.PI
const PITCH=64
const PARAM=32
const MAXCOUNT=32768
const UPDATE_LIMIT=500000000
const valid=x=>Number.isFinite(x)&&x>0
const aborted=signal=>{if(signal?.aborted)throw new DOMException('Расчёт остановлен','AbortError')}

function setup(spec){
  const {layers,wavelengths,dx,pad,pml,r,t,pol,decay=24}=spec
  if(!Array.isArray(wavelengths)||!wavelengths.length||wavelengths.length>5001||!wavelengths.every(valid))
    throw Error('WebGPU FDTD • задайте от 1 до 5001 положительных длин волн.')
  if(!Array.isArray(layers)||!layers.length||layers.length>100)
    throw Error('WebGPU FDTD • необходимо от 1 до 100 плоских слоёв.')
  if(![dx,pad,pml,r,t,decay].every(valid)||Math.min(r,t,pad,pml)<2*dx)
    throw Error('WebGPU FDTD • задайте положительный шаг, время затухания и отступы от двух шагов сетки.')
  if(pol!=null&&!['Ex','Ey'].includes(pol))throw Error('WebGPU FDTD • доступны Ex или Ey.')
  let depth=0,lossy=false,drude=false,minCells=Infinity,tol=Infinity,thin=Infinity
  const warnings=[
    'WebGPU FDTD 1D • независимый решатель для плоских слоёв. В воздухе граница Мура при cΔt = Δz. Толщина PML задаёт воздушный запас до границы.',
    'Проверьте сходимость по шагу Δz и времени затухания. Отрицательные значения A сохраняются для диагностики.'
  ]
  if(decay<6)warnings.push('Короткое время затухания. Увеличьте число периодов для проверки остаточного поля.')
  const segments=layers.map((l,i)=>{
    const label='Слой '+(i+1)
    if((l.shape||'film')!=='film'||l.incoherent)
      throw Error(label+' • WebGPU FDTD 1D допускает только когерентные плоские слои. Для периодической структуры выберите Meep 3D.')
    if(!valid(l.thickness)||l.thickness<dx)
      throw Error(label+' • толщина должна быть не меньше шага сетки.')
    if(!Array.isArray(l.nk)||l.nk.length!==wavelengths.length)
      throw Error(label+' • нужны n и k на каждой длине волны.')
    const start=depth/dx
    depth+=l.thickness
    thin=Math.min(thin,l.thickness/dx)
    return {start,end:depth/dx}
  })
  const margin=Math.ceil(pml/dx),gap=Math.ceil(pad/dx)
  const src=margin+gap,near=src+gap,front=near+Math.round(r/dx)
  const far=front+Math.ceil(depth/dx)+Math.round(t/dx)
  const cells=far+gap+margin+1
  if(cells>MAXCOUNT)throw Error('WebGPU FDTD • больше 32 768 узлов. Для толстых подложек выберите TMM.')
  const waves=wavelengths.map((w,j)=>{
    let path=(far-src)*dx
    let ratio=w/dx
    for(const [i,l] of layers.entries()){
      const pair=l.nk[j],n=pair?.[0],k=pair?.[1]
      if(!valid(n)||!Number.isFinite(k)||k<0)
        throw Error('Слой '+(i+1)+' • требуется положительный n и неотрицательный k при '+w+' нм.')
      ratio=Math.min(ratio,w/(dx*Math.hypot(n,k)))
      path+=l.thickness*Math.max(0,n-1)
      if(k>0)lossy=true
      if(n*n-k*k<1)drude=true
    }
    if(ratio<10)throw Error('WebGPU FDTD • при '+w+' нм слишком крупная сетка. Требуется не менее 10 ячеек на λ / max(1, |n+ik|).')
    minCells=Math.min(minCells,ratio)
    const stop=Math.ceil((path+(12+decay)*w)/dx)
    if(stop*cells>UPDATE_LIMIT)throw Error('WebGPU FDTD • слишком большая задача на одной длине волны. Для оптически толстых образцов используйте TMM.')
    const early=stop-Math.ceil(Math.min(4,decay*.25)*w/dx)
    return {omega:TAU*dx/w,stop,early}
  })
  if(thin<5)warnings.push('Один из слоёв тоньше пяти ячеек. Уменьшите шаг и повторите расчёт.')
  if(minCells<24)warnings.push('Разрешение до '+minCells.toFixed(1)+' ячеек на λ / |n+ik|. Возможна численная дисперсия.')
  if(lossy||drude)warnings.push('Оптическая модель подбирается для каждой λ отдельно. Потери заданы проводимостью или током Друде.')
  const batch=Math.min(waves.length,32,Math.max(1,Math.floor(131072/cells)))
  const shared=cells*3*4<=16384
  // Six buffers. Reuse across batches to keep the allocation predictable.
  const sizes=[PARAM,batch*16,batch*cells*16,batch*2*cells*12,batch*2*32,batch*2*32]
  return {cells,src,near,far,front,batch,sizes,waves,segments,shared,warnings}
}

export function planFDTD(spec){
  const a=setup(spec)
  return {bytes:a.sizes.reduce((a,b)=>a+b,0),maxBuffer:Math.max(...a.sizes),
    cells:a.cells,batch:a.batch,shared:a.shared,workgroupBytes:a.shared?Math.ceil(a.cells*12/16)*16:0}
}

// Store cell averages of epsilon, not n, for fractional end cells.
// A bilinear loss term and a staggered Drude current are calibrated to the
// discrete Fourier frequency rather than to the continuous-time frequency.
function media(plan,spec,first,count){
  const {cells,front,segments,waves}=plan
  const out=new Float32Array(count*cells*4)
  for(let j=0;j<count;j++){
    const s=waves[first+j].omega*.5
    const tan=Math.tan(s), h2=4*Math.sin(s)**2
    const re=new Float64Array(cells).fill(1),im=new Float64Array(cells)
    for(const [q,layer] of spec.layers.entries()){
      const [n,k]=layer.nk[first+j],{start,end}=segments[q]
      for(let u=Math.floor(start);u<Math.ceil(end);u++){
        const fraction=Math.min(end,u+1)-Math.max(start,u)
        re[front+u]+=fraction*(n*n-k*k-1)
        im[front+u]+=fraction*(2*n*k)
      }
    }
    for(let i=0;i<cells;i++){
      const index=(j*cells+i)*4
      let eps=re[i],damp=0,a=0,b=0
      if(eps>=1){
        damp=im[i]*tan
      }else{
        eps=2+Math.hypot(re[i],im[i])
        const delta=eps-re[i],ratio=im[i]/delta
        const loss=ratio*tan
        a=(1-loss)/(1+loss)
        b=h2*delta*(1+ratio*ratio)/(1+loss)
        if(h2*delta*(1+ratio*ratio)>=4*(eps-1))throw Error('Для устойчивого расчёта Друде требуется меньший шаг сетки.')
      }
      out[index]=(eps-damp)/(eps+damp)
      out[index+1]=1/(eps+damp)
      out[index+2]=a
      out[index+3]=b
    }
  }
  return out
}

function kernel({shared,cells}){
  // If the whole domain fits on-chip cache it for each block of timesteps.
  // Larger domains use disjoint storage slices, still one WG per domain.
  const field=shared?'scratch':'state'
  const sync=shared?'workgroupBarrier();':'storageBarrier();'
  return `
struct Params {
  size: u32, start: u32, steps: u32, count: u32,
  source: u32, near: u32, far: u32, reserved: u32
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> waves: array<vec4f>;
@group(0) @binding(2) var<storage, read> material: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> state: array<f32>;
@group(0) @binding(4) var<storage, read_write> monitors: array<vec4f>;
${shared?'var<workgroup> scratch: array<f32, '+(cells*3)+'>;':''}

@compute @workgroup_size(${PITCH})
fn evolve(@builtin(local_invocation_index) id: u32,
          @builtin(workgroup_id) gid: vec3u) {
  let n=p.size;
  let sampleID=gid.x/2u;
  let isFilm=gid.x%2u==1u;
  let globalOffset=gid.x*3u*n;
  let mb=gid.x*2u;
  let wave=waves[sampleID];
  let e=${shared?'0u':'globalOffset'};
  let h=e+n;
  let j=h+n;
  ${shared?`
  for(var i=id; i<3u*n; i+=${PITCH}u){
    scratch[i]=select(state[globalOffset+i],0.0,p.start==0u);
  }
  workgroupBarrier();`:''}
  var fieldDFT=vec4f(0.0);
  if(id==0u && p.start>0u){fieldDFT=monitors[mb];}
  for(var offset=0u; offset<p.steps; offset++){
    let tick=p.start+offset;
    // H[i] is staggered half a cell to the right of E[i].
    for(var i=id; i<n; i+=${PITCH}u){
      let E=${field}[e+i];
      if(i+1u==n){
        ${field}[h+i]=E;
      }else{
        ${field}[h+i]=${field}[h+i]+(E-${field}[e+i+1u]);
      }
    }
    ${sync}
    let phase=f32(tick)*wave.x;
    for(var i=id; i<n; i+=${PITCH}u){
      let E=${field}[e+i];
      var hm=-E;
      if(i>0u){hm=${field}[h+i-1u];}
      let curl=hm-${field}[h+i];
      var next=E+curl;
      if(isFilm){
        let c=material[sampleID*n+i];
        let current=c.z*${field}[j+i]+c.w*E;
        ${field}[j+i]=current;
        next=c.x*E+c.y*(curl-current);
      }
      if((i==p.source || i==p.source+1u) && phase<75.398223686){
        let u=phase*0.15915494309-6.0;
        next+=0.5*sin(phase)*exp(-0.5*u*u);
      }
      ${field}[e+i]=next;
    }
    ${sync}
    if(id==0u && tick<u32(wave.y)){
      let rotor=vec2f(cos(phase),sin(phase));
      fieldDFT+=vec4f(rotor*${field}[e+p.near],rotor*${field}[e+p.far]);
      if(tick+1u==u32(wave.z)){monitors[mb+1u]=fieldDFT;}
    }
  }
  if(id==0u){monitors[mb]=fieldDFT;}
  ${shared?`
  for(var i=id; i<3u*n; i+=${PITCH}u){state[globalOffset+i]=scratch[i];}
  `:''}
}`
}

function readout(raw,off){
  const at=i=>raw[off+i]
  const sq=(a,b)=>a*a+b*b
  const refR=sq(at(0),at(1)),refT=sq(at(2),at(3))
  if(!(refR>1e-10&&refT>1e-10))throw Error('WebGPU FDTD • опорный сигнал отсутствует. Проверьте драйвер, сетку и время.')
  const R=sq(at(8)-at(0),at(9)-at(1))/refR
  const T=sq(at(10),at(11))/refT
  const A=1-R-T
  if(!Number.isFinite(A))throw Error('WebGPU FDTD • поля разошлись. Уменьшите шаг сетки.')
  return {R,T,A,ratio:refT/refR}
}

export async function gpuFDTD(device,spec,{progress,signal}={}){
  const p=setup(spec)
  const {cells,batch,waves,sizes,warnings}=p
  const rows=[],buffers=[]
  aborted(signal)
  progress?.(0,'Подготовка WebGPU FDTD')
  let lost=false
  device.lost?.then(()=>{lost=true})
  const check=()=>{aborted(signal);if(lost)throw Error('Потеряно устройство WebGPU. Повторите расчёт после переоткрытия приложения.')}
  const shader=device.createShaderModule({label:'Optics • Yee 1D',code:kernel(p)})
  if(shader.getCompilationInfo){
    const info=await shader.getCompilationInfo()
    const issues=info.messages.filter(x=>x.type==='error')
    if(issues.length)throw Error('WGSL • '+issues.map(x=>x.lineNum+' '+x.message).join(' · '))
  }
  const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'evolve'}})
  const U=GPUBufferUsage,Q=device.queue
  try{
    check()
    const flags=[U.UNIFORM|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_DST,U.STORAGE|U.COPY_SRC,U.MAP_READ|U.COPY_DST]
    for(const [i,size] of sizes.entries()){
      buffers.push(device.createBuffer({label:'FDTD '+i,size,usage:flags[i]}))
    }
    const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
      entries:buffers.slice(0,5).map((buffer,binding)=>({binding,resource:{buffer}}))})
    const block=Math.max(8,Math.min(128,Math.floor(512000/(cells*batch))))
    for(let first=0;first<waves.length;first+=batch){
      check()
      const current=waves.slice(first,first+batch),count=current.length
      const stop=Math.max(...current.map(q=>q.stop))
      Q.writeBuffer(buffers[1],0,new Float32Array(current.flatMap(q=>[q.omega,q.stop,q.early,0])))
      Q.writeBuffer(buffers[2],0,media(p,spec,first,count))
      for(let start=0;start<stop;start+=block){
        check()
        const steps=Math.min(block,stop-start)
        Q.writeBuffer(buffers[0],0,new Uint32Array([cells,start,steps,count,p.src,p.near,p.far,0]))
        const enc=device.createCommandEncoder()
        if(start===0&&!p.shared)enc.clearBuffer(buffers[3])
        const pass=enc.beginComputePass()
        pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(2*count);pass.end()
        if(start+steps===stop)enc.copyBufferToBuffer(buffers[4],0,buffers[5],0,count*64)
        Q.submit([enc.finish()])
        if(start+steps===stop||Math.floor(start/block)%4===3){
          await Q.onSubmittedWorkDone()
          check()
          progress?.((first+count*(start+steps)/stop)/waves.length,
            'WebGPU FDTD · '+(first+1)+'–'+(first+count)+' из '+waves.length)
        }
      }
      await buffers[5].mapAsync(GPUMapMode.READ)
      const data=new Float32Array(buffers[5].getMappedRange().slice(0,count*64))
      buffers[5].unmap()
      check()
      for(let i=0;i<count;i++){
        const {R,T,A,ratio}=readout(data,16*i)
        const prior=readout(data,16*i+4)
        const wavelength=spec.wavelengths[first+i]
        if(Math.abs(ratio-1)>.001)warnings.push(wavelength+' нм • опорные сигналы R и T отличаются больше чем на 0,1 %.')
        if(Math.max(Math.abs(prior.R-R),Math.abs(prior.T-T))>.001)
          warnings.push(wavelength+' нм • остаточное поле меняет поток больше чем на 0,1 п.п. Увеличьте время затухания.')
        if(Math.min(R,T,A)<-.002||Math.max(R,T,A)>1.002)
          warnings.push(wavelength+' нм • нарушен баланс мощности. Уточните сетку и время затухания.')
        rows.push({wavelength,R,T,A})
      }
    }
    return {rows,done:true,warnings,meep:'WebGPU FDTD',error:''}
  }finally{for(const buffer of buffers)buffer.destroy()}
}
