import {$,esc,api,dialog,toast,download} from './common.js'

const fmt=b=>b==null?'нет данных':b>=2**30?(b/2**30).toLocaleString('ru-RU',{maximumFractionDigits:2})+' ГиБ':(b/2**20).toLocaleString('ru-RU',{maximumFractionDigits:1})+' МиБ'
const key='optics3.device'
let choice='CPU',lastCheck=null
try{if(localStorage.getItem(key)==='GPU')choice='GPU'}catch{}
export const deviceChoice=()=>choice
let currentPage='model'
export const report=()=>lastCheck
export function updateBadge(k){
 if(k)currentPage=k
 const el=$('resources')
 const gpu=choice==='GPU'&&['model','volume'].includes(currentPage)
 el.classList.toggle('isgpu',gpu)
 el.classList.toggle('rejected',lastCheck?.ok===false)
 $('resourceName').textContent=gpu?'GPU':'CPU'
 el.title='Настройки вычислений · процессор, видеокарта и память'+(lastCheck?'\n'+lastCheck.need.label+' · ОЗУ '+fmt(lastCheck.need.ram)+' · диск '+fmt(lastCheck.need.disk):'')
}
window.addEventListener('capacity',e=>{lastCheck=e.detail;updateBadge()})

async function findGPU(){
 if(!navigator.gpu)throw Error('WebGPU недоступен. Проверьте драйвер, аппаратное ускорение и версию Edge или Chrome.')
 const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'})
 if(!adapter)throw Error('Браузер не обнаружил адаптер WebGPU. Проверьте драйвер и аппаратное ускорение.')
 const info=adapter.info||await adapter.requestAdapterInfo?.()||{}
 const name=info.description||[info.vendor,info.architecture,info.device].filter(Boolean).join(' ')||'Адаптер WebGPU'
 if(info.isFallbackAdapter||adapter.isFallbackAdapter||/swiftshader|llvmpipe|lavapipe|software|warp\b|basic render/i.test(name+' '+info.architecture)){
  throw Error('Обнаружен программный адаптер '+name+'. Для режима GPU нужна видеокарта с поддержкой WebGPU.')
 }
 return {adapter,name}
}
async function gpuModule(p){
 if(p.mode==='tmm'){
  const m=await import('./gputmm.js')
  return [m.planTMM,m.gpuTMM,'WebGPU · TMM']
 }
 if(p.layers.some(a=>a.shape!=='film')){
  const m=await import('./gpu3d.js')
  return [m.plan3D,m.gpu3D,'WebGPU · FDTD 3D']
 }
 const m=await import('./gpufdtd.js')
 return [m.planFDTD,m.gpuFDTD,'WebGPU · FDTD 1D']
}

function verifyBuffers(plan,limits){
 if(!Number.isSafeInteger(plan.bytes)||!Number.isSafeInteger(plan.maxBuffer)||plan.bytes<=0||plan.maxBuffer<=0)throw Error('Неверные параметры буферов WebGPU.')
 const limit=Math.min(limits.maxBufferSize,limits.maxStorageBufferBindingSize)
 if(plan.maxBuffer>limit)throw Error('Буфер '+fmt(plan.maxBuffer)+' больше допустимого размера WebGPU '+fmt(limit)+'. Уменьшите сетку или спектральный диапазон.')
}
export async function computeGPU(task,signal,progress){
 const {project}=task
 let ticket,device,heartbeat,exception
 try{
  progress(0,'Проверка памяти и видеокарты')
  const [planner,run,label]=await gpuModule(project)
  const {adapter,name}=await findGPU()
  const {spec,notes}=await api('gpu-prepare',task)
  const plan=planner(spec)
  verifyBuffers(plan,adapter.limits)
  signal.throwIfAborted()
  const check=await api('gpu-start',{...task,bytes:plan.bytes})
  ticket=check.ticket
  heartbeat=setInterval(()=>api('renew',{ticket}).catch(e=>{exception=e}),25000)
  const requiredLimits={}
  if(plan.maxBuffer>128*1024**2)requiredLimits.maxStorageBufferBindingSize=plan.maxBuffer
  if(plan.maxBuffer>256*1024**2)requiredLimits.maxBufferSize=plan.maxBuffer
  device=await adapter.requestDevice({requiredLimits})
  device.addEventListener('uncapturederror',e=>{exception=Error('WebGPU · '+e.error.message)})
  verifyBuffers(plan,device.limits)
  signal.throwIfAborted()
  device.pushErrorScope('out-of-memory');device.pushErrorScope('validation')
  const r=await run(device,spec,{progress:(v,t)=>{if(exception)throw exception;signal.throwIfAborted();progress(v,t||label)},signal})
  const err=await device.popErrorScope(),oom=await device.popErrorScope()
  if(oom||err)throw Error('Ошибка WebGPU · '+(oom||err).message)
  if(exception)throw exception
  signal.throwIfAborted()
  if(!Array.isArray(r.rows)||r.rows.length!==spec.wavelengths.length||r.rows.some((a,i)=>a.wavelength!==spec.wavelengths[i]||![a.R,a.T,a.A].every(Number.isFinite)))throw Error('GPU вернул неполные данные. Проверьте сетку и повторите расчёт.')
  delete r.meep
  return {...r,done:true,backend:label,adapter:name,device:'GPU',gpuBytes:plan.bytes,
   warnings:[...new Set([...notes,...r.warnings||[]])]}
 }finally{
  clearInterval(heartbeat);device?.destroy()
  if(ticket)await api('finish',{ticket}).catch(()=>{})
 }
}
function draw(r){
 const {system:s,need:n}=r
 let row=(label,k)=>`<div><span>${label}</span><b>${fmt(n[k])}</b><span>${fmt(r.available[k])}</span>${r.available[k]==null?'<small>По лимитам</small>':`<strong class="${r.available[k]<n[k]?'bad':''}">${k==='vram'?'Оценка':r.available[k]>=n[k]?'Достаточно':'Мало'}</strong>`}</div>`
 return `<div class="hw-sub"><b>${esc(n.label)}</b><span class="push"></span>${n.shape?esc(n.shape.join(' × '))+' · '+Math.round(n.shape.reduce((a,b)=>a*b)).toLocaleString('ru-RU')+' ячеек':''}</div>
 <div class="hw-grid"><div><small>Ресурс</small><small>Оценка</small><small>Доступно¹</small><small>Статус</small></div>${row('ОЗУ','ram')+row('Диск','disk')+(n.vram?row('Память GPU²','vram'):'')}</div>
 ${r.errors.map(e=>'<p class="error">'+esc(e)+'</p>').join('')}
 <p class="hint">¹ После вычета запаса по 256 МиБ на ОЗУ и диск, а также заявок запущенных расчётов. Проверка обязательна при каждом запуске. Числа являются оценкой пикового использования.</p>
 ${n.vram?'<p class="hint">² DXGI показывает бюджет процесса мониторинга. Доступность памяти браузера дополнительно проверяется при выделении буферов WebGPU.</p>':''}
 <div class="hw-info">
 <div>${s.native?'Доступно с учётом лимита Windows':'Свободная ОЗУ Linux / WSL'}<b>${fmt(s.native?s.ram:s.linux)}</b></div>
 ${s.host?'<div>Свободная ОЗУ Windows<b>'+fmt(s.host.ram_available)+'</b></div>':''}
 ${s.disks.map(a=>`<div title="${esc(a.path)}">${esc(a.name)}<b>${fmt(a.free)}</b></div>`).join('')}
 ${(s.host?.gpus||[]).map(g=>`<div title="${esc(g.name)}">${esc(g.name)} · бюджет DXGI<b>${fmt(g.available_bytes)}</b></div>`).join('')}
 </div>${r.notes.map(x=>'<p class="hint">'+esc(x)+'</p>').join('')}`
}
async function verifyGPU(){
 const p={name:'Контроль',mode:'tmm',px:360,py:360,dx:2,r:200,t:200,pad:180,pml:420,decay:24,pol:'Ex',
  wavelengths:[500,600,700],layers:[{name:'Контрольный образец',shape:'film',x:120,y:120,thickness:120,mat:{id:'constant',n:1.7,k:.15}}]}
 const output=$('hwTestOut'),button=$('hwTest')
 button.disabled=true
 try{
  output.textContent='Контрольная плёнка 120 нм · 500, 600, 700 нм'
  const cpu=await api('run',{project:p,materials:{}})
  if(!cpu.done||cpu.error)throw Error(cpu.error||'Нет опорного спектра')
  const results=[]
  for(const mode of ['tmm','meep']){
   const gpu=await computeGPU({project:{...p,mode},materials:{}},new AbortController().signal,(x,t)=>{output.textContent=t+' · '+Math.round(x*100)+' %'})
   const delta=Math.max(...gpu.rows.map((v,i)=>Math.max(...['R','T','A'].map(k=>Math.abs(v[k]-cpu.rows[i][k])))))
   if(!Number.isFinite(delta)||delta>(mode==='tmm'?5e-5:.0015))throw Error(gpu.backend+' · не пройдена проверка. Расхождение с TMM на CPU '+fmtDelta(delta))
   results.push((mode==='tmm'?'TMM':'FDTD 1D')+' · '+fmtDelta(delta))
  }
  output.textContent='Проверка пройдена. Максимальное расхождение с TMM на CPU для плёнки 120 нм при 500, 600 и 700 нм — '+results.join(', ')
 }catch(e){output.textContent=e.message}
 finally{button.disabled=false}
}
const fmtDelta=v=>(100*v).toLocaleString('ru-RU',{maximumSignificantDigits:4})+' п. п.'
export function configure(task,current,busy,render){
 const outside=current!=='model'
 let draft=choice,seq=0,latest
 dialog('Настройки вычислений',`<p class="hint">Выбор устройства действует в модели и 3D CAD. В CAD на GPU доступны спектр и поля одной сцены при нормальном падении. Серии, нагрев и поиск выполняются на CPU. Обработка измерений, лазер, электрические и технологические задачи используют CPU. Выбор сохраняется на этом компьютере.</p>
 <div class="hw-choice">
 <button id="hwCpu"><b>CPU · процессор</b><span>Meep 1D и 3D, TMM · двойная точность</span></button>
 <button id="hwGpu"><b>GPU · видеокарта</b><span>WebGPU · TMM, FDTD 1D и 3D · float32</span></button>
 </div>
 <div id="hwGraphic" class="hint"></div><div class="row"><button id="hwTest" hidden>Сверить CPU и GPU</button><span id="hwTestOut" class="hint"></span></div>
 <div class="row"><h3>Оценка ресурсов перед запуском</h3><span class="push"></span><button id="hwRecheck">Обновить</button></div>
 <div id="hwContent"></div>
 ${lastCheck?'<details id="hwPrevious" '+(outside?'open':'')+'><summary>Последняя проверка · '+esc(lastCheck.need.label)+' · '+new Date(lastCheck.system.ts*1000).toLocaleTimeString('ru-RU')+'</summary>'+draw(lastCheck)+'</details>':''}
 <div class="row hw-actions"><button id="hwDownload">Отчёт JSON</button><span class="push"></span><button id="hwApply" class="primary">Применить</button></div>`,710)
 const target=$('hwContent'),info=$('hwGraphic'),apply=$('hwApply')
 async function refresh(next){
  const round=++seq
  info.className='hint';draft=next
  $('hwTest').hidden=true;$('hwTestOut').textContent=''
  $('hwCpu').classList.toggle('chosen',draft==='CPU');$('hwGpu').classList.toggle('chosen',draft==='GPU')
  info.textContent=draft==='GPU'?'Поиск WebGPU…':''
  target.textContent='Подсчёт ресурсов…';apply.disabled=true;latest=null
  const gpu=draft==='GPU'
  let valid=true
  try{
   const r=await api('capacity',{kind:gpu?'gpu':task.cad?'volume':'run',data:task.cad&&!gpu?{project:task.project,options:task.cad}:task})
   if(seq!==round||!target.isConnected)return
   latest=r;target.innerHTML=draw(r)
   if(gpu){
    const {adapter,name}=await findGPU()
    if(seq!==round||!target.isConnected)return
    $('hwTest').hidden=busy
    info.textContent=name+' · максимальный буфер '+fmt(adapter.limits.maxStorageBufferBindingSize)
    if(r.ok){
     try{
      const [planner]=await gpuModule(task.project)
      const {spec}=await api('gpu-prepare',{...task,inspection:true})
      if(seq!==round||!target.isConnected)return
      const plan=planner(spec)
      verifyBuffers(plan,adapter.limits)
      info.textContent+=' · буферы задачи '+fmt(plan.bytes)
      info.className='hint hw-good'
     }catch(e){
      if(seq===round)info.textContent+=' · '+e.message+' Устройство можно выбрать для другой задачи.'
     }
    }
   }
  }catch(e){if(seq===round){info.textContent=e.message;valid=false}}
  finally{if(seq===round)apply.disabled=busy||!valid&&gpu}
 }
 $('hwTest').onclick=verifyGPU
 $('hwCpu').onclick=()=>refresh('CPU');$('hwGpu').onclick=()=>refresh('GPU')
 $('hwRecheck').onclick=()=>refresh(draft)
 $('hwDownload').onclick=()=>download('Optics-resources.json',JSON.stringify({estimate:latest,last:lastCheck},null,2))
 $('hwApply').onclick=()=>{
  choice=draft
  try{localStorage.setItem(key,choice)}catch{}
  $('dialog').close();updateBadge();render()
  toast('Устройство для оптической модели · '+choice)
 }
 refresh(choice)
}
