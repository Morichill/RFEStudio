import {api,chart,csv,legend,num} from './common.js'

const examples = {
 matched: {file:'rf-matched.s2p', fit:'', backed:false},
 hanger: {file:'rf-hanger.s2p', fit:'S21', backed:false},
 salisbury: {file:'rf-salisbury.s1p', fit:'', backed:true}
}

export function mount(root,context){
 root.innerHTML=`
 <div class="rf-work">
  <aside class="rf-controls">
   <h2>Touchstone</h2>
   <label>Файл .s1p, .s2p или .ts<input id="rf-file" type="file" accept=".s1p,.s2p,.ts"></label>
   <p id="rf-name" class="hint">Файл не выбран</p>
   <label>Пример<select id="rf-example">
    <option value="">Выберите пример</option><option value="matched">Согласованная линия</option>
    <option value="hanger">Боковой резонатор</option><option value="salisbury">Поглотитель Солсбери</option>
   </select></label>
   <label>Устройство<select id="rf-device"><option value="">CPU</option></select></label>
   <label class="rf-check"><input id="rf-backed" type="checkbox"> 1 порт с экраном, T = 0</label>
   <fieldset>
    <legend>Добротность</legend>
    <label>Канал<select id="rf-channel"><option value="">Без подгонки</option><option>S11</option><option>S21</option></select></label>
    <div id="rf-fit-fields" hidden>
     <div class="rf-window"><label>От, ГГц<input id="rf-min" type="number" step="any" min="0"></label>
     <label>До, ГГц<input id="rf-max" type="number" step="any" min="0"></label></div>
     <label>Задержка тракта, нс<input id="rf-delay" type="number" step="any" value="0"></label>
     <label class="rf-check"><input id="rf-hanger" type="checkbox"> Боковая связь S₂₁, разделить Qᵢ и Qₑ</label>
    </div>
   </fieldset>
   <div class="row"><button id="rf-run" class="primary" disabled>Рассчитать</button><button id="rf-stop" disabled>Остановить</button></div>
   <p id="rf-status" class="hint" role="status"></p>
  </aside>
  <div class="rf-results">
   <div class="row"><h2>Спектр</h2><span class="push"></span><button id="rf-export" disabled>CSV</button></div>
   <p id="rf-summary" class="hint">Откройте Touchstone или выберите пример.</p>
   <div id="rf-output" hidden>
    <div id="rf-q" class="rf-q"></div><p id="rf-warning" role="status" class="hint"></p>
    <div class="row"><label>Вид <select id="rf-view"><option value="power">Мощность</option>
      <option value="phase">Фаза, °</option><option value="delay">Задержка, нс</option>
      <option value="complex">Действительная и мнимая части</option></select></label>
      <label id="rf-trace-wrap" hidden>Канал <select id="rf-trace"><option>S11</option><option>S21</option></select></label></div>
    <div id="rf-chart" class="rf-chart"></div><div id="rf-legend" class="row"></div>
   </div>
  </div>
 </div>`
 const el=id=>root.querySelector('#rf-'+id)
 let input=null,result=null,busy=false,revision=0
 const setStatus=s=>{el('status').textContent=s}
 const fields=()=>{
  const channel=el('channel').value
  el('fit-fields').hidden=!channel
  el('hanger').disabled=channel!=='S21'
 }

 function install(data){
  input=data
  result=null
  el('name').textContent=data?.filename||'Файл не выбран'
  el('summary').textContent='Результат появится после расчёта.'
  el('output').hidden=true
  el('run').disabled=!data
  el('export').disabled=true
 }

 el('file').onchange=async()=>{
  const file=el('file').files[0],ticket=++revision
  el('example').value=''
  install(null)
  setStatus('')
  if(!file)return
  if(file.size>16*2**20){setStatus('Файл превышает 16 МиБ.');return}
  try{
   const text=await file.text()
   if(ticket!==revision)return
   install({text,filename:file.name})
   el('backed').checked=false
   el('channel').value=''
   el('delay').value=0
   el('hanger').checked=false
   fields()
  }catch(error){if(ticket===revision)setStatus(error.message)}
 }
 el('example').onchange=async()=>{
  const example=examples[el('example').value],ticket=++revision
  if(!example)return
  el('file').value=''
  install(null)
  setStatus('')
  try{
   const data=await api('rf-example',{name:example.file})
   if(ticket!==revision)return
   install(data)
   el('channel').value=example.fit
   el('backed').checked=example.backed
   el('min').value=9.95
   el('max').value=10.05
   el('delay').value=1.8
   el('hanger').checked=true
   fields()
  }catch(error){if(ticket===revision)setStatus(error.message)}
 }
 el('channel').onchange=fields

 function draw(){
  if(!result)return
  const two=result.ports===2
  let curves,names,format
  el('trace-wrap').hidden=el('view').value!=='complex'||!two
  if(el('view').value==='power'){
   curves=two?[5,6,7]:[5,7]
   names=two?['R','T','Остаток мощности']:['R',result.backed?'Поглощение при T = 0':'1 − R']
   format=true
  }else if(el('view').value==='complex'){
   const offset=two&&el('trace').value==='S21'?3:1
   const name=offset===3?'S₂₁':'S₁₁'
   curves=[offset,offset+1]
   names=['Re '+name,'Im '+name]
  }else{
   const start=el('view').value==='phase'?8:10
   curves=two?[start,start+1]:[start]
   names=two?['S₁₁','S₂₁']:['S₁₁']
  }
  const factor=el('view').value==='delay'?1e9:1
  // Keep the extrema of each plotted channel when displaying dense sweeps.
  const stride=Math.ceil(result.rows.length/1400),points=[]
  for(let i=0;i<result.rows.length;i+=stride){
   const end=Math.min(i+stride,result.rows.length)
   const chosen=new Set([i,end-1])
   for(const c of curves){
    let lo=i,hi=i
    for(let j=i+1;j<end;j++){
     const value=result.rows[j][c]
     if(value==null)continue
     if(result.rows[lo][c]==null||value<result.rows[lo][c])lo=j
     if(result.rows[hi][c]==null||value>result.rows[hi][c])hi=j
    }
    chosen.add(lo);chosen.add(hi)
   }
   for(const index of [...chosen].sort((a,b)=>a-b)){
    const row=result.rows[index]
    points.push([row[0]/1e9,...curves.map(c=>row[c]==null?null:row[c]*factor)])
   }
  }
  chart(el('chart'),points,names,format,row=>{
   el('legend').innerHTML=legend(names,row.slice(1).map(v=>num(format?v*100:v,5)+(format&&v!=null?' %':'')))
  },'ГГц')
 }
 el('view').onchange=el('trace').onchange=draw
 el('export').onclick=()=>{if(result)csv('rf-spectrum',result.columns,result.rows)}
 el('stop').onclick=()=>context.stopStudy()
 el('run').onclick=async()=>{
  if(!input||busy)return
  const options={...input,backed:el('backed').checked}
  if(el('device').value!=='')options.gpu=Number(el('device').value)
  if(el('channel').value){
   options.fit={channel:el('channel').value,min_hz:el('min').valueAsNumber*1e9,
    max_hz:el('max').valueAsNumber*1e9,delay_s:el('delay').valueAsNumber*1e-9,
    hanger:el('hanger').checked}
   if(!(options.fit.min_hz>0&&options.fit.max_hz>options.fit.min_hz&&Number.isFinite(options.fit.delay_s))){
    setStatus('Проверьте границы окна подгонки и задержку.');return
   }
  }
  busy=true
  for(const id of ['file','example','run'])el(id).disabled=true
  el('stop').disabled=false
  try{
   result=await context.study('rf_network',null,options,(_,stage)=>setStatus(stage))
   el('output').hidden=false
   el('export').disabled=false
   el('summary').textContent=`${result.ports===1?'1 порт':'2 порта'} · частотных точек — ${result.rows.length} · Z₀ ${result.z0_ohm.map(z=>num(z,3)).join(' / ')} Ом · ${result.device}`
   const q=result.fit
   el('q').textContent=q?`f₀ ${num(q.f0_hz/1e9,9)} ГГц · Δf ${num(q.fwhm_hz/1e6,5)} МГц · Qₗ ${num(q.q_loaded,3)}`+
    (q.q_internal==null?'':` · Qᵢ ${num(q.q_internal,3)} · Qₑ ${num(q.q_external,3)}`):''
   el('warning').textContent=[result.fit_error,q?.warning,result.negative_balance_points?
    `Отрицательный остаток мощности в ${result.negative_balance_points} точках. Проверьте калибровку и активность образца.`:''
   ].filter(Boolean).join(' ')
   draw()
  }catch(error){setStatus(error.message)}
  finally{
   busy=false
   for(const id of ['file','example','run'])el(id).disabled=false
   el('stop').disabled=true
  }
 }

 let queried=false
 return {async open(){
  if(queried)return
  queried=true
  try{
   const devices=await api('rf-devices')
   devices.forEach((name,index)=>el('device').add(new Option('OpenCL FP64 · '+name,index)))
  }catch(error){setStatus(error.message);queried=false}
 }}
}
