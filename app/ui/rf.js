import {api,chart,csv,legend,num} from './common.js'
import {driveSpectrum} from './rfDrive.js'

const examples = {
 matched: {file:'rf-matched.s2p', fit:'', backed:false},
 hanger: {file:'rf-hanger.s2p', fit:'S21', backed:false},
 salisbury: {file:'rf-salisbury.s1p', fit:'', backed:true},
 diagnostic: {file:'rf-diagnostic.s2p', fit:'', backed:false}
}
const precision=value=>value!==0&&Math.abs(value)<1e-4?value.toExponential(3).replace('.',','):num(value,8)
const frequency=hz=>precision(hz/1e9)+' ГГц'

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
    <option value="diagnostic">Проверка матрицы S</option>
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
    <details id="rf-diagnostics">
     <summary id="rf-checks"></summary>
     <p id="rf-passivity" class="hint"></p>
     <p id="rf-reciprocity" class="hint"></p>
     <p id="rf-optimum" class="hint"></p>
     <p class="hint">Порог 10⁻⁹ служит для отсечения погрешностей округления. Сопоставьте отклонения с неопределённостью измерений. Проверены только частоты файла.</p>
    </details>
    <div class="row"><label>Вид <select id="rf-view"><option value="power">Мощность</option>
      <option value="bounds">Границы остатка мощности</option>
      <option value="drive">Два когерентных входа</option>
      <option value="reciprocity">Взаимность · |S₁₂ − S₂₁|</option>
      <option value="phase">Фаза, °</option><option value="delay">Задержка, нс</option>
      <option value="complex">Действительная и мнимая части</option></select></label>
      <label id="rf-trace-wrap" hidden>Канал <select id="rf-trace"><option>S11</option><option>S21</option><option>S12</option><option>S22</option></select></label></div>
    <p id="rf-explanation" class="hint" hidden></p>
    <div id="rf-drive" class="row" hidden>
     <label>Мощность входа 2, % <input type="number" step="any" min="0" max="100" required value="50" id="rf-share"></label>
     <label>φ₂ − φ₁, ° <input type="number" step="any" min="-360" max="360" required value="0" id="rf-phase"></label>
     <button id="rf-best" title="Применить возбуждение для наибольшего остатка в файле">Взять оптимум</button>
     <button id="rf-save-drive">CSV двух входов</button>
    </div>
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
  el('file').value=''
  install(null)
  setStatus('')
  if(!example)return
  try{
   const data=await api('rf-example',{name:example.file})
   if(ticket!==revision)return
   install(data)
   el('view').value=example===examples.diagnostic?'bounds':'power'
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

 function showDiagnostics(){
  const d=result.diagnostics,two=result.ports===2
  for(const option of el('view').options){
   if(['bounds','reciprocity','drive'].includes(option.value)){
    if(!two&&option.selected)el('view').value='power'
    option.disabled=option.hidden=!two
   }
  }
  el('checks').textContent=(d.passivity_violations?
   `Выходная мощность выше входной · ${d.passivity_violations} из ${result.rows.length}`:
   'Пассивность · превышений нет')+(two?` · max |S₁₂ − S₂₁| = ${precision(d.max_reciprocity_error)}`:'')
  el('diagnostics').open=d.passivity_violations>0
  el('passivity').textContent=`Минимальный остаток ${precision(d.min_unobserved_power*100)} % при ${frequency(d.min_frequency_hz)}. `+
   (two?'Проверены все соотношения фаз и мощностей на двух входах.':'Проверено только отражение S₁₁.')
  el('reciprocity').hidden=el('optimum').hidden=!two
  if(!two)return
  el('reciprocity').textContent=d.reciprocity_deviations?
   `Различие S₁₂ и S₂₁ выше порога в ${d.reciprocity_deviations} точках. Максимум при ${frequency(d.reciprocity_frequency_hz)}. Проверьте, ожидается ли взаимность образца.`:
   'Комплексные S₁₂ и S₂₁ совпадают в пределах порога.'
  const optimum=d.optimum
  el('best').disabled=!optimum
  el('optimum').textContent=`Максимальный остаток ${precision(d.max_unobserved_power*100)} % при ${frequency(d.max_frequency_hz)}. `+
   (optimum?`Доля мощности на входе 2 — ${num(optimum.port2_power_share*100,5)} %.`+
    (optimum.phase_2_minus_1_deg==null?'':` Разность фаз φ₂ − φ₁ = ${num(optimum.phase_2_minus_1_deg,4)}°.`):
    'В этой точке влияние распределения мощности и фаз ниже порога.')
 }

 function draw(){
  if(!result)return
  const two=result.ports===2
  const column=name=>result.columns.indexOf(name)
  let curves,names,format=false,rows=result.rows
  const driving=two&&el('view').value==='drive'
  el('drive').hidden=!driving
  el('save-drive').onclick=null
  el('explanation').hidden=el('view').value!=='bounds'
  el('explanation').textContent='Минимум и максимум по всем когерентным возбуждениям двух портов. В остаток входят потери и выход через неучтённые каналы.'
  el('trace-wrap').hidden=el('view').value!=='complex'||!two
  if(driving){
   const valid=el('share').checkValidity()&&el('phase').checkValidity()
   el('save-drive').disabled=!valid
   if(!valid){
    chart(el('chart'),[],[])
    el('legend').textContent='Допустимая мощность 0–100 %, разность фаз от −360° до 360°.'
    return
   }
   const share=el('share').valueAsNumber/100,phase=el('phase').valueAsNumber
   rows=driveSpectrum(result,share,phase)
   curves=[1,2,3]
   names=['Выход 1','Выход 2','Остаток мощности']
   format=true
   el('save-drive').onclick=()=>csv('rf-drive',
    ['frequency_hz','output_1','output_2','unobserved_power','input_2_share','phase_2_minus_1_deg'],
    rows.map(r=>[...r,share,phase]))
  }else if(el('view').value==='power'){
   curves=two?[5,6,7]:[5,7]
   names=two?['R','T','Остаток мощности']:['R',result.backed?'Поглощение при T = 0':'1 − R']
   format=true
  }else if(el('view').value==='bounds'){
   curves=[column('min_unobserved_power'),column('max_unobserved_power'),column('unobserved_power')]
   names=['Минимум','Максимум','Только вход 1']
   format=true
  }else if(el('view').value==='reciprocity'){
   curves=[column('reciprocity_error')]
   names=['|S₁₂ − S₂₁|']
  }else if(el('view').value==='complex'){
   const trace=two?el('trace').value:'S11'
   const name={S11:'S₁₁',S21:'S₂₁',S12:'S₁₂',S22:'S₂₂'}[trace]
   curves=[column(trace+'_re'),column(trace+'_im')]
   names=['Re '+name,'Im '+name]
  }else{
   const start=el('view').value==='phase'?8:10
   curves=two?[start,start+1]:[start]
   names=two?['S₁₁','S₂₁']:['S₁₁']
  }
  const factor=el('view').value==='delay'?1e9:1
  // Keep the extrema of each plotted channel when displaying dense sweeps.
  const stride=Math.ceil(rows.length/1400),points=[]
  for(let i=0;i<rows.length;i+=stride){
   const end=Math.min(i+stride,rows.length)
   const chosen=new Set([i,end-1])
   for(const c of curves){
    let lo=i,hi=i
    for(let j=i+1;j<end;j++){
     const value=rows[j][c]
     if(value==null)continue
     if(rows[lo][c]==null||value<rows[lo][c])lo=j
     if(rows[hi][c]==null||value>rows[hi][c])hi=j
    }
    chosen.add(lo);chosen.add(hi)
   }
   for(const index of [...chosen].sort((a,b)=>a-b)){
    const row=rows[index]
    points.push([row[0]/1e9,...curves.map(c=>row[c]==null?null:row[c]*factor)])
   }
  }
  chart(el('chart'),points,names,format,row=>{
   el('legend').innerHTML=frequency(row[0]*1e9)+' '+legend(names,row.slice(1).map(v=>
    v==null?'—':format?precision(v*100)+' %':precision(v)))
  },'ГГц')
 }
 el('view').onchange=el('trace').onchange=draw
 el('share').oninput=el('phase').oninput=draw
 el('best').onclick=()=>{
  const optimum=result.diagnostics.optimum
  el('share').value=+Math.min(100,optimum.port2_power_share*100).toPrecision(12)
  el('phase').value=+(optimum.phase_2_minus_1_deg??0).toPrecision(12)
  draw()
 }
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
   const demo=el('example').value==='diagnostic'?'Три независимых примера. На 1 ГГц проверьте усиление, на 2 ГГц — взаимность, на 3 ГГц — гашение выходных волн.':''
   el('warning').textContent=[demo,result.fit_error,q?.warning,result.negative_balance_points?
    `При возбуждении порта 1 остаток отрицателен в ${result.negative_balance_points} точках. Проверьте калибровку и активность образца.`:''
   ].filter(Boolean).join(' ')
   showDiagnostics()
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
