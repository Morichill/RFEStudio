import {api,dialog,esc,table,csv,toast,download,num} from './common.js'
import {spectrumPanel,mountSpectrum} from './floquetPanel.js'
import {jonesPanel,mountJones,updateJones} from './jones.js'
import {originPanel,updateOrigins} from './yeeOrigins.js'
import {rcwaPortsPanel,updateRcwaPorts} from './rcwaPorts.js'
const $=id=>document.getElementById('lab'+id),fmt=x=>Number(x.toPrecision(5)).toString()
const factorizationNames={direct:'Прямая для решёток X–Y',normal:'По воксельным нормалям X–Y',
 analytic:'По аналитическим нормалям CAD'}
const geometryNames={voxel:'По сетке CAD',analytic:'По контурам блоков и эллипсов'}
export function controls(c,index,run,loadAbsorber,estimate){
 const a=c.study35||{},o=c.objects[index],field=(key,title,value)=>`<label>${title}<input type="number" step="any" id="lab${key}" value="${esc(a[key]??value)}"></label>`
 dialog('Анализ 3D · '+c.lo+' нм',`<p id="labRunHint">Используется первая длина волны. Оси серии временно отключены.</p>
 <select id="labMode"><option value="field">Ближнее поле и дифракция · CPU / GPU</option><option value="floquet">Порядки Флоке и угловой спектр</option><option value="rcwa">RCWA · периодические слои</option><option value="heat">Поле и нагрев · CPU</option><option value="charge">Поле, нагрев и p–n-переход · CPU</option><option value="inverse">Обратное проектирование · CPU</option></select>
 <section id="labRCWA" hidden><div class="labGrid">${field('harmonics_x','Макс. порядок по X',7)}${field('harmonics_y','Макс. порядок по Y',1)}</div>
 <label>Факторизация Фурье<select id="labFactorization">${Object.entries(factorizationNames).map(([id,name])=>`<option value="${id}">${name}</option>`).join('')}</select></label>
 <label id="labProjectorRow">Сетка проектора нормалей<select id="labProjectorRefinement">
 <option value="1">Шаг CAD</option><option value="2">½ шага CAD</option><option value="4">¼ шага CAD</option><option value="8">⅛ шага CAD</option>
 </select></label>
 <label>Геометрия материалов<select id="labRCWAGeometry">${Object.entries(geometryNames).map(([id,name])=>`<option value="${id}">${name}</option>`).join('')}</select></label>
 <label>Коэффициенты Фурье<select id="labRCWADevice"><option value="">CPU</option></select></label>
 <label class="labCheck"><input id="labJones" type="checkbox"> Матрицы Джонса · обе поляризации и оптимум поглощения</label>
 <label class="labCheck"><input id="labTwoPort" type="checkbox"> Двухпортовая матрица · Touchstone</label>
 <p class="hint">Моды и матрицы рассеяния рассчитываются на CPU. Коэффициенты материалов и проектора границ можно собрать на OpenCL FP64.</p>
 <p id="labCost" role="status"></p></section>
 <section id="labPhysical"><div class="labGrid">${field('I','Облучённость по лучу, Вт/м²',1000)}</div>
 <div id="labFloquet" hidden><label class="labCheck"><input id="labSpectraOnly" type="checkbox" ${a.floquet_spectra_only===true?'checked':''}> Только спектр, без карты поля</label>
 <label id="labLossDeviceWrap">Карта потерь<select id="labLossDevice"><option value="">CPU</option></select></label>
 <div class="labGrid">${field('yee_x','Сдвиг Йи X, доля шага',0)}${field('yee_y','Сдвиг Йи Y, доля шага',0)}${field('yee_z','Сдвиг Йи Z, доля шага',0)}</div>
 <label class="labCheck"><input id="labYeeSmooth" type="checkbox" ${a.yee_smoothing===true?'checked':''}> Субпиксельное усреднение Meep</label>
 <label>Шаг сетки Йи<select id="labYeeRefinement"><option value="1">Шаг CAD</option>
  <option value="2">½ шага CAD</option><option value="4">¼ шага CAD</option></select></label>
 <label>Проверить сдвиг сетки <select id="labOriginAxis"><option value="">Один прогон</option>
  <option value="z">По Z · три прогона</option><option value="x">По X · три прогона</option><option value="y">По Y · три прогона</option></select></label>
 <p id="labOriginHint" class="hint" role="status"></p>
 <p class="hint">Сдвиги от −0,5 до +0,5 шага меняют положение границ относительно сетки. Амплитуды приводятся к исходным плоскостям. Усреднение Meep не усредняет диссипацию материала.</p>
 <p class="hint">Поле и порядки вычисляются в Meep на CPU. Карту потерь можно отдельно рассчитывать на OpenCL FP64.</p></div>
 <div id="labHeat"><p>Стационарная теплопроводность однородной среды. Верх изолирован, снизу термостат. Сгущение тепловой сетки по габаритам выбранного объекта до поворота.</p>
 <div class="labGrid">${field('K','κ, Вт/(м·К)',1.4)}${field('T0','Термостат, К',300)}<label>Сетка тепла<select id="labfactor"><option>1</option>${o?'<option>2</option><option>3</option>':''}</select></label></div></div>
 <div id="labCharge"><p>Односторонняя связь. Эквивалентный 1D-переход по всей глубине с равными p- и n-областями. G усредняется по XY, температура по объёму. Подвижность в см²/(В·с).</p>
 <div class="labGrid">${field('yield','Квантовый выход',1)}${field('NA','Nₐ, см⁻³',1e16)}${field('ND','Nᴅ, см⁻³',1e16)}${field('ni','nᵢ, см⁻³',1e10)}${field('eps','εᵣ',11.7)}${field('tau','τ SRH, нс',1000)}${field('mn','μₙ',1350)}${field('mp','μₚ',450)}</div></div></section>
 <div id="labInv"><p>Поиск по одному параметру · ${esc(o?.name||'выберите объект')}. Каждый кандидат проверяется в Meep. Размеры задаются в нм, угол в градусах.</p>
 <div class="labGrid"><label>Параметр<select id="labkey">${['a','b','h','x','y','z','rz'].map((k,i)=>`<option value="${k}">${['Размер X','Размер Y','Высота','Центр X','Центр Y','Центр Z','Поворот Z'][i]}</option>`).join('')}</select></label><label>Метрика<select id="labmetric"><option>T</option><option>R</option><option>A</option></select></label>${field('target','Цель, доля',1)}${field('lo','От',o?.a/2||20)}${field('hi','До',o?.a*1.5||120)}${field('budget','Вариантов · 3–40',5)}</div></div>
 <p id="labMapHint" class="hint">Для WebGPU нужны θ = φ = 0°, λ больше обоих периодов и n² − k² ≥ 1. Карты до 120 000 ячеек. Экспортируйте их перед изменением сцены или закрытием программы.</p>
 <div class="row labFlex"><button class="primary" id="labGo">Запустить анализ</button>
 ${estimate?'<button id="labEstimate">Проверить ресурсы</button>':''}
 ${loadAbsorber?'<button id="labExample">Пример ИК-поглотителя…</button><button id="labFilmExample">Плёнка · сверка S…</button>':''}</div>
 <p id="labBudget" class="hint" role="status"></p>`,675)
 if(loadAbsorber){
  $('Example').onclick=()=>loadAbsorber(false)
  $('FilmExample').onclick=()=>loadAbsorber(true)
 }
 function updateCost(){
  const orders=['harmonics_x','harmonics_y'].map(k=>$(k).valueAsNumber)
  const [nx,ny]=orders.map(m=>2*m+1)
  const points=c.axes.reduce((n,axis)=>n*axis.count,c.count)
  const problem=orders.some(m=>!Number.isInteger(m)||m<0)?'Порядки должны быть целыми и неотрицательными.':
   nx*ny>1849?'Слишком большой базис. Предел 1849 гармоник.':
   c.axes.some(axis=>axis.index!==-1||!['theta','phi'].includes(axis.key))?'Оставьте в серии только угол θ и азимут φ.':
   !Number.isInteger(points)||points<1||points>128?'Задайте от 1 до 128 пар угол–длина волны.':''
  $('Cost').classList.toggle('error',!!problem)
  $('Cost').textContent=problem||`Базис ${nx} × ${ny} · гармоник ${nx*ny} · точек спектра ${points} · поляризация ${c.pol}`
  $('Go').disabled=$('Mode').value==='rcwa'&&!!problem
 }
 $('harmonics_x').oninput=$('harmonics_y').oninput=updateCost
 for(const key of ['factor','key','metric'])if(a[key]!=null&&[...$(key).options].some(o=>o.value==a[key]))$(key).value=a[key]
 $('Mode').value=a.kind||'field'
 $('Factorization').value=Object.hasOwn(factorizationNames,a.rcwa_factorization)?a.rcwa_factorization:'direct'
 $('ProjectorRefinement').value=[1,2,4,8].includes(a.rcwa_projector_refinement)?a.rcwa_projector_refinement:2
 $('Factorization').onchange=()=>$('ProjectorRow').hidden=$('Factorization').value!=='analytic'
 $('Factorization').onchange()
 $('RCWAGeometry').value=a.rcwa_geometry==='analytic'?'analytic':'voxel'
 $('Jones').checked=a.rcwa_jones===true
 $('TwoPort').checked=a.rcwa_two_port===true
 $('OriginAxis').value=['x','y','z'].includes(a.yee_origin_axis)?a.yee_origin_axis:''
 $('YeeRefinement').value=[1,2,4].includes(a.yee_refinement)?a.yee_refinement:1
 const originFields=['x','y','z'].map(axis=>$('yee_'+axis))
 function updateOrigin(){
  const axis=$('OriginAxis').value
  const refinement=+$('YeeRefinement').value
  const points=c.axes.reduce((n,parameter)=>n*parameter.count,c.count)
  let issue=''
  if(axis&&Math.abs($('yee_'+axis).valueAsNumber)>.25)issue='Для проверки задайте исходный сдвиг от −0,25 до +0,25.'
  else if(points*(axis?3:1)>128)issue='Уменьшите серию. Доступно до 128 прогонов с учётом сдвигов.'
  const hint=axis?' · три положения границ · '+(3*points)+' прогонов':''
  $('OriginHint').textContent=issue||('Шаг Йи '+fmt(c.dx/refinement)+' нм. Геометрия CAD сохраняется.'+hint)
  $('OriginHint').classList.toggle('error',!!issue)
  if($('Mode').value==='floquet')$('Go').disabled=!!issue
 }
 $('OriginAxis').onchange=$('YeeRefinement').onchange=updateOrigin
 for(const field of originFields)field.oninput=updateOrigin
 function updateSpectraOnly(){
  const only=$('SpectraOnly').checked
  $('LossDeviceWrap').hidden=only
  if($('Mode').value==='floquet')$('RunHint').textContent=only?
   'Meep рассчитывает спектр и порядки на CPU. Объёмные поля не сохраняются.':
   'Используется заданный спектр и оси θ/φ из 3D CAD. Карта потерь сохраняется для первой пары угол–длина волны.'
 }
 $('SpectraOnly').onchange=updateSpectraOnly
 $('Mode').onchange=()=>{
  const m=$('Mode').value
  $('MapHint').hidden=m!=='field'
  updateCost()
  $('Inv').hidden=m!=='inverse'
  $('Physical').hidden=['inverse','rcwa'].includes(m)
  $('RCWA').hidden=m!=='rcwa'
  $('Heat').hidden=!['heat','charge'].includes(m)
  $('Charge').hidden=m!=='charge'
  $('Floquet').hidden=m!=='floquet'
  if(m==='floquet')updateOrigin()
  $('RunHint').textContent=m==='rcwa'?'Спектр и оси θ/φ берутся из 3D CAD. Гармоник (2Mₓ + 1)(2Mᵧ + 1), до 1849. Размер серии зависит от памяти и объёма вычислений.':m==='floquet'
   ?'Используется заданный спектр и оси θ/φ из 3D CAD. Карта потерь сохраняется для первой пары угол–длина волны.'
   :'Используется первая длина волны. Оси серии временно отключены.'
  if(m==='floquet')updateSpectraOnly()
 }
 $('Mode').onchange()
 const device=$('LossDevice')
 const rcwaDevice=$('RCWADevice')
 api('rf-devices').then(devices=>{
  if(!device.isConnected)return
  devices.forEach((name,i)=>device.add(new Option('OpenCL FP64 · '+name,i)))
  devices.forEach((name,i)=>rcwaDevice.add(new Option('OpenCL FP64 · '+name,i)))
  if(a.loss_gpu!=null&&a.loss_gpu<devices.length)device.value=a.loss_gpu
  if(a.rcwa_gpu!=null&&a.rcwa_gpu<devices.length)rcwaDevice.value=a.rcwa_gpu
 }).catch(()=>{})
 function options(){
  const opt={index,kind:$('Mode').value,key:$('key').value,metric:$('metric').value,factor:+$('factor').value}
  if(opt.kind==='floquet'){
   if($('SpectraOnly').checked)opt.floquet_spectra_only=true
   else if(device.value!=='')opt.loss_gpu=+device.value
   opt.yee_smoothing=$('YeeSmooth').checked
   if($('OriginAxis').value)opt.yee_origin_axis=$('OriginAxis').value
   opt.yee_refinement=+$('YeeRefinement').value
  }
  if(opt.kind==='rcwa'){
   opt.rcwa_factorization=$('Factorization').value
   if(opt.rcwa_factorization==='analytic')opt.rcwa_projector_refinement=+$('ProjectorRefinement').value
   opt.rcwa_geometry=$('RCWAGeometry').value
   opt.rcwa_jones=$('Jones').checked
   opt.rcwa_two_port=$('TwoPort').checked
   if(rcwaDevice.value!=='')opt.rcwa_gpu=+rcwaDevice.value
  }
  for(let el of document.querySelectorAll('#dialog input[type=number]')){
   const key=el.id.slice(3)
   if(key.startsWith('yee_')&&opt.kind!=='floquet')continue
   if(!el.value&&el.offsetWidth)throw Error('Заполните все поля.')
   opt[key]=+el.value
  }
  return opt
 }
 $('Go').onclick=()=>{
  try{
   const opt=options()
   c.study35=opt;document.getElementById('dialog').close();run(opt)
  }catch(error){toast(error.message)}
 }
 if(estimate){
  const budget=$('Budget'),button=$('Estimate')
  let request=0
  for(const field of budget.closest('dialog').querySelectorAll('input,select')){
   field.addEventListener('input',clear)
   field.addEventListener('change',clear)
  }
  function clear(){request++;budget.textContent='';button.disabled=false}
  const size=bytes=>bytes>=2**30?num(bytes/2**30,2)+' ГиБ':num(bytes/2**20,1)+' МиБ'
  button.onclick=async()=>{
   const active=++request
   button.disabled=true;budget.classList.remove('error');budget.textContent='Проверяю…'
   try{
    const r=await estimate(options())
    if(active!==request||!button.isConnected)return
    const shape=r.need.shape?.join(' × ')
    budget.textContent=[shape?'Сетка '+shape:'',
     'ОЗУ '+size(r.need.ram)+' из '+size(r.available.ram),
     'Диск '+size(r.need.disk)+' из '+size(r.available.disk),
     r.need.vram?'Буферы GPU '+size(r.need.vram):'',
     ...r.errors].filter(Boolean).join(' · ')
    budget.classList.toggle('error',!r.ok)
   }catch(error){
    if(active===request){budget.textContent=error.message;budget.classList.add('error')}
   }finally{
    if(active===request)button.disabled=false
   }
  }
 }
}
export function display(c,a,apply,comparison={},onCompare,onPorts){
 if(a.history){
  dialog('Обратное проектирование · '+a.metric,`<p>Лучший вариант · ${esc(a.key)} = ${fmt(a.best)}</p>${table(['Параметр',a.metric,'Ошибка'],a.history.map(r=>r.map(fmt)))}<div class="row"><button id="labSave">CSV</button><button class="primary" id="labApply">Применить к сцене</button></div>`)
  $('Save').onclick=()=>csv('design',[a.key,a.metric,'error'],a.history)
  $('Apply').onclick=()=>{document.getElementById('dialog').close();apply(a)}
  return
 }
 const labels={F:'|E|² / |E₀|²',Q:'Поглощённая мощность, Вт/м³',T:'Температура, К',Ex:'|Eₓ| / |E₀|',Ey:'|Eᵧ| / |E₀|',Ez:'|E𝓏| / |E₀|',φx:'Фаза Eₓ, рад',φy:'Фаза Eᵧ, рад',φz:'Фаза E𝓏, рад'}
 const headers=['m','n','θ, °','φ, °','R','T']
 for(const m of a.materials||[])labels['Q:'+m.id]='Потери · '+m.label+', Вт/м³'
 const modes=[...Object.keys(a.maps||{}),...(a.materials||[]).map(m=>'Q:'+m.id)]
 const spectra=a.spectra||[]
 dialog(a.maps?'Карты поля · '+(a.wavelength??c.lo)+' нм':a.spectra_only?'Порядки Флоке · Meep':'Спектр RCWA',`${a.maps?`<div class="row labFlex"><select id="labMap">${modes.map(k=>`<option value="${k}">${esc(labels[k])}</option>`).join('')}</select><select id="labPlane"><option>XY</option><option>XZ</option><option>YZ</option></select><input id="labSlice" type="range" min="0"><b id="labCoord"></b><button id="labSave">CSV среза</button><button id="labPNG">PNG</button><button id="labVTK">VTK · объём</button></div>
 <canvas id="labCanvas" width="1000" height="460"></canvas><div id="labRead">Наведите курсор на карту для измерения</div>
 <p>Поглощение по объёму · ${fmt(a.volumeA)}${a.mean!=null?'　Средняя T · '+fmt(a.mean)+' К　Теплоотвод · '+fmt(a.sink)+' Вт':''}</p>`:
 a.spectra_only?`<p>Meep · CPU · портовые поля</p>`:
 `<p>Гармоник ${a.harmonics} · ${factorizationNames[a.factorization]??factorizationNames.direct} · ${geometryNames[a.geometry]??geometryNames.voxel} · ${esc(a.coefficient_device)}${a.projector_refinement?' · Проектор ×'+fmt(a.projector_refinement):''}</p>`}
 ${a.balance?`<p class="hint">Поглощение по потокам ${fmt(a.balance.flux_a)} · невязка поток − объём ${fmt(a.balance.residual)} · карта ${esc(a.loss_device)}</p>`:''}
 ${a.yee?`<p class="hint">Шаг Йи ${fmt(a.yee.step_nm??c.dx)} нм · шаг CAD ${fmt(c.dx)} нм · сдвиг X ${fmt(a.yee.x)}, Y ${fmt(a.yee.y??0)}, Z ${fmt(a.yee.z)} ячейки · субпиксельное усреднение ${a.yee.smoothing?'включено':'выключено'}</p>`:''}
 ${a.materials?.length?`<details><summary>Потери по материалам</summary>${table(['ID','Материал','Объекты','Вт','Доля падающей мощности'],a.materials.map(m=>[m.id,m.label,m.objects.join(', '),fmt(m.watts),fmt(m.A)]))}</details>`:''}
 ${a.iv?`<details open><summary>Перенос заряда · Jsc = ${fmt(a.jsc)} А/см² · Jген = ${fmt(a.jgen)} А/см²</summary>${table(['U, В','J, А/см²'],a.iv.map(r=>[fmt(r.V),fmt(r.J)]))}<button id="labGen">G(z) · CSV</button></details>`:''}
 <details open><summary>Распространяющиеся порядки в воздухе</summary>
 ${spectra.length?spectrumPanel(spectra):''}
 ${a.jones_columns?jonesPanel():''}
 ${a.two_port?rcwaPortsPanel():''}
 ${a.yee_origins?originPanel():''}
 <div class="fl-orders"><canvas width="270" height="240" id="labFar" aria-label="Угловая диаграмма отражения и пропускания"></canvas><div id="labOrderTable"></div></div><button id="labOrders">CSV порядков</button></details>`,spectra.length?1020:850)
 if(a.G)$('Gen').onclick=()=>csv('G',['z_nm','G_cm-3_s-1'],a.G.map((v,i)=>[(i+.5)*c.dx,v]))
 const far=$('Far').getContext('2d')
 function drawOrders(){
 const selected=spectra.length?spectra[+$('Spectrum').value]:a
 const orders=selected.complex_orders||selected.orders,columns=a.order_columns||headers
 const analysisColumns=a.yee?['yee_x_cells','yee_z_cells','yee_subpixel','yee_y_cells','yee_step_nm','cad_step_nm']:
  a.factorization?['rcwa_factorization','rcwa_harmonics','rcwa_material_geometry','rcwa_projector_refinement']:[]
 const analysisValues=a.yee?[a.yee.x,a.yee.z,+a.yee.smoothing,a.yee.y??0,a.yee.step_nm??c.dx,c.dx]:
  a.factorization?[a.factorization,a.harmonics,a.geometry??'voxel',a.projector_refinement??'']:[]
 const active=spectra.length&&!$('Order').disabled?$('Order').value:null
 const visible=orders.slice(0,120)
 if(active&&orders.length>120){
  const picked=orders.find(([m,n])=>m+','+n===active)
  if(picked&&!visible.includes(picked))visible[119]=picked
 }
 $('OrderTable').innerHTML=table(columns,visible.map(r=>r.map(fmt)))+
  (orders.length>120?`<p class="hint">Показано 120 из ${orders.length} порядков. CSV содержит все строки.</p>`:'')
 if(spectra.length){
  $('OrderTable').querySelectorAll('tbody tr').forEach((row,i)=>{
   const key=visible[i].slice(0,2).join(',')
   row.classList.toggle('fl-picked',key===active)
   const button=document.createElement('button')
   button.className='fl-pick'
   button.title='Показать порядок ('+key+') на графике'
   button.setAttribute('aria-label',button.title)
   button.textContent=visible[i][0]
   button.onclick=()=>{
    if($('Order').disabled)$('Trace').value='order'
    $('Order').value=key
    $('Order').onchange()
    $('Order').focus()
   }
   row.cells[0].replaceChildren(button)
  })
 }
 $('Orders').onclick=()=>selected.planes_nm?
  csv('orders',['incident_pol','R_plane_nm','T_plane_nm',...columns,...analysisColumns],
   orders.map(order=>[c.pol,...selected.planes_nm,...order,...analysisValues])):csv('orders',columns,orders)
 if(spectra.length){
  $('SpectrumCSV').onclick=()=>csv('floquet-spectrum',['λ_nm','θ_in_deg','φ_in_deg','incident_pol','R_plane_nm',
   'T_plane_nm','R_total','T_total','A_total',...columns,...analysisColumns],
   spectra.flatMap(({row,orders,planes_nm})=>orders.map(order=>
    [row.wavelength,row.theta,row.phi,c.pol,...planes_nm,row.R,row.T,row.A,...order,...analysisValues])))
 }
 far.clearRect(0,0,270,240)
 for(const r of [45,90]){far.strokeStyle='#bccddd';far.beginPath();far.arc(135,107,r,0,7);far.stroke()}
 for(const [m,n,t,p,R,T] of orders){
  let r=90*Math.sin(t*Math.PI/180),x=135+r*Math.cos(p*Math.PI/180),y=107-r*Math.sin(p*Math.PI/180)
  for(const [v,col,start] of [[R,'#ec8051',Math.PI],[T,'#008d94',0]]){
   far.beginPath();far.moveTo(x,y);far.arc(x,y,16*Math.sqrt(v),start,start+Math.PI);far.fillStyle=col;far.fill()
  }
  if(active===m+','+n){
   far.strokeStyle='#1462dc';far.beginPath();far.arc(x,y,Math.max(6,16*Math.sqrt(Math.max(R,T))+3),0,2*Math.PI);far.stroke()
  }
  far.fillStyle='#153951';far.fillText(m+','+n,x+6,y-9)
 }
 far.fillText('sin θ · сверху R, снизу T · площадь ∝ мощности',14,230)
 if(a.jones_columns)updateJones()
 if(a.two_port)updateRcwaPorts(a,selected,onPorts)
 if(a.yee_origins)updateOrigins(a,selected,active)
 }
 if(spectra.length)mountSpectrum(c,a,comparison,drawOrders,onCompare)
 else drawOrders()
 if(a.jones_columns)mountJones(a,c.fixed)
 if(!a.maps)return
 const canvas=$('Canvas'),g=canvas.getContext('2d'),sl=$('Slice')
 const pos=[c.px,c.py,c.depth].map((s,i)=>Array.from({length:Math.round(s/c.dx)},(_,j)=>(j+.5)*c.dx-(i<2?s/2:0)))
 const axes='XYZ',palette=[[19,24,71],[41,76,151],[20,163,178],[100,211,162],[255,227,111],[254,112,64]]
 function draw(reset){
  let k=$('Map').value,coords=k==='T'?a.pos:pos,[u,v]=[...$('Plane').value].map(t=>axes.indexOf(t)),w=3-u-v
  sl.max=coords[w].length-1;if(reset===true)sl.value=Math.floor(sl.max/2)
  const point=[];point[w]=+sl.value
  $('Coord').textContent=axes[w]+' = '+fmt(coords[w][point[w]])+' нм'
  const value=(i,j)=>{
   point[u]=i;point[v]=j
   const offset=(point[0]*coords[1].length+point[1])*coords[2].length+point[2]
   if(k.startsWith('Q:'))return a.material_ids[offset]===+k.slice(2)?a.maps.Q[offset]:0
   return a.maps[k][offset]
  }
  const sizes=[c.px,c.py,c.depth],scale=Math.min(715/sizes[u],355/sizes[v]),W=scale*sizes[u],H=scale*sizes[v],l=420-W/2,t=218-H/2
  let low=Infinity,high=-Infinity,rows=[]
  const each=fn=>coords[u].forEach((x,i)=>coords[v].forEach((y,j)=>fn(x,y,i,j,value(i,j))))
  each((x,y,i,j,z)=>{low=Math.min(low,z);high=Math.max(high,z);rows.push([x,y,coords[w][point[w]],z])})
  function color(f){let m=Math.min(4,Math.floor(5*f));return 'rgb('+palette[m].map((a,i)=>Math.round(a+(palette[m+1][i]-a)*(5*f-m))).join(',')+')'}
  g.fillStyle='#101e32';g.fillRect(0,0,1000,460)
  const bounds=coords.map((p,i)=>{let b=[i<2?-sizes[i]/2:0];for(let x of p)b.push(2*x-b.at(-1));return b.map(x=>(x-b[0])*scale)})
  const X=bounds[u],Y=bounds[v]
  each((x,y,i,j,z)=>{g.fillStyle=color(high>low?(z-low)/(high-low):.5);g.fillRect(l+X[i],t+H-Y[j+1],X[i+1]-X[i]+.5,Y[j+1]-Y[j]+.5)})
  for(let i=0;i<320;i++){g.fillStyle=color(i/319);g.fillRect(808,375-i,21,2)}
  g.fillStyle='white';g.font='17px sans-serif'
  for(let i=0;i<=4;i++)g.fillText(fmt(low+(high-low)*i/4),843,380-80*i)
  g.fillText(labels[k]+'    ·    '+$('Coord').textContent,65,26)
  g.fillText(axes[u]+'  ['+fmt(coords[u][0])+', '+fmt(coords[u].at(-1))+'] нм',330,431)
  g.save();g.translate(30,300);g.rotate(-Math.PI/2);g.fillText(axes[v]+'  ['+fmt(coords[v][0])+', '+fmt(coords[v].at(-1))+'] нм',0,0);g.restore()
  canvas.onmousemove=e=>{
   let x=e.offsetX*1000/canvas.clientWidth-l,y=H+t-e.offsetY*460/canvas.clientHeight
   let i=X.findIndex(a=>a>x)-1,j=Y.findIndex(a=>a>y)-1
   if(i>=0&&j>=0)$('Read').textContent=axes[u]+' '+fmt(coords[u][i])+' нм　'+axes[v]+' '+fmt(coords[v][j])+' нм　'+labels[k]+' = '+fmt(value(i,j))
  }
  $('Save').onclick=()=>csv('RFE-'+k,[axes[u]+'_nm',axes[v]+'_nm',axes[w]+'_nm',labels[k]],rows)
 }
 $('VTK').onclick=()=>{
  const thermal=$('Map').value==='T',xyz=thermal?a.pos:pos,[nx,ny,nz]=xyz.map(p=>p.length)
  const out=['# vtk DataFile Version 3.0','RFE Studio 0.1 / nm / '+c.lo+' nm','ASCII','DATASET RECTILINEAR_GRID','DIMENSIONS '+[nx,ny,nz].join(' ')]
  xyz.forEach((v,i)=>out.push(axes[i]+'_COORDINATES '+v.length+' double',v.join(' ')))
  out.push('POINT_DATA '+nx*ny*nz)
  const maps=a.material_ids?{...a.maps,MaterialID:a.material_ids}:a.maps
  for(const [k,map] of Object.entries(maps)){
   if((k==='T')!==thermal)continue
   const name=({F:'E2_normalized',Q:'Q_W_m3',T:'T_K'})[k]||k.replace('φ','phase_rad_')
   out.push('SCALARS '+name+' double 1','LOOKUP_TABLE default')
   for(let z=0;z<nz;z++)for(let y=0;y<ny;y++){
    let line=[]
    for(let x=0;x<nx;x++)line.push(map[(x*ny+y)*nz+z])
    out.push(line.join(' '))
   }
  }
  download(thermal?'RFE-thermal.vtk':'RFE-field.vtk',out.join('\n')+'\n','application/octet-stream')
 }
 $('PNG').onclick=()=>{let el=document.createElement('a');el.href=canvas.toDataURL();el.download='RFE-'+$('Map').value+'.png';el.click()}
 $('Map').onchange=$('Plane').onchange=()=>draw(true);sl.oninput=()=>draw(false);draw(true)
}

export function importCAD(c,add){
 dialog('Импорт геометрии',`<p>STL и STEP · замкнутое тело. GDSII · плоские полигоны BOUNDARY одного слоя. Все части объединяются в один объект и центрируются в ячейке.</p>
 <input id="labFile" type="file" accept=".stl,.step,.stp,.gds,.gdsii">
 <div class="labGrid"><label>Слой GDSII<input id="labLayer" type="number" value="0"></label><label>Толщина GDSII, нм<input id="labHeight" type="number" value="${c.dx*3}"></label><label>нм на единицу STL<input id="labScale" type="number" value="1"></label></div>
 <label><input id="labFit" type="checkbox" checked> Масштабировать до 90 % ячейки</label><p class="hint">Снимите отметку для импорта в исходном масштабе. Для STEP единицы берутся из файла. Проверьте габариты после импорта.</p><p id="labMsg"></p><button id="labImport" class="primary">Добавить в сцену</button>`)
 $('Import').onclick=async()=>{
  let file=$('File').files[0],message=$('Msg'),button=$('Import')
  if(!file||file.size>32*1024**2){message.textContent='Выберите файл до 32 МиБ';return}
  button.disabled=true;message.textContent='Чтение геометрии…'
  const worker=new Worker('./cadWorker.js')
  const fail=text=>{worker.terminate();message.textContent=text;button.disabled=false}
  worker.onerror=e=>fail(e.message)
  worker.onmessage=({data:{error,obj,dims}})=>{
   worker.terminate()
   if(!message.isConnected||!document.getElementById('dialog').open)return
   if(error)return fail(error)
   let [a,b,h]=dims.map(x=>x*(ext==='stl'?+$('Scale').value:1))
   let s=$('Fit').checked?.9*Math.min(c.px/a,c.py/b,h?c.depth/h:Infinity):1
   h=h?h*s:+$('Height').value
   if(!(s>0&&h>0&&a>0&&b>0))return fail('Проверьте размеры')
   document.getElementById('dialog').close()
   add({...obj,name:file.name.slice(0,80),a:a*s,b:b*s,h,z:c.depth/2})
  }
  const ext=file.name.split('.').pop().toLowerCase(),buf=await file.arrayBuffer()
  worker.postMessage({buf,layer:+$('Layer').value,ext},[buf])
 }
}
