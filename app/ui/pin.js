import {api, chart, csv, dialog, esc, icon, legend, num, table} from './common.js'

const defaults={
 area:1,rho:1000,emitter:.3,nd:1e17,tau_e:10,coat:0,index:2,shade:0,
 bias:5,vmax:20,steps:101,lo:350,hi:1150,count:161,probe:905,power:1,
 base:200,tau:10,tau_g:20,front:1e4,rear:1000,compare:true,
 base_b:200,tau_b:50,tau_g_b:80,front_b:1e4,rear_b:1000
}
const labels={
 area:'Площадь, мм²',rho:'ρ базы, Ом·см',emitter:'Эмиттер, мкм',nd:'Nᴅ, см⁻³',
 tau_e:'τ эмиттера, нс',coat:'Плёнка, нм',index:'n плёнки',shade:'Затенение, %',
 bias:'U обр., В',vmax:'До, В',steps:'Точек ВАХ',lo:'От, нм',hi:'До, нм',
 count:'Точек спектра',probe:'λ, нм',power:'Свет, мкВт',
 base:'База, мкм',tau:'τ базы, мкс',tau_g:'τ генерации, мкс',front:'S входа, см/с',rear:'S тыла, см/с'
}
const varying=['base','tau','tau_g','front','rear']
const graphs={
 spectrum:['Длина волны, нм','Чувствительность, А/Вт','Внешняя эффективность, EQE','Поглощение в Si','Отражение от входа','EQE · эмиттер','EQE · обеднённая область','EQE · нейтральная база','Поглощение α, см⁻¹'],
 sweep:['Обратное смещение, В','Ёмкость C, пФ','Обеднение W, мкм','Тёмный ток, нА','Генерация, нА','Диффузия, нА']
}
const headers={
 spectrum:['lambda_nm','responsivity_A_W','EQE','absorbed','R_open','EQE_emitter','EQE_depleted','EQE_neutral','alpha_cm-1'],
 sweep:['reverse_V','C_pF','W_um','Idark_nA','Igen_nA','Idiff_nA']
}
function fmt(v){
 if(!Number.isFinite(v))return '—'
 if(v!==0&&(Math.abs(v)<.001||Math.abs(v)>=1e5))return v.toExponential(3).replace('.',',')
 return num(+v.toPrecision(5),6)
}
function method(){
 dialog('Кремниевый p–i–n-фотодиод',`
 <p>Свет падает со стороны тонкого n⁺-эмиттера. За ним расположена высокоомная p-база, служащая i-областью. По её удельному сопротивлению и подвижности дырок определяется концентрация акцепторов. Показано положительное значение обратного смещения.</p>
 <p><b>Оптика.</b> Для кремния взяты n и k из таблицы Green (2008) при 300 К. Учтена одна прозрачная плёнка при нормальном падении. Толщина 0 отключает её. Затенение уменьшает доступный поток. Поглощение в Si рассчитано за один проход. Отражение указано для открытой части входа.</p>
 <p><b>Сбор заряда.</b> В обеднённом слое принят полный сбор. В нейтральных слоях решено уравнение диффузии с рекомбинацией у поверхностей. Параметр S задаёт скорость рекомбинации. Чем он выше, тем больше потери. Мощность на всей площадке до затенения используется только для оценки фототока при слабом освещении.</p>
 <p><b>Тёмный ток.</b> К диффузионному току добавляется генерация в обеднённом слое. τ базы определяет диффузионную длину, а эффективное τ генерации входит в выражение q·nᵢ·W/τ. Можно менять эти величины независимо.</p>
 <p>По мотивам работы В. С. Просоловича, А. Н. Петлицкого и соавторов, ЭОМ 62(5), 58–66 (2026). Варианты А и Б иллюстрируют возможные изменения времени жизни. Их нужно заменить данными для своих образцов.</p>
 <p class="note">Расчёт одномерный. В него не входят технология геттерирования, сетка контактов, охранные кольца, пробой, нагрев и насыщение. Формулы, источники и ограничения приведены в docs/PIN.md.</p>`,600)
}
export function createPin(root,{getSettings,saveSettings}){
 let p,seq=0,timer,out=null
 const view={spectrum:1,sweep:3}
 const el=k=>root.querySelector('#pin-'+k)
 const input=(key,title)=>`<input type="number" step="any" aria-label="${title}" data-pin="${key}" value="${Number.isFinite(p[key])?p[key]:''}">`
 const field=k=>`<label>${labels[k]}${input(k,labels[k])}</label>`
 const pair=(a,b)=>'<div class="pair">'+field(a)+field(b)+'</div>'
 function dispose(){for(const k of Object.keys(graphs))el(k)?._observer?.disconnect()}
 function open(){
  const saved=getSettings()||{}
  p={...defaults}
  for(const k in p)if(Object.hasOwn(saved,k)&&typeof saved[k]===typeof p[k])p[k]=saved[k]
  render()
 }
 function persist(){saveSettings({...p})}
 function render(){
  const scroll=el('inputs')?.scrollTop||0
  dispose()
  root.innerHTML=`
   <div class="row pin-top"><h2>Фотодиод p–i–n</h2><span class="pin-tag">Si · 300 К</span>
    <div class="push"></div><button id="pin-method">${icon('help')} Метод</button>
    <button id="pin-example">Пример А / Б</button>
    <button class="primary" id="pin-run">${icon('play')} Рассчитать</button></div>
   <div class="pin-main">
    <div id="pin-inputs">
     <div class="block"><h3>Рабочая точка</h3>
      <div class="trio">${field('probe')+field('bias')+field('power')}</div>
      ${pair('area','rho')}
     </div>
     <div class="block">
      <div class="row"><h3>Образцы</h3><div class="push"></div>
       <label class="row"><input type="checkbox" id="pin-compare" ${p.compare?'checked':''}> Сравнить А и Б</label></div>
      <div class="pin-fields ${p.compare?'':'pin-solo'}">
       <span></span><b>А</b>${p.compare?'<b>Б</b>':''}
       ${varying.map(k=>`<span>${labels[k]}</span>${input(k,'А · '+labels[k])}${p.compare?input(k+'_b','Б · '+labels[k]):''}`).join('')}
      </div>
      ${p.compare?'<div class="row"><button id="pin-copy">Скопировать А в Б</button><button id="pin-swap">Поменять местами</button></div>':''}
      <div class="hint">τ базы влияет на диффузию, τ генерации задаёт утечку в обеднённом слое. S — скорость рекомбинации на границе.</div>
     </div>
     <details class="block"><summary>Эмиттер и покрытие</summary>
      ${pair('emitter','nd')+pair('tau_e','shade')+pair('coat','index')}
      <div class="hint">Для голого Si оставьте толщину плёнки равной нулю.</div>
     </details>
     <details class="block"><summary>Диапазоны расчёта</summary>
      ${pair('lo','hi')+field('count')+pair('vmax','steps')}
      <div class="hint">Спектр от 250 до 1450 нм. Обратная ветвь от нуля до заданного напряжения. Максимум 1001 и 501 точка соответственно.</div>
     </details>
    </div>
    <div id="pin-output" aria-live="polite"></div></div>`
  el('inputs').scrollTop=scroll
  el('method').onclick=method
  el('run').onclick=calculate
  el('example').onclick=()=>{p={...defaults};persist();render()}
  el('compare').onchange=e=>{p.compare=e.target.checked;persist();render()}
  if(p.compare){
   el('copy').onclick=()=>{for(const k of varying)p[k+'_b']=p[k];persist();render()}
   el('swap').onclick=()=>{for(const k of varying)[p[k],p[k+'_b']]=[p[k+'_b'],p[k]];persist();render()}
  }
  root.querySelectorAll('[data-pin]').forEach(x=>x.oninput=()=>{
   p[x.dataset.pin]=x.value===''?null:x.valueAsNumber
   seq++
   clearTimeout(timer)
   el('output').classList.add('pin-pending')
   timer=setTimeout(calculate,280)
  })
  calculate()
 }
 async function calculate(){
  clearTimeout(timer)
  const ticket=++seq
  try{
   const data=await api('pin',p)
   if(seq!==ticket)return
   out=data;persist();display()
  }catch(e){
   if(seq!==ticket)return
   dispose()
   el('output').innerHTML='<div class="warning">'+esc(e.message)+'</div>'
  }finally{if(seq===ticket)el('output').classList.remove('pin-pending')}
 }
 function exportData(k){
  const first=out.states[0][k]
  const cols=[headers[k][0],...out.states.flatMap((s,i)=>headers[k].slice(1).map(n=>(i?'B_':'A_')+n))]
  csv('PIN_'+k,cols,first.map((r,j)=>[r[0],...out.states.flatMap(s=>s[k][j].slice(1))]))
 }
 function plot(k){
  const i=view[k],spectral=k==='spectrum',pct=spectral&&i>=2&&i<=7
  const rows=out.states[0][k].map((r,j)=>[r[0],...out.states.map(s=>s[k][j][i])])
  const names=out.states.map(s=>s.label)
  const unit=spectral?'нм':'В'
  chart(el(k),rows,names,pct,r=>{
   const note=el(k+'-legend')
   if(note)note.innerHTML=fmt(r[0])+' '+unit+' '+legend(names,r.slice(1).map(v=>pct?fmt(100*v)+' %':fmt(v)))
  },unit)
 }
 function graph(k){
  const x=k==='spectrum'
  return `<div class="pin-card"><div class="row"><h3>${x?'Спектр':'Смещение'}</h3>
   <div class="push"></div><button id="pin-${k}-csv">${icon('export',14)} CSV</button></div>
   <select id="pin-${k}-field" aria-label="${x?'Показатель спектра':'Показатель смещения'}">${graphs[k].slice(1).map((text,j)=>'<option value="'+(j+1)+'" '+(view[k]===j+1?'selected':'')+'>'+text+'</option>').join('')}</select>
   <div id="pin-${k}" class="pin-plot"></div><div class="pin-legend" id="pin-${k}-legend"></div></div>`
 }
 function display(){
  dispose()
  const states=out.states,a=states[0],b=states[1]
  function summary(name,read){
   const diff=b&&read(a)!==0?100*(read(b)/read(a)-1):null
   return `<div class="pin-card"><small>${name}</small><div class="pin-vals">
    ${states.map(s=>'<b>'+fmt(read(s))+'</b>').join('')}</div>
    ${b?'<span class="pin-change">Б к А &nbsp; '+(diff==null?'—':(diff>0?'+':'')+fmt(diff)+' %')+'</span>':''}</div>`
  }
  const metrics=[
   ['Фототок, мкА',s=>s.current_uA],['Генерация, нА',s=>s.work[4]],['Диффузия, нА',s=>s.work[5]],
   ['Обеднение W, мкм',s=>s.work[2]],['Длина диффузии в базе, мкм',s=>s.ln_um],
   ['Полное обеднение, В',s=>s.vfd],['Пик спектра, нм',s=>s.peak[0]],['Пиковая чувствительность, А/Вт',s=>s.peak[1]],
   ['Доля поглощённых фотонов, %',s=>100*s.probe[3]],['Вклад эмиттера в EQE, %',s=>100*s.probe[5]],
   ['Вклад обеднённого слоя, %',s=>100*s.probe[6]],['Вклад нейтральной базы, %',s=>100*s.probe[7]]
  ]
  el('output').innerHTML=`
   <div class="pin-geometry">
    <div class="row"><h3>Свет → n⁺ / p⁻ / p⁺</h3><div class="push"></div>
     <span>${fmt(p.probe)} нм · ${fmt(p.bias)} В · ${fmt(p.power)} мкВт</span></div>
    ${states.map(s=>`<div class="pin-bar"><b>${s.label}</b><div title="Эмиттер n⁺">n⁺</div>
      <div class="pin-bulk"><i style="width:${Math.min(100,100*s.work[2]/s.base_um)}%"></i></div>
      <div title="Тыльный контакт p⁺">p⁺</div><span>W ${fmt(s.work[2])} / ${fmt(s.base_um)} мкм</span></div>`).join('')}
    <small>Бирюзовым показана обеднённая доля базы. Контакты вне масштаба.</small>
   </div>
   <div class="row pin-title"><h3>Рабочая точка</h3><div class="push"></div>${legend(states.map(s=>'Образец '+s.label))}</div>
   <div class="pin-kpis">${summary('А/Вт',s=>s.probe[1])+summary('EQE, %',s=>100*s.probe[2])+summary('Тёмный ток, нА',s=>s.work[3])+summary('Ёмкость, пФ',s=>s.work[1])}</div>
   <div class="pin-graphs">${graph('spectrum')+graph('sweep')}</div>
   ${out.warnings.map(x=>'<div class="warning">'+esc(x)+'</div>').join('')}
   <div class="pin-card"><div class="row"><h3>Баланс и параметры</h3><div class="push"></div>
   <button id="pin-point-csv">${icon('export',14)} CSV</button></div>
   <p class="hint">Nᴀ ≈ ${fmt(out.na_cm3)} см⁻³ · встроенный потенциал ${fmt(out.vbi)} В · длина диффузии в эмиттере ${fmt(out.lp_um)} мкм</p>
   ${table(['Величина',...states.map(s=>'Образец '+s.label)],metrics.map(([n,fn])=>[n,...states.map(s=>fmt(fn(s)))]))}</div>
   <div class="hint">Si · Green (2008) и справочник ФТИ им. А. Ф. Иоффе. Одномерная оценка для слабого света до пробоя. Значения времени жизни в примере условны. Режимы обработки в них не пересчитываются.</div>`
  for(const k of Object.keys(graphs)){
   el(k+'-field').onchange=e=>{view[k]=+e.target.value;plot(k)}
   el(k+'-csv').onclick=()=>exportData(k)
   plot(k)
  }
  el('point-csv').onclick=()=>csv('PIN_work',['sample',...headers.spectrum,...headers.sweep,'power_uW','photo_uA','Ln_um','Vfd_V','peak_nm','peak_A_W'],states.map((s,i)=>[i?'B':'A',...s.probe,...s.work,p.power,s.current_uA,s.ln_um,s.vfd,...s.peak]))
 }
 return {open}
}
