import {chart, csv, dialog, download, esc, icon, legend, num, toast} from './common.js'

const labels={T:'Прохождение',R:'Отражение',A:'Поглощение'}
const kinds={tmm:'TMM',meep:'Meep'}
const goals={max:'Максимум',min:'Минимум',match:'Задать уровень'}
const means={mean:'Среднее',worst:'Худшая точка'}
const ends={budget:'Достигнут лимит оценок',grid:'Достигнут шаг сетки',tolerance:'Достигнут малый шаг поиска'}
const opts=(entries,value)=>Object.entries(entries).map(([v,n])=>`<option value="${v}" ${v===value?'selected':''}>${esc(n)}</option>`).join('')
const fmt=x=>Number.isFinite(x)?num(+x.toPrecision(7),8):'—'
const fraction=v=>v==null?'—':fmt(100*v)+' %'
const clone=structuredClone

function example(){
 const layers=[30,45,38,53].map((thickness,i)=>({
  name:(i%2?'L · 1,46':'H · 2,30')+' · '+(1+(i>>1)), thickness,shape:'film',x:180,y:120,
  mat:{id:'constant',n:i%2?1.46:2.3,k:0},color:i%2?'#5ccec3':'#5597f5',physics:'',incoherent:false
 }))
 return {name:'Четырёхслойное зеркало',mode:'tmm',lo:500,hi:700,count:51,px:360,py:360,dx:2,
         r:210,t:210,pad:300,pml:495,decay:120,pol:'Ex',layers}
}

function parameters(p,demo){
 const result=[],meep=p.mode==='meep'
 p.layers.forEach((l,i)=>{
  const add=(field,label,cap=1e10)=>{
   const x=l[field],dx=meep?p.dx:0
   let lo=Math.max(dx,x*.5),hi=Math.min(cap,x*1.6)
   if(demo){lo=i%2?30:20;hi=i%2?190:130}
   result.push({layer:i,field,label,start:x,lo:Math.min(x,+lo.toPrecision(10)),hi:Math.max(x,Math.min(cap,+hi.toPrecision(10))),
    active:demo||result.length<(meep?1:2)&&!l.incoherent})
  }
  if(l.shape!=='sphere')add('thickness',l.shape==='film'?'Толщина':'Высота')
  if(l.shape==='film'||!meep)return
  const w=p.px-2*Math.abs(l.cx||0),h=p.py-2*Math.abs(l.cy||0)
  const angle=(l.angle||0)*Math.PI/180, c=Math.abs(Math.cos(angle)),s=Math.abs(Math.sin(angle))
  if(l.shape==='ellipse'){
   // Uniform dilation of the rotated footprint keeps both upper limits feasible.
   const ratio=Math.min(w/Math.hypot(l.x*c,l.y*s),h/Math.hypot(l.x*s,l.y*c))
   add('x','Ось X',l.x*ratio);add('y','Ось Y',l.y*ratio)
  }else if(['square','pyramid'].includes(l.shape))add('x','Сторона',Math.min(w,h)/(c+s))
  else add('x','Диаметр',Math.min(w,h))
 })
 if(!result.some(v=>v.active)&&result.length)result[0].active=true
 return result
}

function method(){
 dialog('Подбор параметров слоёв',`<p>Программа перебирает геометрию в заданных пределах, сохраняя исходные материалы. Каждая оценка включает весь спектр. Исходная структура считается первой. Для Meep каждая длина волны требует двух запусков, опорного и с образцом.</p>
 <p><b>Среднее.</b> Для минимума и максимума все длины волн имеют одинаковый вес. При заданном значении минимизируется среднеквадратичное отклонение от него. <b>Худшая точка.</b> Максимизация поднимает нижнюю границу, минимизация снижает верхнюю. Для заданного уровня важна наибольшая абсолютная ошибка.</p>
 <p>Начальные пробы и покоординатный поиск с уменьшением шага дают лучший из проверенных вариантов. Глобальный оптимум не гарантирован. Для Meep шаг ограничен сеткой, дополнительно проверяются граничные значения. Геометрия шара меняется вместе с диаметром.</p>
 <p>Проверьте результат на более плотной сетке длин волн. Для Meep повторите расчёт при меньшем Δ и большем времени затухания. Уменьшение ошибки вблизи численного шума может быть незначимым.</p>
 <p>«Применить» меняет проект одной операцией. В редакторе её можно отменить стрелкой «Назад». Пример использует четыре слоя в воздухе с постоянными n = 2,30 и 1,46.</p>`,630)
}

export function mount(root,ctx){
 const el=id=>root.querySelector('#ds-'+id)
 let p,config,out,vars,busy=false,demo=false,snapshot='',used=[],error='',partial,plotMetric='T',generation=0,applied=false
 const active=()=>vars.filter(v=>v.active)
 const label=v=>`${v.layer+1} · ${p.layers[v.layer].name} · ${v.label}`
 const meep=()=>p.mode==='meep'
 const key=()=>JSON.stringify([p.mode,p.lo,p.hi,p.count,p.px,p.py,p.dx,p.layers.map(l=>[l.shape,l.x,l.y,l.thickness,l.mat,l.cx,l.cy,l.angle,l.incoherent])])
 const same=()=>JSON.stringify(ctx.getProject())===snapshot&&used.every(([id,m])=>ctx.getCustom()[id]===m)
 function remember(){
  snapshot=JSON.stringify(ctx.getProject())
  used=ctx.getProject().layers.filter(l=>typeof l.mat==='string'&&l.mat.startsWith('user:')).map(l=>[l.mat,ctx.getCustom()[l.mat]])
 }
 function persist(){
  if(!demo&&!applied)ctx.saveSettings({key:key(),config:clone(config),vars:vars.map(({lo,hi,active})=>({lo,hi,active}))})
 }
 function reset(isDemo=false){
  generation++;out=partial=null;error='';applied=false;demo=isDemo;remember()
  p=demo?example():clone(ctx.getProject())
  vars=parameters(p,demo)
  let count=Math.min(meep()?3:101,p.count)
  let maxBudget=meep()?Math.floor(128/count):Math.floor(6000000/(count*p.layers.length))
  config={metric:demo?'R':'T',goal:'max',aggregate:'mean',target:90,
          budget:demo?110:Math.min(meep()?8:80,maxBudget),lo:p.lo,hi:p.hi,count}
  const saved=ctx.getSettings()
  if(!demo&&saved?.key===key()&&saved.config&&Array.isArray(saved.vars)&&saved.vars.length===vars.length){
   const c=saved.config
   if(Object.hasOwn(labels,c.metric)&&Object.hasOwn(goals,c.goal)&&Object.hasOwn(means,c.aggregate)){
    for(let k in config)if(typeof config[k]==='string'||Number.isFinite(c[k]))config[k]=c[k]
    vars.forEach((v,i)=>{
     const x=saved.vars[i]
     if(x&&Number.isFinite(x.lo)&&Number.isFinite(x.hi)){
      v.lo=x.lo;v.hi=x.hi;v.active=!!x.active
     }
    })
   }
  }
  render()
 }
 function open(){
  if(busy)return
  if(!p||!same())reset()
  else {applied=false;render()}
 }
 function dispose(){
  for(let id of ['spectrum','trace'])el(id)?._observer?.disconnect()
 }
 function field(k,name,min=0,max=1e10,step='any'){
  return `<label>${name}<input id="ds-${k}" data-param="${k}" type="number" step="${step}" min="${min}" max="${max}" value="${esc(config[k])}"></label>`
 }
 function select(k,name,list){
  return `<label>${name}<select id="ds-${k}" data-param="${k}">${opts(list,config[k])}</select></label>`
 }
 function bounds(v,i){
  const l=p.layers[v.layer]
  const bound=(k,text)=>`<input type="number" aria-label="${esc(label(v)+' · '+text)}" step="any" value="${esc(v[k])}" data-idx="${i}" data-bound="${k}" ${v.active?'':'disabled'}>`
  return `${!i||vars[i-1].layer!==v.layer?`<div class="ds-layer"><i style="background:${esc(l.color)}"></i><b>${v.layer+1} · ${esc(l.name)}</b>${l.incoherent?'<span>без фазы</span>':''}</div>`:''}
   <div class="ds-var"><label><input id="ds-var${i}" type="checkbox" data-enable="${i}" ${v.active?'checked':''}>${v.label}</label>
   <span>${fmt(v.start)}</span>${bound('lo','От')}${bound('hi','До')}</div>`
 }
 function render(){
  const top=el('inputs')?.scrollTop||0
  dispose()
  root.innerHTML=`<div class="row ds-bar"><h2>Оптимизация</h2><span class="ds-badge">${kinds[p.mode]} · CPU</span><span class="push"></span>
   <button id="ds-method">${icon('help')} Метод</button><button id="ds-example">Пример плёнок</button>
   <button id="ds-current">${demo?'Вернуть проект':'Сбросить'}</button>
   <button id="ds-run" class="primary">${icon('play')} Подобрать</button>
   <button hidden id="ds-stop" class="danger">${icon('stop')} Остановить</button></div>
   <div class="ds-grid"><div id="ds-inputs">
   <div class="block"><h3>Цель</h3><div class="pair">${select('metric','Коэффициент',labels)}${select('goal','Критерий',goals)}</div>
   <div class="pair">${select('aggregate','По спектру',means)}${field('target','Задать, %',0,100)}</div>
   <p class="hint" id="ds-goalnote"></p></div>
   <div class="block"><h3>Длины волн и расчёт</h3>
   <div class="pair">${field('lo','От, нм')}${field('hi','До, нм')}</div>
   <div class="pair">${field('count','Точек λ',1,meep()?9:501,1)}${field('budget','Лимит оценок',2,meep()?32:600,1)}</div>
   <div class="row"><span id="ds-load" class="hint"></span><span class="push"></span><button id="ds-check">Ресурсы</button></div>
   <div id="ds-checkText" class="hint" hidden></div></div>
   <div class="block"><div class="row"><h3>Переменные, нм</h3><span class="push"></span><span class="hint" id="ds-nvar"></span></div>
   <div class="ds-var ds-label"><span>Параметр</span><span>Сейчас</span><span>От</span><span>До</span></div>
   ${vars.map(bounds).join('')}
   <p class="hint">Исходная величина должна находиться внутри границ или совпадать с одной из них. ${meep()?'Минимальный размер — шаг сетки Δ = '+fmt(p.dx)+' нм.':''}</p></div>
   </div><div id="ds-out"></div></div>`
  el('inputs').scrollTop=top
  el('example').onclick=()=>{reset(true);el('inputs').scrollTop=0}
  el('current').onclick=()=>{
   if(!demo)ctx.saveSettings({})
   reset();el('inputs').scrollTop=0
  }
  el('method').onclick=method
  el('run').onclick=run;el('check').onclick=check
  el('stop').onclick=()=>{el('stop').disabled=true;ctx.stopStudy()}
  for(const node of root.querySelectorAll('[data-param]'))node.oninput=()=>{
   config[node.dataset.param]=node.tagName==='SELECT'?node.value:node.value===''?null:+node.value
   dirty()
  }
  for(const node of root.querySelectorAll('[data-enable]'))node.onchange=()=>{
   vars[+node.dataset.enable].active=node.checked
   for(const input of node.closest('.ds-var').querySelectorAll('[data-bound]'))input.disabled=!node.checked
   dirty()
  }
  for(const node of root.querySelectorAll('[data-idx]'))node.oninput=()=>{
   vars[+node.dataset.idx][node.dataset.bound]=node.value===''?null:+node.value;dirty()
  }
  refresh()
 }
 function dirty(){
  if(busy)return
  generation++;out=partial=null;error=''
  el('checkText').hidden=true
  persist();refresh()
 }
 function refresh(){
  el('target').disabled=config.goal!=='match'
  el('hi').disabled=config.count===1
  const title=config.goal==='match'?(config.aggregate==='mean'?'Среднеквадратичная ошибка':'Наибольшая ошибка'):
   config.aggregate==='mean'?'Среднее значение':config.goal==='max'?'Минимум в полосе':'Максимум в полосе'
  el('goalnote').textContent=title+' '+config.metric+' · '+(config.goal==='max'?'чем больше, тем лучше.':'чем меньше, тем лучше.')
  el('nvar').textContent=active().length+' из '+(meep()?6:12)
  const work=config.count*config.budget
  el('load').textContent=(meep()?'До '+fmt(work*2)+' запусков Meep':'До '+fmt(work)+' спектральных точек')
  display()
 }
 function job(){
  if(!same())throw Error('Проект изменился. Вернитесь к текущему проекту.')
  const {count,lo,hi,budget,target,metric,goal,aggregate}=config
  const variables=active().map(({layer,field,lo,hi})=>({layer,field,lo,hi}))
  if(!variables.length)throw Error('Выберите хотя бы одну переменную слева.')
  if(!(lo>0)||count>1&&!(hi>lo))throw Error('Проверьте границы спектра.')
  if(!Number.isInteger(count)||count<1||count>(meep()?9:501))throw Error('Число точек λ от 1 до '+(meep()?9:501)+'.')
  if(!Number.isInteger(budget)||budget<2||budget>(meep()?32:600))throw Error('Лимит оценок от 2 до '+(meep()?32:600)+'.')
  if(goal==='match'&&(!Number.isFinite(target)||target<0||target>100))throw Error('Задайте цель от 0 до 100 %.')
  for(const v of active())if(!(v.lo>0&&v.lo<v.hi&&v.start>=v.lo&&v.start<=v.hi))
   throw Error(label(v)+' — задайте разные положительные границы вокруг исходного значения.')
  return [{...clone(p),lo,hi:count===1?lo:hi,count},{metric,goal,aggregate,target:target/100,budget,variables}]
 }
 async function check(){
  const id=++generation,box=el('checkText')
  box.hidden=false;box.textContent='Проверка…'
  try{
   const r=await ctx.studyCheck('design',...job())
   if(id!==generation)return
   box.textContent=r.ok?'На верхней границе потребуется '+num(r.need.ram/2**20,1)+' МиБ ОЗУ и '+num(r.need.disk/2**20,1)+' МиБ диска.':r.errors.join(' ')
  }catch(e){if(id===generation)box.textContent=e.message}
 }
 async function run(){
  if(busy)return
  try{
   const args=job()
   generation++;error='';partial=out=null;busy=true;persist()
   el('checkText').hidden=true
   for(const node of root.querySelectorAll('input,select,button'))node.disabled=true
   el('run').hidden=true;el('stop').hidden=false;el('stop').disabled=false
   display();el('out').scrollTop=0
   out=await ctx.study('design',...args,progress)
   plotMetric=config.metric
  }catch(e){error=e.message;out=null}
  finally{busy=false;render();el('out').scrollTop=0}
 }
 function progress(percent,stage,data){
  el('status').textContent=stage+' · '+num(percent,1)+' %'
  el('progress').value=percent
  if(data&&data.evaluations!==partial?.evaluations){
   partial=data
   el('latest').textContent='Лучшая оценка '+fraction(data.score)+' · проверено '+data.evaluations
   trace(data.series)
  }
 }
 function trace(rows){
  const cap=el('traceCap'),names=['Проба','Лучшее']
  chart(el('trace'),rows,names,true,r=>{cap.innerHTML='№ '+r[0]+' '+legend(names,r.slice(1).map(fraction))},'№')
 }

 function bestProject(){
  let target=clone(p)
  for(const [i,v] of out.options.variables.entries()){
   const layer=target.layers[v.layer]
   layer[v.field]=out.best.values[i]
   if(layer.shape==='sphere')layer.thickness=layer.x
  }
  return target
 }
 function showSpectrum(){
  const m=plotMetric,match=config.goal==='match'&&m===config.metric
  const names=['До','Лучшее',...(match?['Цель']:[])]
  const cap=el('specCap')
  const rows=out.initial.rows.map((r,j)=>[r.wavelength,r[m],out.best.rows[j][m],...(match?[out.options.target]:[])])
  chart(el('spectrum'),rows,names,true,r=>{cap.innerHTML=fmt(r[0])+' нм '+legend(names,r.slice(1).map(fraction))})
 }
 function display(){
  dispose()
  const view=el('out')
  const main=`<div class="ds-device"><div class="row"><h3>${esc(p.name)}</h3><span class="push"></span><small>${demo?'Пример · исходный проект пока сохранён':meep()?'Δ = '+fmt(p.dx)+' нм · '+p.pol:'Нормальное падение'}</small></div>
    <div class="ds-stack">${p.layers.map((l,i)=>`<span title="${esc(l.name+' · '+fmt(l.thickness)+' нм')}" style="background:${esc(l.color)};flex:${Math.sqrt(l.thickness)}">${p.layers.length<16?i+1:''}</span>`).join('')}</div>
    <small>Порядок слоёв от источника к экрану T · Толщина ${fmt(p.layers.reduce((n,l)=>n+l.thickness,0))} нм · Вид условный</small></div>`
  const traceCard=`<div class="ds-card"><h3>Ход поиска · ${config.goal==='match'?'ошибка':config.metric}</h3>
   <div id="ds-trace" class="ds-plot"></div><div class="ds-cap" id="ds-traceCap"></div></div>`
  if(busy){
   view.innerHTML=`${main}<div class="ds-card" aria-live="polite"><h3 id="ds-status">Подготовка</h3><progress id="ds-progress" value="0" max="100"></progress><p id="ds-latest">Оценка исходной геометрии</p></div>${traceCard}`
   return
  }
  if(!out){
   const rows=active().map(v=>{
    const f=v.lo<v.hi?Math.max(0,Math.min(1,(v.start-v.lo)/(v.hi-v.lo))):0
    return `<div class="ds-preview"><div><b>${esc(label(v))}</b><span>${fmt(v.start)} нм</span></div>
      <div><small>${fmt(v.lo)}</small><span class="ds-range"><i style="left:${100*f}%"></i></span><small>${fmt(v.hi)}</small></div></div>`
   }).join('')
   view.innerHTML=`${error?`<div class="warning" id="ds-error">${esc(error)}</div>`:''}${main}
    <div class="ds-card"><h3>Область поиска</h3><p class="hint">Границы задаются слева. Отметки показывают размеры до оптимизации.</p>
    ${rows||'Отметьте хотя бы один изменяемый параметр.'}</div>
    <div class="ds-card"><h3>План расчёта</h3><p>Оценка № 1 относится к исходному образцу. Поиск сравнит варианты по коэффициенту <b>${config.metric}</b> на выбранных длинах волн. Геометрия изменится только после применения результата.</p>
    <p class="hint">${demo?'Четыре чередующиеся плёнки с постоянными n = 2,30 и 1,46 в воздухе. Подберите толщины для увеличения среднего отражения.':meep()?'Meep · до 32 оценок и 9 точек. Произведение не больше 128. Для быстрой пробы выберите одну длину волны.':'TMM · до 600 оценок и 501 точки. Произведение числа слоёв, точек и оценок не больше 6 млн.'}</p>
    ${!demo&&(config.count!==p.count)?`<p class="warning">Поиск использует ${config.count} точек по λ, исходная модель — ${p.count}. В редакторе исходная сетка сохранится.</p>`:''}</div>`
   return
  }
  const {initial,best,evaluations,rejected,history,reason}=out
  const gain=(best.score-initial.score)*(config.goal==='max'?1:-1)*100
  const metrics=[[config.goal==='match'?'Ошибка до':config.metric+' до',fraction(initial.score)],[config.goal==='match'?'Ошибка после':config.metric+' после',fraction(best.score)],['Улучшение, п. п.',fmt(gain)],['Оценок',evaluations+' / '+config.budget]]
  view.innerHTML=`<div id="ds-stats">${metrics.map(([k,v])=>`<div><span class="hint">${k}</span><b>${v}</b></div>`).join('')}</div>
   <div class="ds-card"><div class="row"><h3>${esc(p.name)}</h3><span class="push"></span>
    <button id="ds-apply" class="primary" ${applied?'disabled':''}>${applied?'Применено':demo?'Применить пример':'Применить'}</button></div>
    <div class="ds-results"><small>Параметр слоя</small><small>До, нм</small><small>После, нм</small><small>Δ, нм</small>
    ${active().map((v,j)=>`<span>${esc(label(v))}</span><span>${fmt(v.start)}</span><b>${fmt(best.values[j])}</b><span>${fmt(best.values[j]-v.start)}</span>`).join('')}</div>
    <p class="hint">${ends[reason]} · Лучший вариант № ${best.index} · Пропущено ${rejected}. ${demo?'Применение заменит текущий проект примером.':'При применении сохраняется сетка длин волн проекта.'} Отменить можно в редакторе.</p>
   </div>
   <div class="ds-charts"><div class="ds-card"><div class="row"><h3>Спектр</h3><span class="push"></span><select id="ds-plotMetric" aria-label="Спектр для сравнения">${opts(labels,plotMetric)}</select></div>
    <div id="ds-spectrum" class="ds-plot"></div><div class="ds-cap" id="ds-specCap"></div></div>${traceCard}</div>
   <div class="ds-card"><div class="row"><h3>Экспорт</h3><button id="ds-csv">Спектры CSV</button><button id="ds-history">Варианты CSV</button><button id="ds-json">Отчёт JSON</button></div>
    <p class="hint">Выбран лучший проверенный вариант в заданных пределах. Проверьте спектр на более частой сетке длин волн.</p>
    ${out.warnings.map(x=>`<div class="warning">${esc(x)}</div>`).join('')}</div>`
  el('plotMetric').onchange=e=>{plotMetric=e.target.value;showSpectrum()}
  showSpectrum()
  trace(history.map(v=>[v.index,v.score,v.running]))
  el('csv').onclick=()=>csv('design_spectra',['lambda_nm','R_before','T_before','A_before','R_best','T_best','A_best'],initial.rows.map((r,i)=>{
   const b=best.rows[i];return [r.wavelength,r.R,r.T,r.A,b.R,b.T,b.A]
  }))
  el('history').onclick=()=>csv('design_search',['evaluation','score','best_score',...active().map(v=>'L'+(v.layer+1)+'_'+v.field+'_nm')],history.map(h=>[h.index,h.score,h.running,...h.values]))
  el('json').onclick=()=>download('design_report.json',JSON.stringify({input:p,candidate:bestProject(),wavelengths:initial.rows.map(r=>r.wavelength),result:out}))
  el('apply').onclick=()=>{
   if(!same())return toast('Исходная модель изменилась. Повторите поиск.')
   if(ctx.applyProject(bestProject())===false)return toast('Проект не изменён. Проверьте, отличается ли найденная геометрия от исходной.')
   applied=true
   ctx.showPage('model')
   toast('Параметры применены. Отменить изменение можно стрелкой в редакторе.')
  }
 }
 return {open}
}
