import {esc,icon,num,chart,legend,csv,dialog,toast} from './common.js'

const demo={name:'Контрольная плёнка · n = 1,5',mode:'meep',lo:500,hi:700,count:3,
 px:300,py:300,dx:15,r:200,t:200,pad:300,pml:500,decay:24,pol:'Ex',
 layers:[{shape:'film',name:'Диэлектрик',thickness:120,x:150,y:150,
 color:'#62c8df',mat:{id:'constant',n:1.5,k:0}}]}
const keys=['R','T','A']
const fmt=v=>!Number.isFinite(v)?'—':Math.abs(v)<.0001&&v!==0?v.toExponential(3).replace('.',','):num(+v.toPrecision(6),7)
const pp=x=>x==null?'—':fmt(100*x)
const is3=p=>p.layers.some(l=>l.shape!=='film')
const defaults=project=>({start:project.dx,levels:4,factor:1.5,pp:.5,stable:2,
 lo:project.lo,hi:project.hi,count:Math.min(project.count,is3(project)?3:9)})
const titles={start:'Начальный dx, нм',factor:'Делитель шага',levels:'Максимум сеток',stable:'Подтверждений',pp:'Допуск, п. п.',lo:'От, нм',hi:'До, нм',count:'Точек'}
const gcd=(a,b)=>{while(b){[a,b]=[b,a%b]}return a}

// Preview follows refine._plan. Python rechecks all constraints before launch.
function preview(p,o){
 const periodic=is3(p),limit=periodic?9:31
 for(const [k,min,max,integer] of [['start',.001,1e5],['factor',1.15,2],['levels',2,6,true],
  ['stable',1,Math.min(2,o.levels-1),true],['pp',.0001,10],['lo',1e-7,1e10],
  ['hi',1e-7,1e10],['count',1,limit,true]]){
  if(!Number.isFinite(o[k])||o[k]<min||o[k]>max||integer&&!Number.isInteger(o[k]))throw Error(titles[k]+' · '+(integer?'целое число ':'')+'от '+fmt(min)+' до '+fmt(max))
 }
 if(o.count>1&&o.hi<=o.lo)throw Error('Для спектра конечная длина волны должна превышать начальную.')
 const issues=[],features=[]
 if(p.layers.some(l=>l.incoherent))throw Error('В модели включено усреднение фазы. Для Meep отключите его на всех слоях.')
 p.layers.forEach((l,i)=>{
  const label='Слой '+(i+1)+' · '+l.name
  features.push({size:l.thickness,name:label+' · Z'})
  if(l.shape!=='film'){
   let y=l.shape==='ellipse'?l.y:l.x
   const {angle=0,cx=0,cy=0}=l
   if(![angle,cx,cy].every(Number.isFinite))throw Error(label+' · проверьте угол и центр.')
   const theta=(angle%360)*Math.PI/180,c=Math.abs(Math.cos(theta)),s=Math.abs(Math.sin(theta))
   const side=['square','pyramid'].includes(l.shape)?l.x*(s+c):l.x
   const w=l.shape==='ellipse'?Math.hypot(l.x*c,y*s):side
   const h=l.shape==='ellipse'?Math.hypot(l.x*s,y*c):side
   if(Math.abs(cx)+w/2>p.px/2+1e-8||Math.abs(cy)+h/2>p.py/2+1e-8)
    throw Error(label+' · островок выходит за период. Проверьте угол и смещение.')
   if(l.shape==='sphere'&&Math.abs(l.thickness-l.x)>1e-7*l.x)throw Error(label+' · высота шара должна быть равна диаметру.')
   features.push({size:l.x,name:label+' · X'},{size:y,name:label+' · Y'})
  }
 })
 const feature=features.sort((a,b)=>a.size-b.size)[0]
 const pitch=periodic?gcd(Math.round(p.px*1e6),Math.round(p.py*1e6))/1e6:0
 const depth=p.layers.reduce((n,l)=>n+l.thickness,0)
 const length=depth+p.r+p.t+3*p.pad+2*p.pml
 let dx=Math.min(o.start,p.r/2,p.t/2,p.pad/2,p.pml/4,feature.size,periodic?Math.min(p.px,p.py)/4:Infinity)
 const plan=[]
 for(let i=0;i<o.levels;i++){
  if(periodic){
   let step=pitch/Math.max(1,Math.ceil(pitch/dx-1e-10))
   if(step>dx)step=pitch/(Math.round(pitch/step)+1)
   dx=step
   if(!dx||dx<.001||[p.px,p.py].some(v=>Math.abs(v/dx-Math.round(v/dx))>1e-6))
    throw Error('Для периодов X и Y нет общего шага от 0,001 нм. Проверьте размеры ячейки.')
  }
  if(dx<.001)throw Error('Шаг меньше 0,001 нм. Сократите число уровней.')
  const grid=[periodic?Math.round(p.px/dx):1,periodic?Math.round(p.py/dx):1,Math.ceil(length/dx-1e-10)+1]
  plan.push({dx,grid,cells:grid.reduce((v,k)=>v*k,1)})
  dx/=o.factor
 }
 const start=plan[0].dx,last=plan.at(-1),max=o.count===1?o.lo:o.hi
 if(start<o.start*(1-1e-9))issues.push('Старт уменьшен до '+fmt(start)+' нм. Учтены периоды, размеры и отступы.')
 if(feature.size/start<6)issues.push('На старте менее 6 ячеек по узкому размеру. На последней сетке будет '+fmt(feature.size/last.dx)+'.')
 if(p.pml<Math.max(8*start,max/2))issues.push('Тонкий PML. Сверьте результат с более толстым поглощающим слоем.')
 if(p.pad<max/4)issues.push('Малый отступ pad. Проверьте влияние расстояния до источника и PML.')
 if(periodic&&Math.min(p.r,p.t)<Math.max(p.px,p.py)/2)issues.push('Экраны близки к рельефу. Проверьте отступы R и T.')
 const blocked=last.cells>1e7||depth/last.dx>150000
 if(blocked)issues.push('Последняя сетка превышает предел Meep. Сократите число сеток либо коэффициент сгущения.')
 return {plan,issues,feature,periodic,blocked}
}

function method(){
 dialog('Адаптивное глобальное сгущение',`
 <p>На каждом уровне Meep заново рассчитывает воздух и образец на одних и тех же длинах волн. Шаг уменьшается во всей области. Для островков он выбирается так, чтобы оба периода содержали целое число ячеек.</p>
 <p>Для соседних сеток берётся наибольшее абсолютное изменение R, T или A на всех выбранных длинах волн. Изменение R с 20 % до 20,5 % равно 0,5 процентного пункта.</p>
 <p>Подтверждения должны идти подряд. Два подтверждения требуют минимум трёх сеток. При выходе потоков за физические пределы более чем на 0,2 п. п. сравнение не засчитывается. Серия останавливается по допуску или по числу сеток.</p>
 <p>Критерий показывает устойчивость к изменению dx на выбранных длинах волн. Проверьте отдельно интервалы спектра, время затухания, отступы и PML. Баланс A = 1 − R − T сам по себе не подтверждает точность.</p>
 <p>Перед запуском проверяются ресурсы для самой мелкой сетки. Расчёт выполняется на CPU. Метод и проверочный пример описаны в docs/Refine.md.</p>`,560)
}

export function mount(root,ctx){
 let p,o,example=false,running=false,output=null,view=0,level=0,error='',origin='',finished=false
 let state={percent:0,label:''}
 const el=id=>root.querySelector('#rf-'+id)
 const stamp=()=>JSON.stringify([ctx.getProject(),ctx.getProject().layers.map(l=>typeof l.mat==='string'?ctx.getCustom()[l.mat]:null)])
 const field=k=>`<label>${titles[k]}<input data-rf="${k}" type="number" step="any" value="${Number.isFinite(o[k])?o[k]:''}"></label>`
 const pair=(a,b)=>'<div class="pair">'+field(a)+field(b)+'</div>'
 function save(){
  if(!example)ctx.saveSettings({...o,project:p.name})
 }
 function clear(){
  output=null;error='';finished=false;level=0;state={percent:0,label:''}
 }
 function choose(ex){
  example=ex;origin=stamp()
  p=structuredClone(ex?demo:ctx.getProject())
  o=defaults(p)
  const saved=ctx.getSettings()||{}
  if(!ex&&saved.project===p.name)for(const k in o)if(Number.isFinite(saved[k]))o[k]=saved[k]
  clear();render()
 }
 function open(){
  if(!running&&(!p||origin!==stamp()))choose(false)
  else render()
 }
 function dispose(){for(const id of ['conv','spectra'])el(id)?._observer?.disconnect()}
 function render(){
  dispose()
  root.innerHTML=`
   <div class="row rf-toolbar"><h2>Сходимость сетки</h2><span class="rf-badge">Meep · CPU</span>
    <button id="rf-local">${icon('grid')} Локальная сетка 1D</button><div class="push"></div><button id="rf-help">${icon('help')} Метод</button>
    <button id="rf-back">К модели</button>
    <button class="primary" id="rf-run">${icon('play')} Проверить сетку</button>
    <button class="danger" id="rf-stop" hidden>${icon('stop')} Остановить</button>
   </div>
   <div class="rf-main">
   <div class="rf-input">
    <div class="block"><h3>Структура</h3>
     <div class="rf-switch"><button id="rf-project" class="${example?'':'picked'}">Из проекта</button>
     <button id="rf-demo" class="${example?'picked':''}">Быстрый пример</button></div>
     <b class="rf-name">${esc(p.name)}</b>
     <div class="hint">${example?'Плёнка 120 нм, n = 1,5 без потерь. Пример не меняет проект до применения.':
      (p.mode==='tmm'?'Для этой серии плёнки будут рассчитаны в Meep. ':'')+'Слои, источник и экраны берутся из проекта.'}</div>
    </div>
    <div class="block"><h3>Сгущение по всей области</h3>
     ${pair('start','factor')+pair('levels','stable')+field('pp')}
     <div class="hint">Максимальное изменение R, T и A на соседних сетках в процентных пунктах. Успешные сравнения считаются подряд.</div>
    </div>
    <div class="block"><h3>Контрольные длины волн</h3>
     <div class="trio">${field('lo')+field('hi')+field('count')}</div>
     <div class="hint">Для одной точки используется начало диапазона. До ${is3(p)?9:31} точек. Спектр основного проекта сохранится.</div>
    </div>
    <div class="block"><button id="rf-check">Оценить память и диск</button><div id="rf-cap" class="hint" hidden></div><button id="rf-reset">Вернуть исходные параметры</button></div>
   </div>
   <div class="rf-output"><div id="rf-plan"></div>
    <div id="rf-progress" class="rf-card" hidden><div class="row"><span id="rf-stage"></span><div class="push"></div><b id="rf-percent"></b></div>
     <progress max="100" value="0"></progress></div>
    <div id="rf-error" class="warning" hidden></div>
    <div id="rf-results"></div></div></div>`
  el('project').onclick=()=>choose(false)
  el('demo').onclick=()=>choose(true)
  el('reset').onclick=()=>{o=defaults(p);clear();save();render()}
  el('back').onclick=()=>ctx.showPage('model')
  el('local').onclick=()=>ctx.showPage('adaptive')
  el('check').onclick=checkResources
  el('help').onclick=method
  el('run').onclick=run
  el('stop').onclick=async()=>{
   el('stop').disabled=true
   try{await ctx.stopStudy()}catch(e){toast(e.message);el('stop').disabled=false}
  }
  root.querySelectorAll('[data-rf]').forEach(x=>x.oninput=()=>{
   const k=x.dataset.rf
   o[k]=x.value===''?null:x.valueAsNumber
   if(k==='levels'&&o.levels===2&&o.stable===2){o.stable=1;root.querySelector('[data-rf="stable"]').value='1'}
   clear();save();display()
  })
  display()
 }
 function planCard(){
  const target=el('plan')
  let data
  try{data=preview(p,o)}
  catch(e){target.innerHTML='<div class="warning">'+esc(e.message)+'</div>';return false}
  const {plan,issues,feature,periodic,blocked}=data
  target.innerHTML=`
   <div class="rf-head">
    <div class="row"><h3>${periodic?'3D · периоды '+fmt(p.px)+' × '+fmt(p.py)+' нм':'1D · сплошные слои'}</h3>
     <div class="push"></div><span>До ${plan.length*o.count*2} запусков</span></div>
    <div class="rf-steps">${plan.map((step,i)=>`<div class="${output?.levels?.[i]?'rf-complete':''}">
     <small>Сетка ${i+1}</small><b>${fmt(step.dx)} нм</b><span>${num(step.cells,0)} яч.</span></div>`).join('')}</div>
    <div class="rf-short">Мин. размер ${fmt(feature.size)} нм · ${esc(feature.name)} · на старте ${fmt(feature.size/plan[0].dx)} яч.</div>
    <div class="rf-short">Самая мелкая сетка ${plan.at(-1).grid.join(' × ')} · до учёта симметрии</div>
   </div>`+(issues.length?'<div class="warning">'+issues.map(esc).join('<br>')+'</div>':'')
  return !blocked
 }
 function progress(){
  el('progress').hidden=!running
  el('stage').textContent=state.label
  el('percent').textContent=num(state.percent,1)+' %'
  el('progress').querySelector('progress').value=state.percent
 }
 function display(){
  dispose()
  const valid=planCard()
  el('run').disabled=!valid||running
  el('check').disabled=!valid||running
  el('cap').hidden=true
  el('run').hidden=running;el('stop').hidden=!running
  root.querySelectorAll('.rf-input button,.rf-input input').forEach(x=>x.disabled=running)
  root.querySelector('[data-rf="hi"]').disabled=running||o.count===1
  progress()
  el('error').hidden=!error
  el('error').textContent=error
  const area=el('results')
  if(!output?.levels?.length){
   area.innerHTML=running?'':`<div class="rf-card rf-explain"><h3>Проверка точности</h3>
    <p>Выберите шаг и допуск. После каждого расчёта программа сравнит спектр с предыдущим и решит, нужна ли более мелкая сетка.</p>
    <p class="hint">Сначала проверьте несколько длин волн вблизи пиков. Пики между выбранными точками в сравнение не входят.</p></div>`
   return
  }
  const last=output.levels.at(-1),ok=output.converged&&finished
  const heading=running?'Расчёт продолжается':!finished?'Серия прервана':output.status
  area.innerHTML=`
   <div class="rf-card">
    <div class="row rf-actions"><b class="${ok?'rf-ok':running?'':'rf-bad'}">${esc(heading)}</b><div class="push"></div>
     <button id="rf-csv">${icon('export',15)} CSV</button>
     <button id="rf-apply" ${finished?'':'disabled'}>${example?'Открыть пример с шагом':'Применить dx'} ${fmt(last.dx)} нм</button>
    </div>
    <div class="rf-numbers">
     <div><small>Макс. Δ, п. п.</small><b>${pp(last.delta)}</b></div>
     <div><small>Максимум</small><b>${last.worst?esc(last.worst)+' · '+fmt(last.wavelength)+' нм':'—'}</b></div>
     <div><small>Подтверждения</small><b>${last.stable} из ${o.stable}</b></div>
     <div><small>Мин. λ / (|ñ| dx)</small><b>${fmt(last.waveCells)}</b></div>
    </div>
    <div class="hint">${finished&&!ok?'Последняя сетка не подтвердила допуск. ':''}Применение переводит проект в Meep. Для возврата нажмите «Отменить» в модели.</div>
   </div>
   <div class="rf-charts">
    <div class="rf-card"><h3>Изменения по сеткам, п. п.</h3>
     <div id="rf-conv" class="rf-plot"></div><div class="rf-legend" id="rf-conv-note"></div></div>
    <div class="rf-card"><div class="row">
     <select id="rf-view" aria-label="Вид спектра"><option>Спектр</option><option>Δ, п. п.</option></select>
     <select id="rf-level" aria-label="Сетка спектра">${output.levels.map((s,i)=>'<option value="'+i+'">№ '+(i+1)+' · '+fmt(s.dx)+' нм</option>').join('')}</select>
    </div><div id="rf-spectra" class="rf-plot"></div><div class="rf-legend" id="rf-spectra-note"></div></div>
   </div>
   <div class="rf-card"><div class="row"><h3>История расчёта</h3><div class="push"></div><small>Δ в п. п.</small></div>
    <div class="scroll"><table><thead><tr><th>№</th><th>dx, нм</th><th>Ячеек</th><th>ΔR</th><th>ΔT</th><th>ΔA</th><th>Время, с</th></tr></thead>
    <tbody>${output.levels.map(s=>`<tr><td>${s.index}</td><td>${fmt(s.dx)}</td><td>${num(s.cells,0)}</td>${keys.map(k=>'<td>'+pp(s.channels?.[k])+'</td>').join('')}<td>${num(s.seconds,2)}</td></tr>`).join('')}</tbody></table></div>
    <p class="hint">Учитывается наибольшее изменение на всех выбранных длинах волн. Для проверки сходимости по времени отдельно увеличьте время затухания.</p>
    ${output.levels.filter(s=>s.warnings.length).map(s=>`<details><summary>Замечания · сетка ${s.index} (${s.warnings.length})</summary><div class="warning">${s.warnings.map(esc).join('<br>')}</div></details>`).join('')}
    ${(output.warnings||[]).filter(n=>!last.warnings.includes(n)).map(n=>'<div class="warning">'+esc(n)+'</div>').join('')}
   </div>`
  el('apply').onclick=()=>{
   if(stamp()!==origin){toast('Проект изменился. Повторите проверку сетки.');return}
   try{
    if(ctx.applyProject({...structuredClone(p),mode:'meep',dx:last.dx})!==false){
     ctx.showPage('model');toast('Шаг '+fmt(last.dx)+' нм применён. Для возврата используйте «Отменить».')
    }
   }catch(e){toast(e.message)}
  }
  el('csv').onclick=download
  el('level').value=String(level)
  el('view').selectedIndex=view
  el('view').onchange=e=>{view=e.target.selectedIndex;plotSpectrum()}
  el('level').onchange=e=>{level=+e.target.value;plotSpectrum()}
  plotSpectrum()
  const changes=output.levels.slice(1).map(s=>[s.index,100*s.delta,o.pp])
  plot('conv',changes,['Макс. Δ','Допуск'],false,'№')
 }
 function plot(key,rows,labels,pct,unit){
  const element=el(key)
  if(!rows.length){
   element._observer?.disconnect()
   element.innerHTML='<div class="rf-wait">Для сравнения нужна предыдущая сетка.</div>';el(key+'-note').textContent='';return
  }
  chart(element,rows,labels,pct,r=>{
   const note=el(key+'-note')
   if(note)note.innerHTML=(unit==='№'?'№ '+r[0]:fmt(r[0])+' '+unit)+' '+legend(labels,r.slice(1).map(v=>pct?pp(v)+' %':fmt(v)))
  },unit)
 }
 function plotSpectrum(){
  const prev=output.levels[level-1]
  const rows=view&&!prev?[]:output.levels[level].rows.map((r,j)=>[r.wavelength,...keys.map(k=>view?100*Math.abs(r[k]-prev.rows[j][k]):r[k])])
  plot('spectra',rows,keys.map(k=>view?'Δ'+k:k),!view,'нм')
 }
 function download(){
  const data=output.levels.flatMap((s,i)=>s.rows.map((r,j)=>{
   const prev=output.levels[i-1]?.rows[j]
   return [s.index,s.dx,...s.grid,s.cells,s.seconds,r.wavelength,...keys.map(k=>r[k]),
    ...keys.map(k=>prev?Math.abs(r[k]-prev[k]):''),s.delta??'',output.options.tol,s.stable,s.physical,
    i===output.levels.length-1&&finished?(output.converged?'converged':'limit'):'partial']
  }))
  csv('Meep_refine',['level','dx_nm','Nx','Ny','Nz','cells','level_seconds','wavelength_nm','R','T','A','abs_dR','abs_dT','abs_dA','level_max_delta','tol','confirmations','physical','status'],data)
 }
 function job(){
  const {start,factor,levels,pp,stable,lo,hi,count}=o
  return [{...structuredClone(p),mode:'meep',lo,hi:count===1?lo:hi,count},{start,factor,levels,tol:pp/100,stable}]
 }
 async function checkResources(){
  const box=el('cap')
  box.hidden=false;box.textContent='Проверка…'
  try{
   const r=await ctx.studyCheck('refine',...job())
   box.textContent=r.ok?'Для самой мелкой сетки потребуется '+num(r.need.ram/2**20,1)+' МиБ ОЗУ и '+num(r.need.disk/2**20,1)+' МиБ диска.':r.errors.join(' ')
  }catch(e){box.textContent=e.message}
 }
 async function run(){
  if(running)return
  if(origin!==stamp()){choose(false);toast('Проект обновлён. Проверьте параметры.');return}
  clear();running=true;el('stop').disabled=false;display()
  try{
   state.label='Проверка ресурсов';progress()
   output=await ctx.study('refine',...job(),(percent,label,part)=>{
    state={percent,label}
    if(part?.levels?.length&&part.levels.length!==output?.levels?.length){output=part;level=part.levels.length-1;display()}
    else progress()
   })
   finished=!!output?.done
   level=(output?.levels?.length||1)-1
  }catch(e){error=e.message||String(e)}
  finally{running=false;display()}
 }
 return {open}
}
