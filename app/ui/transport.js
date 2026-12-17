import {api, chart, csv, dialog, download, esc, icon, legend, num, table, toast} from './common.js'

const defaults={model:'borzdov',axis:'density',field:700,temp:300,density:1e17,low:1e15,high:1e18,
 count:15,particles:8192,seed:42,probe:10,mu300:1400,power:2.3,eps:11.7,mass:.36,alpha:.5}
const axes={
 density:['Доноры, см⁻³','lg Nᴅ',1e15,1e18,'density_cm-3'],
 field:['Поле, В/см','В/см',0,3000,'field_V_cm'],
 temp:['Решётка, К','К',200,500,'T_K']
}
const labels={
 density:'Nᴅ, см⁻³',field:'Поле, В/см',temp:'Решётка, К',low:'От',high:'До',count:'Точек',
 particles:'Частиц',seed:'Зерно генератора',probe:'Энергия, мэВ',mu300:'μ решётки при 300 К',power:'Показатель β',
 eps:'εᵣ',mass:'m* / m₀',alpha:'α, эВ⁻¹'
}
const names=['Борздов и др.','Ридли','Брукс–Хэрринг']
const fields={mu:['Подвижность, см²/(В·с)',1],mu0:['μ₀, см²/(В·с)',1],drift:['Дрейф, км/с',1e-3],
 energy:['Энергия, мэВ',1],temp_e:['Температура электронов, К',1],sigma:['Проводимость, См/м',1]}
const fmt=x=>!Number.isFinite(x)?'—':Math.abs(x)>=1e5||Math.abs(x)<.001&&x!==0?x.toExponential(3):num(+x.toPrecision(5),6)
const input=x=>!Number.isFinite(x)?'':x>=1e9?x.toExponential().replace('e+','e'):x
const doi='https://doi.org/10.21883/FTP.2023.01.54925.4425'

export function createTransport(root,ctx){
 let s, result=null, version=0, busy=false, metrics=['mu','drift','energy']
 const el=id=>root.querySelector('#tp-'+id)
 const field=k=>'<label>'+labels[k]+'<input type="number" step="any" data-tp="'+k+'" value="'+input(s[k])+'"></label>'
 const group=(...keys)=>'<div class="'+(keys.length===3?'trio':'pair')+'">'+keys.map(field).join('')+'</div>'
 function clearPlots(){root.querySelectorAll('.tp-plot').forEach(box=>box._observer?.disconnect())}
 function open(){
  const cfg={...defaults,...ctx.getSettings()}
  if(!Object.hasOwn(axes,cfg.axis))cfg.axis='density'
  if(!['borzdov','ridley'].includes(cfg.model))cfg.model='borzdov'
  if(!s||JSON.stringify(s)!==JSON.stringify(cfg)){s=cfg;result=null;busy=false;version++}
  render()
 }
 function render(){
  clearPlots()
  root.innerHTML=`
   <div class="row tp-bar"><h2>Транспорт электронов</h2><span class="tp-tag">n-Si · Монте-Карло</span><div class="push"></div>
   <button id="tp-help">${icon('help')} Метод</button><button id="tp-reset">Пример Si</button>
   <button id="tp-run" class="primary">${icon('play')} Рассчитать</button></div>
   <div class="tp-main"><div class="tp-side">
    <div class="block"><h3>Опорная точка</h3>${group('field','temp')+group('density','probe')}
     <small>Энергия задаёт срез для гистограммы углов. Доноры полностью ионизованы.</small>
    </div>
    <div class="block"><h3>Серия расчётов</h3>
     <label>Переменная<select id="tp-axis">${Object.entries(axes).map(([k,a])=>'<option value="'+k+'" '+(s.axis===k?'selected':'')+'>'+a[0]+'</option>').join('')}</select></label>
     ${group('low','high','count')}
     <small id="tp-range"></small>
    </div>
    <div class="block"><h3>Случайные пролёты</h3>
     <label>Угол рассеяния в модели Ридли<select id="tp-model"><option value="borzdov">Борздов и др. · формула 15</option><option value="ridley">Ридли · формула 11</option></select></label>
     ${group('particles','seed')}<small>512–32 768 частиц. Одинаковое зерно позволяет повторить выборку.</small>
    </div>
    <div class="block"><details><summary>Зона и рассеяние на решётке</summary>
     ${group('mass','alpha','eps')+group('mu300','power')}
     <p class="hint">Одна изотропная долина. Подвижность решётки в см²/(В·с) меняется как (300 К / T)ᵝ. β — параметр модели.</p></details>
    </div>
    <div class="note">Равновесная решётка, невырожденная статистика. В сильном поле модель даёт ориентировочную оценку.</div>
   </div><div class="tp-out" id="tp-out"></div></div>`
  el('model').value=s.model
  el('model').onchange=e=>{s.model=e.target.value;dirty()}
  el('axis').onchange=e=>{
   s.axis=e.target.value
   ;[s.low,s.high]=axes[s.axis].slice(2,4)
   for(let k of ['low','high'])root.querySelector('[data-tp='+k+']').value=input(s[k])
   range();dirty()
  }
  function range(){
   el('range').textContent=(s.axis==='density'?'Логарифмический шаг. ':'Линейный шаг. ')+(s.axis==='field'?'0–10 000 В/см':s.axis==='temp'?'200–500 К':'10¹⁵–10¹⁸ см⁻³')+' · 2–41 точка.'
  }
  range()
  root.querySelectorAll('[data-tp]').forEach(a=>a.oninput=()=>{s[a.dataset.tp]=Number.isFinite(a.valueAsNumber)?a.valueAsNumber:null;dirty()})
  el('run').onclick=run
  el('reset').onclick=()=>{s={...defaults};dirty();render();run()}
  el('help').onclick=help
  show()
 }
 function dirty(){
  version++;busy=false;result=null
  ctx.saveSettings({...s});show()
 }
 async function run(){
  if(busy)return
  const id=++version
  busy=true;result=null;show()
  try{
   const data=await api('transport',{...s})
   if(id!==version)return
   result=data;busy=false;ctx.saveSettings({...s});show()
  }catch(e){if(id===version){busy=false;result=null;show(e.message)}}
 }
 function show(error){
  clearPlots()
  const out=el('out')
  el('run').disabled=busy
  if(!result){
   out.innerHTML=error?'<div class="warning">'+esc(error)+'</div>':busy?'<div class="empty">Разыгрываем столкновения и считаем серию…</div>':
    `<div class="tp-ready"><h2>Как примесь меняет подвижность электронов?</h2>
      <p>В опорной точке смоделируйте полёт электронов между столкновениями. Для серии сравните три способа расчёта угла рассеяния.</p>
      <div class="tp-steps"><div><b>01</b>Выберите поле, температуру или концентрацию доноров.</div><div><b>02</b>Задайте диапазон и запустите расчёт.</div><div><b>03</b>Сохраните μ₀ в библиотеку для расчёта p–n-перехода.</div></div>
      <button class="primary" id="tp-start">${icon('play')} Рассчитать серию</button>
    </div>`
   if(el('start'))el('start').onclick=run
   return
  }
  const r=result, mc=r.mc, idx=r.models.indexOf(s.model), ref=r.reference[idx]
  const kpi=(title,value,detail)=>'<div><small>'+title+'</small><b>'+value+'</b><small>'+detail+'</small></div>'
  out.innerHTML=`
    <div class="tp-ref">
     <div class="row"><h3>Опорная точка · ${names[idx]}</h3><span class="push"></span><small>${num(2*mc.pairs)} частиц · ${num(mc.collisions)} столкновений с ионами</small></div>
     <div class="tp-kpis">
      ${kpi('μ₀, см²/(В·с)',fmt(ref.mu0),'Слабое поле · интеграл')}
      ${kpi('Дрейф, км/с',fmt(mc.drift/1000)+' ± '+num(mc.drift_se/1000,3),'Монте-Карло · 1σ')}
      ${kpi('Энергия, мэВ',fmt(mc.energy)+' ± '+num(mc.energy_se,3),'Монте-Карло · 1σ')}
      ${kpi('μ при F, см²/(В·с)',fmt(mc.mu),mc.mu==null?'При F = 0 берите μ₀':'Монте-Карло · v / F')}
     </div>
    </div>
    ${r.warnings.map(x=>'<div class="warning">'+esc(x)+'</div>').join('')}
    <div class="row tp-actions"><h3>Серия · ${axes[s.axis][0]}</h3><span class="push"></span>
     <button id="tp-csv">${icon('export',15)} CSV</button><button id="tp-json">JSON</button>
     <button id="tp-save">${icon('plus',15)} μ₀ в библиотеку</button></div>
    <div class="tp-plots">${[0,1,2,3].map(i=>`<div class="tp-card">
      ${i===3?'<h3>Углы · '+fmt(s.probe)+' мэВ · рад⁻¹</h3>':'<select aria-label="Величина '+(i+1)+'" id="tp-y'+i+'">'+Object.entries(fields).map(([k,f])=>'<option value="'+k+'" '+(k===metrics[i]?'selected':'')+'>'+f[0]+'</option>').join('')+'</select>'}
      <div class="tp-plot" id="tp-plot${i}"></div><div id="tp-key${i}" class="tp-key"></div>
     </div>`).join('')}</div>
    <div class="tp-card"><p class="hint">Серии рассчитаны по моментам распределения с балансом энергии. Гистограмма получена методом Монте-Карло в опорной точке. Для каждой модели показаны полная частота рассеяния на ионах при заданной энергии и угловой момент.</p>
      <p>Длина Дебая ${fmt(r.debye_nm)} нм · время термализации ${fmt(1e12/r.lattice_rate)} пс</p>
      ${table(['Модель','ν, пс⁻¹','⟨1−cos θ⟩','μ₀, см²/(В·с)','v, км/с','E, мэВ'],r.reference.map((v,i)=>[names[i],fmt(r.rates[i]*1e-12),fmt(r.moments[i]),fmt(v.mu0),fmt(v.drift/1000),fmt(v.energy)]))}
    </div>`
  function draw(i){
   const f=metrics[i], unit=i===3?'рад':axes[s.axis][1]
   const rows=i===3?r.histogram:r.sweep.map(p=>[s.axis==='density'?Math.log10(p.x):p.x,...p.values.map(v=>v[f]*fields[f][1])])
   chart(el('plot'+i),rows,names,false,row=>{
    el('key'+i).innerHTML='<b>'+fmt(row[0])+' '+unit+'</b> '+legend(names,row.slice(1).map(fmt))
   },unit)
  }
  for(let i=0;i<4;i++){
   draw(i)
   if(i<3)el('y'+i).onchange=e=>{metrics[i]=e.target.value;draw(i)}
  }
  el('csv').onclick=()=>csv('transport-'+s.axis,[axes[s.axis][4],'model','mu_cm2_Vs','mu0_cm2_Vs','drift_m_s','energy_meV','T_e_K','sigma_S_m'],
   r.sweep.flatMap(p=>p.values.map((v,i)=>[p.x,r.models[i],v.mu,v.mu0,v.drift,v.energy,v.temp_e,v.sigma])))
  el('json').onclick=()=>download('transport.json',JSON.stringify(r,null,2))
  el('save').onclick=()=>saveCard(ref,idx)
 }
 function saveCard(ref,idx){
  const standard=s.temp===300
  const base=standard?structuredClone(ctx.getPhysics().find(x=>x.id==='si')||{}):{}
  const original=base.sources||[]
  const keys=['mu_n','sigma','eps_r','Tref']
  const note=names[idx]+'. Nᴅ = '+input(s.density)+' см⁻³, T = '+s.temp+' К. β = '+s.power+', μ решётки при 300 К = '+s.mu300+' см²/(В·с), m*/m₀ = '+s.mass+', α = '+s.alpha+' эВ⁻¹, εᵣ = '+s.eps+'.'
  const card={...base,id:'phys:'+crypto.randomUUID(),name:'Si · μ₀ '+num(ref.mu0,1)+' · '+s.temp+' К · '+input(s.density)+' см⁻³',
   formula:'Si',kind:'semiconductor',group:ctx.getGroups()[0]||'Мои материалы',intrinsic:false,
   Tref:s.temp,eps_r:s.eps,mu_n:ref.mu0/1e4,sigma:1.602176634e-19*s.density*1e6*ref.mu0/1e4,
   notes:note+' Расчёт в слабом поле. σ учитывает только электроны. '+(standard?'Остальные свойства взяты из справочной карточки Si при 300 К.':'Для p–n задайте μₚ и nᵢ вручную.'),
   sources:[...original.map(x=>({...x,fields:x.fields.filter(k=>!keys.includes(k))})).filter(x=>x.fields.length),
    {fields:keys,title:'Модуль «Транспорт» · расчёт μ₀ и σ. Метод углового рассеяния по Борздову и др. (2023)',url:doi,note}]}
  ctx.commitLibrary(ctx.getCustom(),[...ctx.getOwn(),card],[...new Set([...ctx.getGroups(),card.group])])
  toast('Сохранено в «'+card.group+'». Для p–n выберите материал «'+card.name+'».')
 }
 function help(){
  dialog('Модель электронного транспорта',`
   <p><b>Опорная точка.</b> Однородный n-Si в постоянном поле. Энергия определяется по непараболической зоне Кейна. Пролёты от последней термализации до регистрации рассчитываются в непрерывном времени с фиктивными столкновениями. Ионы меняют направление импульса, сохраняя энергию.</p>
   <p><b>Дрейф.</b> Положительное направление соответствует силе, действующей на электрон. Погрешность ±1σ учитывает статистику независимых пар частиц. При малом поле используйте μ₀ из линейного отклика.</p>
   <p><b>Серия.</b> Три угловых распределения сравниваются по их транспортным моментам. При F &gt; 0 температура электронов определяется балансом мощности и потерь при термализации. Гистограмма углов нормирована на радиан.</p>
   <p><b>Ограничения.</b> Рассеяние на решётке сведено к полной термализации с постоянной частотой. Нет явных междолинных переходов, плазмонов, вырождения и самосогласованного нагрева кристалла. Результаты не воспроизводят все механизмы статьи.</p>
   <p class="note">В. М. Борздов, А. В. Борздов, Ю. Г. Василевский. ФТП 57 (1), 14–20 (2023). Формулы 7, 11, 13 и 15. DOI 10.21883/FTP.2023.01.54925.4425. Подробный вывод и единицы приведены в docs/Transport.md.</p>`,620)
 }
 return {open}
}
