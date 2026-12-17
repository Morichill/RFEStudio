import {esc,num,csv,chart,legend,api,icon,dialog,table} from './common.js'

const defaults={
 material:'si',temperature:300,ni:1e10,eps_r:11.7,mu_n:1350,mu_p:450,tau_n:1000,tau_p:1000,
 g:0,eta:1,alpha:0,nodes:301,zones:[{nm:1000,dop:-1e16},{nm:2000,dop:1e16}],
 vmin:-.2,vmax:.55,count:31,sample:0,area:1,fromLaser:null
}
const labels={
 ni:'nᵢ, см⁻³',temperature:'Температура, K',eps_r:'εᵣ статическая',mu_n:'μₙ, см²/(В·с)',mu_p:'μₚ, см²/(В·с)',
 tau_n:'τₙ, нс',tau_p:'τₚ, нс',g:'Средняя G, см⁻³·с⁻¹',alpha:'α, см⁻¹',eta:'Доля пар',area:'Площадь, мм²',
 vmin:'От, В',vmax:'До, В',count:'Точек ВАХ',nodes:'Узлов',sample:'Профиль при U, В'
}
const profiles=[
 ['Носители','lg(n / см⁻³)','lg(p / см⁻³)'],
 ['Потенциал, В','φ','Vₙ','Vₚ'],['Поле, кВ/см','E'],['Проводимость, См/см','σ'],
 ['Ток, А/см²','Jₙ','Jₚ','J'],['Источники, см⁻³·с⁻¹','G','Rₛᵣₕ'],['Легирование, см⁻³','Nᴅ − Nᴀ']
]
function qty(x,d=4){
 if(!Number.isFinite(x))return '—'
 if(Math.abs(x)>1e4||Math.abs(x)<.001&&x!==0)return x.toExponential(d-1).replace('.',',')
 return num(+x.toPrecision(d),6)
}
const kind=d=>d>0?'n':d<0?'p':'i'
const fmt=x=>Number.isFinite(x)&&(Math.abs(x)>=1e5||Math.abs(x)<.00001&&x!==0)?x.toExponential().replace("e+","e"):val(x)
const val=x=>Number.isFinite(x)?+x.toPrecision(10):''
function materialValues(m){
 const fields={ni:1e-6,eps_r:1,mu_n:1e4,mu_p:1e4,tau_n:1e9,tau_p:1e9}
 let a={material:m.id,temperature:m.Tref||300}
 for(let k in fields)a[k]=m[k]>0?val(m[k]*fields[k]):k.startsWith('tau')?1000:null
 return a
}
function opts(items,i){return items.map((s,j)=>'<option value="'+j+'" '+(i===j?'selected':'')+'>'+esc(s)+'</option>').join('')}
export function createCharge(container,{getPhysics,getProject,getLaser,getSettings,saveSettings,getMaterial,add}){
 const el=id=>container.querySelector('#ch-'+id)
 let s,active=0,mode=0,out=null,dark=null,req=0,lasers=[],materials=[]
 function dispose(){for(let k of ['iv','profile'])el(k)?._observer?.disconnect()}
 function reset(){
  req++;dispose();out=dark=null
  const si=materials.find(m=>m.id==='si')
  s={...structuredClone(defaults),...(si?materialValues(si):{})}
  if(!si)s.material='manual'
 }
 function open(){
  materials=getPhysics().filter(m=>m.kind==='semiconductor'||m.mu_n>0&&m.mu_p>0)
  const saved=getSettings()||{}
  if(!s||JSON.stringify(saved)!==JSON.stringify(s)){
   reset()
   if(Array.isArray(saved.zones)&&saved.zones.length>0&&saved.zones.length<=12)s={...s,...structuredClone(saved)}
  }
  let laser=getLaser()
  lasers=(laser?.layers||[]).map((l,i)=>({l,i})).filter(({l})=>Number.isFinite(l.G)&&l.G>=0)
  render()
 }
 function field(k){return '<label>'+labels[k]+'<input type="number" step="any" data-ch="'+k+'" value="'+fmt(s[k])+'"></label>'}
 function pair(a,b){return '<div class="pair">'+field(a)+field(b)+'</div>'}
 function persist(){saveSettings(structuredClone(s))}
 function dirty(){
  req++;out=dark=null;persist();display()
 }
 function render(){
  const m=materials.find(a=>a.id===s.material)
  const zones=s.zones.map((z,i)=>'<span class="kind '+kind(z.dop)+'-zone">'+kind(z.dop)+'</span><input aria-label="Толщина области '+(i+1)+'" type="number" step="any" data-z="'+i+'" data-key="nm" value="'+val(z.nm)+'"><input aria-label="Легирование области '+(i+1)+'" type="number" step="any" data-z="'+i+'" data-key="dop" value="'+fmt(z.dop)+'"><button class="icon" title="Удалить область" data-del="'+i+'" '+(s.zones.length<2?'disabled':'')+'>'+icon('close',13)+'</button>').join('')
  let selected=getProject()?.layers?.map(l=>l.physics)||[]
  let source=s.fromLaser?'Из расчёта «Лазер» · '+esc(s.fromLaser.name)+'<br>'+qty(s.fromLaser.nm)+' нм. '+(s.fromLaser.cw?'Непрерывный режим.':s.fromLaser.avg?'Поток усреднён по периоду повторения импульсов.':'Принят постоянный поток на уровне пика импульса. Расчёт не описывает переходный процесс.')+' Площадь при переносе принята равной P / Iₘₐₓ.':'G до умножения на долю пар. При α = 0 генерация однородна, при α &gt; 0 убывает экспоненциально от левого контакта.'
  const inputScroll=el('inputs')?.scrollTop||0
  dispose()
  container.innerHTML=`
   <div class="row ch-bar"><h2>Перенос заряда</h2><span class="ch-label">1D · стационарный</span><span class="hint">Пуассон · дрейф и диффузия · SRH</span><div class="push"></div>
   <button id="ch-info">${icon('help')} Метод</button><button id="ch-example">Фотодиод Si</button>
   <button class="primary" id="ch-run">${icon('play')} Рассчитать ВАХ</button></div>
   <div class="ch-main"><div class="ch-input" id="ch-inputs">
    <div class="block"><div class="row"><h3>Полупроводник</h3><span class="push"></span><button class="ch-mutator" id="ch-refresh">Из базы</button></div>
     <select id="ch-mat" aria-label="Материал перехода">
     ${materials.map(e=>'<option value="'+esc(e.id)+'" '+(s.material===e.id?'selected':'')+'>'+esc((e.formula?e.formula+' · ':'')+e.name+(selected.includes(e.id)?' · в модели':''))+'</option>').join('')}
     <option value="manual" ${!m?'selected':''}>Ввести вручную</option></select>
     ${pair('temperature','area')}
     <details id="ch-details" ${!m||['ni','eps_r','mu_n','mu_p'].some(k=>!s[k])?'open':''}><summary>Параметры материала</summary>
      ${pair('eps_r','ni')+pair('mu_n','mu_p')+pair('tau_n','tau_p')}
      <p class="hint" style="margin-top:8px">Укажите свойства при выбранной температуре. Если τ отсутствуют, подставлено пробное значение 1000 нс. Данные и источники приведены в библиотеке.</p>
     </details>
    </div>
    <div class="block"><div class="row"><h3>Области легирования</h3><div class="push"></div><button id="ch-add" class="icon" title="Добавить область" ${s.zones.length>=12?'disabled':''}>${icon('plus')}</button></div>
     <div class="zones"><span></span><small>Длина, нм</small><small>Nᴅ − Nᴀ, см⁻³</small><span></span>${zones}</div>
     <div class="hint">Доноры со знаком «+», акцепторы со знаком «−». Ноль задаёт собственную область.</div>
    </div>
    <div class="block"><h3>Фотогенерация</h3>
     ${lasers.length?`<select id="ch-laser" aria-label="Загрузить G из расчёта лазера"><option value="">Взять G из лазерного расчёта</option>${lasers.map(({i,l})=>'<option value="'+i+'">'+esc((i+1)+'. '+l.name+' · '+qty(l.G*1e-6))+'</option>').join('')}</select>`:'<div class="hint">Для связи с лазером рассчитайте поглощение в слое с известной шириной запрещённой зоны.</div>'}
     ${field('g')+pair('eta','alpha')}
     <div class="hint" id="ch-source">${source}</div>
    </div>
    <div class="block"><h3>Контакты и сетка</h3>${pair('vmin','vmax')+pair('count','nodes')+field('sample')}
     <div class="hint">Левый омический контакт смещён на U. Правый заземлён. Профиль рассчитывается также при напряжении вне диапазона ВАХ.</div>
    </div>
   </div><div id="ch-output" class="ch-out"></div></div>`
  el('inputs').scrollTop=inputScroll
  el('info').onclick=help
  el('example').onclick=()=>{reset();s.g=1e21;s.alpha=1e4;s.vmax=.5;s.count=36;persist();render();calculate()}
  el('run').onclick=calculate
  el('mat').onchange=el('refresh').onclick=()=>{
   let e=materials.find(m=>m.id===el('mat').value)
   if(e)Object.assign(s,materialValues(e))
   else s.material='manual'
   if(s.fromLaser){s.fromLaser=null;s.g=0}
   dirty();render();el('details').open=true
  }
  if(el('laser'))el('laser').onchange=()=>{
   const r=getLaser(),i=+el('laser').value,l=r?.layers[i]
   if(!el('laser').value||!l)return
   const target=materials.find(a=>a.id===r.physicsIds?.[i])
   if(target)Object.assign(s,materialValues(target))
   const nm=l.thickness_nm
   if(Number.isFinite(nm)&&nm>=s.zones.length&&nm<=1e6){
    let total=s.zones.reduce((a,b)=>a+b.nm,0)
    if(total>0&&s.zones.every(z=>z.nm*nm/total>=1))s.zones=s.zones.map(z=>({...z,nm:val(z.nm*nm/total)}))
   }
   const avg=r.laser?.mode==='average'
   s.g=val((avg&&l.G>0?l.photon_dose*r.laser.rate:l.G)*1e-6);s.alpha=0;s.eta=1
   const equivalent=100*r.beam?.peak_W/r.beam?.intensity_W_cm2
   if(Number.isFinite(equivalent)&&equivalent>0)s.area=val(equivalent)
   s.fromLaser={name:l.name,nm,avg,cw:r.laser?.mode==='cw',material:r.physicsIds?.[i]||''}
   dirty();render()
  }
  container.querySelectorAll('[data-ch]').forEach(x=>x.onchange=()=>{
   let k=x.dataset.ch
   s[k]=x.value===''?null:+x.value
   if(k==='g'){s.fromLaser=null;el('source').textContent='Задано вручную. α = 0 задаёт равномерную генерацию.'}
   dirty()
  })
  container.querySelectorAll('[data-z]').forEach(x=>x.onchange=()=>{
   s.zones[+x.dataset.z][x.dataset.key]=x.value===''?null:+x.value
   if(x.dataset.key==='dop'){let t=kind(+x.value),b=x.previousElementSibling.previousElementSibling;b.textContent=t;b.className='kind '+t+'-zone'}
   dirty()
  })
  container.querySelectorAll('[data-del]').forEach(x=>x.onclick=()=>{s.zones.splice(+x.dataset.del,1);dirty();render()})
  el('add').onclick=()=>{s.zones.push({nm:500,dop:0});dirty();render()}
  display()
 }
 function device(){
  const L=s.zones.reduce((a,z)=>a+z.nm,0)
  const parts=s.zones.map(z=>'<div class="'+kind(z.dop)+'-zone" style="flex:'+Math.max(1,z.nm||1)+' 1 0" title="'+qty(z.nm)+' нм · '+qty(z.dop)+' см⁻³"><strong>'+kind(z.dop)+'</strong>'+qty(z.nm)+' нм</div>').join('')
  return `<div class="ch-device"><div class="row"><h3>${esc(materials.find(m=>m.id===s.material)?.formula||'Один материал')} · ${s.zones.map(z=>kind(z.dop)).join('–')}</h3><div class="push"></div><small>Толщина ${qty(L,6)} нм · ${qty(s.nodes)} узлов</small></div>
  <div class="ch-stack">${parts}</div><div class="row"><small>U · левый контакт</small><div class="push"></div><small>${s.g?'Освещение слева · ':''}z →</small><div class="push"></div><small>0 В · правый контакт</small></div></div>`
 }
 function display(){
  dispose()
  el('run').disabled=false
  const root=el('output')
  root.innerHTML=device()
  if(!out){
   root.insertAdjacentHTML('beforeend','<div class="ch-card"><h3>Один материал, разные области легирования</h3><p>Задайте толщину и концентрацию примесей для каждой области или откройте пример «Фотодиод Si».</p><p class="hint">Результаты включают тёмную и световую характеристики, распределение концентраций, потенциала, электрического поля и проводимости. Модель рассчитана на однородную температуру.</p></div><div id="ch-status" class="hint"></div>')
   return
  }
  let a=out.profile
  const warnings=[...out.warnings]
  let m=materials.find(a=>a.id===s.material)
  if(m?.Tref&&Math.abs(s.temperature-m.Tref)>1)warnings.push('Параметры при выбранной температуре нужно ввести вручную. Табличные значения не пересчитаны.')
  if(s.fromLaser){
   if(s.fromLaser.avg)warnings.push('Поток усреднён по периоду повторения. Динамика носителей в течение импульса и паузы не рассчитана.')
   else if(!s.fromLaser.cw)warnings.push('Вместо импульса задан постоянный поток на уровне пика. Переходные процессы при включении и выключении лазера не рассчитаны.')
   if(Math.abs(s.fromLaser.nm-s.zones.reduce((a,z)=>a+z.nm,0))>0.01)warnings.push('Толщина электрической модели отличается от слоя лазерного расчёта. Средняя объёмная генерация оставлена прежней.')
   if(s.fromLaser.material!==s.material)warnings.push('Проверьте соответствие материала электрической модели освещённому слою.')
   warnings.push('G взята в максимуме профиля. При переносе площадь подставлена как P / Iₘₐₓ. Расчёт тока по заданной площади предполагает однородное освещение этой площади.')
  }
  const numbers=[['U встроенное, В',out.builtin],['J(0), А/см²',out.jsc],['I('+num(a.V)+' В), А',a.J*s.area/100],['|E| макс., кВ/см',a.maxE/1000]]
  root.insertAdjacentHTML('beforeend',`<div class="ch-kpi">${numbers.map(([k,x])=>'<div class="ch-card"><small>'+esc(k)+'</small><b>'+qty(x)+'</b></div>').join('')}</div>
  <div class="ch-charts">
   <div class="ch-card"><div class="row"><h3>ВАХ</h3><div class="push"></div><select id="ch-mode" aria-label="Масштаб ВАХ">${opts(['J, А/см²','lg |J|, А/см²','I, мА'],mode)}</select></div>
    <div id="ch-ivlegend" class="ch-legend"></div><div class="ch-plot" id="ch-iv"></div>
    <div class="row"><button id="ch-csviv">${icon('export',15)} CSV</button><button id="ch-tab">Таблица</button><div class="push"></div><small>U, В</small></div>
   </div>
   <div class="ch-card"><div class="row"><h3>U = ${num(a.V)} В</h3><div class="push"></div><select id="ch-select" aria-label="Профиль по глубине">${opts(profiles.map(x=>x[0]),active)}</select></div>
    <div id="ch-plegend" class="ch-legend"></div><div class="ch-plot" id="ch-profile"></div>
    <div class="row"><button id="ch-csvprofile">${icon('export',15)} CSV профиля</button><button id="ch-drude">Δn, Δk</button><div class="push"></div><small>z, нм</small></div>
   </div>
  </div>
  <div class="ch-card"><h3>Проверка расчёта</h3>
   <p>Плотность тока при U = ${num(a.V)} В составляет <b>${qty(a.J,6)} А/см²</b>. Наибольшее отклонение суммы Jₙ + Jₚ от тока на контактах равно ${qty(a.spread)} А/см².</p>
   <p class="hint">Поток пар в объёме соответствует q∫G dz = ${qty(out.jgen)} А/см². Для контроля сходимости повторите расчёт при удвоенном числе интервалов.</p>
   ${warnings.map(x=>'<div class="warning">'+esc(x)+'</div>').join('')}</div>`)
  el('mode').onchange=()=>{mode=+el('mode').value;drawIV()}
  el('select').onchange=()=>{active=+el('select').value;drawProfile()}
  const tableRows=out.iv.map((r,j)=>[r.V,r.J,r.J*s.area/100,r.maxE,r.spread,...(dark?[dark.iv[j].J]:[])])
  el('csviv').onclick=()=>csv('IV',['U_V','J_A_cm2','I_A','Emax_V_cm','spread_A_cm2',...(dark?['Jdark_A_cm2']:[])],tableRows)
  el('tab').onclick=()=>dialog('Вольт-амперная характеристика',table(['U, В','J, А/см²','I, А','|E|, В/см','ΔJ, А/см²',...(dark?['J тёмн., А/см²']:[])],tableRows.map(r=>r.map(x=>qty(x,7)))),870)
  el('drude').onclick=drude
  el('csvprofile').onclick=()=>csv('profile_'+a.V+'V',['z_nm','phi_V','n_cm3','p_cm3','Fn_V','Fp_V','sigma_S_cm','G_cm3_s','R_SRH_cm3_s','Nd_Na_cm3','link_nm','E_V_cm','Jn_A_cm2','Jp_A_cm2'],a.z_nm.map((x,j)=>[x,a.potential[j],a.n[j],a.p[j],a.vn[j],a.vp[j],a.sigma[j],a.G[j],a.SRH[j],a.dop[j],a.mid_nm[j],a.E[j],a.Jn[j],a.Jp[j]]))
  drawIV();drawProfile()
 }
 function plot(id,legendId,xunit,rows,names){
  let vmax=0
  for(let row of rows)for(let y of row.slice(1))vmax=Math.max(vmax,Math.abs(y||0))
  const factor=vmax>1000||vmax>0&&vmax<.01?10**Math.floor(Math.log10(vmax)):1
  const data=rows.map(([x,...y])=>[x,...y.map(v=>v==null?null:v/factor)])
  let scale=factor!==1?' ×10<sup>'+Math.round(Math.log10(factor))+'</sup>':''
  chart(el(id),data,names,false,r=>el(legendId).innerHTML='<b>'+qty(r[0],5)+' '+xunit+'</b> '+legend(names,r.slice(1).map(y=>y==null?'—':qty(y,3)))+scale,xunit)
 }
 function drawIV(){
  const transform=j=>mode===0?j:mode===1?(j===0?null:Math.log10(Math.abs(j))):j*s.area*10
  const rows=out.iv.map((r,i)=>[r.V,transform(r.J),...(dark?[transform(dark.iv[i].J)]:[])])
  plot('iv','ivlegend','В',rows,dark?['Свет','Темнота']:['Темнота'])
 }
 function drawProfile(){
  const a=out.profile,z=active===2||active===4?a.mid_nm:a.z_nm
  let series=[[a.n.map(Math.log10),a.p.map(Math.log10)],[a.potential,a.vn,a.vp],[a.E.map(x=>x/1000)],[a.sigma],[a.Jn,a.Jp,a.Jn.map((x,j)=>x+a.Jp[j])],[a.G,a.SRH],[a.dop]][active]
  plot('profile','plegend','нм',z.map((x,i)=>[x,...series.map(v=>v[i])]),profiles[active].slice(1))
 }
 async function calculate(){
  out=dark=null;display()
  let id=++req
  try{
   for(let k of Object.keys(labels))if(!Number.isFinite(s[k]))throw Error('Заполните поле «'+labels[k]+'».')
   if(!(s.area>0&&s.area<1e10&&s.eta>=0&&s.eta<=1&&s.g>=0))throw Error('Проверьте площадь, неотрицательную генерацию и долю пар от 0 до 1.')
   el('run').disabled=true;el('status').textContent='Решаются уравнения Пуассона и непрерывности…'
   persist()
   const input={...s,g:s.g*s.eta}
   const [light,shadow]=await Promise.all([api('charge',input),input.g>0?api('charge',{...input,g:0}):null])
   if(id!==req)return
   out=light;dark=shadow
   display();el('output').scrollTop=0
  }catch(e){if(id===req){el('run').disabled=false;el('status').className='ch-error';el('status').textContent=e.message}}
 }
 function drude(){
  const profile=out.profile, x=profile.z_nm
  function delta(a,b){
   let total=0
   for(let i=1;i<a.length;i++)total+=(x[i]-x[i-1])*((a[i]-b[i])+(a[i-1]-b[i-1]))/2
   return total/x.at(-1)
  }
  const dn=delta(profile.n,dark?.profile.n||out.eqn),dp=delta(profile.p,dark?.profile.p||out.eqp)
  const si=s.material==='si'
  let bases=si?[{name:'Si · Green 2008 · 300 K',mat:{id:'main/Si/Green-2008'}}]:[]
  for(let l of getProject().layers)bases.push({name:'Из проекта · '+l.name,mat:getMaterial(l.mat)})
  const ref=dark?'в темноте при том же напряжении':'в равновесии при U = 0'
  dialog('Оптическая поправка от свободных носителей',`
   <p>Изменения относительно профиля ${ref} усреднены по толщине. ΔN = <b>${qty(dn)} см⁻³</b>, ΔP = <b>${qty(dp)} см⁻³</b>.</p>
   <div class="block">
    <label>Опорный спектр n, k<select id="ch-base">${opts(bases.map(x=>x.name),0)}</select></label>
    <div class="hint">Проверьте соответствие материала и опорного состояния. В модели Друде используются заданные подвижности и массы проводимости. Межзонные переходы и изменение температуры не пересчитываются.</div>
    <div class="pair"><label>mₙ / m₀<input type="number" step="any" id="ch-mn" value="${si ? .26 : ''}"></label>
     <label>mₚ / m₀<input type="number" step="any" id="ch-mp" value="${si ? .39 : ''}"></label></div>
    <div class="trio"><label>От, нм<input type="number" step="any" id="ch-lo" value="400"></label><label>До, нм<input type="number" step="any" id="ch-hi" value="1200"></label>
     <label>Точек<input type="number" step="1" id="ch-count" value="161"></label></div>
    <button id="ch-compute-drude" class="primary">Получить спектр</button>
    <div id="ch-response"></div>
   </div>`,615)
  const q=id=>document.getElementById('ch-'+id)
  let fresh=0
  for(let key of ['base','mn','mp','lo','hi','count'])q(key).oninput=()=>{fresh++;q('response').textContent=''}
  q('compute-drude').onclick=async()=>{
   let origin=bases[+q('base').value],marker=++fresh
   const params={action:'drude',mat:origin.mat,delta_n:dn,delta_p:dp,mass_n:+q('mn').value,mass_p:+q('mp').value,mu_n:s.mu_n,mu_p:s.mu_p,lo:+q('lo').value,hi:+q('hi').value,count:+q('count').value}
   try{
    const {rows}=await api('charge',params)
    if(marker!==fresh||!q('response'))return
    const name='Друде · '+origin.name+' · '+num(s.sample)+' В'
    const source='Основа '+origin.mat.id+' ('+origin.name+'). Поправка Друде относительно профиля '+ref+'. U = '+s.sample+' В, T = '+s.temperature+' K, средняя G = '+s.g*s.eta+' см⁻³с⁻¹, ΔN = '+dn+' см⁻³, ΔP = '+dp+' см⁻³. m*/m₀ = '+params.mass_n+' и '+params.mass_p+', μ = '+s.mu_n+' и '+s.mu_p+' см²/(В·с). См. docs/Charge.md.'
    q('response').innerHTML='<div class="row"><button id="ch-ndown">CSV</button><button id="ch-nsave">Добавить в мои материалы</button></div><p></p>'+table(['λ, нм','n','k','Δn','Δk'],rows.map(r=>r.map(v=>qty(v,7))))
    q('ndown').onclick=()=>csv(name,['lambda_nm','n','k','delta_n','delta_k'],rows)
    q('nsave').onclick=()=>{
     add({id:'user:'+crypto.randomUUID(),physics:s.material==='manual'?'':s.material,name,source,rows:rows.map(r=>r.slice(0,3))})
     q('nsave').disabled=true;q('nsave').textContent='Добавлено в «Мои материалы»'
    }
   }catch(e){if(marker===fresh&&q('response'))q('response').textContent=e.message}
  }
 }
 function help(){
  dialog('Стационарная электрическая модель',`<p>Области легирования образуют одномерный гомопереход. На концах заданы идеальные омические контакты. Положительный ток идёт слева направо. Для p–n положительное U соответствует прямому смещению.</p>
  <p>Решаются уравнение Пуассона и два уравнения непрерывности. Потоки вычисляются по схеме Шарфеттера — Гуммеля. Используются статистика Больцмана, полная ионизация примесей, постоянные подвижности и объёмная рекомбинация Шокли — Рида — Холла с ловушкой в середине запрещённой зоны.</p>
  <p>Данные полупроводника переносятся из справочника при выборе материала. Собственная концентрация и подвижности должны соответствовать заданной температуре. Незаполненные значения введите по измерениям. Время жизни зависит от образца.</p>
  <p>Вкладка «Лазер» передаёт среднюю генерацию поглощённого света по толщине одного слоя в максимуме пятна. Площадь заменяется эквивалентной площадью P / Iₘₐₓ. При переносе G длины областей масштабируются пропорционально толщине слоя, если все области остаются не тоньше 1 нм. Можно вручную задать коэффициент ослабления α. Тогда форма G(z) экспоненциальная при сохранении средней G. Температуру введите отдельно.</p>
  <p class="note">Модель не описывает лавинный пробой, туннелирование, гетеропереходы, разогрев током и динамику импульса. Для количественного прогноза проверьте сходимость по шагу и измеренные параметры. Методика приведена в docs/Charge.md.</p>`,610)
 }
 return {open}
}
