import {api,chart,csv,dialog,download,esc,icon,legend,num,toast} from './common.js'

const silicon='main/Si/Franta-300K'
const group='Кремний · профили'
const defaults={
 energy:60,dose:1e15,background:1e15,depth:800,cells:200,activeBefore:.05,activeAfter:.8,
 temp:1025,time:7,preTemp:850,preTime:0,rampUp:0,rampDown:0,d0:10.5,eaK:42800,boost:1,mass:.37,mu:0,cap:0,
 oxide:1.1,wafer:500,angle:70,probe:632.8,at:190,lo:400,hi:1600,count:121,rp:190.3,straggle:55.6,
 kdb:false,rear:false,manualRange:false,host:silicon,preset:0
}
const labels={
 energy:'Энергия, кэВ',dose:'Доза B⁺, см⁻²',background:'Фон p-Si, см⁻³',depth:'Глубина, нм',cells:'Ячеек по z',
 activeBefore:'Доля до отжига',activeAfter:'Доля после',temp:'Отжиг, °C',time:'Выдержка, с',
 preTemp:'Преднагрев, °C',preTime:'Выдержка, с',rampUp:'Нагрев, с',rampDown:'Остывание, с',
 d0:'D₀, см²/с',eaK:'Eₐ / kᵦ, K',boost:'Множитель D',mass:'m* / m₀',mu:'μ, см²/(В·с)',cap:'Предел pдоп, см⁻³',
 oxide:'SiO₂, нм',wafer:'Пластина, мкм',angle:'Угол, °',probe:'λ зонда, нм',at:'Отбор n,k при z, нм',
 lo:'От, нм',hi:'До, нм',count:'Точек спектра',rp:'Rₚ, нм',straggle:'ΔRₚ, нм'
}
const furnace={depth:13000,cells:800,preTime:1800,time:14400,background:1.36e13,probe:1550,oxide:0}
const scenarios=[
 ['B⁺ · быстрый отжиг',{},'Учебный пример. Имплантация и быстрый отжиг объединены из разных опытов. Доли активации заданы для сравнения.'],
 ['КДБ-12 · модель B',{kdb:true,depth:71.4,cells:714,at:12,dose:0,lo:403.8,hi:742.4,angle:76,activeBefore:1,activeAfter:1},'Работа 2025 г. Сравнение однородной подложки КДБ-12 с четырьмя слоями Бруггемана под оксидом. Оба варианта относятся к пластине после БТО. Дисперсия подложки интерполирована по семи точкам таблицы 1.'],
 ['Геттер · 1150 °C',{...furnace,temp:1150,dose:5e15},'Условия геттерирования из работы 2026 г. Зонд со стороны имплантации. Фон оценён по ρ, активация условная. Электрические параметры фотодиода требуют отдельной модели.'],
 ['Геттер · 1200 °C',{...furnace,temp:1200,dose:1e16},'Вторая комбинация дозы и температуры по работе 2026 г. Выбор дозы независим от отжига. Фон оценён по ρ, активация условная.']
]
const q=x=>!Number.isFinite(x)?'—':Math.abs(x)>=1e5||x!==0&&Math.abs(x)<.001?x.toExponential(3).replace('.',','):num(+x.toPrecision(6),8)
const uid=()=>'user:'+crypto.randomUUID()
const ops=(a,i)=>a.map(([name],j)=>`<option value="${j}" ${i===j?'selected':''}>${esc(name)}</option>`).join('')
const specNames=['Rs','Rp','Ts','Tp','A_unpol','Psi_deg','Delta_deg']
const columns={
 depth:['z_nm','B0_cm-3','B1_cm-3','p0_cm-3','mu0_cm2_Vs','sigma0_S_cm','p1_cm-3','mu1_cm2_Vs','sigma1_S_cm','n0','k0','n1','k1'],
 spectrum:['lambda_nm',...specNames.map(x=>x+'_before'),...specNames.map(x=>x+'_after')],
 angular:['angle_deg',...specNames,...specNames.map(x=>x+'_bare')],local:['lambda_nm','n','k']
}
function profileCSV(raw){
 let rows=[]
 for(let l of raw.replace(/^\uFEFF/,'').split(/\r?\n/)){
  l=l.trim()
  if(!l||l[0]==='#')continue
  if(!rows.length&&/^(z|depth|глубина)(?=[_;,\s])/i.test(l))continue
  const sep=/[;\t]/.test(l)?/[;\t]/:/\s/.test(l)&&!l.includes(', ')?/\s+/:','
  const parts=l.split(sep)
  let r=parts.map(t=>t.trim()?Number(t.trim().replace(',','.')):NaN)
  if(r.length!==2||!r.every(Number.isFinite)||r[1]<0||(!rows.length?r[0]!==0:r[0]<=rows.at(-1)[0]))throw Error('Нужны два столбца z и C. Глубина от 0 строго возрастает, концентрация неотрицательна.')
  rows.push(r)
 }
 if(rows.length<2||rows.length>5001)throw Error('Допустимо от 2 до 5001 точек.')
 return rows
}
function help(){
 dialog('Расчёт профиля и спектров',`<p>Координата z направлена вглубь Si от границы с оксидом. Исходный профиль задаётся дозой и энергией B⁺ либо из файла CSV с колонками <b>z_nm;C_cm-3</b> без фоновой примеси. Первая строка данных начинается с нуля, последняя задаёт глубину модели.</p>
 <p>Пробег и разброс по таблице GT15 Университета Иллинойса для голого Si. Оксид учитывается только в оптике. Диффузия определяется интегралом D₀ exp(−Eₐ/kᵦT) по времени, на поверхности нет потока бора. Доля электрически активного бора задаётся независимо для состояний до и после. Сопротивление слоя рассчитывается по избытку проводимости над фоном.</p>
 <p>Оптика при 300 K использует табличный кремний и поправку Друде для дырок. Эллипсометрия учитывает блик только с передней стороны. Δ = arg(rₚ/rₛ) в диапазоне [0°, 360°). Для нулевого отражения фаза не определена.</p>
 <p><b>КДБ-12.</b> В статье Н. И. Стаськова, А. Н. Петлицкого и соавторов (2025, DOI 10.61011/OS.2025.08.61514.7045-25) для пластины после БТО по модели C при 632,8 нм получено n = 3,852 и k = 0,033. В варианте B толщина неоднородной области 71,4 нм описывает кристалличность. Модель Друде не учитывает её перестройку.</p>
 <p><b>Геттер.</b> В. С. Просолович, А. Н. Петлицкий и соавторы (2026, DOI 10.52577/eom.2026.62.5.58). Два этапа отжига и имплантация 60 кэВ. Потери бора, кластеры, дефекты и геттерирование металлов не рассчитываются. Подробности и ссылки в docs/Doping.md.</p>`,665)
}

export function createDoping(root,{getSettings,saveSettings,getCustom,getMaterial,getPhysics,importModel,add}){
 let s,out,serial=0,mode=[0,0,0,0],hostData
 const el=k=>root.querySelector('#dp-'+k)
 const field=k=>`<label>${labels[k]}<input data-dp="${k}" id="dp-${k}" type="number" step="any" value="${esc(Number.isFinite(s[k])&&Math.abs(s[k])>=1e7?s[k].toExponential().replace("e+","e"):s[k])}"></label>`
 const pair=(a,b)=>`<div class="pair">${field(a)}${field(b)}</div>`
 const check=(k,l)=>`<label class="dp-check"><input id="dp-${k}" data-dp="${k}" type="checkbox" ${s[k]?'checked':''}>${l}</label>`
 function dispose(){for(let i=0;i<4;i++)el('plot'+i)?._observer?.disconnect()}
 function open(){
  let saved=getSettings()
  if(!s||JSON.stringify(saved)!==JSON.stringify(s)||s.host.startsWith('user:')&&hostData!==getCustom()[s.host]){
   s={...defaults,...saved}
   if(typeof s.host!=='string')s.host=silicon
   if(!Number.isInteger(s.preset)||!scenarios[s.preset])s.preset=0
   if(!Array.isArray(s.rawProfile))delete s.rawProfile
   serial++;out=null
  }
  render()
 }
 function dirty(){serial++;out=null;saveSettings(structuredClone(s));display();el('run').disabled=false}
 function render(){
  const hosts=[[silicon,'Si · Franta, 300 K'],['main/Si/Green-2008','Si · Green, 2008 (250–1450 нм)'],...Object.values(getCustom()).filter(x=>x.id.startsWith('user:')).map(v=>[v.id,v.name])]
  if(!hosts.some(a=>a[0]===s.host))hosts.push([s.host,'Нет в базе · выберите n,k'])
  const top=el('params')?.scrollTop||0
  dispose()
  root.innerHTML=`<div class="row dp-bar"><h2>Профили</h2><span class="hint">B⁺ в кремнии</span><div class="push"></div>
   <button id="dp-method">${icon('help')} Метод</button><select id="dp-preset" aria-label="Режим опыта">${ops(scenarios,s.preset)}</select>
   <button id="dp-example">Пример</button><button class="primary" id="dp-run">${icon('play')} Рассчитать</button></div>
   <div class="dp-pane"><div id="dp-params">
   <div class="block"><div class="row"><h3>Имплантация</h3><span class="push"></span><button id="dp-load">${s.rawProfile?'Убрать CSV':'Профиль CSV'}</button>
   <input type="file" id="dp-file" hidden accept=".txt,.csv,.tsv"></div>
   ${s.rawProfile?`<span class="hint">${esc(s.rawName)} · ${s.rawProfile.length} точек</span>`:
    `${s.manualRange?pair('rp','straggle'):pair('energy','dose')}
    ${s.manualRange?field('dose'):''}${check('manualRange','Задать пробег и разброс вручную')}`}
   ${pair('background','depth')}${pair('cells','at')}</div>
   <div class="block"><h3>Термический цикл</h3>${pair('temp','time')}
   <details><summary>Этапы и диффузия</summary>${pair('preTemp','preTime')}${pair('rampUp','rampDown')}${pair('d0','eaK')}${field('boost')}</details>
   <h3>Активация бора</h3>${pair('activeBefore','activeAfter')}
   <details><summary>Дырки · 300 K</summary>${pair('mass','mu')}${field('cap')}<p class="hint">μ = 0 включает модель Ароры. При нулевом пределе концентрация не ограничивается.</p></details></div>
   <div class="block"><h3>Оптика</h3><label>Исходные n, k кремния<select id="dp-host">${hosts.map(([id,n])=>`<option value="${esc(id)}" ${id===s.host?'selected':''}>${esc(n)}</option>`).join('')}</select></label>
   ${pair('lo','hi')}${pair('count','angle')}${pair('probe','oxide')}${field('wafer')}${check('rear','Учитывать заднюю грань в R, T')}</div>
   </div><div id="dp-out"></div></div>`
  if(s.kdb){
   const blocks=el('params').querySelectorAll('.block')
   blocks[0].innerHTML='<h3>КДБ-12 · после БТО</h3><span class="hint">1025 °C · 7 с · без имплантации</span>'+field('at')
   blocks[1].innerHTML='<h3>Доля c-Si от поверхности</h3><div>0–0,4 нм · 100 %<br>0,4–24 нм · 84 %<br>24–49,2 нм · 61,9 %<br>49,2–71,4 нм · 24,2 %</div><span class="hint">Глубина отсчитывается от границы SiO₂ / Si. Задайте оптические параметры c-Si из базы. Диапазон 403,8–742,4 нм.</span>'
  }
  el('params').scrollTop=top
  el('run').onclick=run;el('method').onclick=help
  const preset=()=>{let i=+el('preset').value;mode=[0,0,0,0];s={...defaults,...scenarios[i][1],preset:i};dirty();render();el('params').scrollTop=0;run()}
  el('preset').onchange=preset;el('example').onclick=preset
  el('host').onchange=e=>{s.host=e.target.value;dirty()}
  for(const node of root.querySelectorAll('[data-dp]')){
   const k=node.dataset.dp
   if(s.rawProfile&&k==='depth')node.disabled=true
   node.oninput=()=>{s[k]=node.type==='checkbox'?node.checked:node.value===''?null:+node.value;dirty();if(k==='manualRange')render()}
  }
  if(!s.kdb)el('load').onclick=()=>{if(s.rawProfile){delete s.rawProfile;delete s.rawName;dirty();render()}else el('file').click()}
  if(!s.kdb)el('file').onchange=async e=>{
   const f=e.target.files[0];if(!f)return
   try{
    if(f.size>1000000)throw Error('Максимальный размер файла профиля 1 МБ.')
    let raw=profileCSV(await f.text())
    s.rawProfile=raw;s.rawName=f.name;s.depth=raw.at(-1)[0];s.at=Math.min(s.depth,s.at)
    dirty();render();run()
   }catch(err){toast(err.message);e.target.value=''}
  }
  display()
 }
 async function run(){
  const id=++serial
  out=null;dispose();el('run').disabled=true;el('out').innerHTML='<div class="dp-card">Расчёт диффузии и отклика слоёв…</div>'
  saveSettings(structuredClone(s))
  try{
   hostData=getMaterial(s.host)
   const result=await api('doping',{...s,base:hostData})
   if(id!==serial)return
   out=result;display()
  }catch(e){if(id===serial)el('out').innerHTML=`<div class="warning">${esc(e.message)}</div>`}
  finally{if(id===serial)el('run').disabled=false}
 }

 function source(){
  if(s.kdb)return 'КДБ-12 · Модель B, интерполяция табл. 1 + геометрия табл. 2, DOI 10.61011/OS.2025.08.61514.7045-25. Кристаллический Si из '+s.host
  let b=out.stats
  return `Модель Si:B при 300 K. Основа ${s.host}. Доза ${b.dose.toPrecision(5)} см⁻², p₀ = ${s.background} см⁻³, ${s.temp} °C, ${s.time} с, доля ${s.activeAfter}. Друде, m*/m₀ = ${s.mass}, μ = ${s.mu||'Арора'}. См. docs/Doping.md.`
 }
 async function exportModel(direct=false){
  const id=serial,btn=el(direct?'open':'model')
  btn.disabled=true
  try{
   const {pack}=await api('doping',{...s,base:hostData,pack:true})
   if(id!==serial)return
   const layers=[],materials={},ownPhysics=[]
   const si=getPhysics().find(x=>x.id==='si')
   function electrical(name,item,matId){
    if(!item||!si)return ''
    const [holes,sigma,mu_p]=item
    const id='phys:'+crypto.randomUUID()
    const sources=si.sources.filter(r=>r.fields.includes('eps_r')).map(r=>({...r,fields:['eps_r']}))
    sources.push({title:'Расчёт профиля Si:B при 300 К',note:source(),fields:['sigma','mu_p','Tref']})
    ownPhysics.push({id,name,kind:'semiconductor',formula:'Si:B',group,eps_r:si.eps_r,sigma,mu_p,Tref:300,
     notes:'Расчётное p = '+q(holes)+' см⁻³. Проводимость усреднена по толщине среза. Подвижность определена как σ/(q·p). Взята справочная εᵣ кремния.',sources})
    materials[matId].physics=id
    return id
   }
   const addLayer=(name,mat,thickness,color,physics,incoherent=false)=>layers.push({name,mat,shape:'film',thickness,x:180,y:120,color,physics,incoherent})
   if(s.host.startsWith('user:'))materials[s.host]=hostData
   if(s.oxide)addLayer('Оксид','main/SiO2/Malitson',s.oxide,'#a6cfe1','')
   function mat(name,nk){
    const id=uid()
    materials[id]={id,name,group,source:source(),rows:nk.map(([n,k],j)=>[out.local[j][0],n,k])}
    return id
   }
   let z=0
   pack.layers.forEach((v,i)=>{
    const width=pack.widths?.[i]??pack.step,start=q(z),end=q(z+=width)
    const name=`Si:B · ${start}–${end} нм`
    const color='#'+[55+Math.round(i*2),100+Math.round(i*1.5),188].map(a=>a.toString(16).padStart(2,'0')).join('')
    const matId=mat(name,v)
    addLayer(name,matId,width,color,electrical(name,pack.electrical?.[i],matId))
   })
   const baseName=s.kdb?'Подложка · КДБ-12':'Si · фон '+q(s.background)+' см⁻³'
   const bottom=mat(baseName,pack.bulk)
   addLayer('Подложка Si',bottom,s.wafer*1000-s.depth,'#87a8db',electrical(baseName,pack.substrate,bottom),true)
   const project={name:'Кремний · профиль B',mode:'tmm',lo:s.lo,hi:s.hi,count:s.count,px:360,py:360,dx:1,r:210,t:210,pad:300,pml:495,decay:120,pol:'Ex',layers}
   const result={version:2,project,materials,groups:[group],ownPhysics,result:null,settings:{doping:s}}
   if(direct)importModel(result)
   else download('Si_B.optics.json',JSON.stringify(result))
  }catch(e){toast(e.message)}finally{btn.disabled=false}
 }
 function display(){
  dispose()
  const view=el('out')
  if(!out){
   view.innerHTML=`<div class="dp-intro"><h2>От концентрации бора до спектра</h2><p>Задайте параметры или откройте пример. Сравните распределение носителей, проводимость и отклик поверхности до и после отжига.</p><div class="row"><button id="dp-start">${icon('play')} Рассчитать профиль</button></div></div>
    ${scenarios.map(([n,,t],i)=>`<div class="dp-card"><button data-dps="${i}">${n}</button><p class="hint">${t}</p></div>`).join('')}`
   el('start').onclick=run;for(let a of view.querySelectorAll('[data-dps]'))a.onclick=()=>{el('preset').value=a.dataset.dps;el('example').click()}
   return
  }
  const b=out.stats
  const metrics=s.kdb?[['Область, нм',71.4],['SiO₂, нм',s.oxide],['Мин. Ψ при угле, °',b.psiMin],['Мин. Rₚ при угле, °',b.rpMin]]:[['Длина диффузии, нм',b.diffusion],['Пик B, см⁻³',b.peak],['Глубина пика, нм',b.zPeak],['R□ после, Ом/□',b.sheet]]
  const cards=[
   ['Глубина','depth',[['Дырки, lg(p / см⁻³)',r=>[Math.log10(r[3]),Math.log10(r[6])]],['Бор, 10¹⁹ см⁻³',r=>[r[1]/1e19,r[2]/1e19]],['μ, см²/(В·с)',r=>[r[4],r[7]]],['σ, См/см',r=>[r[5],r[8]]]]],
   ['Спектр','spectrum',[['R, T, A после',r=>[(r[8]+r[9])/2,(r[10]+r[11])/2,r[12]],['R','T','A']],['R, среднее',r=>[(r[1]+r[2])/2,(r[8]+r[9])/2]],['T, среднее',r=>[(r[3]+r[4])/2,(r[10]+r[11])/2]],['A, среднее',r=>[r[5],r[12]]],['ΔR, п. п.',r=>[50*(r[8]+r[9]-r[1]-r[2])],['После − до']],['Rₛ, Rₚ после',r=>[r[8],r[9]],['Rₛ','Rₚ']],['Ψ, °',r=>[r[6],r[13]]],['Δ, °',r=>[r[7],r[14]]]]],
   ['Зонд','depth',[['Δn × 10³',r=>[1000*(r[11]-r[9])],['После − до']],['Δk × 10³',r=>[1000*(r[12]-r[10])],['После − до']],['n(z)',r=>[r[9],r[11]]],['k(z)',r=>[r[10],r[12]]]]],
   ['Угол','angular',[['Ψ, °',r=>[r[6],r[13]]],['Δ, °',r=>[r[7],r[14]]],['Rₚ',r=>[r[2],r[9]]],['Rₛ',r=>[r[1],r[8]]],['ΔΨ, мрад',r=>[(r[6]-r[13])*Math.PI/0.18],['С оксидом − без']]]]
  ]
  if(s.kdb){
   cards[0][2]=[['Доля c-Si, %',(r,i)=>[100*out.fractions[i]],['c-Si']]]
   for(const i of [1,2])for(const entry of cards[i][2]){
    entry[0]=entry[0].replace('после','со слоями')
    if(entry[2]?.[0]==='После − до')entry[2]=['Слои − фон']
   }
  }
  view.innerHTML=`<div id="dp-stats">${metrics.map(([n,v])=>`<div><span class="hint">${n}</span><b>${q(v)}</b></div>`).join('')}</div>
  <div class="dp-summary"><b>${q(s.angle)}° · ${s.rear?'вся пластина':'T в подложку'}</b> · Зонд ${q(s.probe)} нм · Шаг ${q(b.step)} нм · ${s.kdb?'Бруггеман · модель B':s.rawProfile?'Из файла':'Rₚ = '+q(b.rp)+' ± '+q(b.sd)+' нм'}</div>
  <div class="dp-plots">${cards.map(([name,,list],i)=>`<div class="dp-card"><div class="row"><h3>${name}</h3><span class="push"></span><select id="dp-mode${i}" aria-label="${name}">${ops(list,mode[i])}</select></div><div class="dp-chart" id="dp-plot${i}"></div><div id="dp-cap${i}" class="dp-cap"></div></div>`).join('')}</div>
  <div class="dp-card"><div class="row"><h3>Выгрузить</h3><button id="dp-depth">Глубина</button><button id="dp-spectrum">Спектр</button><button id="dp-angular">Углы</button><button id="dp-local">n,k · CSV</button><button id="dp-store">В базу n,k</button><button id="dp-model">Проект TMM</button><button class="primary" id="dp-open">В модель</button></div>
  <p class="hint">В базу и CSV n,k попадёт материал после отжига при z = ${q(b.at)} нм. Проект TMM включает до 40 срезов, нормальное падение и отражение от задней грани. Кнопка «В модель» открывает структуру в редакторе и добавляет срезы в личную коллекцию. Для Si:B передаются σ и μ дырок. Для оксида задайте свои свойства.</p></div>
  <div class="dp-card"><h3>Баланс дозы</h3><p>До отжига ${q(b.dose)} см⁻² · После ${q(b.integrated)} см⁻² · Активно ${q(b.active)} см⁻²</p>
  <p>D = ${q(b.D)} см²/с · ∫D dt = ${q(b.budget)} см² · R□ до отжига ${q(b.sheetBefore)} Ом/□</p>
  <p>Минимум Ψ при ${q(b.psiMin)}° · Минимум Rₚ при ${q(b.rpMin)}° · Шаг 0,25°</p>
  <p class="hint">${scenarios[s.preset][2]} Ψ, Δ учитывают только переднюю грань. ${s.rear?'R, T, A относятся ко всей пластине с усреднением фазы на обратной стороне.':'T показывает поток в подложку, A относится к оксиду и области профиля.'}</p>
  ${out.warnings.map(x=>`<p class="warning">${esc(x)}</p>`).join('')}</div>`
  cards.forEach(([,key,list],i)=>{
   function draw(){
    mode[i]=+el('mode'+i).value
    let [,fn,names]=list[mode[i]]
    const unit=i===3?'°':'нм'
    names=names||(i===3?['Слой','Без SiO₂']:s.kdb?['Фон','Слои']:['До','После'])
    const rows=out[key].map((r,index)=>[r[0],...fn(r,index)])
    const pct=i===1&&[0,1,2,3,5].includes(mode[i])||i===3&&[2,3].includes(mode[i])
    const cap=el('cap'+i)
    chart(el('plot'+i),rows,names,pct,r=>{cap.innerHTML=q(r[0])+' '+unit+' '+legend(names,r.slice(1).map(v=>pct?q(100*v)+'%':q(v)))},unit)
   }
   el('mode'+i).onchange=draw;draw()
  })
  if(s.kdb){
   const card=view.lastElementChild
   card.querySelector('h3').textContent='КДБ-12 · приближение модели B'
   card.querySelectorAll('p')[0].remove();card.querySelectorAll('p')[0].remove()
  }
  for(const key of Object.keys(columns))el(key).onclick=()=>{
   let names=columns[key],rows=out[key]
   if(s.kdb&&key==='spectrum')names=names.map(n=>n.replace('_before','_homogeneous').replace('_after','_graded'))
   if(s.kdb&&key==='depth'){
    names=['z_nm','f_cSi','n_homogeneous','k_homogeneous','n_graded','k_graded']
    rows=rows.map((r,i)=>[r[0],out.fractions[i],...r.slice(9)])
   }
   csv('Si_B_'+key,names,rows)
  }
  el('model').onclick=()=>exportModel(false)
  el('open').onclick=()=>exportModel(true)
  el('store').onclick=()=>{
   const name=`Si:B · z = ${q(b.at)} нм · ${q(s.temp)} °C`
   add({id:uid(),name,source:source(),rows:out.local,group})
   toast('Сохранено в «'+group+'»');el('store').disabled=true
  }
 }
 return {open}
}
