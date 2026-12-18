import {$,api,esc} from './common.js'

export function importer(angular){
 return `<details><summary>Загрузить переходы NIST ASD / CHIANTI</summary>
 <p>Один спектр NIST Lines (CSV или TSV) либо пара .elvlc и .wgfa одного иона CHIANTI. Можно добавить .scups с электронными Υ. До 16 МиБ. Файлы читаются локально.</p>
 <div class="pair"><label>Заряд иона<select id="ls-import-z"><option>0</option><option>1</option><option>2</option><option>3</option></select></label>
 <label>Исходная ширина, нм<input id="ls-import-w" type="number" step="any" value="0.08"></label></div>
 <input id="ls-atomic-files" type="file" multiple accept=".csv,.tsv,.txt,.elvlc,.wgfa,.scups">
 <button id="ls-atomic-read" type="button">Прочитать файлы</button>
 <p id="ls-import-note" role="status"></p>
 <div id="ls-import-pick" hidden>
 <label>Выберите до четырёх переходов с помощью Ctrl или Shift
 <select id="ls-import-lines" size="6" multiple style="height:auto;max-width:100%"></select></label>
 <small>Включите путь к уровню 0. Звёздочкой отмечены теоретические значения. При замене сбрасываются старые сечения, коэффициенты и накачка. Пороги, массу атома и фон проверьте отдельно.</small>
 <button id="ls-atomic-apply" type="button">Заменить переходы выбранными</button></div></details>
 <small id="ls-atomic-source">${esc(angular?.origin?.source||'')}</small>`
}

export function setupImport(origin,reset,onApply){
 let preview
 const note=$('ls-import-note'),pick=$('ls-import-pick'),list=$('ls-import-lines')
 function clear(){pick.hidden=true;preview=null;note.textContent=''}
 $('ls-atomic-files').onchange=$('ls-import-z').onchange=clear
 $('ls-atomic-read').onclick=async()=>{
  clear()
  const files=[...$('ls-atomic-files').files], charge=Number($('ls-import-z').value)
  if(!files.length||files.length>3||files.reduce((sum,f)=>sum+f.size,0)>16*2**20){
   note.textContent='Выберите от 1 до 3 файлов общим размером до 16 МиБ.'
   return
  }
  try{
   note.textContent='Читаю таблицы…'
   const data=await Promise.all(files.map(async file=>({name:file.name,text:await file.text()})))
   const result=await api('atomic-import',{charge,files:data})
   if(!note.isConnected||charge!==Number($('ls-import-z').value)||files.some((f,i)=>f!==$('ls-atomic-files').files[i]))return
   preview=result
   list.replaceChildren(...result.rows.map(({row,ups,theory},i)=>{
    const [lo,hi,,,a]=row
    return new Option((1e7/(hi-lo)).toFixed(6)+' нм · '+lo+' → '+hi+' см⁻¹ · A '+a+(ups?' · Υ':'')+(theory?' *':''),i)
   }))
   pick.hidden=false
   note.textContent=result.source+' · доступно '+result.rows.length+', пропущено '+result.skipped
  }catch(e){note.textContent=e.message}
 }
 $('ls-atomic-apply').onclick=()=>{
  if(!preview)return
  const w=Number($('ls-import-w').value), selected=[...list.selectedOptions].map(o=>preview.rows[o.value])
  if(!selected.length||selected.length>4||selected.some(({row})=>!(w>=1e-5&&w<=1e7/(row[1]-row[0])/64))){
   note.textContent='Выберите 1–4 перехода и ширину от 0,00001 нм до λ/64.'
   return
  }
  const levels=new Set([0]), pairs=new Set()
  for(const {row} of selected)pairs.add(row[0]+'-'+row[1])
  for(const _ of selected)for(const {row} of selected)if(levels.has(row[0]))levels.add(row[1])
  if(pairs.size!==selected.length||selected.some(({row})=>!levels.has(row[0]))){
   note.textContent='Нужны разные переходы с цепочкой к основному уровню 0.'
   return
  }
  $('ls-transitions').value=selected.map(({row})=>[...row,w].join(' ')).join('\n')
  for(const id of ['excited','capture','photo','rates'])$('ls-'+id).value=''
  $('ls-pump').checked=false
  $('ls-ipd').value=''
  const table=selected.every(r=>r.ups)
  $('ls-upsilon').value=selected.map(r=>table?r.ups[8]:0).join(' ')
  $('ls-cr').checked=table
  if(table)$('ls-rates').value=preview.temperature.map((t,i)=>[t,...selected.map(r=>r.ups[i]),...selected.map(()=>0)].join(' ')).join('\n')
  origin={source:preview.source,sha256:preview.sha256,theoretical:selected.map(r=>r.theory)}
  $('ls-atomic-source').textContent=origin.source+(table?' · Υ(Tₑ) из .scups, ширины Штарка нулевые':' · без полной таблицы Υ. Для CR введите коэффициенты вручную.')
  onApply()
  note.textContent='Загружено переходов · '+selected.length
  reset()
 }
 $('ls-transitions').addEventListener('input',()=>{origin=null;$('ls-atomic-source').textContent=''})
 return ()=>origin
}

export function denseInputs(a,val){
 const d=a?.dense, model=d?.screen||(a?.ipd?'debye':'')
 return `<label>Понижение порогов ионизации
 <select id="ls-ipd">${[['','Отключено'],['debye','Дебай · электроны'],['sp','Стюарт — Пайетт'],['ek','Эккер — Крёлль · две ветви'],['mek','Модифицированная ЭК · плотная ветвь']].map(([v,title])=>`<option value="${v}" ${v===model?'selected':''}>${title}</option>`).join('')}</select></label>
 <div id="ls-zbox">${val('nuclear','Порядковый номер элемента для ЭК',d?.nuclear??d?.adas?.Z??14,1,118,1)}</div>
 <label class="ls-effect"><input type="checkbox" id="ls-fermi" ${d?.fermi?'checked':''}>Тепловая энергия электронов Ферми — Дирака</label>
 <label class="ls-effect"><input type="checkbox" id="ls-cold" ${d?.cold?'checked':''}>Холодное давление и энергия вырождения</label>
 <label class="ls-effect"><input type="checkbox" id="ls-pauli" ${d?.pauli?'checked':''}>Блокировка Паули для свободных электронов</label>
 <small>Оба режима используют тепловую модель Ферми — Дирака. Давление влияет на расширение газа и нагрузку на мишень.</small>
 ${val('gaunt','Тормозное излучение · фактор Гаунта, 0 отключает',d?.gaunt??0,0,10)}
 <label class="ls-effect"><input type="checkbox" id="ls-fb" ${d?.free_bound?'checked':''}>Распределить энергию RR по свободно-связанному континууму</label>
 <label>Каскады · заряд продукта, уровень в см⁻¹, доли RR и DR, λ и ширина сателлита в нм
 <textarea id="ls-branches" rows="2" placeholder="0 50566.414 0.4 0.6 450 0.06">${esc((d?.branches||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <small>Каждая строка с DR занимает одно из четырёх мест для линий. При нулевой доле DR укажите два нуля в конце строки.</small>
 <button id="ls-dense-demo" type="button">Пример Si I · плотная плазма и сателлит</button>
 <small>Ветвление, сателлит и фактор Гаунта в примере условные.</small>
 <label>Автоионизация · q, уровень резонанса, gₐ, уровень родителя, gₚ, Aₐ, конечный уровень, Aᵣ, ширина, Υ
 <textarea id="ls-auto" rows="3" placeholder="0 72000 4 0 2 8e10 50566.414 2e10 0.06 0.001">${esc((d?.auto||[]).map(r=>r.join(' ')).join('\n'))}</textarea></label>
 <small>Уровни в см⁻¹ от основных состояний своих зарядов, A в с⁻¹, ширина в нм. Υ необязательна. Для явного захвата отключите ACD, очистите ветви каскадов и задайте нулевые DR. Каждая излучательная ветвь занимает одно из четырёх мест. Подробнее в библиотеке моделей.</small>
 <button type="button" id="ls-quantum-demo">Пример Si I · автоионизация и вырождение</button>
 <small>Условный резонанс. Пример заменяет таблицу RR/DR, ветви каскадов и резонансы. Нужен переход Si I с уровнем 50566,414 см⁻¹.</small>
 <details><summary>Суммарная рекомбинация ADAS</summary>
 <p>Выберите локальный файл acdNN_элемент.dat без разделения по метастабильным состояниям. Проверьте элемент, массу и пороги вручную. ACD заменяет RR и DR с локальным возвратом энергии. Таблица сохраняется в проекте. Соблюдайте условия поставщика данных.</p>
 <input type="file" id="ls-acd-file" accept=".dat">
 <button id="ls-acd-read" type="button">Прочитать ADF11</button>
 <p id="ls-acd-note" role="status"></p>
 <button type="button" id="ls-acd-apply" hidden>Использовать ACD вместо RR, DR и каскадов</button>
 </details><small id="ls-acd-active"></small>
 <button type="button" id="ls-acd-clear" hidden>Отключить ACD</button>`
}

export function setupDense(saved,reset){
 let active=saved?.adas, pending
 const file=$('ls-acd-file'),note=$('ls-acd-note'),apply=$('ls-acd-apply')
 function invalidate(){pending=null;apply.hidden=true;note.textContent=''}
 function info(d){
  const range=x=>x[0]+'…'+x.at(-1)
  return d.source+' · Z = '+d.Z+' · '+d.density.length+' × '+d.temperature.length+' · lg(nₑ, см⁻³) '+range(d.density)+' · lg(Tₑ, эВ) '+range(d.temperature)
 }
 function showNuclear(){
  $('ls-zbox').hidden=$('ls-nuclear').disabled=$('ls-ipd').value!=='ek'
 }
 $('ls-ipd').onchange=showNuclear
 function refresh(){
  showNuclear()
  $('ls-acd-active').textContent=active?'ACD · '+info(active):''
  $('ls-acd-clear').hidden=!active
  for(const id of ['capture','fb','branches','dense-demo','continuum-demo','auto','quantum-demo'])$('ls-'+id).disabled=!!active
 }
 function clear(){active=null;invalidate();refresh();reset()}
 file.onchange=invalidate
 $('ls-acd-read').onclick=async()=>{
  invalidate()
  const f=file.files[0]
  if(!f||f.size>16*2**20||!f.name.toLowerCase().endsWith('.dat')){
   note.textContent='Выберите .dat до 16 МиБ.'
   return
  }
  try{
   note.textContent='Читаю ADF11…'
   const data=await api('atomic-import',{charge:0,files:[{name:f.name,text:await f.text()}]})
   if(!note.isConnected||file.files[0]!==f)return
   pending=data.adas
   note.textContent=info(pending)
   apply.hidden=false
  }catch(e){note.textContent=e.message}
 }
 apply.onclick=()=>{
  if(!pending)return
  active=pending
  $('ls-nuclear').value=active.Z
  invalidate();refresh();reset()
 }
 $('ls-acd-clear').onclick=clear
 function changeIon(){
  $('ls-auto').value=''
  $('ls-branches').value=''
  $('ls-fb').checked=false
  clear()
 }
 $('ls-dense-demo').onclick=()=>{
  $('ls-continuum-demo').click()
  $('ls-ipd').value='sp'
  showNuclear()
  $('ls-fermi').checked=$('ls-fb').checked=true
  $('ls-gaunt').value='1.2'
  if(!$('ls-branches').value.trim())$('ls-branches').value='0 50566.414 0.4 0.6 450 0.06'
  reset()
 }
 function thermal(){
  const needed=$('ls-cold').checked||$('ls-pauli').checked
  if(needed)$('ls-fermi').checked=true
  $('ls-fermi').disabled=needed
 }
 $('ls-cold').onchange=$('ls-pauli').onchange=thermal
 thermal()
 $('ls-quantum-demo').onclick=()=>{
  $('ls-dense-demo').click()
  $('ls-capture').value='100 3e-18 6e-18 9e-18 0 0 0\n10000 3e-19 6e-19 9e-19 0 0 0\n1000000 3e-20 6e-20 9e-20 0 0 0'
  $('ls-branches').value=''
  $('ls-cold').checked=$('ls-pauli').checked=true
  $('ls-auto').value='0 72000 4 0 2 8e10 50566.414 2e10 0.06 0.001'
  thermal()
  reset()
 }
 refresh()
 function read(a){
  const d={}, model=$('ls-ipd').value
  if(model==='debye')a.ipd=true
  else if(model)d.screen=model
  if(model==='ek')d.nuclear=$('ls-nuclear').valueAsNumber
  if($('ls-fermi').checked)d.fermi=true
  if($('ls-gaunt').valueAsNumber)d.gaunt=$('ls-gaunt').valueAsNumber
  if($('ls-cold').checked)d.cold=true
  if($('ls-pauli').checked)d.pauli=true
  if(active){
   delete a.capture
   d.adas=active
  }else{
   if($('ls-fb').checked)d.free_bound=true
   const auto=$('ls-auto').value.trim()
   if(auto)d.auto=auto.split(/\r?\n/).filter(r=>r.trim()).map(r=>r.trim().split(/\s+/).map(Number))
   const text=$('ls-branches').value.trim()
   if(text)d.branches=text.split(/\r?\n/).filter(r=>r.trim()).map(r=>r.trim().split(/\s+/).map(Number))
  }
  if(Object.keys(d).length)a.dense=d
 }
 return {read,changeIon}
}
