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

export function setupImport(origin,reset){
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
  $('ls-pump').checked=$('ls-ipd').checked=false
  const table=selected.every(r=>r.ups)
  $('ls-upsilon').value=selected.map(r=>table?r.ups[8]:0).join(' ')
  $('ls-cr').checked=table
  if(table)$('ls-rates').value=preview.temperature.map((t,i)=>[t,...selected.map(r=>r.ups[i]),...selected.map(()=>0)].join(' ')).join('\n')
  origin={source:preview.source,sha256:preview.sha256,theoretical:selected.map(r=>r.theory)}
  $('ls-atomic-source').textContent=origin.source+(table?' · Υ(Tₑ) из .scups, ширины Штарка нулевые':' · без полной таблицы Υ. Для CR введите коэффициенты вручную.')
  note.textContent='Загружено переходов · '+selected.length
  reset()
 }
 $('ls-transitions').addEventListener('input',()=>{origin=null;$('ls-atomic-source').textContent=''})
 return ()=>origin
}
