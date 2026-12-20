import {$,api} from './common.js'

const channels=[
 ['elastic','Упругое рассеяние','ELASTIC'],
 ['excitation','Возбуждение','EXCITATION'],
 ['impact','Ионизация нейтрала','IONIZATION'],
 ['stage1','Ионизация +1 → +2','IONIZATION'],
 ['stage2','Ионизация +2 → +3','IONIZATION'],
 ['stage3','Ионизация +3 → +4','IONIZATION']
]

export const lxControls=`<details id="lx-import"><summary>Сечения LXCat · BOLSIG+ TXT</summary>
 <p>Выберите текстовый экспорт до 8 МиБ. Укажите процесс и мишень для каждого канала. Таблица заменяет постоянное сечение. Вне диапазона энергии оно равно нулю. Для ионов задайте максимальный заряд.</p>
 <input type="file" id="lx-file" accept=".txt,.dat,text/plain">
 <p role="status" id="lx-status"></p><div id="lx-list"></div>
 <button type="button" id="lx-clear">Удалить все таблицы</button></details>`

export function setupLX(saved,reset){
 const file=$('lx-file'),list=$('lx-list'),note=$('lx-status')
 if(!file)return
 let rows=[],active={...saved}
 function describe(r){
  return r.target+' · '+r.data.length+' точек · '+r.data[0][0]+'–'+r.data.at(-1)[0]+' эВ · порог '+r.threshold+' эВ · '+r.source
 }
 function redraw(){
  list.replaceChildren()
  for(const [key,title,kind] of channels){
   const label=document.createElement('label'),sel=document.createElement('select')
   label.textContent=title
   sel.id='lx-'+key
   sel.add(new Option('Без таблицы',''))
   const current=active[key]
   if(current&&!rows.includes(current))sel.add(new Option(describe(current),'saved',true,true))
   rows.forEach((r,i)=>{
    if(r.kind===kind)sel.add(new Option(describe(r),String(i),r===current,r===current))
   })
   sel.onchange=()=>{
    if(sel.value==='saved')active[key]=current
    else if(sel.value==='')delete active[key]
    else active[key]=rows[Number(sel.value)]
    if(active[key])note.textContent=describe(active[key])+' '+active[key].notes
    else note.textContent=title+' · таблица отключена'
    reset()
   }
   label.append(sel);list.append(label)
  }
 }
 list.selectedTables=()=>({...active})
 file.onchange=async()=>{
  const f=file.files[0]
  if(!f)return
  rows=[];redraw()
  if(f.size>8*2**20){note.textContent='Размер файла больше 8 МиБ.';return}
  try{
   note.textContent='Читаю сечения…'
   const result=await api('lxcat-import',{name:f.name,text:await f.text()})
   if(!file.isConnected||file.files[0]!==f)return
   rows=result.rows
   note.textContent='Доступно процессов '+rows.length+'. Выберите таблицы ниже.'+(result.skipped.length?' Пропущены '+result.skipped.join(', '):'')
   redraw()
  }catch(e){note.textContent=e.message}
 }
 $('lx-clear').onclick=()=>{file.value='';active={};rows=[];note.textContent='Таблицы удалены.';redraw();reset()}
 redraw()
}
