export function parseDCS(text){
 const rows=[],tables=new Map()
 for(const [index,line] of text.split(/\r?\n/).entries()){
  const data=line.split('#')[0].trim()
  if(!data)continue
  if(/^[,;]|[,;]$|[,;]\s*[,;]/.test(data))throw Error('Пустое поле в строке '+(index+1))
  const row=data.split(/[,;\s]+/).map(Number)
  const [g,k,E,a,y]=row,lineId=row.length===6?row[5]:0
  if(row.length===7&&(![2,3].includes(k)||!Number.isFinite(row[6])||!(row[6]>row[5]&&row[5]>=0)))
   throw Error('Проверьте уровни перехода в строке '+(index+1))
  if(![5,6,7].includes(row.length)||!Number.isInteger(lineId)||lineId<0||lineId>256||lineId>0&&![2,3].includes(k)||![g,k].every(x=>Number.isInteger(x)&&x>=1&&x<=4)||
    !(E>0&&E<=1e9&&a>=0&&a<=180&&y>=0&&y<=1))
   throw Error('Проверьте строку '+(index+1)+' таблицы сечений.')
  const id=[g,k,...(row.length===7?row.slice(5):[lineId])].join(':')
  if(!tables.has(id))tables.set(id,new Map())
  const table=tables.get(id)
  if(!table.has(E))table.set(E,new Map())
  if(table.get(E).has(a))throw Error('Повтор угла в строке '+(index+1))
  table.get(E).set(a,y)
  rows.push(row)
  if(rows.length>16384)throw Error('Допустимо до 16384 строк сечений.')
 }
 if(!rows.length)throw Error('Таблица сечений пуста.')
 for(const table of tables.values()){
  if(table.size<2)throw Error('Укажите минимум две энергии для каждой пары газ–канал.')
  let grid
  for(const points of table.values()){
   const angles=[...points.keys()].sort((a,b)=>a-b).join(',')
   if(!points.has(0)||!points.has(180)||grid&&angles!==grid||![...points.values()].some(y=>y>0))
    throw Error('Нужны общая сетка 0…180° и ненулевой интеграл для каждой энергии.')
   grid=angles
  }
 }
 return rows
}

if(typeof document!=='undefined')document.addEventListener('change',async event=>{
 const input=event.target
 if(input.id==='ap-partial-file'&&input.files.length){
  const status=document.getElementById('ap-partial-status')
  try{
   if(input.files[0].size>2097152)throw Error('Размер таблицы превышает 2 МиБ.')
   const lines=(await input.files[0].text()).trim().split(/\r?\n/).filter(x=>x.trim()&&!x.trim().startsWith('#'))
   const rows=lines.map(x=>x.trim().split(/[\s,;]+/).map(Number))
   if(!rows.length||rows.length>20000||rows.some(r=>r.length!==3||!r.every(Number.isFinite)))throw Error('Ожидаются три числа в строке, до 20 000 строк.')
   document.getElementById('ap-gas_partial_dcs').value=rows.map(r=>r.join(' ')).join('\n')
   status.textContent='Загружено строк — '+rows.length
  }catch(e){status.textContent=e.message}
  input.value=''
  return
 }
 if(input.id!=='ap-dcs-file'||!input.files.length)return
 const field=document.getElementById('ap-gas_dcs'),status=document.getElementById('ap-dcs-status')
 try{
  const file=input.files[0]
  if(file.size>2097152)throw Error('Размер таблицы превышает 2 МиБ.')
  const rows=parseDCS(await file.text())
  field.value=rows.map(r=>r.join(' ')).join('\n')
  status.textContent='Загружено строк — '+rows.length
  field.dispatchEvent(new Event('change',{bubbles:true}))
 }catch(e){status.textContent=e.message}
 finally{input.value=''}
})
