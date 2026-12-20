// Single-transition electron widths from STARK-B, columns 1, 5, 6 (optional), 7 and 9.
export function parseStark(text,line){
 if(!Number.isInteger(line)||line<1||line>16)throw Error('Выберите номер линии CR от 1 до 16.')
 const rows=[]
 let density,wave
 for(const [i,raw] of text.replace(/^\uFEFF/,'').split(/\r?\n/).entries()){
  const str=raw.trim()
  if(!str||str.startsWith('#'))continue
  const sep=['\t',';','|',','].find(x=>str.includes(x))
  const fields=(sep?raw.split(sep):str.split(/\s+/)).map(x=>x.trim().replace(/^"|"$/g,''))
  if(!rows.length&&/^(n\b|density|perturber|temperature)/i.test(fields[0]))continue
  const fail=()=>{throw Error('STARK-B, строка '+(i+1)+'. Проверьте формат, плотность, длину волны и ширину We.')}
  const number=x=>Number(x.replace(/[dD]/,'e'))
  const full=fields.length>=9
  if(!full&&![4,5].includes(fields.length))fail()
  const [n,l,t,w]=full?[fields[0],fields[4],fields[6],fields[8]]:fields
  const row=[line,n?number(n):density,l?number(l):wave,number(t),number(w)]
  const C=full?fields[5]:fields[4]
  if(C&&C!=='-')row.push(number(C))
  if(rows.length&&rows[0].length!==row.length)fail()
  if(!row.every(x=>Number.isFinite(x)&&x>0)||row[4]>=row[2]||
    rows.length&&(row[1]!==density||row[2]!==wave)||rows.some(r=>r[3]===row[3]))fail()
  density=row[1]
  wave=row[2]
  rows.push(row)
  if(rows.length>2048)fail()
 }
 if(!rows.length)throw Error('В файле нет строк STARK-B.')
 return rows.sort((a,b)=>a[3]-b[3])
}

if(typeof document!=='undefined')document.addEventListener('change',async event=>{
 const input=event.target
 if(input.id!=='ap-stark-file'||!input.files.length)return
 const field=document.getElementById('ap-gas_stark'),status=document.getElementById('ap-stark-status')
 const line=Number(document.getElementById('ap-stark-line').value)
 try{
  const file=input.files[0]
  if(file.size>2097152)throw Error('Размер таблицы превышает 2 МиБ.')
  const rows=parseStark(await file.text(),line)
  const old=field.value.split(/\n/).filter(r=>r.trim()&&Number(r.trim().split(/\s+/)[0])!==line)
  field.value=old.concat(rows.map(r=>r.join(' '))).join('\n')
  status.textContent='Линия '+line+' · '+rows.length+' строк · '+rows[0][3]+'–'+rows.at(-1)[3]+' К'
  field.dispatchEvent(new Event('change',{bubbles:true}))
 }catch(e){status.textContent=e.message}
 finally{input.value=''}
})
