import {download} from './common.js'

// Use the shortest decimal that round-trips the binary64 value. RI avoids a
// second conversion through wrapped phase, including at a transmission zero.
const tabulate=values=>values.map(value=>{
 if(!Number.isFinite(value))throw Error('Для экспорта нужны конечные значения параметров.')
 return Object.is(value,-0)?'-0':String(value)
}).join(' ')

function suffix(result){
 return result.z0_ohm[0]===result.z0_ohm.at(-1)?'.s'+result.ports+'p':'.ts'
}

export function serializeTouchstone(result){
 const {ports,z0_ohm:z,columns,rows,calibration}=result
 if(![1,2].includes(ports)||z.length!==ports||z.some(v=>!Number.isFinite(v)||v<=0)||
    !rows.length||rows.length>100000)throw Error('Проверьте число портов, частоты и сопротивления.')
 const ext=suffix(result)
 const names=ports===1?['S11']:['S11','S21','S12','S22']
 const indices=['frequency_Hz',...names.flatMap(k=>[k+'_re',k+'_im'])].map(k=>columns.indexOf(k))
 if(indices.includes(-1))throw Error('Для экспорта нужны все компоненты матрицы S.')
 const lines=['! RFE Studio | power waves | real references in ohms']
 if(calibration){
  lines.push('! Original reference Ohm '+tabulate(calibration.original_z0_ohm),
             '! Applied matched line removal ns '+tabulate(calibration.delay_ns))
 }
 if(ext==='.ts')lines.push('[Version] 2.0')
 lines.push('# Hz S RI R '+z[0])
 if(ext==='.ts'){
  lines.push('[Number of Ports] 2','[Two-Port Data Order] 21_12',
             '[Number of Frequencies] '+rows.length,'[Reference] '+tabulate(z),
             '[Matrix Format] Full','[Network Data]')
 }
 let previous=-1
 for(const row of rows){
  const f=row[indices[0]]
  if(f<0||f<=previous)throw Error('Частоты должны возрастать и быть неотрицательными.')
  previous=f
  lines.push(tabulate(indices.map(i=>row[i])))
 }
 if(ext==='.ts')lines.push('[End]')
 lines.push('')
 const text=lines.join('\n')
 if(text.length>24*2**20)throw Error('Для повторного импорта требуется не более 24 МиБ.')
 return {name:'rf-spectrum'+ext,text}
}

export function calibrationControls(){
 const fields=number=>`<div id="rf-port-${number}" role="group" aria-label="Порт ${number}">
  <b>Порт ${number}</b>
  <label>τ${number===1?'₁':'₂'}, нс<input id="rf-tau${number}" type="number" step="any" value="0" required aria-label="Задержка порта ${number}, нс"></label>
  <label>Z₀, Ом<input id="rf-zref${number}" type="number" min="0" step="any" placeholder="Из файла" aria-label="Новое Z₀ порта ${number}, Ом"></label>
 </div>`
 return `<details id="rf-ports">
  <summary id="rf-ports-label">Плоскости портов и Z₀ <span id="rf-ports-active" hidden>Включено</span></summary>
  <label class="rf-check"><input id="rf-ports-enable" type="checkbox"> Применить при расчёте</label>
  <fieldset id="rf-ports-fields" aria-labelledby="rf-ports-label" disabled>${fields(1)}${fields(2)}</fieldset>
  <p class="hint">Положительная τ убирает одностороннюю задержку согласованной линии без потерь. Отрицательная добавляет её.</p>
  <p class="hint">Пустое Z₀ оставляет сопротивление файла. В подгонке Q учитывайте только оставшуюся задержку.</p>
 </details>`
}

export function calibrationOutput(){
 return `<div class="row" id="rf-ports-output">
  <button id="rf-ports-save" disabled>Touchstone</button>
  <span id="rf-ports-note" class="hint"></span>
  <span id="rf-ports-status" class="hint" role="status"></span>
 </div>`
}

export function mountCalibration(root){
 const el=id=>root.querySelector('#rf-'+id)
 const enabled=el('ports-enable'),fields=el('ports-fields'),save=el('ports-save'),status=el('ports-status')
 let ports=2,working=false
 function update(){
  enabled.disabled=working
  el('ports-active').hidden=!enabled.checked
  fields.disabled=working||!enabled.checked
  el('port-2').hidden=ports===1
  save.disabled=working||!save.onclick
 }
 function reset(filename=''){
  ports=/\.s1p$/i.test(filename)?1:2
  enabled.checked=el('ports').open=false
  for(const n of [1,2]){
   el('tau'+n).value=0
   el('zref'+n).value=''
  }
  el('ports-note').textContent=status.textContent=''
  save.onclick=null
  save.textContent='Touchstone'
  update()
 }
 function read(){
  if(!enabled.checked)return
  const delay_ns=[],z0_ohm=[]
  for(let n=1;n<=ports;n++){
   const delay=el('tau'+n).valueAsNumber,impedance=el('zref'+n)
   if(!Number.isFinite(delay))throw Error('Укажите задержку порта '+n+' в нс.')
   const z=impedance.value===''&&!impedance.validity.badInput?null:impedance.valueAsNumber
   if(z!==null&&(!Number.isFinite(z)||z<=0))throw Error('Укажите положительное Z₀ порта '+n+' или оставьте поле пустым.')
   delay_ns.push(delay)
   z0_ohm.push(z)
  }
  return {delay_ns,z0_ohm}
 }
 function show(result){
  ports=result.ports
  const c=result.calibration
  status.textContent=''
  el('ports-note').textContent=c?
   'τ '+c.delay_ns.join(' / ')+' нс · Z₀ '+c.original_z0_ohm.join(' / ')+' → '+c.z0_ohm.join(' / ')+' Ом':
   'Исходные плоскости и Z₀'
  save.textContent='Touchstone '+suffix(result)
  save.onclick=()=>{
   try{
    const {name,text}=serializeTouchstone(result)
    download(name,text,'text/plain;charset=us-ascii')
   }catch(error){status.textContent=error.message}
  }
  update()
 }
 el('ports').oninput=()=>{
  if(save.onclick)status.textContent='Настройки изменились. График и экспорт относятся к последнему расчёту.'
  update()
 }
 enabled.onchange=update
 reset()
 return {read,show,reset,busy(value){working=value;update()}}
}
