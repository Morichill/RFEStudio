import {chart,csv,legend} from './common.js'
import {coordinate,spectralOptions,units} from './spectralUnits.js'

const format=value=>Number(value.toPrecision(7)).toString().replace('.',',')
const db=mag=>mag>0?Math.max(-160,20*Math.log10(mag)):-160
const headers={mag:['Исходный |S|','После окна |S|'],db:['Исходный, дБ','После окна, дБ'],
 re:['Исходный Re','После окна Re'],im:['Исходный Im','После окна Im'],sub:['|ΔS|']}

export function gateControls(){
 return `<label class="rf-check"><input type="checkbox" id="rg-enable"> Оставить отклик в окне времени</label>
  <fieldset id="rg-fields" hidden>
   <legend>Временное окно</legend>
   <div class="rf-window"><label>Начало, нс <input id="rg-start" type="number" step="any" min="0" value="4"></label>
    <label>Конец, нс <input id="rg-stop" type="number" step="any" min="0" value="12"></label></div>
   <label>Скос каждого края, нс <input id="rg-taper" type="number" step="any" min="0" value="1"></label>
   <p class="hint">Нулевой скос задаёт резкий край. Результат окна появится отдельным спектром выбранного канала.</p>
  </fieldset>`
}

export function gateOutput(){
 return `<p id="rg-error" class="hint" role="status" hidden></p>
 <details id="rg-result" class="rf-time" open hidden>
  <summary id="rg-title"></summary>
  <p id="rg-meta" class="hint"></p>
  <div class="row"><label>Вид <select id="rg-view"><option value="mag">Модуль</option><option value="db">Модуль, дБ</option>
    <option value="re">Действительная часть</option><option value="im">Мнимая часть</option><option value="sub">Модуль разности</option></select></label>
   <label>Ось X <select id="rg-unit">${spectralOptions('GHz')}</select></label>
   <span class="push"></span><button id="rg-csv">CSV после окна</button>
  </div>
  <div id="rg-chart"></div>
  <div id="rg-legend" class="row"></div>
  <p class="hint">Сравнение одного канала после применённых поправок портов. Импортированный спектр и вычисление добротности сохраняются отдельно.</p>
 </details>`
}

export function mountGate(root){
 const el=id=>root.querySelector('#rg-'+id)
 const enable=el('enable'),fields=el('fields'),plot=el('chart')
 let gate=null
 function clear(){
  gate=null
  plot._observer?.disconnect()
  plot.replaceChildren()
  el('result').hidden=el('error').hidden=true
 }
 function reset(){
  clear()
  enable.checked=false;fields.hidden=true
  el('start').value='4';el('stop').value='12';el('taper').value='1'
  el('unit').value='GHz';el('view').value='mag'
 }
 function draw(){
  if(!gate)return
  const view=el('view').value,unit=el('unit').value,names=headers[view],points=[]
  for(const [f,r,i,gr,gi] of gate.rows){
   const x=coordinate(f,unit)
   if(x===null)continue
   if(view==='re')points.push([x,r,gr])
   else if(view==='im')points.push([x,i,gi])
   else if(view==='sub')points.push([x,Math.hypot(gr-r,gi-i)])
   else{
    const a=Math.hypot(r,i),b=Math.hypot(gr,gi)
    points.push(view==='db'?[x,db(a),db(b)]:[x,a,b])
   }
  }
  if(unit==='nm'||unit==='um')points.reverse()
  el('legend').textContent=''
  chart(plot,points,names,false,r=>{
   el('legend').innerHTML='<b>'+format(r[0])+' '+units[unit]+'</b>'+legend(names,r.slice(1).map(format))
  },units[unit],{dashed:[1]})
 }
 enable.onchange=()=>{fields.hidden=!enable.checked}
 el('view').onchange=el('unit').onchange=draw
 el('csv').onclick=()=>{if(gate)csv('rf-'+gate.channel+'-gate',gate.columns,gate.rows)}
 return {
  clear,reset,
  read:()=>enable.checked?{start_ns:el('start').valueAsNumber,stop_ns:el('stop').valueAsNumber,
   taper_ns:el('taper').valueAsNumber}:undefined,
  busy:flag=>{enable.disabled=fields.disabled=flag},
  show:result=>{
   clear()
   if(result.gate_error){
    el('error').textContent=result.gate_error
    el('error').hidden=false
   }
   gate=result.time_gate
   if(!gate)return
   el('result').hidden=false
   el('result').open=true
   el('title').textContent=gate.channel+' · после временного окна'
   el('meta').textContent='От '+format(gate.start_ns)+' до '+format(gate.stop_ns)+' нс · '+
    (gate.taper_ns?'скос '+format(gate.taper_ns)+' нс':'резкий край')+' · '+gate.samples+' отсчётов'
   draw()
  }
 }
}
