import {chart,csv,legend} from './common.js'
import {c0} from './spectralUnits.js'
import {gateControls} from './rfGate.js'

const fmt=x=>Number(x.toPrecision(7)).toString().replace('.',',')
const ns=x=>fmt(x*1e9)+' нс'

export function timeControls(){
 return `<details id="rf-time" class="rf-time">
  <summary>Отражения во времени</summary>
  <label>Канал<select id="rt-channel"><option value="">Не вычислять</option>
   <option>S11</option><option>S21</option><option>S12</option><option>S22</option></select></label>
  <div id="rt-fields" hidden>
   <label>Окно<select id="rt-window"><option value="hann">Ханна</option><option value="rect">Прямоугольное</option></select></label>
   <label>Дополнение нулями<select id="rt-padding"><option value="1">Без дополнения</option><option value="2">×2</option><option value="4">×4</option></select></label>
   <p class="hint">Нужен постоянный шаг частоты. Дополнение нулями уменьшает шаг отсчётов по времени. Разрешение задают полоса и окно.</p>
   ${gateControls()}
  </div>
 </details>`
}

export function timeOutput(){
 return `<p id="rt-error" class="hint" role="status" hidden></p>
 <details id="rt-result" class="rf-time" open hidden>
  <summary id="rt-title"></summary>
  <p class="hint" id="rt-meta"></p>
  <div class="row"><label>Отклик <select id="rt-view">
    <option value="magnitude">Модуль</option><option value="complex">Re, Im</option>
    <option value="db">Модуль, дБ</option></select></label>
   <label title="Доля скорости света в вакууме">v/c <input type="number" id="rt-speed" value="1" min="0" max="1" step="any"></label>
   <button id="rt-peak">К максимуму</button>
   <button id="rt-csv">CSV отклика</button>
  </div>
  <div id="rt-chart"></div>
  <div class="row" id="rt-legend"></div>
  <p class="hint" id="rt-range"></p>
 </details>`
}

export function mountTime(root){
 const el=id=>root.querySelector('#rt-'+id)
 const details=root.querySelector('#rf-time'),channel=el('channel')
 const plot=el('chart')
 let data=null,index=0
 function fields(){
  el('fields').hidden=!channel.value
 }
 function clear(){
  data=null
  plot._observer?.disconnect()
  plot.replaceChildren()
  el('result').hidden=el('error').hidden=true
 }
 function reset(demo=false){
  clear()
  details.open=demo
  channel.value=demo?'S11':''
  el('window').value=demo?'rect':'hann'
  el('padding').value='1'
  el('view').value='magnitude'
  el('speed').value='1'
  fields()
 }
 function draw(){
  if(!data)return
  const view=el('view').value,velocity=el('speed').valueAsNumber
  const reflected=['S11','S22'].includes(data.channel)
  const names=view==='complex'?['Re','Im']:[view==='db'?'|h|, дБ':'|h|']
  const rows=data.rows.map(([t,x,y,m])=>view==='complex'?[t*1e9,x,y]:
   [t*1e9,view==='db'?(m>0?Math.max(-160,20*Math.log10(m)):-160):m])
  const read=r=>{
   el('legend').innerHTML='<b>'+fmt(r[0])+' нс</b>'+legend(names,r.slice(1).map(fmt))
   const distance=velocity>0&&velocity<=1?
    (reflected?'До отражателя при двойном ходе ≈ ':'Путь при однократном ходе ≈ ')+
    fmt(r[0]*1e-9*velocity*c0/(reflected?2:1))+' м.':'Укажите скорость от 0 до 1 включительно, исключая ноль.'
   el('range').textContent=distance+' Оценка для недиспергирующего тракта в пределах одного периода.'+
    (view==='db'?' Нижняя граница графика −160 дБ.':'')
  }
  chart(plot,rows,names,false,read,'нс',{index,select:i=>{index=i;draw()}})
 }
 function show(result){
  clear()
  if(result.time_error){
   el('error').textContent=result.time_error
   el('error').hidden=false
  }
  data=result.time_domain
  if(!data)return
  const {channel,window,dt_s,period_s,first_null_s,peak_time_s,peak_magnitude,nfft}=data
  el('result').hidden=false
  el('result').open=true
  el('title').textContent=channel+' · полосный отклик · '+(peak_time_s==null?'нулевой сигнал':
   'максимум '+fmt(peak_magnitude)+' при '+ns(peak_time_s))
  el('meta').textContent=['БПФ на CPU',window==='hann'?'Окно Ханна':'Прямоугольное окно',
   nfft+' отсчётов','шаг '+ns(dt_s),'период '+ns(period_s),'первый ноль '+ns(first_null_s)].join(' · ')
  el('peak').disabled=peak_time_s==null
  index=peak_time_s==null?0:Math.round(peak_time_s/dt_s)
  draw()
 }
 el('peak').onclick=()=>{index=Math.round(data.peak_time_s/data.dt_s);draw()}
 el('csv').onclick=()=>{if(data)csv('rf-'+data.channel+'-time',data.columns,data.rows)}
 channel.onchange=fields
 el('view').onchange=el('speed').onchange=draw
 return {
  clear,reset,show,
  read:()=>channel.value?{channel:channel.value,window:el('window').value,padding:+el('padding').value}:undefined,
  busy:flag=>{for(const name of ['channel','window','padding'])el(name).disabled=flag}
 }
}
