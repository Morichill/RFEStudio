import {seriesSummary} from './pulsefilm.js'
import {advanced,toggleAdvanced,readAdvanced,summary,charts,maps} from './nanoflow.js'
import {$,chart,csv,legend,esc} from './common.js'

const groups={
 acoustic:['Фотоакустика · прямой сигнал',[
  ['gamma','Параметр Грюнайзена',.2,0,10],['sound','Звук в образце, м/с',5000,100,30000],
  ['receiver','Импеданс образца, МРэйл',12,.01,200],['medium','Импеданс среды, МРэйл',1.5,.01,200],
  ['speed','Звук в среде, м/с',1500,100,30000],['range_mm','До приёмника, мм',1,0,1000]
 ],'Плоская волна в однородном образце. Для количественной оценки используйте слабый импульс без плавления.'],
 aerosol:['Конденсация, осаждение и оптика покрытия',[
  ['height_um','Начальная высота, мкм',100,.01,1e6],['span_ns','Время роста, нс',500,.01,1e8],
  ['cooling_ns','Время охлаждения, нс',100,.01,1e8],['expansion','Расширение, м/с',100,0,1e5],
  ['sigma','Поверхностная энергия, Дж/м²',.5,.001,10],['sticking','Коэффициент прилипания',.5,0,1],
  ['deposit','Скорость осаждения, м/с',20,0,1e5],['fill','Доля металла в покрытии',.15,.001,.3],
  ['substrate','n подложки',1.5,1,5],['eps','Фон ε∞',5,1,50],['plasma','Энергия плазмона ℏωₚ, эВ',9,.1,50],
  ['damping','Затухание ℏγ, эВ',.08,.001,5],['surface','Поверхностное рассеяние A·vF, м/с',1e6,0,5e6]
 ],'Собирается только пар, покинувший сетку. Температура кипения, плотность и теплота испарения взяты из верхнего слоя. Параметры по умолчанию учебные.']
}

export function inputs(cfg,val,layers){
 return Object.entries(groups).map(([key,[label,rows,hint]])=>{
  const saved=cfg[key]
  return `<label class="ls-effect"><input type="checkbox" id="ap-${key}" ${saved?'checked':''}>${label}</label>
   <fieldset id="ap-${key}-fields"><p>${hint}</p><div class="ls-params">
   ${rows.map(([name,title,x,min,max])=>val(key+'-'+name,title,saved?.[name]??x,min,max)).join('')}
   ${key==='aerosol'?`<label>Шагов роста<select id="ls-aerosol-steps">${[256,512,1024].map(n=>`<option ${n===(saved?.steps??512)?'selected':''}>${n}</option>`).join('')}</select></label>`:''}
   </div></fieldset>`
 }).join('')+advanced(cfg,val,layers)
}

export function toggle(){
 toggleAdvanced()
 for(const key in groups){
  const el=$('ap-'+key+'-fields')
  el.hidden=el.disabled=!$('ap-'+key).checked
 }
}

export function readAfter(cfg,read){
 for(const [key,[,rows]] of Object.entries(groups)){
  if(!$('ap-'+key).checked)continue
  cfg[key]=Object.fromEntries(rows.map(([name])=>[name,read(key+'-'+name)]))
  if(key==='aerosol')cfg[key].steps=Number($('ls-aerosol-steps').value)
 }
 readAdvanced(cfg,read)
}

function plots(data){
 const {acoustic:a,aerosol:p}=data
 const list=[]
 if(a)list.push(['Давление','нс',['Па'],'wave',['time_ns','pressure_Pa'],a.wave],
  ['Спектр · мощность относительно нулевой частоты','МГц',['S/S₀'],'spectrum',['MHz','relative_power'],a.spectrum])
 if(p){
  list.push(['Вышедший пар · баланс вещества','нс',['Пар, пг','Взвесь, пг','Осадок, пг'],'history',
   ['time_ns','T_K','vapor_pg','suspended_pg','deposit_pg'],p.history,[0,2,3,4]],
   ['Вышедший пар · оптика покрытия','нм',['R','T','A'],'optics',['lambda_nm','R','T','A','n','k'],p.optics,[0,1,2,3]],
   ['Вышедший пар · n и k','нм',['n','k'],'optics',['lambda_nm','R','T','A','n','k'],p.optics,[0,4,5]])
  if(p.histogram.length)list.push(['Вышедший пар · число частиц по диаметрам','нм',['Частиц/м² в интервале'],'sizes',
    ['diameter_nm','count_m2','volume_fraction'],p.histogram,[0,1]])
 }
 return list.concat(charts(data))
}

export function panel(data,cards){
 const {acoustic:a,aerosol:p}=data
 if(!a&&!p)return ''
 return `${seriesSummary(data)}<h3>После импульса</h3>
 ${a?cards([['Давление',a.peak_Pa,'Па'],['Тепловой источник',a.heat_J_m2,'Дж/м²'],
  ...(a.peak_ns==null?[]:[['Время максимума',a.peak_ns,'нс']]),...(a.cutoff_MHz==null?[]:[['Спад на 3 дБ',a.cutoff_MHz,'МГц']])]):''}
 ${p?'<h3>Осадок из вышедшего пара</h3>':''}
 ${p?cards([['Осадок',p.deposited_pg,'пг'],['Толщина',p.thickness_nm,'нм'],['Частиц на м²',p.count_m2,''],['Теплота конденсации',p.latent_J*1e9,'нДж']]):''}
 ${p?`<p>Относительная невязка массы ${p.mass_error.toExponential(2)} · шагов с ограничением роста ${p.limited}</p>`:''}
 ${summary(data,cards)}
 <div class="row"><select id="ap-plot" aria-label="Результат после импульса">${plots(data).map(([label])=>'<option>'+esc(label)+'</option>').join('')}</select>
 <button type="button" id="ap-export">CSV</button></div><div id="ap-chart" style="height:250px"></div><p id="ap-labels"></p>`
}

export function draw(data){
 const menu=$('ap-plot')
 if(!menu)return
 maps(data)
 const list=plots(data)
 if(data.series)menu.selectedIndex=list.findIndex(row=>row[3]==='film'||row[3]==='burst')
 menu.onchange=()=>{
  const [,unit,labels,name,header,rows,indices]=list[menu.selectedIndex]
  chart($('ap-chart'),indices?rows.map(r=>indices.map(i=>r[i])):rows,labels,false,null,unit)
  $('ap-labels').innerHTML=legend(labels)
  $('ap-export').onclick=()=>csv('afterpulse-'+name,header,rows)
 }
 menu.onchange()
}
