import {$,esc,num,chart,legend,csv,table} from './common.js'
import {fieldSummary,renderFields} from './deposition.js'

const fmt=v=>Math.abs(v)>0&&(Math.abs(v)<.001||Math.abs(v)>=1e5)?v.toExponential(3):num(v,4)
const fields=[
 ['rho','Плотность, кг/м³',2000,1,1e6],['cp','Теплоёмкость, Дж/(кг·К)',1000,1,1e7],
 ['ks','κ твёрдой фазы, Вт/(м·К)',6,0,1e6],['kl','κ расплава, Вт/(м·К)',4,0,1e6],
 ['tm','Плавление, К',1200,.01,1e5],['tb','Кипение, К',2400,.01,1e6],
 ['fusion','Теплота плавления, Дж/кг',4e5,1,1e10],['vapor','Теплота испарения, Дж/кг',3e6,1,1e11],
 ['crystal_ns','Время кристаллизации, нс',5,1e-6,1e12],
 ['beta','Двухфотонное β, м/Вт',1e-8,0,1],['sigma','Сечение носителей, м²',1e-22,0,1e-8],
 ['isat','Насыщение, Вт/м² · 0 выкл.',1e14,0,1e35],['carrier_ns','Жизнь носителей, нс',1,1e-6,1e12],
 ['stored','Доля энергии пар, 0–1',.25,0,1],['dn','dn/dT, К⁻¹',1e-4,-1,1],['dk','dk/dT, К⁻¹',1e-5,-1,1]
]
export function processingInputs(layers,saved,wavelength,val){
 return `<fieldset id="ls-material">
 <p>Одна экспозиция, независимые кольца. На входе отражение по Френелю, внутри прямой проход без интерференции. Плотность и теплоёмкость задаются здесь. Энергия и время остывания берутся из вкладки «Лазер».</p>
 <div class="row"><button type="button" id="ls-synthetic">Заполнить пустые поля</button>
 <small>Тестовые числа без привязки к веществу</small></div>
 ${val('shield','Граница применимости по интенсивности, Вт/м² · 0 без проверки',saved.shield??0,0,1e35)}
 ${layers.map((l,i)=>{
  const old=saved.process?.[i]
  const v=old?.name===l.name&&old.material===JSON.stringify(l.mat)&&saved.wavelength===wavelength?old:{}
  return `<h3>${i+1}. ${esc(l.name)}</h3>
   <div class="ls-params">${fields.map(([key,label,,lo,hi])=>val('p-'+key+i,label,v[key]??'',lo,hi)).join('')}</div>
   <label>Таблица вместо производных · λ (нм), T (К), n, k через пробел
   <textarea rows="2" id="ls-nk${i}" placeholder="Необязательно. Одна строка на температуру при ${esc(wavelength)} нм">${esc(v.table)}</textarea></label>`
 }).join('')}
 <small>Тепловая абляция по испарению. Выброс расплава, откол и плазма не рассчитываются.</small></fieldset>`
}
export function fillProcess(layers){
 layers.forEach((_,i)=>fields.forEach(([key,,example])=>{
  const element=$('ls-p-'+key+i)
  if(!element.value)element.value=example
 }))
}
export function readProcess(layers,read){
 return layers.map((l,i)=>({name:l.name,material:JSON.stringify(l.mat),
  ...Object.fromEntries(fields.map(([key])=>[key,read('p-'+key+i)])),table:$('ls-nk'+i).value.trim()}))
}
const cards=entries=>'<div class="ls-cards">'+entries.map(([name,x,unit])=>
 `<div>${name}<strong>${name==="Траектории"?num(x,0):fmt(x)} <small>${unit}</small></strong></div>`).join('')+'</div>'

export function results(data){
 const mc=data.model==='convergence', last=data.curves?.at(-1)
 const options=mc?['Границы ошибки, п. п.','Поглощение A, %']:
  ['Профиль кратера и расплава, нм','Температура, К','Отражение, %','Фронт обработки, нм']
 const stats=mc?cards([['Траектории',data.histories,''],['Поглощение',last[1],'%'],['Ошибка A ≤',last[2],'п. п.'],['Ошибка ячейки ≤',last[3],'п. п.']]):
  cards([['Пик температуры',data.peak_K,'К'],['Расплав',data.melt_nm,'нм'],['Глубина кратера',data.crater_nm,'нм'],['Удалено',data.mass_pg,'пг']])
 const status=mc?`<p>${data.runs.length} серий · ${data.met?'Допуск достигнут':data.tolerance_pp?'Допуск не достигнут':'Фиксированный объём'} · Совместное покрытие 95 % · ${data.empty} ячеек без событий</p>`:
  `<p>Объём кратера <b>${fmt(data.volume_um3)} мкм³</b> · Кристаллизовалось до <b>${fmt(data.regrown_nm)} нм</b> · Расплав до <b>${fmt(data.liquid_ns)} нс</b></p>`
 return `<h3>${mc?'Статистическая сходимость карты':'Нелинейное поглощение и тепловая абляция'}</h3>${stats}${status}<div class="row"><select aria-label="График" id="ls-graph">${options.map(t=>'<option>'+t+'</option>').join('')}</select>
 <button id="ls-csv" type="button">${mc?'Сходимость':'Профиль'} CSV</button></div>
 <div id="ls-history"></div><div id="ls-values"></div>
 ${fieldSummary(data)}
 ${mc?`<h3>Независимые серии</h3>
 <p>Стандартное отклонение A · ${fmt(data.sd_A*100)} п. п. · Ковариация R и T · ${fmt(data.covariance_RT)}</p>
 ${table(['N','A, %','Ошибка A, п. п.','Ошибка ячейки, п. п.','Отн. СКО карты, %'],data.curves.map(([n,a,e,m,s])=>[n,fmt(a),fmt(e),fmt(m),s===null?'—':fmt(100*s)]))}
 ${data.seed?'<label>Исходное значение серии<input readonly value="'+esc(data.seed)+'"></label>':''}`:
 `<h3>Баланс энергии</h3>
 ${table(['Вклад','мкДж'],[['Падает',data.incident_uJ],['Отражено',data.reflected_uJ],['Прошло',data.transmitted_uJ],['Поглощено',data.absorbed_uJ],['из него двухфотонное',data.nonlinear_uJ],['из него на носителях',data.free_uJ],['Запас тепла',data.retained_uJ],['У носителей',data.carrier_uJ],['Термостат',data.rear_uJ],['Унос с паром',data.carried_uJ],['Избыток при пробое насквозь',data.surplus_uJ]].map(([a,b])=>[a,fmt(b)]))}
 <p>Сгенерировано пар · ${fmt(data.generated_pairs)}. Невязка оптики · ${fmt(100*data.optical_error)} %, тепла · ${fmt(100*data.energy_error)} %.</p>`}
 ${data.warnings.map(w=>'<p class="warning">'+esc(w)+'</p>').join('')}`
}
export function drawResults(data){
 const mc=data.model==='convergence'
 renderFields(data)
 $('ls-csv').onclick=()=>mc?
  csv('convergence',['N','A_pct','A_error_pp','cell_error_pp','relative_SE'],data.curves):
  csv('crater',['r_um','depth_nm','max_melt_nm','regrown_nm','liquid_ns'],data.profile)
 function draw(){
  const index=$('ls-graph').selectedIndex
  const [rows,labels,x]=mc?
   (index===0?[data.curves.map(r=>[r[0],r[2],r[3]]),['A','Ячейка'],'N']:[data.curves.map(r=>r.slice(0,2)),['A'],'N']):
   [[data.profile.map(r=>r.slice(0,4)),['Кратер','Расплав','Кристаллизация'],'мкм'],
    [data.history.map(r=>r.slice(0,2)),['Максимум'],'нс'],
    [data.history.filter(r=>r[2]!=null).map(r=>[r[0],r[2]*100]),['R'],'нс'],
    [data.history.map(r=>[r[0],r[3],r[4]]),['Расплав','Кратер'],'нс']][index]
  chart($('ls-history'),rows,labels,false,r=>{
   $('ls-values').innerHTML='<b>'+fmt(r[0])+' '+x+'</b> '+legend(labels,r.slice(1).map(fmt))
  },x)
 }
 $('ls-graph').onchange=draw
 draw()
}
