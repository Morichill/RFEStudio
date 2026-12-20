import {$,csv,esc,table} from './common.js'

const opts=[
 ['shots','Импульсов',3,1,32,1],['gap_ns','Пауза после расчёта, нс',.05,0,1e12],['gap_step_ns','Макс. шаг факела в паузе, нс',.01,1e-6,1e3],
 ['period_ns','Период на общей шкале, нс',.05,0,1e9],
 ['regrid_ns','Интервал AMR в паузе, нс',.01,1e-6,1e6],
 ['relax_ns','Релаксация тепла, нс',100,1e-4,1e12],
 ['bins','Размерных фракций',8,3,16,1],['tracers','Пробных частиц',24,0,128,1],
 ['screen_nm','Экранирование, нм · 0 без поля взвеси',1,0,1e6],
 ['sinter_Hz','Частота спекания, 1/с',1e11,0,1e16],
 ['activation_eV','Барьер спекания, эВ',.4,0,30],
 ['fracture_Jkg','Порог дробления, Дж/кг',3e6,1,1e12]
]

export function seriesInput(cfg,val,check){
 const s=cfg.series
 return `${check('series','Серия импульсов · рост и оптическая обратная связь',s)}
 <fieldset id="ap-series-fields">
 <p>При одном импульсе доступны фракции, собственное поле и траектории. В серии сохраняются мишень, остаточное тепло и осадок. В режиме непрерывного факела газ и взвесь продолжают движение в паузе. Без него факел очищается. До 4096 шагов на паузу.</p>
 ${check('continue','Сохранять факел между импульсами',s?s.continue_plume:true)}
 ${check('feedback','Обратное влияние взвеси на газ и нагрев при торможении',s?s.feedback:true)}
 ${check('burst','Общая временная шкала · перекрывающиеся импульсы',s?.burst)}
 <small>Период задаёт сдвиг стартов, 0 означает одновременное воздействие. Интенсивности складываются. На общей шкале нет отдельных пауз, охлаждение задаётся после всей серии. В таблице одна строка за серию.</small>
 ${check('backheat','Нагрев мишени излучением в паузе при сохранении факела',s?.backheat)}
 ${check('recycle','Возвращать пар покрытия в факел',s?.recycle)}
 ${check('separate','Собственные скорости фракций · требуется обратное влияние',s?.separate)}
 ${check('em','Самосогласованные поля E и B · нужны скорости фракций, зарядка и экранирование',s?.em)}
 ${check('gpu_field','Пуассон в видеопамяти при выборе GPU',s?.gpu_field)}
 <div class="ls-params">${opts.map(([key,name,x,lo,hi,step])=>val('film-'+key,name,s?.[key]??x,lo,hi,step)).join('')}</div>
 <label>Множители мощности через пробел · пусто для одинаковых импульсов
 <input id="ap-powers" placeholder="1 0.001 0.0001" value="${esc(s?.powers?.join(' ')||'')}"></label>
 <small>Пример задаёт сильный импульс и два слабых зондирующих. В обычном режиме оптика обновляется после каждого импульса. На общей шкале коэффициенты лазера пересчитываются при изменении слоя, полный спектр и дополнительная проверка MEEP доступны в конце серии.</small></fieldset>`
}

export function readSeries(c,read){
 if(!c.nano||!$('ap-series').checked)return
 const s=c.series=Object.fromEntries(opts.map(([key])=>[key,read('film-'+key)]))
 s.continue_plume=$('ap-continue').checked
 s.feedback=$('ap-feedback').checked
 for(const key of ['burst','backheat','recycle','separate','em','gpu_field'])s[key]=$('ap-'+key).checked
 if($('ap-powers').value.trim()){
  s.powers=$('ap-powers').value.trim().split(/\s+/).map(Number)
  if(s.powers.length!==s.shots||!s.powers.every(x=>x>=1e-8&&x<=100))throw Error('Укажите по одному множителю мощности от 10⁻⁸ до 100 на импульс.')
 }
}

const header=['shot','added_pg','evaporated_pg','film_pg','mean_height_nm','R','T','A','target_uJ','film_uJ','merged','split','mass_error','R_in','T_in','A_in','target_pg']
const carry=['in_gas_pg','out_gas_pg','in_dust_pg','out_dust_pg','gas_abs_uJ','drag_heat_J','drag_impulse_Ns','backheat_pJ','recycled_pg','recycled_pJ','peak_B_T']
const fmt=x=>Number(x.toPrecision(5))
export function seriesSummary({series:s}){
 if(!s)return ''
 const burst=s.records[0].timeline.length>0
 const rows=s.rows.map((r,i)=>[r[0],fmt(s.records[i].pulse_uJ),...r.slice(1,5).map(fmt),fmt(100*r[15]),fmt(100*r[7])])
 return `<h3>Эволюция покрытия · ${burst?'общая шкала, '+(s.records[0].timeline[0].length-5):rows.length} имп.</h3>
 ${table(['№','мкДж','Приход, пг','Испарилось, пг','Слой, пг','Среднее, нм','A до, %','A после, %'],rows)}
 <p>R, T и A экрана усреднены по пучку. Графики и карты доступны в списках ниже. История мишени и плазмы относится к последнему импульсу.</p>
 <h3>Факел и взвесь</h3>
 ${table(['№','Газ до, пг','Газ после, пг','Взвесь до, пг','Взвесь после, пг','Поглощено газом, мкДж','Нагрев трением, пДж'],
 s.records.map((r,i)=>[i+1,...carry.slice(0,5).map(k=>fmt(r[k])),fmt(r.drag_heat_J*1e12)]))}
 <p>${burst?'На общей шкале время относится к концу интервала, мощность усреднена по интервалу.':'Значения «после» учитывают паузу до следующего импульса. После последнего импульса паузы нет.'}</p>
 ${table(['№','Возврат излучения, пДж','Пар слоя, пг','Нагрев газа паром, пДж','Пик своего B, Тл'],
 s.records.map((r,i)=>[i+1,...carry.slice(7).map(k=>fmt(r[k]))]))}
 <button id="ap-series-export" type="button">Вся серия CSV</button>
 <button id="ap-path-export" type="button">Траектории CSV</button>
 <p>Максимум поля взвеси в последнем расчёте ${fmt(s.records.at(-1).peak_field)} В/м. Столкновений пробных частиц ${s.records.at(-1).hits}.</p>`
}

export function seriesPlots({series:s,cloud:n,wave3d:w}){
 const list=[]
 if(s){
  const trace=s.records[0].timeline
  if(trace.length){
   const pulses=Array.from({length:trace[0].length-5},(_,i)=>'P'+(i+1))
   const cols=['end_ns','total_W','target_uJ','gas_pg','layer_pg',...pulses.map(p=>p+'_W')]
   list.push(['Перекрытие · мощность','нс',['Сумма, Вт',...pulses],'burst',cols,trace,[0,1,...pulses.map((_,i)=>5+i)]],
    ['Общая шкала · поглощение мишени','нс',['мкДж'],'burst-dose',cols,trace,[0,2]],
    ['Общая шкала · массы','нс',['Газ, пг','Слой, пг'],'burst-mass',cols,trace,[0,3,4]])
  }else list.push(['Серия · масса покрытия','имп.',['Приход, пг','Удалено, пг','Осталось, пг'],'film',header,s.rows,[0,1,2,3]],
   ['Серия · оптика на длине волны лазера','имп.',['R','T','A'],'feedback',header,s.rows,[0,5,6,7]],
   ['Серия · поглощение до и после','имп.',['A до','A после'],'absorption',header,s.rows,[0,15,7]])
  s.spectra.forEach((spec,i)=>list.push([trace.length?'Экран после серии':'Экран после импульса '+(i+1),'нм',['R','T','A'],'film-'+(i+1),['lambda_nm','R','T','A'],spec]))
  s.records.forEach((pop,j)=>{
  if(pop.velocity_m_s.length)list.push(['Скорости фракций · '+(j+1),'№',['vx','vy','vz'],'speeds-'+(j+1),
   ['bin','vx_m_s','vy_m_s','vz_m_s'],pop.velocity_m_s.map((v,i)=>[i+1,...v])])
  if(pop.gap.length>1){
   const cols=['time_ns','gas_pg','suspended_pg','deposit_pg','peak_ne_m3','peak_Te_K']
   list.push(['Пауза после импульса '+(j+1)+' · массы','нс',['Газ, пг','Взвесь, пг','Осадок, пг'],'gap-'+(j+1),cols,pop.gap,[0,1,2,3]],
    ['Пауза после импульса '+(j+1)+' · электроны','нс',['Пиковая температура, К'],'gap-Te-'+(j+1),cols,pop.gap,[0,5]])
  }
  const fractions=pop.sizes.map(([mass,count,q],i)=>[i+1,mass*1e15,count,q])
  list.push(['Взвесь · масса по фракциям · импульс '+(j+1),'№',['пг'],'sections-'+(j+1),['bin','mass_pg','count','charge_C'],fractions,[0,1]])
  })
  if(s.paths.length){
   const paths=s.paths.map(([t,xyz])=>[t,...xyz.slice(0,3).map(p=>p[2])])
   const labels=paths[0].slice(1).map((_,i)=>'z'+(i+1)+', мкм')
   list.push(['Пробные частицы · импульс '+s.track_shot,'нс',labels,'height',['time_ns',...labels],paths])
  }
 }
 if(w?.transverse)list.push(['3D · поперечная скорость поверхности','нс',['м/с'],'shear',['time_ns','speed_m_s'],w.transverse])
 return list
}

export function seriesMaps({series:s,cloud:n}){
 const sets=[]
 if(!s)return sets
 const size=Math.sqrt(s.maps[0].length)
 s.maps.forEach((map,i)=>{
  const rows=map.map((v,j)=>[j%size,Math.floor(j/size),...v])
  for(const [col,name,unit] of [[2,'толщина','нм'],[5,'поглощение','доля']]){
   sets.push([(s.records[i].timeline.length?'Серия':'Импульс '+(i+1))+' · '+name,unit,rows,col,['ix','iy','thickness_nm','R','T','A'],n.step_um])
  }
 })
 $('ap-series-export').onclick=()=>csv('series',[...header,'pulse_uJ','peak_field_V_m','contacts','energy_error','FDTD_R','FDTD_T','FDTD_A',...carry],
   s.rows.map((r,i)=>[...r,s.records[i].pulse_uJ,s.records[i].peak_field,s.records[i].hits,s.records[i].energy_error,
     ...['R','T','A'].map(k=>s.fdtd[i]?.[k]??''),...carry.map(k=>s.records[i][k])]))
 const paths=s.paths
 $('ap-path-export').disabled=!paths.length
 $('ap-path-export').onclick=()=>csv('tracers',['shot','time_ns','id','x_um','y_um','z_um','active'],
   paths.flatMap(([t,xyz,live])=>xyz.map((p,i)=>[s.track_shot,t,i+1,...p,+live[i]])))
 return sets
}
