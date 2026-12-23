import {$,api,csv,download,esc,table,num} from './common.js'

export const standardControls=`<details><summary>Повторные измерения спектрального стандарта</summary>
 <p>Загрузите положения эталонных линий и серию отсчётов стабильного уровня сигнала. Можно проверить только один набор.</p>
 <label>Линии CSV · повтор, эталон, центр, время и неопределённость центра<input id="ap-standard-lines" type="file" accept=".csv,.tsv,.txt"></label>
 <label>Шум CSV · повтор, индекс детектора, фотоны, стандартная неопределённость<input id="ap-standard-noise" type="file" accept=".csv,.tsv,.txt"></label>
 <button type="button" id="ap-standard-run">Проверить модель прибора</button>
 <div id="ap-standard-status" role="status"></div><div id="ap-standard-result"></div>
 </details>`

export function parseStandard(text,kind){
 const lines=text.replace(/^\uFEFF/,'').split(/\r?\n/).map(x=>x.trim()).filter(x=>x&&!x.startsWith('#'))
 const fields=line=>(line.includes(';')?line.split(';'):line.includes(',')?line.split(','):line.split(/\s+/)).map(x=>x.trim())
 const header=kind==='lines'?'repeat,reference_cm,observed_cm':'repeat,bin,photons,u_photons'
 const first=fields(lines[0]||'')
 const width=kind==='lines'?first.length:4
 const expected=kind==='lines'?header+(width>=4?',time_s':'')+(width===5?',u_center_cm':''):header
 if(first.join(',')===expected)lines.shift()
 const rows=lines.map(r=>fields(r).map(x=>x===''?NaN:Number(x)))
 if(rows.length>(kind==='lines'?4096:32768)||rows.some(r=>r.length!==width||!(kind==='lines'?[3,4,5]:[4]).includes(width)||!r.every(Number.isFinite)))
  throw Error('Проверьте столбцы и число строк CSV.')
 return rows
}

async function fileRows(kind){
 const file=$('ap-standard-'+kind).files[0]
 if(!file)return []
 if(file.size>2*1024*1024)throw Error('Размер таблицы превышает 2 МиБ.')
 return parseStandard(await file.text(),kind)
}

function render(result,out){
 const c=result.calibration,n=result.noise,d=c?.decomposition,t=d?.temporal
 const titles={linear:'Линейная',linear_time:'Линейная с корреляцией',quadratic:'Квадратичная',quadratic_time:'Квадратичная с корреляцией'}
 out.innerHTML=(c?table(['Калибровка','Значение'],[
  ['Повторы для оценки / проверки',c.train_count+' / '+c.test_count],
  ['Опорная точка, см⁻¹',num(c.pivot_cm,6)],
  ['Средний нуль, см⁻¹',num(c.mean_zero_cm,7)],['Средний наклон, ppm',num(c.mean_slope_ppm,6)],
  ['Неопределённость нуля, см⁻¹',num(c.zero_sigma_cm,7)],['Неопределённость наклона, ppm',num(c.slope_sigma_ppm,6)],['Корреляция нуля и наклона',num(c.rho,5)],
  ['RMSE по исключённым линиям · только нуль, см⁻¹',num(c.offset_only_rmse_cm,7)],
  ['RMSE по исключённым линиям · нуль и наклон, см⁻¹',num(c.affine_rmse_cm,7)],
  ['Эталонных линий внутри 95% · задано / по повторам / всего',c.configured_in_95+' / '+c.fitted_in_95+' / '+c.test_lines]
 ])+'<button type="button" id="ap-standard-centres-csv">Коэффициенты повторов CSV</button>':'')+
 (d?table(['Разложение по времени','Значение'],[
  ['Длительность, с',num(d.duration_s,5)],
  ['Оценка неопределённости центров',d.pooled_centre_sigma_cm==null?'По значениям из CSV':num(d.pooled_centre_sigma_cm,7)+' см⁻¹ · общий разброс'],
  ['Дрейф нуля ± стандартная неопределённость, см⁻¹/ч',num(d.zero_drift_cm_per_h,7)+' ± '+num(d.zero_rate_sigma,7)],
  ['Дрейф наклона ± стандартная неопределённость, ppm/ч',num(d.slope_drift_ppm_per_h,6)+' ± '+num(d.slope_rate_sigma,6)],
  ['Отделимость повторяемости',d.unresolved_component?'Часть компонентов ниже уровня неопределённости центров':'Оценена']
 ])+table(['Линия, см⁻¹','u центра, см⁻¹','Вклад подгонки, см⁻¹','Повторяемость, см⁻¹','Дрейф, см⁻¹/ч'],
  d.lines.map(x=>[x.reference_cm,num(x.input_centre_rms_cm,7),num(x.centre_fit_sigma_cm,7),
    num(x.repeatability_sigma_cm,7),num(x.drift_cm_per_h,7)]))+
 '<button type="button" id="ap-standard-drift-csv">Дрейф по повторам CSV</button> <button type="button" id="ap-standard-components-csv">Компоненты по линиям CSV</button> <button type="button" id="ap-standard-repeatability-apply">Подставить только повторяемость</button>':'')+
 (t?.models?table(['Временная модель','τ, с','RMSE нуля, см⁻¹','RMSE наклона, ppm','Внутри 95% нуль','Внутри 95% наклон'],
  Object.entries(t.models).map(([k,v])=>[titles[k],num(v.tau_s,5)+(v.tau_at_search_edge?' · граница поиска':''),
   num(v.rmse[0],8),num(v.rmse[1],5),v.coverage[0]+'/'+t.test_count,v.coverage[1]+'/'+t.test_count]))+
  '<button type="button" id="ap-standard-time-export">Сравнение прогнозов CSV</button> <button type="button" id="ap-standard-time-apply">Подставить повторяемость квадратичной модели</button>':
  d?'<p>'+esc(t?.error||'Для проверки временной модели нужно не менее 12 повторов.')+'</p>':'')+
 (n?table(['Шум','Значение'],[
  ['Повторы для оценки / проверки',n.train_count+' / '+n.test_count],['Оценённая корреляция соседей',num(n.rho,5)],
  ['Разброс / стандартная неопределённость · проверка',num(n.scale_test,5)],
  ['RMSE корреляций · независимый шум',num(n.independent_rmse,5)],
  ['RMSE корреляций · заданная модель',num(n.configured_rmse,5)],
  ['RMSE корреляций · по повторам',num(n.fitted_rmse,5)]
 ])+table(['Расстояние по индексам','Пар','Проверка','Задано','По повторам'],
            n.lags.map(x=>[x.lag,x.pairs,num(x.observed,5),num(x.configured,5),num(x.fitted,5)]))+
 '<button type="button" id="ap-standard-noise-csv">Корреляции шумов CSV</button>':'')+
 '<button type="button" id="ap-standard-json">Отчёт стандарта JSON</button> <button type="button" id="ap-standard-apply">Подставить общий разброс и корреляции</button>'
 $('ap-standard-json').onclick=()=>download('spectral-standard.json',JSON.stringify(result,null,2))
 if(c)$('ap-standard-centres-csv').onclick=()=>csv('standard-calibration',
  ['repeat','group','zero_cm','slope_ppm'],c.repeats.map(x=>[x.repeat,x.group,x.zero_cm,x.slope_ppm]))
 if(t?.models){
  $('ap-standard-time-export').onclick=()=>csv('standard-temporal-forecast',
  ['model','repeat','time_s','observed_zero_cm','observed_slope_ppm','trend_zero_cm','trend_slope_ppm',
   'predicted_zero_cm','predicted_slope_ppm','prediction_sigma_zero_cm','prediction_sigma_slope_ppm','tau_s'],
  Object.entries(t.models).flatMap(([key,r])=>d.repeats.slice(t.train_count).map((p,i)=>
   [key,p.repeat,p.time_s,p.zero_cm,p.slope_ppm,...r.trend[t.train_count+i],...r.prediction[i],...r.standard_uncertainty[i],r.tau_s])))
  $('ap-standard-time-apply').onclick=()=>applyRepeatability(t.models.quadratic_time.repeatability_covariance)
 }
 function applyRepeatability(cov){
   const zero=Math.sqrt(Math.max(0,cov[0][0])),slope=Math.sqrt(Math.max(0,cov[1][1]))
   if(zero>1e8||slope>1e6){
    $('ap-standard-status').textContent='Оценки выходят за допустимые пределы модели прибора.'
    return
   }
   $('ap-gas_detector_calibration_cm').value=String(zero)
   $('ap-gas_detector_slope_ppm').value=String(slope)
   $('ap-gas_detector_pivot_cm').value=String(d.pivot_cm)
   $('ap-gas_detector_calibration_rho').value=String(zero&&slope?Math.max(-1,Math.min(1,cov[0][1]/(zero*slope))):0)
   $('ap-standard-status').textContent='Подставлена остаточная повторяемость нуля и наклона.'
 }
 if(d){
  $('ap-standard-repeatability-apply').onclick=()=>applyRepeatability(d.repeatability_covariance)
  $('ap-standard-drift-csv').onclick=()=>csv('standard-drift',
   ['repeat','time_s','zero_cm','slope_ppm','trend_zero_cm','trend_slope_ppm','residual_zero_cm','residual_slope_ppm'],
   d.repeats.map(x=>[x.repeat,x.time_s,x.zero_cm,x.slope_ppm,x.drift_zero_cm,x.drift_slope_ppm,x.residual_zero_cm,x.residual_slope_ppm]))
  $('ap-standard-components-csv').onclick=()=>csv('standard-components',
   ['reference_cm','input_centre_rms_cm','centre_fit_sigma_cm','repeatability_sigma_cm','detrended_sigma_cm','drift_cm_per_h'],
   d.lines.map(x=>[x.reference_cm,x.input_centre_rms_cm,x.centre_fit_sigma_cm,x.repeatability_sigma_cm,x.detrended_sigma_cm,x.drift_cm_per_h]))
 }
 if(n)$('ap-standard-noise-csv').onclick=()=>csv('standard-noise',
  ['lag','pairs','observed','configured','fitted'],n.lags.map(x=>[x.lag,x.pairs,x.observed,x.configured,x.fitted]))
 $('ap-standard-apply').onclick=()=>{
  const values=c?{calibration_cm:c.zero_sigma_cm,slope_ppm:c.slope_sigma_ppm,pivot_cm:c.pivot_cm,calibration_rho:c.rho}:{}
  if(n)values.noise_rho=n.rho
  if(c&&(c.zero_sigma_cm>1e8||c.slope_sigma_ppm>1e6)){
   $('ap-standard-status').textContent='Оценки выходят за допустимые пределы модели прибора.'
   return
  }
  for(const [key,value] of Object.entries(values))$('ap-gas_detector_'+key).value=String(value)
  $('ap-standard-status').textContent='Оценки подставлены в форму спектрометра.'
 }
}

if(typeof document!=='undefined')document.addEventListener('click',async event=>{
 if(event.target.id!=='ap-standard-run')return
 const button=event.target,status=$('ap-standard-status'),out=$('ap-standard-result')
 button.disabled=true
 out.replaceChildren()
 status.textContent='Проверка повторных измерений на CPU…'
 try{
  const [lines,noise]=await Promise.all([fileRows('lines'),fileRows('noise')])
  const field=key=>$('ap-gas_detector_'+key).valueAsNumber
  const p=field('pivot_cm')
  const result=await api('spectral-standard',{lines,noise,pivot:Number.isFinite(p)?p:null,rho:field('noise_rho'),
   zero_sigma_cm:field('calibration_cm'),slope_sigma_ppm:field('slope_ppm'),calibration_rho:field('calibration_rho')})
  if(button.isConnected){render(result,out);status.textContent='Проверка завершена.'}
 }catch(error){status.textContent=error.message}
 finally{button.disabled=false}
})
