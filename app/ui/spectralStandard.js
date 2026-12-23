import {$,api,csv,download,table,num} from './common.js'

export const standardControls=`<details><summary>Повторные измерения спектрального стандарта</summary>
 <p>Загрузите положения эталонных линий и серию отсчётов стабильного уровня сигнала. Можно проверить только один набор.</p>
 <label>Линии CSV · повтор, эталон и измерение в см⁻¹<input id="ap-standard-lines" type="file" accept=".csv,.tsv,.txt"></label>
 <label>Шум CSV · повтор, индекс детектора, фотоны, стандартная неопределённость<input id="ap-standard-noise" type="file" accept=".csv,.tsv,.txt"></label>
 <button type="button" id="ap-standard-run">Проверить модель прибора</button>
 <div id="ap-standard-status" role="status"></div><div id="ap-standard-result"></div>
 </details>`

export function parseStandard(text,kind){
 const lines=text.replace(/^\uFEFF/,'').split(/\r?\n/).map(x=>x.trim()).filter(x=>x&&!x.startsWith('#'))
 const fields=line=>(line.includes(';')?line.split(';'):line.includes(',')?line.split(','):line.split(/\s+/)).map(x=>x.trim())
 const header=kind==='lines'?'repeat,reference_cm,observed_cm':'repeat,bin,photons,u_photons'
 if(fields(lines[0]||'').join(',')===header)lines.shift()
 const rows=lines.map(r=>fields(r).map(x=>x===''?NaN:Number(x)))
 if(rows.length>(kind==='lines'?4096:32768)||rows.some(r=>r.length!==(kind==='lines'?3:4)||!r.every(Number.isFinite)))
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
 const c=result.calibration,n=result.noise
 out.innerHTML=(c?table(['Калибровка','Значение'],[
  ['Повторы для оценки / проверки',c.train_count+' / '+c.test_count],
  ['Опорная точка, см⁻¹',num(c.pivot_cm,6)],
  ['Средний нуль, см⁻¹',num(c.mean_zero_cm,7)],['Средний наклон, ppm',num(c.mean_slope_ppm,6)],
  ['Неопределённость нуля, см⁻¹',num(c.zero_sigma_cm,7)],['Неопределённость наклона, ppm',num(c.slope_sigma_ppm,6)],['Корреляция нуля и наклона',num(c.rho,5)],
  ['RMSE по исключённым линиям · только нуль, см⁻¹',num(c.offset_only_rmse_cm,7)],
  ['RMSE по исключённым линиям · нуль и наклон, см⁻¹',num(c.affine_rmse_cm,7)],
  ['Эталонных линий внутри 95% · задано / по повторам / всего',c.configured_in_95+' / '+c.fitted_in_95+' / '+c.test_lines]
 ])+'<button type="button" id="ap-standard-centres-csv">Коэффициенты повторов CSV</button>':'')+
 (n?table(['Шум','Значение'],[
  ['Повторы для оценки / проверки',n.train_count+' / '+n.test_count],['Оценённая корреляция соседей',num(n.rho,5)],
  ['Разброс / стандартная неопределённость · проверка',num(n.scale_test,5)],
  ['RMSE корреляций · независимый шум',num(n.independent_rmse,5)],
  ['RMSE корреляций · заданная модель',num(n.configured_rmse,5)],
  ['RMSE корреляций · по повторам',num(n.fitted_rmse,5)]
 ])+table(['Расстояние по индексам','Пар','Проверка','Задано','По повторам'],
            n.lags.map(x=>[x.lag,x.pairs,num(x.observed,5),num(x.configured,5),num(x.fitted,5)]))+
 '<button type="button" id="ap-standard-noise-csv">Корреляции шумов CSV</button>':'')+
 '<button type="button" id="ap-standard-json">Отчёт стандарта JSON</button> <button type="button" id="ap-standard-apply">Подставить оценки неопределённости</button>'
 $('ap-standard-json').onclick=()=>download('spectral-standard.json',JSON.stringify(result,null,2))
 if(c)$('ap-standard-centres-csv').onclick=()=>csv('standard-calibration',
  ['repeat','group','zero_cm','slope_ppm'],c.repeats.map(x=>[x.repeat,x.group,x.zero_cm,x.slope_ppm]))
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
