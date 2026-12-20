// The independent unit is a whole simulation. Never pool PIC particles or time steps.
export function ensemble(common=false){
 const cells=new Map(), headers=['window','step','time_s','x_m','y_m','z_m','dx_m','dy_m','dz_m']
 const names=['Te_K','P_parallel_Pa','P_perp_Pa','anisotropy','agyrotropy_Q']
 if(common)names.push('electron_weight')
 let spacing
 const seenSeeds=[new Set(),new Set()]
 let runs=0
 function add(text){
  const [head,...lines]=text.replace(/^\uFEFF/,'').trim().split(/\r?\n/)
  const fields=head.split(';')
  const indices=['Txx_K','Tyy_K','Tzz_K','P_parallel_Pa','P_perp_Pa','anisotropy','N_eff'].map(k=>fields.indexOf(k))
  if(indices.includes(-1)||headers.some((h,i)=>h!==fields[i]))throw Error('Нужны CSV тензора с давлениями.')
  const seeds=['pic_seed','pic_initial_seed'].map((name,i)=>{
   const at=fields.indexOf(name),v=lines[0]?.split(';')[at]
   if(!v||!Number.isInteger(+v)||seenSeeds[i].has(+v))throw Error('Для каждого запуска нужны разные seed электронов и PIC-MCC.')
   seenSeeds[i].add(+v)
   return [at,v]
  })
  const seen=new Set(),parents=new Map()
  const qIndex=fields.indexOf('agyrotropy_Q')
  const baseColumns=['electron_weight','base_dx_m','base_dy_m','base_dz_m'].map(k=>fields.indexOf(k))
  if(common&&baseColumns.includes(-1))throw Error('Для общей сетки нужен новый экспорт с весами и размерами базовой ячейки.')
  function record(coords,values){
   const key=coords.join(';')
   if(!runs)cells.set(key,{coords,m:names.map(()=>[0,0,0])})
   const row=cells.get(key)
   if(!row)return
   values.forEach((value,i)=>{
    if(value===null)return
    if(!Number.isFinite(value))throw Error('Недопустимое давление или анизотропия.')
    const m=row.m[i],delta=value-m[1]
    m[1]+=delta/++m[0]
    m[2]+=delta*(value-m[1])
   })
  }
  for(const line of lines){
   const parts=line.split(';')
   if(seeds.some(([at,v])=>parts[at]!==v)||parts.length!==fields.length||parts.slice(0,9).some(x=>!x.trim()||!Number.isFinite(+x)))throw Error('Повреждённая строка CSV.')
   const coords=parts.slice(0,9).map(Number),key=coords.join(';')
   if(seen.has(key))throw Error('Одна ячейка встречается дважды в одном кадре.')
   seen.add(key)
   const [x,y,z,par,perp,a,n]=indices.map(i=>parts[i].trim()===''?null:Number(parts[i]))
   if(![x,y,z,n].every(Number.isFinite))throw Error('Проверьте значения тензора.')
   const q=qIndex<0||!parts[qIndex].trim()?null:Number(parts[qIndex])
   const T=(x+y+z)/3
   if(!common){
    if(n>1+1e-9)record(coords,[T,par,perp,a,q])
    continue
   }
   const [w,...base]=baseColumns.map(i=>parts[i].trim()?Number(parts[i]):NaN)
   if(!Number.isFinite(w)||w<0||!base.every(d=>Number.isFinite(d)&&d>0))throw Error('Нет веса или размера ячейки.')
   spacing??=base
   if(!base.every((d,i)=>d===spacing[i]))throw Error('Размеры базовых сеток должны совпадать.')
   const ratio=Math.round(base[0]/coords[6])
   const origin=base.map((d,i)=>Math.floor(coords[3+i]/d))
   const local=base.map((d,i)=>(coords[3+i]/d-origin[i])*ratio-.5)
   if(![1,2,4,8].includes(ratio)||!local.every((t,i)=>Math.abs(t-Math.round(t))<1e-8&&
      Math.abs(coords[6+i]*ratio/base[i]-1)<1e-9))throw Error('Лист не совпадает с сеткой AMR.')
   const parent=[...coords.slice(0,3),...base.map((d,i)=>d*(origin[i]+.5)),...base]
   const pk=parent.join(';')
   if(!parents.has(pk))parents.set(pk,{coords:parent,cover:0,mass:0,sum:[0,0,0,0,0],used:new Set(),ancestors:new Set()})
   const group=parents.get(pk),vol=1/(ratio**3)
   // Aligned octree leaves can intersect only by containment.
   for(let size=ratio;size>=1;size/=2){
    const tag=[size,...local.map(t=>Math.floor(Math.round(t)*size/ratio))].join(',')
    if(group.used.has(tag)||(size===ratio&&group.ancestors.has(tag)))throw Error('Перекрытие листьев AMR.')
    if(size===ratio)group.used.add(tag)
    else group.ancestors.add(tag)
   }
   group.cover+=vol
   group.mass+=w
   if(w>0){
    const terms=[T,par,perp,a,q]
    terms.forEach((value,i)=>{
     if(value===null)group.sum[i]=null
     else if(group.sum[i]!==null)group.sum[i]+=value*(i===1||i===2?vol:w)
    })
   }
  }
  for(const {coords,cover,mass,sum} of parents.values()){
   if(cover!==1)throw Error('Неполное покрытие базовой ячейки AMR.')
   const values=sum.map((v,i)=>i===1||i===2?v:(mass&&v!==null?v/mass:null))
   record(coords,[...values,mass])
  }
  runs++
 }
 function result(){
  if(runs<2)throw Error('Выберите минимум два независимых запуска.')
  const rows=[]
  for(const {coords,m} of cells.values()){
   if(m[common?5:0][0]!==runs)continue
   rows.push([...coords,runs,...m.flatMap(([n,mean,v])=>n===runs?[mean,Math.sqrt(Math.max(0,v)/(n*(n-1)))]:['',''])])
  }
  if(!rows.length)throw Error('Нет общих ячеек с Nэфф > 1 во всех запусках.')
  return {header:[...headers,'runs',...names.flatMap(x=>[x,'SE_run_'+x])],rows}
 }
 return {add,result}
}
