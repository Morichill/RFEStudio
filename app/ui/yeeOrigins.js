import {csv,num,table} from './common.js'

const channels=['Rs','Rp','Ts','Tp']
const power=v=>num(100*v,6)+' %'
const scalar=v=>v===0?'0':v.toExponential(4).replace('.',',')

export function originPanel(){
 return `<details class="fl-origin" open>
  <summary>Чувствительность к сетке Йи</summary>
  <div id="labOriginData"></div>
  <div class="row"><button id="labOriginCSV">CSV сдвигов</button>
   <span class="hint">Фазы приведены к исходной структуре. Спектр и карты выше показывают основной прогон.</span></div>
 </details>`
}

export function updateOrigins(analysis,point,order){
 const {axis,offsets}=analysis.yee_origins
 const i='xyz'.indexOf(axis)
 const {row,origin_sensitivity:diagnostic}=point
 if(!diagnostic)return
 const {variants,a_span,worst_order,worst_channel,worst_shift,max_delta}=diagnostic
 const selectOrder=order||worst_order.join(',')
 const channelIndex=point.orders.findIndex(o=>o.slice(0,2).join(',')===selectOrder)
 const values=[['Основной · '+num(offsets[0][i],3),...['R','T','A'].map(k=>power(row[k])),...channels.map(()=> '—')]]
 for(let j=0;j<variants.length;j++){
  const {power:p,delta}=variants[j]
  values.push([num(offsets[j+1][i],3),...p.map(power),
   ...channels.map((_,k)=>channelIndex<0?'—':scalar(Math.hypot(...delta[channelIndex].slice(2*k,2*k+2))))])
 }
 document.getElementById('labOriginData').innerHTML=
  `<p>Разброс A <b>${num(100*a_span,6)} п.п.</b> · max |ΔS| <b>${scalar(max_delta)}</b>
  · ${worst_channel} (${worst_order.join(',')}) · сдвиг ${num(offsets[worst_shift+1][i],3)} шага</p>
  <p class="hint">Разности для порядка (${selectOrder}) при той же паре угол–длина волны.</p>`+
  table(['Сдвиг '+axis.toUpperCase()+', ячейки','R','T','A',...channels.map(name=>'|Δ'+name+'|')],values)
 document.getElementById('labOriginCSV').onclick=()=>{
  const header=['wavelength_nm','theta_deg','phi_deg','case','yee_step_nm','cad_step_nm','axis','origin_x_cells','origin_y_cells',
   'origin_z_cells','m','n','R_flux','T_flux','A_flux',...channels.flatMap(name=>[name+'_delta_re',name+'_delta_im'])]
  const rows=analysis.spectra.flatMap(({row,orders,origin_sensitivity:o})=>
   offsets.flatMap((shift,j)=>orders.map(([m,n],k)=>[
    row.wavelength,row.theta,row.phi,row.case,analysis.yee.step_nm,analysis.yee.cad_step_nm,axis,...shift,m,n,
    ...(j?o.variants[j-1].power:[row.R,row.T,row.A]),...(j?o.variants[j-1].delta[k]:Array(8).fill(0))
   ])))
  csv('floquet-yee-origins',header,rows)
 }
}
