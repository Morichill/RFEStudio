import {download,num,table} from './common.js'
import {serializeTouchstone} from './portCalibration.js'
import {c0} from './spectralUnits.js'

const names=['S11','S21','S12','S22']
const columns=['frequency_Hz',...names.flatMap(name=>[name+'_re',name+'_im'])]

export function specularTouchstone(analysis,point,pol){
 if(!['s','p'].includes(pol))throw Error('Выберите s или p.')
 const {theta,phi}=point.row
 const z=point.two_port?.z0_ohm[pol]
 if(!(z>0&&Number.isFinite(z)))throw Error('Не удалось определить волновое сопротивление порта.')
 const rows=analysis.spectra.filter(p=>p.row.theta===theta&&p.row.phi===phi).map(p=>{
  if(p.planes_nm.some((v,i)=>Math.abs(v-point.planes_nm[i])>1e-8))
   throw Error('Для Touchstone нужны одинаковые плоскости во всех точках среза.')
  const pair=p.two_port?.[pol]
  if(!pair||pair.length!==8||pair.some(v=>!Number.isFinite(v))||Math.abs(p.two_port.z0_ohm[pol]/z-1)>1e-12)
   throw Error('Для Touchstone нужен выбранный канал при одном опорном сопротивлении.')
  return [c0*1e9/p.row.wavelength,...pair]
 }).sort((a,b)=>a[0]-b[0])
 const result=serializeTouchstone({ports:2,z0_ohm:[z,z],columns,rows})
 return {
  filename:'rcwa-specular-'+pol+'.s2p',count:rows.length,
  text:'! RCWA | specular co-polar '+pol+' -> '+pol+' | phasor exp(+i omega t)\n'+
   '! Incidence angle '+theta+' deg | azimuth '+phi+' deg\n'+
   '! Vacuum port planes '+point.planes_nm.join(' ')+' nm | finite air path included\n'+result.text
 }
}

export function rcwaPortsPanel(){
 return `<details class="fl-origin">
  <summary>Двухпортовая матрица RCWA · нулевой порядок</summary>
  <div class="row"><label>Поляризация <select id="labPortPol"><option>s</option><option>p</option></select></label>
   <span id="labPortMeta" class="hint"></span><span class="push"></span>
   <button id="labPortExport">Touchstone .s2p</button>
   <button id="labPortRF">В «Радиофизику»</button></div>
  <div id="labPortMatrix"></div>
  <p class="hint">Порт 1 перед структурой, порт 2 за ней. Амплитуды учитывают фазу пробега между плоскостями. Остальные порядки и ортогональная поляризация в эту матрицу не входят.</p>
  <p id="labPortStatus" role="status" class="hint"></p>
 </details>`
}

export function updateRcwaPorts(analysis,point,onFile){
 const el=id=>document.getElementById('labPort'+id)
 const menu=el('Pol'),btn=el('RF'),status=el('Status')
 if(!menu.dataset.initial){
  menu.value=analysis.incident_polarization??'s'
  menu.dataset.initial='true'
 }
 btn.hidden=!onFile
 function render(){
  const pol=menu.value,values=point.two_port[pol],z=point.two_port.z0_ohm[pol]
  const channels=names.map((name,i)=>[name,num(values[2*i],7),num(values[2*i+1],7),
   num(Math.hypot(values[2*i],values[2*i+1])**2*100,5)+' %'])
  el('Meta').textContent='Z₀ '+num(z,6)+' Ом · exp(+iωt) · θ '+num(point.row.theta,4)+'° · φ '+num(point.row.phi,4)+'°'
  el('Matrix').innerHTML=table(['Канал','Re','Im','Мощность'],channels)
  status.textContent=''
 }
 function use(action){
  try{action(specularTouchstone(analysis,point,menu.value))}
  catch(error){status.textContent=error.message}
 }
 menu.onchange=render
 el('Export').onclick=()=>use(({filename,text})=>download(filename,text,'text/plain;charset=us-ascii'))
 btn.onclick=()=>use(onFile)
 render()
}
