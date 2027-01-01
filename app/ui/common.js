import {nearestPoint,envelopeRows} from './chartData.js'
export const $=id=>document.getElementById(id)
export const esc=s=>String(s??'').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]))
export const num=(x,d=3)=>Number.isFinite(x)?(Number(x.toFixed(d))||0).toLocaleString('ru-RU',{maximumFractionDigits:d}):'—'
export const pct=x=>x==null?'—':num(100*x,2)+' %'
const paths={
help:'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20M9 9a3 3 0 1 1 4 2.8Q12 12 12 14M12 17v.2',
info:'M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20M12 11v6M12 7v.2',
open:'M3 19V5h7l2 3h8v3M3 19l3-8h16l-3 8Z',
save:'M4 3h12l5 5v13H3V3zM7 3v6h9V3M7 21v-8h10v8',
grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
undo:'M9 5l-6 6 6 6M4 11h10q6 0 6 7',redo:'M15 5l6 6-6 6M20 11H10q-6 0-6 7',
play:'M6 4l14 8-14 8z',stop:'M5 5h14v14H5z',plus:'M4 12h16M12 4v16',up:'M12 20V4m-7 7 7-7 7 7',down:'M12 4v16m-7-7 7 7 7-7',trash:'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',copy:'M8 8h13v13H8zM4 16H3V3h13v1',
layers:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',fit:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
export:'M12 3v12m-5-5 5 5 5-5M4 15v6h16v-6',
table:'M3 4h18v16H3ZM3 10h18M3 15h18M10 10v10',source:'M2 12Q7 -4 12 12T22 12M20 4v3h-3',
screen:'M3 5h18v13H3zM7 21h10M12 18v3',close:'M5 5l14 14M5 19 19 5',next:'M9 5l7 7-7 7',prev:'M15 5l-7 7 7 7',
film:'M2 11l10-6 10 6-10 6-10-6v3l10 6 10-6v-3',circle:'M4 7a8 3 0 1 0 16 0 8 3 0 1 0-16 0v10a8 3 0 0 0 16 0V7',ellipse:'M2 9a10 3 0 1 0 20-2A10 3 0 1 0 2 9v8a10 3 0 0 0 20-2V7',square:'M3 8l9-5 9 5-9 5-9-5v9l9 5 9-5V8M12 13v9',sphere:'M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0a9 3 0 0 0 18 0M12 3a4 9 0 0 0 0 18',cone:'M3 18l9-16 9 16a9 3 0 1 1-18 0 9 3 0 1 1 18 0',pyramid:'M2 16L12 2l10 14-10 6-10-6M12 2v20'}
export function icon(i,size=17){return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="${['play','stop'].includes(i)?'currentColor':'none'}" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[i]}"/></svg>`}
export async function api(k,data={}){
 const r=await fetch('/api/'+k,{method:'POST',headers:{'X-Optics':'1','Content-Type':'application/json'},body:JSON.stringify(data)})
 let v=await r.json()
 if(v?.__capacity){
  window.dispatchEvent(new CustomEvent('capacity',{detail:v.__capacity}))
  delete v.__capacity
 }
 if(!r.ok)throw Error(v.error)
 return v
}
let timer
export function toast(s){$('toast').hidden=false;$('toast').textContent=s;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,5000)}
export function dialog(title,html,width=530){
 const d=$('dialog')
 const releaseCharts=()=>d.querySelectorAll('[data-spectrum-chart]').forEach(node=>node._observer?.disconnect())
 releaseCharts()
 d.innerHTML=`<div class="row"><h2>${esc(title)}</h2><div class="push"></div><button id="close" class="icon" title="Закрыть">${icon('close')}</button></div>`+html
 d.onclose=()=>{if(!d.open)releaseCharts()}
 d.style.width=width+'px';if(!d.open)d.showModal();$('close').onclick=()=>d.close()
}
export function download(name,content,type='application/json'){
 let a=document.createElement('a');a.download=name.replace(/[\\/:*?"<>|]/g,'-');a.href=URL.createObjectURL(new Blob([content],{type}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),12000)
}
export function csv(name,header,rows){download(name+'.csv','\uFEFF'+[header,...rows].map(r=>r.join(';')).join('\r\n'),'text/csv')}
export function table(head,rows){return `<div class="scroll"><table><thead><tr>${head.map(x=>'<th>'+esc(x)+'</th>').join('')}</tr></thead><tbody>${rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`}
export const colors=['#1462dc','#ba6602','#008477','#8543a4']
export function legend(names,vals=[]){return names.map((x,j)=>`<span class="series"><i style="background:${colors[j%colors.length]}"></i>${esc(x)} <b>${esc(vals[j]||'')}</b></span>`).join('')}
export function chart(box,rows,names,isPct=true,hover=null,xUnit='нм',cursor=null){
 box._observer?.disconnect()
 box.dataset.spectrumChart=''
 if(!rows.length){box.innerHTML='<div class="empty">Нет точек для отображения</div>';return}
 const surface=document.createElement('div')
 const plot=document.createElement('canvas'),can=document.createElement('canvas')
 surface.style.position='relative'
 plot.style.display='block'
 plot.setAttribute('aria-hidden','true')
 can.style.cssText='position:absolute;inset:0;cursor:crosshair'
 can.tabIndex=0
 can.setAttribute('role','slider')
 can.setAttribute('aria-label','Отсчёт графика, '+xUnit)
 can.setAttribute('aria-valuemin','1')
 can.setAttribute('aria-valuemax',String(rows.length))
 surface.append(plot,can);box.replaceChildren(surface)
 let a=rows[0][0],b=rows.at(-1)[0],idx=cursor?.index??Math.floor(rows.length/2)
 if(a===b){const pad=.05*(Math.abs(a)||1);a-=pad;b+=pad}
 let low=0,high=isPct?1:0
 for(let r of rows)for(let y of r.slice(1))if(Number.isFinite(y)){low=Math.min(low,y);high=Math.max(high,y)}
 if(!high&&!low)high=1
 if(!isPct)high*=1.04
 const tickValue=(v,d=4)=>Math.abs(v)>=1e5||v!==0&&Math.abs(v)<.001?v.toExponential(2).replace('.',','):num(+v.toPrecision(d),6)
 const left=isPct?51:65,right=26,top=11,bot=42
 const findNearest=nearestPoint(rows)
 let plotRows=rows,columns=0,painted=[]
 function draw(){
  let w=box.clientWidth,h=box.clientHeight;if(!w||!h)return
  if(columns!==w){
   columns=w
   if(!Number.isFinite(cursor?.maxJump))plotRows=envelopeRows(rows,Math.max(1,w-left-right))
  }
  const d=window.devicePixelRatio||1
  const X=x=>left+(x-a)/(b-a)*(w-left-right),Y=y=>top+(high-y)/(high-low)*(h-top-bot)
  if(painted[0]!==w||painted[1]!==h||painted[2]!==d){
   painted=[w,h,d]
   for(const canvas of [plot,can]){
    canvas.width=w*d;canvas.height=h*d
    canvas.style.width=w+'px';canvas.style.height=h+'px'
   }
  const c=plot.getContext('2d');c.setTransform(d,0,0,d,0,0)
  function line(x,y,x1,y1,color='#e0e7f0'){c.strokeStyle=color;c.beginPath();c.moveTo(x,y);c.lineTo(x1,y1);c.stroke()}
  c.fillStyle='#62738a';c.font='11px Segoe UI,Arial';c.textAlign='right'
  let n=h>165?5:3
  for(let i=0;i<=n;i++){let y=low+(high-low)*i/n;line(left,Y(y),w-right,Y(y));c.fillText(isPct?num(y*100,1)+'%':tickValue(y),left-7,Y(y)+3,left-8)}
  c.textAlign='center';n=Math.min(8,Math.max(2,Math.floor(w/90)))
  for(let i=0;i<=n;i++){let x=a+(b-a)*i/n;line(X(x),top,X(x),h-bot,'#f0f3f8');c.fillText(tickValue(x,6),Math.min(w-32,X(x)),h-25,Math.min(62,(w-left-right)/n-2))}
  c.fillText(xUnit,(left+w-right)/2,h-8,w-left-right)
  names.forEach((name,i)=>{
    c.strokeStyle=c.fillStyle=colors[i%colors.length];c.lineWidth=cursor?.dashed?.includes(i)?1.5:2
    c.setLineDash(cursor?.dashed?.includes(i)?[4,3]:[])
    c.beginPath();let start=true
    let previous
    for(let r of plotRows){
     const y=r[i+1]
     if(y==null){start=true;continue}
     if(cursor&&Math.abs(y-previous)>cursor.maxJump)start=true
     c[start?'moveTo':'lineTo'](X(r[0]),Y(y))
     previous=y;start=false
    }
    c.stroke()
    for(let j=0;j<plotRows.length;j++){
     const r=plotRows[j]
     if(r[i+1]==null)continue
     if(rows.length>24&&(plotRows[j-1]?.[i+1]!=null||plotRows[j+1]?.[i+1]!=null))continue
     c.beginPath();c.arc(X(r[0]),Y(r[i+1]),2.4,0,Math.PI*2);c.fill()
    }
  })
  }
  const c=can.getContext('2d');c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h)
  const r=rows[idx];c.lineWidth=1;c.setLineDash([3,3]);c.strokeStyle='#7892ad'
  can.setAttribute('aria-valuenow',String(idx+1))
  can.setAttribute('aria-valuetext',tickValue(r[0],6)+' '+xUnit)
  c.beginPath();c.moveTo(X(r[0]),top);c.lineTo(X(r[0]),h-bot);c.stroke();c.setLineDash([])
  names.forEach((_,i)=>{if(r[i+1]==null)return;c.fillStyle=colors[i%colors.length];c.beginPath();c.arc(X(r[0]),Y(r[i+1]),4,0,Math.PI*2);c.fill();c.strokeStyle='white';c.stroke()})
  if(hover)hover(r,idx)
 }
 function nearest(e){
  const u=a+(b-a)*(e.offsetX-left)/(box.clientWidth-left-right)
  return findNearest(u)
 }
 can.onpointermove=e=>{const i=nearest(e);if(idx!==i){idx=i;draw()}}
 can.onkeydown=e=>{
  const page=Math.max(1,Math.round(rows.length/10))
  const next={ArrowLeft:idx-1,ArrowDown:idx-1,ArrowRight:idx+1,ArrowUp:idx+1,
   PageDown:idx-page,PageUp:idx+page,Home:0,End:rows.length-1}[e.key]
  if(!Number.isInteger(next))return
  e.preventDefault()
  const index=Math.max(0,Math.min(rows.length-1,next))
  if(cursor?.select){
   cursor.select(index)
   box.querySelector('canvas[role=slider]')?.focus({preventScroll:true})
  }else{
   idx=index;draw()
  }
 }
 if(cursor?.select){
  can.onclick=e=>cursor.select(nearest(e))
  can.onpointerleave=()=>{idx=cursor.index;draw()}
 }
 box._observer=new ResizeObserver(draw);box._observer.observe(box);draw()
}

export async function localCalculation(kind,points,fn){
 const {ticket}=await api('local-start',{kind,points})
 try{return await fn()}
 finally{await api('finish',{ticket}).catch(()=>{})}
}
if(typeof window!=='undefined')window.opticsLocal=localCalculation
