// Orthographic software rasterizer. Depth and object ids share the displayed pixels.
export function viewport(canvas,actions){
 const ctx=canvas.getContext('2d'),tau=Math.PI*2
 let yaw=.56,pitch=.59,zoom=1,pan=[0,0],drag,state,ids,axes,scale,ratio,raf
 let mode='iso'
 const request=()=>{cancelAnimationFrame(raf);raf=requestAnimationFrame(draw)}
 function draw(){
  if(!state||!canvas.clientWidth||!canvas.clientHeight)return
  const {c,bricks,index}=state
  ratio=Math.min(1.6,devicePixelRatio)
  const W=canvas.width=Math.round(canvas.clientWidth*ratio),H=canvas.height=Math.round(canvas.clientHeight*ratio)
  const co=Math.cos(yaw),si=Math.sin(yaw),u=Math.sin(pitch),v=Math.cos(pitch)
  axes=[[co,u*si,v*si],[-si,u*co,v*co],[0,v,-u]]
  const limits=[c.px,c.py,c.depth]
  const extent=j=>axes.reduce((a,t,i)=>a+limits[i]*Math.abs(t[j]),0)
  scale=zoom*Math.min(W*.78/extent(0),H*.75/extent(1))
  const P=([x,y,z])=>[0,1,2].map(j=>([W/2+pan[0]*ratio,H*.51+pan[1]*ratio,0][j])+scale*(axes[0][j]*x+axes[1][j]*y+axes[2][j]*(z-c.depth/2)))
  const img=ctx.createImageData(W,H),pix=img.data,zbuf=new Float32Array(W*H).fill(-Infinity)
  ids=new Int32Array(W*H).fill(-1)
  function face(p,a,b,tag,rgb,shade){
   const det=a[0]*b[1]-b[0]*a[1]
   if(Math.abs(det)<.001)return
   const x0=Math.max(0,Math.floor(p[0]+Math.min(0,a[0])+Math.min(0,b[0]))),x1=Math.min(W,Math.ceil(p[0]+Math.max(0,a[0])+Math.max(0,b[0])))
   const y0=Math.max(0,Math.floor(p[1]+Math.min(0,a[1])+Math.min(0,b[1]))),y1=Math.min(H,Math.ceil(p[1]+Math.max(0,a[1])+Math.max(0,b[1])))
   for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){
    let dx=x+.5-p[0],dy=y+.5-p[1],s=(dx*b[1]-dy*b[0])/det,t=(dy*a[0]-dx*a[1])/det
    if(s<0||s>1||t<0||t>1)continue
    let at=y*W+x,z=p[2]+s*a[2]+t*b[2]
    if(z<zbuf[at])continue
    ids[at]=tag;zbuf[at]=z;let k=at*4
    for(let i=0;i<3;i++)pix[k+i]=rgb[i]*shade+(tag===index?12:0)
    pix[k+3]=255
   }
  }
  for(const [tag,x,y,z,a,b,h] of bricks){
   const sizes=[a,b,h],rgb=(c.objects[tag]?.color||'#69beef').slice(1).match(/../g).map(t=>parseInt(t,16))
   const vectors=axes.map((t,i)=>t.map(w=>w*scale*sizes[i]))
   for(let i=0;i<3;i++){
    const p=[x-a/2,y-b/2,z-h/2]
    if(axes[i][2]>0)p[i]+=sizes[i]
    face(P(p),vectors[(i+1)%3],vectors[(i+2)%3],tag,rgb,[.71,.86,1][i])
   }
  }
  for(let k=W;k<ids.length;k++){
   let l=ids[k]
   if(l<0||ids[k-1]===l&&ids[k-W]===l)continue
   pix.set(l===index?[222,255,255,255]:[164,204,238,255],k*4)
  }
  ctx.putImageData(img,0,0)
  function line(a,b,color,width=1){
   ctx.beginPath();ctx.moveTo(...a.slice(0,2));ctx.lineTo(...b.slice(0,2));ctx.strokeStyle=color;ctx.lineWidth=ratio*width;ctx.stroke()
  }
  function frame(mid,dims,color,rot){
   const points=[]
   for(let i=0;i<8;i++){
    let t=dims.map((d,k)=>d*((i>>k&1)-.5))
    if(rot)for(let k=0;k<3;k++){
     const a=(k+1)%3,b=(k+2)%3,m=Math.cos(rot[k]),n=Math.sin(rot[k])
     ;[t[a],t[b]]=[t[a]*m-t[b]*n,t[a]*n+t[b]*m]
    }
    points.push(P(t.map((v,k)=>v+mid[k])))
    for(let j=1;j<=4;j*=2)if(i&j)line(points[i],points[i-j],color)
   }
  }
  ctx.setLineDash([4*ratio,5*ratio]);frame([0,0,c.depth/2],limits,'#b4d8ff61')
  const o=c.objects[index]
  if(o)frame([o.x,o.y,o.z],[o.a,o.b,o.h],o.op==='cut'?'#ffad79':'#62fff3',[o.rx,o.ry,o.rz].map(x=>x*tau/360))
  ctx.setLineDash([])
  ctx.font=(12*ratio)+'px Segoe UI, sans-serif'
  const center=[44*ratio,H-42*ratio]
  axes.forEach(([x,y],j)=>{
   if(Math.hypot(x,y)<.1)return
   const color=['#ff9086','#50eabf','#86c5ff'][j]
   line(center,[center[0]+x*23*ratio,center[1]+y*23*ratio],color,2)
   ctx.fillStyle=color;ctx.fillText('XYZ'[j],center[0]+x*31*ratio-4,center[1]+y*31*ratio+4)
  })
  let bar=10**Math.floor(Math.log10(95*ratio/scale))
  if(bar*scale<20*ratio)bar*=5
  else if(bar*scale<40*ratio)bar*=2
  line([W-16*ratio-bar*scale,H-18*ratio],[W-16*ratio,H-18*ratio],'#cde4ff',2)
  ctx.fillStyle='#cee6fa';ctx.textAlign='right';ctx.fillText(bar.toPrecision(2)*1+' нм',W-16*ratio,H-27*ratio)
 }
 canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.15,Math.min(30,zoom*Math.exp(-e.deltaY*.001)));request()}
 canvas.oncontextmenu=e=>e.preventDefault()
 canvas.onpointerdown=e=>{
  if(!state||!ids)return
  canvas.setPointerCapture(e.pointerId)
  let id=ids[Math.floor(e.offsetY*ratio)*canvas.width+Math.floor(e.offsetX*ratio)]??-1
  const kind=e.button!==0||e.altKey?'pan':(id>=0&&!actions.busy()?'move':mode==='iso'?'orbit':'pan')
  if(kind==='move'){actions.select(id);state.index=id;request()}
  drag={kind,id,x:e.clientX,y:e.clientY,yaw,pitch,pan,z:e.shiftKey,base:{...state.c.objects[id]}}
 }
 canvas.onpointermove=e=>{
  if(!drag)return
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y
  if(drag.kind==='orbit'){yaw=drag.yaw+dx*.009;pitch=Math.max(-1.57,Math.min(1.57,drag.pitch-dy*.009));request()}
  if(drag.kind==='pan'){pan=[drag.pan[0]+dx,drag.pan[1]+dy];request()}
  if(drag.kind!=='move'||actions.busy())return
  const step=actions.snap()?state.c.dx:.1,offset=x=>Math.round(x*ratio/scale/step)*step
  const q=drag.base
  let diff={}
  if(actions.tool()==='turn'){
   const k=drag.z?'rx':mode==='xz'?'ry':mode==='yz'?'rx':'rz'
   diff[k]=q[k]+Math.round(dx-dy)
  }else if(actions.tool()==='size'){
   if(drag.z)diff.h=Math.max(step,q.h+offset(dy))
   else{
    const a=mode==='yz'?'b':'a',b=mode==='yz'||mode==='xz'?'h':'b'
    diff[a]=Math.max(step,q[a]+offset(dx));diff[b]=Math.max(step,q[b]+offset(dy))
   }
  }else if(drag.z)diff.z=q.z+offset(dy)
  else if(mode==='xz'||mode==='yz'){let k=mode==='xz'?'x':'y';diff[k]=q[k]+offset(dx);diff.z=q.z+offset(dy)}
  else{
   const d=dy/Math.max(.15,Math.sin(pitch))
   diff.x=q.x+offset(dx*Math.cos(yaw)+d*Math.sin(yaw))
   diff.y=q.y+offset(-dx*Math.sin(yaw)+d*Math.cos(yaw))
  }
  actions.position(drag.id,diff,!drag.started);drag.started=true
 }
 canvas.onlostpointercapture=()=>drag=null
 new ResizeObserver(request).observe(canvas)
 return {update:(c,bricks,index)=>{state={c,bricks,index};request()},orient:m=>{
  mode=m;[yaw,pitch]=({iso:[.56,.59],xy:[0,tau/4],xz:[0,0],yz:[-tau/4,0]})[m];pan=[0,0];zoom=1;request()
 }}
}
