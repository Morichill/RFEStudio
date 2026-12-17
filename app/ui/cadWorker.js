function gds(buf,layer){
 const d=new DataView(buf),paths=[]
 let nm=1,inside=false,selected=false
 for(let i=0;i<buf.byteLength;){
  const n=d.getUint16(i),type=d.getUint8(i+2)
  if(n<4||i+n>buf.byteLength)throw Error('Повреждённая запись GDSII')
  if(type===3){
   let mant=0
   for(let j=7;j>=1;j--)mant=(mant+d.getUint8(i+12+j))/256
   nm=mant*16**((d.getUint8(i+12)&127)-64)*1e9
  }
  if([9,10,11,45].includes(type))throw Error('Нужны плоские BOUNDARY. Разверните иерархию и преобразуйте пути в полигоны.')
  if(type===8){inside=true;selected=false}
  if(type===13)selected=layer===d.getUint16(i+4)
  if(type===16&&inside&&selected){
   let p=[]
   for(let j=i+4;j<i+n;j+=8)p.push([d.getInt32(j)*nm,d.getInt32(j+4)*nm])
   if(p.length>3)paths.push(p)
  }
  if(type===17)inside=false
  i+=n
 }
 if(!paths.length)throw Error('На выбранном слое нет BOUNDARY.')
 return paths
}
onmessage=async({data:{buf,ext,layer}})=>{
 try{
  let paths,tri=[],min=[Infinity,Infinity,Infinity],max=min.map(x=>-x)
  if(ext.startsWith('gds'))paths=gds(buf,layer)
  else if(ext==='stl'){
   const d=new DataView(buf)
   if(buf.byteLength>=84&&84+d.getUint32(80,true)*50===buf.byteLength){
    if(d.getUint32(80,true)>60000)throw Error('До 60 000 треугольников.')
    for(let i=84;i<buf.byteLength;i+=50)for(let j=i+12;j<i+48;j+=12)tri.push([d.getFloat32(j,true),d.getFloat32(j+4,true),d.getFloat32(j+8,true)])
   }else{
    for(const m of new TextDecoder().decode(buf).matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)){
     tri.push(m.slice(1).map(Number))
     if(tri.length>180000)throw Error('До 60 000 треугольников.')
    }
    if(!tri.length||tri.length%3)throw Error('Некорректная структура STL.')
   }
  }else{
   importScripts('./occt-import-js.js')
   const lib=await occtimportjs(),r=lib.ReadStepFile(new Uint8Array(buf),{linearUnit:'millimeter',linearDeflectionType:'bounding_box_ratio',linearDeflection:.002,angularDeflection:.4})
   if(!r.success)throw Error('Не удалось прочитать геометрию.')
   for(let mesh of r.meshes){
    const ar=mesh.attributes.position.array
    for(const j of mesh.index.array){
     tri.push([ar[j*3],ar[j*3+1],ar[j*3+2]])
     if(tri.length>180000)throw Error('Упростите модель до 60 000 треугольников.')
    }
   }
  }
  let points=paths?paths.flat():tri
  if(points.length>180000)throw Error('Упростите контур.')
  for(let p of points)p.forEach((v,i)=>{min[i]=Math.min(v,min[i]);max[i]=Math.max(v,max[i])})
  let dims=max.slice(0,paths?2:3).map((v,i)=>v-min[i])
  if(!dims.every(v=>Number.isFinite(v)&&v>0))throw Error('Пустой или плоский объект.')
  for(let p of points)p.forEach((v,i)=>p[i]=+((v-min[i])*2/dims[i]-1).toPrecision(10))
  postMessage({obj:paths?{shape:'polygon',paths}:{shape:'mesh',tri},dims:dims.map(x=>x*(ext==='stl'||paths?1:1e6))})
 }catch(e){postMessage({error:e.message||String(e)})}
}
