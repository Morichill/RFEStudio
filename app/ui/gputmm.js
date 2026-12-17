// Normal incidence in air. The GPU evaluates both coherent blocks and their
// incoherent intensity cascade. Each invocation solves one entire wavelength.
// Host work: input checks, packing, fp64 argument reduction and readback.
const WGSL = /* wgsl */ `
struct Stack {
  points : u32,
  films : u32,
  mixed : u32,
  reserved : u32,
  samples : array<vec4<f32>>,
};
@group(0) @binding(0) var<storage, read> stack : Stack;
@group(0) @binding(1) var<storage, read_write> outputRows : array<vec4<f32>>;

fn mul(a:vec2<f32>, b:vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}

// 0 and films+1 denote the two air half-spaces.
// .xy = complex index, .z = bounded round-trip phase or a spacer tag,
// .w = single-pass intensity optical depth, i.e. 4 pi k d / lambda.
fn atLayer(j:i32, w:u32) -> vec4<f32> {
  if (j<=0 || j>i32(stack.films)) { return vec4<f32>(1.,0.,0.,0.); }
  return stack.samples[(u32(j)-1u)*stack.points+w];
}

// Some Vulkan backends use low-accuracy native trig. Fold |x| to [0,pi/2]
// and evaluate cos and sin by Horner's rule (degrees 14 and 13).
fn phase(x:f32) -> vec2<f32> {
  let a=abs(x);
  let u=min(a,3.141592653589793-a);
  let t=u*u;
  let c=1.+t*(-0.5+t*(0.041666666666666664+t*(-0.001388888888888889+t*(0.0000248015873015873+
    t*(-0.0000002755731922398589+t*(0.00000000208767569878681-t*0.000000000011470745597729725))))));
  let s=u*(1.+t*(-0.16666666666666666+t*(0.008333333333333333+t*(-0.0001984126984126984+
    t*(0.0000027557319223985893+t*(-0.00000002505210838544172+t*0.00000000016059043836821613))))));
  return vec2<f32>(select(c,-c,a>1.5707963267948966),select(s,-s,x<0.));
}

fn atten(depth:f32) -> f32 {
  if (depth>85.) {return 0.;}
  return exp(-depth);
}

// A block starts in a half-space or an incoherent medium and ends in
// another one. Coherent films strictly between them are traversed from
// the far boundary towards the incident side. All exponentials decay.
// Return [R, T, conditioning indicator] for this direction.
fn scatter(first:i32,last:i32,w:u32) -> vec3<f32> {
  let step = select(1,-1,first<last);
  var end = atLayer(last,w).xy;
  let exitIndex = end.x;
  var r = vec2<f32>(0.);
  var t = 1.;
  var quality = 1.;
  var j=last;
  var sensitivity=0.;
  loop {
    j+=step;
    let data=atLayer(j,w);
    let z=data.xy;
    // f=(z-end)/(z+end). Cancel the common divisor before taking
    // (f+r)/(1+f*r) and (1+f)/(1+f*r). This avoids 1+f cancellation.
    let plus=z+end;
    let minus=z-end;
    let den=plus+mul(minus,r);
    let norm=dot(den,den);
    quality=min(quality,norm/dot(plus,plus));
    if (!(norm>0.)) { return vec3<f32>(0.,0.,0.); }
    // Roundoff in r is amplified by |dr_new / dr| at each interface.
    // Individual denominators can look benign even for a resonant cavity.
    let gain=4.*sqrt(dot(z,z)*dot(end,end))/norm;
    sensitivity=min(1.e12,1.+gain*sensitivity);
    let num=minus+mul(plus,r);
    r=mul(num,vec2<f32>(den.x,-den.y))/norm;
    t=t*(4.*dot(z,z)/norm);
    end=z;
    if (j==first) {break;}
    let p=atten(data.w);
    t=t*p;
    sensitivity=1.+sensitivity*p;
    r=mul(r,p*phase(data.z));
  }
  if (sensitivity>4096.) {quality=0.;}
  else if (sensitivity>512.) {quality=min(quality,1.e-7);}
  return vec3<f32>(dot(r,r),t*exitIndex/end.x,quality);
}

@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id:vec3<u32>) {
  let w=id.x;
  if (w>=stack.points) {return;}
  let stop=i32(stack.films)+1;
  if (stack.mixed==0u) {
    let v=scatter(0,stop,w);
    outputRows[w]=vec4<f32>(v.x,v.y,1.-v.x-v.y,v.z);
    return;
  }
  // [R->, T->, R<-, T<-] after successively adjoining each optical
  // block. Before each join, the separating spacer attenuates one pass
  // by p and a round trip by p^2.
  var total=vec4<f32>(0.);
  var p=1.;
  var begin=0;
  var quality=1.;
  for(var j=1; j<=stop; j++){
    let medium=atLayer(j,w);
    if (j<stop && medium.z > -4.) {continue;}
    let f=scatter(begin,j,w);
    let b=scatter(j,begin,w);
    quality=min(quality,min(f.z,b.z));
    if(begin==0){
      total=vec4<f32>(f.xy,b.xy);
    }else{
      let d=1.-total.z*p*p*f.x;
      quality=min(quality,d*d);
      if (!(d>0.)) {quality=0.;break;}
      total=vec4<f32>(
        total.x+total.y*total.w*f.x*p*p/d,
        total.y*p*f.y/d,
        b.x+f.y*b.y*total.z*p*p/d,
        b.y*p*total.w/d
      );
    }
    p=atten(medium.w);
    begin=j;
  }
  outputRows[w]=vec4<f32>(total.x,total.y,1.-total.x-total.y,quality);
}
`

const pipelines=new WeakMap()
const invalid=msg=>{throw new RangeError(msg)}
function checkAbort(signal){
  if (signal?.aborted) throw signal.reason || new DOMException('Расчёт остановлен','AbortError')
}
function layout(spec,pack){
  const ws=spec?.wavelengths, layers=spec?.layers
  if(!Array.isArray(ws)||!ws.length||ws.length>5001)invalid('Для TMM задайте 1–5001 длину волны.')
  if(!Array.isArray(layers)||!layers.length||layers.length>100)invalid('Для TMM задайте 1–100 плоских слоёв.')
  if(ws.some(v=>!Number.isFinite(v)||v<=0))invalid('Длины волн должны быть положительными значениями в нм.')
  const inputBytes=16*(1+ws.length*layers.length), rowBytes=16*ws.length
  const buffer=pack?new ArrayBuffer(inputBytes):null
  const values=pack?new Float32Array(buffer):null
  let mixed=false,absorbing=false
  const tau=Math.PI*2
  for(let j=0;j<layers.length;j++){
    const layer=layers[j]
    if(layer?.shape!=='film')invalid('Оптическая матрица применима к сплошным плёнкам. Для островков выберите Meep.')
    if(!Number.isFinite(layer.thickness)||layer.thickness<=0)invalid('Проверьте толщину слоя '+(j+1)+' в нм.')
    if(!Array.isArray(layer.nk)||layer.nk.length!==ws.length)invalid('В слое '+(j+1)+' нужны n и k для каждой длины волны.')
    const spacer=!!layer.incoherent
    mixed ||= spacer
    for(let i=0;i<ws.length;i++){
      const pair=layer.nk[i], n=pair?.[0], k=pair?.[1]
      if(!Array.isArray(pair)||pair.length!==2||!Number.isFinite(n)||!Number.isFinite(k)||
          n<0||k<0||n>1e8||k>1e8||Math.max(n,k)<1e-8||(spacer&&n<1e-8)){
        invalid('Слой '+(j+1)+', λ = '+ws[i]+' нм. Нужны корректные пассивные n, k. Для толстого разделителя требуется n > 0.')
      }
      if(spacer&&k>1e-4)absorbing=true
      const scale=2*layer.thickness/ws[i]
      const turns=scale*n
      if(!Number.isFinite(scale)||(!spacer&&turns>1e10))invalid('Для этой оптической толщины требуется усреднение фазы в толстом слое.')
      if(!pack)continue
      const offset=4*(1+j*ws.length+i)
      values[offset]=n
      values[offset+1]=k
      // Reduce in JS double precision BEFORE the conversion to f32. For
      // a millimetre plate, direct f32 phase formation visibly shifts fringes.
      values[offset+2]=spacer?-5:tau*(turns-Math.round(turns))
      values[offset+3]=k===0?0:Math.min(90,tau*scale*k)
    }
  }
  if(buffer)new Uint32Array(buffer,0,4).set([ws.length,layers.length,Number(mixed),0])
  return {inputBytes,rowBytes,buffer,absorbing}
}

export function planTMM(spec){
  const {inputBytes,rowBytes}=layout(spec,false)
  return {bytes:inputBytes+2*rowBytes,maxBuffer:Math.max(inputBytes,rowBytes)}
}

async function makePipeline(device){
  const module=device.createShaderModule({label:'Optics TMM · WGSL',code:WGSL})
  if(module.getCompilationInfo){
    const info=await module.getCompilationInfo()
    const errors=info.messages.filter(m=>m.type==='error')
    if(errors.length)throw Error('WGSL TMM · '+errors.map(m=>m.lineNum+' '+m.message).join(' / '))
  }
  return device.createComputePipelineAsync({
    label:'Optics TMM · спектр',layout:'auto',compute:{module,entryPoint:'solve'}
  })
}
function pipelineFor(device){
  if(!pipelines.has(device)){
    const pending=makePipeline(device).catch(e=>{pipelines.delete(device);throw e})
    pipelines.set(device,pending)
  }
  return pipelines.get(device)
}

export async function gpuTMM(device,spec,{progress,signal}={}){
  checkAbort(signal)
  if(!device?.queue||!device?.createComputePipelineAsync)throw Error('Для расчёта TMM требуется устройство WebGPU.')
  const tell=(f,txt)=>{progress?.(f,txt);checkAbort(signal)}
  tell(0,'Подготовка оптических констант')
  const {inputBytes,rowBytes,buffer,absorbing}=layout(spec,true)
  const {wavelengths}=spec,groups=Math.ceil(wavelengths.length/64)
  if(Math.max(inputBytes,rowBytes)>Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize)||
     groups>device.limits.maxComputeWorkgroupsPerDimension)throw Error('Сетка TMM превышает ограничения устройства WebGPU.')
  tell(.12,'Подготовка шейдера TMM')
  const pipeline=await pipelineFor(device)
  tell(.30,'Передача слоёв на GPU')
  const buffers=[]
  const alloc=(label,size,usage)=>{
    const b=device.createBuffer({label,size,usage})
    buffers.push(b)
    return b
  }
  let readback
  try {
    // No await while error scopes are on the device, so parallel clients
    // sharing a device cannot accidentally pop one another's scopes.
    device.pushErrorScope('out-of-memory')
    device.pushErrorScope('validation')
    let errors
    try {
      const input=alloc('TMM · n, k, фаза и потери',inputBytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST)
      const out=alloc('TMM · R, T, A',rowBytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC)
      readback=alloc('TMM · чтение',rowBytes,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST)
      const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:input}},{binding:1,resource:{buffer:out}}
      ]})
      device.queue.writeBuffer(input,0,buffer)
      const encoder=device.createCommandEncoder({label:'TMM · спектр'})
      const pass=encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0,bind)
      pass.dispatchWorkgroups(groups)
      pass.end()
      encoder.copyBufferToBuffer(out,0,readback,0,rowBytes)
      device.queue.submit([encoder.finish()])
    }finally{
      errors=Promise.all([device.popErrorScope(),device.popErrorScope()])
    }
    tell(.60,'Расчёт спектра TMM на GPU')
    const failure=(await errors).find(Boolean)
    if(failure)throw Error('WebGPU TMM · '+failure.message)
    checkAbort(signal)
    await readback.mapAsync(GPUMapMode.READ)
    tell(.9,'Проверка спектра')
    const raw=new Float32Array(readback.getMappedRange())
    const rows=[],warnings=[]
    let negative=false,ill=false
    for(let i=0;i<wavelengths.length;i++){
      const R=raw[i*4],T=raw[i*4+1],A=raw[i*4+2],quality=raw[i*4+3]
      if(!Number.isFinite(R+T+A+quality)||quality<1e-12||Math.abs(1-R-T-A)>1e-4||
         (!absorbing&&(Math.min(R,T,A)<-5e-4||Math.max(R,T,A)>1.0005)))
        throw Error('TMM на GPU при '+wavelengths[i]+' нм. Точности float32 недостаточно или вычисление не завершено. Проверьте эту точку в TMM на CPU.')
      ill ||= quality<1e-6
      negative ||= Math.min(R,T,A)<-1e-5
      rows.push({wavelength:wavelengths[i],R,T,A})
    }
    if(absorbing)warnings.push('Потери в толстом разделителе. Суммирование интенсивностей на его границах приближённое.')
    if(ill)warnings.push('Вблизи узкого резонанса точность float32 ограничена. Сравните с TMM на CPU.')
    if(negative)warnings.push('Получены отрицательные коэффициенты. Проверьте оптические параметры и разделение на когерентные и толстые слои.')
    tell(1,'Спектр TMM готов')
    return {rows,done:true,warnings}
  }finally{
    if(readback?.mapState==='mapped')readback.unmap()
    for(const b of buffers)b.destroy()
  }
}
