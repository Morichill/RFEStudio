// Compare the shared spectrum plot at the same row count in an isolated Chromium profile.
import assert from 'node:assert/strict'
import {execFileSync,spawn} from 'node:child_process'
import {once} from 'node:events'
import {mkdtemp,readFile,realpath,rm,writeFile} from 'node:fs/promises'
import {freemem,tmpdir} from 'node:os'
import {dirname,join,relative,resolve,sep,isAbsolute} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'

const root=resolve(dirname(fileURLToPath(import.meta.url)),'..')
const {values}=parseArgs({options:{
 python:{type:'string',default:process.platform==='win32'?join(root,'out','amd64','runtime','python.exe'):'python3'},
 browser:{type:'string',default:process.platform==='win32'?'C:/Program Files/Google/Chrome/Application/chrome.exe':'chromium'},
 baseline:{type:'string',default:'c5e5eeb'},
 out:{type:'string'}
}})
if(!/^[a-f0-9]{7,40}$/i.test(values.baseline))throw Error('Use a Git commit SHA for --baseline.')
const legacy=execFileSync('git',['show',values.baseline+':app/ui/common.js'],{cwd:root,encoding:'utf8'})
const first=legacy.indexOf('export function chart(')
const last=legacy.indexOf('export async function localCalculation',first)
if(first<0||last<=first)throw Error('The baseline must contain the shared chart in app/ui/common.js.')
const baselineSource=legacy.slice(first,last).replace('export function chart','function baselineChart')
if(freemem()<650*2**20)throw Error('Available RAM is below 650 MiB.')

const tempParent=await realpath(tmpdir())
const profile=await mkdtemp(join(tempParent,'rfe-chart-'))
const cwd=root,windowsHide=true
const app=spawn(values.python,['-X','utf8','-B',join(root,'app','server.py'),'--port','0'],{
 cwd,windowsHide,env:{...process.env,OPENBLAS_NUM_THREADS:'1',OPTICS_HOME:join(profile,'state')}
})
const browser=spawn(values.browser,['--headless=new','--remote-debugging-port=0','--disable-background-networking',
 '--no-first-run','--disable-gpu','--user-data-dir='+join(profile,'chrome'),'about:blank'],{cwd,windowsHide,stdio:'ignore'})
let failure,origin,socket
for(const child of [app,browser])child.on('error',error=>{failure=error})
let stdout=''
app.stdout.on('data',d=>{stdout+=d})
app.stderr.on('data',d=>process.stderr.write(d))
const delay=ms=>new Promise(resolve=>setTimeout(resolve,ms))
async function until(fn){
 for(let i=0;i<240;i++){
  if(failure)throw failure
  const found=await fn()
  if(found)return found
  await delay(250)
 }
 throw Error('Timed out while starting the benchmark.')
}

try{
 origin=await until(()=>stdout.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0])
 const port=await until(async()=>{
  try{return (await readFile(join(profile,'chrome','DevToolsActivePort'),'utf8')).split(/\r?\n/)[0]}
  catch{return null}
 })
 const tab=(await(await fetch('http://127.0.0.1:'+port+'/json/list',{signal:AbortSignal.timeout(5000)})).json()).find(x=>x.type==='page')
 socket=new WebSocket(tab.webSocketDebuggerUrl)
 await new Promise((ok,fail)=>{socket.onopen=ok;socket.onerror=fail})
 let id=0
 const pending=new Map()
 socket.onmessage=({data})=>{
  const r=JSON.parse(data),handler=pending.get(r.id)
  if(handler){pending.delete(r.id);handler(r)}
 }
 const send=(method,params={})=>new Promise((done,fail)=>{
  const key=++id
  const deadline=setTimeout(()=>{pending.delete(key);fail(Error(method+' timed out'))},90000)
  pending.set(key,r=>{clearTimeout(deadline);r.error?fail(Error(JSON.stringify(r.error))):done(r.result)})
  socket.send(JSON.stringify({id:key,method,params}))
 })
 await send('Page.navigate',{url:origin})
 const ready=`document.readyState==='complete' && location.origin===${JSON.stringify(origin)}`
 await until(async()=>(await send('Runtime.evaluate',{expression:ready,returnByValue:true})).result.value)
 const expression=`(async()=>{
  const {chart,num,colors}=await import(${JSON.stringify(origin+'/common.js')})
  ${baselineSource}
  const rows=Array.from({length:100000},(_,i)=>[i*.01,Math.sin(.003*i),Math.cos(.0021*i)])
  const runs=[]
  for(const name of ['baseline','current','current','baseline']){
   const box=document.createElement('div')
   box.style.cssText='position:fixed;left:245px;top:110px;width:916px;height:370px;background:white;z-index:2000'
   document.body.append(box)
   let readout
   const start=performance.now()
   ;(name==='baseline'?baselineChart:chart)(box,rows,['A','B'],false,row=>{readout=row[0]})
   const initial_ms=performance.now()-start
   const can=box.querySelector('canvas[role=slider]')||box.querySelector('canvas')
   const rect=can.getBoundingClientRect()
   const deliver=j=>can.dispatchEvent(new MouseEvent('pointermove',{clientX:rect.left+73+(j*53)%800,clientY:rect.top+48,bubbles:true}))
   deliver(0)
   const previous=readout
   for(let j=1;j<4;j++)deliver(j)
   if(previous===readout)throw Error(name+' did not move the cursor')
   const begin=performance.now()
   for(let j=4;j<44;j++)deliver(j)
   runs.push({name,initial_ms,pointer_ms:performance.now()-begin,points:rows.length,moves:40})
   box._observer?.disconnect()
   box.remove()
  }
  return runs
 })()`
 const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true})
 if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description??r.exceptionDetails.text)
 const result={baseline:values.baseline,runs:r.result.value}
 assert.equal(result.runs.length,4)
 const data=JSON.stringify(result,null,2)+'\n'
 if(values.out)await writeFile(values.out,data,{flag:'wx'})
 process.stdout.write(data)
} finally {
 socket?.close()
 if(origin)await fetch(origin+'/shutdown',{method:'POST',headers:{'X-Optics':'1'},signal:AbortSignal.timeout(5000)}).catch(()=>{})
 await Promise.all([browser,app].map(async child=>{
  if(child.exitCode!==null||child.signalCode!==null||!child.pid)return
  const stopped=once(child,'exit')
  child.kill()
  await Promise.race([stopped,delay(2000)])
 }))
 const target=await realpath(profile)
 const path=relative(tempParent,target)
 if(path.startsWith('rfe-chart-')&&!path.includes(sep)&&!isAbsolute(path))
  await rm(target,{recursive:true,force:true,maxRetries:5,retryDelay:200})
}
