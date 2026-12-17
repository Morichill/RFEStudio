"""Numerical comparison of the independent Yee shader and the optical TMM.

Run with Python, Playwright and a WebGPU browser. The --swiftshader flag
is explicit and limited to this local test server. No CPU fallback during
normal application runs.
"""
import argparse
from pathlib import Path
import sys
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import optics


class Serve(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/':
            content=b'<!doctype html><meta charset=utf-8><title>Yee WebGPU</title>'
            mime='text/html'
        elif self.path=='/gpufdtd.js':
            content=(BASE/'ui/gpufdtd.js').read_bytes()
            mime='text/javascript'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        self.wfile.write(content)
    def log_message(self,*a):pass


def setup(ws,nks,dx=2.,**params):
    s=dict(wavelengths=ws,layers=[],r=160,t=160,pad=180,pml=320,dx=dx,decay=20,pol='Ex')
    for mat,d in nks:
        nk=optics.sample({'id':mat},ws) if isinstance(mat,str) else [mat]*len(ws)
        s['layers'].append(dict(name='film',shape='film',thickness=d,nk=nk,incoherent=False))
    s.update(params)
    return s


def examples():
    yield 'air', setup([600],[((1,0),120)]), 1e-6
    yield 'quarter-wave', setup([600],[((1.5,0),100)]), .00025
    for step in (5,2,1):
        yield 'lossy dx'+str(step),setup([600],[((1.7,.15),120)],dx=step), .0005
    yield 'metal',setup([450,600,720],[((.4,2.),120)]),.00065
    yield 'subunit n',setup([500,750],[((.85,0.),130)]),.0007
    yield 'stack',setup([465,532,648,720],[('main/SiO2/Malitson',120),('ec:ito',60)]),.0015
    yield 'fractional',setup([500,600,700],[((1.62,.021),75.5),((1.71,.003),66.2)]),.0015
    yield 'alternative R/T',setup([600],[((1.7,.15),120)],r=240,t=360,pol='Ey'),.0005
    yield 'second batch',setup(list(range(470,504)),[((1.5,0),120)],dx=6,decay=8),.002


JSINIT="""
async soft=>{
 const a=await navigator.gpu?.requestAdapter(soft ? {forceFallbackAdapter:true}:{});
 if(!a)throw Error('WebGPU unavailable');
 if(!soft && (a.info?.isFallbackAdapter || /swiftshader|llvmpipe/i.test([a.info?.architecture,a.info?.description].join(' '))))throw Error('A hardware adapter is required without --swiftshader');
 const d=await a.requestDevice()
 window.errors=[];
 d.onuncapturederror=e=>errors.push(e.error.message);
 const {gpuFDTD,planFDTD}=await import('/gpufdtd.js');
 window.calculate=async s=>{
   const layout=planFDTD(s),p=[];
   if(layout.bytes!==32+(40*layout.cells+144)*layout.batch||layout.maxBuffer!==24*layout.cells*layout.batch)
     throw Error('Memory plan mismatch')
   const r=await gpuFDTD(d,s,{progress:x=>p.push(x)});
   if(!r.done || p.at(-1)!==1 || p.some((q,i)=>i>0&&q<p[i-1]))throw Error('Progress mismatch')
   return {rows:r.rows,shared:layout.shared}
 }
 window.checks=async s=>{
   let invalid=[{dx:0},{r:0},{wavelengths:[0]},{layers:[]},{dx:60},{pml:1e6},
     ...[{nk:[[1,-.01]]},{incoherent:true},{shape:'sphere'},{thickness:-1}].map(m=>({layers:[{...s.layers[0],...m}]}))]
   for(let ii of invalid){
     let ok=false;try{planFDTD({...s,...ii})}catch{ok=true}
     if(!ok)throw Error('unexpected input accepted')
   }
   for(let limit of [0,.25,1]){
     const ctrl=new AbortController()
     let err=null
     try{await gpuFDTD(d,s,{signal:ctrl.signal,progress:q=>{if(q>=limit)ctrl.abort()}})}catch(e){err=e.name}
     if(err!=='AbortError')throw Error('Incorrect abort handling: '+err)
   }
   await d.queue.onSubmittedWorkDone();
   return errors;
 }
 return [a.info?.vendor,a.info?.architecture,a.info?.description]
}
"""

def check(args):
    from playwright.sync_api import sync_playwright
    http=ThreadingHTTPServer(('127.0.0.1',0),Serve)
    threading.Thread(target=http.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as pw:
            flags=[]
            if args.swiftshader:
                flags=['--enable-unsafe-webgpu','--enable-unsafe-swiftshader',
                  '--use-angle=swiftshader','--use-vulkan=swiftshader','--enable-features=Vulkan',
                  '--disable-vulkan-surface']
            b=pw.chromium.launch(executable_path=args.chromium,args=flags)
            try:
                p=b.new_page()
                p.on('console',lambda msg:print('Browser:',msg.text) if msg.type=='error' else None)
                p.goto('http://127.0.0.1:'+str(http.server_port)+'/')
                print('Chromium',b.version,'adapter',p.evaluate(JSINIT,args.swiftshader),flush=True)
                maximum=points=0
                errors=[]
                modes=set()
                for name,spec,tolerance in examples():
                    reference=optics.tmm(spec,[])['rows']
                    got=p.evaluate('spec=>calculate(spec)',spec)
                    assert len(got['rows'])==len(reference)
                    assert all(a['wavelength']==b['wavelength'] for a,b in zip(got['rows'],reference))
                    worst=max(abs(a[k]-b[k]) for a,b in zip(got['rows'],reference) for k in 'RTA')
                    print(f'{name:17s} {len(reference):2d} points, max |Δ|={worst:.9f}',flush=True)
                    assert worst<tolerance,(name,tolerance,worst)
                    modes.add(got['shared'])
                    maximum=max(worst,maximum)
                    points+=len(reference)
                    if name.startswith('lossy dx'):errors.append(worst)
                assert errors[0]>errors[1]>errors[2]
                assert modes=={True,False}
                failed=p.evaluate('s=>checks(s)',setup([550],[((1.5,0),100)],dx=5))
                assert not failed,failed
                print(f'{points} points, maximum error={maximum:.9f}. Both memory paths, abort and bad inputs passed.')
            finally:
                b.close()
    finally:
        http.shutdown()
        http.server_close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--swiftshader',action='store_true')
    parser.add_argument('--chromium')
    check(parser.parse_args())
