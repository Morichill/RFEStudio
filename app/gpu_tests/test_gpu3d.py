"""Numerical comparison of the independent periodic 3D shader vs Meep and optical TMM.

Run with Python, Playwright and a WebGPU browser. The --swiftshader flag
is explicit and limited to this local test server. No CPU fallback during
normal application runs.
"""
import argparse
import json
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
        elif self.path=='/gpu3d.js':
            content=(BASE/'ui/gpu3d.js').read_bytes()
            mime='text/javascript'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        self.wfile.write(content)
    def log_message(self,*a):pass


JSINIT="""
async soft=>{
 const a=await navigator.gpu?.requestAdapter(soft ? {forceFallbackAdapter:true}:{});
 if(!a)throw Error('WebGPU unavailable');
 if(!soft && (a.info?.isFallbackAdapter || /swiftshader|llvmpipe/i.test([a.info?.architecture,a.info?.description].join(' '))))throw Error('A hardware adapter is required without --swiftshader');
 const d=await a.requestDevice()
 window.errors=[];
 d.onuncapturederror=e=>errors.push(e.error.message);
 const {gpu3D,plan3D}=await import('/gpu3d.js');
 window.calculate=async s=>{
   const layout=plan3D(s),p=[];
   if(layout.bytes!==64+2*layout.maxBuffer+64*(s.px*s.py/(s.dx*s.dx)+1))
     throw Error('Memory plan mismatch')
   const r=await gpu3D(d,s,{progress:x=>p.push(x)});
   if(!r.done || p.at(-1)!==1 || p.some((q,i)=>i>0&&q<p[i-1]))throw Error('Progress mismatch')
   return r.rows
 }
 window.checks=async s=>{
   let invalid=[{dx:0},{px:600},{pol:"Ez"},{r:0},{wavelengths:[0]},{layers:[]},{dx:60},{pml:1e6},
     ...[{nk:[[1,-.01]]},{incoherent:true},{shape:'unknown'},{thickness:-1}].map(m=>({layers:[{...s.layers[0],...m}]}))]
   for(let ii of invalid){
     let ok=false;try{plan3D({...s,...ii})}catch{ok=true}
     if(!ok)throw Error('unexpected input accepted')
   }
   for(let limit of [0,.25,1]){
     const ctrl=new AbortController()
     let err=null
     try{await gpu3D(d,s,{signal:ctrl.signal,progress:q=>{if(q>=limit)ctrl.abort()}})}catch(e){err=e.name}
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

                cases=json.loads((BASE/'gpu_tests/meep_islands.json').read_text())
                maximum=0
                rows={}
                for spec,reference in cases:
                    name=(spec['layers'][0]['shape'],spec['pol'])
                    got,=p.evaluate('s=>calculate(s)',spec)
                    worst=max(abs(got[k]-reference[k]) for k in 'RTA')
                    print(name,got,'Meep max |Δ|=',worst,flush=True)
                    assert worst<.003
                    rows[name]=got
                    maximum=max(worst,maximum)
                assert max(abs(rows['circle','Ex'][k]-rows['circle','Ey'][k]) for k in 'RTA')<1e-5
                assert rows['ellipse','Ex']['R']-rows['ellipse','Ey']['R']>.001
                film=dict(spec,px=40,py=40,dx=10,wavelengths=[550,600],decay=12,
                          layers=[dict(shape='film',incoherent=False,thickness=120,nk=[[1.5,0],[1.7,.03]])])
                ref=optics.tmm(film,[])['rows']
                got=p.evaluate('s=>calculate(s)',film)
                assert len(got)==len(ref)==2
                delta=max(abs(g[k]-r[k]) for g,r in zip(got,ref) for k in 'RTA')
                print('Film TMM max |Δ|=',delta)
                assert delta<.004
                failed=p.evaluate('s=>checks(s)',film)
                assert not failed,failed
                print(f'Maximum Meep error={maximum:.9f}. Symmetry, TMM, abort and bad inputs passed.')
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
