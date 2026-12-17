"""Integration check. Run from any directory with Playwright, Chromium and Python 3.11+.

    python app/gpu_tests/test_gputmm.py --swiftshader --chromium /tmp/chromium

No automatic switch to a CPU TMM solver. The reference is optics.tmm.
"""
import argparse
import math
from pathlib import Path
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import optics


class Serve(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/':
            content=b'<!doctype html><meta charset=utf-8><title>TMM WebGPU</title>'
            mime='text/html'
        elif self.path=='/gputmm.js':
            content=(BASE/'ui/gputmm.js').read_bytes()
            mime='text/javascript'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        self.wfile.write(content)
    def log_message(self,*a):pass


def make(ws,films):
    layers=[]
    for n,k,d,spacer in films:
        nk=[[n,k] for _ in ws] if not isinstance(n,str) else optics.sample({'id':n},ws)
        layers.append(dict(shape='film',thickness=d,incoherent=spacer,nk=nk))
    return dict(wavelengths=ws,layers=layers)


def cases():
    ws=list(range(400,801,2))
    yield 'air',make([550],[(1,0,500,False)])
    yield 'quarter_wave',make([600],[(1.5,0,100,False)])
    yield 'absorbing_film',make(ws,[(1.7,.15,120,False)])
    yield 'metal',make(ws,[(.4,2.1,50,False)])
    yield 'opaque',make(ws,[(.12,3,20000,False)])
    yield 'plate_coherent',make(ws,[(1.52,0,4e6,False)])
    yield 'plate_averaged',make(ws,[(1.52,0,4e6,True)])
    yield 'two_pane',make(ws,[('ec:glass',0,4e6,True),(1,0,16e6,True),('ec:glass',0,4e6,True)])
    ec=[('ec:glass',0,1e6,True),('ec:ito',0,100,False),('ec:pro1',0,200,False),
        (1.4,0,100000,True),('ec:pe1',0,75,False),('ec:ito',0,100,False),
        ('ec:glass',0,1e6,True)]
    yield 'ec_window',make(ws,ec)
    yield 'mixed_ends',make(ws,[(2.4,.001,80,False),*ec,(1.6,.02,120,False)])
    yield 'real_semiconductor',make(ws,[('main/SiO2/Malitson',0,120,False),('main/Si/Franta-300K',0,10000,False)])
    r=random.Random(137)
    for count in (2,5,17,100):
        for mixed in (False,True):
            films=[]
            for j in range(count):
                if mixed and j%5==1:
                    films.append((r.uniform(1.3,1.8),r.uniform(0,1e-6),r.uniform(5e4,5e6),True))
                else:films.append((r.uniform(1.2,2.8),r.uniform(0,.01),r.uniform(5,500),False))
            yield f'{"mixed" if mixed else "coherent"}_{count}',make(ws,films)
    yield 'bragg_20',make(ws,[(2.1,0,550/8.4,False),(1.4,0,550/5.6,False)]*10)
    yield 'full_5001',make([400+i*.08 for i in range(5001)],ec)


JSINIT="""
async () => {
  const {gpuTMM,planTMM}=await import('/gputmm.js');
  const a=await navigator.gpu?.requestAdapter();
  if(!a)throw Error('WebGPU adapter unavailable');
  const dev=await a.requestDevice();
  window.exceptions=[];
  dev.addEventListener('uncapturederror',e=>exceptions.push(String(e.error.message)));
  window.compute=async (spec)=>{
    let progress=[];
    const plan=planTMM(spec), start=performance.now();
    const res=await gpuTMM(dev,spec,{progress:(v,s)=>progress.push(v)});
    let ms=performance.now()-start;
    if(!res.done||progress.length<2||progress.at(-1)!==1||progress.some((n,i)=>i>0&&n<progress[i-1]))throw Error('invalid progress');
    const data=spec.wavelengths.length*16, inputs=spec.layers.length*data+16;
    if(plan.bytes!==inputs+2*data||plan.maxBuffer!==inputs)throw Error('invalid plan');
    return {rows:res.rows, ms, warnings:res.warnings}
  };
  window.checkErrors=async ()=>{
    let data={wavelengths:[600],layers:[{shape:'film',thickness:100,nk:[[1.5,0]]}]};
    for(let d of [null,{}, {...data,wavelengths:[0]}, {...data,layers:[]},
      ...[{shape:'circle'},{thickness:-1},{nk:[]},{nk:[[1,-.1]]},{nk:[[NaN,0]]},
        {nk:[[Infinity,0]]},{nk:[[0,1]],incoherent:true}].map(x=>({...data,layers:[{...data.layers[0],...x}]}))]){
       let caught=false;
       try{planTMM(d)}catch{caught=true}if(!caught)throw Error('Accepted invalid input');
    }
    for(let stopAt of [0,.12,.6,.9]){
      const ctrl=new AbortController();let caught=false;
      if(stopAt===0)ctrl.abort();
      try{await gpuTMM(dev,data,{signal:ctrl.signal,progress:n=>{if(n>=stopAt)ctrl.abort()}})}
      catch(e){if(e.name!=='AbortError')throw e;caught=true}
      if(!caught)throw Error('Abort ignored');
    }
    await Promise.all([compute(data),compute(data),compute(data)]);
    await dev.queue.onSubmittedWorkDone();
    return exceptions;
  };
  return [a.info?.vendor,a.info?.architecture,a.info?.description,a.info?.isFallbackAdapter]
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
                print('Chromium',b.version,'adapter',p.evaluate(JSINIT),flush=True)
                maximum=0
                points=0
                for name,spec in cases():
                    ref=optics.tmm(spec,[])['rows']
                    got=p.evaluate('spec=>compute(spec)',spec)
                    assert len(got['rows'])==len(ref)
                    assert all(q['wavelength']==r['wavelength'] for q,r in zip(got['rows'],ref))
                    errors=[abs(q[k]-r[k]) for q,r in zip(got['rows'],ref) for k in 'RTA']
                    assert all(math.isfinite(x) for x in errors)
                    e=max(errors)
                    print(f"{name:23s} wavelengths {len(ref):>5d}  max error {e:.5g}  WebGPU {got['ms']:8.2f} ms",flush=True)
                    maximum=max(maximum,e)
                    points+=len(ref)
                # A defect between two 16-layer Bragg mirrors. At its
                # resonance f32 is unreliable even if no denominator is tiny.
                pair=[(2.4,0,550/9.6,False),(1.4,0,550/5.6,False)]
                cavity=make([550],pair*8+pair[::-1]*8)
                msg=p.evaluate('async spec=>{try{await compute(spec);return ""}catch(e){return e.message}}',cavity)
                assert 'float32' in msg,msg
                print('Ill-conditioned cavity correctly rejected')
                errors=p.evaluate('()=>checkErrors()')
                assert not errors,errors
                print('Validation, cancellation, concurrent calls OK')
                print(f'{points} wavelengths. Peak absolute discrepancy {maximum:.6g}')
                assert maximum<5e-5,maximum
            finally:b.close()
    finally:
        http.shutdown()
        http.server_close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--swiftshader',action='store_true',help='Use software Vulkan in a local test browser')
    parser.add_argument('--chromium',default=None,help='Path to Chromium executable')
    check(parser.parse_args())
