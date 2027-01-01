"""Loopback-only desktop API. Python 3.11+ and PyMeep for FDTD."""
import argparse, importlib.util, json, os, subprocess, sys, tempfile, threading, uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from optics import BASE, EC_META, spec, tmm, sample, ri
from glass_src import glass
import solver, capacity, studies
import platform
import time
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
def physics():
    file=BASE/'data'/'physics.json'
    return json.loads(file.read_text('utf8')) if file.exists() else []


# Embedded CPython ignores PYTHON* variables. Pass UTF-8 explicitly.
def worker_args(*args):
    return [sys.executable, '-X', 'utf8', '-B', *args]


worker_flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
MIN_TESTS=550
state=Path(os.environ.get('OPTICS_HOME',str(Path.home()/'.optics-studio')))
state.mkdir(parents=True,exist_ok=True)
scheduler=capacity.Scheduler(state)
legacy=state/'session.json'
previous=state/'session-v2.json'
current=state/'session-v3.json'
def restore():
    file = current if current.is_file() else previous if previous.is_file() else legacy
    if not file.is_file():
        return None
    try:
        return json.loads(file.read_text('utf8'))
    except (OSError,ValueError):
        return {'error':'session'}

lock=threading.RLock()
selftest_lock=threading.Lock()
job={}
has_meep=importlib.util.find_spec('meep') is not None

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def read_result(path):
    # Windows can deny a concurrent read during the worker's atomic replace.
    for attempt in range(10):
        try:
            return json.loads(path.read_text('utf8'))
        except FileNotFoundError:
            return dict(rows=[], done=False, progress=0, stage='Загрузка расчётного модуля')
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.04)


def poll(token=None):
    with lock:
        if token is not None and job.get('token')!=token:
            raise ValueError('Это исследование уже завершено или заменено другим.')
        if not job: return dict(done=True,error='Нет текущей задачи',rows=[])
        if 'static' in job: return job['static']
        process=job['process']
        f=job['file']
        code=process.poll()
        data=read_result(f)
        # A final JSON may precede process teardown and release of its reservation.
        if token and code is None and data.get('done'):
            try:code=process.wait(timeout=.12)
            except subprocess.TimeoutExpired:
                return dict(done=False,stage='Завершение расчёта',progress=1,token=token)
        if job.get('cancel'):
            data.update(done=True,error='Остановлено пользователем')
        elif code is not None and (code or not data.get('done')) and not data.get('error'):
            data.update(done=True,error='Вычислительный процесс завершился с кодом '+str(code)+'\n'+job['log'].read_text('utf8',errors='replace')[-1200:])
        if data.get('error'): data['done']=True
        data['warnings']=list(dict.fromkeys(job['notes']+data.get('warnings',[])))
        if 'token' in job:
            data['token']=job['token']
            if 'value' in data:
                v=data['value']
                v['warnings']=list(dict.fromkeys(data['warnings']+v.get('warnings',[])))
        return data

def stop(token=None):
    with lock:
        if token is not None and job.get('token')!=token:
            raise ValueError('Это исследование уже завершено.')
        if 'process' in job and job['process'].poll() is None:
            job['cancel']=True
            job['process'].terminate()
            try: job['process'].wait(timeout=2)
            except subprocess.TimeoutExpired:
                job['process'].kill()
                job['process'].wait(timeout=3)
        if token is not None: return dict(done=True)
        return poll()

def launch_study(kind,data):
    with lock:
        if 'process' in job and job['process'].poll() is None:
            raise ValueError('Уже идёт расчёт. Дождитесь окончания или остановите его.')
        rcwa=kind=='volume' and data.get('options',{}).get('lab',{}).get('kind')=='rcwa'
        if kind=='rf_network':
            s,notes = {},[]
        elif rcwa:
            s,notes=dict(wavelengths=data['project']['wavelengths']),[]
        elif kind == 'pulse_train':
            p=data['project']
            options = data['options']
            s = dict(project=p, materials=data.get('materials',{}),
                     laser=options['laser'], physics=options['physics'])
            notes = []
        else:
            p=data['project']
            if kind in ('photons', 'ttm', 'convergence', 'processing'):
                p = dict(p, wavelengths=[data['options']['laser']['wavelength']])
            s,notes=spec(p,data.get('materials',{}))
            s['mode']=p['mode']
        if not rcwa and (kind in ('volume','nearfield','refine') or (kind=='design' and s['mode']=='meep')) and not has_meep:
            raise ValueError('Для запуска этой задачи нужен PyMeep.')
        tmp=tempfile.TemporaryDirectory(prefix='optics-study-')
        path=Path(tmp.name)
        try:
            atomic(path/'input.json',dict(kind=kind,spec=s,options=data.get('options',{})))
            with open(path/'log','wb') as log:
                process=subprocess.Popen(worker_args('-u',str(BASE/'studies.py')), creationflags=worker_flags,
                    cwd=path,stdout=log,stderr=subprocess.STDOUT,
                    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        except Exception:
            tmp.cleanup()
            raise
        job.clear()
        token=uuid.uuid4().hex
        job.update(tmp=tmp,process=process,file=path/'output.json',log=path/'log',notes=notes,token=token)
        return dict(done=False,token=token,stage=studies.LABELS[kind],progress=0)

def run(data):
    with lock:
        if 'process' in job and job['process'].poll() is None: raise ValueError('Уже идёт расчёт')
        p=data['project']
        s,notes=spec(p,data['materials'])
        if p['mode']=='tmm':
            result=tmm(s,notes)
            job.clear()
            job['static']=result
            return result
        if not has_meep: raise ValueError('Запустите сервер через Python с установленным PyMeep')
        if any(l['incoherent'] for l in s['layers']): raise ValueError('Модель содержит некогерентный слой. Выберите оптический расчёт плёнок или отключите усреднение фазы.')
        notes+=solver.validate(s)
        if solver._periodic(s):
            cells=solver._cells_z(s)*round(s['px']/s['dx'])*round(s['py']/s['dx'])
        else: cells=solver._cells_z(s)
        if cells>10000000 or solver._depth(s)/s['dx']>150000:
            raise ValueError('Слишком большая сетка для настольного режима. Для толстых стёкол используйте расчёт плёнок с усреднением фазы.')
        job.clear()
        tmp=tempfile.TemporaryDirectory(prefix='optics-')
        path=Path(tmp.name)
        atomic(path/'input.json',s)
        with open(path/'log','wb') as log:
            process=subprocess.Popen(worker_args('-u',str(BASE/'solver.py'),'input.json','output.json'), creationflags=worker_flags,
                cwd=path,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        job.update(tmp=tmp,process=process,file=path/'output.json',log=path/'log',notes=notes)
        return poll()

def selftest():
    if not selftest_lock.acquire(blocking=False):
        raise ValueError('Проверка уже запущена.')
    try:
        import re
        with tempfile.TemporaryDirectory(prefix='optics-check-') as tmp:
            result = subprocess.run(
                worker_args('-m','unittest','discover','-s',str(BASE/'tests'),'-v'), creationflags=worker_flags,
                cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=1200, encoding='utf8', errors='replace',
                env={**os.environ,'MPLBACKEND':'Agg','OPTICS_HOME':tmp,'PYTHONDONTWRITEBYTECODE':'1'})
        text=result.stdout[-50000:]
        count=re.search(r'Ran (\d+) tests?',text)
        total=int(count[1]) if count else 0
        return dict(ok=not result.returncode and total>=MIN_TESTS and 'skipped' not in text and has_meep,
                    count=total, arch=platform.machine(), log=text)
    except subprocess.TimeoutExpired:
        raise ValueError('Проверка заняла более 20 минут. Запустите тесты отдельно из PowerShell.')
    finally:
        selftest_lock.release()

def api(k,d,nbytes=0):
    # The server repeats measurement on admission. A UI estimate is never a permit.
    if k=='rcwa-example':
        names={'absorber':'RFE_Absorber_RCWA.optics.json','film':'RFE_Standard_Film.optics.json'}
        name=d.get('name','absorber')
        if not isinstance(name,str) or name not in names:
            raise ValueError('Неизвестный пример RCWA.')
        path=BASE.parent/'examples'/names[name]
        return json.loads(path.read_text('utf-8'))['settings']['volume']['config']
    if k=='rf-devices':
        from particle_gpu import library,devices
        try:
            return [name for _,name,_,_ in devices(library())]
        except OSError:
            return []
    if k=='rf-example':
        name=d.get('name')
        if name not in ('rf-matched.s2p','rf-hanger.s2p','rf-salisbury.s1p','rf-diagnostic.s2p',
                        'rf-film.s2p','rf-echo.s1p'):
            raise ValueError('Неизвестный пример Touchstone.')
        return dict(text=(BASE.parent/'examples'/name).read_text('utf-8'),filename=name)
    if k=='spectral-standard':
        from spectral_standard import analyze
        check,ticket = scheduler.check(capacity.estimate(k,d,nbytes),True)
        try:
            return dict(analyze(d),__capacity=check)
        finally:
            scheduler.release(ticket)
    if k=='lxcat-import':
        import lxcat
        _,ticket = scheduler.check(capacity.estimate('atomic-import',d,nbytes),True)
        try:
            return lxcat.preview(d)
        finally:
            scheduler.release(ticket)
    if k=='atomic-import':
        import atomic_import
        _, ticket = scheduler.check(capacity.estimate(k, d, nbytes), True)
        try:
            return atomic_import.preview(d)
        finally:
            scheduler.release(ticket)
    if k=='volume-preview':
        import volume
        with lock:
            return volume.preview(d)
    if k in studies.LABELS:
        check,ticket=scheduler.check(capacity.estimate(k,d,nbytes),True)
        try:
            with lock:
                result=launch_study(k,d)
                scheduler.track(ticket,job['process'])
                ticket=None
                return {**result,'__capacity':check}
        finally:
            if ticket:scheduler.release(ticket)
    if k=='study-poll':return poll(d['token'])
    if k=='study-stop':return stop(d['token'])
    if k=='capacity':
        return scheduler.check(capacity.estimate(d['kind'],d.get('data',{}),nbytes))
    if k=='metrics':
        return capacity.metrics(state)
    if k=='local-start':
        kind=d['kind']
        if kind not in capacity.LOCAL:raise ValueError('Неизвестный модуль')
        check,ticket=scheduler.check(capacity.estimate(kind,d,nbytes),True,120)
        return {'ticket':ticket,'__capacity':check}
    if k=='finish':
        scheduler.release(d['ticket'])
        return True
    if k=='renew':
        scheduler.renew(d['ticket'])
        return True
    if k in ('gpu-prepare','gpu-start'):
        check,ticket=scheduler.check(capacity.estimate('gpu',d,nbytes),True,120)
        if k=='gpu-start':return {'ticket':ticket,'__capacity':check}
        try:
            if d.get('cad'):
                import volume
                s,notes=volume.gpu(d['cad'],d['project']['wavelengths'])
            else:s,notes=spec(d['project'],d.get('materials',{}))
            return {'spec':s,'notes':notes,**({} if d.get('inspection') else {'__capacity':check})}
        finally:scheduler.release(ticket)
    if k in capacity.CPU:
        check,ticket=scheduler.check(capacity.estimate(k,d,nbytes),True)
        try:
            if k=='run':
                with lock:
                    result=run(d)
                    if 'process' in job:
                        scheduler.track(ticket,job['process'])
                        ticket=None
            else:
                result=_invoke(k,d)
            return {**result,'__capacity':check}
        finally:
            if ticket:scheduler.release(ticket)
    return _invoke(k,d)

def _invoke(k,d):
    if k=='rtd':
        import rtd
        return rtd.run(d)
    if k=='qfet':
        import qfet
        return qfet.run(d)
    if k=='quantum-stack':
        import quantum_stack
        return quantum_stack.run(d)
    if k=='transport':
        import transport
        return transport.run(d)
    if k=='doping':
        import profile_si
        return profile_si.run(d)
    if k=='pin':
        import photodiode
        return photodiode.run(d)

    if k=='selftest': return selftest()
    if k=='init':
        with lock:
            return dict(testCount=MIN_TESTS,physics=physics(),arch=platform.machine(),meep=has_meep,ri=ri.count(),glass=glass.count(),shelves=ri.shelves(),gs=glass.shelves(),ec=EC_META,
                        n2=ri.n2_references(),session=restore())
    if k=='inverse':
        import inverse
        return inverse.solve(d)
    if k=='laser':
        import laser
        return laser.run(d)
    if k=='charge':
        import charge
        return charge.run(d)
    if k=='impedance':
        import impedance
        return impedance.run(d)
    if k=='save':
        with lock: atomic(current,d)
        return True
    if k=='search':
        cat=glass if d.get('glass') else ri
        q=d.get('q','').strip()[:180]
        shelf=d.get('shelf','')
        return dict(total=cat.count(query=q,shelf=shelf),rows=cat.search(query=q,limit=60,offset=max(0,int(d.get('offset',0))),shelf=shelf))
    if k=='detail':
        if d.get('glass'): return glass.details(d['id'])
        if d['id'].startswith('ec:'):
            meta=next(r for r in EC_META if r['id']==d['id'])
            ws=list(range(400,12001,10))
            return dict(**meta,source='EC_window.html • описание и первоисточники во вкладке ЭХ-окно',curve=[[w/1000,*v] for w,v in zip(ws,sample(meta,ws,False)) if v])
        m=ri.details(d['id'])
        return dict(m,curve=ri.curve(d['id'],300) if m['has_n'] or m['has_k'] else [])
    if k=='sample':
        ws=d['ws']
        if len(ws)>10001: raise ValueError('Слишком много точек')
        return sample(d['mat'],ws,False)
    if k=='poll': return poll()
    if k=='stop': return stop()
    raise ValueError('Неизвестный запрос')

class Handler(BaseHTTPRequestHandler):
    def send(self,b,mime='application/json; charset=utf-8',status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self' 'unsafe-eval'; connect-src 'self'" if self.path=='/cadWorker.js' else "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'self'; object-src 'none'; base-uri 'none'")
        self.send_header('Content-Length',str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def valid(self):
        return self.headers.get('Host','').split(':')[0] in ('127.0.0.1','localhost')
    def do_GET(self):
        if not self.valid(): return self.send_error(403)
        name=urlsplit(self.path).path[1:] or 'index.html'
        path=(BASE/'ui'/name).resolve()
        ty={'.wasm':'application/wasm','.html':'text/html','.css':'text/css','.js':'text/javascript','.svg':'image/svg+xml','.json':'application/json'}
        if not path.is_relative_to(BASE/'ui') or not path.is_file() or path.suffix not in ty:
            return self.send_error(404)
        self.send(path.read_bytes(),ty[path.suffix]+('' if path.suffix=='.wasm' else '; charset=utf-8'))
    def do_POST(self):
        if not self.valid() or self.headers.get('X-Optics')!='1': return self.send_error(403)
        if self.path=='/shutdown':
            self.send(b'true')
            threading.Thread(target=self.server.shutdown).start()
            return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<=n<=96*1024**2: raise ValueError('Допустимо до 96 МБ')
            d=json.loads(self.rfile.read(n) or b'{}')
            out=api(self.path.removeprefix('/api/'),d,n)
            b=json.dumps(out,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()).encode()
        except capacity.Blocked as e:
            return self.send(json.dumps({'error':str(e),'__capacity':e.report}).encode(),status=409)
        except Exception as e:
            return self.send(json.dumps(dict(error=str(e) or type(e).__name__)).encode(),status=400)
        self.send(b)
    def log_message(self,*a): pass

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--port',type=int,default=8790)
    args=a.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        print('http://127.0.0.1:'+str(server.server_port),flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
        finally: stop()
