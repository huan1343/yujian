"""Local, single-user web app. No third-party packages needed."""
import argparse, json, os, sqlite3, threading, webbrowser
from contextlib import closing
from datetime import datetime
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import core, workflow

ROOT=Path(__file__).resolve().parent
DB=ROOT/'data'/'workspace.sqlite3'
LOCK=threading.RLock()

def load():
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS workspace (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
        db.commit()
        row=db.execute('SELECT payload FROM workspace WHERE id=1').fetchone()
    return json.loads(row[0]) if row else {'title':'未命名研判项目','records':[],'analysis':{},'reviews':{},'history':[],'sample':False}

def save(state):
    with closing(sqlite3.connect(DB)) as db:
        db.execute('INSERT OR REPLACE INTO workspace VALUES (1,?)',(json.dumps(state,ensure_ascii=False),))
        db.commit()

def public(state):
    core.annotate_confidence(state['records'],state['analysis'],state['reviews'])
    return dict(state,groups=core.grouped(state['records'],state['analysis'],state['reviews']),sentiments=core.record_sentiments(state['records'],state['analysis'],state['reviews']),sentiment_version=core.sentiment.VERSION,model_configured=bool(os.environ.get('YUJIAN_API_KEY')),model=os.environ.get('YUJIAN_MODEL','deepseek-flash'))

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,data,status=200,ctype='application/json; charset=utf-8'):
        raw=json.dumps(data,ensure_ascii=False).encode() if ctype.startswith('application/json') else data
        self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; script-src 'self'; connect-src 'self'; frame-ancestors 'none'");self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/api/state':
            with LOCK: self.send(public(load()))
            return
        files={'/':('index.html','text/html'),'/app.js':('app.js','text/javascript'),'/style.css':('style.css','text/css')}
        if path in files:
            name,ctype=files[path];self.send((ROOT/'web'/name).read_bytes(),ctype=ctype+'; charset=utf-8')
        else: self.send({'error':'页面不存在'},404)
    def do_POST(self):
        # Reject browser cross-origin writes to this localhost application.
        host=self.headers.get('Host',''); origin=self.headers.get('Origin')
        if host not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}') or (origin and origin not in ('http://'+host,)):
            self.send({'error':'不允许跨站请求'},403);return
        try:
            size=int(self.headers.get('Content-Length',0))
            if size<=0 or size>12_000_000: raise ValueError('请求为空或超过 12 MB。')
            body=json.loads(self.rfile.read(size))
            with LOCK:
                state=load(); path=urlparse(self.path).path
                if path in ['/api/import','/api/sample']:
                    if path=='/api/sample':
                        body={'content':(ROOT/'sample.json').read_text(encoding='utf-8'),'filename':'sample.json','title':'澄光 S1 新品争议研判'}
                    records=core.parse_records(body.get('content',''),body.get('filename',''))
                    state={'title':str(body.get('title') or '导入数据研判')[:100],'records':records,'analysis':{},'reviews':{},'history':[],'sample':path=='/api/sample'}
                    state['analysis']=workflow.analyze(records)
                elif path=='/api/analyze':
                    if not state['records']: raise ValueError('请先导入数据。')
                    state['analysis']=workflow.analyze(state['records'],body.get('mode','offline'));state['reviews']={};state['history']=[]
                elif path=='/api/ask':
                    core.annotate_confidence(state['records'],state['analysis'],state['reviews'])
                    question=str(body.get('question',''))[:2000]
                    answer=workflow.ask(state['records'],state['analysis'],question,str(body.get('topic','')),state['reviews'])
                    state['history'].append(answer);state['history']=state['history'][-30:];save(state);self.send(answer);return
                elif path=='/api/review':
                    if body.get('id') not in {x['id'] for x in state['analysis'].get('items',[])}: raise ValueError('观点片段不存在。')
                    if body.get('status') not in ['待复核','已确认','排除']: raise ValueError('复核状态无效。')
                    state['reviews'][body['id']]={'status':body['status'],'note':str(body.get('note',''))[:1000],'time':datetime.now().astimezone().isoformat()}
                elif path=='/api/clear': state={'title':'未命名研判项目','records':[],'analysis':{},'reviews':{},'history':[],'sample':False}
                else: self.send({'error':'接口不存在'},404);return
                save(state);self.send(public(state))
        except (ValueError,TypeError,KeyError) as e: self.send({'error':str(e)},400)
        except Exception: self.send({'error':'操作失败，原有数据保持不变。请检查配置或重试。'},500)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8765);parser.add_argument('--no-browser',action='store_true');args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Yujian ready: http://127.0.0.1:{args.port}',flush=True)
    if not args.no_browser: threading.Timer(0.8,lambda:webbrowser.open(f'http://127.0.0.1:{args.port}')).start()
    try: server.serve_forever()
    except KeyboardInterrupt: server.server_close()
