"""Private local research web prototype; run inside a Slurm compute allocation.

Loopback only, no external dependencies beyond search_ep. Not a public service.
"""
import argparse
import json
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from search_ep import SearchEngine

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenPriorArt | Research search</title>
<style>
*{box-sizing:border-box}body{font:16px system-ui;color:#172b42;background:#f4f7fa;margin:0}
main{max-width:920px;margin:auto;padding:36px 20px}h1{font-size:30px;margin-bottom:4px}
small,p{color:#53677b}textarea,select,button{font:inherit;border:1px solid #c5d0dc;border-radius:8px;padding:12px}
textarea{width:100%;min-height:110px;resize:vertical}button{background:#153f68;color:white;cursor:pointer}
article{background:white;border:1px solid #dce5ed;border-radius:10px;padding:20px;margin:12px 0}
h2{font-size:18px;margin:8px 0}.controls{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}
</style><main><h1>OpenPriorArt</h1><p>Private research prototype · EP week 49, 2026 · English technical text</p>
<form id="search"><label for="q">Describe an invention</label><textarea id="q" maxlength="16000" required></textarea>
<div class="controls"><select id="mode" aria-label="Search mode"><option value="multi">Multi-view</option><option value="abstract">Abstract</option><option value="claims">Claims</option><option value="combined">Combined</option></select>
<select id="k" aria-label="Result count"><option>5</option><option selected>10</option><option>20</option></select><button>Search patents</button></div></form>
<p id="status" role="status"></p><section id="results"></section>
<p>One weekly delivery only. Similarity is not a probability or a legal novelty finding. Queries are processed locally.</p>
<script>
const form=document.getElementById('search'), results=document.getElementById('results'), status=document.getElementById('status');
function node(tag,text){const e=document.createElement(tag);e.textContent=text;return e}
form.addEventListener('submit',async e=>{e.preventDefault();results.replaceChildren();status.textContent='Searching…';const b=form.querySelector('button');b.disabled=true;
try{const r=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json','X-OPA-Token':'__TOKEN__'},body:JSON.stringify({query:document.getElementById('q').value,mode:document.getElementById('mode').value,top_k:Number(document.getElementById('k').value)})});
const d=await r.json();if(!r.ok)throw Error(d.error||'Search failed');status.textContent=d.results.length+' results · '+d.elapsed_seconds.toFixed(3)+' s';
d.results.forEach((v,i)=>{const a=node('article','');a.append(node('small',String(i+1)+' · '+v.publication_id),node('h2',v.title),node('p',v.abstract_excerpt||'English abstract unavailable'),node('small','RRF '+v.rrf_score.toFixed(5)+' · '+Object.entries(v.views).map(([k,x])=>k+': rank '+x.rank).join(' | ')));results.append(a)})}
catch(err){status.textContent=err.message}finally{b.disabled=false}});
</script></main></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    engine=SearchEngine(args.index,args.device)
    token=secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def send(self,status,data,kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type",kind+"; charset=utf-8")
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("X-Frame-Options","DENY")
            self.end_headers()
            self.wfile.write(data)

        def json(self,status,obj):
            self.send(status,json.dumps(obj,ensure_ascii=False).encode())

        def do_GET(self):
            if self.path=="/health":
                self.json(200,{"status":"ready","source":engine.manifest["source"]})
            elif self.path=="/":
                self.send(200,PAGE.replace("__TOKEN__",token).encode(),"text/html")
            else:
                self.json(404,{"error":"Not found"})

        def do_POST(self):
            if self.path!="/api/search":
                return self.json(404,{"error":"Not found"})
            if not secrets.compare_digest(self.headers.get("X-OPA-Token",""),token):
                return self.json(403,{"error":"Open the local interface first"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=100000:
                    raise ValueError("Invalid request length")
                d=json.loads(self.rfile.read(n))
                if not isinstance(d,dict) or not isinstance(d.get("query"),str):
                    raise ValueError("Expected query string")
                result=engine.search(d["query"],int(d.get("top_k",10)),d.get("mode","multi"))
                self.json(200,result)
            except (ValueError,TypeError,KeyError):
                self.json(400,{"error":"Invalid search request"})
            except Exception:
                self.json(500,{"error":"Search failed; inspect local process"})

    server=HTTPServer(("127.0.0.1",args.port),Handler)
    print(f"Ready at http://127.0.0.1:{args.port} on this compute node",flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__=="__main__":
    main()
