"""Exercise persistent engine and local HTTP interface without opening network ports externally."""
import argparse
import json
import re
import urllib.request

p=argparse.ArgumentParser()
p.add_argument("--port",type=int,default=8765)
args=p.parse_args()
url=f"http://127.0.0.1:{args.port}"
with urllib.request.urlopen(url+"/health",timeout=10) as r:
    print("Health:",r.read().decode())
with urllib.request.urlopen(url+"/",timeout=10) as r:
    token=re.search(r"'X-OPA-Token':'([^']+)'",r.read().decode()).group(1)
for mode in ("multi","claims"):
    req=urllib.request.Request(url+"/api/search",data=json.dumps({"query":"Solid state lithium battery using a ceramic electrolyte","top_k":5,"mode":mode}).encode(),headers={"Content-Type":"application/json","X-OPA-Token":token})
    with urllib.request.urlopen(req,timeout=120) as r:
        d=json.load(r)
    print(json.dumps({"mode":mode,"elapsed_seconds":d["elapsed_seconds"],"ids":[v["publication_id"] for v in d["results"]]},indent=2))
    assert len(d["results"])==5
