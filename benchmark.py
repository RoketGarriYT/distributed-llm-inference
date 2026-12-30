"""Measure a running native API. Real requests only, no fabricated numbers."""
import argparse, json, os, time, urllib.request
p=argparse.ArgumentParser();p.add_argument('--base',default='http://127.0.0.1:8081/v1');p.add_argument('--model',default='terra-native');p.add_argument('--tokens',type=int,default=256);p.add_argument('--prompt',default='Write a complete Java HTTP server with routing.');a=p.parse_args()
key=os.environ['TERRA_API_KEY'];body={'model':a.model,'messages':[{'role':'user','content':a.prompt}],'stream':False,'max_tokens':a.tokens,'temperature':0,'reasoning_effort':'low'}
req=urllib.request.Request(a.base+'/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
start=time.monotonic()
with urllib.request.urlopen(req,timeout=3600) as r:o=json.load(r)
print(json.dumps({'elapsed':time.monotonic()-start,'usage':o.get('usage'),'timings':o.get('timings'),'finish':o['choices'][0]['finish_reason']},indent=2))
print(o['choices'][0]['message'].get('content'))
