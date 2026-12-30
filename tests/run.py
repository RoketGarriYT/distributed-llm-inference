import sys, os, subprocess, json, threading, urllib.request, urllib.error, types, secrets
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
from server import parse_channels,stable_parts,create_server
subprocess.run([sys.executable,'tests/fixture.py'],check=True)
bin=ROOT/'build/terra-native'
f='tests/fixture.gguf';m='tests/fixture.map'
env={**os.environ,"OMP_NUM_THREADS":"2"}
def cli(*args,input=None,ok=True):
    r=subprocess.run([str(bin),*map(str,args)],text=True,input=input,capture_output=True,env=env,timeout=30)
    assert (r.returncode==0)==ok,(args,r.stdout,r.stderr)
    return r.stdout
assert 'GRAPH VALIDATED' in cli('validate',f,m,131072)
assert 'GRAPH VALIDATED' in cli('validate',f,m,262144)
print('[PASS] context configuration 131072 and 262144 (tiny fixture; not a long-prompt inference test)')
r=cli('generate',f,m,128,8,0,1,999,input='1 2 3\nREQ 8 0 1 1 2 3\nREQ 8 0 1 7 8 9\n')
a='\n'.join(line for line in r.splitlines() if not line.startswith('TIMING ')).split('READY ')[1:]
assert len(a)==3 and a[0]==a[1] and a[0]!=a[2]
assert r.count('TOKEN ')==24 and r.count('END length')==3
print('[PASS] actual forward/sample, repeatable greedy stream, independent request state, prompt-dependent tokens')
cli('generate',f,m,5,4,0,1,999,input='1 2\n',ok=False)
cli('validate',f,'-',128,ok=False)
cli('generate',f,m,128,4,0,1,999,input='10000000\n',ok=False)
bad=Path('tests/bad.gguf');bad.write_bytes(Path(f).read_bytes()[:100]);cli('audit',bad,ok=False);bad.unlink()
print('[PASS] rejects unknown layout, invalid token, truncated GGUF and context overflow')
tools=[{'type':'function','function':{'name':'get_status','parameters':{'type':'object'}}}]
text='<|message_model|><|content_thinking|>check<|end_message|><|message_model|>get_status<|content_invoke_tool_json|>{"name":"get_status","args":{"id":42}}<|end_message|>'
p=parse_channels(text,tools);assert p['reasoning_content']=='check' and json.loads(p['tool_calls'][0]['function']['arguments'])=={'id':42}
assert not parse_channels(text.replace('get_status','bad'),tools).get('tool_calls')
assert not parse_channels(text[:-20],tools).get('tool_calls')
assert stable_parts('<|message_model|><|content_text|>Hi<|end_m')['content']=='Hi'
assert stable_parts(text)['content']==''
print('[PASS] reasoning separation, genuine tool JSON conversion, invalid tool rejection, partial marker streaming')
# Fixture tokenizer intentionally maps numeric ids to letters, not real Inkling text.
# The HTTP server uses the actual C++ forward process in this test, not mocked completion.
class FixtureTokenizer:
    eos=999
    def encode(self,messages,tools,effort):return [1,2,3]
    def decode(self,ids):return ''.join(chr(65+i) for i in ids)
args=types.SimpleNamespace(model=f,mapping=m,context=128,max_output=16,threads=2,cuda=False,host='127.0.0.1',port=0,key=secrets.token_hex(24),alias='terra-native')
server=create_server(args,FixtureTokenizer());t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
base='http://127.0.0.1:'+str(server.server_port)
def http(path,data=None,key=True):
    headers={'Content-Type':'application/json'}
    if key:headers['Authorization']='Bearer '+args.key
    req=urllib.request.Request(base+path,data=json.dumps(data).encode() if data is not None else None,headers=headers)
    with urllib.request.urlopen(req,timeout=10) as resp:return resp.read().decode()
try:
    assert json.loads(http('/v1/models'))['data'][0]['id']=='terra-native'
    try:http('/v1/models',key=False);raise AssertionError()
    except urllib.error.HTTPError as e:assert e.code==401
    body={'model':'terra-native','messages':[{'role':'user','content':'fixture'}],'max_tokens':8,'temperature':0}
    o=json.loads(http('/v1/chat/completions',body));msg=o['choices'][0]['message']['content'];assert len(msg)==8 and o['usage']['completion_tokens']==8
    pid=server.native.p.pid;stream=http('/v1/chat/completions',{**body,'stream':True,'stream_options':{'include_usage':True}})
    assert 'data: [DONE]' in stream
    chunks=[json.loads(s[6:]) for s in stream.splitlines() if s.startswith('data: {')]
    assert ''.join(c['choices'][0]['delta'].get('content','') for c in chunks if c['choices'])==msg
    assert chunks[-1]['usage']['completion_tokens']==8 and server.native.p.pid==pid
    try:http('/v1/chat/completions',{**body,'max_tokens':999});raise AssertionError()
    except urllib.error.HTTPError as e:assert e.code==400
    for invalid in ([1,2,3], {**body,"temperature":float("nan")}):
        try:http('/v1/chat/completions',invalid);raise AssertionError("invalid JSON accepted")
        except urllib.error.HTTPError as e:assert e.code==400
    assert json.loads(http('/v1/models'))['data'][0]['id']=='terra-native'
    print('[PASS] strict JSON request validation; server remains responsive')
    print('[PASS] real HTTP /models, auth, generation, SSE, usage, context guard, persistent worker')
finally:server.shutdown();server.native.stop();server.server_close()
print('ALL NATIVE FIXTURE TESTS PASSED')
