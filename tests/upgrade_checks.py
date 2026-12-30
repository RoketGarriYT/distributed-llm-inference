import os,sys,subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from server import canonical_messages,parse_channels,select_tools
tools=[{"type":"function","function":{"name":"get_status","parameters":{"type":"object"}}}]
call={"id":"call_x","type":"function","function":{"name":"get_status","arguments":'{"id":42}'}}
history=[{"role":"user","content":"status"},{"role":"assistant","content":"","tool_calls":[call]},{"role":"tool","content":"online","tool_call_id":"call_x"}]
m=canonical_messages(history)
assert m[1]["tool_calls"][0]["function"]["arguments"]=={"id":42}
assert isinstance(call["function"]["arguments"],str) and m[2]["name"]=="get_status"
head='<|message_model|>get_status<|content_invoke_tool_json|>'
assert parse_channels(head+'{"name":"get_status","args":{"id":42}}<|end_message|>',tools)["tool_calls"]
for bad in ['{"name":"get_status","args":{"id":42}}','{"name":"other","args":{}}<|end_message|>','{"name":"get_status","args":{"id":NaN}}<|end_message|>']:
    assert not parse_channels(head+bad,tools).get("tool_calls")
assert not parse_channels(head.replace('get_status','other')+'{"name":"get_status","args":{}}<|end_message|>',tools).get("tool_calls")
assert select_tools(tools,"none",history)[0]==[]
assert select_tools(tools,"required",history)[2]
assert select_tools(tools,{"type":"function","function":{"name":"get_status"}},history)[2]
try:canonical_messages([{"role":"tool","tool_call_id":"not_found","content":"bad"}]);raise AssertionError()
except ValueError:pass
print("[PASS] Tool-call JSON normalization, ID-linked results, strict closed-tool parser and choice modes")
# First request samples one token, so only its prompt has been evaluated. Exact
# append of that prompt should reuse KV; compare the resulting full stream with reference.
cmd=[str(ROOT/'build/terra-native'),"generate","tests/fixture.gguf","tests/fixture.map","128","1","0","1","999"]
payload="1 2 3\nREQ 4 0 1 1 2 3 7 8\nREQ 4 0 1 1 2 9\n"
env={**os.environ,"OMP_NUM_THREADS":"2"}
a=subprocess.run(cmd,input=payload,text=True,capture_output=True,check=True,env=env)
b=subprocess.run(cmd,input=payload,text=True,capture_output=True,check=True,env={**env,"TERRA_REFERENCE":"1"})
def seq(x):return [l for l in x.stdout.splitlines() if l.startswith(("READY","TOKEN","END"))]
assert seq(a)==seq(b) and "[PREFIX] reused 3 evaluated tokens" in a.stderr and a.stderr.count("[PREFIX]")==1
print("[PASS] Prefix reuse matches full recomputation; divergent prompt resets state")
