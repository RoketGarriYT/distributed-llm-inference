#!/usr/bin/env python3
"""Terra's own OpenAI HTTP adapter; tensor evaluation is exclusively native.cpp."""
import argparse, copy, json, os, queue, re, secrets, subprocess, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EOS="<|content_model_end_sampling|>"
MARK=re.compile(r"<\|(?:message_[a-z_]+|content_[a-z_]+|end_message)\|>")
def strict_json(text):
    def fail(v):raise ValueError("non-finite JSON value: "+v)
    return json.loads(text,parse_constant=fail)

def canonical_messages(messages):
    """Convert OpenAI function-argument strings into the model's object format."""
    if not isinstance(messages,list) or not messages:raise ValueError("messages must be a nonempty array")
    result=copy.deepcopy(messages);seen={}
    for m in result:
        if not isinstance(m,dict) or m.get("role") not in ("system","user","assistant","tool","developer"):
            raise ValueError("unsupported message role")
        if m["role"]=="developer":m["role"]="system"
        if m["role"]=="assistant":
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc,dict) or tc.get("type","function")!="function":raise ValueError("function tool calls only")
                fn=tc["function"]; name=fn["name"];args=fn.get("arguments",{})
                if isinstance(args,str):args=strict_json(args)
                if not isinstance(args,dict):raise ValueError("function arguments must be a JSON object")
                if not isinstance(name,str) or not name:raise ValueError("invalid function name")
                fn["arguments"]=args
                callid=tc.get("id")
                if callid:
                    if callid in seen:raise ValueError("duplicate tool call ID")
                    seen[callid]=name
        if m["role"]=="tool":
            callid=m.get("tool_call_id")
            if callid:
                if callid not in seen:raise ValueError("tool result references unknown call")
                if m.get("name") and m["name"]!=seen[callid]:raise ValueError("tool result name mismatch")
                m["name"]=seen[callid]
            elif not m.get("name"):raise ValueError("tool result requires a tool call ID or name")
    return result

def select_tools(tools,choice,messages):
    if not isinstance(tools,list):raise ValueError("tools must be an array")
    names=set()
    for t in tools:
        if not isinstance(t,dict) or t.get("type")!="function":raise ValueError("only function tools supported")
        fn=t["function"];name=fn["name"]
        if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",name) or name in names:raise ValueError("invalid or duplicate function name")
        if not isinstance(fn.get("parameters",{}),dict):raise ValueError("function parameters must be an object")
        names.add(name)
    if choice is None or choice=="auto":return tools,messages,False
    if choice=="none":return [],messages,False
    if choice=="required":
        if not tools:raise ValueError("tool_choice required but no tools")
        return tools,[{"role":"system","content":"For this response, call at least one provided function. Do not invent its result."}]+messages,True
    if isinstance(choice,dict) and choice.get("type")=="function":
        name=choice.get("function",{}).get("name")
        if name not in names:raise ValueError("selected function not declared")
        return [t for t in tools if t["function"]["name"]==name],[{"role":"system","content":"For this response, call the function "+name+". Do not invent its result."}]+messages,True
    raise ValueError("invalid tool_choice")

def parse_channels(text,tools=(),final=True):
    # A tool is real only if the model authored complete, closed, valid JSON.
    mode='content';content=[];reasoning=[];calls=[];name=""
    allowed={t['function']['name'] for t in tools if t.get('type')=='function'}
    def flush(val,closed=False):
        nonlocal name
        if mode=='reasoning':reasoning.append(val)
        elif mode=='tool':
            if not final or not closed:return
            try:
                obj=strict_json(val);n=obj.get('name');a=obj.get('args')
                if n not in allowed or not isinstance(a,dict) or (name.strip() and n!=name.strip()):raise ValueError("unknown tool, mismatched name or invalid arguments")
                calls.append({"id":"call_"+uuid.uuid4().hex,"type":"function","function":{"name":n,"arguments":json.dumps(a,ensure_ascii=False,separators=(',',':'),allow_nan=False)}})
            except (ValueError,TypeError,AttributeError):pass
        elif mode=='name':name=val
        elif mode=='content':content.append(val)
    end=0
    for m in MARK.finditer(text):
        tag=m.group();flush(text[end:m.start()],tag=='<|end_message|>')
        if tag=='<|message_model|>':mode='name';name=""
        elif tag=='<|content_thinking|>':mode='reasoning'
        elif tag in ('<|content_text|>','<|content_tool_error|>','<|content_invoke_tool_text|>'):mode='content'
        elif tag=='<|content_invoke_tool_json|>':mode='tool'
        else:mode='ignore'
        end=m.end()
    flush(text[end:])
    return {"role":"assistant","content":''.join(content),**({"reasoning_content":''.join(reasoning)} if reasoning else {}),**({"tool_calls":calls} if calls else {})}
class Tokenizer:
    def __init__(self,d):
        from tokenizers import Tokenizer
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        d=Path(d);self.t=Tokenizer.from_file(str(d/'tokenizer.json'))
        cfg=json.loads((d/'tokenizer_config.json').read_text())
        template=(d/'chat_template.jinja').read_text() if (d/'chat_template.jinja').exists() else cfg.get('chat_template')
        if isinstance(template,dict):template=template.get('tool_use',template.get('default'))
        if isinstance(template,list):template=next((x['template'] for x in template if x['name']=='default'),None)
        if not isinstance(template,str):raise ValueError("missing exact chat template")
        from jinja2 import nodes
        from jinja2.ext import Extension
        class GenerationExtension(Extension):
            tags={"generation"}
            def parse(self,parser):
                lineno=next(parser.stream).lineno
                body=parser.parse_statements(["name:endgeneration"],drop_needle=True)
                return nodes.CallBlock(self.call_method("_render"),[],[],body).set_lineno(lineno)
            def _render(self,caller):return caller()
        env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols',GenerationExtension])
        def fail(x):raise ValueError(x)
        env.globals.update(raise_exception=fail,strftime_now=lambda x:time.strftime(x))
        env.filters['tojson']=lambda x,**kw:json.dumps(x,ensure_ascii=False,**kw)
        self.template=env.from_string(template)
        self.special={k:v.get('content','') if isinstance(v,dict) else v for k,v in cfg.items() if k in ('bos_token','eos_token','pad_token')}
        self.eos=self.t.token_to_id(EOS)
        if self.eos is None:raise ValueError("Inkling EOS not present")
    def encode(self,messages,tools,effort):
        messages=canonical_messages(messages)
        if effort=="off":effort="none"
        prompt=self.template.render(messages=messages,tools=tools or None,add_generation_prompt=True,reasoning_effort=effort,**self.special)
        return self.t.encode(prompt,add_special_tokens=False).ids
    def decode(self,ids):return self.t.decode(ids,skip_special_tokens=False)
class Native:
    def __init__(self,args,tok):
        self.args=args;self.tok=tok;self.lock=threading.Lock();self.p=None
    def start(self):
        if self.p and self.p.poll() is None:return
        a=self.args
        binpath=ROOT/("build/terra-native-cuda" if a.cuda else "build/terra-native-cpu")
        if not binpath.is_file():raise RuntimeError("requested backend not built; run bash build.sh cpu or cuda")
        cmd=[str(binpath),'generate',a.model,a.mapping,str(a.context),str(a.max_output),'0','1',str(self.tok.eos)]
        if a.cuda:cmd+=['cuda']
        self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env={**os.environ,'OMP_NUM_THREADS':str(a.threads)})
        if self.p.stdout.readline().strip()!='ONLINE':self.stop();raise RuntimeError("native model initialization failed; see stderr/audit")
    def stop(self):
        if self.p:
            if self.p.poll() is None:
                self.p.terminate()
                try:self.p.wait(timeout=5)
                except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
            self.p=None
    def generate(self,ids,max_tokens,temp,seed):
        self.start();p=self.p
        p.stdin.write(f"REQ {max_tokens} {temp} {seed} "+' '.join(map(str,ids))+'\n');p.stdin.flush()
        events=queue.Queue()
        def reader():
            try:
                for line in p.stdout:
                    events.put(line)
                    if line.startswith('END '):return
            finally:events.put(None)
        worker=threading.Thread(target=reader,daemon=True);worker.start()
        while True:
            try:line=events.get(timeout=10)
            except queue.Empty:yield ('heartbeat',None);continue
            if line is None:break
            k,_,value=line.strip().partition(' ')
            if k=='READY':yield ('ready',int(value))
            elif k=='TOKEN':yield ('token',int(value))
            elif k=='TIMING':yield ('timing',tuple(map(float,value.split())))
            elif k=='END':yield ('end',value);return
        raise RuntimeError("native process exited unexpectedly")
# A valid partial marker is never sent as normal text. Tool JSON is buffered and validated.
def stable_parts(text):
    # Drop unfinished special-token marker and incomplete decoded UTF8.
    m=re.search(r'<\|[a-z_]*\|?$|<$|\ufffd+$',text)
    if m:text=text[:m.start()]
    return parse_channels(text,final=False)
def create_server(args,tokenizer=None):
    tok=tokenizer or Tokenizer(args.tokenizer);native=Native(args,tok);native.start()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,fmt,*vals):print('[HTTP]',fmt%vals,flush=True)
        def sendjson(self,status,data):
            b=json.dumps(data,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
        def errorj(self,code,msg):self.sendjson(code,{'error':{'message':str(msg),'type':'terra_error'}})
        def auth(self):
            return secrets.compare_digest(self.headers.get('Authorization',''),'Bearer '+args.key)
        def do_GET(self):
            if not self.auth():self.close_connection=True;return self.errorj(401,'invalid API key')
            if self.path=='/health':return self.sendjson(200,{'status':'ok' if native.p and native.p.poll() is None else 'offline'})
            if self.path=='/v1/models':return self.sendjson(200,{'object':'list','data':[{'id':args.alias,'object':'model','owned_by':'terra-native','context_length':args.context,'max_output':args.max_output,'supports_tools':True,'context_validation':'configured_capacity'}]})
            self.errorj(404,'not found')
        def do_POST(self):
            if not self.auth():self.close_connection=True;return self.errorj(401,'invalid API key')
            if self.path!='/v1/chat/completions':self.close_connection=True;return self.errorj(404,'not found')
            started=False
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=20_000_000:raise ValueError('invalid request size')
                req=strict_json(self.rfile.read(length))
                if not isinstance(req,dict):raise ValueError("request must be a JSON object")
                if req.get('model',args.alias)!=args.alias:raise ValueError('unknown model')
                messages=req['messages'];tools=req.get('tools') or []
                if not isinstance(messages,list) or not isinstance(tools,list):raise ValueError('messages and tools must be arrays')
                tools,messages,required=select_tools(tools,req.get('tool_choice'),messages)
                ids=tok.encode(messages,tools,req.get('reasoning_effort','low'))
                limit=int(req.get('max_completion_tokens',req.get('max_tokens',min(args.max_output,4096))))
                temp=float(req.get('temperature',1));seed=int(req.get('seed',1))
                if not 0<limit<=args.max_output or len(ids)+limit>args.context or not 0<=temp<=2 or not 0<=seed<2**32:raise ValueError('token limit, seed or temperature invalid (prompt + output must fit context)')
                streaming=bool(req.get('stream'))
            except (ValueError,KeyError,TypeError,AttributeError) as e:self.close_connection=True;return self.errorj(400,e)
            except Exception as e:return self.errorj(400,'could not render chat template: '+str(e))
            if not native.lock.acquire(blocking=False):return self.errorj(429,'one active generation allowed')
            id='chatcmpl-'+uuid.uuid4().hex;created=int(time.time());start=time.monotonic();first=None;ready=None;last=None;native_timing=None;ts=[];sent={};finish='stop'
            def base(obj):return {'id':id,'object':obj,'created':created,'model':args.alias}
            def sse(delta=None,reason=None,usage=None):
                data={**base('chat.completion.chunk'),'choices':[] if usage is not None else [{'index':0,'delta':delta or {},'finish_reason':reason}]}
                if usage is not None:data['usage']=usage
                self.wfile.write(('data: '+json.dumps(data,ensure_ascii=False)+'\n\n').encode());self.wfile.flush()
            try:
                if streaming:
                    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers();self.close_connection=True;started=True;sse({'role':'assistant'})
                for typ,value in native.generate(ids,limit,temp,seed):
                    if typ=='heartbeat':
                        if streaming:self.wfile.write(b': keepalive\n\n');self.wfile.flush()
                        continue
                    if typ=='ready':ready=time.monotonic();continue
                    if typ=='timing':native_timing=value;continue
                    if typ=='end':finish=value;break
                    if first is None:first=time.monotonic()
                    last=time.monotonic();ts.append(value)
                    # Stream content/reasoning, but buffer structured calls until validated.
                    if streaming:
                        msg=stable_parts(tok.decode(ts))
                        for k in ('reasoning_content','content'):
                            cur=msg.get(k,'');prev=sent.get(k,'')
                            if cur.startswith(prev) and len(cur)>len(prev):sse({k:cur[len(prev):]});sent[k]=cur
                msg=parse_channels(tok.decode(ts),tools)
                if msg.get('tool_calls') and finish!='length':finish='tool_calls'
                if finish=='length' and msg.get('tool_calls'):msg.pop('tool_calls')
                if required and not msg.get('tool_calls'):raise ValueError('model did not complete the requested tool call; no call invented')
                usage={'prompt_tokens':len(ids),'completion_tokens':len(ts),'total_tokens':len(ids)+len(ts)}
                elapsed=time.monotonic()-start
                timings={'request_seconds':elapsed,'ttft_seconds':None if first is None else first-start,'end_to_end_tps':len(ts)/max(elapsed,1e-9),'native_prefill_seconds':native_timing[0] if native_timing else None,'native_decode_seconds':native_timing[1] if native_timing else None,'native_decode_tps':native_timing[2]/max(native_timing[1],1e-9) if native_timing else None}
                print('[GENERATION]',json.dumps({**usage,**timings,'finish_reason':finish}),flush=True)
                if streaming:
                    for k in ('reasoning_content','content'):
                        value=msg.get(k,'');prev=sent.get(k,'')
                        if value.startswith(prev) and len(value)>len(prev):sse({k:value[len(prev):]})
                    for i,c in enumerate(msg.get('tool_calls',[])):sse({'tool_calls':[{'index':i,**c}]})
                    sse(reason=finish)
                    if (req.get('stream_options') or {}).get('include_usage'):sse(usage=usage)
                    self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
                else:self.sendjson(200,{**base('chat.completion'),'choices':[{'index':0,'message':msg,'finish_reason':finish}],'usage':usage,'timings':timings})
            except (BrokenPipeError,ConnectionResetError):
                native.stop();print('[CANCELLED] client disconnected; worker stopped',flush=True)
            except Exception as e:
                native.stop()
                if started:
                    try:self.wfile.write(('data: '+json.dumps({'error':{'message':str(e)}})+'\n\n').encode());self.wfile.flush()
                    except OSError:pass
                else:self.errorj(500,e)
            finally:native.lock.release()
    server=ThreadingHTTPServer((args.host,args.port),Handler);server.native=native;return server
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True);p.add_argument('--mapping',default='-');p.add_argument('--tokenizer',required=True)
    p.add_argument('--context',type=int,default=131072);p.add_argument('--max-output',type=int,default=32768)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--cuda',action='store_true')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8080);p.add_argument('--alias',default='terra-native')
    args=p.parse_args();args.key=os.environ.get('TERRA_API_KEY')
    if not args.key or len(args.key)<16:p.error('set TERRA_API_KEY to a secret at least 16 characters long')
    server=create_server(args);print(f'[ONLINE] http://{args.host}:{args.port}/v1 | {args.alias}',flush=True)
    try:server.serve_forever()
    finally:server.native.stop();server.server_close()
if __name__=='__main__':main()
