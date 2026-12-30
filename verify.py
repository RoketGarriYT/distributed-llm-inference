"""Real-model validation: local API, real streamed tool call, tool result,
optional long-prompt recall. Does not create any public tunnel."""
import argparse,json,os,secrets,threading,time,urllib.request,urllib.error
from pathlib import Path
from types import SimpleNamespace
from server import create_server,Tokenizer

def verify(args,tokenizer_dir):
    tok=Tokenizer(tokenizer_dir)
    cfg=SimpleNamespace(model=args.model,mapping=args.mapping,context=args.context,
        max_output=min(32768,args.context-1),threads=2,cuda=not args.cpu,
        host="127.0.0.1",port=0,key=secrets.token_hex(24),alias="terra-native")
    print("[VERIFY] Starting actual model; context",cfg.context,flush=True)
    server=create_server(cfg,tok)
    t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
    base="http://127.0.0.1:"+str(server.server_port)
    h={"Authorization":"Bearer "+cfg.key,"Content-Type":"application/json"}
    def http(path,body=None,timeout=3600):
        request=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers=h)
        return urllib.request.urlopen(request,timeout=timeout)
    def regular(messages,max_tokens=256,effort="low",tools=None,timeout=3600):
        body={"model":cfg.alias,"messages":messages,"temperature":0,"max_tokens":max_tokens,"reasoning_effort":effort}
        if tools:body["tools"]=tools
        with http("/v1/chat/completions",body,timeout=timeout) as f:return json.load(f)
    def stream(messages,tools,max_tokens=256):
        body={"model":cfg.alias,"messages":messages,"temperature":0,"max_tokens":max_tokens,
            "reasoning_effort":"low","tools":tools,"stream":True,"stream_options":{"include_usage":True}}
        got={};content="";reasoning="";usage=None;finish=None;done=False
        with http("/v1/chat/completions",body) as f:
            for raw in f:
                line=raw.decode("utf-8").strip()
                if not line.startswith("data: "):continue
                if line=="data: [DONE]":done=True;break
                event=json.loads(line[6:])
                if "error" in event:raise RuntimeError(event["error"])
                if event.get("usage"):usage=event["usage"]
                for choice in event.get("choices",[]):
                    delta=choice.get("delta",{});content+=delta.get("content") or "";reasoning+=delta.get("reasoning_content") or ""
                    for c in delta.get("tool_calls",[]):
                        i=c["index"];out=got.setdefault(i,{"id":"","type":"function","function":{"name":"","arguments":""}})
                        if c.get("id"):out["id"]=c["id"]
                        for k in ("name","arguments"):out["function"][k]+=c.get("function",{}).get(k,"")
                    finish=choice.get("finish_reason") or finish
        if not done:raise RuntimeError("stream incomplete")
        return {"content":content,"role":"assistant","tool_calls":[got[i] for i in sorted(got)],"reasoning_content":reasoning},finish,usage
    def must(ok,reason):
        if not ok:raise RuntimeError(reason)
        print("[PASS]",reason,flush=True)
    try:
        with http("/v1/models") as f:meta=json.load(f)["data"][0]
        must(meta["context_length"]==args.context,"Configured API context "+str(args.context))
        prompt=[{"role":"user","content":"Reply with the single word Hello."}]
        print("[TEST 1] Real model greeting, low effort",flush=True)
        o=regular(prompt,64);ch=o["choices"][0];print("[RESULT]",repr(ch["message"].get("content")),json.dumps(o["timings"]),flush=True)
        must(ch["message"].get("content","").strip()=="Hello","Real Hello output")
        speed=o["timings"].get("native_decode_tps")
        if speed is not None:print(f"[BENCHMARK] Native measured decode: {speed:.2f} tok/s",flush=True)
        # Local test tool; its result is deliberately controlled, but the model's
        # actual function name and arguments must come from generated tokens.
        tools=[{"type":"function","function":{"name":"get_server_status","description":"Get status_code for integer server_id.","parameters":{"type":"object","properties":{"server_id":{"type":"integer"}},"required":["server_id"]}}}]
        messages=[{"role":"user","content":"Call get_server_status for server_id 12345. Do not guess. After the tool returns, reply with its status_code only."}]
        print("[TEST 2] Actual streamed tool call",flush=True)
        assistant,finish,usage=stream(messages,tools)
        calls=assistant["tool_calls"];print("[TOOL CALLS]",json.dumps(calls),"[USAGE]",usage,flush=True)
        must(finish=="tool_calls" and len(calls)==1 and calls[0]["function"]["name"]=="get_server_status" and json.loads(calls[0]["function"]["arguments"])=={"server_id":12345} and bool(calls[0]["id"]),"Model generated the correct function and argument in SSE")
        code="TERRA-"+secrets.token_hex(4).upper()
        result={"role":"tool","tool_call_id":calls[0]["id"],"content":json.dumps({"status":"online","status_code":code})}
        print("[TEST 3] Pass actual test function result back to model",flush=True)
        o=regular(messages+[assistant,result],256,tools=tools);answer=o["choices"][0]["message"].get("content","")
        print("[TOOL RESULT ANSWER]",repr(answer),flush=True)
        must(code in answer,"Model used returned tool result (unique status_code)")
        if args.long_tokens:
            target=args.long_tokens
            if not 256<=target<=args.context-256:raise ValueError("long-tokens must leave 256 tokens for output")
            secret="CODE-"+secrets.token_hex(6).upper()
            fragment="The fictional archive stores ordinary inventory records and daily weather observations. "
            def make(n):
                text=fragment*(n//2)+"\nImportant retrieval key: "+secret+"\n"+fragment*(n-n//2)+"\nReturn only the retrieval key."
                return [{"role":"user","content":text}]
            lo=0;hi=target*2
            while lo<hi:
                mid=(lo+hi+1)//2
                if len(tok.encode(make(mid),[],"none"))<=target:lo=mid
                else:hi=mid-1
            long=make(lo);n=len(tok.encode(long,[],"none"))
            print(f"[TEST 4] Needle retrieval: actual prompt {n} tokens, context {cfg.context}. Long prefill may take hours.",flush=True)
            o=regular(long,128,"none",timeout=43200);answer=o["choices"][0]["message"].get("content","")
            print("[LONG ANSWER]",repr(answer),"[TIMINGS]",o["timings"],flush=True)
            must(secret in answer,f"Actual needle retrieval at {n} prompt tokens")
        else:print("[SKIP] Real long-prompt retrieval not requested; 128K allocation is not 128K recall.",flush=True)
        print("[VERIFY COMPLETE] All requested real-model checks passed.",flush=True)
    finally:
        server.shutdown();server.native.stop();server.server_close();t.join(timeout=2)
