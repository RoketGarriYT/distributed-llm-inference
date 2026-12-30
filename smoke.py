"""One bounded native forward + sampling probe, without an HTTP listener."""
import os, queue, subprocess, threading, time
from server import Tokenizer, parse_channels

def smoke(exe, args, tokenizer_dir):
    if not (1 <= args.smoke_tokens <= 64 and 10 <= args.smoke_timeout <= 3600):
        raise ValueError("smoke tokens: 1..64; timeout: 10..3600 s")
    tok=Tokenizer(tokenizer_dir)
    ids=tok.encode([{"role":"user","content":"Reply with the single word Hello."}], [], "low")
    if not ids or len(ids)+args.smoke_tokens>args.context:
        raise ValueError("smoke prompt/output exceeds context")
    cmd=[str(exe),"generate",args.model,args.mapping,str(args.context),
         str(args.smoke_tokens),"0","1",str(tok.eos)]
    if not args.cpu: cmd.append("cuda")
    print(f"[SMOKE] context={args.context} prompt={len(ids)} maximum_output={args.smoke_tokens}",flush=True)
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,
                       env={**os.environ,"OMP_NUM_THREADS":os.environ.get("OMP_NUM_THREADS","2")})
    q=queue.Queue()
    def reader():
        try:
            for line in p.stdout:q.put(line.rstrip())
        finally:q.put(None)
    threading.Thread(target=reader,daemon=True).start()
    start=time.monotonic();phase="model loading";output=[];timings=None
    try:
        while True:
            remaining=args.smoke_timeout-(time.monotonic()-start)
            if remaining<=0:raise TimeoutError(f"Smoke timed out during {phase}")
            try:line=q.get(timeout=min(5,remaining))
            except queue.Empty:
                print(f"[WAIT] {phase}: {time.monotonic()-start:.1f}s",flush=True);continue
            if line is None:raise RuntimeError(f"Native worker exited (code={p.poll()}); see previous stderr")
            tag,_,val=line.partition(" ")
            if tag=="ONLINE":
                print(f"[ONLINE] {time.monotonic()-start:.2f}s; starting prefill",flush=True)
                p.stdin.write(" ".join(map(str,ids))+"\n");p.stdin.flush();phase="prefill"
            elif tag=="READY":
                phase="decode";print("[PREFILL DONE]",val,flush=True)
            elif tag=="TOKEN":
                output.append(int(val))
                print(f"[TOKEN {len(output)}/{args.smoke_tokens}] id={val} decoded={tok.decode(output)!r}",flush=True)
            elif tag=="TIMING":
                timings=tuple(map(float,val.split()))
            elif tag=="END":
                if output:
                    print("[RAW OUTPUT]",repr(tok.decode(output)),flush=True)
                    print("[FINAL]",repr(parse_channels(tok.decode(output)).get("content")),flush=True)
                if timings:
                    pp,tg,n=timings
                    print(f"[TIMINGS] prefill={pp:.3f}s decode={tg:.3f}s emitted={int(n)} decode_tps={n/max(tg,1e-9):.2f}",flush=True)
                print(f"[END] {val}; {time.monotonic()-start:.1f}s",flush=True)
                if not output:raise RuntimeError("Smoke returned no sampled tokens; needs investigation")
                print("[SMOKE COMPLETED] Real tokens produced. Human review and reference parity still required.",flush=True)
                return
            else:raise RuntimeError(f"Unexpected native protocol line: {line}")
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        p.stdout.close();p.stdin.close()
