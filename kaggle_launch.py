"""Run locally in the Kaggle notebook. Never stops another inference server."""
import argparse, os, pathlib, subprocess, sys
P=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--model',default='/kaggle/tmp/terra/Inkling-2-Mini-uncensored-Q4_K_M.gguf')
ap.add_argument('--mapping',default='-')
ap.add_argument('--context',type=int,default=131072)
ap.add_argument('--port',type=int,default=8081)
mode=ap.add_mutually_exclusive_group()
mode.add_argument('--serve',action='store_true')
mode.add_argument('--smoke',action='store_true',help='Native short generation test; never opens a port')
mode.add_argument('--verify',action='store_true',help='Real model API + tool-call roundtrip on local ephemeral port')
ap.add_argument('--long-tokens',type=int,default=0,help='Optional real needle-retrieval prompt size for --verify')
ap.add_argument('--reference',action='store_true',help='Previous CPU-attention and per-expert path for comparison')
ap.add_argument('--smoke-tokens',type=int,default=16)
ap.add_argument('--smoke-timeout',type=int,default=600)
ap.add_argument('--cpu',action='store_true')
ap.add_argument('--tokenizer-dir',default='/kaggle/tmp/terra/tokenizer')
args=ap.parse_args()
if args.reference:os.environ['TERRA_REFERENCE']='1'
if args.long_tokens and not args.verify:ap.error('--long-tokens requires --verify')
model=pathlib.Path(args.model)
if not model.is_file():raise SystemExit(f'Model missing: {model}; no weights will be downloaded')
# Audit with portable CPU build before touching CUDA or allocating weight memory.
subprocess.run(['bash',str(P/'build.sh'),'cpu'],check=True)
exe=P/'build/terra-native'
audit=pathlib.Path('/kaggle/working/terra-audit.txt')
if not audit.parent.exists():audit=P/'terra-audit.txt'
with audit.open('w') as fp:subprocess.run([str(exe),'audit',str(model)],stdout=fp,check=True)
print(f'[AUDIT] {audit}',flush=True)
r=subprocess.run([str(exe),'validate',str(model),args.mapping,str(args.context)])
if r.returncode:
    raise SystemExit('Checkpoint schema is not yet mapped. Send terra-audit.txt; refusing to fabricate generation.')
if not (args.serve or args.smoke or args.verify):
    print('[VALIDATED] Native tensor layout accepted. This is not numeric parity. Use --smoke --context 2048 for a real generation test.');sys.exit(0)
if not args.cpu:
    subprocess.run(['bash',str(P/'build.sh'),'cuda'],check=True)
    subprocess.run([str(exe),'cuda-check','test'],check=True)
# Only tokenizer assets, NOT the weights.
d=pathlib.Path(args.tokenizer_dir);d.mkdir(parents=True,exist_ok=True)
if not all((d/x).exists() for x in ('tokenizer.json','tokenizer_config.json')):
    from huggingface_hub import hf_hub_download
    repo='spellbreak/Inkling-2-Mini-uncensored'
    for f in ('tokenizer.json','tokenizer_config.json'):
        hf_hub_download(repo_id=repo,filename=f,local_dir=d)
    try:hf_hub_download(repo_id=repo,filename='chat_template.jinja',local_dir=d)
    except Exception as e:print('[TOKENIZER] separate template unavailable; will use tokenizer_config:',type(e).__name__)
if args.verify:
    from verify import verify
    verify(args,d)
    sys.exit(0)
if args.smoke:
    from smoke import smoke
    smoke(exe,args,d)
    sys.exit(0)
env=os.environ.copy()
if not env.get('TERRA_API_KEY'):raise SystemExit('Set TERRA_API_KEY in the notebook environment before serving.')
cmd=[sys.executable,str(P/'server.py'),'--model',str(model),'--mapping',args.mapping,'--tokenizer',str(d),'--context',str(args.context),'--port',str(args.port)]
if not args.cpu:cmd+=['--cuda']
print('[START] Native only, port',args.port,flush=True)
subprocess.run(cmd,env=env,check=True)
