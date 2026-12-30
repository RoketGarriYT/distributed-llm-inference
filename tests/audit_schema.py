"""Reconstruct a sparse schema fixture from the user's textual audit.
This file is NOT a trained model, and this test tests shapes/names only.
"""
import json, math, os, struct, subprocess, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
j=json.loads((ROOT/'tests/audited_schema.json').read_text())
fmt={'F32':(0,1,4),'Q4_K':(12,256,144),'Q6_K':(14,256,210),'Q8_0':(8,32,34),'unsupported':(6,32,22)}
def st(x):
    b=x.encode();return struct.pack('<Q',len(b))+b
def ww(x):return (x+31)//32*32
def write(p,mut=''):
    md=[]
    for name,value in j['meta'].items():
        if value.startswith('array('):
            if name.endswith('head_count'): a=[24]*24
            elif name.endswith('head_count_kv'):a=[8]*24
            elif name.endswith('sliding_window_pattern'):a=[int(i%6!=5) for i in range(24)]
            else:continue
            if mut=='bad_heads' and name.endswith('head_count'):a[7]=16
            md.append(st(name)+struct.pack('<IIQ',9,4,len(a))+struct.pack('<%dI'%len(a),*a))
        else:md.append(st(name)+struct.pack('<I',8)+st(value))
    info=[];off=0
    for name,typ,shape in j['tensors']:
        tid,block,nb=fmt[typ]
        if mut=='unknown_quant' and name=='blk.6.ffn_down_exps.weight':tid=99
        if mut=='bad_gate' and name=='blk.0.attn_gate.weight':shape=[2304,24]
        info.append(st(name)+struct.pack('<I',len(shape))+struct.pack('<%dQ'%len(shape),*shape)+struct.pack('<IQ',tid,off))
        assert shape[0]%block==0
        off=ww(off+math.prod(shape)//block*nb)
    h=b'GGUF'+struct.pack('<IQQ',3,len(info),len(md))+b''.join(md)+b''.join(info)
    with open(p,'wb') as f:f.write(h);f.truncate(ww(len(h))+off)
    return off
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'metadata-only.gguf'
    n=write(p)
    print(f'[SCHEMA FIXTURE] {len(j["tensors"])} tensors, {n:,} payload bytes (sparse zeros; not real weights)')
    assert n==17466116736,(n,'previous reported GGUF payload')
    for cap in (131072,262144):
        r=subprocess.run([str(ROOT/'build/terra-native'),'validate',str(p),'-',str(cap)],capture_output=True,text=True)
        assert r.returncode==0 and '704/704' in r.stderr,(r.stdout,r.stderr)
        print(r.stderr.strip());print(r.stdout.strip())
    for mutation in ('unknown_quant','bad_gate','bad_heads'):
        write(p,mutation)
        r=subprocess.run([str(ROOT/'build/terra-native'),'validate',str(p),'-','131072'],capture_output=True,text=True)
        assert r.returncode!=0,mutation
        print('[PASS] refused',mutation,r.stderr.strip())
print('AUDITED SCHEMA TESTS PASSED (type ID 6 inferred; actual file remains untested)')
