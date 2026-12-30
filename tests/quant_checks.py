#!/usr/bin/env python3
"""Create independent GGUF fixtures & verify every output. No external packages."""
import argparse
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile

U32=lambda v:struct.pack("<I",v)
U64=lambda v:struct.pack("<Q",v)
S=lambda s:U64(len(s.encode()))+s.encode()
H=lambda v:struct.pack("<e",v)

def encode(t, rng):
    if t == 0:
        v=rng.choice([-1.25, 2.0, 0.375, -0.5]);return struct.pack("<f",v),[v]
    if t == 1:
        v=rng.choice([-1.25, 2.0, 0.375, -0.5]);return H(v),[v]
    if t == 30:
        v=rng.choice([-1.25, 2.0, 0.375, -0.5]);return struct.pack("<f",v)[2:],[v]
    if t == 2:
        q=[rng.randrange(16) for _ in range(32)]
        return H(.25)+bytes(q[j]+16*q[j+16] for j in range(16)),[(v-8)*.25 for v in q]
    if t in (3,6,7):
        q=[rng.randrange(16 if t==3 else 32) for _ in range(32)]
        nib=bytes((q[j]&15)|((q[j+16]&15)<<4) for j in range(16))
        if t==3:return H(.25)+H(-.5)+nib,[.25*v-.5 for v in q]
        high=sum((v>>4)<<i for i,v in enumerate(q)).to_bytes(4,'little')
        if t==6:return H(.125)+high+nib,[.125*(v-16) for v in q]
        return H(.125)+H(-.5)+high+nib,[.125*v-.5 for v in q]
    if t == 8:
        q=[rng.randrange(-128,128) for _ in range(32)]
        return H(.125)+bytes(v%256 for v in q),[v*.125 for v in q]
    if t in (12,13):
        # Build known six-bit scale/min fields from semantic values, independently of decoder.
        sc=[rng.randrange(1,64) for _ in range(8)]
        mn=[rng.randrange(64) for _ in range(8)]
        packed=bytes([sc[i] | ((sc[i+4]>>4)<<6) for i in range(4)]
                    +[mn[i] | ((mn[i+4]>>4)<<6) for i in range(4)]
                    +[(sc[i+4]&15) | ((mn[i+4]&15)<<4) for i in range(4)])
        q=[rng.randrange(16 if t==12 else 32) for _ in range(256)]
        low=bytes((q[64*g+j]&15)|((q[64*g+j+32]&15)<<4) for g in range(4) for j in range(32))
        high=bytes(sum(((q[32*g+j]>>4)&1)<<g for g in range(8)) for j in range(32))
        return H(.03125)+H(.0625)+packed+(high if t==13 else b"")+low,[.03125*sc[j//32]*v-.0625*mn[j//32] for j,v in enumerate(q)]
    if t == 14:
        q=[rng.randrange(64) for _ in range(256)]
        sc=[rng.randrange(-5,6) for _ in range(16)]
        lo=bytes((q[h*128+g*32+j]&15)|((q[h*128+(g+2)*32+j]&15)<<4) for h in range(2) for g in range(2) for j in range(32))
        hi=bytes(sum((q[h*128+32*g+j]>>4)<<(g*2) for g in range(4)) for h in range(2) for j in range(32))
        return lo+hi+bytes(v%256 for v in sc)+H(.125),[(v-32)*sc[j//16]*.125 for j,v in enumerate(q)]
    raise ValueError(t)

def fixture(p):
    rng=random.Random(212)
    types=[0,1,2,3,6,7,8,12,13,14,30]
    cols,rows,experts=512,7,2
    # Includes arrays, scalar metadata, non-default alignment and rank-3 tensor offsets.
    kv=S("general.architecture")+U32(8)+S("terra-fixture")
    kv+=S("general.alignment")+U32(4)+U32(64)
    kv+=S("tokenizer.ggml.tokens")+U32(9)+U32(8)+U64(3)+S("a")+S("b")+S("c")
    kv+=S("terra.array")+U32(9)+U32(5)+U64(3)+struct.pack("<iii",5,-2,9)
    info=b""; data=bytearray(); refs={}
    x=[rng.choice([-1.,-.5,.125,0.,.75]) for _ in range(cols)]
    for t in types:
        name=f"fixture.{t}.experts"
        data.extend(b"\0"*((-len(data))%64))
        info+=S(name)+U32(3)+U64(cols)+U64(rows)+U64(experts)+U32(t)+U64(len(data))
        block_size=1 if t in (0,1,30) else 32 if t in (2,3,6,7,8) else 256
        result=[]
        for _ in range(rows*experts):
            values=[]
            for _ in range(cols//block_size):
                buf,ref=encode(t,rng);data.extend(buf);values.extend(ref)
            result.append(sum(a*b for a,b in zip(x,values)))
        refs[name]=result
    head=b"GGUF"+U32(3)+U64(len(types))+U64(4)+kv+info
    p.write_bytes(head+b"\0"*((-len(head))%64)+data)
    return refs,x,rows

def moe_fixture(p):
    # Manually constructed matrix rows and independent end-to-end forward.
    x=[.5,-1.,2.,.25]
    router=[[1,0,0,0],[0,-1,0,0],[0,0,1,0]]
    rng=random.Random(27)
    gate=[[[rng.uniform(-1,1) for _ in range(4)] for _ in range(3)] for _ in range(3)]
    up=[[[rng.uniform(-1,1) for _ in range(4)] for _ in range(3)] for _ in range(3)]
    down=[[[rng.uniform(-1,1) for _ in range(3)] for _ in range(4)] for _ in range(3)]
    info=b"";data=bytearray()
    for name,dims,rows in [("router",[4,3],router),("gate",[4,3,3],sum(gate,[])),("up",[4,3,3],sum(up,[])),("down",[3,4,3],sum(down,[]))]:
        data.extend(b"\0"*((-len(data))%32))
        info+=S(name)+U32(len(dims))+b"".join(U64(v) for v in dims)+U32(0)+U64(len(data))
        data.extend(b"".join(struct.pack("<f",v) for row in rows for v in row))
    head=b"GGUF"+U32(3)+U64(4)+U64(0)+info
    p.write_bytes(head+b"\0"*((-len(head))%32)+data)
    def mv(A,b):return [sum(a*v for a,v in zip(row,b)) for row in A]
    logits=mv(router,x);ids=[2,1]
    exp=[math.exp(logits[i]) for i in ids];weights=[v/sum(exp) for v in exp];y=[0.]*4
    for i,w in zip(ids,weights):
        hidden=[g/(1+math.exp(-g))*u for g,u in zip(mv(gate[i],x),mv(up[i],x))]
        y=[a+w*b for a,b in zip(y,mv(down[i],hidden))]
    return x,y,ids

def invoke(binary,*args,ok=True):
    r=subprocess.run([str(binary),*map(str,args)],text=True,capture_output=True)
    if (r.returncode==0)!=ok:raise AssertionError(f"{args}: {r.returncode}\n{r.stdout}\n{r.stderr}")
    return r.stdout

def run(binary,mode,devices):
    count=0
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp); p=d/"fixture.gguf";refs,x,rows=fixture(p)
        inp=d/"x.txt";out=d/"y.txt";inp.write_text("\n".join(map(str,x)))
        invoke(binary,"selftest");count+=1
        report=invoke(binary,"inspect","--model",p)
        assert "terra-fixture" in report and "Q4_K(12)" in report;count+=1
        for name,expected in refs.items():
            modes=["cpu"] if mode=="cpu" else ["cuda"]+(["dp4a"] if ".12." in name else [])
            for m in modes:
                for e in (0,1):
                    raw=invoke(binary,"bench","--model",p,"--tensor",name,"--expert",e,"--input",inp,"--output",out,"--iters",3,"--mode",m,"--devices",devices)
                    stats=json.loads(raw); got=list(map(float,out.read_text().split()))
                    want=expected[e*rows:(e+1)*rows]
                    assert len(got)==rows and stats["bytes"]>0
                    rel=math.sqrt(sum((a-b)**2 for a,b in zip(got,want))/max(1e-30,sum(a*a for a in want)))
                    assert rel < (.03 if m=="dp4a" else 1e-5),(name,m,e,rel)
                    count+=1
        for args in [("--tensor","none"),("--tensor","fixture.12.experts","--expert","2"),("--tensor","fixture.12.experts","--iters","0")]:
            invoke(binary,"bench","--model",p,*args,ok=False);count+=1
        bad=d/"truncated.gguf";bad.write_bytes(p.read_bytes()[:-1])
        invoke(binary,"inspect","--model",bad,ok=False);count+=1
        bad.write_bytes(b"BAD!");invoke(binary,"inspect","--model",bad,ok=False);count+=1
        bad.write_bytes(p.read_bytes()[:4]+U32(9)+p.read_bytes()[8:]);invoke(binary,"inspect","--model",bad,ok=False);count+=1
        inp.write_text("1 2 3");invoke(binary,"bench","--model",p,"--tensor","fixture.12.experts","--input",inp,ok=False);count+=1
        p2=d/"moe.gguf";x2,y2,ids=moe_fixture(p2);inp.write_text("\n".join(map(str,x2)))
        raw=invoke(binary,"moe","--model",p2,"--router","router","--gate","gate","--up","up","--down","down","--input",inp,"--output",out,"--top-k","2")
        assert [v["id"] for v in json.loads(raw)["selected"]]==ids
        assert all(abs(a-b)<1e-6 for a,b in zip(y2,map(float,out.read_text().split())));count+=1
        invoke(binary,"moe","--model",p2,"--router","router","--gate","gate","--up","up","--down","down","--top-k","4",ok=False);count+=1
    print(f"[PASS] {count} checks ({mode}, devices={devices})")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=["cpu","cuda"],default="cpu");ap.add_argument("--devices",default="0,1");ap.add_argument("--binary",type=Path);a=ap.parse_args()
    run((a.binary or Path("build/terra" if a.mode=="cuda" else "build/terra-cpu")).resolve(),a.mode,a.devices)
