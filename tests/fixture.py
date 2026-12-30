"""Small model with the audited naming/shape conventions, not real trained weights."""
import struct, pathlib, random
DIR=pathlib.Path(__file__).parent
R=random.Random(727)
D,H,KV,HD,REL,EXT,FF,E,TOP,L,START,END,P,B,W,RANK,V=32,2,1,4,2,4,32,3,2,6,2,4,3,2,4,2,12
cfg=dict(d=D,h=H,kv=KV,hd=HD,rel=REL,extent=EXT,ff=FF,e=E,top=TOP,layers=L,start=START,end=END,passes=P,block=B,window=W,rank=RANK,vocab=V,padded_vocab=V)
(DIR/'fixture.map').write_text(''.join(f'{k}={v}\n' for k,v in cfg.items()))
tensors=[]
def t(n,*shape,ones=False,zeros=False,q5=False):
    count=1
    for x in shape:count*=x
    if q5:
        assert shape[0]%32==0
        data=bytearray()
        for _ in range(count//32):
            # Nonconstant Q5_0 blocks, exercising high bits and sign.
            q=[R.randrange(32) for _ in range(32)]
            data+=struct.pack('<eI',0.01,sum((v>>4)<<i for i,v in enumerate(q)))
            data+=bytes((q[i]&15)|((q[i+16]&15)<<4) for i in range(16))
        tensors.append((n,shape,bytes(data),6))
    else:
        values=[1 if ones else 0 if zeros else R.uniform(-.18,.18) for _ in range(count)]
        tensors.append((n,shape,struct.pack('<%df'%count,*values),0))
t('token_embd.weight',D,V);t('token_embd_norm.weight',D,ones=True);t('output.weight',D,V);t('output_norm.weight',D,ones=True);t('output_res_query.weight',D)
for l in range(L):
    p=f'blk.{l}.'
    def a(n,*shape,**kw):t(p+n+'.weight',*shape,**kw)
    q=H*HD;k=KV*HD;full=l%B==B-1
    for n,sh in [('attn_q',(D,q)),('attn_k',(D,k)),('attn_v',(D,k)),('attn_rel',(D,H*REL)),('attn_output',(q,D)),('attn_gate',(D,q)),('attn_sink_proj',(D,H)),('attn_rel_bias',(REL,EXT)),('ffn_gate_inp',(D,E)),('ffn_gate_up_exps',(D,2*FF,E)),('ffn_res_query',(D,)),('attn_k_conv',(4,k)),('attn_v_conv',(4,k)),('attn_post_conv',(4,D)),('ffn_post_conv',(4,D))]:a(n,*sh)
    a('ffn_down_exps',FF,D,E,q5=l%2==0)
    # distinct per-head clip scales and distinct Q/K/V norms
    a('attn_q_clip',HD,H,ones=True);a('attn_rel_clip',REL,H,ones=True);a('ffn_norm',D,ones=True)
    if full:
        for n in ('attn_q_inp_norm','attn_k_inp_norm','attn_v_inp_norm'):a(n,D,ones=True)
        a('attn_k_conv_proj',D,4*KV);a('attn_v_conv_proj',D,4*KV)
    else:a('attn_norm',D,ones=True)
    if l:a('attn_res_query',D,3) if full else a('attn_res_query',D)
    t(p+'exp_probs_b.bias',E,zeros=True)
    if START<=l<END:
        a('loop_msg_query',D,4)
        for n in ('q','k','v','ffn'):
            a(f'loop_{n}_ctrl_down',2*D,RANK);a(f'loop_{n}_ctrl_gain',RANK,D);a(f'loop_{n}_ctrl_forget',RANK,D)
def s(x):
    b=x.encode();return struct.pack('<Q',len(b))+b
# The mapping still supplies toy dimensions, with no real-model metadata.
header=b'GGUF'+struct.pack('<IQQ',3,len(tensors),1)+s('general.architecture')+struct.pack('<I',8)+s('inkling2_loop')
data=bytearray()
for name,sh,b,typ in tensors:
    header+=s(name)+struct.pack('<I',len(sh))+struct.pack('<%dQ'%len(sh),*sh)+struct.pack('<IQ',typ,len(data))
    data.extend(b);data.extend(bytes(-len(data)%32))
header+=bytes(-len(header)%32)
(DIR/'fixture.gguf').write_bytes(header+data)
