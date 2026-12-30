#include "gguf.hpp"
#include "inkling.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sstream>
#include <random>
#include <unordered_map>
#include <iomanip>
#include <chrono>
#include <cstdlib>
#include <tuple>
#include <limits>
#include <functional>
using namespace terra;
using V=std::vector<float>;
using namespace terra::inkling;
#ifdef TERRA_CUDA
#include "cuda_backend.hpp"
#endif
struct MapFile {
 int fd=-1; const u8* p=nullptr; size_t size=0;
 MapFile(const std::string& f,size_t n):size(n){fd=open(f.c_str(),O_RDONLY); if(fd<0)throw std::runtime_error("open failed");auto m=mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);if(m==MAP_FAILED){close(fd);throw std::runtime_error("mmap failed");}p=(const u8*)m;}
 ~MapFile(){if(p)munmap((void*)p,size);if(fd>=0)close(fd);}
};
using Config=std::map<std::string,std::string>;
Config config(const std::string& p){Config c; if(p.empty())return c;std::ifstream f(p);if(!f)throw std::runtime_error("cannot read mapping");std::string l;while(std::getline(f,l)){if(l.empty()||l[0]=='#')continue;auto i=l.find('=');if(i==std::string::npos)throw std::runtime_error("mapping needs key=value");c[l.substr(0,i)]=l.substr(i+1);}return c;}
struct W {
 const Tensor* t=nullptr; const u8* p=nullptr; int dev=-1; void* gpu=nullptr;
 W()=default; W(const Tensor* t_,const u8* p_):t(t_),p(p_){}
 W(const W&)=delete; W& operator=(const W&)=delete;
 ~W(){
#ifdef TERRA_CUDA
 if(gpu)te_free(dev,gpu);
#endif
 }
 size_t n()const{size_t n=1;for(auto d:t->dims)n=mul(n,d);return n;}
 V row(size_t r=0)const{size_t c=t->dims[0],rb=row_bytes(t->type,c);if(r>=n()/c)throw std::runtime_error("row exceeded "+t->name);V v(c);auto f=format(t->type);auto a=p+r*rb;if(t->type==0){std::memcpy(v.data(),a,c*sizeof(float));return v;}for(size_t i=0;i<c;i++)v[i]=weight(a+i/f.values*f.bytes,t->type,i%f.values);return v;}
 float at(size_t i)const{if(t->type==0){float v;std::memcpy(&v,p+4*i,4);return v;}auto f=format(t->type);return weight(p+i/f.values*f.bytes,t->type,i%f.values);}
 V mv(const V& x,size_t expert=0)const{auto& d=t->dims;if(d.size()<2||x.size()!=d[0]||expert>=(d.size()==3?d[2]:1))throw std::runtime_error("matvec shape "+t->name);size_t r=d[1],rb=row_bytes(t->type,d[0]);V y(r);
#ifdef TERRA_CUDA
 if(gpu){te_matvec(dev,gpu,t->type,d[0],r,expert,x.data(),y.data());return y;}
#endif
 const u8* a=p+expert*r*rb;
 #pragma omp parallel for if(r>=128)
 for(long i=0;i<(long)r;i++)y[i]=dot(a+i*rb,t->type,x.data(),x.size());
 return y;}
};
struct Shape {size_t d=2304,h=24,kv=8,hd=128,rel=16,extent=1024,ff=1152,e=128,top=8,layers=24,start=6,end=18,passes=3,block=6,window=1024,rank=64,vocab=200058;float route_scale=8,eps=1e-6f;};
struct Layer {
 W *q,*k,*v,*r,*o,*gate,*sink,*qn,*rn,*rel,*qn_in,*kn_in,*vn_in,*ffn_norm,*router,*bias,*eg,*eu,*ed,*arq,*fr,*kc,*vc,*oc,*fc;
 int dev=-1; V rel_table; W *merged=nullptr,*gscale=nullptr,*dscale=nullptr; W *msg=nullptr; std::array<W*,4> down{},gain{},forget{};
 W *kd=nullptr,*vd=nullptr,*od=nullptr,*fd=nullptr;
};
V plus(V a,const V& b,float scale=1){require(a.size()==b.size(),"residual size mismatch");for(size_t i=0;i<a.size();i++)a[i]+=scale*b[i];return a;}
float inner(const V&a,const V&b){require(a.size()==b.size(),"inner shape");double n=0;for(size_t i=0;i<a.size();i++)n+=double(a[i])*b[i];return float(n);}
V norm(V a,W* w=nullptr){rms(a,w?w->row():V{});return a;}
V mix(const std::vector<V>& src,const V& query){require(!src.empty(),"empty depth stack");V scores;std::vector<V> vals;for(auto a:src){a=norm(std::move(a));scores.push_back(inner(a,query)/std::sqrt(float(query.size())));vals.push_back(std::move(a));}float hi=*std::max_element(scores.begin(),scores.end()),sum=0;V out(query.size(),0);for(size_t i=0;i<vals.size();i++){float s=std::exp(scores[i]-hi);sum+=s;out=plus(std::move(out),vals[i],s);}for(float& x:out)x/=sum;return out;}
struct State {
 std::unique_ptr<Cache> kv;std::array<std::vector<V>,4> hist;
 void* gpu=nullptr;
 State(size_t cap,size_t heads,size_t dim,size_t window,bool gpu_cache){if(!gpu_cache)kv=std::make_unique<Cache>(cap,heads,dim,window);}
 ~State(){
 #ifdef TERRA_CUDA
 if(gpu)te_attention_destroy(gpu);
 #endif
 }
 void reset(){if(kv)kv->truncate(0);for(auto& h:hist)h.clear();}
};
struct Model {
 GGUF gg;MapFile file;Config c;Shape s;std::map<std::string,std::unique_ptr<W>> ws;
 W *emb,*en,*out,*on,*oq;std::vector<Layer> layers;
 size_t cap=0;std::vector<std::unique_ptr<State>> states;
 size_t pos=0;bool cuda=false,reference=false;std::vector<Visit> visits;
 size_t read(const std::string& key,size_t fallback,const std::string& meta=""){
    auto x=c.find(key);auto m=gg.meta.find("inkling2_loop."+meta);
    if(!meta.empty()&&m!=gg.meta.end()){size_t v=std::stoull(m->second);if(x!=c.end()&&std::stoull(x->second)!=v)throw std::runtime_error("mapping conflicts with model metadata: "+key);return v;}
    return x==c.end()?fallback:std::stoull(x->second);
 }
 void check_meta(const std::string& name,double value){auto i=gg.meta.find("inkling2_loop."+name);if(i!=gg.meta.end()&&std::abs(std::stod(i->second)-value)>1e-5*std::max(1.,std::abs(value)))throw std::runtime_error("unsupported architecture metadata: "+name+"="+i->second);}
 size_t uniform_heads(const std::string& name,size_t fallback){
    auto i=gg.meta.find("inkling2_loop.attention."+name);if(i==gg.meta.end())return fallback;
    std::string v=i->second;if(v.empty()||v[0]!='[')return std::stoull(v);
    v=v.substr(1,v.size()-2);std::replace(v.begin(),v.end(),',',' ');std::istringstream in(v);size_t n=0,x=0,count=0;
    while(in>>x){if(!count)n=x;else if(n!=x)throw std::runtime_error("variable head geometry unsupported");++count;}
    if(count!=s.layers||n==0)throw std::runtime_error("head metadata count mismatch");return n;
 }
 void check_window_pattern(){auto i=gg.meta.find("inkling2_loop.attention.sliding_window_pattern");if(i==gg.meta.end())return;
    std::string v=i->second;if(v.empty()||v[0]!='[')throw std::runtime_error("invalid sliding window metadata");v=v.substr(1,v.size()-2);std::replace(v.begin(),v.end(),',',' ');std::istringstream in(v);size_t j=0,x;
    while(in>>x){if(j>=s.layers||(x!=0&&x!=1&&x!=s.window)||bool(x)!=bool(j%s.block!=s.block-1))throw std::runtime_error("unsupported sliding window layout at layer "+std::to_string(j));++j;}
    if(j!=s.layers)throw std::runtime_error("sliding window pattern length mismatch");
 }
 W* get(std::string key,std::vector<uint64_t> shape,std::initializer_list<std::string> names={},bool optional=false){
  const Tensor* chosen=nullptr;auto it=c.find(key);std::vector<std::string> ns;
  if(it!=c.end())ns.push_back(it->second);else {ns.push_back(key);ns.insert(ns.end(),names.begin(),names.end());}
  for(auto& n:ns){for(auto& t:gg.tensors)if(t.name==n){chosen=&t;break;}if(chosen)break;}
  if(!chosen){if(optional&&it==c.end())return nullptr;throw std::runtime_error("missing tensor "+key+" (audit and set mapping: "+key+"=actual_tensor)");}
  if(!chosen->bytes)throw std::runtime_error("unsupported quantization type_id="+std::to_string(chosen->type)+" for "+chosen->name);
  if(chosen->dims!=shape){std::ostringstream o;o<<"shape/type mismatch "<<key<<" ("<<chosen->name<<") expected";for(auto d:shape)o<<" "<<d;o<<", actual";for(auto d:chosen->dims)o<<" "<<d;throw std::runtime_error(o.str());}
  auto& w=ws[chosen->name];if(!w)w=std::make_unique<W>(chosen,file.p+gg.data_start+chosen->offset);return w.get();}
 Model(const std::string& path,const std::string& mapping,size_t context,bool gpu,bool schema_only=false):gg(path),file(path,gg.size),c(config(mapping)),cap(context),cuda(gpu){
  auto arch=gg.meta.find("general.architecture");if(arch==gg.meta.end()||arch->second!="inkling2_loop")throw std::runtime_error("expected inkling2_loop GGUF");
  s.d=read("d",s.d,"embedding_length");s.layers=read("layers",s.layers,"block_count");
  s.h=uniform_heads("head_count",read("h",s.h));s.kv=uniform_heads("head_count_kv",read("kv",s.kv));
  if((c.count("h")&&read("h",s.h)!=s.h)||(c.count("kv")&&read("kv",s.kv)!=s.kv))throw std::runtime_error("mapping conflicts with attention head metadata");
  s.hd=read("hd",s.hd,"attention.key_length");s.rel=read("rel",s.rel,"attention.relative_length");s.extent=read("extent",s.extent,"attention.relative_extent");
  s.ff=read("ff",s.ff,"expert_feed_forward_length");s.e=read("e",s.e,"expert_count");s.top=read("top",s.top,"expert_used_count");
  s.start=read("start",s.start,"loop.start");s.end=read("end",s.end,"loop.end");s.passes=read("passes",s.passes,"loop.count");s.rank=read("rank",s.rank,"loop.gate_rank");
  s.block=read("block",s.block,"attn_res.block_size");s.window=read("window",s.window,"attention.sliding_window");s.vocab=read("vocab",s.vocab,"vocab_size_unpadded");s.route_scale=float(read("route_scale",s.top));check_meta("expert_weights_scale",s.route_scale);
  require(s.d&&s.h&&s.kv&&s.h%s.kv==0&&s.hd&&s.rel&&s.extent&&s.ff&&s.block&&s.layers%s.block==0&&s.start&&s.start<s.end&&s.end<=s.layers&&s.start%s.block==0&&s.end%s.block==0&&s.top&&s.top<=s.e&&s.vocab&&cap&&cap<=read("trained_context",1048576,"context_length"),"bad model geometry");
  check_meta("attention.value_length",s.hd);check_meta("attention.key_length_swa",s.hd);check_meta("attention.value_length_swa",s.hd);
  check_meta("attention.layer_norm_rms_epsilon",1e-6);check_meta("attention.qk_clip",22.627417);check_meta("attention.relative_clip",8);check_meta("attention.log_scale_alpha",.1);check_meta("attention.log_scale_floor",8192);
  check_meta("activation.situ_beta",4);check_meta("activation.situ_linear_beta",25);check_meta("final_logit_softcapping",30);check_meta("loop.varying",0);check_meta("rope.dimension_count",0);check_meta("shortconv.l_cache",4);check_window_pattern();
  auto d=s.d,q=s.h*s.hd,k=s.kv*s.hd,r=s.h*s.rel;
  size_t pv=read("padded_vocab",201024,"vocab_size");
  emb=get("token_embd.weight",{d,pv});en=get("token_embd_norm.weight",{d},{"token_embd_norm"});out=get("output.weight",{d,pv});on=get("output_norm.weight",{d});oq=get("output_res_query.weight",{d},{"output_res_query"});
  require(s.vocab<=pv,"vocab exceeds embedding");
  for(size_t l=0;l<s.layers;l++){
    Layer a{};std::string b="blk."+std::to_string(l)+".";
    auto g=[&](std::string name,std::vector<uint64_t> sh,std::string alias="",bool opt=false){return get(b+name,sh,{alias.empty()?b+name:b+alias},opt);};
    const bool full=l%s.block==s.block-1;
    a.q=g("attn_q.weight",{d,q});a.k=g("attn_k.weight",{d,k});a.v=g("attn_v.weight",{d,k});a.r=g("attn_rel.weight",{d,r});
    a.o=g("attn_output.weight",{q,d});a.gate=g("attn_gate.weight",{d,q});a.sink=g("attn_sink_proj.weight",{d,s.h});
    a.qn=g("attn_q_clip.weight",{s.hd,s.h});a.rn=g("attn_rel_clip.weight",{s.rel,s.h});
    a.rel=g("attn_rel_bias.weight",{s.rel,s.extent});if(!schema_only){a.rel_table.reserve(s.rel*s.extent);for(size_t j=0;j<s.extent;j++){V row=a.rel->row(j);a.rel_table.insert(a.rel_table.end(),row.begin(),row.end());}}
    if(full){a.qn_in=g("attn_q_inp_norm.weight",{d});a.kn_in=g("attn_k_inp_norm.weight",{d});a.vn_in=g("attn_v_inp_norm.weight",{d});}
    else a.qn_in=a.kn_in=a.vn_in=g("attn_norm.weight",{d});
    a.ffn_norm=g("ffn_norm.weight",{d});a.router=g("ffn_gate_inp.weight",{d,s.e});a.bias=g("exp_probs_b.bias",{s.e});
    a.merged=g("ffn_gate_up_exps.weight",{d,2*s.ff,s.e},"",true);if(!a.merged){a.eg=g("ffn_gate_exps.weight",{d,s.ff,s.e});a.eu=g("ffn_up_exps.weight",{d,s.ff,s.e});}a.ed=g("ffn_down_exps.weight",{s.ff,d,s.e});a.gscale=g("ffn_gate_up_exps.scale",{s.e},"",true);a.dscale=g("ffn_down_exps.scale",{s.e},"",true);
    a.arq=g("attn_res_query.weight",full?std::vector<uint64_t>{d,3}:std::vector<uint64_t>{d},"",l==0);a.fr=g("ffn_res_query.weight",{d});
    a.kc=g("attn_k_conv.weight",{4,k});a.vc=g("attn_v_conv.weight",{4,k});a.oc=g("attn_post_conv.weight",{4,d});a.fc=g("ffn_post_conv.weight",{4,d});
    if(full){a.kd=g("attn_k_conv_proj.weight",{d,4*s.kv});a.vd=g("attn_v_conv_proj.weight",{d,4*s.kv});}
    if(l>=s.start&&l<s.end){
      a.msg=g("loop_msg_query.weight",{d,4},"loop_msg_query");
      std::array<std::string,4> n={"q","k","v","ffn"};
      for(size_t j=0;j<4;j++){std::string p="loop_"+n[j]+"_ctrl_";a.down[j]=g(p+"down.weight",{2*d,s.rank},p+"down");a.gain[j]=g(p+"gain.weight",{s.rank,d},p+"gain");a.forget[j]=g(p+"forget.weight",{s.rank,d},p+"forget");}
    }
    layers.push_back(a);
  }
  if(ws.size()!=gg.tensors.size()){for(auto& t:gg.tensors)if(!ws.count(t.name))throw std::runtime_error("unconsumed tensor: "+t.name+"; explicit graph support required");}
  std::cerr<<"[SCHEMA] "<<ws.size()<<"/"<<gg.tensors.size()<<" tensors mapped, "<<schedule(s.layers,s.start,s.end,s.passes).size()<<" visits, context="<<cap<<"\n";
  if(schema_only)return;
  visits=schedule(s.layers,s.start,s.end,s.passes);
  reference=std::getenv("TERRA_REFERENCE")&&std::string(std::getenv("TERRA_REFERENCE"))=="1";
  // Whole-layer placement keeps each expert pair and its KV cache on one device.
  // Preserve the previous placement and host cache in explicit reference mode.
  if(cuda){
#ifdef TERRA_CUDA
   size_t used[2]={0,0},uploaded=0,free[2]={te_free_memory(0),te_free_memory(1)},planned[2]={0,0};
   auto eligible=[&](const W& w){return w.t->dims.size()>=2&&w.t->bytes>=(reference?65536:16384)&& &w!=emb;};
   auto upload=[&](W& w,int dev){w.dev=dev;w.gpu=te_upload(dev,w.p,w.t->bytes);used[dev]+=w.t->bytes;if(++uploaded%16==0)std::cerr<<"[UPLOAD] "<<uploaded<<" tensors / "<<(used[0]+used[1])/(1024*1024)<<" MiB\n";};
   if(reference){for(auto& it:ws){auto& w=*it.second;if(eligible(w))upload(w,used[0]<=used[1]?0:1);}}
   else{
     std::vector<std::vector<W*>> groups(s.layers+1);
     // Mapping aliases may differ from canonical names, so group by actual Layer pointers.
     for(size_t i=0;i<s.layers;i++){
       auto& a=layers[i];std::set<W*> group={a.q,a.k,a.v,a.r,a.o,a.gate,a.sink,a.qn,a.rn,a.rel,a.qn_in,a.kn_in,a.vn_in,a.ffn_norm,a.router,a.bias,a.eg,a.eu,a.ed,a.merged,a.gscale,a.dscale,a.arq,a.fr,a.kc,a.vc,a.oc,a.fc,a.msg,a.kd,a.vd};
       for(auto* w:a.down)group.insert(w);for(auto* w:a.gain)group.insert(w);for(auto* w:a.forget)group.insert(w);
       for(auto* w:group)if(w&&eligible(*w))groups[i].push_back(w);
     }
     if(eligible(*out))groups.back().push_back(out);
     std::vector<size_t> cost(groups.size(),0),order(groups.size());std::iota(order.begin(),order.end(),0);
     for(size_t i=0;i<groups.size();i++)for(auto* w:groups[i])cost[i]+=w->t->bytes;
     for(auto t:visits){bool local=t.layer%s.block!=s.block-1;size_t rows=local?std::min(cap,s.window):cap;size_t width=s.kv*s.hd,g=s.kv*((s.hd+63)/64),chunks=(rows+127)/128;
       cost[t.layer]+=rows*2*(local?width*2:width+g*4)+s.rel*s.extent*4+(2*width+3*s.h*s.hd+s.h*s.rel+s.h)*4+s.h*chunks*(s.hd+2)*4;
     }
     std::sort(order.begin(),order.end(),[&](size_t a,size_t b){return cost[a]>cost[b];});
     std::vector<int> dest(groups.size(),0);
     const size_t reserve=512ULL<<20;
     for(size_t i:order){int dev=0;auto remaining=[&](int d){return free[d]>planned[d]?free[d]-planned[d]:0;};if(remaining(1)>remaining(0))dev=1;
       if(remaining(dev)<cost[i]+reserve)throw std::runtime_error("not enough free GPU memory for weights and requested context; stop other GPU jobs or lower context");
       dest[i]=dev;planned[dev]+=cost[i];if(i<s.layers)layers[i].dev=dev;
     }
     std::cerr<<"[GPU PLAN] device0="<<planned[0]/1048576<<" MiB device1="<<planned[1]/1048576<<" MiB (weights + KV + attention workspace)\n";
     for(size_t i=0;i<groups.size();i++)for(auto* w:groups[i]){if(w->gpu){require(w->dev==dest[i],"unexpected shared GPU tensor across layers");continue;}upload(*w,dest[i]);}
   }
   std::cerr<<"GPU weights bytes: "<<used[0]<<","<<used[1]<<"\n";
#else
   throw std::runtime_error("CPU build; rebuild with CUDA");
#endif
  }
  states.resize(visits.size());
  for(auto t:visits){
    auto& a=layers[t.layer];size_t window=t.layer%s.block==s.block-1?0:s.window;
    states[t.slot]=std::make_unique<State>(cap,s.kv,s.hd,window,cuda&&!reference);
    #ifdef TERRA_CUDA
    if(cuda&&!reference)states[t.slot]->gpu=te_attention_create(a.dev,cap,s.h,s.kv,s.hd,s.rel,s.extent,window,a.rel_table.data());
    #endif
  }
  if(cuda&&!reference)std::cerr<<"[KV] GPU caches ready: "<<visits.size()<<" visits, "<<cap<<" tokens\n";
 }
 std::vector<V> project(const std::vector<std::pair<W*,const V*>>& tasks){
   std::vector<V> res(tasks.size());
   #ifdef TERRA_CUDA
   if(cuda&&!reference){
     std::array<std::vector<size_t>,2> groups;
     for(size_t j=0;j<tasks.size();j++){auto w=tasks[j].first;if(w->gpu)groups[w->dev].push_back(j);else res[j]=w->mv(*tasks[j].second);}
     for(int dev=0;dev<2;dev++)if(!groups[dev].empty()){
       std::vector<TeMatrix> m;std::vector<const float*> x;std::vector<float*> y;
       for(size_t j:groups[dev]){auto w=tasks[j].first;auto& input=*tasks[j].second;require(w->t->dims.size()==2&&input.size()==w->t->dims[0],"invalid projection shape");res[j].resize(w->t->dims[1]);m.push_back({w->gpu,w->t->type,input.size(),res[j].size()});x.push_back(input.data());y.push_back(res[j].data());}
       te_project(dev,m.size(),m.data(),x.data(),y.data());
     }
     return res;
   }
   #endif
   for(size_t j=0;j<tasks.size();j++)res[j]=tasks[j].first->mv(*tasks[j].second);
   return res;
 }
 V conv(V x,W* w,W* dyn,const V& input,std::vector<V>& hist,const V* precomputed=nullptr){V y=x;V dx=precomputed?*precomputed:(dyn?dyn->mv(input):V{});for(size_t i=0;i<x.size();i++){size_t h=dx.empty()?0:i/(x.size()/(dx.size()/4));for(size_t j=0;j<4;j++){float v=j==0?x[i]:(hist.size()>=j?hist[hist.size()-j][i]:0);y[i]+=(w->at(i*4+3-j)+(dx.empty()?0:dx[4*h+j]))*v;}y[i]/=std::sqrt(dyn?9.f:5.f);}hist.push_back(std::move(x));if(hist.size()>3)hist.erase(hist.begin());return y;}
 V control(V x,Layer& a,size_t j,const std::vector<V>& msg){if(msg.empty())return x;V m=mix(msg,a.msg->row(j));V u=norm(x),v=norm(m);u.insert(u.end(),v.begin(),v.end());u=a.down[j]->mv(u);auto gf=project({{a.gain[j],&u},{a.forget[j],&u}});V& g=gf[0];V& f=gf[1];for(size_t i=0;i<x.size();i++)x[i]=(1-std::tanh(f[i]))*x[i]+std::tanh(g[i])*m[i];return x;}
 V forward(size_t id,bool logits){
  require(id<s.vocab&&pos<cap,"token/context limit");V stream=norm(emb->row(id),en);std::vector<V> blocks,pre_blocks,previous,pass_blocks;
  V pre_stream;size_t pass=0;
  for(size_t step=0;step<visits.size();step++){
    auto t=visits[step];auto& a=layers[t.layer];auto& st=*states[t.slot];bool full=t.layer%s.block==s.block-1;
    if(t.layer==s.start){if(t.pass==0){pre_blocks=blocks;pre_stream=stream;}else{previous=pass_blocks;previous.push_back(stream);blocks=pre_blocks;stream=pre_stream;}pass_blocks.clear();pass=t.pass;}

    auto src=blocks;src.push_back(stream);
    V xq=a.arq?mix(src,a.arq->row(0)):stream,xk=full?mix(src,a.arq->row(1)):xq,xv=full?mix(src,a.arq->row(2)):xq;
    if(t.layer>=s.start&&t.layer<s.end&&pass){xq=control(xq,a,0,previous);xk=control(xk,a,1,previous);xv=control(xv,a,2,previous);}
    xq=norm(xq,a.qn_in);xk=norm(xk,a.kn_in);xv=norm(xv,a.vn_in);
    std::vector<std::pair<W*,const V*>> tasks={{a.q,&xq},{a.k,&xk},{a.v,&xv},{a.r,&xq},{a.gate,&xq},{a.sink,&xq}};
    if(full){tasks.emplace_back(a.kd,&xk);tasks.emplace_back(a.vd,&xv);}
    auto p=project(tasks);
    V q=std::move(p[0]),k=conv(std::move(p[1]),a.kc,a.kd,xk,st.hist[0],full?&p[6]:nullptr),v=conv(std::move(p[2]),a.vc,a.vd,xv,st.hist[1],full?&p[7]:nullptr),r=std::move(p[3]);
    V gate=std::move(p[4]),sink=std::move(p[5]),qn,rn;for(size_t h=0;h<s.h;h++){auto v=a.qn->row(h);qn.insert(qn.end(),v.begin(),v.end());v=a.rn->row(h);rn.insert(rn.end(),v.begin(),v.end());}
    auto splitnorm=[&](V& x,size_t width,const V& w,float bound,float scale){for(size_t i=0;i<x.size();i+=width){V z(x.begin()+i,x.begin()+i+width);if(bound>0){if(!w.empty())for(size_t j=0;j<width;j++)z[j]*=w[i+j];clip(z,bound);}else rms(z,w);for(size_t j=0;j<width;j++)x[i+j]=z[j]*scale;}};
    float scale=full?log_scale(pos):1;splitnorm(q,s.hd,qn,22.627417f,scale);splitnorm(k,s.hd,{},22.627417f,1);splitnorm(v,s.hd,{},0,1);splitnorm(r,s.rel,rn,8,scale);
    const V& table=a.rel_table;V y(q.size());
    #ifdef TERRA_CUDA
    if(st.gpu)te_attention_step(st.gpu,pos,k.data(),v.data(),q.data(),r.data(),sink.data(),gate.data(),y.data());
    else
    #endif
    {
      st.kv->append(k,v);
      #pragma omp parallel for if(s.h>=8)
      for(long h=0;h<(long)s.h;h++){V qh(q.begin()+h*s.hd,q.begin()+(h+1)*s.hd),rh(r.begin()+h*s.rel,r.begin()+(h+1)*s.rel);V z=attention(*st.kv,h/(s.h/s.kv),qh,rh,table,s.extent,sink[h]);for(size_t j=0;j<s.hd;j++)y[h*s.hd+j]=z[j]*sigmoid(gate[h*s.hd+j]);}
    }
    V attn_out=conv(a.o->mv(y),a.oc,nullptr,xq,st.hist[2]);
    if(t.layer%s.block==0){if(t.layer>s.start&&t.layer<s.end)pass_blocks.push_back(stream);blocks.push_back(std::move(stream));stream=std::move(attn_out);}
    else stream=plus(std::move(stream),attn_out);
    src=blocks;src.push_back(stream);
    V x=a.fr?mix(src,a.fr->row()):stream;if(t.layer>=s.start&&t.layer<s.end&&pass)x=control(x,a,3,previous);x=norm(x,a.ffn_norm);
    auto selected=route(a.router->mv(x),a.bias->row(),s.top,s.route_scale);V f(s.d,0);
    #ifdef TERRA_CUDA
    if(cuda&&!reference&&a.merged&&a.merged->gpu&&a.ed->gpu&&a.merged->dev==a.ed->dev){
      std::vector<int> ids;V probs,scales;auto gs=a.gscale?a.gscale->row():V{},ds=a.dscale?a.dscale->row():V{};
      for(auto [e,p]:selected){ids.push_back(int(e));probs.push_back(p*(ds.empty()?1:ds[e]));scales.push_back(gs.empty()?1:gs[e]);}
      te_moe(a.merged->dev,{a.merged->gpu,a.merged->t->type,s.d,2*s.ff},{a.ed->gpu,a.ed->t->type,s.ff,s.d},s.ff,s.d,ids.size(),ids.data(),probs.data(),scales.data(),x.data(),f.data());
    }else
    #endif
    for(auto [e,p]:selected){V g,u;if(a.merged){auto gu=a.merged->mv(x,e);g.assign(gu.begin(),gu.begin()+s.ff);u.assign(gu.begin()+s.ff,gu.end());}else{g=a.eg->mv(x,e);u=a.eu->mv(x,e);}if(a.gscale){float sc=a.gscale->row()[e];for(float& v:g)v*=sc;for(float& v:u)v*=sc;}for(size_t j=0;j<g.size();j++)g[j]=4*std::tanh(g[j]/4)*sigmoid(g[j])*25*std::tanh(u[j]/25);f=plus(std::move(f),a.ed->mv(g,e),p*(a.dscale?a.dscale->row()[e]:1));}
    stream=plus(std::move(stream),conv(std::move(f),a.fc,nullptr,x,st.hist[3]));
  }
  ++pos;if(!logits)return {};blocks.push_back(stream);V z=out->mv(norm(mix(blocks,oq->row()),on));z.resize(s.vocab);for(float& x:z){if(!std::isfinite(x))throw std::runtime_error("nonfinite logits");x=30*std::tanh(x/30);}return z;
 }
};
#ifdef TERRA_CUDA
static void gpu_extra_checks(){
 // Relative/sink attention, local wrap and cross-tile global attention.
 for(int dev=0;dev<2;dev++)for(size_t window:{size_t(0),size_t(17)}){
   constexpr size_t H=4,K=2,D=128,R=16,E=32,N=145;
   V table(E*R),q(H*D),r(H*R),k(K*D),v(K*D),sink(H),gate(H*D),y(H*D);
   auto fill=[](V& x,int seed){for(size_t j=0;j<x.size();j++)x[j]=float(int((j*13+seed*7)%47)-23)/37;};
   fill(table,1);fill(sink,2);fill(gate,3);Cache cpu(N,K,D,window);
   std::unique_ptr<void,decltype(&te_attention_destroy)> gpu(te_attention_create(dev,N,H,K,D,R,E,window,table.data()),te_attention_destroy);
   for(size_t i=0;i<N;i++){
     fill(q,i+4);fill(r,i+5);fill(k,i+6);fill(v,i+7);cpu.append(k,v);
     te_attention_step(gpu.get(),i,k.data(),v.data(),q.data(),r.data(),sink.data(),gate.data(),y.data());
     if(i%13==0||i==N-1){for(size_t h=0;h<H;h++){
       auto z=attention(cpu,h/(H/K),V(q.begin()+h*D,q.begin()+(h+1)*D),V(r.begin()+h*R,r.begin()+(h+1)*R),table,E,sink[h]);
       for(size_t j=0;j<D;j++){float ref=z[j]*sigmoid(gate[h*D+j]);if(!std::isfinite(y[h*D+j])||std::abs(y[h*D+j]-ref)>3e-4*(1+std::abs(ref)))throw std::runtime_error("CUDA attention parity mismatch");}
     }}
   }
   std::cout<<"PASS CUDA "<<dev<<" attention parity ("<<(window?"local ring wrap":"global int8 + tiles")<<")"<<std::endl;
 }
 for(int dev=0;dev<2;dev++){
   constexpr size_t D=256,F=32,E=4,TOP=3;
   V up(E*2*F*D),down(E*D*F),x(D),y(D),ref(D);int ids[TOP]={3,0,2};float p[TOP]={0.25f,0.5f,0.25f},g[TOP]={1,0.9f,1.1f};
   for(size_t j=0;j<up.size();j++)up[j]=float(int((j*7+j/11)%29)-14)/128;
   for(size_t j=0;j<down.size();j++)down[j]=float(int((j*3+j/5)%31)-15)/128;
   for(size_t j=0;j<D;j++)x[j]=float(int(j%23)-11)/16;
   std::unique_ptr<void,std::function<void(void*)>> a(te_upload(dev,up.data(),up.size()*4),[&](void* p){te_free(dev,p);}),b(te_upload(dev,down.data(),down.size()*4),[&](void* p){te_free(dev,p);});
   te_moe(dev,{a.get(),0,D,2*F},{b.get(),0,F,D},F,D,TOP,ids,p,g,x.data(),y.data());
   for(size_t t=0;t<TOP;t++){V h(F);for(size_t j=0;j<F;j++){float aa=dot((const u8*)(up.data()+(ids[t]*2*F+j)*D),0,x.data(),D)*g[t],bb=dot((const u8*)(up.data()+(ids[t]*2*F+F+j)*D),0,x.data(),D)*g[t];h[j]=4*std::tanh(aa/4)*sigmoid(aa)*25*std::tanh(bb/25);}
     for(size_t j=0;j<D;j++)ref[j]+=p[t]*dot((const u8*)(down.data()+(ids[t]*D+j)*F),0,h.data(),F);}
   for(size_t j=0;j<D;j++)if(!std::isfinite(y[j])||std::abs(y[j]-ref[j])>0.001*(1+std::abs(ref[j])))throw std::runtime_error("CUDA MoE parity mismatch");
   std::cout<<"PASS CUDA "<<dev<<" fused selected-expert MoE"<<std::endl;
   // Grouped matrix launches, two independent inputs and output slices.
   V y1(2*F),y2(2*F),x2=x;for(float& v:x2)v*=0.5f;
   TeMatrix m[2]={{a.get(),0,D,2*F},{a.get(),0,D,2*F}};const float* xx[2]={x.data(),x2.data()};float* yy[2]={y1.data(),y2.data()};
   te_project(dev,2,m,xx,yy);
   for(size_t j=0;j<2*F;j++){float r=dot((const u8*)(up.data()+j*D),0,x.data(),D);if(std::abs(y1[j]-r)>0.001*(1+std::abs(r))||std::abs(y2[j]-0.5f*r)>0.001*(1+std::abs(r)))throw std::runtime_error("CUDA group projection mismatch");}
   std::cout<<"PASS CUDA "<<dev<<" grouped projections"<<std::endl;
   // Mixed packed formats exercise the same expert-index path as Inkling.
   std::vector<u8> qup(E*2*F*144,0),qdown(E*D*22,0);
   for(size_t i=0;i<qup.size()/144;i++){auto* w=qup.data()+i*144;w[1]=0x20;w[3]=0x20;for(size_t j=4;j<16;j++)w[j]=1;for(size_t j=16;j<144;j++)w[j]=(i*17+j*13)%256;}
   for(size_t i=0;i<qdown.size()/22;i++){auto* w=qdown.data()+i*22;w[1]=0x20;for(size_t j=2;j<22;j++)w[j]=(i*19+j*7)%256;}
   std::unique_ptr<void,std::function<void(void*)>> qa(te_upload(dev,qup.data(),qup.size()),[&](void* p){te_free(dev,p);}),qb(te_upload(dev,qdown.data(),qdown.size()),[&](void* p){te_free(dev,p);});
   te_moe(dev,{qa.get(),12,D,2*F},{qb.get(),6,F,D},F,D,TOP,ids,p,g,x.data(),y.data());std::fill(ref.begin(),ref.end(),0);
   for(size_t t=0;t<TOP;t++){V h(F);for(size_t j=0;j<F;j++){float aa=dot(qup.data()+(ids[t]*2*F+j)*144,12,x.data(),D)*g[t],bb=dot(qup.data()+(ids[t]*2*F+F+j)*144,12,x.data(),D)*g[t];h[j]=4*std::tanh(aa/4)*sigmoid(aa)*25*std::tanh(bb/25);}
     for(size_t j=0;j<D;j++)ref[j]+=p[t]*dot(qdown.data()+(ids[t]*D+j)*22,6,h.data(),F);}
   for(size_t j=0;j<D;j++)if(!std::isfinite(y[j])||std::abs(y[j]-ref[j])>0.001*(1+std::abs(ref[j])))throw std::runtime_error("CUDA packed MoE parity mismatch");
   std::cout<<"PASS CUDA "<<dev<<" packed Q4_K + Q5_0 MoE"<<std::endl;
 }
 te_attention_check();
}
#endif
int main(int ac,char** av){try{
 if(ac<3)throw std::runtime_error("usage: terra-native audit MODEL | validate MODEL MAP CTX [cuda] | generate MODEL MAP CTX MAX TEMP SEED EOS [cuda]");
 std::string cmd=av[1],path=av[2];
 if(cmd=="cuda-check"){
#ifdef TERRA_CUDA
   // Synthetic Q4_K row with known scales, packed nibble values and independent CPU dot.
   size_t c=512,r=9;std::vector<u8> w(r*2*144);V x(c),y(r);
   for(size_t b=0;b<r*2;b++){u8* p=w.data()+b*144;p[0]=0;p[1]=0x38;p[2]=0;p[3]=0x34;for(int j=4;j<16;j++)p[j]=1;for(int j=16;j<144;j++)p[j]=(b+j)%256;}
   for(size_t i=0;i<c;i++)x[i]=float(int(i%17)-8)/8;
   for(int dev=0;dev<2;dev++){void* p=te_upload(dev,w.data(),w.size());try{te_matvec(dev,p,12,c,r,0,x.data(),y.data());for(size_t j=0;j<r;j++){float ref=dot(w.data()+j*288,12,x.data(),c);if(std::abs(y[j]-ref)>0.001*(1+std::abs(ref)))throw std::runtime_error("GPU numeric mismatch");}}catch(...){te_free(dev,p);throw;}te_free(dev,p);std::cout<<"PASS CUDA "<<dev<<" Q4_K matrix-vector"<<std::endl;}
   c=1152;r=9;size_t rb=row_bytes(6,c);w.assign(r*rb,0);x.resize(c);
   for(size_t i=0;i<c;i++)x[i]=float(int(i%17)-8)/8;
   for(size_t b=0;b<r*c/32;b++){u8* p=w.data()+b*22;p[1]=0x30;for(int j=2;j<22;j++)p[j]=(b*11+j*17)%256;}
   for(int dev=0;dev<2;dev++){void* p=te_upload(dev,w.data(),w.size());try{te_matvec(dev,p,6,c,r,0,x.data(),y.data());for(size_t j=0;j<r;j++){float ref=dot(w.data()+j*rb,6,x.data(),c);if(std::abs(y[j]-ref)>0.001*(1+std::abs(ref)))throw std::runtime_error("Q5_0 GPU numeric mismatch");}}catch(...){te_free(dev,p);throw;}te_free(dev,p);std::cout<<"PASS CUDA "<<dev<<" Q5_0 matrix-vector (1152 columns)"<<std::endl;}gpu_extra_checks();return 0;
#else
   throw std::runtime_error("CUDA check requires CUDA build");
#endif
 }
 if(cmd=="audit"){GGUF g(path);for(auto& [k,v]:g.meta)if(v.size()<500)std::cout<<"META "<<k<<"="<<v<<"\n";for(auto& t:g.tensors){std::cout<<"TENSOR "<<t.name<<" "<<format(t.type).name;for(auto d:t.dims)std::cout<<" "<<d;std::cout<<" type_id="<<t.type<<" bytes="<<t.bytes<<" offset="<<t.offset<<"\n";}return 0;}
 if(cmd!="validate"&&cmd!="generate")throw std::runtime_error("unknown command");if(ac<5||(cmd=="generate"&&ac<9))throw std::runtime_error("missing arguments");bool gpu=std::string(av[ac-1])=="cuda";size_t ctx=std::stoull(av[4]);Model m(path,std::string(av[3])=="-"?"":av[3],ctx,gpu,cmd=="validate"&&!gpu);std::cerr<<"[NATIVE] graph loaded, weights="<<m.ws.size()<<" context="<<ctx<<" backend="<<(gpu?"own CUDA matvec":"CPU")<<"\n";
 if(cmd=="validate"){std::cout<<"GRAPH VALIDATED (schema only; not numeric parity)\n";return 0;}std::cout<<"ONLINE\n"<<std::flush;
 std::vector<size_t> history;V saved_logits;
 do {
 size_t max=std::stoull(av[5]),eos=std::stoull(av[8]);double temp=std::stod(av[6]);std::mt19937 gen(std::stoul(av[7]));std::string line;if(!std::getline(std::cin,line))return 0;std::istringstream in(line);std::vector<size_t> ids;size_t id;if(line.rfind("REQ ",0)==0){std::string tag;in>>tag>>max>>temp;unsigned seed=0;require(bool(in>>seed),"invalid request seed");gen.seed(seed);}while(in>>id)ids.push_back(id);require(in.eof()&&!ids.empty()&&max>0&&max<=ctx&&ids.size()<=ctx-max&&std::isfinite(temp)&&temp>=0,"invalid prompt, output or context");
 auto t0=std::chrono::steady_clock::now();V z;size_t cached=0;
 if(!m.reference&&!history.empty()&&saved_logits.size()==m.s.vocab&&ids.size()>=history.size()&&std::equal(history.begin(),history.end(),ids.begin())){cached=history.size();z=saved_logits;}
 else{for(auto& st:m.states)st->reset();m.pos=0;history.clear();saved_logits.clear();}
 if(cached)std::cerr<<"[PREFIX] reused "<<cached<<" evaluated tokens\n";
 auto last_progress=t0;
 for(size_t i=cached;i<ids.size();i++){z=m.forward(ids[i],i+1==ids.size());history.push_back(ids[i]);auto now=std::chrono::steady_clock::now();if(std::chrono::duration<double>(now-last_progress).count()>=10){std::cerr<<"[PREFILL] "<<i+1<<"/"<<ids.size()<<" tokens\n";last_progress=now;}}
 saved_logits=z;auto t1=std::chrono::steady_clock::now();
 std::cout<<"READY "<<ids.size()<<"\n"<<std::flush;size_t emitted=0;
 for(size_t j=0;j<max;j++){if(temp==0)id=std::max_element(z.begin(),z.end())-z.begin();else{float mx=*std::max_element(z.begin(),z.end());std::vector<double> p;for(float a:z)p.push_back(std::exp((a-mx)/temp));double mass=std::accumulate(p.begin(),p.end(),0.);double u=std::uniform_real_distribution<double>(0.,mass)(gen);id=p.size()-1;for(size_t i=0;i<p.size();i++){u-=p[i];if(u<=0){id=i;break;}}}if(id==eos)break;++emitted;std::cout<<"TOKEN "<<id<<"\n"<<std::flush;if(j+1<max){z=m.forward(id,true);history.push_back(id);saved_logits=z;}}
 auto t2=std::chrono::steady_clock::now();double pp=std::chrono::duration<double>(t1-t0).count(),tg=std::chrono::duration<double>(t2-t1).count();std::cout<<"TIMING "<<pp<<" "<<tg<<" "<<emitted<<"\nEND "<<(id==eos?"stop":"length")<<"\n"<<std::flush;
 }while(true);
 }catch(const std::exception& e){std::cerr<<"[FATAL] "<<e.what()<<"\n";return 1;}}
