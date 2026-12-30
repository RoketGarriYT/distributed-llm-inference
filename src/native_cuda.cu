#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include "quant.hpp"
#include "cuda_backend.hpp"
#include <algorithm>
#include <memory>
#include <iostream>
using namespace terra;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static void device(int d){check(cudaSetDevice(d));}
size_t te_free_memory(int d){device(d);size_t a,b;check(cudaMemGetInfo(&a,&b));return a;}
void* te_upload(int d,const void* p,size_t n){device(d);void* dst=nullptr;check(cudaMalloc(&dst,n));try{check(cudaMemcpy(dst,p,n,cudaMemcpyHostToDevice));}catch(...){cudaFree(dst);throw;}return dst;}
void te_free(int d,void* p){if(p){cudaSetDevice(d);cudaFree(p);}}
template<class T>struct Buffer{
 T* p=nullptr;size_t count=0;int dev=-1;
 Buffer()=default;Buffer(const Buffer&)=delete;Buffer&operator=(const Buffer&)=delete;
 void ensure(size_t n,int d){if(n<=count&&dev==d)return;if(p){te_free(dev,p);p=nullptr;count=0;}device(d);check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));count=n;dev=d;}
 ~Buffer(){te_free(dev,p);}
 void put(const T* v,size_t n,int d){ensure(n,d);check(cudaMemcpy(p,v,n*sizeof(T),cudaMemcpyHostToDevice));}
};
template<unsigned T>__device__ float rowdot(const u8* a,int block,int bytes,size_t cols,const float* x){
 int lane=threadIdx.x&31;float v=0;
 // Compile-time type dispatch permits specialized unpacking and constant folding.
 for(size_t i=lane;i<cols;i+=32)v=fmaf(weight(a+(i/block)*bytes,T,i%block),x[i],v);
 for(int delta=16;delta;delta/=2)v+=__shfl_down_sync(0xffffffff,v,delta);
 return v;
}
template<unsigned T>__global__ void mv(const u8* b,int block,int bytes,size_t cols,size_t rows,size_t expert,const float* x,float* y){
 int lane=threadIdx.x&31,warp=threadIdx.x/32;size_t row=blockIdx.x*4+warp;if(row>=rows)return;
 const u8* a=b+(expert*rows+row)*(cols/block)*bytes;
 float v=rowdot<T>(a,block,bytes,cols,x);if(!lane)y[row]=v;
}
#define TE_TYPES(F) F(0) F(1) F(2) F(3) F(6) F(7) F(8) F(12) F(13) F(14) F(30)
static void launch_mv(TeMatrix a,size_t e,const float* x,float* y){
 auto f=format(a.type);if(!f.values)throw std::runtime_error("unsupported CUDA matrix type");
 #define RUN(T) case T: mv<T><<<(a.rows+3)/4,128>>>((const u8*)a.data,f.values,f.bytes,a.cols,a.rows,e,x,y);break;
 switch(a.type){TE_TYPES(RUN) default:throw std::runtime_error("unsupported matvec format");}
 #undef RUN
 check(cudaGetLastError());
}
struct Work {Buffer<float>x,y,gu,hidden,down,scales;Buffer<int>ids;};
static Work work[16];
void te_matvec(int d,void* p,unsigned t,size_t c,size_t r,size_t e,const float* x,float* y){
 device(d);auto& b=work[d];b.x.put(x,c,d);b.y.ensure(r,d);
 launch_mv({p,t,c,r},e,b.x.p,b.y.p);check(cudaMemcpy(y,b.y.p,r*sizeof(float),cudaMemcpyDeviceToHost));
}
void te_project(int d,size_t n,const TeMatrix* m,const float* const* inputs,float* const* outputs){
 if(!n||n>16)throw std::runtime_error("bad projection group count");device(d);auto& b=work[d];
 std::vector<float> x,y;std::vector<size_t> xo,yo;size_t rows=0;
 for(size_t j=0;j<n;j++){xo.push_back(x.size());yo.push_back(rows);x.insert(x.end(),inputs[j],inputs[j]+m[j].cols);rows+=m[j].rows;}
 y.resize(rows);b.x.put(x.data(),x.size(),d);b.y.ensure(rows,d);
 for(size_t j=0;j<n;j++)launch_mv(m[j],0,b.x.p+xo[j],b.y.p+yo[j]);
 check(cudaMemcpy(y.data(),b.y.p,rows*sizeof(float),cudaMemcpyDeviceToHost));
 for(size_t j=0;j<n;j++)std::copy(y.begin()+yo[j],y.begin()+yo[j]+m[j].rows,outputs[j]);
}
// Selected experts are processed together, with one host transfer per MoE.
template<unsigned T>__global__ void expert_mv(const u8* b,int block,int bytes,size_t cols,size_t rows,const int* ids,const float* x,float* y,bool per_expert){
 size_t slot=blockIdx.y;size_t row=blockIdx.x*4+threadIdx.x/32;if(row>=rows)return;
 const u8* a=b+(size_t(ids[slot])*rows+row)*(cols/block)*bytes;
 float v=rowdot<T>(a,block,bytes,cols,x+(per_expert?slot*cols:0));
 if(!(threadIdx.x&31))y[slot*rows+row]=v;
}
static void launch_expert(TeMatrix m,size_t top,const int* ids,const float* x,float* y,bool per){
 auto f=format(m.type);dim3 grid((m.rows+3)/4,top);
 #define RUN(T) case T: expert_mv<T><<<grid,128>>>((const u8*)m.data,f.values,f.bytes,m.cols,m.rows,ids,x,y,per);break;
 switch(m.type){TE_TYPES(RUN) default:throw std::runtime_error("unsupported expert format");}
 #undef RUN
 check(cudaGetLastError());
}
__global__ void activation(const float* gu,float* hidden,const float* scales,size_t ff,size_t top){
 size_t n=blockIdx.x*blockDim.x+threadIdx.x;if(n>=ff*top)return;size_t slot=n/ff,j=n%ff;
 float scale=scales[slot+top],g=gu[slot*2*ff+j]*scale,u=gu[slot*2*ff+ff+j]*scale;
 hidden[n]=4.f*tanhf(g/4.f)*(g>=0?1.f/(1.f+expf(-g)):expf(g)/(1.f+expf(g)))*25.f*tanhf(u/25.f);
}
__global__ void reduce_experts(const float* in,const float* scales,float* out,size_t dim,size_t top){
 size_t j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=dim)return;float sum=0;
 for(size_t e=0;e<top;e++)sum+=in[e*dim+j]*scales[e];out[j]=sum;
}
void te_moe(int d,TeMatrix up,TeMatrix down,size_t ff,size_t dim,size_t top,const int* ids,const float* route,const float* gscale,const float* x,float* out){
 if(up.cols!=dim||up.rows!=ff*2||down.cols!=ff||down.rows!=dim||top==0||top>128)throw std::runtime_error("bad CUDA MoE shape");
 device(d);auto& b=work[d];b.x.put(x,dim,d);b.ids.put(ids,top,d);
 std::vector<float> s(route,route+top);s.insert(s.end(),gscale,gscale+top);b.scales.put(s.data(),s.size(),d);
 b.gu.ensure(top*ff*2,d);b.hidden.ensure(top*ff,d);b.down.ensure(top*dim,d);b.y.ensure(dim,d);
 launch_expert(up,top,b.ids.p,b.x.p,b.gu.p,false);
 activation<<<(top*ff+255)/256,256>>>(b.gu.p,b.hidden.p,b.scales.p,ff,top);check(cudaGetLastError());
 launch_expert(down,top,b.ids.p,b.hidden.p,b.down.p,true);
 reduce_experts<<<(dim+255)/256,256>>>(b.down.p,b.scales.p,b.y.p,dim,top);check(cudaGetLastError());
 check(cudaMemcpy(out,b.y.p,dim*sizeof(float),cudaMemcpyDeviceToHost));
}
// One physical layer visit owns one KV store. Local FP16 ring, full int8 with
// per-head group-64 scales. Attention reduces independent 128-position tiles.
static constexpr int TILE=128;
struct Attn {
 int dev;size_t cap,h,kv,dim,rel,extent,slots,groups;bool local;
 Buffer<__half> halfkv;Buffer<int8_t> qkv;Buffer<float> scale,table,input,partial,sums,maxima,output;
 Attn(int d,size_t c,size_t hh,size_t k,size_t dm,size_t r,size_t e,size_t w):dev(d),cap(c),h(hh),kv(k),dim(dm),rel(r),extent(e),slots(w?std::min(c,w):c),groups(k*((dm+63)/64)),local(w!=0){}
};
void* te_attention_create(int d,size_t cap,size_t h,size_t kv,size_t dim,size_t rel,size_t extent,size_t window,const float* table){
 if(!cap||!h||!kv||h%kv||!dim||dim>128||!rel||rel>32||!extent)throw std::runtime_error("unsupported CUDA attention geometry");
 device(d);auto a=std::make_unique<Attn>(d,cap,h,kv,dim,rel,extent,window);size_t width=kv*dim;
 if(a->local)a->halfkv.ensure(2*a->slots*width,d);
 else{a->qkv.ensure(2*a->slots*width,d);a->scale.ensure(2*a->slots*a->groups,d);}
 a->table.put(table,rel*extent,d);a->input.ensure(2*width+2*h*dim+h*rel+h,d);
 size_t chunks=(a->slots+TILE-1)/TILE;a->partial.ensure(h*chunks*dim,d);a->sums.ensure(h*chunks,d);a->maxima.ensure(h*chunks,d);a->output.ensure(h*dim,d);
 return a.release();
}
void te_attention_destroy(void* p){delete static_cast<Attn*>(p);}
__global__ void store_half(__half* cache,const float* in,size_t row,size_t width){
 size_t j=blockIdx.x*blockDim.x+threadIdx.x;if(j<2*width)cache[row*2*width+j]=__float2half_rn(in[j]);
}
__global__ void store_q8(int8_t* cache,float* scales,const float* in,size_t row,size_t kv,size_t dim,size_t groups){
 size_t g=blockIdx.x,plane=g/groups,head=(g%groups)/((dim+63)/64),offset=((g%groups)%((dim+63)/64))*64+threadIdx.x;
 size_t width=kv*dim;bool valid=offset<dim;
 size_t j=plane*width+head*dim+offset;float x=valid?in[j]:0;__shared__ float maxima[64];maxima[threadIdx.x]=fabsf(x);__syncthreads();
 for(int s=32;s;s/=2){if(threadIdx.x<s)maxima[threadIdx.x]=fmaxf(maxima[threadIdx.x],maxima[threadIdx.x+s]);__syncthreads();}
 float scale=maxima[0]/127.f;if(!threadIdx.x)scales[row*2*groups+g]=scale;
 if(valid){int q=scale?int(roundf(x/scale)):0;cache[row*2*width+j]=int8_t(q<-127?-127:(q>127?127:q));}
}
template<bool LOCAL>__device__ float loadkv(const __half* h,const int8_t* q,const float* sc,size_t row,size_t plane,size_t head,size_t j,size_t kv,size_t dim,size_t groups){
 size_t idx=(row*2+plane)*kv*dim+head*dim+j;
 if(LOCAL)return __half2float(h[idx]);
 return float(q[idx])*sc[(row*2+plane)*groups+head*((dim+63)/64)+j/64];
}
template<bool LOCAL>__global__ void attention_tiles(const __half* halfkv,const int8_t* qkv,const float* scales,const float* input,const float* table,size_t start,size_t pos,size_t h,size_t kv,size_t dim,size_t rel,size_t extent,size_t slots,size_t groups,size_t chunks,float* partial,float* sums,float* maxima){
 size_t head=blockIdx.y,chunk=blockIdx.x,kh=head/(h/kv),base=start+chunk*TILE;
 size_t count=pos+1-base<size_t(TILE)?pos+1-base:size_t(TILE),width=kv*dim;
 const float* q=input+2*width+head*dim;const float* r=input+2*width+h*dim+head*rel;
 __shared__ float weights[TILE];__shared__ float reduce[128];__shared__ float high,mass;
 int lane=threadIdx.x&31,warp=threadIdx.x/32;
 // One warp scores each cache row; avoid storing full attention matrices.
 for(size_t i=warp;i<count;i+=4){
  size_t absolute=base+i,row=LOCAL?absolute%slots:absolute;float z=0;
  for(size_t j=lane;j<dim;j+=32)z+=q[j]*loadkv<LOCAL>(halfkv,qkv,scales,row,0,kh,j,kv,dim,groups);
  for(int delta=16;delta;delta/=2)z+=__shfl_down_sync(0xffffffff,z,delta);
  float rz=0;size_t distance=pos-absolute;if(distance<extent)for(size_t j=lane;j<rel;j+=32)rz+=r[j]*table[distance*rel+j];
  for(int delta=16;delta;delta/=2)rz+=__shfl_down_sync(0xffffffff,rz,delta);
  if(!lane)weights[i]=z*rsqrtf(float(dim))+rz;
 }
 __syncthreads();
 unsigned t=threadIdx.x;reduce[t]=t<count?weights[t]:-CUDART_INF_F;__syncthreads();
 for(int step=64;step;step/=2){if(t<step)reduce[t]=fmaxf(reduce[t],reduce[t+step]);__syncthreads();}
 if(t==0)high=reduce[0];__syncthreads();
 if(t<count)weights[t]=expf(weights[t]-high);
 reduce[t]=t<count?weights[t]:0;__syncthreads();
 for(int step=64;step;step/=2){if(t<step)reduce[t]+=reduce[t+step];__syncthreads();}
 if(t==0){mass=reduce[0];maxima[head*chunks+chunk]=high;sums[head*chunks+chunk]=mass;}
 if(t<dim){float v=0;for(size_t i=0;i<count;i++){size_t row=LOCAL?(base+i)%slots:base+i;v+=weights[i]*loadkv<LOCAL>(halfkv,qkv,scales,row,1,kh,t,kv,dim,groups);}
 partial[(head*chunks+chunk)*dim+t]=v;}
}
__global__ void attention_finish(const float* partial,const float* sums,const float* maxima,const float* input,size_t dim,size_t h,size_t kv,size_t rel,size_t chunks,float* output){
 size_t head=blockIdx.x,t=threadIdx.x,width=kv*dim,idx=head*chunks;
 const float* sink=input+2*width+h*dim+h*rel;const float* gate=sink+h;
 extern __shared__ float factors[];__shared__ float red[128],high,den;
 float m=sink[head];for(size_t j=t;j<chunks;j+=128)m=fmaxf(m,maxima[idx+j]);red[t]=m;__syncthreads();
 for(int s=64;s;s/=2){if(t<s)red[t]=fmaxf(red[t],red[t+s]);__syncthreads();}
 if(!t)high=red[0];__syncthreads();
 float sum=t==0?expf(sink[head]-high):0;
 for(size_t j=t;j<chunks;j+=128){float a=expf(maxima[idx+j]-high);factors[j]=a;sum+=sums[idx+j]*a;}red[t]=sum;__syncthreads();
 for(int s=64;s;s/=2){if(t<s)red[t]+=red[t+s];__syncthreads();}
 if(!t)den=red[0];__syncthreads();
 if(t<dim){float v=0;for(size_t j=0;j<chunks;j++)v+=partial[(idx+j)*dim+t]*factors[j];float g=gate[head*dim+t];output[head*dim+t]=(v/den)*(g>=0?1.f/(1.f+expf(-g)):expf(g)/(1.f+expf(g)));}
}
void te_attention_step(void* ptr,size_t pos,const float* k,const float* v,const float* q,const float* r,const float* sink,const float* gate,float* y){
 auto& a=*static_cast<Attn*>(ptr);if(pos>=a.cap)throw std::runtime_error("CUDA KV capacity exceeded");device(a.dev);
 size_t width=a.kv*a.dim,qwidth=a.h*a.dim,rwidth=a.h*a.rel;
 std::vector<float> in;in.reserve(2*width+2*qwidth+rwidth+a.h);
 for(auto z: {std::pair<const float*,size_t>{k,width},{v,width},{q,qwidth},{r,rwidth},{sink,a.h},{gate,qwidth}})in.insert(in.end(),z.first,z.first+z.second);
 a.input.put(in.data(),in.size(),a.dev);
 size_t row=a.local?pos%a.slots:pos;
 if(a.local)store_half<<<(2*width+255)/256,256>>>(a.halfkv.p,a.input.p,row,width);
 else store_q8<<<2*a.groups,64>>>(a.qkv.p,a.scale.p,a.input.p,row,a.kv,a.dim,a.groups);
 check(cudaGetLastError());
 size_t start=a.local&&pos+1>a.slots?pos+1-a.slots:0,chunks=(pos+1-start+TILE-1)/TILE;dim3 grid(chunks,a.h);
 #define ARGS a.halfkv.p,a.qkv.p,a.scale.p,a.input.p,a.table.p,start,pos,a.h,a.kv,a.dim,a.rel,a.extent,a.slots,a.groups,chunks,a.partial.p,a.sums.p,a.maxima.p
 if(a.local)attention_tiles<true><<<grid,128>>>(ARGS);else attention_tiles<false><<<grid,128>>>(ARGS);
 #undef ARGS
 check(cudaGetLastError());attention_finish<<<a.h,128,chunks*sizeof(float)>>>(a.partial.p,a.sums.p,a.maxima.p,a.input.p,a.dim,a.h,a.kv,a.rel,chunks,a.output.p);check(cudaGetLastError());
 check(cudaMemcpy(y,a.output.p,qwidth*sizeof(float),cudaMemcpyDeviceToHost));
}
// At the full configured position, previous rows have exactly zero keys and
// values; only the final value is nonzero. This exercises all 131072 positions
// in the actual grouped 128-dimensional cache without model prefill.
void te_attention_check(){
 constexpr size_t N=131072,D=128,H=24,K=8,R=16,E=1024;
 std::vector<float> z(K*D,0),v(K*D,1),q(H*D,0),r(H*R,0),sink(H,0),gate(H*D,0),table(R*E,0),out(H*D);
 for(int d=0;d<2;d++){
   std::unique_ptr<Attn> a(static_cast<Attn*>(te_attention_create(d,N,H,K,D,R,E,0,table.data())));
   device(d);check(cudaMemset(a->qkv.p,0,a->qkv.count));check(cudaMemset(a->scale.p,0,a->scale.count*sizeof(float)));
   te_attention_step(a.get(),N-1,z.data(),v.data(),q.data(),r.data(),sink.data(),gate.data(),out.data());
   float expected=0.5f/(N+1.f);
   for(float x:out)if(!std::isfinite(x)||std::abs(x-expected)>1e-8f)throw std::runtime_error("128K attention capacity/value mismatch");
   std::cout<<"PASS CUDA "<<d<<" 131072-position full attention (synthetic KV)"<<std::endl;
 }
}
