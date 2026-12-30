#pragma once
#include "quant.hpp"
#include "moe.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
namespace terra::inkling {
inline void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
struct Visit{size_t layer,pass,slot;bool full;};
inline std::vector<Visit> schedule(size_t layers=24,size_t start=6,size_t end=18,size_t passes=3){
    require(layers>0&&start<end&&end<=layers&&passes>0&&passes<=16,"invalid loop geometry");
    std::vector<Visit> out;
    auto emit=[&](size_t l,size_t p){out.push_back({l,p,p?layers+(p-1)*(end-start)+(l-start):l,l%6==5});};
    for(size_t l=0;l<start;l++)emit(l,0);
    for(size_t p=0;p<passes;p++)for(size_t l=start;l<end;l++)emit(l,p);
    for(size_t l=end;l<layers;l++)emit(l,0);
    return out;
}
inline float sigmoid(float v){return v>=0?1/(1+std::exp(-v)):std::exp(v)/(1+std::exp(v));}
inline std::vector<std::pair<size_t,float>> route(const std::vector<float>& logits,const std::vector<float>& bias,size_t k,float scale){
    require(logits.size()==bias.size()&&k&&k<=logits.size()&&std::isfinite(scale)&&scale>0,"invalid route shape");
    std::vector<size_t> ids(logits.size());std::iota(ids.begin(),ids.end(),0);std::vector<float> score;
    for(size_t i=0;i<logits.size();i++){require(std::isfinite(logits[i])&&std::isfinite(bias[i]),"nonfinite router");score.push_back(sigmoid(logits[i]));}
    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](size_t a,size_t b){
        double x=double(score[a])+bias[a],y=double(score[b])+bias[b];return x==y?a<b:x>y;
    });
    double sum=0;for(size_t j=0;j<k;j++)sum+=score[ids[j]];
    require(sum>0,"router underflow");
    std::vector<std::pair<size_t,float>> result;
    for(size_t j=0;j<k;j++)result.emplace_back(ids[j],float(scale*score[ids[j]]/sum));
    return result;
}
inline void rms(std::vector<float>& v,const std::vector<float>& weights={},float eps=1e-6f){
    require(!v.empty()&&(weights.empty()||weights.size()==v.size())&&eps>0,"bad RMS shape");
    double s=0;for(float x:v)s+=double(x)*x;
    float inv=float(1/std::sqrt(s/v.size()+eps));
    for(size_t i=0;i<v.size();i++)v[i]*=inv*(weights.empty()?1:weights[i]);
}
inline void clip(std::vector<float>& v,float bound){
    require(bound>0,"bad L2 limit");double s=0;for(float x:v)s+=double(x)*x;
    if(s>double(bound)*bound){float m=float(bound/std::sqrt(s));for(float& x:v)x*=m;}
}
inline float log_scale(size_t pos){return float(1+0.1*std::log(std::max(1.,(double(pos)+1)/8192.)));}
inline uint16_t fp16(float value){
    uint32_t v;std::memcpy(&v,&value,4);
    uint32_t sign=(v>>16)&0x8000, mant=v&0x7fffff, exp=(v>>23)&255;
    if(exp==255)return uint16_t(sign|0x7c00|(mant?0x200:0));
    int e=int(exp)-127+15;
    if(e>=31)return uint16_t(sign|0x7c00);
    if(e<=0){
        if(e<-10)return uint16_t(sign);
        mant|=0x800000;unsigned shift=14-e;uint32_t base=mant>>shift, remainder=mant&((1u<<shift)-1), midpoint=1u<<(shift-1);
        if(remainder>midpoint||(remainder==midpoint&&(base&1)))++base;
        return uint16_t(sign|base);
    }
    unsigned base=(unsigned(e)<<10)|(mant>>13), rem=mant&8191;
    if(rem>4096||(rem==4096&&(base&1)))++base;
    return uint16_t(sign|base);
}
inline float unhalf(uint16_t x){u8 p[2]={u8(x),u8(x>>8)};return terra::half(p);}

// Paged global int8 KV (per-head group-64 FP32 scales); F16 sliding-window ring.
// Each logical loop visit owns a separate instance. This is a reference cache,
// not yet a fused CUDA attention kernel.
class Cache {
    static constexpr size_t page_rows=64;
    struct Page {std::vector<int8_t> q;std::vector<float> scales;
        Page(size_t n,size_t groups):q(page_rows*n*2),scales(page_rows*groups*2){}};
    size_t cap_,heads_,dim_,width_,groups_,window_,next_=0;
    std::vector<std::unique_ptr<Page>> pages_;
    std::vector<uint16_t> ring_;
    std::vector<size_t> tags_;
    size_t group(size_t i) const {return (i/dim_)*((dim_+63)/64)+(i%dim_)/64;}
    void encode(Page& p,size_t row,size_t plane,const std::vector<float>& in){
        auto* q=p.q.data()+(row*2+plane)*width_;
        auto* sc=p.scales.data()+(row*2+plane)*groups_;
        std::fill(sc,sc+groups_,0.f);
        for(size_t i=0;i<width_;i++)sc[group(i)]=std::max(sc[group(i)],std::abs(in[i]));
        for(size_t i=0;i<groups_;i++)sc[i]/=127;
        for(size_t i=0;i<width_;i++){float s=sc[group(i)];q[i]=s?int8_t(std::clamp(std::lround(in[i]/s),-127L,127L)):0;}
    }
public:
    Cache(size_t capacity,size_t heads,size_t dim,size_t window=0):cap_(capacity),heads_(heads),dim_(dim),width_(heads*dim),
       groups_(heads*((dim+63)/64)),window_(std::min(window,capacity)){
        require(capacity&&capacity<=1048576&&heads>0&&heads<=128&&dim>0&&dim<=512,"invalid KV geometry");
        if(window_){ring_.resize(window_*width_*2);tags_.assign(window_,size_t(-1));}
        else pages_.resize((capacity+page_rows-1)/page_rows);
    }
    size_t size()const{return next_;}
    size_t heads()const{return heads_;}
    size_t dim()const{return dim_;}
    size_t begin()const{return window_&&next_>window_?next_-window_:0;}
    size_t allocated_bytes()const{
        if(window_)return ring_.size()*sizeof(uint16_t)+tags_.size()*sizeof(size_t);
        size_t n=pages_.size()*sizeof(void*);
        for(auto& p:pages_)if(p)n+=p->q.size()+p->scales.size()*sizeof(float);
        return n;
    }
    void append(const std::vector<float>& k,const std::vector<float>& v){
        require(next_<cap_&&k.size()==width_&&v.size()==width_,"KV capacity/shape mismatch");
        for(size_t i=0;i<width_;i++)require(std::isfinite(k[i])&&std::isfinite(v[i])&&(!window_||(std::abs(k[i])<=65504&&std::abs(v[i])<=65504)),"invalid KV input");
        if(window_){size_t slot=next_%window_;for(size_t i=0;i<width_;i++){ring_[(slot*2)*width_+i]=fp16(k[i]);ring_[(slot*2+1)*width_+i]=fp16(v[i]);}tags_[slot]=next_;}
        else {auto& p=pages_[next_/page_rows];if(!p)p=std::make_unique<Page>(width_,groups_);encode(*p,next_%page_rows,0,k);encode(*p,next_%page_rows,1,v);}
        next_++;
    }
    // Branch/rollback is safe for global pages. For a wrapped local ring,
    // old rows cannot be recovered, so a rollback that needs them is refused.
    void truncate(size_t n){
        require(n<=next_,"future KV rewind");
        if(window_){
            size_t needed=n>window_?n-window_:0;
            require(n==next_||needed>=begin()||n==0,"local KV rewind requires snapshot");
            if(n==0)std::fill(tags_.begin(),tags_.end(),size_t(-1));
        }else{
            for(size_t i=(n+page_rows-1)/page_rows;i<pages_.size();i++)pages_[i].reset();
        }
        next_=n;
    }
    float get(size_t pos,size_t plane,size_t head,size_t i)const{
        require(pos>=begin()&&pos<next_&&plane<2&&head<heads_&&i<dim_,"invalid KV read");
        size_t j=head*dim_+i;
        if(window_){size_t slot=pos%window_;require(tags_[slot]==pos,"stale KV slot");return unhalf(ring_[(slot*2+plane)*width_+j]);}
        auto& p=*pages_[pos/page_rows];size_t row=pos%page_rows;
        return p.q[(row*2+plane)*width_+j]*p.scales[(row*2+plane)*groups_+group(j)];
    }
};
// Single query head, after Q/K/R normalization, convolution and projection.
// Stable online softmax includes the learned sink with zero V.
inline std::vector<float> attention(const Cache& c,size_t kv_head,const std::vector<float>& q,
          const std::vector<float>& rel,const std::vector<float>& table,size_t extent,float sink){
    require(c.size()>0&&q.size()==c.dim()&&kv_head<c.heads()&&std::isfinite(sink),"invalid attention inputs");
    require(rel.empty()?table.empty():(table.size()==extent*rel.size()),"invalid relative table");
    double maxlog=sink,sum=1;std::vector<double> acc(c.dim(),0);
    size_t now=c.size()-1;
    for(size_t p=c.begin();p<c.size();p++){
        double logit=0;for(size_t i=0;i<q.size();i++)logit+=double(q[i])*c.get(p,0,kv_head,i);
        logit/=std::sqrt(double(q.size()));
        size_t d=now-p;if(d<extent)for(size_t j=0;j<rel.size();j++)logit+=double(rel[j])*table[d*rel.size()+j];
        double m=std::max(maxlog,logit),a=std::exp(maxlog-m),b=std::exp(logit-m);sum=sum*a+b;
        for(size_t i=0;i<acc.size();i++)acc[i]=acc[i]*a+b*c.get(p,1,kv_head,i);
        maxlog=m;
    }
    std::vector<float> out;for(double x:acc)out.push_back(float(x/sum));return out;
}
inline uint64_t estimated_cache(size_t context){
    require(context>0&&context<=1048576,"context outside trained size");
    constexpr uint64_t w=8*128, groups=8*2;
    return 8*uint64_t((context+63)/64*64)*2*(w+groups*4)+40*uint64_t(std::min(context,size_t(1024)))*(w*4+sizeof(size_t));
}
}
