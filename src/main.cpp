#include "gguf.hpp"
#include "moe.hpp"
#include <chrono>
#include <iomanip>
#include <random>
#include <sstream>
#include <thread>
namespace {
using namespace terra;
void need(bool ok,const char* error){if(!ok)throw std::runtime_error(error);}
void close(float a,float b){need(std::isfinite(a)&&std::abs(a-b)<1e-5f,"numeric selftest mismatch");}
void selftest(){
    u8 block[256]{};
    block[1]=0x3c;close(half(block),1);block[1]=0xbc;close(half(block),-1);
    block[0]=1;block[1]=0;close(half(block),std::ldexp(1.f,-24));
    std::memset(block,0,sizeof block);block[1]=0x3c;block[3]=0x38;
    // Known six-bit scales and minimums, including extended groups.
    for(int i=0;i<4;i++){block[4+i]=0x81;block[8+i]=0x42;block[12+i]=0x43;}
    for(int g=0;g<8;g++){int s=g<4?1:35,m=g<4?2:20;need(qk_scale(block+4,g)==s&&qk_min(block+4,g)==m,"scale unpack");}
    for(int i=16;i<144;i++)block[i]=0x73;
    for(int i=0;i<256;i++)close(weight(block,12,i),(i/32<4?1:35)*(i/32%2?7:3)-(i/32<4?2:20)*0.5f);
    std::vector<float> x(256,1);float expected=0;for(int g=0;g<8;g++)expected+=32*((g<4?1:35)*(g%2?7:3)-(g<4?2:20)*.5f);
    close(dot(block,12,x.data(),256),expected);
    std::memset(block,0,sizeof block);block[1]=0x3c;block[4]=1;
    block[16]=1;block[48]=0x05;close(weight(block,13,0),21);
    std::memset(block,0,sizeof block);block[209]=0x3c;
    for(int i=0;i<16;i++)block[192+i]=2;
    block[0]=0xb5;block[32]=0x73;block[128]=0xe4;
    close(weight(block,14,0),-54);close(weight(block,14,32),-26);close(weight(block,14,64),22);close(weight(block,14,96),46);
    std::memset(block,0,sizeof block);block[1]=0x3c;block[2]=0xf1;
    close(weight(block,2,0),-7);close(weight(block,2,16),7);
    close(weight(block,8,0),-15);block[3]=127;close(weight(block,8,1),127);
    block[0]=0;block[1]=0x3f;close(weight(block,30,0),0.5f);
    auto k=topk_softmax({0,2,2,-1},2);need(k[0].first==1&&k[1].first==2,"router ordering");close(k[0].second,.5f);close(k[1].second,.5f);
    std::cout<<"PASS: FP16 / BF16 / Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K / CPU dot / generic top-k\n";
}
size_t integer(const std::string& s){if(s.empty()||s.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("expected nonnegative integer: "+s);return std::stoull(s);}
struct Args{
    std::map<std::string,std::string> opts;
    Args(int argc,char**argv){
        for(int i=2;i<argc;i+=2){if(i+1>=argc||std::string(argv[i]).rfind("--",0)!=0)throw std::runtime_error("expected --option value");if(!opts.emplace(argv[i],argv[i+1]).second)throw std::runtime_error("duplicate option");}
        for(auto& p:opts)if(p.first!="--model"&&p.first!="--tensor"&&p.first!="--expert"&&p.first!="--rows"&&p.first!="--iters"&&p.first!="--devices"&&p.first!="--filter"&&p.first!="--mode"&&p.first!="--input"&&p.first!="--output"&&p.first!="--router"&&p.first!="--gate"&&p.first!="--up"&&p.first!="--down"&&p.first!="--top-k")throw std::runtime_error("unknown "+p.first);
    }
    std::string get(const std::string& k,const std::string& d="")const{auto i=opts.find(k);return i==opts.end()?d:i->second;}
};
#ifdef TERRA_CUDA
std::vector<int> devices(std::string list){
    std::vector<int> ids;std::set<int> seen;std::istringstream in(list);std::string s;
    if(list.empty()||list.back()==',')throw std::runtime_error("bad device list");
    while(std::getline(in,s,',')){auto n=integer(s);if(n>1024||!seen.insert(int(n)).second)throw std::runtime_error("invalid/duplicate device ID");ids.push_back(int(n));}
    return ids;
}
#endif
std::vector<float> vector_input(size_t cols,const std::string& file){
    std::vector<float> x(cols);
    std::mt19937 rng(137);std::uniform_real_distribution<float> random(-1,1);
    for(auto& v:x)v=random(rng);
    if(!file.empty()){
        std::ifstream input(file);if(!input)throw std::runtime_error("cannot open input vector");
        for(auto& v:x)if(!(input>>v)||!std::isfinite(v))throw std::runtime_error("bad input vector");
        std::string extra;if(input>>extra)throw std::runtime_error("extra input values");
    }
    return x;
}
void vector_output(const std::string& file,const std::vector<float>& values){
    if(file.empty())return;
    std::ofstream out(file);if(!out)throw std::runtime_error("cannot open output vector");
    out<<std::setprecision(9);for(auto v:values)out<<v<<"\n";
    if(!out)throw std::runtime_error("output write failed");
}
std::vector<float> mv(const Matrix& m,const std::vector<float>& x){
    need(x.size()==m.cols,"matrix/vector shape mismatch");
    std::vector<float> y(m.rows);auto rb=row_bytes(m.type,m.cols);
    for(size_t i=0;i<m.rows;i++)y[i]=dot(m.data.data()+i*rb,m.type,x.data(),m.cols);
    return y;
}
void moe_forward(GGUF& gg,const Args& a){
    // Independent reference for standard softmax-routed SwiGLU expert banks.
    // Inkling's exact routing, attention and recurrent loops are not implemented.
    auto& router=gg.find(a.get("--router"));auto& gate=gg.find(a.get("--gate"));
    auto& up=gg.find(a.get("--up"));auto& down=gg.find(a.get("--down"));
    need(router.dims.size()==2&&gate.dims.size()==3&&up.dims.size()==3&&down.dims.size()==3,"MoE tensor ranks");
    auto h=router.dims[0],e=router.dims[1],f=gate.dims[1];
    need(gate.dims==std::vector<uint64_t>{h,f,e}&&up.dims==gate.dims&&down.dims==std::vector<uint64_t>{f,h,e},"incompatible MoE shapes");
    auto x=vector_input(h,a.get("--input"));
    auto begin=std::chrono::steady_clock::now();
    auto logits=mv(gg.matrix(router,0),x);
    auto chosen=topk_softmax(logits,integer(a.get("--top-k","2")));
    std::vector<float> y(h);
    for(auto [id,w]:chosen){
        auto g=mv(gg.matrix(gate,id),x),u=mv(gg.matrix(up,id),x);
        for(size_t i=0;i<g.size();i++){float v=g[i];g[i]=(v>=0?v/(1+std::exp(-v)):v*std::exp(v)/(1+std::exp(v)))*u[i];}
        auto z=mv(gg.matrix(down,id),g);for(size_t i=0;i<h;i++)y[i]+=w*z[i];
    }
    for(float v:y)need(std::isfinite(v),"nonfinite MoE output");
    vector_output(a.get("--output"),y);
    std::cout<<"{\"operation\":\"generic_cpu_moe\",\"hidden\":"<<h<<",\"experts\":"<<e<<",\"selected\":[";
    for(size_t i=0;i<chosen.size();i++)std::cout<<(i?",":"")<<"{\"id\":"<<chosen[i].first<<",\"weight\":"<<chosen[i].second<<"}";
    std::cout<<"],\"wall_ms\":"<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()<<"}\n";
}
Metrics cpu(const Matrix& m,const std::vector<float>& x,int iters){
    Metrics r;r.output.resize(m.rows);auto rb=row_bytes(m.type,m.cols);
    auto t0=std::chrono::steady_clock::now();
    for(int t=0;t<iters;t++)for(size_t i=0;i<m.rows;i++)r.output[i]=dot(m.data.data()+i*rb,m.type,x.data(),m.cols);
    r.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/iters;r.kernel_ms=r.ms;return r;
}
void validate(Metrics& r,const Matrix& m,const std::vector<float>& x){
    size_t samples=std::min<size_t>(m.rows,128),rb=row_bytes(m.type,m.cols);
    double err=0,ref=0;
    for(size_t j=0;j<samples;j++){
        size_t i=samples==1?0:j*(m.rows-1)/(samples-1);
        float expected=dot(m.data.data()+i*rb,m.type,x.data(),m.cols);
        double e=std::abs(double(expected)-r.output.at(i));
        if(!std::isfinite(e))throw std::runtime_error("non-finite output");
        err+=e*e;ref+=double(expected)*expected;r.max_abs=std::max(r.max_abs,e);
        r.max_scaled=std::max(r.max_scaled,e/(1+std::abs(double(expected))));
    }
    for(float v:r.output)if(!std::isfinite(v))throw std::runtime_error("nonfinite result");
    r.relative_l2=std::sqrt(err/std::max(ref,1e-30));
}
void print(const Metrics& m,const Matrix& w,const std::string& mode){
    std::cout<<std::fixed<<std::setprecision(6)<<"{\"mode\":\""<<mode<<"\",\"matrix_rows\":"<<w.rows<<",\"matrix_cols\":"<<w.cols
             <<",\"bytes\":"<<w.data.size()<<",\"wall_ms\":"<<m.ms<<",\"kernel_ms\":"<<m.kernel_ms
             <<",\"effective_GB_s\":"<<(w.data.size()/std::max(m.ms,1e-12)/1e6)
             <<",\"matvecs_per_second\":"<<(1000/std::max(m.ms,1e-12))<<",\"relative_l2\":"<<m.relative_l2
             <<",\"max_abs\":"<<m.max_abs<<",\"max_scaled\":"<<m.max_scaled<<"}\n";
}
}
int main(int argc,char**argv){
    try{
        if(argc<2||std::string(argv[1])=="--help"){std::cout<<"Terra Engine native core | experimental independent tensor runtime\n"
          "  terra selftest\n  terra inspect --model MODEL.gguf [--filter experts]\n"
          "  terra moe --model MODEL.gguf --router NAME --gate NAME --up NAME --down NAME --top-k 2 [--input vector.txt --output y.txt]\n"
          "  terra bench --model MODEL.gguf --tensor NAME [--expert 0] [--rows 0] [--iters 30] [--devices 0,1] [--mode cpu|cuda|dp4a]\n";return 0;}
        std::string cmd=argv[1];if(cmd=="selftest"){selftest();return 0;}Args a(argc,argv);
        if(cmd!="bench"&&cmd!="inspect"&&cmd!="moe")throw std::runtime_error("unknown command");
        GGUF gg(a.get("--model"));
        if(cmd=="moe"){moe_forward(gg,a);return 0;}
        if(cmd=="inspect"){
            std::cout<<"GGUF v"<<gg.version<<" | "<<gg.size<<" bytes | "<<gg.tensors.size()<<" tensors | data @"<<gg.data_start<<"\n";
            for(auto& kv:gg.meta)if(kv.first.find("general.")==0||kv.first.find("inkling")!=std::string::npos)
                std::cout<<kv.first<<" = "<<kv.second.substr(0,240)<<"\n";
            std::map<unsigned,size_t> counts;
            for(auto& t:gg.tensors){counts[t.type]++;if(t.name.find(a.get("--filter"))==std::string::npos)continue;
                std::cout<<t.name<<" [";for(size_t j=0;j<t.dims.size();j++)std::cout<<(j?"x":"")<<t.dims[j];std::cout<<"] "<<format(t.type).name<<"("<<t.type<<") "<<t.bytes<<" bytes\n";}
            std::cout<<"Formats:";for(auto& kv:counts)std::cout<<" "<<format(kv.first).name<<"("<<kv.first<<")="<<kv.second;std::cout<<"\n";return 0;
        }
        auto& t=gg.find(a.get("--tensor"));auto m=gg.matrix(t,integer(a.get("--expert","0")),integer(a.get("--rows","0")));
        auto n=integer(a.get("--iters","30"));need(n>0&&n<=10000,"iterations must be 1..10000");
        auto x=vector_input(m.cols,a.get("--input"));
        auto mode=a.get("--mode","cpu");Metrics r;
        if(mode=="cpu")r=cpu(m,x,int(n));
        else if(mode=="cuda"||mode=="dp4a"){
#ifdef TERRA_CUDA
            r=gpu_bench(m,x,devices(a.get("--devices","0")),int(n),mode=="dp4a");
#else
            throw std::runtime_error("CPU-only build; run ./build.sh cuda");
#endif
        }else throw std::runtime_error("unknown mode");
        validate(r,m,x);print(r,m,mode);
        if(mode=="cuda"&&r.relative_l2>0.0001)throw std::runtime_error("CUDA reference validation failed");
        // Approximate activation quantization has a separate acceptance threshold.
        if(mode=="dp4a"&&r.relative_l2>0.03)throw std::runtime_error("DP4A reference validation failed");
        vector_output(a.get("--output"),r.output);
        return 0;
    }catch(const std::exception& e){std::cerr<<"[ERROR] "<<e.what()<<"\n";return 1;}
}
