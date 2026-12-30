#include "inkling.hpp"
#include <iostream>
#include <set>
#include <cstdlib>
using namespace terra::inkling;
void eq(double a,double b,double eps=1e-5){require(std::isfinite(a)&&std::abs(a-b)<=eps,"numeric mismatch");}
template<class F> void fails(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}require(caught,"must fail");}
int main(int argc,char** argv){
    try{
        if(argc==3&&std::string(argv[1])=="plan"){
            auto ctx=std::stoull(argv[2]);std::cout<<"{\"context\":"<<ctx<<",\"physical_layers\":24,\"logical_visits\":48,\"global_visits\":8,\"windowed_visits\":40,\"kv_bytes\":"<<estimated_cache(ctx)<<",\"weights_or_workspace_included\":false}\n";return 0;
        }
        auto s=schedule();require(s.size()==48,"visits");std::set<size_t> slots;
        size_t global=0;for(auto v:s){slots.insert(v.slot);global+=v.full;}
        require(slots.size()==48&&global==8&&s[18].layer==6&&s[18].pass==1&&s[42].layer==18,"schedule");
        auto r=route({0,0,2},{1,0,0},2,8);require(r[0].first==0&&r[1].first==2,"biased selection");eq(r[0].second+r[1].second,8);
        eq(r[0].second,8*.5/(.5+sigmoid(2)));
        std::vector<float> n={3,4};rms(n);eq((n[0]*n[0]+n[1]*n[1])/2,1);
        clip(n,1);eq(n[0]*n[0]+n[1]*n[1],1);
        eq(log_scale(0),1);eq(log_scale(16383),1+.1*std::log(2.));
        for(unsigned v=0;v<65536;v++){
            auto x=unhalf(v);if(std::isfinite(x))require(fp16(x)==v,"half roundtrip");
        }
        Cache globalc(131072,1,2);
        for(size_t i=0;i<131072;i++)globalc.append({1,-1},{float(i%7),-float(i%7)});
        require(globalc.size()==131072&&globalc.begin()==0,"full 128K append");
        eq(globalc.get(0,0,0,1),-1);eq(globalc.get(131071,1,0,0),float(131071%7));
        fails([&]{globalc.append({0,0},{0,0});});
        globalc.truncate(65);globalc.append({2,2},{3,3});eq(globalc.get(65,1,0,1),3);
        Cache bigger(262144,1,2);for(size_t i=0;i<262144;i++)bigger.append({1,1},{4,-4});
        eq(bigger.get(262143,1,0,1),-4);eq(bigger.get(0,1,0,0),4);
        Cache local(10,1,2,3);for(int i=0;i<5;i++)local.append({0,0},{float(i),float(i)});
        require(local.begin()==2,"window start");eq(local.get(4,1,0,0),4);fails([&]{local.get(1,0,0,0);});
        fails([&]{local.truncate(4);});local.truncate(0);local.append({0,0},{5,5});eq(local.get(0,1,0,0),5);
        Cache att(4,1,2,4);att.append({0,0},{2,4});att.append({0,0},{4,8});
        auto y=attention(att,0,{0,0},{1},{0,1},2,0);double z=2+std::exp(1.);
        eq(y[0],(4+2*std::exp(1.))/z);eq(y[1],(8+4*std::exp(1.))/z);
        // stable online softmax under huge logits
        auto stable=attention(att,0,{0,0},{1},{1000,1001},2,-1000);
        eq(stable[0],(4+2*std::exp(1.))/(1+std::exp(1.)));
        require(estimated_cache(262144)>estimated_cache(131072),"cache estimate");
        std::cout<<"PASS: 48 visits, sigmoid expert routing, RMS, L2, FP16 exhaustive finite round trips, 128K/256K cache capacity (reduced test geometry), sliding ring, guarded rollback, relative attention + sink\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"[ERROR] "<<e.what()<<"\n";return 1;}
}
