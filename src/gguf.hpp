#pragma once
#include "quant.hpp"
#include <fstream>
#include <map>
#include <set>
#include <algorithm>
#include <iostream>
namespace terra {
inline uint64_t mul(uint64_t a,uint64_t b){if(b&&a>UINT64_MAX/b)throw std::runtime_error("size overflow");return a*b;}
inline uint64_t add(uint64_t a,uint64_t b){if(a>UINT64_MAX-b)throw std::runtime_error("offset overflow");return a+b;}
struct Tensor { std::string name;std::vector<uint64_t> dims;unsigned type{};uint64_t offset{},bytes{};};
class GGUF {
    std::ifstream in;uint64_t pos=0;
    void read(void* dst,uint64_t n){
        if(n>size-pos||n>uint64_t(std::numeric_limits<std::streamsize>::max()))throw std::runtime_error("truncated GGUF");
        if(!in.read(static_cast<char*>(dst),std::streamsize(n)))throw std::runtime_error("read failed");
        pos+=n;
    }
    void seek(uint64_t n){if(n>size)throw std::runtime_error("GGUF offset beyond file");in.clear();in.seekg(std::streamoff(n));if(!in)throw std::runtime_error("seek failed");pos=n;}
    void skip(uint64_t n){seek(add(pos,n));}
    uint64_t integer(unsigned n){u8 b[8]{};read(b,n);uint64_t x=0;for(unsigned j=0;j<n;j++)x|=uint64_t(b[j])<<(8*j);return x;}
    std::string str(bool keep=true){uint64_t n=integer(8);if(!keep){skip(n);return {};}if(n>16*1024*1024)throw std::runtime_error("oversize metadata string");std::string s(size_t(n),'\0');read(s.data(),n);return s;}
    unsigned scalar_size(unsigned t){switch(t){case 0:case 1:case 7:return 1;case 2:case 3:return 2;case 4:case 5:case 6:return 4;case 10:case 11:case 12:return 8;default:return 0;}}
    std::string value(unsigned t,bool keep,int depth=0,bool capture_array=false){
        if(depth>8)throw std::runtime_error("metadata nesting too deep");
        if(t==8)return str(keep);
        if(t==9){unsigned et=integer(4);uint64_t n=integer(8);unsigned es=scalar_size(et);
            if(es && capture_array && keep && n<=1024 && et!=6 && et!=12){
                std::vector<uint64_t> a;for(uint64_t j=0;j<n;j++)a.push_back(integer(es));
                std::string repr="[";for(size_t j=0;j<a.size();j++){if(j)repr+=",";repr+=std::to_string(a[j]);}repr+="]";
                return repr;
            }
            if(es)skip(mul(n,es));else {if(n>size-pos||n>10000000)throw std::runtime_error("invalid metadata array");for(uint64_t j=0;j<n;j++)value(et,false,depth+1);}
            return "array("+std::to_string(n)+")";
        }
        auto n=scalar_size(t);if(!n)throw std::runtime_error("invalid metadata type");auto v=integer(n);
        if(!keep)return {};
        if(t==6)return std::to_string(bits_float(unsigned(v)));
        if(t==12){double d;std::memcpy(&d,&v,8);return std::to_string(d);}
        if(t==1||t==3||t==5||t==11){if(n<8&&(v>>(n*8-1)))v|=(~uint64_t(0))<<(n*8);return std::to_string(static_cast<int64_t>(v));}
        return std::to_string(v);
    }
public:
    uint64_t size{},data_start{},version{},alignment=32;
    std::map<std::string,std::string> meta;std::vector<Tensor> tensors;
    explicit GGUF(const std::string& f):in(f,std::ios::binary){
        if(!in)throw std::runtime_error("cannot open "+f);
        in.seekg(0,std::ios::end);auto n=in.tellg();if(n<0)throw std::runtime_error("file size failed");size=uint64_t(n);seek(0);
        char magic[4];read(magic,4);if(std::memcmp(magic,"GGUF",4))throw std::runtime_error("not little-endian GGUF");
        version=integer(4);if(version!=2&&version!=3)throw std::runtime_error("GGUF version must be 2 or 3");
        auto nt=integer(8),nk=integer(8);if(nt>1000000||nk>1000000||nt>size/24||nk>size/12)throw std::runtime_error("invalid header counts");
        for(uint64_t i=0;i<nk;i++){auto k=str();auto t=unsigned(integer(4));bool keep=k.rfind("tokenizer.",0)!=0;auto v=value(t,keep,0,k.rfind("inkling2_loop.attention.",0)==0);if(keep)meta.emplace(k,v);}
        if(meta.count("general.alignment"))alignment=std::stoull(meta.at("general.alignment"));
        if(!alignment||alignment>65536||(alignment&(alignment-1)))throw std::runtime_error("invalid alignment");
        std::set<std::string> names;
        for(uint64_t i=0;i<nt;i++){
            Tensor t;t.name=str();auto nd=integer(4);if(!nd||nd>4)throw std::runtime_error("invalid tensor rank");
            uint64_t elements=1;for(unsigned j=0;j<nd;j++){auto d=integer(8);if(!d)throw std::runtime_error("zero dimension");elements=mul(elements,d);t.dims.push_back(d);}
            t.type=unsigned(integer(4));t.offset=integer(8);
            if(t.offset%alignment||!names.insert(t.name).second)throw std::runtime_error("misaligned or duplicate tensor");
            auto fmt=format(t.type);if(fmt.values){if(t.dims[0]%fmt.values)throw std::runtime_error("unaligned quantized tensor");t.bytes=mul(elements/fmt.values,fmt.bytes);}
            tensors.push_back(std::move(t));
        }
        data_start=add(pos,alignment-1)&~(alignment-1);if(data_start>size)throw std::runtime_error("missing tensor data");
        std::vector<const Tensor*> ordered;
        for(auto& t:tensors){auto off=add(data_start,t.offset);if(off>=size||t.bytes>size-off)throw std::runtime_error("tensor exceeds file: "+t.name);ordered.push_back(&t);}
        std::sort(ordered.begin(),ordered.end(),[](auto a,auto b){return a->offset<b->offset;});
        for(size_t i=1;i<ordered.size();i++){auto a=ordered[i-1],b=ordered[i];if(a->offset==b->offset||add(a->offset,a->bytes)>b->offset)throw std::runtime_error("overlapping tensors");}
    }
    const Tensor& find(const std::string& name)const{
        for(auto& t:tensors)if(t.name==name)return t;
        throw std::runtime_error("tensor not found: "+name);
    }
    Matrix matrix(const Tensor& t,uint64_t expert,uint64_t maxrows=0){
        if(t.dims.size()<2||t.dims.size()>3||!t.bytes)throw std::runtime_error("requires supported rank-2 matrix or rank-3 expert tensor");
        auto E=t.dims.size()==3?t.dims[2]:1;if(expert>=E)throw std::runtime_error("expert index out of range");
        auto rb=row_bytes(t.type,t.dims[0]),rows=maxrows?std::min(maxrows,t.dims[1]):t.dims[1];
        auto bytes=mul(rb,rows);
        if(bytes>uint64_t(2)*1024*1024*1024)throw std::runtime_error("selected slice >2 GiB; use --rows");
        auto start=add(add(data_start,t.offset),mul(mul(expert,t.dims[1]),rb));
        Matrix m{t.type,size_t(t.dims[0]),size_t(rows),std::vector<u8>(size_t(bytes))};seek(start);read(m.data.data(),bytes);return m;
    }
};
}
