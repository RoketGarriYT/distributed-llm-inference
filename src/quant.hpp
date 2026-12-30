#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Terra currently requires a little-endian target (e.g. ppc64le)."
#endif
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559, "IEEE-754 binary32 required");
#ifdef __CUDACC__
#define TE_HD __host__ __device__
#else
#define TE_HD
#endif
namespace terra {
using u8 = std::uint8_t;
TE_HD inline unsigned le16(const u8* p) { return unsigned(p[0]) | (unsigned(p[1])<<8); }
TE_HD inline unsigned le32(const u8* p) { return le16(p) | (le16(p+2)<<16); }
TE_HD inline float bits_float(unsigned v) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(v);
#else
    float f; std::memcpy(&f,&v,4); return f;
#endif
}
TE_HD inline float half(const u8* p) {
    unsigned v=le16(p), sign=(v&0x8000)<<16, e=(v>>10)&31, m=v&1023;
    if(e==0) {
        if(!m) return bits_float(sign);
        int exp=-14; while(!(m&1024)){m<<=1;--exp;}
        return bits_float(sign|(unsigned(exp+127)<<23)|((m&1023)<<13));
    }
    return bits_float(sign|((e==31?255:e+112)<<23)|(m<<13));
}
TE_HD inline int signed8(u8 v){return v<128?int(v):int(v)-256;}
TE_HD inline int qk_scale(const u8* p, int g) {return g<4 ? p[g]&63 : (p[g+4]&15)|((p[g-4]>>6)<<4);}
TE_HD inline int qk_min(const u8* p, int g) {return g<4 ? p[g+4]&63 : (p[g+4]>>4)|((p[g]>>6)<<4);}
struct Format{unsigned type,values,bytes;const char* name;};
inline Format format(unsigned t){
    switch(t){
    case 0:return {t,1,4,"F32"};case 1:return {t,1,2,"F16"};
    case 2:return {t,32,18,"Q4_0"};case 3:return {t,32,20,"Q4_1"};
    case 6:return {t,32,22,"Q5_0"};case 7:return {t,32,24,"Q5_1"};case 8:return {t,32,34,"Q8_0"};
    case 12:return {t,256,144,"Q4_K"};case 13:return {t,256,176,"Q5_K"};
    case 14:return {t,256,210,"Q6_K"};case 30:return {t,1,2,"BF16"};
    default:return {t,0,0,"unsupported"};
    }
}
TE_HD inline float weight(const u8* p,unsigned t,int i){
    if(t==0)return bits_float(le32(p));
    if(t==1)return half(p);
    if(t==30)return bits_float(le16(p)<<16);
    if(t==2)return half(p)*(int((p[2+i%16]>>(4*(i/16)))&15)-8);
    if(t==3)return half(p)*((p[4+i%16]>>(4*(i/16)))&15)+half(p+2);
    if(t==6||t==7){
        const int high=t==6?2:4,low=high+4;
        unsigned q=((p[low+i%16]>>(4*(i/16)))&15)|(((p[high+i/8]>>(i%8))&1)<<4);
        return t==6?half(p)*(int(q)-16):half(p)*q+half(p+2);
    }
    if(t==8)return half(p)*signed8(p[2+i]);
    if(t==12||t==13){
        int g=i/32; const u8* q=p+(t==12?16:48);
        unsigned n=(q[(g/2)*32+i%32]>>(4*(g%2)))&15;
        if(t==13)n|=((p[16+i%32]>>g)&1)<<4;
        return half(p)*qk_scale(p+4,g)*n-half(p+2)*qk_min(p+4,g);
    }
    // Q6_K has two 128-value halves, each with four 32-value groups.
    if(t==14){
        int h=i/128,g=(i%128)/32,j=i%32;
        unsigned low=(p[h*64+(g%2)*32+j]>>(4*(g/2)))&15;
        unsigned high=(p[128+h*32+j]>>(2*g))&3;
        return half(p+208)*signed8(p[192+i/16])*(int(low|(high<<4))-32);
    }
    return 0;
}
inline size_t row_bytes(unsigned type,size_t cols){
    auto f=format(type);
    if(!f.values||!cols||cols%f.values)throw std::runtime_error("unsupported type or non-aligned row");
    if(cols/f.values>std::numeric_limits<size_t>::max()/f.bytes)throw std::runtime_error("row too large");
    return cols/f.values*f.bytes;
}
inline float dot(const u8* row,unsigned type,const float* x,size_t cols){
    auto f=format(type); double acc=0;
    for(size_t q=0;q<cols;q+=f.values){
        auto p=row+q/f.values*f.bytes;
        for(unsigned j=0;j<f.values;j++)acc+=double(weight(p,type,j))*x[q+j];
    }
    return float(acc);
}
struct Matrix {unsigned type{};size_t cols{},rows{};std::vector<u8> data;};
struct Metrics {double ms{},kernel_ms{},max_abs{},relative_l2{},max_scaled{}; std::vector<float> output;};
#ifdef TERRA_CUDA
Metrics gpu_bench(const Matrix&,const std::vector<float>&,const std::vector<int>&,int,bool);
#endif
}
