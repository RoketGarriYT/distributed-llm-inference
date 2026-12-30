#pragma once
#include <cstddef>
#include <cstdint>
// Original CUDA runtime primitives. No third-party inference library.
struct TeMatrix {void* data;unsigned type;size_t cols,rows;};
void* te_upload(int,const void*,size_t);
void te_free(int,void*);
size_t te_free_memory(int);
void te_matvec(int,void*,unsigned,size_t,size_t,size_t,const float*,float*);
void te_moe(int,TeMatrix,TeMatrix,size_t,size_t,size_t,const int*,const float*,const float*,const float*,float*);
void* te_attention_create(int,size_t,size_t,size_t,size_t,size_t,size_t,size_t,const float*);
void te_attention_destroy(void*);
void te_attention_step(void*,size_t,const float*,const float*,const float*,const float*,const float*,const float*,float*);
void te_attention_check();
void te_project(int,size_t,const TeMatrix*,const float* const*,float* const*);
