#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>
#include <stdexcept>
namespace terra {
// Generic softmax top-k primitive. NOT the Inkling-specific routing policy.
inline std::vector<std::pair<size_t,float>> topk_softmax(const std::vector<float>& logits,size_t k){
    if(!k||k>logits.size())throw std::runtime_error("bad top-k");
    std::vector<size_t> indices(logits.size());std::iota(indices.begin(),indices.end(),0);
    for(float v:logits)if(!std::isfinite(v))throw std::runtime_error("nonfinite router logits");
    std::partial_sort(indices.begin(),indices.begin()+k,indices.end(),[&](auto a,auto b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];});
    std::vector<std::pair<size_t,float>> out;double sum=0;for(size_t i=0;i<k;i++){auto v=std::exp(double(logits[indices[i]])-logits[indices[0]]);sum+=v;out.emplace_back(indices[i],float(v));}
    for(auto& e:out)e.second=float(e.second/sum);
    return out;
}
}
