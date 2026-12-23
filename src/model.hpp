#pragma once
#include "../include/zerodram.h"
#include "feed.hpp"
#include "math.hpp"
#include "pool.hpp"
#include "text.hpp"
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
namespace zd {
void report(const char*)noexcept; // message of zd_error()
[[noreturn]] inline void fail(const char* s){throw std::runtime_error(s);}
inline void need(bool v,const char* s){if(!v)fail(s);}
// File layout: this header, the weights of the token table and of the layers one after the other, then at `small` everything
// else. All numbers are little endian, offsets count from the start of the file.
// kind 0 keeps the INT8 integers of the source, kind 1 holds a model compressed for this engine. storage 0: plain, 1: coded.
// Compact files keep numbers per column, dimension and token in half precision (order and place in 16 bits if the vocabulary
// allows it), and sines and cosines of the positions 0..127 followed by those of 0, 128, 256 and so on.
struct MatrixFile{int64_t tree,scale,bias;float unit,base;}; // tree: directory of the panels. scale and bias of the columns are in these units
struct Header{
    char magic[8];int64_t version,kind,storage,layers,dim,hidden,kv,heads,vocab,positions,bytes,small;MatrixFile table;
    int64_t codes,tnorm,order,place,inv,cos,sin,norm,input,layer,text,note;float scale,eps;int32_t zero,pad;
    uint8_t digest[32]; // SHA-256 of the file with these bytes set to zero
};
struct LayerFile{MatrixFile m[4];int64_t n1,z1,n2,z2,ao,zo,zd,cache;float q,k,v,so,g,u,d;int32_t pad;}; // cache: widths, [kv heads][keys, values][16]
constexpr int64_t HEAD=4096; // the weights start here
static_assert(sizeof(Header)==280&&sizeof(LayerFile)==224);
class Spill;
struct Part{int first,last,piece;}; // panels of a matrix that lie in one piece of the file
struct Matrix{
    Tree t;std::vector<Part> part;const float16_t *scale=nullptr,*bias=nullptr;float unit=1,base=1;
    Columns columns(int p,const int32_t* sum)const{return {sum,scale?scale+p*R:nullptr,scale?bias+p*R:nullptr,unit,base};}
};
// Inputs are x/rms(x)*n1-z1 (n2, z2 for the second half of a layer), output*ao-zo and act-zd. The z are null in kind 0.
struct Slot{Stream k,v;size_t at;int layer;static constexpr size_t scales=2*R*sizeof(float16_t);}; // record of one head: scales of keys and values, keys, values
struct Layer{std::vector<Slot> slot;Matrix m[4];const float *n1,*n2;const float16_t *h1,*z1,*h2,*z2,*ao,*zo,*zd;float q,k,v,so,g,u,d;}; // qkv, out, gate/up, down; n for kind 0, h for kind 1
struct Index{const void* p=nullptr;bool wide=false;uint32_t operator[](int64_t i)const{return wide?static_cast<const uint32_t*>(p)[i]:static_cast<const uint16_t*>(p)[i];}};
constexpr int CHUNKS=8*R; // most rows that are multiplied with a panel in one go
struct Arena{ // scratch of one thread. Pages are touched only as far as a call needs them.
    Map raw;uint8_t *codes,*packed,*pick;int8_t *panel,*second,*open,*rest;int32_t *acc,*xs;float *row,*q,*score,*y,*tmp;
    alignas(16) int32_t sum[R];uint16_t* list;int two=0; // of the unfolded panel: sums of its columns, groups with second digits
    explicit Arena(const Header&);
    void unfold(const Tree& t,int p){two=tree_unfold(t,p,panel,sum,list,second);}
    // The unfolded panel with k inputs times rows of packed codes, into acc [rows][32].
    void multiply(const Isa& u,const uint8_t* x,int rows,size_t k){
        u.tiles(x,rows,k,panel,1,acc);if(!two)return;
        const size_t n=size_t(two);int32_t* b=acc+CHUNKS*R;uint8_t* o=pick; // the inputs of the blocks with second digits once more
        for(int r=0;r<rows;r+=R)for(size_t i=0;i<n;i++,o+=128)std::memcpy(o,x+size_t(r)*k+size_t(list[i])*128,128);
        u.tiles(pick,rows,4*n,second,1,b);for(int i=0;i<rows*R;i+=4)vst1q_s32(acc+i,vmlaq_n_s32(vld1q_s32(acc+i),vld1q_s32(b+i),128));}
};
struct Scratch{
    Pool pool;std::vector<Arena> arena;Map work;bool big=false; // work: rows between the products. big: more memory than single tokens need
    Scratch(const Header&,int threads);
};
}
struct zd_model{
    // file: the whole file, or with a memory limit its last part. base: where its offset 0 would be. held: pieces that stay in memory
    zd::Map file,held;const uint8_t* base=nullptr;zd::Header h{};std::vector<zd::Layer> l;zd::Matrix table{};zd::Index order,where;std::unique_ptr<zd::Codes> codes;size_t segment=0,widest=0;bool compact=false; // segment: cache bytes of 32 positions, compact kind
    std::vector<size_t> place;size_t width(int layer)const{return place[size_t(layer)+1]-place[size_t(layer)];} // of the layers in a segment. widest: the largest width
    std::unique_ptr<zd::Feed> feed;std::unique_ptr<zd::Spill> spill;std::mutex pass;zd::Text text;std::string note; // feed: with a memory limit. spill: with conversations in files. With one of them a single pass runs at a time
    const zd::Isa* isa=nullptr;int threads=1,flags=0,talks=1,batch=0;int64_t least=0; // batch: prompt rows of a pass. talks: conversations at once that a memory limit allows for. least: the smallest limit that can be kept
    std::atomic<int> refs{1};std::atomic<bool> fault{false};std::atomic<int64_t> selections{0},exact{0};
    std::mutex lock;std::vector<std::unique_ptr<zd::Scratch>> idle;int sets=0; // scratch returns here after every call
    template<class T> const T* at(int64_t o)const{return o?reinterpret_cast<const T*>(base+o):nullptr;}
    float score(const int16_t* row,const float* x,int spot)const; // reference score of the token at a place of the table
    void column(int spot,int16_t* row)const;                      // its weights
    void open(const char* path,int64_t memory);
    zd_model();
    ~zd_model();
};
zd_model* open_model(const char* path,int threads,int flags,int64_t memory,int talks); // zd_open is this for one conversation at a time
int64_t least_memory(const char* path,int threads,int flags,int talks);                // the smallest possible limit, without reading the weights
namespace zd {
class Lease{ // scratch memory for one pass over the weights
    zd_model* m;std::unique_lock<std::mutex> turn;std::unique_ptr<Scratch> s;
public:
    explicit Lease(zd_model* model):m(model){
        if(m->feed||m->spill)turn=std::unique_lock<std::mutex>(m->pass);
        {std::lock_guard<std::mutex> g(m->lock);if(!m->idle.empty()){s=std::move(m->idle.back());m->idle.pop_back();return;}m->idle.reserve(size_t(m->sets)+1);}
        s.reset(new Scratch(m->h,m->threads));std::lock_guard<std::mutex> g(m->lock);m->sets++;m->idle.reserve(size_t(m->sets));}
    ~Lease(){if(s){std::lock_guard<std::mutex> g(m->lock);m->idle.push_back(std::move(s));}}
    Lease(const Lease&)=delete;Lease& operator=(const Lease&)=delete;
    Scratch* operator->()const{return s.get();}
    Scratch& operator*()const{return *s;}
};
}
