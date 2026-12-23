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
// File layout: this header, the token table and the layers one after the other, then at `small` everything else. Numbers that
// belong to a panel lie right before its blocks, and the vectors of a layer before its first panel, so they are read, used and
// forgotten together. All numbers are little endian, offsets count from the start of the file.
// kind 0 keeps the INT8 integers of the source, kind 1 holds a model compressed for this engine. storage 0: plain, 1: coded.
struct MatrixFile{int64_t tree;float unit,base;}; // tree: directory of the panels. Scales and biases of the columns are in these units
struct Header{
    char magic[8];int64_t version,kind,storage,layers,dim,hidden,kv,heads,vocab,positions,bytes,small;MatrixFile table;
    // place: panel and column of every token (kind 1). cos, sin: for the positions 0..127, then for 0, 128, 256, .. (kind 1).
    // turn: [positions/16][cos, sin][32][16 positions] (kind 0), at the very end.
    int64_t codes,place,norm,input,cos,sin,turn,layer,text,note;float scale,eps;int32_t zero,guess; // guess: table of likely next tokens, in units of 4096 bytes. It is the last item, 0: there is none
    uint8_t digest[32]; // SHA-256 of the file with these bytes set to zero
};
struct LayerFile{MatrixFile m[4];int64_t front,cache;float q,k,v,so,g,u,d;int32_t pad;}; // front: the vectors. cache: widths, [kv heads][keys, values][16]
struct Side{float16_t scale[R],bias[R];};                    // before a panel of a layer, kind 1
struct Names{ // before a panel of the token table. kind 0 has only the norms, and high is there if there are more than 65,536 tokens
    float16_t norm[R],scale[R];uint16_t token[R],high[R];static size_t bytes(bool compact,int64_t vocab){return compact?vocab>65536?256:192:64;}
    uint32_t number(int i,bool wide)const{return wide?uint32_t(high[i])<<16|token[i]:token[i];}};
// The table of likely next tokens starts with a page that holds this, see python/zerodram/guesses.py. bits: of a token number
struct GuessFile{uint32_t pages,bits,entries,pad;static constexpr int PAGE=4096,SETS=64,SLOTS=16;};
constexpr int64_t HEAD=4096; // the weights start here
static_assert(sizeof(Header)==248&&sizeof(LayerFile)==112&&sizeof(Side)==128&&sizeof(Names)==256);
class Spill;
struct Part{int first,last,piece;}; // panels of a matrix that lie in one piece of the file
struct Matrix{
    Tree t;std::vector<Part> part;int64_t end=0;int lead=0;float unit=1,base=1; // lead: bytes of the numbers before every panel
    int64_t start(int p)const{return p==t.panels?end:(t.codes?t.at[p]:t.dir[p].at)-lead;} // of a panel with its numbers, in the file
    template<class T> const T* side(int p)const{return reinterpret_cast<const T*>(t.base+start(p));}
    Columns columns(int p,const int32_t* sum)const{if(!lead)return {sum,nullptr,nullptr,1,1};const Side* s=side<Side>(p);return {sum,s->scale,s->bias,unit,base};}
};
// Inputs are x/rms(x)*n1-z1 (n2, z2 for the second half of a layer), output*ao-zo and act-zd. Kind 0 has only n1 and n2, in FP32.
struct Slot{Stream k,v;size_t at;static constexpr size_t scales=2*R*sizeof(float16_t);}; // of one head in the record of a layer: scales of keys and values, keys, values
struct Layer{std::vector<Slot> slot;Matrix m[4];int64_t front;const float *n1,*n2;const float16_t *h1,*z1,*h2,*z2,*ao,*zo,*zd;float q,k,v,so,g,u,d;}; // qkv, out, gate/up, down; n for kind 0, h for kind 1
struct Index{const void* p=nullptr;bool wide=false;uint32_t operator[](int64_t i)const{return wide?static_cast<const uint32_t*>(p)[i]:static_cast<const uint16_t*>(p)[i];}};
constexpr int CHUNKS=8*R; // most rows that are multiplied with a panel in one go
struct Arena{ // scratch of one thread. Pages are touched only as far as a call needs them.
    Map raw;uint8_t *codes,*packed,*pick,*old,*share;int8_t *panel,*second,*open,*rest;int32_t *acc,*xs;float *row,*q,*score,*y,*tmp; // old: a record of the exact cache, share: attention of few rows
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
    zd::Map file,held;const uint8_t* base=nullptr;zd::Header h{};std::vector<zd::Layer> l;zd::Matrix table{};zd::Index where;std::unique_ptr<zd::Codes> codes;zd::GuessFile guesses{};bool compact=false; // where: place of a token in the table
    zd::Map front;size_t vectors=0,resident=0;int turned=0; // vectors: bytes of the vectors of a layer. With a memory limit: front holds those of the current layer, the sines of `turned` positions are in memory, and `resident` bytes stay there
    // Cache of compact files. segment: bytes of 32 positions. place: of the layers in it. Both kinds, for 32 positions of a layer: most bytes, usual bytes.
    size_t segment=0,most=0,usual=0;std::vector<size_t> place;size_t width(int layer)const{return place[size_t(layer)+1]-place[size_t(layer)];}
    std::unique_ptr<zd::Feed> feed;std::unique_ptr<zd::Spill> spill;std::mutex pass;zd::Text text;std::string note; // feed: with a memory limit. spill: with conversations in files. With one of them a single pass runs at a time
    const zd::Isa* isa=nullptr;int threads=1,flags=0,talks=1,batch=0;int64_t least=0; // batch: prompt rows of a pass. talks: conversations at once that a memory limit allows for. least: the smallest limit that can be kept
    std::atomic<int> refs{1};std::atomic<bool> fault{false};std::atomic<int64_t> selections{0},exact{0};
    std::mutex lock;std::vector<std::unique_ptr<zd::Scratch>> idle;int sets=0; // scratch returns here after every call
    template<class T> const T* at(int64_t o)const{return o?reinterpret_cast<const T*>(base+o):nullptr;}
    float score(const int16_t* row,const float* x,float scale)const; // reference score of a token
    float column(int spot,int16_t* row)const;                        // weights and scale of the token at a place of the table
    int64_t likely(const int64_t* end,int count,float& chance)const;  // a guess for the token after `count` tokens that end here, or -1
    void enter(int layer);                                           // makes its vectors available
    void reach(int positions);                                       // makes the sines and cosines of these positions available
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
