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
    std::vector<uint16_t> wide;std::vector<int16_t> slot;std::vector<int32_t> rank; // input groups and panels that have second digits
    int ranks=0;size_t at=0,second=0,sums=0;                                        // number of such panels, positions in an unfolded layer
    Columns columns(int p,const int32_t* sum)const{return {sum,scale?scale+p*R:nullptr,scale?bias+p*R:nullptr,unit,base};}
    int extra()const{return int(wide.size())*4;}
};
// Inputs are x/rms(x)*n1-z1 (n2, z2 for the second half of a layer), output*ao-zo and act-zd. The z are null in kind 0.
struct Slot{Stream k,v;size_t at;int layer;static constexpr size_t scales=2*R*sizeof(float16_t);}; // record of one head: scales of keys and values, keys, values
struct Layer{std::vector<Slot> slot;Matrix m[4];const float *n1,*n2;const float16_t *h1,*z1,*h2,*z2,*ao,*zo,*zd;float q,k,v,so,g,u,d;}; // qkv, out, gate/up, down; n for kind 0, h for kind 1
struct Index{const void* p=nullptr;bool wide=false;uint32_t operator[](int64_t i)const{return wide?static_cast<const uint32_t*>(p)[i]:static_cast<const uint16_t*>(p)[i];}};
struct Arena{ // scratch of one thread. Pages are touched only as far as a call needs them.
    Map raw;uint8_t *codes,*packed,*codes2,*packed2;int8_t *fold,*open,*rest;int32_t *acc,*xs;float *row,*q,*score,*y,*tmp,*w;bool tree=false;std::atomic<int>* crowd=nullptr;int seats=1; // crowd: threads now on the matrix unit
    explicit Arena(const Header&);
};
struct Scratch{
    Pool pool;std::vector<Arena> arena;Map ring,work;bool big=false;alignas(128) std::atomic<int> crowd{0}; // ring: unfolded weights of one layer. work: rows between two halves of layers
    Scratch(const Header&,int threads);
};
}
struct zd_model{
    // file: the whole file, or with a memory limit its last part. base: where its offset 0 would be. held: pieces that stay in memory
    zd::Map file,held;const uint8_t* base=nullptr;zd::Header h{};std::vector<zd::Layer> l;zd::Matrix table{};zd::Index order,where;std::unique_ptr<zd::Codes> codes;size_t fold=0,segment=0,widest=0;bool compact=false; // segment: cache bytes of 32 positions, compact kind
    std::vector<size_t> place;size_t width(int layer)const{return place[size_t(layer)+1]-place[size_t(layer)];} // of the layers in a segment. widest: the largest width
    std::unique_ptr<zd::Feed> feed;std::unique_ptr<zd::Spill> spill;std::mutex pass;zd::Text text;std::string note; // feed: with a memory limit. spill: with conversations in files. With one of them a single pass runs at a time
    const zd::Isa* isa=nullptr;int threads=1,flags=0,talks=1;int64_t least=0; // talks: conversations at once that a memory limit allows for. least: the smallest limit that can be kept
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
// Codes of c rows, ready for products with panels of w. tree: packed weights, one or two rows. Otherwise with an unfolded layer.
inline void encode(const zd_model& m,Arena& a,const float* in,const Quant* q,int c,const Matrix& w,bool tree){
    const int k=w.t.k,e=w.extra();a.tree=tree;
    for(int r=0;r<c;r++)encode(in+size_t(r)*k,a.codes+size_t(r)*k,size_t(k),q[r]);
    if(!a.tree){
        m.isa->pack(a.codes,c,size_t(k),a.packed);if(!e)return;
        for(int r=0;r<c;r++)for(int i=0;i<e;i+=4)std::memcpy(a.codes2+size_t(r)*e+i,a.codes+size_t(r)*k+4*w.wide[size_t(i/4)],4);
        m.isa->pack(a.codes2,c,size_t(e),a.packed2);return;
    }
    for(int r=0;r<c;r++){const uint8x8_t z=vdup_n_u8(uint8_t(q[r].zero));for(int i=0;i<k;i+=16){ // code - zero as a sum of two signed bytes
        uint8_t* x=a.codes+size_t(r)*k+i;const uint8x16_t v=vld1q_u8(x);const int16x8_t u=vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(v),z)),d=vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(v),z));
        const int8x8_t s=vqmovn_s16(u),t=vqmovn_s16(d);vst1q_s8(reinterpret_cast<int8_t*>(x),vcombine_s8(s,t));vst1q_s8(a.rest+size_t(r)*k+i,vcombine_s8(vqmovn_s16(vsubw_s8(u,s)),vqmovn_s16(vsubw_s8(d,t))));
        vst1q_s32(a.xs+size_t(r)*(k/4)+i/4,vpaddlq_s16(vpaddq_s16(u,d)));}}
}
// out[r][..] = or += product of the encoded rows with panels first..first+count, in units of q[r].scale*s
// (t for the upper half of every panel) or of q[r].scale times the column scales.
// One or two rows are multiplied straight from the packed weights, more rows need the unfolded layer (ring, null without).
// A single row is shared among the threads (team). a holds the codes, own the results.
template<class Fn> void split(Scratch* team,Arena& own,int parts,Fn&& f){
    if(team)team->pool.run(parts,[&](int i,int id){f(i,team->arena[size_t(id)]);});else for(int i=0;i<parts;i++)f(i,own);}
inline void product(const zd_model& m,Scratch* team,Arena& a,Arena& own,const Quant* q,int c,const Matrix& w,const int8_t* ring,int first,int count,float s,float t,float* out,size_t stride,bool add){
    const int k=w.t.k,e=w.extra();int32_t shift[2][R];float scale[R],high[R];const bool shared=m.isa==sme_isa();
    for(int r=0;r<c;r++){shift[0][r]=a.tree?0:m.isa->bias-q[r].zero;shift[1][r]=128-q[r].zero;scale[r]=q[r].scale*s;high[r]=q[r].scale*t;}
    if(a.tree){
        const int8_t* x=reinterpret_cast<int8_t*>(a.codes);const Row rows[]={{x,a.rest,a.xs},{x+k,a.rest+k,a.xs+k/4}};
        split(team,own,count,[&](int i,Arena& b){const int p=first+i;tree_dot(w.t,p,c,rows,b.acc);neon_floats(b.acc,c,w.columns(p,nullptr),shift[0],scale,high,out+i*R,stride,add);});
        return;
    }
    for(int p=first;p<first+count;){
        // The matrix unit is shared by the cores of a cluster. A thread that finds it crowded multiplies a panel on
        // its own core instead. The integers are the same, so the choice cannot be observed in the result.
        const bool crowded=shared&&a.crowd->fetch_add(1,std::memory_order_relaxed)>=a.seats;if(crowded)a.crowd->fetch_sub(1,std::memory_order_relaxed);
        const Isa& u=crowded?*neon_isa():*m.isa;const int n=crowded?1:std::min(8,first+count-p);
        u.tiles(crowded?a.codes:a.packed,c,size_t(k),ring+w.at+size_t(p)*R*k,size_t(n),own.acc);
        for(int j=0;j<n;j++,p++){
            int32_t* acc=own.acc+j*R*R;
            if(e&&w.rank[size_t(p)]>=0){alignas(64) int32_t b[R*R];u.tiles(crowded?a.codes2:a.packed2,c,size_t(e),ring+w.second+size_t(w.rank[size_t(p)])*R*e,1,b);for(int i=0;i<c*R;i+=4)vst1q_s32(acc+i,vmlaq_n_s32(vld1q_s32(acc+i),vld1q_s32(b+i),128));}
            neon_floats(acc,c,w.columns(p,reinterpret_cast<const int32_t*>(ring+w.sums)+p*R),shift[crowded],scale,high,out+(p-first)*R,stride,add);}
        if(shared&&!crowded)a.crowd->fetch_sub(1,std::memory_order_relaxed);
    }
}
}
