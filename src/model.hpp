#pragma once
#include "../include/zerodram.h"
#include "math.hpp"
#include "pool.hpp"
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
namespace zd {
void report(const char*)noexcept; // message of zd_error()
[[noreturn]] inline void fail(const char* s){throw std::runtime_error(s);}
inline void need(bool v,const char* s){if(!v)fail(s);}
struct Map{ // anonymous pages, touched on demand, or a file
    uint8_t* p=nullptr;size_t n=0;
    Map()=default;
    explicit Map(size_t bytes){
        const size_t q=size_t(sysconf(_SC_PAGESIZE));n=(bytes+q-1)/q*q;
        void* m=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        if(m==MAP_FAILED)throw std::bad_alloc();
        p=static_cast<uint8_t*>(m);}
    Map(Map&& o)noexcept:p(o.p),n(o.n){o.p=nullptr;o.n=0;}
    Map& operator=(Map&& o)noexcept{std::swap(p,o.p);std::swap(n,o.n);return *this;}
    ~Map(){if(p)munmap(p,n);}
};
struct Header{char magic[8];int64_t version,layers,dim,hidden,kv,heads,vocab,positions,bytes,table,tsum,tnorm,inv,cos,sin,norm,layer;float scale,eps;int32_t zero,pad;};
struct LayerFile{int64_t tree[4],sum[4],n1,n2;float q,k,v,so,g,u,d;int32_t pad;};
static_assert(sizeof(Header)==160&&sizeof(LayerFile)==112);
struct Matrix{const Panel* dir;const int32_t* sum;int k,panels,top;size_t at;}; // at: position in an unfolded layer
struct Layer{Matrix m[4];const float *n1,*n2;float q,k,v,so,g,u,d;};           // qkv, out, gate/up, down
struct Arena{ // scratch of one thread. Pages are touched only as far as a call needs them.
    Map raw;uint8_t *codes,*packed;int8_t* fold;int32_t *acc,*xs;float *row,*q,*score,*y,*tmp,*w;bool tree=false;std::atomic<int>* crowd=nullptr;int seats=1; // crowd: threads now on the matrix unit
    explicit Arena(const Header&);
};
struct Scratch{
    Pool pool;std::vector<Arena> arena;Map ring,work;alignas(128) std::atomic<int> crowd{0};
    Scratch(const Header&,int threads);
};
}
struct zd_model{
    zd::Map file;zd::Header h{};std::vector<zd::Layer> l;zd::Matrix table{};size_t fold=0;const zd::Isa* isa=nullptr;int threads=1,flags=0;
    std::atomic<int> refs{1};std::atomic<int64_t> selections{0},exact{0};
    std::mutex lock;std::vector<std::unique_ptr<zd::Scratch>> idle;int sets=0; // scratch returns here after every call
    template<class T> const T* at(int64_t o)const{return reinterpret_cast<const T*>(file.p+o);}
    void open(const char* path);
};
namespace zd {
class Lease{
    zd_model* m;std::unique_ptr<Scratch> s;
public:
    explicit Lease(zd_model* model):m(model){
        {std::lock_guard<std::mutex> g(m->lock);if(!m->idle.empty()){s=std::move(m->idle.back());m->idle.pop_back();return;}m->idle.reserve(size_t(m->sets)+1);}
        s.reset(new Scratch(m->h,m->threads));std::lock_guard<std::mutex> g(m->lock);m->sets++;m->idle.reserve(size_t(m->sets));}
    ~Lease(){if(s){std::lock_guard<std::mutex> g(m->lock);m->idle.push_back(std::move(s));}}
    Lease(const Lease&)=delete;Lease& operator=(const Lease&)=delete;
    Scratch* operator->()const{return s.get();}
    Scratch& operator*()const{return *s;}
};
// Codes of c rows, ready for any number of products with matrices of the same input width.
inline void encode(const zd_model& m,Arena& a,const float* in,const Quant* q,int c,int k){
    a.tree=c<=2&&!(m.flags&ZD_SCALAR);
    for(int r=0;r<c;r++)encode(in+size_t(r)*k,a.codes+size_t(r)*k,size_t(k),q[r]);
    if(!a.tree){m.isa->pack(a.codes,c,size_t(k),a.packed);return;}
    for(int r=0;r<c;r++)for(int i=0;i<k;i+=16){uint8_t* x=a.codes+size_t(r)*k+i;
        const int8x16_t v=vreinterpretq_s8_u8(veorq_u8(vld1q_u8(x),vdupq_n_u8(128)));vst1q_s8(reinterpret_cast<int8_t*>(x),v);vst1q_s32(a.xs+size_t(r)*(k/4)+i/4,vpaddlq_s16(vpaddlq_s8(v)));}
}
// out[r][..] = or += product of the encoded rows with panels first..first+count, in units of q[r].scale*s
// (t for the upper half of every panel).
// One or two rows are multiplied straight from the packed weights, more rows need the unfolded matrix (ring).
inline void product(const zd_model& m,Arena& a,const Quant* q,int c,const Matrix& w,const int8_t* ring,int first,int count,float s,float t,float* out,size_t stride,bool add){
    const int k=w.k;int32_t shift[R];float scale[R],high[R];for(int r=0;r<c;r++){shift[r]=(a.tree?128:m.isa->bias)-q[r].zero;scale[r]=q[r].scale*s;high[r]=q[r].scale*t;}
    if(a.tree){
        const int8_t* x=reinterpret_cast<int8_t*>(a.codes);
        for(int p=first;p<first+count;p++){
            if(c==1)tree_dot1(m.file.p,w.dir[p],x,a.xs,w.top,a.acc);else tree_dot2(m.file.p,w.dir[p],x,x+k,a.xs,a.xs+k/4,w.top,a.acc);
            neon_floats(a.acc,c,w.sum+p*R,shift,scale,high,out+(p-first)*R,stride,add);}
    }else if(m.isa!=sme_isa())m.isa->floats(a.packed,c,size_t(k),ring+size_t(first)*R*k,size_t(count),w.sum+first*R,shift,scale,high,out,stride,add);
    else{
        int32_t other[R];for(int r=0;r<c;r++)other[r]=shift[r]+128;
        for(int p=first;p<first+count;){
            // The matrix unit is shared by the cores of a cluster. A thread that finds it crowded multiplies a panel on
            // its own core instead. The integers are the same, so the choice cannot be observed in the result.
            const bool crowded=a.crowd->fetch_add(1,std::memory_order_relaxed)>=a.seats;
            if(crowded)a.crowd->fetch_sub(1,std::memory_order_relaxed);
            const int n=crowded?1:std::min(8,first+count-p);
            if(crowded)neon_isa()->floats(a.codes,c,size_t(k),ring+size_t(p)*R*k,1,w.sum+p*R,other,scale,high,out+(p-first)*R,stride,add);
            else{m.isa->floats(a.packed,c,size_t(k),ring+size_t(p)*R*k,size_t(n),w.sum+p*R,shift,scale,high,out+(p-first)*R,stride,add);a.crowd->fetch_sub(1,std::memory_order_relaxed);}
            p+=n;}
    }
}
}
