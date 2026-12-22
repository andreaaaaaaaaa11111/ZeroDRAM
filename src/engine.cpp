#include "model.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/sysctl.h>
#endif
using namespace zd;
#define TEXT2(x) #x
#define TEXT(x) TEXT2(x)
#define DAMAGED "damaged weight file (check " TEXT(__LINE__) ")"
namespace {
thread_local std::string message;
constexpr float ALPHA=0.1249999925494194f; // 1/sqrt(64) as the exported graph computes it
constexpr int SEGMENT=512;                 // prompt rows in flight; bounds the workspace, cannot change a result
constexpr int SLOTS=2;                     // unfolded layers kept at the same time
int fast_cores(){
#if defined(__APPLE__)
    static const int n=[]{int v=0;size_t s=sizeof v;return sysctlbyname("hw.perflevel0.logicalcpu",&v,&s,nullptr,0)||v<1?4:v;}();return n;
#else
    return int(std::max(1u,std::thread::hardware_concurrency()));
#endif
}
template<class Fn> int guard(Fn&& f)noexcept{
    try{f();return 0;}catch(const std::exception& e){report(e.what());}catch(...){report("unknown failure");}
    return 1;
}
}
void zd::report(const char* s)noexcept{try{message=s;}catch(...){}}
Arena::Arena(const Header& h){
    const size_t D=size_t(h.dim),K=size_t(std::max(h.dim,h.hidden)),P=size_t(h.positions+63)/32*32,W=size_t(h.heads+2*h.kv)*HD;size_t n=0;
    auto take=[&](size_t b){const size_t at=n;n+=(b+127)/64*64;return at;};
    const size_t o[]={take(R*std::max(K,P)),take(R*(std::max(K,P)+64)),take(8*R*K),take(std::max<size_t>(8*R*R,6*P)*4),take(2*K),take(R*std::max(W,D)*4),take(HD*R*4),take(R*P*4),take(R*HD*4),take(16*(P+32)*4),take(R*K*4),take(R*K),take(R*(K+64)),take(2*P*(HD+4))};
    raw=Map(n);uint8_t* p=raw.p;auto f=[&](int i){return reinterpret_cast<float*>(p+o[i]);};codes=p+o[0];packed=p+o[1];fold=reinterpret_cast<int8_t*>(p+o[2]);acc=reinterpret_cast<int32_t*>(p+o[3]);xs=reinterpret_cast<int32_t*>(p+o[4]);
    row=f(5);q=f(6);score=f(7);y=f(8);tmp=f(9);w=f(10);codes2=p+o[11];packed2=p+o[12];open=reinterpret_cast<int8_t*>(p+o[13]);
}
Scratch::Scratch(const Header& h,int threads):pool(threads){for(int i=0;i<threads;i++){arena.emplace_back(h);arena.back().crowd=&crowd;arena.back().seats=std::max(1,threads/2);}}
struct zd_session{
    zd_model* m;int limit,cap,n=0;Map kv;std::atomic<bool> busy{false};
    zd_session(zd_model* model,int c):m(model),limit(c),cap((c+R-1)/R*R),kv(model->compact?size_t(cap/R)*model->segment:size_t(model->h.layers*model->h.kv)*size_t(cap)*2*HD*4){m->refs.fetch_add(1,std::memory_order_relaxed);}
    ~zd_session(){zd_close(m);}
    // Kind 0 stores FP32 rows, kind 1 one record per layer, head and 32 positions. Records of the same positions are neighbours.
    float* keys(int l,int g)const{return reinterpret_cast<float*>(kv.p)+(size_t(l)*2*m->h.kv+g)*cap*HD;} // [cap/16][64][16]
    float* values(int l,int g)const{return keys(l,int(m->h.kv)+g);}                                       // [cap][64]
    uint8_t* record(const Slot& s,int panel)const{return kv.p+size_t(panel)*m->segment+s.at;}
};
namespace {
struct Busy{ // one caller per session, also for callers that bypass the Python locks
    std::vector<zd_session*> held;
    void take(zd_session* s){need(!s->busy.exchange(true,std::memory_order_acquire),"session in use");held.push_back(s);}
    ~Busy(){for(auto* s:held)s->busy.store(false,std::memory_order_release);}
};
struct Block{int c=0;zd_session* s[R];int pos[R];int64_t token[R];float* hidden[R];float *x,*b;Range range[R];};
struct Decoder{
    zd_model& m;Scratch& z;int D,M,H,G,group,width;
    Decoder(zd_model& model,Scratch& s):m(model),z(s),D(int(m.h.dim)),M(int(m.h.hidden)),H(int(m.h.heads)),G(int(m.h.kv)),group(H/G),width((H+2*G)*HD){}
    void embed(Block& k){
        const F sc=vdupq_n_f32(m.h.scale);const float *w=m.l[0].n1,*inv=m.at<float>(m.h.inv),*in=m.at<float>(m.h.input);alignas(16) int16_t e[8192];
        for(int r=0;r<k.c;r++){
            const int64_t id=k.token[r],t=m.compact?m.place[id]:id;tree_row(m.table.t,int(t/R),int(t%R),e);float *x=k.x+size_t(r)*D,*b=k.b+size_t(r)*D;
            if(m.compact){
                const F c=vdupq_n_f32(float(m.table.scale[t])*m.table.unit);for(int d=0;d<D;d+=4)vst1q_f32(x+d,vmulq_f32(vcvtq_f32_s32(vmovl_s16(vld1_s16(e+d))),vmulq_f32(vld1q_f32(in+d),c)));
                norm(x,m.l[0].h1,m.l[0].z1,b,1,D,m.h.eps,k.range+r);continue;}
            const F q=vdupq_n_f32(inv[t]);const int16x8_t off=vdupq_n_s16(int16_t(m.table.t.top));
            for(int d=0;d<D;d+=8){
                const int16x8_t v=vsubq_s16(vld1q_s16(e+d),off);const F f[2]={vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))),sc),vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)),sc)};
                for(int j=0;j<2;j++){vst1q_f32(x+d+4*j,f[j]);vst1q_f32(b+d+4*j,vmulq_f32(vld1q_f32(w+d+4*j),vdivq_f32(f[j],q)));}
            }
            k.range[r]=span(b,D);
        }
    }
    void normed(int l,bool second,const float* x,float* b,int c,Range* range){ // input of the first or second half of a layer
        const Layer& f=m.l[size_t(l)];if(m.compact)norm(x,second?f.h2:f.h1,second?f.z2:f.z1,b,c,D,m.h.eps,range);else norm<float>(x,second?f.n2:f.n1,nullptr,b,c,D,m.h.eps,range);}
    void project(int l,Block& k,const Quant* q,Scratch* team,Arena& a,const int8_t* ring,float* queries){ // Q, K, V and the cache rows
        const Layer& f=m.l[l];const int qp=H*HD/R,kp=G*HD/R;const float *ct=m.at<float>(m.h.cos),*st=m.at<float>(m.h.sin),*co[R],*si[R];float turn[R][2][32];
        encode(m,a,k.b,q,k.c,f.m[0]);const float scale[]={f.q,f.k,f.v};const int half=m.compact?16:32;const int cut[]={0,qp,qp+kp,qp+2*kp};
        if(m.compact)product(m,team,a,a,q,k.c,f.m[0],ring,0,cut[3],1,1,a.row,size_t(width),false);
        else for(int i=0;i<3;i++)product(m,team,a,a,q,k.c,f.m[0],ring,cut[i],cut[i+1]-cut[i],scale[i],scale[i],a.row+cut[i]*R,size_t(width),false);
        for(int r=0;r<k.c;r++){
            const size_t pos=size_t(k.pos[r]);co[r]=ct+pos*32;si[r]=st+pos*32;if(!m.compact)continue;
            const float *c0=ct+pos%128*32,*s0=st+pos%128*32,*c1=ct+(128+pos/128)*32,*s1=st+(128+pos/128)*32;co[r]=turn[r][0];si[r]=turn[r][1]; // sum of two angles
            for(int d=0;d<32;d+=4){const F a0=vld1q_f32(c0+d),b0=vld1q_f32(s0+d),a1=vld1q_f32(c1+d),b1=vld1q_f32(s1+d);vst1q_f32(turn[r][0]+d,vsubq_f32(vmulq_f32(a0,a1),vmulq_f32(b0,b1)));vst1q_f32(turn[r][1]+d,vaddq_f32(vmulq_f32(b0,a1),vmulq_f32(a0,b1)));}
        }
        for(int r=0;r<k.c;r++){
            const int pos=k.pos[r];const float* u=a.row+size_t(r)*width;
            for(int j=0;j<H;j++)rope(u+j*HD,queries+size_t(r)*D+j*HD,co[r],si[r],half);
            if(!m.compact)for(int j=0;j<G;j++){
                float t[HD],*o=k.s[r]->keys(l,j)+size_t(pos&~15)*HD+(pos&15);rope(u+(H+j)*HD,t,co[r],si[r],half);for(int d=0;d<HD;d++)o[d*16]=t[d];
                std::memcpy(k.s[r]->values(l,j)+size_t(pos)*HD,u+(H+G+j)*HD,HD*4);}
        }
        if(m.compact)for(int r=0,e;r<k.c;r=e){ // rows of one session inside one record
            const int first=k.pos[r]%R;for(e=r+1;e<k.c&&k.s[e]==k.s[r]&&k.pos[e]%R;)e++;
            for(int j=0;j<G;j++){
                const Slot& c=f.slot[size_t(j)];uint8_t *o=k.s[r]->record(c,k.pos[r]/R);float16_t* sc=reinterpret_cast<float16_t*>(o);alignas(16) int8_t kb[R*HD],vb[R*HD];
                for(int i=0;i<e-r;i++){float t[HD];const float* u=a.row+size_t(r+i)*width;rope(u+(H+j)*HD,t,co[r+i],si[r+i],half);
                    sc[first+i]=bytes(t,c.k,kb+i*HD);sc[R+first+i]=bytes(u+(H+G+j)*HD,c.v,vb+i*HD);}
                cache_write(c.k,o+Slot::scales,first,e-r,kb,false);cache_write(c.v,o+Slot::scales+c.k.bytes,first,e-r,vb,true);
            }
        }
    }
    // Rows from.. of one block. total>0: width of the reference reduction in the prompt domain.
    void attention(int l,Block& k,int from,Arena& a,const float* queries,int total=0){
        for(int r=from;r<k.c;){
            zd_session* s=k.s[r];int e=r;while(e<k.c&&k.s[e]==s)e++;
            const int n=e-r,end=k.pos[e-1]+1,panels=(end+31)/32*2;const size_t stride=size_t(panels)*16;
            const auto wide=[&](int i){return total?total:k.pos[i]+1;};
            if(n<3&&!total){ // too few rows for the array: three queries of a key/value head share one pass instead
                for(int i=r;i<e;i++)for(int j=0;j<G;j++){
                    const float *q=queries+size_t(i)*D+j*group*HD,*key=s->keys(l,j),*val=s->values(l,j);float* o=k.b+size_t(i)*D+j*group*HD;const int t=k.pos[i]+1;int g=0;
                    for(;g+3<=group;g+=3){neon_qk3(q+g*HD,key,size_t(t+31)/32*2,a.score,stride);for(int u=0;u<3;u++)softmax(a.score+u*stride,t,t,ALPHA);neon_pv3(a.score,stride,val,size_t(t),o+g*HD);}
                    for(;g<group;g++){neon_qk1(q+g*HD,key,size_t(t+31)/32*2,a.score);softmax(a.score,t,t,ALPHA);neon_pv1(a.score,val,size_t(t),o+g*HD);}
                }
            }else for(int j=0;j<H;j++){
                const float *key=s->keys(l,j/group),*val=s->values(l,j/group);
                for(int i=0;i<n;i++)for(int d=0;d<HD;d++)a.q[d*R+i]=queries[size_t(r+i)*D+j*HD+d];
                (n==1?neon_isa():m.isa)->qk(a.q,n,key,size_t(panels),a.score,stride);
                for(int i=0;i<n;i+=16){
                    const int c=std::min(16,n-i),last=k.pos[r+i+c-1]+1;
                    for(int u=0;u<c;u++){float* p=a.score+size_t(i+u)*stride;const int t=k.pos[r+i+u]+1;softmax(p,t,wide(r+i+u),ALPHA);std::fill(p+t,p+last,0.f);}
                    (n==1?neon_isa():m.isa)->pv(a.score+size_t(i)*stride,stride,c,val,size_t(last),a.y+i*HD,a.tmp,total?CHUNK:WHOLE);
                }
                for(int i=0;i<n;i++)std::memcpy(k.b+size_t(r+i)*D+j*HD,a.y+i*HD,HD*4);
            }
            r=e;
        }
    }
    // The same with the compressed cache. Scores and weighted sums are exact integers, so the path for few rows on the
    // core and the tiles of the matrix unit cannot differ. Queries and attention weights have 14 bits in two digits.
    // Decoded keys act as a weight matrix with one column per position, values as one with one input per position.
    void attend(int l,Block& k,int from,Scratch* team,Arena& main,const float* queries){
        const Layer& f=m.l[size_t(l)];
        for(int r=from,e;r<k.c;r=e){
            zd_session* s=k.s[r];e=r;while(e<k.c&&k.s[e]==s)e++;
            const int n=e-r,end=k.pos[e-1]+1,panels=(end+R-1)/R;const size_t stride=size_t(panels)*R,part=stride*R;const auto last=[&](int i){return k.pos[r+i]+1;};
            split(team,main,G,[&](int j,Arena& a){
                int8_t *codes=reinterpret_cast<int8_t*>(a.codes),*key=a.open,*val=key+2*part;float *ks=reinterpret_cast<float*>(val+2*part),*vs=ks+stride;const Slot& c=f.slot[size_t(j)];
                for(int p=0;p<panels;p++){
                    const uint8_t* o=s->record(c,p);const float16_t* sc=reinterpret_cast<const float16_t*>(o);for(int i=0;i<R;i+=4){vst1q_f32(ks+p*R+i,vcvt_f32_f16(vld1_f16(sc+i)));vst1q_f32(vs+p*R+i,vcvt_f32_f16(vld1_f16(sc+R+i)));}
                    cache_read(c.k,o+Slot::scales,key+size_t(p)*R*HD,{8*4*R,4*R,16});cache_read(c.v,o+Slot::scales+c.k.bytes,val+size_t(p)*R*R,{part,16,4*R});}
                if(n<3&&!(m.flags&ZD_SCALAR)){for(int i=0;i<n;i++)for(int g=0;g<group;g+=3){
                    const int u=std::min(3,group-g),t=last(i),w=(t+3)&~3;float* o=k.b+size_t(r+i)*D+(j*group+g)*HD;float qs[3];int8_t q[6*HD];int32_t y[6*HD];
                    for(int h=0;h<u;h++)qs[h]=digits(queries+size_t(r+i)*D+(j*group+g+h)*HD,q+h*HD,q+(u+h)*HD);
                    neon_scores(q,2*u,HD,key,R*HD,size_t(t+R-1)/R,a.acc,stride);
                    for(int h=0;h<u;h++){float* p=a.score+size_t(h)*stride;rescale(a.acc+size_t(h)*stride,a.acc+size_t(u+h)*stride,ks,p,t);softmax(p,t,t,qs[h]*.125f);qs[h]=digits(p,vs,t,w,codes+h*w,codes+(u+h)*w);}
                    neon_scores(codes,2*u,size_t(w),val,part,2,y,HD);for(int h=0;h<u;h++)merge(y+h*HD,y+(u+h)*HD,qs[h],o+h*HD,HD);
                }}else for(int h=j*group;h<(j+1)*group;h++)for(int i=0;i<n;i+=R/2){
                    const int u=std::min(R/2,n-i),w=(end+3)&~3;float qs[R/2];
                    for(int b=0;b<u;b++)qs[b]=digits(queries+size_t(r+i+b)*D+h*HD,codes+2*b*HD,codes+(2*b+1)*HD);
                    m.isa->pack(a.codes,2*u,HD,a.packed);
                    for(int p=0;p<panels;p+=8){
                        const int v=std::min(8,panels-p);m.isa->scores(a.packed,2*u,HD,key+size_t(p)*R*HD,size_t(v),a.acc);
                        for(int x=0;x<v;x++)for(int b=0;b<u;b++)rescale(a.acc+(x*R+2*b)*R,a.acc+(x*R+2*b+1)*R,ks+(p+x)*R,a.score+size_t(b)*stride+(p+x)*R,R);}
                    for(int b=0;b<u;b++){float* p=a.score+size_t(b)*stride;const int t=last(i+b);softmax(p,t,t,qs[b]*.125f);qs[b]=digits(p,vs,t,w,codes+2*b*w,codes+(2*b+1)*w);}
                    m.isa->pack(a.codes,2*u,size_t(w),a.packed);
                    for(int d=0;d<2;d++){m.isa->scores(a.packed,2*u,size_t(w),val+size_t(d)*part,1,a.acc);
                        for(int b=0;b<u;b++)merge(a.acc+2*b*R,a.acc+(2*b+1)*R,qs[b],k.b+size_t(r+i+b)*D+h*HD+d*R,R);}
                }
            });
        }
        for(int r=from;r<k.c;r++){float* b=k.b+size_t(r)*D;for(int d=0;d<D;d+=4)vst1q_f32(b+d,vsubq_f32(vmulq_f32(vld1q_f32(b+d),load(f.ao+d)),load(f.zo+d)));}
    }
    void add(int l,int i,const float* in,const Quant* q,int c,Scratch* team,Arena& a,const int8_t* ring,float scale,float* x){ // x += in * matrix i
        const Matrix& w=m.l[size_t(l)].m[i];encode(m,a,in,q,c,w);product(m,team,a,a,q,c,w,ring,0,w.t.panels,scale,scale,x,size_t(D),true);}
    void gate(int l,const float* b,float* w,const Quant* q,int c,Scratch* team,Arena& a,const int8_t* ring,Range* range){
        const Layer& f=m.l[size_t(l)];const Matrix& t=f.m[2];encode(m,a,b,q,c,t);const int step=team?2:8,parts=(t.t.panels+step-1)/step;Range part[8192/16][2];
        split(team,a,parts,[&](int s,Arena& own){ // a panel holds 16 gate columns and the 16 matching up columns
            const int p=s*step,n=std::min(step,t.t.panels-p);product(m,nullptr,a,own,q,c,t,ring,p,n,f.g,f.u,own.row,8*R,false);
            for(int r=0;r<c;r++){
                const float* i=own.row+size_t(r)*8*R;float* o=w+size_t(r)*M+p*16;const float16_t* mean=f.zd?f.zd+p*16:nullptr;F lo=vdupq_n_f32(team||!s?0.f:range[r].lo),hi=vdupq_n_f32(team||!s?0.f:range[r].hi);
                for(int j=0;j<n;j++,i+=R,o+=16)for(int g=0;g<16;g+=4){const F u=vld1q_f32(i+g);F v=vmulq_f32(vmulq_f32(u,sigmoid(u)),vld1q_f32(i+16+g));if(mean)v=vsubq_f32(v,load(mean+j*16+g));vst1q_f32(o+g,v);lo=vminq_f32(lo,v);hi=vmaxq_f32(hi,v);}
                (team?part[s][r]:range[r])={vminvq_f32(lo),vmaxvq_f32(hi)};
            }
        });
        if(team)for(int r=0;r<c;r++){range[r]={};for(int s=0;s<parts;s++){range[r].lo=std::min(range[r].lo,part[s][r].lo);range[r].hi=std::max(range[r].hi,part[s][r].hi);}}
    }
    void unfold(int l,int j,int parts,int8_t* ring){
        const Layer& f=m.l[l];
        for(const auto& w:f.m)for(int p=w.t.panels*j/parts,e=w.t.panels*(j+1)/parts;p<e;p++){
            tree_unfold(w.t,p,ring+w.at+size_t(p)*R*w.t.k,w.sum?nullptr:reinterpret_cast<int32_t*>(ring+w.sums)+p*R);
            if(w.extra()&&w.rank[size_t(p)]>=0)tree_second(w.t,p,w.slot.data(),int(w.wide.size()),ring+w.second+size_t(w.rank[size_t(p)])*R*w.extra());}
    }
    // Row domain, one layer of one block. ready() runs after the cache rows are written and returns false to stop.
    template<class Fn> bool layer(int l,Block& k,Scratch* team,Arena& a,const int8_t* ring,Fn&& ready){
        const Layer& f=m.l[l];const bool last=l+1==m.h.layers;Quant q[R];
        auto scale=[&](int from){for(int r=from;r<k.c;r++)q[r]=quant(k.range[r]);};
        if(l==1&&(m.flags&ZD_FAULT)){m.flags&=~ZD_FAULT;return false;}
        if(!l)embed(k);
        scale(0);project(l,k,q,team,a,ring,a.w);if(!ready())return false;
        int from=0;if(last)while(from<k.c&&!k.hidden[from])from++; // later layers do not exist, so other rows end here
        const int c=k.c-from;if(!c)return true;
        float *x=k.x+size_t(from)*D,*b=k.b+size_t(from)*D;
        if(m.compact)attend(l,k,from,team,a,a.w);else attention(l,k,from,a,a.w);
        for(int r=from;r<k.c;r++)k.range[r]=span(k.b+size_t(r)*D,D);
        scale(from);add(l,1,b,q+from,c,team,a,ring,f.so,x);normed(l,true,x,b,c,k.range+from);
        scale(from);gate(l,b,a.w,q+from,c,team,a,ring,k.range+from);
        scale(from);add(l,3,a.w,q+from,c,team,a,ring,f.d,x);
        if(!last)normed(l+1,false,x,b,c,k.range+from);
        else for(int r=0;r<c;r++)if(k.hidden[from+r])norm<float>(x+size_t(r)*D,m.at<float>(m.h.norm),nullptr,k.hidden[from+r],1,D,m.h.eps,k.range+from+r);
        return true;
    }
    // All layers of several blocks without a barrier. Tasks are numbered layer by layer: first the pieces of the
    // unfolded weights, then the blocks. A task depends only on lower numbers, so taking them in order cannot deadlock.
    // A block needs its own previous layer and the cache rows of the blocks before it, not their results.
    void flow(std::vector<Block>& v,const int32_t* cancel){
        const int B=int(v.size()),L=int(m.h.layers);
        auto cancelled=[&]{return cancel&&__atomic_load_n(cancel,__ATOMIC_RELAXED);};
        if(B==1&&v[0].c<=2&&!(m.flags&ZD_SCALAR)){ // straight from the packed weights
            Scratch* team=m.codes&&z.pool.size()>1?&z:nullptr;for(int l=0;l<L;l++){need(!cancelled(),"cancelled");need(layer(l,v[0],team,z.arena[0],nullptr,[]{return true;}),"interrupted");}
            return;
        }
        if(!z.ring.p)z.ring=Map(m.fold*SLOTS);
        const int T=std::min(z.pool.size(),B<fast_cores()?B+1:B),U=2*T;struct alignas(128) Cell{std::atomic<int> v{0};};
        const size_t bn=size_t(B),ln=size_t(L);std::vector<Cell> done(bn),cache(bn),fold(ln),left(ln);for(int l=0;l<L;l++){fold[size_t(l)].v=U;left[size_t(l)].v=B;}
        alignas(128) std::atomic<int> next{0};std::atomic<bool> stop{false};
        auto wait=[&](auto&& ok){for(int i=0;!ok();i++){if(stop.load(std::memory_order_relaxed))return false;if(i>4000)std::this_thread::yield();else relax();}return true;};
        z.pool.run(T,[&](int,int id){
            for(int t;(t=next.fetch_add(1,std::memory_order_relaxed))<L*(U+B);){
                const int l=t/(U+B),j=t%(U+B);int8_t* ring=reinterpret_cast<int8_t*>(z.ring.p)+m.fold*size_t(l%SLOTS);
                if(cancelled())stop=true;
                if(j<U){
                    if(l>=SLOTS&&!wait([&]{return !left[size_t(l-SLOTS)].v.load(std::memory_order_acquire);}))return;
                    unfold(l,j,U,ring);fold[size_t(l)].v.fetch_sub(1,std::memory_order_acq_rel);continue;
                }
                const size_t i=size_t(j-U);
                if(!wait([&]{return !fold[size_t(l)].v.load(std::memory_order_acquire)&&done[i].v.load(std::memory_order_acquire)==l;}))return;
                if(!layer(l,v[i],nullptr,z.arena[size_t(id)],ring,[&]{
                    if(i&&!wait([&]{return cache[i-1].v.load(std::memory_order_acquire)>l;}))return false;
                    cache[i].v.store(l+1,std::memory_order_release);return true;})){stop=true;return;}
                done[i].v.store(l+1,std::memory_order_release);left[size_t(l)].v.fetch_sub(1,std::memory_order_acq_rel);
            }},T);
        need(!stop,cancelled()?"cancelled":"interrupted");
    }
    void space(int rows,int extra){const size_t n=size_t(rows)*size_t(2*D+extra)*4;if(z.work.n<n)z.work=Map(n);}
    void rows(zd_session& s,const int64_t* ids,int n,float* hidden,const int32_t* cancel){
        space(std::min(n,SEGMENT),0);std::vector<Block> v;float* x=reinterpret_cast<float*>(z.work.p);
        for(int at=0,c;at<n;at+=c){ // blocks end where a panel of 32 cache rows ends, so no two threads touch the same panel
            const int skip=(s.n+at)%R;c=std::min(SEGMENT-skip,n-at);v.assign(size_t(skip+c+R-1)/R,Block{});
            for(int i=0;i<c;i++){Block& k=v[size_t((skip+i)/R)];if(!k.c){k.x=x+size_t(i)*D;k.b=x+size_t(c+i)*D;}
                k.s[k.c]=&s;k.pos[k.c]=s.n+at+i;k.token[k.c]=ids[at+i];k.hidden[k.c++]=at+i==n-1?hidden:nullptr;}
            flow(v,cancel);
        }
    }
    void lanes(const zd_lane* lane,int n){
        const int T=z.pool.size(),size=T>1&&n>=8?std::clamp((n+T-1)/T,4,R):R;space(n,0);std::vector<Block> v;v.reserve(size_t(n)+1);float* x=reinterpret_cast<float*>(z.work.p);
        for(int i=0,e;i<n;i=e){ // consecutive rows of one session inside one panel of cache rows stay together
            const auto same=[&](int j){return j<n&&lane[j].session==lane[i].session;};int first=i;while(first&&lane[first-1].session==lane[i].session)first--;
            const int pos=lane[i].session->n+i-first;for(e=i+1;same(e)&&(pos+e-i)%R;)e++;
            if(v.empty()||v.back().c>=size||v.back().c+e-i>R){v.emplace_back();v.back().x=x+size_t(i)*D;v.back().b=x+size_t(n+i)*D;}
            Block& k=v.back();for(int j=i;j<e;j++){k.s[k.c]=lane[j].session;k.pos[k.c]=pos+j-i;k.token[k.c]=lane[j].token;k.hidden[k.c++]=lane[j].hidden;}
        }
        flow(v,nullptr);
    }
    // Prompt domain: every activation tensor has one scale for the whole prompt, which costs four barriers per layer.
    void prompt(zd_session& s,const int64_t* ids,int t,float* hidden,const int32_t* cancel){
        space(t,std::max(M,D));if(!z.ring.p)z.ring=Map(m.fold*SLOTS);
        float *x=reinterpret_cast<float*>(z.work.p),*b=x+size_t(t)*D,*w=b+size_t(t)*D;const int8_t* ring=reinterpret_cast<int8_t*>(z.ring.p);
        std::vector<Block> v(size_t(t+R-1)/R);Pool& pool=z.pool;const int B=int(v.size()),U=2*pool.size(),L=int(m.h.layers);
        for(int i=0;i<t;i++){Block& k=v[size_t(i/R)];if(!(i%R)){k.x=x+size_t(i)*D;k.b=b+size_t(i)*D;}k.s[k.c]=&s;k.pos[k.c]=i;k.token[k.c++]=ids[i];}
        Quant q[R];auto merge=[&]{Range r;for(auto& k:v)for(int i=0;i<k.c;i++){r.lo=std::min(r.lo,k.range[i].lo);r.hi=std::max(r.hi,k.range[i].hi);}std::fill_n(q,R,quant(r));};
        auto each=[&](auto&& f){pool.run(B,[&](int i,int id){i=B-1-i;f(v[size_t(i)],size_t(i)*R,z.arena[size_t(id)]);});}; // longest attention rows first
        each([&](Block& k,size_t,Arena&){embed(k);});
        for(int l=0;l<L;l++){
            need(!(cancel&&__atomic_load_n(cancel,__ATOMIC_RELAXED)),"cancelled");if(l==1&&(m.flags&ZD_FAULT)){m.flags&=~ZD_FAULT;fail("interrupted");}
            const Layer& f=m.l[l];const bool last=l+1==L;pool.run(U,[&](int j,int){unfold(l,j,U,reinterpret_cast<int8_t*>(z.ring.p));});
            merge();each([&](Block& k,size_t r,Arena& a){project(l,k,q,nullptr,a,ring,w+r*D);});
            each([&](Block& k,size_t r,Arena& a){attention(l,k,0,a,w+r*D,t);for(int i=0;i<k.c;i++)k.range[i]=span(k.b+size_t(i)*D,D);});
            merge();each([&](Block& k,size_t,Arena& a){add(l,1,k.b,q,k.c,nullptr,a,ring,f.so,k.x);normed(l,true,k.x,k.b,k.c,k.range);});
            merge();each([&](Block& k,size_t r,Arena& a){gate(l,k.b,w+r*M,q,k.c,nullptr,a,ring,k.range);});
            merge();
            if(!last)each([&](Block& k,size_t r,Arena& a){add(l,3,w+r*M,q,k.c,nullptr,a,ring,f.d,k.x);normed(l+1,false,k.x,k.b,k.c,k.range);});
            else add(l,3,w+size_t(t-1)*M,q,1,nullptr,z.arena[0],ring,f.d,x+size_t(t-1)*D);
        }
        Range r;norm<float>(x+size_t(t-1)*D,m.at<float>(m.h.norm),nullptr,hidden,1,D,m.h.eps,&r);
    }
};
void finite(const float* x,int64_t n){for(int64_t i=0;i<n;i++)need(std::isfinite(x[i]),"nonfinite result");}
}
void zd_model::open(const char* path){
    const int fd=::open(path,O_RDONLY|O_CLOEXEC);need(fd>=0,"cannot open the weight file");
    struct stat s;const bool ok=!fstat(fd,&s)&&S_ISREG(s.st_mode)&&size_t(s.st_size)>=sizeof(Header);
    void* p=ok?mmap(nullptr,size_t(s.st_size),PROT_READ,MAP_SHARED,fd,0):MAP_FAILED;::close(fd);need(p!=MAP_FAILED,"cannot map the weight file");
    file.p=static_cast<uint8_t*>(p);file.n=size_t(s.st_size);std::memcpy(&h,p,sizeof h);
    need(!std::memcmp(h.magic,"ZDARBOR",8)&&h.version==3&&(h.kind==0||h.kind==1)&&(h.storage==0||h.storage==1)&&h.bytes==s.st_size,"not a ZeroDRAM weight file of this version");compact=h.kind==1;
    need(h.layers>0&&h.layers<=128&&h.dim>0&&h.dim<=8192&&h.dim%R==0&&h.hidden>0&&h.hidden<=GROUPS*4&&h.hidden%R==0&&h.kv>0&&h.kv<=h.heads&&h.heads%h.kv==0&&h.heads*HD==h.dim&&
         h.vocab>0&&h.vocab<=1<<20&&h.vocab%R==0&&h.positions>0&&h.positions<=1<<20&&h.eps>0&&h.scale>=1e-8f&&h.scale<=1e4f&&h.zero>=0&&h.zero<=255,"unsupported geometry");
    auto inside=[&](int64_t o,int64_t n,int64_t align){need(n>=0&&o>=int64_t(sizeof(Header))&&o%align==0&&n<=h.bytes&&o<=h.bytes-n,DAMAGED);};
    auto floats=[&](int64_t o,int64_t n){inside(o,n*4,64);const float* f=at<float>(o);for(int64_t i=0;i<n;i++)need(std::fabs(f[i])<1e12f,DAMAGED);return f;};
    auto halves=[&](int64_t o,int64_t n){inside(o,n*2,64);const float16_t* f=at<float16_t>(o);for(int64_t i=0;i<n;i++)need(std::fabs(float(f[i]))<65505.f,DAMAGED);return f;};
    if(h.storage){inside(h.codes,SHAPES*256+16,64);codes.reset(new Codes);need(tree_codes(at<uint8_t>(h.codes),at<uint8_t>(h.codes)+SHAPES*256,compact,*codes),DAMAGED);}
    // Every offset, count and group number is checked here once, so the kernels never leave the mapping.
    auto matrix=[&](const MatrixFile& f,int64_t k,int64_t n,int top){
        Matrix w;w.t.base=file.p;w.t.codes=codes.get();w.t.k=int(k);w.t.panels=int(n/R);w.t.top=top;w.t.compact=compact;w.t.narrow=k<=1024;
        inside(f.tree,n/R*int64_t(codes?8:sizeof(Panel)),8);if(codes)w.t.at=at<int64_t>(f.tree);else{w.t.dir=at<Panel>(f.tree);inside(f.sum,n*4,64);w.sum=at<int32_t>(f.sum);}
        if(compact){w.scale=halves(f.scale,n);w.bias=f.bias?halves(f.bias,n):nullptr;w.unit=f.unit;w.base=f.base;need(std::fabs(w.unit)<1e12f&&std::fabs(w.base)<1e12f,DAMAGED);}
        std::vector<uint8_t> all(size_t(k/4)),one(size_t(k/4));std::vector<int32_t> rank(size_t(w.t.panels),-1);int ranks=0;
        for(int i=0;i<w.t.panels;i++){
            std::fill(one.begin(),one.end(),uint8_t(0));need(tree_check(w.t,i,h.bytes,one.data()),DAMAGED);bool any=false;
            for(size_t g=0;g<one.size();g++)if(one[g])any=all[g]=1;
            if(any)rank[size_t(i)]=ranks++;}
        if(ranks){w.rank=std::move(rank);w.slot.assign(all.size(),-1);for(size_t g=0;g<all.size();g++)if(all[g]){w.slot[g]=int16_t(w.wide.size());w.wide.push_back(uint16_t(g));}}
        return w;};
    const int64_t turns=compact?128+(h.positions+127)/128:h.positions;
    table=matrix(h.table,h.dim,h.vocab,compact?0:h.zero-128);floats(h.cos,turns*32);floats(h.sin,turns*32);floats(h.norm,h.dim);inside(h.layer,h.layers*int64_t(sizeof(LayerFile)),64);
    if(compact){
        halves(h.tnorm,h.vocab);floats(h.input,h.dim);const bool wide=h.vocab>65536;inside(h.order,h.vocab*(wide?4:2),64);inside(h.place,h.vocab*(wide?4:2),64);order={file.p+h.order,wide};place={file.p+h.place,wide};need(table.unit>0,DAMAGED);
        for(int64_t i=0;i<h.vocab;i++)need(order[i]<h.vocab&&place[order[i]]==i&&float(table.scale[i])>0,DAMAGED); // two permutations that undo each other
    }else{floats(h.tnorm,h.vocab);floats(h.inv,h.vocab);need(!h.order&&!h.place,DAMAGED);}
    const int64_t W=(h.heads+2*h.kv)*HD;
    for(int64_t i=0;i<h.layers;i++){
        const LayerFile& f=at<LayerFile>(h.layer)[i];auto full=[&](int64_t p,int64_t n){return compact?nullptr:floats(p,n);};auto half=[&](int64_t p,int64_t n){return compact?halves(p,n):nullptr;};
        Layer o{{},{matrix(f.m[0],h.dim,W,0),matrix(f.m[1],h.dim,h.dim,0),matrix(f.m[2],h.dim,2*h.hidden,0),matrix(f.m[3],h.hidden,h.dim,0)},full(f.n1,h.dim),full(f.n2,h.dim),
            half(f.n1,h.dim),half(f.z1,h.dim),half(f.n2,h.dim),half(f.z2,h.dim),half(f.ao,h.dim),half(f.zo,h.dim),half(f.zd,h.hidden),f.q,f.k,f.v,f.so,f.g,f.u,f.d};
        size_t n=0;for(auto& w:o.m){need(!compact||w.bias,DAMAGED);w.at=n;n+=size_t(w.t.panels)*R*size_t(w.t.k);
            int ranks=0;for(int v:w.rank)ranks=std::max(ranks,v+1);w.second=n;n+=size_t(ranks)*R*size_t(w.extra());w.sums=n=(n+63)/64*64;n+=codes?size_t(w.t.panels)*R*4:0;n=(n+63)/64*64;}
        if(compact){
            inside(f.cache,h.kv*32,16);const uint8_t* b=at<uint8_t>(f.cache);
            auto stream=[&]{Stream s;for(int g=0;g<16;g++,b++){need(*b>=2&&*b<=8,DAMAGED);s.bits[g]=*b;s.at[g]=uint16_t(s.bytes);s.bytes+=16**b;
                for(int d=4*g;d<4*g+4;d++){s.limit[d]=1.f/float(((1<<(*b-1))-1)<<(8-*b));s.fine[d]=1.f/float(1<<(8-*b));s.up[d]=int8_t(8-*b);}}return s;};
            for(int g=0;g<h.kv;g++){Slot c{stream(),{},segment};c.v=stream();segment+=Slot::scales+size_t(c.k.bytes+c.v.bytes);o.slot.push_back(c);}
        }
        fold=std::max(fold,n);l.push_back(std::move(o));
    }
}
extern "C" {
const char* zd_error(void){return message.c_str();}
zd_model* zd_open(const char* path,int threads,int flags){
    zd_model* out=nullptr;
    guard([&]{need(path&&threads>0&&threads<=64&&!(flags&~7),"invalid arguments");std::unique_ptr<zd_model> m(new zd_model);m->threads=threads;m->flags=flags;
        m->isa=flags&ZD_SCALAR?scalar_isa():flags&ZD_NEON||!sme_isa()?neon_isa():sme_isa();m->open(path);out=m.release();});
    return out;
}
void zd_close(zd_model* m){if(m&&m->refs.fetch_sub(1,std::memory_order_acq_rel)==1)delete m;}
int zd_info(const zd_model* m,int64_t* o){const auto& h=m->h;const int64_t v[]={h.layers,h.dim,h.hidden,h.kv,h.heads,h.vocab,h.positions,h.bytes,h.kind,int64_t(m->compact?m->segment:size_t(h.layers*h.kv)*R*2*HD*4)};std::copy_n(v,10,o);return 0;}
const char* zd_tier(const zd_model* m){return m->isa->name;}
zd_session* zd_session_open(zd_model* m,int cap){
    zd_session* s=nullptr;guard([&]{need(m&&cap>0&&cap<=m->h.positions,"invalid capacity");s=new zd_session(m,cap);});return s;}
void zd_session_close(zd_session* s){delete s;}
int zd_length(const zd_session* s){return s->n;}
int zd_truncate(zd_session* s,int n){return guard([&]{Busy b;b.take(s);need(n>=0&&n<=s->n,"invalid length");s->n=n;});}
int zd_append(zd_session* s,const int64_t* ids,int n,int domain,float* hidden,const int32_t* cancel){
    return guard([&]{
        need(s&&ids&&hidden&&n>0&&(domain==ZD_ROW||domain==ZD_PROMPT),"invalid arguments");Busy b;b.take(s);need(n<=s->limit-s->n,"the session is full");
        for(int i=0;i<n;i++)need(ids[i]>=0&&ids[i]<s->m->h.vocab,"invalid token");
        need(domain==ZD_ROW||!s->m->compact,"the prompt domain needs an exact weight file");need(domain==ZD_ROW||!s->n||n==1,"the prompt domain needs the whole prompt in one call");
        Lease z(s->m);Decoder d(*s->m,*z);if(domain==ZD_PROMPT&&n>1)d.prompt(*s,ids,n,hidden,cancel);else d.rows(*s,ids,n,hidden,cancel);
        finite(hidden,s->m->h.dim);s->n+=n;});
}
int zd_run(const zd_lane* v,int n){
    return guard([&]{
        need(v&&n>0&&n<=256,"invalid lanes");Busy b;
        for(int i=0;i<n;i++){need(v[i].session&&v[i].hidden&&v[i].session->m==v[0].session->m,"invalid lane");need(v[i].token>=0&&v[i].token<v[0].session->m->h.vocab,"invalid token");
            if(!i||v[i-1].session!=v[i].session){b.take(v[i].session);int e=i;while(e<n&&v[e].session==v[i].session)e++;need(e-i<=v[i].session->limit-v[i].session->n,"the session is full");}}
        zd_model* m=v[0].session->m;{Lease z(m);Decoder d(*m,*z);d.lanes(v,n);}
        for(int i=0;i<n;i++)finite(v[i].hidden,m->h.dim);
        for(int i=0;i<n;i++)v[i].session->n++;});
}
zd_session* zd_fork(const zd_session* s){
    zd_session* c=nullptr;
    guard([&]{
        Busy b;b.take(const_cast<zd_session*>(s));std::unique_ptr<zd_session> o(new zd_session(s->m,s->limit));
#if defined(__APPLE__)
        mach_vm_address_t a=reinterpret_cast<mach_vm_address_t>(o->kv.p);vm_prot_t cur,max; // pages are shared until either side writes
        need(mach_vm_remap(mach_task_self(),&a,o->kv.n,0,VM_FLAGS_FIXED|VM_FLAGS_OVERWRITE,mach_task_self(),reinterpret_cast<mach_vm_address_t>(s->kv.p),TRUE,&cur,&max,VM_INHERIT_DEFAULT)==KERN_SUCCESS,"cannot share the cache");
#else
        const auto& h=s->m->h;if(s->m->compact)std::memcpy(o->kv.p,s->kv.p,size_t(s->n+R-1)/R*s->m->segment);
        else for(int l=0;l<h.layers;l++)for(int g=0;g<h.kv;g++){
            std::memcpy(o->keys(l,g),s->keys(l,g),size_t(s->n+15)/16*16*HD*4);std::memcpy(o->values(l,g),s->values(l,g),size_t(s->n)*HD*4);}
#endif
        o->n=s->n;c=o.release();});
    return c;
}
int zd_export_kv(const zd_session* s,int l,int value,float* o){
    return guard([&]{need(l>=0&&l<s->m->h.layers,"invalid layer");
        for(int g=0;g<s->m->h.kv;g++)for(int t=0;t<s->n;t++,o+=HD){
            if(s->m->compact){ // in the units of the file
                const Slot& c=s->m->l[size_t(l)].slot[size_t(g)];const uint8_t* r=s->record(c,t/R);int8_t b[R*HD];cache_read(value?c.v:c.k,r+Slot::scales+(value?c.k.bytes:0),b,{8*4*R,4*R,16});
                const float x=float(reinterpret_cast<const float16_t*>(r)[value*R+t%R]);for(int d=0;d<HD;d++)o[d]=x*float(b[d/4*128+t%R/4*16+(value?d%4*4+t%4:t%4*4+d%4)]);continue;}
            if(value)std::memcpy(o,s->values(l,g)+size_t(t)*HD,HD*4);
            else{const float* p=s->keys(l,g)+size_t(t&~15)*HD+(t&15);for(int d=0;d<HD;d++)o[d]=p[d*16];}}});
}
int zd_unfold(const zd_model* m,int l,int i,int16_t* o){
    return guard([&]{need(l>=-1&&l<m->h.layers&&i>=0&&i<4,"invalid matrix");const Matrix& w=l<0?m->table:m->l[size_t(l)].m[i];const size_t n=size_t(w.t.k)*R;std::vector<int8_t> a(n),b(size_t(w.extra())*R);
        for(int p=0;p<w.t.panels;p++,o+=n){
            tree_unfold(w.t,p,a.data(),nullptr);for(size_t j=0;j<n;j++)o[j]=a[j];if(b.empty()||w.rank[size_t(p)]<0)continue;
            tree_second(w.t,p,w.slot.data(),int(w.wide.size()),b.data());for(size_t j=0;j<b.size();j++){int16_t& v=o[size_t(w.wide[j/128])*128+j%128];v=int16_t(v+128*b[j]);}}});
}
int zd_stats(zd_model* m,int64_t* o){
    std::fill_n(o,8,0);std::lock_guard<std::mutex> g(m->lock);o[0]=m->h.bytes;for(auto& s:m->idle){o[1]+=int64_t(s->ring.n+s->work.n);for(auto& a:s->arena)o[1]+=int64_t(a.raw.n);}
    o[2]=m->sets;o[3]=m->selections;o[4]=m->exact;return 0;
}
}
