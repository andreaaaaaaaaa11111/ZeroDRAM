#include "session.hpp"
#include "sha.hpp"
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
int64_t start(const Tree& t,int p){return t.codes?t.at[p]:t.dir[p].at;} // of a panel, in the file
constexpr float ALPHA=0.1249999925494194f; // 1/sqrt(64) as the exported graph computes it
constexpr int SEGMENT=512;                 // prompt rows in flight, half of it with a memory limit; bounds the workspace, cannot change a result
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
    const size_t o[]={take(R*std::max(K,P)),take(R*(std::max(K,P)+64)),take(8*R*K),take(std::max<size_t>(8*R*R,6*P)*4),take(2*K),take(R*std::max(W,D)*4),take(HD*R*4),take(R*P*4),take(R*HD*4),take(16*(P+32)*4),take(R*K*4),take(R*K),take(R*(K+64)),take(2*P*(HD+4)),take(2*K)};
    raw=Map(n);uint8_t* p=raw.p;auto f=[&](int i){return reinterpret_cast<float*>(p+o[i]);};codes=p+o[0];packed=p+o[1];fold=reinterpret_cast<int8_t*>(p+o[2]);acc=reinterpret_cast<int32_t*>(p+o[3]);xs=reinterpret_cast<int32_t*>(p+o[4]);
    row=f(5);q=f(6);score=f(7);y=f(8);tmp=f(9);w=f(10);codes2=p+o[11];packed2=p+o[12];open=reinterpret_cast<int8_t*>(p+o[13]);rest=reinterpret_cast<int8_t*>(p+o[14]);
}
Scratch::Scratch(const Header& h,int threads):pool(threads){for(int i=0;i<threads;i++){arena.emplace_back(h);arena.back().crowd=&crowd;arena.back().seats=std::max(1,threads/2);}}
zd_model::zd_model()=default;
zd_model::~zd_model()=default;
zd_session::zd_session(zd_model* model,int c):m(model),limit(c),cap((c+R-1)/R*R),
    kv(!model->compact?size_t(model->h.layers*model->h.kv)*size_t(cap)*2*HD*4:model->spill?model->segment:size_t(cap/R)*model->segment),view{{kv.p,model->segment},{kv.p,model->segment}}{
    if(m->spill){
        const char* d=std::getenv("TMPDIR");std::string path=std::string(d&&*d?d:"/tmp")+"/zerodram-XXXXXX";file=mkstemp(path.data());need(file>=0,NO_FILE);unlink(path.c_str());fcntl(file,F_SETFD,FD_CLOEXEC);
#if defined(__APPLE__)
        fcntl(file,F_NOCACHE,1);
#endif
    }
    m->refs.fetch_add(1,std::memory_order_relaxed);}
int64_t zd_session::region(int l)const{return int64_t(l)*((int64_t(cap/R)*int64_t(m->widest)+PAGE-1)/PAGE*PAGE);}
const uint8_t* zd_session::open(const Slot& c,int panel,size_t from,size_t bytes,uint8_t* room)const{
    const uint8_t* p=record(c,panel)+from;if(panel>=sealed)return p;
    m->spill->cipher.apply(stamp[size_t(panel)],(uint64_t(c.layer)<<32)+c.at-m->place[size_t(c.layer)]+from,p,room,bytes);return room;}
void zd_session::fetch(const Slot& c,int panel,uint8_t* to)const{
    const size_t w=Slot::scales+size_t(c.k.bytes+c.v.bytes),in=c.at-m->place[size_t(c.layer)];
    if(file<0||panel>=stored/R){std::memcpy(to,file<0?record(c,panel):kv.p+c.at,w);return;}
    transfer(file,false,to,w,region(c.layer)+int64_t(size_t(panel)*m->width(c.layer)+in),NO_FILE);m->spill->cipher.apply(stamp[size_t(panel)],(uint64_t(c.layer)<<32)+in,to,to,w);}
void zd_session::rewind(int k){
    if(file<0)return;
    if(k%R&&k/R!=stored/R){Map back(m->segment);for(auto& f:m->l)for(auto& c:f.slot)fetch(c,k/R,back.p+c.at);std::swap(kv,back);} // this panel is not finished any more
    stored=k;}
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
            const int64_t id=k.token[r],t=m.compact?m.where[id]:id;m.column(int(t),e);float *x=k.x+size_t(r)*D,*b=k.b+size_t(r)*D;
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
    // f(first panel, count) for all panels. Packed weights come in pieces, which stay in memory only until f returns.
    template<class Fn> void pieces(Matrix& w,const int8_t* ring,Fn&& f){
        if(ring||!m.feed){f(0,w.t.panels);return;}
        for(const Part& p:w.part){w.t.base=m.feed->take(p.piece);f(p.first,p.last-p.first);m.feed->drop(p.piece);}}
    void project(int l,Block& k,const Quant* q,Scratch* team,Arena& a,const int8_t* ring,float* queries){ // Q, K, V and the cache rows
        Layer& f=m.l[size_t(l)];const int qp=H*HD/R,kp=G*HD/R;const float *ct=m.at<float>(m.h.cos),*st=m.at<float>(m.h.sin),*co[R],*si[R];float turn[R][2][32];
        encode(m,a,k.b,q,k.c,f.m[0],!ring);const float scale[]={f.q,f.k,f.v};const int half=m.compact?16:32;const int cut[]={0,qp,qp+kp,qp+2*kp};
        pieces(f.m[0],ring,[&](int first,int count){
            if(m.compact)product(m,team,a,a,q,k.c,f.m[0],ring,first,count,1,1,a.row+first*R,size_t(width),false);
            else for(int i=0;i<3;i++){const int p=std::max(first,cut[i]),n=std::min(first+count,cut[i+1])-p;if(n>0)product(m,team,a,a,q,k.c,f.m[0],ring,p,n,scale[i],scale[i],a.row+p*R,size_t(width),false);}});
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
                int8_t* codes=reinterpret_cast<int8_t*>(a.codes);const Slot& c=f.slot[size_t(j)];const int w=(end+3)&~3;
                const auto scales=[&](const uint8_t* o,int first,float* to){const float16_t* v=reinterpret_cast<const float16_t*>(o)+first;for(int i=0;i<R;i+=4)vst1q_f32(to+i,vcvt_f32_f16(vld1_f16(v+i)));};
                if(n<3&&!(m.flags&ZD_SCALAR)){ // 128 positions at a time, so the decoded cache does not leave the first level
                    constexpr int C=4;alignas(64) int8_t open[C*R*HD],q[32*HD];alignas(16) uint8_t room[Slot::scales+16*128];alignas(16) int32_t sum[32*HD]={},y[32*HD];float qs[16],ks[C*R],*vs=a.tmp;const int Q=n*group;
                    for(int h=0;h<Q;h++)qs[h]=digits(queries+size_t(r+h/group)*D+(j*group+h%group)*HD,q+h*HD,q+(Q+h)*HD);
                    for(int p=0;p<panels;p+=C){
                        const int u=std::min(C,panels-p);
                        for(int i=0;i<u;i++){const uint8_t* o=s->open(c,p+i,0,Slot::scales+size_t(c.k.bytes),room);scales(o,0,ks+i*R);scales(o,R,vs+(p+i)*R);cache_read(c.k,o+Slot::scales,open+i*R*HD,{8*4*R,4*R,16});}
                        neon_scores(q,2*Q,HD,HD,open,R*HD,size_t(u),a.acc,C*R);for(int h=0;h<Q;h++)rescale(a.acc+h*C*R,a.acc+(Q+h)*C*R,ks,a.score+size_t(h)*stride+p*R,u*R);}
                    for(int h=0;h<Q;h++){float* v=a.score+size_t(h)*stride;const int t=last(h/group);softmax(v,t,t,qs[h]*.125f);qs[h]=digits(v,vs,t,w,codes+h*w,codes+(Q+h)*w);}
                    for(int p=0;p<panels;p+=C){
                        for(int i=0;i<std::min(C,panels-p);i++)cache_read(c.v,s->open(c,p+i,Slot::scales+size_t(c.k.bytes),size_t(c.v.bytes),room),open+i*R*R,{C*R*R,16,4*R});
                        neon_scores(codes+p*R,2*Q,size_t(std::min(C*R,w-p*R)),size_t(w),open,C*R*R,2,y,HD);for(int i=0;i<2*Q*HD;i+=4)vst1q_s32(sum+i,vaddq_s32(vld1q_s32(sum+i),vld1q_s32(y+i)));}
                    for(int h=0;h<Q;h++)merge(sum+h*HD,sum+(Q+h)*HD,qs[h],k.b+size_t(r+h/group)*D+(j*group+h%group)*HD,HD);
                    return;}
                int8_t *key=a.open,*val=key+2*part;float *ks=reinterpret_cast<float*>(val+2*part),*vs=ks+stride;alignas(16) uint8_t room[Slot::scales+2*16*128];
                for(int p=0;p<panels;p++){const uint8_t* o=s->open(c,p,0,Slot::scales+size_t(c.k.bytes+c.v.bytes),room);scales(o,0,ks+p*R);scales(o,R,vs+p*R);cache_read(c.k,o+Slot::scales,key+size_t(p)*R*HD,{8*4*R,4*R,16});cache_read(c.v,o+Slot::scales+c.k.bytes,val+size_t(p)*R*R,{part,16,4*R});}
                for(int h=j*group;h<(j+1)*group;h++)for(int i=0;i<n;i+=R/2){
                    const int u=std::min(R/2,n-i);float qs[R/2];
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
        Matrix& w=m.l[size_t(l)].m[i];encode(m,a,in,q,c,w,!ring);pieces(w,ring,[&](int first,int count){product(m,team,a,a,q,c,w,ring,first,count,scale,scale,x+first*R,size_t(D),true);});}
    void gate(int l,const float* b,float* w,const Quant* q,int c,Scratch* team,Arena& a,const int8_t* ring,Range* range){
        Layer& f=m.l[size_t(l)];Matrix& t=f.m[2];encode(m,a,b,q,c,t,!ring);const int step=team?2:8;Range part[1024][2];int parts=0;
        pieces(t,ring,[&](int first,int count){
            const int n0=(count+step-1)/step;
            split(team,a,n0,[&](int s,Arena& own){ // a panel holds 16 gate columns and the 16 matching up columns
                const int p=first+s*step,n=std::min(step,first+count-p);product(m,nullptr,a,own,q,c,t,ring,p,n,f.g,f.u,own.row,8*R,false);
                for(int r=0;r<c;r++){
                    const float* i=own.row+size_t(r)*8*R;float* o=w+size_t(r)*M+p*16;const float16_t* mean=f.zd?f.zd+p*16:nullptr;F lo=vdupq_n_f32(team||!p?0.f:range[r].lo),hi=vdupq_n_f32(team||!p?0.f:range[r].hi);
                    for(int j=0;j<n;j++,i+=R,o+=16)for(int g=0;g<16;g+=4){const F u=vld1q_f32(i+g);F v=vmulq_f32(vmulq_f32(u,sigmoid(u)),vld1q_f32(i+16+g));if(mean)v=vsubq_f32(v,load(mean+j*16+g));vst1q_f32(o+g,v);lo=vminq_f32(lo,v);hi=vmaxq_f32(hi,v);}
                    (team?part[parts+s][r]:range[r])={vminvq_f32(lo),vmaxvq_f32(hi)};
                }
            });
            parts+=n0;});
        if(team)for(int r=0;r<c;r++){range[r]={};for(int s=0;s<parts;s++){range[r].lo=std::min(range[r].lo,part[s][r].lo);range[r].hi=std::max(range[r].hi,part[s][r].hi);}}
    }
    // The two halves of a layer: attention with its projections (matrices 0 and 1), then the gated part (2 and 3). Their unfolded
    // weights have different places in the ring, so one half can be prepared while the other one is in use.
    void unfold(int u,int j,int parts,int8_t* ring){ // share j of a half. With a feed: its piece j, if there is one
        const auto panels=[&](const Matrix& w,const uint8_t* base,int p,int e){
            for(Tree t=w.t;p<e;p++){
                t.base=base;tree_unfold(t,p,ring+w.at+size_t(p)*R*t.k,reinterpret_cast<int32_t*>(ring+w.sums)+p*R);
                if(w.extra()&&w.rank[size_t(p)]>=0)tree_second(t,p,w.slot.data(),int(w.wide.size()),ring+w.second+size_t(w.rank[size_t(p)])*R*w.extra());}};
        for(int i=u%2*2,e=i+2;i<e;i++){
            const Matrix& w=m.l[size_t(u/2)].m[i];
            if(!m.feed){panels(w,m.base,w.t.panels*j/parts,w.t.panels*(j+1)/parts);continue;}
            const int n=int(w.part.size());if(j>=0&&j<n){const Part& p=w.part[size_t(j)];panels(w,m.feed->take(p.piece),p.first,p.last);m.feed->drop(p.piece);}
            j-=n;}
    }
    // Row domain, half of a layer for one block. ready() runs after the cache rows are written and returns false to stop.
    template<class Fn> bool half(int u,Block& k,Scratch* team,Arena& a,const int8_t* ring,Fn&& ready){
        const int l=u/2;const Layer& f=m.l[size_t(l)];const bool last=l+1==m.h.layers;Quant q[R];
        auto scale=[&](int from){for(int r=from;r<k.c;r++)q[r]=quant(k.range[r]);};
        int from=0;if(last)while(from<k.c&&!k.hidden[from])from++; // nothing follows the last layer, so rows without a result end at their cache rows
        const int c=k.c-from;float *x=k.x+size_t(from)*D,*b=k.b+size_t(from)*D;
        if(u%2==0){
            if(l==1&&m.fault.exchange(false,std::memory_order_relaxed))return false;
            if(!l)embed(k);
            scale(0);project(l,k,q,team,a,ring,a.w);if(!ready())return false;
            if(!c)return true;
            if(m.compact)attend(l,k,from,team,a,a.w);else attention(l,k,from,a,a.w);
            for(int r=from;r<k.c;r++)k.range[r]=span(k.b+size_t(r)*D,D);
            scale(from);add(l,1,b,q+from,c,team,a,ring,f.so,x);normed(l,true,x,b,c,k.range+from);return true;
        }
        if(!c)return true;
        scale(from);gate(l,b,a.w,q+from,c,team,a,ring,k.range+from);
        scale(from);add(l,3,a.w,q+from,c,team,a,ring,f.d,x);
        if(!last)normed(l+1,false,x,b,c,k.range+from);
        else for(int r=0;r<c;r++)if(k.hidden[from+r])norm<float>(x+size_t(r)*D,m.at<float>(m.h.norm),nullptr,k.hidden[from+r],1,D,m.h.eps,k.range+from+r);
        return true;
    }
    int shares()const{size_t n=size_t(2*z.pool.size());if(m.feed){n=0;for(auto& f:m.l)for(int i=0;i<4;i+=2)n=std::max(n,f.m[i].part.size()+f.m[i+1].part.size());}return int(n);} // tasks that unfold half a layer
    // All layers of several blocks without a barrier. Tasks are numbered half by half: first the shares of the unfolded
    // weights, then the blocks. A task depends only on lower numbers, so taking them in order cannot deadlock.
    // A block needs its own previous half and the cache rows of the blocks before it, not their results.
    void flow(std::vector<Block>& v,const int32_t* cancel){
        Spill* spill=m.spill.get();if(!spill){pass(v,nullptr,cancel);return;}
        zd_session* s=nullptr;int first=0,count=0;const auto next=[&]{if(s)spill->begin(s,first,count);};std::exception_ptr error; // the rows of a session follow each other
        try{for(auto& k:v)for(int r=0;r<k.c;r++){if(k.s[r]!=s){next();s=k.s[r];first=k.pos[r];count=0;}count++;}next();spill->run();pass(v,spill,cancel);}catch(...){error=std::current_exception();}
        spill->end(!error);if(error)std::rethrow_exception(error);
    }
    void pass(std::vector<Block>& v,Spill* spill,const int32_t* cancel){
        const int B=int(v.size()),N=int(2*m.h.layers);if(m.feed)m.feed->start(0);
        auto cancelled=[&]{return cancel&&__atomic_load_n(cancel,__ATOMIC_RELAXED);};
        if(B==1&&v[0].c<=2&&!(m.flags&ZD_SCALAR)){ // straight from the packed weights
            Scratch* team=z.pool.size()>1?&z:nullptr;
            for(int u=0;u<N;u++){
                need(!cancelled(),"cancelled");const bool attention=spill&&u%2==0;if(attention)spill->acquire(u/2);
                need(half(u,v[0],team,z.arena[0],nullptr,[]{return true;}),"interrupted");if(attention)spill->release(u/2);}
            return;
        }
        if(!z.ring.p)z.ring=Map(m.fold);
        z.big=true;const int T=std::min(z.pool.size(),B<fast_cores()?B+1:B),U=shares();struct alignas(128) Cell{std::atomic<int> v{0};};int8_t* ring=reinterpret_cast<int8_t*>(z.ring.p);
        std::vector<Cell> done(static_cast<size_t>(B)),cache(static_cast<size_t>(B)),fold(static_cast<size_t>(N)),left(static_cast<size_t>(N));for(size_t u=0;u<fold.size();u++){fold[u].v=U;left[u].v=B;}
        alignas(128) std::atomic<int> next{0};std::atomic<bool> stop{false},broken{false};
        auto halt=[&]{stop=true;if(m.feed)m.feed->halt();};
        auto wait=[&](auto&& ok){for(int i=0;!ok();i++){if(stop.load(std::memory_order_relaxed))return false;if(i>4000)std::this_thread::yield();else relax();}return true;};
        z.pool.run(T,[&](int,int id){try{
            for(int t;(t=next.fetch_add(1,std::memory_order_relaxed))<N*(U+B);){
                const int j=t%(U+B);const size_t u=size_t(t/(U+B));if(cancelled())halt();
                if(j<U){
                    if(u>1&&!wait([&]{return !left[u-2].v.load(std::memory_order_acquire);}))return;
                    unfold(int(u),j,U,ring);fold[u].v.fetch_sub(1,std::memory_order_acq_rel);continue;
                }
                const size_t i=size_t(j-U);const int l=int(u/2);
                if(!wait([&]{return !fold[u].v.load(std::memory_order_acquire)&&done[i].v.load(std::memory_order_acquire)==int(u)&&(!spill||spill->ready(l)||spill->broken());}))return;
                if(spill&&!spill->ready(l)){halt();return;}
                if(!half(int(u),v[i],nullptr,z.arena[size_t(id)],ring,[&]{
                    if(i&&!wait([&]{return cache[i-1].v.load(std::memory_order_acquire)>l;}))return false;
                    cache[i].v.store(l+1,std::memory_order_release);return true;})){halt();return;}
                done[i].v.store(int(u)+1,std::memory_order_release);if(left[u].v.fetch_sub(1,std::memory_order_acq_rel)==1&&spill&&u%2==0)spill->release(l);
            }}catch(...){if(!stop)broken=true;halt();}},T);
        need(!broken,"cannot read the weight file");need(!stop,cancelled()?"cancelled":"interrupted");
    }
    void space(int rows,int extra){const size_t n=size_t(rows)*size_t(2*D+extra)*4;if(z.work.n<n)z.work=Map(n);}
    void tidy(int n){if(n<=2&&z.big){z.ring=Map();z.work=Map();for(auto& a:z.arena)a.raw.clear();z.big=false;}} // single tokens need little memory
    void rows(zd_session& s,const int64_t* ids,int n,float* hidden,const int32_t* cancel){
        tidy(n);const int segment=m.feed?SEGMENT/2:SEGMENT;space(std::min(n,segment),0);std::vector<Block> v;float* x=reinterpret_cast<float*>(z.work.p);
        for(int at=0,c;at<n;at+=c){ // blocks end where a panel of 32 cache rows ends, so no two threads touch the same panel
            const int skip=(s.n+at)%R;c=std::min(segment-skip,n-at);v.assign(size_t(skip+c+R-1)/R,Block{});
            for(int i=0;i<c;i++){Block& k=v[size_t((skip+i)/R)];if(!k.c){k.x=x+size_t(i)*D;k.b=x+size_t(c+i)*D;}
                k.s[k.c]=&s;k.pos[k.c]=s.n+at+i;k.token[k.c]=ids[at+i];k.hidden[k.c++]=at+i==n-1?hidden:nullptr;}
            flow(v,cancel);
        }
    }
    void lanes(const zd_lane* lane,int n){
        tidy(n);const int T=z.pool.size(),size=T>1&&n>=8?std::clamp((n+T-1)/T,4,R):R;space(n,0);std::vector<Block> v;v.reserve(size_t(n)+1);float* x=reinterpret_cast<float*>(z.work.p);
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
        space(t,std::max(M,D));if(!z.ring.p)z.ring=Map(m.fold);z.big=true;
        float *x=reinterpret_cast<float*>(z.work.p),*b=x+size_t(t)*D,*w=b+size_t(t)*D;const int8_t* ring=reinterpret_cast<int8_t*>(z.ring.p);
        std::vector<Block> v(size_t(t+R-1)/R);Pool& pool=z.pool;const int B=int(v.size()),U=shares(),L=int(m.h.layers);
        for(int i=0;i<t;i++){Block& k=v[size_t(i/R)];if(!(i%R)){k.x=x+size_t(i)*D;k.b=b+size_t(i)*D;}k.s[k.c]=&s;k.pos[k.c]=i;k.token[k.c++]=ids[i];}
        Quant q[R];auto merge=[&]{Range r;for(auto& k:v)for(int i=0;i<k.c;i++){r.lo=std::min(r.lo,k.range[i].lo);r.hi=std::max(r.hi,k.range[i].hi);}std::fill_n(q,R,quant(r));};
        auto each=[&](auto&& f){pool.run(B,[&](int i,int id){i=B-1-i;f(v[size_t(i)],size_t(i)*R,z.arena[size_t(id)]);});}; // longest attention rows first
        each([&](Block& k,size_t,Arena&){embed(k);});
        for(int l=0;l<L;l++){
            need(!(cancel&&__atomic_load_n(cancel,__ATOMIC_RELAXED)),"cancelled");if(l==1&&m.fault.exchange(false,std::memory_order_relaxed))fail("interrupted");
            const Layer& f=m.l[l];const bool last=l+1==L;pool.run(2*U,[&](int j,int){unfold(2*l+j/U,j%U,U,reinterpret_cast<int8_t*>(z.ring.p));});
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
void zd_model::column(int spot,int16_t* row)const{
    const int p=spot/R;Tree t=table.t;
    if(feed){ // the part of the table with this panel may not be in memory
        const Part& c=*std::find_if(table.part.begin(),table.part.end(),[&](const Part& x){return p<x.last;});t.base=feed->kept(c.piece);
        if(!t.base){thread_local Map raw;const Piece one{start(t,p),p+1<t.panels?start(t,p+1):start(l[0].m[0].t,0)};if(raw.n<room(one))raw=Map(room(one));t.base=load(feed->fd(),one,raw.p);}
    }
    tree_row(t,p,spot%R,row);
}
// memory: limit for weights and working space in bytes, 0 for none. Without a limit the file is mapped, so its pages belong to
// the system and all processes share them. Otherwise some weights stay in memory and the others are read in every pass.
void zd_model::open(const char* path,int64_t memory){
    struct Handle{int n;~Handle(){if(n>=0)::close(n);}} f{::open(path,O_RDONLY|O_CLOEXEC)};struct stat s;need(f.n>=0,"cannot open the weight file");
    alignas(64) uint8_t top[HEAD];need(!fstat(f.n,&s)&&S_ISREG(s.st_mode)&&s.st_size>=HEAD&&pread(f.n,top,HEAD,0)==HEAD,"cannot read the weight file");std::memcpy(&h,top,sizeof h);
    need(!std::memcmp(h.magic,"ZDARBOR",8)&&h.version==4&&(h.kind==0||h.kind==1)&&(h.storage==0||h.storage==1),"not a ZeroDRAM weight file of this version");compact=h.kind==1;
    need(h.bytes==s.st_size&&h.small>=HEAD&&h.small%64==0&&h.small<=h.bytes-SPARE,"the weight file is not complete");
    need(h.layers>0&&h.layers<=128&&h.dim>0&&h.dim<=8192&&h.dim%R==0&&h.hidden>0&&h.hidden<=GROUPS*4&&h.hidden%R==0&&h.kv>0&&h.kv<=h.heads&&h.heads%h.kv==0&&h.heads<=8*h.kv&&h.heads<=h.dim&&h.heads*HD==h.dim&&
         h.vocab>0&&h.vocab<=1<<20&&h.vocab%R==0&&h.positions>0&&h.positions<=1<<20&&h.eps>0&&h.scale>=1e-8f&&h.scale<=1e4f&&h.zero>=0&&h.zero<=255,"unsupported geometry");
    // Pages that a pass touches at most, for conversations of up to 2048 tokens: scratch of the threads, rows of a prompt, one unfolded layer.
    const int64_t W=(h.heads+2*h.kv)*HD,longest=std::min<int64_t>((h.positions+R-1)/R*R,2048);
    least=threads*(R*(4*W+7*std::max(h.dim,h.hidden))+longest*328+65536)+SEGMENT*h.dim*4+h.dim*(W+h.dim+3*h.hidden)*5/4;
    const bool whole=memory<=0||memory>=2*(h.bytes+least);const Piece rest{h.small,h.bytes};
    if(whole){void* p=mmap(nullptr,size_t(h.bytes),PROT_READ,MAP_SHARED,f.n,0);need(p!=MAP_FAILED,"cannot map the weight file");file.p=static_cast<uint8_t*>(p);file.n=size_t(h.bytes);base=file.p;}
    else{
#if defined(__APPLE__)
        fcntl(f.n,F_NOCACHE,1);
#endif
        file=Map(room(rest));base=load(f.n,rest,file.p);}
    // Every offset, count and group number is checked here once, so the kernels never leave the file.
    auto inside=[&](int64_t o,int64_t n,int64_t align){need(n>=0&&o>=h.small&&o%align==0&&n<=h.bytes&&o<=h.bytes-n,DAMAGED);};
    auto floats=[&](int64_t o,int64_t n){inside(o,n*4,64);const float* v=at<float>(o);for(int64_t i=0;i<n;i++)need(std::fabs(v[i])<1e12f,DAMAGED);return v;};
    auto halves=[&](int64_t o,int64_t n){inside(o,n*2,64);const float16_t* v=at<float16_t>(o);for(int64_t i=0;i<n;i++)need(std::fabs(float(v[i]))<65505.f,DAMAGED);return v;};
    if(h.storage){inside(h.codes,SHAPES*256+16,64);codes.reset(new Codes);need(tree_codes(at<uint8_t>(h.codes),at<uint8_t>(h.codes)+SHAPES*256,compact,*codes),DAMAGED);}
    auto matrix=[&](const MatrixFile& m,int64_t k,int64_t n,int offset){
        Matrix w;w.t.base=base;w.t.codes=codes.get();w.t.k=int(k);w.t.panels=int(n/R);w.t.top=offset;w.t.compact=compact;w.t.narrow=k<=1024;w.slot.assign(size_t(k/4),-1);w.rank.assign(size_t(n/R),-1);
        inside(m.tree,n/R*int64_t(codes?8:sizeof(Panel)),8);if(codes)w.t.at=at<int64_t>(m.tree);else w.t.dir=at<Panel>(m.tree);
        for(int i=0;i<w.t.panels;i++)need(start(w.t,i)>=HEAD&&start(w.t,i)<h.small,DAMAGED);
        if(compact){w.scale=halves(m.scale,n);w.bias=m.bias?halves(m.bias,n):nullptr;w.unit=m.unit;w.base=m.base;need(std::fabs(w.unit)<1e12f&&std::fabs(w.base)<1e12f,DAMAGED);}
        return w;};
    const int64_t turns=compact?128+(h.positions+127)/128:h.positions;
    table=matrix(h.table,h.dim,h.vocab,compact?0:h.zero-128);floats(h.cos,turns*32);floats(h.sin,turns*32);floats(h.norm,h.dim);inside(h.layer,h.layers*int64_t(sizeof(LayerFile)),64);
    if(compact){
        halves(h.tnorm,h.vocab);floats(h.input,h.dim);const bool wide=h.vocab>65536;inside(h.order,h.vocab*(wide?4:2),64);inside(h.place,h.vocab*(wide?4:2),64);order={base+h.order,wide};where={base+h.place,wide};need(table.unit>0&&!h.inv,DAMAGED);
        for(int64_t i=0;i<h.vocab;i++)need(order[i]<h.vocab&&where[order[i]]==i&&float(table.scale[i])>0,DAMAGED); // two permutations that undo each other
    }else{floats(h.tnorm,h.vocab);floats(h.inv,h.vocab);need(!h.order&&!h.place&&!h.input,DAMAGED);}
    if(h.text){inside(h.text,sizeof(TextFile),8);const int64_t n=at<TextFile>(h.text)->bytes;inside(h.text,n,8);text.open(at<uint8_t>(h.text),n,h.vocab);}
    if(h.note){inside(h.note,4,8);const uint32_t n=*at<uint32_t>(h.note);inside(h.note,int64_t(n)+4,8);note.assign(at<char>(h.note)+4,n);}
    for(int64_t i=0;i<h.layers;i++){
        const LayerFile& y=at<LayerFile>(h.layer)[i];auto full=[&](int64_t p,int64_t n){return compact?nullptr:floats(p,n);};auto half=[&](int64_t p,int64_t n){return compact?halves(p,n):nullptr;};
        Layer o{{},{matrix(y.m[0],h.dim,W,0),matrix(y.m[1],h.dim,h.dim,0),matrix(y.m[2],h.dim,2*h.hidden,0),matrix(y.m[3],h.hidden,h.dim,0)},full(y.n1,h.dim),full(y.n2,h.dim),
            half(y.n1,h.dim),half(y.z1,h.dim),half(y.n2,h.dim),half(y.z2,h.dim),half(y.ao,h.dim),half(y.zo,h.dim),half(y.zd,h.hidden),y.q,y.k,y.v,y.so,y.g,y.u,y.d};
        if(compact){
            inside(y.cache,h.kv*32,16);const uint8_t* b=at<uint8_t>(y.cache);
            auto stream=[&]{Stream c;for(int g=0;g<16;g++,b++){need(*b>=2&&*b<=8,DAMAGED);c.bits[g]=*b;c.at[g]=uint16_t(c.bytes);c.bytes+=16**b;c.limit[g]=1.f/float(((1<<(*b-1))-1)<<(8-*b));c.fine[g]=1.f/float(1<<(8-*b));c.up[g]=(8-*b)*0x01010101;}return c;};
            place.push_back(segment);for(int g=0;g<h.kv;g++){Slot c{stream(),{},segment,int(i)};c.v=stream();segment+=Slot::scales+size_t(c.k.bytes+c.v.bytes);o.slot.push_back(c);}
        }
        l.push_back(std::move(o));
    }
    place.push_back(segment);for(size_t i=0;i+1<place.size();i++)widest=std::max(widest,place[i+1]-place[i]);
    // Pieces in the order of a pass: the layers, then the token table, which comes first in the file. The matrices follow each other.
    std::vector<Matrix*> all{&table};for(auto& y:l)for(auto& w:y.m)all.push_back(&w);
    std::vector<Piece> piece;size_t most=0;
    for(size_t i=1;i<=all.size();i++){
        Matrix& w=*all[i%all.size()];const bool first=i==all.size();const int64_t from=first?HEAD:start(w.t,0),to=first?start(all[1]->t,0):i+1<all.size()?start(all[i+1]->t,0):h.small;
        for(int p=0,n=w.t.panels;p<n;){
            Piece c{p?start(w.t,p):from,to};int e=p+1;while(e<n&&(whole||room({c.from,start(w.t,e)})<=WIDTH))e++;
            if(e<n)c.to=start(w.t,e);
            need(c.from>=from&&c.from<=c.to&&c.to<=to,DAMAGED);w.part.push_back({p,e,int(piece.size())});piece.push_back(c);most=std::max(most,room(c));p=e;}}
    std::vector<bool> keep(piece.size());size_t kept=0;
    if(!whole){
        double sum=0,seen=0;for(auto& p:piece)sum+=double(room(p));
        least+=int64_t(file.n+most*Feed::SLOTS)+(flags&ZD_DISK?talks*2*int64_t(size_t(longest/R)*widest+segment):0);
        const double share=std::max(0.,double(memory-least)/sum);
        for(size_t i=0;i<piece.size();i++){const size_t n=room(piece[i]);seen+=double(n);if(double(kept+n)<=share*seen){keep[i]=true;kept+=n;}} // evenly spread, so reading overlaps with computing
        if(kept)held=Map(kept);}
    Sha sha;std::memset(top+offsetof(Header,digest),0,sizeof h.digest);sha.add(top,HEAD);int64_t at=HEAD;Map one(whole?0:most);kept=0;
    for(Matrix* w:all)for(const Part& c:w->part){ // in the order of the file
        Piece& p=piece[size_t(c.piece)];const bool stays=keep[size_t(c.piece)];Tree t=w->t;t.base=base;need(p.from==at,DAMAGED);at=p.to;
        if(!whole){t.base=load(f.n,p,stays?held.p+kept:one.p);if(stays){p.base=t.base;kept+=room(p);}}
        sha.add(t.base+p.from,size_t(p.to-p.from));std::vector<uint8_t> second(w->slot.size());
        for(int i=c.first;i<c.last;i++){
            std::fill(second.begin(),second.end(),uint8_t(0));need(tree_check(t,i,p.from,p.to,second.data()),DAMAGED);bool any=false;
            for(size_t g=0;g<second.size();g++)if(second[g]){any=true;w->slot[g]=0;}
            if(any)w->rank[size_t(i)]=w->ranks++;}}
    sha.add(base+h.small,size_t(h.bytes-h.small));uint8_t digest[32];sha.end(digest);need(at==h.small&&!std::memcmp(digest,h.digest,32),"the weight file is damaged: its checksum does not match");
    for(Matrix* w:all)for(size_t g=0;g<w->slot.size();g++)if(!w->slot[g]){w->slot[g]=int16_t(w->wide.size());w->wide.push_back(uint16_t(g));}
    size_t part[2]={};const auto line=[](size_t n){return (n+63)/64*64;};
    for(auto& y:l)for(int i=0;i<4;i+=2){size_t n=0;
        for(int j=i;j<i+2;j++){Matrix& w=y.m[j];need(!compact||w.bias,DAMAGED);w.at=n;n+=size_t(w.t.panels)*R*size_t(w.t.k);w.second=n;w.sums=n=line(n+size_t(w.ranks)*R*size_t(w.extra()));n=line(n+size_t(w.t.panels)*R*4);}
        part[i/2]=std::max(part[i/2],n);}
    for(auto& y:l)for(int i=2;i<4;i++){y.m[i].at+=part[0];y.m[i].second+=part[0];y.m[i].sums+=part[0];}
    fold=part[0]+part[1];
    if(!whole){feed.reset(new Feed(f.n,piece));f.n=-1;} // the feed closes it
}
extern "C" {
const char* zd_error(void){return message.c_str();}
}
zd_model* open_model(const char* path,int threads,int flags,int64_t memory,int talks){
    zd_model* out=nullptr;
    guard([&]{need(path&&threads>0&&threads<=64&&!(flags&~15)&&memory>=0,"invalid arguments");std::unique_ptr<zd_model> m(new zd_model);m->threads=threads;m->flags=flags;m->talks=talks;m->fault=flags&ZD_FAULT;
        m->isa=flags&ZD_SCALAR?scalar_isa():flags&ZD_NEON||!sme_isa()?neon_isa():sme_isa();m->open(path,memory);
        if(flags&ZD_DISK){need(m->compact,"only compact models can keep conversations on the disk");need(Cipher::usable(),"conversations on the disk need a CPU with AES instructions");m->spill.reset(new Spill(*m));}
        out=m.release();});
    return out;
}
extern "C" {
zd_model* zd_open(const char* path,int threads,int flags,int64_t memory){return open_model(path,threads,flags,memory,1);}
void zd_close(zd_model* m){if(m&&m->refs.fetch_sub(1,std::memory_order_acq_rel)==1)delete m;}
int zd_info(const zd_model* m,int64_t* o){const auto& h=m->h;const int64_t v[]={h.layers,h.dim,h.hidden,h.kv,h.heads,h.vocab,h.positions,h.bytes,h.kind,int64_t(m->compact?m->segment:size_t(h.layers*h.kv)*R*2*HD*4)};std::copy_n(v,10,o);return 0;}
const char* zd_tier(const zd_model* m){return m->isa->name;}
zd_session* zd_session_open(zd_model* m,int cap){
    zd_session* s=nullptr;guard([&]{need(m&&cap>0&&cap<=m->h.positions,"invalid capacity");s=new zd_session(m,cap);});return s;}
void zd_session_close(zd_session* s){delete s;}
int zd_length(const zd_session* s){return s->n;}
int zd_truncate(zd_session* s,int n){return guard([&]{Busy b;b.take(s);need(n>=0&&n<=s->n,"invalid length");s->rewind(n);s->n=n;});}
int zd_append(zd_session* s,const int64_t* ids,int n,int domain,float* hidden,const int32_t* cancel){
    return guard([&]{
        need(s&&ids&&hidden&&n>0&&(domain==ZD_ROW||domain==ZD_PROMPT),"invalid arguments");Busy b;b.take(s);need(n<=s->limit-s->n,"the session is full");
        for(int i=0;i<n;i++)need(ids[i]>=0&&ids[i]<s->m->h.vocab,"invalid token");
        need(domain==ZD_ROW||(!s->m->compact&&!s->m->feed),"the prompt domain needs an exact weight file and no memory limit");need(domain==ZD_ROW||!s->n||n==1,"the prompt domain needs the whole prompt in one call");
        try{Lease z(s->m);Decoder d(*s->m,*z);if(domain==ZD_PROMPT&&n>1)d.prompt(*s,ids,n,hidden,cancel);else d.rows(*s,ids,n,hidden,cancel);}
        catch(...){try{s->rewind(s->n);}catch(...){s->stored=-1;}throw;} // a part of the prompt may be in the file already
        finite(hidden,s->m->h.dim);s->n+=n;});
}
int zd_run(const zd_lane* v,int n){
    return guard([&]{
        need(v&&n>0&&n<=256,"invalid lanes");Busy b;
        for(int i=0;i<n;i++){need(v[i].session&&v[i].session->m==v[0].session->m,"invalid lane");need(v[i].token>=0&&v[i].token<v[0].session->m->h.vocab,"invalid token");
            if(!i||v[i-1].session!=v[i].session){b.take(v[i].session);int e=i;while(e<n&&v[e].session==v[i].session)e++;need(e-i<=v[i].session->limit-v[i].session->n,"the session is full");}}
        zd_model* m=v[0].session->m;{Lease z(m);Decoder d(*m,*z);d.lanes(v,n);}
        for(int i=0;i<n;i++)if(v[i].hidden)finite(v[i].hidden,m->h.dim);
        for(int i=0;i<n;i++)v[i].session->n++;});
}
zd_session* zd_fork(const zd_session* s){
    zd_session* c=nullptr;
    guard([&]{
        Busy b;b.take(const_cast<zd_session*>(s));std::unique_ptr<zd_session> o(new zd_session(s->m,s->limit));
        if(s->file>=0){
            const size_t full=size_t(s->stored/R);std::vector<uint8_t> part(size_t(1)<<20);o->stamp=s->stamp;std::memcpy(o->kv.p,s->kv.p,s->m->segment);
            for(int l=0;l<int(s->m->h.layers);l++)for(size_t at=0,all=full*s->m->width(l),k;at<all;at+=k){k=std::min(part.size(),all-at);transfer(s->file,false,part.data(),k,s->region(l)+int64_t(at),NO_FILE);transfer(o->file,true,part.data(),k,s->region(l)+int64_t(at),NO_FILE);}
            o->stored=s->stored;o->n=s->n;c=o.release();return;}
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
                const Slot& c=s->m->l[size_t(l)].slot[size_t(g)];alignas(16) uint8_t r[Slot::scales+2*16*128];s->fetch(c,t/R,r);int8_t b[R*HD];cache_read(value?c.v:c.k,r+Slot::scales+(value?c.k.bytes:0),b,{8*4*R,4*R,16});
                const float x=float(reinterpret_cast<const float16_t*>(r)[value*R+t%R]);for(int d=0;d<HD;d++)o[d]=x*float(b[d/4*128+t%R/4*16+(value?d%4*4+t%4:t%4*4+d%4)]);continue;}
            if(value)std::memcpy(o,s->values(l,g)+size_t(t)*HD,HD*4);
            else{const float* p=s->keys(l,g)+size_t(t&~15)*HD+(t&15);for(int d=0;d<HD;d++)o[d]=p[d*16];}}});
}
int zd_unfold(const zd_model* m,int l,int i,int16_t* o){
    return guard([&]{need(l>=-1&&l<m->h.layers&&i>=0&&i<4&&!m->feed,"invalid matrix, or a model with a memory limit");const Matrix& w=l<0?m->table:m->l[size_t(l)].m[i];const size_t n=size_t(w.t.k)*R;std::vector<int8_t> a(n),b(size_t(w.extra())*R);
        for(int p=0;p<w.t.panels;p++,o+=n){
            tree_unfold(w.t,p,a.data(),nullptr);for(size_t j=0;j<n;j++)o[j]=a[j];if(b.empty()||w.rank[size_t(p)]<0)continue;
            tree_second(w.t,p,w.slot.data(),int(w.wide.size()),b.data());for(size_t j=0;j<b.size();j++){int16_t& v=o[size_t(w.wide[j/128])*128+j%128];v=int16_t(v+128*b[j]);}}});
}
int64_t zd_encode(const zd_model* m,const char* text,int64_t n,int special,int64_t* ids,int64_t cap){
    int64_t c=-1;guard([&]{need(m&&n>=0&&(text||!n),"invalid text");need(m->text.ready(),"the weight file has no tokenizer");std::vector<int64_t> v;m->text.encode({text,size_t(n)},special,v);c=int64_t(v.size());if(c<=cap)std::copy(v.begin(),v.end(),ids);});return c;}
int64_t zd_decode(const zd_model* m,const int64_t* ids,int64_t n,char* text,int64_t cap){
    int64_t c=-1;guard([&]{need(m&&n>=0,"invalid tokens");need(m->text.ready(),"the weight file has no tokenizer");std::string s;for(int64_t i=0;i<n;i++)m->text.decode(ids[i],s);c=int64_t(s.size());if(c<=cap)std::copy(s.begin(),s.end(),text);});return c;}
int64_t zd_chat(const zd_model* m,const char* const* roles,const char* const* texts,int n,int64_t* ids,int64_t cap){
    int64_t c=-1;guard([&]{
        need(m&&n>0,"no messages");need(m->text.ready(),"the weight file has no tokenizer");std::vector<int64_t> v;if(std::strcmp(roles[0],"system"))m->text.message("system",m->text.system(),v);
        for(int i=0;i<n;i++)m->text.message(roles[i],texts[i],v);
        m->text.answer(v);c=int64_t(v.size());if(c<=cap)std::copy(v.begin(),v.end(),ids);});return c;}
const char* zd_note(const zd_model* m){return m->note.c_str();}
int zd_stats(zd_model* m,int64_t* o){
    std::fill_n(o,8,0);std::lock_guard<std::mutex> g(m->lock);o[0]=m->h.bytes;for(auto& s:m->idle){o[1]+=int64_t(s->ring.n+s->work.n);for(auto& a:s->arena)o[1]+=int64_t(a.raw.n);}
    o[2]=m->sets;o[3]=m->selections;o[4]=m->exact;o[5]=m->feed?int64_t(m->file.n+m->held.n+m->feed->bytes()):0;o[6]=m->spill?int64_t(m->spill->bytes()):0;o[7]=m->feed?m->least:0;return 0;
}
}
