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
constexpr int SEGMENT=512;                 // prompt rows in flight, less with a memory limit; bounds the workspace, cannot change a result
template<class Fn> int guard(Fn&& f)noexcept{
    try{f();return 0;}catch(const std::exception& e){report(e.what());}catch(...){report("unknown failure");}
    return 1;
}
}
void zd::report(const char* s)noexcept{try{message=s;}catch(...){}}
Arena::Arena(const Header& h){
    const size_t D=size_t(h.dim),K=size_t(std::max(h.dim,h.hidden)),P=size_t(h.positions+63)/32*32;size_t n=0;
    auto take=[&](size_t b){const size_t at=n;n+=(b+127)/64*64;return at;};
    const size_t o[]={take(R*std::max(K,P)),take(R*(std::max(D,P)+64)),take(CHUNKS*K),take(R*K),take(R*K),take(2*P*(HD+4)),take(2*K),take(std::max(2*CHUNKS*R,8*R*R)*4),take(2*K),
        take(R*std::max(size_t(CHUNKS),D)*4),take(HD*R*4),take(R*P*4),take(R*HD*4),take(16*(P+32)*4),take(K/2)};
    raw=Map(n);uint8_t* p=raw.p;auto b=[&](int i){return reinterpret_cast<int8_t*>(p+o[i]);};auto w=[&](int i){return reinterpret_cast<int32_t*>(p+o[i]);};auto f=[&](int i){return reinterpret_cast<float*>(p+o[i]);};
    codes=p+o[0];packed=p+o[1];pick=p+o[2];panel=b(3);second=b(4);open=b(5);rest=b(6);acc=w(7);xs=w(8);row=f(9);q=f(10);score=f(11);y=f(12);tmp=f(13);list=reinterpret_cast<uint16_t*>(p+o[14]);
}
Scratch::Scratch(const Header& h,int threads):pool(threads){for(int i=0;i<threads;i++)arena.emplace_back(h);}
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
// One pass over the layers for the rows in `line`. Every step is a loop over independent tasks for all threads, either over rows or
// over the panels of a matrix. A thread unpacks one panel, multiplies it with all rows and forgets it, so the memory of a pass
// does not grow with the size of a layer. One or two rows are multiplied without unpacking anything (direct).
struct Decoder{
    struct Line{zd_session* s;int pos;int64_t token;float* hidden;};struct Extent{F lo,hi;};
    zd_model& m;Scratch& z;const int D,M,H,G,group,width;
    std::vector<Line> line;std::vector<int> run;                    // the rows, and where rows of another session or of another cache panel begin
    std::vector<Range> range;std::vector<float> scale;std::vector<int32_t> shift;std::vector<Extent> part; // of the rows, part for every thread
    int n=0,total=0;bool direct=false;std::atomic<bool> broken{false};Row few[2]={};                 // rows; length of the prompt in the prompt domain, otherwise 0
    float *x=nullptr,*w=nullptr;uint8_t* codes=nullptr;             // [n][D]: residual stream. [n][..]: queries, keys and values, then what attention returns, then hidden units. Packed inputs of the next product
    Decoder(zd_model& model,Scratch& s):m(model),z(s),D(int(m.h.dim)),M(int(m.h.hidden)),H(int(m.h.heads)),G(int(m.h.kv)),group(H/G),width((H+2*G)*HD){}
    template<class Fn> void each(int count,Fn&& f){ // f(task, scratch). Small steps for one or two rows stay on this thread
        if(direct)for(int i=0;i<count;i++)f(i,z.arena[0]);else z.pool.run(count,[&](int i,int id){f(i,z.arena[size_t(id)]);});}
    template<class Fn> void rows(Fn&& f){each((n+R-1)/R,[&](int g,Arena& a){f(g*R,std::min(R,n-g*R),a);});} // f(first row, rows, scratch)
    // Quantises the inputs of the next product. make(first row, rows, scratch, ranges) returns the values and sets their ranges.
    // In the prompt domain all rows share one scale: the ranges come first, and the values are made a second time.
    template<class Fn> void encode(int k,int stride,Fn&& make){
        if(total){rows([&](int r,int c,Arena& a){make(r,c,a,&range[size_t(r)]);});Range u;for(auto& v:range){u.lo=std::min(u.lo,v.lo);u.hi=std::max(u.hi,v.hi);}std::fill(range.begin(),range.end(),u);}
        rows([&](int r,int c,Arena& a){
            Range own[R];const float* v=make(r,c,a,total?own:&range[size_t(r)]);
            for(int i=0;i<c;i++){
                const Quant q=quant(range[size_t(r+i)]);scale[size_t(r+i)]=q.scale;shift[size_t(r+i)]=direct?0:m.isa->bias-q.zero;
                uint8_t* o=a.codes+size_t(i)*size_t(k);zd::encode(v+size_t(i)*size_t(stride),o,size_t(k),q);if(!direct)continue;
                int8_t* rest=a.rest+size_t(i)*size_t(k);int32_t* sum=a.xs+size_t(i)*size_t(k/4);few[i]={reinterpret_cast<int8_t*>(o),rest,sum};const uint8x8_t zero=vdup_n_u8(uint8_t(q.zero));
                for(int j=0;j<k;j+=16){ // code - zero as a sum of two signed bytes
                    const uint8x16_t y=vld1q_u8(o+j);const int16x8_t e=vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(y),zero)),d=vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(y),zero));
                    const int8x8_t s=vqmovn_s16(e),t=vqmovn_s16(d);vst1q_s8(reinterpret_cast<int8_t*>(o+j),vcombine_s8(s,t));vst1q_s8(rest+j,vcombine_s8(vqmovn_s16(vsubw_s8(e,s)),vqmovn_s16(vsubw_s8(d,t))));
                    vst1q_s32(sum+j/4,vpaddlq_s16(vpaddq_s16(e,d)));}}
            if(!direct)m.isa->pack(a.codes,c,size_t(k),codes+size_t(r)*size_t(k));});
    }
    // f(panel, scratch, first row, rows) for all panels. Weights that are not in memory come in pieces, one after the other.
    template<class Fn> void product(Matrix& t,int step,Fn&& f){
        const auto some=[&](int first,int last){z.pool.run((last-first+step-1)/step,[&](int i,int id){
            Arena& a=z.arena[size_t(id)];for(int p=first+i*step,e=std::min(last,p+step);p<e;p++){if(!direct)a.unfold(t.t,p);for(int r=0;r<n;r+=CHUNKS)f(p,a,r,std::min(CHUNKS,n-r));}});};
        if(!m.feed){some(0,t.t.panels);return;}
        for(const Part& p:t.part){t.t.base=m.feed->take(p.piece);some(p.first,p.last);m.feed->drop(p.piece);}}
    // c rows from r on times panel p, in units of the scale of the row times low, or high for the upper half of the columns.
    void times(const Matrix& t,int p,Arena& a,int r,int c,float low,float high,float* out,int stride,bool add){
        if(direct)tree_dot(t.t,p,c,few,a.acc);else a.multiply(*m.isa,codes+size_t(r)*size_t(t.t.k),c,size_t(t.t.k));
        neon_floats(a.acc,c,t.columns(p,direct?nullptr:a.sum),&shift[size_t(r)],&scale[size_t(r)],low,high,out,size_t(stride),add);}
    void embed(int first,int c,float* out,Range* v){
        const F sc=vdupq_n_f32(m.h.scale);const float *n1=m.l[0].n1,*inv=m.at<float>(m.h.inv),*in=m.at<float>(m.h.input);alignas(16) int16_t e[8192];
        for(int r=0;r<c;r++){
            const int64_t id=line[size_t(first+r)].token,t=m.compact?m.where[id]:id;try{m.column(int(t),e);}catch(...){broken=true;return;}float *y=x+size_t(first+r)*size_t(D),*b=out+size_t(r)*size_t(D);
            if(m.compact){
                const F u=vdupq_n_f32(float(m.table.scale[t])*m.table.unit);for(int d=0;d<D;d+=4)vst1q_f32(y+d,vmulq_f32(vcvtq_f32_s32(vmovl_s16(vld1_s16(e+d))),vmulq_f32(vld1q_f32(in+d),u)));
                norm(y,m.l[0].h1,m.l[0].z1,b,1,D,m.h.eps,v+r);continue;}
            const F q=vdupq_n_f32(inv[t]);const int16x8_t off=vdupq_n_s16(int16_t(m.table.t.top));
            for(int d=0;d<D;d+=8){
                const int16x8_t i=vsubq_s16(vld1q_s16(e+d),off);const F f[2]={vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(i))),sc),vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(i)),sc)};
                for(int j=0;j<2;j++){vst1q_f32(y+d+4*j,f[j]);vst1q_f32(b+d+4*j,vmulq_f32(vld1q_f32(n1+d+4*j),vdivq_f32(f[j],q)));}
            }
            v[r]=span(b,D);
        }
    }
    void input(int l,bool second){ // of the first or second half of a layer
        const Layer& f=m.l[size_t(l)];
        encode(D,D,[&](int r,int c,Arena& a,Range* v){
            const float* i=x+size_t(r)*size_t(D);
            if(!l&&!second)embed(r,c,a.row,v);else if(m.compact)norm(i,second?f.h2:f.h1,second?f.z2:f.z1,a.row,c,D,m.h.eps,v);else norm<float>(i,second?f.n2:f.n1,nullptr,a.row,c,D,m.h.eps,v);
            return a.row;});}
    float* head(int r,int h)const{return w+size_t(r)*size_t(width)+h*HD;} // the query of head h of a row, later its result
    void remember(int l,int r,int e){ // turns queries and keys by their position and writes the cache rows. The rows share a session and a cache panel
        const Layer& f=m.l[size_t(l)];const float *ct=m.at<float>(m.h.cos),*st=m.at<float>(m.h.sin);const int half=m.compact?16:32,first=line[size_t(r)].pos%R;zd_session& s=*line[size_t(r)].s;float turn[R][2][32];const float *co[R],*si[R];
        for(int i=r;i<e;i++){
            const size_t pos=size_t(line[size_t(i)].pos);const int k=i-r;co[k]=ct+pos*32;si[k]=st+pos*32;
            if(m.compact){
                const float *c0=ct+pos%128*32,*s0=st+pos%128*32,*c1=ct+(128+pos/128)*32,*s1=st+(128+pos/128)*32;co[k]=turn[k][0];si[k]=turn[k][1]; // sum of two angles
                for(int d=0;d<32;d+=4){const F a0=vld1q_f32(c0+d),b0=vld1q_f32(s0+d),a1=vld1q_f32(c1+d),b1=vld1q_f32(s1+d);vst1q_f32(turn[k][0]+d,vsubq_f32(vmulq_f32(a0,a1),vmulq_f32(b0,b1)));vst1q_f32(turn[k][1]+d,vaddq_f32(vmulq_f32(b0,a1),vmulq_f32(a0,b1)));}}
            for(int j=0;j<H;j++)rope(head(i,j),head(i,j),co[k],si[k],half);
        }
        for(int j=0;j<G;j++){
            float t[HD];
            if(!m.compact){
                for(int i=r;i<e;i++){
                    const int pos=line[size_t(i)].pos;float* o=s.keys(l,j)+size_t(pos&~15)*HD+(pos&15);rope(head(i,H+j),t,co[i-r],si[i-r],half);for(int d=0;d<HD;d++)o[d*16]=t[d];
                    std::memcpy(s.values(l,j)+size_t(pos)*HD,head(i,H+G+j),HD*4);}
                continue;}
            const Slot& c=f.slot[size_t(j)];uint8_t* o=s.record(c,line[size_t(r)].pos/R);float16_t* sc=reinterpret_cast<float16_t*>(o);alignas(16) int8_t kb[R*HD],vb[R*HD];
            for(int i=0;i<e-r;i++){rope(head(r+i,H+j),t,co[i],si[i],half);sc[first+i]=bytes(t,c.k,kb+i*HD);sc[R+first+i]=bytes(head(r+i,H+G+j),c.v,vb+i*HD);}
            cache_write(c.k,o+Slot::scales,first,e-r,kb,false);cache_write(c.v,o+Slot::scales+c.k.bytes,first,e-r,vb,true);
        }
    }
    // Rows r..e of one session and the heads that share key/value head j. The results replace the queries.
    void attention(int l,int r,int e,int j,Arena& a){
        const zd_session& s=*line[size_t(r)].s;const float *key=s.keys(l,j),*val=s.values(l,j);
        const int c=e-r,panels=(line[size_t(e-1)].pos+32)/32*2;const size_t stride=size_t(panels)*16;const auto last=[&](int i){return line[size_t(r+i)].pos+1;};
        if(c<3&&!total){ // too few rows for the array: three queries share one pass over the keys and values instead
            for(int i=0;i<c;i++){
                const int t=last(i);int g=0;
                for(;g+3<=group;g+=3){float* q=head(r+i,j*group+g);neon_qk3(q,key,size_t(t+31)/32*2,a.score,stride);for(int u=0;u<3;u++)softmax(a.score+u*stride,t,t,ALPHA);neon_pv3(a.score,stride,val,size_t(t),q);}
                for(;g<group;g++){float* q=head(r+i,j*group+g);neon_qk1(q,key,size_t(t+31)/32*2,a.score);softmax(a.score,t,t,ALPHA);neon_pv1(a.score,val,size_t(t),q);}}
            return;}
        const Isa& u=c==1?*neon_isa():*m.isa;
        for(int h=j*group;h<(j+1)*group;h++){
            for(int i=0;i<c;i++){const float* q=head(r+i,h);for(int d=0;d<HD;d++)a.q[d*R+i]=q[d];}
            u.qk(a.q,c,key,size_t(panels),a.score,stride);
            for(int i=0;i<c;i+=16){
                const int k=std::min(16,c-i),longest=last(i+k-1);
                for(int v=i;v<i+k;v++){float* p=a.score+size_t(v)*stride;const int t=last(v);softmax(p,t,total?total:t,ALPHA);std::fill(p+t,p+longest,0.f);}
                u.pv(a.score+size_t(i)*stride,stride,k,val,size_t(longest),a.y+i*HD,a.tmp,total?CHUNK:WHOLE);}
            for(int i=0;i<c;i++)std::memcpy(head(r+i,h),a.y+i*HD,HD*4);
        }
    }
    // The same with the compressed cache. Scores and weighted sums are exact integers, so the path for few rows on the
    // core and the tiles of the matrix unit cannot differ. Queries and attention weights have 14 bits in two digits.
    // Decoded keys act as a weight matrix with one column per position, values as one with one input per position.
    void recall(int l,int r,int e,int j,Arena& a){
        const zd_session& s=*line[size_t(r)].s;const Slot& c=m.l[size_t(l)].slot[size_t(j)];int8_t* digit=reinterpret_cast<int8_t*>(a.codes);
        const int k=e-r,end=line[size_t(e-1)].pos+1,panels=(end+R-1)/R,len=(end+3)&~3;const size_t stride=size_t(panels)*R,half=stride*R,L=size_t(len);const auto last=[&](int i){return line[size_t(r+i)].pos+1;};
        const auto scales=[&](const uint8_t* o,int first,float* to){const float16_t* v=reinterpret_cast<const float16_t*>(o)+first;for(int i=0;i<R;i+=4)vst1q_f32(to+i,vcvt_f32_f16(vld1_f16(v+i)));};
        if(k<3&&!(m.flags&ZD_SCALAR)){ // 128 positions at a time, so the decoded cache does not leave the first level
            constexpr int C=4;alignas(64) int8_t open[C*R*HD],q[32*HD];alignas(16) uint8_t room[Slot::scales+16*128];alignas(16) int32_t sum[32*HD]={},y[32*HD];float qs[16],ks[C*R],*vs=a.tmp;const int Q=k*group;const auto at=[&](int h){return head(r+h/group,j*group+h%group);};
            for(int h=0;h<Q;h++)qs[h]=digits(at(h),q+h*HD,q+(Q+h)*HD);
            for(int p=0;p<panels;p+=C){
                const int u=std::min(C,panels-p);
                for(int i=0;i<u;i++){const uint8_t* o=s.open(c,p+i,0,Slot::scales+size_t(c.k.bytes),room);scales(o,0,ks+i*R);scales(o,R,vs+(p+i)*R);cache_read(c.k,o+Slot::scales,open+i*R*HD,{8*4*R,4*R,16});}
                neon_scores(q,2*Q,HD,HD,open,R*HD,size_t(u),a.acc,C*R);for(int h=0;h<Q;h++)rescale(a.acc+h*C*R,a.acc+(Q+h)*C*R,ks,a.score+size_t(h)*stride+p*R,u*R);}
            for(int h=0;h<Q;h++){float* v=a.score+size_t(h)*stride;const int t=last(h/group);softmax(v,t,t,qs[h]*.125f);qs[h]=digits(v,vs,t,len,digit+size_t(h)*L,digit+size_t(Q+h)*L);}
            for(int p=0;p<panels;p+=C){
                for(int i=0;i<std::min(C,panels-p);i++)cache_read(c.v,s.open(c,p+i,Slot::scales+size_t(c.k.bytes),size_t(c.v.bytes),room),open+i*R*R,{C*R*R,16,4*R});
                neon_scores(digit+p*R,2*Q,size_t(std::min(C*R,len-p*R)),L,open,C*R*R,2,y,HD);for(int i=0;i<2*Q*HD;i+=4)vst1q_s32(sum+i,vaddq_s32(vld1q_s32(sum+i),vld1q_s32(y+i)));}
            for(int h=0;h<Q;h++)merge(sum+h*HD,sum+(Q+h)*HD,qs[h],at(h),HD);
            return;}
        int8_t *key=a.open,*val=key+2*half;float *ks=reinterpret_cast<float*>(val+2*half),*vs=ks+stride;alignas(16) uint8_t room[Slot::scales+2*16*128];
        for(int p=0;p<panels;p++){const uint8_t* o=s.open(c,p,0,Slot::scales+size_t(c.k.bytes+c.v.bytes),room);scales(o,0,ks+p*R);scales(o,R,vs+p*R);cache_read(c.k,o+Slot::scales,key+size_t(p)*R*HD,{8*4*R,4*R,16});cache_read(c.v,o+Slot::scales+c.k.bytes,val+size_t(p)*R*R,{half,16,4*R});}
        for(int h=j*group;h<(j+1)*group;h++)for(int i=0;i<k;i+=R/2){
            const int u=std::min(R/2,k-i);float qs[R/2];
            for(int b=0;b<u;b++)qs[b]=digits(head(r+i+b,h),digit+2*b*HD,digit+(2*b+1)*HD);
            m.isa->pack(a.codes,2*u,HD,a.packed);
            for(int p=0;p<panels;p+=8){
                const int v=std::min(8,panels-p);m.isa->scores(a.packed,2*u,HD,key+size_t(p)*R*HD,size_t(v),a.acc);
                for(int g=0;g<v;g++)for(int b=0;b<u;b++)rescale(a.acc+(g*R+2*b)*R,a.acc+(g*R+2*b+1)*R,ks+(p+g)*R,a.score+size_t(b)*stride+(p+g)*R,R);}
            for(int b=0;b<u;b++){float* p=a.score+size_t(b)*stride;const int t=last(i+b);softmax(p,t,t,qs[b]*.125f);qs[b]=digits(p,vs,t,len,digit+size_t(2*b)*L,digit+size_t(2*b+1)*L);}
            m.isa->pack(a.codes,2*u,L,a.packed);
            for(int d=0;d<2;d++){m.isa->scores(a.packed,2*u,L,val+size_t(d)*half,1,a.acc);for(int b=0;b<u;b++)merge(a.acc+2*b*R,a.acc+(2*b+1)*R,qs[b],head(r+i+b,h)+d*R,R);}
        }
    }
    void count(){ // after a change of the rows
        n=int(line.size());direct=n<3&&!(m.flags&ZD_SCALAR);range.resize(size_t(n));scale.resize(size_t(n));shift.resize(size_t(n));part.resize(size_t(n)*z.arena.size());
        run.clear();for(int r=0;r<n;r++)if(!r||line[size_t(r)].s!=line[size_t(r-1)].s||line[size_t(r)].pos/R!=line[size_t(r-1)].pos/R)run.push_back(r);
        run.push_back(n);}
    void results(){ // nothing follows the last layer: only rows with a result go on after their cache rows
        size_t k=0;for(size_t r=0;r<line.size();r++)if(line[r].hidden){
            if(k<r){line[k]=line[r];std::memcpy(x+k*size_t(D),x+r*size_t(D),size_t(D)*4);std::memcpy(w+k*size_t(width),w+r*size_t(width),size_t(D)*4);}
            k++;}
        line.resize(k);count();}
    void pass(Spill* spill,const int32_t* cancel){
        const int L=int(m.h.layers),qp=H*HD/R,kp=G*HD/R;if(m.feed)m.feed->start(0);
        for(int l=0;l<L;l++){
            need(!(cancel&&__atomic_load_n(cancel,__ATOMIC_RELAXED)),"cancelled");need(l!=1||!m.fault.exchange(false,std::memory_order_relaxed),"interrupted");
            Layer& f=m.l[size_t(l)];
            input(l,false);need(!broken,"cannot read the weight file");
            product(f.m[0],1,[&](int p,Arena& a,int r,int c){const float s=m.compact?1.f:p<qp?f.q:p<qp+kp?f.k:f.v;times(f.m[0],p,a,r,c,s,s,head(r,0)+p*R,width,false);});
            if(spill)spill->acquire(l);
            each(int(run.size())-1,[&](int i,Arena&){remember(l,run[size_t(i)],run[size_t(i+1)]);});
            if(l+1==L&&!total)results();
            const int looks=(int(run.size())-1)*G; // the longest ones first
            z.pool.run(looks,[&](int i,int id){i=looks-1-i;const int r=run[size_t(i/G)],e=run[size_t(i/G+1)];Arena& a=z.arena[size_t(id)];if(m.compact)recall(l,r,e,i%G,a);else attention(l,r,e,i%G,a);});
            if(spill)spill->release(l);
            if(!n)return;
            encode(D,width,[&](int r,int c,Arena&,Range* v){
                for(int i=0;i<c;i++){float* b=head(r+i,0);if(m.compact)for(int d=0;d<D;d+=4)vst1q_f32(b+d,vsubq_f32(vmulq_f32(vld1q_f32(b+d),load(f.ao+d)),load(f.zo+d)));v[i]=span(b,D);}
                return head(r,0);});
            product(f.m[1],1,[&](int p,Arena& a,int r,int c){times(f.m[1],p,a,r,c,f.so,f.so,x+size_t(r)*size_t(D)+p*R,D,true);});
            input(l,true);
            std::fill(part.begin(),part.end(),Extent{vdupq_n_f32(0),vdupq_n_f32(0)});
            product(f.m[2],2,[&](int p,Arena& a,int r,int c){ // a panel holds 16 gate columns and the 16 matching up columns
                times(f.m[2],p,a,r,c,f.g,f.u,a.row,R,false);Extent* v=&part[size_t(&a-z.arena.data())*size_t(n)+size_t(r)];const float16_t* mean=f.zd?f.zd+p*16:nullptr;
                for(int i=0;i<c;i++){
                    const float* y=a.row+i*R;float* o=w+size_t(r+i)*size_t(M)+p*16;F lo=v[i].lo,hi=v[i].hi;
                    for(int g=0;g<16;g+=4){const F u=vld1q_f32(y+g);F t=vmulq_f32(vmulq_f32(u,sigmoid(u)),vld1q_f32(y+16+g));if(mean)t=vsubq_f32(t,load(mean+g));vst1q_f32(o+g,t);lo=vminq_f32(lo,t);hi=vmaxq_f32(hi,t);}
                    v[i]={lo,hi};}});
            encode(M,M,[&](int r,int c,Arena&,Range* v){
                for(int i=0;i<c;i++){Extent y=part[size_t(r+i)];for(size_t t=size_t(n+r+i);t<part.size();t+=size_t(n)){y.lo=vminq_f32(y.lo,part[t].lo);y.hi=vmaxq_f32(y.hi,part[t].hi);}v[i]={vminvq_f32(y.lo),vmaxvq_f32(y.hi)};}
                return w+size_t(r)*size_t(M);});
            product(f.m[3],1,[&](int p,Arena& a,int r,int c){times(f.m[3],p,a,r,c,f.d,f.d,x+size_t(r)*size_t(D)+p*R,D,true);});
        }
        for(int r=0;r<n;r++)if(float* o=line[size_t(r)].hidden){Range v;norm<float>(x+size_t(r)*size_t(D),m.at<float>(m.h.norm),nullptr,o,1,D,m.h.eps,&v);}
    }
    void go(const int32_t* cancel){ // for the rows in line. Rows of a session follow each other
        count();if(direct&&z.big){z.work=Map();for(auto& a:z.arena)a.raw.clear();} // single tokens need little memory
        z.big=!direct;const size_t N=size_t(n),own=N*size_t(D)*4,wide=N*size_t(std::max(width,M))*4,all=own+wide+(direct?0:(N+R-1)/R*R*size_t(std::max(D,M)));if(z.work.n<all)z.work=Map(all);
        x=reinterpret_cast<float*>(z.work.p);w=reinterpret_cast<float*>(z.work.p+own);codes=z.work.p+own+wide;
        Spill* spill=m.spill.get();if(!spill){pass(nullptr,cancel);return;}
        std::exception_ptr error;
        try{for(size_t r=0,e;r<line.size();r=e){for(e=r+1;e<line.size()&&line[e].s==line[r].s;)e++;spill->begin(line[r].s,line[r].pos,int(e-r));}spill->run();pass(spill,cancel);}catch(...){error=std::current_exception();}
        spill->end(!error);if(error)std::rethrow_exception(error);}
    void append(zd_session& s,const int64_t* ids,int count,float* hidden,const int32_t* cancel){
        for(int at=0,c;at<count;at+=c){ // ends with a panel of cache rows, except for the last one
            c=std::min(m.batch-(s.n+at)%R,count-at);line.clear();for(int i=at;i<at+c;i++)line.push_back({&s,s.n+i,ids[i],i==count-1?hidden:nullptr});go(cancel);}}
    void lanes(const zd_lane* v,int count){
        for(int i=0,k=0;i<count;i++){k=i&&v[i-1].session==v[i].session?k+1:0;line.push_back({v[i].session,v[i].session->n+k,v[i].token,v[i].hidden});}go(nullptr);}
    void prompt(zd_session& s,const int64_t* ids,int count,float* hidden,const int32_t* cancel){ // every activation tensor has one scale for the whole prompt
        total=count;for(int i=0;i<count;i++)line.push_back({&s,i,ids[i],i==count-1?hidden:nullptr});go(cancel);}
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
    // Pages that a pass touches at most, for conversations of up to 2048 tokens: scratch of the threads and rows of a prompt.
    const int64_t W=(h.heads+2*h.kv)*HD,K=std::max(h.dim,h.hidden),longest=std::min<int64_t>((h.positions+R-1)/R*R,2048),row=4*(h.dim+std::max(W,h.hidden))+K;
    batch=SEGMENT/4;least=threads*(R*(2*K+std::max<int64_t>(4*h.dim,1024))+longest*272+20*PAGE)+batch*row;
    const bool whole=!memory||memory>=2*(h.bytes+least);if(whole)batch=SEGMENT;const Piece rest{h.small,h.bytes};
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
        Matrix w;w.t.base=base;w.t.codes=codes.get();w.t.k=int(k);w.t.panels=int(n/R);w.t.top=offset;w.t.compact=compact;w.t.narrow=k<=1024;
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
    std::vector<Matrix*> all{&table};for(auto& y:l)for(auto& w:y.m){need(!compact||w.bias,DAMAGED);all.push_back(&w);}
    std::vector<Piece> piece;size_t most=0;
    for(size_t i=1;i<=all.size();i++){
        Matrix& w=*all[i%all.size()];const bool first=i==all.size();const int64_t from=first?HEAD:start(w.t,0),to=first?start(all[1]->t,0):i+1<all.size()?start(all[i+1]->t,0):h.small;
        for(int p=0,n=w.t.panels;p<n;){
            Piece c{p?start(w.t,p):from,to};int e=p+1;while(e<n&&(whole||room({c.from,start(w.t,e)})<=WIDTH))e++;
            if(e<n)c.to=start(w.t,e);
            need(c.from>=from&&c.from<=c.to&&c.to<=to,DAMAGED);w.part.push_back({p,e,int(piece.size())});piece.push_back(c);most=std::max(most,room(c));p=e;}}
    std::vector<bool> keep(piece.size());size_t kept=0;int slots=3;
    if(!whole){
        double sum=0,seen=0;for(auto& p:piece)sum+=double(room(p));
        least+=int64_t(file.n+most*size_t(slots))+(flags&ZD_DISK?talks*2*int64_t(size_t(longest/R)*widest+segment):0);if(memory<0)return;
        const int64_t more=batch*row+int64_t(most);if(memory-least>2*more){memory-=more;batch*=2;slots=4;} // more rows per pass and more reading ahead, if at least as much is left for weights
        const double share=std::max(0.,double(memory-least)/sum);
        for(size_t i=0;i<piece.size();i++){const size_t n=room(piece[i]);seen+=double(n);if(double(kept+n)<=share*seen){keep[i]=true;kept+=n;}} // evenly spread, so reading overlaps with computing
        if(kept)held=Map(kept);}
    Sha sha;std::memset(top+offsetof(Header,digest),0,sizeof h.digest);sha.add(top,HEAD);int64_t at=HEAD;Map one(whole?0:most);kept=0;
    for(Matrix* w:all)for(const Part& c:w->part){ // in the order of the file
        Piece& p=piece[size_t(c.piece)];const bool stays=keep[size_t(c.piece)];Tree t=w->t;t.base=base;need(p.from==at,DAMAGED);at=p.to;
        if(!whole){t.base=load(f.n,p,stays?held.p+kept:one.p);if(stays){p.base=t.base;kept+=room(p);}}
        sha.add(t.base+p.from,size_t(p.to-p.from));for(int i=c.first;i<c.last;i++)need(tree_check(t,i,p.from,p.to),DAMAGED);}
    sha.add(base+h.small,size_t(h.bytes-h.small));uint8_t digest[32];sha.end(digest);need(at==h.small&&!std::memcmp(digest,h.digest,32),"the weight file is damaged: its checksum does not match");
    if(!whole){feed.reset(new Feed(f.n,piece,slots));f.n=-1;} // the feed closes it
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
int64_t least_memory(const char* path,int threads,int flags,int talks){
    int64_t out=-1;guard([&]{zd_model m;m.threads=threads;m.flags=flags;m.talks=talks;m.isa=neon_isa();m.open(path,-1);out=m.least;});return out;}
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
        try{Lease z(s->m);Decoder d(*s->m,*z);if(domain==ZD_PROMPT&&n>1)d.prompt(*s,ids,n,hidden,cancel);else d.append(*s,ids,n,hidden,cancel);}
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
    return guard([&]{need(l>=-1&&l<m->h.layers&&i>=0&&i<4&&!m->feed,"invalid matrix, or a model with a memory limit");const Matrix& w=l<0?m->table:m->l[size_t(l)].m[i];const size_t n=size_t(w.t.k)*R;std::vector<int8_t> a(n),b(n);std::vector<uint16_t> list(size_t(w.t.k/4));alignas(16) int32_t sum[R];
        for(int p=0;p<w.t.panels;p++,o+=n){
            const int two=tree_unfold(w.t,p,a.data(),sum,list.data(),b.data());for(size_t j=0;j<n;j++)o[j]=a[j];
            for(size_t j=0;j<size_t(two)*128;j++){int16_t& v=o[size_t(list[j/128])*128+j%128];v=int16_t(v+128*b[j]);}}});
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
    std::fill_n(o,8,0);std::lock_guard<std::mutex> g(m->lock);o[0]=m->h.bytes;for(auto& s:m->idle){o[1]+=int64_t(s->work.n);for(auto& a:s->arena)o[1]+=int64_t(a.raw.n);}
    o[2]=m->sets;o[3]=m->selections;o[4]=m->exact;o[5]=m->feed?int64_t(m->file.n+m->held.n+m->feed->bytes()):0;o[6]=m->spill?int64_t(m->spill->bytes()):0;o[7]=m->feed?m->least:0;return 0;
}
}
