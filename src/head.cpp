// Certified token selection. One integer pass over the token table bounds every score; only rows whose upper bound
// reaches the k-th best lower bound are evaluated in FP32. The result equals a full evaluation. Proof: docs/selection.md
#include "model.hpp"
#include <cfenv>
#if defined(__FAST_MATH__)
#error "Certified selection needs strict floating point semantics"
#endif
using namespace zd;
namespace {
constexpr double TINY=1e-24; // covers every underflow of the FP32 evaluation
bool strict_environment(){uint64_t v;__asm__ volatile("mrs %0, fpcr":"=r"(v));return std::fegetround()==FE_TONEAREST&&!(v&((3ull<<22)|(1ull<<24)|3ull));}
float up(double v){const float f=float(v);return double(f)<v?std::nextafter(f,std::numeric_limits<float>::infinity()):f;}
// Reference score of one token: 16 fused lanes in a fixed order, then the scale c of the token. Values are (w+off)*s.
float score(const int16_t* w,const float* x,int n,float s,int off,float c){
    F a[4]={};const int32x4_t z=vdupq_n_s32(off);
    for(int i=0;i<n;i+=16)for(int t=0;t<4;t++)a[t]=vfmaq_f32(a[t],vmulq_n_f32(vcvtq_f32_s32(vaddq_s32(vmovl_s16(vld1_s16(w+i+4*t)),z)),s),vld1q_f32(x+i+4*t));
    return vaddvq_f32(vaddq_f32(vaddq_f32(a[0],a[1]),vaddq_f32(a[2],a[3])))*c;
}
struct Query{double unit;float e,ratio,base;int32_t sum[2];}; // bounds in units of table scale * first step
// x = step*q0 + step2*q1 + rest. Steps have 12 bits, so step*q and the remainders are exact in FP64. e bounds the error
// per unit of row norm. It includes the FP32 rounding of the reference score (kappa) and of the bounds themselves
// (at most seven operations, hence 2^-21, the scale of the token included).
Query split(const float* x,int n,float scale,int8_t* q0,int8_t* q1){
    constexpr double up30=1+0x1p-30;double v[8192],norm=0,left[3],step[2];Query o{};
    for(int i=0;i<n;i++){need(std::isfinite(x[i])&&std::fabs(x[i])<1e30f,"state out of range");v[i]=x[i];norm+=v[i]*v[i];}
    left[0]=norm=std::sqrt(norm)*up30;
    for(int k=0;k<2;k++){
        double peak=0,rest=0;int e=0;int8_t* q=k?q1:q0;for(int i=0;i<n;i++)peak=std::max(peak,std::fabs(v[i]));
        const double f=std::frexp(std::max(peak,1e-30)/127.,&e),s=step[k]=std::ldexp(std::ceil(f*4096.),e-12);
        for(int i=0;i<n;i++){const double d=std::clamp(std::round(v[i]/s),-127.,127.);q[i]=int8_t(d);o.sum[k]+=int32_t(d);v[i]-=s*d;rest+=v[i]*v[i];}
        left[k+1]=std::sqrt(rest)*up30;
    }
    const double kappa=2.*(n/16.+12.)*0x1p-24*(norm+left[1]),inner=(norm+left[1]+left[2])/step[0]*0x1p-21;
    o.unit=double(scale)*step[0];o.e=up(((left[2]+kappa)/step[0]*(1+0x1p-20)+inner)*up30);o.ratio=float(step[1]/step[0]);o.base=up(TINY/o.unit*up30);return o;
}
struct Candidate{float upper,score;uint32_t id;};
struct Track{
    std::vector<Candidate> v;std::vector<float> low;size_t k;float bar=-std::numeric_limits<float>::infinity(); // low: min-heap of the k best lower bounds
    explicit Track(size_t n):k(n){v.reserve(1024);low.reserve(n+1);}
    void lower(float l){
        if(low.size()==k){if(l<=low.front())return;std::pop_heap(low.begin(),low.end(),std::greater<>());low.pop_back();}
        low.push_back(l);std::push_heap(low.begin(),low.end(),std::greater<>());if(low.size()==k)bar=low.front();}
    void trim(){size_t n=0;for(auto& c:v)if(!(c.upper<bar))v[n++]=c;v.resize(n);}
    // d, d2: integer scores of the two digits. shift, sum, factor remove the offsets of the array tier.
    void panel(const int32_t* d,const int32_t* d2,const int32_t* shift,const int32_t* sum,int32_t factor,const float* near,const float* scale,uint32_t id,const Query& q){
        float u[R],l[R],mid[R];F best=vdupq_n_f32(-std::numeric_limits<float>::infinity());const F e=vdupq_n_f32(q.e),b=vdupq_n_f32(q.base);
        auto whole=[&](const int32_t* p,int g,int k){int32x4_t t=vaddq_s32(vld1q_s32(p+4*g),vdupq_n_s32(shift[k]));return vcvtq_f32_s32(factor?vmlaq_n_s32(t,vld1q_s32(sum+4*g),factor):t);};
        for(int g=0;g<8;g++){
            const F s=vfmaq_n_f32(whole(d,g,0),whole(d2,g,1),q.ratio),r=vld1q_f32(near+4*g),c=scale?vld1q_f32(scale+4*g):vdupq_n_f32(1);
            const F h=vmulq_f32(vaddq_f32(vfmaq_f32(s,r,e),b),c);best=vmaxq_f32(best,h);vst1q_f32(u+4*g,h);vst1q_f32(mid+4*g,vmulq_f32(s,c));vst1q_f32(l+4*g,vmulq_f32(vsubq_f32(vfmsq_f32(s,r,e),b),c));}
        if(vmaxvq_f32(best)<bar)return;
        for(int i=0;i<R;i++)if(!(u[i]<bar)){v.push_back({u[i],mid[i],id+uint32_t(i)});lower(l[i]);}
        if(v.size()>8192)trim();
    }
};
}
float zd_model::score(const int16_t* row,const float* x,int spot)const{return compact? ::score(row,x,int(h.dim),1.f,0,float(table.scale[spot])*table.unit): ::score(row,x,int(h.dim),h.scale,128-h.zero,1.f);}
extern "C" int zd_select(zd_model* m,const float* x,int rows,int k,int strict,uint32_t* ids,float* scores){
    try{
        const auto& h=m->h;const int D=int(h.dim),V=int(h.vocab),top=m->table.t.top;need(x&&ids&&scores&&rows>0&&rows<=256&&k>0&&k<=1024&&k<=V,"invalid selection");need(strict_environment(),"unexpected floating point mode");
        Lease z(m);const Matrix& w=m->table;const int T=z->pool.size(),X=w.extra();
        for(int at=0;at<rows;at+=R/2){
            const int c=std::min(R/2,rows-at);std::vector<Query> q(static_cast<size_t>(c));Arena& a0=z->arena[0];int8_t* s=reinterpret_cast<int8_t*>(a0.codes);
            for(int r=0;r<c;r++){q[size_t(r)]=split(x+size_t(at+r)*D,D,m->compact?1.f:h.scale,s+size_t(r)*D,s+size_t(c+r)*D);}
            // One digit leaves up to thousands of candidates when a few coordinates are large. Two leave one or two, and
            // the second one shares the decoding of the table with the first.
            const int n=2*c,parts=c<2?std::max(T,std::min(4*T,w.t.panels)):T;const bool tree=c==1&&!(m->flags&ZD_SCALAR);
            if(tree)std::fill_n(a0.rest,D,int8_t(0));
            if(tree)for(int r=0;r<n;r++)for(int i=0;i<D;i+=16)vst1q_s32(a0.xs+r*(D/4)+i/4,vpaddlq_s16(vpaddlq_s8(vld1q_s8(s+size_t(r)*D+i))));
            else{for(int i=0;i<n*D;i+=16)vst1q_u8(a0.codes+i,veorq_u8(vld1q_u8(a0.codes+i),vdupq_n_u8(128)));m->isa->pack(a0.codes,n,size_t(D),a0.packed);
                if(X){for(int r=0;r<n;r++)for(int i=0;i<X;i+=4)std::memcpy(a0.codes2+r*X+i,a0.codes+r*D+4*w.wide[size_t(i/4)],4);m->isa->pack(a0.codes2,n,size_t(X),a0.packed2);}}
            std::vector<Track> t(size_t(parts*c),Track(size_t(k)));
            if(m->feed)m->feed->start(w.part[0].piece);
            for(const Part& area:w.part){
            if(m->feed)m->table.t.base=m->feed->take(area.piece);
            z->pool.run(parts,[&](int part,int id){
                Arena& a=z->arena[size_t(id)];Track* mine=&t[size_t(part*c)];alignas(64) int32_t sums[4*R];
                // The array multiplies codes+128 with entries that carry the offset top, as their sums do. shift and factor remove both.
                const int32_t factor=tree?0:m->isa->bias-128,off=tree?0:top;const int count=area.last-area.first,e=area.first+count*(part+1)/parts;
                for(int p=area.first+count*part/parts,u;p<e;p+=u){
                    u=tree?1:std::min(4,e-p);
                    if(tree){const Row x2[]={{s,a0.rest,a0.xs},{s+D,a0.rest,a0.xs+D/4}};tree_dot(w.t,p,2,x2,a.acc);}
                    else{
                        for(int j=0;j<u;j++)tree_unfold(w.t,p+j,a.fold+size_t(j)*R*size_t(D),sums+j*R);
                        m->isa->tiles(a0.packed,n,size_t(D),a.fold,size_t(u),a.acc);
                        for(int j=0;X&&j<u;j++)if(w.rank[size_t(p+j)]>=0){
                            int8_t* f=a.fold+size_t(4)*R*size_t(D);int32_t *o=a.acc+j*R*R,*b=a.acc+4*R*R;tree_second(w.t,p+j,w.slot.data(),X/4,f);
                            m->isa->tiles(a0.packed2,n,size_t(X),f,1,b);for(int i=0;i<n*R;i+=4)vst1q_s32(o+i,vmlaq_n_s32(vld1q_s32(o+i),vld1q_s32(b+i),128));}
                    }
                    for(int j=0;j<u;j++){
                        const int64_t v=(p+j)*R;alignas(16) float fine[R],scale[R];const float* near=fine;
                        if(m->compact)for(int i=0;i<R;i+=4){vst1q_f32(fine+i,load(m->at<float16_t>(h.tnorm)+v+i));vst1q_f32(scale+i,vmulq_n_f32(load(w.scale+v+i),w.unit));}else near=m->at<float>(h.tnorm)+v;
                        for(int r=0;r<c;r++){
                        const Query& y=q[size_t(r)];const int32_t shift[]={-off*y.sum[0],-off*y.sum[1]},*d=a.acc+j*R*R;
                        mine[r].panel(d+r*R,d+(c+r)*R,shift,sums+j*R,factor,near,m->compact?scale:nullptr,uint32_t(v),y);}}
                }});
            if(m->feed)m->feed->drop(area.piece);}
            alignas(16) int16_t row[8192];int64_t exact=0;
            for(int r=0;r<c;r++){
                Track all{size_t(k)};for(int p=0;p<parts;p++){Track& o=t[size_t(p*c+r)];for(float l:o.low)all.lower(l);all.v.insert(all.v.end(),o.v.begin(),o.v.end());}
                all.trim();
                if(!strict){
                    for(auto& o:all.v)if(m->compact)o.id=m->order[o.id];
                    std::partial_sort(all.v.begin(),all.v.begin()+k,all.v.end(),[](auto& a,auto& b){return a.score!=b.score?a.score>b.score:a.id<b.id;});
                    for(int i=0;i<k;i++){ids[size_t(at+r)*k+i]=all.v[size_t(i)].id;scores[size_t(at+r)*k+i]=float(double(all.v[size_t(i)].score)*q[size_t(r)].unit);}
                    continue;}
                std::sort(all.v.begin(),all.v.end(),[](auto& a,auto& b){return a.upper>b.upper;});
                uint32_t* id=ids+size_t(at+r)*k;float* best=scores+size_t(at+r)*k;int got=0;const float* v=x+size_t(at+r)*D;
                for(const auto& o:all.v){
                    const double u=double(o.upper)*q[size_t(r)].unit;if(got==k&&u+std::fabs(u)*0x1p-50<double(best[k-1]))break;
                    m->column(int(o.id),row);const float f=m->score(row,v,int(o.id));exact++;const uint32_t token=m->compact?m->order[o.id]:o.id;
                    int i=got<k?got++:f>best[k-1]||(f==best[k-1]&&token<id[k-1])?k-1:-1;if(i<0)continue;
                    for(;i&&(f>best[i-1]||(f==best[i-1]&&token<id[i-1]));i--){best[i]=best[i-1];id[i]=id[i-1];}
                    best[i]=f;id[i]=token;
                }
            }
            m->selections+=c;m->exact+=exact;
        }
        return 0;
    }catch(const std::exception& e){zd::report(e.what());return 1;}
}
extern "C" int zd_scores(zd_model* m,const float* x,float* out){
    alignas(16) int16_t row[8192];if(m->feed){zd::report("all scores need a model without a memory limit");return 1;}
    for(int t=0;t<m->h.vocab;t++){m->column(t,row);out[m->compact?m->order[t]:uint32_t(t)]=m->score(row,x,t);}
    return 0;
}
