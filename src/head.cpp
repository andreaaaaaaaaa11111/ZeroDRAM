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
// Reference score of one token: 16 fused lanes in a fixed order. w: codes-128.
float score(const int8_t* w,const float* x,int n,float s,int zero){
    F a[4]={};const F z=vdupq_n_f32(float(zero)),sc=vdupq_n_f32(s);
    for(int i=0;i<n;i+=16){
        const uint8x16_t q=veorq_u8(vld1q_u8(reinterpret_cast<const uint8_t*>(w+i)),vdupq_n_u8(128));const uint16x8_t lo=vmovl_u8(vget_low_u8(q)),hi=vmovl_high_u8(q);
        const uint32x4_t u[4]={vmovl_u16(vget_low_u16(lo)),vmovl_high_u16(lo),vmovl_u16(vget_low_u16(hi)),vmovl_high_u16(hi)};
        for(int t=0;t<4;t++)a[t]=vfmaq_f32(a[t],vmulq_f32(vsubq_f32(vcvtq_f32_u32(u[t]),z),sc),vld1q_f32(x+i+4*t));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a[0],a[1]),vaddq_f32(a[2],a[3])));
}
struct Query{double unit;float e,ratio,base;int32_t sum[2];}; // bounds in units of table scale * first step
// x = step*q0 + step2*q1 + rest. Steps have 12 bits, so step*q and the remainders are exact in FP64. e bounds the error
// per unit of row norm. It includes the FP32 rounding of the reference score (kappa) and of the bounds themselves
// (at most seven operations, hence 2^-21).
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
struct Candidate{float upper;uint32_t id;};
struct Track{
    std::vector<Candidate> v;std::vector<float> low;size_t k;float bar=-std::numeric_limits<float>::infinity(); // low: min-heap of the k best lower bounds
    explicit Track(size_t n):k(n){v.reserve(1024);low.reserve(n+1);}
    void lower(float l){
        if(low.size()==k){if(l<=low.front())return;std::pop_heap(low.begin(),low.end(),std::greater<>());low.pop_back();}
        low.push_back(l);std::push_heap(low.begin(),low.end(),std::greater<>());if(low.size()==k)bar=low.front();}
    void trim(){size_t n=0;for(auto& c:v)if(!(c.upper<bar))v[n++]=c;v.resize(n);}
    // d, d2: integer scores of the two digits. shift, sum, factor remove the offsets of the array tier.
    void panel(const int32_t* d,const int32_t* d2,const int32_t* shift,const int32_t* sum,int32_t factor,const float* near,uint32_t id,const Query& q){
        float u[R],l[R];F best=vdupq_n_f32(-std::numeric_limits<float>::infinity());const F e=vdupq_n_f32(q.e),b=vdupq_n_f32(q.base);
        auto whole=[&](const int32_t* p,int g,int k){int32x4_t t=vaddq_s32(vld1q_s32(p+4*g),vdupq_n_s32(shift[k]));return vcvtq_f32_s32(factor?vmlaq_n_s32(t,vld1q_s32(sum+4*g),factor):t);};
        for(int g=0;g<8;g++){
            const F s=vfmaq_n_f32(whole(d,g,0),whole(d2,g,1),q.ratio),r=vld1q_f32(near+4*g),h=vaddq_f32(vfmaq_f32(s,r,e),b);best=vmaxq_f32(best,h);vst1q_f32(u+4*g,h);vst1q_f32(l+4*g,vsubq_f32(vfmsq_f32(s,r,e),b));}
        if(vmaxvq_f32(best)<bar)return;
        for(int i=0;i<R;i++)if(!(u[i]<bar)){v.push_back({u[i],id+uint32_t(i)});lower(l[i]);}
        if(v.size()>8192)trim();
    }
};
}
extern "C" int zd_select(zd_model* m,const float* x,int rows,int k,uint32_t* ids,float* scores){
    try{
        const auto& h=m->h;const int D=int(h.dim),top=m->table.top;need(x&&ids&&scores&&rows>0&&rows<=256&&k>0&&k<=1024&&k<=h.vocab,"invalid selection");need(strict_environment(),"unexpected floating point mode");
        Lease z(m);const float* near=m->at<float>(h.tnorm);const Matrix& w=m->table;const int T=z->pool.size();
        for(int at=0;at<rows;at+=R/2){
            const int c=std::min(R/2,rows-at);std::vector<Query> q(static_cast<size_t>(c));Arena& a0=z->arena[0];int8_t* s=reinterpret_cast<int8_t*>(a0.codes);
            for(int r=0;r<c;r++){q[size_t(r)]=split(x+size_t(at+r)*D,D,h.scale,s+size_t(r)*D,s+size_t(c+r)*D);}
            // One digit leaves up to thousands of candidates when a few coordinates are large. Two leave one or two, and
            // the second one shares the decoding of the table with the first.
            const int n=2*c,parts=c<2?std::min(T,2):T;const bool tree=c==1&&!(m->flags&ZD_SCALAR);
            if(tree)for(int r=0;r<n;r++)for(int i=0;i<D;i+=16)vst1q_s32(a0.xs+r*(D/4)+i/4,vpaddlq_s16(vpaddlq_s8(vld1q_s8(s+size_t(r)*D+i))));
            else{for(int i=0;i<n*D;i+=16)vst1q_u8(a0.codes+i,veorq_u8(vld1q_u8(a0.codes+i),vdupq_n_u8(128)));m->isa->pack(a0.codes,n,size_t(D),a0.packed);}
            std::vector<Track> t(size_t(parts*c),Track(size_t(k)));
            z->pool.run(parts,[&](int part,int id){
                Arena& a=z->arena[size_t(id)];Track* mine=&t[size_t(part*c)];
                // The array multiplies codes+128 with entries that carry the offset top. shift and factor remove both.
                const int32_t factor=tree?0:m->isa->bias-128,off=tree?0:top;const int e=w.panels*(part+1)/parts;
                for(int p=w.panels*part/parts,u;p<e;p+=u){
                    u=tree?1:std::min(4,e-p);
                    if(tree)tree_dot2(m->file.p,w.dir[p],s,s+D,a0.xs,a0.xs+D/4,top,a.acc);
                    else{for(int j=0;j<u;j++)tree_unfold(m->file.p,w.dir[p+j],top,a.fold+size_t(j)*R*size_t(D));m->isa->tiles(a0.packed,n,size_t(D),a.fold,size_t(u),a.acc);}
                    for(int j=0;j<u;j++)for(int r=0;r<c;r++){
                        const Query& y=q[size_t(r)];const int32_t shift[]={factor*off*D-off*y.sum[0],factor*off*D-off*y.sum[1]},*d=a.acc+j*R*R;
                        mine[r].panel(d+r*R,d+(c+r)*R,shift,w.sum+(p+j)*R,factor,near+(p+j)*R,uint32_t((p+j)*R),y);}
                }});
            alignas(16) int8_t row[8192];int64_t exact=0;
            for(int r=0;r<c;r++){
                Track all{size_t(k)};for(int p=0;p<parts;p++){Track& o=t[size_t(p*c+r)];for(float l:o.low)all.lower(l);all.v.insert(all.v.end(),o.v.begin(),o.v.end());}
                all.trim();std::sort(all.v.begin(),all.v.end(),[](auto& a,auto& b){return a.upper>b.upper;});
                uint32_t* id=ids+size_t(at+r)*k;float* best=scores+size_t(at+r)*k;int got=0;const float* v=x+size_t(at+r)*D;
                for(const auto& o:all.v){
                    const double u=double(o.upper)*q[size_t(r)].unit;if(got==k&&u+std::fabs(u)*0x1p-50<double(best[k-1]))break;
                    tree_row(m->file.p,w.dir[o.id/R],int(o.id%R),top,row);const float f=score(row,v,D,h.scale,h.zero);exact++;
                    int i=got<k?got++:f>best[k-1]||(f==best[k-1]&&o.id<id[k-1])?k-1:-1;if(i<0)continue;
                    for(;i&&(f>best[i-1]||(f==best[i-1]&&o.id<id[i-1]));i--){best[i]=best[i-1];id[i]=id[i-1];}
                    best[i]=f;id[i]=o.id;
                }
            }
            m->selections+=c;m->exact+=exact;
        }
        return 0;
    }catch(const std::exception& e){zd::report(e.what());return 1;}
}
extern "C" int zd_scores(zd_model* m,const float* x,float* out){
    const int D=int(m->h.dim);alignas(16) int8_t row[8192];
    for(int64_t t=0;t<m->h.vocab;t++){tree_row(m->file.p,m->table.dir[t/R],int(t%R),m->table.top,row);out[t]=score(row,x,D,m->h.scale,m->h.zero);}
    return 0;
}
