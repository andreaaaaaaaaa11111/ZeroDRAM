// FP32 operators. Constants and evaluation order follow the arm64 kernels of ONNX Runtime 1.22 (see NOTICE), so the
// prompt domain reproduces that runtime bit for bit.
#pragma once
#include "kernels.hpp"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <limits>
namespace zd {
using F=float32x4_t;
struct Range{float lo=0,hi=0;};
struct Quant{float scale=1;int zero=0;};
// DynamicQuantizeLinear, uint8. Zero belongs to the range.
inline Quant quant(Range r){
    const float s=r.hi==r.lo?1.f:(r.hi-r.lo)/255.f;
    return {s,int(std::nearbyintf(std::max(0.f,std::min(255.f,0.f-r.lo/s))))};
}
inline void encode(const float* x,uint8_t* y,size_t n,Quant q){
    const F s=vdupq_n_f32(q.scale),lo=vdupq_n_f32(float(-q.zero)),hi=vdupq_n_f32(float(255-q.zero));const int32x4_t z=vdupq_n_s32(q.zero);
    auto f=[&](const float* p){return vaddq_s32(vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vdivq_f32(vld1q_f32(p),s),lo),hi)),z);};
    for(size_t i=0;i<n;i+=16)
        vst1q_u8(y+i,vcombine_u8(vqmovn_u16(vcombine_u16(vqmovun_s32(f(x+i)),vqmovun_s32(f(x+i+4)))),
                                 vqmovn_u16(vcombine_u16(vqmovun_s32(f(x+i+8)),vqmovun_s32(f(x+i+12))))));
}
inline F sigmoid(F v){
    v=vmaxq_f32(vminq_f32(v,vdupq_n_f32(18)),vdupq_n_f32(-18));const F s=vmulq_f32(v,v);
    F p=vfmaq_f32(vdupq_n_f32(1.15627324459942e-07f),vdupq_n_f32(4.37031012579801e-11f),s);
    p=vfmaq_f32(vdupq_n_f32(6.08574864600143e-05f),p,s);p=vfmaq_f32(vdupq_n_f32(8.51377133304701e-03f),p,s);
    p=vfmaq_f32(vdupq_n_f32(2.48287947061529e-01f),p,s);p=vmulq_f32(p,v);
    F q=vfmaq_f32(vdupq_n_f32(5.76102136993427e-09f),vdupq_n_f32(6.10247389755681e-13f),s);
    q=vfmaq_f32(vdupq_n_f32(6.29106785017040e-06f),q,s);q=vfmaq_f32(vdupq_n_f32(1.70198817374094e-03f),q,s);
    q=vfmaq_f32(vdupq_n_f32(1.16817656904453e-01f),q,s);q=vfmaq_f32(vdupq_n_f32(9.93151921023180e-01f),q,s);
    return vaddq_f32(vdivq_f32(p,q),vdupq_n_f32(0.5f)); // the reference has no final clamp
}
inline F expo(F v){ // argument already shifted by the row maximum
    v=vmaxq_f32(v,vdupq_n_f32(-88.3762626647949f));
    const F r=vdupq_n_f32(12582912.f),b=vfmaq_f32(r,v,vdupq_n_f32(1.44269504088896341f)),m=vsubq_f32(b,r);
    v=vfmaq_f32(v,m,vdupq_n_f32(-6.93145752e-1f));v=vfmaq_f32(v,m,vdupq_n_f32(-1.42860677e-6f));
    const int32x4_t e=vaddq_s32(vshlq_n_s32(vreinterpretq_s32_f32(b),23),vdupq_n_s32(0x3F800000));
    F p=vfmaq_f32(vdupq_n_f32(0x1.125edcp-7f),vdupq_n_f32(0x1.694000p-10f),v);
    p=vfmaq_f32(vdupq_n_f32(0x1.555b5ap-5f),p,v);p=vfmaq_f32(vdupq_n_f32(0x1.555450p-3f),p,v);p=vfmaq_f32(vdupq_n_f32(0x1.fffff6p-2f),p,v);
    p=vfmaq_f32(vdupq_n_f32(1),p,v);p=vfmaq_f32(vdupq_n_f32(1),p,v);
    return vmulq_f32(p,vreinterpretq_f32_s32(e));
}
// Causal softmax of one row, in place: n active columns, total = width of the reference reduction. Masked scores have
// weight exactly zero, so they are never computed. Lanes are summed in the reference order; only latency is hidden.
inline void softmax(float* x,int n,int total,float alpha){
    const F a=vdupq_n_f32(alpha),low=vdupq_n_f32(-std::numeric_limits<float>::infinity());const int pad=(n+3)&~3,body=std::min(pad,total&~3);
    for(int i=n;i<pad;i++)x[i]=-std::numeric_limits<float>::infinity();
    // max(alpha*x) = alpha*max(x) for positive alpha, because rounding is monotonic. The first pass only reads.
    F u[8];for(F& v:u)v=low;
    int i=0;for(;i+32<=pad;i+=32)for(int j=0;j<8;j++)u[j]=vmaxq_f32(u[j],vld1q_f32(x+i+4*j));
    for(;i<pad;i+=4)u[0]=vmaxq_f32(u[0],vld1q_f32(x+i));
    for(int j=4;j;j>>=1)for(int k=0;k<j;k++)u[k]=vmaxq_f32(u[k],u[k+j]);
    const F shift=vnegq_f32(vmulq_f32(vdupq_n_f32(vmaxvq_f32(u[0])),a));F s=vdupq_n_f32(0);
    for(i=0;i+16<=body;i+=16){
        F v[4];
#pragma clang loop unroll(full)
        for(int j=0;j<4;j++)v[j]=expo(vaddq_f32(vmulq_f32(vld1q_f32(x+i+4*j),a),shift));
#pragma clang loop unroll(full)
        for(int j=0;j<4;j++){vst1q_f32(x+i+4*j,v[j]);s=vaddq_f32(s,v[j]);}
    }
    for(;i+4<=body;i+=4){const F v=expo(vaddq_f32(vmulq_f32(vld1q_f32(x+i),a),shift));vst1q_f32(x+i,v);s=vaddq_f32(s,v);}
    float sum=vaddvq_f32(s);
    if(i<pad){float t[4];vst1q_f32(t,expo(vaddq_f32(vmulq_f32(vld1q_f32(x+i),a),shift)));for(int j=0;i+j<n;j++){sum+=t[j];x[i+j]=t[j];}}
    const F k=vdupq_n_f32(1.f/sum);
    for(i=0;i+32<=pad;i+=32)for(int j=0;j<8;j++)vst1q_f32(x+i+4*j,vmulq_f32(vld1q_f32(x+i+4*j),k));
    for(;i<pad;i+=4)vst1q_f32(x+i,vmulq_f32(vld1q_f32(x+i),k));
    for(i=n;i<pad;i++)x[i]=0;
}
// y = x/rms(x)*w. Every row keeps the strictly sequential fused sum of the reference; rows are transposed so that
// independent chains fill the pipelines. range[r] is the range of row r.
inline void norm(const float* x,const float* w,float* y,int rows,int d,float eps,Range* range){
    for(int r=0;r<rows;r+=16){
        const int c=std::min(16,rows-r),v=(c+3)/4;F s[4];for(F& u:s)u=vdupq_n_f32(0);
        for(int j=0;j<d;j+=4)for(int g=0;g<v;g++){
            F a[4];for(int i=0;i<4;i++)a[i]=vld1q_f32(x+size_t(r+std::min(c-1,4*g+i))*d+j);
            const float32x4x2_t t0=vtrnq_f32(a[0],a[1]),t1=vtrnq_f32(a[2],a[3]);
            const F b0=vcombine_f32(vget_low_f32(t0.val[0]),vget_low_f32(t1.val[0])),b1=vcombine_f32(vget_low_f32(t0.val[1]),vget_low_f32(t1.val[1]));
            const F b2=vcombine_f32(vget_high_f32(t0.val[0]),vget_high_f32(t1.val[0])),b3=vcombine_f32(vget_high_f32(t0.val[1]),vget_high_f32(t1.val[1]));
            s[g]=vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(s[g],b0,b0),b1,b1),b2,b2),b3,b3);
        }
        float rms[16];for(int g=0;g<v;g++)vst1q_f32(rms+4*g,vsqrtq_f32(vaddq_f32(vdivq_f32(s[g],vdupq_n_f32(float(d))),vdupq_n_f32(eps))));
        for(int i=0;i<c;i++){
            const F q=vdupq_n_f32(rms[i]);const float* a=x+size_t(r+i)*d;float* o=y+size_t(r+i)*d;F lo[2]={vdupq_n_f32(0),vdupq_n_f32(0)},hi[2]={lo[0],lo[0]};
            for(int j=0;j<d;j+=8)for(int k=0;k<2;k++){const F t=vmulq_f32(vdivq_f32(vld1q_f32(a+j+4*k),q),vld1q_f32(w+j+4*k));vst1q_f32(o+j+4*k,t);lo[k]=vminq_f32(lo[k],t);hi[k]=vmaxq_f32(hi[k],t);}
            range[r+i]={vminvq_f32(vminq_f32(lo[0],lo[1])),vmaxvq_f32(vmaxq_f32(hi[0],hi[1]))};
        }
    }
}
inline Range span(const float* p,int n){ // zero always belongs to the range
    F lo[4],hi[4];for(int j=0;j<4;j++)lo[j]=hi[j]=vdupq_n_f32(0);
    for(int i=0;i<n;i+=16)for(int j=0;j<4;j++){const F v=vld1q_f32(p+i+4*j);lo[j]=vminq_f32(lo[j],v);hi[j]=vmaxq_f32(hi[j],v);}
    return {vminvq_f32(vminq_f32(vminq_f32(lo[0],lo[1]),vminq_f32(lo[2],lo[3]))),vmaxvq_f32(vmaxq_f32(vmaxq_f32(hi[0],hi[1]),vmaxq_f32(hi[2],hi[3])))};
}
inline void rope(const float* in,float* o,const float* c,const float* s){
    for(int d=0;d<32;d+=4){
        const F u=vld1q_f32(in+d),v=vld1q_f32(in+32+d),k=vld1q_f32(c+d),j=vld1q_f32(s+d);
        vst1q_f32(o+d,vaddq_f32(vmulq_f32(u,k),vmulq_f32(vnegq_f32(v),j)));
        vst1q_f32(o+32+d,vaddq_f32(vmulq_f32(v,k),vmulq_f32(u,j)));
    }
}
}
