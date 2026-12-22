// NEON tier (Armv8.2 dot product) and the scalar integer reference.
#include "kernels.hpp"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
namespace zd {
namespace {
// A b-bit block is b vectors: vector i keeps lane i in its low bits, the spare high bits hold the other lanes.
// Integer addition commutes, so visiting the blocks by width instead of by position is exact. Lanes hold unsigned
// values; the constant between them and the weights leaves through one product per width.
template<int B> inline void unpack(const uint8_t* p,uint8x16_t* o){
    uint8x16_t v[B];for(int i=0;i<B;i++)v[i]=vld1q_u8(p+16*i);
    const uint8x16_t m=vdupq_n_u8(uint8_t((1<<B)-1));
    if constexpr(B==8){for(int i=0;i<8;i++)o[i]=v[i];}
    else if constexpr(B==1){
        o[0]=vandq_u8(v[0],m);o[1]=vandq_u8(vshrq_n_u8(v[0],1),m);o[2]=vandq_u8(vshrq_n_u8(v[0],2),m);o[3]=vandq_u8(vshrq_n_u8(v[0],3),m);
        o[4]=vandq_u8(vshrq_n_u8(v[0],4),m);o[5]=vandq_u8(vshrq_n_u8(v[0],5),m);o[6]=vandq_u8(vshrq_n_u8(v[0],6),m);o[7]=vshrq_n_u8(v[0],7);
    }else{ // The spare lanes are split most significant part first. Each SRI inserts the next part, one final shift aligns.
        for(int i=0;i<B;i++)o[i]=vandq_u8(v[i],m);
        if constexpr(B==7)o[7]=vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(v[0],v[1],1),v[2],2),v[3],3),v[4],4),v[5],5),v[6],6),1);
        else if constexpr(B==6)for(int k=0;k<2;k++)o[6+k]=vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(v[3*k],v[3*k+1],2),v[3*k+2],4),2);
        else if constexpr(B==5){
            o[5]=vshrq_n_u8(vsriq_n_u8(v[0],v[1],3),3);o[6]=vshrq_n_u8(vsriq_n_u8(v[2],v[3],3),3);
            o[7]=vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(v[4],vshlq_n_u8(v[1],2),3),vshlq_n_u8(v[3],2),4),3);
        }else if constexpr(B==4){for(int i=0;i<4;i++)o[4+i]=vshrq_n_u8(v[i],4);}
        else if constexpr(B==3){
            for(int i=0;i<3;i++)o[3+i]=vandq_u8(vshrq_n_u8(v[i],3),m);
            o[6]=vshrq_n_u8(vsriq_n_u8(v[0],v[2],2),5);o[7]=vshrq_n_u8(vsriq_n_u8(v[1],vshlq_n_u8(v[2],1),2),5);
        }else for(int i=0;i<2;i++){o[2+i]=vandq_u8(vshrq_n_u8(v[i],2),m);o[4+i]=vandq_u8(vshrq_n_u8(v[i],4),m);o[6+i]=vshrq_n_u8(v[i],6);}
    }
}
template<int B> inline void pack(const uint8x16_t* o,uint8_t* p){ // the inverse
    uint8x16_t v[B];for(int i=0;i<B;i++)v[i]=o[i];
#define OR(i,...) v[i]=vorrq_u8(v[i],__VA_ARGS__);
    if constexpr(B==7){
        OR(0,vshlq_n_u8(vshrq_n_u8(o[7],6),7)) OR(1,vshlq_n_u8(vshrq_n_u8(o[7],5),7)) OR(2,vshlq_n_u8(vshrq_n_u8(o[7],4),7)) OR(3,vshlq_n_u8(vshrq_n_u8(o[7],3),7))
        OR(4,vshlq_n_u8(vshrq_n_u8(o[7],2),7)) OR(5,vshlq_n_u8(vshrq_n_u8(o[7],1),7)) OR(6,vshlq_n_u8(o[7],7))
    }else if constexpr(B==6)for(int k=0;k<2;k++){OR(3*k,vshlq_n_u8(vshrq_n_u8(o[6+k],4),6)) OR(3*k+1,vshlq_n_u8(vshrq_n_u8(o[6+k],2),6)) OR(3*k+2,vshlq_n_u8(o[6+k],6))}
    else if constexpr(B==5){
        for(int k=0;k<2;k++){OR(2*k,vshlq_n_u8(vshrq_n_u8(o[5+k],2),5)) OR(2*k+1,vshlq_n_u8(o[5+k],6))}
        const uint8x16_t bit=vdupq_n_u8(32);OR(4,vshlq_n_u8(vshrq_n_u8(o[7],2),5)) OR(1,vandq_u8(vshlq_n_u8(o[7],4),bit)) OR(3,vandq_u8(vshlq_n_u8(o[7],5),bit))
    }else if constexpr(B==4){for(int i=0;i<4;i++)OR(i,vshlq_n_u8(o[4+i],4))}
    else if constexpr(B==3){
        for(int i=0;i<3;i++)OR(i,vshlq_n_u8(o[3+i],3))
        OR(0,vshlq_n_u8(vshrq_n_u8(o[6],1),6)) OR(1,vshlq_n_u8(vshrq_n_u8(o[7],1),6)) OR(2,vshlq_n_u8(o[6],7)) OR(2,vandq_u8(vshlq_n_u8(o[7],6),vdupq_n_u8(64)))
    }else if constexpr(B==2){for(int i=0;i<2;i++){OR(i,vshlq_n_u8(o[2+i],2)) OR(i,vshlq_n_u8(o[4+i],4)) OR(i,vshlq_n_u8(o[6+i],6))}}
    else if constexpr(B==1){OR(0,vshlq_n_u8(o[1],1)) OR(0,vshlq_n_u8(o[2],2)) OR(0,vshlq_n_u8(o[3],3)) OR(0,vshlq_n_u8(o[4],4)) OR(0,vshlq_n_u8(o[5],5)) OR(0,vshlq_n_u8(o[6],6)) OR(0,vshlq_n_u8(o[7],7))}
#undef OR
    for(int i=0;i<B;i++)vst1q_u8(p+16*i,v[i]);
}
template<class Fn> inline void width(int b,Fn&& f){ // f<b>()
    switch(b){case 1:f.template operator()<1>();break;case 2:f.template operator()<2>();break;case 3:f.template operator()<3>();break;case 4:f.template operator()<4>();break;
        case 5:f.template operator()<5>();break;case 6:f.template operator()<6>();break;case 7:f.template operator()<7>();break;default:f.template operator()<8>();}
}
inline int offset(const Tree& t,int b){return t.odd?(1<<b)-1:b==8?t.top:1<<(b-1);}
template<int B,int N,class I> inline const uint8_t* klass(const Tree& t,const uint8_t* p,const I*& ix,int n,const int8_t* const* x,const int32_t* const* xs,int32x4_t (*a)[8],int64_t* fix){
    int64_t s[N]={};
    for(int b=0;b<n;b++,p+=16*B){
        const size_t g=*ix++;uint8x16_t o[8];unpack<B>(p,o);
        for(int r=0;r<N;r++){
            const int8x16_t q=vreinterpretq_s8_s32(vld1q_dup_s32(reinterpret_cast<const int32_t*>(x[r]+4*g)));
#pragma clang loop unroll(full)
            for(int j=0;j<8;j++)a[r][j]=vdotq_s32(a[r][j],vreinterpretq_s8_u8(o[j]),q);
            s[r]+=xs[r][g];
        }
    }
    for(int r=0;r<N;r++)fix[r]+=s[r]*offset(t,B);
    return p;
}
template<int N,class I> inline const uint8_t* digit(const Tree& t,const uint8_t* p,const I*& ix,const uint16_t* n,const int8_t* const* x,const int32_t* const* xs,int32x4_t (*a)[8],int64_t* fix){
    p=klass<1,N>(t,p,ix,n[0],x,xs,a,fix);p=klass<2,N>(t,p,ix,n[1],x,xs,a,fix);p=klass<3,N>(t,p,ix,n[2],x,xs,a,fix);p=klass<4,N>(t,p,ix,n[3],x,xs,a,fix);
    p=klass<5,N>(t,p,ix,n[4],x,xs,a,fix);p=klass<6,N>(t,p,ix,n[5],x,xs,a,fix);p=klass<7,N>(t,p,ix,n[6],x,xs,a,fix);return klass<8,N>(t,p,ix,n[7],x,xs,a,fix);
}
inline int blocks(const Panel& q,int d){int n=0;for(int v:q.count[d])n+=v;return n;}
template<class I> inline const uint8_t* body(const Tree& t,const Panel& q){return t.base+((size_t(q.at)+size_t(blocks(q,0)+blocks(q,1))*sizeof(I)+15)&~size_t(15));}
template<int N,class I> void dot(const Tree& t,const Panel& q,const int8_t* const* x,const int32_t* const* xs,int32_t* acc){
    int32x4_t a[N][8]={};int64_t fix[N]={};const I* ix=reinterpret_cast<const I*>(t.base+q.at);
    const uint8_t* p=digit<N>(t,body<I>(t,q),ix,q.count[0],x,xs,a,fix);
    if(blocks(q,1)){
        int32x4_t h[N][8]={};int64_t g[N]={};digit<N>(t,p,ix,q.count[1],x,xs,h,g);
        for(int r=0;r<N;r++){fix[r]+=128*g[r];for(int j=0;j<8;j++)a[r][j]=vaddq_s32(a[r][j],vshlq_n_s32(h[r][j],7));}
    }
    for(int r=0;r<N;r++)for(int j=0;j<8;j++)vst1q_s32(acc+R*r+4*j,vsubq_s32(t.odd?vaddq_s32(a[r][j],a[r][j]):a[r][j],vdupq_n_s32(int32_t(fix[r]))));
}
template<int N> void dot(const Tree& t,int p,const int8_t* const* x,const int32_t* const* xs,int32_t* acc){
    if(t.narrow)dot<N,uint8_t>(t,t.dir[p],x,xs,acc);else dot<N,uint16_t>(t,t.dir[p],x,xs,acc);}
template<class I,class Fn> void walk(const Tree& t,const Panel& q,Fn&& f){ // f(digit, group, lanes, width)
    const I* ix=reinterpret_cast<const I*>(t.base+q.at);const uint8_t* p=body<I>(t,q);uint8x16_t o[8];
    for(int d=0;d<2;d++){
#define WIDTH(B) for(int b=0;b<q.count[d][B-1];b++,p+=16*B){unpack<B>(p,o);f(d,int(*ix++),o,B);}
        WIDTH(1) WIDTH(2) WIDTH(3) WIDTH(4) WIDTH(5) WIDTH(6) WIDTH(7) WIDTH(8)
#undef WIDTH
    }
}
template<class Fn> void walk(const Tree& t,int p,Fn&& f){if(t.narrow)walk<uint8_t>(t,t.dir[p],f);else walk<uint16_t>(t,t.dir[p],f);}
// Lanes to weights. 8-bit blocks of the token table carry the offset top, so every output has it.
inline int8x16_t value(const Tree& t,uint8x16_t v,int b){
    return vreinterpretq_s8_u8(t.odd?vsubq_u8(vaddq_u8(v,v),vdupq_n_u8(uint8_t((1<<b)-1))):vaddq_u8(v,vdupq_n_u8(uint8_t(b==8?0:t.top-(1<<(b-1))))));}
void copy(const uint8_t* x,int rows,size_t k,uint8_t* xp){std::memcpy(xp,x,rows*k);}
// SDOT needs signed operands. x-128 is x with its top bit flipped. The caller adds 128*sum(w) back.
template<bool Signed> void tiles(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc){
    const size_t groups=k/4;const uint32x4_t flip=vdupq_n_u32(Signed?0:0x80808080);
    for(size_t n=0;n<panels;n++,w+=groups*128,acc+=R*R){
        int i=0;
        for(;i+2<=rows;i+=2){
            int32x4_t a[8]={},b[8]={};const uint8_t *x=xp+i*k,*y=x+k;const int8_t* q=w;
            for(size_t g=0;g<groups;g++,q+=128,x+=4,y+=4){
                const int8x16_t u=vreinterpretq_s8_u32(veorq_u32(vld1q_dup_u32((const uint32_t*)x),flip));
                const int8x16_t v=vreinterpretq_s8_u32(veorq_u32(vld1q_dup_u32((const uint32_t*)y),flip));
#pragma clang loop unroll(full)
                for(int j=0;j<8;j++){const int8x16_t c=vld1q_s8(q+16*j);a[j]=vdotq_s32(a[j],c,u);b[j]=vdotq_s32(b[j],c,v);}
            }
            for(int j=0;j<8;j++){vst1q_s32(acc+i*R+4*j,a[j]);vst1q_s32(acc+(i+1)*R+4*j,b[j]);}
        }
        for(;i<rows;i++){
            int32x4_t a[8]={};const uint8_t* x=xp+i*k;const int8_t* q=w;
            for(size_t g=0;g<groups;g++,q+=128,x+=4){
                const int8x16_t u=vreinterpretq_s8_u32(veorq_u32(vld1q_dup_u32((const uint32_t*)x),flip));
#pragma clang loop unroll(full)
                for(int j=0;j<8;j++)a[j]=vdotq_s32(a[j],vld1q_s8(q+16*j),u);
            }
            for(int j=0;j<8;j++)vst1q_s32(acc+i*R+4*j,a[j]);
        }
    }
}
// Its millions of private byte loads dominate a TSan run and say nothing about sharing, so TSan skips this loop.
template<bool Signed> __attribute__((no_sanitize("thread"))) void slow(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc){
    for(size_t n=0;n<panels;n++)for(int i=0;i<rows;i++)for(int c=0;c<R;c++){
        int32_t s=0;for(size_t d=0;d<k;d++)s+=(Signed?int32_t(int8_t(xp[i*k+d])):int32_t(xp[i*k+d]))*w[n*k*R+(d/4)*128+c*4+d%4];
        acc[n*R*R+i*R+c]=s;}
}
void qk(const float* qp,int rows,const float* keys,size_t panels,float* s,size_t stride){
    float q[HD];
    for(int i=0;i<rows;i++){for(int d=0;d<HD;d++)q[d]=qp[d*R+i];neon_qk1(q,keys,panels,s+i*stride);}
}
void product(const float* p,const float* v,size_t n,float* y,size_t C){
    for(size_t s=0;s==0||s<n;s+=C){
        float32x4_t a[16]={};
        for(size_t t=s;t<std::min(n,s+C);t++){
            const float32x4_t x=vdupq_n_f32(p[t]);const float* o=v+t*HD;
#pragma clang loop unroll(full)
            for(int j=0;j<16;j++)a[j]=vfmaq_f32(a[j],x,vld1q_f32(o+4*j));
        }
        for(int j=0;j<16;j++)vst1q_f32(y+4*j,s?vaddq_f32(vld1q_f32(y+4*j),a[j]):a[j]);
    }
}
void pv(const float* p,size_t stride,int rows,const float* v,size_t n,float* y,float*,size_t chunk){
    for(int i=0;i<rows;i++)product(p+i*stride,v,n,y+i*HD,chunk);
}
const Isa fast{"neon",128,copy,tiles<false>,tiles<true>,qk,pv},ref{"scalar",0,copy,slow<false>,slow<true>,qk,pv};
template<int N> void score(const int8_t* x,size_t k,const int8_t* w,int32_t* acc,size_t stride){
    for(int h=0;h<2;h++){ // 16 columns at a time keep every sum in a register
        int32x4_t a[N][4]={};const int8_t *q=w+64*h,*u=x;
        for(size_t g=0;g<k;g+=4,q+=128,u+=4){
            const int8x16x4_t v=vld1q_s8_x4(q);
#pragma clang loop unroll(full)
            for(int r=0;r<N;r++){const int8x16_t c=vreinterpretq_s8_s32(vld1q_dup_s32(reinterpret_cast<const int32_t*>(u+size_t(r)*k)));
#pragma clang loop unroll(full)
                for(int j=0;j<4;j++)a[r][j]=vdotq_s32(a[r][j],v.val[j],c);}
        }
        for(int r=0;r<N;r++)for(int j=0;j<4;j++)vst1q_s32(acc+size_t(r)*stride+16*h+4*j,a[r][j]);
    }
}
}
void neon_scores(const int8_t* x,int rows,size_t k,const int8_t* w,size_t step,size_t panels,int32_t* acc,size_t stride){
    for(size_t p=0;p<panels;p++)for(int r=0;r<rows;r+=3){
        const int n=rows-r;(n==1?score<1>:n==2?score<2>:score<3>)(x+size_t(r)*k,k,w+p*step,acc+size_t(r)*stride+p*R,stride);}
}
void cache_read(const Stream& s,const uint8_t* record,int8_t* out,Strides d){
    for(int g=0;g<16;g++){
        int8_t* o=out+size_t(g/8)*d.half+size_t(g%8)*d.group;const uint8_t* p=record+s.at[g];
        width(s.bits[g],[&]<int B>(){uint8x16_t v[8];unpack<B>(p,v);const uint8x16_t top=vdupq_n_u8(128);for(int j=0;j<8;j++)vst1q_s8(o+size_t(j)*d.lane,vreinterpretq_s8_u8(veorq_u8(vshlq_n_u8(v[j],8-B),top)));});
    }
}
void cache_write(const Stream& s,uint8_t* record,int first,int count,const int8_t* rows,bool value){
    static constexpr uint8_t turn[16]={0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15};const uint8x16_t t=vld1q_u8(turn),top=vdupq_n_u8(128);
    for(int g=0;g<16;g++){
        uint8_t* p=record+s.at[g];
        width(s.bits[g],[&]<int B>(){
            uint8x16_t v[8];if(count<R)unpack<B>(p,v);
            for(int j=first/4;j<(first+count+3)/4;j++){
                uint32_t w[4];const uint8x16_t old=count<R?v[j]:top;vst1q_u8(reinterpret_cast<uint8_t*>(w),value?vqtbl1q_u8(old,t):old);
                for(int i=0;i<4;i++){const int r=4*j+i-first;if(r<0||r>=count)continue;uint8x8_t x=vdup_n_u8(0);x=vreinterpret_u8_u32(vld1_lane_u32(reinterpret_cast<const uint32_t*>(rows+r*HD+4*g),vreinterpret_u32_u8(x),0));
                    x=veor_u8(x,vdup_n_u8(128));if constexpr(B<8)x=vshr_n_u8(x,8-B);vst1_lane_u32(w+i,vreinterpret_u32_u8(x),0);}
                const uint8x16_t n=vld1q_u8(reinterpret_cast<uint8_t*>(w));v[j]=value?vqtbl1q_u8(n,t):n;
            }
            pack<B>(v,p);});
    }
}
void tree_dot1(const Tree& t,int p,const int8_t* x,const int32_t* xs,int32_t* acc){dot<1>(t,p,&x,&xs,acc);}
void tree_dot2(const Tree& t,int p,const int8_t* x,const int8_t* y,const int32_t* xs,const int32_t* ys,int32_t* acc){
    const int8_t* v[]={x,y};const int32_t* s[]={xs,ys};dot<2>(t,p,v,s,acc);}
void tree_unfold(const Tree& t,int p,int8_t* out){
    if(blocks(t.dir[p],0)<t.k/4)std::memset(out,0,size_t(t.k)*R); // blocks of zeros are not stored
    walk(t,p,[&](int d,int g,const uint8x16_t* o,int b){if(!d)for(int j=0;j<8;j++)vst1q_s8(out+g*128+16*j,value(t,o[j],b));});
}
void tree_second(const Tree& t,int p,const int16_t* slot,int slots,int8_t* out){
    std::memset(out,0,size_t(slots)*128);
    walk(t,p,[&](int d,int g,const uint8x16_t* o,int b){if(d)for(int j=0;j<8;j++)vst1q_s8(out+slot[g]*128+16*j,value(t,o[j],b));});
}
void tree_row(const Tree& t,int p,int column,int16_t* out){
    std::memset(out,0,size_t(t.k)*2);
    walk(t,p,[&](int d,int g,const uint8x16_t* o,int b){int8_t v[16];vst1q_s8(v,value(t,o[column/4],b));for(int j=0;j<4;j++)out[4*g+j]=int16_t(out[4*g+j]+v[4*(column&3)+j]*(d?128:1));});
}
void neon_floats(const int32_t* acc,int rows,Columns c,const int32_t* shift,const float* scale,const float* high,float* out,size_t stride,bool add){
    int32x4_t t[8];for(int g=0;g<8;g++)t[g]=vld1q_s32(c.sum+4*g);
    for(int r=0;r<rows;r++,acc+=R,out+=stride){
        const int32x4_t z=vdupq_n_s32(shift[r]);const float32x4_t s[2]={vdupq_n_f32(scale[r]),vdupq_n_f32(high[r])};
#pragma clang loop unroll(full)
        for(int g=0;g<8;g++){
            const float32x4_t n=vcvtq_f32_s32(vmlaq_s32(vld1q_s32(acc+4*g),t[g],z)),v=c.scale?vfmaq_f32(vld1q_f32(c.bias+4*g),n,vmulq_f32(s[0],vld1q_f32(c.scale+4*g))):vmulq_f32(n,s[g/4]);
            vst1q_f32(out+4*g,add?vaddq_f32(vld1q_f32(out+4*g),v):v);}
    }
}
void neon_qk1(const float* q,const float* keys,size_t panels,float* s){
    size_t n=0;
    for(;n+4<=panels;n+=4,keys+=4*HD*16){
        float32x4_t a[16]={};
        for(int d=0;d<HD;d++){const float32x4_t x=vdupq_n_f32(q[d]);
#pragma clang loop unroll(full)
            for(int j=0;j<16;j++)a[j]=vfmaq_f32(a[j],x,vld1q_f32(keys+(j/4)*HD*16+d*16+(j%4)*4));}
        for(int j=0;j<16;j++)vst1q_f32(s+n*16+4*j,a[j]);
    }
    for(;n<panels;n++,keys+=HD*16){
        float32x4_t a[4]={};
        for(int d=0;d<HD;d++){const float32x4_t x=vdupq_n_f32(q[d]);for(int j=0;j<4;j++)a[j]=vfmaq_f32(a[j],x,vld1q_f32(keys+d*16+j*4));}
        for(int j=0;j<4;j++)vst1q_f32(s+n*16+4*j,a[j]);
    }
}
// A single query uses the matrix-vector path of the reference, which never splits the inner dimension.
void neon_pv1(const float* p,const float* v,size_t n,float* y){product(p,v,n,y,WHOLE);}
void neon_qk3(const float* q,const float* keys,size_t panels,float* s,size_t stride){
    for(size_t n=0;n<panels;n++,keys+=HD*16){
        float32x4_t a[12]={};
        for(int d=0;d<HD;d++){
            const float32x4_t k[4]={vld1q_f32(keys+d*16),vld1q_f32(keys+d*16+4),vld1q_f32(keys+d*16+8),vld1q_f32(keys+d*16+12)};
#pragma clang loop unroll(full)
            for(int i=0;i<3;i++){const float32x4_t x=vld1q_dup_f32(q+i*HD+d);
#pragma clang loop unroll(full)
                for(int j=0;j<4;j++)a[i*4+j]=vfmaq_f32(a[i*4+j],x,k[j]);}
        }
        for(int i=0;i<3;i++)for(int j=0;j<4;j++)vst1q_f32(s+i*stride+n*16+4*j,a[i*4+j]);
    }
}
// Eight cache rows at a time: each query keeps its 64 running sums in registers for the whole group, and the
// cache itself is read once, strictly forwards. The order of additions for every sum is still t = 0, 1, 2, ...
void neon_pv3(const float* p,size_t stride,const float* v,size_t n,float* y){
    std::memset(y,0,3*HD*sizeof(float));
    for(size_t s=0;s<n;s+=8){
        const size_t e=std::min(n,s+8);
        for(int i=0;i<3;i++){
            float32x4_t a[16];for(int j=0;j<16;j++)a[j]=vld1q_f32(y+i*HD+4*j);
            for(size_t t=s;t<e;t++){
                const float32x4_t x=vld1q_dup_f32(p+i*stride+t);const float* o=v+t*HD;
#pragma clang loop unroll(full)
                for(int j=0;j<16;j++)a[j]=vfmaq_f32(a[j],x,vld1q_f32(o+4*j));
            }
            for(int j=0;j<16;j++)vst1q_f32(y+i*HD+4*j,a[j]);
        }
    }
}
const Isa* neon_isa(){return &fast;}
const Isa* scalar_isa(){return &ref;}
}
