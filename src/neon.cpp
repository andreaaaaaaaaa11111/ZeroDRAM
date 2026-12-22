// NEON tier (Armv8.2 dot product) and the scalar integer reference.
#include "kernels.hpp"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
namespace zd {
namespace {
// Weight tree. A panel holds 32 columns; its blocks (4 inputs x 32 columns) are sorted into width classes, 4 to 8
// bits. A b-bit block is b vectors: vector i keeps lane i in its low bits, the spare high bits hold the other lanes.
// Integer addition commutes, so visiting the blocks by class instead of by position is exact, and no branch
// depends on the data. Lanes hold w + 2^(b-1); that constant leaves through one product per class.
template<int B> inline void unpack(const uint8_t* p,uint8x16_t* o){
    uint8x16_t v[B];for(int i=0;i<B;i++)v[i]=vld1q_u8(p+16*i);
    if constexpr(B==8){for(int i=0;i<8;i++)o[i]=v[i];}
    else{ // The spare lanes are split most significant part first. Each SRI inserts the next part, one final shift aligns.
        const uint8x16_t m=vdupq_n_u8((1<<B)-1);
        for(int i=0;i<B;i++)o[i]=vandq_u8(v[i],m);
        if constexpr(B==7)o[7]=vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(vsriq_n_u8(v[0],v[1],1),v[2],2),v[3],3),v[4],4),v[5],5),v[6],6),1);
        else if constexpr(B==6)for(int k=0;k<2;k++)o[6+k]=vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(v[3*k],v[3*k+1],2),v[3*k+2],4),2);
        else if constexpr(B==5){
            o[5]=vshrq_n_u8(vsriq_n_u8(v[0],v[1],3),3);o[6]=vshrq_n_u8(vsriq_n_u8(v[2],v[3],3),3);
            o[7]=vshrq_n_u8(vsriq_n_u8(vsriq_n_u8(v[4],vshlq_n_u8(v[1],2),3),vshlq_n_u8(v[3],2),4),3);
        }else if constexpr(B==4){for(int i=0;i<4;i++)o[4+i]=vshrq_n_u8(v[i],4);}
    }
}
template<int B,int N> inline const uint8_t* klass(const uint8_t* p,const uint16_t*& ix,int n,const int8_t* const* x,const int32_t* const* xs,int32x4_t (*a)[8],int64_t* fix,int top){
    int64_t s[N]={};
    for(int b=0;b<n;b++,p+=16*B){
        const int g=*ix++;uint8x16_t o[8];unpack<B>(p,o);
        for(int r=0;r<N;r++){
            const int8x16_t q=vreinterpretq_s8_s32(vld1q_dup_s32(reinterpret_cast<const int32_t*>(x[r]+4*g)));
#pragma clang loop unroll(full)
            for(int j=0;j<8;j++)a[r][j]=vdotq_s32(a[r][j],vreinterpretq_s8_u8(o[j]),q);
            s[r]+=xs[r][g];
        }
    }
    for(int r=0;r<N;r++)fix[r]+=s[r]*(B==8?top:1<<(B-1));
    return p;
}
template<int N> void dot(const uint8_t* base,const Panel& q,const int8_t* const* x,const int32_t* const* xs,int top,int32_t* acc){
    int32x4_t a[N][8]={};int64_t fix[N]={};const uint8_t* p=base+q.at;const uint16_t* ix=reinterpret_cast<const uint16_t*>(base+q.index);
    p=klass<4,N>(p,ix,q.count[0],x,xs,a,fix,top);p=klass<5,N>(p,ix,q.count[1],x,xs,a,fix,top);p=klass<6,N>(p,ix,q.count[2],x,xs,a,fix,top);
    p=klass<7,N>(p,ix,q.count[3],x,xs,a,fix,top);klass<8,N>(p,ix,q.count[4],x,xs,a,fix,top);
    for(int r=0;r<N;r++)for(int j=0;j<8;j++)vst1q_s32(acc+R*r+4*j,vsubq_s32(a[r][j],vdupq_n_s32(int32_t(fix[r]))));
}
template<class Fn> void blocks(const uint8_t* base,const Panel& q,Fn&& f){
    const uint8_t* p=base+q.at;const uint16_t* ix=reinterpret_cast<const uint16_t*>(base+q.index);uint8x16_t o[8];
#define CLASS(B) for(int b=0;b<q.count[B-4];b++,p+=16*B){unpack<B>(p,o);f(*ix++,o,B);}
    CLASS(4) CLASS(5) CLASS(6) CLASS(7) CLASS(8)
#undef CLASS
}
void copy(const uint8_t* x,int rows,size_t k,uint8_t* xp){std::memcpy(xp,x,rows*k);}
// SDOT needs signed operands. x-128 is x with its top bit flipped. The caller adds 128*sum(w) back.
void tiles(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc){
    const size_t groups=k/4;const uint32x4_t flip=vdupq_n_u32(0x80808080);
    for(size_t n=0;n<panels;n++,w+=groups*128,acc+=R*R){
        int i=0;
        for(;i+2<=rows;i+=2){
            int32x4_t a[8]={},b[8]={};const uint8_t *x=xp+i*k,*y=x+k;const int8_t* q=w;
            for(size_t g=0;g<groups;g++,q+=128,x+=4,y+=4){
                const int8x16_t u=vreinterpretq_s8_u32(veorq_u32(vreinterpretq_u32_u8(vreinterpretq_u8_u32(vld1q_dup_u32((const uint32_t*)x))),flip));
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
__attribute__((no_sanitize("thread"))) void slow(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,int32_t* acc){
    for(size_t n=0;n<panels;n++)for(int i=0;i<rows;i++)for(int c=0;c<R;c++){
        int32_t s=0;for(size_t d=0;d<k;d++)s+=int32_t(xp[i*k+d])*w[n*k*R+(d/4)*128+c*4+d%4];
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
template<auto T> void floats(const uint8_t* xp,int rows,size_t k,const int8_t* w,size_t panels,const int32_t* sum,const int32_t* shift,const float* scale,const float* high,float* out,size_t stride,bool add){
    int32_t acc[R*R];for(size_t p=0;p<panels;p++){T(xp,rows,k,w+p*R*k,1,acc);neon_floats(acc,rows,sum+p*R,shift,scale,high,out+p*R,stride,add);}
}
const Isa fast{"neon",128,copy,tiles,floats<tiles>,qk,pv},ref{"scalar",0,copy,slow,floats<slow>,qk,pv};
}
void tree_dot1(const uint8_t* base,const Panel& q,const int8_t* x,const int32_t* xs,int top,int32_t* acc){dot<1>(base,q,&x,&xs,top,acc);}
void tree_dot2(const uint8_t* base,const Panel& q,const int8_t* x,const int8_t* y,const int32_t* xs,const int32_t* ys,int top,int32_t* acc){
    const int8_t* v[]={x,y};const int32_t* s[]={xs,ys};dot<2>(base,q,v,s,top,acc);}
void tree_unfold(const uint8_t* base,const Panel& q,int top,int8_t* out){
    blocks(base,q,[&](int g,const uint8x16_t* o,int b){
        const uint8x16_t c=vdupq_n_u8(uint8_t(b==8?0:top-(1<<(b-1))));
        for(int j=0;j<8;j++)vst1q_s8(out+g*128+16*j,vreinterpretq_s8_u8(vaddq_u8(o[j],c)));});
}
void tree_row(const uint8_t* base,const Panel& q,int column,int top,int8_t* out){
    blocks(base,q,[&](int g,const uint8x16_t* o,int b){
        alignas(16) uint8_t t[16];vst1q_u8(t,o[column/4]);
        for(int j=0;j<4;j++)out[4*g+j]=int8_t(t[4*(column&3)+j]+uint8_t(b==8?0:top-(1<<(b-1))));});
}
void neon_floats(const int32_t* acc,int rows,const int32_t* sum,const int32_t* shift,const float* scale,const float* high,float* out,size_t stride,bool add){
    int32x4_t t[8];for(int g=0;g<8;g++)t[g]=vld1q_s32(sum+4*g);
    for(int r=0;r<rows;r++,acc+=R,out+=stride){
        const int32x4_t z=vdupq_n_s32(shift[r]);const float32x4_t s[2]={vdupq_n_f32(scale[r]),vdupq_n_f32(high[r])};
#pragma clang loop unroll(full)
        for(int g=0;g<8;g++){const float32x4_t v=vmulq_f32(vcvtq_f32_s32(vmlaq_s32(vld1q_s32(acc+4*g),t[g],z)),s[g/4]);vst1q_f32(out+4*g,add?vaddq_f32(vld1q_f32(out+4*g),v):v);}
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
