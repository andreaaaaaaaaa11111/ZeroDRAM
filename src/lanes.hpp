// Eight vectors of 16 lanes, b bits per lane, packed into b vectors.
#pragma once
#include <arm_neon.h>
#include <cstdint>
namespace zd {
// A b-bit block is b vectors: vector i keeps lane i in its low bits, the spare high bits hold the other lanes.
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
}
