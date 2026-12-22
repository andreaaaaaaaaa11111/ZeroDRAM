"""Weight tree: every block of 4 inputs x 32 columns is stored with the 1 to 8 bits per weight that it needs."""
import numpy as np
PANEL=np.dtype([('at','<i8'),('count','<u2',(2,8))])
def pack_blocks(b,o):
    """o: [n,8 lanes,16] unsigned values below 2^b -> [n,b,16]. Low bits hold lane i, spare bits hold the other lanes."""
    if b==8:return o.astype('u1')
    o=o.astype('u2');v=o[:,:b].copy()
    if b==7:
        for i in range(7):v[:,i]|=(o[:,7]>>(6-i)&1)<<7
    elif b==6:
        for k in range(2):
            for i in range(3):v[:,3*k+i]|=(o[:,6+k]>>(4-2*i)&3)<<6
    elif b==5:
        for k in range(2):v[:,2*k]|=(o[:,5+k]>>2)<<5;v[:,2*k+1]|=(o[:,5+k]&3)<<6
        v[:,4]|=(o[:,7]>>2)<<5;v[:,1]|=(o[:,7]>>1&1)<<5;v[:,3]|=(o[:,7]&1)<<5
    elif b==4:
        for i in range(4):v[:,i]|=o[:,4+i]<<4
    elif b==3:
        for i in range(3):v[:,i]|=o[:,3+i]<<3
        v[:,0]|=(o[:,6]>>1)<<6;v[:,1]|=(o[:,7]>>1)<<6;v[:,2]|=(o[:,6]&1)<<7|(o[:,7]&1)<<6
    elif b==2:
        for i in range(2):
            for j in range(1,4):v[:,i]|=o[:,2*j+i]<<(2*j)
    else:
        for j in range(1,8):v[:,0]|=o[:,j]<<j
    return v.astype('u1')
def pack(w,put,top=0,odd=False):
    """w: [k inputs, n columns] integers. Lossless files (odd=False) hold centred integers; top brings their 8-bit
    blocks into the int8 range. Compact files hold odd integers, or blocks of zeros, which take no space. Odd
    integers beyond 7 bits become two odd digits, w = lo + 128*hi. put(array, alignment) returns a file offset."""
    k,n=w.shape;out=np.zeros(n//32,PANEL);small=np.uint8 if k<=1024 else np.dtype('<u2')
    for p in range(n//32):
        b=w[:,32*p:32*p+32].reshape(k//4,4,32).transpose(0,2,1).reshape(k//4,128).astype('i4')   # [group][32 columns][4 inputs]
        if odd:
            peak=np.abs(b).max(1);full=np.flatnonzero(peak);wide=np.flatnonzero(peak>127);hi=2*(b[wide]>>8)+1;lo=b.copy();lo[wide]-=128*hi;digits=((full,lo[full]),(wide,hi))
            bits=[np.ceil(np.log2(np.abs(d).max(1)+1)).astype(int) if len(d) else np.zeros(0,int) for _,d in digits]
        else:
            digits=((np.arange(k//4),b),);bits=[np.clip(np.ceil(np.log2(np.where(b<0,-b,b+1).max(1))).astype(int)+1,1,8)]
        index=[];parts=[]
        for d,((g,v),c) in enumerate(zip(digits,bits)):
            o=np.argsort(c,kind='stable');index.append(g[o]);out[p]['count'][d]=np.bincount(c,minlength=9)[1:9]
            for x in range(1,9):
                e=v[c==x]
                if len(e):parts.append(pack_blocks(x,((e+(1<<x)-1)>>1 if odd else (e+top).astype('i1').view('u1') if x==8 else e+(1<<(x-1))).reshape(-1,8,16)).ravel())
        i=np.concatenate(index).astype(small).view('u1');out[p]['at']=put(np.concatenate([i,np.zeros(-len(i)%16,'u1')]+parts),16)
    return out
