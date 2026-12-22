"""Weight tree: every block of 4 inputs x 32 columns is stored with the 4 to 8 bits per weight that it needs."""
import numpy as np
PANEL=np.dtype([('index','<i8'),('at','<i8'),('count','<u2',5),('pad','<u2',3)])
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
    return v.astype('u1')
def pack(w,top,put):
    """w: [k inputs, n columns] centred integers. top: offset that brings 8-bit blocks into the int8 range.
    put(array, alignment) stores bytes and returns their file offset. Returns the panel directory."""
    k,n=w.shape;out=np.zeros(n//32,PANEL)
    for p in range(n//32):
        b=w[:,32*p:32*p+32].reshape(k//4,4,32).transpose(0,2,1).reshape(k//4,128).astype('i4')   # [group][32 columns][4 inputs]
        a=np.where(b<0,-b-1,b).max(1);bits=np.full(len(a),4)
        for c in range(4,8):bits[a>=1<<(c-1)]=c+1
        order=np.argsort(bits,kind='stable');parts=[]
        for c in range(4,9):
            g=b[bits==c]
            if len(g):parts.append(pack_blocks(c,((g+top).astype('i1').view('u1') if c==8 else g+(1<<(c-1))).reshape(-1,8,16)).ravel())
        out[p]=(put(order.astype('<u2'),64),put(np.concatenate(parts),16),np.bincount(bits,minlength=9)[4:9],0)
    return out
