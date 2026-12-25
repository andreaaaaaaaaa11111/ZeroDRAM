import os, struct, sys
import numpy as np
P=sys.argv[1]
f=os.open(P,os.O_RDONLY)
top=os.pread(f,4096,0); h=np.frombuffer(top,'<i8',40)
layers=int(h[4]); E=int(h[32])+1; at=int(h[38]); total=int(h[11])
t=np.frombuffer(os.pread(f,16*layers*E,at),'<i8,<u4,<u4')
place=t['f0']&(1<<43)-16384; often=t['f0']&16383; size=t['f1'].astype('i8')
n=os.fstat(f).st_size; U=16384
start=-(-total//U)*U
bits=np.unpackbits(np.frombuffer(os.pread(f,n-U-start,start),'u1'),bitorder='little')
here=np.array([bits[a//U:-(-(a+s)//U)].all() for a,s in zip(place,size)])
use=np.where(often>0,2.**((often.astype('d')-16383)/1024),0)
use[E-1::E]=1
m=here.reshape(layers,E); u=use.reshape(layers,E); s=size.reshape(layers,E)
print('experts here',here.sum(),'of',len(here),'bytes',size[here].sum()/1e9,'uses per token',use.sum(),'covered',(use*here).sum())
print('of 6 per layer covered:',np.round((u*m)[:,:-1].sum(1)/u[:,:-1].sum(1),2))
print('here per layer',m[:,:-1].sum(1))
