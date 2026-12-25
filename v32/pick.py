"""pick.py FILE.part LAYERS RANKS: experts that are here and used often, as numbers for ZD_DUMP"""
import os, sys
import numpy as np
P=sys.argv[1]
f=os.open(P,os.O_RDONLY)
h=np.frombuffer(os.pread(f,4096,0),'<i8',40)
layers=int(h[4]); E=int(h[32])+1; at=int(h[38]); total=int(h[11])
t=np.frombuffer(os.pread(f,16*layers*E,at),'<i8,<u4,<u4')
place=t['f0']&(1<<43)-16384; often=t['f0']&16383; size=t['f1'].astype('i8')
n=os.fstat(f).st_size; U=16384; start=-(-total//U)*U
bits=np.unpackbits(np.frombuffer(os.pread(f,n-U-start,start),'u1'),bitorder='little') if P.endswith('.part') else np.ones(total//U+1,'u1')
here=np.array([bits[a//U:-(-(a+s)//U)].all() for a,s in zip(place,size)])
use=np.where(often>0,2.**((often.astype('d')-16383)/1024),0)
out=[]
for l in map(int,sys.argv[2].split(',')):
    e=np.arange(l*E,l*E+E-1); e=e[here[e]]; e=e[np.argsort(-use[e])]
    for r in map(int,sys.argv[3].split(',')):
        if r<len(e): out.append(int(e[r])); print('layer',l,'rank',r,'expert',e[r],'uses per token %.4f'%use[e[r]],'MB %.1f'%(size[e[r]]/1e6),file=sys.stderr)
print(','.join(map(str,out)))
