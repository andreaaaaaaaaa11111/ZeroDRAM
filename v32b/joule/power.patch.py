p='joule.cpp'; s=open(p).read()
if 'POWER' not in s:
    s=s.replace('    if (getenv("AGAIN"))','    if (getenv("POWER")) zd_power(atoi(getenv("POWER")));\n    if (getenv("AGAIN"))',1); open(p,'w').write(s)
