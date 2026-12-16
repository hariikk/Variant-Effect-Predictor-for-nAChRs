import sys, re, json, pandas as pd, requests
sys.path.insert(0,"scripts")
from _pmc import fetch_pmc_xml
THREE={"A":"Ala","R":"Arg","N":"Asn","D":"Asp","C":"Cys","Q":"Gln","E":"Glu","G":"Gly","H":"His","I":"Ile","L":"Leu","K":"Lys","M":"Met","F":"Phe","P":"Pro","S":"Ser","T":"Thr","W":"Trp","Y":"Tyr","V":"Val"}
def text(pmc):
    x=fetch_pmc_xml(pmc); t=re.sub(r"<[^>]+>"," ",x); return re.sub(r"\s+"," ",t)
def ctx(pmc,wt,pos,n=4,w=180,extra=None):
    t=text(pmc); pat=r"(?:\b%s|%s)[\s\-]?%d\b"%(wt,THREE[wt],pos)
    if extra: pat=extra
    out=[]
    for m in re.finditer(pat,t):
        out.append(t[max(0,m.start()-w):m.end()+w])
        if len(out)>=n: break
    return out
if __name__=="__main__":
    pmc,wt,pos=sys.argv[1],sys.argv[2],int(sys.argv[3]); extra=sys.argv[4] if len(sys.argv)>4 else None
    for c in ctx(pmc,wt,pos,extra=extra): print("-",c,"\n")
