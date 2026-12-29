"""0:35 The match at its real speed, in cuts on the drum: arrowheads crowd the right side, and three circles turn red in half a second."""
from desk import P,desk
from scene import focus,look,shake,smooth
from t1.hits import Drops,Dust,envelope,recorded
import numpy as np
DUR=5;SIZE=(1920,1080);FORMAT='PNG';BLUR=True
# Every cut: when it begins, the tick of the match then, camera (map position, height) and what it looks at, both from and to, lens, roll from and to.
SHOTS=[
 (0,   590.0,(395,690,.50),(415,680,.44),(560,600),(545,598),28,-4,-1),
 (.75, 604.5,(610,735,.75),(628,718,.66),(742,570),(736,578),27,3,0),
 (1.5, 618.0,(750,600,5.2),(765,570,4.4),(745,470),(760,462),38,9,3),
 (2.25,628.0,(585,672,.98),(572,662,.88),(474,584),(472,582),33,-5,-2),
 (2.9, 637.0,(700,500,.95),(706,492,.90),(766,402),(766,402),33,4,3),
 (3.15,637.0,(818,488,.92),(830,480,.80),(910,404),(913,402),33,-4,-1),
 (3.9, 665.7,(660,745,1.35),(668,730,1.20),(745,535),(745,530),27,3,-1),
 (4.5, 729.5,(735,575,3.3),(745,555,2.6),(835,420),(830,410),35,-12,-5)]
CUTS=[s[0] for s in SHOTS]
def build(sc):
    d=desk(detail=[(395,525,570,665),(690,345,1000,475),(640,560,815,700)],detail_ppu=8);hits=[]
    for i,(s,e) in enumerate(zip(SHOTS,SHOTS[1:]+[(DUR,)])):
        for n,(T,k,old,new) in enumerate(d.match.captures):
            if s[1]<=T<s[1]+(e[0]-s[0])*10: b=d.match.bases[k];hits.append((i,s[0]+(T-s[1])*.1,Drops(d,b['x'],b['y'],b['r'],new,.20,n),Dust(d,b['x'],b['y'],b['r'],.35,n)))
    def frame(t):
        i=int(np.searchsorted(CUTS,t+1e-9,'right'))-1;start,T,a0,a1,b0,b1,lens,r0,r1=SHOTS[i];end=(CUTS+[DUR])[i+1];k=(t-start)/(end-start);jolt=0
        recorded(d,T+(t-start)*10,2,clock=False);d.lamp(1,.6)
        for j,at,drops,dust in hits:
            now=t-at if i==j else -1;drops.at(now);dust.at(now);jolt+=envelope(now,.03,.12)
        a,b=(np.add(p,np.subtract(q,p)*k) for p,q in((a0,a1),(b0,b1)));look(np.array(P(*a))+shake(t,.006+.025*jolt,16,i),np.array(P(*b))+shake(t,.004+.02*jolt,19,i+20),lens,r0+(r1-r0)*k+1.2*jolt);focus(d.on(*b),2)
        return dict(vignette=.75,exposure=1+.08*jolt)
    return frame
