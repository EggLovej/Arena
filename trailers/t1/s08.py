"""0:40 Straight down on Instinct's home: red, blue, red, blue, red, stamped into the paper harder every time."""
import math
import numpy as np
from desk import P,desk
from scene import focus,look,path,shake,smooth
from t1.hits import Drops,Dust,recorded,envelope
DUR=5;SIZE=(1920,1080);FORMAT='PNG';BLUR=True
HOME='blue_post'
HITS=(.5,1.4,2.3,3.2,4.1)   # when the stamps fall, in seconds of the shot
def build(sc):
    d=desk(detail=(768,340,1050,512),detail_ppu=8);b=d.match.bases[HOME];falls=[c for c in d.match.captures if c[1]==HOME];x,y,_=P(b['x'],b['y'])
    times=(0,*HITS,DUR);ticks=(falls[0][0]-8,*(c[0] for c in falls),falls[-1][0]+10)
    drops=[Drops(d,b['x'],b['y'],b['r'],c[3],.16+.07*i,30+i) for i,c in enumerate(falls)];dust=[Dust(d,b['x'],b['y'],b['r'],.25+.14*i,50+i) for i in range(5)]
    key=d.key.location.copy();aim=d.key.rotation_euler.copy()
    def frame(t):
        i=min(5,int(np.searchsorted(HITS,t+1e-6,'right')));T=np.interp(t,times,ticks)
        stamps=[(HOME,c[2],c[3],t-h,100+k) for k,(h,c) in enumerate(zip(HITS,falls)) if t>=h]
        recorded(d,T,5,clock=False,names=(1,0),stamps=stamps);d.lamp(1)
        jolt=sum((.5+.28*k)*envelope(t-h) for k,h in enumerate(HITS));swing=sum((.10+.13*k)*math.sin(5.2*(t-h))*math.exp(-(t-h)/1.5) for k,h in enumerate(HITS) if t>=h)
        d.key.location=key;d.key.location.x+=1.2*swing;d.key.rotation_euler=aim;d.key.rotation_euler.y+=.10*swing
        for q,h in zip(drops+dust,HITS*2): q.at(t-h)
        k=shake(t,.012*jolt,30,5);look((x+k[0],y-.40+k[1],4.05-.05*t-.20*jolt),(x+k[0],y-.27+k[1],0),50,1.2-.5*t+.9*jolt*(-1)**i);focus((x,y,0),2.8)
        return dict(vignette=.75,middle=[.5,.5])
    return frame
