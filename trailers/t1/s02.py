"""0:05 Red ink drops into the left circle and soaks into the paper; the camera slides across the map to the right one: blue."""
import math
from desk import P,desk,linear
from desk_ink import FILL
from scene import balls,focus,look,mat,obj,smooth
DUR=5;SIZE=(1920,1080);FORMAT='PNG';BLUR=True
RED,BLUE=.6,3.0   # when the drops land
mix=lambda a,b,k:tuple(p+(q-p)*k for p,q in zip(a,b))
def build(sc):
    d=desk(detail=[(25,345,165,528),(840,345,1030,528)],detail_ppu=14,lamp=(7.3,1.8,3.9));bases=d.match.at(0)['bases'];drops=[]
    for k,at in(('red',RED),('blue',BLUE)): drops.append((obj(k,*balls([(0,0,0)],[.032],24,14),[mat(k+' drop',linear(FILL[k])*.7,.08,Specular_IOR_Level=.6)],smooth=True),at,d.on(*((79,403) if k=='red' else (921,404)))))
    soak=lambda t,at,x,y:(.012*smooth(t,at,at+.06)+.23*max(0,t-at) if t>at else 0,x,y,math.exp(-max(0,t-at)/.75))
    def frame(t):
        for o,at,(x,y,z) in drops: o.location=(x,y,z+max(-.1,6*(at-t)+4*max(0,at-t)**2));o.scale=(.9,.9,1.25);o.hide_render=t>at+.02
        d.ink(bases=bases,names=(smooth(t,1.15,2.2),smooth(t,3.5,4.7)),soak={'red_post':soak(t,RED,-6,3),'blue_post':soak(t,BLUE,6,4)})
        go=smooth(t,1.95,2.95);back,back2=smooth(t,.95,2.0),smooth(t,3.4,4.9)   # close for the drop, then back until the name is in the picture
        A,B=mix((44-5*t,496-6*t,.56-.05*t),(-4,672,2.0),back),mix((918,520,.78),(966,712,2.3),back2);C,D=mix((86,404),(108,474),back),mix((914,412),(927,482),back2);x,y,z=mix(A,B,go)
        look(P(x,y,z+.45*math.sin(math.pi*go)),P(*mix(C,D,go)),45);focus(d.on(*mix((85,405+40*back),(915,405+40*back2),go)),1.8+back*(1-go));d.dust(t,P(500,440,.8),(11,3,1),count=240)
    return frame
