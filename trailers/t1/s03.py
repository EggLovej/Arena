"""0:10 Straight down on the map while 40 seconds of the match race by: both numbers climb, nothing else moves. Each cut goes closer."""
from desk import P,desk
from scene import focus,look
DUR=12;SIZE=(1920,1080);FORMAT='PNG'
FROM,TO=100,506   # match ticks at the start and the end
# until; where the camera looks (map units) and how wide a strip it sees, at the start and end of the cut; where the clock is written, and its size
CUTS=[(3,(500,418),1240,1130,(84,572,50)),(6,(92,398),400,350,(-8,322,30)),(8.5,(908,398),330,290,(1001,331,24)),(10.5,(87,394),216,188,(26,346,15)),(12,(913,394),150,124,(947,362,9.5))]
def build(sc):
    d=desk(detail=[(-45,290,300,510),(735,300,1045,500)],detail_ppu=8)
    def frame(t):
        T=FROM+(TO-FROM)*t/DUR;i=next((i for i,c in enumerate(CUTS) if t<c[0]),4);end,(x,y),wide,close,clock=CUTS[i];start=CUTS[i-1][0] if i else 0;w=wide+(close-wide)*(t-start)/(end-start)
        d.aim(x,y+20,(1.38,.8,.8,.7,.6)[i],1);d.play(T,clock_at=clock);z=w*.01*50/36;c=look(P(x,y+.01,z),P(x,y),50,roll=(-1)**i*(.5+.25*(t-start)));focus(d.on(x,y),2.8*min(1,2/z));d.dust(t,(*P(x,y)[:2],z*.45),(w*.009,w*.006,z*.5),count=90 if i else 45,radius=.0004*w**.5)
        return dict(vignette=.7+.06*i,middle=[.5,.5],exposure=(1.05,1,.93,.96,.84)[i])
    return frame
