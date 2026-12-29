"""0:26 Slow motion on the red circle at 83: an arrowhead of 10 leaves, then one of 68 comes straight at the camera, and 5 are left."""
from desk import P,desk
from scene import focus,look,path,shake,smooth
DUR=4;SIZE=(1920,1080);FORMAT='PNG'
TEN,HUGE=1.0,2.3   # when they leave, match ticks 511 and 512
def build(sc):
    d=desk(detail=(20,330,200,500),detail_ppu=11);m=d.match;ten,huge=(next(f for f in m.fleets(T) if f['owner']=='red' and f['units']==n) for T,n in((511,10),(512,68)))
    def frame(t):
        a,b=max(0,t-TEN),max(0,t-HUGE);d.play(510.5 if not a else 511.5 if not b else 512.5,clock_at=(152,368,19),arrows=[m.moved(f,.02+v*s) for f,s,v in((ten,a,.075),(huge,b,.19)) if s])
        hit=.03*max(0,1-b/.5)*(b>0)
        look(shake(t,hit,30)+P(*path(t,(0,(92,560,.72)),(2.3,(100,556,.66)),(4,(150,585,.40)))),P(*path(t,(0,(92,398)),(2.3,(96,400)),(4,(124,440)))),40);focus(d.on(*path(t,(0,(85,392)),(2.2,(88,398)),(3.3,(120,440)),(4,(145,470))),.02),1.5);d.dust(t,P(110,440,.35),(2,1.5,.5),radius=.003)
    return frame
