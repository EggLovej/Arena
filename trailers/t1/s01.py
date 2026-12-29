"""0:00 A lamp clicks on over old paper; pencil lines draw themselves from circle to circle, with nobody holding a pencil."""
from desk import P,desk,switch
from scene import focus,keys,look,path,smooth
DUR=5;SIZE=(1920,1080);FORMAT='PNG'
LAMP=.6
# What is drawn and when (audio/cues.json): a circle by its name, a road by its number.
STROKES=[('red_post',1,1.318),(0,1.358,1.559),('north_farm',1.582,1.737),(3,1.773,1.921),('upper_gate',1.946,2.085),(1,2.106,2.238),(4,2.256,2.367),('crossroads',2.399,2.522),(2,2.536,2.654),('south_mine',2.668,2.76),
    (5,2.796,2.899),(6,2.92,3.02),('lower_gate',3.041,3.133),(7,3.158,3.249),(11,3.273,3.358),('south_farm',3.386,3.473),(9,3.496,3.592),(10,3.604,3.682),('east_post',3.71,3.793),(8,3.815,3.895),(12,3.918,4.002),
    ('north_mine',4.019,4.091),(13,4.119,4.194),(14,4.218,4.288),(15,4.315,4.399),('blue_post',4.411,4.491),(16,4.506,4.589)]
def build(sc):
    d=desk(detail=(15,130,325,440),detail_ppu=7);bases={k:('',None) for k in d.match.bases};d.aim(430,430,1.35,1)
    def frame(t):
        d.lamp(switch(t,LAMP),room=.12+.88*smooth(t,LAMP,LAMP+.5));d.ink(bases=bases,names=(0,0),labels=0,pencil={k:min(1,max(0,(t-a)/(b-a)))+smooth(t,b,b+.35) for k,a,b in STROKES})
        look(P(*path(t,(0,(30,585,.95)),(1.35,(40,590,1.1)),(2.5,(110,790,2.3)),(3.7,(230,1010,4.1)),(5,(300,1110,5.3)))),P(*path(t,(0,(120,385)),(1.35,(150,355)),(2.5,(300,350)),(3.7,(430,390)),(5,(475,405)))),33)
        focus(d.on(*path(t,(0,(95,420)),(1.4,(130,370)),(2.4,(330,360)),(3.6,(470,430)),(5,(500,420)))),keys(t,(1.4,1.4),(4,2)));d.dust(t,P(200,480,1.2),(4,3,1.6),radius=.005)
        return dict(dark=float(t<LAMP))
    return frame
