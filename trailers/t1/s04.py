"""0:22 The clock at normal speed again, very close on the blue circle: at 0:51.0 an arrowhead of 16 slides off it. Instinct moves first."""
from desk import P,desk
from scene import focus,look,path,smooth
DUR=4;SIZE=(1920,1080);FORMAT='PNG'
GO=1.6   # when it leaves, match tick 510
def build(sc):
    d=desk(detail=(800,325,1000,455),detail_ppu=12);f=d.match.fleets(510)[0]
    def frame(t):
        T=508+2*t/GO if t<GO else 510.5;s=max(0,t-GO);p=.03*smooth(s,0,.2)+.235*s-.012*s*s if s else 0
        d.play(T,clock_at=(926,350,17),arrows=[d.match.moved(f,p)] if s else [])
        look(P(*path(t,(0,(950,505,.62)),(4,(925,512,.60)))),P(*path(t,(0,(912,392)),(1.6,(908,391)),(4,(872,396)))),42);focus(d.on(*path(t,(0,(915,388)),(1.7,(912,392)),(4,(862,402))),.02),1.5);d.dust(t,P(900,420,.35),(2,1.5,.5),radius=.003)
    return frame
