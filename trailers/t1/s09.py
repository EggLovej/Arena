"""0:45 The whole map, still: the last blue circle turns red, the last blue arrowheads go out one by one, the middle was never touched."""
from desk import P,desk
from scene import focus,look,shake,smooth
from t1.hits import Drops,Dust,recorded
DUR=5;SIZE=(1920,1080);FORMAT='PNG'
FALL,LAST=1.0,809   # north_mine turns red: second of the shot, tick of the match
def build(sc):
    d=desk(ppu=4);b=d.match.bases['north_mine'];drops,dust=Drops(d,b['x'],b['y'],b['r'],'red',.14,3),Dust(d,b['x'],b['y'],b['r'],.2,4)
    def frame(t):
        T=LAST+(t-FALL)*10;recorded(d,T,clock=d.match.clock(min(T,838)));d.aim(560,410,1.15,1);drops.at(t-FALL);dust.at(t-FALL);d.dust(t,P(520,560,2.2),(7,4,2.6),110,.007)
        k=smooth(t,-3,8);look(P(400-35*k,1010+120*k,8.6+2.2*k)+shake(t,.004,2,1),P(492,452-8*k),35);focus(d.on(600,330),2.8)
        return dict(vignette=.7)
    return frame
