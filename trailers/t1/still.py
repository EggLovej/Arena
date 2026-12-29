"""The approved still of Trailer 1, 0:52.4 into the match: a check that the set still looks as agreed."""
from desk import P,STILL_FSTOP,desk
from scene import focus,look
DUR=1;SIZE=(1920,1080);FORMAT='PNG'
def build(sc):
    d=desk()
    def frame(t): d.play(524+t*24);look(P(-50,927,3.33),P(349,423),28.8);focus(d.on(150,475),STILL_FSTOP)
    return frame
