"""The approved still, as a two-second test of world.py and grade.py; not part of the trailer."""
from world import *
DUR=2
def build(sc):
    page();far_pencil();a=far_apex();b=Instinct();flags=[]
    for k in('red','blue'): army(k,ranks(k));flags+=banners(k)
    storm_light()
    def frame(t):
        b.animate(t)
        for f in flags: f.wave(t)
        look((0,-14+t,7),(0,100,20.2),25);return dict(puffs=dust_banks(),clear=[[-168,345,85,95,.45],[166,350,100,95,.45]])
    return frame
