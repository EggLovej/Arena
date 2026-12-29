"""What a capture throws into the air over the desk: drops of ink, and dust knocked out of the paper. And the match with its circles kept clear."""
import math
import numpy as np
from desk import FILL,U,linear
from scene import balls,mat,mesh,obj,swap

def envelope(t,rise=.03,fall=.16):
    """The jolt of a blow: 0 before it, 1 at its height, gone soon after."""
    return 0 if t<0 else min(1,t/rise)*math.exp(-t/fall)
def pieces(d,T,near=0):
    """The arrowheads at tick T like d.match.fleets(T), but on roads that end at the rims, so that they never cover the circles.
    Motion blur compares a moment with those just before and after it, so with it what leaves or arrives within `near` ticks must be
    there too: it lies under the paper at the end of its road."""
    m=d.match;out=[]
    for k,(o,u,a,b,t,sec) in {k:v for i in range(int(T-near),int(T+near)+1) for k,v in m.at(i)['fleets'].items()}.items(): out.append(rimmed(m,dict(key=k,owner=o,units=u,a=a,b=b,dep=t),min(1,max(0,(T-t)*.1/sec))))
    return out
def rimmed(m,f,p):
    """The arrowhead f, put at p (0 to 1) of the way from rim to rim."""
    A,B=m.bases[f['a']],m.bases[f['b']];L=math.hypot(B['x']-A['x'],B['y']-A['y']);return {**m.moved(f,(A['r']+(L-A['r']-B['r'])*p)/L),'p':p}
def recorded(d,T,near=0,f=None,**what):
    """d.play(T) with these arrowheads, or the given ones; those under the paper are not drawn, as it is not flat enough to cover them."""
    f=pieces(d,T,near) if f is None else f;d.play(T,arrows=f,fleets=[q for q in f if 0<q['p']<1],**what)
    for q in f:
        for o in d.pool[q['key']]: o.hide_render=not 0<q['p']<1
class Drops:
    """Drops of ink that leap from a circle (map position and radius) as far as reach, in scene units; at(t): t seconds after the hit."""
    def __init__(s,desk,x,y,r,owner,reach,seed,n=110):
        g=np.random.default_rng(seed);s.a=g.uniform(0,2*np.pi,n);s.c=np.array(desk.on(x,y));s.r=r*U*.8;s.far=reach*(.4+1.8*g.random(n)**2);s.fly=.16+.22*g.random(n);s.high=reach*(.3+1.3*g.random(n));s.size=.003+.012*g.random(n)**3
        s.m=mat('drop',linear(FILL[owner]),.12,Specular_IOR_Level=.7);s.o=obj('drops',*balls([(0,0,0)],[.001]),[s.m])
    def at(s,t):
        up=np.flatnonzero((t>0)&(t<s.fly));s.o.hide_render=not len(up)
        if not len(up): return
        p=t/s.fly[up];q=s.r+s.far[up]*p;d=np.stack([np.cos(s.a[up]),np.sin(s.a[up])],-1);v,f=balls(np.zeros((len(up),3)),s.size[up],10,6);v=v.reshape(len(up),-1,3)
        v[...,:2]+=1.3*np.einsum('mkj,mj->mk',v[...,:2],d)[...,None]*d[:,None]   # drawn out along its flight
        c=np.concatenate([d*q[:,None],(s.high[up]*4*p*(1-p))[:,None]],1)+s.c;swap(s.o,mesh('drops',(v+c[:,None]).reshape(-1,3),f,[s.m],smooth=True))
class Dust:
    """Specks that puff out of the paper all round a circle and hang in the lamplight; at(t): t seconds after the hit."""
    def __init__(s,desk,x,y,r,reach,seed,n=420):
        g=np.random.default_rng(seed);s.a=g.uniform(0,2*np.pi,n);s.c=np.array(desk.on(x,y));s.r=r*U*(.9+.5*g.random(n));s.out=reach*(.2+1.7*g.random(n)**1.6);s.high=reach*(.1+1.1*g.random(n));s.size=.0018+.0055*g.random(n)**4;s.turn=g.uniform(-.4,.4,n)
        s.m=mat('speck',(.8,.72,.58),.9);s.o=obj('specks',*balls([(0,0,0)],[.001]),[s.m]);s.o.visible_shadow=False
    def at(s,t):
        s.o.hide_render=not 0<t<2.5
        if s.o.hide_render: return
        g=1-math.exp(-t/.25);a=s.a+s.turn*g;q=s.r+s.out*g;v,f=balls(np.stack([q*np.cos(a),q*np.sin(a),.01+s.high*g*math.exp(-t/1.5)],-1)+s.c,s.size*math.exp(-t/1.1),6,4);swap(s.o,mesh('specks',v,f,[s.m]))
