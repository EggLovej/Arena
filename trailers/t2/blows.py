"""What the battle shots (s08, s09) throw about: splinters, lightning, rings of dust and light that run over the ground."""
import math
import numpy as np
from scene import *

def slivers(p,d,r):
    """Vertices and faces of thin splinters centred on p, pointing along d (its length is theirs), r thick."""
    p,d=np.asarray(p,float).reshape(-1,3),np.asarray(d,float).reshape(-1,3);n=len(p);l=np.linalg.norm(d,axis=1)[:,None]+1e-9
    u=np.cross(d/l,np.where(np.abs(d[:,2:3])<.9*l,[[0,0,1.]],[[1.,0,0]]));u/=np.linalg.norm(u,axis=1)[:,None]+1e-9;w=np.cross(d/l,u);r=np.broadcast_to(r,(n,))[:,None]
    v=np.stack([p-d/2]+[p+r*(math.cos(a)*u+math.sin(a)*w)-d*.12 for a in(0,2.1,4.2)]+[p+d/2],1).reshape(-1,3)
    f=np.array([[0,2,1],[0,3,2],[0,1,3],[4,1,2],[4,2,3],[4,3,1]]);return v,(f[None]+5*np.arange(n)[:,None,None]).reshape(-1,3)
def thrown(p,v,age,drag=1.2,g=9.8):
    """Where things thrown from p at speed v are after age seconds, slowed by the air, and how fast they then go."""
    k=np.exp(-drag*age)[:,None];a=age[:,None];return p+v*(1-k)/drag-[0,0,g/2]*a*a,v*k-[0,0,g]*a
def bolt(rng,a,b,r,jag=.12,forks=3):
    """A stroke of lightning from a to b as (points, radii) pairs for tubes(), with some forks that die out."""
    def walk(a,b,j):
        q=np.array([a,b],float)
        for _ in range(5): m=(q[1:]+q[:-1])/2+rng.normal(0,j*np.linalg.norm(q[1]-q[0]),(len(q)-1,3));q=np.insert(q,np.arange(1,len(q)),m,0)
        return q
    a,b=np.array(a,float),np.array(b,float);main=walk(a,b,jag);out=[(main,np.linspace(r,r*.6,len(main)))]
    for i in rng.integers(4,26,forks): q=walk(main[i],main[i]+(b-a)*rng.uniform(.12,.3)+rng.normal(0,.10*np.linalg.norm(b-a),3),jag);out.append((q,np.linspace(r*.5,.02*r,len(q))))
    return out
def ring(c,radius,n,size,density,colour,seed=0,ragged=.05):
    """Dust standing in a ring of the given radius round c, for grade.py's puffs."""
    r=np.random.default_rng(seed);a=2*np.pi*(np.arange(n)+r.uniform(0,.6,n))/n;q=radius*(1+r.normal(0,ragged,n));s=size*r.uniform(.7,1.3,n)
    return [[float(c[0]+x*math.cos(b)),float(c[1]+x*math.sin(b)),float(c[2]+k*.4),float(k),density,*colour] for b,x,k in zip(a,q,s)]
class Wash:
    """A ring of light that runs outward over everything made of the given materials, from one or more centres at once."""
    def __init__(s,centres,mats):
        s.k=[]
        for m,gain in mats:
            q=Nodes(m);pos=q.add('NewGeometry').outputs['Position'];rad,wid=(q.n.new('ShaderNodeValue') for _ in range(2));em=q.add('Emission');total=0
            flat=q.add('VectorMath',operation='MULTIPLY');q.link(pos,flat.inputs[0]);flat.inputs[1].default_value=(1,1,0)
            for x,y in centres:
                d=q.add('VectorMath',operation='DISTANCE');q.link(flat.outputs[0],d.inputs[0]);d.inputs[1].default_value=(x,y,0)
                e=q.math('DIVIDE',q.math('SUBTRACT',d.outputs['Value'],rad.outputs[0]),wid.outputs[0]);total=q.math('ADD',total,q.math('EXPONENT',q.math('MULTIPLY',q.math('MULTIPLY',e,e),-1)))
            pw=q.n.new('ShaderNodeValue');q.link(q.math('MULTIPLY',total,pw.outputs[0]),em.inputs[1]);old=q.out.inputs[0].links[0].from_socket
            ad=q.n.new('ShaderNodeAddShader');q.link(old,ad.inputs[0]);q.link(em.outputs[0],ad.inputs[1]);q.link(ad.outputs[0],q.out.inputs[0]);s.k.append((rad,wid,pw,em,gain))
    def set(s,radius,width,power,colour):
        for r,w,p,e,g in s.k: r.outputs[0].default_value=radius;w.outputs[0].default_value=width;p.outputs[0].default_value=power*g;e.inputs[0].default_value=(*colour,1)
