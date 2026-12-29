"""Blender helpers both trailers share: materials, meshes, lights, camera moves, easing."""
import bpy,math,os
import numpy as np
from mathutils import Matrix,Vector

HERE=os.path.dirname(os.path.abspath(__file__))
WORK=os.environ.get('TR') or os.path.expanduser('~/graphite-trailers/work')   # pictures made or copied by prepare.sh
RED,BLUE=(1,.035,.02),(.05,.32,1)

# --- time
def smooth(t,a=0,b=1):
    """0 before a, 1 after b, eased in between."""
    x=min(1,max(0,(t-a)/(b-a)));return x*x*(3-2*x)
def keys(t,*ks):
    """Value at time t of (time, value) pairs, eased between them; values are numbers or tuples."""
    if t<=ks[0][0]: return ks[0][1]
    for (a,u),(b,v) in zip(ks,ks[1:]):
        if t<=b:
            s=smooth(t,a,b);return tuple(p+(q-p)*s for p,q in zip(u,v)) if isinstance(u,(tuple,list)) else u+(v-u)*s
    return ks[-1][1]
def path(t,*ks):
    """Like keys(), but the camera kind: passes through its points without stopping (Catmull-Rom)."""
    T=[k[0] for k in ks];V=np.array([k[1] for k in ks],float);t=min(T[-1],max(T[0],t));i=min(len(T)-2,max(0,int(np.searchsorted(T,t,'right'))-1))
    m=lambda k:(V[min(k+1,len(T)-1)]-V[max(k-1,0)])/(T[min(k+1,len(T)-1)]-T[max(k-1,0)])
    h=T[i+1]-T[i];s=(t-T[i])/h;return (2*s**3-3*s*s+1)*V[i]+(s**3-2*s*s+s)*h*m(i)+(3*s*s-2*s**3)*V[i+1]+(s**3-s*s)*h*m(i+1)
def shake(t,amount,speed=9,seed=0):
    """Hand-held or impact shake: a small smooth offset (x, y, z)."""
    r=np.random.default_rng(seed);p=r.uniform(0,6.28,(3,3));f=speed*np.array([1,1.7,2.9]);return amount*(np.sin(f*t+p)*np.array([1,.5,.25])).sum(1)

# --- things
def link(o): bpy.context.scene.collection.objects.link(o);return o
def mat(name,color,rough=.6,emit=None,power=0,**k):
    """A plain material; extra arguments set other Principled inputs, with _ for spaces."""
    m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value=(*color[:3],1);b.inputs['Roughness'].default_value=rough
    if emit: b.inputs['Emission Color'].default_value=(*emit,1);b.inputs['Emission Strength'].default_value=power
    for a,v in k.items(): b.inputs[a.replace('_',' ')].default_value=v
    return m
def set_glow(m,power,color=None):
    b=m.node_tree.nodes['Principled BSDF'];b.inputs['Emission Strength'].default_value=power
    if color: b.inputs['Emission Color'].default_value=(*color,1)
def mesh(name,v,f,mats,mi=None,smooth=False,uv=None):
    """Mesh data from numpy arrays or lists of vertices and (equal-sided or mixed) faces; uv is per vertex."""
    d=bpy.data.meshes.new(name);v=np.asarray(v,np.float32)
    if isinstance(f,np.ndarray):
        d.vertices.add(len(v));d.vertices.foreach_set('co',v.ravel());n,k=f.shape;d.loops.add(n*k);d.loops.foreach_set('vertex_index',f.astype(np.int32).ravel())
        d.polygons.add(n);d.polygons.foreach_set('loop_start',np.arange(0,n*k,k,dtype=np.int32));d.update(calc_edges=True)
    else: d.from_pydata(v.tolist(),[],[tuple(int(i) for i in q) for q in f])
    for m in mats: d.materials.append(m)
    if mi is not None: d.polygons.foreach_set('material_index',np.asarray(mi,np.int32))
    if smooth: d.polygons.foreach_set('use_smooth',np.ones(len(d.polygons),bool))
    if uv is not None:
        u=d.uv_layers.new(name='UVMap');li=np.empty(len(d.loops),np.int32);d.loops.foreach_get('vertex_index',li);u.data.foreach_set('uv',np.asarray(uv,np.float32)[li].ravel())
    return d
def obj(name,v,f,mats,mi=None,smooth=False,uv=None): return link(bpy.data.objects.new(name,mesh(name,v,f,mats,mi,smooth,uv)))
def swap(o,data):
    """Gives an object new mesh data and frees the old, for shapes rebuilt every frame."""
    old=o.data;o.data=data
    if not old.users: bpy.data.meshes.remove(old)
class Solid:
    """Collects simple shapes, each with a material slot, into one mesh."""
    def __init__(s): s.v=[];s.f=[];s.m=[]
    def lathe(s,prof,n,m,c=(0,0),sq=(1,1),tilt=None):
        """A turned shape from (radius, height) pairs with n sides, squashed by sq, moved by the matrix tilt."""
        k=len(s.v)
        for r,z in prof:
            for i in range(n):
                p=Vector((c[0]+r*sq[0]*math.cos(2*math.pi*(i+.5)/n),c[1]+r*sq[1]*math.sin(2*math.pi*(i+.5)/n),z));s.v.append(tilt@p if tilt else p)
        for a in range(len(prof)-1):
            for i in range(n): s.f.append((k+a*n+i,k+a*n+(i+1)%n,k+(a+1)*n+(i+1)%n,k+(a+1)*n+i));s.m.append(m)
        s.f.append(tuple(k+(len(prof)-1)*n+i for i in range(n)));s.m.append(m)
    def box(s,lo,hi,m,tilt=None):
        k=len(s.v);q=[Vector((x,y,z)) for z in(lo[2],hi[2]) for y in(lo[1],hi[1]) for x in(lo[0],hi[0])];s.v+=[tilt@p for p in q] if tilt else q
        for q in((0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)): s.f.append(tuple(k+i for i in q));s.m.append(m)
    def limb(s,a,b,r0,r1,m,n=7):
        """A tapered rod from a to b."""
        a,b=Vector(a),Vector(b);d=b-a;s.lathe([(r0,0),(r1,d.length)],n,m,tilt=Matrix.Translation(a)@d.to_track_quat('Z','Y').to_matrix().to_4x4())
    def data(s,name,mats,smooth=False): return mesh(name,[tuple(p) for p in s.v],s.f,mats,s.m,smooth)
def tubes(paths,sides=8):
    """Vertices and faces of many tubes: paths is a list of (points Nx3, radii N)."""
    V=[];F=[];k=0;a=np.arange(sides)*2*np.pi/sides
    for p,r in paths:
        p=np.asarray(p,float);n=len(p);d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9
        up=np.where(np.abs(d[:,2:3])<.95,[[0,0,1.]],[[1.,0,0]]);u=np.cross(d,up);u/=np.linalg.norm(u,axis=1)[:,None]+1e-9;w=np.cross(d,u)
        V.append((p[:,None]+np.broadcast_to(r,(n,))[:,None,None]*(np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None])).reshape(-1,3))
        i=np.arange(n*sides).reshape(n,sides);j=np.roll(i,-1,1);F.append(np.stack([i[:-1],j[:-1],j[1:],i[1:]],-1).reshape(-1,4)+k);k+=n*sides
    return np.concatenate(V),np.concatenate(F)
def balls(centres,radii,seg=14,ring=8):
    """Vertices and faces of many small spheres."""
    t=np.linspace(0,np.pi,ring+1);p=np.arange(seg)*2*np.pi/seg;T,Q=np.meshgrid(t,p,indexing='ij');s=np.stack([np.sin(T)*np.cos(Q),np.sin(T)*np.sin(Q),-np.cos(T)],-1).reshape(-1,3)
    i=np.arange((ring+1)*seg).reshape(ring+1,seg);j=np.roll(i,-1,1);f=np.stack([i[:-1],j[:-1],j[1:],i[1:]],-1).reshape(-1,4)
    c=np.asarray(centres,float);r=np.asarray(radii,float);n=len(c)
    return (c[:,None]+r[:,None,None]*s[None]).reshape(-1,3),(f[None]+(np.arange(n)*len(s))[:,None,None]).reshape(-1,4)
def scatter(points,instance):
    """Puts a copy of the object `instance` on every point; move the returned parent to move them all."""
    p=link(bpy.data.objects.new('points',mesh('points',points,np.zeros((0,3),int),[])));instance.parent=p;p.instance_type='VERTS';p.show_instancer_for_render=False;return p

# --- light and camera
def light(kind,loc,target,energy,color=(1,1,1),**k):
    d=bpy.data.lights.new('l',kind);d.energy=energy;d.color=color
    for a,v in k.items(): setattr(d,a,v)
    o=link(bpy.data.objects.new('l',d));o.location=loc;o.rotation_euler=(Vector(target)-Vector(loc)).to_track_quat('-Z','Y').to_euler();return o
def sky_light(color,power):
    """Even light from all round; the visible sky is painted in grade.py."""
    w=bpy.context.scene.world or bpy.data.worlds.new('w');bpy.context.scene.world=w;w.use_nodes=True;b=w.node_tree.nodes['Background'];b.inputs[0].default_value=(*color,1);b.inputs[1].default_value=power
def look(loc,target,lens=None,roll=0):
    """Points the scene's camera (made on first use) from loc to target; roll in degrees."""
    sc=bpy.context.scene
    if not sc.camera: c=bpy.data.cameras.new('camera');c.clip_start=.02;c.clip_end=40000;sc.camera=link(bpy.data.objects.new('camera',c))
    c=sc.camera;c.rotation_mode='QUATERNION';c.location=loc;c.rotation_quaternion=(Vector(target)-Vector(loc)).to_track_quat('-Z','Y')@Matrix.Rotation(math.radians(roll),3,'Z').to_quaternion()
    if lens: c.data.lens=lens
    return c
def focus(point,fstop):
    c=bpy.context.scene.camera;d=c.data.dof;d.use_dof=True;d.focus_distance=max(.01,(Vector(point)-c.location).dot(c.rotation_quaternion@Vector((0,0,-1))));d.aperture_fstop=fstop

# --- shader nodes
class Nodes:
    """Short names for building a material's node tree: n.add('TexNoise', Scale=3) and n.math('ADD', a, b)."""
    def __init__(s,m): s.t=m.node_tree;s.n=s.t.nodes;s.link=s.t.links.new;s.bsdf=s.n.get('Principled BSDF');s.out=s.n.get('Material Output')
    def add(s,kind,**k):
        q=s.n.new('ShaderNode'+kind)
        for a,v in k.items():
            a=a.replace('_',' ')
            if a in q.inputs: s.put(q.inputs[a],v)
            else: setattr(q,a.replace(' ','_'),v)
        return q
    def put(s,socket,v):
        if isinstance(v,bpy.types.NodeSocket): s.link(v,socket)
        else: socket.default_value=v
    def math(s,op,a,b=None,clamp=False):
        q=s.n.new('ShaderNodeMath');q.operation=op;q.use_clamp=clamp
        for i,v in enumerate((a,b)):
            if v is not None: s.put(q.inputs[i],v)
        return q.outputs[0]
    def ramp(s,v,a,b,c=0,d=1):
        q=s.n.new('ShaderNodeMapRange')
        for i,x in enumerate((v,a,b,c,d)): s.put(q.inputs[i],x)
        return q.outputs[0]
    def grey(s,v):
        q=s.n.new('ShaderNodeCombineColor')
        for i in range(3): s.link(v,q.inputs[i])
        return q.outputs[0]
