"""Still for Trailer 1: the paper map under a desk lamp, 0:52.4 into the match."""
import os
import sys,os;sys.path.insert(0,os.getcwd())
import bpy,json,math,sys
import numpy as np
W,H,S,OUT=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene;col=sc.collection
U=.01  # one map unit
def P(x,y,z=0): return (x*U,-y*U,z)
def link(o): col.objects.link(o);return o
def srgb(h): 
    c=[int(h[i:i+2],16)/255 for i in(1,3,5)];return [((v+.055)/1.055)**2.4 if v>.04045 else v/12.92 for v in c]+[1]
def mat(name,color=(.8,.8,.8,1),rough=.6,**k):
    m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value=color;b.inputs['Roughness'].default_value=rough
    for a,v in k.items(): b.inputs[a.replace('_',' ')].default_value=v
    return m
def mesh(name,v,f,m,smooth=False):
    d=bpy.data.meshes.new(name);d.from_pydata(v,[],f);d.materials.append(m)
    if smooth: d.polygons.foreach_set('use_smooth',[True]*len(f))
    return link(bpy.data.objects.new(name,d))
# --- paper: an old map that has been folded and unfolded
x0,y0,w,h=-45,60,1090,740
nx,ny=327,222
gx=np.linspace(0,1,nx+1);gy=np.linspace(0,1,ny+1);X,Y=np.meshgrid(gx,gy)
rng=np.random.default_rng(4)
Z=np.zeros_like(X)
for i in range(7):
    a,b,p,q=rng.uniform(1,5),rng.uniform(1,5),*rng.uniform(0,6.28,2);Z+=.016*np.sin(a*X*3+p)*np.sin(b*Y*2+q)
for c,s in((.275,1),(.5,-1),(.728,1)): Z+=s*.05*np.exp(-np.abs(X-c)*w/38)
for c,s in((.39,-1),(.76,1)): Z+=s*.04*np.exp(-np.abs(Y-c)*h/38)
ed=np.minimum(np.minimum(X,1-X)*w,np.minimum(Y,1-Y)*h);cor=np.hypot(np.minimum(X,1-X)*w,np.minimum(Y,1-Y)*h)
Z+=.10*np.exp(-ed/30)*(.5+.5*np.sin(5*X+3*Y+1))+.2*np.exp(-cor/60)
Z-=Z.min();Z+=.01
# deckled edge
jx=np.interp(gy,np.linspace(0,1,120),rng.normal(0,1.4,120));jy=np.interp(gx,np.linspace(0,1,170),rng.normal(0,1.4,170))
MX=x0+X*w;MY=y0+Y*h;MX[:,0]+=jx;MX[:,-1]-=jx[::-1];MY[0]+=jy;MY[-1]-=jy[::-1]
verts=np.stack([MX*U,-MY*U,Z],-1).reshape(-1,3)
idx=np.arange((nx+1)*(ny+1)).reshape(ny+1,nx+1)
faces=np.stack([idx[1:,:-1],idx[1:,1:],idx[:-1,1:],idx[:-1,:-1]],-1).reshape(-1,4)
pm=mat('paper',rough=.85);nt=pm.node_tree;N=nt.nodes;L=nt.links
uv=N.new('ShaderNodeUVMap');ti=N.new('ShaderNodeTexImage');ti.image=bpy.data.images.load(os.environ['TR']+'/paper_col.png');ti.interpolation='Cubic'
th=N.new('ShaderNodeTexImage');th.image=bpy.data.images.load(os.environ['TR']+'/paper_h.png');th.image.colorspace_settings.name='Non-Color'
bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.45;bu.inputs['Distance'].default_value=.02
B=N['Principled BSDF'];L.new(uv.outputs[0],ti.inputs[0]);L.new(uv.outputs[0],th.inputs[0]);L.new(ti.outputs[0],B.inputs['Base Color']);L.new(th.outputs[0],bu.inputs['Height']);L.new(bu.outputs[0],B.inputs['Normal'])
paper=mesh('paper',verts.tolist(),faces.tolist(),pm,True)
uvl=paper.data.uv_layers.new(name='UVMap');li=np.empty(len(paper.data.loops),int);paper.data.loops.foreach_get('vertex_index',li)
uvs=np.stack([X.ravel(),1-Y.ravel()],-1)[li];uvl.data.foreach_set('uv',uvs.ravel())
def zat(mx,my):
    i=min(ny,max(0,int(round((my-y0)/h*ny))));j=min(nx,max(0,int(round((mx-x0)/w*nx))));return float(Z[i,j])
# --- table: dark walnut
tm=mat('table',rough=.42);nt=tm.node_tree;N=nt.nodes;L=nt.links;B=N['Principled BSDF']
tc=N.new('ShaderNodeTexCoord');mp=N.new('ShaderNodeMapping');mp.inputs['Scale'].default_value=(.09,1.3,1);mp.inputs['Rotation'].default_value=(0,0,.05)
n1=N.new('ShaderNodeTexNoise');n1.inputs['Scale'].default_value=2.2;n1.inputs['Detail'].default_value=12;n1.inputs['Distortion'].default_value=.6
cr=N.new('ShaderNodeValToRGB');cr.color_ramp.elements[0].position=.36;cr.color_ramp.elements[0].color=(.010,.0045,.002,1);cr.color_ramp.elements[1].position=.68;cr.color_ramp.elements[1].color=(.085,.038,.016,1)
b2=N.new('ShaderNodeBump');b2.inputs['Strength'].default_value=.15;b2.inputs['Distance'].default_value=.03
L.new(tc.outputs['Object'],mp.inputs[0]);L.new(mp.outputs[0],n1.inputs['Vector']);L.new(n1.outputs[0],cr.inputs[0]);L.new(cr.outputs[0],B.inputs['Base Color']);L.new(n1.outputs[0],b2.inputs['Height']);L.new(b2.outputs[0],B.inputs['Normal'])
mesh('table',[(-60,-40,0),(60,-40,0),(60,60,0),(-60,60,0)],[(0,1,2,3)],tm)
# --- fleets: painted arrowheads, one solid piece each
FILL={'red':'#bb3933','blue':'#2c5ba6'}
inkm=mat('ink',srgb('#2a2825'),.6,Specular_IOR_Level=.25);wm=mat('white',srgb('#fffaf0'),.7,Specular_IOR_Level=.2)
fm={k:mat(k,srgb(v),.62,Specular_IOR_Level=.25) for k,v in FILL.items()}
font=bpy.data.fonts.load('fraunces.ttf')
K=1.42
def prism(name,pts,z0,z1,m,bev,M):
    n=len(pts);o=mesh(name,[(x*U*K,y*U*K,z) for z in(z0,z1) for x,y in pts],[tuple(range(n))[::-1],tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],m)
    b=o.modifiers.new('b','BEVEL');b.width=bev;b.segments=3;o.matrix_world=M;return o
from mathutils import Matrix,Euler
pieces=json.load(open('pieces.json'))['pieces'];pieces.sort(key=lambda p:p['dep'])
T=.017;NOSE=17*U*K   # thickness, and where a piece touches the paper when it leans on the one behind
for p in pieces:
    behind=any(q['owner']==p['owner'] and abs(q['angle']-p['angle'])<.01 and 0<q['dep']-p['dep']<=4 for q in pieces)
    gap=min([math.hypot(q['x']-p['x'],q['y']-p['y']) for q in pieces if q['owner']==p['owner'] and abs(q['angle']-p['angle'])<.01 and q['dep']>p['dep']] or [99])*U
    tilt=math.asin(T/gap) if behind else 0
    z=zat(p['x'],p['y'])+.006
    M=Matrix.Translation(P(p['x'],p['y'],z))@Euler((0,0,-p['angle']+.03*math.sin(p['dep']*2.3))).to_matrix().to_4x4()@Matrix.Translation((NOSE,0,0))@Euler((0,tilt,0)).to_matrix().to_4x4()@Matrix.Translation((-NOSE,0,0))
    OUTL=[(17,0),(-12,-11),(-8,0),(-12,11)];INN=[(13.6,0),(-9.7,-8.7),(-6.5,0),(-9.7,8.7)]
    prism('a',OUTL,0,.013,inkm,.003,M);prism('b',INN,.008,T,fm[p['owner']],.004,M)
    c=bpy.data.curves.new('t','FONT');c.body=str(p['units']);c.font=font;c.size=13.5*U*K;c.align_x='CENTER';c.align_y='CENTER';c.extrude=.0003;c.materials.append(wm)
    t=link(bpy.data.objects.new('t',c));t.matrix_world=M@Matrix.Translation((-.02,0,T+.0006))@Euler((0,0,p['angle'])).to_matrix().to_4x4()
# --- lamp: a brass desk lamp standing behind the map
lx,ly,lz=json.loads(sys.argv[9])
brass=mat('brass',(.55,.36,.14,1),.28,Metallic=1.0);enamel=mat('enamel',(.012,.05,.035,1),.18,Coat_Weight=1.0)
def lathe(name,prof,m,M,n=72):
    v=[(r*math.cos(2*math.pi*i/n),r*math.sin(2*math.pi*i/n),z) for r,z in prof for i in range(n)]
    f=[(a*n+i,a*n+(i+1)%n,(a+1)*n+(i+1)%n,(a+1)*n+i) for a in range(len(prof)-1) for i in range(n)]
    o=mesh(name,v,f,m,True);o.matrix_world=M;s=o.modifiers.new('s','SOLIDIFY');s.thickness=.03;return o
from mathutils import Vector
head=Vector((lx,ly,lz));aim=Vector(P(380,430))
q=(head-aim).normalized().to_track_quat('Z','Y').to_matrix().to_4x4();HM=Matrix.Translation(head)@q
lathe('shade',[(1.55,-.55),(1.3,-.1),(.95,.35),(.55,.72),(.3,.9),(.28,1.25),(.02,1.3)],enamel,HM)
lathe('rim',[(1.57,-.60),(1.57,-.52)],brass,HM)
bulbm=mat('bulb');bulbm.node_tree.nodes['Principled BSDF'].inputs['Emission Color'].default_value=(1,.72,.42,1);bulbm.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value=26
bpy.ops.mesh.primitive_uv_sphere_add(radius=.34,segments=32,ring_count=16);bb=bpy.context.object;bb.matrix_world=HM@Matrix.Translation((0,0,.12));bb.data.materials.append(bulbm);bb.data.polygons.foreach_set('use_smooth',[True]*len(bb.data.polygons));bb.visible_shadow=False
def rod(a,b,r,m):
    a,b=Vector(a),Vector(b);d=b-a;bpy.ops.mesh.primitive_cylinder_add(radius=r,depth=d.length,vertices=32);o=bpy.context.object
    o.matrix_world=Matrix.Translation((a+b)/2)@d.to_track_quat('Z','Y').to_matrix().to_4x4();o.data.materials.append(m)
top=HM@Vector((0,0,1.2));rod(top,(lx+1.6,ly+2.6,lz+1.8),.07,brass);rod((lx+1.6,ly+2.6,lz+1.8),(lx+1.6,ly+2.6,0),.09,brass)
lathe('foot',[(1.2,0),(1.2,.12),(.9,.24),(.1,.3)],brass,Matrix.Translation((lx+1.6,ly+2.6,0)))
def light(kind,name,loc,tgt,energy,color,**k):
    d=bpy.data.lights.new(name,kind);d.energy=energy;d.color=color
    for a,v in k.items(): setattr(d,a,v)
    o=link(bpy.data.objects.new(name,d));o.location=loc;o.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler();return o
light('SPOT','key',head,aim,float(sys.argv[10]),(1,.77,.5),spot_size=1.75,spot_blend=.75,shadow_soft_size=.32)
light('AREA','moon',(-9,2,7),P(300,430),260,(.45,.6,1),size=6)
wd=bpy.data.worlds.new('w');sc.world=wd;wd.use_nodes=True;wd.node_tree.nodes['Background'].inputs[0].default_value=(.05,.07,.12,1);wd.node_tree.nodes['Background'].inputs[1].default_value=.45
# --- camera
cam=bpy.data.cameras.new('c');co=link(bpy.data.objects.new('c',cam));sc.camera=co
loc=Vector(P(*json.loads(sys.argv[5])[:2],json.loads(sys.argv[5])[2]));tgt=Vector(P(*json.loads(sys.argv[6])));co.location=loc
co.rotation_euler=(tgt-loc).to_track_quat('-Z','Y').to_euler();cam.lens=float(sys.argv[7])
f=[p for p in pieces if p['units']==68][0];foc=Vector(P(f['x'],f['y'],.1));cam.dof.use_dof=True
cam.dof.focus_distance=(foc-loc).dot((co.rotation_euler.to_matrix()@Vector((0,0,-1))));cam.dof.aperture_fstop=float(sys.argv[8]);cam.dof.aperture_blades=8
sc.render.engine='CYCLES';c=sc.cycles;c.samples=S;c.use_denoising=True;c.use_adaptive_sampling=True;c.adaptive_threshold=.015;c.max_bounces=6;c.sample_clamp_indirect=4
sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=.0
sc.render.resolution_x,sc.render.resolution_y=W,H;sc.render.filepath=OUT;sc.render.image_settings.file_format='PNG'
import macgpu;macgpu.go(sc,OUT)
