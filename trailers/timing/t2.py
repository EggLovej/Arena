"""Still for Trailer 2: the two armies facing off, Apex over one and Instinct over the other,
the pencil standing on the horizon. Writes render passes; t2_post.py adds sky, dust, glow and grain."""
import os
import sys,os;sys.path.insert(0,os.getcwd())
import bpy,math,sys
import numpy as np
from mathutils import Matrix,Euler,Vector
W,H,S,OUT=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene;rng=np.random.default_rng(7)
def link(o): sc.collection.objects.link(o);return o
def mat(name,color,rough=.6,emit=None,power=0,**k):
    m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough
    if emit: b.inputs['Emission Color'].default_value=(*emit,1);b.inputs['Emission Strength'].default_value=power
    for a,v in k.items(): b.inputs[a.replace('_',' ')].default_value=v
    return m
def obj(name,v,f,mats,mi=None,smooth=False):
    d=bpy.data.meshes.new(name);d.from_pydata([tuple(x) for x in v],[],[tuple(x) for x in f])
    for m in mats: d.materials.append(m)
    if mi is not None: d.polygons.foreach_set('material_index',mi)
    if smooth: d.polygons.foreach_set('use_smooth',[True]*len(d.polygons))
    return link(bpy.data.objects.new(name,d))
class B:  # collects simple shapes into one mesh
    def __init__(s): s.v=[];s.f=[];s.m=[]
    def lathe(s,prof,n,m,c=(0,0),sq=(1,1),tilt=None):
        k=len(s.v)
        for r,z in prof:
            for i in range(n):
                p=Vector((c[0]+r*sq[0]*math.cos(2*math.pi*(i+.5)/n),c[1]+r*sq[1]*math.sin(2*math.pi*(i+.5)/n),z));s.v.append(tilt@p if tilt else p)
        for a in range(len(prof)-1):
            for i in range(n): s.f.append((k+a*n+i,k+a*n+(i+1)%n,k+(a+1)*n+(i+1)%n,k+(a+1)*n+i));s.m.append(m)
        s.f.append(tuple(k+(len(prof)-1)*n+i for i in range(n)));s.m.append(m)
    def box(s,lo,hi,m):
        k=len(s.v);s.v+=[Vector((x,y,z)) for z in(lo[2],hi[2]) for y in(lo[1],hi[1]) for x in(lo[0],hi[0])]
        for q in((0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)): s.f.append(tuple(k+i for i in q));s.m.append(m)
# --- soldiers: +x is forward; materials 0 body, 1 trim, 2 glow
def soldier(kind,t):
    b=B();lean=Matrix.Rotation(t*.05,4,'X')@Matrix.Rotation(-.06+t*.03,4,'Y')
    if kind=='red':
        b.lathe([(.46,0),(.40,.5),(.30,1.0),(.36,1.35),(.40,1.52),(.17,1.62)],7,0,sq=(.75,1.05))       # cloak, shoulders
        b.lathe([(.15,1.60),(.19,1.75),(.17,1.92),(.03,2.16)],6,0)                                      # spiked helm
        b.box((.15,-.09,1.75),(.20,.09,1.785),2);b.box((-.36,-.02,.25),(-.30,.02,1.5),2)
        b.lathe([(.028,0),(.024,5.2)],4,1,c=(.25,-.52),tilt=lean);b.lathe([(.026,5.15),(.05,5.3),(.004,5.7)],4,2,c=(.25,-.52),tilt=lean)
        b.lathe([(.40,.0),(.40,.05)],6,1,tilt=Matrix.Translation((.38,.36,1.0))@Matrix.Rotation(math.pi/2,4,'Y'))
    else:
        b.lathe([(.20,0),(.17,.5),(.24,.95),(.17,1.1),(.33,1.5),(.13,1.62)],6,0,sq=(.7,1))
        b.lathe([(.10,1.62),(.17,1.78),(.13,1.98),(.01,2.1)],6,0);b.lathe([(.02,1.05),(.045,1.25),(.01,1.4)],4,2,c=(.19,0))
        b.box((.13,-.09,1.78),(.19,.09,1.83),2)
        b.lathe([(.024,0),(.020,5.2)],4,1,c=(.22,-.45),tilt=lean);b.lathe([(.022,5.15),(.05,5.3),(.004,5.7)],4,2,c=(.22,-.45),tilt=lean)
        b.lathe([(.36,.0),(.30,.04)],8,1,tilt=Matrix.Translation((.32,.36,1.05))@Matrix.Rotation(math.pi/2,4,'Y'))
    return b
RED,BLUE=(1,.035,.02),(.05,.32,1)
rm=[mat('char',(.010,.010,.011),.5),mat('char2',(.035,.035,.038),.4),mat('rglow',(0,0,0),1,RED,1.7)]
bm=[mat('glass',(.010,.045,.19),.14,(.02,.12,.7),.012,Specular_IOR_Level=.9),mat('glass2',(.03,.10,.32),.12,(.05,.25,1),.03),mat('bglow',(0,0,0),1,(.10,.42,1),2.2)]
N=288;GAP=17
def army(kind,side,mats):
    dx,dy=1.32,1.5
    i,j=np.meshgrid(np.arange(N),np.arange(N));x=GAP+i.ravel()*dx+rng.normal(0,.10,N*N);y=9+j.ravel()*dy+rng.normal(0,.10,N*N)
    x+=1.6*np.sin(y/37)+(np.floor(i.ravel()/24)*3.2);y+=np.floor(j.ravel()/18)*3.5   # blocks with lanes between them
    pick=rng.integers(0,6,N*N)
    for k in range(6):
        t=(k-2.5)/2.5;s=soldier(kind,t);o=obj(kind,s.v,s.f,mats,s.m);o.rotation_euler=(0,0,(0 if side<0 else math.pi)+t*.16);o.scale=(1,1,.96+.03*k)
        q=pick==k;p=link(bpy.data.objects.new('pts',bpy.data.meshes.new('pts')));p.data.from_pydata(np.stack([side*x[q],y[q],0*x[q]],-1).tolist(),[],[])
        o.parent=p;p.instance_type='VERTS';p.show_instancer_for_render=False
    return x,y
army('red',-1,rm);army('blue',1,bm)
# --- banners
ringm=mat('ring',(.55,.53,.49),.8);pole=mat('pole',(.02,.02,.02),.5)
for side,c,e in((-1,(.33,.007,.005),RED),(1,(.007,.06,.36),BLUE)):
    fm=mat('flag',c,.85,e,.012)
    for k in range(46):
        x=side*(GAP+1.5+rng.uniform(0,1)**1.7*170);y=48+rng.uniform(0,1)**1.3*250;h=rng.uniform(7,9.5);w=rng.uniform(2.2,3.2);ln=rng.uniform(3.2,4.6)
        ln*=1.35;h+=1.5;wv=lambda a,c:(x+w*(c-.5)*(1-.10*a)+.25*a*math.sin(k),y-.42+.30*a*math.sin(3.6*a+4*c+k),h-ln*a+(.16*ln*(1-abs(2*c-1)) if a>.99 else 0))
        ga,gb=np.linspace(0,1,17),np.linspace(0,1,13);v=[wv(a,c) for a in ga for c in gb]
        obj('flag',v,[(r*13+q,r*13+q+1,r*13+q+14,r*13+q+13) for r in range(16) for q in range(12)],[fm],smooth=True)
        th=np.linspace(0,2*np.pi,41)[:-1];rr=.27;v=[(lambda P:(P[0],P[1]-.05,P[2]))(wv(.40+rad*w/ln*math.sin(t),.5+rad*math.cos(t))) for rad in(rr,rr*.76) for t in th]   # the game's ring for a base
        obj('ring',v,[(q,(q+1)%40,(q+1)%40+40,q+40) for q in range(40)],[ringm])
        b=B();b.lathe([(.06,0),(.05,h+.5)],6,0,c=(x,y));b.box((x-w/2-.15,y-.05,h-.05),(x+w/2+.15,y+.05,h+.05),0);obj('pole',b.v,b.f,[pole],b.m)
# --- the page, with the road the pencil has just drawn
gm=mat('page',(.80,.79,.77),.9);nt=gm.node_tree;Nn=nt.nodes;L=nt.links
tc=Nn.new('ShaderNodeTexCoord');sx=Nn.new('ShaderNodeSeparateXYZ');L.new(tc.outputs['Object'],sx.inputs[0])
n1=Nn.new('ShaderNodeTexNoise');n1.inputs['Scale'].default_value=.35;n1.inputs['Detail'].default_value=10;L.new(tc.outputs['Object'],n1.inputs['Vector'])
def math_(op,a,b): 
    m=Nn.new('ShaderNodeMath');m.operation=op
    for i,q in enumerate((a,b)):
        if isinstance(q,(int,float)): m.inputs[i].default_value=q
        elif q is not None: L.new(q,m.inputs[i])
    return m.outputs[0]
wob=math_('MULTIPLY',math_('SUBTRACT',n1.outputs[0],.5),3.2);ax=math_('ABSOLUTE',math_('ADD',sx.outputs[0],wob),None)
edge=Nn.new('ShaderNodeMapRange');edge.inputs['From Min'].default_value=2.2;edge.inputs['From Max'].default_value=3.6;L.new(ax,edge.inputs[0])
streak=Nn.new('ShaderNodeTexNoise');mp=Nn.new('ShaderNodeMapping');mp.inputs['Scale'].default_value=(3.2,.05,1);L.new(tc.outputs['Object'],mp.inputs[0]);L.new(mp.outputs[0],streak.inputs['Vector']);streak.inputs['Scale'].default_value=1.4;streak.inputs['Detail'].default_value=8
sr=Nn.new('ShaderNodeMapRange');sr.inputs['From Min'].default_value=.35;sr.inputs['From Max'].default_value=.75;sr.inputs['To Min'].default_value=.012;sr.inputs['To Max'].default_value=.075;L.new(streak.outputs[0],sr.inputs[0])
n2=Nn.new('ShaderNodeTexNoise');n2.inputs['Scale'].default_value=.06;n2.inputs['Detail'].default_value=12;L.new(tc.outputs['Object'],n2.inputs['Vector'])
pg=Nn.new('ShaderNodeMapRange');pg.inputs['To Min'].default_value=.52;pg.inputs['To Max'].default_value=.95;pg.inputs['From Min'].default_value=.3;pg.inputs['From Max'].default_value=.65;L.new(n2.outputs[0],pg.inputs[0])
mx=Nn.new('ShaderNodeMix');L.new(edge.outputs[0],mx.inputs[0]);L.new(sr.outputs[0],mx.inputs[2]);L.new(pg.outputs[0],mx.inputs[3])
cc=Nn.new('ShaderNodeCombineColor')
for i in range(3): L.new(mx.outputs[0],cc.inputs[i])
bu=Nn.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.5;bu.inputs['Distance'].default_value=.4;L.new(n1.outputs[0],bu.inputs['Height'])
pb=Nn['Principled BSDF'];L.new(cc.outputs[0],pb.inputs['Base Color']);L.new(bu.outputs[0],pb.inputs['Normal'])
obj('page',[(-9000,-200,0),(9000,-200,0),(9000,14000,0),(-9000,14000,0)],[(0,1,2,3)],[gm])
# --- the pencil, a mountain on the horizon
py,R=1500,62;tiltm=Matrix.Translation((0,py,0))@Matrix.Rotation(math.radians(9),4,'Y')@Matrix.Rotation(math.radians(-3),4,'X')
n=192;th=np.arange(n)*2*np.pi/n;hexr=R*math.cos(math.pi/6)/np.cos((th+2*math.pi/3)%(math.pi/3)-math.pi/6);k=.215
zb=hexr/k;rows=[];tag=[]
for t in np.r_[.004,np.linspace(.04,1,30)]: z=t*zb;rows.append((z*k,z));tag.append(None)   # the sharpened cone meets the flats in scallops
for z in (1.0,2600): rows.append((hexr*(1.012 if z==1 else 1),zb*1.004 if z==1 else np.full(n,2600.)))
V=np.concatenate([np.stack([r*np.cos(th),r*np.sin(th),z],-1) for r,z in rows]);F=[];M=[]
for a in range(len(rows)-1):
    for i in range(n): F.append((a*n+i,a*n+(i+1)%n,(a+1)*n+(i+1)%n,(a+1)*n+i));M.append(2 if a>=len(rows)-3 else (0 if rows[a+1][1][i]<74 else 1))
wood=mat('wood',(.40,.39,.37),.85);nt=wood.node_tree;Nn=nt.nodes;L=nt.links;tc=Nn.new('ShaderNodeTexCoord');mp=Nn.new('ShaderNodeMapping');mp.inputs['Scale'].default_value=(.16,.16,.008);ns=Nn.new('ShaderNodeTexNoise');ns.inputs['Detail'].default_value=8
vr=Nn.new('ShaderNodeValToRGB');vr.color_ramp.elements[0].position=.3;vr.color_ramp.elements[0].color=(.16,.155,.15,1);vr.color_ramp.elements[1].position=.7;vr.color_ramp.elements[1].color=(.55,.54,.51,1)
L.new(tc.outputs['Object'],mp.inputs[0]);L.new(mp.outputs[0],ns.inputs['Vector']);L.new(ns.outputs[0],vr.inputs[0]);L.new(vr.outputs[0],Nn['Principled BSDF'].inputs['Base Color'])
p=obj('pencil',V,F,[mat('lead',(.02,.02,.022),.35),wood,mat('paint',(.022,.022,.025),.35)],M);p.matrix_world=tiltm
c=bpy.data.curves.new('stamp','FONT');c.body='GRAPHITE';c.font=bpy.data.fonts.load('fraunces.ttf');c.size=47;c.align_y='CENTER';c.space_character=1.12;c.materials.append(mat('foil',(.75,.74,.70),.5,(1,1,1),.10))
o=link(bpy.data.objects.new('stamp',c));o.matrix_world=tiltm@Matrix.Translation((0,-R*math.cos(math.pi/6)-1.5,338))@Matrix.Rotation(math.pi/2,4,'X')@Matrix.Rotation(math.pi/2,4,'Z')
# --- Apex: the portrait raised into a relief
D=np.load(os.environ['TR']+'/apex.npz');h,al=D['h'],D['al'];st=3;hh=h[::st,::st];aa=al[::st,::st];n=hh.shape[0];SZ=172.
gx,gy=np.meshgrid(np.arange(n)/(n-1),np.arange(n)/(n-1))
V=np.stack([(gx-.5)*SZ,-hh*48,(1-gy)*SZ],-1).reshape(-1,3)
ii=np.arange(n*n).reshape(n,n);F=np.stack([ii[1:,:-1],ii[1:,1:],ii[:-1,1:],ii[:-1,:-1]],-1).reshape(-1,4)
ok=(np.maximum.reduce([aa[1:,:-1],aa[1:,1:],aa[:-1,1:],aa[:-1,:-1]])>.03).ravel();F=F[ok]
am=mat('apex',(0,0,0),.5);nt=am.node_tree;Nn=nt.nodes;L=nt.links;pb=Nn['Principled BSDF']
ct=Nn.new('ShaderNodeTexImage');ct.image=bpy.data.images.load(os.environ['TR']+'/apex_col.png');et=Nn.new('ShaderNodeTexImage');et.image=bpy.data.images.load(os.environ['TR']+'/apex_eyes.png')
L.new(ct.outputs[0],pb.inputs['Base Color']);L.new(ct.outputs[1],pb.inputs['Alpha'])
sp=Nn.new('ShaderNodeSeparateColor');L.new(ct.outputs[0],sp.inputs[0]);redness=math_('MAXIMUM',math_('SUBTRACT',sp.outputs[0],sp.outputs[1]),0)
em=Nn.new('ShaderNodeEmission');em.inputs[0].default_value=(*RED,1);L.new(math_('ADD',math_('MULTIPLY',redness,.30),math_('MULTIPLY',et.outputs[0],26)),em.inputs[1])
ad=Nn.new('ShaderNodeAddShader');tr=Nn.new('ShaderNodeBsdfTransparent');ms=Nn.new('ShaderNodeMixShader');out=Nn['Material Output']
L.new(pb.outputs[0],ad.inputs[0]);mm=Nn.new('ShaderNodeMixShader');L.new(ct.outputs[1],mm.inputs[0]);L.new(tr.outputs[0],mm.inputs[1]);L.new(em.outputs[0],mm.inputs[2])
L.new(em.outputs[0],ad.inputs[1]);pb.inputs['Alpha'].default_value=1;L.remove(pb.inputs['Alpha'].links[0]);L.new(ct.outputs[1],ms.inputs[0]);L.new(tr.outputs[0],ms.inputs[1]);L.new(ad.outputs[0],ms.inputs[2]);L.new(ms.outputs[0],out.inputs[0]);Nn.remove(mm)
A=obj('apex',V,F,[am],smooth=True);uvl=A.data.uv_layers.new(name='UVMap');li=np.empty(len(A.data.loops),int);A.data.loops.foreach_get('vertex_index',li)
uvl.data.foreach_set('uv',np.stack([gx.ravel(),1-gy.ravel()],-1)[li].ravel())
A.location=(-168,345,-19);A.rotation_euler=(math.radians(4),0,math.radians(24))
# --- Instinct: a storm in the shape of a mind
IC=Vector((166,350,96));RX,RY,RZ=74,52,46
from mathutils import noise
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=7,radius=1);br=bpy.context.object;me=br.data
co=np.empty(len(me.vertices)*3);me.vertices.foreach_get('co',co);co=co.reshape(-1,3);rg=np.empty(len(co))
for i,c in enumerate(co):
    v=Vector(c);w=noise.noise_vector(v*1.7)*.5;q=abs(noise.noise((v+w)*3.1));q2=abs(noise.noise((v+w)*6.5+Vector((5,1,2))))
    fold=math.exp(-(c[1]/.09)**2)*.12*(c[2]>-.2);rg[i]=q*.75+q2*.25
    s=1+.42*min(q,.4)+.12*min(q2,.3)-fold+.10*noise.noise(v*1.1)
    if c[2]<0: s*=1-.22*(-c[2])
    co[i]=c*s
me.vertices.foreach_set('co',(co*np.array([RX,RY,RZ])).ravel());me.polygons.foreach_set('use_smooth',[True]*len(me.polygons));br.location=IC
at=me.attributes.new('ridge','FLOAT','POINT');at.data.foreach_set('value',rg)
sm=mat('shell',(.002,.006,.022),.75,Specular_IOR_Level=.08);nt=sm.node_tree;Nn=nt.nodes;L=nt.links;out=Nn['Material Output'];pb=Nn['Principled BSDF']
lw=Nn.new('ShaderNodeLayerWeight');lw.inputs[0].default_value=.35;ra=Nn.new('ShaderNodeAttribute');ra.attribute_name='ridge'
cre=Nn.new('ShaderNodeMapRange');cre.inputs['From Min'].default_value=.0;cre.inputs['From Max'].default_value=.10;cre.inputs['To Min'].default_value=1;cre.inputs['To Max'].default_value=0;L.new(ra.outputs['Fac'],cre.inputs[0])
em=Nn.new('ShaderNodeEmission');em.inputs[0].default_value=(.05,.30,1,1);L.new(math_('ADD',math_('MULTIPLY',cre.outputs[0],1.1),math_('MULTIPLY',math_('POWER',lw.outputs['Facing'],2.6),.55)),em.inputs[1])
ad=Nn.new('ShaderNodeAddShader');L.new(pb.outputs[0],ad.inputs[0]);L.new(em.outputs[0],ad.inputs[1]);L.new(ad.outputs[0],out.inputs[0]);me.materials.append(sm)
nm=mat('node',(0,0,0),1,(.30,.66,1),5);hm=mat('hot',(0,0,0),1,(.60,.82,1),3.2);tm=mat('tend',(.01,.05,.2),.3,(.04,.26,1),.75)
dirs=rng.normal(size=(150,3));dirs/=np.linalg.norm(dirs,axis=1)[:,None];dirs=dirs[(dirs[:,2]>-.45)&(dirs[:,1]<.35)]
surf=[];cn=co/np.linalg.norm(co,axis=1)[:,None]
for d in dirs: k=np.argmax(cn@d);surf.append(co[k]*np.array([RX,RY,RZ])*1.02)
surf=np.array(surf)
def tube(pts,r0,r1,m,res=3):
    c=bpy.data.curves.new('t','CURVE');c.dimensions='3D';c.bevel_depth=1;c.bevel_resolution=res;s=c.splines.new('POLY');s.points.add(len(pts)-1)
    for i,p in enumerate(pts): s.points[i].co=(*p,1);s.points[i].radius=r0+(r1-r0)*i/(len(pts)-1)
    c.materials.append(m);return link(bpy.data.objects.new('t',c))
def ball(p,r,m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r,segments=20,ring_count=12,location=p);o=bpy.context.object;o.data.materials.append(m);o.data.polygons.foreach_set('use_smooth',[True]*len(o.data.polygons))
I=np.array(IC)
for i,p in enumerate(surf):
    ball(I+p,rng.uniform(.9,2.6),nm);ds=np.linalg.norm(surf-p,axis=1)
    for j in np.argsort(ds)[1:4]:
        if j>i or rng.random()<.3:
            t=np.linspace(0,1,9)[:,None];q=p*(1-t)+surf[j]*t;q*=1+.10*np.sin(np.pi*t);tube(I+q,.42,.42,tm,2)
# lightning walking from thought to thought
front=[k for k in range(len(surf)) if surf[k][1]<-15];cur=min(front,key=lambda k:surf[k][0]);goal=max(front,key=lambda k:surf[k][0]+surf[k][2]);path=[cur]
while cur!=goal and len(path)<12:
    c=[k for k in front if k not in path and np.linalg.norm(surf[k]-surf[goal])<np.linalg.norm(surf[cur]-surf[goal])];cur=min(c,key=lambda k:np.linalg.norm(surf[k]-surf[cur])) if c else goal;path.append(cur)
for a,b_ in zip(path,path[1:]):
    t=np.linspace(0,1,14)[:,None];q=surf[a]*(1-t)+surf[b_]*t;q*=1.05+.06*np.sin(np.pi*t);q[1:-1]+=rng.normal(0,1.1,(12,3));tube(I+q,.55,.55,hm,2);ball(I+surf[b_]*1.05,1.7,hm)
# tendrils trailing over the army
nt=tm.node_tree;Nn=nt.nodes;L=nt.links;lw=Nn.new('ShaderNodeLayerWeight');lw.inputs[0].default_value=.5
L.new(math_('ADD',math_('MULTIPLY',math_('POWER',lw.outputs['Facing'],1.6),1.3),.05),Nn['Principled BSDF'].inputs['Emission Strength'])
for k in range(58):
    a=rng.uniform(0,2*math.pi);r=math.sqrt(rng.uniform(.02,.62));s=np.array([RX*r*math.cos(a),RY*r*math.sin(a),-RZ*.60])+I
    e=np.array([s[0]*.55+.45*I[0]+rng.uniform(-88,104),I[1]+rng.uniform(-185,60),0]);t=np.linspace(0,1,64)[:,None];mid=np.array([s[0]+rng.normal(0,10),s[1]+rng.normal(0,12),rng.uniform(4,30)])
    q=(1-t)**2*s+2*t*(1-t)*mid+t*t*e;w=4*t*(1-t)
    for ax,am in((0,7.5),(1,6),(2,3.2)): q[:,ax]+=(w*am*np.sin(t*rng.uniform(5,13)+rng.uniform(0,6.3)))[:,0]
    q[:,2]=np.maximum(q[:,2],.1);tube(q,rng.uniform(.7,2.5),.12,tm,4);ball(q[-1]+np.array([0,0,.6]),.7,hm)
    for m in rng.integers(8,60,3): ball(q[m],rng.uniform(.5,1.3),nm)
# --- light: a white gap in the clouds behind the pencil, blue from the storm, red from under Apex
def light(kind,loc,tgt,energy,color,**k):
    d=bpy.data.lights.new('l',kind);d.energy=energy;d.color=color
    for a,v in k.items(): setattr(d,a,v)
    o=link(bpy.data.objects.new('l',d));o.location=loc;o.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler();return o
light('SUN',(30,1000,300),(0,0,0),3.2,(1,.985,.96),angle=.05)
light('SUN',(-700,-500,420),(0,0,0),.22,(1,1,1),angle=.3)
light('AREA',(60,40,230),(-172,345,80),7e5,(1,.98,.95),size=90)
light('POINT',(176,300,60),(0,0,0),1.8e4,(.10,.38,1),shadow_soft_size=30)
light('POINT',(-150,295,22),(0,0,0),4e3,(1,.05,.025),shadow_soft_size=18)
wd=bpy.data.worlds.new('w');sc.world=wd;wd.use_nodes=True;wd.node_tree.nodes['Background'].inputs[0].default_value=(.80,.82,.86,1);wd.node_tree.nodes['Background'].inputs[1].default_value=.085
cam=bpy.data.cameras.new('c');co_=link(bpy.data.objects.new('c',cam));sc.camera=co_;co_.location=(0,-14,7.0);cam.lens=25;cam.clip_end=30000
co_.rotation_euler=(math.radians(97.6),0,0)
sc.render.engine='CYCLES';c=sc.cycles;c.samples=S;c.use_denoising=True;c.use_adaptive_sampling=True;c.adaptive_threshold=.02;c.max_bounces=4;c.transparent_max_bounces=12;c.sample_clamp_indirect=3
sc.render.film_transparent=True;vl=sc.view_layers[0];vl.use_pass_position=True;vl.use_pass_emit=True
sc.render.resolution_x,sc.render.resolution_y=W,H;sc.render.filepath=OUT
im=sc.render.image_settings
if hasattr(im,'media_type'): im.media_type='MULTI_LAYER_IMAGE'
im.file_format='OPEN_EXR_MULTILAYER';im.color_depth='32'
import macgpu;macgpu.go(sc,OUT)
