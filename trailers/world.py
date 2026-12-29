"""What the shots of Trailer 2 share: a world drawn in graphite where only red and blue are colours.

One unit is a metre. The page is the ground (z = 0), the road runs along +y toward the pencil, Apex and the
red army stand at x < 0, Instinct and the blue army at x > 0."""
import bpy,math,os
import numpy as np
from mathutils import Matrix,Vector,noise
from scene import *

# --- the page
def page(road=True,size=9000):
    """The ground: white paper with, if road, the graphite road the pencil has drawn along x = 0. Returns the object."""
    m=mat('page',(.8,.79,.77),.9);n=Nodes(m);co=n.add('TexCoord').outputs['Object']
    fine=n.add('TexNoise',Vector=co,Scale=.35,Detail=10).outputs[0];broad=n.add('TexNoise',Vector=co,Scale=.06,Detail=12).outputs[0]
    shade=n.ramp(broad,.3,.65,.52,.95)
    if road:
        x=n.add('SeparateXYZ',Vector=co).outputs[0];edge=n.ramp(n.math('ABSOLUTE',n.math('ADD',x,n.math('MULTIPLY',n.math('SUBTRACT',fine,.5),3.2))),2.2,3.6)
        streak=n.add('TexNoise',Vector=n.add('Mapping',Vector=co,Scale=(3.2,.05,1)).outputs[0],Scale=1.4,Detail=8).outputs[0]
        mix=n.add('Mix');n.put(mix.inputs[0],edge);n.put(mix.inputs[2],n.ramp(streak,.35,.75,.012,.075));n.put(mix.inputs[3],shade);shade=mix.outputs[0]
    n.link(n.grey(shade),n.bsdf.inputs['Base Color']);n.link(n.add('Bump',Strength=.5,Distance=.4,Height=fine).outputs[0],n.bsdf.inputs['Normal'])
    s=size;return obj('page',[(-s,-s,0),(s,-s,0),(s,2*s,0),(-s,2*s,0)],np.array([[0,1,2,3]]),[m])
def graphite(name='graphite',lo=.012,hi=.075,scale=1.4,stretch=(1,1,1)):
    """Dark pencil lead with streaks, for roads, walls, craters."""
    m=mat(name,(.03,.03,.03),.55);n=Nodes(m);v=n.add('Mapping',Vector=n.add('TexCoord').outputs['Object'],Scale=stretch).outputs[0]
    q=n.add('TexNoise',Vector=v,Scale=scale,Detail=8).outputs[0];n.link(n.grey(n.ramp(q,.35,.75,lo,hi)),n.bsdf.inputs['Base Color']);n.link(n.add('Bump',Strength=.4,Distance=.2,Height=q).outputs[0],n.bsdf.inputs['Normal']);return m
def stone(name='stone',lo=.10,hi=.42):
    """Pale drawn stone with pencil hatching, for fortresses."""
    m=mat(name,(.3,.3,.3),.85);n=Nodes(m);co=n.add('TexCoord').outputs['Object'];q=n.add('TexNoise',Vector=co,Scale=.35,Detail=10).outputs[0]
    h=n.add('TexNoise',Vector=n.add('Mapping',Vector=co,Scale=(1.6,1.6,.12),Rotation=(.35,.2,0)).outputs[0],Scale=2.2,Detail=6).outputs[0]
    n.link(n.grey(n.math('MULTIPLY',n.ramp(q,.3,.7,lo,hi),n.ramp(h,.35,.6,.45,1.1))),n.bsdf.inputs['Base Color']);n.link(n.add('Bump',Strength=.6,Distance=.3,Height=q).outputs[0],n.bsdf.inputs['Normal']);return m

# --- the pencil
def pencil(R=62,length=2600,stamp=True):
    """A six-sided pencil standing on its point at the origin; R is its half width. Move, tilt or scale the returned object."""
    k=.215;n=192;th=np.arange(n)*2*np.pi/n;hexr=R*math.cos(math.pi/6)/np.cos((th+2*math.pi/3)%(math.pi/3)-math.pi/6);zb=hexr/k;rows=[]
    for t in np.r_[.004,np.linspace(.04,1,30)]: rows.append((t*hexr,t*zb))   # the sharpened cone meets the flats in scallops
    rows+=[(hexr*1.012,zb*1.004),(hexr,np.full(n,float(length)))]
    V=np.concatenate([np.stack([r*np.cos(th),r*np.sin(th),z],-1) for r,z in rows]);F=[];M=[]
    for a in range(len(rows)-1):
        for i in range(n): F.append((a*n+i,a*n+(i+1)%n,(a+1)*n+(i+1)%n,(a+1)*n+i));M.append(2 if a>=len(rows)-3 else (0 if rows[a+1][1][i]<1.19*R else 1))
    s=62/R;wood=mat('wood',(.4,.39,.37),.85);q=Nodes(wood);g=q.add('TexNoise',Vector=q.add('Mapping',Vector=q.add('TexCoord').outputs['Object'],Scale=(.16*s,.16*s,.008*s)).outputs[0],Detail=8).outputs[0]
    v=q.add('ValToRGB',Fac=g);e=v.color_ramp.elements;e[0].position=.3;e[0].color=(.16,.155,.15,1);e[1].position=.7;e[1].color=(.55,.54,.51,1);q.link(v.outputs[0],q.bsdf.inputs['Base Color'])
    p=obj('pencil',V,np.array(F),[mat('lead',(.02,.02,.022),.35),wood,mat('paint',(.022,.022,.025),.35)],M)
    if stamp:
        c=bpy.data.curves.new('stamp','FONT');c.body='GRAPHITE';c.font=bpy.data.fonts.load(os.path.join(HERE,'fraunces.ttf'));c.size=.758*R;c.align_y='CENTER';c.space_character=1.12;c.materials.append(mat('foil',(.75,.74,.70),.5,(1,1,1),.10))
        o=link(bpy.data.objects.new('stamp',c));o.parent=p;o.matrix_local=Matrix.Translation((0,-R*math.cos(math.pi/6)-R*.0242,5.45*R))@Matrix.Rotation(math.pi/2,4,'X')@Matrix.Rotation(math.pi/2,4,'Z')
    return p
def far_pencil():
    """The pencil where it stands in the wide shots: a mountain on the horizon."""
    p=pencil();p.matrix_basis=Matrix.Translation((0,1500,0))@Matrix.Rotation(math.radians(9),4,'Y')@Matrix.Rotation(math.radians(-3),4,'X');return p

# --- armies
def army_materials(kind):
    """[body, trim, glow] for soldiers and banners of 'red' or 'blue'."""
    if kind=='red': return [mat('char',(.010,.010,.011),.5),mat('char2',(.035,.035,.038),.4),mat('rglow',(0,0,0),1,RED,1.7)]
    return [mat('glass',(.010,.045,.19),.14,(.02,.12,.7),.012,Specular_IOR_Level=.9),mat('glass2',(.03,.10,.32),.12,(.05,.25,1),.03),mat('bglow',(0,0,0),1,(.10,.42,1),2.2)]
def soldier(kind,t=0):
    """A distant soldier (about 60 px tall or less) as a Solid, facing +x; t from -1 to 1 varies its stance. Closer soldiers: soldiers.py."""
    b=Solid();lean=Matrix.Rotation(t*.05,4,'X')@Matrix.Rotation(-.06+t*.03,4,'Y')
    if kind=='red':
        b.lathe([(.46,0),(.40,.5),(.30,1.0),(.36,1.35),(.40,1.52),(.17,1.62)],7,0,sq=(.75,1.05));b.lathe([(.15,1.60),(.19,1.75),(.17,1.92),(.03,2.16)],6,0)
        b.box((.15,-.09,1.75),(.20,.09,1.785),2);b.box((-.36,-.02,.25),(-.30,.02,1.5),2)
        b.lathe([(.028,0),(.024,5.2)],4,1,c=(.25,-.52),tilt=lean);b.lathe([(.026,5.15),(.05,5.3),(.004,5.7)],4,2,c=(.25,-.52),tilt=lean)
        b.lathe([(.40,.0),(.40,.05)],6,1,tilt=Matrix.Translation((.38,.36,1.0))@Matrix.Rotation(math.pi/2,4,'Y'))
    else:
        b.lathe([(.20,0),(.17,.5),(.24,.95),(.17,1.1),(.33,1.5),(.13,1.62)],6,0,sq=(.7,1));b.lathe([(.10,1.62),(.17,1.78),(.13,1.98),(.01,2.1)],6,0);b.lathe([(.02,1.05),(.045,1.25),(.01,1.4)],4,2,c=(.19,0))
        b.box((.13,-.09,1.78),(.19,.09,1.83),2);b.lathe([(.024,0),(.020,5.2)],4,1,c=(.22,-.45),tilt=lean);b.lathe([(.022,5.15),(.05,5.3),(.004,5.7)],4,2,c=(.22,-.45),tilt=lean)
        b.lathe([(.36,.0),(.30,.04)],8,1,tilt=Matrix.Translation((.32,.36,1.05))@Matrix.Rotation(math.pi/2,4,'Y'))
    return b
def ranks(kind,N=288,gap=17,near=9,seed=7):
    """Positions of N x N standing soldiers in blocks, as in the wide shots."""
    rng=np.random.default_rng(seed+(kind=='blue'));s=-1 if kind=='red' else 1;i,j=[q.ravel() for q in np.meshgrid(np.arange(N),np.arange(N))]
    x=gap+i*1.32+rng.normal(0,.1,N*N);y=near+j*1.5+rng.normal(0,.1,N*N);x+=1.6*np.sin(y/37)+np.floor(i/24)*3.2;y+=np.floor(j/18)*3.5
    return np.stack([s*x,y,0*x],-1)
def army(kind,points,facing=None,mats=None,variants=6,seed=3,shapes=None):
    """Stands a soldier on every point (thousands are cheap: they are instances). facing is a heading in radians, 0 = +x;
    by default each side faces the other. shapes: optional list of Mesh data to use instead of the distant soldiers.
    Returns the parents, one per variant: move a parent to move its soldiers, swap parent.children[0].data to change pose."""
    mats=mats or army_materials(kind);facing=(0 if kind=='red' else math.pi) if facing is None else facing;pick=np.random.default_rng(seed).integers(0,variants,len(points));out=[]
    for k in range(variants):
        t=(k-(variants-1)/2)/max(1,(variants-1)/2);d=shapes[k%len(shapes)] if shapes else soldier(kind,t).data(kind,mats)
        o=link(bpy.data.objects.new(kind,d));o.rotation_euler=(0,0,facing+t*.16);o.scale=(1,1,.96+.18*k/variants);out.append(scatter(np.asarray(points)[pick==k],o))
    return out
class Banner:
    """A hanging banner with the game's ring; wave(t) moves the cloth. set_owner recolours it."""
    def __init__(s,x,y,h=9,w=2.7,length=5.2,kind='red',seed=0,z=0,heading=0,wind=1):
        s.p=(w,length,h,seed,wind);s.cloth=mat('flag',(0,0,0),.85,RED,.012);s.ring=mat('ring',(.55,.53,.49),.8);s.root=link(bpy.data.objects.new('banner',None));s.root.location=(x,y,z);s.root.rotation_euler=(0,0,heading)
        s.o=link(bpy.data.objects.new('flag',s.shape(0)));b=Solid();b.lathe([(.06,0),(.05,h+.5)],6,0);b.box((-w/2-.15,-.05,h-.05),(w/2+.15,.05,h+.05),0);q=link(bpy.data.objects.new('pole',b.data('pole',[mat('pole',(.02,.02,.02),.5)])))
        for c in(s.o,q): c.parent=s.root
        s.set_owner(kind)
    def shape(s,t):
        w,ln,h,k,wind=s.p;p=2.2*t*wind
        def at(a,c): return np.stack([w*(c-.5)*(1-.1*a)+.25*a*np.sin(k+.7*p),-.42*0+.30*a*wind*np.sin(3.6*a+4*c+k-p),h-ln*a+np.where(a>.99,.16*ln*(1-abs(2*c-1)),0)],-1)
        a,c=np.meshgrid(np.linspace(0,1,17),np.linspace(0,1,13),indexing='ij');v=at(a.ravel(),c.ravel());i=np.arange(17*13).reshape(17,13);f=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)
        th=np.arange(40)*2*np.pi/40;r=np.r_[np.full(40,.27),np.full(40,.205)];q=np.r_[th,th];ringv=at(.40+r*w/ln*np.sin(q),.5+r*np.cos(q));j=np.arange(40);g=np.stack([j,(j+1)%40,(j+1)%40+40,j+40],-1)+len(v)
        side=len(v)+80;V=np.concatenate([v,ringv+[0,-.05,0],ringv+[0,.05,0]]);F=np.concatenate([f,g,g+80]);return mesh('flag',V,F,[s.cloth,s.ring],np.r_[np.zeros(len(f)),np.ones(80)],True)
    def wave(s,t): swap(s.o,s.shape(t))
    def set_owner(s,kind):
        c,e={'red':((.33,.007,.005),RED),'blue':((.007,.06,.36),BLUE),None:((.30,.29,.28),(1,1,1))}[kind];b=s.cloth.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*c,1);b.inputs['Emission Color'].default_value=(*e,1)
def banners(kind,n=46,gap=17,seed=5):
    """The banners standing over an army in the wide shots."""
    r=np.random.default_rng(seed+(kind=='blue'));s=-1 if kind=='red' else 1
    return [Banner(s*(gap+1.5+r.uniform()**1.7*170),48+r.uniform()**1.3*250,r.uniform(8.5,11),r.uniform(2.2,3.2),r.uniform(4.3,6.2),kind,k) for k in range(n)]

# --- a fortress: the game's circle, built in stone
class Fortress:
    """A ring-shaped fortress of radius R at (x, y): wall with battlements, towers, a gate facing `gate` (heading in radians) and
    a keep. Its lights and banners show the owner: 'red', 'blue' or None. rise(s) lifts it out of the page, s from 0 to 1."""
    def __init__(s,x,y,R=40,owner=None,gate=-math.pi/2,seed=0,towers=10):
        s.H=.34*R;H=s.H;b=Solid();rng=np.random.default_rng(seed+11);turn=lambda a:Matrix.Rotation(a,4,'Z')   # materials: 0 stone, 1 dark roofs and slits, 2 the owner's light
        def crown(r,z,n,T=None,h=.10*H):   # a ring of merlons; their size is what tells how big the walls are
            for i in range(n): w=math.pi*r/n*.55;b.box((r*.94-.02*R,-w,z),(r,w,z+h),0,(T or Matrix())@turn(2*math.pi*i/n))
        def windows(r,z,n,T=None,lit=.5,h=.10*H):
            for i in range(n): w=.0055*R;b.box((r*.9,-w,z),(r+.002*R,w,z+h),2 if rng.random()<lit else 1,(T or Matrix())@turn(2*math.pi*(i+.5)/n))
        def tower(a,r,rad,z0,top,n=14,roof=.75*H):
            T=Matrix.Translation((r*math.cos(a),r*math.sin(a),0));b.lathe([(rad*1.18,z0),(rad,z0+(top-z0)*.35),(rad*.94,top-.22*H),(rad*1.2,top-.10*H),(rad*1.2,top)],n,0,tilt=T);crown(rad*1.2,top,9,T,.07*H)
            b.lathe([(rad*1.05,top),(rad*.62,top+roof*.36),(rad*.24,top+roof*.8),(rad*.03,top+roof*1.25)],n,1,tilt=T);b.lathe([(rad*1.215,top-.085*H),(rad*1.215,top-.055*H)],n,2,tilt=T)
            for z in np.arange(z0+.35*H,top-.3*H,.32*H): windows(rad,z,5,T@turn(rng.uniform(0,6)),.45,.085*H)
        n=192;w=math.pi*R/n*1.04
        for i in range(n):   # the outer wall, open at the gate
            a=2*math.pi*i/n;d=(a+math.pi)%(2*math.pi)-math.pi;M=turn(a+gate);gone=abs(d)<.10
            b.box((R*.93,-w,H*.62 if gone else 0),(R,w,H*(1.22 if gone else 1)),0,M)
            if i%2: b.box((R*.985,-w*1.1,H*(1.22 if gone else 1)),(R*1.012,w*1.1,H*(1.34 if gone else 1.10)),0,M)
            b.box((R,-w,H*(1.10 if gone else .90)),(R*1.012,w,H*(1.22 if gone else 1)),0,M);b.box((R,-w,H*.835),(R*1.006,w,H*.858),2,M)
            if gone: continue
            if i%6==0: b.box((R,-w*.8,0),(R*1.035,w*.8,H*.62),0,M);b.box((R,-w*.8,H*.62),(R*1.018,w*.8,H*.9),0,M)   # buttresses
            if i%6==3: b.box((R*.99,-w*.25,H*.45),(R*1.002,w*.25,H*.60),2 if rng.random()<.35 else 1,M)
            if 20<i<64 or 128<i<172: k=(i-20 if i<64 else 172-i)/44;b.box((R*.875,-w,0),(R*.93,w,H*k),0,M)   # stairs up the inside
        for i in range(towers): a=gate+2*math.pi*(i+.5)/towers if i else gate+.17;tower(a,R*.97,R*(.080 if i else .088),0,H*(1.62 if i in(0,) else 1.35+.25*rng.random()))
        tower(gate-.17,R*.97,R*.088,0,H*1.62)
        b.lathe([(R*.40,0),(R*.36,H*.35),(R*.33,H*1.2),(R*.35,H*1.28),(R*.35,H*1.4)],40,0);crown(R*.35,H*1.4,40);b.lathe([(R*.353,H*1.30),(R*.353,H*1.325)],40,2);windows(R*.337,H*.62,22,lit=.3,h=.2*H);windows(R*.332,H*1.0,30,lit=.5)
        for i in range(8): a=gate+math.pi*(i+.5)/4;tower(a,R*.285,R*.045,H*1.3,H*(2.1+.35*(i%2)),10,H*.7)   # a crown of turrets round the keep
        b.lathe([(R*.22,H*1.4),(R*.17,H*2.7),(R*.20,H*2.82),(R*.20,H*2.95)],28,0);crown(R*.20,H*2.95,24,h=.09*H);b.lathe([(R*.203,H*2.85),(R*.203,H*2.88)],28,2)
        for z,q in((1.75,14),(2.1,12),(2.42,12)): windows(R*(.22-.05*(z-1.4)/1.3),H*z,q,lit=.6,h=.14*H)
        b.lathe([(R*.15,H*2.95),(R*.13,H*3.45),(R*.15,H*3.52),(R*.15,H*3.6)],20,0);crown(R*.15,H*3.6,16,h=.07*H);windows(R*.142,H*3.12,10,lit=.7,h=.16*H);b.lathe([(R*.13,H*3.6),(R*.075,H*4.0),(R*.03,H*4.6),(.002*R,H*5.3)],20,1)
        for i in range(4): M=turn(gate+math.pi*(i+.5)/2);b.box((R*.33,-.02*R,H*.86),(R*.94,.02*R,H*.95),0,M);[b.box((R*r-.012*R,-.016*R,0),(R*r+.012*R,.016*R,H*.86),0,M) for r in(.48,.63,.78)]   # bridges from keep to wall
        s.stone=stone();s.trim=mat('trim',(.045,.045,.05),.55);s.glow=mat('fortglow',(.02,.02,.02),1,(1,1,1),0);s.o=link(bpy.data.objects.new('fortress',b.data('fortress',[s.stone,s.trim,s.glow])));s.o.location=(x,y,0);s.R=R
        s.flags=[]
        for a in(gate-.17,gate+.17):
            f=Banner(0,0,H*.62,R*.13,H*.95,None,seed+a,z=0,heading=0);f.root.parent=s.o;f.root.location=(R*1.09*math.cos(a),R*1.09*math.sin(a),H*.6);f.root.rotation_euler=(0,0,a+math.pi/2);f.root.children[1].hide_render=True;s.flags.append(f)   # it hangs from the wall, not from a pole
        s.set_owner(owner)
    def set_owner(s,kind,power=2.0):
        """Whose it is; power is how brightly its lights burn (raise it for a moment when it changes hands)."""
        set_glow(s.glow,power if kind else 0,{'red':RED,'blue':(.10,.42,1),None:(1,1,1)}[kind])
        for f in s.flags: f.set_owner(kind)
    def rise(s,k): s.o.location.z=-(1-k)*s.H*5.4
    def wave(s,t):
        for f in s.flags: f.wave(t)

# --- the giants
EYES=((530,567),(730,567),(307,413),(1057,524),(268,808),(1040,823))   # Apex's eyes on the portrait (1254 px): lion left, lion right, second lion, eagle, snake, wolf
def relief(name,colour,height,alpha,glow=None,size=172,depth=48,step=3,extra=None):
    """A portrait raised into a relief facing -y, standing on z = 0 and centred on x = 0. colour is a picture file (RGBA) and height and alpha
    are arrays of the same square size. extra(nodes, colour texture) may return an emission strength socket. Returns the object."""
    hh=height[::step,::step];aa=alpha[::step,::step];n=hh.shape[0];gx,gy=np.meshgrid(np.arange(n)/(n-1),np.arange(n)/(n-1));V=np.stack([(gx-.5)*size,-hh*depth,(1-gy)*size],-1).reshape(-1,3)
    ii=np.arange(n*n).reshape(n,n);F=np.stack([ii[1:,:-1],ii[1:,1:],ii[:-1,1:],ii[:-1,:-1]],-1).reshape(-1,4);F=F[(np.maximum.reduce([aa[1:,:-1],aa[1:,1:],aa[:-1,1:],aa[:-1,:-1]])>.03).ravel()]
    m=mat(name,(0,0,0),.5);q=Nodes(m);tex=q.add('TexImage',image=bpy.data.images.load(colour));q.link(tex.outputs[0],q.bsdf.inputs['Base Color']);em=q.add('Emission');em.inputs[1].default_value=0
    if extra: extra(q,tex,em)
    ad=q.n.new('ShaderNodeAddShader');q.link(q.bsdf.outputs[0],ad.inputs[0]);q.link(em.outputs[0],ad.inputs[1]);mx=q.n.new('ShaderNodeMixShader');q.link(tex.outputs[1],mx.inputs[0]);q.link(q.add('BsdfTransparent').outputs[0],mx.inputs[1]);q.link(ad.outputs[0],mx.inputs[2]);q.link(mx.outputs[0],q.out.inputs[0])
    return obj(name,V,F,[m],smooth=True,uv=np.stack([gx.ravel(),1-gy.ravel()],-1))
class Apex:
    """The beast. o is its object (172 m tall; scale it freely). eyes(list of six, see EYES) sets how brightly each eye burns: 26 is
    the look of the still, 0 shut. mane(p) sets the glow of the red in its fur (.30 in the still). move(t) brings it to life."""
    def __init__(s,size=172,step=3):
        D=np.load(os.path.join(WORK,'apex.npz'));s.power=[];s.lids=[];s.size=size;s.h=D['h']
        def shine(q,tex,em):
            em.inputs[0].default_value=(*RED,1);c=q.add('SeparateColor');q.link(tex.outputs[0],c.inputs[0]);red=q.math('MAXIMUM',q.math('SUBTRACT',c.outputs[0],c.outputs[1]),0)
            s.fur=q.n.new('ShaderNodeValue');total=q.math('MULTIPLY',red,s.fur.outputs[0]);uv=q.add('SeparateXYZ',Vector=q.add('TexCoord').outputs['UV'])
            mask=q.add('TexImage',image=bpy.data.images.load(os.path.join(WORK,'apex_eyes.png'))).outputs[0];shut=0
            for (x,y),slant in zip(EYES,(.4,-.4,-.5,.3,0,0)):
                v=q.n.new('ShaderNodeValue');s.power.append(v);dx=q.math('SUBTRACT',uv.outputs[0],x/1254);dy=q.math('SUBTRACT',uv.outputs[1],1-y/1254)
                here=q.math('MULTIPLY',mask,q.math('LESS_THAN',q.math('ADD',q.math('POWER',dx,2),q.math('POWER',dy,2)),.0025))
                h=q.n.new('ShaderNodeValue');s.lids.append(h);h=h.outputs[0];slit=q.ramp(q.math('ABSOLUTE',q.math('ADD',dy,q.math('MULTIPLY',dx,slant))),h,q.math('MULTIPLY',h,.5))   # the lids part along the eye's slant
                total=q.math('ADD',total,q.math('MULTIPLY',q.math('MULTIPLY',here,slit),v.outputs[0]));shut=q.math('ADD',shut,q.math('MULTIPLY',here,q.math('SUBTRACT',1,slit)))
            q.link(total,em.inputs[1]);lid=q.add('VectorMath',operation='SCALE');q.link(tex.outputs[0],lid.inputs[0]);q.link(q.math('SUBTRACT',1,shut),lid.inputs['Scale']);q.link(lid.outputs[0],q.bsdf.inputs['Base Color'])
        s.o=relief('apex',os.path.join(WORK,'apex_col.png'),D['h'],D['al'],size=size,depth=48*size/172,step=step,extra=shine);s.o.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.5;s.mane(.30);s.eyes([26]*6)
    def mane(s,p): s.fur.outputs[0].default_value=p
    def eyes(s,p,open=(1,)*6):
        """open, from 0 to 1 for each eye, is how far its lids have parted."""
        for v,x,h,k in zip(s.power,p,s.lids,open): v.outputs[0].default_value=x;h.outputs[0].default_value=1 if k>=1 else .016*k+1e-5
    def at(s,x,y,out=0):
        """Where pixel (x, y) of the portrait is in the world, moved out metres toward the viewer."""
        k=s.h.shape[0]/1254;return s.o.matrix_basis@Vector(((x/1254-.5)*s.size,-s.h[int(y*k),int(x*k)]*48*s.size/172-out,(1-y/1254)*s.size))
    def move(s,t,heads=1,mane=1):
        """Sways the four side heads and streams the mane and smoke at the edges; horns, crown and lion's face stay rigid."""
        d=s.o.data
        if not hasattr(s,'rest'): s.rest=np.empty(len(d.vertices)*3,np.float32);d.vertices.foreach_get('co',s.rest);s.rest=s.rest.reshape(-1,3)
        v=s.rest/s.size;x=v[:,0]+.5;y=1-v[:,2];o=np.zeros_like(v);bone=np.exp(-(((x-.5)/.25)**4+((y-.15)/.24)**4))
        w=np.clip((np.hypot(x-.5,y-.5)-.27)/.2,0,1)**2*(1-bone)*.011*mane;p=2.4*t;o[:,0]=w*np.sin(19*y+7*x-p);o[:,2]=w*np.sin(17*x-6*y-1.3*p+2)
        for i,(a,b,r) in enumerate(((.18,.42,.15),(.87,.44,.13),(.21,.69,.12),(.84,.72,.13))):   # a turn about the neck, with a nod
            g=np.exp(-(((x-a)**2+(y-b)**2)/r**2)**2)*heads;q=.05*math.sin((.9+.13*i)*t+2.1*i);o[:,0]+=g*(q*(y-b)+.006*math.sin(1.1*t+i));o[:,2]+=g*(q*(x-.5)*.5+.007*math.sin(1.4*t+1.7*i));o[:,1]-=g*.02*math.sin(.8*t+1.3*i)
        d.vertices.foreach_set('co',((v+o)*s.size).ravel());d.update()
def far_apex():
    """Apex where it looms over its army in the wide shots."""
    a=Apex();a.o.location=(-168,345,-19);a.o.rotation_euler=(math.radians(4),0,math.radians(24));return a
BRAIN=np.array([74,52,46.])
def brain_shape(path=None):
    """The folded surface of Instinct's mind: unit vertices, ridge strength and faces. Slow to work out, so kept on disk."""
    path=path or os.path.join(WORK,'brain.npz')
    if not os.path.exists(path):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=7,radius=1);o=bpy.context.object;me=o.data;co=np.empty(len(me.vertices)*3);me.vertices.foreach_get('co',co);co=co.reshape(-1,3);rg=np.empty(len(co));f=np.empty(len(me.loops),int);me.loops.foreach_get('vertex_index',f)
        for i,c in enumerate(co):
            v=Vector(c);w=noise.noise_vector(v*1.7)*.5;q=abs(noise.noise((v+w)*3.1));q2=abs(noise.noise((v+w)*6.5+Vector((5,1,2))));rg[i]=q*.75+q2*.25
            s=1+.42*min(q,.4)+.12*min(q2,.3)-math.exp(-(c[1]/.09)**2)*.12*(c[2]>-.2)+.10*noise.noise(v*1.1)
            co[i]=c*s*(1-.22*max(0,-c[2]))
        np.savez(path,co=co.astype(np.float32),ridge=rg.astype(np.float32),f=f.reshape(-1,3));bpy.data.objects.remove(o)
    d=np.load(path);return d['co'],d['ridge'],d['f']
def lightning(way,r,rng,jag=1.0,forks=2):
    """A jagged bolt through the points `way`, with side forks, as paths for tubes(); r is its half width."""
    P=[]
    for a,b in zip(way,way[1:]):
        a,b=np.asarray(a,float),np.asarray(b,float);L=np.linalg.norm(b-a);x=np.linspace(0,1,19)[:,None];w=np.cumsum(rng.normal(0,.05*L*jag,(19,3)),0)/2;w-=w[:1];q=a+(b-a)*x+w-x*w[-1:];P.append((q,r))
        for i in rng.integers(3,15,forks): y=np.linspace(0,1,9)[:,None];d=(b-a)*rng.uniform(.15,.4)+rng.normal(0,.13*L,3);w=np.cumsum(rng.normal(0,.03*L*jag,(9,3)),0)/2;P.append((q[i]+d*y+w-w[:1],r*.55*(1-y[:,0])+.02*r))
    return P
class Instinct:
    """The storm in the shape of a mind, 150 m wide, hanging at `centre`. animate(t) breathes, walks lightning from thought to
    thought and sways the tendrils; power scales all its light. reach: list of ground points (x, y) tendrils must touch;
    with a third number, the tendril comes down on its point from about that height. T[k] may hold 'lift', how far tendril k's tip is
    above the ground, and 'fine', which scales its thickness for close views."""
    def __init__(s,centre=(166,350,96),seed=7,tendrils=58,reach=()):
        s.c=np.array(centre,float);s.rng=np.random.default_rng(seed);r=s.rng;co,ridge,f=brain_shape();s.power=1
        s.shell=mat('shell',(.002,.006,.022),.75,Specular_IOR_Level=.08);q=Nodes(s.shell);cre=q.ramp(q.add('Attribute',attribute_name='ridge').outputs['Fac'],0,.10,1,0);face=q.add('LayerWeight',Blend=.35).outputs['Facing']
        s.level=q.n.new('ShaderNodeValue');s.level.outputs[0].default_value=1;em=q.add('Emission');em.inputs[0].default_value=(.05,.30,1,1);q.link(q.math('MULTIPLY',s.level.outputs[0],q.math('ADD',q.math('MULTIPLY',cre,1.1),q.math('MULTIPLY',q.math('POWER',face,2.6),.55))),em.inputs[1])
        ad=q.n.new('ShaderNodeAddShader');q.link(q.bsdf.outputs[0],ad.inputs[0]);q.link(em.outputs[0],ad.inputs[1]);q.link(ad.outputs[0],q.out.inputs[0])
        s.root=link(bpy.data.objects.new('instinct',None));s.root.location=s.c;b=link(bpy.data.objects.new('mind',mesh('mind',co*BRAIN,f,[s.shell],smooth=True)));b.parent=s.root;b.data.attributes.new('ridge','FLOAT','POINT').data.foreach_set('value',ridge);s.mind=b
        s.node=mat('node',(0,0,0),1,(.30,.66,1),5);s.hot=mat('hot',(0,0,0),1,(.60,.82,1),3.2);s.tend=mat('tend',(.01,.05,.2),.3,(.04,.26,1),.75)
        n=Nodes(s.tend);s.tl=n.n.new('ShaderNodeValue');s.tl.outputs[0].default_value=1;n.link(n.math('MULTIPLY',s.tl.outputs[0],n.math('ADD',n.math('MULTIPLY',n.math('POWER',n.add('LayerWeight',Blend=.5).outputs['Facing'],1.6),1.3),.05)),n.bsdf.inputs['Emission Strength'])
        d=r.normal(size=(150,3));d/=np.linalg.norm(d,axis=1)[:,None];d=d[(d[:,2]>-.45)&(d[:,1]<.35)];cn=co/np.linalg.norm(co,axis=1)[:,None];s.surf=co[np.argmax(d@cn.T,1)]*BRAIN*1.02;P=[]
        for i,p in enumerate(s.surf):
            for j in np.argsort(np.linalg.norm(s.surf-p,axis=1))[1:4]:
                if j>i or r.random()<.3: t=np.linspace(0,1,9)[:,None];P.append(((p*(1-t)+s.surf[j]*t)*(1+.10*np.sin(np.pi*t)),.42))
        s.net=[q for q,_ in P]
        for name,(v,f),m in(('net',tubes(P,6),s.tend),('nodes',balls(s.surf,r.uniform(.9,2.6,len(s.surf))),s.node)): o=link(bpy.data.objects.new(name,mesh(name,v,f,[m],smooth=True)));o.parent=s.root
        s.bolt=link(bpy.data.objects.new('bolt',bpy.data.meshes.new('bolt')));s.legs=link(bpy.data.objects.new('tendrils',bpy.data.meshes.new('tendrils')));s.beads=link(bpy.data.objects.new('beads',bpy.data.meshes.new('beads')));s.bolt.parent=s.root
        s.T=[]
        for k in range(tendrils+len(reach)):
            a=r.uniform(0,2*math.pi);R=math.sqrt(r.uniform(.02,.62));p=np.array([BRAIN[0]*R*math.cos(a),BRAIN[1]*R*math.sin(a),-BRAIN[2]*.6]);e=np.array([.55*p[0]+r.uniform(-88,104),r.uniform(-185,60)])
            mid=np.array([r.normal(0,10),r.normal(0,12),r.uniform(4,30)])
            if k>=tendrils:
                x,y,*h=reach[k-tendrils];e=np.array([x,y])-s.c[:2]
                if h: mid=np.array([*(e-p[:2])*.85,h[0]])
            s.T.append(dict(p=p,e=e,mid=mid,f=r.uniform(5,13,3),q=r.uniform(0,6.3,3),r=r.uniform(.7,2.5),beads=r.uniform(.1,.95,3),v=r.uniform(.25,.8)))
        s.animate(0)
    def animate(s,t,flash=0):
        """flash (0 to 1) adds light for a moment."""
        k=s.power*(1+.12*math.sin(2.1*t)+.08*math.sin(5.3*t+1)+1.5*flash);s.level.outputs[0].default_value=k;s.tl.outputs[0].default_value=k;set_glow(s.node,5*k);set_glow(s.hot,3.2*max(k,.3));s.mind.scale=(1+.010*math.sin(1.3*t),1+.012*math.sin(1.3*t+1),1+.014*math.sin(1.3*t+.5))
        r=np.random.default_rng(int(t*8));front=[i for i in range(len(s.surf)) if s.surf[i][1]<-15];P=[];B=[]   # a new path of lightning eight times a second
        for _ in range(2):
            i,g=r.choice(front,2,replace=False);way=[i]
            while i!=g and len(way)<12:
                D=lambda j:np.linalg.norm(s.surf[j]-s.surf[g]);c=[j for j in front if j not in way and D(j)<D(i)];i=min(c,key=lambda j:np.linalg.norm(s.surf[j]-s.surf[way[-1]])) if c else g;way.append(i)
            for a,b in zip(way,way[1:]): x=np.linspace(0,1,14)[:,None];q=(s.surf[a]*(1-x)+s.surf[b]*x)*(1.05+.06*np.sin(np.pi*x));q[1:-1]+=r.normal(0,1.1,(12,3));P.append((q,.55));B.append(s.surf[b]*1.05)
        v,f=tubes(P or [(np.zeros((3,3))+[[0,0,0],[0,0,.1],[0,0,.2]],.01)],6);bv,bf=balls(B or [(0,0,0)],[1.7]*max(1,len(B)));swap(s.bolt,mesh('bolt',np.concatenate([v,bv]),np.concatenate([f,bf+len(v)]),[s.hot],smooth=True))
        P=[];B=[];R=[];x=np.linspace(0,1,64)[:,None];w=4*x*(1-x);base=np.array(s.root.location)
        for T in s.T:
            a=T['p']+base;e=np.array([*(T['e']+base[:2]),T.get('lift',0)]);m=np.array([a[0]+T['mid'][0],a[1]+T['mid'][1],T['mid'][2]]);q=(1-x)**2*a+2*x*(1-x)*m+x*x*e
            for ax,am in enumerate((7.5,6,3.2)): q[:,ax]+=(w*am*np.sin(x*T['f'][ax]+T['q'][ax]+t*(.5+.1*ax)))[:,0]
            q[:,2]=np.maximum(q[:,2],.1);k=T.get('fine',1);P.append((q,(T['r']+(.12-T['r'])*x[:,0])*k));B.append(q[-1]+[0,0,.6*k]);R.append(.7*k)
            for b in T['beads']: B.append(q[int(((b+t*T['v'])%1)*63)]);R.append((.5+.8*b)*k)   # sparks running down to the ground
        swap(s.legs,mesh('tendrils',*tubes(P,8),[s.tend],smooth=True));swap(s.beads,mesh('beads',*balls(B,R,10,6),[s.node],smooth=True))

# --- the light of the wide shots: a white gap in the clouds behind the pencil, blue from the storm, red from under Apex
def storm_light(k=1):
    """k dims or lifts it all."""
    light('SUN',(30,1000,300),(0,0,0),3.2*k,(1,.985,.96),angle=.05);light('SUN',(-700,-500,420),(0,0,0),.22*k,angle=.3);light('AREA',(60,40,230),(-172,345,80),7e5*k,(1,.98,.95),size=90)
    light('POINT',(176,300,60),(0,0,0),1.8e4*k,(.10,.38,1),shadow_soft_size=30);light('POINT',(-150,295,22),(0,0,0),4e3*k,(1,.05,.025),shadow_soft_size=18);sky_light((.80,.82,.86),.085*k)
def dust_banks():
    """Dust rolling round the feet of the giants in the wide shots, for grade.py's puffs."""
    r=np.random.default_rng(2);return [[float(x+r.normal(0,8)),float(r.uniform(270,330)),float(r.uniform(-2,9)),float(r.uniform(26,40)),.028,*c] for x0,c in((-168,(.055,.022,.020)),(166,(.05,.085,.15))) for x in x0+np.linspace(-95,95,8)]
