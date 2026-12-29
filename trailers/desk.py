"""Trailer 1's set: the old map on a walnut table under a brass lamp, with the board inked on it and solid arrowheads.

    d=desk(detail=(20,330,190,450))        # in build(sc): makes everything, sets the film look
    d.lamp(1)                              # in frame(t): brightness of the lamp, see switch()
    d.ink(bases=..., clock=...)            # the paper's ink: the arguments of desk_ink.Sheet.ink
    d.arrows(d.match.fleets(T))            # the arrowheads at tick T
    look(P(300,900,3),P(350,420),35);focus(d.on(85,400),2.8)   # camera, from scene.py
    d.play(T)                              # or ink, clock, stamps and arrowheads of the recorded match at tick T, all in one

One Blender unit is 100 map units; P(x, y, z) turns a map position and a height into a place in the scene. The camera
of the approved still is look(P(-50,927,3.33),P(349,423),28.8);focus(d.on(150,475),STILL_FSTOP)."""
import math
import bpy,numpy as np
from mathutils import Euler,Matrix,Vector
from scene import Nodes,Solid,balls,light,link,mat,obj,set_glow,sky_light,smooth
from desk_ink import FILL,HERE,Match,PAPER,Sheet,rgb

U=.01;STILL_FSTOP=.8
K=1.42                                          # arrowheads are this much larger than on the website
THICK=.017;NOSE=17*U*K;LONG=29*U*K              # an arrowhead's thickness, how far its tip is from its middle, its length
LEAN=.16                                        # the steepest slope at which one leans on the next
X0,Y0,X1,Y1=PAPER;W,H=X1-X0,Y1-Y0
WARM=(1,.77,.5)                                 # colour of the lamp's light
def P(x,y,z=0): return x*U,-y*U,z
def linear(h): c=rgb(h)/255;return np.where(c>.04045,((c+.055)/1.055)**2.4,c/12.92)
def switch(t,on=None,off=None):
    """Brightness for lamp(): the filament needs a moment to warm up after `on` and to cool after `off` (seconds)."""
    v=0 if on is None and off is None else 1
    if on is not None: v=0 if t<on else 1-.75*math.exp(-(t-on)/.05)-.25*math.exp(-(t-on)/.35)
    if off is not None and t>=off: v*=.8*math.exp(-(t-off)/.035)+.2*math.exp(-(t-off)/.13)
    return v

class Desk:
    """What desk() returns. .match is the recorded match (desk_ink.Match)."""
    def __init__(s,detail,ppu,detail_ppu,lamp,power):
        s.match=Match();s.sheets=[Sheet(s.match,PAPER,ppu)]+[Sheet(s.match,q,detail_ppu) for q in detail];s.power=power;s.pool={};s.words={};s.motes=[];s.said=None
        s._paper();table();s._lamp(Vector(lamp));s.sky=light('AREA',(-9,2,7),P(300,430),260,(.45,.6,1),size=6)
        s.mote=mat('mote',(1,.95,.85),.9);s.ink_mat=mat('ink',linear('#2a2825'),.6,Specular_IOR_Level=.25);s.white=mat('white',linear('#fffaf0'),.7,Specular_IOR_Level=.2)
        s.font=bpy.data.fonts.load(HERE+'/dejavu-bold.ttf');s.shape={k:s._arrowhead(k) for k in('red','blue')};s.lamp(1)
    # --- paper
    def _paper(s):
        """An old map that has been folded and unfolded, with a deckled edge."""
        nx,ny=327,222;gx,gy=np.linspace(0,1,nx+1),np.linspace(0,1,ny+1);X,Y=np.meshgrid(gx,gy);r=np.random.default_rng(4);Z=np.zeros_like(X)
        for _ in range(7): a,b,p,q=r.uniform(1,5),r.uniform(1,5),*r.uniform(0,6.28,2);Z+=.016*np.sin(a*X*3+p)*np.sin(b*Y*2+q)
        for c,g in((.275,1),(.5,-1),(.728,1)): Z+=g*.05*np.exp(-np.abs(X-c)*W/38)
        for c,g in((.39,-1),(.76,1)): Z+=g*.04*np.exp(-np.abs(Y-c)*H/38)
        x,y=np.minimum(X,1-X)*W,np.minimum(Y,1-Y)*H;Z+=.10*np.exp(-np.minimum(x,y)/30)*(.5+.5*np.sin(5*X+3*Y+1))+.2*np.exp(-np.hypot(x,y)/60);s.Z=Z=Z-Z.min()+.01
        jx=np.interp(gy,np.linspace(0,1,120),r.normal(0,1.4,120));jy=np.interp(gx,np.linspace(0,1,170),r.normal(0,1.4,170));mx,my=X0+X*W,Y0+Y*H;mx[:,0]+=jx;mx[:,-1]-=jx[::-1];my[0]+=jy;my[-1]-=jy[::-1]
        i=np.arange(X.size).reshape(X.shape);f=np.stack([i[1:,:-1],i[1:,1:],i[:-1,1:],i[:-1,:-1]],-1).reshape(-1,4)
        obj('paper',np.stack([mx*U,-my*U,Z],-1).reshape(-1,3),f,[s._paper_mat()],smooth=True,uv=np.stack([X.ravel(),1-Y.ravel()],-1))
    def _paper_mat(s):
        """Shows each sheet's picture where it lies; the sharp one fades into the whole map at its edges. Wet ink is dark, shiny and stands up a little."""
        m=s.paper_mat=mat('paper',(1,1,1),.85);n=Nodes(m);uv=n.add('UVMap').outputs[0];s.pictures=[];colour=wet=height=None
        for q in s.sheets:
            l,t,r,b=q.region;place=n.add('Mapping',Location=((X0-l)/(r-l),(b-Y1)/(b-t),0),Scale=(W/(r-l),H/(b-t),1));n.link(uv,place.inputs['Vector']);pair=[]
            for kind in('ink','relief'):
                im=bpy.data.images.new(kind,q.w,q.h,alpha=True,float_buffer=kind=='relief',is_data=kind=='relief');im.alpha_mode='CHANNEL_PACKED';tex=n.add('TexImage',interpolation='Cubic',extension='EXTEND');tex.image=im;n.link(place.outputs[0],tex.inputs[0]);pair.append((im,tex))
            (im,tex),(re,rtex)=pair;s.pictures.append(im);a=np.ones((q.h,q.w,4),np.float32);a[...,:3]=q.height[::-1,:,None];re.pixels.foreach_set(a.ravel());re.update()
            c,w,h=tex.outputs[0],tex.outputs[1],rtex.outputs[0]
            if colour is None: colour,wet,height=c,w,h;continue
            x=n.add('SeparateXYZ');n.link(place.outputs[0],x.inputs[0]);e=[n.math('ABSOLUTE',n.math('SUBTRACT',x.outputs[i],.5)) for i in(0,1)];k=n.ramp(n.math('MAXIMUM',*e),.5,.47)
            def mix(a,b,kind):
                q=n.add('Mix',data_type=kind);i=[v for v in q.inputs if v.enabled];n.link(k,i[0]);n.link(a,i[1]);n.link(b,i[2]);return next(v for v in q.outputs if v.enabled)
            colour,wet,height=mix(colour,c,'RGBA'),mix(wet,w,'FLOAT'),mix(height,h,'RGBA')
        bump=n.add('Bump',Strength=.45,Distance=.02,Height=height);dome=n.add('Bump',Strength=.5,Distance=.02,Height=wet);n.link(n.math('SUBTRACT',.45,n.math('MULTIPLY',wet,.39)),bump.inputs['Strength']);n.link(bump.outputs[0],dome.inputs['Normal'])
        n.link(colour,n.bsdf.inputs['Base Color']);n.link(dome.outputs[0],n.bsdf.inputs['Normal']);n.link(n.ramp(wet,0,1,.85,.2),n.bsdf.inputs['Roughness']);return m
    def height(s,x,y):
        """How high the paper lies at a map position."""
        i=min(len(s.Z)-1.001,max(0,(y-Y0)/H*(len(s.Z)-1)));j=min(s.Z.shape[1]-1.001,max(0,(x-X0)/W*(s.Z.shape[1]-1)));a,b=int(i),int(j);u,v=i-a,j-b;z=s.Z
        return float((z[a,b]*(1-v)+z[a,b+1]*v)*(1-u)+(z[a+1,b]*(1-v)+z[a+1,b+1]*v)*u)
    def on(s,x,y,z=0): """The place z above the paper at a map position.""";return P(x,y,s.height(x,y)+z)
    def ink(s,**what):
        """Draws the board on the paper for this frame; takes the arguments of desk_ink.Sheet.ink. Drawing the same again costs nothing."""
        if repr(what)==s.said: return
        s.said=repr(what)
        for q,im in zip(s.sheets,s.pictures): im.pixels.foreach_set((q.ink(**what)[::-1].astype(np.float32)/255).ravel());im.update();im.update_tag();s.paper_mat.node_tree.update_tag()
    def play(s,T,speed=1,clock=True,arrows=None,**what):
        """The recorded match at tick T: circles, clock, stamped captures, arrowheads (or the given ones, such as match.moved()).
        speed: match seconds that pass in a second of film."""
        f=s.match.fleets(T) if arrows is None else arrows;s.ink(**{**dict(bases=s.match.at(T)['bases'],clock=clock if isinstance(clock,str) else s.match.clock(T) if clock else None,fleets=f,stamps=s.match.stamps(T,speed)),**what});s.arrows(f)
    # --- arrowheads
    def _arrowhead(s,own):
        q=Solid()
        for m,pts,z0,z1 in((0,[(17,0),(-12,-11),(-8,0),(-12,11)],0,.013),(1,[(13.6,0),(-9.7,-8.7),(-6.5,0),(-9.7,8.7)],.008,THICK)):
            k=len(q.v);n=len(pts);q.v+=[Vector((x*U*K,-y*U*K,z)) for z in(z0,z1) for x,y in pts];q.f+=[tuple(k+i for i in range(n)),tuple(k+i for i in range(2*n-1,n-1,-1))]+[(k+(i+1)%n,k+i,k+i+n,k+(i+1)%n+n) for i in range(n)];q.m+=[m]*(n+2)
        o=link(bpy.data.objects.new(own,q.data(own,[s.ink_mat,mat(own,linear(FILL[own]),.62,Specular_IOR_Level=.25)])));b=o.modifiers.new('b','BEVEL');b.width=.003;b.segments=3
        d=bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()));bpy.data.objects.remove(o);return d
    def _word(s,units):
        if units not in s.words:
            c=bpy.data.curves.new('t','FONT');c.body=str(units);c.font=s.font;c.size=13.5*U*K;c.align_x='CENTER';c.align_y='CENTER';c.extrude=.0003;c.materials.append(s.white);s.words[units]=c
        return s.words[units]
    def _fit(s,units,a):
        """Scale and place along its middle line that keep an upright number on an arrowhead which points at angle a."""
        w,h=4.7*len(str(units)),4.9;corners=[(i*w*math.cos(a)-j*h*math.sin(a),abs(i*w*math.sin(a)+j*h*math.cos(a))) for i in(-1,1) for j in(-1,1)]
        front,back=max(x+y*29/11 for x,y in corners),max(-x-y*4/11 for x,y in corners);k=min(1,27/(front+back))   # the arrowhead is 25 long there; digits are rounder than their box
        return k,(18-k*front-9+k*back)/2*U*K
    def arrows(s,fleets):
        """Places a numbered arrowhead for each of match.fleets(T) (or dicts like them) and hides the rest. They rise out of the
        ink of the circle they leave, sink into the one they reach, lie on the one behind where they crowd, and keep to
        the right when one comes the other way."""
        rise={f['key']:smooth(f['p']*s._seconds(f),0,.16)*smooth((1-f['p'])*s._seconds(f),0,.14) for f in fleets};high={}
        for o,t in s.pool.values(): o.hide_render=t.hide_render=True
        for f in sorted(fleets,key=lambda f:-f['dep']):   # each keeps its own object, which motion blur follows
            if f['key'] not in s.pool: s.pool[f['key']]=link(bpy.data.objects.new('arrow',s.shape['red'])),link(bpy.data.objects.new('number',s._word(1)))
            o,t=s.pool[f['key']];o.hide_render=t.hide_render=False;x,y,a=f['x'],f['y'],f['angle'];tilt=lift=0;gap=lambda q:math.hypot(q['x']-x,q['y']-y)*U
            near=[(gap(q),q['key']) for q in fleets if q['owner']==f['owner'] and (q['a'],q['b'])==(f['a'],f['b']) and q['dep']>f['dep']]
            if near: g,k=min(near);on=(1-smooth(g,LONG*.84,LONG*1.04))*rise[k];tilt=math.asin(min(LEAN,THICK/max(g,.02)))*on;lift=(max(0,THICK-LEAN*g)+high[k])*on
            high[f['key']]=lift;side=11*K*max([(1-smooth(gap(q),LONG,LONG*2.2))*rise[q['key']] for q in fleets if (q['a'],q['b'])==(f['b'],f['a'])],default=0);x-=side*math.sin(a);y+=side*math.cos(a)
            c,v=math.cos(a),math.sin(a);tip,tail=s.height(x+c*17*K,y+v*17*K),s.height(x-c*12*K,y-v*12*K);z=max(s.height(x,y),(tip*12+tail*17)/29)+.006+lift-.032*(1-rise[f['key']])
            M=Matrix.Translation(P(x,y,z))@Euler((0,0,-a+.03*math.sin(f['dep']*2.3))).to_matrix().to_4x4()@Matrix.Rotation(-math.atan2(tip-tail,LONG),4,'Y')@Matrix.Translation((NOSE,0,0))@Matrix.Rotation(tilt,4,'Y')@Matrix.Translation((-NOSE,0,0))
            if o.data!=s.shape[f['owner']]: o.data=s.shape[f['owner']]
            if t.data!=s._word(f['units']): t.data=s._word(f['units'])
            k,x=s._fit(f['units'],a);o.matrix_world=M;t.matrix_world=M@Matrix.Translation((x,0,THICK+.0006))@Matrix.Rotation(a,4,'Z')@Matrix.Scale(k,4)
    def _seconds(s,f): return next(t for a,b,t in s.match.roads if {a,b}=={f['a'],f['b']})
    # --- light
    def _lamp(s,at):
        aim=Vector(P(380,430));M=Matrix.Translation(at)@(at-aim).normalized().to_track_quat('Z','Y').to_matrix().to_4x4();brass=mat('brass',(.55,.36,.14),.28,Metallic=1.0);enamel=mat('enamel',(.012,.05,.035),.18,Coat_Weight=1.0);post=at+Vector((1.6,2.6,0))
        def turned(prof,m,M):
            q=Solid();q.lathe(prof,72,0);q.f.pop();q.m.pop();o=link(bpy.data.objects.new('lamp',q.data('lamp',[m],True)));o.matrix_world=M;b=o.modifiers.new('s','SOLIDIFY');b.thickness=.03
        turned([(1.55,-.55),(1.3,-.1),(.95,.35),(.55,.72),(.3,.9),(.28,1.25),(.02,1.3)],enamel,M);turned([(1.57,-.60),(1.57,-.52)],brass,M);turned([(1.2,0),(1.2,.12),(.9,.24),(.1,.3)],brass,Matrix.Translation((post.x,post.y,0)))
        q=Solid();q.limb(M@Vector((0,0,1.2)),post+Vector((0,0,1.8)),.07,.07,0,32);q.limb(post+Vector((0,0,1.8)),(post.x,post.y,0),.09,.09,0,32);link(bpy.data.objects.new('stand',q.data('stand',[brass],True)))
        s.bulb=mat('bulb',(.8,.8,.8),.6,WARM,0);o=obj('bulb',*balls([(0,0,.12)],[.34],32,16),[s.bulb],smooth=True);o.matrix_world=M;o.visible_shadow=False
        s.key=light('SPOT',at,aim,0,WARM,shadow_soft_size=.32);s.aim(380,430)
    def aim(s,x,y,spread=1.75,blend=.75):
        """Points the lamp's light at a map position; a smaller spread (radians) and a blend of 1 leave a pool of light in the dark."""
        s.key.rotation_euler=(Vector(P(x,y))-s.key.location).to_track_quat('-Z','Y').to_euler();s.key.data.spot_size=spread;s.key.data.spot_blend=blend
    def lamp(s,level,room=1):
        """level 0 (off) to 1 (on): brightness, redder while the filament is cool; room is the strength of the faint blue light of the room."""
        c=min(1,max(0,level))**.6;s.key.data.energy=s.power*max(0,level);s.key.data.color=[a+(b-a)*c for a,b in zip((1,.36,.08),WARM)];set_glow(s.bulb,26*max(0,level),[a+(b-a)*c for a,b in zip((1,.25,.04),(1,.72,.42))]);set_glow(s.mote,.8*max(0,level),(1,.82,.58))
        s.sky.data.energy=260*room;sky_light((.05,.07,.12),.45*room)
    def dust(s,t,centre,size,count=90,radius=.006):
        """Motes drifting through a box of the scene (centre and size in Blender units); call it in every frame. Near the camera they blur into discs."""
        if not s.motes:
            r=np.random.default_rng(12)
            for i in range(3): o=obj('motes',*balls(r.uniform(-.5,.5,(count//3,3))*size,.6*radius*r.uniform(.4,1.3,count//3)**1.5,14,8),[s.mote],smooth=True);o.visible_shadow=False;s.motes.append(o)
        for i,o in enumerate(s.motes): o.location=Vector(centre)+Vector([.10*math.sin(t*(.21+.06*i)+i*2+j) for j in range(3)])+Vector((.03*t*(i-1),.02*t,-.018*t*(i+1)));o.rotation_euler=(.03*t*(i-1),.02*t,.045*t*(1-i))

def table():
    m=mat('table',(0,0,0),.42);n=Nodes(m);p=n.add('Mapping',Scale=(.09,1.3,1),Rotation=(0,0,.05));n.link(n.add('TexCoord').outputs['Object'],p.inputs[0]);w=n.add('TexNoise',Vector=p.outputs[0],Scale=2.2,Detail=12,Distortion=.6).outputs[0]
    c=n.add('ValToRGB');e=c.color_ramp.elements;e[0].position=.36;e[0].color=(.010,.0045,.002,1);e[1].position=.68;e[1].color=(.085,.038,.016,1);n.link(w,c.inputs[0]);n.link(c.outputs[0],n.bsdf.inputs['Base Color']);n.link(n.add('Bump',Strength=.15,Distance=.03,Height=w).outputs[0],n.bsdf.inputs['Normal'])
    obj('table',[(-60,-40,0),(60,-40,0),(60,60,0),(-60,60,0)],[(0,1,2,3)],[m])
def desk(detail=None,ppu=3,detail_ppu=14,lamp=(7.3,1.8,4.4),power=5600):
    """Builds the set and gives the film look; call it in build(sc).

    detail       (left, top, right, bottom) in map units: a part of the paper to draw sharper, for a close-up. Keep it to what the
                 camera sees: about 150 x 100 units at detail_ppu 14 pixels to a unit, 300 x 150 at 8. Or a list of such parts
    lamp, power  where the lamp's head is, and its strength"""
    v=bpy.context.scene.view_settings;v.view_transform='AgX';v.look='AgX - Medium High Contrast';return Desk([detail] if detail and isinstance(detail[0],(int,float)) else detail or [],ppu,detail_ppu,lamp,power)
