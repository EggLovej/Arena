"""Shot 11: the actual size of it all. A small map drawn by hand lies on a desk in the morning sun; its last blue circle, at 0, turns red at 2.0 s.
One unit is a centimetre."""
import cv2
from PIL import Image,ImageDraw,ImageFont
from desk_ink import Match
from world import *
DUR=5
FORMAT='PNG'   # a photograph: grade.py leaves its colours alone
PX,SIZE_CM=80,(29.7,21)   # dots per centimetre of the drawing, and the sheet of paper
def on(b): return (b['x']-500)*.0262,(400-b['y'])*.0262
def drawing(m,tick):
    """The map as somebody drew it: pencil roads, coloured circles, numbers by hand. RGB, 0 to 1."""
    W,H=[round(q*PX) for q in SIZE_CM];r=np.random.default_rng(3);page=np.ones((H,W,3),np.float32);px=lambda p:np.stack([W/2+np.asarray(p)[...,0]*PX,H/2-np.asarray(p)[...,1]*PX],-1)
    tooth=cv2.GaussianBlur(r.standard_normal((H,W)).astype(np.float32),(0,0),1.1);tooth/=tooth.std();wash=cv2.resize(cv2.GaussianBlur(r.standard_normal((H//8,W//8)).astype(np.float32),(0,0),4),(W,H),interpolation=cv2.INTER_CUBIC);wash/=wash.std()
    def lay(mask,colour,strength,grain):   # pigment on the paper, caught by its tooth
        nonlocal page;a=np.clip(mask.astype(np.float32)/255*(strength+grain*tooth),0,1)[...,None];page*=1-a*(1-np.array(colour,np.float32))
    def line(pts,w):
        q=np.zeros((H,W),np.uint8);cv2.polylines(q,[np.round(px(pts)*16).astype(np.int32)],False,255,w,cv2.LINE_AA,4);return cv2.GaussianBlur(q,(0,0),.8)
    B=m.bases;R=.74;state=m.at(tick)['bases']
    for a,b,_ in m.roads:
        p,q=np.array(on(B[a])),np.array(on(B[b]));d=(q-p)/np.linalg.norm(q-p);p,q=p+d*R*1.08,q-d*R*1.08;u=np.linspace(0,1,40)[:,None]
        for k in range(2): lay(line(p+(q-p)*u+np.array([-d[1],d[0]])*(.035*np.sin(u*r.uniform(3,8)+r.uniform(0,6))+r.normal(0,.018)),4),(.20,.20,.21),.62,.26)
    font=ImageFont.truetype(os.path.join(HERE,'caveat.ttf'),88)
    for k,b in B.items():
        own,n=state[k][:2];ink={'red':(.74,.10,.07),'blue':(.08,.27,.70),'':(.36,.36,.37)}[own];c=np.array(on(b));a=np.linspace(-.3,2*np.pi+.25,90);e=1+.03*np.sin(2*a+r.uniform(0,6));q=np.zeros((H,W),np.uint8);cv2.circle(q,[int(v) for v in px(c)],int(R*PX*.97),255,-1,cv2.LINE_AA)
        lay(cv2.GaussianBlur(q,(0,0),1.5)*np.clip(1+.35*wash,.4,1.6)/1.6,ink,.50 if own else .22,.05)
        for s in(0,.03): lay(line(c+np.stack([np.cos(a),np.sin(a)],-1)*(R*e-s)[:,None],7),ink,.90,.12)
        im=Image.new('L',(W,H));x,y=px(c);ImageDraw.Draw(im).text((x,y),str(n),font=font,fill=255,anchor='mm',stroke_width=1);lay(np.array(im),(.10,.10,.12),.88,.15)
    return page
def picture(name,a):
    H,W=a.shape[:2];im=bpy.data.images.new(name,W,H);q=np.ones((H,W,4),np.float32);q[...,:3]=a[::-1];im.pixels.foreach_set(q.ravel());im.update();im.pack();return im
def wood():
    """Plain oak boards."""
    m=mat('oak',(.4,.25,.13),.42,Specular_IOR_Level=.35);n=Nodes(m);co=n.add('TexCoord').outputs['Object'];x=n.add('SeparateXYZ',Vector=co);board=n.math('FLOOR',n.math('DIVIDE',x.outputs[1],13.5));pos=n.add('CombineXYZ',X=n.math('ADD',x.outputs[0],n.math('MULTIPLY',board,37)),Y=x.outputs[1],Z=n.math('MULTIPLY',board,5.3)).outputs[0]
    bend=n.add('TexNoise',Vector=n.add('Mapping',Vector=pos,Scale=(.018,.10,1)).outputs[0],Scale=1,Detail=3).outputs[0];rings=n.math('SINE',n.math('MULTIPLY',bend,75));pore=n.add('TexNoise',Vector=n.add('Mapping',Vector=pos,Scale=(.35,7,1)).outputs[0],Scale=1.6,Detail=6).outputs[0]
    v=n.math('ADD',n.math('MULTIPLY',rings,.10),n.math('ADD',pore,n.math('MULTIPLY',n.math('SINE',n.math('MULTIPLY',board,4.1)),.05)));c=n.add('ValToRGB',Fac=v);e=c.color_ramp.elements;e[0].position=.30;e[0].color=(.17,.085,.037,1);e[1].position=.72;e[1].color=(.50,.31,.165,1)
    seam=n.ramp(n.math('ABSOLUTE',n.math('SUBTRACT',n.math('FRACT',n.math('DIVIDE',x.outputs[1],13.5)),.5)),.490,.498,1,.25);mix=n.add('VectorMath',operation='SCALE');n.link(c.outputs[0],mix.inputs[0]);n.link(seam,mix.inputs['Scale']);n.link(mix.outputs[0],n.bsdf.inputs['Base Color']);n.link(n.add('Bump',Strength=.25,Distance=.06,Height=n.math('MULTIPLY',pore,seam)).outputs[0],n.bsdf.inputs['Normal']);return m
def build(sc):
    sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=.55
    s=Solid();s.box((-90,-60,-3),(90,85,0),0);link(bpy.data.objects.new('desk',s.data('desk',[wood()])))
    m=Match();before,after=drawing(m,808),drawing(m,809);w,h=SIZE_CM;u,v=np.meshgrid(np.linspace(0,1,71),np.linspace(0,1,51));r=np.random.default_rng(1)
    z=.03+.10*np.exp(-(1-u)*w/4-v*h/5)*4+.05*np.exp(-u*w/3-(1-v)*h/4)*6+.035*(1+np.sin(3.1*u+2.2*v))+.02*np.sin(7*u-3*v)**2;V=np.stack([(u-.5)*w,(v-.5)*h,z],-1).reshape(-1,3);i=np.arange(71*51).reshape(51,71);F=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)
    pm=mat('paper',(.9,.88,.84),.85,Specular_IOR_Level=.2);n=Nodes(pm);uv=n.add('UVMap').outputs[0];A,B=[n.add('TexImage',image=picture(k,a),interpolation='Cubic') for k,a in(('before',before),('after',after))]
    for q in(A,B): n.link(uv,q.inputs[0])
    spot=np.array(on(m.bases['north_mine']))/SIZE_CM+.5;q=n.add('SeparateXYZ',Vector=uv);d=n.math('SQRT',n.math('ADD',n.math('POWER',n.math('MULTIPLY',n.math('SUBTRACT',q.outputs[0],spot[0]),w),2),n.math('POWER',n.math('MULTIPLY',n.math('SUBTRACT',q.outputs[1],spot[1]),h),2)))
    soak=n.n.new('ShaderNodeValue');creep=n.math('ADD',d,n.math('MULTIPLY',n.math('SUBTRACT',n.add('TexNoise',Vector=n.add('Mapping',Vector=uv,Scale=(w,h,1)).outputs[0],Scale=3.5,Detail=5).outputs[0],.5),.9));wet=n.ramp(n.math('SUBTRACT',creep,soak.outputs[0]),.12,-.12)   # red ink soaking out from the middle of the circle
    mix=n.add('MixRGB');n.link(wet,mix.inputs[0]);n.link(A.outputs[0],mix.inputs[1]);n.link(B.outputs[0],mix.inputs[2]);tint=n.add('MixRGB',blend_type='MULTIPLY');tint.inputs[0].default_value=1;n.link(mix.outputs[0],tint.inputs[1]);tint.inputs[2].default_value=(.88,.855,.80,1);n.link(tint.outputs[0],n.bsdf.inputs['Base Color'])
    n.link(n.add('Bump',Strength=.25,Distance=.02,Height=n.add('TexNoise',Vector=n.add('TexCoord').outputs['Object'],Scale=9,Detail=5).outputs[0]).outputs[0],n.bsdf.inputs['Normal']);sheet=obj('sheet',V,F,[pm],smooth=True,uv=np.stack([u.ravel(),v.ravel()],-1));sheet.rotation_euler=(0,0,math.radians(4))
    pen=pencil(length=2350);R=.38;k=R/62;a=math.radians(74);axis=Vector((math.cos(a),math.sin(a),0));X=Vector((0,0,-1)).cross(axis);pen.matrix_basis=Matrix.Translation((17.4,-8.6,R*math.cos(math.pi/6)))@Matrix((X,(0,0,-1),axis)).transposed().to_4x4()@Matrix.Scale(k,4)   # lying on one of its six sides, its name up
    pen.data.materials[1].node_tree.nodes['Color Ramp'].color_ramp.elements[0].color=(.42,.25,.13,1);pen.data.materials[1].node_tree.nodes['Color Ramp'].color_ramp.elements[1].color=(.72,.50,.30,1)
    c=Solid();c.lathe([(3.1,0),(3.6,.25),(4.05,2),(4.15,9.2),(4.0,9.35),(3.85,9.2),(3.8,2.2),(3.75,7.9),(0.01,7.9)],64,0);mug=link(bpy.data.objects.new('mug',c.data('mug',[mat('glaze',(.60,.66,.66),.16)],True)));mug.location=(-11.5,21.5,0)
    disc=np.linspace(0,2*np.pi,48,endpoint=False);obj('coffee',np.r_[np.c_[3.78*np.cos(disc),3.78*np.sin(disc),0*disc+7.95]]+[-11.5,21.5,0],[list(range(48))],[mat('coffee',(.035,.014,.006),.08)])
    g=np.linspace(-1.75,1.75,30);handle=obj('handle',*tubes([(np.c_[4.0+2.5*np.cos(g)/1,0*g,5.2+2.9*np.sin(g)],np.full(30,.46))],14),mug.data.materials[:],smooth=True);handle.location=mug.location;handle.rotation_euler=(0,0,math.radians(-35))
    wall=Solid()   # the window the sun comes through, out of sight on the left
    for lo,hi in(((-72,-150,0),(-70,30,170)),((-72,98,0),(-70,220,170)),((-72,30,0),(-70,98,27)),((-72,30,84),(-70,98,170)),((-72,68.5,27),(-70,72,84)),((-72,30,53),(-70,98,55.2))): wall.box(lo,hi,0)
    link(bpy.data.objects.new('window',wall.data('window',[mat('wall',(.75,.73,.70),.9)])));light('SUN',(-60,45,45),(0,0,0),5.2,(1,.83,.62),angle=.022);light('AREA',(-68,64,56),(0,5,0),2.6e4,(.72,.86,1),shape='RECTANGLE',size=66,size_y=56);sky_light((.90,.94,1),.42)
    def frame(t):
        soak.outputs[0].default_value=-.45+2.05*smooth(t,1.9,2.36);p=path(t,(0,(5.5,-44,37)),(2.5,(5.2,-40.6,34)),(5,(4.9,-37.6,31.4)));look(p,keys(t,(0,(1.6,3.6,0)),(5,(2.6,3.4,0))),43);focus((5.4,6.4,0),.09);return {}
    return frame
