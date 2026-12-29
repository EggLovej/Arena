"""0:50 The lamp clicks off. In the moonlight a pencil nobody holds writes GRAPHITE on a blank part of the paper."""
import math
import bpy,numpy as np
from mathutils import Vector
from desk import P,desk,switch
from scene import Nodes,Solid,focus,keys,light,link,look,mat,path,shake,smooth
from t1.writing import PAD,WIDTH,picture
DUR=5;SIZE=(1920,1080);FORMAT='PNG'
X,Y,TALL=262,455,37.5   # map position of the foot of the G, height of a letter in map units

def pencilled():
    """Lays the word over the paper's own colour, shine and relief. Returns the node that holds the time: what is drawn later is not there yet."""
    a=picture();h,w=a.shape[:2];im=bpy.data.images.new('word',w,h,alpha=True,float_buffer=True,is_data=True);im.alpha_mode='CHANNEL_PACKED';im.pixels.foreach_set(a.ravel());im.update()
    n=Nodes(bpy.data.materials['paper']);u=TALL*.01;x,y,_=P(X-PAD*TALL,Y+PAD*TALL);size=(u*(WIDTH+2*PAD),u*(1+2*PAD))
    place=n.add('Mapping',Vector=n.add('TexCoord').outputs['Object'],Location=(-x/size[0],-y/size[1],0),Scale=(1/size[0],1/size[1],1));t=n.add('TexImage',Vector=place.outputs[0],extension='CLIP');t.image=im;c=n.add('SeparateColor',Color=t.outputs[0])
    now=n.add('Value').outputs[0];there=n.ramp(n.math('SUBTRACT',now,c.outputs[1]),0,.03);lead=n.math('MULTIPLY',n.math('MAXIMUM',c.outputs[0],n.math('MULTIPLY',t.outputs[1],.8)),there)
    def over(name,value,by=1):
        i=n.bsdf.inputs[name];q=n.add('Mix',data_type='RGBA');s=[k for k in q.inputs if k.enabled];n.put(s[0],n.math('MULTIPLY',lead,by));n.link(i.links[0].from_socket,s[1]);s[2].default_value=(*(value,)*3,1);n.link(next(k for k in q.outputs if k.enabled),i)
    over('Base Color',.014,.97);over('Roughness',.46);n.link(n.math('MULTIPLY',lead,.35),n.bsdf.inputs['Metallic'])
    n.link(n.add('Bump',Strength=.35,Distance=.012,Height=n.math('SUBTRACT',1,lead),Normal=n.bsdf.inputs['Normal'].links[0].from_socket).outputs[0],n.bsdf.inputs['Normal']);return now
def window(moon,target):
    """The window the moon shines through: the word lies in one pane of light, and below it is shadow for the cards."""
    s=Solid()
    for lo,hi in(((-6,.22),(6,6)),((-6,-.33),(6,-.27)),((-6,-6),(6,-.95)),((-1.0,-6),(-.92,6)),((.92,-6),(1.0,6)),((-6,-6),(-2.4,6)),((2.4,-6),(6,6))): s.box((*lo,0),(*hi,.03),0)
    o=link(bpy.data.objects.new('window',s.data('window',[mat('frame',(0,0,0),1)])));o.location=Vector(moon).lerp(Vector(target),.6);o.rotation_euler=(Vector(target)-Vector(moon)).to_track_quat('-Z','Y').to_euler();o.visible_camera=False
def build(sc):
    mid=X+TALL*WIDTH/2;d=desk(detail=(mid-172,340,mid+172,540),detail_ppu=7);d.ink(bases={},names=(0,0),labels=0,pencil={});now=pencilled();now.node.outputs[0].default_value=0
    target=P(mid,Y-TALL/2);at=(target[0]-1.9,target[1]+7.6,6.4);moon=light('SPOT',at,target,1,(.55,.72,1),spot_size=1.2,spot_blend=.3,shadow_soft_size=.16);window(at,target)
    def frame(t):
        now.node.outputs[0].default_value=t;d.lamp(.2*switch(t,off=0),room=.06+.16*smooth(t,0,3));moon.data.energy=keys(t,(0,500),(1.0,1500),(3.4,4200),(5,4600))
        k=smooth(t,-1,6);d.dust(t,(target[0],target[1]-.6,1.3),(3.5,2,1.4),60,.004)
        far=4.75-.55*k;e=math.radians(60);c=Vector((target[0]-.10+.12*k,target[1]-.05,0));look(c+far*Vector((0,-math.cos(e),math.sin(e)))+Vector(shake(t,.002,3,2)),c,50,-1.2+.6*k);focus(d.on(mid,Y-TALL/2),2.8)
        return dict(vignette=.75,middle=[.5,.47])
    return frame
