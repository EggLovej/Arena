"""Shot 6, 0:45 to 0:49: one blue soldier slides a foot forward; the paper cracks; black; every eye Apex has opens at once."""
from world import *
import soldiers
DUR=4
BLUR=True
CUTS=(2.3,2.8)
CRACK,BEAST=1.5,3000   # when the ground cracks; how far away along x the second picture is
FOOT=np.array([-.62,-.17]);WAY=math.radians(232)   # where the sliding foot stops, and the heading of the crack, toward the camera
def crack(seed=5):
    """The hairline crack from under the foot past the camera, as (points Nx2, half widths, share of the way at which it starts)."""
    r=np.random.default_rng(seed);n=120;s=np.linspace(0,1,n);turn=np.cumsum(r.normal(0,.32,n));turn-=np.linspace(turn[0],turn[-1],n);side=.05*turn*np.minimum(1,12*s)+r.normal(0,.007,n);c,q=math.cos(WAY),math.sin(WAY);main=np.stack([FOOT[0]+.03+6*s*c-side*q,FOOT[1]+.05+6*s*q+side*c],-1);out=[(main,.007+.012*s,0)]
    for i in(8,15,21,28,36,45,58,70):   # side cracks
        k=r.integers(7,15);a=WAY+r.choice((-1,1))*r.uniform(.45,1.0);step=np.cumsum(np.stack([np.cos(a+r.normal(0,.45,k)),np.sin(a+r.normal(0,.45,k))],-1)*r.uniform(.03,.10,(k,1)),0);out.append((np.r_[main[i:i+1],main[i]+step],np.linspace(.010,.001,k+1),i/n))
    return out
def slit(lines,s,lift,m):
    """The part of the crack that is open when it has run the share s of its way: a black gap and the raised edges of the torn paper."""
    V=[];F=[];M=[]
    for p,w,a in lines:
        k=(s-a)/.35 if a else s
        if k<=0: continue
        n=max(2,int(math.ceil(min(1,k)*len(p))));p=p[:n];w=np.minimum(w[:n],.003+.05*np.maximum(0,k-np.linspace(0,1,len(w))[:n]));d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9;q=np.stack([-d[:,1],d[:,0]],-1);w=w[:,None]
        for a0,z0,a1,z1,mi in((-1,.004,1,.004,0),(1,1,2.6,0,1),(-1,1,-2.6,0,1)):
            j=sum(map(len,V));up=lambda z:np.full((n,1),.004) if z==.004 else .0015+z*lift*w*(.6+.4*np.sin(np.arange(n)*1.9))[:,None]
            V+=[np.c_[p+q*w*a0,up(z0)],np.c_[p+q*w*a1,up(z1)]];i=np.arange(n-1);F.append(np.stack([i,i+1,i+n+1,i+n],-1)+j);M+=[mi]*(n-1)
    return mesh('crack',np.concatenate(V),np.concatenate(F),m,M) if V else mesh('crack',np.zeros((3,3)),np.array([[0,1,2]]),m)
def build(sc):
    page(False);mats=army_materials('blue');mats[0].node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.35;one=link(bpy.data.objects.new('one',soldiers.hero('blue',mats,'slide',0)));one.rotation_euler=(0,0,math.pi);r=np.random.default_rng(6)
    pts=np.array([[i*1.7+(j%2)*.1,j*1.35+(.0 if i else 0),0] for i in range(14) for j in range(-16,17) if (i,j)!=(0,0)],float)+np.r_['1',r.normal(0,.05,(461,2)),np.zeros((461,1))]
    army('blue',pts,mats=mats,variants=5,shapes=[soldiers.hero('blue',mats,'stand',.2*i,i) for i in range(5)])
    gap=link(bpy.data.objects.new('crack',bpy.data.meshes.new('crack')));ink=[mat('void',(.001,.001,.001),1),mat('edge',(.86,.85,.83),.9)];lines=crack()
    chips=[]
    for i in range(70):   # flakes of paper thrown up along the crack
        b=Solid();b.box((-1,-.6,-.06),(1,.6,.06),0);k=r.uniform(.004,.016);s=r.uniform(0,.8);p=lines[0][0][int(s*119)];o=link(bpy.data.objects.new('flake',b.data('flake',[ink[1]])));chips.append((o,Vector((*p,0)),k,.16*s,Vector((r.normal(0,.35),r.normal(0,.35),r.uniform(.5,1.9))),Vector(r.normal(size=3)).normalized(),r.uniform(5,30)))
    light('SUN',(160,900,260),(0,0,0),3.4,(1,.985,.96),angle=.05);light('SUN',(-700,-500,420),(0,0,0),.35,angle=.3);sky_light((.80,.82,.86),.09);light('AREA',(6,2,6),(0,0,.3),260,(.10,.38,1),size=5);light('AREA',(-2.6,.3,1.1),(-.4,-.1,.15),38,(.8,.9,1),size=.7)
    a=Apex();a.o.location=(BEAST,0,-85);light('AREA',(BEAST-150,30,190),(BEAST,0,10),2.2e5,(1,.98,.95),size=30);light('AREA',(BEAST+140,-60,-60),(BEAST,0,0),1.2e5,RED,size=40);first=[o for o in sc.objects if o.location.x<BEAST-500];second=[a.o]
    def frame(t):
        k=t>=CUTS[1]
        for o in first: o.hide_render=k
        for o in second: o.hide_render=not k
        if not k:
            p=keys(t,(0,0),(.25,.02),(1.38,1));swap(one,soldiers.hero('blue',mats,'slide',p));s=min(1,max(0,(t-CRACK)/.20));swap(gap,slit(lines,s,.9,ink));u=t-CRACK
            for o,at,size,wait,v,axis,spin in chips: h=max(0,u-wait);z=v.z*h-4.9*h*h;o.matrix_basis=Matrix.Translation(at+Vector((v.x*h,v.y*h,max(.004,z) if h else -1)))@Matrix.Rotation(spin*min(h,v.z/4.9),4,axis)@Matrix.Scale(size,4)
            q=np.array(path(t,(0,(-2.25,-2.35,.42)),(1.4,(-1.95,-1.95,.33)),(2.3,(-1.88,-1.86,.32))))+shake(t,.003+.05*math.exp(-6*max(0,u))*(u>0),13);look(q,(-.34,.35,.34-.10*smooth(t,.2,1.45)-.14*smooth(t,1.5,2.1)),30);focus((-.45,-.2,.2),1.8)
            puffs=[[float(FOOT[0]-.05*i),float(FOOT[1]+.06*math.sin(i*2)),.03,.05+.05*p,.5*p*(1-smooth(t,1.2,1.5)),.6,.6,.6] for i in range(4)]
            if u>0: puffs+=[[*map(float,(*lines[0][0][i],.03+.35*u)),float(.05+.45*u),float(.09*math.exp(-3*u)*(s*120>i)),.62,.61,.6] for i in range(0,60,5)]
            return dict(puffs=puffs,dark=float(t>=CUTS[0]),soft=14,fog=dict(start=3.6,density=1/11,floor=.4,low=1,height=2,grey=.36,gap=.6,width=30,ceiling=0),sky=dict(base=.22,gap=[15,30,.6],tints=[[60,6,30,8,0,.03,.13]]),exposure=1.1)
        u=t-CUTS[1];wide=keys(u,(0,0),(.05,0),(.17,1.5),(.45,1))+.10*math.sin(9*u)*smooth(u,.4,.6);z=30*u*u;a.o.matrix_basis=Matrix.Translation((BEAST,-z,-85+2*u))@Matrix.Rotation(.10+.05*u,4,'X');a.eyes([95*wide]*2+[70*wide]*4);a.mane(.02+.10*wide)
        q=np.array([BEAST,-270,4.])+shake(t,.25+1.2*math.exp(-6*u)*(u>.05),8);look(q,(BEAST,0,6),30)
        return dict(glow=.4+1.5*wide,soft=6,fog=dict(density=0,ceiling=0,grey=.012),sky=dict(base=-.3,low=0,clouds=0,gap=[0,8,0],tints=[]),vignette=.8,hatch=.3,
            puffs=[[float(BEAST+x),-60.-z,float(-62+8*math.sin(x)),34.,.012,.10,.012,.008] for x in(-90,-45,0,45,90)])
    return frame
