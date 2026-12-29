"""Shot 3: the western gate at night. Behind the wall something far bigger rises, and opens its eyes one by one."""
from world import *
from soldiers import crowd,hero
DUR=9
WALL=64   # radius of the fortress
OPEN=(3.0,3.75,4.9,5.4,5.9,6.3)   # when each eye of world.EYES opens
COLD=(.80,.86,1)
def build(sc):
    r=np.random.default_rng(3);page();fort=Fortress(0,WALL,WALL,'red',seed=4)
    d=fort.o.data;co=np.empty(len(d.vertices)*3);d.vertices.foreach_get('co',co);co=co.reshape(-1,3);co[np.hypot(co[:,0],co[:,1])<.86*WALL]=0,0,-60;d.vertices.foreach_set('co',co.ravel())   # no keep: the beast stands in its place
    obj('soot',[(-700,-300,.02),(-7,-300,.02),(-7,-12,.02),(-700,-12,.02),(7,-300,.02),(700,-300,.02),(700,-12,.02),(7,-12,.02),(-700,-12,.02),(700,-12,.02),(700,700,.02),(-700,700,.02)],np.arange(12).reshape(3,4),[graphite('soot',.02,.10,.05)])   # trampled dark, so that only the road is pale
    gate=Solid();gate.box((-7,-1,0),(-.18,1,14),0);gate.box((.18,-1,0),(7,1,14),0);gate.box((-7,.6,0),(7,1,14),1)
    for z in(2,6,10): gate.box((-7,-1.3,z),(-.18,-1,z+.6),0);gate.box((.18,-1.3,z),(7,-1,z+.6),0)
    seam=mat('seam',(0,0,0),1,RED,3);link(bpy.data.objects.new('gate',gate.data('gate',[graphite('iron'),seam]))).location=(0,1,0)
    apex=Apex(200)
    # ranks either side of the road, in blocks, backs to us
    i,j=[q.ravel() for q in np.meshgrid(np.arange(126),np.arange(120))];x=7+i*1.5+np.floor(i/14)*3.4;y=-14-j*2.05-np.floor(j/20)*6;P=np.stack([x,y,0*x],-1);P=np.concatenate([P,(P*[1,-1,1])[x>WALL+18]]);P=np.concatenate([P,P*[-1,1,1]]);P=P+np.stack([*r.normal(0,.11,(2,len(P))),np.zeros(len(P))],-1)
    mats=army_materials('red');near=(P[:,1]<-232)&(np.abs(P[:,0])<34);army('red',P[~near],math.pi/2,mats,shapes=crowd('red',mats,'stand',6));army('red',P[near],math.pi/2,mats,shapes=[hero('red',mats,'stand',k/6,k) for k in range(6)])
    flags=[Banner(s*(26.3+48*k),-22-34*n-9*k,9.5,2.7,5.4,'red',seed=n+k) for n in range(6) for k in(0,1) for s in(-1,1)]
    # light: a cold moon behind the wall for rims, a front light only for the end, and the eyes
    light('SUN',(60,300,170),(0,0,0),.36,COLD,angle=.08);sky_light((.7,.75,.9),.012)
    rims=[light('AREA',(s*240,190,150),(0,100,95),1,COLD,size=60) for s in(-1,1)];top=light('AREA',(0,215,330),(0,90,120),1,COLD,size=80);front=light('AREA',(-190,-120,230),(0,80,85),1,(1,.97,.93),size=90)
    spill=[light('SPOT',(0,0,0),(0,0,-1),1,RED,spot_size=1.5,spot_blend=1,shadow_soft_size=3) for _ in range(2)];face=[light('POINT',(0,0,0),(0,0,-1),1,RED,shadow_soft_size=2.5) for _ in OPEN]
    mist=[(r.uniform(-130,130),r.uniform(-255,-5),r.uniform(7,15),r.uniform(0,6.3)) for _ in range(80)];foot=[(q,r.uniform(20,60),r.uniform(26,40),r.uniform(0,6.3)) for q in np.linspace(-110,110,12)]
    ember=mat('ember',(0,0,0),1,RED,7);E=np.stack([r.uniform(-150,150,420),r.uniform(-255,60,420),r.uniform(0,95,420)],-1);er=r.uniform(.05,.20,420);ep=r.uniform(0,6.3,(420,2));sparks=link(bpy.data.objects.new('embers',bpy.data.meshes.new('embers')))
    def frame(t):
        breath=math.sin(2*math.pi*(t-.4)/2.9);a=apex.o;a.location=(0,84,keys(t,(-2,-112),(3,-33),(9.5,5))+1.8*breath);a.rotation_euler=(math.radians(keys(t,(0,3),(9,10))+.6*breath),0,math.radians(1.2*math.sin(.45*t)));apex.move(t)
        lid=[smooth(t,o-.04,o+(.8 if k<2 else .5))**1.3 for k,o in enumerate(OPEN)];burn=[l*(1+.10*math.sin(9*t+k)+.06*math.sin(23*t+2*k)+.9*math.exp(-3*max(0,t-OPEN[k]-.5))) for k,l in enumerate(lid)]
        apex.eyes([30*b for b in burn],lid);awake=(burn[0]+burn[1])/2;apex.mane(.02+.20*awake*smooth(t,3,7))
        for l,(x,y),b,k in zip(face,EYES,burn,(1,1,.5,.5,.3,.2)): l.location=apex.at(x,y+12,9);l.data.energy=max(1,2.6e4*b*k)
        for l,(x,y),b in zip(spill,EYES,burn):
            l.location=apex.at(x,y,14);l.rotation_euler=(Vector((l.location.x*.6,-150,0))-l.location).to_track_quat('-Z','Y').to_euler();l.data.energy=max(1,9e6*b)
        for l in rims: l.data.energy=keys(t,(0,5e5),(3,7e5),(5,1.5e6),(9,2.2e6))
        top.data.energy=keys(t,(0,5e5),(3,8e5),(9,2.2e6));front.data.energy=keys(t,(4.2,1),(8.5,5e5))
        fort.wave(t)
        for f in flags: f.wave(t)
        look(path(t,(-1,(1.5,-282,2.6)),(3,(1.2,-274,4)),(6.5,(.5,-262,11)),(10,(0,-246,19))),path(t,(-1,(0,0,33)),(3,(0,0,55)),(6.5,(0,0,76)),(10,(0,0,100))),keys(t,(0,28),(3.4,27),(9.4,46)))
        q=E.copy();q[:,2]=(q[:,2]+(2+36*er)*t)%95;q[:,:2]+=2.2*np.sin(.7*t+ep)+[1.1*t,0];size=np.minimum(er*(1-q[:,2]/110)*(.35+.65*awake),.0011*np.linalg.norm(q-np.array(sc.camera.location),axis=1))   # none may fill the lens
        swap(sparks,mesh('embers',*balls(q,size,6,4),[ember]))
        g=.022+.012*awake;R=lambda k:(g+k*.055*awake,g*.95,g)
        puffs=[[x+3*math.sin(.2*t+p)+1.2*t,y,1+1.2*math.sin(.3*t+p),w,.014,*R(math.exp(-(x/60)**2)*.8)] for x,y,w,p in mist]
        puffs+=[[x+4*math.sin(.17*t+p),y,12+4*math.sin(.25*t+p),w,.022,*R(.35)] for x,y,w,p in foot]
        puffs+=[[k*x,y,4,45,.03,.03,.022,.024] for k in(-1,1) for x,y in((95,45),(150,90),(220,140),(300,200),(400,260))]   # night over the open ground beside the fortress
        for n in range(5):   # the breath: slow puffs from the lion's muzzle
            s=t-(.9+2.9*n)-1.2
            if 0<s<4:
                m=apex.at(635,735,6)
                for k in(-1,0,1): puffs.append([m.x+k*(5+4*s),m.y-9*s**.8-3,m.z-5*s+2*k*k,7+7*s,.05*smooth(s,0,.35)*(1-s/4),(.03+.30*awake*math.exp(-.8*s)),.035,.035])
        return dict(puffs=puffs,exposure=1.05,vignette=.6,sky=dict(base=.018,low=.02,clouds=.45,gap=[0,20,.05],tints=[[0,16,30,17,.075+.03*awake,.006,.005]]),fog=dict(start=90,density=1/1400,grey=.03,gap=.05,low=1.2),clear=[[0,80,100,120,.5]])
    return frame
