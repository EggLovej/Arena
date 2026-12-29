"""Shot 9 (1:05 to 1:12): one circling shot round Instinct's citadel while it changes hands five times and Apex climbs its walls."""
from world import *
from soldiers import crowd
from t2.blows import *
DUR,BLUR=7,True
R,TOP=60,24                                                    # radius of the citadel, height of the rise it stands on
TURNS=((.8,'red',1),(2.2,'blue',1.35),(3.6,'red',1.8),(5.0,'blue',2.4),(6.2,'red',3.3))   # when, whose, how hard
HUE=dict(red=RED,blue=(.10,.42,1))
def rise(r): return TOP*(1-np.clip((np.asarray(r,float)-1.3*R)/170,0,1)**2*(3-2*np.clip((np.asarray(r,float)-1.3*R)/170,0,1)))-.3
def owner(t):
    """Whose the citadel is at time t, since when and how hard it was taken."""
    past=[q for q in TURNS if q[0]<=t+1e-6];return (past[-1][1],t-past[-1][0],past[-1][2]) if past else ('blue',9,0)
def polar(a,r,z=0): return np.array([r*math.cos(a),r*math.sin(a),z])
def sea(kind,sectors,mats,shapes):
    """An army in wedges round the citadel, running at it on a curve; turning the wedges makes them a tide."""
    out=[];rng=np.random.default_rng(11 if kind=='red' else 12);n=2*len(sectors)
    for s in sectors:
        P=[]
        for i,r in enumerate((8.2+.092*np.arange(174))**2):   # thinning out with distance
            if (i+7*s)%29>27: continue
            w=2*math.pi/n;gap=5/r;thin=math.sqrt(r/67);m=int((w-gap)*r/1.35/thin);a=s*w+gap/2+(np.arange(m)+.5)*(w-gap)/m+.0022*(r-84);a=a+rng.normal(0,.3,m)*thin/r;q=r+rng.normal(0,.5,m)*thin;P.append(np.stack([q*np.cos(a),q*np.sin(a),rise(q)],-1))
        out+=army(kind,np.concatenate(P),(s+.5)*2*math.pi/n+.25+math.pi*.78,mats,len(shapes),shapes=shapes)
    return out
def build(sc):
    page(road=False);ground=stone('trampled',.07,.46);r=np.r_[np.linspace(0,1.3*R,4),np.linspace(1.3*R,1.3*R+175,30)];a=np.arange(128)*2*np.pi/128;i=np.arange(len(r)*128).reshape(-1,128);j=np.roll(i,-1,1)
    obj('rise',np.stack([np.outer(r,np.cos(a)),np.outer(r,np.sin(a)),np.outer(rise(r),0*a+1)],-1).reshape(-1,3),np.stack([i[:-1],i[1:],j[1:],j[:-1]],-1).reshape(-1,4),[ground],smooth=True)
    fort=Fortress(0,0,R,'blue',gate=math.radians(-62));fort.o.location.z=TOP;H=.34*R;flags=[]
    for k in range(17):   # banners down the wall between the towers and a ring of them round the spire, each with its angle
        a=math.radians(-62)+2*math.pi*((k+1)/10 if k<9 else (k-8.5)/8);q,h,w,l=(R*1.05,H*.97,8.5,H*.85) if k<9 else (R*.225,H*2.78,6.5,H*.62);f=Banner(*polar(a,q)[:2],h,w,l,'blue',k,z=TOP,heading=a+math.pi/2,wind=1.2);f.root.children[1].hide_render=True;flags.append((f,a))
    mats={k:army_materials(k) for k in HUE};shapes={k:crowd(k,mats[k],'run',6) for k in HUE}
    tide=sea('red',range(0,14,2),mats['red'],shapes['red'])+sea('blue',range(1,14,2),mats['blue'],shapes['blue'])
    wash=Wash([(0,0)],[(ground,.5),(fort.stone,.35)]);swept={k:Wash([(0,0)],list(zip(mats[k],(.25,.5,4)))) for k in HUE}
    apex=Apex();mind=Instinct(centre=(0,0,300),tendrils=26);mind.root.rotation_mode='XYZ'
    hot,ember=mat('strike',(0,0,0),1,(.60,.82,1),6),mat('ember',(0,0,0),1,RED,7);bolts,embers=(link(bpy.data.objects.new(n,bpy.data.meshes.new(n))) for n in('bolts','embers'))
    sun=math.radians(92);light('SUN',(-1000*math.sin(sun),1000*math.cos(sun),330),(0,0,0),3.4,(1,.985,.96),angle=.05);sky_light((.80,.82,.86),.10)
    key=light('AREA',(0,0,0),(0,0,-1),1.2e6,(1,.98,.95),size=90);flash=light('POINT',(0,0,TOP+H*5.5),(0,0,0),0,shadow_soft_size=8);racers=[light('POINT',(0,0,0),(0,0,-1),0,shadow_soft_size=4) for _ in range(2)]
    storm=light('POINT',(0,0,0),(0,0,-1),6e4,(.10,.38,1),shadow_soft_size=30)
    def frame(t):
        who,age,hard=owner(t);hue=HUE[who];decay=math.exp(-age*3.2)
        th=math.radians(path(t,(0,[-112]),(3.5,[-50]),(7,[22]))[0]);D,z,aim=path(t,(0,[185,17,58]),(2.2,[205,24,66]),(4.5,[262,42,90]),(7,[345,60,120]))
        kick=shake(t,1.5*hard*math.exp(-age*4.5)+.25,14,3);cam=polar(th,D,z)+kick;look(cam,np.array([0,0,aim])+kick*1.6,keys(t,(0,21),(4,22),(7,20)),roll=2.0*math.sin(t*.9)+.4*kick[0]);heading=th+math.pi/2
        # the beast: hauls itself up at every red turn, is thrown back a little at every blue one, roars at the last
        up=keys(t,(0,-215),(.75,-190),(1.25,-105),(2.2,-92),(2.6,-108),(3.6,-88),(4.1,-26),(5,-14),(5.35,-30),(6.15,-16),(6.5,6));side=th+math.pi+math.radians(keys(t,(0,-30),(7,13)))
        roar=smooth(t,6.15,6.4);at=polar(side,132-26*roar,TOP+up)+shake(t,.8+3*roar,7,5);b=apex.o;b.location=at;to=np.array(cam)-at;b.rotation_euler=(math.radians(3+7*roar),math.radians(2.5*math.sin(1.7*t)),math.atan2(to[1],to[0])+math.pi/2+math.radians(8*math.sin(.8*t)))
        b.scale=(1.5+.10*roar,)*3;apex.eyes([26+40*roar+22*decay*(who=='red')]*6);apex.mane(.30+.5*roar+.35*decay*(who=='red'))
        c=polar(th+math.pi+math.radians(keys(t,(0,-84),(7,-50))),190,262+8*math.sin(t*.6));mind.root.location=c;mind.root.rotation_euler=(0,0,heading);mind.animate(t,flash=decay*(who=='blue')*min(1,hard/2));storm.location=c-[0,0,70]
        across=np.array([math.cos(heading),math.sin(heading),0]);key.location=polar(th,D*.35,250)+90*across;key.rotation_euler=(Vector(at+[0,0,150])-key.location).to_track_quat('-Z','Y').to_euler()
        # the citadel changes hands: a flash, two lights racing round the wall, the banners turning as they pass
        fort.set_owner(who,2+9*hard*decay);fort.wave(t);run=math.pi*smooth(age,0,.45);flash.data.color=hue;flash.data.energy=5e5*hard**.8*decay
        for s,l in zip((-1,1),racers): l.location=polar(fort_gate+s*run,R*1.22,TOP+H*.7);l.data.color=hue;l.data.energy=2.2e5*hard*(age<.6)*math.exp(-age*2)
        for f,g in flags: f.wave(t);turn=abs((g-fort_gate+math.pi)%(2*math.pi)-math.pi)/math.pi*.45;f.set_owner(owner(t-turn)[0]);set_glow(f.cloth,0.012+.2*hard*math.exp(-abs(age-turn)*7))
        far=R+30+300*(1-math.exp(-1.5*age));glare=1.3*hard**.7*math.exp(-1.9*age);wash.set(far,14+14*age,glare,hue)
        for k in HUE: swept[k].set(far,14+14*age,glare*(1 if k==who else .05),hue)
        for i,p in enumerate(tide): p.rotation_euler=(0,0,.05*t);p.children[0].data=shapes['red' if i<len(tide)//2 else 'blue'][int(i+t*14)%6]
        P=[];V,F=np.zeros((3,3)),np.array([[0,1,2]]);puffs=[]
        if who=='blue' and age<.7:   # lightning, struck anew twelve times a second
            r=np.random.default_rng(int(t*12)+90)
            for i in range(int(1.5+1.5*hard)):
                g=r.uniform(0,2*math.pi);end=polar(g,R*.97,TOP+H*2.1) if i else np.array([0,0,TOP+H*4.6]);P+=bolt(r,c+[*r.uniform(-45,45,2),-30],end,(.6 if i else 1.1)*hard**.4*(1-age),.10)
        swap(bolts,mesh('bolts',*(tubes(P,5) if P else (V,F)),[hot]))
        if who=='red':   # fire out of every tower, and embers
            r=np.random.default_rng(int(hard*10));n=int(260*hard);g=r.integers(0,10,n)*.628+fort_gate+.314;p=np.stack([R*.97*np.cos(g),R*.97*np.sin(g),0*g+TOP+H*1.5],-1);v=r.normal(0,1,(n,3))*[15,15,14]+np.stack([np.cos(g),np.sin(g),0*g+2.0],-1)*r.uniform(8,30,n)[:,None]*hard**.4
            q,v=thrown(p,v,np.full(n,age),1.1);life=np.clip(1.3-age,0,1);V,F=slivers(q,v*.045*life+1e-4,.28*life*r.uniform(.4,1.3,n)+1e-4)
            for i in range(10):
                g=fort_gate+.314+i*.628
                for j in range(2): s=(3+3*j+9*(1-math.exp(-3*age)))*hard**.35;puffs.append([*map(float,polar(g,R*(1.0+.16*j*min(1,age*3)),TOP+H*1.4+16*age*(1+j))),s,.09*math.exp(-2.6*age),*(np.array((1.5,.05,.02))*math.exp(-3.6*age)*min(1.6,hard)+(.03,.012,.011))])
        swap(embers,mesh('embers',V,F,[ember]))
        if hard: lit=.05+.55*decay;puffs+=ring((0,0,float(rise(far))),far,30,(9+20*age)*hard**.3,.05*math.exp(-1.6*age),[.05+lit*x for x in dict(red=RED,blue=(.04,.22,.95))[who]],seed=int(hard*10))
        foot=[[*map(float,polar(side,96+6*(i%2),TOP+4+9*(i%3))+across*(i-4)*22),30,.035,.055,.026,.024] for i in range(9)]   # smoke over the beast's lower edge
        mist=[[*map(float,polar(i*.7+.02*t,150+37*(i%4),6)),28,.012,.16,.16,.165] for i in range(14)]
        mist+=[[*map(float,polar(i*.225,900+150*(i%3),40)),210,.004,.25,.25,.25] for i in range(28)]   # hides the edge of the world
        if roar: mouth=at+[0,0,.40*172*1.6];fwd=to/np.linalg.norm(to);puffs+=[[*map(float,mouth+fwd*(75+90*roar*u)+np.array([0,0,-14*u])),10+34*u*roar,.010*roar*(1-u*.6),.20,.05,.045] for u in(.15,.4,.7,1)]
        az=lambda p:math.degrees(math.atan2(p[0]-cam[0],p[1]-cam[1]));el=lambda p:math.degrees(math.atan2(p[2]-cam[2],math.hypot(p[0]-cam[0],p[1]-cam[1])));blue=1+1.5*decay*hard/3*(who=='blue');red=1+1.2*decay*hard/3*(who=='red')
        return dict(puffs=foot+mist+puffs,sky=dict(base=.05,low=.12,clouds=.7,gap=[-92,14,.62],tints=[[az(c),el(c),20,14,0,.022*blue,.085*blue],[az(at),12,17,10,.05*red,0,0]]),fog=dict(start=150,ceiling=300,grey=.21,gap=.45,width=19),clear=[[*map(float,at+[0,0,130]),130,.6]])
    fort_gate=math.radians(-62);return frame
