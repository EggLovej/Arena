"""Shot 8 (0:57 to 1:05): the clash, in four pictures with black cards between them: two waves of runners burst on each
other; the same from inside; lightning runs down three canyon roads; three fortresses turn red in one heartbeat."""
from world import *
from soldiers import crowd,hero
from t2.blows import *
DUR,BLUR,CUTS=8,True,(1.5,2,3.5,4,5.5,6)
MELEE,VALLEY=np.array([0,2000,0.]),np.array([0,5000,0.])   # where the second picture and the last two stand
SPEED,PACE=9,7.5   # metres per second, in the melee and (a little slowed) in the first picture
FORTS=((-128,112),(4,196),(134,104));FALL=(6.54,6.5,6.54)   # three fortresses, and when each turns red
ROADS=[np.array([path(u,*[(i/(len(k)-1),(*p,0)) for i,p in enumerate(k)])[:2] for u in np.linspace(0,1,120)]) for k in(((10,-430),(-40,-250),(-95,-110),(-104,10),(-126,74)),((22,-430),(20,-240),(-14,-90),(26,40),(4,158)),((36,-430),(92,-260),(88,-120),(140,-20),(133,66)))]
def group(make):
    """What make() returns, and the objects it adds, so that a picture can show or hide them together."""
    old=set(bpy.data.objects);r=make();return r,[o for o in bpy.data.objects if o not in old]
def burst(seed,at,push,age,n,force):
    """Splinters of one body, age seconds after it broke: their middles and directions."""
    r=np.random.default_rng(seed);p=at+r.normal(0,1,(n,3))*[.16,.16,.42];v=push+r.normal(0,1,(n,3))*force+[0,0,force*.55];q,v=thrown(p,v,np.full(n,age),1.6)
    a,b=r.normal(size=(2,n,3));w=r.uniform(6,24,n)[:,None]*age;d=a*np.cos(w)+b*np.sin(w);d/=np.linalg.norm(d,axis=1)[:,None]
    q[:,2]=np.maximum(q[:,2],.03);return q,d*(r.uniform(.08,.5,n)**1.3*1.5)[:,None],r.uniform(.012,.045,n)
class Debris:
    """All the splinters in the air at one time, black or blue; one mesh of each, made anew every frame."""
    def __init__(s):
        s.mats=[mat('soot',(.012,.012,.013),.35),mat('splinter',(.03,.14,.55),.08,(.05,.30,1),.55,Specular_IOR_Level=.9)];s.o=[link(bpy.data.objects.new('debris',bpy.data.meshes.new('debris'))) for _ in s.mats]
    def show(s,black,blue):
        for o,m,parts in zip(s.o,s.mats,(black,blue)):
            v,f=slivers(*(np.concatenate(q) for q in zip(*parts))) if parts else (np.zeros((3,3))-9,np.array([[0,1,2]]));swap(o,mesh('debris',v,f,[m]))
def smoke(at,age,size,blue,seed):
    """The dust a body leaves: a puff that jumps out and thins."""
    r=np.random.default_rng(seed);c=(.05,.13,.42) if blue else (.022,.020,.020);s=size*(.25+1.2*(1-math.exp(-3.2*age)))
    return [*map(float,at+r.normal(0,.25,3)+[0,0,.5*age]),float(s),float(.42/size*math.exp(-2.2*age)*(.35 if blue else 1)),*c]

def waves(shapes):
    """Two walls of runners, rank by rank and lane by lane; whoever meets, breaks. Returns move(t, debris)."""
    r=np.random.default_rng(4);j,k=[q.ravel() for q in np.meshgrid(np.arange(16),np.arange(12))];n=len(j);y=j*1.9+r.normal(0,.2,n);x=3+k*2.7+r.normal(0,.5,n);mid=r.normal(0,1.5,16)[j]+r.normal(0,.4,n);hit=(x-.55)/PACE+.05
    pick=r.integers(0,8,n);sides=[];flash=light('POINT',(0,1,2.6),(0,0,0),0,(.75,.86,1),shadow_soft_size=.6)
    for s,kind in((-1,'red'),(1,'blue')): sides.append((s,kind,army(kind,np.zeros((8,3)),None,[],8,shapes=shapes[kind])))
    def move(t,debris):
        for s,kind,parents in sides:
            for i,p in enumerate(parents):
                m=(pick==i)&(hit>t);swap(p,mesh('points',np.stack([mid[m]+s*x[m],y[m],0*y[m]],-1),np.zeros((0,3),int),[]));p.location.x=-s*PACE*(t-.05);p.children[0].data=shapes[kind][int(t*PACE/4.5*16+i*5)%16]
        black,blue,puffs=[],[],[]
        for i in np.flatnonzero(hit<=t):
            a=t-hit[i];at=np.array([mid[i],y[i],1.15]);m=90 if y[i]<8 else 30;black.append(burst(i,at-[.4,0,0],[4.5,-1,1],a,m,3.6));blue.append(burst(i+999,at+[.4,0,0],[-4.5,-1,1],a,m,3.6))
            puffs+=[smoke(at-[.3,0,0],a,1.25,0,i),smoke(at+[.5,0,.4],a,.6,i%3==0,i+7)]
        debris.show(black,blue);age=t-hit;flash.data.energy=4500*float(np.sum(np.exp(-np.abs(age[(age>=0)&(y<12)])*16)))**.6 if (age>=0).any() else 0;return puffs,float(age.max())
    return move

def travel(t): return path(t,(0,[0]),(.7,[3.6]),(1.5,[9.0]))[0]   # how far the camera has run into the melee
def melee(shapes,mats):
    """Pairs of fighters who lunge and break as the camera runs between them. Returns move(t, debris), t from the cut."""
    r=np.random.default_rng(21);pairs=[];lunges={k:[hero(k,mats[k],'strike',.02+i/11*.5,2) for i in range(12)] for k in('red','blue')}
    spots=[(.25,3.6,.22),(-1.9,4.4,.05),(2.3,5.2,.40),(-.35,7.0,.62),(1.7,8.4,.82),(-2.2,9.0,.72),(.2,10.6,1.06),(2.6,11.6,1.2),(-1.6,12.4,1.22),(.05,12.9,1.40)]
    spots+=[(x+r.normal(0,.6),y+r.normal(0,.5),r.uniform(.1,2.4)) for y in np.arange(5,44,2.4) for x in np.arange(-15,16,2.7) if abs(x)>3.2 or y>15]
    for x,y,hit in spots:
        a=r.normal(0,.35);pair=[]
        for kind,s in(('red',-1),('blue',1)): o=link(bpy.data.objects.new(kind,lunges[kind][0]));o.rotation_euler=(0,0,a+(math.pi if s>0 else 0));pair.append((o,kind,s))
        pairs.append((np.array([x,y,0])+MELEE,np.array([math.cos(a),math.sin(a),0]),hit,pair))
    flash=light('POINT',MELEE,(0,0,0),0,(.72,.85,1),shadow_soft_size=.4)
    def move(t,debris):
        black,blue,puffs,kick,best=[],[],[],0,9
        for i,(c,d,hit,pair) in enumerate(pairs):
            age=t-hit
            for o,kind,s in pair:
                o.hide_render=age>=0;away=1.15+SPEED*max(0,-age-.30);o.location=c+d*s*away
                o.data=shapes[kind][int((t*2+i*.37)*len(shapes[kind]))%len(shapes[kind])] if age<-.30 else lunges[kind][min(11,max(0,int((age+.30)/.30*12)))]
            if 0<=age<1.6:
                near=c[1]-MELEE[1]<14;m=70 if near else 16;at=c+[0,0,1.2];eye=MELEE+[0,travel(t),1.6]
                for k,(own,seed,s) in enumerate(((black,i,-1),(blue,i+999,1))): q,w,z=burst(seed,at+s*.7*d,-s*4*d,age,m,3.4);clear=np.linalg.norm(q-eye,axis=1)>1.3;own.append((q[clear],w[clear]*.7,z[clear]))
                if near or i%2: puffs+=[smoke(at-d*.7,age,.8,0,i),smoke(at+d*.7,age,.7,1,i+7)]
                if near:
                    kick+=math.exp(-7*age)
                    if age<best: best=age;flash.location=at+[0,-.4,.5];flash.data.energy=1500*math.exp(-11*age)
        debris.show(black,blue);return puffs,kick
    return move

def valley(shapes,sc):
    """Three canyon roads that end at three fortresses, soldiers in and around them. Returns run(t) for the lightning and fall(t)."""
    gx=np.r_[-4000,np.linspace(-330,330,265),4000];gy=np.r_[-4000,np.linspace(-440,330,309),6000];X,Y=np.meshgrid(gx,gy);far=lambda x,y:np.sqrt(np.min([(x[...,None]-q[:,0])**2+(y[...,None]-q[:,1])**2 for q in ROADS],(0,-1)))
    D=far(X,Y)+1.6*np.sin(X/5.1+Y/9)+1.2*np.sin(Y/4.3-X/7);k=np.clip((D-6)/3.2,0,1);k=k*k*(3-2*k);Z=-11*(1-k)+1.6*np.exp(-((D-11)/2.6)**2)+.35*np.sin(X/13)*np.sin(Y/11);i=np.arange(X.size).reshape(X.shape)
    ground=page(road=False);m=ground.data.materials[0];bpy.data.objects.remove(ground);n=Nodes(m);old=n.bsdf.inputs['Base Color'].links[0].from_socket;dark=n.grey(n.ramp(n.add('SeparateXYZ',Vector=n.add('TexCoord').outputs['UV']).outputs[0],.55,.95,.035,.40));mul=n.add('VectorMath',operation='MULTIPLY');n.link(old,mul.inputs[0]);n.link(dark,mul.inputs[1]);n.link(mul.outputs[0],n.bsdf.inputs['Base Color'])
    obj('valley',np.stack([X,Y,Z],-1).reshape(-1,3)+VALLEY,np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4),[m],smooth=True,uv=np.stack([D/10,0*D],-1).reshape(-1,2))
    forts=[Fortress(x,y+VALLEY[1],40,'blue',gate=math.atan2(*(q[-6]-[x,y])[::-1]),seed=5+i) for i,((x,y),q) in enumerate(zip(FORTS,ROADS))]
    r=np.random.default_rng(6);mats=army_materials('red');runs=crowd('red',mats,'run',6);still=crowd('red',mats,'stand',4);host=[]
    for q in ROADS:   # packed on the roads, running at the fortresses
        for a in range(0,114,6):
            u=(q[a+5]-q[a])/np.linalg.norm(q[a+5]-q[a]);w=r.uniform(0,6,(75,1));c=q[a+(w[:,0]).astype(int)]+r.uniform(-4.6,4.6,(75,1))*[[-u[1],u[0]]]+r.uniform(-1.5,1.5,(75,2));host.append((army('red',np.c_[c,0*c[:,0]-10.8]+VALLEY,math.atan2(u[1],u[0]),mats,2,a,shapes=runs[a//6%3::3]),u))
    p=np.stack([r.uniform(-250,250,60000),r.uniform(-330,150,60000)],-1);p=p[(far(p[:,0],p[:,1])>15)&np.all([np.hypot(p[:,0]-x,p[:,1]-y)>50 for x,y in FORTS],0)&(far(p[:,0],p[:,1])<24+60*r.uniform(0,1,len(p))**2+14*np.sin(p[:,1]/19+p[:,0]/37))];army('red',np.c_[p,0*p[:,0]]+VALLEY,math.pi/2,mats,4,shapes=still)
    wash=Wash([(x,y+VALLEY[1]) for x,y in FORTS],[(m,.55),(mats[0],.25),(mats[2],3)]+[(f.stone,.4) for f in forts])
    hot=mat('strike',(0,0,0),1,(.60,.82,1),7);ember=mat('ember',(0,0,0),1,RED,7);strike,embers=(link(bpy.data.objects.new(n,bpy.data.meshes.new(n))) for n in('strike','embers'))
    heads=[light('POINT',(0,0,0),(0,0,-1),0,(.10,.42,1),shadow_soft_size=2) for _ in range(9)];flash=[light('POINT',VALLEY+[x,y-46,34],(0,0,0),0,RED,shadow_soft_size=8) for x,y in FORTS];none=(np.zeros((3,3)),np.array([[0,1,2]]))
    def run(t):
        """Lightning down the roads, t seconds after the cut; it reaches the gates at 1.05."""
        P,puffs=[],[];g=np.random.default_rng(int(t*12)+5);hit=t-1.05;s=min(1,.14+.86*t/1.05)
        for parents,u in host:
            for p in parents: p.location=(*(u*7*t),0)
        for k,q in enumerate(ROADS):
            n=max(3,int(s*119));a=np.c_[q[:n],np.full(n,-3.)]+VALLEY;b=a+np.c_[g.normal(0,1.5,(n,2)),g.normal(0,1.3,n)];b[-1]=a[-1];fade=np.linspace(.35,1,n) if hit<0 else np.full(n,math.exp(-6*hit));P.append((b,1.0*fade+.02))
            for i in g.integers(max(0,n-60),n,9): P+=bolt(g,b[i],b[i]+[g.normal(0,14),g.uniform(-4,22),g.uniform(3,9)],.38*fade[i],.16,1)
            if hit>0:
                x,y=FORTS[k]
                for _ in range(4): P+=bolt(g,b[-1],VALLEY+[x+g.uniform(-34,34),y+g.uniform(-36,10),g.uniform(14,46)],.6*math.exp(-3*hit),.12,2)
            for h in range(3): l=heads[3*k+h];l.location=a[max(0,n-1-h*16)]+[0,0,13];l.data.energy=4e5*(1-.28*h)*(math.exp(-5*hit) if hit>0 else 1)
            for i in range(0,n-1,5): old=(n-i)/119;puffs.append([*map(float,a[i]+[0,0,4+16*old]),5+13*old,.05*math.exp(-2.2*old),.05,.10,.26])
            forts[k].set_owner('blue',1.6+(7*math.exp(-3*hit) if hit>0 else 0))
        for f in forts: f.wave(t)
        for l in flash: l.data.energy=0
        wash.set(1,1,0,RED);swap(strike,mesh('strike',*tubes(P,5),[hot]));swap(embers,mesh('embers',*none,[ember]));return puffs
    def fall(t):
        """All three turn red, t being the time in the shot."""
        puffs=[];V=[];F=[];age=t-FALL[1]
        for l in heads: l.data.energy=0
        for k,(f,(x,y),l) in enumerate(zip(forts,FORTS,flash)):
            a=t-FALL[k];f.wave(t);f.set_owner('red' if a>=0 else 'blue',2+(16*math.exp(-3.4*a) if a>=0 else 0));l.data.energy=1.4e6*math.exp(-3.2*a) if a>=0 else 0
            if a<0: continue
            c=VALLEY+[x,y,0];d=44+150*(1-math.exp(-2.1*a));puffs+=ring(c,d,26,(4+11*(1-math.exp(-2*a))),.06*math.exp(-1.0*a),[.07+.70*math.exp(-3*a),.05,.05],seed=k)
            for j in range(9): b=j*.7;puffs.append([*map(float,c+[36*math.cos(b),36*math.sin(b),18+26*(1-math.exp(-2.5*a))]),5+8*(1-math.exp(-3*a)),.10*math.exp(-2.2*a),.03+1.6*math.exp(-4*a),.02+.05*math.exp(-4*a),.02])
            r=np.random.default_rng(k);n=420;b=r.uniform(0,6.28,n);p=c+np.stack([38*np.cos(b),38*np.sin(b),r.uniform(10,24,n)],-1);v=np.stack([np.cos(b),np.sin(b),0*b+1.5],-1)*r.uniform(8,40,n)[:,None]+r.normal(0,6,(n,3));q,v=thrown(p,v,np.full(n,a),1.0);life=np.clip(1.25-a,0,1);w,g=slivers(q,v*.05*life+1e-4,.26*life+1e-4);V.append(w);F.append(g+len(w)*len(F))
        wash.set(42+250*(1-math.exp(-1.7*max(0,age))),9+16*max(0,age),2.2*math.exp(-2.3*age) if age>=0 else 0,RED)
        swap(strike,mesh('strike',*none,[hot]));swap(embers,mesh('embers',*((np.concatenate(V),np.concatenate(F)) if V else none),[ember]));return puffs,age
    return run,fall

def build(sc):
    plain,P=group(lambda:page(road=False));mats={k:army_materials(k) for k in('red','blue')};shapes={k:[hero(k,mats[k],'run',i/16,i%3) for i in range(16)] for k in mats}
    debris,E=group(Debris);clash,A=group(lambda:waves(shapes));inside,B=group(lambda:melee(shapes,mats));(run,fall),C=group(lambda:valley(shapes,sc))
    sun=light('SUN',(60,1000,330),(0,0,0),3.4,(1,.985,.96),angle=.05);fill=light('SUN',(-500,-700,420),(0,0,0),.55,angle=.3);every=set(P+E+A+B+C)
    def show(*groups):
        on={o for g in groups for o in g}
        for o in every: o.hide_render=o not in on
    def frame(t):
        k=sum(t>=c for c in CUTS);sun.data.energy,fill.data.energy=((3.6,.5),(3.4,.8),(.55,.12),(2.6,.35))[k//2];sky_light((.80,.82,.86),(.10,.10,.035,.06)[k//2])
        if k%2: show();look((0,-60,3),(0,0,3),50);return dict(dark=1)   # a card covers this
        if k==0:
            show(P,E,A);puffs,age=clash(t,debris);kick=shake(t,.05+(.55*math.exp(-3*age) if age>=0 else 0),16,1);look(np.array([-1.5+2*t,-52,.95+.2*t])+kick,np.array([.0,0,1.75])+kick*.7,140-9*t,roll=.6*kick[0])
            puffs+=[[float(s*(3.5+1.7*i)-s*PACE*t*.8+.3*math.sin(9*t+i)),float(1+2.4*(i%4)),.15+.1*(i%3),.55+.12*(i%4),.55,.36,.355,.345] for s in(-1,1) for i in range(12) if 1.7*i+2.5>PACE*t*.8]
            return dict(puffs=puffs,fog=dict(start=52.5,density=1/26,grey=.10,gap=.62,width=5,height=9,ceiling=0),sky=dict(base=.02,low=.05,clouds=.8,gap=[0,4.5,.8]),glow=.6+1.2*(math.exp(-7*age) if age>=0 else 0),soft=10)
        if k==2:
            show(P,E,B);u=t-2;puffs,hit=inside(u,debris);kick=shake(t,.035+.13*min(1.6,hit),13,4);at=MELEE+[.25*math.sin(3*u),travel(u),1.62]+kick;look(at,MELEE+np.array([.5*math.sin(2.2*u+1),travel(u)+8,1.75])+kick*2.2,22,roll=5*math.sin(4.2*u)+7*kick[0])
            puffs+=[[float(x),float(MELEE[1]+30),1.5,7.,.05,.20,.198,.195] for x in range(-28,29,8)];return dict(puffs=puffs,fog=dict(start=9,density=1/45,grey=.09,gap=.42,width=12,height=9,ceiling=0),sky=dict(base=.03,low=.08,clouds=.8,gap=[4,11,.8]),glow=.8+.8*min(1,hit),soft=10)
        show(C)
        if k==4:
            u=t-4;puffs=run(u);kick=shake(t,.6+2.2*(math.exp(-5*(u-1.05)) if u>1.05 else 0),12,6);look(VALLEY+np.array([10+10*u,-372+44*u,236-26*u])+kick,VALLEY+np.array([4,22+22*u,0])+kick,24,roll=-3+3*u)
            return dict(puffs=puffs,fog=dict(start=260,density=1/900,grey=.10,gap=.35,ceiling=0),sky=dict(gap=[0,16,.5]),glow=1.15)
        puffs,age=fall(t);jolt=math.exp(-4.2*age) if age>=0 else 0;kick=shake(t,.10+4.2*jolt,13,8);look(VALLEY+np.array([-5+3*(t-6),-238+7*(t-6),25])+kick,VALLEY+np.array([3,140,38])+kick*2,30,roll=.8*kick[0])
        haze=[[float(x),float(VALLEY[1]+40+30*(i%2)),4.,30.,.008,.16,.16,.16] for i,x in enumerate(range(-240,241,48))]+[[float(x),float(VALLEY[1]+900),10.,90.,.006,.36,.36,.355] for x in range(-700,701,140)]
        return dict(puffs=puffs+haze,fog=dict(start=450,density=1/200,grey=.13,gap=.6,width=12,height=60,ceiling=0),sky=dict(base=.03,low=.10,clouds=.6,gap=[0,11,.66],tints=[[0,10,40,14,.10*jolt,0,0]]),glow=1+jolt)
    return frame
