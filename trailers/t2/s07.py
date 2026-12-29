"""Shot 7, 0:49 to 0:57: the charge. The red gates burst; 68,000 pour out and down the road; Apex runs inside the flood.

Everything runs along +y down the page's road. Each picture has its own stretch of road, and only its things are rendered."""
from world import *
import soldiers
DUR=8
BLUR=True
BURST=.3;CUTS=(2,103/24,6);SPEED=11.5   # seconds, metres per second
RACE,FLOOD,BEAST=600,5000,9500           # where along the road the second, third and fourth picture are
GATE_W,GATE_H=13,34
def group(make):
    """The objects that make() adds, so that a picture can show or hide them together."""
    old=set(bpy.data.objects);r=make();return r,[o for o in bpy.data.objects if o not in old]
def runners(points,shapes,seed=1,k=8):
    """An army running along +y. move(t, dy) puts it dy metres down the road; each of its k parts is at another point of the stride."""
    ps=army('red',points,math.pi/2,mats=[],variants=k,seed=seed,shapes=shapes);n=len(shapes);r=np.random.default_rng(seed).uniform(0,6.28,(k,2))
    def move(t,dy):
        for i,p in enumerate(ps):
            d=shapes[int((t*SPEED/soldiers.STRIDE+i/k)*n)%n]
            if p.children[0].data!=d: p.children[0].data=d
            p.location=(.35*math.sin(2.1*t+r[i,0]),dy+.7*math.sin(1.7*t+r[i,1]),0)
    return move
def field(n,width,dx,dy,seed,front=lambda x:0):
    """n loose places in a stream width metres wide that stretches back from y = 0; front(x) shapes its head."""
    r=np.random.default_rng(seed);c=int(width/dx);i=np.arange(n);x=(i%c+.5)*dx-width/2+r.normal(0,.22*dx,n);return np.stack([x,front(x)-(i//c)*dy+r.normal(0,.3*dy,n),0*x],-1)
def cliffs(y0,y1,x,h,seed):
    """Low broken cliffs on both sides of the road, x metres from its middle."""
    r=np.random.default_rng(seed);m=stone('cliff',.05,.30);n=int((y1-y0)/3);ys=np.linspace(y0,y1,n);rows=[(0,0),(.4,.35),(.2,.7),(1.4,1),(9,1.12),(30,1.05),(70,0)]
    for s in(-1,1):
        top=h*(1+.45*np.sin(ys/17+s)+.3*np.sin(ys/6.1)+r.uniform(-.3,.3,n));out=x+2.5*np.sin(ys/11+2*s)+r.uniform(-1.4,1.4,n);V=np.concatenate([np.stack([s*(out+a+r.uniform(-.8,.8,n)*(b>0)),ys,top*b],-1) for a,b in rows])
        i=np.arange(len(rows)*n).reshape(len(rows),n);F=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4);obj('cliff',V,F if s<0 else F[:,::-1],[m])
def dust(t,n,seed,centre,spread,size,density,colour,drift=(0,0,3),life=1.6):
    """n puffs that rise, swell and thin out again and again round centre."""
    r=np.random.default_rng(seed);out=[]
    for _ in range(n):
        a=((t+r.uniform(0,life))%life)/life;p=np.array(centre)+r.uniform(-1,1,3)*spread+np.array(drift)*a*life+[0,0,size*.2];z=size*r.uniform(.6,1.3)*(.45+.8*a);out.append([*map(float,p),float(z),float(density*math.sin(math.pi*a)*9/size),*colour])
    return out

def gates():
    """The western gate: a wall, two towers and two doors in pieces. Returns blow(t), t seconds after the burst."""
    r=np.random.default_rng(4);b=Solid();W=GATE_W;H=GATE_H
    for s in(-1,1):
        x=sorted((s*W,s*170));b.box((x[0],-9,0),(x[1],-1,H*1.05),0)
        for i in range(26): a=s*(W+4+i*6);b.box((a-2,-3.2,H*1.05),(a+2,-.8,H*1.05+4.5),0)
        for c,R,h in((W+6.5,7,H*1.62),(92,10,H*1.45)): T=Matrix.Translation((s*c,-3,0));b.lathe([(R*1.12,0),(R,h*.72),(R*1.22,h*.78),(R*1.22,h*.90),(R*.92,h*.90),(.02,h*1.35)],18,0,tilt=T);b.lathe([(R*1.235,h*.80),(R*1.235,h*.825)],18,2,tilt=T)
        for k in range(5): q=Vector((s*(W+6.5+math.cos(k*1.3)*5.5),-3+math.sin(k*1.3)*5.5,H*1.62*.9));b.limb(q,q+Vector((s*(2+k%3),2,9+3*(k%2))),.7,.02,1,5)   # iron thorns
    n=18
    for i in range(n):   # the arch
        a,c=math.pi*i/n,math.pi*(i+1)/n;P=lambda q,z:Vector((R*math.cos(q),z,H-W+R*math.sin(q)))
        for R0,R1,z,m in((W,W*1.16,.6,1),(W*1.17,W*1.2,.7,2)):
            k=len(b.v)
            for q in(a,c):
                for R in(R0,R1): b.v+=[P(q,-.5),P(q,z)]
            for f in((1,3,7,5),(3,2,6,7),(0,1,5,4)): b.f.append(tuple(k+j for j in f));b.m.append(m)
    b.box((-W-1,-9,H-W*.02),(W+1,-1,H*1.05+4),0);char=graphite('gatestone',.02,.10,.25);glow=mat('gateglow',(0,0,0),1,RED,2.6);link(bpy.data.objects.new('gate',b.data('gate',[char,mat('iron',(.012,.012,.013),.4),glow])))
    iron=[mat('door',(.016,.016,.018),.42),mat('band',(.05,.05,.053),.35)];cols,rows=6,14;gx=np.linspace(0,1,cols+1);gz=np.linspace(0,1,rows+1);pieces=[]
    for s in(-1,1):
        J=np.stack(np.meshgrid(gx,gz,indexing='ij'),-1);J[1:-1,1:-1]+=r.uniform(-.33,.33,(cols-1,rows-1,2))/[cols,rows]
        for i in range(cols):
            for j in range(rows):
                q=np.array([J[i,j],J[i+1,j],J[i+1,j+1],J[i,j+1]])*[W,H];c=q.mean(0);q=(q-c)*.985;d=Solid();k=[Vector((s*x,y,z)) for y in(-.45,.45) for x,z in q];d.v=k;d.f=[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)];d.m=[0]*6
                if j%4==1: d.box((-W/cols*.5,.45,-.35),(W/cols*.5,.75,.35),1)
                o=link(bpy.data.objects.new('piece',d.data('piece',iron)));out=np.array([s*c[0],0,c[1]]);near=math.exp(-((c[0]/W)**2+((c[1]-9)/16)**2))
                pieces.append((o,Vector(out),Vector((s*r.uniform(5,30)*(.4+c[0]/W),r.uniform(36,60)+50*near,r.uniform(0,16)+.1*c[1])),Vector(r.normal(size=3)).normalized(),r.uniform(2,11),1))
    chip=[]
    for k in range(5): d=Solid();d.lathe([(.02,-1),(.22,-.3),(.16,.4),(.01,1.2)],4,0);chip.append(d.data('chip',iron))
    for i in range(260): o=link(bpy.data.objects.new('chip',chip[i%5]));pieces.append((o,Vector((r.uniform(-1,1)*W,.3,r.uniform(1,H*.9))),Vector((r.normal(0,16),r.uniform(18,85),r.uniform(0,30))),Vector(r.normal(size=3)).normalized(),r.uniform(4,20),r.uniform(.4,1.9)))
    def blow(t):
        for o,p,v,axis,spin,size in pieces:
            if t<0: q=p.copy();a=0;q.y+=.25*max(0,math.sin(t*50))*(t>-.12)
            else: k=(1-math.exp(-.7*t))/.7;q=p+Vector((v.x*k,v.y*k,v.z*k-14*t*t));a=spin*t
            if q.z<.3: a*=.3;q.z=.3
            o.matrix_basis=Matrix.Translation(q)@Matrix.Rotation(a,4,axis)@Matrix.Scale(size if t>=0 or size==1 else .01,4)
    return blow
def trails(motion,t,n=22,back=.5):
    """Light left in the air behind Apex's eyes over the last `back` seconds. motion(t) is the beast's matrix."""
    P=[];h=np.linspace(0,1,n)
    for x,y in EYES[:4]:
        q=Vector(((x/1254-.5)*172,-34,(1-y/1254)*172));line=np.array([motion(t-back*a)@q+Vector((0,-6*a,0)) for a in h]);line[:,2]+=9*h*h;P.append((line,1.0*(1-h)**1.5+.02))
    return mesh('trail',*tubes(P,6),[TRAIL],smooth=True)

def build(sc):
    global TRAIL
    page();mats=army_materials('red');set_glow(mats[2],3.2);TRAIL=mat('trail',(0,0,0),1,RED,3.5)
    far=soldiers.crowd('red',mats,'run',24);near=[soldiers.hero('red',mats,'run',i/24,i%3) for i in range(24)]
    # 1: the gates
    blow,G=group(gates);wedge=lambda x:-.25*np.abs(x)
    def host():
        a=runners(field(5200,22,1.25,2.1,2,wedge),far,2);b=runners(field(48,20,1.9,2.6,3,lambda x:3-.25*np.abs(x)),near,3);light('AREA',(0,-26,20),(0,30,8),2.6e5,RED,size=22);light('POINT',(0,6,10),(0,0,0),5e4,RED,shadow_soft_size=5)
        return lambda t,d:(a(t,d),b(t,d))
    out,H=group(host);G+=H
    # 2: the race
    def race():
        cliffs(RACE-900,RACE+500,24,8,5);side=field(2600,40,1.45,2.3,5);a=runners(side+[0,RACE-4,0],far,5)
        p=np.array([[-2.2,2.6],[.6,1.2],[-4.6,.2],[2.8,-.8],[-1.2,-2.2],[-6.8,-1.6],[4.9,-3.4],[1.4,-4.6],[-3.6,-5],[-8.6,-4.4],[7.4,-6],[-.6,-7.6],[3.4,-8],[-5.8,-8.4],[-10.6,-7],[9.6,-9]]);b=runners(np.c_[p,0*p[:,0]]+[0,RACE,0],near,7)
        fl=[Banner(x,y,h,1.9,3.8,'red',i,wind=2.6,heading=.25) for i,(x,y,h) in enumerate(((-7.6,-6,6.2),(4.6,-9,6.6),(-13,-15,7),(10,-19,7.4),(-3,-24,7.6),(15,-30,7.8),(-17,-34,8)))];home=[f.root.location.y+RACE for f in fl]
        def move(t,d):
            a(t,d);b(t,d)
            for i,(f,y) in enumerate(zip(fl,home)): f.wave(t);f.root.location.y=y+d;f.root.rotation_euler=(-.30+.05*math.sin(9*t+i),.06*math.sin(7*t+2*i),.25)
        light('SUN',(-260,120,150),(0,0,0),2.6,(1,.985,.96),angle=.04);return move
    run,R=group(race)
    # 3: the flood, 68,000 strong
    def flood():
        front=lambda x:24*np.sin(x/21+1)+14*np.sin(x/7.3)+9*np.sin(x/2.7)-.016*x*x;a=runners(field(68000,170,1.3,1.9,9,front)+[0,FLOOD,0],far,9)
        fl=[Banner(q.uniform(-62,66),-q.uniform(45,520),q.uniform(9,12),3.4,6.4,'red',i,wind=2.2) for q in[np.random.default_rng(6)] for i in range(34)];home=[f.root.location.y+FLOOD for f in fl]
        def move(t,d):
            a(t,d)
            for i,(f,y) in enumerate(zip(fl,home)): f.wave(t);f.root.location.y=y+d;f.root.rotation_euler=(-.35,.05*math.sin(6*t+i),0)
        return move
    pour,F=group(flood);pen,P=group(far_pencil);pen.matrix_basis=Matrix.Translation((0,FLOOD+500,0))@pen.matrix_basis;F+=P
    # 4: Apex among them
    def beast():
        a=Apex(step=3);b=runners(field(15000,300,1.7,2.6,12,lambda x:9*np.sin(x/9)+6*np.sin(x/3.7))+[0,BEAST+48,0],far,12);p=field(90,44,2.7,3.6,13,lambda x:-.35*np.abs(x))+[0,BEAST+100,0];c=runners(p[np.abs(p[:,0]-6.5)>4],near,13);e=link(bpy.data.objects.new('trails',bpy.data.meshes.new('trails')))
        light('AREA',(120,BEAST+190,200),(0,BEAST,70),9e5,(1,.98,.95),size=70);light('POINT',(-30,BEAST+60,20),(0,0,0),3e5,RED,shadow_soft_size=20);return a,b,c,e
    (apex,b4,c4,tr),B=group(beast)
    light('SUN',(300,-900,330),(0,0,0),2.4,(1,.985,.96),angle=.05);light('SUN',(400,700,500),(0,0,0),1.2,angle=.3);sky_light((.80,.82,.86),.10)
    def motion(t):
        """Apex at a gallop: up, over, down hard, the head thrown forward with each bound."""
        u=t-CUTS[2];w=2*math.pi*1.25*u;y=BEAST-235+82*u+7*math.sin(w+.6);z=-24+15*abs(math.sin(w/2+.35))**.8+4*u;return Matrix.Translation((6*math.sin(w/2),y,z))@Matrix.Rotation(math.pi+.05*math.sin(w/2+1),4,'Z')@Matrix.Rotation(.07*math.sin(w/2),4,'Y')@Matrix.Rotation(.17+.12*math.cos(w+.5),4,'X')
    def show(k):
        for i,g in enumerate((G,R,F,B)):
            for o in g: o.hide_render=i!=k
    def frame(t):
        k=sum(t>=c for c in CUTS);show(k);hot=(1.1,.06,.035);dark=(.007,.006,.006);pale=(.42,.41,.40)
        if k==0:
            u=t-BURST;blow(u);out(t,-6+23*max(0,u)+6*max(0,u)**2);v=max(0,u);p=np.array([4.5-1.5*t,62-1*t,1.7+2.4*smooth(t,.4,2)])+shake(t,.05+.75*math.exp(-3.2*v)*(u>0),11);look(p,(0,0,14.5-7.5*smooth(t,.5,1.8)),23,roll=1.5*math.sin(3*t))
            r=np.random.default_rng(3);puffs=[]
            for i in range(46):   # black dust thrown out with the splinters
                d=np.array([r.normal(0,13),r.uniform(8,46),r.uniform(0,15)]);s=(1-math.exp(-2.4*v))/2.4*1.6;c=np.array([r.uniform(-11,11),1,r.uniform(1,26)])+d*s;z=(1.5+9*s)*r.uniform(.7,1.3)
                if u>0: puffs.append([*map(float,c),float(z),float(.15*math.exp(-2.6*v)),*(dark if i%3 else (.13,.009,.006))])
            puffs+=[[float(x),-14.,float(z),13.,.05,*hot] for x in(-8,0,8) for z in(6,17,27)]*(1 if u>0 else 0)+dust(t,16,5,(0,max(4,14*v),1),(15,8*v+1,.5),3,.05,(.30,.05,.04))
            return dict(puffs=puffs,glow=1.2+1.5*math.exp(-5*v)*(u>0),fog=dict(start=40,density=1/500,grey=.05,gap=.0,ceiling=0),sky=dict(base=.03,low=.05,gap=[180,18,.10],tints=[[180,12,30,16,.45,.016,.009]]),exposure=1.15,soft=10)
        if k==1:
            u=t-CUTS[0];d=SPEED*u;run(t,d);x,y,z=path(u,(0,(5.6,9.5,.55)),(1.1,(4.2,8.4,.8)),(2.3,(-1.2,9.6,1.15)));p=np.array([x,RACE+d+y,z])+shake(t,.10,14,2);a=path(u,(0,(-.8,0,1.55)),(2.3,(-.9,0,1.6)));look(p,(a[0],RACE+d+a[1],a[2]),26,roll=-4+5*u/2.3)
            puffs=dust(t,26,7,(0,RACE+d-13,.6),(20,8,.4),3.6,.09,pale,(0,-6,2.2),.9)+dust(t,16,8,(0,RACE+d-1,.2),(9,5,.1),1.1,.13,pale,(0,-9,1.2),.6)+dust(t,18,9,(0,RACE+d-55,3),(26,24,2),9,.07,(.22,.10,.09),(0,-4,3),1.8)
            return dict(puffs=puffs,fog=dict(start=22,density=1/190,grey=.20,gap=.45,height=16,ceiling=0),sky=dict(base=.10,gap=[196,26,.60],tints=[[165,8,20,10,.12,.006,.003]]),exposure=1.1,soft=10)
        if k==2:
            u=t-CUTS[1];d=46*u;pour(t,d);p=np.array([-58+24*u,FLOOD-330+d+62*u,keys(u,(0,62),(1.75,11))])+shake(t,.30+.25*u,9,3);look(p,(14,FLOOD+40+d+30*u,keys(u,(0,-4),(1.7,14))),23,roll=7-7*u)   # a dive from high up to just over the spears
            edge=[[float(x),float(FLOOD+d+4+24*math.sin(x/21+1)+14*math.sin(x/7.3)-.016*x*x+4*math.sin(5*t+x)),3.,float(6+2.5*math.sin(x*3.3)),.10,.17,.15,.145] for x in range(-85,86,7)]
            return dict(puffs=edge+dust(t,40,10,(0,FLOOD+d-150,4),(80,105,3),15,.035,(.12,.040,.034),(0,-9,5),2.2),fog=dict(start=120,density=1/900,grey=.14,gap=.45,ceiling=0),sky=dict(base=.06,low=.16,gap=[-4,15,.6],tints=[[34,5,22,9,0,.03,.14],[-42,8,24,12,.10,.004,.002]]),exposure=1.05)
        u=t-CUTS[2];M=motion(t);apex.o.matrix_basis=M;flare=1+.5*math.sin(2*math.pi*1.25*u+1);apex.eyes([70*flare]*2+[45*flare]*4);apex.mane(.34+.12*flare);b4(t,30*u);c4(t,14*u);swap(tr,trails(motion,t))
        p=np.array([9-5*u,BEAST+118+4*u,1.5+.3*u])+shake(t,.35+.5*max(0,math.sin(2*math.pi*1.25*u))**6,10,4);look(p,(0,BEAST,20+44*smooth(u,.2,2)),23,roll=2*math.sin(2.5*u))
        y=M.translation.y;puffs=dust(t,40,14,(0,y+30,3),(110,16,6),19,.045,(.13,.034,.028),(0,16,12),1.5)+dust(t,34,15,(0,BEAST+48+14*u,1),(60,30,1),4,.06,(.24,.13,.12),(0,-5,4),1.2)+dust(t,12,16,(0,y+44,26),(80,8,12),18,.02,(.10,.03,.026),(0,10,14),1.3)
        return dict(puffs=puffs,glow=1.35,fog=dict(start=60,density=1/1500,grey=.12,gap=.4,ceiling=0),sky=dict(base=.07,low=.16,gap=[186,20,.55],tints=[[165,14,16,12,.14,.006,.003],[204,10,12,10,.10,.004,.002]]),exposure=1.15,soft=10)
    return frame
