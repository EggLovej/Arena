"""Shot 5, 0:33 to 0:45: the whole world waits. Two armies of 83,000 with the road between them, then the four who watch from a ridge.

The first picture is the approved still, seen from close over the ground. Each watcher is a portrait raised into a relief,
standing on a ridge of its own, x metres away from the plain; only the picture on screen is rendered."""
import cv2
from world import *
import soldiers
DUR=12
CUTS=(6.5,7.8,9.1,10.4)
BEATS=(.9,1.839,2.877,4.024,5.291,6.692)   # the heartbeats of the sound
RIDGE=(12000,14000,16000,18000)               # where along x Strategic, Careful, Aggressive and Atlas stand
# --- portraits turned into reliefs
def portrait(name,cut,keep,lift,gone=(),crease=.25):
    """Relief of a bot's portrait, made once and kept in WORK: colour picture in graphite greys where only the hues `keep`
    ('red', 'blue' or None) stay, height from the distance to the edge plus some brightness, and alpha. What lies below
    the share `cut` of the picture fades away, as does what is right of and below any of the points `gone`."""
    f=os.path.join(WORK,f'{name}_col.png');g=os.path.join(WORK,f'{name}_relief.npz')
    if not(os.path.exists(f) and os.path.exists(g)):
        a=cv2.imread(os.path.join(WORK,name+'.png'),cv2.IMREAD_UNCHANGED).astype(np.float32)/255;rgb=a[...,2::-1];al=a[...,3];n=len(al);G=lambda q,s:cv2.GaussianBlur(q,(0,0),s)
        al=al*np.clip((cut-np.arange(n)[:,None]/n)/.03,0,1);
        for x,y in gone: al[int(y*n):,int(x*n):]=0
        lum=rgb@np.array([.3,.59,.11],np.float32);r,_,b=[rgb[...,i] for i in range(3)];mx=rgb.max(-1);warm=np.clip((r-np.maximum(rgb[...,1],b)*1.9)/.25,0,1);cold=np.clip((b-r*1.25)/.18,0,1)
        k=(warm if keep=='red' else cold if keep=='blue' else 0*r)[...,None];ink=np.clip((lum-.5)*1.25+.40,0,1)**1.7;tone=np.array([.82,.032,.02] if keep=='red' else [.03,.20,1],np.float32)
        col=ink[...,None]*.62*(1-k)+k*(mx[...,None]**1.5)*tone;d=cv2.distanceTransform((al>.5).astype(np.uint8),cv2.DIST_L2,5)/n
        h=np.sqrt(np.clip(d/.2,0,1))*lift+G(lum*al,n*.0018)*crease*.5+G(lum*al,n*.011)*crease
        t=f'{g}.{os.getpid()}.npz';np.savez(t,h=h.astype(np.float32),al=al);os.replace(t,g);t=f'{f}.{os.getpid()}.png';cv2.imwrite(t,(np.clip(np.concatenate([col[...,::-1]**(1/2.2),al[...,None]],-1),0,1)*255).astype(np.uint8));os.replace(t,f)
    q=np.load(g);return f,q['h'],q['al']
class Watcher:
    """A portrait's relief, `size` metres high, facing -y at (x, 0, z). bend(f) moves its points: f gets their places on the
    portrait (across and down, 0 to 1) and their positions, and returns new positions."""
    def __init__(s,name,x,z,size,cut=1,keep=None,lift=.9,depth=.22,glow=0,gone=()):
        f,h,al=portrait(name,cut,keep,lift,gone)
        def shine(q,tex,em):
            if glow: c=q.add('SeparateColor');q.link(tex.outputs[0],c.inputs[0]);q.link(tex.outputs[0],em.inputs[0]);q.link(q.math('MULTIPLY',q.math('MAXIMUM',q.math('SUBTRACT',c.outputs[2 if keep=='blue' else 0],c.outputs[1]),0),glow),em.inputs[1])
        s.o=relief(name,f,h,al,size=size,depth=depth*size,step=3,extra=shine);s.o.location=(x,0,z);s.v=np.empty(len(s.o.data.vertices)*3,np.float32);s.o.data.vertices.foreach_get('co',s.v);s.v=s.v.reshape(-1,3);s.uv=s.v[:,0]/size+.5,1-s.v[:,2]/size
    def bend(s,f): s.o.data.vertices.foreach_set('co',f(*s.uv,s.v.copy()).astype(np.float32).ravel());s.o.data.update()
def ridge(x,width,top,seed,m):
    """A dark broken ridge the watcher stands on, over a white plain; top(q) is its height q metres from the middle."""
    s=9000;obj('below',[(x-s,-s,-width*.3),(x+s,-s,-width*.3),(x+s,6000,-width*.3),(x-s,6000,-width*.3)],np.array([[0,1,2,3]]),[bpy.data.materials['page']])
    r=np.random.default_rng(seed);n=220;q=np.linspace(-width,width,n);rows=[]
    crag=sum(a*np.abs(np.sin(q/w+r.uniform(0,6)))*np.sign(np.sin(q/w*2.3)) for a,w in((.05*width*.3,width*.09),(.02*width*.3,width*.031),(.012*width*.3,width*.011)))
    for y,k in((.55,-.9),(.30,-.35),(.12,-.06),(0,0),(-.05,-.05),(-.16,-.22),(-.40,-.6),(-.9,-1.3)): rows.append(np.stack([q+r.normal(0,width*.004,n),y*width*.5+r.normal(0,width*.006,n),np.array([top(i) for i in q])+crag*(1-abs(k)*.3)+k*width*.22+r.normal(0,width*.005,n)],-1))
    i=np.arange(8*n).reshape(8,n);o=obj('ridge',np.concatenate(rows),np.stack([i[1:,:-1],i[1:,1:],i[:-1,1:],i[:-1,:-1]],-1).reshape(-1,4),[m]);o.location=(x,0,0);return o
def chain(a,b,slack,size,shiver):
    """The points between the links of a chain that hangs between a and b."""
    a,b=np.array(a,float),np.array(b,float);n=max(4,int(np.linalg.norm(b-a)/(size*1.45)));s=np.linspace(0,1,n+1)[:,None];p=a+(b-a)*s;p[:,2:]-=slack*4*s*(1-s);p[:,2:]+=shiver*np.sin(s*np.pi*3)*np.sin(np.pi*s);return p
def links(chains,size,m):
    """One mesh of torus links along each line of chain()."""
    u,v=[q.ravel() for q in np.meshgrid(np.arange(14),np.arange(6),indexing='ij')];A,B=u*2*np.pi/14,v*np.pi/3;r=.17;ring=np.stack([np.cos(A)*(.62+r*np.cos(B))+np.sign(np.cos(A))*.32,np.sin(A)*(.52+r*np.cos(B)),r*np.sin(B)],-1)*size
    f=np.stack([u*6+v,(u+1)%14*6+v,(u+1)%14*6+(v+1)%6,u*6+(v+1)%6],-1);V=[];F=[]
    for p in chains:
        for i,(a,b) in enumerate(zip(p,p[1:])):
            d=(b-a)/np.linalg.norm(b-a);w=np.cross(d,[0,0,1.]);w/=np.linalg.norm(w)+1e-9;h=np.cross(w,d);w,h=(w,h) if i%2 else (h,w);F.append(f+len(V)*84);V.append((a+b)/2+ring@np.stack([d,w,h]))
    return mesh('chain',np.concatenate(V),np.concatenate(F),[m],smooth=True)
def group(make):
    """What make() returns, and the objects it adds, so that a picture can hide them."""
    old=set(bpy.data.objects);r=make();return r,[o for o in bpy.data.objects if o not in old]

# --- a strip of the page that lifts in the wind
def strip(t,m):
    """A torn strip of the paper ground, still fast at one end, that the wind lifts and shakes."""
    n,k,L=70,9,10.5;r=np.random.default_rng(4);u,v=np.meshgrid(np.linspace(0,1,n),np.linspace(-1,1,k),indexing='ij');lift=smooth(t,-1.2,2.4)*(1+.10*math.sin(1.7*t))
    a=lift*np.clip(u/.10,0,1)*(1.0*np.exp(-3.2*u)+.02+(.18+.62*u)*np.sin(7.5*u-5.2*t));c=np.cumsum(np.cos(a),0)*L/n;z=np.cumsum(np.sin(a),0)*L/n;tw=lift*u**.5*(.75+.55*np.sin(4*u-3.1*t+1))
    torn=np.stack([np.interp(np.linspace(0,1,n),np.linspace(0,1,n//2),r.uniform(.72,1.12,n//2)) for _ in range(2)],-1);w=.85*v*np.where(v<0,torn[:,:1],torn[:,1:])*(1-.55*np.clip((u-.8)/.2,0,1))
    P=np.stack([c,w*np.cos(tw),np.maximum(z+w*np.sin(tw),.03)],-1).reshape(-1,3);i=np.arange(n*k).reshape(n,k);return mesh('strip',P,np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4),[m],smooth=True)

def build(sc):
    coal=graphite('coal',.003,.032,.12)
    # 1: the armies
    def plain():
        page();far_pencil();a=far_apex();b=Instinct();flags=[]
        for k in('red','blue'):
            p=ranks(k);near=(np.abs(p[:,0])<44)&(p[:,1]<46);m=army_materials(k);army(k,p[near],mats=m,variants=8,shapes=[soldiers.hero(k,m,'stand',i/8,i) for i in range(8)]);army(k,p[~near],mats=m,shapes=[soldiers.crowd(k,m,'stand',6)[i] for i in range(6)]);flags+=banners(k)
        paper=mat('loose paper',(.80,.79,.77),.85,(1,.98,.95),.10);under=obj('under',[(.3,-.75,.012),(10.2,-.6,.012),(10.6,.3,.012),(.2,.8,.012)],np.array([[0,1,2,3]]),[graphite('under',.004,.03)]);f=link(bpy.data.objects.new('strip',strip(0,paper)));storm_light();return a,b,flags,f,paper,under
    (apex,mind,flags,leaf,paper,under),A=group(plain);home=apex.o.matrix_basis.copy()
    leaf.location=(-13,6,0);leaf.rotation_euler=(0,0,math.radians(-22));under.parent=leaf
    # 2 to 5: the watchers
    def strategic():
        w=Watcher('strategic',RIDGE[0],-2.2,24,keep='blue');ridge(RIDGE[0],60,lambda q:-1.2-.0016*q*q+4.0*math.exp(-(q/12)**2),2,coal);return w
    def careful():
        w=Watcher('careful',RIDGE[1],-32,110,cut=.68,gone=((.67,.555),(.845,.46)));ridge(RIDGE[1],240,lambda q:4-.0006*q*q+13*math.exp(-((q-29)/19)**2),3,coal).location.y=-20;r=np.random.default_rng(2);q=r.uniform(-120,120,70);q=q[np.abs(q)>16];m=army_materials('blue');army('blue',np.stack([RIDGE[1]+q,0*q-46-r.uniform(0,16,len(q)),0*q-8.5],-1),mats=m);return w
    def aggressive():
        w=Watcher('aggressive',RIDGE[2],-7,34,cut=.86,keep='red',glow=.12);ridge(RIDGE[2],80,lambda q:-.4-.0012*q*q,4,coal);c=link(bpy.data.objects.new('chain',bpy.data.meshes.new('chain')));m=mat('iron',(.09,.09,.095),.32,Metallic=.7);b=Solid()
        for x,y in((-21,-8),(19,-13),(-15,-19),(24,3)): T=Matrix.Translation((RIDGE[2]+x,y,-4))@Matrix.Rotation(.012*x,4,'Y');b.lathe([(1.0,0),(.8,7),(1.15,7.4),(1.15,8.3),(.02,10.5)],7,0,tilt=T)
        link(bpy.data.objects.new('stakes',b.data('stakes',[m])));return w,c,m
    def atlas():
        w=Watcher('atlas',RIDGE[3],-26,150,cut=.80,keep='blue',glow=.45);ridge(RIDGE[3],280,lambda q:12-.0009*q*q,5,coal).location.y=-34;x=RIDGE[3];fire=mat('future',(.02,.001,.001),.8,RED,0);n=Nodes(fire);co=n.add('TexCoord').outputs['Object'];s=n.add('TexNoise',Vector=co,Scale=.75,Detail=6).outputs[0];n.link(n.math('MULTIPLY',n.ramp(s,.46,.62,0,1),6),n.bsdf.inputs['Emission Strength']);f=[]
        for px,py in((.50,.035),(.255,.375),(.117,.465),(.085,.63),(.337,.195),(.663,.195),(.92,.63),(.88,.465),(.745,.375)): q=obj('future',*balls([(0,0,0)],[1],24,16),[fire],smooth=True);f.append((q,Vector((x+(px-.5)*150,-20,-26+(1-py)*150))))
        return w,f
    (fox,B),(tort,C),((boar,links_o,iron),D),((giant,futures),E)=[group(q) for q in(strategic,careful,aggressive,atlas)]
    def lamps():   # one hard light from behind on the left, a soft one in front, for each ridge
        for x,s,e in((RIDGE[0],1,1),(RIDGE[1],5,1),(RIDGE[2],1.4,1),(RIDGE[3],6,.6)): light('AREA',(x-34*s,30*s,34*s),(x,0,8*s),5.2e4*s*s*e,(1,.985,.96),size=9*s);light('AREA',(x+26*s,-44*s,22*s),(x,0,7*s),1.5e4*s*s*e,(.9,.95,1),size=16*s)
    lamps();sets=(A,B,C,D,E)
    def frame(t):
        k=sum(t>=c for c in CUTS)
        for i,g in enumerate(sets):
            for o in g: o.hide_render=i!=k
        if k==0:
            beat=sum(math.exp(-4.5*(t-b)) for b in BEATS if t>=b);mind.animate(t,.10*beat);apex.o.matrix_basis=home@Matrix.Diagonal((1+.004*math.sin(1.1*t),1+.05*math.sin(1.1*t),1+.007*math.sin(1.1*t),1));apex.eyes([22+16*beat]*6);apex.mane(.27+.08*beat)
            for f in flags: f.wave(t)
            swap(leaf,strip(t,paper));p=path(t,(0,(1.6,-33,2.6)),(3.2,(.8,-23,3.0)),(6.5,(0,-13.5,4.6)));look(p,(0,path(t,(0,(70,)),(6.5,(100,)))[0],18.5),25)
            r=np.random.default_rng(1);drift=[[float((x+2.2*t+90)%180-90),float(y),.4,float(q),.004+.012*min(1,abs(x)/40),.62,.61,.60] for x,y,q in zip(r.uniform(-90,90,26),r.uniform(10,150,26),r.uniform(2,5,26))]
            return dict(puffs=dust_banks()+drift,clear=[[-168,345,85,95,.75],[166,350,100,95,.75]])
        u=t-CUTS[k-1];x=RIDGE[k-1];rn=np.random.default_rng(k)
        def mist(n,w,y,z,q,den,c=(.34,.34,.35)): return [[float(x+(a*w+3*u*q*.12)),float(y+b*w*.15),float(z+e*q*.4),float(q*(.7+.6*g)),float(den*9/q),*c] for a,b,e,g in rn.uniform(-1,1,(n,4))]
        fog=dict(start=(75,230,75,330)[k-1],density=1/260,ceiling=0,gap=.3,width=30,grey=(.42,.36,.26,.16)[k-1])
        if k==1:   # the map folds up over itself, one corner first
            s=smooth(u,.18,1.05)
            def fold(a,d,p):
                hinge=.815+.03*(a-.5);over=np.maximum(0,d-hinge)*24;w=np.clip(s*1.5-.5*(1-a),0,1);w=w*w*(3-2*w);q=2.75*w*np.clip(over/.8,0,1);j=over>0;y0=p[:,1]
                p[:,2]=np.where(j,(1-hinge)*24-over*np.cos(q),p[:,2]);p[:,1]=np.where(j,y0-over*np.sin(q)-.35*w,y0);return p
            fox.bend(fold);p=path(u,(0,(x+6,-66,7)),(1.3,(x+2.5,-60,8)));look(p,(x+.4,0,9.8),37)
            return dict(puffs=mist(14,34,-14,-3.5,4,.035)+mist(10,40,12,-1,6,.05,(.16,.17,.20)),fog=fog,sky=dict(base=.05,gap=[-24,14,.55],tints=[[20,9,14,10,0,.02,.09]]),exposure=1.1)
        if k==2:   # the head slides back under the shell and the whole hill sinks a little
            s=smooth(u,.12,.95)
            def hide(a,d,p):
                w=np.exp(-(np.maximum(0,np.hypot((a-.70)/np.where(a>.7,.5,.17),(d-.40)/.17)-.55)/.42)**2)*s*np.clip((.56-d)/.09,0,1);p[:,0]+=-.13*110*w-(a-.66)*110*.42*w;p[:,2]+=-.035*110*w-(.42-d)*110*.42*w;p[:,1]+=9*w;return p
            tort.bend(hide);tort.o.location.z=-32-2.2*smooth(u,.5,1.2);p=path(u,(0,(x+34,-212,-3)),(1.3,(x+20,-198,2)));look(p,(x+6,0,35),33)
            return dict(puffs=mist(18,170,-60,-14,14,.03)+mist(14,190,60,2,24,.06,(.22,.22,.23)),fog=fog,sky=dict(base=.09,gap=[14,18,.60],tints=[]),exposure=1.1)
        if k==3:   # it throws itself against the chains until they snap tight
            s=keys(u,(0,0),(.16,-.25),(.42,1));jolt=max(0,u-.40);d=math.exp(-6*jolt)*math.sin(38*jolt)*(jolt>0);strain=.10*math.sin(23*u)*(u>.42);o=Vector((1.5*s+.25*d+strain,-3.6*s-.4*d,-.4*abs(s)+.2*d));boar.o.location=Vector((x,0,-7))+o;boar.o.rotation_euler=(.05*s,-.05*s+.012*d,0)
            hold=[((-6,-2.5,11.5),(-21,-8,3.6)),((5.5,-5,7),(19,-13,3.6)),((-2,-6,6.5),(-15,-19,3.6)),((6,-4,12),(24,3,3.6))];swap(links_o,links([chain(np.array(a)+[x,0,0]+np.array(o),np.array(b)+[x,0,0],2.6*max(0,1-1.02*s),.62,.5*d) for a,b in hold],.62,iron))
            p=np.array(path(u,(0,(x+7,-68,3.2)),(1.3,(x+3,-60,3.8))))+shake(t,.05+.5*math.exp(-5*jolt)*(jolt>0),12);look(p,(x+.5,0,11.5),33,roll=2*d)
            burst=[[float(x+a*17),float(-9+b*5),float(-1.5+3*jolt*(1+e)),float(1.2+3.5*jolt),float(.16*math.exp(-1.6*jolt)*(jolt>0)),.20,.13,.12] for a,b,e in rn.uniform(-1,1,(22,3))]
            return dict(puffs=burst+mist(16,44,-16,-4,5,.05,(.24,.17,.16))+mist(8,50,14,0,8,.05,(.20,.05,.04)),fog=fog,sky=dict(base=.05,gap=[24,14,.45],tints=[[-14,9,18,12,.12,.005,.003]]),exposure=1.1)
        giant.o.location.z=-26+.6*math.sin(1.5*u);puffs=[]   # ten futures catch fire one after another
        for i,(o,at) in enumerate(futures):
            s=smooth(u,.03*i,.03*i+.22);b=5.4*s*(1+.05*math.sin(17*u+i*2));a=.5*u+i*.6;o.matrix_basis=Matrix.Translation(at+Vector((1.2*math.sin(a),0,1.2*math.cos(1.3*a))))@Matrix.Rotation(.8*u+i,4,'Z')@Matrix.Scale(max(.01,b),4)
            for j in range(4): h=(j/4+1.4*u+i*.37)%1;puffs.append([float(at.x+1.5*math.sin(5*h+i)),float(at.y-1),float(at.z+4+17*h),float(4.4-2.2*h),float(.13*s*(1-h)),*((2.2,.13,.05) if h<.5 else (.12,.03,.028))])
        p=path(u,(0,(x-22,-305,6)),(1.6,(x-6,-280,12)));look(p,(x,0,62),28)
        return dict(puffs=puffs+mist(18,170,-80,-6,16,.03,(.06,.10,.19))+mist(12,190,60,2,26,.04,(.05,.09,.18)),glow=1.2,fog=fog,sky=dict(base=.02,low=.07,clouds=.6,gap=[-10,20,.22],tints=[[8,14,20,14,0,.02,.08]]),exposure=1.1)
    return frame
