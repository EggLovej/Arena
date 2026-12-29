"""Shot 1: low over the endless page; a pencil as tall as a mountain comes down through the clouds and lands at 5.0 s."""
from world import *
DUR=8
BLUR=True
LAND,S=5.0,3   # when the tip lands; the pencil is S times the size it has in the wide shots
X0,Y0,STEP,NX,NY=-900,-2300,4,450,700   # the part of the page that has relief
def heights():
    """The page seen from an ant's height: soft dunes with fine creases, flat towards its edges and where the tip lands."""
    r=np.random.default_rng(4);f=np.hypot(*np.meshgrid(np.fft.fftfreq(NY,STEP),np.fft.rfftfreq(NX,STEP),indexing='ij'))
    def n(size): q=np.fft.irfft2(np.fft.rfft2(r.standard_normal((NY,NX)))/(1+(f*size)**2)**1.6*(f>0),(NY,NX));return q/q.std()
    x=X0+STEP*np.arange(NX);y=Y0+STEP*np.arange(NY);X,Y=np.meshgrid(x,y);e=np.minimum(np.minimum(X-X0,x[-1]-X),np.minimum(Y-Y0,y[-1]-Y));k=np.clip(e/200,0,1)*np.clip((np.hypot(X,Y)-90)/1100,0,1)
    return X,Y,k*(5*n(260)+7*(1-np.abs(n(150)))+1.2*n(30))
def build(sc):
    paper=page(road=False);paper.location.z=-9;X,Y,Z=heights();i=np.arange(NX*NY).reshape(NY,NX);obj('dunes',np.stack([X,Y,Z],-1).reshape(-1,3),np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4),[paper.data.materials[0]],smooth=True)
    paper.location.z=-.4
    def ground(p): return Z[np.clip(((p[:,1]-Y0)/STEP).astype(int),0,NY-1),np.clip(((p[:,0]-X0)/STEP).astype(int),0,NX-1)]
    r=np.random.default_rng(8);P=[]
    for k in range(1500):   # paper fibres, half sunk
        n=26;a=r.uniform(0,6.28)+np.cumsum(r.normal(0,.10,n));ln=r.uniform(60,260)/n;q=np.stack([np.cumsum(np.cos(a)),np.cumsum(np.sin(a))],-1)*ln+[r.normal(0,260),r.uniform(-2100,300)];w=.5+3*r.random()**2.5
        if np.hypot(*q.T).min()>120: P.append((np.c_[q,ground(q)+w*(.55-1.8*np.abs(np.linspace(-1,1,n))**6)],w))
    obj('fibres',*tubes(P,8),[paper.data.materials[0]],smooth=True)
    pen=pencil();grain=next(q for q in pen.data.materials[1].node_tree.nodes if q.type=='MAPPING');grain.inputs['Scale'].default_value=(.5,.5,.0009);black=graphite('crack',.004,.02);C=[]
    for k in range(17):   # cracks: jagged ways out from the tip, some with a branch; the first three run under the camera
        ways=[(np.zeros(2),-1.72+.2*k,1500,20,0)] if k<3 else [(np.zeros(2),2*math.pi*(k+r.uniform(-.3,.3))/14,r.uniform(400,900),15,0)]
        while ways:
            p,a,ln,w,t0=ways.pop();n=int(ln/16);h=a+np.cumsum(r.normal(0,.1,n))*.6+r.normal(0,.5,n);q=p+np.cumsum(np.stack([np.cos(h),np.sin(h)],-1)*16,0);C.append((np.vstack([p,q]),w,t0))
            if w>8:
                for _ in range(2): j=r.integers(3,n-8);ways.append((q[j],h[j]+r.choice([-.8,.8]),ln*.4,5,j*16))
    cracks=link(bpy.data.objects.new('cracks',bpy.data.meshes.new('cracks')))
    def split(reach):
        V=[];F=[]
        for q,w,t0 in C:
            m=min(len(q),int((reach-t0)/16)+1)
            if m<3: continue
            q=q[:m];d=np.gradient(q,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];s=np.stack([-d[:,1],d[:,0]],-1)*(w*np.linspace(1,.04,m)*(1+.35*np.sin(np.arange(m)*2.3)))[:,None]
            k=len(V)*1;z=np.maximum(ground(q+s),ground(q-s))+2.5;V+=[*np.c_[q+s,z],*np.c_[q-s,z]];i=np.arange(m-1);F.append(np.stack([i,i+1,i+1+m,i+m],-1)+k)
        swap(cracks,mesh('cracks',np.array(V) if V else np.zeros((3,3)),np.concatenate(F) if F else np.array([[0,1,2,2]]),[black]))
    light('SUN',(620,900,560),(0,0,0),3.4,(1,.985,.96),angle=.04);light('SUN',(-500,-900,500),(0,0,0),.35,angle=.4);sky_light((.80,.82,.86),.10)
    a=np.linspace(0,2*math.pi,64,endpoint=False);ra=r.uniform(.86,1.14,64);rz=r.uniform(.3,1.2,64)
    def frame(t):
        after=max(0,t-LAND);z=path(t,(1.6,1150),(2.6,640),(4.0,215),(LAND,0),(5.6,-14),(8,-20)) if t>1.6 else 1150
        pen.matrix_basis=Matrix.Translation((0,0,z))@Matrix.Rotation(math.radians(5),4,'Y')@Matrix.Rotation(math.radians(-4),4,'X')@Matrix.Scale(S,4)
        split(1900*(1-math.exp(-after*1.1)))
        y=path(t,(0,-1950),(2.5,-1230),(5,-760),(8,-600));x=path(t,(0,-190),(2.5,-60),(5,40),(8,75));h=path(t,(0,9),(1.2,20),(2.5,12),(3.6,18),(5,46),(8,60));c=np.array([x,y,h+ground(np.array([[x,y],[x,y+30],[x,y+60]])).max()])
        up=path(t,(0,-1.5),(1.7,3),(3.2,13),(4.2,9.5),(5,4),(5.8,1),(6.3,8),(7.2,28),(8,39));hit=math.exp(-after*2.1)*(after>0)
        c=c+shake(t,.5,3)+shake(t,16*hit,17,2);az=math.atan2(-x,-y)+math.radians(keys(t,(0,9),(2.4,3),(5,0)))
        look(c,c+100*np.array([math.sin(az),math.cos(az),math.tan(math.radians(up))]),20,roll=keys(t,(0,-5),(2.5,1.5),(5,0))+shake(t,1.6*hit,15,5)[0])
        puffs=[]
        for k in range(12):   # the cloud the pencil comes through, dragged down a little and torn open; only in front, as grade.py leaves a rim round things with bright puffs behind
            b=2*math.pi*k/12+.05*t;o=smooth(t,1.2,4.5);q=(170+230*o)*(1+.2*math.sin(5*k));puffs.append([q*math.cos(b),-abs(q*math.sin(b))-120,640-50*o+30*math.sin(3*k),130+40*math.sin(7*k),.004*smooth(t,1.4,3),.42,.42,.41])
        for k in range(34): x=-2145+130*k+25*t*(1+k%3);puffs.append([float(q) for q in(x,260+90*math.sin(4*k),6+6*math.sin(k),70,.004*math.exp(-(x/900)**2),.55,.545,.53)])   # mist lying between here and there, thinner to the sides
        if after:
            R=50+1350*(1-math.exp(-after*.75));fat=1+R/420;thin=math.exp(-after*.6)*(1-.85*smooth(t,6.1,7.3))
            for b,u,w in zip(a,ra,rz):   # the ring: a low dark wall that thins out as it runs
                for lift,big in((0,1),(.9,.72)): puffs.append([R*u*math.cos(b+lift*.05),R*u*math.sin(b+lift*.05),fat*(16*w+42*lift*w),30*fat*big,.042*thin/fat**.6,.014,.014,.015])
            for k in range(22): b=2.4*k;q=(30+13*k)*(1-math.exp(-after*1.6));puffs.append([q*math.cos(b),q*math.sin(b),(10+(9*k)%60)*(1-math.exp(-after*1.3))*1.6,(24+2.2*k)*(1+.4*after),.022*math.exp(-after*.45),.03,.03,.031])
        gap=keys(t,(.8,.02),(3.4,.62),(5,.6),(8,.5))
        return dict(puffs=puffs,exposure=1.25,wind=.05,clear=[[0,0,160,420,.8]],sky=dict(base=.03,clouds=.62,low=keys(t,(1,.05),(3.4,.14)),gap=[0,keys(t,(.8,8),(3.6,16)),gap],tints=[]),
            fog=dict(density=1/2200,ceiling=keys(t,(5.2,640),(7.6,1050)),low=1.6,gap=.5,width=20,grey=.12))
    return frame
