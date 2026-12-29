"""Shot 4: Instinct. We glide along its lightning from thought to thought, fall back to see the whole mind hanging over the
eastern citadel, and where its tendrils touch the ground blue glass soldiers stand up out of the light."""
from world import *
from soldiers import hero
from t2.blows import bolt
DUR=9
BLUR=True
MIND=np.array([0,100,124.])
SOLDIERS=((5.55,2.25,-209.7,-2.0),(7.45,-4.4,-203.5,-1.25),(8.75,.2,-193,-1.6))   # when one stands up, where, and its heading
FLASHES=(.55,1.5,2.35,3.35,4.15,5.0,5.55,6.6,7.45,8.2,8.75)
def flash(t): return min(1,sum(math.exp(-6*(t-f))*(.75+.25*math.sin(60*t)) for f in FLASHES if t>=f))
def splinters(rng,n):
    """Slivers of glass flying out of a burst: a function of the seconds since, giving vertices and faces."""
    a=rng.uniform(0,2*math.pi,n);out=rng.uniform(.3,2.6,n);v=np.stack([out*np.cos(a),out*np.sin(a),rng.uniform(1.2,5,n)],-1);size=rng.uniform(.03,.13,n);axis=rng.normal(size=(n,3));axis/=np.linalg.norm(axis,axis=1)[:,None];side=np.cross(axis,rng.normal(size=(n,3)));side/=np.linalg.norm(side,axis=1)[:,None];spin=rng.uniform(-7,7,n)
    f=np.array([[0,1,2],[1,0,3],[2,1,3],[0,2,3]])
    def at(s):
        c=v*(1-math.exp(-1.6*s))/1.6;c[:,2]=np.maximum(c[:,2]-1.9*s*s,.02);q=(spin*s)[:,None];d=axis*np.cos(q)+np.cross(axis,side)*np.sin(q);k=(size*max(0,1-s/2.6))[:,None]
        return np.stack([c+d*k*1.6,c-d*k*1.1+side*k*.35,c-d*k*.9-side*k*.35,c+np.cross(d,side)*k*.3],1).reshape(-1,3),(f[None]+4*np.arange(n)[:,None,None]).reshape(-1,3)
    return at
def build(sc):
    page(road=False,size=30000);fort=Fortress(0,-20,36,'blue',seed=2);fort.set_owner('blue',4);mind=Instinct(MIND,tendrils=64,reach=[(x,y+.3,h) for (_,x,y,_),h in zip(SOLDIERS,(34,40,46))]);first=len(mind.T)-3
    for k,T in enumerate(mind.T):   # leave the fortress and the ground in front of us clear, but for the three that matter
        if k>=first: T.update(fine=.075,beads=np.linspace(0,1,14))
        else:
            x,y=T['e'];T['e'][1]=max(y,-150);T['e'][0]+=math.copysign(58,x)*(abs(x)<60 and y<-20)
    mats=army_materials('blue');r=np.random.default_rng(4);e=np.array([T['e']+MIND[:2] for T in mind.T[:first]]);e=e[e[:,1]<0];army('blue',np.c_[np.repeat(e,5,0)+r.normal(0,5,(5*len(e),2)),np.zeros(5*len(e))],-math.pi/2,mats)
    light('SUN',(-120,300,120),(0,0,0),.16,(.75,.85,1),angle=.1);sky_light((.5,.65,1),.012);under=light('POINT',(0,30,70),(0,0,0),1,(.10,.38,1),shadow_soft_size=26);front=light('POINT',(-75,-135,60),(0,0,0),1,(.22,.50,1),shadow_soft_size=20)
    born=[]
    for i,(t0,x,y,h) in enumerate(SOLDIERS):
        o=link(bpy.data.objects.new('born',hero('blue',mats,'rise',0,int(t0))));o.location=(x,y,0);o.rotation_euler=(0,0,h);g=link(bpy.data.objects.new('glass',bpy.data.meshes.new('glass')));g.location=(x,y,0)
        ring=obj('ring',*tubes([(np.stack([np.cos(np.linspace(0,6.3,60)),np.sin(np.linspace(0,6.3,60)),0*np.linspace(0,6.3,60)],-1),.012)],5),[mat('ring%d'%i,(0,0,0),1,(.45,.75,1),0)]);ring.location=(x,y,.03)
        born.append((t0,o,g,ring,light('POINT',(x,y,.5),(x,y,0),1,(.30,.62,1),shadow_soft_size=.35),light('AREA',(x-1.7,y+1.9,3.4),(x,y,1.2),1,(.62,.80,1),size=1.2),splinters(np.random.default_rng(40+i),90)))
    # the lightning we follow: a walk over the thoughts at the front of the mind
    way=[];free=list(range(len(mind.surf)))
    for k,x in enumerate(np.linspace(-66,60,13)): i=min(free,key=lambda i:np.linalg.norm(mind.surf[i]-[x,-60,8+12*math.sin(1.1*k)]));free.remove(i);way.append(mind.surf[i]*1.05)
    running=r.uniform(0,1,len(mind.net));walk=link(bpy.data.objects.new('walk',bpy.data.meshes.new('walk')));walk.parent=mind.root
    motes=np.stack([r.uniform(-90,90,500),r.uniform(-25,40,500),r.uniform(60,175,500)],-1);low=np.stack([r.uniform(-14,14,160),r.uniform(-212,-175,160),r.uniform(.1,7,160)],-1);dust=link(bpy.data.objects.new('dust',bpy.data.meshes.new('dust')))
    mist=[(r.uniform(-150,150),r.uniform(-165,30),r.uniform(9,20),r.uniform(0,6.3)) for _ in range(60)]
    storm=[(MIND[0]+k*r.uniform(50,120),MIND[1]+r.uniform(-10,90),r.uniform(70,190),r.uniform(26,46),r.uniform(0,6.3)) for k in(-1,1) for _ in range(13)]
    def frame(t):
        fl=flash(t);fort.wave(t)
        for k,(t0,*_) in enumerate(SOLDIERS): mind.T[first+k]['lift']=keys(t,(t0-1.6,26+6*k),(t0-.06,.1))
        mind.animate(t,.55*fl);under.data.energy=2.6e4*(1+2.5*fl);front.data.energy=5e4*(.6+4*fl)
        h=t/.30;n=min(int(h),len(way)-2);rr=np.random.default_rng(int(t*12)+99);seg=way[max(0,n-3):n+1];seg=seg+[way[n]+(way[n+1]-way[n])*min(1,h-n)];pulses=[]
        for q,u in zip(mind.net,running): f=(u+t*(.25+.4*u))%1*8;i=int(f);pulses.append(q[i]+(q[i+1]-q[i])*(f-i))   # thoughts running along the cords
        V,F=tubes([p for a,c in zip(seg,seg[1:]) for p in bolt(rr,a,c,.16,.10,4)],6);b,f=balls(seg+pulses,[.5+1.1*math.exp(-3*abs(h-i-max(0,n-3))) for i in range(len(seg))]+[.38]*len(pulses),10,6);swap(walk,mesh('walk',np.concatenate([V,b]),np.concatenate([F,f+len(V)]),[mind.hot],smooth=True));mind.bolt.hide_render=t<3.2
        q=np.concatenate([motes+np.stack([1.5*np.sin(.5*t+motes[:,1]),1.2*np.sin(.4*t+motes[:,0]),.9*t+0*motes[:,0]],-1),low+np.stack([.3*np.sin(.6*t+low[:,2]*9),.25*np.sin(.5*t+low[:,0]*7),.12*t+0*low[:,0]],-1)])
        swap(dust,mesh('dust',*balls(q,np.r_[.07+.09*(np.arange(500)%7)/7,.006+.010*(np.arange(160)%5)/5],6,4),[mind.node]))
        puffs=[[x+1.5*t,y,1.5+1.5*math.sin(.3*t+p),w,.012,.018,.032+.02*fl,.065+.06*fl] for x,y,w,p in mist]
        puffs+=[[x+4*math.sin(.2*t+p),y,z,w,.013,.012+.03*fl,.030+.10*fl,.085+.32*fl] for x,y,z,w,p in storm]   # the storm it hangs in, lit by its own flashes
        for t0,o,g,ring,l,rim,fly in born:
            s=t-t0;o.hide_render=g.hide_render=s<=0;ring.hide_render=not 0<s<.6
            l.data.energy=0 if s<-.4 else 60*smooth(s,-.4,0)+(900*math.exp(-3.5*s)+70*math.exp(-.5*s) if s>0 else 0)
            rim.data.energy=75*smooth(s,.1,.9)
            if s>0: swap(o,hero('blue',mats,'rise',min(1,s/1.15),int(t0)));swap(g,mesh('glass',*fly(s),mats[1:],np.arange(360)//4%2));ring.scale=(2.4*(1-math.exp(-3*s)),)*2+(.6,);set_glow(ring.data.materials[0],9*math.exp(-4*s))
            if -.3<s<2.5: k=math.exp(-2.2*max(0,s))*smooth(s,-.3,.05);puffs+=[[o.location.x,o.location.y,.35+.5*max(0,s),.55+1.1*max(0,s),.9*k,.20,.50,1.0],[o.location.x,o.location.y,.2,1.6+1.5*max(0,s),.12*k,.10,.32,.80]]
        look(path(t,(-.8,(-70,28,134)),(.6,(-52,13,144)),(1.9,(-30,0,151)),(3.0,(-8,-14,146)),(4.2,(3,-124,84)),(5.2,(1.5,-203,8)),(6.1,(.2,-213.4,1.5)),(9.5,(.9,-215.4,1.3))),
             path(t,(-.8,(-20,58,139)),(.6,(-6,54,139)),(1.9,(14,54,138)),(3.0,(10,72,134)),(4.2,(3,60,102)),(5.2,(8,20,56)),(6.1,(14,20,15)),(9.5,(13,20,59))),keys(t,(0,24),(2.8,23),(5.4,19)),roll=keys(t,(0,-9),(2,5),(4.4,0)))
        focus(MIND+np.array(way[min(n+1,len(way)-1)]) if t<3.1 else (0,0,40),keys(t,(0,.06),(2.4,.06),(3.6,4)))
        return dict(puffs=puffs,glow=keys(t,(2.5,.6),(4,1)),sky=dict(base=.016,low=.03,clouds=.45+.5*fl,gap=[0,20,.04],tints=[[0,30,28,22,0,.018+.05*fl,.07+.16*fl]]),fog=dict(start=70,density=1/1300,grey=keys(t,(2.5,.008),(4.2,.03))+.02*fl,gap=.05),clear=[[*MIND,95,.5]])
    return frame
