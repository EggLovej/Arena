"""Shot 10: the duel. Apex leaps through a rain of blue glass; behind its horns the storm gathers one last bolt; they meet at
6.0 s and the light burns everything out to blank paper."""
from world import *
from t2.blows import bolt,slivers
DUR,BLUR,CUTS=8,True,(2.4,4.4)
MEET=6.0
MIND=np.array([120,60,165.]);GATHER=MIND+[-62,-58,-4]   # the storm, and where its last bolt gathers
ICE=(.34,.66,1)
RAIN=(((0,-52,55),(62,58,75),2.0),((120,-330,175),(95,62,75),1.7),((10,-170,135),(230,120,130),3))   # per angle: middle and half size of the box of falling glass, and the size of its pieces
def shard(rng):
    """One sliver of broken pane, about 2 m long, as Mesh data."""
    n=rng.integers(4,7);a=np.sort(rng.uniform(0,2*math.pi,n));q=rng.uniform(.65,1,n);v=np.r_[np.stack([q*np.cos(a),.38*q*np.sin(a),0*a],-1),[[0,0,.07],[.1,0,-.07]]]
    return v,[f for i in range(n) for f in((i,(i+1)%n,n),((i+1)%n,i,n+1))]
def glass():
    """Blue glass that flashes as its faces turn past the light."""
    m=mat('shard',(.02,.09,.32),.10,ICE,0,Specular_IOR_Level=1);n=Nodes(m);d=n.add('VectorMath',operation='DOT_PRODUCT');n.link(n.add('NewGeometry').outputs['Normal'],d.inputs[0]);d.inputs[1].default_value=(.45,-.62,.64)
    n.link(n.math('ADD',n.math('MULTIPLY',n.math('POWER',n.math('ABSOLUTE',d.outputs['Value']),12),5.5),.06),n.bsdf.inputs['Emission Strength']);return m
def build(sc):
    r=np.random.default_rng(10);floor=page(road=False,size=30000);floor.data.materials[0]=mat('abyss',(.012,.013,.016),1);floor.location.z=-55;mind=Instinct(MIND,tendrils=46);apex=Apex(172,step=2)
    shade=link(bpy.data.objects.new('shade',apex.o.data.copy()));dark=mat('shade',(.004,.004,.005),.42);q=Nodes(dark);clear=q.add('MixShader');q.link(q.add('TexImage',image=bpy.data.images.load(os.path.join(WORK,'apex_col.png'))).outputs[1],clear.inputs[0]);q.link(q.add('BsdfTransparent').outputs[0],clear.inputs[1]);q.link(q.bsdf.outputs[0],clear.inputs[2]);q.link(clear.outputs[0],q.out.inputs[0]);shade.data.materials.clear();shade.data.materials.append(dark)
    pane=glass();shapes=[mesh('shard',*shard(r),[pane]) for _ in range(7)]
    rain=[(link(bpy.data.objects.new('shard',shapes[k%7])),r.uniform(-1,1,3),Vector(r.normal(size=3)).normalized(),r.uniform(0,6.3),r.uniform(-1.9,1.9),r.uniform(.35,1)**2) for k in range(260)]
    far=r.uniform(-1,1,(1100,3));fa=r.normal(size=(1100,3));fa/=np.linalg.norm(fa,axis=1)[:,None];fs=r.uniform(.4,1,1100)**3
    cloud,sparks,strike,wave=[link(bpy.data.objects.new(n,bpy.data.meshes.new(n))) for n in('cloud','sparks','strike','wave')]
    red=mat('spark',(0,0,0),1,(1,.10,.03),6);hot=mat('white',(0,0,0),1,(.75,.88,1),9)
    # points along the beast's ragged edge, where sparks and black dust tear loose
    al=np.load(os.path.join(WORK,'apex.npz'))['al'];k=al.shape[0]/1254;p=r.uniform(40,1210,(6000,2));d=np.hypot(p[:,0]-627,p[:,1]-640);p=p[(d>330)&(al[(p[:,1]*k).astype(int),(p[:,0]*k).astype(int)]>.5)];edge=p[:560];ea=r.uniform(0,1,560);ev=r.normal(size=(560,3));er=r.uniform(.07,.30,560)
    storm=light('AREA',(-90,-260,190),(0,0,60),1,(.10,.40,1),size=110);back=light('AREA',(60,260,260),(0,60,60),1,(.85,.93,1),size=110);side=light('AREA',(-260,120,200),(-60,0,100),1,(.62,.80,1),size=80)
    core=light('POINT',GATHER,(0,0,0),1,(.45,.72,1),shadow_soft_size=12);eyes=[light('POINT',(0,0,0),(0,0,-1),1,RED,shadow_soft_size=2) for _ in range(2)];sky_light((.5,.65,1),.02);under=light('POINT',MIND-[0,20,60],(0,0,0),3e4,(.1,.38,1),shadow_soft_size=26)
    body=[mind.mind,mind.bolt,mind.legs,mind.beads,*mind.root.children]
    def frame(t):
        cut=(t>=2.4)+(t>=4.4);s=t-MEET;hit=smooth(s,0,.12);o=apex.o;puffs=[]
        for b in body: b.hide_render=cut==0
        o.hide_render=cut==1;shade.hide_render=cut!=1;charge=keys(t,(2.4,.05),(4.4,.55),(5.8,1))
        if cut==0:   # at us and over us
            k=t/2.4;o.location=(6-8*k,146-82*k,-62+66*k);o.rotation_euler=(math.radians(2+15*k),math.radians(-7+9*k),math.radians(6-10*k));o.scale=(1+.08*k,)*3;trail=np.array([0,55,-60.]);stream=(-.01,-.045)
            look((12-3*k,-112,16+3*k),(2-2*k,60,50+44*k),23);sh=shake(t,.25,5,1);sc.camera.location+=Vector(sh)
        elif cut==1:   # over its horns, into the storm
            k=(t-2.4)/2;shade.location=(118-3*k,-272+34*k,2+18*k);shade.scale=(-1,1,1);shade.rotation_euler=(math.radians(-8),math.radians(3-6*k),0);o.matrix_basis=Matrix.LocRotScale(shade.location,shade.rotation_euler,shade.scale);trail=np.array([0,-30,-60.]);look((122-5*k,-395+10*k,166+6*k),(112,60,174-3*k),24+13*k*k)
        else:   # from the side: they close, and meet
            k=(t-4.4)/1.6;u=k if k<1 else 1+.25*(1-math.exp(-4*(k-1)));o.location=(-140+84*u,20,26+46*u);o.rotation_euler=(math.radians(6),math.radians(-13+7*u),math.radians(24));o.scale=(1.02+.05*u,)*3;trail=np.array([-75,20,-42.]);stream=(-.075,-.045)
            look((-8+10*k,-330+22*k,118+8*k),(-14+24*k,0,140+8*k),keys(t,(4.4,25),(6,28)),roll=-3+3*k)
            if s>0: sc.camera.location+=Vector(shake(t,5*math.exp(-2.5*s),11,2))
        storm.location,side.location=(((-90,-260,190),(-260,120,200)),((-20,-215,170),(258,-215,170)),((-60,-260,240),(-300,90,200)))[cut];storm.data.energy=(1.1e6,3.5e5,3e5)[cut];side.data.energy=(1.5e6,2e5,2.2e6)[cut];back.data.energy=(5e6,2e5,1.5e6)[cut]
        for l in(storm,side): l.rotation_euler=(Vector(((0,60,60),(118,-260,130),(-90,10,120))[cut])-l.location).to_track_quat('-Z','Y').to_euler()
        core.data.energy=1.5e5+2.2e6*charge*(cut>0)+9e6*hit;meet=np.array([4,-75,160.]);core.location=meet if s>0 else GATHER+[0,-14,0]
        if cut!=1:
            apex.move(1.4*t,1.6,1.8,stream);apex.eyes([34]*6);apex.mane(.34)
            for l,(x,y) in zip(eyes,EYES): l.location=apex.at(x,y+12,8);l.data.energy=8e3
        age=(ea+t*.55)%1;P=np.array([apex.at(x,y) for x,y in edge])+trail*(age*1.5)[:,None]+ev*(3+16*age)[:,None];D=trail*.045+ev*.8;swap(sparks,mesh('sparks',*slivers(P,D*(.8+er*4)[:,None],er*(1-age)**.5+.01),[red]))
        for i in range(0,150,3):
            a=float((ea[i]*7+t*.4)%1);c=np.array(apex.at(*edge[i]))+trail*a*1.3+ev[i]*8*a;puffs.append([*map(float,c),5+15*a,.08*(1-a)*min(1,6*a),.016,.004,.004])
        # the glass
        mid,half,size=RAIN[cut];boom=60*(1-math.exp(-2.5*s)) if s>0 else 0
        def place(u,v):
            c=np.array(mid)+np.array(half)*np.stack([u[...,0],u[...,1],(u[...,2]+1-v*t/half[2])%2-1],-1)
            if boom: w=c-meet;c=c+w/np.linalg.norm(w,axis=-1,keepdims=True)*boom
            return c
        for q,u,axis,a,spin,z in rain: q.location=place(u,7);q.rotation_euler=Matrix.Rotation(a+spin*t,3,axis).to_euler();near=(q.location-sc.camera.location).length;q.scale=(min(size*(.35+1.5*z),.055*near),)*3
        side_=np.cross(fa,fa[::-1]);side_/=np.linalg.norm(side_,axis=1)[:,None];an=(fs*9+t*(1.6*fs-.8))[:,None];c=place(far*1.25,6);near=np.linalg.norm(c-np.array(sc.camera.location),axis=1);l=np.minimum(size*(.18+1.1*fs),.02*near);swap(cloud,mesh('cloud',*slivers(c,(fa*np.cos(an)+side_*np.sin(an))*(2*l)[:,None],l*.22),[pane]))
        # the last bolt: every thought pours into one point, and it leaps
        strike.hide_render=cut==0;wave.hide_render=s<=0
        if cut:
            mind.power=1+.8*charge;mind.animate(t,.4*charge*(.5+.5*math.sin(37*t)));rr=np.random.default_rng(int(t*14));front=[p*1.05+MIND for p in mind.surf if p[1]<-12];pick=rr.permutation(len(front))[:int(3+9*charge)]
            P=[q for i in pick for q in bolt(rr,front[i],GATHER,.22+.28*charge,.11,1)]
            if t>5.62: goal=GATHER+(np.array(apex.at(640,430,8))-GATHER)*smooth(t,5.55,5.95);P+=[q for w in(1.9,.7,.5) for q in bolt(rr,GATHER,goal,w,.10,7)]
            V,F=tubes(P,6);b,f=balls([GATHER],[(1+6.5*charge)*(1+.08*math.sin(31*t))],24,16);swap(strike,mesh('strike',np.concatenate([V,b]),np.concatenate([F,f+len(V)]),[hot],smooth=True));puffs.append([*GATHER,10+22*charge,.05*charge,.35,.62,1.1])
            puffs+=[[MIND[0]+x,MIND[1]+y,MIND[2]+z,w,.011,.015,.035+.05*charge,.10+.13*charge] for x,y,z,w in haze]
        if s>0:
            a=np.linspace(0,2*math.pi,181);R=330*(1-math.exp(-1.25*s))*(1+.007*np.sin(7*a+1)+.006*np.sin(17*a+9*s)+.004*np.sin(41*a));edge_=meet+np.stack([R*np.cos(a),0*a,R*np.sin(a)],-1);swap(wave,mesh('wave',*tubes([(edge_,.55+1.6*s)],5),[hot],smooth=True))
            puffs+=[[*map(float,q),8+42*s,.035*math.exp(-s),.30,.45,.80] for q in edge_[:-1:12]]+[[float(meet[0]+x),float(meet[1]),float(meet[2]+z),10+46*s,.024*smooth(s,0,.12),1.3+1.5*s,1.45+1.5*s,1.8+1.5*s] for x,z in((0,0),(-18*s,25*s),(22*s,-12*s),(-30*s,-26*s))]
        puffs+=[[x,900,sc.camera.location.z+r_,190,.006,*((.05,.010,.012) if x<-250 and cut==2 else (.012,.035,.10))] for x,r_ in zip(range(-900,1000,150),(10,-30,25,-10,35,-25,0,30,-20,15,-35,20,0))]   # cloud along the horizon
        puffs+=[[*p,.022,*c] for p,c in under_[cut]];sky=[dict(base=.02,low=.03,clouds=.40,gap=[4,26,.10],tints=[[0,26,32,24,0,.07,.24]]),dict(base=.02,low=.03,clouds=.38,gap=[0,20,.06],tints=[[0,6,34,24,0,.03+.03*charge,.12+.12*charge]]),dict(base=.02,low=.03,clouds=.55,gap=[0,20,.08],tints=[[20,14,18,20,0,.04+.03*charge,.14+.12*charge],[-24,16,16,18,.09,.006,.005]])][cut]
        return dict(puffs=puffs,sky=sky,white=keys(t,(5.97,0),(6.05,.40),(6.3,.06),(6.9,.62),(7.25,1)),exposure=1.05+.8*smooth(s,.1,1.1),vignette=.5*(1-hit),fog=dict(start=120,density=1/1600,grey=.03,gap=.05))
    # what lies far below in each angle: cloud, not ground
    under_=[[((float(m[0]+x),float(m[1]+y),float(m[2]+z),float(w)),(.012,.03,.085) if h<280 or x>-40 else (.05,.012,.014)) for x,y,z,w in zip(r.uniform(-1,1,26)*h,r.uniform(0,90,26),r.normal(0,12,26),r.uniform(28,46,26))] for m,h in(((0,60,-45),130),((118,-120,40),260),((0,60,5),280))]
    haze=[(k*r.uniform(40,130),r.uniform(0,90),r.uniform(-50,70),r.uniform(26,46)) for k in(-1,1) for _ in range(11)]
    return frame
