"""Shot 2: the pencil cuts a canyon across the page, we race along its floor, and ten fortresses stand up in the layout of the real board."""
import json
from world import *
DUR=7
BLUR=True
K,W,D,EDGE=2,20,28,46   # metres per unit of the board; the canyon's half width and depth; where flat ground begins beside it
ORDER='crossroads upper_gate lower_gate north_farm south_mine east_post north_mine south_farm red_post blue_post'.split()   # one stands up every half second
HIT={b:2+.5*i for i,b in enumerate(ORDER)}
RF=72
def canyon(tip,x0,x1,mats,rough):
    """The torn page round the canyon, cut as far as x = tip, and the uncut page beyond."""
    x=np.arange(x0,max(tip,x0+12),4.);n=len(x);open_=np.clip((x-x0)/35,0,1)*np.clip((tip+6-x)/80,.12,1);lip=np.clip((tip-x)/110,0,1)*np.clip((x-x0)/80,0,1);V=[];F=[];m=0
    for s,j in((1,0),(-1,1)):
        q=rough[j,:n];rows=[(EDGE+0*x,0*x),(W+17+3*q[:,1],.5+1.5*lip),(W+6+2*q[:,2],lip*(5+3*q[:,3]))]   # flat page, then the torn lip, then paper in layers down to the floor
        rows+=[((W+2-1.2*i+2.2*q[:,4+i])*open_,lip*np.maximum(0,6+4*q[:,3])*(i==0)-D*(i/6)**1.2) for i in range(7)]
        k=len(rows);V.append(np.stack([np.stack([x,s*y,z],-1) for y,z in rows]).reshape(-1,3));i=np.arange(k*n).reshape(k,n);F.append(np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)+m);m+=k*n
    e=x[-1];V.append(np.array([[e,-EDGE,0],[x1,-EDGE,0],[x1,EDGE,0],[e,EDGE,0]]));F.append(np.array([[0,1,2,3]])+m);F=np.concatenate(F);a=np.arange(len(F))//(n-1);return mesh('canyon',np.concatenate(V),F,mats,(a%(k-1)>=2)&(a<2*k-2))
def build(sc):
    board=json.load(open(os.path.join(WORK,'match.json')))['board'];at={b['id']:np.array([(b['x']-500)*K,(400-b['y'])*K],float) for b in board['bases']};x0,x1=at['red_post'][0],at['blue_post'][0]
    white=page(road=False);paper=white.data.materials[0];s=90000
    swap(white,mesh('page',[(-s,EDGE,0),(s,EDGE,0),(s,2*s,0),(-s,2*s,0),(-s,-s,0),(s,-s,0),(s,-EDGE,0),(-s,-EDGE,0),(-s,-EDGE,0),(x0,-EDGE,0),(x0,EDGE,0),(-s,EDGE,0),(x1,-EDGE,0),(s,-EDGE,0),(s,EDGE,0),(x1,EDGE,0)],np.arange(16).reshape(4,4),[paper]))
    floor=graphite('floor',.010,.05,.5,(.03,.9,1));floor.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=.27;obj('floor',[(x0,-EDGE,-D),(x1,-EDGE,-D),(x1,EDGE,-D),(x0,EDGE,-D)],np.array([[0,1,2,3]]),[floor])
    torn=mat('torn',(.8,.8,.8),.9);n=Nodes(torn);co=n.add('TexCoord').outputs['Object'];q=n.add('TexNoise',Vector=n.add('Mapping',Vector=co,Scale=(.03,.05,1.1)).outputs[0],Scale=1.3,Detail=9).outputs[0]   # paper torn across its layers
    n.link(n.grey(n.ramp(q,.32,.62,.30,.86)),n.bsdf.inputs['Base Color']);n.link(n.add('Bump',Strength=.9,Distance=1.2,Height=q).outputs[0],n.bsdf.inputs['Normal'])
    r=np.random.default_rng(6);rough=r.normal(0,1,(2,500,11));rough=np.stack([.55*sum(np.roll(rough,i,1) for i in range(-3,4))/2.6+.45*rough])[0]
    cut=link(bpy.data.objects.new('canyon',bpy.data.meshes.new('canyon')));ink=graphite('ink',.012,.05,.05);ink.node_tree.nodes['Principled BSDF'].inputs['Specular IOR Level'].default_value=.05;lines=link(bpy.data.objects.new('roads',bpy.data.meshes.new('roads')))
    pen=pencil();forts={}
    for i,b in enumerate(ORDER):
        gate=math.pi if b=='crossroads' else -math.pi/2;f=Fortress(*at[b],RF,None,gate,seed=i);forts[b]=f
        base=Solid();base.lathe([(RF*1.3,-60),(RF*1.22,-5),(RF*1.14,1.6),(.1,1.8)],72,0);q=link(bpy.data.objects.new('ground',base.data('ground',[paper])));q.parent=f.o   # it brings its own ground, or the canyon would run through the yard
    strokes=[]   # (points, half widths, time it starts, time it is done)
    for b in ORDER: a=np.linspace(0,2*np.pi,90)+r.uniform(0,6);strokes.append((at[b]+RF*1.36*np.stack([np.cos(a),np.sin(a)],-1),4+r.normal(0,.7,90),HIT[b]-.5,HIT[b]))
    for e in board['edges']:
        a,b=sorted((e['a'],e['b']),key=HIT.get);p,q=at[a],at[b]
        if p[1]==q[1]: continue   # the canyon is that road
        d=(q-p)/np.linalg.norm(q-p);p,q=p+d*RF*1.3,q-d*RF*1.3;n=int(np.linalg.norm(q-p)/9);u=np.linspace(0,1,n)[:,None];side=np.array([-d[1],d[0]]);strokes.append((p+(q-p)*u+side*(3*np.sin(9*u+r.uniform(0,6))),10+r.normal(0,1.6,n),HIT[b]-.55,HIT[b]+.05))
    def drawn(t):
        V=[np.zeros((4,3))];F=[np.array([[0,1,2,3]])];m=4
        for p,w,a,b in strokes:
            n=int(len(p)*np.clip((t-a)/(b-a),0,1))
            if n<3: continue
            q=p[:n];d=np.gradient(q,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];c=np.stack([-d[:,1],d[:,0]],-1)*w[:n,None];V.append(np.r_[np.c_[q+c,np.full(n,.7)],np.c_[q-c,np.full(n,.7)]]);i=np.arange(n-1);F.append(np.stack([i,i+1,i+1+n,i+n],-1)+m);m+=2*n
        swap(lines,mesh('roads',np.concatenate(V),np.concatenate(F),[ink]))
    light('SUN',(-260,900,420),(0,0,0),3.3,(1,.985,.96),angle=.04);light('SUN',(-500,-900,500),(0,0,0),.45,angle=.4);sky_light((.80,.82,.86),.10)
    lamp={b:light('POINT',(*(at[b]+[0,-RF*1.5]),30),(0,0,0),0,c,shadow_soft_size=20) for b,c in(('red_post',(1,.05,.025)),('blue_post',(.10,.38,1)))}
    dust=[(b,a,r.uniform(.6,1.4),r.uniform(.5,1.5)) for b in ORDER for a in np.linspace(0,2*np.pi,14,endpoint=False)]
    def frame(t):
        tip=float(path(t,(0,x0+300),(1.9,130),(3.6,x1),(9,x1)));swap(cut,canyon(tip,x0,x1,[paper,torn],rough))
        p=path(t,(3.5,(x1,0,-D)),(4.4,(x1+30,330,260)),(5.6,(700,1300,120)),(7,(570,1900,8))) if t>3.5 else (tip,3*math.sin(9*t),-D)
        pen.matrix_basis=Matrix.Translation(p)@Matrix.Rotation(math.radians(keys(t,(0,-15),(3.5,-12),(6,7))),4,'Y')@Matrix.Rotation(math.radians(8+1.2*math.sin(8*t)),4,'X')@Matrix.Scale(1.25,4);drawn(t);shine=[]
        for b,f in forts.items():
            u=np.clip((t-HIT[b]+.04)/.85,0,1);f.rise(1-(1-u)**3+.012*math.sin(min(1,u)*math.pi*3)*(1-u));f.o.hide_render=t<HIT[b]-.05
            for c in f.o.children_recursive: c.hide_render=f.o.hide_render or c.name.startswith('pole')
            if b in lamp: k=smooth(t,HIT[b]-.05,HIT[b]+.4);f.set_owner({'r':'red','b':'blue'}[b[0]] if k else None,3*k);lamp[b].data.energy=6e5*k
            f.wave(t)
        c=path(t,(0,(-1130,-70,200)),(1.35,(-765,2,-6)),(2.3,(-590,0,-13)),(2.8,(-540,-12,28)),(3.4,(-560,-90,100)),(4.3,(-640,-400,235)),(5.5,(-380,-950,420)),(7,(-20,-1390,610)))
        e=path(t,(0,(-480,0,10)),(1.3,(0,0,6)),(2.4,(0,0,42)),(3.4,(0,60,40)),(4.3,(60,60,10)),(5.5,(40,380,0)),(7,(0,560,0)))
        jolt=sum(math.exp(-6*(t-h)) for h in HIT.values() if t>=h);c=c+shake(t,.35,8,1)*(t<2.6)+shake(t,.9*jolt,21,2);look(c,e,20,roll=keys(t,(0,-3),(1.3,4),(2.4,-2),(3.4,-5),(5,0))).data.clip_end=3e5
        puffs=[]
        if t<3.7:
            for i in range(20): a=((i/20+t*1.4)%1);g=float(tip-10-190*a);puffs.append([g,(24+26*a)*(1 if i%2 else -1)*(1+.3*math.sin(5*i)),8+55*a*(.6+.4*math.sin(3*i)),16+34*a,.032*(1-a),.05,.05,.052])   # what the tip throws up
        for b,a,u,w in dust:
            g=t-HIT[b]
            if 0<g<3: q=RF*(1.05+1.1*u*(1-math.exp(-2.2*g)));puffs.append([float(at[b][0]+q*math.cos(a)),float(at[b][1]+q*math.sin(a)),float(10+34*w*(1-math.exp(-1.8*g))),24+30*(1-math.exp(-1.6*g)),.040*math.exp(-1.5*g),.13,.13,.132])
        for i in range(12): puffs.append([-1500+270*i+12*t,700+260*math.sin(3*i),20,150,.0022,.5,.495,.48])   # mist beyond the board
        for a in np.radians(np.arange(-60,140,13)): puffs.append([float(9000*math.sin(a)),float(9000*math.cos(a)),60,1000,.0008,.50,.495,.48])   # haze where the page meets the sky
        return dict(puffs=puffs,exposure=1.12,sky=dict(base=.05,clouds=.8,low=.2,gap=[keys(t,(2.6,84),(5,8)),18,.62],tints=[]),fog=dict(start=500,density=1/3200,ceiling=700,low=1.2,gap=.6,width=200))
    return frame
