"""Shot 12: a white page in daylight; an ordinary pencil that nobody holds writes GRAPHITE, falls over and rolls away. One unit is a centimetre."""
from world import *
DUR=5
BLUR=True
FORMAT='PNG'   # a photograph: grade.py leaves its colours alone
H,R=2.9,.36    # height of the letters, half width of the pencil
# strokes in writing order: letter's width, then its strokes; an arc is (centre x, y, radii x, y, from, to in degrees)
LETTERS=[(.80,[(.44,.5,.42,.5,48,351),[(.47,.42),(.855,.42)]]),(.70,[[(0,1),(0,0)],[(0,.97),(.36,.97),'c',(.36,.50),(0,.48)],[(.26,.48),(.70,0)]]),(.84,[[(.42,1),(0,0)],[(.42,1),(.84,0)],[(.16,.34),(.68,.34)]]),
    (.66,[[(0,1),(0,0)],[(0,.97),(.38,.97),'c',(.38,.45),(0,.43)]]),(.74,[[(0,1),(0,0)],[(.74,1),(.74,0)],[(0,.51),(.74,.51)]]),(.04,[[(.02,1),(.02,0)]]),(.78,[[(0,.98),(.78,.98)],[(.39,.98),(.39,0)]]),(.60,[[(0,1),(0,0)],[(0,.98),(.60,.98)],[(0,.52),(.50,.52)],[(0,.01),(.61,.01)]])]
TIMES=[.200,.340,.371,.432,.502,.590,.620,.699,.730,.818,.888,.966,.997,1.076,1.107,1.159,1.229,1.317,1.347,1.435,1.505,1.593,1.623,1.711,1.742,1.794,1.864,1.952,2.022,2.092,2.123,2.210,2.280,2.368,2.399,2.442,2.473,2.517,2.547,2.600]   # start and end of each stroke, as in cues.json
def strokes():
    """[(points Nx2, start, end)]: the word, centred on the origin, with a hand's small unevenness."""
    r=np.random.default_rng(12);wide=sum(w for w,_ in LETTERS)+.27*(len(LETTERS)-1);x=-wide/2;out=[];T=iter(zip(TIMES[::2],TIMES[1::2]))
    for w,ss in LETTERS:
        for s in ss:
            if isinstance(s,tuple): cx,cy,rx,ry,a,b=s;a=np.radians(np.linspace(a,b,60));p=np.stack([cx+rx*np.cos(a),cy+ry*np.sin(a)],-1)
            elif 'c' in s: a,b,_,c,d=[np.array(q) if q!='c' else q for q in s];q=np.radians(np.linspace(90,-90,40));m=(b+c)/2;k=(b[1]-c[1])/2;p=np.vstack([a,np.stack([m[0]+1.25*k*np.cos(q),m[1]+k*np.sin(q)],-1),d])
            else: p=np.array(s,float)
            l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];u=np.linspace(0,l[-1],70);p=np.stack([np.interp(u,l,p[:,i]) for i in(0,1)],-1)
            p+=r.normal(0,.007,2)+.007*np.stack([np.sin(3.5*u/l[-1]*r.uniform(.6,1.5)+r.uniform(0,6)) for _ in(0,1)],-1);out.append(((p+[x,-.5])*H,*next(T)))
        x+=w+.27
    return out
def build(sc):
    sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=1.25
    m=mat('page',(.84,.835,.82),.9,Specular_IOR_Level=.2);n=Nodes(m);co=n.add('TexCoord').outputs['Object'];q=n.math('ADD',n.add('TexNoise',Vector=co,Scale=9,Detail=6).outputs[0],n.math('MULTIPLY',n.add('TexNoise',Vector=n.add('Mapping',Vector=co,Scale=(1,.12,1),Rotation=(0,0,.7)).outputs[0],Scale=14,Detail=3).outputs[0],.5))
    n.link(n.add('Bump',Strength=.35,Distance=.02,Height=q).outputs[0],n.bsdf.inputs['Normal']);obj('page',[(-200,-200,0),(200,-200,0),(200,200,0),(-200,200,0)],np.array([[0,1,2,3]]),[m])
    S=strokes();r=np.random.default_rng(2);V=[];F=[];when=[];across=[];k=0
    for p,a,b in S:   # each stroke is a ribbon that knows when each part of it was drawn
        c=len(p);d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9;w=.215*(1+.10*np.sin(np.linspace(0,7,c)+r.uniform(0,6)))*np.interp(np.linspace(0,1,c),[0,.04,.96,1],[.7,1,1,.75]);s=np.stack([-d[:,1],d[:,0]],-1)*w[:,None]
        z=np.full((c,1),.004+.0004*len(V));V.append(np.vstack([np.c_[p+s,z],np.c_[p-s,z]]));i=np.arange(c-1);F.append(np.stack([i+c,i+1+c,i+1,i],-1)+k);k+=2*c;when+=[*np.linspace(a,b,c)]*2;across+=[1]*c+[-1]*c
    g=mat('graphite',(.022,.022,.025),.6,Specular_IOR_Level=.15);n=Nodes(g);co=n.add('TexCoord').outputs['Object'];tooth=n.add('TexNoise',Vector=co,Scale=17,Detail=5,Roughness=.65).outputs[0]
    edge=n.math('SUBTRACT',1,n.math('POWER',n.math('ABSOLUTE',n.add('Attribute',attribute_name='across').outputs['Fac']),2.2));now=n.n.new('ShaderNodeValue')
    ink=n.math('MULTIPLY',n.ramp(n.math('ADD',tooth,n.math('MULTIPLY',edge,.36)),.56,.80,0,.95),n.math('GREATER_THAN',now.outputs[0],n.add('Attribute',attribute_name='when').outputs['Fac']));x=n.n.new('ShaderNodeMixShader')
    n.link(ink,x.inputs[0]);n.link(n.add('BsdfTransparent').outputs[0],x.inputs[1]);n.link(n.bsdf.outputs[0],x.inputs[2]);n.link(x.outputs[0],n.out.inputs[0]);word=obj('word',np.concatenate(V),np.concatenate(F),[g])
    for name,v in(('when',when),('across',across)): word.data.attributes.new(name,'FLOAT','POINT').data.foreach_set('value',np.array(v,np.float32))
    pen=pencil(length=1750);end=Solid();end.lathe([(62*.985,1746),(62*.97,1750)],6,0);end.lathe([(17,1749),(17,1751)],24,1)
    cap=link(bpy.data.objects.new('end',end.data('end',[pen.data.materials[1],pen.data.materials[0]])));cap.parent=pen
    light('AREA',(-32,30,46),(2,0,0),2.6e4,(1,.975,.94),size=26);light('AREA',(30,-20,60),(0,0,0),5e3,(.90,.95,1),size=60);sky_light((.92,.95,1),.55)
    def tip(t):
        """Where the point is while it writes: on a stroke, or hopping to the next."""
        for (p,a,b) in S:
            if a<=t<=b: u=(t-a)/(b-a)*(len(p)-1);i=min(len(p)-2,int(u));return (*(p[i]+(p[i+1]-p[i])*(u-i)),0)
        if t>S[-1][2]: return (*S[-1][0][-1],0)
        if t<S[0][1]: return (*S[0][0][0],1.2*(1-smooth(t,0,.2)))
        for q,w in zip(S,S[1:]):
            if q[2]<t<w[1]: u=(t-q[2])/(w[1]-q[2]);return (*(q[0][-1]+(w[0][0]-q[0][-1])*smooth(u)),.35*4*u*(1-u))
    def frame(t):
        now.outputs[0].default_value=t;x,y,z=tip(t);th=50+3*math.sin(5*t);ps=34+5*math.sin(3.1*t);roll=0
        if t>2.6: e=t-2.6;th=keys(t,(2.6,th),(2.86,71))+4*math.sin(26*e)*min(1,4*e);ps=keys(t,(2.6,ps),(3.1,98))+14*math.sin(19*e)*max(0,1-e/.45)
        if t>2.86: th*=1-min(1,(t-2.86)/.29)**2.3
        if t>3.15: u=(t-3.15)/.19;th=5.5*4*u*(1-u) if u<1 else max(0,1.3*4*(u-1)/.5*(1-(u-1)/.5))
        if t>3.12: roll=11.5*((t-3.12)/1.35)**1.45
        a=math.radians(th);b=math.radians(ps);r=R*math.cos(math.pi/6) if t<3.12 else R*math.cos((roll/R+math.pi/6)%(math.pi/3)-math.pi/6)   # a six-sided thing rises and sinks as it rolls
        x+=roll*math.sin(b);y-=roll*math.cos(b);z=max(z,r*math.cos(a)-1.67*math.sin(a));axis=Vector((math.cos(a)*math.cos(b),math.cos(a)*math.sin(b),math.sin(a)))
        up=Vector((0,-.5,.85));front=(up-axis*up.dot(axis)).normalized();Y=-front;X=Y.cross(axis);pen.matrix_basis=Matrix.Translation((x,y,z))@Matrix((X,Y,axis)).transposed().to_4x4()@Matrix.Rotation(roll/R,4,'Z')@Matrix.Scale(R/62,4)
        d=1-.045*smooth(t,0,5);knock=.03*math.exp(-14*(t-3.15))*math.sin(60*(t-3.15)) if t>3.15 else 0
        look((0,-22*d,37*d+knock),(.3,-1.5,0),50);focus((0,0,0),.06);return {}
    return frame
