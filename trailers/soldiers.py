"""Soldiers with real limbs for Trailer 2: hero() for close views, crowd() for a cycle of light meshes that armies run with.

They face +x with their feet at z = 0 and their right hand, which holds the pike, at y < 0. A pose is a skeleton (joints and
the pike) worked out for a phase from 0 to 1; knight() and glass() hang charcoal or crystal on it."""
import math
import numpy as np
from mathutils import Matrix,Vector
from scene import Solid,keys,smooth
STRIDE=4.5   # metres run in one 'run' cycle: two steps

def turn(a,axis): return Matrix.Rotation(a,4,axis)
def bend(a,b,l1,l2,way):
    """The knee or elbow between a and b, bending toward `way`; b is pulled in if it is out of reach."""
    d=b-a;n=min(d.length,(l1+l2)*.998);d=d.normalized();x=(l1*l1-l2*l2+n*n)/(2*n);w=(way-d*way.dot(d)).normalized();return a+d*x+w*math.sqrt(max(0,l1*l1-x*x)),a+d*n
def stride(p):
    """Where a running foot is at phase p: forward, up, and how far its toes point down."""
    p%=1
    if p<.3: return .62-STRIDE*p,.0,.25*smooth(p,.18,.3)
    s=(p-.3)/.7;return -.73+1.35*smooth(s,.08,.95),.62*math.sin(math.pi*s**.75)**1.3,.9*(1-smooth(s,.25,.8))-.15*smooth(s,.7,1)
class Skeleton:
    def __init__(s,pose,p):
        V=Vector;level=pose in('run','strike');s.wind=0;s.p=p;feet=[(-.10,0,0),(.12,0,0)];s.pull=0;ahead=0   # feet and hands: right, then left
        if pose=='stand': up=1.045+.006*math.sin(2*math.pi*p);lean=.02+.012*math.sin(2*math.pi*p);yaw=0
        elif pose=='run': feet=[stride(p),stride(p+.5)];up=.985+.05*math.cos(4*math.pi*(p-.42));lean=.36+.04*math.cos(4*math.pi*p);yaw=.20*math.sin(2*math.pi*(p-.05));s.wind=1
        elif pose=='strike':
            k=keys(p,(0,0),(.3,-.35),(.46,1),(.68,.94),(1,0));s.pull=.62*k;feet=[(-.55,0,.25*max(0,k)),(.35+.42*max(0,k),.10*math.sin(math.pi*smooth(p,.3,.46)),0)];ahead=.05+.32*k;up=.95-.13*max(0,k);lean=.18+.30*k;yaw=.35*k;s.wind=.25+.35*max(0,k)
        elif pose=='slide': k=smooth(p);feet=[(-.12,0,.10*k),(.10+.50*k,0,0)];ahead=.20*k;up=1.045-.075*k;lean=.02+.10*k;yaw=-.10*k
        else: k=smooth(p,.1,.9);up=.42+.625*k;lean=1.05*(1-k)+.02;yaw=0;ahead=-.12*(1-k)
        s.pelvis=Matrix.Translation((ahead,0,up))@turn(-yaw*.5,'Z');s.torso=s.pelvis@turn(yaw*1.3,'Z')@turn(lean,'Y')
        s.head=s.torso@Matrix.Translation((.015,0,.665))@turn(-yaw,'Z')@turn(-lean*(.95 if pose!='rise' else .4),'Y')
        s.legs=[]
        for side,(x,z,toe) in zip((-1,1),feet):
            hip=s.pelvis@V((0,side*.115,0));ankle=V((x,side*(.10 if pose=='run' else .17),.085+z+.16*math.sin(toe)));knee,ankle=bend(hip,ankle,.52,.50,V((1,side*.22,.1)));s.legs.append((hip,knee,ankle,turn(side*(.0 if pose=='run' else .22),'Z')@turn(toe,'Y')))
        if level:
            d=V((1,.05,.10 if pose=='run' else .02)).normalized();r=s.torso@V((-.27,-.36,.22))+d*s.pull;l=r+d*.62;s.butt=r-d*1.45;s.dir=d
        else:
            tip=.05*smooth(p) if pose=='slide' else 0;d=V((tip,0,1)).normalized();s.butt=V((.30,-.44,0));s.dir=d;r=s.butt+d*(.62+.62*(up/1.045)**2);l=s.torso@V((.30,.33,.12))
        s.arms=[]
        for side,hand in((-1,r),(1,l)): sh=s.torso@V((0,side*.245,.54));elbow,hand=bend(sh,hand,.34,.33,V((-.7,side*.35,-.5)));s.arms.append((sh,elbow,hand))
class Body(Solid):
    """A Solid that also remembers where each shape starts, so that rise() can move the pieces apart."""
    def __init__(s): super().__init__();s.starts=[]
    def lathe(s,*a,**k): s.starts.append(len(s.v));super().lathe(*a,**k)
    def bone(s,a,b,prof,n,m,sq=(1,1)):
        """A turned shape from a to b; prof is (share of the way, radius) pairs."""
        d=b-a;s.lathe([(r,t*d.length) for t,r in prof],n,m,sq=sq,tilt=Matrix.Translation(a)@d.to_track_quat('Z','Y').to_matrix().to_4x4())
    def spike(s,a,b,r,m,n=4): s.bone(a,b,[(0,r),(.25,r*.9),(1,.002)],n,m)
    def sheet(s,rows,m):
        """A surface through rows of points of equal length."""
        s.starts.append(len(s.v));k=len(s.v);w=len(rows[0])
        for r in rows: s.v+=r
        for i in range(len(rows)-1):
            for j in range(w-1): a=k+i*w+j;s.f.append((a,a+1,a+w+1,a+w));s.m.append(m)
    def strip(s,line,widths,normal,m):
        """A flat ribbon along line, facing normal."""
        rows=[]
        for i,(q,w) in enumerate(zip(line,widths)): d=line[min(i+1,len(line)-1)]-line[max(i-1,0)];side=d.cross(normal).normalized();rows.append([q-side*w,q+side*w])
        s.sheet(rows,m)
def pike(b,k,fine,length=5.5):
    a,d=k.butt,k.dir;n=6 if fine else 3;b.bone(a,a+d*length,[(0,.024),(1,.018)],n,1)
    if fine: b.bone(a+d*(length-.12),a+d*(length+.04),[(0,.022),(.4,.045),(1,.03)],6,1);b.spike(a+d*(length-.02),a+d*(length+.02)+Vector((0,.16,0)),.02,1);b.spike(a+d*(length-.02),a+d*(length+.02)-Vector((0,.16,0)),.02,1)
    b.bone(a+d*length,a+d*(length+.62),[(0,.018),(.28,.058),(1,.002)],4 if fine else 3,2,sq=(1,.45))

def cloak(b,k,r,fine):
    """Layers of charcoal sheets hanging from the shoulders, with snapped edges, and the red line that runs down the spine."""
    wind=k.wind
    def at(s,a,L,out):
        """A point of the cloak: s down it from 0 to 1, a round the back from -1 to 1."""
        q=math.pi+a*1.75;top=k.torso@Vector((.17*math.cos(q)-.02+out*math.cos(q),.29*math.sin(q)+out*math.sin(q),.585-.05*abs(a)))
        fall=L*s;fly=wind*(.95*s**1.15+.09*s*math.sin(2*math.pi*(2*k.p-1.1*s)+2*a));flare=.17*s*(1-.45*wind)
        return Vector((top.x+flare*math.cos(q)-fly*L*.8,top.y+flare*math.sin(q)*1.05+wind*.05*s*math.sin(2*math.pi*(k.p*2-s)+a),max(.03,top.z-fall*(1-.42*wind)+wind*.07*s*math.sin(2*math.pi*(2*k.p-.9*s)+1.5*a))))
    for L,out,cols,rows,m in(((1.50,.0,22,9,0),(1.02,.035,18,6,1),(.50,.075,14,4,0)) if fine else ((1.42,0,5,3,0),)):
        cut=1-r.uniform(0,.13,cols+1)-.12*(np.arange(cols+1)%2)*r.uniform(.3,1,cols+1);jag=r.uniform(-.3,.3,cols+1)/cols*(1 if fine else .3);A=np.linspace(-1,1,cols+1)+jag
        fold=.018*np.cos(np.arange(cols+1)*math.pi) if fine else np.zeros(cols+1)
        b.sheet([[at(cut[j]*i/rows,A[j],L,out+fold[j]*(.3+i/rows)) for j in range(cols+1)] for i in range(rows+1)],m)
    for L,out,s0,s1 in(((.50,.10,0,.80),(1.02,.062,.40,.80),(1.50,.028,.50,.86)) if fine else ((1.42,.03,0,.85),)):
        n=9 if fine else 3;t=np.linspace(s0,s1,n);z=r.uniform(-.045,.045,n) if fine else np.zeros(n);line=[at(q,j,L,out) for q,j in zip(t,z)];w=.016 if fine else .024;b.strip(line,[w*(.6+.6*r.random()) for _ in t],Vector((-1,0,0)),2)
        if fine:
            for i in(2,4,6): e=1 if r.random()<.5 else -1;b.strip([line[i],at(t[i]+.05,z[i]+e*.10,L,out),at(t[i]+.07,z[i]+e*.19,L,out)],[.008,.006,.001],Vector((-1,0,0)),2)
def knight(b,k,r,fine):
    """The charcoal knight: plate under a layered cloak, a spiked helm with a narrow red slit."""
    V=Vector;T,H=k.torso,k.head;n=8 if fine else 4;up=V((0,0,1))
    for i,(hip,knee,ankle,turned) in enumerate(k.legs):
        b.bone(hip,knee,[(0,.105),(.4,.115),(1,.07)],n,0);b.bone(knee,ankle,[(0,.075),(.3,.088),(1,.05)],n,0);F=Matrix.Translation(ankle)@turned
        b.bone(F@V((-.10,0,-.03)),F@V((.27,0,-.055)),[(0,.045),(.35,.062),(.7,.045),(1,.006)],n,1,sq=(1,.8))
        if fine:
            shin=(ankle-knee).normalized();front=(F.to_3x3()@V((1,0,0)));b.bone(knee-shin*.09+front*.03,knee+shin*.09+front*.05,[(0,.02),(.45,.085),(1,.03)],6,1);b.spike(knee+front*.09,knee+front*.19-shin*.10,.028,1)
            b.bone(knee+shin*.07+front*.03,ankle+front*.02,[(0,.06),(.3,.075),(1,.045)],5,1)
            for s in(0,1): b.bone(F@V((-.02+.07*s,0,-.005-.012*s)),F@V((.07+.07*s,0,-.022-.012*s)),[(0,.058),(1,.052)],7,0,sq=(1,.85))
    b.lathe([(.13,-.10),(.165,.0),(.135,.14),(.20,.34),(.215,.46),(.15,.57),(.075,.62)] if fine else [(.15,-.1),(.13,.14),(.21,.44),(.08,.62)],10 if fine else 5,0,sq=(.80,1.12),tilt=T)
    for sh,elbow,hand in k.arms:
        b.bone(sh,elbow,[(0,.075),(.5,.07),(1,.05)],n,0);b.bone(elbow,hand,[(0,.055),(.3,.065),(1,.036)],n,0 if fine else 1)
        if fine: d=(hand-elbow).normalized();b.bone(elbow+d*.08,hand-d*.02,[(0,.075),(.2,.07),(1,.046)],6,1);b.spike(elbow,elbow-d*.15+up*.03,.04,1);b.bone(hand-d*.03,hand+d*.07,[(0,.045),(.5,.058),(1,.03)],6,0)
    if fine:
        q=[T@V(p) for p in((.13,.17,.50),(.215,0,.47),(.13,-.17,.50),(.12,.15,.34),(.225,0,.30),(.12,-.15,.34),(.10,.10,.12),(.15,0,.08),(.10,-.10,.12))];b.sheet([q[:3],q[3:6],q[6:]],1)   # breastplate with a keel
        b.strip([T@V((.226,.03,.45)),T@V((.234,-.012,.38)),T@V((.236,.014,.32)),T@V((.21,-.02,.22))],[.002,.009,.007,.001],T.to_3x3()@V((1,0,0)),2)
        for i in range(9):   # tassets: a skirt of snapped plates
            a=-2.2+4.4*i/8;c,s=math.cos(a),math.sin(a);sway=k.wind*.10*math.sin(2*math.pi*k.p*2+i);P=k.pelvis;w=.055;L=r.uniform(.24,.40)
            u=P@V((.135*c,.175*s,.04));e=P@V((.235*c-sway*.5-k.wind*.05,.25*s,.04-L));t=P.to_3x3()@V((-s,c,0));b.sheet([[u-t*w,u+t*w],[(u+e)/2-t*w*1.15,(u+e)/2+t*w*1.15],[e-t*w*r.uniform(.2,1)+up*r.uniform(0,.08),e+t*w*r.uniform(.2,1)]],i%2)
        fly=k.wind*.35;b.sheet([[P@V((.17+.05*s-.30*fly*s*s+.05*k.wind*math.sin(6.28*(2*k.p-s)),y*(1-.25*s),.02-.62*s*(1-.2*k.wind)+(.05*(j%2) if s==1 else 0))) for j,y in enumerate((-.09,-.03,.03,.09))] for s in(0,.33,.66,1)],0)   # tabard
        for side in(-1,1):   # pauldrons: broken slabs stacked outward, the top one drawn into a horn
            for i in range(4):
                a=T@V((-.02,side*(.13+.045*i),.665-.052*i));e=T@V((-.01,side*(.335+.035*i),.585-.085*i));b.bone(a,e,[(0,.07),(.35,.135-.008*i),(.8,.115-.008*i),(1,.045)],7,i%2,sq=(1.05,.42))
            b.spike(T@V((-.02,side*.29,.64)),T@V((-.10,side*.45,.90)),.045,1,5);b.spike(T@V((-.05,side*.35,.56)),T@V((-.13,side*.54,.70)),.032,0)
        b.lathe([(.13,.55),(.115,.63),(.135,.72)],9,1,sq=(1,1.05),tilt=T)   # gorget
        for i in range(5): z=.33-.055*i;b.bone(T@V((.02,-.2+.01*i,z-.12)),T@V((.02,.2-.01*i,z-.12)),[(0,.06),(.5,.135),(1,.06)],6,i%2,sq=(1,.28))
    h=[(.085,.0),(.118,.08),(.128,.17),(.112,.27),(.07,.35),(.028,.43),(.004,.60)] if fine else [(.10,0),(.128,.15),(.09,.3),(.004,.58)];b.lathe(h,9 if fine else 5,0,sq=(1.12,.92),tilt=H)
    x=lambda y:.152-1.6*y*y-.35*abs(y)   # the visor's plan: a blunt wedge
    if fine:
        ys=(-.105,-.055,0,.055,.105)
        for z0,z1,o0,o1 in((.182,.30,.006,-.035),(.01,.158,-.045,.012)): b.sheet([[H@V((x(y)+o1,y,z1+.03*(z0>.17)*(y==0))) for y in ys],[H@V((x(y)+(o0 if z0>.17 else o0),y,z0+.0*y)) for y in ys]],1)
        b.sheet([[H@V((x(y)-.004,y*.96,.181+.25*abs(y)*.5)) for y in ys],[H@V((x(y)-.004,y*.96,.163+.25*abs(y)*.5)) for y in ys]],2)   # the slit
        b.spike(H@V((.15,0,.17)),H@V((.16,0,-.02)),.018,1);b.spike(H@V((.02,0,.33)),H@V((-.10,0,.66)),.04,1)
        for side in(-1,1):
            for i,(z,l) in enumerate(((.24,.30),(.17,.22),(.10,.15))): b.spike(H@V((-.01-.03*i,side*.10,z)),H@V((-.10-l*.55,side*(.13+.05*i),z+l*(1-.38*i))),.026-.004*i,1)
    else: b.sheet([[H@V((x(y)+.02,y,.20)) for y in(-.09,0,.09)],[H@V((x(y)+.02,y,.165)) for y in(-.09,0,.09)]],2)
    cloak(b,k,r,fine)
    c=(k.arms[1][1]+k.arms[1][2])/2+V((.03,.10,-.02));d=V((.55,.84,0)) if not k.wind else V((.75,.62,.1));S=Matrix.Translation(c)@d.to_track_quat('Z','Y').to_matrix().to_4x4()   # a round shield, bitten at the rim
    if fine:
        n=26;R=.37*(1-r.uniform(0,.07,n)-.20*(r.random(n)<.12));P=lambda q,z:[S@V((q*R[i%n]*math.cos(6.2832*i/n),q*R[i%n]*math.sin(6.2832*i/n),z)) for i in range(n+1)]
        b.sheet([P(1,-.012),P(1,.012),P(.88,.02),P(.86,.008),P(.35,.03),P(.32,.05),P(.02,.11)],0);b.sheet([P(1,-.012),P(.02,-.01)],1);b.sheet([P(.66,.024),P(.60,.027)],1)
    else: b.lathe([(.35,0),(.02,.07)],7,1,tilt=S)

def glass(b,k,r,fine):
    """The blue figure: long cut crystals for limbs, a wasp waist, a glowing heart, a swept crystal helm."""
    V=Vector;T,H=k.torso,k.head;n=6 if fine else 4
    for hip,knee,ankle,turned in k.legs:
        b.bone(hip,knee,[(0,.055),(.3,.092),(1,.038)],n,0);b.bone(knee,ankle,[(0,.040),(.28,.066),(1,.024)],n,0);F=Matrix.Translation(ankle)@turned
        b.bone(F@V((-.10,0,.01)),F@V((.27,0,-.075)),[(0,.012),(.35,.048),(1,.004)],n if fine else 3,1)
        if fine:
            shin=(ankle-knee).normalized();f=F.to_3x3()@V((1,0,0));b.bone(knee+f*.05-shin*.13,knee+f*.05+shin*.12,[(0,.003),(.5,.045),(1,.003)],4,1);b.bone(knee+f*.045+shin*.10,ankle+f*.03,[(0,.004),(.25,.042),(1,.006)],4,1,sq=(1,.6));b.spike(ankle-f*.03+V((0,0,.02)),ankle-f*.13+V((0,0,.17)),.022,1);b.bone(hip+(knee-hip)*.12+f*.055,knee-(knee-hip)*.12+f*.05,[(0,.004),(.4,.045),(1,.004)],4,1,sq=(1,.6))
            b.bone(knee-V((0,.03,0)),knee+V((0,.03,0)),[(0,.012),(.5,.030),(1,.012)],6,2)
    b.lathe([(.05,-.16),(.135,-.02),(.075,.16),(.085,.22),(.185,.42),(.175,.50),(.06,.62)] if fine else [(.06,-.14),(.13,-.02),(.075,.17),(.185,.44),(.05,.62)],7 if fine else 5,0,sq=(.72,1.12),tilt=T)
    for i,(sh,elbow,hand) in enumerate(k.arms):
        b.bone(sh,elbow,[(0,.03),(.35,.058),(1,.028)],n,0);b.bone(elbow,hand,[(0,.03),(.3,.05),(1,.018)],n,0 if fine else 1)
        if fine:
            d=(hand-elbow).normalized();out=V((0,(-1,1)[i],0));b.bone(hand-d*.03,hand+d*.09,[(0,.018),(.4,.036),(1,.012)],5,1);b.spike(elbow+d*.05+out*.03,elbow-d*.20+out*.05,.030,1);b.bone(elbow-V((0,.025,0)),elbow+V((0,.025,0)),[(0,.01),(.5,.024),(1,.01)],6,2)
    if fine:
        up=T.to_3x3()@V((0,0,1))
        for side in(-1,1):
            for i in range(4): b.bone(T@V((-.01-.02*i,side*(.13+.02*i),.66-.05*i)),T@V((-.06-.035*i,side*(.40-.005*i),.76-.12*i)),[(0,.012),(.45,.072-.006*i),(1,.002)],4,1 if i%2==0 else 0,sq=(1,.38))   # blades over the shoulders
            for i in range(3): b.bone(T@V((.135-.02*i,side*.025,.30-.055*i)),T@V((.06,side*(.17-.02*i),.40-.075*i)),[(0,.006),(.5,.028),(1,.003)],4,1)   # ribs round the heart
            b.bone(T@V((.125,side*.045,.52)),T@V((.10,side*.19,.40)),[(0,.02),(.45,.075),(1,.01)],5,1,sq=(1,.5))
            for i in range(3): b.bone(k.pelvis@V((.09-.09*i,side*.10,.02)),k.pelvis@V((.12-.16*i,side*(.17+.02*i),-.30-.05*(i==1))),[(0,.02),(.3,.058),(1,.002)],4,i%2,sq=(1,.35))   # a skirt of splinters
        for i in range(6): b.bone(T@V((-.115+.012*abs(i-3),0,.10+.075*i)),T@V((-.20-.012*i,0,.05+.085*i)),[(0,.022),(1,.002)],4,1)   # spine
        b.bone(T@V((.075,0,.38)),T@V((.075,0,.62)),[(0,.01),(.5,.05),(1,.02)],6,0)
    b.bone(T@V((.135,0,.27)),T@V((.135,0,.45)),[(0,.002),(.55,.048 if fine else .06),(1,.002)],6 if fine else 4,2,sq=(1,1))   # the heart
    h=[(.035,-.02),(.075,.06),(.098,.17),(.092,.25),(.05,.36),(.003,.46)] if fine else [(.04,0),(.10,.16),(.003,.44)];b.lathe(h,7 if fine else 5,0,sq=(1.15,.88),tilt=H)
    if fine:
        b.bone(H@V((.085,0,.30)),H@V((.105,0,.02)),[(0,.004),(.45,.040),(1,.004)],4,1)
        for y0 in(-1,1): b.strip([H@V((.128,y0*.008,.165)),H@V((.112,y0*.045,.178)),H@V((.062,y0*.086,.205))],[.003,.009,.001],V((1,0,0)),2)   # eyes
        b.bone(H@V((.06,0,.24)),H@V((-.24,0,.58)),[(0,.01),(.3,.060),(1,.002)],4,1,sq=(1,.45))
        for side in(-1,1):
            for i in range(3): b.bone(H@V((.05-.03*i,side*.070,.22-.05*i)),H@V((-.20+.03*i,side*(.10+.03*i),.44-.11*i)),[(0,.008),(.3,.036),(1,.002)],4,i%2,sq=(1,.5))
    else: b.sheet([[H@V((.125-.5*abs(y),y,.20)) for y in(-.08,0,.08)],[H@V((.125-.5*abs(y),y,.165)) for y in(-.08,0,.08)]],2);b.spike(H@V((0,0,.22)),H@V((-.2,0,.5)),.05,1,3)
    c=(k.arms[1][1]+k.arms[1][2])/2+V((.03,.09,0));d=V((.45,.9,0)) if not k.wind else V((.75,.62,.1));S=Matrix.Translation(c)@d.to_track_quat('Z','Y').to_matrix().to_4x4()   # a cut disc
    if fine: b.lathe([(.30,-.008),(.345,.0),(.30,.012),(.12,.035),(.06,.075),(.004,.10)],12,0,tilt=S);b.sheet([[S@V((q*math.cos(i*math.pi/18),q*math.sin(i*math.pi/18),z)) for i in range(37)] for q,z in((.340,-.006),(.358,0),(.340,.006))],2)
    else: b.lathe([(.34,0),(.02,.06)],7,1,tilt=S)

def rise(b,p,r):
    """Pulls the pieces of a finished body apart: each flies up from the ground to its place, the lowest first."""
    ends=b.starts[1:]+[len(b.v)];up=Vector((0,0,1))
    for i,e in zip(b.starts,ends):
        c=sum((q for q in b.v[i:e]),Vector())/(e-i);h=min(1,c.z/2.6);s=smooth(p,.62*h,.62*h+.30);a=r.uniform(0,6.28);far=r.uniform(.2,.9);ground=Vector((c.x*.4+far*math.cos(a),c.y*.4+far*math.sin(a),-.25));R=Matrix.Rotation((1-s)*r.uniform(-4,4),4,Vector(r.normal(size=3)))
        at=ground.lerp(c,s)+up*.5*math.sin(math.pi*s)*far;size=max(.02,s**.6)
        for j in range(i,e): b.v[j]=at+(R@(b.v[j]-c))*size
    for _ in range(70):   # loose splinters that burst from the ground and are drawn in
        a=r.uniform(0,6.28);f=r.uniform(.25,1.1);t0=r.uniform(0,.55);s=(p-t0)/.42;l=r.uniform(.05,.26);k=max(0,math.sin(math.pi*min(1,max(0,s))));q=Vector((f*math.cos(a)*(1-.8*max(0,s)),f*math.sin(a)*(1-.8*max(0,s)),2.0*max(0,s)*f))
        if k>.02: d=Vector((-.5*math.cos(a+s),-.5*math.sin(a+s),1)).normalized()*l*k;b.bone(q-d*.5,q+d*.5,[(0,.002),(.4,.09*l+.004),(1,.002)],3,1 if r.random()<.8 else 2)

def body(kind,pose,phase,seed,fine):
    k=Skeleton(pose,phase);b=Body();r=np.random.default_rng(seed);pike(b,k,fine);(knight if kind=='red' else glass)(b,k,r,fine)
    if pose=='rise': rise(b,phase,r)
    return b
def hero(kind,mats,pose='stand',phase=0.0,seed=0):
    """Mesh data of one detailed soldier. Poses: 'stand' (one breath), 'run' (loops; STRIDE metres), 'strike', 'slide', and 'rise' for blue."""
    return body(kind,pose,phase,seed,True).data(kind,mats)
def crowd(kind,mats,pose,n):
    """n light meshes, evenly through one cycle of a pose."""
    return [body(kind,pose,i/n,i,False).data(kind,mats) for i in range(n)]
