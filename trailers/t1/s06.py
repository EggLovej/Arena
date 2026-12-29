"""0:30 At table height behind the red 68 as it races down the southern road, breaks the mine, and drives on as 58."""
import math
import numpy as np
from mathutils import Matrix,Vector
from desk import K,P,THICK,U,desk
from scene import focus,look,path,shake,smooth
from t1.hits import Drops,Dust,envelope,pieces,recorded,rimmed
DUR=5;SIZE=(1920,1080);FORMAT='PNG';BLUR=True
HIT,START,MINE=3.0,511,546   # second of the shot when the mine falls; ticks of the match when the 68 leaves and when it arrives and goes on as 58
def build(sc):
    d=desk(detail=[(80,400,290,660),(230,560,500,700)],detail_ppu=8);m=d.match;A,B,C=(m.bases[k] for k in('red_post','south_mine','lower_gate'))
    a,b,c=(np.array(d.on(q['x'],q['y'])) for q in(A,B,C));one,two=((q-p)*(1,1,0)/math.dist(p[:2],q[:2]) for p,q in((a,b),(b,c)))
    drops,dust=Drops(d,B['x'],B['y'],B['r'],'red',.42,61,160),Dust(d,B['x'],B['y'],B['r'],.6,62,700)
    lines={}   # who follows whom on the two roads
    for i in range(START,MINE+30):
        for f in m.fleets(i):
            q=lines.setdefault((f['a'],f['b']),[]);q+=[f['dep']]*(f['dep'] not in q)
    tick=lambda t:float(path(t,(0,[513.5]),(1.0,[517]),(1.8,[525]),(2.5,[537.5]),(HIT,[MINE]),(3.4,[546.9]),(3.75,[551]),(4.3,[559]),(5.05,[569]))[0])   # creeps, rushes, hangs in the blow, rushes on
    def convoy(T):
        """In the match the 1s crowd so close behind the 68 that they hide it from here; they follow at arm's length instead."""
        for f in pieces(d,T,30):
            q=lines.get((f['a'],f['b']))
            if f['owner']=='red' and q and f['dep'] in q:
                X,Y=m.bases[f['a']],m.bases[f['b']];L=math.hypot(X['x']-Y['x'],X['y']-Y['y'])-X['r']-Y['r'];v=L/next(s for *r,s in m.roads if set(r)=={f['a'],f['b']})/10
                f=rimmed(m,f,min(1,max(0,min((T-f['dep'])*v,(T-q[0])*v-45*q.index(f['dep']))/L)))
            yield f
    def frame(t):
        T=tick(t);f=list(convoy(T));recorded(d,T,f=f,clock=False);d.lamp(1,.25);drops.at(t-HIT);dust.at(t-HIT);j=envelope(t-HIT,.04,.3)
        tail=Matrix.Translation((-12*U*K,0,0))
        for q in f:   # noses up, and numbers turned to be read from behind
            o,n=d.pool[q['key']];o.matrix_basis=o.matrix_basis@tail@Matrix.Rotation(-(.09+.012*math.sin(t*47+q['dep']))*min(1,12*q['p'],12-12*q['p']),4,'Y')@tail.inverted()
            n.matrix_basis=o.matrix_basis@Matrix.Translation((-.05,0,THICK+.0006))@Matrix.Rotation(-math.pi/2,4,'Z')@Matrix.Scale(.74,4)
        gone=max(0,T-MINE);w=smooth(t,HIT,HIT+.65);first=a+one*(A['r']*U+(math.dist(a[:2],b[:2])-(A['r']+B['r'])*U)*min(1,(T-START)/35))+one*.35*(1-math.exp(-max(0,t-HIT)/.25))
        head=first*(1-w)+(b+two*(B['r']*U+(math.dist(b[:2],c[:2])-(B['r']+C['r'])*U)*gone/27))*w;head[2]=d.height(head[0]/U,-head[1]/U)
        turn=smooth(t,2.85,4.1);way=one*(1-turn)+two*turn;way/=np.linalg.norm(way);side=np.array([way[1],-way[0],0])
        back,off,up,lens=(float(v) for v in path(t,(0,[.60,.12,.25,30]),(1.4,[.74,.15,.24,26]),(2.6,[.86,.20,.215,19]),(3.3,[1.02,.40,.44,20]),(4.2,[.84,.24,.23,20]),(5,[.64,.14,.22,26])))
        eye=head-way*back+side*off+np.array([0,0,up])+shake(t,.003+.05*j,21,6);aim=head+way*.30+np.array([0,0,.02])+shake(t+9,.003+.04*j,17,7)
        d.dust(t,b+np.array([0,0,.35]),(4,4,.6),90,.0028);look(eye,aim,lens,-6*math.sin(math.pi*turn)+4*j*math.sin(t*55));focus(Vector(head)+Vector((0,0,.03)),1.6)
        return dict(vignette=.8,middle=[.5,.55],exposure=1+.12*j)
    return frame
