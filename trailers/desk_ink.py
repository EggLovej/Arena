"""The board of Trailer 1, drawn in ink on old paper and redrawn for every frame, without a browser.

Match     the recorded match: bases, arrowheads and captures at any moment T, in ticks (tenths of a second of the
          match); T may be a fraction.
Sheet     a rectangle of the paper at a chosen sharpness. sheet.ink(**what) gives its picture for this frame.

Positions are map units, as in the match: x to the right, y down; the paper is PAPER = (left, top, right, bottom).
Fonts beside this file: Fraunces (names) and Caveat (clock) under the Open Font Licence, DejaVu Sans Bold (numbers)
under the Bitstream Vera licence; the last two are cut down to plain ASCII."""
import functools,hashlib,json,math,os,sys
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont

HERE=os.path.dirname(os.path.abspath(__file__))
WORK=os.environ.get('TR') or os.path.expanduser('~/graphite-trailers/work')
REPO=next(p for p in(os.path.dirname(HERE),os.path.expanduser('~/graphite-trailers/repo')) if os.path.exists(p+'/platform/arena/frames.py'))
sys.path.insert(0,REPO+'/platform')
from arena.frames import apply

PAPER=(-45,60,1045,800)
INK,DARK,LIGHT,WHITE='#2a2825','#dacdb5','#f9f3e6','#fffaf0'
FILL={'red':'#bb3933','blue':'#2c5ba6','':DARK}
NAMES={'red':('Apex',85,503,'#842724'),'blue':('Instinct',936,503,'#1f3d6f')}
CLOCK=(84,572)   # where the match clock is written unless a shot asks for another place

class Match:
    """The recorded match: .bases (id: dict with x, y, r, production), .roads (list of (a, b, seconds)), .count ticks."""
    def __init__(s):
        r=json.load(open(WORK+'/match.json'));f=r['frames'];s.states=[f['keyframes']['0']]
        for d in f['deltas']: s.states.append(apply(s.states[-1],d))
        s.count=f['count'];b=r['board'];most=max(x['production'] for x in b['bases'])
        s.bases={x['id']:dict(x,r=round(22+18*x['production']/most)) for x in b['bases']};s.roads=[(e['a'],e['b'],e['time']) for e in b['edges']]
        s.captures=[(t,k,s.states[t-1]['bases'][k][0],v[0]) for t in range(1,s.count) for k,v in s.states[t]['bases'].items() if s.states[t-1]['bases'][k][0]!=v[0]]
    def at(s,T): return s.states[min(s.count-1,max(0,int(T+1e-6)))]
    def fleets(s,T):
        """Arrowheads at T: dicts with key, owner, units, a, b (from, to), dep (tick it left), p (0 to 1 along the road), x, y, angle."""
        out=[]
        for k,(own,u,a,b,dep,sec) in s.at(T)['fleets'].items():
            out.append(s.moved(dict(key=k,owner=own,units=u,a=a,b=b,dep=dep),min(1,max(0,(T-dep)*.1/sec))))
        return out
    def moved(s,f,p):
        """The arrowhead f, put at p (0 to 1) along its road."""
        A,B=s.bases[f['a']],s.bases[f['b']];x,y=B['x']-A['x'],B['y']-A['y'];return {**f,'p':p,'x':A['x']+x*p,'y':A['y']+y*p,'angle':math.atan2(y,x)}
    def stamps(s,T,speed=1):
        """Every change of owner up to T, for Sheet.ink(stamps=...). Ages are seconds of film: speed is match seconds per film second."""
        return [(k,old,new,(T-t)*.1/speed,i) for i,(t,k,old,new) in enumerate(s.captures) if t<=T]
    @staticmethod
    def clock(T): return f'{int(T//600)}:{int(T+1e-6)%600/10:04.1f}' if T>=600 else f'0:{int(T+1e-6)/10:.1f}'

# --- noise and paper
@functools.lru_cache(None)
def grain(seed,n=2048):
    """Seamless smooth noise, unit variance, one feature every 6 pixels."""
    a=np.random.default_rng(seed).standard_normal((n,n)).astype(np.float32);a=cv2.GaussianBlur(np.tile(a,(2,2)),(0,0),3)[n//2:n//2+n,n//2:n//2+n];return (a-a.mean())/a.std()
@functools.lru_cache(None)
def fibres(n=2048):
    """Seamless tangle of paper fibres, 23 pixels to a map unit, mean 0, unit variance."""
    r=np.random.default_rng(8);out=np.zeros((n,n),np.float32)
    for wide,count in((3,900),(2,2600),(1,5200),(1,5200)):
        a=np.zeros((n,n),np.uint8);s=np.linspace(0,1,14)[:,None]
        for _ in range(count):
            L=r.uniform(50,260);q=r.uniform(0,6.28)+np.cumsum(np.full(14,r.normal(0,.13))+r.normal(0,.05,14));p=r.uniform(0,n,2)+np.cumsum(np.stack([np.cos(q),np.sin(q)],-1),0)*L/14
            for dx in(0,-n):
                for dy in(0,-n): cv2.polylines(a,[np.int32((p+(dx,dy))*16)],False,int(r.integers(90,255)),wide,cv2.LINE_AA,4)
        out+=a.astype(np.float32)
    out-=cv2.blur(np.tile(out,(2,2)),(121,121))[n//2:n//2+n,n//2:n//2+n].mean();return (out-out.mean())/out.std()
def take(tile,x,y): n=len(tile);return cv2.remap(tile,np.float32(x%n),np.float32(y%n),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def noise(x,y,size,seed): return take(grain(seed),x/size*6,y/size*6)

rgb=lambda h:np.array([int(h[i:i+2],16) for i in(1,3,5)],np.float32)
font=functools.lru_cache(None)(lambda name,size:ImageFont.truetype(f'{HERE}/{name}.ttf',size))
wide=lambda t,z:len(t)*z*.56   # the website's guess at how wide a text is
short=lambda v:f'{v:.6g}'
class Pad:
    """A piece of a sheet to draw on with Pillow at twice its sharpness; positions and sizes in map units."""
    def __init__(s,sheet,x0,y0,x1,y1,under=INK):
        k=sheet.ppu;W,H=sheet.w,sheet.h;s.x,s.y=max(0,int((x0-sheet.x)*k)),max(0,int((y0-sheet.y)*k));s.w,s.h=min(W,int((x1-sheet.x)*k)+2)-s.x,min(H,int((y1-sheet.y)*k)+2)-s.y
        s.k=2*k;s.o=(sheet.x+s.x/k,sheet.y+s.y/k);s.there=s.w>0 and s.h>0
        if s.there: s.im=Image.new('RGBA',(s.w*2,s.h*2),tuple(int(v) for v in rgb(under))+(0,));s.d=ImageDraw.Draw(s.im)
    def at(s,x,y): return (x-s.o[0])*s.k,(y-s.o[1])*s.k
    def disc(s,x,y,r,c): x,y=s.at(x,y);r*=s.k;s.d.ellipse((x-r,y-r,x+r,y+r),fill=c)
    def line(s,a,b,width,c): s.d.line([s.at(*a),s.at(*b)],fill=c,width=max(1,round(width*s.k)))
    def plate(s,x,y,w,h,r,c):
        """A rounded label with an ink outline two units wide."""
        a,b=s.at(x-w/2,y-h/2),s.at(x+w/2,y+h/2);k=s.k;s.d.rounded_rectangle((a[0]-k,a[1]-k,b[0]+k,b[1]+k),(r+1)*k,fill=INK);s.d.rounded_rectangle((a[0]+k,a[1]+k,b[0]-k,b[1]-k),max(0,r-1)*k,fill=c)
    def text(s,x,y,t,size,c,name='dejavu-bold'): f=font(name,size*s.k);a,b=f.getmetrics();x,y=s.at(x,y);s.d.text((x,y+(a-b)/2),t,fill=c,font=f,anchor='ms')
    def done(s):
        """The drawing at the sheet's own sharpness: premultiplied RGBA, 0 to 255."""
        return cv2.resize(np.asarray(s.im.convert('RGBa')),(s.w,s.h),interpolation=cv2.INTER_AREA)

class Sheet:
    """A rectangle (left, top, right, bottom) of the paper with ppu pixels to a map unit.

    .height is the relief of the bare paper (0 to 1), the same size as the picture. Everything that never changes is
    worked out once and kept in WORK."""
    def __init__(s,match,region=PAPER,ppu=3):
        s.match=match;s.region=region;s.x,s.y=region[:2];s.ppu=ppu;s.w,s.h=round((region[2]-region[0])*ppu),round((region[3]-region[1])*ppu)
        tag=hashlib.md5((open(__file__).read()+repr((region,ppu))).encode()).hexdigest()[:12];f=f'{WORK}/paper-{tag}.npz'
        if not os.path.exists(f): np.savez(f'{WORK}/part-{os.getpid()}.npz',**s._paper());os.replace(f'{WORK}/part-{os.getpid()}.npz',f)
        q=np.load(f);s.paper,s.tint,s.hold,s.feather,s.mapx,s.mapy,s.height=(q[k] for k in('paper','tint','hold','feather','mapx','mapy','height'))
        s.out=np.zeros((s.h,s.w,4),np.uint8);s.shown=None;s.sprite=functools.lru_cache(160)(s._sprite);s.arrive=functools.lru_cache(24)(s._arrive)
    def _paper(s):
        k=s.ppu;x,y=np.meshgrid(np.float32(s.x+(np.arange(s.w)+.5)/k),np.float32(s.y+(np.arange(s.h)+.5)/k))
        a=cv2.imread(REPO+'/games/graphite/assets/paper-atlas-background.png')[...,::-1];q=a.shape[1]/1090;p=cv2.remap(a,(x+45)*q-.5,(y-60)*q-.5,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)/255
        f=noise(x,y,.5,1)*.5+noise(x,y,1.5,2)*.35+noise(x,y,6.7,3)*.3;t=fibres();z=min(1,k/23)
        if z<.7: t=cv2.resize(t,None,fx=z,fy=z,interpolation=cv2.INTER_AREA)
        z=len(t)/2048*23;hair=(take(t,x*z,y*z)+.7*take(t,(x*.8-y*.6)*z*.71,(x*.6+y*.8)*z*.71)) if k>=5 else 0*x
        p*=(1+.018*f+.022*hair)[...,None]*np.array([1,.985,.945],np.float32)
        # old paper: darker toward its edges, a few stains
        e=np.minimum(np.minimum(x+45,1045-x),np.minimum(y-60,800-y));age=np.exp(-np.maximum(e+9*noise(x,y,27,4),0)/26);p*=1-.136*age[...,None]*np.array([.7,1,1.5],np.float32)
        p*=1-.06*np.clip(noise(x,y,117,5)-.9,0,1)[...,None]*np.array([.6,1,1.5],np.float32);p=np.clip(p,0,1);m=p.mean(-1)
        push=lambda i:(.133*noise(x,y,5,10+i)+.075*noise(x,y,1.17,12+i)+(.035*noise(x,y,.35,14+i) if k>=5 else 0))*k   # nothing drawn by hand is straight
        yy,xx=np.mgrid[0:s.h,0:s.w].astype(np.float32)
        return dict(paper=p.astype(np.float16),tint=((m/np.maximum(cv2.GaussianBlur(m,(0,0),5*k/2),.2))**1.4*(1+.05*noise(x,y,8.3,6))).astype(np.float16),hold=np.clip(.93+.045*f+.03*noise(x,y,10,7),0,1).astype(np.float16),
            feather=np.clip(.45*hair+.5*noise(x,y,.6,8),-2,2).astype(np.float16),mapx=xx+push(0),mapy=yy+push(1),height=np.clip(.5+.06*f+.045*hair,0,1).astype(np.float32))
    # --- what is drawn: each sprite is (x, y, premultiplied RGBA, wetness or None), kept while it stays the same
    def _sprite(s,kind,*a): return getattr(s,'_'+kind)(*a)
    def _road(s,i,p):
        a,b,_=s.match.roads[i];A,B=s.match.bases[a],s.match.bases[b];L=math.hypot(B['x']-A['x'],B['y']-A['y']);u,v=(B['x']-A['x'])/L,(B['y']-A['y'])/L
        lo,hi=A['r']+1,L-B['r']-1;P=lambda d,o:(A['x']+u*d-v*o,A['y']+v*d+u*o);ends=[lo+(hi-lo)*min(1,max(0,q)) for q in(p*1.12,p*1.12-.12)]
        q=Pad(s,min(A['x'],B['x'])-5,min(A['y'],B['y'])-5,max(A['x'],B['x'])+5,max(A['y'],B['y'])+5)
        if not q.there or p<=0: return
        for o,e in zip((-2.5,2.5),ends):
            if e>lo: q.line(P(lo,o),P(e,o),2,INK)
        a=q.done()
        if p>1: q.line(P(lo,0),P(hi,0),3,DARK);a=blend(a,q.done(),p-1)
        return q.x,q.y,a,None
    def _plate(s,i,alpha):
        a,b,sec=s.match.roads[i];A,B=s.match.bases[a],s.match.bases[b];t=short(sec)+'s';w=wide(t,14)+14;x,y=(A['x']+B['x'])/2,(A['y']+B['y'])/2;q=Pad(s,x-w/2-3,y-15,x+w/2+3,y+15)
        if q.there: q.plate(x,y,w,22,5,LIGHT);q.text(x,y,t,14,INK);return q.x,q.y,fade(q.done(),alpha),None
    def _pad(s,k): b=s.match.bases[k];w=max(b['r']+4,wide(k,16)/2+11);return Pad(s,b['x']-w,b['y']-b['r']-5,b['x']+w,b['y']+b['r']+42)
    def _base(s,k,own,units,pencil,labels):
        """One circle: outline as far as the pencil has come, then fill, number, rate and name as strong as labels."""
        b=s.match.bases[k];X,Y,r=b['x'],b['y'],b['r'];q=s._pad(k)
        if not q.there or pencil<=0: return
        if pencil<2: x,y=q.at(X,Y);R=(r+3)*q.k;q.d.arc((x-R,y-R,x+R,y+R),-110,-110+372*min(1,pencil),fill=INK,width=round(3*q.k));line=q.done()
        if pencil<=1: return q.x,q.y,line,None
        def body(full):
            q.disc(X,Y,r+3,INK);q.disc(X,Y,r,LIGHT);q.disc(X,Y,r-5,FILL[own])
            if not full: return
            tc=WHITE if own else INK;rate='+'+short(b['production'])+'/s';top=Y+r-12.5
            if units is not None:
                t=str(units);z=max(13,round(r*.92))
                while wide(t,z)>2*(r-7) and z>11: z-=1
                q.text(X,Y-r//8,t,z,tc)
            q.plate(X,top+12.5,wide(rate,17)+14,25,12.5,FILL[own] if own else LIGHT);q.text(X,top+12.5,rate,17,tc)
            q.plate(X,top+40,wide(k,16)+16,24,3,LIGHT);q.text(X,top+40,k,16,INK)
        body(labels>=1);a=q.done()
        if 0<labels<1: body(True);a=blend(a,q.done(),labels)
        if pencil<2: a=blend(line,a,pencil-1)
        return q.x,q.y,a,None
    def _arrive(s,x0,y0,w,h,x,y,size):
        """When ink dropped at (x, y) reaches each pixel, in units of size: fibres carry it faster in some places."""
        X,Y=np.meshgrid(np.float32(s.x+(x0+np.arange(w)+.5)/s.ppu),np.float32(s.y+(y0+np.arange(h)+.5)/s.ppu));f=s.feather[y0:y0+h,x0:x0+w].astype(np.float32)
        return np.hypot(X-x,Y-y)/size*(1+.09*noise(X,Y,14,21)+.05*noise(X,Y,3.2,22))+.035*f
    def _soak(s,k,old,new,units,labels,p,dx,dy,wet):
        """A circle whose ink is changing from old to new, spreading from the point (dx, dy) off its middle."""
        n=s._base(k,new,units,2,labels);o=s.sprite('base',k,old,None if old=='' and units is not None and new else units,2,labels)
        if n is None: return
        x,y,N,_=n;b=s.match.bases[k];h,w=N.shape[:2];t=s.arrive(x,y,w,h,b['x']+dx,b['y']+dy,b['r'])
        front=2.6*math.sqrt(p);m=np.clip((front-t)/.10,0,1);m=m*m*(3-2*m);edge=np.exp(-((front-t-.09)/.09)**2)*(1-p)
        tinted=np.clip(np.abs(N[...,:3].astype(np.float32)-rgb(FILL[new])).max(-1,keepdims=True)<60,0,1)   # only the coloured ink itself is wet, not the outline or the number
        out=o[2]*(1-m[...,None])+N*m[...,None];out[...,:3]*=1-.42*(edge*(m>.02))[...,None]*tinted
        return x,y,out.clip(0,255).astype(np.uint8),(255*m*wet*tinted[...,0]*(.55+.45*np.clip((front-t)*2,0,1))).astype(np.uint8)
    def _splash(s,k,own,seed,size,alpha):
        """What a stamp throws out around the circle: a ragged edge, rays and drops."""
        b=s.match.bases[k];X,Y,r=b['x'],b['y'],b['r'];g=np.random.default_rng(900+seed);q=Pad(s,X-r*3,Y-r*3,X+r*3,Y+r*3,FILL[own])
        if not q.there: return
        a=np.linspace(0,2*np.pi,181)[:-1];R=1.13+.05*sum(np.sin(a*n+g.uniform(0,6.28))/m for n,m in((3,1),(7,1.2),(13,1.6),(29,2)));
        for _ in range(16): R+=g.uniform(.1,.55)*np.exp(-(((a-g.uniform(0,6.28)+np.pi)%(2*np.pi)-np.pi)/g.uniform(.025,.07))**2)
        q.d.polygon([q.at(X+r*size*c*math.cos(t),Y+r*size*c*math.sin(t)) for t,c in zip(a,R)],fill=FILL[own])
        for _ in range(46):
            t=g.uniform(0,6.28);d=r*(1.3+1.35*g.random()**1.7)*size;z=r*.085*g.random()**2.2+.35
            for j in range(4): e=d-j*z*1.1;q.disc(X+e*math.cos(t),Y+e*math.sin(t),z*(1-j*.22),FILL[own])
        return q.x,q.y,fade(q.done(),alpha),None
    def _name(s,seat,p):
        t,x,y,c=NAMES[seat];w=wide(t,40)/2+14;q=Pad(s,x-w,y-32,x+w,y+30,c)
        if not q.there: return
        q.text(x,y,t,40,c,'fraunces');a=q.done()
        if p>=1: return q.x,q.y,a,None
        X=np.linspace(0,1,q.w)[None]*.55;f=s.arrive(q.x,q.y,q.w,q.h,x,y,1e9)*3+noise(*np.meshgrid(np.arange(q.w)/s.ppu,np.arange(q.h)/s.ppu),5,31)*.07;m=np.clip((p*1.3-X-.2-f)/.22,0,1)[...,None]
        return q.x,q.y,(a*m).astype(np.uint8),(a[...,3]*m[...,0]*(1-p)).astype(np.uint8)
    def _clock(s,t,x,y,size):
        w=wide(t,size)/2+size/3;q=Pad(s,x-w,y-size*.6,x+w,y+size*.6,'#3b3a38')
        if q.there: q.text(x,y,t,size,'#3b3a38','caveat');return q.x,q.y,fade(q.done(),.85),None
    def _dot(s,own,x,y,r):
        q=Pad(s,x-r-1,y-r-1,x+r+1,y+r+1,FILL[own])
        if q.there: q.disc(x,y,r,FILL[own]);return q.x,q.y,q.done(),None
    # --- the picture
    def ink(s,bases,clock=None,names=(1,1),labels=1,pencil=None,soak=None,stamps=(),fleets=(),clock_at=(*CLOCK,50)):
        """The picture for one frame: uint8 RGBA, top row first; red, green, blue as stored in a PNG, and alpha = how wet the ink is.

        bases    {id: (owner, units)}, such as match.at(T)['bases']; units None leaves the number out
        clock    text such as match.clock(T); clock_at = (x, y, size) moves it
        names    how far the inked names Apex and Instinct have come, 0 to 1 each
        labels   0 to 1: strength of numbers, rates, names of bases and travel times
        pencil   {base id or road number: 0 to 2} for lines being drawn: 0 to 1 the line, 1 to 2 the pale wash inside it; what is not named is 0. None: all there
        soak     {id: (p, dx, dy, wet)}: the owner's ink has spread this far (p 0 to 1) from a drop that fell (dx, dy)
                 off the circle's middle, over blank paper; the number stays white where the ink runs round it. The circle is full at p = .2, its label at .45
        stamps   match.stamps(T): each change of owner is stamped on, splashes, and leaves a stain that never quite goes
        fleets   match.fleets(T), for the two dots drawn behind each arrowhead"""
        P=(lambda k:2) if pencil is None else (lambda k:round(pencil.get(k,0),3));L=round(labels,2);soak=soak or {};n=range(len(s.match.roads));todo=[('road',i,P(i)) for i in n]
        if L>0: todo+=[('plate',i,L) for i in n if P(i)>=1]
        now={}
        for k,old,new,age,seed in stamps:
            if age>=0: todo.append(('splash',k,new,seed,round(min(1,.55+age*7),2),round(.16+.72*math.exp(-age/.55),2)));now[k]=(old,new,age)
        for f in fleets:
            for d,r in((27,3),(42,2)):
                if f['p']>0: todo.append(('dot',f['owner'],round(f['x']-math.cos(f['angle'])*d,1),round(f['y']-math.sin(f['angle'])*d,1),r))
        for k,(own,units) in bases.items():
            if k in soak: p,dx,dy,w=soak[k];todo.append(('soak',k,'',own,units,L,round(p,4),dx,dy,round(w,2)) if p>0 else ('base',k,'',None,2,L))
            elif k in now and now[k][2]<.35 and now[k][1]==own: a=now[k][2];todo.append(('soak',k,now[k][0],own,units,L,round(min(1,.05+a*3),3),0,0,round(max(0,1-a/.35),2)))
            else: todo.append(('base',k,own,units,P(k),L))
        todo+=[('name',seat,round(p,3)) for seat,p in zip(('red','blue'),names) if p>0]
        if clock: todo.append(('clock',clock,*clock_at))
        if s.shown is None: boxes=[(0,0,s.w,s.h)];s.shown=[];s.sheet=np.zeros((s.h,s.w,4),np.uint8);s.wet=np.zeros((s.h,s.w),np.uint8)
        else: boxes=[]
        old,new=set(s.shown),set(todo)
        for t in old^new:
            q=s.sprite(*t)
            if q: m=6+int(s.ppu*.8);boxes.append((max(0,q[0]-m),max(0,q[1]-m),min(s.w,q[0]+q[2].shape[1]+m),min(s.h,q[1]+q[2].shape[0]+m)))
        boxes=join(boxes);s.shown=todo
        for b in boxes: s.sheet[b[1]:b[3],b[0]:b[2]]=0;s.wet[b[1]:b[3],b[0]:b[2]]=0
        for t in todo:
            q=s.sprite(*t)
            if not q: continue
            x,y,a,w=q
            for b in boxes:
                x0,y0,x1,y1=max(x,b[0]),max(y,b[1]),min(x+a.shape[1],b[2]),min(y+a.shape[0],b[3])
                if x0>=x1 or y0>=y1: continue
                c=a[y0-y:y1-y,x0-x:x1-x];to=(slice(y0,y1),slice(x0,x1));s.sheet[to]=c+cv2.multiply(s.sheet[to],cv2.merge([255-c[...,3]]*4),scale=1/255)
                if w is not None: s.wet[to]=np.maximum(s.wet[to],w[y0-y:y1-y,x0-x:x1-x])
        for b in boxes: s._print(*b)
        return s.out
    def _print(s,x0,y0,x1,y1):
        """Lets the drawing in this box sink into the paper: wobbly, soft, thin where the fibres stand proud."""
        w=(slice(y0,y1),slice(x0,x1));k=s.ppu;a=cv2.remap(s.sheet,s.mapx[w],s.mapy[w],cv2.INTER_LINEAR);a=cv2.GaussianBlur(a,(0,0),max(.45,.17*k)).astype(np.float32)/255;A=a[...,3:];c=a[...,:3]/np.maximum(A,1e-3)
        if k>=5: A=np.clip(A+(1.5*A*(1-A))*s.feather[w].astype(np.float32)[...,None]*.7,0,1)
        line=np.clip((.42-c.mean(-1,keepdims=True))*4,0,1);A=A*s.hold[w].astype(np.float32)[...,None]
        if k>=5: A=A*(1-.30*line*np.clip(.25-s.feather[w].astype(np.float32)[...,None],0,1))   # graphite skips the valleys
        p=s.paper[w].astype(np.float32);v=cv2.GaussianBlur(cv2.remap(s.wet,s.mapx[w],s.mapy[w],cv2.INTER_LINEAR),(0,0),max(.6,.25*k));out=p*(1-A)+c*s.tint[w].astype(np.float32)[...,None]*A*(1-v[...,None].astype(np.float32)*(.30/255))
        s.out[(*w,slice(0,3))]=np.clip(out*255+.5,0,255).astype(np.uint8);s.out[(*w,3)]=v
def blend(a,b,k): return cv2.addWeighted(b,k,a,1-k,0)
def fade(a,alpha): return a if alpha>=1 else (a*alpha).astype(np.uint8)
def join(boxes):
    """Merges boxes that overlap, so that no pixel is worked out twice."""
    out=[]
    for b in boxes:
        while True:
            hit=next((c for c in out if b[0]<c[2] and c[0]<b[2] and b[1]<c[3] and c[1]<b[3]),None)
            if hit is None: break
            out.remove(hit);b=(min(b[0],hit[0]),min(b[1],hit[1]),max(b[2],hit[2]),max(b[3],hit[3]))
        out.append(b)
    return out
