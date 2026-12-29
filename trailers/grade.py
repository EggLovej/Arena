"""Finishes Trailer 2's frames: painted sky, fog, dust, glow, tone, pencil strokes and grain.
python grade.py FOLDER [--width 1920] [--jobs 4] [--force] turns every NNNN.exr + NNNN.json that run.py left into NNNN.png;
NNNN.raw.png, left by shots with FORMAT = 'PNG', are photographs and get only photo().

A shot's frame(t) returns settings that override these (a nested dict replaces only the keys it names):"""
import argparse,glob,json,math,os,sys
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
DEFAULT=dict(
    exposure=1.05,           # brightness before the film curve
    white=0,                 # 0 to 1: how far the picture has burnt out to blank paper
    dark=0,                  # 0 to 1: fade to black
    glow=1.0,                # how much shining things bleed
    vignette=.55,
    chroma=1.0,              # strength of the red and blue; greys are always kept grey
    hatch=1.0,               # pencil strokes in the sky and midtones
    wind=.012,               # how fast the clouds drift
    sky=dict(base=.075,low=.20,clouds=1.0,     # overall grey, light at the horizon, contrast of the clouds
             gap=[0,8,.55],                    # the white opening: azimuth in degrees (0 = +y, 90 = +x), width, brightness
             tints=[[17,16,11,11,0,.022,.085],[-17,9,10,9,.06,0,0]]),   # coloured cloud: azimuth, elevation, their widths, r, g, b
    fog=dict(start=70,density=1/900,floor=.14,low=2.2,height=38,          # distance before it begins, per metre, share at any height, extra near the ground and how high that reaches
             grey=.16,gap=.62,width=14,ceiling=560),                       # its own grey, how much the gap lights it and how widely, height where things vanish into cloud (0 = never)
    soft=0,                  # pixels (at 2048 wide) by which depth is smoothed, against speckled dust round motion blur
    clear=[],                # [x, y, z, radius, amount]: places where fog is thinner, so a giant stays readable
    puffs=[],                # dust and smoke: [x, y, z, radius, density, r, g, b]; see scene coordinates. Density about .01 to .1 per metre
)
def merge(a,b): return {**a,**{k:(merge(a[k],v) if isinstance(a.get(k),dict) else v) for k,v in b.items()}}
_tiles={}
def tile(seed,scale,n=1024,rough=1.9):
    """Seamless smooth noise, unit variance; features of about 1/scale of its width."""
    k=(seed,scale,rough)
    if k not in _tiles:
        r=np.random.default_rng(seed);f=np.hypot(*np.meshgrid(np.fft.fftfreq(n)*n,np.fft.rfftfreq(n)*n,indexing='ij'));a=1/(1+(f/scale)**2)**(rough/1.0)*(f>0);q=np.fft.irfft2(np.fft.rfft2(r.standard_normal((n,n)))*a);_tiles[k]=(q/q.std()).astype(np.float32)
    return _tiles[k]
def take(t,x,y):
    """The tile t at positions x, y in tile widths, wrapping round."""
    n=t.shape[0];return cv2.remap(t,(x*n).astype(np.float32),(y*n).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def blur(a,s):
    if s<8: return cv2.GaussianBlur(a,(0,0),s,borderType=cv2.BORDER_REPLICATE)
    k=min(8,int(s/3));h,w=a.shape[:2];q=cv2.resize(a,(max(4,w//k),max(4,h//k)),interpolation=cv2.INTER_AREA);return cv2.resize(cv2.GaussianBlur(q,(0,0),s/k,borderType=cv2.BORDER_REPLICATE),(w,h),interpolation=cv2.INTER_LINEAR)
def erf(x): a=np.minimum(np.abs(x),9);return np.sign(x)*(1-1/(1+a*(.278393+a*(.230389+a*(.000972+a*.078108))))**4)
def layers(path,W):
    """Light (RGBA), position, emission of a render, W pixels wide."""
    import OpenEXR
    ch={}
    for p in OpenEXR.File(path).parts:
        for k,v in p.channels.items(): ch[k]=v.pixels.astype(np.float32)
    def get(s):
        ks=[k for k in ch if s in k]
        if len(ks)==1: return ch[ks[0]]
        return np.stack([ch[next(k for k in ks if k.endswith('.'+c))] for c in ('RGBA' if any(k.endswith('.R') for k in ks) else 'XYZ') if any(k.endswith('.'+c) for k in ks)],-1)
    C,P,E=get('Combined'),get('Position')[...,:3],get('Emi')[...,:3];H0,W0=C.shape[:2];H=round(H0*W/W0/2)*2
    if W!=W0: C=np.maximum(cv2.resize(C,(W,H),interpolation=cv2.INTER_CUBIC),0);P=cv2.resize(P,(W,H),interpolation=cv2.INTER_NEAREST);E=np.maximum(cv2.resize(E,(W,H),interpolation=cv2.INTER_LINEAR),0)
    return np.nan_to_num(C),np.nan_to_num(P),np.nan_to_num(E)
def steady(A,W):
    """The render's light is denoised but its cover (alpha) is not: calms the speckle where motion blur leaves wide half-covered areas."""
    k=max(3,round(W/300)|1);half=cv2.blur(((A>.02)&(A<.98)).astype(np.float32),(k,k));w=np.clip((half-.32)/.2,0,1);return A+(cv2.GaussianBlur(A,(0,0),W/420)-A)*cv2.GaussianBlur(w,(0,0),W/960)
def grade(src,dst,W=1920):
    s=merge(DEFAULT,json.load(open(src[:-4]+'.json')));t=s['t'];C,P,E=layers(src,W);A=steady(np.clip(C[...,3],0,1),W)[...,None];C=C[...,:3];H=A.shape[0];K=W/2048
    M=np.array(s['cam'],np.float32);o=M[:3,3];f=s['lens']/36;yy,xx=np.mgrid[0:H,0:W].astype(np.float32);u=(xx-W/2)/W;v=(yy-H/2)/W
    d=np.stack([u,-v,np.full_like(u,-f)],-1)@M[:3,:3].T;d/=np.linalg.norm(d,axis=-1,keepdims=True)
    az=np.degrees(np.arctan2(d[...,0],d[...,1]));el=np.degrees(np.arcsin(np.clip(d[...,2],-1,1)));off=lambda a:(az-a+180)%360-180
    # --- sky: graphite clouds on a ceiling overhead, so they lie flat at the horizon
    q=np.maximum(d[...,2],0)+.25;px=d[...,0]/q/8+t*s['wind']/8;py=d[...,1]/q/8;wx=take(tile(11,6),px*2,py*2);wy=take(tile(12,6),px*2,py*2)
    c1=take(tile(21,9,rough=.98),px*2+wx*.016,py*2+wy*.016);c2=take(tile(22,20,rough=.98),px*2.2-t*s['wind']/12+wx*.016,py*2.2+wy*.016);S=s['sky'];g=S['gap']
    gap=np.exp(-(off(g[0])/g[1])**2*(1+np.clip(el,0,40)/30))*np.clip(1.15-el/70,.25,1)*(np.abs(off(g[0]))<120);low=np.exp(-np.maximum(el,0)/7)
    sky=S['base']+g[2]*gap+S['low']*low+S['clouds']*(.060*c1+.035*c2)*(1+1.2*g[2]*gap)*(.6+5*S['base']);lit=np.clip(c1-take(tile(21,9,rough=.98),px*2+wx*.016,py*2+wy*.016-.012),-1.5,1.5);sky+=S['clouds']*.05*lit*(.5+gap)-.16*np.clip((el-14)/18,0,1)*(S['base']<.3)
    sky=np.clip(sky,.012,1.3)[...,None]*np.array([1,.995,.975],np.float32)
    for a,e,wa,we,*c in S['tints']: sky+=(np.exp(-(off(a)/wa)**2-((el-e)/we)**2)*np.clip(.6+.35*c2,0,2))[...,None]*np.array(c,np.float32)
    F=s['fog'];mist=(F['grey']+F['gap']*np.exp(-(off(g[0])/F['width'])**2)*min(1,g[2]/.6))[...,None]*np.array([1,.99,.97],np.float32);shine=sum(((.6*np.exp(-(off(a)/wa)**2-(e/we)**2))[...,None]*np.array(c,np.float32) for a,e,wa,we,*c in S['tints']),0*mist)
    w=np.clip(el/4,0,1);sky+=(mist+shine-sky)*(1-w*w*(3-2*w))[...,None]   # low down the sky sinks into the same mist as the far ground, so no line shows between them
    # --- fog: thickens with distance, hugs the ground, lit by the gap
    # (a position is one sample: at edges it may be the empty sky's zero, so those take the nearest neighbour's distance;
    # thin things blurred by speed leave whole patches without one, which look farther around)
    solid=A[...,0]>.01;R=P-o;dist=np.linalg.norm(R,axis=-1);dist=np.where(solid&(P!=0).any(-1),dist,3e4);dist=np.where(A[...,0]<.98,cv2.erode(dist.astype(np.float32),np.ones((5,5),np.uint8)),dist);q=round(W/60)|1;dist=np.where(solid&(dist>=3e4),cv2.erode(dist.astype(np.float32),np.ones((q,q),np.uint8)),dist);dist=1/blur(1/np.maximum(dist,.1).astype(np.float32),s['soft']*K) if s['soft'] else dist;z=o[2]+d[...,2]*dist
    h=F['height'];z0=max(0.,float(o[2]));z1=np.maximum(z,0);dz=np.where(np.abs(z1-z0)<.5,.5,z1-z0);avg=np.clip((np.exp(-z0/h)-np.exp(-(z0+dz)/h))*h/dz,0,1)
    tau=np.maximum(dist-F['start'],0)*F['density']*(F['floor']+F['low']*avg)
    for x,y,zz,r,am in s['clear']: tau=tau*(1-am*np.exp(-np.sum((o+d*dist[...,None]-np.array([x,y,zz]))**2,-1)/(r*r)))
    fog=np.clip(1-np.exp(-tau),0,.96)
    if F['ceiling']: fog=np.clip(fog+.7*np.clip((z-F['ceiling']+55*c1)/420,0,1),0,.98)
    far=np.clip((dist-700)/2600,0,1);fog=((fog+(1-fog)*far*far*(z<60))*solid)[...,None];fogc=mist+shine*(np.clip((dist-100)/900,0,1)*(z<60))[...,None]
    img=np.where(A>1e-3,C/np.maximum(A,1e-3),0)*(1-fog)+fogc*fog;out=img*A;behind=sky*(1-A)   # things and sky stay apart until the dust is in, or edges would show a rim
    # --- glow from everything that shines, before the dust so the dust can hide it
    e=np.clip(E*A,0,9)*(1-.6*fog);e=e*(e.max(-1,keepdims=True)>.35);G=[(.22,1.6),(.16,5),(.12,18),(.10,60)];out=out+1.15*s['glow']*sum(w*blur(e,q*K) for w,q in G)
    # --- dust and smoke: soft balls of haze, cut off by what stands in front of them
    if s['puffs']:
        k=2;D=cv2.resize(d,(W//k,H//k),interpolation=cv2.INTER_AREA);T=cv2.resize(dist.astype(np.float32),(W//k,H//k),interpolation=cv2.INTER_AREA);hh,ww=T.shape;dust=[(np.zeros((hh,ww,3),np.float32),np.ones((hh,ww),np.float32)) for _ in range(2)]   # colour and what shines through, over things and over sky
        right,up,back=M[:3,0],M[:3,1],M[:3,2]
        for i,p in sorted(enumerate(s['puffs']),key=lambda q:float((np.array(q[1][:3])-o)@back)):   # nearest last in depth order: back is -forward, so farthest has the lowest value
            c=np.array(p[:3],np.float32)-o;r=p[3];zc=float(-(c@back))
            if zc<-2*r: continue
            if zc>2.4*r:   # only the part of the picture it covers
                cx=ww/2+float(c@right)/zc*f*ww;cy=hh/2-float(c@up)/zc*f*ww;rr=2.3*r/zc*f*ww*(1.15 if max(p[5:8])<1 else 1.7);x0,x1,y0,y1=int(max(0,cx-rr)),int(min(ww,cx+rr+1)),int(max(0,cy-rr)),int(min(hh,cy+rr+1))
                if x1<=x0 or y1<=y0: continue
            else: x0,x1,y0,y1=0,ww,0,hh
            w=(slice(y0,y1),slice(x0,x1));dd=D[w];b=dd@c;m=dd*b[...,None]-c;perp=np.sum(m*m,-1);L=.886*r*np.exp(-perp/(r*r));near=erf(b/r)
            n=take(tile(31,9,rough=1.4),(m@right)/r*.11+i*.37+t*.006,(m@up)/r*.11+i*.61-t*.010);L=L*p[4]*np.clip(1+.75*n,0,3);sh=(1+.30*n+.35*np.clip((m@up)/r,-1,1))[...,None]
            col=np.array(p[5:8],np.float32)*np.clip(sh,.2,2)
            for (acc,thru),far in zip(dust,(erf((T[w]-b)/r),1)): a=1-np.exp(-np.maximum(L*(far+near),0));acc[w]=acc[w]*(1-a[...,None])+col*a[...,None];thru[w]*=1-a
        (acc,thru),(acc2,thru2)=[[cv2.resize(q,(W,H),interpolation=cv2.INTER_LINEAR) for q in p] for p in dust];out=out*thru[...,None]+acc*A;behind=behind*thru2[...,None]+acc2*(1-A)
    out=out+behind
    # --- film curve
    out=out*s['exposure'];x=np.clip(out,0,50);x=np.clip((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0,1)**(1/2.2);x=np.clip(x+.55*(x*x*(3-2*x)-x)-.012,0,1)
    # --- it is a drawing: only red and blue keep their colour, and the greys carry pencil strokes redrawn eight times a second
    l=(x@np.array([.3,.59,.11],np.float32))[...,None];sat=(x.max(-1)-x.min(-1))[...,None];x=l+(x-l)*np.clip(sat*7,.15,1.18)*s['chroma']
    v_=np.clip(np.minimum(x[...,0],x[...,2])-x[...,1],0,1);b=np.clip(.5+(x[...,2]-x[...,0])/(2*v_+.04),0,1);x[...,0]-=.9*v_*b;x[...,2]-=.9*v_*(1-b)   # red light on blue is not violet here: the stronger one wins
    r=np.random.default_rng(int(t*8+1e-6));a=math.radians(-62);hs=2.6e-4/K;hat=take(strokes(),(xx*math.cos(a)+yy*math.sin(a))*hs*.05+r.random(),(-xx*math.sin(a)+yy*math.cos(a))*hs*3.8+r.random())[...,None]
    gr=cv2.GaussianBlur(np.random.default_rng(s['frame']+1).standard_normal((H,W)).astype(np.float32),(0,0),.6);gr/=gr.std();x=x+hat*((1-A)*.007+A*.003)*4*l*(1-l)*(1-np.clip(sat*3,0,.7))*s['hatch']+gr[...,None]*.008
    x*=1-s['vignette']*np.clip((u*1.55)**2+(v*2.2)**2,0,1)[...,None];x=x+(np.array([.96,.955,.94],np.float32)+gr[...,None]*.004-x)*s['white'];x=x*(1-s['dark'])
    cv2.imwrite(dst+'.part.png',(np.clip(x[...,::-1],0,1)*255+.5).astype(np.uint8));os.replace(dst+'.part.png',dst)
def strokes():
    if 's' not in _tiles: q=np.random.default_rng(3).standard_normal((1024,1024)).astype(np.float32);_tiles['s']=q/q.std()
    return _tiles['s']
def photo(src,dst,W):
    """A daylight shot (FORMAT = 'PNG'): keeps the colours of the render and adds only soft corners, grain and the fades."""
    s={'white':0,'dark':0,'vignette':.18,**json.load(open(src[:-8]+'.json'))};x=cv2.imread(src);H=round(x.shape[0]*W/x.shape[1]/2)*2;x=cv2.resize(x,(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
    v,u=np.mgrid[0:H,0:W].astype(np.float32);x*=1-s['vignette']*np.clip(((u/W-.5)*1.6)**2+((v/H-.5)*1.1)**2,0,1)[...,None];g=cv2.GaussianBlur(np.random.default_rng(s['frame']+1).standard_normal((H,W)).astype(np.float32),(0,0),.7)
    x+=g[...,None]/g.std()*.008;x=(x+(1-x)*s['white'])*(1-s['dark']);cv2.imwrite(dst+'.part.png',(np.clip(x,0,1)*255+.5).astype(np.uint8));os.replace(dst+'.part.png',dst)
def one(a):
    cv2.setNumThreads(a[3])
    try: (photo if a[0].endswith('.raw.png') else grade)(*a[:3]);return None
    except Exception as e: return f'{a[0]}: {e!r}'
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder');a.add_argument('--width',type=int,default=1920);a.add_argument('--jobs',type=int,default=4);a.add_argument('--force',action='store_true');a=a.parse_args()
    todo=[f for f in sorted(glob.glob(os.path.join(a.folder,'[0-9]*.exr'))+glob.glob(os.path.join(a.folder,'[0-9]*.raw.png'))) if '.part' not in f and (a.force or not os.path.exists(f[:-8 if f.endswith('.raw.png') else -4]+'.png'))]
    with ProcessPoolExecutor(a.jobs) as p:
        for e in p.map(one,[(f,f[:-8 if f.endswith('.raw.png') else -4]+'.png',a.width,max(1,4//a.jobs)) for f in todo]):
            if e: print('FAILED',e,file=sys.stderr)
    print('GRADED',a.folder,len(todo))
