"""The word GRAPHITE as pencil strokes: where each one runs, when it is drawn, and a picture of the graphite it leaves."""
import cv2
import numpy as np

# One entry per stroke, letter after letter: (points through which it runs, start and end in seconds of shot 10).
# x runs from the left of the word, y from 0 at the foot of a letter to 1 at its top; the times are those in audio/cues.json.
STROKES=[
 ([(.79,.80),(.63,.97),(.40,1.0),(.16,.84),(.03,.52),(.11,.18),(.36,.0),(.61,.05),(.80,.24)],.8,.928),([(.47,.45),(.66,.455),(.83,.45),(.835,.42),(.83,.20),(.825,-.02)],.957,1.013),               # G
 ([(1.09,1.01),(1.075,.5),(1.09,-.02)],1.077,1.157),([(1.05,.97),(1.36,1.0),(1.56,.86),(1.52,.62),(1.32,.50),(1.09,.47)],1.185,1.258),([(1.27,.49),(1.46,.24),(1.68,-.03)],1.286,1.366),  # R
 ([(2.20,1.03),(2.04,.52),(1.85,-.02)],1.430,1.503),([(2.19,1.01),(2.37,.48),(2.55,-.03)],1.531,1.603),([(1.97,.34),(2.2,.355),(2.45,.345)],1.631,1.679),                                  # A
 ([(2.82,1.0),(2.835,.5),(2.81,-.03)],1.743,1.824),([(2.78,.96),(3.09,1.01),(3.29,.86),(3.25,.60),(3.05,.48),(2.83,.45)],1.852,1.932),                                                  # P
 ([(3.58,1.02),(3.57,.5),(3.59,-.02)],1.996,2.077),([(4.21,1.0),(4.225,.5),(4.20,-.03)],2.105,2.185),([(3.57,.50),(3.9,.52),(4.22,.51)],2.213,2.261),                                    # H
 ([(4.54,1.01),(4.525,.5),(4.54,-.02)],2.326,2.406),                                                                                                                                      # I
 ([(4.77,.965),(5.1,.985),(5.48,.97)],2.470,2.534),([(5.13,.98),(5.115,.5),(5.13,-.03)],2.562,2.643),                                                                                    # T
 ([(5.76,1.0),(5.745,.5),(5.76,-.01)],2.707,2.787),([(5.74,.965),(6.0,.98),(6.27,.97)],2.815,2.855),([(5.75,.515),(5.96,.53),(6.17,.52)],2.884,2.924),([(5.74,.02),(6.0,.03),(6.31,.015)],2.952,3.0)] # E
WIDTH,LEAD=6.33,.118   # of the word and of the pencil's mark, in letter heights
PAD=.25                # paper round the word in the picture

def curve(points,n=60):
    """n points along a smooth line through the given ones, evenly spaced, and how far along (0 to 1) each is."""
    p=np.array(points,float);q=np.vstack([2*p[0]-p[1],p,2*p[-1]-p[-2]]);s=np.linspace(0,1,24,endpoint=False)[:,None]
    c=np.concatenate([.5*(2*b+(c-a)*s+(2*a-5*b+4*c-d)*s**2+(3*b-a-3*c+d)*s**3) for a,b,c,d in zip(q,q[1:],q[2:],q[3:])]+[p[-1:]])
    l=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))];u=np.linspace(0,l[-1],n);return np.stack([np.interp(u,l,c[:,i]) for i in(0,1)],-1),l[-1]
def noise(r,h,w,size):
    """Smooth noise with features of about size pixels, unit variance."""
    k=max(1,size/3);q=cv2.resize(cv2.GaussianBlur(r.standard_normal((int(h/k)+4,int(w/k)+4)).astype(np.float32),(0,0),1.1),(w,h),interpolation=cv2.INTER_CUBIC);return (q-q.mean())/q.std()
def picture(px=440):
    """H x W x 4 floats, first row at the foot: graphite (0 to 1), the second it appears, how shiny it is rubbed, loose dust."""
    W,H=int((WIDTH+2*PAD)*px),int((1+2*PAD)*px);r=np.random.default_rng(8);out=np.zeros((H,W,4),np.float32);out[...,1]=9;dust=np.zeros((H,W),np.float32)
    grain=.62*noise(r,H,W,3.2)+.45*noise(r,H,W,7)+.25*noise(r,H,W,22);streak=noise(r,512,512,5);wob=noise(r,H,W,90)*.0022+noise(r,H,W,24)*.0009
    for i,(points,t0,t1) in enumerate(STROKES):
        c,length=curve(points);w=LEAD/2*r.uniform(.92,1.08);lo=np.maximum(((c.min(0)-2*w+PAD)*px).astype(int),0);hi=((c.max(0)+2*w+PAD)*px).astype(int)+1
        win=np.s_[lo[1]:hi[1],lo[0]:hi[0]];y,x=np.mgrid[win].astype(np.float32)/px-PAD;x=x+wob[win];y=y+wob[win][::-1]
        best=np.full(x.shape,9.,np.float32);side=np.zeros_like(best);s=np.zeros_like(best)
        for k,(a,b) in enumerate(zip(c,c[1:])):   # the nearest piece of the line: how far off it, on which side, how far along
            d=b-a;n=np.hypot(*d);u=np.clip(((x-a[0])*d[0]+(y-a[1])*d[1])/n**2,0,1);e=np.hypot(x-a[0]-u*d[0],y-a[1]-u*d[1]);m=e<best
            best=np.where(m,e,best);side=np.where(m,np.sign((x-a[0])*d[1]-(y-a[1])*d[0])*e,side);s=np.where(m,(k+u)/(len(c)-1),s)
        press=(.78+.22*np.sin(np.pi*np.clip(s*1.1+.05,0,1)))*(1-.30*s**3);half=w*(.80+.20*press);v=side/half   # leans in, lifts off at the end
        body=np.clip((1-np.abs(v))*half*px/2.2,0,1);tone=press*(.92+.20*v+.17*np.exp(-((v-.80)/.16)**2))   # the lead lies tilted: one edge is darker
        lines=cv2.remap(streak,((v*46+90*i)%511).astype(np.float32),((s*length*60+37*i)%511).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        g=np.clip((tone+.12*lines-.42-.24*grain[win])*1.5+.5,0,1)*body
        o=out[win];new=g>o[...,0];both=(g>.45)&(o[...,0]>.45);when=t0+(t1-t0)*s
        o[...,1]=np.where(both,np.minimum(o[...,1],when),np.where(new|((best<2*w)&(o[...,0]<.02)),when,o[...,1]));o[...,0]=np.maximum(o[...,0],g);o[...,2]=np.maximum(o[...,2],g*np.clip(.5+.5*lines,0,1))
        for p in c[r.integers(0,len(c),26)]+r.normal(0,1.15*w,(26,2)):   # crumbs that break off
            cv2.circle(dust,tuple(((p+PAD)*px).astype(int).tolist()),int(r.integers(1,3)),float(r.uniform(.4,.9)),-1,cv2.LINE_AA)
    out[...,3]=dust;return out
