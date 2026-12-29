"""Inks the board onto the game's own paper texture: colour and height maps for the paper."""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as G, map_coordinates, zoom
Image.MAX_IMAGE_PIXELS=None
rng=np.random.default_rng(1)
ink=np.asarray(Image.open(os.environ['TR']+'/ink.png').convert('RGBA')).astype(np.float32)/255
H,W=ink.shape[:2]
def noise(s,h=H,w=W):  # smooth noise of feature size s pixels, unit variance
    k=max(1,int(s/3));n=rng.standard_normal((h//k+3,w//k+3)).astype(np.float32);n=G(n,s/k/2)
    n=zoom(n,k,order=1)[:h,:w];return (n-n.mean())/n.std()
dy,dx=[.8*noise(30)+.45*noise(7) for _ in range(2)]
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
ink=np.stack([map_coordinates(ink[...,c],[yy+dy,xx+dx],order=1,mode='nearest') for c in range(4)],-1)
ink=np.stack([G(ink[...,c],1.0) for c in range(4)],-1)
paper=np.asarray(Image.open(os.environ['REPO']+'/games/graphite/assets/paper-atlas-background.png').convert('RGB').resize((W,int(W*1122/1402)),Image.LANCZOS)).astype(np.float32)[:H]/255
fib=noise(3)*.5+noise(9)*.35+noise(40)*.3
paper=np.clip(paper*(1+.018*fib[...,None])*np.array([1,.985,.945]),0,1)
# old paper: darker toward its edges, a few stains
e=np.minimum(np.minimum(xx,W-xx),np.minimum(yy,H-yy))/6
age=np.exp(-np.maximum(e+9*noise(160),0)/26);paper*=1-.15*age[...,None]*np.array([.7,1,1.5])/1.1
st=np.clip(noise(700)-.9,0,1)[...,None];paper*=1-.06*st*np.array([.6,1,1.5])
a=ink[...,3:]*(np.clip(.93+.045*fib+.03*noise(60),0,1)[...,None])
col=ink[...,:3]/np.maximum(ink[...,3:],1e-3)
grain=(paper/np.maximum(G(paper.mean(-1),30)[...,None],.2)).mean(-1,keepdims=True)
out=paper*(1-a)+col*grain**1.4*(1+.05*noise(50)[...,None])*a
Image.fromarray((np.clip(out,0,1)*255).astype(np.uint8)).save(os.environ['TR']+'/paper_col.png')
h=.5+.06*fib-.05*a[...,0]*(col.mean(-1)<.35)
Image.fromarray((np.clip(h,0,1)*255).astype(np.uint8)).save(os.environ['TR']+'/paper_h.png')
Image.fromarray((np.clip(out,0,1)*255).astype(np.uint8)).resize((1635,1110)).save(os.environ['TR']+'/paper_p.png')
