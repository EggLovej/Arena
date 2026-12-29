"""Finishes Trailer 1's frames: glow, vignette and film grain.
python desk_grade.py FOLDER [--width 1920] [--jobs 4] [--force] turns every NNNN.raw.png + NNNN.json that run.py left into NNNN.png.

A shot's frame(t) returns settings that override these:"""
import argparse,glob,json,os,sys
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
DEFAULT=dict(
    exposure=1,        # brightness
    dark=0,            # 0 to 1: fade to black
    glow=1,            # how much bright things bleed
    vignette=.62,      # how dark the corners get
    middle=[.5,.56],   # what the vignette is centred on, in widths and heights
    grain=1,
)
def grade(src,dst,W):
    s={**DEFAULT,**json.load(open(src[:-8]+'.json'))};a=cv2.imread(src);H=round(a.shape[0]*W/a.shape[1]/2)*2
    if a.shape[1]!=W: a=cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC)
    a=a.astype(np.float32)/255*s['exposure'];q=cv2.resize(np.clip(a-.62,0,1),(W//4,H//4),interpolation=cv2.INTER_AREA)
    a+=.12*s['glow']*cv2.resize(cv2.GaussianBlur(q,(0,0),W/1920*26/4),(W,H))*np.array([.8,.95,1.05],np.float32)
    x=(np.arange(W,dtype=np.float32)/W-s['middle'][0])*1.25;y=(np.arange(H,dtype=np.float32)/H-s['middle'][1])*1.15;a*=(1-s['vignette']*np.clip(x[None]**2+y[:,None]**2,0,1))[...,None]
    n=cv2.GaussianBlur(np.random.default_rng(s['frame']+1).standard_normal((H,W)).astype(np.float32),(0,0),.7);a+=(n/n.std())[...,None]*.010*s['grain']*(.4+a);a*=1-s['dark']
    cv2.imwrite(dst+'.part.png',(np.clip(a,0,1)*255+.5).astype(np.uint8));os.replace(dst+'.part.png',dst)
def one(a):
    cv2.setNumThreads(1)
    try: grade(*a)
    except Exception as e: return f'{a[0]}: {e!r}'
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder');a.add_argument('--width',type=int,default=1920);a.add_argument('--jobs',type=int,default=4);a.add_argument('--force',action='store_true');a=a.parse_args()
    todo=[f for f in sorted(glob.glob(os.path.join(a.folder,'[0-9]*.raw.png'))) if '.part' not in f and (a.force or not os.path.exists(f[:-8]+'.png'))]
    with ProcessPoolExecutor(a.jobs) as p:
        for e in p.map(one,[(f,f[:-8]+'.png',a.width) for f in todo]):
            if e: print('FAILED',e,file=sys.stderr)
    print('GRADED',a.folder,len(todo))
