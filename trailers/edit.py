"""Cuts a trailer together: python edit.py standoff|first-move PICTURES AUDIO.wav OUT.mp4 [--height 1080]
PICTURES holds each shot as t1/s01.mp4 or as a folder of frames, t1/s01/0000.png. Adds the text cards, a held
last picture so the address can be read, and the sound."""
import argparse,glob,math,os,subprocess
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
HERE=os.path.dirname(os.path.abspath(__file__));FPS=24;SITE='arena-flame-mu.vercel.app';HOLD=2.0   # seconds the last picture stays after the sound ends
CARDS={   # start, end, lines; 'slam' cards replace the picture
 'standoff':[(1.9,4.7,['Nobody is holding the pencil.']),(8.1,9.9,['Two AIs. One map.']),(11.0,14.4,['They can attack at any time.']),(15.6,19.8,['For 51 seconds, neither one does.']),(23.8,25.9,['Instinct moves first.']),
    (27.3,29.9,['Apex answers 0.1 seconds later.']),(35.9,39.7,['44 captures in 28 seconds.']),(41.7,44.9,['Instinct’s home falls three times.']),(50.7,52.5,['Every move was real.']),(53.0,99,['Watch them fight. Or take a seat.',SITE])],
 'first-move':[(58.5,59.0,'NO HUMANS.'),(60.5,61.0,'NO MERCY.'),(62.5,63.0,'TEN CIRCLES.'),(87.9,99,['Watch them fight. Or take a seat.',SITE])]}
SIZE={'standoff':(1920,1080,'t1',10),'first-move':(1920,804,'t2',12)};PAPER,INK=(239,230,214),(38,37,36)
def words(lines,W,H):
    """A card as a cover map (0 to 1), its text centred at 82% of the height."""
    k=2;m=Image.new('L',(W*k,H*k));d=ImageDraw.Draw(m);y=H*(.82 if len(lines)==1 else .80)
    for i,t in enumerate(lines):
        px=int(H*(.058 if H>900 else .072)*(1 if i==0 else .62)*k);f=ImageFont.truetype(f'{HERE}/fraunces.ttf',px);gap=px*(.018 if i==0 else .05);w=sum(d.textlength(c,f)+gap for c in t)-gap;x=W*k/2-w/2
        for c in t: d.text((x,y*k),c,255,f,anchor='lm');x+=d.textlength(c,f)+gap
        y+=H*.085
    return np.asarray(m.resize((W,H),Image.LANCZOS)).astype(np.float32)/255
def slam(text,W,H,age,length):
    """A title that hits the screen: too big for a moment, then slowly growing."""
    f=ImageFont.truetype(f'{HERE}/fraunces.ttf',int(H*.21));m=Image.new('L',(W,H));ImageDraw.Draw(m).text((W/2,H/2),text,255,f,anchor='mm');s=1+.35*math.exp(-age*30)+.05*age/length;a=np.asarray(m).astype(np.float32)/255
    M=cv2.getRotationMatrix2D((W/2,H/2),0,s);M[:,2]+=10*math.exp(-age*14)*np.array([math.sin(age*90),math.cos(age*70)]);a=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_LINEAR);return np.repeat((a*np.array([.94]))[...,None],3,2)+.10*cv2.GaussianBlur(a,(0,0),H/40)[...,None]
def pictures(folder,prefix,n,W,H):
    """Every frame of the film in order, W x H, as 8-bit BGR."""
    for i in range(1,n+1):
        p=f'{folder}/{prefix}/s{i:02d}'
        if os.path.exists(p+'.mp4'):
            c=cv2.VideoCapture(p+'.mp4')
            while True:
                ok,x=c.read()
                if not ok: break
                yield x
        else:
            for f in sorted(glob.glob(p+'/[0-9][0-9][0-9][0-9].png')): yield cv2.imread(f)
def main():
    a=argparse.ArgumentParser();a.add_argument('film',choices=CARDS);a.add_argument('pictures');a.add_argument('audio');a.add_argument('out');a.add_argument('--height',type=int);a=a.parse_args()
    W,H,prefix,n=SIZE[a.film]
    if a.height: W,H=round(W*a.height/H/2)*2,a.height
    ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i',a.audio,'-map','0:v','-map','1:a','-af',f'apad=pad_dur={HOLD}','-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p',
        '-c:v','libx264','-preset','slow','-crf','16','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:a','aac','-b:a','320k','-shortest','-movflags','+faststart',a.out],stdin=subprocess.PIPE)
    dark=a.film=='first-move';made={};v=np.mgrid[0:H,0:W][0].astype(np.float32)/H;floor=np.clip((v-.62)/.25,0,1)[...,None]
    def finish(x,t,end):
        x=x.astype(np.float32)/255
        for s,e,text in CARDS[a.film]:
            if not s<=t<e: continue
            if isinstance(text,str): x=slam(text,W,H,t-s,e-s);continue
            if s not in made: m=words(text,W,H);made[s]=(m[...,None],cv2.GaussianBlur(m,(0,0),H/70)[...,None])
            m,halo=made[s];k=min(1,(t-s)/.35)*min(1,max(0,(e-t)/.3));k=k*k*(3-2*k)
            if dark: x=x*(1-m*k*.92)+np.array(INK[::-1],np.float32)/255*m*k*.92   # pencil-dark on the white page
            else: x=x*(1-.62*k*floor)*(1-.55*k*np.minimum(1,halo*1.6));x=x*(1-m*k)+np.array(PAPER[::-1],np.float32)/255*m*k
        x*=min(1,max(0,(end-t)/.5));return x
    count=0;last=None;length={'standoff':55,'first-move':90}[a.film]+HOLD;r=np.random.default_rng(5)
    def put(x,t):
        x=finish(x,t,length)
        if a.film=='first-move': x=x+cv2.GaussianBlur(r.standard_normal((H,W)).astype(np.float32),(0,0),.6)[...,None]*.012*(t<80)   # grain at full size, after the enlargement
        ff.stdin.write((np.clip(x,0,1)*255+.5).astype(np.uint8).tobytes())
    for x in pictures(a.pictures,prefix,n,W,H):
        last=x if x.shape[:2]==(H,W) else cv2.resize(x,(W,H),interpolation=cv2.INTER_LANCZOS4 if x.shape[1]<W else cv2.INTER_AREA);put(last,count/FPS);count+=1
    print(count,'frames from the shots');k=0
    while count<length*FPS-1e-6:   # hold, still pushing in a little
        k+=1;M=cv2.getRotationMatrix2D((W/2,H*.45),0,1+.00035*k);put(cv2.warpAffine(last,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT),count/FPS);count+=1
    ff.stdin.close();ff.wait();print('wrote',a.out,round(count/FPS,2),'s')
main()
