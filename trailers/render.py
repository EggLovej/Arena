"""Renders and finishes a given list of shots, one after another, then ends:
python render.py t2/s01 t2/s03 ... [--out DIR] [--no-grade]
Frames already on disk are kept, so running it again only fills gaps. It prints one line per shot."""
import argparse,ast,glob,os,subprocess,sys,time
HERE=os.path.dirname(os.path.abspath(__file__));a=argparse.ArgumentParser();a.add_argument('shots',nargs='+');a.add_argument('--out',default=os.path.expanduser('~/graphite-trailers/frames'));a.add_argument('--no-grade',action='store_true');a=a.parse_args()
WIDTH={'t1':('1920','20'),'t2':('1600','18')}   # and samples per pixel, picked from timings on the M2 Pro
def count(shot,*ends): return len({os.path.basename(f)[:4] for e in ends for f in glob.glob(f'{a.out}/{shot}/[0-9][0-9][0-9][0-9]{e}')})
def seconds(path):
    """A shot's DUR, read without starting Blender."""
    for q in ast.parse(open(path).read()).body:
        if isinstance(q,ast.Assign):
            for k,v in zip(*[p.elts if isinstance(p,ast.Tuple) else [p] for p in(q.targets[0],q.value)]):
                if getattr(k,'id','')=='DUR': return ast.literal_eval(v)
for shot in a.shots:
    n=round(seconds(f'{HERE}/{shot}.py')*24);w,s=WIDTH[shot[:2]];t=time.time()
    for _ in range(3):   # Metal sometimes runs out of memory; a fresh process carries on
        if count(shot,'.exr','.raw.png')<n: r=subprocess.run([sys.executable,'-W','ignore','run.py',shot,'--width',w,'--samples',s,'--out',a.out],cwd=HERE,capture_output=True,text=True)
    k=count(shot,'.exr','.raw.png');print(time.strftime('%H:%M'),shot,f'{k} of {n} frames, {(time.time()-t)/n:.1f} s each',flush=True)
    if k<n: print(r.stdout[-300:],r.stderr[-900:],flush=True)
    if not a.no_grade: subprocess.run([sys.executable,'-W','ignore','grade.py' if shot[:2]=='t2' else 'desk_grade.py',f'{a.out}/{shot}','--jobs','3',*(['--width',w] if shot[:2]=='t2' else [])],cwd=HERE)
