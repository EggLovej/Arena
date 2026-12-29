"""Runs on the Mac: renders and finishes every shot listed in queue.txt, for as long as it is left running.
Each line of queue.txt is `shot version [run.py arguments]`. A shot keeps the code it started with (code/), so frames
match even when the repository moves on; a new version renders afresh. Frames already there are never rendered twice."""
import glob,os,shutil,subprocess,sys,time
HOME=os.path.expanduser('~/graphite-trailers');REPO=f'{HOME}/repo';PY=f'{HOME}/py/bin/python';CHUNK=60
sys.path.insert(0,f'{REPO}/trailers');env={**os.environ,'TR':f'{HOME}/work'}
def log(*a): print(time.strftime('%H:%M:%S'),*a,file=open(f'{HOME}/farm.log','a'),flush=True)
def sync():
    subprocess.run(['git','-C',REPO,'fetch','-q','--depth','1','origin','claude/project-thread-nl4vw5']);subprocess.run(['git','-C',REPO,'reset','-q','--hard','FETCH_HEAD'])
    return [l.split() for l in open(f'{REPO}/trailers/queue.txt') if l.strip() and l[0]!='#']
def length(code,shot):
    for l in open(f'{code}/{shot}.py'):
        if l.startswith('DUR'): return round(eval(l.split('=')[1].split('#')[0])*24)
def step(shot,version,extra):
    """Renders the next frames of a shot; False when nothing is left to do."""
    name=f'{shot.replace("/","-")}-v{version}';code=f'{HOME}/code/{name}';out=f'{HOME}/frames/v{version}'
    if not os.path.exists(code): shutil.copytree(f'{REPO}/trailers',code)
    n=length(code,shot);have=lambda i,*e:any(os.path.exists(f'{out}/{shot}/{i:04d}{x}') for x in e)
    missing=[i for i in range(n) if not have(i,'.png','.exr','.raw.png')]
    if missing:
        t=time.time();a=missing[0];b=min(n,a+CHUNK);r=subprocess.run([PY,'run.py',shot,'--frames',f'{a}:{b}','--width','1600','--samples','20','--out',out,*extra],cwd=code,env=env,capture_output=True,text=True)
        done=sum(have(i,'.png','.exr','.raw.png') for i in range(a,b));log(name,f'{a}-{b-1} of {n}: {done} there after {time.time()-t:.0f} s');bad[name]=0 if done==b-a else bad.get(name,0)+1
        if done<b-a: log(r.stdout[-300:],r.stderr[-900:])
    if any(not have(i,'.png') and have(i,'.exr','.raw.png') for i in range(n)):   # finishing runs beside the next render
        if len(jobs)>1: jobs.pop(0).wait()
        jobs.append(subprocess.Popen([PY,'grade.py' if shot.startswith('t2') else 'desk_grade.py',f'{out}/{shot}','--jobs','3'],cwd=code,env=env,stdout=open(f'{HOME}/grade.log','a'),stderr=subprocess.STDOUT))
    return bool(missing) and bad.get(name,0)<3
bad={};jobs=[]
log('farm started')
while not os.path.exists(f'{HOME}/stop'):
    if not any(step(q[0],q[1],q[2:]) for q in sync()):
        for j in jobs: j.wait()
        jobs.clear();time.sleep(30)
log('farm stopped')
