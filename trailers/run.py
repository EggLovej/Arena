"""Renders frames of one shot: python run.py t2/s05 [--frames 0:240:2] [--width 1920] [--samples 24] [--out DIR]

A shot is a module with DUR (seconds) and build(scene), which sets the scene up and returns frame(t):
frame puts everything where it is t seconds into the shot and returns settings for grade.py. A shot may set
BLUR = True (motion blur of whatever moves as a rigid object, camera included), CUTS (times of its hard cuts, which
the blur must not reach across) and SIZE, FORMAT or VIEW.
Frames already on disk are skipped, so a stopped render carries on where it was."""
import argparse,importlib,json,os,sys,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import bpy
FPS=24
a=argparse.ArgumentParser();a.add_argument('shot');a.add_argument('--frames',default=':');a.add_argument('--width',type=int,default=1920);a.add_argument('--samples',type=int,default=24)
a.add_argument('--out',default=os.path.expanduser('~/graphite-trailers/frames'));a.add_argument('--threads',type=int,default=0);a.add_argument('--force',action='store_true');a=a.parse_args()
def setup(shot):
    bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.render.engine='CYCLES';c=sc.cycles
    if sys.platform=='darwin':
        p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='METAL';p.get_devices()
        for d in p.devices: d.use=d.type=='METAL'
        c.device='GPU';c.denoising_use_gpu=True
    if a.threads: sc.render.threads_mode='FIXED';sc.render.threads=a.threads
    c.samples=a.samples;c.use_denoising=True;c.use_adaptive_sampling=True;c.adaptive_threshold=.02;c.max_bounces=4;c.transparent_max_bounces=12;c.sample_clamp_indirect=3
    r=sc.render;r.use_persistent_data=True;w,h=getattr(shot,'SIZE',(1920,804));r.resolution_x=a.width;r.resolution_y=round(h*a.width/w/2)*2;im=r.image_settings
    if getattr(shot,'FORMAT','EXR')=='EXR':   # linear light plus where each pixel is and what shines, for grade.py
        r.film_transparent=True;v=sc.view_layers[0];v.use_pass_position=True;v.use_pass_emit=True
        im.media_type='MULTI_LAYER_IMAGE';im.file_format='OPEN_EXR_MULTILAYER';im.color_depth='16';im.exr_codec='ZIP';return sc,'.exr'
    im.file_format='PNG';im.color_mode='RGB';im.compression=30;return sc,'.raw.png'
def blur(sc,frame,t):
    """Keys every rigid object that moves around t, so Cycles can blur it."""
    pos=lambda:{o:o.matrix_basis.copy() for o in sc.objects}
    cuts=getattr(shot,'CUTS',());first=max((c for c in cuts if c<=t),default=-9);last=min((c for c in cuts if c>t),default=1e9)-1e-4
    frame(max(t-1/FPS,first));A=pos();frame(min(t+1/FPS,last));B=pos();r=frame(t);moved=[]
    bpy.context.preferences.edit.keyframe_new_interpolation_type='LINEAR'
    for o,m in A.items():
        if o in B and any(abs(m[i][j]-B[o][i][j])>1e-6 for i in range(3) for j in range(4)):
            mode=o.rotation_mode;o.rotation_mode='QUATERNION';moved.append((o,mode,o.matrix_basis.copy()))
            for f,x in((1,m),(3,B[o])):
                l,q,s=x.decompose();q.make_compatible(m.to_quaternion());o.location=l;o.rotation_quaternion=q;o.scale=s
                for k in('location','rotation_quaternion','scale'): o.keyframe_insert(k,frame=f)
    sc.render.use_motion_blur=True;sc.render.motion_blur_shutter=.5;sc.frame_set(2);return r,moved
shot=importlib.import_module(a.shot.replace('/','.'));sc,ext=setup(shot);t0=time.time();frame=shot.build(sc);print('BUILT',a.shot,round(time.time()-t0,1),flush=True)
n=round(shot.DUR*FPS);p=[int(x) if x else None for x in a.frames.split(':')];todo=range(n)[slice(*p)] if len(p)>1 else [p[0]]
d=os.path.join(a.out,a.shot);os.makedirs(d,exist_ok=True)
for i in todo:
    f=os.path.join(d,f'{i:04d}')
    if not a.force and (os.path.exists(f+'.png') or os.path.exists(f+ext)): continue
    t0=time.time();moved=[]
    if getattr(shot,'BLUR',False): s,moved=blur(sc,frame,i/FPS)
    else: s=frame(i/FPS)
    c=sc.camera;bpy.context.view_layer.update();tmp=f+'.part'+ext;sc.render.filepath=tmp;bpy.ops.render.render(write_still=True)
    json.dump(dict(s or {},t=i/FPS,frame=i,cam=[list(r) for r in c.matrix_world],lens=c.data.lens),open(f+'.json','w'));os.replace(tmp,f+ext)
    for o,mode,m in moved: o.animation_data_clear();o.matrix_basis=m;o.rotation_mode=mode
    print('TIME',a.shot,i,round(time.time()-t0,2),flush=True)
