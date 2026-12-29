"""Renders on the Mac's GPU three times with a slightly moved camera, printing how long each frame took."""
import bpy,time,os
def go(sc,out):
    if os.uname().sysname=='Darwin':
        p=bpy.context.preferences.addons['cycles'].preferences;p.compute_device_type='METAL';p.get_devices()
        for d in p.devices: d.use=d.type=='METAL'
        sc.cycles.device='GPU';sc.cycles.denoising_use_gpu=True
    sc.render.use_persistent_data=True
    for k in range(3):
        sc.camera.location.x+=.02;t=time.time();bpy.ops.render.render(write_still=True);print('TIME',os.path.basename(out),k,round(time.time()-t,2),flush=True)
