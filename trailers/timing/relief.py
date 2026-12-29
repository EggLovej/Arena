"""Turns the Apex portrait into a relief: a height map (mane bulging toward the viewer), a graphite
colour map that keeps only the red, and a mask of the glowing eyes."""
import os
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as G, distance_transform_edt as D, label
import colorsys
a=np.asarray(Image.open(os.environ['TR']+'/beast.png').convert('RGBA')).astype(np.float32)/255
rgb,al=a[...,:3],a[...,3]
lab,n=label(al>.5);sz=np.bincount(lab.ravel());big=lab==(1+np.argmax(sz[1:]))
lum=rgb@[.3,.59,.11];mx,mn=rgb.max(-1),rgb.min(-1);sat=(mx-mn)/np.maximum(mx,1e-3)
hue=np.degrees(np.arctan2(np.sqrt(3)*(rgb[...,1]-rgb[...,2]),2*rgb[...,0]-rgb[...,1]-rgb[...,2]))%360
red=np.clip((sat-.55)/.25,0,1)*((hue<18)|(hue>340))*np.clip(mx/.35,0,1)
gold=np.clip((sat-.3)/.2,0,1)*((hue>=22)&(hue<65))
g=lum[...,None]*np.ones(3)
col=g*(1-red[...,None])+red[...,None]*np.stack([mx*1.0,mx*.07,mx*.05],-1)
eyes=np.zeros_like(lum)
# eye centres measured on the portrait (1254 px)
for x,y,r in((530,567,24),(730,567,24),(307,413,18),(1057,524,18),(268,808,14),(1040,823,10)):
    yy,xx=np.mgrid[0:1254,0:1254];m=np.exp(-((xx-x)**2+((yy-y)*1.5)**2)/(r*r));eyes=np.maximum(eyes,m*np.clip((lum-.42)/.25,0,1)*(gold>.15))
d=D(big);h=np.sqrt(np.clip(d/260,0,1))*.8+G(lum*big,2.2)*.13+G(lum*big,14)*.22
xx,yy=np.meshgrid(np.arange(1254),np.arange(1254));h+=.35*np.exp(-(((xx-630)/210)**2+((yy-640)/260)**2))
np.savez(os.environ['TR']+'/apex.npz',h=h.astype(np.float32),al=(al*big).astype(np.float32))
o=np.concatenate([col,(al*big)[...,None]],-1);Image.fromarray((np.clip(o,0,1)*255).astype(np.uint8)).save(os.environ['TR']+'/apex_col.png')
Image.fromarray((np.clip(G(eyes,1),0,1)*255).astype(np.uint8)).save(os.environ['TR']+'/apex_eyes.png')
p=np.concatenate([np.where((al*big)[...,None]>.5,col,.8),np.repeat(eyes[...,None],3,-1),np.repeat(h[...,None]/1.5,3,-1)],1)
Image.fromarray((np.clip(p,0,1)*255).astype(np.uint8)).resize((1500,500)).save(os.environ['TR']+'/apex_p.png')
