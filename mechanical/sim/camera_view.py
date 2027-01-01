import json,base64,numpy as np,mujoco,math,itertools
from PIL import Image
d=json.load(open('d.json'));A=[];G=[]
def hexc(c): return ' '.join('%g'%(int(c[i:i+2],16)/255) for i in(1,3,5))
done=set();bodies=[]
for b in d['bodies']:
    s=d['shapes'][b['shape']];M=np.array(b['matrix'],float).reshape(4,4)
    if abs(M[3,:3]).max()>1e-9 : M=M.T
    M[:3,3]=M[:3,3]
    P=np.frombuffer(base64.b64decode(s['positions']),'<f4').reshape(-1,3);I=np.frombuffer(base64.b64decode(s['indices']),'<u4').reshape(-1,3)
    V=(P@M[:3,:3].T+M[:3,3]);n=b['id'].split('#')[1].replace('[','_').replace(']','');bodies.append((n,V))
    for k,f in enumerate(s['faces']): pass
    o='\n'.join('v %f %f %f'%tuple(v/1000) for v in V)+'\n'+'\n'.join('f %d %d %d'%tuple(i+1) for i in I)
    open(n+'.obj','w').write(o)
    col=b['color'] if 'belt' not in n else '#dcdcd8'
    A.append('<mesh name="%s" file="%s.obj" inertia="shell"/>'%(n,n));G.append('<geom name="%s" type="mesh" mesh="%s" rgba="%s 1" contype="0" conaffinity="0"/>'%(n,n,hexc(col)))
for n,V in bodies:
    if n in('camera_arm','fast_belt','bin_0','light_bar'): print(n,V.min(0).round(),V.max(0).round())
cx,bt=270,168;T=math.radians(60);D=130;L=np.array([cx,-5-D*math.cos(T),bt+D*math.sin(T)])
def brick(n,x,y,yaw,nx,ny,h,c):
    X,Y=8*nx-.2,8*ny-.2;s='<body name="%s" pos="%g %g %g" euler="0 0 %g"><geom type="box" size="%g %g %g" rgba="%s 1"/>'%(n,x/1e3,y/1e3,(bt+h/2)/1e3,yaw,X/2e3,Y/2e3,h/2e3,c)
    for i in range(nx):
        for j in range(ny): s+='<geom type="cylinder" size=".0024 .0009" pos="%g %g %g" rgba="%s 1"/>'%((i-(nx-1)/2)*.008,(j-(ny-1)/2)*.008,h/2e3+.0009,c)
    return s+'</body>'
B=''.join([brick('a',222,8,12,8,2,9.6,'.84 .18 .16'),brick('b',284,-22,60,4,2,9.6,'.12 .39 .77'),brick('c',322,26,0,2,2,3.2,'.95 .71 .11'),brick('e',338,-15,30,1,1,9.6,'.18 .6 .28'),brick('f',258,31,80,1,2,9.6,'.93 .93 .9')])
def model(f,w,h,bricks=B): 
    fy=math.degrees(2*math.atan(math.tan(math.radians(f/2))*h/w))
    return '''<mujoco><compiler angle="degree"/><visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/><headlight ambient=".45 .45 .45" diffuse=".15 .15 .15" specular="0 0 0"/><map znear=".01" zfar="5"/></visual><statistic extent="1" center="0 0 0"/><asset>%s<texture name="t" type="2d" builtin="flat" rgb1=".62 .5 .38" width="10" height="10"/><material name="t" texture="t"/></asset><worldbody>%s<geom name="bench" type="plane" size="2 2 .1" material="t"/>%s<camera name="lens" pos="%g %g %g" xyaxes="1 0 0 0 %g %g" fovy="%g"/><light pos=".25 -.5 1.2" dir="0 .4 -1" diffuse=".05 .05 .05" castshadow="false"/>%s</worldbody></mujoco>'''%(''.join(A),''.join(G),bricks,*(L/1e3),math.sin(T),math.cos(T),fy,''.join('<light pos="%g -.043 .315" dir="0 0 -1" cutoff="85" diffuse=".14 .14 .14" specular=".02 .02 .02" castshadow="true"/>'%(.12+.1*i) for i in range(4)))
if __name__=='__main__':
  for f,w,h in((60,1280,720),(65,1280,720),(60,640,480),(51,640,480)):
    m=mujoco.MjModel.from_xml_string(model(f,w,h));dd=mujoco.MjData(m);mujoco.mj_forward(m,dd);r=mujoco.Renderer(m,h,w);r.update_scene(dd,'lens');im=r.render();Image.fromarray(im).save('view_%d_%d.png'%(f,h))
    # belt points seen: ray cast from the lens
    r.enable_segmentation_rendering();r.update_scene(dd,'lens');seg=r.render()[:,:,0];ids,ct=np.unique(seg,return_counts=True)
    print(f,w,h,{(mujoco.mj_id2name(m,5,int(i)) or 'brick') if i>=0 else 'none':round(100*c/seg.size,1) for i,c in zip(ids,ct) if c>50})
    F=w/2/math.tan(math.radians(f/2))
    def px(p):
        q=np.asarray(p,float)-L;dz=q@[0,math.cos(T),-math.sin(T)];return w/2+F*q[...,0]/dz,h/2-F*(q@[0,math.sin(T),math.cos(T)])/dz
    for y in(-40,0,40): 
        q=np.array([0,y,bt])-L;dz=q@[0,math.cos(T),-math.sin(T)];print('  y',y,'width seen %.0f mm'%(w/F*dz),'row %.0f of %d'%(px([cx,y,bt])[1],h),end=';')
    print()
    # longest travel while wholly in view (20 px margin, scaled for 640 wide)
    for nm,X,Y,H in(('2x8',63.8,15.8,11.4),('2x4',31.8,15.8,11.4)):
      for y in(-30,0,30):
        for yaw in(0,):
          if abs(y)+Y/2>38.5: continue
          c=np.array([[sx*X/2,y+sy*Y/2,bt+z] for sx in(1,-1) for sy in(1,-1) for z in(0,H)]);ok=[]
          for x in np.arange(cx-140,cx+140,1):
            u,v=px(c+[x,0,0]);e=20*w/640
            if u.min()>e and u.max()<w-e and v.min()>0 and v.max()<h: ok.append(px([x,y,bt+H/2])[0])
          print('  ',nm,'y',y,'moves %.0f%% of the picture'%(100*(max(ok)-min(ok))/w if ok else 0),end=';')
    print()
