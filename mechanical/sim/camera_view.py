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
    if n in('camera_cradle','camera_arm','fast_belt','bin_0','light_bar'): print(n,V.min(0).round(),V.max(0).round())
cx,bt=270,168
# Each lens: which side of the belt it stands on (-1 front, 1 back), its tilt, and its distance to the belt's middle
CAM={'main':(-1,60,130),'side':(1,45,140)}
def lens(n):
    s,t,D=CAM[n];T=math.radians(t);L=np.array([cx,-5*-s+s*D*math.cos(T),bt+D*math.sin(T)])
    return L,np.array([-s,0,0.]),np.array([0,-s*math.sin(T),math.cos(T)]),np.array([0,-s*math.cos(T),-math.sin(T)])
def brick(n,x,y,yaw,nx,ny,h,c):
    X,Y=8*nx-.2,8*ny-.2;s='<body name="%s" pos="%g %g %g" euler="0 0 %g"><geom type="box" size="%g %g %g" rgba="%s 1"/>'%(n,x/1e3,y/1e3,(bt+h/2)/1e3,yaw,X/2e3,Y/2e3,h/2e3,c)
    for i in range(nx):
        for j in range(ny): s+='<geom type="cylinder" size=".0024 .0009" pos="%g %g %g" rgba="%s 1"/>'%((i-(nx-1)/2)*.008,(j-(ny-1)/2)*.008,h/2e3+.0009,c)
    return s+'</body>'
B=''.join([brick('a',222,8,12,8,2,9.6,'.84 .18 .16'),brick('b',284,-22,60,4,2,9.6,'.12 .39 .77'),brick('c',322,26,0,2,2,3.2,'.95 .71 .11'),brick('e',338,-15,30,1,1,9.6,'.18 .6 .28'),brick('f',258,31,80,1,2,9.6,'.93 .93 .9')])
def model(n,f,w,h,bricks=B):
    fy=math.degrees(2*math.atan(math.tan(math.radians(f/2))*h/w));L,R,U,_=lens(n)
    return '''<mujoco><compiler angle="degree"/><visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/><headlight ambient=".6 .6 .6" diffuse="0 0 0" specular="0 0 0"/><map znear=".01" zfar="5"/></visual><statistic extent="1" center="0 0 0"/><asset>%s<texture name="t" type="2d" builtin="flat" rgb1=".62 .5 .38" width="10" height="10"/><material name="t" texture="t"/></asset><worldbody>%s<geom name="bench" type="plane" size="2 2 .1" material="t"/>%s<camera name="lens" pos="%g %g %g" xyaxes="%g %g %g %g %g %g" fovy="%g"/>%s</worldbody></mujoco>'''%(''.join(A),''.join(G),bricks,*(L/1e3),*R,*U,fy,''.join('<light pos="%g -.043 .315" dir="0 0 -1" cutoff="85" diffuse=".2 .2 .2" specular=".02 .02 .02" castshadow="true"/>'%(.12+.1*i) for i in range(4)))
if __name__=='__main__':
  for n in CAM:
   L,R,U,F=lens(n)
   for f,w,h in((60,1280,720),(65,1280,720),(60,640,480),(51,640,480)):
    m=mujoco.MjModel.from_xml_string(model(n,f,w,h));dd=mujoco.MjData(m);mujoco.mj_forward(m,dd);r=mujoco.Renderer(m,h,w);r.update_scene(dd,'lens');Image.fromarray(r.render()).save('view_%s_%d_%d.png'%(n,f,h))
    K=w/2/math.tan(math.radians(f/2))
    def px(p):
        q=np.asarray(p,float)-L;z=q@F;return w/2+K*(q@R)/z,h/2-K*(q@U)/z
    print(n,f,w,h)
    for y in(-40,0,40):
        half=w/2/K*((np.array([0,y,bt])-np.array([0,L[1],L[2]]))@F);print('  belt y %d: %.0f mm wide, row %.0f of %d'%(y,2*half,px([cx,y,bt])[1],h),end=';')
    # does anything stand between the lens and the belt?
    me=mujoco.MjModel.from_xml_string(model(n,f,w,h,''));de=mujoco.MjData(me);mujoco.mj_forward(me,de);hid=tot=0;by=set();g=np.zeros(1,np.int32)
    for x in range(cx-110,cx+111,2):
        for y in range(-39,40,2):
            for z in(0,20):
                u,v=px([x,y,bt+z])
                if not(0<=u<=w and 0<=v<=h): continue
                q=np.array([x,y,bt+z])-L;tot+=1;dist=mujoco.mj_ray(me,de,L/1e3+.02*q/np.linalg.norm(q)*1,q/np.linalg.norm(q),None,1,-1,g)*1e3+20
                if dist<np.linalg.norm(q)-1.5: hid+=1;by.add(mujoco.mj_id2name(me,5,int(g[0])))
    print('\n  belt points hidden: %d of %d'%(hid,tot),by)
    r.enable_segmentation_rendering();r.update_scene(dd,'lens');seg=r.render()[:,:,0];ids,ct=np.unique(seg,return_counts=True)
    print('  in picture:',{(mujoco.mj_id2name(m,5,int(i)) or 'brick') if i>=0 else 'none':round(100*c/seg.size,1) for i,c in zip(ids,ct) if c>50})
    for nm,X,Y,H in(('2x8',63.8,15.8,11.4),('2x4',31.8,15.8,11.4)):
      for y in(-30,0,30):
          c=np.array([[sx*X/2,y+sy*Y/2,bt+z] for sx in(1,-1) for sy in(1,-1) for z in(0,H)]);ok=[]
          for x in np.arange(cx-140,cx+140,1):
            u,v=px(c+[x,0,0]);e=20*w/640
            if u.min()>e and u.max()<w-e and v.min()>0 and v.max()<h: ok.append((px([x,y,bt+H/2])[0],x))
          print('  ',nm,'y',y,'moves %.0f%%, wholly seen x %s'%(100*abs(ok[-1][0]-ok[0][0])/w if ok else 0,(ok[0][1],ok[-1][1]) if ok else None),end=';')
    print()
  # where the light bar's mirror image falls on a flat surface, for each lens
  for n in CAM:
    L=lens(n)[0]
    for hh in(0,11): 
      a=bt+hh;b=[yy+(L[1]-yy)*(317-a)/((317-a)+(L[2]-a)) for yy in(-50,-36)];print(n,'glare at height',hh,'falls on y = %.0f to %.0f'%tuple(b))
