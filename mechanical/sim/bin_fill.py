# bricks ride off the fast belt's end (x=0, top z=H above bin belt) into a row of bins
import mujoco,random,numpy as np,sys,multiprocessing as mp
from feed_model import KIND,K,box
def run(a):
    mode,err,seed,gap,lip,mv,N=a;rnd=random.Random(seed)
    if mode=='deep': W,L=100,165     # x, y (scoop faces -y)
    elif mode=='wide': W,L=165,100   # deep side along x, step 100
    else: W,L=172,120
    Hb=75 if mode!='tub' else 50; top=(75 if mode!='tub' else 50)+gap
    G=[];t=6 if mode!='tub' else 4
    for j in(-1,0,1):
        y0=j*(L+.2)+err;x0=4
        G.append(box((x0+W/2,y0,5),(W,L,10 if mode!='tub' else 2)))
        G.append(box((x0+t/2,y0,Hb/2),(t,L,Hb))) if mode!='wide' else G.append(box((x0+t/2,y0,Hb/2),(t,L,Hb)))
        G.append(box((x0+W-t/2,y0,(Hb if mode!='wide' else 40)/2),(t,L,Hb if mode!='wide' else 40)))
        G.append(box((x0+W/2,y0+L/2-t/2,Hb/2),(W,t,Hb)))
        fr=40 if mode=='deep' else Hb
        G.append(box((x0+W/2,y0-L/2+t/2,fr/2),(W,t,fr)))
    BB='<body name="bins"><joint name="by" type="slide" axis="0 1 0"/><inertial pos="0 0 0" mass="20" diaginertia="1 1 1"/>'+''.join(G)+'</body>';G=[]
    if lip:
        th=np.arctan2(lip[3]-lip[1],lip[2]-lip[0]);ln=np.hypot(lip[2]-lip[0],lip[3]-lip[1]);cx=(lip[0]+lip[2])/2+np.sin(th)*1;cz=top+(lip[1]+lip[3])/2-np.cos(th)*1
        G.append('<geom type="box" pos="%g 0 %g" size="%g .041 .001" euler="0 %g 0"/>'%(cx*K,cz*K,ln*K/2,-np.degrees(th)))
    B='<body name="b"><joint name="b" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'+'<geom type="capsule" fromto="0 0 0 0 0 0.001" size="0.0001" contype="0" conaffinity="0"/>'+'</body>'
    # moving surface: long slab that slides, ends at x=-13; the roller is a spinning cylinder
    B='<body name="b"><joint name="b" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'+box((-263,0,top-13),(500,80,26),'friction="0.6 0.002 0.0001" priority="1" contype="2" conaffinity="0"')+'</body>'
    B+='<body name="r" pos="%g 0 %g"><joint name="r" type="hinge" axis="0 1 0"/><inertial pos="0 0 0" mass="5" diaginertia=".1 .1 .1"/><geom type="cylinder" euler="90 0 0" size="%g %g" friction="0.6 0.002 0.0001" priority="1" contype="2" conaffinity="0"/></body>'%(-13*K,(top-13)*K,13*K,40*K)
    P=''
    for k in range(N):
        nx,ny,H,g=KIND[k%len(KIND)];X,Y=8*nx-.2,8*ny-.2
        P+='<body name="p%d" pos="%g %g 2"><freejoint/><geom contype="3" conaffinity="3" type="box" size="%g %g %g" mass="%g"/><geom contype="3" conaffinity="3" type="box" pos="0 0 %g" size="%g %g .0009" mass="1e-6"/></body>'%(k,1+k*.1,0,X*K/2,Y*K/2,H*K/2,g*1e-3,(H/2+.8)*K,max(X-3,4.8)*K/2,max(Y-3,4.8)*K/2)
    m=mujoco.MjModel.from_xml_string('<mujoco><compiler angle="degree"/><option timestep="0.0025" integrator="implicitfast" cone="elliptic" impratio="3"/><size memory="200M"/><default><geom friction=".4 .002 .0001" solref="0.006 0.6" condim="4"/></default><worldbody>%s%s%s<geom type="plane" size="20 20 .1" pos="0 0 -0.073"/></worldbody></mujoco>'%(BB+''.join(G),B,P))
    d=mujoco.MjData(m);ids=[m.body('p%d'%k).id for k in range(N)];qa=[m.jnt_qposadr[m.body_jntadr[b]] for b in ids];va=[m.jnt_dofadr[m.body_jntadr[b]] for b in ids]
    for k in range(N): d.qpos[qa[k]:qa[k]+3]=[2+.1*k,3,-.05]
    jb,jr,jy=m.joint('b'),m.joint('r'),m.joint('by');yy=0;order=list(range(N));rnd.shuffle(order);nxt=0;T=0
    while T<N*.6+4:
        if nxt<N and T>=nxt*.6:
            k=order[nxt];nx,ny,H,g=KIND[k%len(KIND)];yaw=rnd.uniform(0,np.pi);c,s=abs(np.cos(yaw)),abs(np.sin(yaw));hy=(8*nx*s+8*ny*c)/2
            y=rnd.uniform(-1,1)*max(0,38-hy)
            up=rnd.random()<.5
            q=np.array([np.cos(yaw/2),0,0,np.sin(yaw/2)]) if up else np.array([0,np.cos(yaw/2),np.sin(yaw/2),0])
            d.qpos[qa[k]:qa[k]+7]=[-.075,y*K,(top+H/2+(1 if up else 2.2))*K,*q];d.qvel[va[k]:va[k]+6]=[.076,0,0,0,0,0];nxt+=1
        tgt=mv[min(len(mv)-1,int(T/(N*.6)*len(mv)))];vy=np.clip((tgt-yy)/.01,-40,40);yy+=vy*.01
        for _ in range(4):
            d.qpos[jy.qposadr[0]]=(yy)*K;d.qvel[jy.dofadr[0]]=vy*K;
            d.qpos[jb.qposadr[0]]=0;d.qvel[jb.dofadr[0]]=.076;d.qvel[jr.dofadr[0]]=.076/.013;mujoco.mj_step(m,d)
        T+=.01
    X=d.xpos[ids]/K;hit=mis=out=stuck=0
    for k in range(N):
        x,y,z=X[k];y-=err+yy
        if z<-20: out+=1; print('out',np.round(X[k]),KIND[k%len(KIND)][:3])
        elif x<2: stuck+=1; print('stuck',np.round(X[k]))
        elif abs(y)>L/2: mis+=1
        elif z>Hb+3 : stuck+=1; print('high',np.round(X[k]))
        else: hit+=1
    if __import__('os').environ.get('DBG'): print(np.round(X[:12]),out,mis,stuck,hit)
    zz=max(X[k][2] for k in range(N) if abs(X[k][1]-err-yy)<L/2 and X[k][2]>-20 or k==0)
    return hit,mis,out,stuck,round(float(zz))
    
if __name__=='__main__':
    for c in(('deep',0,20,(1.2,-9,13.5,-18),(0,),100),('deep',0,20,(1.2,-9,13.5,-18),(0,),80),('deep',-15,20,(1.2,-9,13.5,-18),(0,),100)):
        P=mp.Pool(2);R=P.map(run,[(c[0],c[1],s,c[2],c[3],c[4],c[5]) for s in(1,2,3)]);P.close()
        print(c,'in bin, next bin, on bench, on rim/belt, highest z:',R,flush=True)
