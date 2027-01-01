import mujoco,numpy as np,math,random,sys,multiprocessing as mp
from shapely.geometry import MultiPoint
K=1e-3
KIND=[(8,2,9.6,4.8),(4,2,9.6,2.3),(4,2,9.6,2.3),(2,2,9.6,1.2),(2,2,9.6,1.2),(3,2,9.6,1.8),(4,1,9.6,1.6),(2,1,9.6,.8),(1,1,9.6,.45),(6,2,3.2,2.2),(4,2,3.2,1.5),(2,2,3.2,.6),(4,1,3.2,.8),(2,1,3.2,.4),(6,1,3.2,1.2),(8,2,3.2,2.8),(1,1,3.2,.2),(2,1,9.6,.8),(6,1,3.2,1.2),(3,2,3.2,1.1)]
D=dict(mu=.4,mub=.6,hg=26,inc=0,v1=18,v2=76,on=.3,off=1.2,pol='beam',N=80,rise=60,bz=73,cam=290,hx0=-340,hx1=-190,flap=None,quiet=1.2,W=76,lvl=None,hopH=110,s1=1,s2=(-6,120),sh=22,lat=.2,x2=8,zone=(10,85),rails=(),taper=None,rounds=0,brake=0,view=(165,335))
# world: belt1 end at x=0; hopper x -400..-250; chute x 4..52; belt2 from x=8
def box(c,s,extra=''): return '<geom type="box" pos="%g %g %g" size="%g %g %g" %s/>'%(c[0]*K,c[1]*K,c[2]*K,s[0]*K/2,s[1]*K/2,s[2]*K/2,extra)
def build(p,seed):
    A=[];W=[];h=p['W']/2;z1=p['bz']+p['rise'];z2=p['bz']
    def mesh(n,pts): A.append('<mesh name="%s" vertex="%s"/>'%(n,' '.join('%g %g %g'%(a*K,b*K,c*K) for a,b,c in pts))); return '<geom type="mesh" mesh="%s"/>'%n
    inc=math.radians(p['inc']); 
    # belt-1 things live in a frame at the discharge end, tilted up by inc
    F='<body name="f1" pos="0 0 %g" euler="0 %g 0">'%(z1*K,-p['inc']) if 0 else '<body name="f1" pos="0 0 %g" euler="0 %g 0">'%(z1*K,-p['inc'])
    # local x negative = upstream, z up normal to belt
    L=[]
    hx0,hx1=p['hx0'],p['hx1']
    for s in (1,-1):
        L.append(box(((hx0+hx1)/2,s*(h+1.5),21),(hx1-hx0+28,3,40)))
        if p['s1']: L.append(box((hx1/2+7,s*(h+1.5),1+p['sh']/2),(-hx1-14,3,p['sh'])))
        L.append(box((-245,s*45,-13.5),(490,10,27)))
        L.append(mesh('hs%d'%s,[(hx0-14,s*h,40),(hx1+14,s*h,40),(hx0-14,s*(h+3),40),(hx1+14,s*(h+3),40),(hx0-14,s*(h+45),40+p['hopH']),(hx1+14,s*(h+45),40+p['hopH']),(hx0-14,s*(h+48),40+p['hopH']),(hx1+14,s*(h+48),40+p['hopH'])]))
        L.append(box(((hx0+hx1)/2,s*(h+46.5),40+p['hopH']+80),(178,3,160)))
    L.append(box((hx0-1.5,0,130+0),(3,180,258))); 
    g=p['hg']; L.append(box((hx1+1.5,0,g+130),(3,180,260)))
    if p['lvl']: L.append(box((hx1+90,0,p['lvl']+20),(3,2*h,40)))
    F+=''.join(L)
    F+='<body name="b1"><joint name="b1" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'+box((-245,0,-13.5),(490-0,80,27),'friction="%g 0.002 0.0001" priority="1" contype="2" conaffinity="2"'%p['mub'])[:-2]+'/>'+'</body></body>'
    for s in (1,-1):
        W.append(box((p['x2']+245,s*45,z2-17.5),(490,10,27)))
        if p['taper']:
            a0,a1,a2,in_=p['taper'];W.append(mesh('tp%d'%s,[(a,s*b,c) for a,b in((a0,h+1),(a1,h-in_),(a2,h-in_),(a2,h+1)) for c in(z2+1,z2+96)]))
        for g0,g1,gh in p['rails']: W.append(box(((g0+g1)/2,s*(h+1.5),z2+1+gh/2),(g1-g0,3,gh)))
        if p['s2']:
            q0,q1=p['s2'];hh=p['sh']
            W.append(box(((q0+q1)/2,s*(h+1.5),z2+1+hh/2),(q1-q0,3,hh)))
            if p.get('s2hi'): g0,g1,gh=p['s2hi'];W.append(box(((g0+g1)/2,s*(h+1.5),z2+1+gh/2),(g1-g0,3,gh)))
    B2='<body name="b2"><joint name="b2" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'+box((p['x2']+245,0,z2-13.5),(490,80,27),'friction="%g 0.002 0.0001" priority="1" contype="2" conaffinity="2"'%p['mub'])+'</body>'
    rnd=random.Random(seed);B='';kinds=[]
    c,s_=math.cos(inc),math.sin(inc)
    for k in range(p['N']):
        nx,ny,H,g_=KIND[k%len(KIND)];kinds.append((nx,ny,H));X,Y=8*nx-.2,8*ny-.2
        lx=(hx0+hx1)/2+((k%3)-1)*48+rnd.uniform(-4,4);ly=((k//3%3)-1)*40+rnd.uniform(-4,4);lz=70+k//9*22
        x=lx*c-lz*s_;z=z1+lx*s_+lz*c
        if p['rounds'] and k%p['rounds']==0:
            R_,H=[(7.9,9.4),(8.9,13.8),(4,9.4),(15,13.8)][(k//p['rounds'])%4];kinds[-1]=(R_/4,R_/4,H)
            B+='<body name="p%d" pos="%g %g %g" euler="%g %g %g"><freejoint/><geom contype="3" conaffinity="3" type="cylinder" size="%g %g" mass="%g"/></body>'%(k,x*K,ly*K,z*K,rnd.uniform(0,360),rnd.uniform(-60,60),rnd.uniform(0,360),R_*K,H*K/2,g_*1e-3);continue
        B+='<body name="p%d" pos="%g %g %g" euler="%g %g %g"><freejoint/><geom rgba="%g %g %g 1" contype="3" conaffinity="3" type="box" size="%g %g %g" mass="%g"/><geom contype="3" conaffinity="3" type="box" pos="0 0 %g" size="%g %g %g" mass="1e-6"/></body>'%(k,x*K,ly*K,z*K,rnd.uniform(0,360),rnd.uniform(-60,60),rnd.uniform(0,360),rnd.random(),rnd.random(),rnd.random(),X*K/2,Y*K/2,H*K/2,g_*1e-3,(H/2+.8)*K,max(X-3,4.8)*K/2,max(Y-3,4.8)*K/2,.0009)
    X='''<mujoco><compiler angle="degree"/><option timestep="0.003333" integrator="implicitfast" cone="elliptic" iterations="20" impratio="3"/><size memory="300M"/>
<default><geom friction="%g 0.002 0.0001" solref="0.007 1" condim="4"/><mesh inertia="convex"/></default><visual><global offwidth="1100" offheight="500"/></visual><asset>%s</asset><worldbody><light pos="0 -1 2" dir="0 .4 -1"/>%s%s%s%s</worldbody></mujoco>'''%(p['mu'],''.join(A),F,''.join(W),B2,B)
    # euler sign: +inc means the discharge end is high: upstream local -x goes down
    return mujoco.MjModel.from_xml_string(X),kinds
def run(a):
    kw,seed,secs=a;p=dict(D);p.update(kw);m,kinds=build(p,seed);d=mujoco.MjData(m);rnd=random.Random(seed+7);N=p['N']
    bid=[mujoco.mj_name2id(m,1,'p%d'%k) for k in range(N)];qa=[m.jnt_qposadr[m.body_jntadr[b]] for b in bid];va=[m.jnt_dofadr[m.body_jntadr[b]] for b in bid]
    j1,j2=[mujoco.mj_name2id(m,3,n) for n in('b1','b2')];q1,q2,w1,w2=m.jnt_qposadr[j1],m.jnt_qposadr[j2],m.jnt_dofadr[j1],m.jnt_dofadr[j2]
    z1=p['bz']+p['rise'];inc=math.radians(p['inc']);c,s_=math.cos(inc),math.sin(inc)
    half=[np.array([[sx*(8*n-.2)/2,sy*(8*y-.2)/2,sz*H/2] for sx in(1,-1) for sy in(1,-1) for sz in(1,-1)]) for n,y,H in kinds]
    def poly(k): return MultiPoint((d.xpos[bid[k]]/K+half[k]@d.xmat[bid[k]].reshape(3,3).T)[:,:2]).convex_hull
    T=0;dt=.01;settle=2.5;seen=[False]*N;drop=[False]*N;ev=[];v1=0;last=-9;lost=0;tries=0;stall=0;ld=0;maxstall=0;stl=[];ontm=0
    hist=[];where=[];stk={};started=False;t0=0;prev=[-1e3]*N;lastany=0;rev=0;clump=[];nh=[];go=True;ent={};turned=0;passed=0;over=0;part=0
    while T<secs+settle:
        t=T-settle
        X=d.xpos[bid]/K
        if t>0:
            for k in range(N):
                if not drop[k] and X[k,0]>14 and X[k,2]<z1+40: drop[k]=True;ld+=1
                if not seen[k] and X[k,0]>p['cam'] and X[k,2]>p['bz']-5:
                    seen[k]=True;A=poly(k);r=1e9
                    for q in range(N):
                        if q!=k and abs(X[q,0]-X[k,0])<75 and X[q,2]>40 and X[q,2]<p['bz']+60: r=min(r,A.distance(poly(q)) if not A.intersects(poly(q)) else (-1 if A.intersection(poly(q)).area>12 else 0))
                    cov=max([A.intersection(poly(q)).area/A.area for q in range(N) if q!=k and abs(X[q,0]-X[k,0])<75 and X[k,2]<X[q,2]<p['bz']+60] or [0])
                    ev.append((t,k,r,X[k,2],cov))
                if X[k,2]<p['bz']-25 or X[k,0]>520:
                    if X[k,0]<p['x2']+472 : lost+=1; where.append((round(X[k,0]),round(X[k,1]),kinds[k]))
                    if not seen[k] and X[k,0]>p['cam']: pass
                    lx=(p['hx0']+p['hx1'])/2+rnd.uniform(-50,50);lz=p.get('refz',215)+rnd.uniform(0,40)
                    d.qpos[qa[k]:qa[k]+3]=[(lx*c-lz*s_)*K,rnd.uniform(-.05,.05),(z1+lx*s_+lz*c)*K];Q=np.array([rnd.gauss(0,1) for _ in range(4)]);d.qpos[qa[k]+3:qa[k]+7]=Q/np.linalg.norm(Q);d.qvel[va[k]:va[k]+6]=0;seen[k]=drop[k]=False
            if any(p['zone'][0]<X[k,0]<p['zone'][1] and p['bz']-5<X[k,2]<z1-2 for k in range(N)): last=t
            hist.append(last)
            for k in range(N):
                x_=X[k,0]
                if p['cam']-85<x_<p['cam']-75 and k not in ent and X[k,2]>p['bz']-5: ent[k]=(d.xmat[bid[k]].reshape(3,3).copy(),X[k,1],t,x_)
                elif k in ent and x_>p['cam']+85:
                    a=ent.pop(k);passed+=1;c_=(np.trace(a[0].T@d.xmat[bid[k]].reshape(3,3))-1)/2
                    if np.degrees(np.arccos(np.clip(c_,-1,1)))>4 or abs(X[k,1]-a[1])>2: turned+=1
                    q_=np.array(poly(k).exterior.coords)[:,1]; over+=(abs(q_).max()>40)
                elif k in ent and (x_<p['cam']-90 or X[k,2]<p['bz']-25): ent.pop(k)
            for k in range(N):
                if 20<X[k,0]<p['x2']+462 and X[k,2]>p['bz']-5:
                    o=stk.get(k)
                    if o is None or abs(X[k,0]-o[1])>3: stk[k]=(t,X[k,0])
                    elif t-o[0]>4: lost+=1000; stk.pop(k); d.qpos[qa[k]]=600*K; d.qpos[qa[k]+1]=9*K*(k%7)
                else: stk.pop(k,None)
            if p['pol']=='open': want=p['v1'] if (t%(p['on']+p['off']))<p['on'] else 0
            elif p['pol']=='timer':
                # a fixed pulse, skipped while the picture already holds too many bricks
                ph=t%(p['on']+p['off']); nv=sum(p['view'][0]<X[k,0]<p['view'][1] and X[k,2]>p['bz']-5 for k in range(N)); nh.append(nv)
                if ph<dt: go=nh[max(0,len(nh)-1-int(p['lat']/dt))]<p['brake'] if p['brake'] else True
                want=p['v1'] if go and ph<p['on'] else 0
            elif p['pol']=='beam':
                L_=hist[max(0,len(hist)-1-int(p['lat']/dt))]; want=p['v1'] if t-L_>p['quiet'] else 0
            if not started: want=30; started=any(drop); t0=t if started else t
            ontm+=want>0
        else: want=0
        v1+=np.clip(want-v1,-400*dt,400*dt)
        for _ in range(3):
            d.qpos[q1]=0;d.qpos[q2]=0;d.qvel[w1]=v1*K;d.qvel[w2]=p['v2']*K;mujoco.mj_step(m,d)
        T+=dt
        if np.isnan(d.qpos).any() or abs(d.xpos).max()>50: print('blew');break
        if p.get('snap') and abs(t-p['snap'])<dt/2: 
            r=mujoco.Renderer(m,500,1100);cam=mujoco.MjvCamera();cam.lookat[:]=[p.get('lx',0),0,.14];cam.distance=.62;cam.azimuth=65;cam.elevation=-50;r.update_scene(d,cam)
            from PIL import Image;Image.fromarray(r.render()).save('snap.png')
    base=t0+8;ev=[(e[0]-base,)+e[1:] for e in ev if e[0]>base];secs=max(1,secs-base);
    ts=[e[0] for e in ev];g=np.diff(ts) if len(ts)>1 else [0]
    ov=sum(e[2]<0 for e in ev);tc=sum(0<=e[2]<2 for e in ev)
    return dict(passed=passed,turned=turned,over=over,where=where,rate=len(ev)*60/secs,n=len(ev),ov=ov,hid=sum(e[4]>.3 for e in ev),hid2=sum(e[4]>.6 for e in ev),touch=tc,long=max(list(g)+[secs-ts[-1] if ts else secs]),p30=[sum(a_<=q<a_+30 for q in ts) for a_ in range(0,int(secs),30)],lost=lost,on=ontm*dt/secs,kinds=[kinds[e[1]] for e in ev])
def sweep(cfgs,seeds,secs):
    P=mp.Pool(2);J=[(c,s,secs) for c in cfgs for s in seeds];it=P.imap(run,J,chunksize=1)
    for c in cfgs:
        q=[next(it) for _ in seeds];n=max(1,sum(r['n'] for r in q))
        print(c,'| rate',[round(r['rate']) for r in q],'overlap %.0f%% hidden>30%% %.1f%% >60%% %.1f%% touch %.0f%%'%(100*sum(r['ov'] for r in q)/n,100*sum(r['hid'] for r in q)/n,100*sum(r['hid2'] for r in q)/n,100*sum(r['touch'] for r in q)/n),'longest',[round(float(r['long']),1) for r in q],'lost',[r['lost'] for r in q],'on %.2f'%(sum(r['on'] for r in q)/len(q)),'moved in view %d, over edge %d, of %d'%tuple(sum(r[z] for r in q) for z in('turned','over','passed')),[r['where'] for r in q],'2x8: %d'%sum(sum(k[0]==8 for k in r['kinds']) for r in q),flush=True)
