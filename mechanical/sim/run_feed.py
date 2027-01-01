from feed_model import sweep
if __name__=='__main__':
    B=dict(rise=78,x2=-60,s2=None,rails=((2,147,95),),taper=(70,140,147,4),sh=30,cam=270,zone=(185,225),quiet=.4)
    M=dict(mu=.5,mub=.7)
    sweep([dict(B),dict(B,**M),dict(B,pol='timer',on=.3,off=.8),dict(B,pol='timer',on=.3,off=.8,**M),dict(B,rounds=6)],[1,2,3,4],120)
