from feed_model import sweep
if __name__=='__main__':
    B=dict(rise=78,x2=-60,s2=(82,258),zone=(5,60),quiet=.4,sh=30)
    for gh in (95,60,130): sweep([dict(B,s2hi=(2,80,gh))],[1,2,3,4],120)
    sweep([dict(B,s2hi=(2,80,95),mu=.5,mub=.7)],[1,2,3,4],120)
