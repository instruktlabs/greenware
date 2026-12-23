"""Laminated waist support, dual leather courses, webbing tails and a cast two-eye clasp."""
import numpy as np
from vest_tools import (Cloth,PI,profile,ellipse,sweep,xyz,lift,g,unit,curve,ease,shape)
from vest_cast import mount,press,slider,clasp,stitch,hem

def waist(a,z,lift_mm=0.,normal=False):
    a,z=np.broadcast_arrays(np.asarray(a),np.asarray(z))
    sn,cs=np.sin(a),np.cos(a)
    rho=(np.abs(sn)**2.4+np.abs(cs)**2.4)**(-1/2.4)
    r=183.-1.8*g(z,1136.,55.)
    d=144.-2.1*g(z,1130.,42.)
    s=sn*rho
    c=cs*rho
    x=r*s
    y=-56.-d*c
    n=unit(xyz(np.sign(s)*np.abs(s)**1.4/r,-np.sign(c)*np.abs(c)**1.4/d,0.))
    dy=.7*np.sin(3.*a)*g(z,1143.,43.)
    dz=3.2*(1.-cs)*.5-1.1*np.sin(a*4.)+.82*np.sin(a*3.)*g(z,1092.,36.)
    p=xyz(x,y+dy,z+dz)+n*lift(lift_mm)
    return (p,n) if normal else p

def ring(b,z,w,d,h,start,end,num,rad=2.,cut=None):
    angle=np.linspace(start,end,num,endpoint=cut is not None)
    p,n=waist(angle,z,h,True)
    sweep(b,p,profile(w,d,rad,b.step(2,1,3,1,1)),n,loop=cut is None)
    return p,n

def belts(detail):
    backing=Cloth(detail,'belt_support','corset','hide')
    outer=Cloth(detail,'belt_courses','belt','leather')
    main=Cloth(detail,'belt_straps','cinches','leather')
    loops=Cloth(detail,'belt_keepers','waist_loops','leather')
    web=Cloth(detail,'belt_webbing','waist_web','webbing')
    fittings=Cloth(detail,'belt_links','clasps','metal')
    caps=Cloth(detail,'belt_studs','belt_fasteners','steel')
    cord=Cloth(detail,'belt_piping','belt_edge','hide')
    thread=Cloth(detail,'belt_thread','sewing','thread')
    k=backing.step
    kloop=k(96,70,156,44,26)
    ring(backing,1120.5,121.,8.,-1.,0.,2*PI,kloop,3.)
    # A second wound course rises toward the back. Leather lines each
    # hem. The stitch rows pass through both layers to prevent peeling.
    for j,z in enumerate((1149.,1092.)):
        ring(outer,z,54.,8.,6.,.252,2*PI-.252,kloop,3.,cut=True)
        if detail!='far':
            for delta in (-21.,21.):
                path,n=waist(np.linspace(.267,2*PI-.267,kloop),z+delta,10.15,True)
                hem(cord,path,n,.86)
                stitch(thread,path+n*.1,n,.5,6.4)
        # Narrower band over each backing. A pair of open rear loops holds
        # the two tails. Sliders sit on opposite sides on the two courses.
        a=np.linspace(.415,2*PI-.415,kloop+1)
        t=np.minimum(a,2*PI-a)
        relief=12.30+.2*g(t,.96,.17)+.57*g(t,2.48,.12)
        path,n=waist(a,z,relief,True)
        sweep(web,path,profile(30.,4.,1.7,k(2,1,3,1,1)),n)
        if detail not in ('mid','far'):
            for dz in (-12,12):
                stitch(thread,*waist(a,z+dz,relief+2.15,True),.46,5.3)
        for s in (1,-1):
            # Front strap return into cast D. A flat tab with a folded edge
            # wraps over the webbing. The lower tab dives into sewn links.
            u=np.linspace(0.,1.,k(18,10,31,8,6))
            aa=((.267+.384*u) if j==0 else (.196+.453*u))*s
            zz=z+(0. if j==0 else 10*g(u,.0,.55))-1.3*u
            rise=17.55+(7.8 if j==0 else 1.55)*g(u,-.053,.302)-.6*ease((u-.75)/.35)
            p,n=waist(aa,zz,rise,True)
            width=(39.5-2.1*u if j==0 else 36.-3.8*u)
            edge=profile(40.,5.8,2.27,k(3,2,4,1,1))
            sizes=xyz(width/40.,np.ones_like(u))
            if j==0:
                # The curved return inclines with the long axis of the bar.
                # Use a constant vertical guide so that the edge of the
                # web does not twist sideways during the 180 degree bend.
                angles=np.linspace(PI/2,-PI/2,k(17,11,25,8,5))
                turn=xyz(s*(39.1-7.1*np.cos(angles)),-217.+7.1*np.sin(angles),z)
                tail=xyz(s*np.array([61.,54.,48.,44.]),[-203.6,-205.2,-208.2,-209.55],z)
                run=np.vstack([tail,turn,[s*45.,-222.97,z],p])
                extra=np.tile([.986,.85],(len(run)-len(p),1))
                sweep(main,run,edge[None,:,:]*np.vstack([extra,sizes])[:,None,:],[0.,0.,1.],roll=PI/2)
            else:
                sweep(main,p,edge[None,:,:]*sizes[:,None,:],n)
            if j==0:
                for delta in (-9.7,9.7):
                    at,nn=waist(s*.384,z+delta,22.66,True)
                    press(caps,mount(at,nn),4.35,2.25)
            else:
                for delta in (-9.,9.):
                    at,nn=waist(s*.352,z+delta+7.,20.26,True)
                    press(caps,mount(at,nn),4.12,2.42)
            if detail not in ('far','mid'):
                for dz in (-15.5,15.5):
                    q,nn=waist(aa,zz+dz,rise+2.9,True)
                    stitch(thread,q,nn,.41,4.9)
            # Angled keeper at the terminus of each reinforcement patch.
            u=np.linspace(-1.,1.,k(11,7,17,5,4))
            a=s*(.642+.073*u)
            keep=23.2-13.55*abs(u)**7
            loc,nn=waist(a,z+26*u,keep,True)
            sweep(loops,loc,profile(12.,4.7,1.7,k(2,1,3,1,1)),nn)
        if detail!='far':
            loc,nn=waist(PI+(.451 if j==0 else -.316),z,15.5,True)
            slider(fittings,mount(loc,nn),18.,36.,4.,3.,False)
            for s in (1,-1):
                a=s*(2.92 if j==0 else 2.79)
                u=np.linspace(-1.,1.,8)
                p,n=waist(a,z+23.*u,16.8-6.7*abs(u)**6,True)
                sweep(loops,p,profile(14.,4.,1.73,k(2,1,3,1,1)),n)
    for s in (1,-1):
        # Keepers across the entire back, continued between the courses.
        u=np.linspace(-1.,1.,k(16,9,22,6,4))
        p,n=waist(s*(2.41-.017*np.sin(PI*u)),1120+53*u,17.3-8.*u**10-1.5*g(u,0,.16),True)
        sweep(loops,p,profile(16.,4.4,1.8,k(2,1,3,1,1)),n)
        for a in (1.15,-1.52):
            if s<0: continue
            u=np.linspace(-1.,1.,k(8,6,15,4,3))
            loc,nn=waist(a,1092.+22.*u,16.7-7.*u**6,True)
            sweep(loops,loc,profile(13.,3.8,1.6,k(2,1,3,1,1)),nn)

    clasp(fittings,mount((0.,-217.,1149.),(0.,-1.,0.)))
    # Two horizontal cloth rolls over the lower meeting.
    for z in (1075.,1092.):
        p=xyz(np.linspace(-38.,38.,k(10,6,14,4,3)),-218.,z)
        sweep(web,p,profile(16.,14.,6.7,k(3,2,5,1,1)),[0.,-1.,0.])
        if detail!='far':
            q=xyz(0.,-218.,z)
            sweep(cord,np.stack((q-[1.,0.,0.],q+[1.,0.,0.])),profile(16.6,14.6,6.9,2),[0.,-1.,0.])
    return [piece.part() for piece in (backing,outer,web,main,loops,cord,thread,fittings,caps) if piece.count]
