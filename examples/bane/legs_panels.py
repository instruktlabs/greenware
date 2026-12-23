"""Applied pieces of the cargo trousers, in the shell's fabric coordinates."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from frame import SIDES
from legs_anatomy import bell, ramp
from legs_fabric import PI, SPLIT, _rise, _stack, leg
from legs_stitches import stitch
from legs_tools import Pieces, grid, leather, perimeter, pipe, rounded


def _on_leg(a, z, sign):
    base = leg(a, z, sign)
    turn = (.131*bell(z,529,214)+.024)*ramp(z,SPLIT,720)
    bearing = a+turn+(PI*.5-a)/3*ramp(z, 763, 961)
    return base, _stack(np.sin(bearing), -np.cos(bearing), 0.)


def _on_hip(u, z, sign):
    return _rise(u,z,sign), _stack(np.sin(PI*u), -np.cos(PI*u), 0.)


def _fit_to_cut(p, base, normal, width=1.):
    """Carry a sewn edge to the final triangles, leaving its tension tangent."""
    from greenware.retopology import project_surface
    if p.shell is None:
        return base
    active=np.broadcast_to(width,base.shape[:-1])>0
    mirror=np.array([p.sign,1.,1.])
    rest=base[active]*mirror
    cloth=p.shell
    # Restrict to the current panel's contact patch. Other layers, the
    # lining, rear and opposing leg are never candidate attachment points.
    lo=rest.min(0)-17.
    hi=rest.max(0)+17.
    near=np.all((cloth.vertices>=lo)&(cloth.vertices<=hi),axis=1)
    patch=cloth.faces[np.any(near[cloth.faces],axis=1)]
    hits=project_surface(cloth.vertices*.001,patch,rest*.001,max_distance=.014)
    delta=hits.positions*1000.*mirror-base[active]
    distance=np.sum(delta*normal[active],axis=1)
    corrected=base.copy()
    corrected[active]+=normal[active]*distance[:,None]
    return base+(corrected-base)*np.asarray(width)[...,None]


def _layer(p, triad, base, normal, out, inner, *, lined=False):
    q = base + normal*np.asarray(out)[..., None]
    under = base + normal*np.asarray(inner)[..., None]
    p.add(*triad, leather(q, under, lined=lined))
    return q


def _edge(p, grid_points, width, material='pocket', *, closed=True, fine=False, distant=False):
    count = p.n(5,5,6,5 if material=='trousers' else 4,4 if distant else 0) if not fine else p.n(5,0,5,0,0)
    if not count:
        return
    curve = perimeter(grid_points) if closed else grid_points
    if closed:
        traced = np.vstack([curve,curve[0]])
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(traced,axis=0),axis=1))]
        steps = max(8, min(len(curve), int(arc[-1]/(width*2.))))
        knots = np.linspace(0., arc[-1], steps, endpoint=False)
        curve = np.column_stack([np.interp(knots,arc,axis) for axis in traced.T])
        curve = gaussian_filter1d(curve, .72, axis=0, mode='wrap')
    name = {'pocket':'piping','knee':'pad_binding','trousers':'seams','lining':'welt'}[material]
    p.add(name, 'knee_pads' if material == 'knee' else 'pockets', material,
          pipe(curve, width, count, closed=closed))


def _knee(p):
    """The flexible canvas cradle, padded surround and channelled rubber insert."""
    s = p.sign
    u, v = grid(p.n(35,22,59,14,10),p.n(55,28,88,18,10))
    a = .094+u*(.90+.22*v-.06*v*v)*(1.-.079*(2*v-1)**6)
    top = 656.-31.*u**2+4.*u*s
    bottom = 376.+16.*u**2+6.*u-1.5*s
    z = top+(bottom-top)*v
    base, norm = _on_leg(a,z,s)
    top_crease=.112+.048*u-.021*u*u+.013*s
    out = (2.75+1.45*(1-u**4)*np.sin(v*PI)+.6*bell(v,.14,.08)
           +3.4*bell(v,top_crease,.031)*bell(u,-.34,.49)
           +2.6*bell(v,.858-.09*u,.041)*bell(u,.48,.39)
           +.86*bell(np.abs(u),.925,.052)+.64*bell(v,.978,.014))
    piece = _layer(p, ('knee_canvas','knee_pads','pocket'),base,norm,out,.25)
    _edge(p, piece, .98, 'trousers')
    stitch(p,piece)

    for raised in (False,True):
        u,v = grid(p.n(43,28,69,18,10) if raised else p.n(25,16,43,10,8),
                   p.n(30,17,50,12,8))
        v = v*2.-1.
        # Taper the top and round the four corners independently.
        a = .115+u*(.652+.094*v)*(1.-.165*v**6)*(.79 if raised else 1.)
        z = 547.-72.*v*(1.-.075*u**6)*(.796 if raised else 1.)+2.*u
        base,norm = _on_leg(a,z,s)
        if raised:
            channels = (.5+.5*np.cos(PI*6.*u))**3
            cover = (1.-v**8)*(1.-u**10)
            q = 12.4 + cover*(6.8-3.7*channels+1.25*(1.-v*v))
            piece = _layer(p,('knee_ribs','knee_pads','knee'),base,norm,q,8.95)
            _edge(p,piece, .94,'knee')
        else:
            q = 5.6+5.*(1.-u**8)*(1.-v**8)
            piece = _layer(p,('knee_frame','knee_pads','rubber'),base,norm,q,3.2)
            _edge(p,piece,1.1,'knee',distant=True)


def _cargo(p):
    """Pleated box pocket below a double-turned flap, skewed by gravity."""
    s = p.sign
    u,v = grid(p.n(46,31,69,17,14),p.n(41,24,64,14,10))
    a = 1.17+1.165*u+.039*v+.014*s+(.032*v**5-.018*v)*np.sin(u*2.)
    # The side gusset gathers as the centre pleat opens. Keep the top
    # corners fixed beneath the flap. The two bags carry different loads.
    a += (.036*bell(v,.63+.09*s,.14)-.019*bell(v,.48,.18))*bell(u,-1.,.35)
    bottom=(675.+9.*u**2+3.*s*u+4.8*bell(u,-.72,.19)
            -5.4*bell(u,-.29+.11*s,.28)+3.1*bell(u,.64,.24))
    z = (886.+14.*np.sin(a)-3.5*s)*(1.-v)+bottom*v
    base,norm = _on_leg(a,z,s)
    # The opening is compressed under the flap before the box pleats
    # unfold. A full-depth top edge used to pierce the lining on his right.
    gusset = (1.-u**8)*(1.-v**9)*(1.-.79*(1.-v)**7)
    pleat = (.552-.044*v+.017*s+.013*np.sin(v*9.)
             +.037*bell(v,.7-.13*s,.14)-.021*bell(v,.87,.06))
    folded = (10.4*bell(u,-pleat,.059)-6.25*bell(u,-pleat+.098,.048)
              + 8.7*bell(u,.65-.082*v,.056)-5.6*bell(u,.73-.067*v,.044))
    crush = (7.1*bell(u,-.18+.42*v+s*.04,.098)*bell(v,.78,.15)
             - 3.6*bell(u,-.04+.4*v,.098)*bell(v,.65,.21)
             + 6.8*bell(v,.81-.31*u+.041*s,.046)*bell(u,.28,.33)
             + 5.6*bell(v,.79+.16*u,.044)*bell(u,-.71,.24)
             - 3.8*bell(u,-.43+.28*v,.078)*bell(v,.36,.19)
             + 5.9*bell(v,.59+.40*(u+.76)+.022*s,.047)*bell(u,-.78,.17)
             - 2.8*bell(v,.65+.38*(u+.76)+.022*s,.056)*bell(u,-.78,.15)
             - 2.7*bell(u,.056+.3*v,.092)*bell(v,.39,.18))
    q = 3.8+gusset*(7.7+2.6*v+folded+crush)
    # The corners pull down against an opening held by its top seam. One
    # pleat slopes off to the side, the other lies nearly vertical.
    q+=gusset*ramp(v,.25,.52)*(
        3.9*bell(u,-.56+.11*v,.052)-2.2*bell(u,-.45+.087*v,.069)
        +5.4*bell(v,.46+.48*(u+.62)+.035*s,.053)*bell(u,-.69,.22)
        +4.1*bell(v,.57-.56*(u-.39)-.045*s,.052)*bell(u,.42,.21)
        +5.7*bell(v,.85+.07*s-.58*(u+.15),.052)*bell(u,-.12,.28))
    # Lower tension fans out from the bar tack into the wide box pleat.
    # A pinch has a convex lip and a less pronounced return on one side.
    def pull(line, anchor, span, width, amount):
        peak=bell(v,line,width)-.72*bell(v,line+1.28*width,width*.86)
        return peak*amount*bell(u,anchor,span)
    creasing=(pull(.54+.41*(u+.78)-.054*s,-.82,.18,.047,6.9)
              +pull(.73-.48*(u+.75)+.03*s,-.79,.22,.038,6.4)
              +pull(.82+.41*(u+.46)+.053*s,-.47,.23,.048,4.8)
              +pull(.53+.31*(u+.24)-.051*s,-.31,.25,.041,5.3)
              +pull(.69-.24*u-.07*s,.11,.32,.046,4.1)
              +pull(.73-.35*(u-.73)-.035*s,.78,.16,.045,5.5)
              +pull(.41+.22*u+.04*s,.29,.27,.051,4.2))
    q+=gusset*ramp(v,.32,.51)*creasing
    q+=1.4*bell(v,.973,.026)-.81*bell(v,.924,.023)
    q+=ramp(v,.32,.52)*bell(u,-.942,.046)*(1.7+1.3*np.sin(v*24.+s))
    q=np.maximum(2.8,q)
    piece = _layer(p, ('cargo','pockets','pocket'), base,norm,q,.25)
    _edge(p,piece,.97,'trousers',distant=True)
    stitch(p,piece)
    if p.i != 4:
        end=p.n(2,1,3,1,1)
        _edge(p,piece[end:-end,round(.229*(piece.shape[1]-1))],.73,'trousers',closed=False)
        _edge(p,piece[end:-end,round(.81*(piece.shape[1]-1))],.66,'trousers',closed=False)

    # Sew the turned flap with taller rows. Too many courses on its
    # compressed corners fold through the lining under byte skinning.
    u,v=grid(p.n(54,38,78,17,14),p.n(19,14,25,7,5))
    a=1.13+(1.287-.083*v)*u+.008*s
    a+=(.043*ramp(v,.56,1.)+.019*bell(v,.41,.21))*bell(u,-1.,.174)
    top=909.+10.*np.sin(a)+11.*np.sin(a*.61)+1.4*s
    top+=3.4*bell(u,-.65,.13)-3.8*bell(u,.1*s,.23)
    tip=840.+14.*np.sin(a)+16.*np.abs(u)**6+5.5*u*s
    tip+=(4.4*bell(u,-.29-.07*s,.17)-4.2*bell(u,-.84+.04*s,.13)
          -3.3*bell(u,.23,.36)+2.6*bell(u,.54,.10))
    z=top+(tip-top)*v
    base,norm=_on_leg(a,z,s)
    base=_fit_to_cut(p,base,norm,ramp(v,.48,.04))
    out=3.6+17.6*ramp(v,0.,.42)+2.8*bell(u,.31+.27*v,.17)
    out+=(2.7*bell(u,-.59,.16)+2.3*bell(v,.12,.095)-1.15*bell(v,.74,.084))*ramp(v,0.,.2)
    out+=2.55*bell(u,-.83+.28*v,.091)*bell(v,.44,.25)
    out+=1.37*bell(v,.927,.055)
    out+=1.65*bell(v,.88-.18*u,.058)*bell(u,-.34,.27)
    out+=2.9*bell(u,-.74-.19*v,.078)*bell(v,.66,.21)
    out+=1.82*bell(v,.28+.17*u,.068)*bell(u,-.48,.34)
    out-=5.2*u**6*v+2.1*bell(u,-.83,.10)*v
    # A turned hem is shorter on its inside. Leave a narrow channel for
    # the thread and a little extra material between stitches and fold.
    out+=(2.55*bell(v,.977,.047)-1.34*bell(v,.867,.047)
          +1.25*bell(v,.101,.052)-1.35*bell(v,.183,.054))
    out+=(4.6*bell(u,-.65-.15*v+.05*s,.075)*bell(v,.73,.33)
          -2.75*bell(u,-.73-.14*v+.05*s,.059)*bell(v,.65,.31)
          +3.3*bell(u,-.45+.27*v,.122)*bell(v,.49,.33)
          +3.1*bell(v,.54-.34*(u+.74)+.09*s,.083)*bell(u,-.68,.24)
          +2.6*bell(v,.64+.38*u-.06*s,.078)*bell(u,.23,.31)
          +2.3*bell(v,.45-.33*u,.079)*bell(u,.81,.14))
    out+=.94*bell(v,.875,.092)*np.sin(31.*u+5.*v+.73*s)
    out+=1.5*bell(u,-.955,.042)-.93*bell(u,-.899,.037)
    # The flap is cut with extra ease over the bag. The attachment row
    # gathers against the shell, the two turned corners curl away from it.
    out+=(5.8*bell(u,-.79+.12*v+.032*s,.069)*bell(v,.59,.27)
          +6.5*bell(u,-.31-.19*v-.065*s,.073)*bell(v,.48,.29)
          +4.4*bell(u,-.081-.15*v,.083)*bell(v,.67,.31)
          +4.2*bell(u,.09+.13*v+.04*s,.084)*bell(v,.38,.27)
          +3.5*bell(u,.61-.21*v+.027*s,.086)*bell(v,.55,.29)
          +4.3*bell(v,.56-.21*u+.057*s,.104)*bell(u,-.53,.35)
          +3.7*bell(v,.28+.41*u-.047*s,.084)*bell(u,.55,.36)
          +2.6*bell(u,.87-.12*v,.109)*bell(v,.83,.17))
    hinge=p.n(4.,4.45,3.68,5.65,6.8)
    out=hinge+ramp(v,0.,.175)*(out-hinge)
    piece=_layer(p, ('cargo_flap','pockets','pocket'),base,norm,out,out-3.25,lined=True)
    _edge(p,piece,.84,'trousers')
    stitch(p,piece,flap=True)
    # Doubled web tab emerging immediately below the front flap.
    row=round(.773*(piece.shape[0]-1))
    inside=piece[row]-3.25*norm[row]
    edge_a=a[row]
    u,v=grid(p.n(9,6,14,5,4),p.n(11,7,16,5,4))
    a=.786+.079*u+.014*s-.006*v
    z=861.+1.3*s+1.7*u-32.*v+1.75*v**7*u**6
    base,norm=_on_leg(a,z,s)
    q=17.5+1.5*ramp(v,0.,.6)+1.95*bell(v,.88,.12)+.56*u*u
    seam=np.column_stack([np.interp(a[0],edge_a,xyz) for xyz in inside.T])
    base+=(1.-v)[...,None]*(seam-base[0]-norm[0]*q[0,:,None])
    base-=(.12+4.6*bell(v,.39,.21))[...,None]*norm
    _layer(p,('cargo_tab','pockets','lining'),base,norm,q,q-2.7,lined=True)


def _rise_pieces(p):
    s=p.sign
    # Side-entry hand pocket above the cargo box.
    u,v=grid(p.n(24,16,43,10,6),p.n(12,7,18,5,3))
    a=.363+u*.123
    z=1032.-24.*(1.-np.exp(-3.*(u+1.)))-6.*u-7.*v+1.5*s
    base,norm=_on_hip(a,z,s)
    piece=_layer(p, ('hip_welts','pockets','pocket'),base,norm,2.+1.9*np.sin(PI*v),.16)
    _edge(p,piece[0],.84,'trousers',closed=False)
    # A narrow, dark inset under its bound welt.
    a=.242+u*(.093-.005*v)
    z=947.+9.*u+1.25*s-15.*v+1.85*bell(u,.37*s,.35)-1.27*u**4
    base,norm=_on_hip(a,z,s)
    base=_fit_to_cut(p,base,norm)
    q=1.42+1.35*bell(v,.16,.21)+.83*bell(v,.83,.19)+.38*bell(u,-.73,.15)
    piece=_layer(p, ('small_welts','pockets','trousers'),base,norm,q,.14)
    _edge(p,piece,.75,'trousers')
    # Top-stitched rear yoke and the pentagonal rear pocket flaps.
    u,v=grid(p.n(29,15,48,10,7),p.n(13,7,23,5,4))
    a=.765+(.115-.015*v)*u
    z=(1011.+4.*u)*(1.-v)+(960.+11.*u*u+2.8*u*s)*v
    base,norm=_on_hip(a,z,s)
    q=3.2+3.8*v+1.6*bell(v,.15,.09)+1.8*bell(u,.4*s,.17)*v
    piece=_layer(p, ('rear_flap','pockets','pocket'),base,norm,q,q-2.65,lined=True)
    _edge(p,piece,.93,'trousers')
    stitch(p,piece,redirected=False)
    if p.i<4:
        a=np.linspace(.496,1.,p.n(41,24,65,15,10))
        base,norm=_on_hip(a,1014.+8.*np.sin((a-.51)*PI),s)
        _edge(p,base+norm,.81,'trousers',closed=False)
        # Seat panel turns into the rear inseam.
        z=np.linspace(938,701,p.n(53,28,84,18,10))
        a=PI*1.25-.86*np.sin(PI*ramp(z,940,598))
        base,norm=_on_leg(a,z,s)
        _edge(p,base+1.35*norm,.93,'trousers',closed=False)
        for lo,hi in [(1018,928),(669,268)]:
            z=np.linspace(lo,hi,int(p.n(147,74,243,49,29)*(lo-hi)/750)+1)
            a=PI*.5+.04*np.sin(z*.023)
            base,norm=_on_leg(a,z,s)
            _edge(p,base+1.15*norm,.96,'trousers',closed=False)
    if s>0:
        u,v=grid(p.n(12,9,16,6,4),p.n(35,23,53,12,7))
        # A narrow lapped opening lies flush on the left and broadens
        # into a curved J seam. Let the fold pull across the lower teeth.
        a=.0265*(1.-.081*v**5)*(u+1.)
        a+=(.0037*bell(v,.53,.18)-.0022*bell(v,.73,.19))*(1.-.43*u)
        z=1036.-v*(163.-22.*(u*.5+.5)**2.15)
        base,norm=_on_hip(a,z,s)
        base=_fit_to_cut(p,base,norm)
        q=(.38+1.8*bell(u,-.83,.26)+.47*bell(u,.79,.13)
           +.98*bell(v,.51-.056*u,.062)*bell(u,-.42,.54)
           +.88*bell(v,.69+.131*u,.055)*bell(u,.53,.34))
        q*=.68+.32*ramp(v,1.,.84)
        piece=_layer(p, ('fly','pockets','trousers'),base,norm,q,-.13)
        _edge(p,piece[:,0],.65,'trousers',closed=False,distant=True)
        _edge(p,piece[:,-1],.35,'pocket',closed=False,distant=True)
        stitch(p,piece,redirected=False)


def _waist(p):
    """Utility belt underneath the harness. The ring hangs on his right."""
    s = p.sign
    x,y = grid(p.n(73,43,112,27,17),p.n(8,5,13,4,3))
    u=.064+.936*(x+1.)*.5
    z=1053.-21.*y+1.35*np.sin(2.*PI*u)
    base,norm=_on_hip(u,z,s)
    q=4.4+.65*np.sin(PI*y)
    band=_layer(p, ('waist_web','belt_loops','lining'),base,norm,q,1.22)
    _edge(p,band[0],.61,'pocket',closed=False,distant=True)
    # End the narrow lower piping one stitch short of the cast clasp.
    # The front tab passes under the corner during the running stride.
    _edge(p,band[-1,1:],.61,'pocket',closed=False,fine=True)
    # Capture the webbing underneath wide, doubled trouser loops.
    x,y=grid(p.n(7,5,11,4,3),p.n(11,7,16,5,4))
    for centre in (.172,.50,.764,.975):
        angle=centre+(.023-.003*np.sin(PI*y))*x+.005*(y-.5)*s
        z=1056.-35.*y+1.05*np.sin(2.*PI*angle)
        base,norm=_on_hip(angle,z,s)
        q=3.5+4.5*ramp(y,0.,.20)*ramp(y,1.,.69)+1.2*np.sin(PI*y)
        loop=_layer(p,('waist_loops','belt_loops','pocket'),base,norm,q,q-2.7,lined=True)
        _edge(p,loop,.54,'trousers',fine=True)
    if s<0:
        # Short keeper, then a flat-sided D. Its top is captive in the loop.
        a=.297+.019*x+.005*y
        z=1055.-32.*y
        base,norm=_on_hip(a,z,s)
        q=8.5+3.4*y
        _layer(p,('ring_tab','belt_loops','lining'),base,norm,q,q-3.9,lined=True)
        theta=np.linspace(0.,PI,p.n(20,12,31,9,7))
        lateral=np.r_[14., 15.*np.cos(theta), -14.]
        z=np.r_[1028., 1019.-15.*np.sin(theta),1028.]
        centre,normal=_on_hip(.301,1027.,s)
        axis=np.array([-normal[1],normal[0],0.])
        xy=centre+10.3*normal+lateral[:,None]*axis-(z-1027.)[:,None]*normal*.31
        xy[:,2]=z-1.7*lateral/15.
        p.add('ring','belt_loops','metal',pipe(xy,2.35,p.n(9,7,12,5,4),True))
    else:
        # Dark rectangular buckle and keeper tongue seen beneath the upper rig.
        corners=rounded(70.,25.,4.5,p.n(5,4,8,3,2))
        bx,bz=corners.T
        clasp=_stack(bx,-205.1+.0021*bx**2,1042.+bz)
        sides=p.n(8,6,12,5,4)
        p.add('waist_clasp','belt_loops','blacksteel',pipe(clasp,3.1,sides,True))
        pin=_stack([-6.,-2.,0.,4.],[-205.,-204.,-205.,-209.],[1054.,1048.,1038.,1029.])
        p.add('waist_pin','belt_loops','blacksteel',pipe(pin,2.3,sides))


def panels(detail,shell=None):
    parts=[]
    for sign in SIDES.values():
        p=Pieces(detail, sign)
        p.shell=shell
        _knee(p)
        _cargo(p)
        _rise_pieces(p)
        _waist(p)
        parts.extend(p.parts())
    return parts
