"""Canvas embroidery in physical millimetres. Procedural height, dye and surface response.
U follows a cut across a piece of tape. V passes down the roll. Normals are glTF +Y.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from hands_leather import _byte, _smooth as s, _detail

TAU = 2*np.pi


def g(x, w):
    return np.exp(-(x/w)**2)


def nearest(x, y, ring, limit=16):
    """Continuous distance and running length, including corners on the closed seam."""
    p=np.asarray(ring.coords, dtype=np.float32)
    seg=np.diff(p,axis=0)
    lengths=np.linalg.norm(seg,axis=-1)
    offsets=np.cumsum(np.r_[0.,lengths])
    # Restrict each edge to its support, plus the one-texel derivative footprint.
    dist=np.full(x.shape, limit*limit, dtype=np.float32)
    arc=np.zeros_like(dist)
    for i,(u,v) in enumerate(p[:-1]):
        a,b=seg[i]
        box=np.s_[np.searchsorted(y[:,0],v+min(b,0)-limit):np.searchsorted(y[:,0],v+max(b,0)+limit),
                  np.searchsorted(x[0],u+min(a,0)-limit):np.searchsorted(x[0],u+max(a,0)+limit)]
        dx,dy=x[box]-u,y[box]-v
        t=np.clip((dx*a+dy*b)/(lengths[i]**2),0,1)
        dd=(dx-a*t)**2+(dy-b*t)**2
        use=dd<dist[box]
        np.minimum(dist[box],dd,out=dist[box])
        arc[box][use]=offsets[i]+lengths[i]*t[use]
    return np.sqrt(dist),arc,offsets[-1]


class ClothMap:
    def __init__(self, shape, density, seed, origin=(0.,0.), repeat=0):
        h,w=shape
        self.spacing=1./density
        y,x=np.indices((h,w),dtype=np.float32)
        self.x=x=(x+.5)*self.spacing+origin[0]
        self.y=y=(y+.5)*self.spacing+origin[1]
        self.period=repeat
        self.rng=np.random.default_rng(seed)
        self.seam=np.zeros_like(x)
        self.stem=np.zeros_like(x)
        self.holes=np.zeros_like(x)
        self.trough=np.zeros_like(x)
        self.rub=np.zeros_like(x)
        self.grit=np.zeros_like(x)
        self.fray=np.zeros_like(x)
        self.height=np.zeros_like(x)
        self.eta=self.field(7,18)
        self.tooth=self.field(.7,.68)
        self.fuzz=self.field(1.1,4.2)
        self.tarnish=.56*self.field(25,28)+.36*self.eta+.19*self.field(2.5,2.7)+.1*self.tooth

    def field(self, dx,dy):
        h,w=self.x.shape
        rows=max(2,round(h*self.spacing/dy))
        cols=max(2,round(w*self.spacing/dx))
        values=self.rng.standard_normal((rows,cols),dtype=np.float32)
        return map_coordinates(values,[(self.y-self.y[0,0])*(rows/(h*self.spacing)),
                    (self.x-self.x[0,0])*(cols/(w*self.spacing))], order=3,mode='grid-wrap')

    def sew(self, d, along, pitch=4.8, radius=.45, phase=0., gate=1.):
        """The raised middle of the thread tapers into a pair of needle dimples."""
        space=self.spacing
        phase=(along+.082*self.fuzz+.061*self.eta)/pitch+phase
        f=phase-np.floor(phase)-.5
        axial=np.abs(f)*pitch
        r=radius*(1.+.06*self.eta+.04*self.tooth)
        d=np.abs(d+.045*self.eta+.037*self.fuzz)
        end=np.maximum(0.,axial-.281*pitch)
        rad=np.sqrt(d*d+1.5*end*end)
        mask=s(.5+(r-rad)/(.09+space))*gate
        yarn=g(rad,.87*r)*gate
        holes=g(d,.54)*g(axial-.435*pitch,.46)*gate
        # Slight waviness of waxed two-ply thread. Contact puckers the cloth
        # on a longer scale than the twisted yarn, across the needle row.
        twist=.5+.5*np.sin((d*.95+along)*TAU/1.16)
        self.seam=np.maximum(self.seam,mask*(.963+.037*twist))
        self.stem=np.maximum(self.stem,yarn*(.94+.06*twist))
        self.holes=np.maximum(self.holes,holes)
        self.trough=np.maximum(self.trough,g(d,1.12)*gate*(.82+.11*self.eta+.12*np.cos(TAU*phase)))

    def line(self, a, b, pitch=4.65, radius=.48):
        u,v=a
        dx,dy=b[0]-u,b[1]-v
        length=np.hypot(dx,dy)
        along=((self.x-u)*dx+(self.y-v)*dy)/length
        d=((self.x-u)*dy-(self.y-v)*dx)/length
        self.sew(d,along,length/max(1,round(length/pitch)),radius,
                 gate=s(along/.4)*s((length-along)/.4))

    def patch(self, hull):
        # Offset the actual cut. This follows the recessed valley behind the piping.
        stitch=hull.buffer(-4.9,quad_segs=8)
        if stitch.geom_type!='Polygon' or stitch.is_empty: raise ValueError('Broken seam')
        d,t,total=nearest(self.x,self.y,stitch.exterior)
        self.sew(d,t,total/round(total/4.82),.50)
        edge,run,_=nearest(self.x,self.y,hull.exterior)
        age=s(.52+.52*self.tarnish+.2*np.cos(.14*run)+.08*self.tooth)
        self.rub=g(edge-2.,3.28)*(.21+.69*age)
        self.height+=.12*g(edge-2.2,1.85)-.085*g(edge-5.,1.5)
        self.grit=g(edge,.99)*.6+.21*g(edge-6.,2.0)*s(.6+.5*self.eta)
        self.fray=g(edge-1.8,1.86)*s(-.32+.71*self.tooth+.5*self.fuzz+.26*self.eta)
        # The open centre picks up a few shallow flex cracks in the weathered wax.
        self.scars=g(self.field(23,32)+.066*self.field(3,3)+.017*self.tooth,.051)*s(.18+.64*self.eta)
        self.height-=.052*self.scars

    def strap(self, width, start, end, *, close=False, cross=False, inset=2.75, pitch=4.74):
        x,y=self.x,self.y
        edge=np.minimum(x-start,end-x)
        track=inset+.11*self.eta+.055*self.fuzz
        fade=1.
        if close:fade=s((y-1.86)/1.34)*s((width-y-1.75)/1.4)
        h=self.period or width
        pitch=h/round(h/pitch)
        self.sew(edge-track,y,pitch,.46,phase=.12*(x>(start+end)*.5),gate=fade)
        if close:
            for y0 in (3.4,width-3.4):
                self.line((start+inset,y0),(end-inset,y0),4.17)
            edge=np.minimum(edge,np.minimum(y,width-y))
        if cross:
            low,high=width-35.,width-4.1
            a,b=start+inset+.47,end-inset-.47
            self.line((a,low),(b,low))
            self.line((a,low),(b,high),4.18,.51)
            self.line((b,low),(a,high),4.18,.51)
        age=s(.50+.36*self.tarnish+.19*self.eta+.17*self.fuzz)
        self.rub=g(edge-.42,1.83)*(.3+.68*age)
        self.height+=.107*g(edge-.41,.86)-.06*g(edge-inset,1.1)
        self.fray=g(edge-.38,1.27)*s(.1+.42*self.eta+.53*self.fuzz+.48*self.tooth)
        self.grit=g(edge-inset-.7,2.25)*s(.21-.4*self.fuzz)

    def finish(self, kind):
        x,y=self.x,self.y
        flake=self.tarnish
        if kind in ('web','roll'):
            # Bundled warp threads and heavy crosswise weft. A coarse binder
            # alternates over two ribs. Use an integer repeat down the roll.
            period=self.period or 128.
            dx=x+.045*self.eta+.042*self.fuzz
            dy=y+.10*self.eta+.061*self.fuzz
            rib=np.cos(TAU*dy*(round(period/2.32)/period))
            warp=np.sin(TAU*dx/1.17)
            diag=np.cos(TAU*(dx/2.34+dy*(round(period/4.64)/period)))
            weft=.067*rib+.019*warp+.029*diag+.014*self.tooth
            self.height+=weft+.018*self.fuzz
            dye=8.9*rib+3.9*warp+2.4*diag+2.5*self.fuzz+2.9*self.tooth+7.2*flake
            base=(116,98,74) if kind=='web' else (85,69,51)
            rough=.704+.044*self.fuzz+.067*self.tooth
        else:
            # Supple waxed canvas. Transverse yarns are slightly irregular, the
            # interlaced crowns flatten on polished sections. No directional light.
            dx=x+.077*self.eta+.043*self.fuzz
            dy=y+.068*self.field(8,3)+.062*self.tooth
            ca=np.cos(TAU*dx/1.53)
            cb=np.cos(TAU*dy/1.34)
            inter=np.sin(np.pi*dx/1.53)*np.sin(np.pi*dy/1.34)
            abraded=s(.29+.8*flake+.21*self.tooth)
            wax=s(.52+.43*self.field(41,33)+.27*self.eta-.29*abraded)
            scratches=getattr(self,'scars',0.)
            polished=(.5+.46*wax)
            self.height+=(.016*ca+.025*cb+.048*inter)*(1.-.5*polished)+.031*flake+.019*self.tooth
            dye=2.74*ca+3.23*cb+5.7*inter+3.52*self.tooth+8.6*flake+16.7*abraded-10.7*wax+20*scratches
            rough=.68+.09*abraded-.246*wax+.042*self.tooth+.053*flake
            base=(115,106,85) if kind=='duck' else (124,108,83)
        # Raised yarn, compressed ditch and needle holes share a single height field.
        h=self.height*(1.-.65*self.seam)+.36*self.stem-.144*self.trough-.22*self.holes+.058*self.fray
        n,ao=_detail(h,self.spacing)
        alpha=self.seam[...,None]
        stripe=np.array([1.,.954,.84],np.float32)
        fabric=np.asarray(base,np.float32)+(dye+32*self.rub+28*self.fray-11*self.grit-24*self.trough-31*self.holes)[...,None]*stripe
        thread=np.asarray([174,151,115] if kind!='roll' else [145,119,88],np.float32)+(7.6*flake+7.2*self.tooth)[...,None]*stripe
        rgb=_byte(fabric*(1.-alpha)+thread*alpha)
        roughness=rough+.132*self.rub+.05*self.grit
        roughness=(1.-self.seam)*roughness+self.seam*(.58+.039*self.fuzz)
        orm=_byte(255.*np.stack([ao,np.clip(roughness,.29,.97),np.zeros_like(ao)],-1))
        return rgb,n,orm

