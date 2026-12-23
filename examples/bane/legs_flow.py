"""Shape the bending loops and route cloth diagonals for flexion."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from frame import JOINTS
from legs_anatomy import bell, lobe, ramp
from legs_weights import field
from legs_uv import vertex_normals


def hip_grid(u, rows, top, bottom):
    """Arc the yoke rows from the flexor fold to the line below the seat.

    The front rises along the groin towards the iliac spine. The outer
    thigh is a longer arc and the rear compresses below the gluteal mass.
    The fly, rear seam and split have identical positions on both sides.
    """
    z=np.linspace(top,bottom,rows+1)[:,None]
    loop=(ramp(z,bottom,906.)*ramp(z,1040.,963.))
    crease=-16.*bell(u,.063,.23)+8.*bell(u,.403,.176)-18.*bell(u,.821,.172)
    arc=crease*bell(z,932.,68.)+8.*bell(z,1004.,36.)*np.sin(np.pi*u)
    return z+arc*loop


def knee_grid(a, rows, side, top, hem):
    # Spend rows around the lower edge of the pocket, both patella borders,
    # tendon insertion, the compressed popliteal crease and gathered ankle.
    flow=PchipInterpolator([0.,.13,.22,.31,.42,.49,.56,.68,.82,.935,1.],
                           [top,713.,653.,607.,563.,537.,498.,412.,326.,278.,hem])
    z=flow(np.linspace(0.,1.,rows+1))[:,None]
    level=JOINTS['left_lower_leg'][2]
    reach=ramp(z,top,682.)*ramp(z,320.,472.)
    angle=a+.035*np.sin(2*a)*reach+.027*np.sin(3*a)*bell(z,level,68.)*reach
    # The anterior courses curve over the raised pad. Posterior rows fan
    # away from the inner crease, following the knee flexor tendons.
    bend=(7.8*np.cos(a)+4.3*np.sin(a)+4.7*np.cos(2.*a)
          +lobe(a,np.pi,.69)*(-7.4*np.cos(3*a)+1.6*side))
    z=z+reach*bell(z,level,73.)*bend
    z+=reach*bell(z,level+79.,32.)*(16.*np.cos(a)-5.2*np.sin(2.*a))
    z+=reach*bell(z,level-97.,39.)*(-11.*np.cos(a)+4.8*np.sin(2.*a))
    return z,angle


def _flex(part):
    """A symmetric, synthetic flex under the production field, at rest pivots."""
    v=part.vertices
    weights=field(v)
    knee=np.array(JOINTS['left_lower_leg'][1:])
    hip=np.array(JOINTS['left_upper_leg'][1:])
    def turn(a):
        c,s=np.cos(np.radians(a)),np.sin(np.radians(a))
        return np.array([[c,s],[-s,c]])
    def share(name):
        if name.startswith(('hip','knee')):
            keys=(name+'_left',name+'_right')
        else:
            keys=('left_'+name,'right_'+name)
        return np.asarray(sum(weights.get(k,0.) for k in keys))[...,None]
    yz=v[:,1:]
    thigh=turn(-75.)
    d=yz-knee
    femur=(yz-hip)@thigh+hip
    posed=(yz+(share("hip_roll"))*((yz-hip)@turn(-37.5)+hip-yz)
           +share("upper_leg")*(femur-yz)
           +share("knee_roll")*(femur-yz+(d@turn(49.)-d)@thigh)
           +share("lower_leg")*(femur-yz+(d@turn(98.)-d)@thigh))
    return np.column_stack([v[:,0],posed])


def _rewire(part):
    """Choose each quad's diagonal against its worst angle, rest and flexed.

    Adjacent triangles belong to one original quad. Remain inside the same
    UV island and keep the exact sewn rim and every vertex attribute.
    """
    faces=part.faces.reshape(-1,2,3).copy()
    reverse=(faces[:,0,0]==faces[:,1,2])&(faces[:,0,1]==faces[:,1,1])
    faces[reverse]=faces[reverse,:,::-1]
    a,b,c=faces[:,0].T
    d=faces[:,1,2]
    if not (np.all(c==faces[:,1,0]) and np.all(b==faces[:,1,1])):
        raise ValueError('Unexpected unpaired cut in '+part.key)
    other=np.stack([a,b,d,a,d,c],axis=1).reshape(-1,2,3)
    z=part.vertices[:,2]
    selected=(z[a]>318.)&(z[a]<1023.)
    plain=np.zeros(len(a))
    turned=np.zeros(len(a))
    def quality(tri):
        e=tri[:,:,1]-tri[:,:,0]
        g=tri[:,:,2]-tri[:,:,0]
        area=np.linalg.norm(np.cross(e,g),axis=2)
        perimeter=((e*e+g*g+(e-g)**2).sum(axis=2))
        return np.max(perimeter/np.maximum(area,1.e-8),axis=1)
    for xyz in (part.vertices,_flex(part)):
        plain[selected]=np.maximum(plain[selected],quality(xyz[faces[selected]]))
        turned[selected]=np.maximum(turned[selected],quality(xyz[other[selected]]))
    choose=turned<.96*plain
    if part.uv is not None:
        def orientation(index):
            u,v,w=part.uv[index].transpose(2,0,1,3)
            ab,ac=v-u,w-u
            return ab[:,:,0]*ac[:,:,1]-ab[:,:,1]*ac[:,:,0]
        uv=orientation(faces)
        alt=orientation(other)
        choose&=((uv*alt>0.)&(np.abs(alt)>1.e-10)).all(1)
    faces[choose]=other[choose]
    faces[reverse]=faces[reverse,:,::-1]
    part.faces=faces.reshape(-1,3)
    if part.normals is not None:
        vertices,weld=np.unique(part.vertices,axis=0,return_inverse=True)
        part.normals=vertex_normals(vertices,weld[part.faces])[weld]


def redirect(parts):
    for p in parts:
        if p.key in ('legs_left','legs_right','legs_shorts','legs_trousers') or p.key.startswith(
                ('legs_knee_canvas_','legs_knee_frame_','legs_knee_ribs_','legs_cargo_')):
            _rewire(p)
    return parts
