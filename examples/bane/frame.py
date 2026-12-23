"""Shared rest frame. Authoring grid in millimetres, Greenware boundary in metres.

Ground at (0,0,0) between the ankles. +Z up. -Y forward. +X is the
character's anatomical LEFT. x=+ denotes the unbraced arm.
Seam samples are open edge rings. Join them once. Do not cap a shared edge.
"""
import numpy as np

REVISION = 4
SIDES = {"left": 1, "right": -1}
DETAIL = ("study", "game", "master", "mid", "far")
JOINTS = {
    "hips": (0,-51,986), "spine": (0,-37,1116),
    "chest": (0,-19,1285), "upper_chest": (0,-15,1432),
    "neck": (0,-27,1564), "head": (0,-49,1688),
}
for side, s in SIDES.items():
    for item, p in {
        "shoulder": (54,-24,1514), "upper_arm": (239,-34,1448),
        "lower_arm": (461,-42,1452), "hand": (721,-62,1448),
        "upper_leg": (105,-55,969), "lower_leg": (157,-54,553),
        "foot": (183,0,113), "toes": (205,-157,55),
        "eye": (34,-154,1758),
    }.items():
        JOINTS[side+"_"+item] = (s*p[0], p[1], p[2])

# Interpolable common cross sections. End owners must leave the shared
# positions identical. Both can sample a few mm away for a C1 match.
def seam(name, detail="game", side=1, offset=0.0):
    """N distinct points, no duplicate last point. Offset is +Z or outward |X| in mm."""
    size = {"waist":(96,80,160,48,32), "neck":(80,64,128,44,32),
            "wrist":(48,40,80,28,20)}[name][DETAIL.index(detail)]
    a=np.arange(size)*(2*np.pi/size)
    sn, cs = np.sin(a), np.cos(a)
    d = offset
    if name == "wrist":
        return np.stack((0*a+side*(698+d), -58-.17*d-(39-.05*d)*cs,
                         1448-.02*d-(31-.025*d)*sn),-1)
    if name == "neck":
        return np.stack(((80-.12*d)*sn, -42-.20*d-(76-.08*d)*cs, 0*a+1604+d),-1)
    return np.stack(((163-.10*d)*sn, -56+.025*d-(127-.025*d)*cs, 0*a+1100+d),-1)

# Same crop across revisions. Key is anatomical camera position.
CAMERA = {"target_mm": (0,-66,952), "height_mm": 2048, "distance_mm": 4100,
          "axis": {"front": (0,-1,0),"back":(0,1,0),"left":(1,0,0),"right":(-1,0,0),
                   "front_left":(.72,-1,0),"front_right":(-.72,-1,0),
                   "rear_left":(.8,1,0),"rear_right":(-.8,1,0),
                   "high":(.5,-1,.65),"low":(-.55,-1,-.42)}}
SOCKETS = {"crown": ("head",(0,-70,1881)), "mask":("head",(0,-183,1732)),
           "harness":("upper_chest",(0,-222,1392)), "buckle":("hips",(0,-220,1143)),
           "left_palm":("left_hand",(786,-70,1426)), "right_palm":("right_hand",(-786,-70,1426))}
