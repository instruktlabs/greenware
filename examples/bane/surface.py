"""Geometry delivered to the Greenware mesh author. Local positions are mm in frame.py."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Part:
    key: str                  # unique stable snake_case
    group: str                # repeatable anatomical or wearable group
    material: str             # shared swatch
    vertices: np.ndarray      # N x 3 world XYZ, mm
    faces: np.ndarray         # M x 3, outward CCW
    uv: np.ndarray | None = None       # vertex UV0 in texture coordinates
    normals: np.ndarray | None = None  # optional Nx3 unit vectors
    colors: np.ndarray | None = None   # optional Nx3 linear multipliers 0..1
    bind: str | None = None            # rigid owner, None for bending parts
    weights: dict | None = None        # optional bone -> N floating influence array
    two_sided: bool = False

# Reference colors in sRGB. Roughness and metalness are linear.
SWATCH = {
 "skin":("#c48b72",.51,0), "scalp":("#aa7a68",.56,0), "nail":("#dca79a",.36,0),
 "brow":("#48362e",.81,0), "lash":("#34231c",.68,0), "sclera":("#dccbc0",.23,0),
 "iris":("#60513a",.29,0), "pupil":("#100c0b",.19,0), "tear":("#ba7370",.31,0),
 "mouth":("#743d35",.51,0), "lining":("#252427",.81,0), "compression":("#444242",.74,0),
 "trousers":("#353334",.82,0), "pocket":("#393735",.84,0), "knee":("#28272a",.69,0),
 "boot":("#352e29",.56,0), "sole":("#211f1d",.85,0), "lace":("#2b2826",.81,0),
 "bracer":("#553329",.5,0), "leather":("#513d31",.55,0), "hide":("#3c2a22",.57,0),
 "vest":("#746b51",.78,0), "binding":("#473d2f",.73,0), "webbing":("#746047",.79,0),
 "thread":("#86765b",.78,0), "red":("#84362c",.74,0),
 "rubber":("#201f1d",.62,0), "enamel":("#333d42",.47,.24), "crown":("#27343f",.53,.17),
 "metal":("#858079",.44,.88), "steel":("#595957",.4,.84), "blacksteel":("#353333",.47,.73),
 "brass":("#877360",.45,.77), "dark":("#161413",.77,0),
}
