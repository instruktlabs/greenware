"""Upper body study. Sleeve openings share their vertices with the chest grid.

Axes and loops are defined in frame.py. All sculpture is in world millimetres.
No scanned or stock geometry. A single skin patch runs from the waist to the
neck and both wrists. The two arms have independent radial musculature.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from frame import DETAIL, seam
from surface import Part

PI = np.pi

def g(t,c,w):
    return np.exp(-((t-c)/w)**2)

def ease(t):
    t=np.clip(t,0.,1.)
    return t*t*(3-2*t)

def hermite(rows,x):
    grid=np.array(rows,dtype=np.float64)
    return PchipInterpolator(grid[:,0],grid[:,1:],axis=0)(x)

def ring_zip(a,b):
    """Connect two parallel cyclic sections, with edge steps at equal angular phases."""
    m,n=len(a),len(b)
    i=j=0
    faces=[]
    while i<m or j<n:
        if (i+1)*n <= (j+1)*m:
            faces.append((a[i%m], a[(i+1)%m], b[j%n]))
            i+=1
        else:
            faces.append((a[i%m], b[(j+1)%n], b[j%n]))
            j+=1
    return faces

def tone(x,y,z):
    """Sternum, upper abdominal wall, rib margin, scapulae and flank."""
    side=np.tanh(x/50.)
    a=np.abs(x)
    front=ease((-y-40)/85)
    back=ease((y+28)/80)
    # Long planes of the pecs. The lower border rolls up toward each axilla.
    line=1343 + .00058*(a-56)**2 + side*1.8
    pec=(11.0*g(a,89,78)*g(z,line+45,68)+4*g(a,103,56)*g(z,line+22,28))
    pec*=ease(a/32)*ease((z-line+13)/39)
    pec-=3.2*g(a,91,69)*g(z,line,14)
    pec-=4.9*g(x,1.8,16)*g(z,1399,55)
    pec+=2.0*g(a,99,11)*g(z,line+31,8)
    # Clavicles make a long shallow S running out to the acromion.
    clav=1498+31*np.sin(np.minimum(a,192)*PI/295)+.10*a-2*side
    pec+=8.0*g(z,clav,8.4)*ease(a/23)*ease((203-a)/58)
    pec-=3.6*g(z,clav-15,13)*g(a,94,62)
    pec-=4.8*g(x,0,20)*g(z,1518,17)
    pec-=7.7*g(a,163-.34*(z-1461),10)*g(z,1479,58)
    pec+=8.2*g(a,179-.41*(z-1461),31)*g(z,1479,50)
    pec+=4.3*g(z,1386+.44*(a-145),16)*g(a,157,50)
    pec-=5.2*g(z,1369+.46*(a-145),8)*g(a,152,46)
    pec-=2.8*g(z,1473+.24*(a-117),20)*g(a,103,57)
    pec+=3.7*g(z,1434+.19*(a-95),24)*g(a,115,65)
    # Shallow paired rectus bellies separated by the midline and intersections.
    abswall=11.5*(g(x,-46.,39.)+g(x,46.,39.))*g(z,1246+side*4,118)-3.5*g(x,0,13)*g(z,1223,88)
    for k,h in enumerate((1179,1240,1296)):
        abswall-=3.3*g(z,h+.11*a+side*(5-k*3),12.5)*g(a,39,46)
    abswall+=6.2*g(a,106+.27*(z-1240),31.)*g(z,1235,85.)
    abswall-=4.0*g(z,1140,8)*g(x,0,6)
    abswall-=3.5*g(a,76,9)*g(z,1227,62)
    # Spinal furrow broadens at the lumbar return. Scapular slopes, not separate lumps.
    dorsal=8.8*g(a,31+.05*(z-1190),32)*g(z,1213,182)
    dorsal-=9.*g(x,0,17)*g(z,1330,208)
    dorsal+=14.5*g(a,115,62)*g(z,1390+side*6,88)
    dorsal+=6.3*g(a,83+.63*(z-1430),32)*g(z,1430,92)
    dorsal-=6.2*g(a,92-.28*(z-1390),11)*g(z,1386+side*6,43)
    dorsal+=4.1*g(a,156-.39*(z-1334),37)*g(z,1290,77)
    dorsal-=5.1*g(z,1439+.59*(a-85)+side*3,12)*g(a,134,52)
    dorsal-=4.3*g(a,64+.67*(z-1380),12)*g(z,1381,60)
    dorsal+=5.1*g(a,68-.27*(z-1388),29)*g(z,1452,55)
    dorsal+=2.8*g(z,1294+.92*(a-111),18)*g(a,140,57)
    d=ease((z-1100)/67)*ease((1604-z)/14)
    y=y+d*(back*dorsal-front*(pec+abswall))
    flank=2.8*g(z,1248+.68*(a-149),23)-3*g(z,1170,31)
    flank+=sum(2.5*g(z,h-.68*(a-159),13) for h in (1306,1276,1247))*front
    x=x+d*side*flank*ease((a-99)/53)
    return x,y,z

# Absolute X, anterior Y, posterior Y, underside Z, top Z. The deltoid
# originates on the chest. The forearm section flattens at the wrist.
ARM=(
    (118,-149,85,1370,1579),(164,-152,77,1391,1588),
    (194,-147,72,1400,1585),(216,-134,68,1410,1582),
    (236,-123,65,1417,1577),(253,-112,64,1414,1571),
    (273,-98,63,1407,1559),(293,-86,63,1400,1548),
    (316,-78,61,1399,1536),(344,-76,58,1398,1520),
    (371,-74,55,1399,1515),(398,-72,51,1398,1511),
    (421,-69,46,1398,1508),(438,-69,42,1397,1507),
    (455,-69,37,1394,1508),(469,-72,37,1391,1510),
    (496,-77,35,1387,1511),(519,-84,33,1387,1511),
    (548,-88,23,1388,1506),(588,-91,6,1396,1498),
    (631,-92,-4,1406,1489),(668,-94,-13,1415,1483),
    (690,-96.04,-17.24,1416.96,1479.36),(698,-97,-19,1417,1479),
    (713,-98.8,-22.3,1417.075,1478.325),
)


_ARM_PROFILE=PchipInterpolator(np.array(ARM)[:,0],np.array(ARM)[:,1:],axis=0)


def _vein_path(knot):
    """Each knot gives |X| mm, front-to-under angle, side variation and height mm."""
    v=np.asarray(knot)
    return PchipInterpolator(v[:,0],v[:,1:],axis=0,extrapolate=False)


_ARM_VEINS=(
    # Cephalic course along the upper border of the biceps, across the
    # radial side of the elbow and down the forearm. It dives below the
    # surface above the elbow and resurfaces below it.
    (4.05,_vein_path([
        (242,-.15,.017,0.),(267,-.25,-.05,.36),(289,-.41,-.07,.85),
        (310,-.46,-.02,1.16),(322,-.515,.015,1.39),(342,-.55,.027,1.64),
        (361,-.49,-.007,1.41),(371,-.5,-.045,1.51),(389,-.414,-.025,1.32),
        (404,-.372,.014,.91),(416,-.291,.048,.55),(435,-.305,.12,.76),
        (451,-.329,.072,.48),(465,-.472,.033,.65),(483,-.522,-.058,1.05),
        (499,-.571,-.056,1.28),(517,-.532,-.033,1.46),(535,-.544,-.055,1.24),
        (551,-.472,-.014,1.15),(571,-.444,.047,.89),(589,-.37,.052,1.16),
        (605,-.351,.015,1.36),(624,-.295,-.09,1.1),(636,-.303,-.07,.91),
        (653,-.228,-.05,.86),(669,-.21,-.065,.52),(687,-.08,-.015,0.)])),
    # Accessory branch fans over the outside of the deltoid.
    (2.9,_vein_path([
        (272,-1.05,.09,0.),(292,-.91,.08,.42),(303,-.775,.033,.73),
        (314,-.704,.068,.68),(330,-.55,.055,.54),(342,-.55,.027,0.)])),
    (2.65,_vein_path([
        (332,-.541,.014,0.),(350,-.573,.006,.64),(375,-.704,-.013,.73),
        (392,-.756,-.062,.48),(413,-.918,-.033,.18),(418,-.97,-.006,0.)])),
    # The median cubital connection crosses the flexion crease obliquely.
    (3.55,_vein_path([
        (406,.64,-.025,0.),(421,.542,.033,.42),(431,.374,.061,.91),
        (448,.159,.055,.84),(454,.06,.047,.58),(471,-.13,.043,1.01),
        (488,-.372,-.017,.86),(503,-.573,-.048,.42),(514,-.54,-.023,0.)])),
    (3.5,_vein_path([
        (450,.108,.048,0.),(465,.152,.054,.77),(478,.214,.029,1.06),
        (492,.239,.07,.83),(513,.31,.096,.65),(531,.403,.061,.95),
        (544,.5,.018,1.14),(561,.547,.026,.89),(582,.524,-.067,.58),
        (611,.648,-.055,.75),(638,.806,-.032,.63),(662,.84,.022,0.)])),
    # A dorsal tributary winds over the extensor mass and joins the
    # radial line below the elbow. A minor fork fades short of the wrist.
    (3.65,_vein_path([
        (481,-.535,-.046,0.),(505,-.59,-.056,.58),(517,-.72,-.072,.95),
        (543,-.97,-.054,1.19),(565,-1.052,.019,.98),(588,-1.264,.051,.83),
        (608,-1.34,.029,1.11),(622,-1.46,.071,1.16),(640,-1.58,.05,.85),
        (659,-1.67,.016,.92),(680,-1.7,.032,0.)])),
    (2.65,_vein_path([
        (548,-1.029,-.03,0.),(562,-1.12,.012,.41),(575,-1.39,.066,.72),
        (590,-1.505,.023,.51),(605,-1.85,.022,.36),(624,-1.99,.04,0.)])),
    (3.08,_vein_path([
        (463,-2.24,.013,0.),(491,-2.46,-.035,.39),(518,-2.57,-.066,.81),
        (545,-2.565,-.009,.56),(572,-2.735,.061,.82),(592,-2.749,.091,.95),
        (622,-2.93,.022,.71),(647,-3.18,.031,.49),(676,-3.24,.021,0.)])),
    (3.35,_vein_path([
        (299,.77,.029,0.),(324,.757,.008,.38),(353,.62,-.014,.52),
        (371,.663,-.051,.56),(398,.606,-.007,.65),(417,.548,.033,.71),
        (438,.574,.121,.45),(455,.673,.12,0.)])),
)


def arm_veins(vertices_mm):
    """Return relief in mm and a diffuse [0,1] mask for world bind points.

    Curves wrap around the elliptical surface. Changes in skin thickness
    affect exposure along each vein. Heights blend at junctions. The right
    side compresses under the leather and both wrists fade before the seam.
    """
    points=np.asarray(vertices_mm,float)
    rows=points.reshape(-1,3)
    height=np.zeros(len(rows))
    mask=np.zeros(len(rows))
    if len(rows)>131072:
        for start in range(0,len(rows),131072):
            part=slice(start,start+131072)
            height[part],mask[part]=arm_veins(rows[part])
        return height.reshape(points.shape[:-1]),mask.reshape(points.shape[:-1])
    ids=np.flatnonzero((abs(rows[:,0])>242.)&(rows[:,0]<687.)&(rows[:,0]>-560.)&(rows[:,2]>1330.))
    if len(ids):
        x,y,z=rows[ids].T
        s,d=np.sign(x),abs(x)
        f,b,lo,hi=_ARM_PROFILE(d).T
        dy=(b+f-2*y)/(b-f)
        dz=(lo+hi-2*z)/(hi-lo)
        phi=np.arctan2(dz,dy)
        speed=.5*np.hypot((b-f)*np.sin(phi),(hi-lo)*np.cos(phi))
        for width,path in _ARM_VEINS:
            active=(d>path.x[0])&(d<path.x[-1])
            if not active.any():continue
            row=ids[active]
            end=d[active]
            a,delta,h=path(end).T
            slope,ds,_=path(end,1).T
            sign=s[active]
            radius=speed[active]
            radial=2*radius*np.sin(.5*(phi[active]-a-sign*delta))
            across=radial/np.hypot(1.,radius*(slope+sign*ds))
            breadth=width*(.68+.29*np.minimum(1.,h))
            fall=(across/breadth)**2
            bump=h*(.76*np.exp(-fall)+.24*np.exp(-.25*fall))
            height[row]+=bump**3
            mask[row]+=(np.minimum(1.,h*.75)*np.exp(-.56*fall))**3
        pressure=np.where(s>0.,1.,.91*ease((560.-d)/34.))
        height[ids]=np.cbrt(height[ids])*pressure
        mask[ids]=np.minimum(1.,np.cbrt(mask[ids]))*pressure
    return height.reshape(points.shape[:-1]),mask.reshape(points.shape[:-1])


def _vascular(v):
    if np.all(v[...,0]<=-560.):return v
    f,b,lo,hi=np.moveaxis(_ARM_PROFILE(np.abs(v[...,0])),-1,0)
    dy=(2*v[...,1]-b-f)/(b-f)**2
    dz=(2*v[...,2]-lo-hi)/(hi-lo)**2
    relief=arm_veins(v)[0]/np.maximum(1e-9,np.hypot(dy,dz))
    v[...,1]+=relief*dy
    v[...,2]+=relief*dz
    return v


def _arm_flow(d,phi,s):
    # The main longitudinal radial line sits in the interval above the
    # front plane. Interpolate the three closest columns more densely.
    # Preserve cyclic order, seam and positions adjoining the wrist.
    source=round(-.51*len(phi)/(2.*np.pi))*2.*np.pi/len(phi)
    angle,variation,_=_ARM_VEINS[0][1](np.clip(d,242.,687.)).T
    target=angle+s*variation+.055*g(d,307,95)-.051*g(d,505,68)
    phase=(phi-source+np.pi)%(2.*np.pi)-np.pi
    narrow=phase*(1.-.68*g(phase,0.,.38))
    steer=narrow-phase+(target-source)*g(narrow,0.,.68)
    gain=ease((d-267.)/60.)*ease((688.-d)/43.)*ease((1.35-abs(phase))/.56)
    if s<0: gain*=ease((555.-d)/56.)
    return phi+gain*steer


def arm_skin(d,phi,s):
    """Sweep anterior to inferior along the pronated arm. Distances in mm."""
    f,b,lo,hi=np.moveaxis(_ARM_PROFILE(d),-1,0)
    cs,sn=np.cos(phi),np.sin(phi)
    def ridge(height,centre,reach,angle,width):
        zone=np.exp((np.cos(phi-angle)-1)/(.5*width*width))
        return height*g(d,centre,reach)*zone
    # The two bevels meet at the deltoid insertion. The anterior head
    # originates at the clavicle. The posterior one starts lower and wider.
    r=ridge(15.45,253+s*2,55,-.48-.0068*(d-259),.60)
    r+=ridge(8.25,244,65,-1.40-.0022*(d-254),.71)
    r+=ridge(10.15,254,61,-2.43+.0051*(d-252),.74)
    r+=ridge(-6.2,266,41,-.06-.0073*(d-242),.24)
    r+=ridge(-4.8,270,50,-2.98+.0065*(d-244),.28)
    r+=ridge(-4.3,311-28*cs,35,-.86,.61)
    r+=ridge(-4.6,321+32*cs,31,-2.22,.61)
    r+=ridge(2.9,296,27,-1.55,.44)
    r+=ridge(3.55,269,51,-1.08-.0031*(d-256),.38)
    r+=ridge(3.0,275,45,-2.08+.003*(d-285),.52)
    # The longer biceps head defines the high, outer sweep under the
    # deltoid. Its partner is wider and sits a little nearer the elbow.
    # Leave room at the end for the tendon and the brachialis.
    peak=344.+2.1*s
    r+=ridge(14.7,peak-4.,77.,-.33-.0032*(d-352.),.61)
    r+=ridge(11.9,peak+7.,62.,.26-.0027*(d-352.),.59)
    r+=ridge(6.3,peak+2.,54.,-.014-.003*(d-353.),.6)
    r+=ridge(4.7,peak+8.,58.,-.37+.001*(d-356.),.38)
    r+=ridge(-3.5,358.,55.,.74+.003*(d-349.),.32)
    r+=ridge(-4.3,352.,48.,-.855-.0023*(d-348.),.33)
    r+=ridge(6.9,367.,60.,-1.16+.0043*(d-374.),.41)
    r+=ridge(1.9,402.,31.,-.71+.009*(d-409.),.26)
    r+=ridge(3.1,419.,27.,-.08,.23)
    r+=ridge(-2.4,415.+11.*sn,21.,-.18,.53)
    # Shape the turning point of the two bellies high up, under the
    # posterior deltoid. Spread the tendon between them. Soften every
    # lower contribution through the same path to the tip of the elbow.
    t=ease((d-271.)/91.)
    axis=3.53-.29*t+.019*s
    lateral=axis+.238+.365*t
    long=axis-.32-.207*t
    r+=ridge(6.8,307.-s*2,69.,2.54+.26*t,.72)
    r+=ridge(12.4,309.+s,58.,long+.04,.55)
    r+=ridge(7.8,316.+s*2.,56.,long-.06,.49)
    r+=ridge(13.2,304.+s*2.,56.,lateral,.54)
    r+=ridge(9.6,317.,49.,lateral+.06,.40)
    r+=ridge(6.6,294.,37.,axis,.58)
    r+=ridge(-4.55,340.,46.,axis,.31+.16*t)
    r+=ridge(-2.39,338.,41.,lateral+.49,.32)
    # The deep medial head carries the lower silhouette of the arm.
    r+=ridge(4.2,377.,60.,2.76-.17*t,.68)
    r+=ridge(-3.2,347.,45.,2.2,.69)
    r+=ridge(4.1,370.,48.,4.32,.5)
    hoop=(phi-axis+np.pi)%(2.*np.pi)-np.pi
    arch=304.+89.*hoop**2-14.*hoop
    r+=3.7*g(d,arch-13.,22.)*g(hoop,0.,.64)
    r-=2.5*g(d,arch+15.,22.)*g(hoop,0.,.65)
    r+=2.8*g(d,351.,49.)*g(hoop,.58,.29)
    r+=ridge(.78,401.,45.,3.29,.53)
    # The olecranon sits below the outer epicondyle. Keep the medial
    # attachment broad, with smaller creases through the front and rear.
    r+=ridge(6.7,457,25,2.91,.54)
    r+=ridge(-1.5,466+11*sn,7,2.96,.39)
    r+=ridge(-4.1,458-16*sn,12,3.44,.38)
    r+=ridge(-2.0,440+10*sn,10,3.18,.39)
    r+=ridge(3.2,449,21,2.09,.45)
    r+=ridge(4.7,452,18,3.98,.37)
    r+=ridge(-6.6,452+19*sn,8.4,.03,.47)
    r+=ridge(-1.9,461+18*sn,5.,-.10,.36)
    r+=ridge(-3.8,443-15*sn,13.,-.56,.43)
    r+=ridge(.94,422,41,3.39,.58)
    r+=ridge(3.7,478,43,.25+.007*(d-491),.33)
    r+=ridge(2.4,453,36,-1.25+.007*(d-474),.48)
    r+=ridge(1.7,433,25,3.48+.003*(d-438),.38)
    r+=ridge(-1.6,447+13*sn,11,3.18,.27)
    # Brachioradialis passes diagonally over the front. Extensors turn
    # from the back of the elbow towards the knuckles. The bracer shares
    # the forearm contour, including both small prominences at the carpus.
    r+=ridge(5.7,508,62,-.79+.0046*(d-496),.46)
    r+=ridge(-3.2,505,46,-.20+.0048*(d-496),.22)
    r+=ridge(3.1,532,70,.72,.48)
    r+=ridge(3.3,511,58,3.67+.005*(d-476),.58)
    r+=ridge(-3.1,512,39,3.12+.003*(d-497),.24)
    r+=ridge(2.3,623,63,4.36-.003*(d-615),.15)
    r+=ridge(1.1,485,53,2.81,.18)
    r+=ridge(1.6,646,56,.46,.14)
    r+=ridge(1.6,666,28,1.98,.18)
    r+=ridge(3.2,679,12,3.45,.37)
    r+=ridge(1.9,685,12,-.23,.48)
    r+=ridge(4.7,489+s*4,57,-.98+.0064*(d-500),.34)
    r+=ridge(-1.9,512,53,-.5+.004*(d-501),.23)
    r+=ridge(2.6,498,44,-.34+.008*(d-511),.23)
    r+=ridge(-2.3,549,60,.26-.004*(d-578),.14)
    r+=ridge(1.6,477,28,2.02+.013*(d-498),.3)
    r+=ridge(-1.4,445,21,2.74-.015*(d-442),.15)
    # Three heads of the deltoid taper obliquely into the humerus.
    # Carry a broader arc around the triceps and expose the long biceps
    # head at the underside of the anterior cap.
    r+=ridge(6.9,264,47,-.68-.006*(d-266),.55)
    r+=ridge(4.2,279,38,-1.47,.87)
    r+=ridge(7.1,277,46,-2.24+.005*(d-271),.65)
    r+=ridge(-2.8,316.-26.*cs,28.,-1.05,.66)
    r+=ridge(-1.65,322.+20.*cs,26.,-2.24,.78)
    r+=ridge(3.2,362.,51.,-.12-.0032*(d-350.),.74)
    r+=ridge(1.5,348.,55.,.33-.0024*(d-335.),.40)
    r+=ridge(3.3,367.,56.,-1.01+.005*(d-370.),.41)
    r+=ridge(4.2,345.,61.,-1.59,.58)
    r+=ridge(3.1,327.,48.,-1.75,.71)
    r+=ridge(5.7,303.,48.,1.58,.56)
    r+=ridge(-4.5,348.,42.,2.51,.5)
    r+=ridge(3.3,393.,32.,2.37,.64)
    r+=ridge(1.8,354.,61.,1.67,.98)
    # Quiet depression over the outer elbow. Lead into the paired
    # extensor heads instead of smoothing over the whole crease.
    r+=ridge(-4.2,452.,31.,-1.53,.77)
    r+=ridge(-2.2,451.,22.,3.04,.78)
    r+=ridge(3.1,508.,43.,-.96,.46)
    r+=ridge(-3.1,303.-27.*cs,24.,-1.73,1.15)
    r+=ridge(5.4,276.,33.,-1.77+.003*(d-285.),1.05)
    r+=ridge(3.8,321.,53.,-.04,.72)
    r+=ridge(2.55,309.,42.,3.60,.7)
    r+=ridge(1.9,342.,42.,4.41,.46)
    r+=ridge(-1.4,359.,44.,4.75,.29)
    r+=ridge(-6.4,272.,50.,-1.57,.64)
    r+=ridge(-1.7,333.,52.,-1.53,.56)
    r+=ridge(4.1,279.,38.,-.56,.54)
    r+=ridge(-2.7,316.,34.,-.77,.23)
    r+=ridge(-3.1,268.,23.,-2.92,.33)
    r+=.65*s*(g(d,275,93)*np.cos(phi+.2)+g(d,530,104)*sn)
    # The tendon under the deltoid should leave a turn on the front
    # plane without cutting a notch in the silhouette of the outstretched arm.
    r+=ridge(4.6,305.,39.,-.94,.76)
    r+=ridge(2.0,376.,77.,-.58,.71)
    r+=ridge(4.8,418.,31.,-.76,.66)
    r+=ridge(3.1,375.,73.,1.40,.72)
    # Locate the groove under the tip of the cap on the front plane.
    # Its two ends fade into the arm, far from the outer contour.
    band=292.-19.*np.sin(phi+.84)+.9*s
    r+=ridge(-5.1,band,28.,-.32,.58)
    r+=ridge(4.65,353.+s*2.,56.,-.34-.0023*(d-358.),.54)
    r+=ridge(1.9,372.,42.,.10,.52)
    r+=ridge(-2.1,364.,52.,.54,.26)
    r+=ridge(2.8,383.,47.,-.84,.47)
    # Keep width high on the arm. Round out the taper where the broad
    # inner head runs into the flat tendon when the elbow is unlocked.
    r+=ridge(-3.5,301.,26.,1.65,.63)
    r+=ridge(3.25,348.,51.,1.91,.52)
    r+=ridge(-2.85,308.,33.,2.76,.57)
    r+=ridge(2.7,355.,41.,2.68,.49)
    # Spread the long head toward the back of the armpit. Carry it
    # past the medial turn and taper the flat tendon into the elbow.
    r+=ridge(-7.95,329.+11.*(sn-.4),46.,2.50,.73)
    r+=ridge(5.0,282.,46.,2.28,.56)
    r+=ridge(4.7,370.,48.,2.44,.66)
    r+=ridge(-1.6,360.,41.,1.71,.71)
    # The outer hollow and a low ridge frame the elbow. Stay broad
    # where the skin rounds the tip and stretches in flexion.
    r+=ridge(-2.9,425.+15.*sn,21.,3.30,.59)
    r+=ridge(-2.1,451.+12.*sn,19.,2.35,.37)
    r+=ridge(1.9,463.,23.,2.85,.57)
    r+=ridge(2.3,434.,27.,-.98,.43)
    r+=ridge(-2.4,447.-17.*sn,12.,-.37,.57)
    r*=ease((698.-d)/13.)
    y=(b+f)*.5-((b-f)*.5+r)*cs
    z=(hi+lo)*.5-((hi-lo)*.5+r)*sn
    y-=sn*cs*4.1*g(d,277,146)*ease((698.-d)/20.)
    z+=cs*(5.8*g(d,285,103)-3.8*g(d,513,71))*ease((698.-d)/20.)
    z+=(-1.3*g(d,583,44)+2.2*g(d,464,37))*ease(.5-sn*.68)*ease((698.-d)/24.)
    z+=(-.7*g(d,490,38)-1.9*g(d,422,41))*ease(.5+sn*.85)
    z-=(2.1*g(d,341,56)*ease(sn)+4.5*g(d,267,66)*ease(-sn))*ease((d-210.)/71.)
    return _vascular(np.stack(np.broadcast_arrays(d*s,y,z),axis=-1))

TORSO = (
    # z, half width, centre, depth to front, depth to back, superellipse
    (1095,163.5,-56.125,127.125,127.125,2),
    (1100,163,-56,127,127,2),
    (1111,161.9,-55.725,126.725,126.725,2.02),
    (1159,160,-55,126,125,2.17),
    (1200,164,-54,125,127,2.20),
    (1252,175,-52,125,131,2.22),
    (1304,192,-49,130,136,2.25),
    (1352,203,-47,139,143,2.32),
    (1390,209,-45,141,147,2.37),
    (1428,208,-43,137,148,2.37),
    (1462,206,-42,129,146,2.33),
    (1505,201,-40,112,136,2.28),
    (1540,193,-36,94,118,2.19),
    (1580,184,-32,75,93,2.02),
    (1590,180,-32,72,90,2.0),
)

def trunk_at(theta,z):
    """Rib basket. A radial superellipse avoids the pinching near the sternum."""
    rx,cy,rf,rb,n=np.moveaxis(hermite(TORSO,z),-1,0)
    si,co=np.sin(theta),np.cos(theta)
    f=(np.abs(co)**n+np.abs(si)**n)**(-1/n)
    x=rx*si*f
    y=cy-np.where(co>0,rf,rb)*co*f
    return np.stack(np.broadcast_arrays(*tone(x,y,z)),axis=-1)

def ring_bottom(a):
    return 1382.+31.*np.sin(a)**10+6*(1.-np.cos(a))*.5

def ring_top(a):
    return 1525.+57.*np.sin(a)**4+7*(1.-np.cos(a))*.5

def top_skin(a,t,detail):
    low=trunk_at(a,ring_top(a))
    si,co=np.sin(a),np.cos(a)
    # Hermite boundary at the neck. Travel up the same tangent as the head
    # for the last several mm. A uniform radial interpolation makes a collar.
    n=np.stack((80*si,-42-76*co,0*a+1604),axis=-1)
    up=np.stack((-.12*si,-.20+.08*co,0*a+1.),axis=-1)
    travel=1604-low[...,2]
    speed=travel*.72+24+62*si**2
    into=(low-trunk_at(a,ring_top(a)-1))*np.minimum(travel,69)[:,None]
    mix=ease(np.abs(si)**2)[:,None]
    into=into*(1.-mix)+mix*((n-low)*np.array([.86,.82,0.])+[0.,0.,-4.9])
    p=low+(n-low)*ease(t)+t*(1.-t)**2*into - t*t*(1.-t)*speed[:,None]*up
    # Hollow over the clavicle separates the sides of the throat. Tendons
    # turn up behind the ear and fade as they enter the shared neckline.
    bow=16*t*t*(1.-t)**2
    x=np.abs(p[:,0])
    p[:,2]+=(-1.7-3.*co)*si**2*bow
    p[:,1]-=ease(co)*bow*(1.2+5.9*g(x,14+44*t,15)+4.1*g(x,0,11)*g(t,.54,.28))
    p[:,1]+=ease(co)*bow*(1.6*g(x,33+54*t,15)+.36*g(x,0,4))
    p[:,1]+=ease(-co)*bow*(6.0*g(x,38,24)-3.9*g(x,0,12))
    return p

def fair(points,tris,power,steps):
    """Soften quad poles on both sleeve boundaries while locking all other regions."""
    pairs=np.concatenate((tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]]))
    m=coo_matrix((np.ones(len(pairs)),pairs.T),shape=(len(points),)*2).tocsr()
    m=m+m.T
    degree=np.maximum(np.asarray(m.sum(1)),1)
    w=power.reshape(-1,1)
    for i in range(steps):
        points=points+w*(m@points/degree-points)
    return points

def upper(detail, charts=None):
    # Waist through neck and both arms share vertices even at the four poles.
    index=DETAIL.index(detail)
    n=len(seam('waist',detail))
    nt=len(seam('neck',detail))
    numlow=(40,26,71,17,12)[index]
    numhigh=(19,14,36,9,6)[index]
    h=(26,16,48,12,8)[index]
    band=(15,10,28,8,5)[index]
    narm=(88,56,168,32,21)[index]
    points=[]; tris=[]
    rows=[]
    def ring(data,t):
        # Chart coordinates precede the fairing. The topology keeps the
        # original rows even at arm/trunk branches and resolution changes.
        r=np.arange(len(points),len(points)+len(data))
        points.extend(data)
        rows.append((r,t))
        return r
    def span(a,b,s=1):
        f=ring_zip(a,b)
        tris.extend(f if s>0 else [r[::-1] for r in f])
    a=np.arange(n)*(2*PI/n)
    bottom=ring_bottom(a)
    top=ring_top(a)
    b=ring(seam('waist',detail),0.)
    for i in range(1,numlow+1):
        z=1100+(bottom-1100)*(i/numlow)
        nxt=ring(trunk_at(a,z),222.*i/numlow)
        span(b,nxt)
        b=nxt
    l=n//8; r=n//2-l
    sleeve=[b]
    # Front and rear bib, with a lateral opening for each shoulder.
    keep=np.mod(np.arange(n)+l,n//2)<l*2
    for i in range(1,h+1):
        t=i/h
        row=ring(trunk_at(a,bottom+(top-bottom)*t),222.+189.*t)
        for j in np.nonzero(keep)[0]:
            j1=(j+1)%n
            tris.extend(((b[j],b[j1],row[j]),(b[j1],row[j1],row[j])))
        sleeve.append(row)
        b=row
    for i in range(1,numhigh):
        nn=n if i<numhigh*.62 else nt
        c=np.arange(nn)*(2*PI/nn)
        u=i/numhigh
        nxt=ring(top_skin(c,u+.39*u*u*(1-u),detail),411.+145.*u)
        span(b,nxt)
        b=nxt
    span(b,ring(seam('neck',detail),556.))
    patches=[(len(tris),rows)]
    sleeve=np.asarray(sleeve)
    poles=[]
    for side in (1,-1):
        cols=np.arange(l,r+1)*side
        arc=sleeve[:,cols]
        path=np.r_[arc[0,:-1],arc[:-1,-1],arc[-1,:0:-1],arc[:0:-1,0]]
        # Start directly in front of the shoulder and move under the armpit.
        b=np.roll(path,h//2)
        rows=[(b,114.-698.)]
        start=np.asarray(points)[b]
        poles.extend(arc[[0,0,-1,-1],[0,-1,0,-1]])
        phase=np.arange(len(b))*2*PI/len(b)
        # Transition between an axillary crease on the rib wall and round
        # limb sections. The lower arm creases tightly at the body.
        for i in range(1,band+1):
            t=i/band
            begin=start[:,0]*side
            d=begin+t*(267-begin)
            target=arm_skin(d,phase,side)
            f=(t+.67*np.sin(PI*t)/PI)
            p=start*(1-f)+target*f
            p[:,0]=d*side
            p[:,2]+=np.sin(PI*t)*(-1.3*g(phase,4.72,1.07)-.5*g(phase,1.58,.43))
            p[:,1]+=np.sin(PI*t)*(4.3*ease(np.cos(phase))-1.9*ease(-np.cos(phase)))
            # Insertion from chest into the front of the humerus.
            z=p[:,2]
            front=ease(np.cos(phase))
            p[:,1]+=front*np.sin(PI*t)*(
                6.9*g(d,174-.54*(z-1493),14)*g(z,1497,55)
                - 9.1*g(d,201-.46*(z-1493),39)*g(z,1508,61)
                - 9.2*g(z,1398+.31*(d-188),24)
                + 9.5*g(z,1385+.33*(d-191),9))
            nxt=ring(p,114.+153.*t-698.)
            span(b,nxt,side)
            b=nxt
        stop=seam('wrist',detail,side)
        # Native density follows contour change rather than constant ring spacing.
        sample=np.linspace(267,698,3100)
        density=1.+1.06*g(sample,453,22)+.38*g(sample,680,19)+.42*g(sample,313,41)
        acc=np.cumsum(density)
        u=np.interp(np.linspace(acc[0],acc[-1],narm+1),acc,sample)
        for d in u[1:-1]:
            nn=len(phase) if d<312 else (int(np.ceil(.5*(len(phase)+len(stop)))) if d<547 else len(stop))
            angles=np.arange(nn)*(2*PI/nn)
            # Oblique flow follows the deltoid insertion and elbow fold
            # instead of letting a circumferential ring cut across a crease.
            t=ease((d-267.)/79.)
            offset=t*(-19.*np.cos(angles)*g(d,334.,54.)+
                     12.5*np.sin(angles)*np.cos(angles)*g(d,450.,33.))
            angles=_arm_flow(d+offset,angles,side)
            nxt=ring(arm_skin(d+offset,angles,side),d-698.)
            span(b,nxt,side)
            b=nxt
        span(b,ring(stop,0.),side)
        patches.append((len(tris),rows))
    v=np.asarray(points)
    f=np.asarray(tris)
    # Omit the unused template nodes inside the two sleeve cutouts.
    used,remap=np.unique(f.reshape(-1),return_inverse=True)
    if charts is not None:
        for pi,(end,rows) in enumerate(patches):
            raw=np.zeros((len(v),2))
            for idx,t in rows:
                raw[idx,0]=(np.arange(len(idx))/len(idx)+(.5 if pi==0 else -.25))%1.
                raw[idx,1]=t
            charts.append((end,raw[used]))
    stops=v[poles]
    v=v[used]
    f=remap.reshape(-1,3)
    x,y,z=v.T
    strength=ease((abs(x)-65)/78)*ease((z-1307)/85)*ease((329-abs(x))/98)*ease((1604-z)/15)
    for point in stops:
        strength=np.maximum(strength,g(np.linalg.norm(v-point,axis=-1),0,41))
    strength*=ease((1604-z)/14)
    v=fair(v,f,.65*strength,(10,5,28,3,2)[index])
    # Smaller bumps than the available angular resolution form scallops.
    # Soften towards the less dense representations, never move a seam.
    r=np.abs(v[:,0])
    zone=ease((245-r)/73)*ease((1604-v[:,2])/18)*ease((v[:,2]-1100)/88)
    v=fair(v,f,.38*zone,(4,3,6,2,1)[index])
    return v,f

def skin_normals(v,f,detail):
    """Angle-weighted normals and exact contact tangents shared with adjoining charts."""
    from scipy.spatial import cKDTree
    tri=v[f]
    def unit(a):
        return a/np.maximum(1.e-12,np.linalg.norm(a,axis=-1,keepdims=True))
    crosses=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    n=np.zeros_like(v)
    for i in range(3):
        u=unit(tri[:,(i+1)%3]-tri[:,i])
        w=unit(tri[:,(i+2)%3]-tri[:,i])
        angles=np.arccos(np.clip(np.einsum("ij,ij->i",u,w),-1,1))
        np.add.at(n,f[:,i],crosses*angles[:,None])
    n=unit(n)
    kd=cKDTree(v)
    for loop,s in (('neck',1),('waist',1),('wrist',1),('wrist',-1)):
        ring=seam(loop,detail,s)
        distance,ix=kd.query(ring)
        if np.max(distance)>1.e-6:
            raise ValueError(f"Open join at {loop}, {s}")
        tangent=np.roll(ring,-1,axis=0)-np.roll(ring,1,axis=0)
        growth=seam(loop,detail,s,1.)-ring
        n[ix]=unit(s*np.cross(tangent,growth))
        v[ix]=ring
    return n

def anatomy(detail):
    charts=[]
    v,f=upper(detail,charts)
    p=Part("torso_upper","body","skin",v,f,normals=skin_normals(v,f,detail))
    p.charts=charts
    return [p]

def costume(detail):
    import vest
    return vest.costume(detail)
