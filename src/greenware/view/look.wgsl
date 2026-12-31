struct Frame {
    camera: mat4x4f,
    light: mat4x4f,
    eye: vec4f,
    sun: vec4f,
    // root height, reference height, time in radians, wind enabled
    wind: vec4f,
    // value slot (-1 for beauty), range endpoints, shadow enabled
    view: vec4f,
};
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow: texture_depth_2d;
@group(0) @binding(2) var shadow_filter: sampler_comparison;
@group(0) @binding(3) var sky: texture_2d<f32>;
@group(0) @binding(4) var sky_filter: sampler;
@group(1) @binding(0) var base_map: texture_2d<f32>;
@group(1) @binding(1) var mr_map: texture_2d<f32>;
@group(1) @binding(2) var material_filter: sampler;
struct Appearance {
    emission: vec4f,
    // Normal scale, occlusion strength, presence of vertex tangents, unused.
    detail: vec4f,
};
@group(1) @binding(3) var<uniform> appearance: Appearance;
@group(1) @binding(4) var normal_map: texture_2d<f32>;
@group(1) @binding(5) var occlusion_map: texture_2d<f32>;
@group(1) @binding(6) var<storage, read> tangents: array<vec4f>;

struct Vertex {
    @location(0) p: vec3f,
    @location(1) n: vec3f,
    @location(2) uv: vec2f,
    @location(3) colour: vec4f,
    // metal, roughness, alpha cutoff (-1 for opaque, -2 for see-through), double sided
    @location(4) material: vec4f,
    @location(5) values_a: vec4f,
    @location(6) values_b: vec2f,
    // phase in turns, moving family, auxiliary model (floor or figure), family anchor height
    @location(7) behaviour: vec4f,
    @location(8) values_c: vec2f,
};
struct Surface {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) n: vec3f,
    @location(2) uv: vec2f,
    @location(3) colour: vec4f,
    @location(4) material: vec4f,
    @location(5) value: f32,
    @location(6) light_pos: vec4f,
    @location(7) auxiliary: f32,
    @location(8) tangent: vec4f,
};
fn surface(v: Vertex, tangent: vec4f) -> Surface {
    var s: Surface;
    var p = v.p;
    var normal = v.n;
    s.tangent = tangent;
    if (frame.wind.w > 0.5 && v.behaviour.y > 0.5) {
        let h = (p.y-v.behaviour.w)/frame.wind.y;
        let displacement = gw_gust(frame.wind.z, v.behaviour.x);
        p += vec3f(displacement.x, 0.0, displacement.y) * h*h * frame.wind.y;
        normal.y -= 2.0*h * dot(displacement, normal.xz);
        s.tangent += vec4f(displacement.x, 0.0, displacement.y, 0.0) * (2.0*h*tangent.y);
    }
    s.world = p;
    s.n = normal;
    s.clip = frame.camera * vec4f(p, 1.0);
    s.light_pos = frame.light * vec4f(p, 1.0);
    s.uv = v.uv;
    s.colour = v.colour;
    s.material = v.material;
    let k = u32(clamp(frame.view.x, 0., 7.));
    let high = vec4f(v.values_b, v.values_c);
    let stored = select(v.values_a[k % 4u], high[k % 4u], k >= 4u);
    // Normalise before interpolation; opposite finite float32 endpoints can overflow when subtracted.
    let factor = select(1., 0.5, frame.view.y < 0. && frame.view.z > 0.);
    let lo = frame.view.y * factor;
    let span = frame.view.z * factor - lo;
    s.value = 0.5;
    if (span > 0.0) { s.value = (stored * factor - lo) / span; }
    s.auxiliary = v.behaviour.z;
    return s;
}
@vertex fn camera_vertex(v: Vertex, @builtin(vertex_index) index: u32) -> Surface {
    var tangent = vec4f(0.);
    if (appearance.detail.z > 0.5) { tangent = tangents[index]; }
    return surface(v, tangent);
}
@vertex fn light_vertex(v: Vertex) -> Surface {
    var s = surface(v, vec4f(0.));
    s.clip = s.light_pos;
    return s;
}
fn clipped(s: Surface, front: bool, alpha: f32) -> bool {
    return (!front && s.material.w < 0.5) || alpha * s.colour.a < s.material.z;
}
@fragment fn light_fragment(s: Surface, @builtin(front_facing) front: bool) {
    if (clipped(s,front,textureSample(base_map, material_filter, s.uv).a)) { discard; }
}
fn environment(d: vec3f, lod: f32) -> vec3f {
    let uv = vec2f(atan2(d.z,d.x)/6.2831853 + 0.5, acos(clamp(d.y,-1.,1.))/3.1415927);
    return textureSampleLevel(sky, sky_filter, uv, lod).rgb;
}
// Khronos PBR Neutral, in linear Rec.709. The colour target performs the sRGB transfer.
fn neutral(c: vec3f) -> vec3f {
    let low = min(c.x,min(c.y,c.z));
    let lifted = c - select(0.04,low-6.25*low*low,low < 0.08);
    let peak = max(lifted.x,max(lifted.y,lifted.z));
    if (peak <= 0.76) { return lifted; }
    let shoulder = 1.0 - 0.0576/(peak-0.52);
    return mix(vec3f(shoulder), lifted*(shoulder/peak), 1.0/(1.0+0.15*(peak-shoulder)));
}
fn palette(v: f32) -> vec3f {
    let t = clamp(v,0.0,1.0);
    return mix(mix(vec3f(0.035,0.055,0.52),vec3f(0.02,0.72,0.54),min(2.*t,1.)),
               vec3f(1.,0.65,0.025),max(2.*t-1.,0.));
}
fn mapped_normal(s: Surface, n: vec3f) -> vec3f {
    let sample_n = textureSample(normal_map, material_filter, s.uv).rgb * 2.0 - 1.0;
    let du = dpdx(s.uv);
    let dv = dpdy(s.uv);
    let dx = dpdx(s.world);
    let dy = dpdy(s.world);
    let det = du.x * dv.y - du.y * dv.x;
    // A collapsed chart has no frame, even if the writer filled its tangent.
    if (abs(det) <= 1e-6 * length(du) * length(dv)) { return n; }
    var t = s.tangent.xyz;
    var handedness = sign(s.tangent.w);
    if (handedness == 0.) {
        // Without TANGENT, solve the UV gradients for the two directions.
        // Their lengths cancel in the normalisation. Keep the determinant's sign.
        t = (dx * dv.y - dy * du.y) * sign(det);
        // The bitangent points up the picture, against V.
        let b = (dx * dv.x - dy * du.x) * sign(det);
        handedness = sign(dot(cross(n, t), b));
    }
    let original = dot(t, t);
    t -= n * dot(n, t);
    if (handedness == 0. || dot(t, t) <= 1e-12 * original) { return n; }
    t = normalize(t);
    let b = cross(n, t) * handedness;
    // Both 127 and 128 encode zero to within half a step in an 8-bit map.
    let xy = select(sample_n.xy, vec2f(0.), abs(sample_n.xy) <= vec2f(0.00393));
    if (all(xy == vec2f(0.))) { return n; }
    // Divide the whole vector before normalising. Even a very large finite
    // normal scale must not overflow when its length is squared.
    let scale = appearance.detail.x;
    let local = vec3f(xy * clamp(scale, -1., 1.), sample_n.z / max(1., abs(scale)));
    if (dot(local, local) < 1e-30) { return n; }
    return normalize(t * local.x + b * local.y + n * local.z);
}
@fragment fn camera_fragment(s: Surface, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    // Project the receiver's depth slope into shadow-map UV space. Adjacent taps on a
    // flat face need their own reference depth, particularly on long or grazing faces.
    let ls = s.light_pos.xyz / s.light_pos.w;
    let coords = ls.xy * vec2f(0.5,-0.5) + 0.5;
    let dx = dpdx(vec3f(coords, ls.z));
    let dy = dpdy(vec3f(coords, ls.z));
    let det = dx.x * dy.y - dy.x * dx.y;
    var slope = vec2f(0.0);
    if (abs(det) > 1e-16) {
        slope = vec2f(dx.z * dy.y - dy.z * dx.y, dx.x * dy.z - dy.x * dx.z) / det;
    }
    let sample_base = textureSample(base_map, material_filter, s.uv);
    let mr = textureSample(mr_map, material_filter, s.uv);
    var normal = normalize(s.n);
    if (appearance.detail.x != 0.) { normal = mapped_normal(s, normal); }
    var occlusion = 1.;
    if (appearance.detail.y > 0.) {
        let ao = textureSample(occlusion_map, material_filter, s.uv).r;
        occlusion = mix(1., ao, appearance.detail.y);
    }
    if (clipped(s, front, sample_base.a)) { discard; }
    if (frame.view.x >= 0.0 && s.auxiliary < 0.5) {
        return vec4f(palette(s.value),1.);
    }
    let albedo = s.colour.rgb * sample_base.rgb;
    let metal = s.material.x * mr.b;
    let rough = max(0.045,s.material.y * mr.g);
    let n = select(-normal,normal,front);
    let v = normalize(frame.eye.xyz-s.world);
    let l = frame.sun.xyz;
    let h = normalize(v+l);
    let nv = max(dot(n,v),0.0001);
    let nl = max(dot(n,l),0.0);
    let nh = max(dot(n,h),0.0);
    let vh = max(dot(v,h),0.0);
    let a2 = pow(rough,4.0);
    let denom = nh*nh*(a2-1.0)+1.0;
    let d = a2 / max(3.1415927*denom*denom,1e-7);
    let vis = 0.5 / max(nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2),0.0001);
    let f0 = mix(vec3f(0.04),albedo,metal);
    let fresnel = f0+(1.-f0)*pow(1.-vh,5.);
    var shadowed = textureSampleCompareLevel(shadow,shadow_filter,coords,ls.z-0.0012);
    if (frame.view.w > 1.5) {
        // Nine bilinear comparisons have a 4 x 4 footprint. Each source
        // texel needs the receiver depth at its own centre. Sharing one
        // depth across four neighbours shadows a tilted face with itself.
        let dim = textureDimensions(shadow);
        let texel = 1.0 / vec2f(dim);
        let centre = coords * vec2f(dim) - 0.5;
        let origin = vec2i(floor(centre));
        let f = fract(centre);
        let wx = vec4f(1.0 - f.x, 1.0, 1.0, f.x);
        let wy = vec4f(1.0 - f.y, 1.0, 1.0, f.y);
        let last = vec2i(dim) - 1;
        var sum = 0.0;
        for (var y = 0; y < 4; y++) {
            for (var x = 0; x < 4; x++) {
                let cell = clamp(origin + vec2i(x - 1, y - 1), vec2i(0), last);
                let offset = (vec2f(cell) - centre) * texel;
                let reference = min(1.0, ls.z + dot(slope, offset) - 0.0012);
                let depth = textureLoad(shadow, cell, 0);
                sum += select(0.0, wx[x] * wy[y], reference <= depth);
            }
        }
        shadowed = sum / 9.0;
    }
    let lit = select(1.0,shadowed,frame.view.w > 0.5 && all(coords >= vec2f(0.)) && all(coords <= vec2f(1.)));
    let diffuse = albedo*(1.-metal);
    let direct = ((1.-fresnel)*diffuse/3.1415927 + d*vis*fresnel)*nl*lit*__SUN_STRENGTH__;
    let sky_diffuse = diffuse*environment(n,__SKY_DIFFUSE_LOD__)*__SKY_DIFFUSE__;
    let reflected = environment(reflect(-v,n),rough*5.);
    // How much sky the surface reflects at this angle: a fit to the split-sum tables engines use, so a rough edge
    // seen side-on does not shine white.
    let kr = rough*vec4f(-1.,-0.0275,-0.572,0.022)+vec4f(1.,0.0425,1.04,-0.04);
    let ka = min(kr.x*kr.x,exp2(-9.28*nv))*kr.x+kr.y;
    let kb = vec2f(-1.04,1.04)*ka+kr.zw;
    // Light that bounces more than once between the bumps comes back too, or rough metal would look too dark.
    let sky_spec = reflected*(f0*kb.x+kb.y)*(1.+f0*(1./(kb.x+kb.y)-1.));
    let alpha = select(1.0, clamp(s.colour.a * sample_base.a, 0.0, 1.0), s.material.z < -1.5);
    let colour = direct + sky_diffuse * occlusion + sky_spec * occlusion + appearance.emission.rgb;
    return vec4f(neutral(max(vec3f(0.), colour)), alpha);
}
