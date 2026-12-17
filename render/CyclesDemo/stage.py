import bpy, sys, math, time, os, argparse
from mathutils import Vector, Matrix
import numpy as np
from pathlib import Path

start = time.monotonic()
ap = argparse.ArgumentParser()
ap.add_argument("--shot", type=int, default=1)
ap.add_argument("--width", type=int, default=2560)
ap.add_argument("--samples", type=int, default=12)
ap.add_argument("--output", default="demo")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--save", action="store_true")
ap.add_argument("--no-mist", action="store_true")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
i = args.shot
ROOT = Path(__file__).resolve().parent
out = ROOT / "renders"
out.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
if not args.cpu:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
        except Exception:
            continue
        for d in prefs.devices:
            d.use = d.type == backend
        if any(d.use for d in prefs.devices):
            sc.cycles.device = "GPU"
            print("CYCLES", backend, [(d.type, d.name) for d in prefs.devices if d.use], flush=True)
            break
sc.cycles.samples = args.samples
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPENIMAGEDENOISE"
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.037
sc.cycles.adaptive_min_samples = min(5, args.samples)
sc.cycles.max_bounces = 3
sc.cycles.diffuse_bounces = 1
sc.cycles.glossy_bounces = 1
sc.cycles.volume_bounces = 0
sc.cycles.transparent_max_bounces = 6
sc.cycles.sample_clamp_indirect = 3
sc.cycles.volume_step_rate = 1.5
sc.cycles.volume_max_steps = 128
sc.cycles.blur_glossy = 1.0
sc.cycles.seed = 839
sc.render.resolution_x = args.width
sc.render.resolution_y = args.width * 9 // 16
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.color_depth = "8"
sc.render.image_settings.compression = 15
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.52
sc.render.film_transparent = False
sc.render.filepath = str(out / f"{args.output}-{i}.png")


def select(*options):
    return options[i - 1]


def obj(name, data):
    ob = bpy.data.objects.new(name, data)
    sc.collection.objects.link(ob)
    return ob


C, T, U, lens = select(
    ((1.98, -2.55, 6.3), (0.515, 0.165, -0.026), (-0.2772, 0.8583, 0.4317), 56.7),
    ((-2.7287, 3.2585, 1.8341), (0.3493, 0.5829, -0.0676), (0.0137, 0.5897, -0.8075), 57.45),
    (
        (0.18498, 6.27258, 4.87478),
        (-0.34914, 0.16754, -0.26752),
        (-0.77715, -0.36426, 0.51318),
        56.7,
    ),
    ((3.4401, -10.9398, 0.8647), (0.863, 0.2228, -0.1376), (0.1667, 0.1263, 0.9779), 68.4),
)


def orb(az, el, roll, d, wide, focus, shift=(0, 0)):
    a, b, c = np.radians([az, el, roll])
    z = np.array((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)))
    x = np.array((-np.sin(a), np.cos(a), 0.0))
    y = np.cross(z, x)
    u = x * np.sin(c) + y * np.cos(c)
    f = np.asarray(focus) + shift[0] * np.cross(u, z) + shift[1] * u
    return tuple(f + z * d), tuple(f), tuple(u), 36 * d / wide


if i == 4:
    C, T, U, lens = orb(-42, -8, 13, 11.5, 5.48, (0.122, 0.064, -0.001), (-0.82, 0.045))
if i == 3:
    C, T, U, lens = orb(93, 66, 74, 6.9, 4.76, (-0.22, 0.35, -0.10), (0.1, -0.153))

C, T = Vector(C), Vector(T)
Z = (C - T).normalized()
X = Vector(U).cross(Z).normalized()
Y = Z.cross(X).normalized()
cam = obj("Orbital camera", bpy.data.cameras.new("Lens"))
cam.location = C
cam.rotation_mode = "QUATERNION"
cam.rotation_quaternion = Matrix((X, Y, Z)).transposed().to_quaternion()
cam.data.lens = lens
cam.data.sensor_width = 36
cam.data.clip_start = 0.02
cam.data.clip_end = 400.0
sc.camera = cam


def light(name, coordinates, energy, color, angle=6):
    x, y, z = coordinates
    axis = (X * x + Y * y + Z * z).normalized()
    d = bpy.data.lights.new(name, "SUN")
    o = obj(name, d)
    o.location = 10 * axis
    o.rotation_euler = (-axis).to_track_quat("-Z", "Y").to_euler()
    d.energy = energy
    d.color = color
    d.angle = math.radians(angle)


light(
    "Distant sun",
    select((-0.76, 0.74, -0.24), (-0.8, 0.56, -0.24), (-0.74, 0.6, -0.1), (0.71, 0.44, -0.34)),
    select(6.2, 4.7, 5.5, 8.6),
    (1, 0.85, 0.68),
    4.1,
)
light("Cold sky", (0.24, 0.55, 0.56), 1.18, (0.37, 0.62, 1.0), 29)
light("Scattering rim", (0.6, 0.14, -0.81), 2.75, (0.46, 0.66, 1.0), 9)


def lamp(name, pos, power, col, radius):
    l = bpy.data.lights.new(name, "POINT")
    ob = obj(name, l)
    ob.location = pos
    l.energy = power
    l.shadow_soft_size = radius
    l.color = col


def mesh_obj(name, vertices, faces, smooth=True):
    mesh = bpy.data.meshes.new(name)
    vs = np.ascontiguousarray(vertices, dtype="f4")
    fs = np.ascontiguousarray(faces, dtype="i4")
    mesh.vertices.add(len(vs))
    mesh.vertices.foreach_set("co", vs.ravel())
    mesh.loops.add(fs.size)
    mesh.loops.foreach_set("vertex_index", fs.ravel())
    mesh.polygons.add(len(fs))
    mesh.polygons.foreach_set("loop_start", np.arange(len(fs), dtype=np.int32) * 3)
    if smooth:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(fs), dtype=bool))
    mesh.update(calc_edges=True)
    return obj(name, mesh)


def attr(ob, name, array):
    a = ob.data.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.ascontiguousarray(np.nan_to_num(array), dtype="f4"))


def put(sock, val):
    if isinstance(val, bpy.types.NodeSocket):
        sock.id_data.links.new(val, sock)
    elif val is not None:
        sock.default_value = val


def begin(tree):
    global nt, row
    nt = tree
    nt.nodes.clear()
    row = 0


def node(type_, label="", **attrs):
    global row
    a = nt.nodes.new(type_)
    a.location = ((row // 8) * 228, -(row % 8) * 370)
    row += 1
    if label:
        a.label = label
    for k, v in attrs.items():
        setattr(a, k, v)
    return a


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    begin(m.node_tree)
    output = node("ShaderNodeOutputMaterial")
    return m, output


def get(name):
    return node("ShaderNodeAttribute", name, attribute_name=name).outputs["Fac"]


def math1(op, a, b=None, c=None, cl=False):
    n = node("ShaderNodeMath", operation=op, use_clamp=cl)
    for j, x in enumerate((a, b, c)):
        put(n.inputs[j], x)
    return n.outputs[0]


def mul(x, y):
    return math1("MULTIPLY", x, y)


def add(x, y):
    return math1("ADD", x, y)


def sub(x, y):
    return math1("SUBTRACT", x, y)


def inv(x):
    return sub(1.0, x)


def scale(x, a, b=0, cl=False):
    return math1("MULTIPLY_ADD", x, a, b, cl)


def smooth(x, lo, hi):
    n = node("ShaderNodeMapRange", interpolation_type="SMOOTHERSTEP", clamp=True)
    for j, x in enumerate([x, lo, hi, 0.0, 1.0]):
        put(n.inputs[j], x)
    return n.outputs[0]


def vop(op, a, b):
    n = node("ShaderNodeVectorMath", operation=op)
    put(n.inputs[0], a)
    put(n.inputs["Scale" if op == "SCALE" else 1], b)
    return n.outputs[1 if op == "DOT_PRODUCT" else 0]


def noise(v, s, det=4, rough=0.59, dist=0.0, rgb=False, lab=""):
    n = node("ShaderNodeTexNoise", lab)
    for name, val in [
        ("Vector", v),
        ("Scale", s),
        ("Detail", det),
        ("Roughness", rough),
        ("Distortion", dist),
    ]:
        put(n.inputs[name], val)
    return n.outputs["Color" if rgb else "Fac"]


def ramp(f, cols, label=""):
    n = node("ShaderNodeValToRGB", label)
    put(n.inputs[0], f)
    cr = n.color_ramp
    cr.elements.remove(cr.elements[-1])
    for j, (x, r, g, b) in enumerate(cols):
        a = cr.elements[0] if j == 0 else cr.elements.new(x)
        a.position = x
        a.color = (r, g, b, 1)
    return n.outputs[0]


def mix(a, b, f, blend="MIX"):
    n = node("ShaderNodeMixRGB", blend_type=blend)
    for j, x in enumerate((f, a, b)):
        put(n.inputs[j], x)
    return n.outputs[0]


def edge(v, s):
    n = node("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE", voronoi_dimensions="3D")
    put(n.inputs[0], v)
    put(n.inputs["Scale"], s)
    return n.outputs[0]


def visibility(o, casts=False):
    o.visible_shadow = casts
    o.visible_diffuse = False
    o.visible_glossy = False
    o.visible_transmission = False
    o.visible_volume_scatter = False


def sky():
    sc.world = bpy.data.worlds.new("Interplanetary night")
    sc.world.use_nodes = True
    begin(sc.world.node_tree)
    wo = node("ShaderNodeOutputWorld")
    sky = node("ShaderNodeBackground")
    p = node("ShaderNodeTexCoord").outputs["Normal"]
    grain = noise(p, 4, 6, 0.58, 0.42)
    dust = ramp(
        grain,
        [
            (0.22, 0.00045, 0.00065, 0.0017),
            (0.48, 0.002, 0.0037, 0.008),
            (0.72, 0.011, 0.020, 0.036),
            (0.90, 0.018, 0.024, 0.043),
        ],
    )
    put(sky.inputs[0], dust)
    put(wo.inputs["Surface"], sky.outputs[0])

    rng = np.random.default_rng(126 + i)
    count = 3000
    q = rng.uniform([-0.508, -0.29], [0.508, 0.29], size=(count, 2))
    r = rng.uniform(0, 1, count) ** 7
    intensity = 0.16 + r**2 * 3.0
    radius = (0.57 + 0.48 * r + 0.71 * r**5) / 2560.0
    dist = 105.0
    space = dist * 36 / lens
    cen = (np.array(C) - dist * np.array(Z)) + (
        q[:, 0, None] * np.array(X) + q[:, 1, None] * np.array(Y)
    ) * space
    ang = np.arange(6) * np.pi / 3
    dirs = np.vstack([np.zeros((1, 3)), np.outer(np.cos(ang), X) + np.outer(np.sin(ang), Y)])
    v = (cen[:, None] + radius[:, None, None] * space * dirs[None]).reshape(-1, 3)
    faces = (
        np.stack([np.zeros(6), np.arange(1, 7), np.arange(1, 7) % 6 + 1], 1)[None]
        + 7 * np.arange(count)[:, None, None]
    ).reshape(-1, 3)
    o = mesh_obj("Starfield", v, faces, False)
    attr(o, "Flux", np.outer(intensity, [1, 0, 0, 0, 0, 0, 0]).ravel())
    attr(o, "Hue", np.repeat(rng.random(count), 7))
    m, out = material("Starlight")
    em = node("ShaderNodeEmission")
    put(em.inputs[0], mix((0.46, 0.66, 1, 1), (1, 0.72, 0.47, 1), get("Hue")))
    put(em.inputs[1], get("Flux"))
    put(out.inputs[0], em.outputs[0])
    o.data.materials.append(m)
    visibility(o)


def volcanic(rock=False):
    mat, out = material("Silicate fragments" if rock else "Magma ocean and basaltic plates")
    try:
        mat.cycles.emission_sampling = "NONE"
    except Exception:
        pass
    p = node("ShaderNodeNewGeometry").outputs["Position"]
    p = vop("SCALE", p, 8.0 if rock else 1.0)
    p = vop("ADD", p, (2.97, -1.781, 3.265))
    theia = get("Theia")
    iron = get("Iron")
    raw = get("SpecificEnergy")
    if rock:
        heat = smooth(raw, 1.8, 14.5 if i == 4 else 10.5)
    else:
        heat = smooth(raw, select(0.28, 0.28, 0.36, 2.4), select(2.6, 2.25, 2.42, 10.0))
        if i in [2, 3]:
            mixed = mul(theia, inv(theia))
            heat = scale(add(heat, mul(mixed, 1.4)), 1, 0, True)

    drift = noise(p, 1.92, 6, 0.56, 0.51, True, "Advection • continental scale")
    q = vop("ADD", p, vop("SCALE", drift, 0.545))
    eddies = noise(q, 8.3, 6, 0.58, 0.51, True, "Sheared melt")
    r = vop("ADD", q, vop("SCALE", eddies, 0.112))
    relief = noise(r, 4.6, 7, 0.61, 0.21, lab="Landforms")
    mottling = noise(q, 30.0, 6, 0.62, 0.34, lab="Thermal front")
    fine = noise(p, 166.0, 3, 0.67, 0.13, lab="Slag")

    fractures = edge(r, 4.55)
    branches = edge(r, 14.2)
    boundary = add(fractures, scale(fine, 0.051, -0.0255))
    fiss = sub(1, smooth(boundary, -0.002, 0.021))
    littles = mul(inv(smooth(branches, 0.0, 0.035)), smooth(mottling, 0.49, 0.63))
    gradient = noise(p, 1.4, 4, 0.56, 0.58, lab="Silicate circulation")
    active = smooth(add(gradient, scale(relief, 0.31, -0.155)), 0.38, 0.625)
    disarray = add(scale(mottling, 0.36, -0.18), scale(fine, 0.15, -0.075))
    mountains = add(relief, disarray)

    crack = mul(add(fiss, mul(littles, 0.59)), scale(active, 0.94, 0.06))
    sea = add(
        add(mountains, scale(gradient, 0.36, -0.18)), mul(heat, select(0.14, 0.337, 0.351, 0.178))
    )
    sea = add(sea, mul(theia, select(-0.024, 0.07, 0.058, 0.04)))
    melt = smooth(sea, select(0.61, 0.645, 0.663, 0.638), select(0.771, 0.858, 0.912, 0.884))
    k = add(mul(crack, select(0.72, 0.82, 0.82, 0.72)), melt)
    k = add(k, mul(heat, select(0.14, 0.156, 0.122, 0.085)))
    if rock:
        k = add(mul(melt, 0.53), add(mul(crack, 0.48), mul(heat, 0.086)))

    if not rock and i != 1:
        whirl = noise(r, 13.0, 6, 0.64, 0.4, lab="Lava turbulence")
        k = mul(k, scale(whirl, 1.42, 0.20))
        k = mul(k, scale(mottling, 0.86, 0.58))
    fire = ramp(
        k,
        [
            (0, 0, 0, 0),
            (0.058, 0.001, 0, 0),
            (0.124, 0.046, 0.001, 0),
            (0.237, 0.345, 0.011, 0.0009),
            (0.399, 1.72, 0.072, 0.002),
            (0.548, 4.4, 0.408, 0.012),
            (0.714, 6.2, 0.94, 0.032),
            (0.877, 9.5, 2.1, 0.107),
            (1.0, 13.4, 4.26, 0.38),
        ],
        "Melt • relative radiance",
    )
    dark = ramp(
        mountains,
        [
            (0.226, 0.018, 0.021, 0.029),
            (0.42, 0.046, 0.053, 0.064),
            (0.54, 0.086, 0.094, 0.106),
            (0.595, 0.161, 0.163, 0.166),
            (0.74, 0.26, 0.237, 0.2),
        ],
        "Weathered mineral variations",
    )
    dark = mix(dark, (1.16, 0.61, 0.36, 1), theia, "MULTIPLY")
    dark = mix(dark, (0.14, 0.066, 0.038, 1), iron)
    dark = mix(dark, (0.19, 0.04, 0.009, 1), mul(0.6, melt))

    bump = node("ShaderNodeBump", "Cooled rock")
    put(bump.inputs["Height"], sub(add(mountains, mul(fine, 0.194)), mul(crack, 0.066)))
    put(bump.inputs["Distance"], 0.0028 if rock else 0.016)
    put(bump.inputs["Strength"], sub(0.59, mul(melt, 0.36)))
    bs = node("ShaderNodeBsdfPrincipled")
    put(bs.inputs["Base Color"], dark)
    put(bs.inputs["Roughness"], sub(0.68, mul(melt, 0.39)))
    put(bs.inputs["Metallic"], scale(iron, 0.37, 0.084))
    put(bs.inputs["Normal"], bump.outputs[0])
    put(bs.inputs["Specular IOR Level"], 0.31)
    strength = select(0.3, 0.36, 0.29, 0.028) if rock else select(1.02, 0.79, 0.63, 0.41)
    if rock:
        strength = mul(strength, scale(heat, 0.83, 0.043) if i == 4 else scale(heat, 1.0, 0.46))
    else:
        if i != 1:
            strength = mul(strength, scale(heat, 0.41 if i != 4 else 0.30, 0.72))

        geo = node("ShaderNodeNewGeometry")
        graze = inv(
            math1("ABSOLUTE", vop("DOT_PRODUCT", geo.outputs["Normal"], geo.outputs["Incoming"]))
        )
        atmosphere = math1("POWER", graze, 4.1)
        horizon = mix((0.022, 0.097, 0.261, 1), (0.042, 0.018, 0.008, 1), theia)
        fire = mix(fire, horizon, atmosphere, "ADD")
    put(bs.inputs["Emission Color"], fire)
    put(bs.inputs["Emission Strength"], strength)
    put(out.inputs["Surface"], bs.outputs[0])
    return mat


def build_shapes():
    for nm, ro in [("body", False), ("rocks", True)]:
        file = ROOT / "assets" / f"{nm}{i}.npz"
        if not file.exists() and ro:
            continue
        with np.load(file) as data:
            if not len(data["verts"]):
                continue
            ob = mesh_obj(
                "Dense fluid • isosurface" if not ro else "Ejecta • rendered fragments",
                data["verts"],
                data["faces"],
                True,
            )
            for name, k in [
                ("SpecificEnergy", "u"),
                ("Theia", "theia"),
                ("Iron", "iron"),
                ("Density", "rho"),
            ]:
                attr(ob, name, data[k] / 1e6 if k == "u" else data[k])
            ob.data.materials.append(volcanic(ro))
            print("Geometry", nm, len(ob.data.vertices), len(ob.data.polygons), flush=True)


def composite():
    sc.use_nodes = True
    begin(sc.node_tree)
    image = node("CompositorNodeRLayers").outputs["Image"]
    for s, t, weight in [(0.083, 1.66, 0.213), (0.40, 2.32, 0.18)]:
        glow = node("CompositorNodeGlare", "Halation", glare_type="FOG_GLOW", quality="HIGH")
        for k, v in [("Image", image), ("Size", s), ("Strength", weight), ("Threshold", t)]:
            put(glow.inputs[k], v)
        image = glow.outputs[0]
    put(node("CompositorNodeComposite").inputs[0], image)


def atmosphere(center, radius, height, amount, shade):

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=192, ring_count=96, radius=radius + height * 5, location=tuple(center)
    )
    o = bpy.context.object
    o.name = "Silicate limb"
    for p in o.data.polygons:
        p.use_smooth = True
    visibility(o)
    m, out = material("Thin optical limb")
    g = node("ShaderNodeNewGeometry")
    inc = g.outputs["Incoming"]
    n = g.outputs["Normal"]
    ang = vop("DOT_PRODUCT", n, inc)
    perp = math1("SQRT", math1("MAXIMUM", 0, inv(mul(ang, ang))))
    distance = scale(perp, radius + height * 5, -radius)
    d = math1("MAXIMUM", 0.0, scale(distance, 1 / height))
    halo = math1("EXPONENT", mul(d, -1.14))
    haze = smooth(distance, -height * 9, height * 0.4)
    lit = scale(
        vop("DOT_PRODUCT", n, tuple((-0.83 * X + 0.62 * Y - 0.13 * Z).normalized())),
        0.6,
        0.395,
        True,
    )
    strength = mul(
        mul(mul(halo, haze), scale(lit, amount, amount * 0.075)), math1("GREATER_THAN", ang, 0.001)
    )
    em = node("ShaderNodeEmission")
    put(em.inputs[0], shade)
    put(em.inputs[1], strength)
    both = node("ShaderNodeAddShader")
    put(both.inputs[0], node("ShaderNodeBsdfTransparent").outputs[0])
    put(both.inputs[1], em.outputs[0])
    put(out.inputs[0], both.outputs[0])
    o.data.materials.append(m)


def extra():
    with np.load(ROOT / "assets" / f"sph{i}.npz") as data:
        if i == 1:
            a = data["xyz"]
            w = data["mass"]
            center = np.average(a[data["body"] == 0], axis=0, weights=w[data["body"] == 0])
            atmosphere(center, 1.0, 0.018, 0.68, (0.15, 0.49, 1.0, 1.0))
        else:
            debris(data)


def haze_volume(pts, radius, density, tint, warmth, voxel=0.022):
    if args.no_mist or len(pts) == 0:
        return
    mesh = bpy.data.meshes.new("Kernel samples")
    mesh.vertices.add(len(pts))
    mesh.vertices.foreach_set("co", np.ascontiguousarray(pts, dtype="f4").ravel())
    mesh.update()
    o = obj("Silicate vapour", mesh)
    m, out = material("Clouds • irradiated silicates")
    vol = node("ShaderNodeVolumePrincipled")
    xyz = node("ShaderNodeNewGeometry").outputs["Position"]
    core = node("ShaderNodeVolumeInfo").outputs["Density"]
    a = noise(xyz, 3.7, 4, 0.54, 0.18)
    b = noise(xyz, 14.0, 3, 0.58, 0.04)
    lobe = mul(scale(smooth(add(a, scale(b, 0.48, -0.24)), 0.28, 0.71), 1.52, 0.08), core)
    put(vol.inputs["Density Attribute"], "")
    put(vol.inputs["Density"], mul(lobe, density))
    put(vol.inputs["Color"], (0.42, 0.21, 0.11, 1))
    put(vol.inputs["Anisotropy"], 0.15)
    put(vol.inputs["Emission Strength"], mul(lobe, warmth))
    put(vol.inputs["Emission Color"], tint)
    put(out.inputs["Volume"], vol.outputs[0])
    o.data.materials.append(m)

    ng = bpy.data.node_groups.new("Kernel density", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    begin(ng)
    source = node("NodeGroupInput")
    sample = node("GeometryNodeMeshToPoints")
    put(sample.inputs["Mesh"], source.outputs[0])
    fog = node("GeometryNodePointsToVolume", resolution_mode="VOXEL_SIZE")
    put(fog.inputs["Points"], sample.outputs[0])
    put(fog.inputs["Density"], 0.075)
    put(fog.inputs["Radius"], radius)
    put(fog.inputs["Voxel Size"], voxel)
    mat = node("GeometryNodeSetMaterial")
    put(mat.inputs["Geometry"], fog.outputs[0])
    put(mat.inputs["Material"], m)
    put(node("NodeGroupOutput").inputs[0], mat.outputs[0])
    o.modifiers.new("Impactor vapor density", "NODES").node_group = ng


def sparks(xyz, flow, width, lum, names):

    if len(xyz) == 0:
        return
    direction = flow / (np.linalg.norm(flow, axis=-1, keepdims=True) + 1e-15)
    side = np.cross(direction, np.asarray(Z))
    side /= np.linalg.norm(side, axis=1)[:, None] + 1e-9
    side2 = np.cross(direction, side)
    n = len(xyz)
    radius = width[:, None]
    sides = np.stack((side, side2, -side, -side2), axis=1)
    vv = np.concatenate(
        [
            xyz[:, None] + radius[:, None] * sides,
            (xyz - flow)[:, None],
            (xyz + radius * direction)[:, None],
        ],
        1,
    )
    tri = np.array(
        [[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 0, 5], [0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0]]
    )
    ff = (tri[None] + 6 * np.arange(n)[:, None, None]).reshape(-1, 3)
    sp = mesh_obj(names, vv.reshape(-1, 3), ff)
    attr(sp, "Luminance", np.outer(lum, [1, 1, 1, 1, 0.01, 1]).ravel())
    m, out = material("Cooling sparks")
    em = node("ShaderNodeEmission")
    v = get("Luminance")
    put(em.inputs["Color"], mix((1, 0.094, 0.009, 1), (1, 0.56, 0.185, 1), smooth(v, 0.8, 8.0)))
    put(em.inputs["Strength"], v)
    put(out.inputs[0], em.outputs[0])
    sp.data.materials.append(m)
    visibility(sp)


def debris(data):
    xyz, vel = data["xyz"], data["vel"]
    active = (~data["cover"]) & (np.linalg.norm(xyz, axis=1) < (11.0 if i == 4 else 4.1))
    rng = np.random.default_rng(43291 + i)
    if i == 4:

        count = np.where(data["disk"], 294, 5)
        q = np.repeat(np.flatnonzero(active), count[active])
        n = len(q)
        d = data["disk"][q]
        timeband = rng.normal(size=(n, 1)) * np.where(d[:, None], 640.0, 94.0)
        dust = xyz[q] + vel[q] * timeband + rng.normal(0, 0.043, (n, 3))
        dustflow = vel[q] * (rng.random((n, 1)) ** 4 * 113 + 2.2)
        width = 0.00142 + 0.00235 * rng.random(n) ** 5
        flux = np.where(d, 1.0, 0.072) * (0.29 + 9 * rng.random(n) ** 9)
        sparks(dust, dustflow, width, flux, "Orbital dust • sampled velocities")

        pick = np.flatnonzero(active & (np.linalg.norm(xyz, axis=1) < 4.1))
        sel = np.repeat(pick, 2)
        mist = xyz[sel] + rng.normal(0, 0.066, (len(sel), 3))
        haze_volume(mist, 0.188, 1.35, (1.0, 0.189, 0.041, 1), 0.086, 0.044)
        selectdust = d & (np.linalg.norm(dust, axis=1) < 7.8)
        haze_volume(dust[selectdust][::12], 0.165, 0.72, (1.0, 0.226, 0.039, 1), 0.58, 0.039)
        lamp("Reflected light from the remnant", (0.15, 0.1, 0.03), 49.0, (1.0, 0.16, 0.035), 1.4)
        return
    q = np.repeat(np.flatnonzero(active), 310 if i == 2 else 220)
    n = len(q)
    reach = rng.normal(0, 1, (n, 1)) * (84.0 if i == 2 else 147.0)
    v = vel[q]
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    turbulence = rng.normal(0, 1, (n, 3)) * 0.19 * norm
    dust = xyz[q] + reach * (v + turbulence) + rng.normal(0, 0.048, (n, 3))
    width = 0.00031 + 0.00199 * (rng.random(n) ** 6)
    flow = (v + turbulence) * (rng.random((n, 1)) ** 4 * 24 + 1.01)
    radiance = (0.06 + 13 * rng.random(n) ** 4) * np.clip(0.35 + data["du"][q] * 0.12, 0.3, 1.2)
    sparks(dust, flow, width, radiance, "Droplets • projected splash")
    sel = np.repeat(np.flatnonzero(active), 8)
    cloud = (
        xyz[sel] + rng.normal(0, 0.053, (len(sel), 3)) + vel[sel] * rng.normal(0, 69, (len(sel), 1))
    )
    haze_volume(cloud, 0.148, 2.75, (1, 0.155, 0.03, 1), 0.8 if i == 2 else 0.61, 0.022)

    cand = np.flatnonzero(active)
    dist = xyz[cand]
    w = np.maximum(data["du"][cand], 0.15)
    seeds = [np.argmax(w)]
    for j in range(5):
        d = np.linalg.norm(dist[:, None] - dist[seeds][None], axis=-1).min(axis=1)
        seeds.append(np.argmax(d * np.sqrt(w)))
    for k in seeds:
        lamp("Reflected lava glow", dist[k], 6 if i == 2 else 9, (1.0, 0.155, 0.031), 0.26)
    if i == 3:
        lamp("Plume illumination", (0.24, 1.78, 0.39), 9, (1.0, 0.22, 0.034), 0.38)


def arrange(tree):
    if not tree:
        return
    from collections import defaultdict

    levels = {n: 0 for n in tree.nodes}
    for s in range(len(tree.nodes)):
        change = False
        for link in tree.links:
            if levels[link.from_node] <= levels[link.to_node]:
                levels[link.from_node] = 1 + levels[link.to_node]
                change = True
        if not change:
            break
    used = defaultdict(int)
    for n, depth in levels.items():
        n.location = (-depth * 355, -used[depth])
        used[depth] += (
            810
            if "Principled" in n.bl_idname
            else (
                470
                if n.bl_idname
                in [
                    "ShaderNodeTexNoise",
                    "ShaderNodeTexVoronoi",
                    "ShaderNodeMapRange",
                    "CompositorNodeGlare",
                ]
                else 332
            )
        )
        if hasattr(n, "select"):
            n.select = False


sky()
build_shapes()
extra()
composite()
sph = np.load(ROOT / "assets" / f"sph{i}.npz")
sc["model_seconds"] = float(sph["t"])
sc["seconds_from_nominal_contact"] = float(sph["t"] - sph["contact"])
sc["particles"] = 22000
sc["units"] = "1 Blender unit = 6371000 m"
sc["source"] = "T5 high • SI • 22000 particles"
sc["visualization"] = "Point-specific energy change, procedural cracks and dust. Display only."
sc.name = select("01 Approach", "02 Contact", "03 Maximum ejecta", "04 Disk at 12 hours")
for block in list(bpy.data.materials) + [sc, sc.world]:
    arrange(block.node_tree)
for group in bpy.data.node_groups:
    arrange(group)
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 0
            space.overlay.show_overlays = False
            space.clip_end = 400.0
if args.save:
    path = sc.render.filepath
    sc.render.filepath = f"//{args.output}-{i}.png"
    bpy.ops.wm.save_as_mainfile(
        filepath=str(out / f"scene-{i}.blend"), compress=True, relative_remap=False
    )
    sc.render.filepath = path
print("SCENE READY", time.monotonic() - start, flush=True)
bpy.ops.render.render(write_still=True)
print("COMPLETE", i, sc.render.resolution_x, time.monotonic() - start, flush=True)
