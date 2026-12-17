import os, sys, time, struct, math, argparse
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from timeline import timeline, COUNT, FPS
from cameras import pose

ap = argparse.ArgumentParser()
ap.add_argument("--frames", default="")
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=COUNT)
ap.add_argument("--out", default="png")
ap.add_argument("--force", action="store_true")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
dest = root / args.out
dest.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = 960
sc.render.resolution_y = 540
sc.render.resolution_percentage = 100
sc.render.fps = 24
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.compression = 16
sc.render.use_compositing = False
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.display.render_aa = "FXAA"
sty = sc.display.shading
sty.color_type = "VERTEX"
sty.light = "FLAT"
sty.show_shadows = False
sty.show_cavity = False
sty.show_specular_highlight = False
sty.show_object_outline = False
sc.world = bpy.data.worlds.new("Night")
sc.world.color = (0.0021, 0.0045, 0.0108)
sty.background_type = "WORLD"
cam = bpy.data.objects.new("Orbit", bpy.data.cameras.new("Previs"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.rotation_mode = "QUATERNION"
cam.data.sensor_width = 36
cam.data.clip_start = 0.018
cam.data.clip_end = 175.0
rng = np.random.default_rng(5891)
sph = np.load(root / "constants.npz")
origin = sph["theia"]
fe = sph["fe"]
mass = sph["mass"]
noise = rng.random((len(mass), 8)).astype("f4")
stars = rng.normal(size=(24300, 3)).astype("f4")
stars /= np.linalg.norm(stars, axis=1)[:, None]
spectra = rng.random((len(stars), 3)).astype("f4")
cl = lambda x: np.clip(x, 0, 1)


def smooth(x):
    a = cl(x)
    return a * a * (3 - 2 * a)


def rgb(r, g, b):
    return np.asarray([r, g, b], dtype="f4")


def mix(a, b, q):
    return a + (b - a) * q[:, None]


def unit(x):
    return x / (np.linalg.norm(x, axis=1)[:, None] + 1.0e-8)


def shade(v, n, camera, rot, shot, t):

    x = v[:, :3]
    b = cl(v[:, 3])
    metal = cl(v[:, 4])
    du = v[:, 5]
    layer = v[:, 6]
    rough = v[:, 7]
    cut = v[:, 8]
    eye = unit(camera - x)
    sun = rot.T @ rgb(-0.766, 0.628, 0.143)
    nd = n @ sun
    rim = cl(1 - (eye * n).sum(1))
    shade = 0.049 + 1.02 * smooth((nd + 0.16) / 1.17)

    ridge = np.sin(rough * 52 + np.sin(rough * 22 + layer * 4.2) * 2.65 + 7 * layer)
    grain = cl(0.49 + rough * 1.76 + 0.062 * ridge + 0.025 * np.cos(rough * 114 + layer * 16))
    cold = mix(rgb(0.011, 0.053, 0.163), rgb(0.107, 0.405, 0.575), grain)
    warm = mix(rgb(0.285, 0.036, 0.009), rgb(0.96, 0.334, 0.049), grain)
    base = mix(cold, warm, b)

    base += rgb(0.078, 0.115, 0.154) * ((1 - b) * smooth((layer - 2.65) * 1.45))[:, None]
    base = mix(base, rgb(0.61, 0.22, 0.07), metal)
    light = base * shade[:, None]
    fresnel = (rim**3.4) * (0.30 + 0.76 * cl(nd + 0.32))
    light += mix(rgb(0.117, 0.426, 0.736), rgb(0.67, 0.302, 0.069), b) * fresnel[:, None]
    half = unit(eye + sun)
    light += rgb(0.19, 0.23, 0.24) * (cl((n * half).sum(1)) ** 19)[:, None]
    hot = smooth((du - 0.33) / (2.27 + 3.95 * min(1.0, max(0.0, (t - 4450) / 7500.0))))
    contact = 4 * b * (1 - b)
    level = cl(0.86 * hot + 0.53 * contact)
    cooling = min(1.0, max(0.0, (t - 4700) / 1000))
    cooling *= cooling * (3 - 2 * cooling)
    if cooling > 0:
        level *= 1 + cooling * (
            -0.73 + 0.57 * math.exp(-max(0.0, t - 5200) / 3400.0) + 0.16 * smooth((du - 6.2) / 4.8)
        )
    fire = mix(rgb(0.89, 0.14, 0.026), rgb(1.5, 0.93, 0.57), level**2)
    if cooling > 0:
        fire *= (1 + cooling * 0.86 * (-0.92 + 0.90 * shade + 0.14 * ridge))[:, None]
    light = mix(light, fire, level)
    if cooling > 0:
        light += cooling * 0.17 * base * shade[:, None] * hot[:, None]
    if shot == 6:

        oil = mix(rgb(0.014, 0.153, 0.348), rgb(0.032, 0.498, 0.635), cl((layer - 2) * 0.64))
        oil = mix(oil, rgb(1.0, 0.37, 0.055), b)
        oil *= ((0.85 + 0.16 * grain) * (0.89 + 0.11 * np.cos(np.minimum(layer, 7) * 5.6)))[:, None]
        oil = mix(oil, rgb(1.0, 0.82, 0.37), smooth((metal - 0.29) * 2.7))
        oil = mix(oil, rgb(1.0, 0.968, 0.755), cl((0.56 - layer) * 1.7))
        light = mix(light, oil, cut)
    return light


def fragments(a, t, rot, camera):

    idx = a[:, 8].astype(int)
    pos = a[:, :3]
    vel = a[:, 3:6]
    b = origin[idx]
    m = mass[idx]
    rand = noise[idx]
    vdir = unit(vel)
    y = unit(np.cross(vdir, rand[:, :3] - 0.5))
    z = np.cross(vdir, y)
    rad = np.cbrt(m / 3550 * 0.2387) * (0.50 + 0.44 * rand[:, 3])
    rad *= cl((1.06 - a[:, 7]) * 1.63) ** 0.48
    out = (
        smooth((t - 5000) / 5200)
        if isinstance(t, np.ndarray)
        else min(1.0, max(0.0, (t - 5000) / 5200))
    )
    rad *= 1.0 - 0.51 * out
    delta = pos - camera
    depth = -(delta @ rot[2])
    rad *= smooth((depth - 0.22) / 0.82)
    pick = (rad > 0.00048) & (depth > 0)
    pos = pos[pick]
    rad = rad[pick]
    b = b[pick]
    idx = idx[pick]
    if not len(idx):
        return

    size = rad.copy()
    er = a[pick, 6]
    if t > 3000:
        A = noise[idx]
        vv = vdir[pick]
        yy = y[pick]
        zz = z[pick]
        gap = 0.016 + size * (1.5 + 1.8 * A[:, 4])
        pos = np.concatenate(
            [
                pos,
                pos + gap[:, None] * (vv + yy * (2 * A[:, 0:1] - 1)),
                pos - gap[:, None] * (0.8 * vv + zz * (2 * A[:, 2:3] - 1)),
            ]
        )
        rad = np.concatenate(
            [size * 0.72, size * (0.23 + 0.2 * A[:, 5]), size * (0.16 + 0.18 * A[:, 2])]
        )
        vdir = np.tile(vv, (3, 1))
        y = np.tile(yy, (3, 1))
        z = np.tile(zz, (3, 1))
        idx = np.tile(idx, 3)
        b = np.tile(b, 3)
        er = np.tile(er, 3)
        pick = slice(None)
    dirs = np.stack(
        [
            vdir[pick] * 1.94,
            -vdir[pick] * 0.77,
            y[pick] * 0.97,
            -y[pick] * 0.78,
            z[pick] * 0.94,
            -z[pick] * 0.79,
        ],
        1,
    )
    xyz = pos[:, None] + rad[:, None, None] * dirs
    f = np.array(
        [[0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5]],
        dtype="i4",
    )
    fs = f[None] + 6 * np.arange(len(idx), dtype="i4")[:, None, None]
    color = mix(rgb(0.15, 0.49, 0.71), rgb(0.97, 0.35, 0.053), b)
    energy = cl(er / 5.4)
    color = mix(color, rgb(1.0, 0.76, 0.39), 0.51 * energy)
    color *= ((0.56 + 0.54 * noise[idx, 6]) * (1 - 0.23 * out))[:, None]
    light = np.maximum(0.0, dirs @ (rot.T @ rgb(-0.74, 0.61, 0.33)))
    color = color[:, None, :] * (0.29 + 0.85 * light[:, :, None])
    return xyz.reshape(-1, 3), fs.reshape(-1, 3), color.reshape(-1, 3)


def sky(rot, eye, fov):
    x, y, z = stars @ rot[0], stars @ rot[1], -(stars @ rot[2])
    seen = (z > 0) & (abs(x) < 0.51 * z * fov) & (abs(y) < 0.29 * z * fov)
    pos = stars[seen] * 85 + eye
    q = spectra[seen]
    radius = (0.40 + 0.68 * q[:, 0] ** 4) * fov * 85.0 / 960.0
    offsets = np.asarray([-rot[0] - rot[1], rot[0] - rot[1], rot[0] + rot[1], rot[1] - rot[0]])
    xyz = pos[:, None, :] + radius[:, None, None] * offsets[None]
    f = (
        np.array([[0, 1, 2], [0, 2, 3]], dtype="i4")[None]
        + 4 * np.arange(len(pos), dtype="i4")[:, None, None]
    )
    light = (
        mix(rgb(0.53, 0.72, 1), rgb(1, 0.86, 0.58), q[:, 1])
        * (0.020 + 0.124 * q[:, 0] ** 6)[:, None]
    )
    return xyz.reshape(-1, 3), f.reshape(-1, 3), np.repeat(light, 4, axis=0)


def mesh(name, v, f, color, ob=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.ascontiguousarray(v[:, :3], dtype="f4").ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(len(f), dtype="i4") * 3)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), dtype=bool))
    me.update(calc_edges=True)
    if color is None:
        normal = np.empty((len(v), 3), "f4")
        me.vertices.foreach_get("normal", normal.ravel())
        color = shade(v, normal, eye, rot, shot, t)
    ca = me.color_attributes.new(name="Surface", type="FLOAT_COLOR", domain="POINT")
    me.color_attributes.active_color = ca
    rgba = np.ones((len(v), 4), "f4")
    rgba[:, :3] = color
    ca.data.foreach_set("color", rgba.ravel())
    me.update()
    if ob is None:
        ob = bpy.data.objects.new(name, me)
        sc.collection.objects.link(ob)
    else:
        prev = ob.data
        ob.data = me
        ob.hide_render = False
        bpy.data.meshes.remove(prev)
    return ob


ob = debris = background = None
order = (
    map(int, args.frames.split(",")) if args.frames else range(args.start, args.end, args.stride)
)
n = 0
start = time.monotonic()
for k in order:
    out = dest / f"{k:04d}.png"
    if out.exists() and not args.force:
        continue
    shot, u, t = timeline(k)
    path = root / "geo" / f"{k:04d}.dat"
    for wait in range(600):
        if path.exists():
            break
        time.sleep(0.25)
    buf = path.read_bytes()
    nv, nf, nd, stamp = struct.unpack_from("<iiid", buf)
    assert abs(stamp - t) < 0.00001
    v = np.frombuffer(buf, "f4", nv * 9, 20).reshape(nv, 9)
    f = np.frombuffer(buf, "i4", nf * 3, 20 + 36 * nv).reshape(nf, 3)
    a = np.frombuffer(buf, "f4", nd * 9, 20 + 36 * nv + 12 * nf).reshape(nd, 9)
    eye, rot, fov = pose(k)
    eye = eye.astype("f4")
    rot = rot.astype("f4")
    cam.data.lens = 36 / fov
    cam.location = eye
    cam.rotation_quaternion = Matrix(rot.T.tolist()).to_quaternion()
    ob = mesh("SPH", v, f, None, ob)
    rock = fragments(a, t, rot, eye) if nd else None
    if rock:
        debris = mesh("Ejecta", *rock, debris)
    elif debris:
        debris.hide_render = True
    background = mesh("Stars", *sky(rot, eye, fov), background)
    temp = out.with_suffix(".work.png")
    sc.render.filepath = str(temp)
    bpy.ops.render.render(write_still=True)
    temp.replace(out)
    n += 1
    if n == 1 or n % 48 == 0:
        print("PROGRESS", n, k, round(time.monotonic() - start, 2), flush=True)
print("DONE", n, time.monotonic() - start, flush=True)
