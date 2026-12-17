from pathlib import Path
import os, sys, math, json, time, argparse, traceback
import bpy
import numpy as np
from mathutils import Vector, Matrix

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from flow import pose, arrays, texcoords, ejecta, pc, random, normalized, ease, source
from section import build_section
import materials as M
from materials import mesh_obj, attr, obj, visibility, put, node, material

cli = argparse.ArgumentParser()
cli.add_argument("--width", type=int, default=1920)
cli.add_argument("--samples", type=int, default=24)
cli.add_argument("--gpu", type=int, default=0)
cli.add_argument("--test", default="")
cli.add_argument("--mist", type=int, default=1)
cli.add_argument("--backend", default="OPTIX")
opt = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for backend in (opt.backend, "CUDA"):
    prefs.compute_device_type = backend
    prefs.refresh_devices()
    gpus = [d for d in prefs.devices if d.type == backend]
    if len(gpus) > opt.gpu:
        break
if len(gpus) <= opt.gpu:
    raise RuntimeError("No GPU")
for d in prefs.devices:
    d.use = d.id == gpus[opt.gpu].id and d.type == backend
print("DEVICE", [(d.name, d.type, d.id) for d in prefs.devices if d.use], flush=True)
sc.cycles.device = "GPU"
sc.render.use_persistent_data = True
sc.render.fps = 30
sc.cycles.samples = opt.samples
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPTIX" if backend == "OPTIX" else "OPENIMAGEDENOISE"
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.048
sc.cycles.adaptive_min_samples = min(6, opt.samples)
sc.cycles.max_bounces = 2
sc.cycles.diffuse_bounces = 1
sc.cycles.glossy_bounces = 1
sc.cycles.volume_bounces = 0
sc.cycles.transparent_max_bounces = 5
sc.cycles.sample_clamp_indirect = 2.8
sc.cycles.volume_step_rate = 1.55
sc.cycles.volume_max_steps = 72
sc.cycles.blur_glossy = 1.0
sc.cycles.seed = 839
sc.render.resolution_x = opt.width
sc.render.resolution_y = opt.width * 9 // 16
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.color_depth = "8"
sc.render.image_settings.compression = 12
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.49
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new("Stellar background")
sc.world.use_nodes = True
M.begin(sc.world.node_tree)
wo = node("ShaderNodeOutputWorld")
bg = node("ShaderNodeBackground")
sky = M.noise(node("ShaderNodeTexCoord").outputs["Normal"], 4, 6, 0.58, 0.42)
put(
    bg.inputs[0],
    M.ramp(
        sky,
        [
            (0.22, 0.00055, 0.0007, 0.0017),
            (0.48, 0.002, 0.0037, 0.008),
            (0.72, 0.011, 0.02, 0.036),
            (0.9, 0.019, 0.025, 0.043),
        ],
    ),
)
put(wo.inputs["Surface"], bg.outputs[0])
M.composite(sc)


def sun(name, coordinates, energy, color, angle=6):
    axis = (axes @ np.array(coordinates)).tolist()
    d = bpy.data.lights.new(name, "SUN")
    o = obj(name, d)
    o.rotation_euler = (-Vector(axis)).to_track_quat("-Z", "Y").to_euler()
    d.energy = energy
    d.color = color
    d.angle = math.radians(angle)


def lamp(pos, power, col, radius):
    l = bpy.data.lights.new("Hot silicate", "POINT")
    ob = obj("Melt", l)
    ob.location = pos
    l.energy = power
    l.shadow_soft_size = radius
    l.color = col


rng = np.random.default_rng(614512)
directions = normalized(rng.normal(size=(81000, 3)))
stars = rng.random((len(directions), 3))
cloudrng = np.random.default_rng(188)
basegrain = cloudrng.normal(size=(133, 3)).astype("f4")


def sky_mesh():
    z = -(directions @ axes[:, 2])
    take = (
        (z > 0)
        & (abs(directions @ axes[:, 0]) < 0.52 * z * fov)
        & (abs(directions @ axes[:, 1]) < 0.3 * z * fov)
    )
    r = stars[take]
    pos = eye + directions[take] * 122
    radii = 122 * (0.000125 + 0.000317 * r[:, 0] ** 6)
    poly = np.vstack(
        [
            np.zeros(3),
            -axes[:, 0] - axes[:, 1],
            axes[:, 0] - axes[:, 1],
            axes[:, 0] + axes[:, 1],
            axes[:, 1] - axes[:, 0],
        ]
    )
    vv = pos[:, None] + poly[None] * radii[:, None, None]
    ff = (
        np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]])[None]
        + np.arange(len(pos))[:, None, None] * 5
    )
    o = mesh_obj("Stars", vv.reshape(-1, 3), ff.reshape(-1, 3), False)
    attr(o, "flux", np.outer(0.105 + r[:, 0] ** 11 * 2.6, [1, 0, 0, 0, 0]).ravel())
    attr(o, "hue", np.repeat(r[:, 1], 5))
    m, out = material("Distant stars")
    em = node("ShaderNodeEmission")
    put(em.inputs[0], M.mix((0.46, 0.66, 1, 1), (1, 0.72, 0.47, 1), M.get("hue")))
    put(em.inputs[1], M.get("flux"))
    put(out.inputs[0], em.outputs[0])
    o.data.materials.append(m)
    visibility(o)


def tails(a, result, t, shot):
    vv, ff, par, ids, opacity, fwd, side, el = result
    ob = mesh_obj("Shattered silicates", vv, ff, True)
    attr(ob, "Theia", pc[par, 1])
    attr(ob, "SpecificEnergy", np.maximum(0.01, a[par, 6]))
    ob.data.materials.append(M.rockmat())
    if shot == 6:
        return
    late = shot >= 7
    ids = ids[opacity > 0.07]
    if not len(ids):
        return
    p = a[ids, :3]
    vel = a[ids, 3:6]
    e = a[ids, 6]
    rad = np.linalg.norm(p, axis=1)
    h = np.clip(np.linalg.norm(np.cross(p, vel), axis=1) * 860, 0, 1)
    near = ease((rad - 1.1) / 1.05)
    w = near if late else np.ones(len(p))
    rep = 26 if late else 96

    j = np.repeat(np.arange(len(ids)), rep)
    r = basegrain[(np.arange(len(j)) % rep + ids[j]) % len(basegrain)]
    sig = (0.023 + 0.043 * near[j]) if late else np.full(len(j), 0.039)
    axis = vel[j] + r * 0.000115
    x = (
        p[j]
        + r * sig[:, None]
        + axis * r[:, 1, None] * ((90 + 340 * near[j, None]) if late else 82.0)
    )
    light = (0.26 + np.minimum(8.0, 1.12 * np.abs(r[:, 0]) ** 2.25)) * np.clip(
        e[j] * 0.22, 0.31, 1.2
    )
    if late:
        light *= 0.078 + 0.89 * w[j] * h[j]
    motion = axis * (3.0 + np.abs(r[:, 2, None]) * (25 if late else 5))
    size = (0.00063 if late else 0.00039) * (0.64 + np.minimum(abs(r[:, 1]) ** 1.74, 3.4))
    M.sparks(x, motion, size, light, "Droplets", axes[:, 2])
    if opt.mist:
        take = np.flatnonzero(
            (rad < (6.7 if late else 3.85)) & ((random[ids, 1] < 0.33) if late else True)
        )
        if len(take):
            ix = np.repeat(take, 3 if late else 6)
            rr = basegrain[(np.arange(len(ix)) % 6 + ids[ix]) % len(basegrain)]
            centers = (
                p[ix]
                + vel[ix] * rr[:, 1, None] * (150 if late else 72)
                + rr * (0.068 if late else 0.045)
            )
            M.haze_volume(
                centers,
                0.202 if late else 0.145,
                1.03 if late else 2.58,
                (1.0, 0.184, 0.042, 1),
                0.092 if late else 0.86,
                0.046 if late else 0.025,
            )


def clear_frame():
    bpy.data.batch_remove(ids=list(bpy.data.objects))
    trash = []
    for arr in (bpy.data.meshes, bpy.data.lights, bpy.data.cameras, bpy.data.node_groups):
        trash.extend([e for e in arr if e.users == 0])
    if trash:
        bpy.data.batch_remove(ids=trash)
    trash = [m for m in bpy.data.materials if m.users == 0]
    if trash:
        bpy.data.batch_remove(ids=trash)


def render(k, path):
    global eye, axes, fov
    tic = time.monotonic()
    clear_frame()
    shot, u, t, E, H, C, eye, rotation, fov = pose(k)
    axes = rotation.T
    M.i = 1 if shot <= 3 else 2 if shot == 4 else 3 if shot <= 6 else 4
    cam = obj("Orbital camera", bpy.data.cameras.new("Lens"))
    cam.location = eye
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = Matrix(axes.tolist()).to_quaternion()
    cam.data.lens = 36 / fov
    cam.data.sensor_width = 36
    cam.data.clip_start = 0.018
    cam.data.clip_end = 350.0
    sc.camera = cam
    sun(
        "Distant sun",
        M.select(
            (-0.76, 0.74, -0.24), (-0.8, 0.56, -0.24), (-0.74, 0.6, -0.1), (0.71, 0.44, -0.34)
        ),
        M.select(6.2, 4.7, 5.5, 8.6),
        (1, 0.85, 0.68),
        4.1,
    )
    sun("Cold sky", (0.24, 0.55, 0.56), 1.18, (0.37, 0.62, 1.0), 29)
    sun("Scattering rim", (0.6, 0.14, -0.81), 2.75, (0.46, 0.66, 1.0), 9)
    sky_mesh()
    v, f, a, cover = arrays(t, shot == 6)
    ob = mesh_obj("Dense material", v[:, :3], f)
    for l, j in [("Theia", 3), ("Iron", 4), ("SpecificEnergy", 5), ("Layer", 6), ("Density", 9)]:
        attr(ob, l, v[:, j])
    x = texcoords(v, E, H, C, t)
    al = ob.data.attributes.new("Advected", "FLOAT_VECTOR", "POINT")
    al.data.foreach_set("vector", np.ascontiguousarray(x, dtype="f4").ravel())
    ob.data.materials.append(M.volcanic())
    if shot == 6:
        ob.data.materials.append(build_section())
        ob.data.polygons.foreach_set(
            "material_index", np.ascontiguousarray((v[f, 8].sum(axis=1) > 1.5), dtype="i4")
        )
    ob.data.update()
    if shot <= 3:
        M.atmosphere(
            E,
            1.0,
            0.018,
            0.64 * (1 - ease((t - 2570) / 590)),
            (0.15, 0.49, 1.0, 1.0),
            *map(Vector, axes.T),
        )
    if t > 2860:
        rocks = ejecta(a, cover, t, shot == 6, eye, rotation, fov)
        if rocks:
            tails(a, rocks, t, shot)
        if shot != 6 and t < 5650:
            r = H - E
            unit = r / np.linalg.norm(r)
            for side in [-1.0, 1.0]:
                lamp(
                    E + 0.94 * unit + [0, 0, 0.47 * side],
                    10 * ease((t - 3090) / 330) * (1 - ease((t - 4320) / 1320)),
                    (1.0, 0.157, 0.025),
                    0.38,
                )
        if shot >= 7:
            lamp(E, 39.0, (1.0, 0.16, 0.035), 1.34)
    build = time.monotonic() - tic
    tmp = path.with_suffix(".work.png")
    sc.render.filepath = str(tmp)
    bpy.ops.render.render(write_still=True)
    tmp.replace(path)
    print("RENDER", k, round(build, 3), round(time.monotonic() - tic, 3), len(f), flush=True)


if opt.test:
    for k in map(int, opt.test.split(",")):
        render(k, root / "test" / f"{k:04d}.png")
else:
    q = root / "jobs" / str(opt.gpu)
    q.mkdir(exist_ok=True)
    while not (q / "stop").exists():
        tasks = sorted(q.glob("*.job"))
        if not tasks:
            time.sleep(0.22)
            continue
        for task in tasks:
            first, last = map(int, task.stem.split("-"))
            for k in range(first, last):
                if (q / "stop").exists():
                    sys.exit(0)
                path = root / "out" / f"{k:04d}.png"
                if not path.exists():
                    render(k, path)
            task.rename(task.with_suffix(".rendered"))
