import bpy


def build_section() -> bpy.types.Material:

    material = bpy.data.materials.new("Orbital section • silicates and iron")
    material.use_nodes = True
    material.cycles.emission_sampling = "NONE"
    tree = material.node_tree
    tree.nodes.clear()
    rows = {}

    def node(kind, inputs=(), label="", **options):
        n = tree.nodes.new("ShaderNode" + kind)
        n.label = label
        for key, value in options.items():
            setattr(n, key, value)
        x = 0
        sockets = inputs.items() if isinstance(inputs, dict) else enumerate(inputs)
        for key, val in sockets:
            if isinstance(val, bpy.types.NodeSocket):
                tree.links.new(val, n.inputs[key])
                x = max(x, int(val.node.location.x) + 320)
            else:
                n.inputs[key].default_value = val
        n.location = (x, rows.get(x, 0))
        rows[x] = n.location.y - (480 if kind in ("TexNoise", "MapRange") else 320)
        n.select = False
        return n

    def field(name):
        return node("Attribute", label=name, attribute_name=name).outputs["Fac"]

    def math(op, *args):
        return node("Math", args, operation=op).outputs[0]

    def add(a, b):
        return math("ADD", a, b)

    def scale(a, factor, offset):
        return math("MULTIPLY_ADD", a, factor, offset)

    def smooth(x, lo, hi):
        return node(
            "MapRange", (x, lo, hi, 0.0, 1.0), interpolation_type="SMOOTHSTEP", clamp=True
        ).outputs[0]

    def offset(position, axis, amount):
        delta = node("VectorMath", {0: axis, "Scale": amount}, operation="SCALE")
        return node("VectorMath", (position, delta.outputs[0]), operation="ADD").outputs[0]

    def noise(p, size, detail, distortion, label):
        return node(
            "TexNoise",
            {
                "Vector": p,
                "Scale": size,
                "Detail": detail,
                "Roughness": 0.53,
                "Distortion": distortion,
            },
            label,
            noise_dimensions="2D",
        ).outputs["Fac"]

    def palette(value, name, stops):
        n = node("ValToRGB", (value,), name)
        points = n.color_ramp.elements
        points.remove(points[-1])
        for i, (pos, r, g, b) in enumerate(stops):
            p = points.new(pos) if i else points[0]
            p.position = pos
            p.color = (r, g, b, 1.0)
        return n.outputs["Color"]

    def blend(a, b, fac):
        return node("MixRGB", (fac, a, b)).outputs["Color"]

    iron = field("Iron")
    theia = field("Theia")
    layer = field("Layer")
    density = smooth(field("Density"), 1800.0, 12800.0)

    du = math("MAXIMUM", field("SpecificEnergy"), 0.0)
    heat = math("DIVIDE", du, add(du, 2.0))

    pos = node("NewGeometry").outputs["Position"]
    shift = scale(layer, 0.031, scale(heat, 0.14, scale(density, 0.43, 0.0)))
    drift = noise(offset(pos, (-0.42, 0.89, 0.0), shift), 2.7, 3.0, 0.38, "Circulation")
    fine = noise(offset(pos, (0.19, 0.13, 0.0), drift), 15.0, 2.0, 0.0, "Sheared melt")
    phase = scale(drift, 21.0, scale(fine, 3.5, scale(shift, 14.0, 0.0)))
    veins = smooth(math("SINE", phase), 0.34, 0.99)

    bias = -(1.4 * 0.5 + 0.86 * 0.5 + 0.27 * 0.3)
    flow = scale(drift, 1.4, scale(fine, 0.86, scale(veins, 0.27, bias)))

    outer = smooth(layer, 2.13, 3.55)
    tone = scale(flow, 0.56, scale(outer, 0.31, scale(heat, 0.16, 0.335)))
    earth = palette(
        tone,
        "Terrestrial silicates",
        [
            (0.0, 0.004, 0.015, 0.047),
            (0.29, 0.008, 0.053, 0.133),
            (0.52, 0.008, 0.157, 0.297),
            (0.76, 0.020, 0.365, 0.497),
            (1.0, 0.177, 0.755, 0.697),
        ],
    )
    impactor = palette(
        tone,
        "Theia silicates",
        [
            (0.0, 0.106, 0.009, 0.003),
            (0.35, 0.409, 0.045, 0.006),
            (0.60, 0.754, 0.107, 0.010),
            (0.86, 1.51, 0.295, 0.031),
            (1.0, 2.50, 0.620, 0.082),
        ],
    )
    mantle = blend(earth, impactor, theia)
    front = scale(flow, 0.32, scale(smooth(iron, 0.06, 0.46), 0.24, heat))
    melt = palette(
        front,
        "Incandescent silicates",
        [
            (0.20, 0.21, 0.007, 0.001),
            (0.48, 0.85, 0.047, 0.002),
            (0.75, 2.2, 0.238, 0.014),
            (1.0, 3.9, 0.770, 0.071),
        ],
    )
    mantle = blend(mantle, melt, smooth(front, 0.23, 0.74))

    inner = math("SUBTRACT", 1.0, smooth(layer, 0.38, 0.73))
    metal = scale(density, 0.17, scale(heat, 0.13, 0.19))
    metal = scale(flow, 0.54, scale(inner, 0.48, metal))
    core = palette(
        metal,
        "Iron • relative radiance",
        [
            (0.0, 1.87, 0.550, 0.035),
            (0.29, 2.88, 1.05, 0.071),
            (0.51, 3.85, 1.71, 0.182),
            (0.76, 5.05, 2.97, 0.990),
            (1.0, 6.20, 4.52, 2.46),
        ],
    )
    color = blend(mantle, core, smooth(iron, 0.37, 0.62))

    camera = node("LightPath").outputs["Is Camera Ray"]
    emission = node("Emission", (color, camera))
    node("OutputMaterial", {"Surface": emission.outputs[0]})
    return material
