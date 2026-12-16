# ClaudeView .blend exporter.
# Runs INSIDE Blender in background mode (no UI, no GPU needed):
#   blender -b scene.blend --python export_blend.py -- --out <prefix> [--max-tex 2048]
# Writes <prefix>.raw.json + <prefix>.raw.bin, which blend2cv turns into a .cvscene.
# Uses the evaluated depsgraph, so modifiers, geometry nodes, collection
# instances and particles are exported, with instancing preserved.

import bpy
import json
import math
import sys
import time

import mathutils

import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(name, default=None):
    if name in argv:
        return argv[argv.index(name) + 1]
    return default


OUT = arg("--out")
MAX_TEX = int(arg("--max-tex", "2048"))
MAX_ENV = int(arg("--max-env", "4096"))
if not OUT:
    print("CVERROR missing --out", flush=True)
    sys.exit(1)

T0 = time.time()


def progress(stage, i=0, n=0):
    print(f"CVPROGRESS {stage} {i} {n} {time.time() - T0:.1f}", flush=True)


binf = open(OUT + ".raw.bin", "wb")


def put(arr):
    """Append a numpy array to the blob file, return its byte offset."""
    off = binf.tell()
    pad = (-off) % 16
    if pad:
        binf.write(b"\0" * pad)
        off += pad
    binf.write(np.ascontiguousarray(arr).tobytes())
    return off


# ---------------------------------------------------------------- textures
textures = []
texture_index = {}


def image_pixels(img, max_size):
    w, h = img.size
    if w == 0 or h == 0:
        return None
    src = img
    if max(w, h) > max_size:
        s = max_size / max(w, h)
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        src = img.copy()
        src.scale(nw, nh)
        w, h = nw, nh
    px = np.empty(w * h * 4, dtype=np.float32)
    src.pixels.foreach_get(px)
    if src is not img:
        bpy.data.images.remove(src)
    return w, h, px


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def export_image(img, hdr=False):
    key = (img.name_full, hdr)
    if key in texture_index:
        return texture_index[key]
    idx = -1
    try:
        res = image_pixels(img, MAX_ENV if hdr else MAX_TEX)
    except Exception as e:  # missing file etc.
        print(f"CVWARN image {img.name}: {e}", flush=True)
        res = None
    if res is not None:
        w, h, px = res
        cs = img.colorspace_settings.name.lower()
        non_color = ("non" in cs) or ("raw" in cs) or ("data" in cs)
        if hdr:
            data = px.astype(np.float16)
            fmt = "Rgba16F"
        else:
            if img.is_float and not non_color:
                rgb = px.reshape(-1, 4)
                rgb[:, :3] = linear_to_srgb(rgb[:, :3])
                px = rgb.reshape(-1)
            data = np.clip(px * 255.0 + 0.5, 0, 255).astype(np.uint8)
            fmt = "Rgba8Linear" if non_color else "Rgba8Srgb"
        off = put(data)
        idx = len(textures)
        textures.append({"name": img.name, "width": w, "height": h, "format": fmt,
                         "offset": off, "size": int(data.nbytes)})
    texture_index[key] = idx
    return idx


# ---------------------------------------------------------------- materials
materials = []
material_index = {}


# Node-graph evaluation (approximate, constant-folded): follows reroutes and enters
# node groups, so materials built from ColorRamps / Mix / Hue-Sat / groups keep their color.
import colorsys


def _group_output(tree):
    outs = [x for x in tree.nodes if x.type == "GROUP_OUTPUT"]
    act = [x for x in outs if getattr(x, "is_active_output", False)]
    return (act or outs or [None])[0]


def _match(sockets, ref):
    for s in sockets:
        if s.identifier == ref.identifier:
            return s
    return sockets.get(ref.name)


def resolve(sock, stack):
    """Follow a linked input socket to the node that produces its value.
    Returns (node, out_socket, stack), ("DEFAULT", socket, stack) or None."""
    if sock is None or not sock.is_linked:
        return None
    link = sock.links[0]
    n, out = link.from_node, link.from_socket
    for _ in range(64):
        if n.type == "REROUTE":
            inp = n.inputs[0]
            if not inp.is_linked:
                return None
            link = inp.links[0]
            n, out = link.from_node, link.from_socket
        elif n.type == "GROUP" and n.node_tree is not None:
            go = _group_output(n.node_tree)
            if go is None:
                return None
            isock = _match(go.inputs, out)
            stack = stack + [n]
            if isock is None:
                return None
            if not isock.is_linked:
                return ("DEFAULT", isock, stack)
            link = isock.links[0]
            n, out = link.from_node, link.from_socket
        elif n.type == "GROUP_INPUT" and stack:
            g = stack[-1]
            stack = stack[:-1]
            outer = _match(g.inputs, out)
            if outer is None:
                return None
            if not outer.is_linked:
                return ("DEFAULT", outer, stack)
            link = outer.links[0]
            n, out = link.from_node, link.from_socket
        else:
            return (n, out, stack)
    return None


def _default(s):
    try:
        v = s.default_value
    except Exception:
        return None
    try:
        v = list(v)
        return v[:3] if len(v) >= 3 else [float(v[0])] * 3
    except TypeError:
        return [float(v)] * 3


def color_of(sock, stack, depth=0):
    """Approximate constant RGB value of an input socket, or None if unknown."""
    if sock is None or depth > 24:
        return None
    if not sock.is_linked:
        return _default(sock)
    r = resolve(sock, stack)
    if r is None:
        return None
    n, out, st = r
    if n == "DEFAULT":
        return _default(out)
    return node_color(n, out, st, depth + 1)


def float_of(sock, stack, default=None):
    c = color_of(sock, stack)
    return default if c is None else c[0]


def _inp(n, *names):
    for nm in names:
        for s in n.inputs:
            if s.identifier == nm or (s.name == nm and s.enabled):
                return s
    return None


def _lerp(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(3)]


def node_color(n, out, st, depth):
    t = n.type
    if t in ("RGB", "VALUE"):
        return _default(out)
    if t == "VALTORGB":
        f = color_of(_inp(n, "Fac"), st, depth)
        c = n.color_ramp.evaluate(0.5 if f is None else min(max(f[0], 0.0), 1.0))
        return [c[3]] * 3 if out.name == "Alpha" else list(c)[:3]
    if t in ("MIX_RGB", "MIX"):
        f = color_of(_inp(n, "Fac", "Factor_Float", "Factor"), st, depth)
        f = 0.5 if f is None else min(max(f[0], 0.0), 1.0)
        a = color_of(_inp(n, "Color1", "A_Color"), st, depth)
        b = color_of(_inp(n, "Color2", "B_Color"), st, depth)
        if a is None and b is None:
            return None
        a = a or b
        b = b or a
        bt = getattr(n, "blend_type", "MIX")
        if bt == "MULTIPLY":
            return [a[i] * (1 - f + f * b[i]) for i in range(3)]
        if bt == "ADD":
            return [a[i] + f * b[i] for i in range(3)]
        if bt == "SCREEN":
            return [1 - (1 - a[i]) * (1 - f * b[i]) for i in range(3)]
        return _lerp(a, b, f)
    if t == "HUE_SAT":
        c = color_of(_inp(n, "Color"), st, depth)
        if c is None:
            return None
        h = float_of(_inp(n, "Hue"), st, 0.5)
        s = float_of(_inp(n, "Saturation"), st, 1.0)
        v = float_of(_inp(n, "Value"), st, 1.0)
        f = float_of(_inp(n, "Fac"), st, 1.0)
        hh, ss, vv = colorsys.rgb_to_hsv(*[max(x, 0.0) for x in c])
        r = colorsys.hsv_to_rgb((hh + h - 0.5) % 1.0, min(max(ss * s, 0.0), 1.0), vv * v)
        return _lerp(c, list(r), f)
    if t == "INVERT":
        c = color_of(_inp(n, "Color"), st, depth)
        f = float_of(_inp(n, "Fac"), st, 1.0)
        return None if c is None else _lerp(c, [1 - x for x in c], f)
    if t == "GAMMA":
        c = color_of(_inp(n, "Color"), st, depth)
        g = float_of(_inp(n, "Gamma"), st, 1.0)
        return None if c is None else [max(x, 0.0) ** g for x in c]
    if t in ("BRIGHTCONTRAST", "CURVE_RGB", "HUE_SAT", "SEPARATE_COLOR", "RGBTOBW"):
        return color_of(_inp(n, "Color", "Image"), st, depth)
    if t == "COMBINE_COLOR":
        vals = [float_of(_inp(n, k), st, 0.0) for k in ("Red", "Green", "Blue")]
        return vals
    if t in ("TEX_CHECKER", "TEX_BRICK"):
        a = color_of(_inp(n, "Color1"), st, depth)
        b = color_of(_inp(n, "Color2"), st, depth)
        return _lerp(a, b, 0.5) if a and b else (a or b)
    if t == "TEX_IMAGE" and n.image is not None:
        return None
    return None


def find_image(sock, stack, depth=0):
    """First Image Texture node feeding this socket (through groups/reroutes)."""
    if sock is None or depth > 12:
        return None
    r = resolve(sock, stack)
    if r is None or r[0] == "DEFAULT":
        return None
    n, out, st = r
    if n.type == "TEX_IMAGE":
        return n if n.image is not None else None
    for inp in n.inputs:
        if inp.is_linked:
            f = find_image(inp, st, depth + 1)
            if f is not None:
                return f
    return None


def find_upstream(socket, node_type, depth=0):
    if socket is None or not socket.is_linked or depth > 10:
        return None
    for link in socket.links:
        node = link.from_node
        if node.type == node_type:
            return node
        for inp in node.inputs:
            found = find_upstream(inp, node_type, depth + 1)
            if found is not None:
                return found
    return None


def sock(node, *names):
    for n in names:
        s = node.inputs.get(n)
        if s is not None:
            return s
    return None


def val(s, default):
    if s is None:
        return default
    try:
        v = s.default_value
        try:
            return list(v)
        except TypeError:
            return float(v)
    except Exception:
        return default


SHADERS = ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_GLASS", "EMISSION", "BSDF_TRANSLUCENT",
           "SUBSURFACE_SCATTERING", "BSDF_METALLIC", "BSDF_TRANSPARENT", "BSDF_SHEEN", "BSDF_REFRACTION")


def surface_shader(mat):
    """Returns (bsdf_node, group_stack) for the material's main surface shader."""
    if mat.node_tree is None:
        return None, []
    out = None
    for n in mat.node_tree.nodes:
        if n.type == "OUTPUT_MATERIAL" and (out is None or n.is_active_output):
            out = n
    if out is None:
        return None, []
    r = resolve(out.inputs.get("Surface"), [])
    for _ in range(16):
        if r is None or r[0] == "DEFAULT":
            return None, []
        node, _out, st = r
        if node.type in ("MIX_SHADER", "ADD_SHADER"):
            cands = [resolve(i, st) for i in node.inputs if i.type == "SHADER" and i.is_linked]
            cands = [c for c in cands if c is not None and c[0] != "DEFAULT"]
            if not cands:
                return None, []
            pri = [c for c in cands if c[0].type == "BSDF_PRINCIPLED"]
            r = (pri or cands)[0]
            continue
        return node, st
    return None, []


def export_material(mat):
    if mat is None:
        key = None
    else:
        key = mat.name_full
    if key in material_index:
        return material_index[key]
    m = {"name": "Default", "base_color": [0.8, 0.8, 0.8, 1.0], "base_texture": -1, "metallic": 0.0,
         "roughness": 0.5, "emission": [0.0, 0.0, 0.0], "emission_strength": 0.0, "alpha": 1.0,
         "alpha_mode": "Opaque", "transmission": 0.0, "ior": 1.45}
    if mat is not None:
        m["name"] = mat.name
        dc = list(mat.diffuse_color)
        m["base_color"] = [dc[0], dc[1], dc[2], 1.0]
        m["metallic"] = float(getattr(mat, "metallic", 0.0))
        m["roughness"] = float(getattr(mat, "roughness", 0.5))
        node, st = surface_shader(mat)
        if node is not None and node.type in SHADERS:
            t = node.type
            fv = lambda names, d: float_of(sock(node, *names), st, d)
            base = sock(node, "Base Color", "Color")
            if base is not None:
                img = find_image(base, st)
                if img is not None:
                    m["base_texture"] = export_image(img.image)
                if m["base_texture"] >= 0:
                    m["base_color"] = [1.0, 1.0, 1.0, 1.0]
                else:
                    c = color_of(base, st)
                    if c is not None:
                        m["base_color"] = [c[0], c[1], c[2], 1.0]
            if t == "BSDF_PRINCIPLED":
                m["metallic"] = fv(["Metallic"], 0.0)
                m["roughness"] = fv(["Roughness"], 0.5)
                m["ior"] = fv(["IOR"], 1.45)
                m["transmission"] = fv(["Transmission Weight", "Transmission"], 0.0)
                a = sock(node, "Alpha")
                aimg = find_image(a, st) if a is not None and a.is_linked else None
                m["alpha"] = 1.0 if aimg is not None else fv(["Alpha"], 1.0)
                if aimg is not None:
                    m["alpha_mode"] = "Clip"
                    if m["base_texture"] < 0:
                        m["base_texture"] = export_image(aimg.image)
                        m["base_color"] = [1.0, 1.0, 1.0, 1.0]
                elif m["alpha"] < 0.99:
                    m["alpha_mode"] = "Blend"
                ec = color_of(sock(node, "Emission Color", "Emission"), st) or [0, 0, 0]
                es = fv(["Emission Strength"], 1.0)
                if es > 0 and max(ec[:3]) > 0:
                    m["emission"] = ec[:3]
                    m["emission_strength"] = es
            elif t == "EMISSION":
                c = m["base_color"]
                m["emission"] = c[:3]
                m["emission_strength"] = fv(["Strength"], 1.0)
                m["base_color"] = [0.0, 0.0, 0.0, 1.0]
            elif t in ("BSDF_GLOSSY", "BSDF_METALLIC"):
                m["metallic"] = 1.0
                m["roughness"] = fv(["Roughness"], 0.2)
            elif t in ("BSDF_GLASS", "BSDF_REFRACTION"):
                m["transmission"] = 1.0
                m["roughness"] = fv(["Roughness"], 0.0)
                m["ior"] = fv(["IOR"], 1.45)
            elif t == "BSDF_TRANSPARENT":
                m["alpha"] = 0.0
                m["alpha_mode"] = "Blend"
        m["metallic"] = min(max(m["metallic"], 0.0), 1.0)
        m["roughness"] = min(max(m["roughness"], 0.0), 1.0)
    idx = len(materials)
    materials.append(m)
    material_index[key] = idx
    return idx


# ---------------------------------------------------------------- meshes
meshes = []
mesh_index = {}


def export_mesh(name, mesh, slot_mats):
    if hasattr(mesh, "calc_loop_triangles"):
        try:
            mesh.calc_loop_triangles()
        except Exception:
            pass
    nt = len(mesh.loop_triangles)
    nl = len(mesh.loops)
    nv = len(mesh.vertices)
    if nt == 0 or nl == 0 or nv == 0:
        return -1
    co = np.empty(nv * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    loop_vert = np.empty(nl, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vert)
    normals = np.empty(nl * 3, dtype=np.float32)
    if hasattr(mesh, "corner_normals"):
        mesh.corner_normals.foreach_get("vector", normals)
    else:
        mesh.calc_normals_split()
        mesh.loops.foreach_get("normal", normals)
    tri_loops = np.empty(nt * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", tri_loops)
    tri_mat = np.empty(nt, dtype=np.int32)
    mesh.loop_triangles.foreach_get("material_index", tri_mat)
    uv_off = None
    uvl = mesh.uv_layers.active
    if uvl is not None:
        uv = np.empty(nl * 2, dtype=np.float32)
        uvl.data.foreach_get("uv", uv)
        uv_off = put(uv)
    # map slot index -> global material id
    lut = np.array([export_material(m) for m in slot_mats] or [export_material(None)], dtype=np.int32)
    tri_mat = lut[np.clip(tri_mat, 0, len(lut) - 1)]
    entry = {
        "name": name, "vertex_count": nv, "loop_count": nl, "tri_count": nt,
        "co": put(co), "loop_vert": put(loop_vert), "normals": put(normals),
        "uv": uv_off, "tri_loops": put(tri_loops), "tri_mat": put(tri_mat),
    }
    meshes.append(entry)
    return len(meshes) - 1


# ---------------------------------------------------------------- scene walk
progress("evaluating")
depsgraph = bpy.context.evaluated_depsgraph_get()
scene = bpy.context.scene
progress("evaluated")

inst_mesh = []
inst_mats = []
inst_name = []
object_names = []
object_name_index = {}
lights = []

GEOM = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
count = 0
for inst in depsgraph.object_instances:
    ob = inst.object
    count += 1
    if count % 2000 == 0:
        progress("objects", count, 0)
    src = inst.parent if inst.is_instance and inst.parent is not None else ob
    try:
        if src.original.hide_render:
            continue
    except Exception:
        pass
    t = ob.type
    if t == "LIGHT":
        L = ob.data
        M = inst.matrix_world.copy()
        R = M.to_3x3()
        d = (R @ mathutils.Vector((0, 0, -1))).normalized()
        u = R.col[0].copy()
        v = R.col[1].copy()
        sx = getattr(L, "size", 0.0)
        sy = getattr(L, "size_y", sx) if getattr(L, "shape", "SQUARE") in ("RECTANGLE", "ELLIPSE") else sx
        kind = {"POINT": "Point", "SUN": "Sun", "SPOT": "Spot", "AREA": "Area"}.get(L.type, "Point")
        lights.append({
            "name": ob.name, "kind": kind, "color": list(L.color), "power": float(L.energy),
            "position": list(M.translation), "direction": list(d),
            "axis_u": list(u * (sx * 0.5)), "axis_v": list(v * (sy * 0.5)),
            "radius": float(getattr(L, "angle", 0.0)) if kind == "Sun" else float(getattr(L, "shadow_soft_size", 0.0)),
            "spot_size": float(getattr(L, "spot_size", 0.0)), "spot_blend": float(getattr(L, "spot_blend", 0.0)),
        })
        continue
    if t not in GEOM:
        continue

    data = ob.data
    if t == "MESH":
        slots = [s.material for s in ob.material_slots] if len(ob.material_slots) else list(data.materials)
        key = (data.as_pointer(), tuple(m.as_pointer() if m else 0 for m in slots))
        if key not in mesh_index:
            mesh_index[key] = export_mesh(data.name, data, slots)
    else:
        slots = [s.material for s in ob.material_slots]
        key = ("obj", ob.original.as_pointer() if not inst.is_instance else data.as_pointer())
        if key not in mesh_index:
            try:
                me = ob.to_mesh()
                mesh_index[key] = export_mesh(ob.name, me, slots) if me is not None else -1
            except Exception as e:
                print(f"CVWARN {ob.name}: {e}", flush=True)
                mesh_index[key] = -1
            try:
                ob.to_mesh_clear()
            except Exception:
                pass
    mi = mesh_index[key]
    if mi < 0:
        continue
    nm = src.name
    if nm not in object_name_index:
        object_name_index[nm] = len(object_names)
        object_names.append(nm)
    M = inst.matrix_world
    inst_mats.append([M[0][0], M[0][1], M[0][2], M[0][3],
                      M[1][0], M[1][1], M[1][2], M[1][3],
                      M[2][0], M[2][1], M[2][2], M[2][3]])
    inst_mesh.append(mi)
    inst_name.append(object_name_index[nm])
    if len(inst_mesh) % 5000 == 0:
        progress("instances", len(inst_mesh), 0)

progress("instances", len(inst_mesh), len(inst_mesh))

# ---------------------------------------------------------------- camera
camera = None
cam_ob = scene.camera
rx = scene.render.resolution_x * scene.render.resolution_percentage / 100.0
ry = scene.render.resolution_y * scene.render.resolution_percentage / 100.0
rx *= scene.render.pixel_aspect_x
ry *= scene.render.pixel_aspect_y
if cam_ob is not None and cam_ob.type == "CAMERA":
    ce = cam_ob.evaluated_get(depsgraph)
    C = ce.data
    M = ce.matrix_world
    aspect = rx / ry
    fit = C.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if rx >= ry else "VERTICAL"
        sensor = C.sensor_width
    else:
        sensor = C.sensor_width if fit == "HORIZONTAL" else C.sensor_height
    if C.type == "ORTHO":
        fov_y = 0.0
    elif C.type == "PERSP" and C.lens_unit == "FOV" and False:
        fov_y = C.angle_y
    else:
        half = math.atan(sensor / (2.0 * C.lens))
        if fit == "HORIZONTAL":
            fov_y = 2.0 * math.atan(math.tan(half) / aspect)
        else:
            fov_y = 2.0 * half
    camera = {
        "name": cam_ob.name,
        "matrix": [M[r][c] for c in range(4) for r in range(4)],
        "fov_y": fov_y, "near": C.clip_start, "far": C.clip_end,
        "ortho": C.type == "ORTHO", "ortho_scale": C.ortho_scale,
    }

# ---------------------------------------------------------------- world
def bake_world(W, width=1024):
    """Render the world alone through an equirectangular camera -> HDR texture index."""
    progress("baking-world")
    path = OUT + ".world.exr"
    sc = None
    try:
        sc = bpy.data.scenes.new("cv_world_bake")
        sc.world = W
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.samples = 64
        sc.cycles.use_denoising = False
        sc.render.resolution_x = width
        sc.render.resolution_y = width // 2
        sc.render.resolution_percentage = 100
        sc.render.film_transparent = False
        cd = bpy.data.cameras.new("cv_pano")
        cd.type = "PANO"
        if hasattr(cd, "panorama_type"):
            cd.panorama_type = "EQUIRECTANGULAR"
        else:
            cd.cycles.panorama_type = "EQUIRECTANGULAR"
        co = bpy.data.objects.new("cv_pano", cd)
        sc.collection.objects.link(co)
        sc.camera = co
        # Center of the image = +X, up = +Z (same convention as Blender's Environment Texture).
        co.rotation_euler = (math.pi / 2, 0.0, -math.pi / 2)
        sc.render.image_settings.file_format = "OPEN_EXR"
        sc.render.image_settings.color_depth = "32"
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=sc.name)
        img = bpy.data.images.load(path)
        idx = export_image(img, hdr=True)
        bpy.data.images.remove(img)
        return idx
    except Exception as e:
        print(f"CVWARN world bake failed: {e}", flush=True)
        return -1
    finally:
        if sc is not None:
            bpy.data.scenes.remove(sc)
        try:
            import os
            os.remove(path)
        except Exception:
            pass


world = {"color": [0.05, 0.05, 0.05], "strength": 1.0, "env_texture": -1, "env_rotation_z": 0.0}
W = scene.world
if W is not None:
    world["color"] = list(W.color)[:3]
    if W.node_tree is not None:
        for n in W.node_tree.nodes:
            if n.type == "BACKGROUND":
                c = n.inputs.get("Color")
                world["strength"] = float(val(n.inputs.get("Strength"), 1.0))
                if c is not None and not c.is_linked:
                    world["color"] = list(c.default_value)[:3]
                elif c is not None:
                    env = find_upstream(c, "TEX_ENVIRONMENT")
                    if env is not None and env.image is not None:
                        world["env_texture"] = export_image(env.image, hdr=True)
                        world["color"] = [1.0, 1.0, 1.0]
                        mp = find_upstream(env.inputs.get("Vector"), "MAPPING")
                        if mp is not None:
                            rot = mp.inputs.get("Rotation")
                            if rot is not None:
                                world["env_rotation_z"] = float(rot.default_value[2])
                    else:
                        # Procedural world (sky texture, gradients, light-path tricks...):
                        # bake it to an HDR equirect map with Cycles (world only, no geometry).
                        baked = bake_world(W)
                        if baked >= 0:
                            world["env_texture"] = baked
                            world["color"] = [1.0, 1.0, 1.0]
                            world["strength"] = 1.0
                        else:
                            world["color"] = [0.45, 0.6, 0.9]
                break

# ---------------------------------------------------------------- render settings
render = {"width": int(rx / scene.render.pixel_aspect_x), "height": int(ry / scene.render.pixel_aspect_y),
          "samples": 128, "max_bounces": 8,
          "exposure": float(scene.view_settings.exposure),
          "view_transform": scene.view_settings.view_transform,
          "look": scene.view_settings.look}
cy = getattr(scene, "cycles", None)
if cy is not None:
    try:
        render["samples"] = int(cy.samples)
        render["max_bounces"] = int(cy.max_bounces)
    except Exception:
        pass

n_inst = len(inst_mesh)
inst_block = {
    "count": n_inst,
    "matrices": put(np.array(inst_mats, dtype=np.float32).reshape(-1)) if n_inst else 0,
    "mesh_ids": put(np.array(inst_mesh, dtype=np.int32)) if n_inst else 0,
    "name_ids": put(np.array(inst_name, dtype=np.int32)) if n_inst else 0,
}
binf.close()

if not materials:
    export_material(None)

doc = {
    "source": bpy.data.filepath,
    "blender": bpy.app.version_string,
    "meshes": meshes, "instances": inst_block, "object_names": object_names,
    "materials": materials, "textures": textures, "lights": lights,
    "camera": camera, "world": world, "render": render,
}
with open(OUT + ".raw.json", "w", encoding="utf-8") as f:
    json.dump(doc, f)
progress("done", len(meshes), n_inst)
print(f"CVDONE meshes={len(meshes)} instances={n_inst} materials={len(materials)} "
      f"textures={len(textures)} lights={len(lights)}", flush=True)
