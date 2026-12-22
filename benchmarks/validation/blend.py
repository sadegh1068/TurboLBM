"""Blender (Cycles) images of the surfaces written by "render3d.py ... --mesh DIR"; video.py and figures.py use them like the PyVista images.

blender -b -P blend.py -- taylor_green3d|sphere_drag MESH_DIR OUT_DIR [--samples N] [--device CPU|OPTIX|CUDA] [--threads N] [--only K ...]

The images have a transparent background. Colours are those of the colour maps in render3d.py: the light is white and the view transform is the plain sRGB one.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

CASES = dict(sphere_drag=dict(size=(1800, 482), angle=13.6, mirror=False), taylor_green3d=dict(size=(1000, 1000), angle=34.0, mirror=True))

def material(name, color=None, emission=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    if color is None:
        c = n.new("ShaderNodeVertexColor")
        l.new(c.outputs[0], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = 0.42
    b.inputs["Coat Weight"].default_value = 0.12
    b.inputs["Coat Roughness"].default_value = 0.15
    if emission:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = 1.0
        b.inputs["Base Color"].default_value = (0, 0, 0, 1)
    return m

def light(position, target, size, power):
    d = bpy.data.lights.new("area", "AREA")
    d.size, d.energy = size, power
    o = bpy.data.objects.new("area", d)
    o.location = position
    o.rotation_euler = (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(o)

def frame_box(r, width):
    """Edges of the cube |x|, |y|, |z| < r as thin glowing bars."""
    c = bpy.data.curves.new("box", "CURVE")
    c.dimensions, c.bevel_depth = "3D", width
    p = [(x, y, z) for x in (-r, r) for y in (-r, r) for z in (-r, r)]
    for i in range(8):
        for j in range(i + 1, 8):
            if sum(a != b for a, b in zip(p[i], p[j])) == 1:
                s = c.splines.new("POLY")
                s.points.add(1)
                s.points[0].co, s.points[1].co = (*p[i], 1), (*p[j], 1)
    o = bpy.data.objects.new("box", c)
    c.materials.append(material("line", (0.105, 0.133, 0.168), emission=True))
    bpy.context.scene.collection.objects.link(o)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=CASES)
    ap.add_argument("mesh", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    case, sphere = CASES[a.case], a.case == "sphere_drag"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    if a.device != "CPU":
        pr = bpy.context.preferences.addons["cycles"].preferences
        pr.compute_device_type = a.device
        pr.get_devices()
        for d in pr.devices:
            d.use = d.type == a.device
        sc.cycles.device = "GPU"
    if a.threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", a.threads
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.denoiser = a.samples, True, "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 5
    sc.render.resolution_x, sc.render.resolution_y = case["size"]
    sc.render.film_transparent = True
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("world")
    sc.world, world.use_nodes = world, True
    bg = world.node_tree.nodes.get("Background") or world.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value, bg.inputs["Strength"].default_value = (1, 1, 1, 1), 0.16 if sphere else 0.2
    if sphere:
        light((1.0, -5.0, 7.0), (3.0, 0, 0), 3.0, 560)
        light((8.5, 4.5, 3.0), (4.0, 0, 0), 3.0, 330)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=0.5)
        bpy.context.object.data.shade_smooth()
        bpy.context.object.data.materials.append(material("body", (0.62, 0.66, 0.71)))
    else:
        light((4.0, -9.0, 12.0), (0, 0, 0), 6.0, 2100)
        light((-9.0, 5.0, 5.0), (0, 0, 0), 5.0, 900)
        frame_box(math.pi, 0.008)
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    cam.data.sensor_fit, cam.data.angle_y = "VERTICAL", math.radians(case["angle"])
    sc.collection.objects.link(cam)
    sc.camera = cam
    surface, parts = material("surface"), []
    files = sorted(a.mesh.glob("*.ply"))
    a.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        k = int(f.stem)
        dst = a.out / f"{k:04d}.png"
        if (a.only is not None and k not in a.only) or dst.exists():
            continue
        start = time.time()
        for o in parts:
            bpy.data.objects.remove(o)
        for me in [me for me in bpy.data.meshes if me.users == 0]:
            bpy.data.meshes.remove(me)
        parts = []
        bpy.ops.wm.ply_import(filepath=str(f), import_colors="SRGB", forward_axis="Y", up_axis="Z")
        o = bpy.context.object
        o.data.materials.clear()
        o.data.materials.append(surface)
        o.data.shade_smooth()
        parts.append(o)
        if case["mirror"]:
            for s in [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)][1:]:
                m = bpy.data.objects.new("mirror", o.data)
                m.scale = s
                sc.collection.objects.link(m)
                parts.append(m)
        if sphere:
            eye, target = Vector((1.2, -11.5, 4.2)), Vector((3.35, 0, -0.1))
        else:
            angle = math.radians(-58 + 40 * k / 299)
            eye, target = Vector((15.5 * math.cos(angle), 15.5 * math.sin(angle), 8.2)), Vector((0, 0, -0.55))
        cam.location, cam.rotation_euler = eye, (target - eye).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(dst.resolve())
        bpy.ops.render.render(write_still=True)
        print(f"image {k}: {time.time() - start:.1f} s", flush=True)

main()
