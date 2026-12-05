"""Build a simple 3D test model of a flap shoulder bag from one product photo.

Run headless:
  blender -b --factory-startup --python tools/make_bag_glb.py -- \
      public/bags/horsebit-1955.jpg public/bags/horsebit-1955.glb

The bag outline is traced from the photo (pixel measurements below), extruded
to the bag's real depth, and the photo is projected onto the front. Sides and
bottom are brown leather, the back reuses the photo mirrored. Two empties,
StrapAnchor_L / StrapAnchor_R, mark where the strap attaches; the web app
draws the strap itself so it can follow the body.

Units are metres. glTF is Y-up; the bag's front faces +Z and the origin is the
top centre of the bag, so the app can hang it from its strap anchors.
"""

import sys

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
PHOTO = argv[0] if argv else "public/bags/horsebit-1955.jpg"
OUT = argv[1] if len(argv) > 1 else "public/bags/horsebit-1955.glb"

# ---- measurements from the 900x900 product photo (pixels) ----
IMG_W = IMG_H = 900
CX = 381  # bag centre line
TOP_Y = 214  # top edge of the bag body
BOTTOM_Y = 682
WIDTH_PX = 670  # 46..716
# Left edge (x) of the silhouette per row (y), traced from the photo.
LEFT_EDGE = [
    (214, 72), (216, 64), (220, 60), (228, 56), (240, 52), (256, 49), (280, 47),
    (320, 46), (360, 49), (400, 53), (480, 54), (560, 57), (580, 59), (600, 64),
    (620, 73), (640, 89), (648, 100), (656, 112), (664, 128), (672, 153),
    (676, 176), (680, 218), (682, 300),
]

REAL_WIDTH = 0.25  # metres (Horsebit 1955 small shoulder bag: 25 x 18 x 8 cm)
DEPTH = 0.075
M_PER_PX = REAL_WIDTH / WIDTH_PX


def to_xy(px_x, px_y):
    """Photo pixel -> bag plane (x right, y up) in metres, origin at top centre."""
    return ((px_x - CX) * M_PER_PX, (TOP_Y - px_y) * M_PER_PX)


def uv_of(x, y, mirror=False):
    px_x = CX + x / M_PER_PX
    px_y = TOP_Y - y / M_PER_PX
    if mirror:
        px_x = 2 * CX - px_x
    return (px_x / IMG_W, 1 - px_y / IMG_H)


def outline():
    left = [to_xy(x, y) for y, x in LEFT_EDGE]  # top -> bottom
    right = [(-x, y) for x, y in reversed(left)]  # bottom -> top, mirrored
    return left + right


def material(name, color=None, image=None, metallic=0.0, roughness=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if image is not None:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    elif color is not None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    return mat


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    photo = bpy.data.images.load(bpy.path.abspath(PHOTO))

    m_front = material("BagFront", image=photo, roughness=0.65)
    m_back = material("BagBack", image=photo, roughness=0.7)
    m_leather = material("Leather", color=(0.20, 0.085, 0.035), roughness=0.42)
    m_gold = material("Gold", color=(1.0, 0.72, 0.30), metallic=1.0, roughness=0.22)

    # Body: outline in the XZ plane (Blender is Z-up; front faces -Y, which
    # the glTF exporter turns into +Z).
    mesh = bpy.data.meshes.new("BagBody")
    body = bpy.data.objects.new("BagBody", mesh)
    bpy.context.collection.objects.link(body)
    bm = bmesh.new()
    pts = outline()
    front_verts = [bm.verts.new((x, -DEPTH / 2, y)) for x, y in pts]
    bm.faces.new(front_verts)
    ext = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:])
    moved = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=moved, vec=Vector((0, DEPTH, 0)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()

    for m in (m_front, m_back, m_leather):
        mesh.materials.append(m)

    # Soft, slightly padded edges.
    bev = body.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.006
    bev.segments = 3
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    bpy.ops.object.modifier_apply(modifier="Bevel")

    # Materials + UVs by face direction.
    mesh = body.data
    uv = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        n = poly.normal
        if n.y < -0.9:
            poly.material_index = 0  # front
            mirror = False
        elif n.y > 0.9:
            poly.material_index = 1  # back
            mirror = True
        else:
            poly.material_index = 2  # sides, bottom, bevels
            mirror = False
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            uv.data[li].uv = uv_of(co.x, co.z, mirror)
    for poly in mesh.polygons:
        poly.use_smooth = poly.material_index == 2

    # Strap anchors + gold D-rings at the top corners, slightly inside the edge.
    ax, az = to_xy(CX + WIDTH_PX / 2 - 14, TOP_Y + 26)
    for side, sx in (("L", -1), ("R", 1)):
        anchor = bpy.data.objects.new(f"StrapAnchor_{side}", None)
        anchor.location = (sx * (ax + 0.004), 0.0, az + 0.012)
        bpy.context.collection.objects.link(anchor)
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.009, minor_radius=0.0022, major_segments=24, minor_segments=8,
            location=(sx * (ax + 0.004), 0.0, az + 0.006), rotation=(0, 1.5708, 0),
        )
        ring = bpy.context.active_object
        ring.name = f"Ring_{side}"
        ring.data.materials.append(m_gold)

    # Group everything under one root so the app can move the bag as a unit.
    root = bpy.data.objects.new("Bag", None)
    bpy.context.collection.objects.link(root)
    for ob in list(bpy.context.collection.objects):
        if ob is not root:
            ob.parent = root

    bpy.ops.export_scene.gltf(filepath=bpy.path.abspath(OUT), export_format="GLB", export_apply=True)
    dims = body.dimensions
    print(f"BAG_OK {OUT} size_m={dims.x:.3f}x{dims.z:.3f}x{dims.y:.3f} verts={len(mesh.vertices)}")


build()
