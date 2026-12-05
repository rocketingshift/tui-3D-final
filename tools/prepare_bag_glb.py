"""Turn a downloaded bag model (e.g. from Sketchfab) into a web-ready try-on model.

Run headless:
  blender -b --factory-startup --python tools/prepare_bag_glb.py -- \
      IN.glb public/bags/OUT.glb --width 0.32 --drop-strap

What it does:
  - joins all meshes, scales the bag to its real width (metres), centres it and
    puts the origin at the top centre of the bag body (the app hangs the bag
    from there; glTF front = +Z);
  - --drop-strap: removes the model's own long shoulder strap (loose pieces that
    hang below the top of the body in front of / behind it), because the app
    draws its own strap that follows the body;
  - drops tiny details listed for the model (they flicker at phone size);
  - adds empties: StrapAnchor_L / StrapAnchor_R (where the app's strap starts)
    and HandleTop (top of the carry handle, for hand carry);
  - makes alpha textures clip instead of blend (no sorting problems on the web)
    and shrinks textures so the file loads quickly on a phone.

The numbers for one model are in MODELS below; the body top and anchors are in
the model's own units, measured with the part listing in the comments.
"""

import argparse
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

MODELS = {
    # ATOM Shopping Handbag by Muntasir-Tusher (Sketchfab, CC BY 4.0).
    # Model units, Blender axes (Z up, front = -Y). Body: x +-0.983, z -1.0..0.435.
    "atom": {
        "body_top": 0.435,
        "body_half_width": 0.983,
        "anchors": [(-0.77, 0.0, 0.45), (0.77, 0.0, 0.45)],  # clasps on the top edge
        "handle_top": 1.0,
        # Long strap pieces, only looked for in the handle/strap and stitching
        # meshes (the body's own front panel has a similar shape): hang below
        # the body top, wide, in front of or behind it.
        "strap_meshes": ["defaultMaterial.001", "defaultMaterial.002"],
        # The body's baked ambient occlusion still has the removed strap's
        # shadow in it (a dark U across front and back): drop the AO there.
        "no_ao_materials": ["Texture_1"],
        "strap_piece": lambda mn, mx: mn.z < -0.5 and mx.x - mn.x > 1.2 and min(abs(mn.y), abs(mx.y)) > 0.2,
        # Side zip on the left gusset: ~350 gold parts of 1-3 mm (teeth, pull).
        # On a phone the bag is ~60 px wide, so they turn into flickering
        # specks that make the side look ragged. The strap clasps at the top
        # corners (above body_top - 0.18) are kept.
        "detail_meshes": ["defaultMaterial.004"],
        "detail_piece": lambda mn, mx: mx.x < -0.80 and mx.z < 0.25,
    },
    # Refolks tote ("Refolks product reconstruction" glb, user's zip 2026-12-03).
    # Already in metres, origin at the base. Body: x +-0.2108 at the top
    # (gussets), panels up to z 0.2461, arched flap to 0.265. Two rolled
    # handles (front and back) sewn on at x +-0.09, top at z 0.426. No
    # shoulder strap of its own: the app's strap starts at the handle roots.
    # Run with --model refolks --width 0.4216 (keeps its own scale).
    "refolks": {
        "body_top": 0.2461,
        "body_half_width": 0.2108,
        "anchors": [(-0.085, 0.0, 0.2461), (0.085, 0.0, 0.2461)],
        "handle_top": 0.426,
    },
    # Refolks CT tote ("Refolks product reconstruction" glb, user's folder
    # Refolks-CT-360, 2026-12-05). In metres, origin at the base, front (the
    # branded patch) = -Y. Shell: x +-0.1927, top z 0.2716 (side bindings to
    # 0.1951 / 0.2743). Two rolled handles (front and back), roots at x
    # +-0.075, top at z 0.4339. D rings on both sides at x +-0.1795, z
    # 0.2053..0.2315: the app's strap starts there.
    # Run with --model refolks-ct --width 0.3854 (keeps its own scale).
    "refolks-ct": {
        "body_top": 0.2716,
        "body_half_width": 0.1927,
        "anchors": [(-0.181, 0.0, 0.218), (0.181, 0.0, 0.218)],
        "handle_top": 0.4339,
    },
}


def args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--model", default="atom")
    p.add_argument("--width", type=float, default=0.32, help="real body width in metres")
    p.add_argument("--drop-strap", action="store_true")
    p.add_argument("--max-tex", type=int, default=1024)
    return p.parse_args(argv)


def drop_pieces(ob, is_strap):
    """Delete loose parts of a mesh for which is_strap(min, max) is true."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    seen = set()
    doomed = []
    for v in bm.verts:
        if v.index in seen:
            continue
        comp = []
        stack = [v]
        seen.add(v.index)
        while stack:
            a = stack.pop()
            comp.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b.index not in seen:
                    seen.add(b.index)
                    stack.append(b)
        world = [ob.matrix_world @ c.co for c in comp]
        mn = Vector([min(w[i] for w in world) for i in range(3)])
        mx = Vector([max(w[i] for w in world) for i in range(3)])
        if is_strap(mn, mx):
            doomed.extend(comp)
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="VERTS")
        bm.to_mesh(ob.data)
    bm.free()
    return len(doomed)


def drop_occlusion(mat):
    """Unlink the glTF occlusion input (the importer puts it on a 'glTF' group node)."""
    if not mat or not mat.use_nodes:
        return 0
    n_removed = 0
    for node in mat.node_tree.nodes:
        if node.type == "GROUP" and node.node_tree and node.node_tree.name.startswith("glTF"):
            sock = node.inputs.get("Occlusion")
            if sock is not None:
                for link in list(sock.links):
                    mat.node_tree.links.remove(link)
                    n_removed += 1
    return n_removed


def clip_alpha(mat):
    """Alpha texture -> alpha test (glTF MASK) instead of blending."""
    if not mat or not mat.use_nodes:
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf or not bsdf.inputs["Alpha"].is_linked:
        return
    link = bsdf.inputs["Alpha"].links[0]
    src = link.from_socket
    nt.links.remove(link)
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(src, gt.inputs[0])
    nt.links.new(gt.outputs[0], bsdf.inputs["Alpha"])


def main():
    a = args()
    cfg = MODELS[a.model]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=a.src)

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    dropped = 0
    if a.drop_strap:
        dropped = sum(drop_pieces(o, cfg["strap_piece"]) for o in meshes if o.name in cfg["strap_meshes"])
    if "detail_piece" in cfg:
        n = sum(drop_pieces(o, cfg["detail_piece"]) for o in meshes if o.name in cfg["detail_meshes"])
        print(f"DETAIL_DROPPED {n}")

    # Bake every transform into the meshes, then join into one object.
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.data.transform(mw)
        o.matrix_world = Matrix.Identity(4)
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active
    body.name = "BagBody"

    # Origin at the top centre of the body, scaled to metres.
    k = (a.width / 2) / cfg["body_half_width"]
    top = Vector((0, 0, cfg["body_top"]))
    body.data.transform(Matrix.Scale(k, 4) @ Matrix.Translation(-top))
    to_m = lambda p: (Vector(p) - top) * k

    root = bpy.data.objects.new("Bag", None)
    bpy.context.collection.objects.link(root)
    body.parent = root
    for side, p in zip("LR", cfg["anchors"]):
        e = bpy.data.objects.new(f"StrapAnchor_{side}", None)
        e.location = to_m(p)
        bpy.context.collection.objects.link(e)
        e.parent = root
    if cfg.get("handle_top") is not None:
        e = bpy.data.objects.new("HandleTop", None)
        e.location = to_m((0, 0, cfg["handle_top"]))
        bpy.context.collection.objects.link(e)
        e.parent = root

    no_ao = 0
    for m in body.data.materials:
        clip_alpha(m)
        if m and m.name in cfg.get("no_ao_materials", []):
            no_ao += drop_occlusion(m)
    print(f"AO_DROPPED {no_ao}")
    for img in bpy.data.images:
        w, h = img.size
        if max(w, h) > a.max_tex:
            s = a.max_tex / max(w, h)
            img.scale(max(1, int(w * s)), max(1, int(h * s)))

    bpy.ops.export_scene.gltf(
        filepath=bpy.path.abspath(a.out),
        export_format="GLB",
        export_image_format="WEBP",
        export_image_quality=85,
        export_apply=True,
    )
    d = body.dimensions
    print(f"BAG_OK {a.out} dropped_verts={dropped} size_m={d.x:.3f}x{d.z:.3f}x{d.y:.3f} "
          f"verts={len(body.data.vertices)}")


main()
