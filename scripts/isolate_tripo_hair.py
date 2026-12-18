#!/usr/bin/env python3
"""Remove a chroma-green Tripo bust and keep connected hair and facial hair."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retarget_human_asset import attach_hair, bounds, launch, read_meshes, save_asset, template


def pixels(image, cache):
    import numpy as np
    if image not in cache:
        w, h = image.size
        if not w or not h:
            raise ValueError(f"Cannot read Base Color image {image.name}")
        data = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(data)
        cache[image] = data.reshape(h, w, -1)
    return cache[image]


def corner_colors(mesh, material, loops, vertex_indices, starts, counts, images):
    """Evaluate common glTF baseColor graphs at face centers and inset corners."""
    import numpy as np
    def attribute(name):
        attr = mesh.color_attributes.get(name) if name else mesh.color_attributes.active_color
        if not attr:
            return np.ones(3)
        rgba = np.empty((len(attr.data), 4), dtype=np.float32)
        attr.data.foreach_get("color", rgba.ravel())
        return rgba[loops if attr.domain == "CORNER" else vertex_indices, :3]

    def texture(node):
        uv_name = ""
        vector = node.inputs["Vector"]
        mapping = None
        if vector.is_linked and vector.links[0].from_node.type == "MAPPING":
            mapping = vector.links[0].from_node
            vector = mapping.inputs["Vector"]
        if vector.is_linked:
            uv_name = getattr(vector.links[0].from_node, "uv_map", "")
        layer = mesh.uv_layers.get(uv_name) if uv_name else mesh.uv_layers.active
        if not layer or not node.image:
            raise ValueError(f"Missing Base Color image or UVs on {mesh.name}")
        uv = np.empty((len(layer.uv), 2), dtype=np.float32)
        layer.uv.foreach_get("vector", uv.ravel())
        uv = uv[loops]
        center = np.add.reduceat(uv, starts)/counts[:, None]
        # Inset corners avoid sampling a neighboring island at an atlas seam.
        center = np.repeat(center, counts, axis=0)
        uv = .75*uv + .25*center
        if mapping:
            scale = mapping.inputs["Scale"].default_value
            angle = mapping.inputs["Rotation"].default_value.z
            offset = mapping.inputs["Location"].default_value
            c, s = np.cos(angle), np.sin(angle)
            uv = (uv * scale[:2]) @ np.array([[c, s], [-s, c]]) + offset[:2]
            center = (center * scale[:2]) @ np.array([[c, s], [-s, c]]) + offset[:2]
        data = pixels(node.image, images)
        def sample(coords):
            if node.extension == "REPEAT":
                coords = coords % 1
            coords = np.clip((coords * node.image.size[:]).astype(int), 0,
                             np.array(node.image.size[:])-1)
            return data[coords[:, 1], coords[:, 0], :3]
        return (sample(uv) + sample(center))*.5

    def color(socket):
        if not socket.is_linked:
            return np.array(socket.default_value[:3])
        node = socket.links[0].from_node
        if node.type == "TEX_IMAGE":
            return texture(node)
        if node.type in {"VERTEX_COLOR", "ATTRIBUTE"}:
            return attribute(getattr(node, "layer_name", getattr(node, "attribute_name", "")))
        if node.type == "RGB":
            return np.array(node.outputs[0].default_value[:3])
        if node.type in {"MIX", "MIX_RGB"} and node.blend_type == "MULTIPLY":
            a, b = (node.inputs[6:8] if node.type == "MIX" else node.inputs[1:3])
            factor = node.inputs[0].default_value
            return color(a) * (1-factor + factor*color(b))
        raise ValueError(f"Bake unsupported Base Color node '{node.name}' to a UV image")

    bsdf = None
    if material and material.node_tree:
        nodes = material.node_tree.nodes
        output = next((n for n in nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if output and output.inputs["Surface"].is_linked:
            bsdf = output.inputs["Surface"].links[0].from_node
    if bsdf and bsdf.type == "BSDF_PRINCIPLED":
        socket = bsdf.inputs["Base Color"]
        rgb = color(socket)
        if not socket.is_linked and mesh.color_attributes.active_color:
            rgb = rgb * attribute("")
    else:
        rgb = attribute("") * (np.array(material.diffuse_color[:3]) if material else 1)
    return np.broadcast_to(rgb, (len(loops), 3))


def green_mask(rgb, args):
    """HSV in display sRGB so thresholds match the artist's color picker."""
    import numpy as np
    rgb = np.maximum(rgb, 0)
    rgb = np.where(rgb <= .0031308, rgb*12.92, 1.055*rgb**(1/2.4)-.055)
    r, g, b = rgb.T
    value = rgb.max(axis=1)
    chroma = value-rgb.min(axis=1)
    safe = np.maximum(chroma, 1e-10)
    hue = np.where(value == r, (g-b)/safe, np.where(value == g, 2+(b-r)/safe, 4+(r-g)/safe))
    hue = (hue/6) % 1
    return ((hue >= args.hue_min) & (hue <= args.hue_max) &
            (chroma >= args.sat_min * value) & (value >= args.val_min))


def classify(mesh, args, images):
    import numpy as np
    counts = np.empty(len(mesh.polygons), dtype=np.int32)
    slots = np.empty_like(counts)
    mesh.polygons.foreach_get("loop_total", counts)
    mesh.polygons.foreach_get("material_index", slots)
    vertex = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", vertex)
    rgb = np.empty((len(counts), 3), dtype=np.float32)
    for slot in np.unique(slots):
        faces = slots == slot
        n = counts[faces]
        starts = n.cumsum() - n
        loops = np.flatnonzero(np.repeat(faces, counts))
        mat = mesh.materials[slot] if slot < len(mesh.materials) else None
        samples = corner_colors(mesh, mat, loops, vertex[loops], starts, n, images)
        rgb[faces] = np.add.reduceat(samples, starts)/n[:, None]
    return green_mask(rgb, args), rgb[:, 1] > 1.08*np.maximum(rgb[:, 0], rgb[:, 2])


def clean_mesh(obj, args, images, stats, bust):
    import bmesh
    import numpy as np
    if args.subdivide:
        # Facial hair can occupy only a few texels inside one coarse scan face.
        from retarget_human_asset import activate
        import bpy
        activate(obj)
        subdiv = obj.modifiers.new("Sample painted hairline", "SUBSURF")
        subdiv.subdivision_type = "SIMPLE"
        subdiv.uv_smooth = "NONE"
        subdiv.levels = args.subdivide
        bpy.ops.object.modifier_apply(modifier=subdiv.name)
    key, fringe = classify(obj.data, args, images)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    # glTF splits vertex indices at hard normals and UV seams. Match full
    # boundary edges in rest space without welding the original attributes.
    seams = {}
    for edge in bm.edges:
        if edge.is_boundary:
            key_edge = tuple(sorted(v.co[:] for v in edge.verts))
            seams.setdefault(key_edge, []).extend(edge.link_faces)

    def neighbors(face):
        for edge in face.edges:
            if edge.is_boundary:
                yield from seams.get(tuple(sorted(v.co[:] for v in edge.verts)), ())
            else:
                yield from edge.link_faces

    green = {bm.faces[i] for i in np.flatnonzero(key)}
    if green:
        bust.append(np.array([v.co[:] for v in {v for f in green for v in f.verts}]))
    front = green.copy()
    for _ in range(args.erode_rings):
        front = {other for face in front for other in neighbors(face)
                 if other not in green and fringe[other.index]}
        green.update(front)
        if not front:
            break
    stats["removed_bust_tris"] += sum(len(f.verts)-2 for f in green)
    if args.swept_bust:
        # Normalized bounds in the +X-facing swept scan. Ear recesses and
        # nostrils also photograph dark green; they are not hair islands.
        lo, hi = (np.array(v) for v in bounds(v.co for v in bm.verts))
    remaining = set(bm.faces) - green
    specks = []
    while remaining:
        stack = [remaining.pop()]
        island = []
        while stack:
            face = stack.pop()
            island.append(face)
            for neighbor in neighbors(face):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        tris = sum(len(f.verts)-2 for f in island)
        keep = tris >= args.min_island_tris
        if keep and args.swept_bust:
            points = np.array([v.co[:] for v in {v for f in island for v in f.verts}])
            low, high = (points.min(axis=0)-lo)/(hi-lo), (points.max(axis=0)-lo)/(hi-lo)
            center = .5*(low+high)
            scalp = high[2] > .84 and high[2]-low[2] > .16
            facial_hair = center[0] > .74 and abs(center[1]-.5) < .22
            keep = scalp or facial_hair
        if not keep:
            specks.extend(island)
            stats["removed_speck_tris"] += tris
        else:
            stats["kept_tris"] += tris
            stats["island_count"] += 1
    bmesh.ops.delete(bm, geom=[*green, *specks], context="FACES")
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    # Open hair cards and split glTF normals retain their authored winding.
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def despill(images, args):
    """Cap excess green within three texels of a keyed pixel on the albedo atlas."""
    import numpy as np
    for img, data in images.items():
        rgb = data[:, :, :3]
        height, width, _ = rgb.shape
        near = np.empty((height, width), dtype=bool)
        for y in range(0, height, 128):
            strip = rgb[y:y+128]
            near[y:y+128] = green_mask(strip.reshape(-1, 3), args).reshape(strip.shape[:2])
        for _ in range(3):
            pad = np.pad(near, 1)
            for y in range(3):
                for x in range(3):
                    near |= pad[y:y+height, x:x+width]
        other = np.maximum(rgb[:, :, 0], rgb[:, :, 2])
        if args.swept_bust:
            # The scan has brown hair. Remove spill on the entire surviving
            # hairline, including dark texels outside the bright-green key.
            other = .80*rgb[:, :, 0] + .20*rgb[:, :, 2]
            near[:] = True
        mask = near & (rgb[:, :, 1] > other)
        if mask.any():
            rgb[:, :, 1][mask] = other[mask]
            img.pixels.foreach_set(data.ravel())
            img.update()
            # A JPEG-backed Blender image may retain the original packed bytes.
            # Write the edited pixels losslessly before packing for glTF export.
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                img.filepath_raw = str(Path(tmp) / "despilled.png")
                img.file_format = "PNG"
                img.save()
                encoded = Path(img.filepath_raw).read_bytes()
                img.pack(data=encoded, data_len=len(encoded))


def main(argv):
    import bpy
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--hue-min", type=float, default=.22)
    p.add_argument("--hue-max", type=float, default=.45)
    p.add_argument("--sat-min", type=float, default=.35)
    p.add_argument("--val-min", type=float, default=.20)
    p.add_argument("--erode-rings", type=int, default=1)
    p.add_argument("--min-island-tris", type=int, default=25)
    p.add_argument("--swept-bust", action="store_true",
                   help="Use the HD swept-hair scan calibration, including painted facial hair")
    p.add_argument("--subdivide", type=int, choices=range(4), default=0,
                   help="Split coarse faces before keying fine painted facial hair")
    p.add_argument("--anchor-head-blend", type=Path)
    p.add_argument("--despill", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)
    if args.swept_bust:
        args.hue_min, args.hue_max, args.sat_min, args.val_min = .22, .47, .27, .56
        args.subdivide, args.erode_rings, args.min_island_tris = 2, 0, 18
    if not (0 <= args.hue_min <= args.hue_max <= 1 and 0 <= args.sat_min <= 1
            and 0 <= args.val_min <= 1 and min(args.erode_rings, args.min_island_tris) >= 0):
        p.error("HSV thresholds must be in [0,1], ring and triangle counts nonnegative")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = template(args.anchor_head_blend) if args.anchor_head_blend else None
    meshes = read_meshes(args.input)
    stats = dict(kept_tris=0, removed_bust_tris=0, removed_speck_tris=0, island_count=0)
    bust, images = [], {}
    for obj in meshes:
        clean_mesh(obj, args, images, stats, bust)
    hair = [obj for obj in meshes if obj.data.polygons]
    if not hair or not bust:
        raise ValueError("Expected both chroma bust faces and surviving hair; check HSV and island settings")
    keyed = np.concatenate(bust)
    top = keyed[:, 2].max()
    # Infer crown from the upper skull, excluding the neck and shoulder base.
    scalp = keyed[keyed[:, 2] >= top-.30*np.ptp(keyed[:, 2])]
    centroid = scalp.mean(axis=0)
    crown = (scalp.min(axis=0)+scalp.max(axis=0))*.5
    crown[2] = top
    length = float(np.ptp(scalp[:, 0]))*1.35
    if length <= 1e-8:
        raise ValueError("Green bust has no measurable scalp width")
    for obj in hair:
        obj["cwe_crown"] = crown.tolist()
        obj["cwe_head_length"] = length
    if args.despill:
        despill(images, args)
    if args.swept_bust:
        from retarget_human_asset import activate
        for obj in hair:
            activate(obj)
            obj.data.calc_loop_triangles()
            dec = obj.modifiers.new("Reduce refined hair surface", "DECIMATE")
            dec.ratio = min(1., 40000/len(obj.data.loop_triangles))
            bpy.ops.object.modifier_apply(modifier=dec.name)
    if rig:
        attach_hair(hair, rig)
        rig.data.pose_position = "POSE"
    lo, hi = bounds(v.co for obj in hair for v in obj.data.vertices)
    stats.update(bbox=[list(lo), list(hi)], scalp_anchor_centroid=centroid.tolist())
    save_asset(args.output, [*hair, *([rig] if rig else [])])
    print(json.dumps(stats))


if __name__ == "__main__":
    launch(__file__, main)
