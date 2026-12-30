"""Build land splines and a naval travel graph for Delfos."""
import re
from itertools import combinations
from pathlib import Path
from struct import pack

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from build_map import HEIGHT, WIDTH, OUT, ROOT, codes, write

OBJECTS = Path("gfx/map/map_object_data")
LAND_HUBS = ("city", "farm", "mine", "port", "wood")


def get_hubs(kind):
    path = ROOT / OBJECTS / f"generated_map_object_locators_{kind}.txt"
    content = path.read_text(encoding="utf-8-sig")
    return {
        int(state): (float(x), float(y))
        for state, x, y in re.findall(r'id=(\d+) position=\{ ([\d.]+) 0 ([\d.]+)', content)
    }


def on_material(a, b, mask):
    """Check each raster pixel along the straight connection, with horizontal wrap."""
    dx = (b[0] - a[0] + WIDTH / 2) % WIDTH - WIDTH / 2
    dy = b[1] - a[1]
    steps = int(max(abs(dx), abs(dy))) + 2
    xs = np.linspace(a[0], a[0] + dx, steps).astype(int) % WIDTH
    ys = np.linspace(a[1], b[1], steps).astype(int)
    return bool(mask[ys, xs].all())


def naval_graph(provinces, sea, port_points):
    mesh_step = 32
    mesh_y, mesh_x = np.mgrid[mesh_step // 2:HEIGHT:mesh_step, mesh_step // 2:WIDTH:mesh_step]
    mesh = sea[mesh_y, mesh_x]
    points = list(zip(mesh_x[mesh], mesh_y[mesh]))
    indexes = {point: index for index, point in enumerate(points)}
    edges = set()
    for i, (x, y) in enumerate(points):
        for dx, dy in ((mesh_step, 0), (0, mesh_step), (mesh_step, mesh_step), (-mesh_step, mesh_step)):
            neighbor = ((x + dx) % WIDTH, y + dy)
            j = indexes.get(neighbor)
            if j is not None and on_material((x, y), neighbor, sea):
                edges.add(tuple(sorted((i, j))))

    tree = cKDTree(points)
    deep_water = ndimage.binary_erosion(sea, iterations=3)
    nodes = [(x, y, int(provinces[y, x]), "sea") for x, y in points]
    harbor_positions = {}
    for state, (world_x, world_y) in port_points.items():
        x, y = int(world_x), HEIGHT - 1 - int(world_y)
        near_water = [
            ((x + dx) % WIDTH, y + dy)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= y + dy < HEIGHT and sea[y + dy, (x + dx) % WIDTH]
        ]
        if not near_water:
            continue
        port_node = len(nodes)
        nodes.append((*near_water[0], int(provinces[y, x]), "harbor"))
        for water_x, water_y in near_water:
            water_node = len(nodes)
            nodes.append((water_x, water_y, int(provinces[water_y, water_x]), "sea"))
            edges.add((port_node, water_node))
            if state not in harbor_positions:
                coastline_x, coastline_y = water_x, water_y
                for distance in range(3, 15):
                    for dx, dy in ((distance, 0), (-distance, 0), (0, distance), (0, -distance)):
                        candidate = ((water_x + dx) % WIDTH, water_y + dy)
                        if 0 <= candidate[1] < HEIGHT and deep_water[candidate[1], candidate[0]]:
                            if on_material((water_x, water_y), candidate, sea):
                                coastline_x, coastline_y = candidate
                                break
                    if (coastline_x, coastline_y) != (water_x, water_y):
                        break
                harbor_positions[state] = (coastline_x + 0.25, HEIGHT - coastline_y - 0.25)
            _, nearby = tree.query((water_x, water_y), k=48)
            matches = [
                int(j) for j in nearby
                if on_material((water_x, water_y), points[j], sea)
            ][:4]
            edges.update((j, water_node) for j in matches)

    node_text = [
        f'{{ province=x{color:06X} x={x} y={HEIGHT - 1 - y} type={kind} }}'
        for x, y, color, kind in nodes
    ]
    edge_text = [f'{{ from={a} to={b} }}' for a, b in sorted(edges)]
    write("common/travel_network/naval_network.txt",
          "nodes={\n" + "\n".join(node_text) + "\n}\nconnections={\n" + "\n".join(edge_text) + "\n}\n")
    print(f"Naval graph: {len(nodes)} nodes and {len(edges)} connections.")
    return harbor_positions


def write_splines(anchors, connections):
    # Clausewitz spline record layout documented by RandomParadox's Splnet.h.
    # https://github.com/panik4/RandomParadox/blob/main/include/vic3/Splnet.h
    records = sorted(anchors.items())
    edges = sorted(connections)
    path = ROOT / "gfx/map/spline_network/spline_network.splnet"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as target:
        target.write(pack("<9HIHIHIH", 0xEE, 1, 12, 4, 0, 0x45A, 1, 3, 12,
                          len(records), 12, len(edges), 12, len(edges), 4))
        target.write(pack("<4H", 0x5F4, 1, 3, 3))
        for index, (hub_id, (x, y)) in enumerate(records):
            end = 4 if index == len(records) - 1 else 3
            target.write(pack("<3HI4HfHf3H", 11, 1, 20, hub_id, 76, 1, 3, 13, x, 13, y, 4, 4, end))
        target.write(pack("<4H", 0x5F5, 1, 3, 3))
        for index, (a, b, _) in enumerate(edges):
            end = 4 if index == len(edges) - 1 else 3
            target.write(pack("<3H2I4HIHI3H", 11, 1, 0x29C, index * 256, 0,
                              0x5F7, 1, 3, 20, a, 20, b, 4, 4, end))
        target.write(pack("<4H", 0x5F6, 1, 3, 3))
        for index, (a, b, kind) in enumerate(edges):
            end = 4 if index == len(edges) - 1 else 3
            target.write(pack("<3H2I4H2I3H", 11, 1, 0x29C, a * 64 + kind, b * 8,
                              0x5F5, 1, 3, 0x29C, index * 256, 0, 4, 4, end))
    print(f"Spline network: {len(records)} anchors and {len(edges)} connections.")


def main():
    bitmap = np.asarray(Image.open(OUT / "provinces.png"), dtype=np.int32)
    provinces = (bitmap[..., 0] << 16) + (bitmap[..., 1] << 8) + bitmap[..., 2]
    config = (OUT / "default.map").read_text()
    ocean_codes = codes(re.search(r"sea_starts\s*=\s*\{([^}]*)", config)[1])
    sea = np.isin(provinces, ocean_codes)
    land = np.asarray(Image.open(OUT / "rivers.png")) == 255
    kinds = {kind: get_hubs(kind) for kind in LAND_HUBS}
    harbors = naval_graph(provinces, sea, kinds["port"])

    anchors = {
        state * 100 + role: point
        for role, hubs in enumerate(kinds.values())
        for state, point in hubs.items()
    }
    anchors.update({0x800000 | (state * 100): point for state, point in harbors.items()})
    connections = set()
    for state in kinds["city"]:
        hubs = [state * 100 + role for role in range(len(LAND_HUBS)) if state * 100 + role in anchors]
        for a, b in combinations(hubs, 2):
            x1, y1 = anchors[a]
            x2, y2 = anchors[b]
            if on_material((x1, HEIGHT - y1), (x2, HEIGHT - y2), land):
                connections.add((a, b, 0))
    write_splines(anchors, connections)
    write("gfx/map/spline_network/game_road_data.txt", "state_region_road_strips={}\n")


if __name__ == "__main__":
    main()
