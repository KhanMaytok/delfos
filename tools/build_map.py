"""Build Delfos from the two source PNGs and the installed game's map schema."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
GAME = Path(json.loads((ROOT / "delfos.code-workspace").read_text())["folders"][1]["path"])
OUT = ROOT / "map_data"
WIDTH, HEIGHT = Image.open(GAME / "map_data/provinces.png").size
SIZE = WIDTH, HEIGHT
TOKEN = r"x[0-9a-fA-F]{6}"
rng = np.random.default_rng(1836)


def read(path):
    return (GAME / path).read_text(encoding="utf-8-sig")


def write(path, contents):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = "utf-8-sig" if path.suffix == ".txt" else "utf-8"
    path.write_text(contents, encoding=encoding)


def codes(text):
    return [int(token[1:], 16) for token in re.findall(TOKEN, text)]


def rgb(values):
    return np.stack([values >> 16, values >> 8, values], axis=-1).astype("uint8")


def partition(points, groups, output):
    """Split pixel coordinates by target area, keeping related states together."""
    if len(groups) == 1:
        output[tuple(points.T)] = groups[0][0]
        return
    weights = np.array([weight for _, weight in groups])
    split = np.searchsorted(np.cumsum(weights), weights.sum() * 0.5) + 1
    split = min(split, len(groups) - 1)
    cut = round(len(points) * weights[:split].sum() / weights.sum())
    cut = min(max(cut, split), len(points) - (len(groups) - split))
    axis = int(np.argmax(np.ptp(points, axis=0)))
    second = points[:, 1 - axis] / (2 * WIDTH)
    order = np.argpartition(points[:, axis] + 13 * np.sin(points[:, 1 - axis] / 29) + second, cut)
    partition(points[order[:cut]], groups[:split], output)
    partition(points[order[cut:]], groups[split:], output)


def pack_heightmap(height):
    # The atlas is addressed from its bottom edge. Each tile shares an edge
    # sample with its neighbor, and the right edge wraps back to the first column.
    tile = 65
    cols, rows = height.shape[1] // 64, height.shape[0] // 64
    atlas_cols = 128
    atlas_rows = (cols * rows + atlas_cols) // atlas_cols
    atlas = np.zeros((atlas_rows * tile, atlas_cols * tile), np.uint16)
    lookup = np.empty((rows, cols, 4), np.uint8)
    for y, x in np.ndindex(rows, cols):
        index = y * cols + x
        row, col = divmod(index, atlas_cols)
        top = (atlas_rows - row - 1) * tile
        xs = (x * 64 + np.arange(tile)) % height.shape[1]
        ys = np.minimum(y * 64 + np.arange(tile), height.shape[0] - 1)
        atlas[top:top + tile, col * tile:(col + 1) * tile] = height[np.ix_(ys, xs)]
        lookup[y, x] = col, row, 1, 0
    empty_row, empty_col = divmod(cols * rows, atlas_cols)
    Image.fromarray(atlas).save(OUT / "packed_heightmap.png", compress_level=3)
    Image.fromarray(lookup).save(OUT / "indirection_heightmap.png")
    write("map_data/heightmap.heightmap", f'''heightmap_file="map_data/packed_heightmap.png"
indirection_file="map_data/indirection_heightmap.png"
original_heightmap_size={{ {WIDTH * 2} {HEIGHT * 2} }}
tile_size=65
should_wrap_x=yes
level_offsets={{ {{ 0 0 }} {{ 0 0 }} {{ 0 0 }} {{ 0 0 }} {{ 0 0 }} }}
max_compress_level=4
empty_tile_offset={{ {empty_col} {empty_row} }}
''')


def blocks(text, starts):
    matches = list(re.finditer(starts, text, re.M))
    ends = [m.start() for m in matches[1:]] + [len(text)]
    return [(match.group(1), text[match.start():end]) for match, end in zip(matches, ends)]


def main(height_path, relief_path):
    OUT.mkdir(exist_ok=True)
    relief = Image.open(relief_path).convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
    colors = np.asarray(relief)
    land = colors[:, :, 0] >= colors[:, :, 2]
    # Treat snow as land using the blue tint of the surrounding water.
    water_labels, _ = ndimage.label(~land)
    ocean = np.isin(water_labels, np.unique(np.r_[water_labels[:, 0], water_labels[:, -1], water_labels[0], water_labels[-1]])[1:])
    lake = ~land & ~ocean
    del water_labels
    print("Land, ocean, lake pixels:", land.sum(), ocean.sum(), lake.sum(), flush=True)

    default = read("map_data/default.map")
    sea_codes = codes(re.search(r"sea_starts\s*=\s*\{([^}]*)", default)[1])
    lake_codes = codes(re.search(r"lakes\s*=\s*\{([^}]*)", default)[1])
    states = {}
    sea_ids = {}
    source_files = {}
    for path in sorted((GAME / "map_data/state_regions").glob("*.txt")):
        source = read(path.relative_to(GAME))
        source_files[path.name] = source
        for name, body in blocks(source, r"^(STATE_\w+)\s*=\s*\{"):
            provinces = codes(re.search(r"\bprovinces\s*=\s*\{([^}]*)", body)[1])
            state_id = int(re.search(r"\bid\s*=\s*(\d+)", body)[1])
            if path.name == "99_seas.txt":
                sea_ids.update(dict.fromkeys(provinces, state_id))
            elif provinces:
                states[name] = (state_id, provinces, body)

    province_owners = {}
    for path in (GAME / "common/history/states").glob("*.txt"):
        history = re.sub(r"#[^\n]*", "", read(path.relative_to(GAME)))
        for owner, owned in re.findall(r'country\s*=\s*"?c:(\w+)"?\s+owned_provinces\s*=\s*\{([^}]*)', history):
            province_owners.update(dict.fromkeys(codes(owned), owner))
    grouped = {}
    for name, (_, provinces, _) in states.items():
        owner = Counter(province_owners.get(code, "") for code in provinces).most_common(1)[0][0]
        grouped.setdefault(owner or name, []).append(name)
    groups = sorted(grouped)
    rng.shuffle(groups)

    assigned = np.zeros((HEIGHT, WIDTH), np.int32)
    # Partition land by country, then by state, then by its original provinces.
    names = [name for group in groups for name in grouped[group]]
    state_index = {name: index + 1 for index, name in enumerate(names)}
    partition(np.argwhere(land), [(state_index[name], 10 + len(states[name][1])) for name in names], assigned)
    bounds = ndimage.find_objects(assigned)
    coast = land & ndimage.binary_dilation(ocean)
    provinces = np.zeros_like(assigned)
    positions = {}
    coastal_positions = {}
    for name, index in state_index.items():
        region = bounds[index - 1]
        local_mask = assigned[region] == index
        points = np.argwhere(local_mask)
        _, ids, body = states[name]
        ordered_ids = sorted(ids, key=lambda code: province_owners.get(code, ""))
        partition(points, [(code, 1) for code in ordered_ids], provinces[region])

        local_coast = coast[region] & local_mask
        old_port = re.search(r'(?m)^\s*port\s*=\s*"(x[0-9a-fA-F]{6})"', body)
        if np.any(local_coast):
            shore_points = np.argwhere(local_coast)
            shore_y, shore_x = shore_points[len(shore_points) // 2]
            shore_code = int(provinces[region][shore_y, shore_x])
            if old_port:
                original = int(old_port[1][1:], 16)
                patch = provinces[region]
                was_port = patch == original
                patch[patch == shore_code] = original
                patch[was_port] = shore_code
                shore_code = original
            coastal_positions[name] = (region[0].start + shore_y, region[1].start + shore_x, shore_code)

        local = provinces[region]
        for code in ids:
            coords = np.argwhere(local == code)
            middle = coords.mean(axis=0)
            y, x = coords[np.argmin(np.sum((coords - middle) ** 2, axis=1))]
            positions[code] = (region[0].start + y, region[1].start + x)

    print("Placed", len(states), "states and", len(positions), "land provinces", flush=True)
    partition(np.argwhere(ocean), [(code, 1) for code in sea_codes], provinces)
    partition(np.argwhere(lake), [(code, 1) for code in lake_codes], provinces)
    assert set(np.unique(provinces)) == set(positions) | set(sea_codes) | set(lake_codes)
    Image.fromarray(rgb(provinces)).save(OUT / "provinces.png", compress_level=3)
    write("map_data/default.map", default)
    header = read("map_data/adjacencies.csv").splitlines()[0]
    write("map_data/adjacencies.csv", header)

    rivers = Image.fromarray(np.where(land, 255, 254).astype("uint8"))
    rivers.putpalette(Image.open(GAME / "map_data/rivers.png").getpalette())
    rivers.save(OUT / "rivers.png")
    nearest_ocean = ndimage.distance_transform_edt(~ocean, return_distances=False, return_indices=True)

    updated = {}
    for name, (state_id, ids, body) in states.items():
        body = re.sub(r'(?m)^\s*(?:port|naval_exit_id)\s*=.*\n', "\n", body)
        if name in coastal_positions:
            y, x, code = coastal_positions[name]
            sea_y, sea_x = nearest_ocean[:, y, x]
            exit_id = sea_ids[int(provinces[sea_y, sea_x])]
            body = re.sub(r"(\bid\s*=\s*\d+)", rf'\g<1>\n    port = "x{code:06X}"\n    naval_exit_id = {exit_id}', body, count=1)
        updated[name] = body
    del nearest_ocean
    for filename, source in source_files.items():
        pairs = blocks(source, r"^(STATE_\w+)\s*=\s*\{")
        if filename != "99_seas.txt":
            prefix = source[:source.index(pairs[0][1])]
            write(f"map_data/state_regions/{filename}", prefix + "".join(updated.get(name, body) for name, body in pairs))

    for kind in ("city", "port", "farm", "mine", "wood"):
        path = f"gfx/map/map_object_data/generated_map_object_locators_{kind}.txt"
        header = read(path).split("instances={", 1)[0]
        entries = []
        for name, (state_id, _, body) in states.items():
            if kind == "port":
                if name not in coastal_positions:
                    continue
                y, x, _ = coastal_positions[name]
            else:
                match = re.search(rf'\b{kind}\s*=\s*"?({TOKEN})', body)
                if match is None:
                    continue
                y, x = positions[int(match[1][1:], 16)]
            entries.append(f'\t\t{{ id={state_id} position={{ {x + 0.5} 0 {HEIGHT - y - 0.5} }} rotation={{ 0 0 0 1 }} scale={{ 1 1 1 }} }}')
        write(path, header + "instances={\n" + "\n".join(entries) + "\n\t}\n}\n")

    fortification_path = "gfx/map/map_object_data/fortification_locators.txt"
    fortification_header = read(fortification_path).split("instances={", 1)[0]
    entries = []
    for index, (y, x, _) in enumerate(coastal_positions.values()):
        entries.append(f'\t\t{{ id={index} position={{ {x + 0.5} 0 {HEIGHT - y - 0.5} }} rotation={{ 0 0 0 1 }} scale={{ 1 1 1 }} }}')
    write(fortification_path, fortification_header + "instances={\n" + "\n".join(entries) + "\n\t}\n}\n")

    raw = Image.open(height_path).convert("L")
    # Fit measured crop of the 16:9 source to the Mercator relief reference.
    crop = (raw.width * 0.00063, raw.height * 0.17758, raw.width * 0.99929, raw.height * 0.82185)
    source = np.asarray(raw.resize((WIDTH * 2, HEIGHT * 2), Image.Resampling.BILINEAR, box=crop))
    height = np.empty(source.shape, dtype=np.uint16)
    for y in range(HEIGHT):
        land_row = np.repeat(land[y], 2)
        values = source[y * 2:y * 2 + 2].astype(np.int32)
        height[y * 2:y * 2 + 2] = np.where(
            land_row, 4780 + np.maximum(values - 99, 0) * 165,
            np.clip(4600 + (values - 99) * 53, 0, 4600),
        )
    height_image = Image.fromarray(height)
    height_image.save(OUT / "heightmap.png", compress_level=3)
    pack_heightmap(height)

    terrain = []
    for code, (y, x) in positions.items():
        height_at_center = int(height[2 * y, 2 * x])
        kind = "mountain" if height_at_center > 20500 else "hills" if height_at_center > 13000 else "plains"
        terrain.append(f'x{code:06X}="{kind}"')
    base_terrain = read("map_data/province_terrains.txt")
    base_water = [line for line in base_terrain.splitlines() if (match := re.match(TOKEN, line)) and int(match[0][1:], 16) not in positions]
    terrain_lines = sorted(terrain + base_water)
    # The 1.15.3 loader skips the first terrain assignment in a mod override.
    write("map_data/province_terrains.txt", "# Delfos province terrain\n" + "\n".join(terrain_lines[:1] + terrain_lines) + "\n")

    palette = np.full((1 << 24, 3), (130, 133, 115), dtype=np.uint8)
    for code in sea_codes + lake_codes:
        palette[code] = (31, 61, 77)
    for code, owner in province_owners.items():
        if owner:
            palette[code] = political_colors.setdefault(owner, rng.integers(75, 233, size=3, dtype=np.uint8))
    preview = Image.fromarray(palette[provinces[::4, ::4]])
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=15)
    main_owners = Counter(province_owners.values()).most_common(24)
    for owner, _ in main_owners:
        centers = np.array([position for code, position in positions.items() if province_owners.get(code) == owner])
        if len(centers) < 60:
            continue
        center = np.median(centers, axis=0)
        y, x = centers[np.argmin(np.sum((centers - center) ** 2, axis=1))]
        draw.text((x / 4, y / 4), owner, font=font, anchor="mm", fill="white", stroke_width=2, stroke_fill="#20252a")
    preview.save(ROOT / "mapa-politico.png")
    print("Generated map layers and political preview", flush=True)


political_colors = {}
if __name__ == "__main__":
    main(*sys.argv[1:])
