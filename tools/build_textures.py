"""Render map textures for the generated Delfos geography."""
import sys

import numpy as np
from PIL import Image

from build_map import GAME, OUT, ROOT, SIZE


def dds(image, folder, name, compression="DXT1"):
    path = ROOT / "gfx/map" / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, pixel_format=compression)


def main(relief_path):
    relief = Image.open(relief_path).convert("RGB")
    land = Image.open(OUT / "rivers.png").point(lambda pixel: 255 if pixel == 255 else 0).convert("L")
    shade = Image.open(OUT / "heightmap.png").point(lambda pixel: pixel * 0.0038).convert("L")
    shade = shade.resize(SIZE, Image.Resampling.BILINEAR)
    # Keep the reference's fine relief in an original parchment palette.
    detail = relief.convert("L").resize(SIZE, Image.Resampling.BILINEAR)
    luminance = np.asarray(detail, dtype=np.float32) / 255
    paper = np.clip(luminance[:, :, None] * 43 + [151, 143, 106], 0, 255).astype("uint8")
    land_paper = Image.fromarray(paper)
    water = Image.new("RGB", SIZE, (60, 88, 103))
    paper_map = Image.composite(land_paper, water, land)
    dds(paper_map, "textures", "flatmap.dds")
    dds(paper_map, "textures", "flatmap_newsletter_bonus.dds")
    dds(land.convert("RGB"), "textures", "land_mask.dds")
    blank = Image.new("RGBA", (1024, 512))
    for name in ("flatmap_overlay.dds", "flatmap_overlay_newsletter_bonus.dds"):
        dds(blank, "textures", name, "DXT5")

    height = np.asarray(shade, dtype=np.float32) / 255
    green = np.clip(height[:, :, None] * [158, 131, 109] + [69, 81, 49], 0, 255)
    land_color = Image.fromarray(green.astype("uint8"))
    color = Image.composite(land_color, water, land).resize((4096, 2048), Image.Resampling.BILINEAR)
    dds(color, "textures", "colormap.dds")
    dds(Image.new("RGB", (2048, 904), (38, 69, 88)), "water", "watercolor_rgb_waterspec_a.dds")
    dds(Image.new("RGB", (1024, 452)), "water", "foam_map.dds")

    terrain = ROOT / "gfx/map/terrain"
    terrain.mkdir(parents=True, exist_ok=True)
    base_terrain = GAME / "gfx/map/terrain"
    # Use known material indices sampled from the base detail index texture.
    lookup = Image.open(base_terrain / "detail_index.tga")
    intensity = Image.open(base_terrain / "detail_intensity.tga")
    for name, sample in (("detail_index.tga", lookup), ("detail_intensity.tga", intensity)):
        Image.new("RGBA", SIZE, sample.getpixel((SIZE[0] // 2, SIZE[1] // 2))).save(terrain / name, compression="tga_rle")
    print("Generated the parchment map and terrain textures", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
