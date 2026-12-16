#!/usr/bin/env python3
"""Rasterize OSM using Boucek et al.'s osmclcplus release_1_0 translation tables.

Install: python -m pip install "osmnx>=2,<3" "shapely>=2.1" rasterio
Match a reference raster:
  python osm_landcover.py --reference dem.tif --out lulc.tif
Manual extent (downtown Binghamton, NY):
  python osm_landcover.py --bbox -75.916 42.097 -75.911 42.101 --epsg 32618 --resolution 1 --out bing.tif

BBox is WGS84 west south east north. Resolution is in output CRS units.
SOLWEIG v5.2 surface codes: 0 PAVING, 1 ASPHALT, 2 BUILDING,
5 GRASS, 6 SOIL, 7 WATER. Unmapped pixels use the nearest broad land use within 100 m, then grass.
See --help for download modes and replay with a local OSM XML extract.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import contextmanager, nullcontext

import numpy as np
import osmnx as ox
import rasterio
import requests
import shapely
from osmnx._errors import InsufficientResponseError
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

# Internal classes remain unchanged for geometry, gap filling and ortho rules.
# Index 0 is an unclassified pixel and must not reach the output.
_LOOKUP = np.array([0, 7, 5, 6, 1, 2, 0], dtype=np.uint8)
LEGEND = {0: "PAVING", 1: "ASPHALT", 2: "BUILDING", 5: "GRASS", 6: "SOIL", 7: "WATER"}
COLORS = {0: (226,213,187), 1: (146,146,146), 2: (164,77,70), 5: (122,181,88),
          6: (183,139,96), 7: (50,136,195)}


def encode(classes):
    """Encode a filled block of internal class IDs in one pass."""
    if classes.min() < 1 or classes.max() > 6:
        raise ValueError("Expected internal OSM codes 1 through 6 after gap filling")
    return _LOOKUP[classes]


NAIP_SERVICE = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"


def windows(width, height, size=1024):
    for y in range(0, height, size):
        for x in range(0, width, size):
            yield Window(x, y, min(size, width-x), min(size, height-y))


def read_rgbn(src, window=None):
    bands = src.read([1,2,3,4], window=window)
    valid = np.all(src.read_masks([1,2,3,4], window=window) > 0, axis=0)
    valid &= np.any(bands > 0, axis=0)
    return bands, valid


@contextmanager
def ortho_reader(args, crs, grid, width, height):
    """Yield a function reading aligned uint8 RGB-NIR and its validity mask."""
    if args.osm_only:
        yield None
        return
    if args.ortho:
        with rasterio.open(args.ortho) as src:
            if (not src.crs or src.count < 4 or any(t != 'uint8' for t in src.dtypes[:4])
                    or src.colorinterp[3] == rasterio.enums.ColorInterp.alpha):
                raise ValueError("--ortho needs georeferenced uint8 red, green, blue, NIR bands in that order.")
            with WarpedVRT(src, crs=crs, transform=grid, width=width,
                           height=height, resampling=Resampling.bilinear) as aligned:
                yield lambda win: read_rgbn(aligned, win)
        return

    spatial_ref = crs.to_epsg() or json.dumps({"wkt": crs.to_wkt(version="WKT1_ESRI")})
    cache = args.cache / "naip"
    cache.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, read=0, connect=1, status_forcelist=[429,503])))
        def read_tile(win):
            tile_grid = window_transform(win, grid)
            w, h = int(win.width), int(win.height)
            corners = [tile_grid * pt for pt in ((0, 0), (w, 0), (w, h), (0, h))]
            xs, ys = zip(*corners)
            extent = min(xs), min(ys), max(xs), max(ys)
            warp = grid.b != 0 or grid.d != 0 or grid.a <= 0 or grid.e >= 0
            if warp:
                step = min(math.hypot(grid.a, grid.d), math.hypot(grid.b, grid.e))
                nx = max(1, math.ceil((extent[2]-extent[0])/step))
                ny = max(1, math.ceil((extent[3]-extent[1])/step))
            else:
                nx, ny = w, h
            params = dict(bbox=",".join(map(str, extent)), bboxSR=spatial_ref,
                          imageSR=spatial_ref, size=f"{nx},{ny}", adjustAspectRatio="false",
                          format="tiff", f="image", bandIds="0,1,2,3", pixelType="U8",
                          interpolation="RSP_BilinearInterpolation",
                          renderingRule='{"rasterFunction":"None"}')
            key = hashlib.sha256((NAIP_SERVICE+json.dumps(params,sort_keys=True)).encode()).hexdigest()
            path = cache / (key + ".tif")
            def read_checked(file):
                with rasterio.open(file) as src:
                    if (src.count != 4 or src.dtypes != ("uint8",)*4 or
                            src.crs != crs or
                            (src.width,src.height) != (nx,ny) or
                            not src.transform.almost_equals(rasterio.transform.from_bounds(*extent,nx,ny),precision=1e-8)):
                        raise ValueError("NAIP export has unexpected bands, dimensions or georeferencing.")
                    if warp:
                        with WarpedVRT(src, crs=crs, transform=tile_grid, width=w, height=h,
                                       resampling=Resampling.bilinear) as aligned:
                            return read_rgbn(aligned)
                    return read_rgbn(src)
            if path.exists():
                return read_checked(path)
            split_marker = path.with_suffix(".split")
            def read_pieces(size):
                bands = np.empty((4, h, w), dtype=np.uint8)
                valid = np.empty((h, w), dtype=bool)
                for part in windows(w, h, size):
                    child = Window(win.col_off + part.col_off, win.row_off + part.row_off,
                                   part.width, part.height)
                    rows, cols = part.toslices()
                    bands[:, rows, cols], valid[rows, cols] = read_tile(child)
                return bands, valid
            longest = max(w, h)
            if longest > 512:
                return read_pieces(512)
            if split_marker.exists() and longest > 128:
                return read_pieces((longest + 1) // 2)
            try:
                response = session.get(NAIP_SERVICE, params=params, timeout=(15,45))
                response.raise_for_status()
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                status = getattr(exc.response, "status_code", None)
                if isinstance(exc, requests.HTTPError) and status not in (500,502,504):
                    raise
                if longest <= 128:
                    raise RuntimeError(f"NAIP export unavailable at {window_bounds(win,grid)} after "
                                       "subdivision. Rerun to reuse cached tiles, or use --ortho.") from exc
                print(f"NAIP request failed for {w} x {h}; downloading smaller pieces.", flush=True)
                split_marker.touch()
                return read_pieces((longest + 1) // 2)
            if response.content[:2] not in (b"II",b"MM"):
                raise RuntimeError(f"NAIP export did not return TIFF: {response.text[:300]}")
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                stage = Path(tmp) / "tile.tif"
                stage.write_bytes(response.content)
                result = read_checked(stage)
                os.replace(stage,path)
            return result
        yield read_tile


def refine(prior, weak, bands, valid):
    """Conservative digital-number rules for illuminated, weakly mapped ground."""
    r,g,b,n = bands.astype(np.float32)
    ndvi = (n-r) / np.maximum(n+r,1)
    mean = (r+g+b)/3
    chroma = (np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])) / np.maximum(mean,1)
    eligible = weak & valid & (mean >= 45) & (prior != 1) & (prior != 5)
    vegetation = eligible & (ndvi >= 0.15) & (n >= 45)
    mineral = eligible & (ndvi <= 0.05)
    pavement = mineral & (chroma <= 0.23) & (mean >= 62)
    soil = mineral & (r >= 75) & (r > 1.09*g) & (g > 1.08*b) & (r > 1.25*b)
    out = prior.copy()
    out[vegetation] = 2
    out[soil] = 3
    out[pavement & ~soil] = 4
    return out, vegetation | soil | pavement


class RoadWidths:
    def __init__(self, directory, read_image, width, height, grid, to_output):
        self.grid = grid
        self.to_output = to_output
        self.tested = self.wider = self.narrower = self.valid_pixels = 0
        # One byte per pixel on disk: 0 unknown, 1 pavement-like, 2 verge-like.
        self.evidence = np.memmap(Path(directory) / "road_edges.bin", mode="w+",
                                  shape=(height, width), dtype="uint8")
        for win in windows(width, height):
            bands, valid = read_image(win)
            self.valid_pixels += int(valid.sum())
            prior = np.full(valid.shape, 2, dtype="uint8")
            labels, decided = refine(prior, valid, bands, valid)
            evidence = np.zeros(valid.shape, dtype="uint8")
            evidence[decided] = 2
            evidence[decided & (labels == 4)] = 1
            self.evidence[win.toslices()] = evidence

    def close(self):
        # Release the mapped file before its temporary directory is removed on Windows.
        del self.evidence

    def sample(self, points):
        x, y = self.to_output(points[..., 0], points[..., 1])
        col, row = (~self.grid) * (x, y)
        row, col = np.floor(row).astype(int), np.floor(col).astype(int)
        h, w = self.evidence.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        result = np.zeros(row.shape, dtype="uint8")
        result[inside] = self.evidence[row[inside], col[inside]]
        return result

    def radius(self, geom, prior):
        self.tested += 1
        estimates = []
        for line in shapely.get_parts(geom):
            if line.length < 14:
                continue
            # Avoid way endpoints. Local tangents follow bends in the centerline.
            stations = np.linspace(4, line.length - 4, min(201, int((line.length - 8)/5) + 1))
            if len(stations) < 3:
                continue
            def coordinates(dist):
                return shapely.get_coordinates(shapely.line_interpolate_point(line, dist))
            centers = coordinates(stations)
            tangent = coordinates(stations + 1) - coordinates(stations - 1)
            norm = np.linalg.norm(tangent, axis=1)
            usable = norm > 0.01
            normal = tangent[usable][:, [1,0]] * [-1,1] / norm[usable,None]
            centers = centers[usable]
            offsets = np.arange(0, 2*prior + 3, 0.5)
            left = self.sample(centers[:,None,:] + normal[:,None,:]*offsets[None,:,None])
            right = self.sample(centers[:,None,:] - normal[:,None,:]*offsets[None,:,None])
            for a,b in zip(left,right):
                edges = []
                for side in (a,b):
                    # Require pavement inside and two consecutive verge samples outside.
                    transitions = np.flatnonzero((side[1:-1] == 2) & (side[2:] == 2)) + 1
                    for k in transitions:
                        inner = side[:k]
                        if (inner.size >= 2 and inner[-1] == 1 and np.mean(inner == 1) >= 0.70
                                and not np.any(inner == 2)):
                            edges.append(offsets[k] - 0.25)
                            break
                if len(edges) == 2 and min(edges) >= 0.45*max(edges):
                    estimates.append(sum(edges)/2)
        if len(estimates) < 3:
            return prior
        median = float(np.median(estimates))
        if np.median(np.abs(np.asarray(estimates) - median)) > max(0.75, 0.25*median):
            return prior
        fitted = round(2*np.clip(median, 0.5*prior, 2*prior))/2
        if abs(fitted - prior) < 0.5:
            return prior
        self.wider += int(fitted > prior)
        self.narrower += int(fitted < prior)
        return fitted


COMMIT = "18c74cbb2937dc933230d97c975f4e672aa1ea21"
ROOT = f"https://raw.githubusercontent.com/ctu-geoforall-lab/osmclcplus/{COMMIT}"
FILES = {
    "supplementary-tables/lulc_codes.csv": "ea488ba9c39702f1f944ddd4d196c558140a0e950df9afc4b28653d04e4356c8",
    "supplementary-tables/lulc_symbology.csv": "a13bbbeefdafb63e6b27605b832fe3bb238afb674af00f59b0f6741b009fd35f",
    "supplementary-tables/osm_key_coding.csv": "217a4a10722b889f55e1e69e2e48f329872f8ec3eebaac76e7dafd37c4bf9c82",
    "translation-tables/osm_polygon_to_lulc.csv": "c195a3c8c983a48c6c0e88b54e21763441570881572aceed253d894082e1e763",
    "translation-tables/osm_line_to_lulc.csv": "86973480b9ffaba9ac95f12fbc882b3b34560df96e932f75b4f27849f9df50e5",
}
# Experiment-specific precedence, highest last. Within the same tier, the smaller original geometry takes precedence in overlaps.
TIERS = [[110], [19], [13,14,16,17,20,30,40,41,50,60,70,90,100],
         [15,80], [18,11,12], [31,10]]
RANK = {code: i for i, tier in enumerate(TIERS) for code in tier}
HEADERS = {"User-Agent": "osm-landcover-experiment/1.0 (OSM raster GIS research)"}


def cache_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def tables(cache):
    streams = {}
    for name, digest in FILES.items():
        path = cache / COMMIT / Path(name).name
        data = path.read_bytes() if path.exists() else b""
        if hashlib.sha256(data).hexdigest() != digest:
            response = requests.get(f"{ROOT}/{name}", headers=HEADERS, timeout=60)
            response.raise_for_status()
            data = response.content
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            cache_bytes(path, data)
        streams[path.stem] = io.StringIO(data.decode("utf-8-sig"))
    keys = dict(csv.reader(streams["osm_key_coding"]))
    codes = {row["Class"]: int(row["Code"]) for row in
             csv.DictReader(streams["lulc_codes"], delimiter=";")}
    colors = {int(code): tuple(map(int, rgb)) for code, *rgb in
              csv.reader(streams["lulc_symbology"])}
    rules = {}
    for kind in ("line", "polygon"):
        lookup = {}
        for row in csv.DictReader(streams[f"osm_{kind}_to_lulc"], delimiter=";"):
            code, = [v for k, v in codes.items() if row[k] == "1"]
            key = keys[row["osm_key"]], row["hodnota"]
            # Preserve file order for duplicate, conflicting rows.
            lookup.setdefault(key, (code, float(row.get("buffer", 0))))
        rules[kind] = lookup
    return rules, {v: k for k, v in codes.items()}, colors


def load_map(path, tags, polygon_rules):
    """Complete multipolygons touched by the map API before OSMnx assembles rings."""
    root = ET.parse(path).getroot()
    ids = {kind: {item.get("id") for item in root.findall(kind)}
           for kind in ("node", "way")}
    repaired = False
    for relation in root.findall("relation"):
        attrs = {t.get("k"): t.get("v") for t in relation.findall("tag")}
        if attrs.get("type") != "multipolygon" or not (any(kv in polygon_rules for kv in attrs.items()) or surface_rule(attrs, "polygon", {"polygon":polygon_rules})):
            continue
        members = {m.get("ref") for m in relation.findall("member") if m.get("type") == "way"}
        missing = members - ids["way"]
        if not missing:
            continue
        rid = relation.get("id")
        version = relation.get("version", "latest")
        relation_path = path.parent / f"relation_{rid}_v{version}.osm"
        if relation_path.exists():
            full = ET.parse(relation_path).getroot()
        else:
            response = requests.get(f"https://api.openstreetmap.org/api/0.6/relation/{rid}/full",
                                    headers=HEADERS, timeout=120)
            response.raise_for_status()
            full = ET.fromstring(response.content)
            if full.tag != "osm":
                raise ValueError(f"Invalid OSM response for relation {rid}")
            cache_bytes(relation_path, response.content)
        if not missing.issubset({way.get("id") for way in full.findall("way")}):
            raise ValueError(f"Relation {rid} changed since the bbox fetch. Retry with a fresh --cache.")
        for kind in ("node", "way"):
            for item in full.findall(kind):
                identifier = item.get("id")
                if identifier not in ids[kind] and (kind == "node" or identifier in missing):
                    root.append(item)
                    ids[kind].add(identifier)
        repaired = True
    if not repaired:
        return ox.features_from_xml(path, tags=tags)
    with tempfile.TemporaryDirectory() as temp:
        complete = Path(temp) / "complete.osm"
        ET.ElementTree(root).write(complete, encoding="utf-8", xml_declaration=True)
        return ox.features_from_xml(complete, tags=tags)


def fetch(bounds, rules, args):
    """Use a cached map extract for small boxes, Overpass for larger ones."""
    w, s, e, n = bounds
    tags = {key: True for lookup in rules.values() for key, _ in lookup}
    tags.update(landcover=True, place="square", footway="sidewalk", **{"area:highway": "pedestrian"})
    if args.osm_xml:
        return ox.features_from_xml(args.osm_xml, tags=tags), str(args.osm_xml)
    if args.source == "overpass" or (args.source == "auto" and (e-w)*(n-s) > 0.0025):
        ox.settings.cache_folder = str(args.cache / "overpass")
        return ox.features_from_bbox(bounds, tags), "Overpass"
    coords = ",".join(f"{x:.8f}" for x in bounds)
    path = args.cache / "map" / (hashlib.sha256(coords.encode()).hexdigest() + ".osm")
    if not path.exists():
        r = requests.get("https://api.openstreetmap.org/api/0.6/map",
                         params={"bbox": coords}, headers=HEADERS, timeout=120)
        if r.status_code == 400 and args.source == "auto":
            print("Map API declined this extent. Trying Overpass.")
            ox.settings.cache_folder = str(args.cache / "overpass")
            return ox.features_from_bbox(bounds, tags), "Overpass"
        r.raise_for_status()
        if b"<osm " not in r.content[:2048]:
            raise ValueError("OSM map endpoint returned an unexpected document.")
        cache_bytes(path, r.content)
    return load_map(path, tags, rules["polygon"]), str(path)


def project(a, b):
    transformer = Transformer.from_crs(a, b, always_xy=True)
    return lambda geometry: shapely.transform(geometry, transformer.transform, interleaved=False)


# The classification rules below use internal v3 IDs plus 6 for paving until final export.
SURFACES = {
    **dict.fromkeys("concrete concrete:plates concrete:lanes paving_stones paving_stones:lanes brick bricks sett cobblestone cobblestone:flattened unhewn_cobblestone".split(), 6),
    **dict.fromkeys("asphalt paved metal wood rubber tartan".split(), 4),
    **dict.fromkeys("unpaved gravel fine_gravel compacted ground dirt earth sand mud clay rock stone pebblestone woodchips".split(), 3),
    **dict.fromkeys(["grass", "grass_paver", "artificial_turf"], 2),
}
# Limited to classes that have a defensible surface proxy.
CROSSWALK = {10:5, 11:4, 12:3, 13:3, 15:4, 16:2, 18:3, 20:2, 30:2,
             31:5, 40:2, 41:2, 50:2, 60:2, 70:3, 80:1, 90:2}
WATER_WIDTH = {"river":8, "canal":5, "stream":1.5, "ditch":0.75, "drain":0.75}
# Only broad land-use polygons may influence unmapped neighbors.
LAND = {"residential":2, "industrial":4, "commercial":4, "retail":4,
        "construction":3, "quarry":3, "brownfield":3, "landfill":3,
        "forest":2, "farmland":2, "farmyard":3, "orchard":2, "vineyard":2,
        "grass":2, "meadow":2, "allotments":2, "recreation_ground":2}


def surface_rule(f, kind, rules):
    """Return class, drawing priority, and buffer radius in metres."""
    line = kind == "line"
    get = f.get
    if get("tunnel") in ("yes", "culvert", "building_passage") or get("location") == "underground":
        return None
    road = get("highway")
    waterway = get("waterway")
    # Route relations can retrace mapped ways and include hiking/bus routes.
    if get("type") in ("route", "route_master", "boundary"):
        return None
    if not line and isinstance(get("building"),str) and get("building") not in ("no","demolished","ruins","construction"):
        return 5, 60, 0
    if not line and (get("natural") == "water" or waterway == "riverbank" or get("landuse") == "reservoir"):
        return 1, 35, 0
    if line and waterway in WATER_WIDTH:
        return 1, 35, WATER_WIDTH[waterway]
    if road in ("proposed","construction","abandoned"):
        return None
    # Generic paved indicates hardness only. Infer material from use.
    sidewalk = get("footway") == "sidewalk" and road in (None, "footway", "path")
    plaza = not line and (road == "pedestrian" or get("area:highway") == "pedestrian"
                          or get("place") == "square")
    material = get("surface")
    if (sidewalk or plaza) and material in (None, "", "paved"):
        material = "concrete"
    if line and (road or sidewalk):
        rule = rules["line"].get(("highway", road or "footway"))
        if not rule:
            return None
        guess = 3 if road in ("track","path","bridleway") else 4
        return SURFACES.get(material,guess), 50, rule[1]
    if line and get("railway") in ("rail","tram","light_rail","narrow_gauge"):
        return SURFACES.get(get("surface"),3), 42, 2
    if not line and get("amenity") == "parking" and get("parking") in ("underground", "multi-storey"):
        return None if get("parking") == "underground" else (5, 60, 0)
    if not line and material in SURFACES:
        return SURFACES[material], 40, 0
    if not line and get("amenity") == "parking":
        return 4, 40, 0
    if not line and get("landcover") in ("grass","trees","scrub","bare_soil","sand","water"):
        code = {"bare_soil":3, "sand":3, "water":1}.get(get("landcover"),2)
        return code, 35 if code == 1 else 25, 0
    if not line and get("landuse") in LAND:
        return LAND[get("landuse")], 10, 0
    if get("building") in ("no","demolished","ruins","construction"):
        f = {k:v for k,v in f.items() if k != "building"}
    matches = []
    for key, value in f.items():
        rule = rules[kind].get((key,value))
        if rule and rule[0] in CROSSWALK and rule[0] != 10:
            code, radius = rule
            matches.append((RANK[code], radius, -code))
    if not matches:
        return None
    _, radius, neg_code = max(matches)
    code = CROSSWALK[-neg_code]
    priority = {1:35, 2:20, 3:20, 4:40, 5:60}[code]
    return code, priority, radius


def classify(frame, rules, metric, target, footprint, widths=None):
    rows, context = [], []
    for (element, osm_id), feature in frame.iterrows():
        geom = feature.geometry
        if geom.geom_type in ("Polygon","MultiPolygon"):
            kind = "polygon"
        elif geom.geom_type in ("LineString","MultiLineString"):
            kind = "line"
        else:
            continue
        tags = {k:v for k,v in feature.items() if isinstance(v,str)}
        match = surface_rule(tags, kind, rules)
        if not match:
            continue
        code, priority, radius = match
        shape = metric(geom)
        original_area = None
        if kind == "line":
            if widths is not None and priority == 50 and code in (4, 6) and element == "way" and tags.get("highway"):
                original_area = shape.buffer(radius).area
                radius = widths.radius(shape, radius)
            shape = shape.buffer(radius)
        elif not shape.is_valid:
            shape = shapely.make_valid(shape)
        if shape.is_empty or shape.area == 0:
            continue
        if priority == 10:
            context.append((element, osm_id, code, shape))
        clipped = target(shape).intersection(footprint)
        if clipped.area > 0:
            rows.append((priority, -(shape.area if original_area is None else original_area), element, osm_id, code, clipped))
    rows.sort(key=lambda r: r[:5])
    context.sort(key=lambda r:r[:2])
    return rows, context


def fill_gaps(arr, affine, to_metric, tree, codes):
    """Assign nearby broad land-use proxies; resolve exact ties by stable feature order."""
    # Minimum imagery level required: direct OSM is always protected (0).
    gap_level = (arr == 0).astype(np.uint8)
    y, x = np.nonzero(gap_level)
    if not len(x):
        return gap_level, 0, 0
    arr[y,x] = 2
    if not len(codes):
        return gap_level, 0, len(x)
    px, py = affine * (x + 0.5, y + 0.5)
    mx, my = to_metric(px,py)
    pairs = tree.query_nearest(shapely.points(mx,my),max_distance=100,all_matches=True)
    sample, seed = pairs[:, np.lexsort((pairs[1],pairs[0]))]
    sample, first = np.unique(sample,return_index=True)
    arr[y[sample],x[sample]] = codes[seed[first]]
    gap_level[y[sample], x[sample]] = 2
    return gap_level, len(sample), len(x)-len(sample)


def pixel_footprint(grid, width, height):
    return Polygon([grid * corner for corner in
                    [(0, 0), (width, 0), (width, height), (0, height)]])


def output_grid(args):
    if args.reference:
        if args.reference.resolve() == args.out.resolve():
            raise ValueError("--out must differ from --reference.")
        with rasterio.open(args.reference) as ref:
            grid = ref.transform
            if ref.crs is None or ref.gcps[0] or ref.rpcs:
                raise ValueError("--reference needs a CRS and an affine pixel grid.")
            if not all(map(math.isfinite, grid)) or grid.determinant == 0:
                raise ValueError("--reference has an invalid affine transform.")
            return CRS.from_user_input(ref.crs), grid, ref.width, ref.height

    w, s, e, n = args.bbox
    if not (-180 <= w < e <= 180 and -90 < s < n < 90):
        raise ValueError("Expected WGS84 west south east north; split antimeridian boxes.")
    res = args.resolution
    if not math.isfinite(res) or res <= 0:
        raise ValueError("Resolution must be finite and positive.")
    crs = CRS.from_epsg(args.epsg)
    aoi = shapely.segmentize(box(w,s,e,n), max(e-w,n-s)/128)
    xmin,ymin,xmax,ymax = project(4326, crs)(aoi).bounds
    left, bottom = math.floor(xmin/res), math.floor(ymin/res)
    right, top = math.ceil(xmax/res), math.ceil(ymax/res)
    return crs, from_origin(left*res, top*res, res, res), right-left, top-bottom


def run(args):
    raster_crs, grid, width, height = output_grid(args)
    # Raster indices and OSM features use only the horizontal axes.
    out_crs = raster_crs.to_2d() if args.reference else raster_crs
    if not (out_crs.is_projected or out_crs.is_geographic) or len(out_crs.axis_info) != 2:
        raise ValueError(f"Expected a projected or geographic horizontal CRS. Got {raster_crs.name!r} ({raster_crs.type_name}).")
    footprint = pixel_footprint(grid, width, height)
    perimeter = shapely.segmentize(footprint, footprint.length/256)
    bounds = args.bbox or project(out_crs, 4326)(perimeter).bounds
    w, s, e, n = bounds
    if args.reference and not (-180 <= w < e <= 180 and e-w < 180 and -90 < s < n < 90):
        raise ValueError("Reference extent must be local and within WGS84 limits.")
    local = CRS.from_proj4(f"+proj=aeqd +lat_0={(s+n)/2} +lon_0={(w+e)/2} +datum=WGS84 +units=m")
    metric = project(4326, local)
    target = project(local, out_crs)
    rules, _, _ = tables(args.cache)
    radius = max(r for _,r in rules["line"].values())
    padded = project(local, 4326)(project(out_crs,local)(perimeter).buffer(max(radius,100)+1)).bounds
    print(f"{width:,} × {height:,} cells in {out_crs.to_string()}", flush=True)
    try:
        frame, source = fetch(padded, rules, args)
    except InsufficientResponseError as exc:
        # Distinguish a legitimate empty feature set from server errors.
        if "No matching features" not in str(exc):
            raise
        frame, source = None, str(args.osm_xml or args.source)
    width_stats = {}
    if args.ortho_level == 1:
        with tempfile.TemporaryDirectory() as directory, ortho_reader(args, out_crs, grid, width, height) as read_image:
            widths = RoadWidths(directory, read_image, width, height, grid,
                                 Transformer.from_crs(local, out_crs, always_xy=True).transform)
            try:
                rows, context = classify(frame, rules, metric, target, footprint, widths) if frame is not None else ([], [])
                width_stats = dict(road_ways_tested=widths.tested, road_ways_widened=widths.wider,
                                   road_ways_narrowed=widths.narrower, ortho_valid_pixels=widths.valid_pixels)
            finally:
                widths.close()
    else:
        rows, context = classify(frame, rules, metric, target, footprint) if frame is not None else ([], [])
    context_tree = shapely.STRtree([r[-1] for r in context])
    context_codes = np.array([r[-2] for r in context], dtype=np.uint8)
    to_metric = Transformer.from_crs(out_crs,local,always_xy=True).transform
    nearby = default = 0
    valid_pixels = image_decisions = changed = 0
    shapes = [r[-1] for r in rows]
    tree = shapely.STRtree(shapes)
    counts = np.zeros(256, dtype=np.int64)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        temp = Path(tmp) / "classes.tif"
        with (ortho_reader(args, out_crs, grid, width, height) if args.ortho_level == 2 else nullcontext()) as read_image, rasterio.open(temp, "w", driver="GTiff", height=height, width=width,
                           count=1, dtype="uint8", crs=raster_crs, transform=grid,
                           compress="deflate", tiled=True, BIGTIFF="IF_SAFER") as dst:
            dst.write_colormap(1, COLORS)
            dst.set_band_description(1, "Estimated surface class")
            dst.update_tags(lookup_commit=COMMIT, bbox_wgs84=json.dumps(bounds),
                            osm_lulc_version="5.2", class_scheme="SOLWEIG",
                            class_legend=json.dumps(LEGEND), osm_source=source,
                            attribution="© OpenStreetMap contributors (ODbL); lookup tables: Bouček et al.",
                            gap_rule="Nearest broad OSM land use within 100 m; otherwise GRASS")
            for win in windows(width, height):
                transform_win = dst.window_transform(win)
                indices = sorted(tree.query(pixel_footprint(transform_win, win.width, win.height)))
                arr = np.zeros((int(win.height),int(win.width)), dtype="uint8")
                if indices:
                    rasterize(((shapes[i], rows[i][-2]) for i in indices),
                              out=arr, transform=transform_win)
                gap_level, n_context, n_default = fill_gaps(arr, transform_win, to_metric, context_tree, context_codes)
                nearby += n_context
                default += n_default
                if args.ortho_level == 2:
                    bands, valid = read_image(win)
                    eligible = (gap_level > 0) & (gap_level <= args.ortho_level)
                    refined, decided = refine(arr, eligible, bands, valid)
                    valid_pixels += int(valid.sum())
                    image_decisions += int(decided.sum())
                    changed += int(np.count_nonzero(arr != refined))
                    arr = refined
                arr = encode(arr)
                counts += np.bincount(arr.ravel(), minlength=256)
                dst.write(arr, 1, window=win)
            dst.update_tags(ortho_level=args.ortho_level, ortho_source="disabled" if args.osm_only else str(args.ortho or NAIP_SERVICE),
                            mapped_pixels=width*height-nearby-default, nearby_landuse_pixels=nearby, default_grass_pixels=default)
            if width_stats:
                dst.update_tags(**width_stats, ortho_method="segment_width")
            else:
                dst.update_tags(ortho_valid_pixels=valid_pixels, ortho_decision_pixels=image_decisions,
                                ortho_changed_pixels=changed)
        os.replace(temp, args.out)
    total = counts.sum()
    print(f"Whole raster: {total:,} pixels; mapped features: {total-nearby-default:,}; "
          f"nearby land use: {nearby:,}; default grass: {default:,}")
    if width_stats:
        print("Road widths: {road_ways_tested} tested, {road_ways_widened} widened, "
              "{road_ways_narrowed} narrowed.".format(**width_stats))
    if args.ortho_level == 2:
        print(f"Orthophoto coverage: {valid_pixels:,}/{total:,}; spectral rule matches: "
              f"{image_decisions:,}; changed from OSM: {changed:,}.")
        if not valid_pixels:
            print("No valid orthophoto pixels here. The output uses OSM estimates throughout.")
    for code, label in LEGEND.items():
        print(f"{code}  {label:10} {counts[code]:12,d}  {100*counts[code]/total:6.2f}%")
    print(args.out)


def test_paving():
    rules = {"line": {("highway", name): (13, 2) for name in ("footway", "residential")}, "polygon": {}}
    sidewalk = dict(highway="footway", footway="sidewalk")
    road = dict(highway="residential", sidewalk="both")
    plaza = dict(highway="pedestrian")
    lot = dict(amenity="parking")

    def check(kind, tags, expected):
        code, _, _ = surface_rule(tags, kind, rules)
        actual = encode(np.array([code], dtype=np.uint8))[0]
        assert actual == expected, (tags, expected, actual)

    for kind, tags, default in [("line", sidewalk, 0), ("line", road, 1), ("polygon", plaza, 0),
                                ("polygon", lot, 1), ("polygon", {"place":"square"}, 0)]:
        check(kind, tags, default)
        check(kind, dict(tags, surface="paved"), default)
        for material, expected in [("concrete",0), ("paving_stones",0), ("brick",0),
                                   ("cobblestone",0), ("asphalt",1), ("grass",5), ("gravel",6)]:
            check(kind, dict(tags, surface=material), expected)
    check("line", {"highway":"footway", "footway":"crossing"}, 1)
    check("polygon", {"building":"yes", "surface":"concrete"}, 2)
    check("polygon", {"natural":"water"}, 7)
    print("Paving tests passed.")


class PavingTest(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        test_paving()
        parser.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action=PavingTest, nargs=0, help="Run the offline paving classification checks and exit.")
    area = parser.add_mutually_exclusive_group(required=True)
    area.add_argument("--reference", "--reference-image", type=Path, help="Match the exact grid of a georeferenced raster.")
    area.add_argument("--bbox", type=float, nargs=4, metavar=("WEST","SOUTH","EAST","NORTH"))
    parser.add_argument("--epsg", type=int, help="Output EPSG integer, e.g. 32618")
    parser.add_argument("--resolution", type=float, help="Pixel size in output CRS units")
    parser.add_argument("--out", type=Path, required=True, help="Output GeoTIFF")
    parser.add_argument("--cache", type=Path, default=Path(".osm_landcover_cache"),
                        help="Persistent downloads. Use a new cache for a fresh OSM snapshot.")
    parser.add_argument("--osm-xml", type=Path, help="Use a local .osm XML extract, preferably with complete relation members")
    parser.add_argument("--source", choices=["auto","map","overpass"], default="auto",
                        help="Auto uses the OSM map API for small boxes and Overpass for larger ones. "
                             "BBox queries may miss enclosing areas with no nearby vertices; "
                             "map extracts can also have incomplete relations. Use a complete regional XML to resolve these.")
    photo = parser.add_mutually_exclusive_group()
    photo.add_argument("--use-ortho", action="store_true", help="Enable NAIP imagery refinement; download missing tiles and reuse cached tiles.")
    photo.add_argument("--ortho", type=Path, help="Local uint8 red/green/blue/NIR GeoTIFF instead of public US NAIP.")
    photo.add_argument("--osm-only", action="store_true", help="Use OSM alone (default).")
    parser.add_argument("--ortho-level", type=int, choices=(0,1,2), help="0: off; 1: fit paved highway widths; 2: refine default and nearby-land-use gaps. Positive levels use NAIP unless --ortho FILE is supplied.")
    args = parser.parse_args()
    if args.reference and (args.epsg is not None or args.resolution is not None):
        parser.error("--reference supplies both the CRS and the resolution")
    if args.bbox and (args.epsg is None or args.resolution is None):
        parser.error("--bbox requires --epsg and --resolution")
    if args.ortho_level is None:
        args.ortho_level = int(bool(args.use_ortho or args.ortho))
    if args.osm_only and args.ortho_level > 0:
        parser.error("--osm-only conflicts with a positive --ortho-level")
    args.osm_only = args.ortho_level == 0
    run(args)
