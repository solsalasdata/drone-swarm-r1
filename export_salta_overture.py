"""Bake Salta footprints and street-derived blocks (duckdb, shapely, osmium)."""

import argparse
import json
import math
import zlib
from collections import Counter
from pathlib import Path

import duckdb
from shapely import (
    from_wkb,
    make_valid,
    maximum_inscribed_circle,
    set_precision,
    unary_union,
    voronoi_polygons,
)
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import polygonize, transform

from export_salta_osm import LAT, LON, METERS_PER_DEGREE, RADIUS, local
from swarm.utils import ROOT

RELEASE = "2026-11-18.0"
SOURCE = f"s3://overturemaps-us-west-2/release/{RELEASE}/theme=buildings/type=building/*"
ASSETS = Path(ROOT) / "docs" / "assets"
AVENUES = {"primary", "secondary", "tertiary"}
BLOCK_STREETS = AVENUES | {"residential", "living_street", "unclassified"}


def polygons(geometry):
    if geometry.geom_type == "Polygon" and not geometry.is_empty:
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygons(part)


def rings(polygon):
    return [[[round(x, 1), round(z, 1)] for x, z in list(ring.coords)[:-1]]
            for ring in [polygon.exterior, *polygon.interiors]]


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8")
    print(f"{path}: {path.stat().st_size:,} bytes", flush=True)


def bake_blocks(data):
    streets = [LineString(line) for kind, line in data["streets"]
               if kind in BLOCK_STREETS]
    plaza = unary_union([make_valid(Polygon(p[0], p[1:])) for p in data["plazas"]])
    circle = Point(0, 0).buffer(RADIUS)
    courts, rows = [], []
    for block in polygonize(unary_union(streets)):
        if block.area < 650 or not block.intersects(circle):
            continue
        for parcel in polygons(block.buffer(-7, join_style="mitre").difference(plaza)):
            if parcel.area < 350:
                continue
            courts.extend(rings(part) for part in polygons(set_precision(parcel.simplify(.4), .1)))
            depth = min(15, maximum_inscribed_circle(parcel).length * .6)
            yard = parcel.buffer(-depth, join_style="mitre")
            shell = parcel.difference(yard)
            perimeter = parcel.exterior
            count = max(4, round(perimeter.length / 14))
            markers = MultiPoint([perimeter.interpolate(i / count, normalized=True)
                                  for i in range(count)])
            for cell in polygons(voronoi_polygons(markers, extend_to=parcel)):
                for row in polygons(set_precision(cell.intersection(shell), .1)):
                    row_id = zlib.crc32(row.wkb)
                    rows.append([row_id, {"roof:shape": "flat"} if row_id % 3 else
                                 {"roof:material": "roof_tiles"}, rings(row)])
    return {"blocks": courts, "buildings": rows}


def bake_buildings():
    sql = """
        SELECT id, height, num_floors, class, facade_material, roof_material,
               roof_shape, roof_height, names.primary, sources, ST_AsWKB(geometry)
        FROM read_parquet(?)
        WHERE bbox.xmin <= ? AND bbox.xmax >= ? AND bbox.ymin <= ? AND bbox.ymax >= ?
          AND NOT coalesce(is_underground, false)
        ORDER BY id
    """
    dy = RADIUS / METERS_PER_DEGREE
    dx = dy / math.cos(math.radians(LAT))
    with duckdb.connect() as db:
        db.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'; PRAGMA disable_progress_bar")
        db.execute(sql, [SOURCE, LON+dx, LON-dx, LAT+dy, LAT-dy])
        return db.fetchall()


def footprints(records, streets):
    avenues = unary_union([LineString(line) for kind, line in streets if kind in AVENUES])
    circle = Point(0, 0).buffer(RADIUS)
    buildings, sources = [], Counter()
    fields = ("height", "building:levels", "building", "building:material",
              "roof:material", "roof:shape", "roof:height", "name")
    for fid, *values, provenance, wkb in records:
        if not wkb:
            continue
        shape = make_valid(transform(local, from_wkb(wkb)))
        for part in polygons(shape.simplify(.45)):
            if part.area < 12 or not part.intersects(circle):
                continue
            tags = {key: value for key, value in zip(fields, values, strict=True) if value is not None}
            tags["avenue"] = part.distance(avenues) < 22
            sid = zlib.crc32(fid.encode())
            buildings.append([sid, tags, rings(part)])
            for source in provenance or []:
                sources[(source["dataset"], source["license"])] += 1
    return {"source": SOURCE, "sources": [list(key) for key in sorted(sources, key=str)],
            "buildings": buildings}, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks-only", action="store_true",
                        help="Bake the offline fallback without querying Overture")
    args = parser.parse_args()
    roads = json.loads((ASSETS / "salta-osm.json").read_text(encoding="utf-8"))
    blocks = bake_blocks(roads)
    save(ASSETS / "salta-blocks.json", blocks)
    print(f"{len(blocks['blocks'])} street blocks", flush=True)
    if not args.blocks_only:
        data, counts = footprints(bake_buildings(), roads["streets"])
        if not data["buildings"]:
            parser.error("no Overture footprints; use the baked street-block fallback")
        save(ASSETS / "salta-overture.json", data)
        print(f"{len(data['buildings'])} footprints; attribution: {counts}")


if __name__ == "__main__":
    main()
