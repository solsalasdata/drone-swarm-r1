"""Bake the Salta demo map from a pinned Geofabrik extract (requires osmium)."""

import argparse
import json
import math
from pathlib import Path

import osmium

LAT, LON = -24.7883, -65.4106
RADIUS = 1200
METERS_PER_DEGREE = math.pi * 6378137 / 180
FOOTPRINT_TAGS = ("building", "height", "building:levels", "roof:shape", "roof:height",
                  "roof:material", "building:material", "name")


def local(lon, lat):
    return [(lon - LON) * METERS_PER_DEGREE * math.cos(math.radians(LAT)),
            (LAT - lat) * METERS_PER_DEGREE]


def ring(nodes):
    points = []
    for node in nodes:
        if not node.location.valid():
            return []
        point = [round(v, 1) for v in local(node.lon, node.lat)]
        if not points or point != points[-1]:
            points.append(point)
    return points


def nearby(points):
    if not points:
        return False
    x, z = zip(*points, strict=True)
    # Use the nearest point of the bounding box so boundary footprints survive intact.
    return math.hypot(max(min(x), -max(x), 0), max(min(z), -max(z), 0)) <= RADIUS


class Salta(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.buildings = []
        self.streets = []
        self.plazas = []

    def way(self, way):
        kind = way.tags.get("highway")
        if kind not in {"primary", "secondary", "tertiary", "residential", "living_street",
                        "unclassified", "pedestrian", "service", "footway"}:
            return
        if not any(
            nd.location.valid() and abs(nd.location.lat - LAT) < .015
            and abs(nd.location.lon - LON) < .015 for nd in way.nodes
        ):
            return
        points = ring(way.nodes)
        if len(points) >= 2 and nearby(points):
            self.streets.append([kind, points])

    def area(self, area):
        tags = area.tags
        building = tags.get("building")
        plaza = tags.get("leisure") == "park" or tags.get("place") == "square"
        if (not building or building == "no") and not plaza:
            return
        for outer in area.outer_rings():
            points = ring(outer)
            if len(points) < 4 or not nearby(points):
                continue
            holes = [p[:-1] for inner in area.inner_rings(outer) if len(p := ring(inner)) >= 4]
            rings = [points[:-1], *holes]
            if building and building != "no":
                self.buildings.append([area.id, {k: tags[k] for k in FOOTPRINT_TAGS if k in tags}, rings])
            elif plaza:
                self.plazas.append(rings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extract", type=Path)
    parser.add_argument("--source", required=True, help="URL or stable identifier of the OSM extract")
    parser.add_argument("--output", type=Path, default=Path("docs/assets/salta-osm.json"))
    args = parser.parse_args()
    data = Salta()
    data.apply_file(str(args.extract), locations=True, idx="sparse_mem_array")
    if not data.buildings:
        parser.error("no Salta buildings found in extract")
    payload = {"source": args.source, "center": [LAT, LON], "radius": RADIUS,
               "buildings": sorted(data.buildings), "streets": data.streets, "plazas": data.plazas}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(data.buildings)} building polygons, {len(data.streets)} streets/paths, "
          f"{len(data.plazas)} parks/squares; {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
