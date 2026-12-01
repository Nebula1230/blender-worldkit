"""Public-domain (CC0) photographs of real objects from museum open-access APIs, as inputs for image-to-3D.
Plain Python (no Blender needed):

    python3 -m worldkit.museum "jar" --source cleveland --culture Egypt --period "Old Kingdom" --out photos/ --limit 12
    python3 -m worldkit.museum "basket" --source chicago --out photos/

Each photo is saved as <out>/<source>_<id>_<slug>.jpg with a sidecar .json (title, date, culture, museum,
licence, url) that scripts/gen3d.py carries into the model's credits.

Sources (no API key needed):
  cleveland  Cleveland Museum of Art Open Access (CC0 only: cc0=1)
  chicago    Art Institute of Chicago (public-domain works only: is_public_domain)
"""
import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

UA = {"User-Agent": "worldkit/1.0", "AIC-User-Agent": "worldkit/1.0"}


def _get(url, tries=5):
    """GET JSON with backoff: the museum APIs rate-limit bursts (403/429)."""
    import time
    for k in range(tries):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())
        except urllib.error.HTTPError as e:
            if e.code not in (403, 429, 502, 503) or k == tries - 1:
                raise
            time.sleep(3 * 2 ** k)


def search(query, source="cleveland", culture=None, period=None, department=None, limit=20):
    out = []
    if source == "cleveland":
        q = {"q": query, "has_image": 1, "cc0": 1, "limit": max(limit * 3, 30)}
        if department:
            q["department"] = department
        for o in _get("https://openaccess-api.clevelandart.org/api/artworks/?" + urllib.parse.urlencode(q)).get("data", []):
            img = ((o.get("images") or {}).get("web") or {}).get("url")
            cult = " ".join(o.get("culture") or [])
            if not img or (culture and culture.lower() not in cult.lower()) or (period and period.lower() not in cult.lower()):
                continue
            out.append({"source": "cleveland", "id": o["id"], "title": o.get("title"), "date": o.get("creation_date"),
                        "culture": cult, "image": img, "url": o.get("url"), "license": "CC0",
                        "credit": f"“{o.get('title')}”, Cleveland Museum of Art (CC0)"})
    elif source == "chicago":
        q = {"q": query, "query[term][is_public_domain]": "true", "limit": max(limit * 3, 30),
             "fields": "id,title,image_id,date_display,place_of_origin,department_title"}
        for o in _get("https://api.artic.edu/api/v1/artworks/search?" + urllib.parse.urlencode(q)).get("data", []):
            place = o.get("place_of_origin") or ""
            if not o.get("image_id") or (culture and culture.lower() not in place.lower()):
                continue
            out.append({"source": "chicago", "id": o["id"], "title": o.get("title"), "date": o.get("date_display"),
                        "culture": place, "image": f"https://www.artic.edu/iiif/2/{o['image_id']}/full/1686,/0/default.jpg",
                        "url": f"https://www.artic.edu/artworks/{o['id']}", "license": "CC0",
                        "credit": f"“{o.get('title')}”, Art Institute of Chicago (CC0)"})
    else:
        raise ValueError(f"museum: unknown source {source!r}")
    return out[:limit]


def item(source, oid):
    """One object by id (no search, no rate-limit burst): the same dict as search() returns."""
    if source == "cleveland":
        o = _get(f"https://openaccess-api.clevelandart.org/api/artworks/{oid}")["data"]
        if o.get("share_license_status") != "CC0":
            raise ValueError(f"museum: cleveland {oid} is not CC0")
        return {"source": "cleveland", "id": o["id"], "title": o.get("title"), "date": o.get("creation_date"),
                "culture": " ".join(o.get("culture") or []), "image": o["images"]["web"]["url"], "url": o.get("url"),
                "license": "CC0", "credit": f"\u201c{o.get('title')}\u201d, Cleveland Museum of Art (CC0)"}
    if source == "chicago":
        o = _get(f"https://api.artic.edu/api/v1/artworks/{oid}?fields=id,title,image_id,date_display,place_of_origin,is_public_domain")["data"]
        if not o.get("is_public_domain"):
            raise ValueError(f"museum: chicago {oid} is not public domain")
        return {"source": "chicago", "id": o["id"], "title": o.get("title"), "date": o.get("date_display"),
                "culture": o.get("place_of_origin") or "", "image": f"https://www.artic.edu/iiif/2/{o['image_id']}/full/1686,/0/default.jpg",
                "url": f"https://www.artic.edu/artworks/{o['id']}", "license": "CC0",
                "credit": f"\u201c{o.get('title')}\u201d, Art Institute of Chicago (CC0)"}
    raise ValueError(f"museum: unknown source {source!r}")


def fetch(items, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for it in items:
        slug = re.sub(r"[^a-z0-9]+", "_", (it["title"] or "object").lower()).strip("_")[:40]
        base = os.path.join(out_dir, f"{it['source']}_{it['id']}_{slug}")
        if not os.path.exists(base + ".jpg"):
            data = urllib.request.urlopen(urllib.request.Request(it["image"], headers=UA), timeout=120).read()
            with open(base + ".jpg", "wb") as fh:
                fh.write(data)
        json.dump(it, open(base + ".json", "w"), indent=1)
        paths.append(base + ".jpg")
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", help='search words, or "id:SOURCE:ID[,SOURCE:ID...]" for exact objects')
    ap.add_argument("--source", default="cleveland", choices=("cleveland", "chicago"))
    ap.add_argument("--culture")
    ap.add_argument("--period")
    ap.add_argument("--department")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--out", default="photos")
    ap.add_argument("--list", action="store_true", help="print the matches, download nothing")
    a = ap.parse_args()
    if a.query.startswith("id:"):
        items = [item(x.split(":")[0], x.split(":")[1]) for x in a.query[3:].split(",")]
    else:
        items = search(a.query, a.source, a.culture, a.period, a.department, a.limit)
    for it in items:
        print(f"{it['source']}:{it['id']}  {it['title']}  ({it['date']}; {it['culture'][:50]})")
    if not a.list:
        print("\n".join(fetch(items, a.out)))


if __name__ == "__main__":
    main()
