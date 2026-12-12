#!/usr/bin/env python3
"""Loest Tracklisten (Artist - Titel) per Spotify-Suche zu Track-IDs auf und legt optional eine Playlist an.

Fuer jede Datei data/custom/lists/NAME.txt:
  - erste Zeile "# name: Playlist-Name" (sonst NAME), danach je Zeile "Artist - Titel"
  - schreibt data/custom/results/NAME.matches.json (Treffer + nicht gefundene Titel)
  - legt die Playlist nur an, wenn data/custom/lists/NAME.create existiert und noch keine
    data/custom/results/NAME.playlist.json vorhanden ist. Die Playlist ist privat.
  - Existiert NAME.replace und schon eine Playlist, wird deren Inhalt (gleiche ID) durch die aktuelle
    Trackliste ersetzt - nur wenn sich die Trackliste seit dem letzten Lauf geaendert hat (ids_sha).
Token: auth/refresh_token.enc (mit SPOTIFY_CLIENT_SECRET verschluesselt), wie in create_playlist.py.
"""
import glob, hashlib, json, os, pathlib, re, subprocess, sys, time, unicodedata
import urllib.error, urllib.parse, urllib.request

cid = os.environ["SPOTIFY_CLIENT_ID"]
rt = subprocess.run(["openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-a",
                     "-pass", "env:SPOTIFY_CLIENT_SECRET", "-in", "auth/refresh_token.enc"],
                    capture_output=True, text=True, check=True).stdout.strip()


ERRS = {}


def call(url, data=None, token=None, form=False, method=None):
    for attempt in range(5):
        h = {}
        if token:
            h["Authorization"] = "Bearer " + token
        body = None
        if data is not None:
            if form:
                body = urllib.parse.urlencode(data).encode()
                h["Content-Type"] = "application/x-www-form-urlencoded"
            else:
                body = json.dumps(data).encode()
                h["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=h, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                txt = r.read().decode()
                return r.status, (json.loads(txt) if txt else {})
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ra = int(e.headers.get("Retry-After", "2"))
                if ra > 120:
                    ERRS["429 Retry-After>120 (max %ss)" % ra] = ERRS.get("429 Retry-After>120 (max %ss)" % ra, 0) + 1
                    return 429, f"Retry-After {ra}s - abgebrochen"
                time.sleep(ra + 1)
                continue
            return e.code, e.read().decode()[:300]
    return 429, "rate limit"


s, t = call("https://accounts.spotify.com/api/token",
            {"grant_type": "refresh_token", "refresh_token": rt, "client_id": cid}, form=True)
if s != 200:
    sys.exit(f"Token-Refresh fehlgeschlagen: {s} {t}")
tok = t["access_token"]
s, me = call("https://api.spotify.com/v1/me", token=tok)
print("me:", s, me.get("id") if isinstance(me, dict) else me)


def norm(x):
    x = x.replace("&", " and ")
    x = unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower()
    x = re.sub(r"\bthe\b", " ", x)
    return re.sub(r"[^a-z0-9]+", "", x)


def parse(line):
    artist, title = re.split(r"\s*[–-]\s+", line.strip(), maxsplit=1)
    feats = []
    for m in re.finditer(r"\((?:feat\.?|ft\.?)\s+([^)]*)\)", artist, flags=re.I):
        feats += re.split(r"\s*(?:&|,| and )\s*", m.group(1))
    main = re.sub(r"\((?:feat\.?|ft\.?)[^)]*\)", "", artist, flags=re.I).strip()
    mains = [a.strip() for a in re.split(r"\s*(?:&|,| and )\s*", main) if a.strip()]
    # Kuenstler mit Komma im Namen (Black Country, New Road) zusammenhalten
    if main.lower().startswith("black country"):
        mains = [main]
    return main, mains, feats, title.strip()


def title_variants(title):
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
    stripped = re.sub(r"[.\s]+$", "", stripped) if stripped.endswith(".") else stripped
    out = [title]
    if stripped and stripped != title:
        out.append(stripped)
    # "&" und "and" im Titel gelten als gleich: zusaetzlich die jeweils andere Schreibweise suchen
    for v in list(out):
        alt = re.sub(r"\s+and\s+", " & ", v, flags=re.I) if re.search(r"\s+and\s+", v, flags=re.I) else v.replace("&", "and")
        if alt != v and alt not in out:
            out.append(alt)
    return out


BAD = ("live", "karaoke", "instrumental", "acoustic", "sped up", "slowed", "cover", "tribute",
       "remix", "version", "edit", "mix", "reprise", "demo")


def best(line):
    main, mains, feats, title = parse(line)
    wanted_artists = [norm(a) for a in mains + feats if norm(a)]
    variants = title_variants(title)
    cands = {}
    for v in variants:
        for q in (f'track:"{v}" artist:"{mains[0]}"', f"{v} {main}"):
            s, r = call("https://api.spotify.com/v1/search?" + urllib.parse.urlencode(
                {"q": q, "type": "track", "limit": 10, "market": "from_token"}), token=tok)
            if s != 200:
                continue
            for i, it in enumerate(r.get("tracks", {}).get("items", []) or []):
                if it and it.get("id") and it["id"] not in cands:
                    cands[it["id"]] = (len(cands), it)
    scored = []
    for order, it in cands.values():
        names = [norm(a["name"]) for a in it["artists"]]
        art_ok = any(w and (w in n or n in w) for w in wanted_artists[:1] or [] for n in names)
        if not art_ok:
            continue
        tt = norm(it["name"])
        sc = 0
        if tt == norm(variants[0]):
            sc = 6
        elif len(variants) > 1 and tt == norm(variants[1]):
            sc = 5
        elif any(tt.startswith(norm(v)) and norm(v) for v in variants):
            sc = 3
        else:
            continue
        low = it["name"].lower() + " " + (it.get("album", {}).get("name") or "").lower()
        for b in BAD:
            if b in low and b not in line.lower():
                sc -= 2
        extra = sum(1 for w in wanted_artists[1:] if any(w in n or n in w for n in names))
        sc += extra * 4
        if it.get("album", {}).get("album_type") == "compilation":
            sc -= 1
        scored.append((sc, -order, it))
    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    sc, _, it = scored[0]
    if sc <= 0:
        return None
    return {"id": it["id"], "title": it["name"], "artists": [a["name"] for a in it["artists"]],
            "album": it.get("album", {}).get("name"), "score": sc}


def best_radio(line):
    """Radio-Edit-Praeferenz: Radio-Edit > Standard > Extended/Original; keine spaeteren Remixe; Album-Jahr 1997-2000 bevorzugt."""
    main, mains, feats, title = parse(line)
    wanted = norm(mains[0])
    variants = title_variants(title)
    tail_full = norm(title)
    allowed = r"radio|original|single|album|club|extended|video|full|short|uk|us|vocal|remaster(?:ed)?|7|12|mix|edit|version|mixes|inch|the|a|and|\d+"
    cands = {}
    for v in variants[:2]:
        for q in (f'track:"{v}" artist:"{mains[0]}" year:1997-2000', f"{v} {mains[0]} radio edit"):
            time.sleep(0.8)
            s, r = call("https://api.spotify.com/v1/search?" + urllib.parse.urlencode(
                {"q": q, "type": "track", "limit": 10, "market": "from_token"}), token=tok)
            if s != 200:
                continue
            for it in r.get("tracks", {}).get("items", []) or []:
                if it and it.get("id") and it["id"] not in cands:
                    cands[it["id"]] = it
    scored = []
    for it in cands.values():
        names = [norm(a["name"]) for a in it["artists"]]
        if not any(wanted and (wanted in n or n in wanted) for n in names):
            continue
        name = it["name"]
        low = name.lower()
        alb = it.get("album") or {}
        albn = (alb.get("name") or "").lower()
        if re.search(r"\b(dub|instrumental|acoustic|live|karaoke|tribute|cover|re-?edit|rework|bootleg|megamix|mash-?up|sped up|slowed|nightcore|a cappella|acapella|vip|reprise)\b", low + " " + albn):
            continue
        tn = norm(name)
        ok = False
        for v in variants:
            nv = norm(v)
            if nv and tn.startswith(nv):
                rest = tn[len(nv):]
                if rest == "" or tail_full.startswith(nv + rest) or re.fullmatch(r"(?:" + allowed + r")*", rest):
                    ok = True
                    break
        if not ok:
            continue
        parts = [a or b for a, b in re.findall(r"\(([^)]*)\)|\s-\s(.*)$", name)]
        bad = False
        for part in parts:
            pl = part.lower()
            if norm(part) and norm(part) in tail_full:
                continue
            if re.search(r"remix|mix|edit|version|remaster", pl):
                resid = re.sub(r"\b(?:" + allowed + r")\b|[\s\-\"'.,/]", "", pl)
                if resid:
                    bad = True
        if bad:
            continue
        sc = 0
        if re.search(r"radio|single (?:version|edit|mix)|7\"|7'", low):
            sc += 4
        elif not parts or all(norm(p) in tail_full for p in parts):
            sc += 3
        elif re.search(r"extended|club|original mix|12", low):
            sc += 1
        else:
            sc += 2
        try:
            y = int((alb.get("release_date") or "0")[:4])
        except ValueError:
            y = 0
        if 1997 <= y <= 2000:
            sc += 6
        elif alb.get("album_type") == "compilation":
            sc -= 1
        if it.get("duration_ms", 0) > 390000 and not re.search(r"extended|club|12|original", low):
            sc -= 1
        scored.append((sc, it, y))
    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], -x[1].get("duration_ms", 0)), reverse=True)
    sc, it, y = scored[0]
    return {"id": it["id"], "title": it["name"], "artists": [a["name"] for a in it["artists"]],
            "album": (it.get("album") or {}).get("name"), "year": y,
            "dur": round(it.get("duration_ms", 0) / 1000), "score": sc}


LAST_CANDS = []


def from_override(ov):
    """ov: {"ids": [...]} (Track-IDs direkt) oder {"query": "...", "artist": "...", "title": "..."} (Suche, erster Treffer)."""
    if "ids" in ov:
        out = []
        for tid in ov["ids"]:
            s, r = call(f"https://api.spotify.com/v1/tracks/{tid}", token=tok)
            out.append({"id": tid, "title": r.get("name") if s == 200 else None,
                        "artists": [a["name"] for a in r.get("artists", [])] if s == 200 else [],
                        "album": (r.get("album") or {}).get("name") if s == 200 else None, "score": 99})
        return out
    global LAST_CANDS
    LAST_CANDS = []
    if "artist_id" in ov:
        albums = []
        for off in range(0, 100, 10):
            s, r = call(f"https://api.spotify.com/v1/artists/{ov['artist_id']}/albums?include_groups=album,single&limit=10&offset={off}&market=DE", token=tok)
            if s != 200:
                LAST_CANDS.append(f"artist albums offset {off} status {s}: {str(r)[:120]}")
                break
            items = r.get("items", [])
            albums += items
            if len(items) < 10:
                break
        LAST_CANDS.append(f"{len(albums)} Alben/Singles gefunden")
        for alb in albums:
            for off in range(0, 60, 10):
                s2, t = call(f"https://api.spotify.com/v1/albums/{alb['id']}/tracks?limit=10&offset={off}&market=DE", token=tok)
                if s2 != 200:
                    LAST_CANDS.append(f"album {alb['name']} tracks status {s2}: {str(t)[:120]}")
                    break
                trs = t.get("items", [])
                for tr in trs:
                    LAST_CANDS.append(f"{tr['name']} [{alb['name']}] {tr['id']}")
                    if norm(ov["title"]) in norm(tr["name"]):
                        return [{"id": tr["id"], "title": tr["name"], "artists": [a["name"] for a in tr["artists"]],
                                 "album": alb["name"], "score": 97}]
                if len(trs) < 10:
                    break
        return []
    skip_comp = ov.get("skip_compilations", False)
    for q in (ov["query"], f'track:"{ov["title"]}" artist:"{ov["artist"]}"', f'{ov["title"]} {ov["artist"]}'):
        s, r = call("https://api.spotify.com/v1/search?" + urllib.parse.urlencode(
            {"q": q, "type": "track", "limit": 10, "market": "from_token"}), token=tok)
        if s != 200:
            LAST_CANDS.append(f"search status {s}: {str(r)[:120]}")
            continue
        for it in r.get("tracks", {}).get("items", []) or []:
            if not it:
                continue
            alb = it.get("album") or {}
            LAST_CANDS.append(f'{it["name"]} / {", ".join(a["name"] for a in it["artists"])} [{alb.get("name")}] ({alb.get("album_type")}) {it["id"]}')
            if skip_comp and alb.get("album_type") == "compilation":
                continue
            if norm(ov["artist"]) in "".join(norm(a["name"]) for a in it["artists"]) and norm(ov["title"]) in norm(it["name"]):
                return [{"id": it["id"], "title": it["name"], "artists": [a["name"] for a in it["artists"]],
                         "album": alb.get("name"), "score": 98}]
    return []


pathlib.Path("data/custom/results").mkdir(parents=True, exist_ok=True)
for lst in sorted(glob.glob("data/custom/lists/*.txt")):
    base = pathlib.Path(lst).stem
    resf = pathlib.Path(f"data/custom/results/{base}.matches.json")
    lines = [l.strip() for l in open(lst, encoding="utf-8").read().splitlines() if l.strip()]
    name = base
    if lines and lines[0].startswith("# name:"):
        name = lines[0][len("# name:"):].strip()
        lines = lines[1:]
    if os.path.exists(f"data/custom/lists/{base}.probe"):
        # Probe-Modus: pro Zeile alle plausiblen Spotify-Kandidaten (Titel, Album, Jahr, Dauer) sammeln, um Versionen gezielt zu waehlen.
        candf = pathlib.Path(f"data/custom/results/{base}.candidates.json")
        cdata = json.load(open(candf, encoding="utf-8")) if candf.exists() else {}
        todo = [l for l in lines if l not in cdata][:110]
        print(f"{base}: Probe {len(todo)} von {len(lines)} Zeilen (noch offen: {len([l for l in lines if l not in cdata])})")
        limited = False
        for l in todo:
            main, mains, feats, title = parse(l)
            wanted = norm(mains[0])
            seen = {}
            ok_calls = 0
            for v in title_variants(title)[:2]:
                for q in (f'track:"{v}" artist:"{mains[0]}"', f"{v} {mains[0]}", f'track:"{v}" artist:"{mains[0]}" year:1999-2001'):
                    time.sleep(1.0)
                    s, r = call("https://api.spotify.com/v1/search?" + urllib.parse.urlencode(
                        {"q": q, "type": "track", "limit": 10, "market": "from_token"}), token=tok)
                    if s == 429:
                        limited = True
                        break
                    if s != 200:
                        continue
                    ok_calls += 1
                    for it in r.get("tracks", {}).get("items", []) or []:
                        if not it or not it.get("id") or it["id"] in seen:
                            continue
                        names = [norm(a["name"]) for a in it["artists"]]
                        if not any(wanted and (wanted in n or n in wanted) for n in names):
                            continue
                        alb = it.get("album") or {}
                        seen[it["id"]] = {"id": it["id"], "title": it["name"], "artists": [a["name"] for a in it["artists"]],
                                          "album": alb.get("name"), "type": alb.get("album_type"),
                                          "date": alb.get("release_date"), "dur": round(it.get("duration_ms", 0) / 1000)}
                if limited:
                    break
            if limited or ok_calls == 0:
                print("RATE-LIMIT/FEHLER bei", l, "- Lauf beendet")
                break
            cdata[l] = list(seen.values())[:40]
            print(("CAND" if seen else "NONE"), l, len(seen))
        json.dump(cdata, open(candf, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        continue
    old = {}
    if resf.exists():
        old = {e["input"]: e for e in json.load(open(resf, encoding="utf-8"))["matches"]}
    ovf = pathlib.Path(f"data/custom/lists/{base}.overrides.json")
    overrides = json.load(open(ovf, encoding="utf-8")) if ovf.exists() else {}
    matches, changed = [], not resf.exists()
    for l in lines:
        sig = json.dumps(overrides.get(l), sort_keys=True)
        e = old.get(l)
        if e is not None and e.get("match") and e.get("ov", "null") == sig:
            matches.append(e)  # bereits gefunden und unveraendert: nicht neu suchen
            continue
        changed = True
        if l in overrides:
            found_ov = from_override(overrides[l])
            m = found_ov[0] if found_ov else None
            entry = {"input": l, "match": m, "ov": sig}
            if len(found_ov) > 1:
                entry["extra"] = found_ov[1:]
            if not found_ov:
                entry["candidates"] = LAST_CANDS[:80]
            matches.append(entry)
            print(("OVR ") if m else "MISS", l, "->", [x["title"] for x in found_ov])
            continue
        m = best_radio(l) if os.path.exists(f"data/custom/lists/{base}.radio") else best(l)
        matches.append({"input": l, "match": m, "ov": sig})
        print(("OK  " if m else "MISS"), l, "->", (m["title"] + " / " + ", ".join(m["artists"])) if m else "-")
    if changed:
        json.dump({"name": name, "matches": matches}, open(resf, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    found = [m for m in matches if m["match"]]
    print(f"{base}: {len(found)} von {len(matches)} gefunden")
    plf = pathlib.Path(f"data/custom/results/{base}.playlist.json")
    if os.path.exists(f"data/custom/lists/{base}.create") and not plf.exists():
        ids, seen = [], set()
        for m in found:
            for x in [m["match"]] + m.get("extra", []):
                if x["id"] not in seen:
                    seen.add(x["id"])
                    ids.append(x["id"])
        desc = "Tracklist aus Chat-Vorlage, per Spotify-ID zusammengestellt."
        for url in ("https://api.spotify.com/v1/me/playlists",
                    f"https://api.spotify.com/v1/users/{me.get('id')}/playlists"):
            s, pl = call(url, {"name": name, "public": False, "description": desc}, token=tok)
            print("create:", url.split("v1")[1], s, pl if s >= 300 else "ok")
            if s < 300:
                break
        else:
            sys.exit("Playlist konnte nicht angelegt werden")
        pid = pl["id"]
        uris = ["spotify:track:" + i for i in ids]
        for i in range(0, len(uris), 50):
            for ep in ("items", "tracks"):
                s, r = call(f"https://api.spotify.com/v1/playlists/{pid}/{ep}", {"uris": uris[i:i + 50]}, token=tok)
                print("add", i, ep, s, "" if s < 300 else r)
                if s < 300:
                    break
        s, chk = call(f"https://api.spotify.com/v1/playlists/{pid}", token=tok)
        tot = None
        if s == 200:
            tot = (chk.get("tracks") or chk.get("items") or {}).get("total")
        info = {"name": name, "id": pid, "url": "https://open.spotify.com/playlist/" + pid,
                "tracks_added": len(ids), "tracks_reported": tot, "public": False}
        json.dump(info, open(plf, "w", encoding="utf-8"), indent=1)
        print("PLAYLIST", info)

    if os.path.exists(f"data/custom/lists/{base}.replace") and plf.exists():
        info = json.load(open(plf, encoding="utf-8"))
        ids, seen = [], set()
        for m in found:
            for x in [m["match"]] + m.get("extra", []):
                if x["id"] not in seen:
                    seen.add(x["id"])
                    ids.append(x["id"])
        sig = hashlib.sha1(",".join(ids).encode()).hexdigest()
        if info.get("ids_sha") != sig:
            pid = info["id"]
            uris = ["spotify:track:" + i for i in ids]
            for i in range(0, len(uris), 50):
                for ep in ("items", "tracks"):
                    if i == 0:  # erster Block ersetzt den gesamten Inhalt
                        s, r = call(f"https://api.spotify.com/v1/playlists/{pid}/{ep}", {"uris": uris[:50]},
                                    token=tok, method="PUT")
                    else:
                        s, r = call(f"https://api.spotify.com/v1/playlists/{pid}/{ep}", {"uris": uris[i:i + 50]},
                                    token=tok)
                    print("replace" if i == 0 else "add", i, ep, s, "" if s < 300 else r)
                    if s < 300:
                        break
                else:
                    sys.exit("Playlist konnte nicht aktualisiert werden")
            s, chk = call(f"https://api.spotify.com/v1/playlists/{pid}", token=tok)
            tot = None
            if s == 200:
                tot = (chk.get("tracks") or chk.get("items") or {}).get("total")
            info.update({"tracks_added": len(ids), "tracks_reported": tot, "ids_sha": sig})
            json.dump(info, open(plf, "w", encoding="utf-8"), indent=1)
            print("PLAYLIST aktualisiert", info)
    if os.path.exists(f"data/custom/lists/{base}.dump") and plf.exists():
        # Dump-Modus: aktuellen Inhalt der Playlist (z. B. nach manuellen Aenderungen) in NAME.current.json schreiben.
        pid = json.load(open(plf, encoding="utf-8"))["id"]
        cur, off = [], 0
        while True:
            for ep in ("items", "tracks"):
                s, r = call(f"https://api.spotify.com/v1/playlists/{pid}/{ep}?limit=50&offset={off}", token=tok)
                print("dump", off, ep, s, "" if s < 300 else r)
                if s < 300:
                    break
            else:
                break
            rows = r.get("items", []) if isinstance(r, dict) else []
            for it in rows:
                t = it.get("track") or it.get("item") or {}
                if not t:
                    continue
                alb = t.get("album") or {}
                cur.append({"id": t.get("id"), "title": t.get("name"), "artists": [a["name"] for a in t.get("artists", [])],
                            "album": alb.get("name"), "date": alb.get("release_date"), "dur": (t.get("duration_ms") or 0) // 1000})
            if not rows or not r.get("next"):
                break
            off += 50
        json.dump(cur, open(f"data/custom/results/{base}.current.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("DUMP", base, len(cur))
print("API-Fehler:", ERRS)
