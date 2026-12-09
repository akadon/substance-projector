"""Skip the align stage when the same sheet is dropped again.

Align costs ~3.2 s of the 6.8 s total. It depends only on the sheet image and the session's
reference silhouettes, so an identical re-drop is pure waste - and re-dropping the same sheet
while iterating is the common case.

Cache key: SHA-256 of the sheet bytes plus the session file's mtime (the references come from
that). Cache value: a manifest of the four aligned PNGs with their own hashes, so a partially
deleted cache still misses cleanly.

    python align_cache.py <align_param.json> [--force]
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get(
    "GP_ALIGN_CACHE",
    os.path.join(tempfile.gettempdir(), "substance_projector", "cache", "align"))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def key_for(sheets, session_path, poses, single_pose=None, panels=None):
    """Stable key for one (sheet set, references, pose set, single-pose, panel count).

    `sheets` is a tuple, not one path: align_views accepts a one-image drop (treated as all
    views), a three-image drop, and a single-pose override. Keying on only the first sheet
    would let a 3-file drop and a 1-file drop share a cache entry whose aligned outputs are
    genuinely different.

    `single_pose` is part of the key for the same reason: the same sheet aligned as all four
    views produces different PNGs than the same sheet aligned into one pose only.

    `panels` is part of it too. The same sheet can legitimately be split into 1, 2 or 3
    panels depending on what the caller asks for, and those produce completely different
    aligned images - without it a 1-panel manifest and a 3-panel manifest collide.
    """
    h = hashlib.sha256()
    for sheet in sheets:
        h.update(sha256_file(sheet).encode("ascii"))
        h.update(b"\0")
    try:
        h.update(str(os.path.getmtime(session_path)).encode("ascii"))
    except Exception:
        pass
    h.update(("poses:" + ",".join(poses)).encode("ascii"))
    h.update(("single:" + str(single_pose)).encode("ascii"))
    h.update(("panels:" + str(panels)).encode("ascii"))
    for p in poses:
        ref = os.path.join(os.path.dirname(session_path), "mask_%s.png" % p)
        h.update(p.encode("ascii"))
        if os.path.exists(ref):
            h.update(str(os.path.getmtime(ref)).encode("ascii"))
    return h.hexdigest()[:32]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    if not args:
        raise SystemExit(__doc__)

    with open(args[0], "r", encoding="utf-8-sig") as fh:
        param = json.load(fh)

    sheets = param.get("dropped") or []
    if not sheets:
        raise SystemExit("no dropped sheets in the parameter file")
    sheet = sheets[0]
    session_path = param["session"]
    out_dir = param["out_dir"]
    single_pose = param.get("single_pose")
    # Number of panels the caller expects in the sheet; None means "infer".
    panels = param.get("panels")
    poses = ("view000", "view090", "view180", "view270")

    os.makedirs(CACHE, exist_ok=True)
    key = key_for(tuple(sheets), session_path, poses, single_pose, panels)
    manifest = os.path.join(CACHE, "%s.json" % key)

    def cached_ok():
        if not os.path.exists(manifest):
            return False
        try:
            with open(manifest, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
        except Exception:
            return False
        files = rec.get("files") or {}
        # Require every pose this mode should have produced. Without this, a run that wrote
        # only one PNG (a single-pose align, or a crash after the first write) records a
        # manifest that a later full align would accept as a hit, leaving views stale from a
        # previous session.
        #
        # `single_pose` is only authoritative when the caller says the sheet really is one
        # panel. The plugin used to pass single_pose on EVERY apply as a fallback pose name,
        # which made this expect only aligned_view000.png - so a full align whose other three
        # views were stale or missing still reported a cache hit.
        one_panel = (panels == 1) or (bool(single_pose) and panels is None)
        expected = (["aligned_%s.png" % (single_pose or poses[0])] if one_panel
                    else ["aligned_%s.png" % p for p in poses])
        for name in expected:
            if name not in files:
                return False
        for name, digest in files.items():
            path = os.path.join(out_dir, name)
            if not os.path.exists(path):
                return False
            if sha256_file(path) != digest:
                return False
        return True

    report = {"sheet": sheet, "key": key}

    if not force and cached_ok():
        report["status"] = "hit"
        report["seconds"] = 0.0
        print(json.dumps(report, indent=2))
        return

    import time
    t0 = time.time()
    done = subprocess.run([sys.executable, os.path.join(HERE, "align_views.py"), args[0]],
                          capture_output=True, text=True)
    report["seconds"] = round(time.time() - t0, 2)
    report["exit"] = done.returncode
    if done.returncode != 0:
        report["status"] = "failed"
        report["err"] = done.stderr[-800:]
        print(json.dumps(report, indent=2))
        raise SystemExit(1)

    files = {}
    for p in poses:
        name = "aligned_%s.png" % p
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            files[name] = sha256_file(path)
    with open(manifest, "w", encoding="utf-8") as fh:
        json.dump({"sheet": sheet, "files": files}, fh, indent=2)

    report["status"] = "miss"
    report["cached_files"] = len(files)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
