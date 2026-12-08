"""CycloneDX software bill of materials and package hashes of a certify-ed release (roadmap B-09).

    python packaging/make_sbom.py --dist dist/ [--extras exact,hdf5,schema] [--out dist/]
    python packaging/make_sbom.py                  # the certify-ed installed in this interpreter

Run it in the release step (packaging/RELEASE_CHECKLIST.md, step 4) with the interpreter of the fresh environment the
wheel was installed into. It writes two files next to the archives:

  * `certify_ed-X.Y.Z.cdx.json`: a CycloneDX 1.5 JSON document. The root component is certify-ed (version, licence,
    purl, one external reference of type distribution per archive with its SHA-256 when --dist gives them, and the
    content hash of the wheel as the property `certify-ed:content_sha256`); the components are the distributions installed in this environment that
    certify-ed requires, with its extras (all extras whose requirements are installed, or those named by --extras),
    found recursively through their own requirements (`Requires-Dist`, environment markers evaluated here), each
    with its version, licence, purl and scope (`required`, or `optional` when it is reached only through an extra);
    `dependencies` lists who requires whom. The document holds no time stamp unless SOURCE_DATE_EPOCH is set, and
    its serial number is derived from its content, so the same environment gives the same file.
  * `PACKAGE_HASHES`: one line per archive, `<sha256>  <file>`, and one line `<content_sha256>  content:<wheel>`, the
    content hash that envcapture.package_record() writes into every certificate made by an install of that wheel
    (or of the sdist, which builds the same files). Both files are listed in SHA256SUMS and signed with the
    archives (packaging/SIGNING.md).

The script reads metadata only; it imports no package of the environment except certify_ed.envcapture (for the
content hash, so that the number is computed by the same code as in the certificates).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import uuid
import zipfile
from email.parser import Parser
from typing import Dict, List, Optional, Tuple

ROOT_NAME = "certify-ed"
SPEC_VERSION = "1.5"
DEV_EXTRAS = ("test", "dev", "all")      # left out unless named by --extras: tools of the developers, not of a user


def normalize(name: str) -> str:
    """PEP 503 normalized distribution name (also the purl name)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def purl(name: str, version: str) -> str:
    return f"pkg:pypi/{normalize(name)}@{version}"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _licenses(meta) -> List[dict]:
    """CycloneDX licence entries from core metadata: License-Expression (PEP 639), else a short License field, else
    the 'License ::' classifiers."""
    expr = meta.get("License-Expression")
    if expr:
        return [{"expression": expr.strip()}]
    lic = (meta.get("License") or "").strip()
    if lic and "\n" not in lic and len(lic) <= 80 and lic.upper() != "UNKNOWN":
        return [{"license": {"name": lic}}]
    out = []
    for c in meta.get_all("Classifier") or []:
        if c.startswith("License ::") and c.strip() != "License :: OSI Approved":
            out.append({"license": {"name": c.split("::")[-1].strip()}})
    return out


def _requirement(req: str) -> Tuple[str, Optional[str]]:
    """(normalized name, marker or None) of a Requires-Dist string."""
    head, _, marker = req.partition(";")
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", head)
    if not m:
        raise ValueError(f"cannot parse requirement {req!r}")
    return normalize(m.group(1)), (marker.strip() or None)


def _marker_holds(marker: Optional[str], extra: Optional[str]) -> bool:
    """Evaluate an environment marker here for the given extra (packaging.markers when installed; without it, a
    marker naming an extra holds for that extra only and any other marker is taken to hold)."""
    if marker is None:
        return True
    try:
        from packaging.markers import Marker
        return bool(Marker(marker).evaluate({"extra": extra or ""}))
    except ImportError:
        m = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", marker)
        return (m is not None and extra is not None and normalize(m.group(1)) == normalize(extra)) if m else True


def _installed() -> Dict[str, object]:
    from importlib import metadata
    out = {}
    for d in metadata.distributions():
        name = d.metadata.get("Name")
        if name and normalize(name) not in out:
            out[normalize(name)] = d
    return out


def _wheel_metadata(path: str):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise SystemExit(f"{path}: expected one .dist-info/METADATA, found {len(names)}")
        return Parser().parsestr(z.read(names[0]).decode("utf-8"))


def build_sbom(root_meta, installed: Dict[str, object], extras: Optional[List[str]] = None,
               archives: Optional[Dict[str, str]] = None, content: Optional[dict] = None,
               timestamp: Optional[str] = None) -> dict:
    """The CycloneDX document (module docstring). root_meta: the core metadata of certify-ed; installed: normalized
    name -> importlib.metadata distribution; extras: None for every extra whose requirements are all installed;
    archives: file name -> sha256; content: content_sha256_of_wheel result."""
    version = root_meta["Version"]
    root_ref = purl(ROOT_NAME, version)
    reqs = root_meta.get_all("Requires-Dist") or []
    provided = [normalize(e) for e in (root_meta.get_all("Provides-Extra") or [])]
    by_extra: Dict[Optional[str], List[str]] = {None: []}
    for r in reqs:
        name, marker = _requirement(r)
        if _marker_holds(marker, None):
            by_extra[None].append(name)
        for e in provided:
            if not _marker_holds(marker, None) and _marker_holds(marker, e):
                by_extra.setdefault(e, []).append(name)
    if extras is None:
        chosen = [e for e in provided if e not in DEV_EXTRAS and by_extra.get(e)
                  and all(n in installed for n in by_extra[e])]
    else:
        chosen = [normalize(e) for e in extras]
        unknown = [e for e in chosen if e not in provided]
        if unknown:
            raise SystemExit(f"unknown extras {unknown}; certify-ed provides {provided}")
    missing = [n for n in by_extra[None] if n not in installed]
    if missing:
        raise SystemExit(f"required distributions not installed here: {missing}")
    edges: Dict[str, set] = {}

    def closure(starts):
        out, stack = set(), list(starts)
        while stack:
            n = stack.pop()
            if n in out or n not in installed:
                continue
            out.add(n)
            for r in installed[n].metadata.get_all("Requires-Dist") or []:
                child, marker = _requirement(r)
                if _marker_holds(marker, None) and child in installed:
                    edges.setdefault(n, set()).add(child)
                    stack.append(child)
        return out
    direct = set(by_extra[None]) | {n for e in chosen for n in by_extra.get(e, []) if n in installed}
    required = closure(by_extra[None])
    optional = closure([n for e in chosen for n in by_extra.get(e, [])]) - required
    scope = {**{n: "required" for n in required}, **{n: "optional" for n in optional}}
    comps = []
    for n in sorted(scope):
        d = installed[n]
        v = d.metadata["Version"]
        c = {"type": "library", "bom-ref": purl(d.metadata["Name"], v), "name": d.metadata["Name"], "version": v,
             "purl": purl(d.metadata["Name"], v), "scope": scope[n]}
        lic = _licenses(d.metadata)
        if lic:
            c["licenses"] = lic
        comps.append(c)
    ref = {n: purl(installed[n].metadata["Name"], installed[n].metadata["Version"]) for n in scope}
    deps = [{"ref": root_ref, "dependsOn": sorted(ref[n] for n in direct if n in ref)}]
    for n in sorted(scope):
        deps.append({"ref": ref[n], "dependsOn": sorted(ref[m] for m in edges.get(n, ()) if m in ref)})
    root = {"type": "library", "bom-ref": root_ref, "name": ROOT_NAME, "version": version, "purl": root_ref,
            "description": root_meta.get("Summary") or ""}
    lic = _licenses(root_meta)
    if lic:
        root["licenses"] = lic
    if archives:                         # one reference per archive with its own hash (the wheel and the sdist)
        root["externalReferences"] = [{"type": "distribution", "url": k,
                                       "hashes": [{"alg": "SHA-256", "content": archives[k]}]} for k in sorted(archives)]
    props = [{"name": "certify-ed:extras", "value": ",".join(chosen)}]
    if content:
        props += [{"name": "certify-ed:content_sha256", "value": content["content_sha256"]},
                  {"name": "certify-ed:content_files", "value": str(content["files"])}]
    root["properties"] = props
    body = {"bomFormat": "CycloneDX", "specVersion": SPEC_VERSION, "version": 1,
            "metadata": {"component": root,
                         "tools": {"components": [{"type": "application", "name": "certify-ed packaging/make_sbom.py",
                                                   "version": version}]}},
            "components": comps, "dependencies": deps}
    if timestamp:
        body["metadata"]["timestamp"] = timestamp
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {"bomFormat": "CycloneDX", "specVersion": SPEC_VERSION,
            "serialNumber": "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, "certify-ed-sbom:" + digest)),
            **{k: v for k, v in body.items() if k not in ("bomFormat", "specVersion")}}


def _timestamp() -> Optional[str]:
    sde = os.environ.get("SOURCE_DATE_EPOCH")
    if not sde:
        return None
    import datetime as _dt
    return _dt.datetime.fromtimestamp(int(sde), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dist", help="directory with the sdist and the wheel of the release")
    ap.add_argument("--extras", help="comma-separated extras to include (default: every extra installed here)")
    ap.add_argument("--out", help="output directory (default: --dist, else the current directory)")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from certify_ed.envcapture import content_sha256_of_wheel
    installed = _installed()
    archives, content = {}, None
    if a.dist:
        wheels = sorted(glob.glob(os.path.join(a.dist, "certify_ed-*.whl")))
        sdists = sorted(glob.glob(os.path.join(a.dist, "certify_ed-*.tar.gz")))
        if len(wheels) != 1:
            raise SystemExit(f"{a.dist}: expected one certify_ed wheel, found {len(wheels)}")
        meta = _wheel_metadata(wheels[0])
        for p in wheels + sdists:
            archives[os.path.basename(p)] = sha256_file(p)
        content = content_sha256_of_wheel(wheels[0])
        if content["record_mismatches"]:
            raise SystemExit(f"{wheels[0]}: RECORD digests differ from the files {content['record_mismatches']}")
    else:
        if normalize(ROOT_NAME) not in installed:
            raise SystemExit("certify-ed is not installed in this interpreter; give --dist DIR")
        meta = installed[normalize(ROOT_NAME)].metadata
    extras = None if not a.extras else [e.strip() for e in a.extras.split(",") if e.strip()]
    doc = build_sbom(meta, installed, extras, archives, content, _timestamp())
    out = a.out or a.dist or "."
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"certify_ed-{meta['Version']}.cdx.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    if a.dist:
        lines = [f"{h}  {name}" for name, h in sorted(archives.items())]
        lines.append(f"{content['content_sha256']}  content:{os.path.basename(wheels[0])}")
        with open(os.path.join(out, "PACKAGE_HASHES"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{path}: {len(doc['components'])} components, extras {doc['metadata']['component']['properties'][0]['value']}")
    return path


if __name__ == "__main__":
    main()
