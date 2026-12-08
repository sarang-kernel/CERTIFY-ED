"""Run records of the verify scripts of docs/proofs and the check of a D-62 Status line against them.

Decision D-62 (docs/project/decisions/06_d62_verified_derivations.md) asks for a machine check with a run record that
names its commit (the evidence commit), and for the content of the document and the source of its mapped functions to
be the same at the commit that carries the status. This tool writes such a record and checks a Status line.

    python tools/run_record.py run docs/proofs/E-04_parameter_intervals.md -- python docs/proofs/verify_E-04.py 20261208
        runs the command from the repository root and writes docs/proofs/runs/verify_E-04_<commit>.txt: the command,
        the date, the commit and whether tracked files differ from it (git; set GIT if git is not on the path), the
        exit status, the wall time, the versions, the fingerprints (below) and the output, in which the path of the
        repository is replaced by '.', that of the Python installation by '<python>' and the home folder by '~'
    python tools/run_record.py check docs/proofs/E-04_parameter_intervals.md
        prints the problems of the document's Status line (exit status 1 if there are any)

Fingerprints are SHA-256 digests. The script: its text. The content: the document without its Status section (the
section headed 'Status', or a paragraph that begins with 'Status:' before the first section), with every digit of the
code-mapping section and every line reference elsewhere ('file.py 12-40', 'file.py:12', 'line 12', 'lines 12 and 14')
replaced by '#', and every run of white space by one space; so the content does not change when the text is rewrapped
or line numbers are updated (D-62 excludes line numbers). A mapped function: its source from the first decorator to
its last line. The mapped functions are the names in backticks in the code-mapping section ('Where the code implements
it') that resolve to a function or method of certify_ed (an ambiguous name to every definition); a document without
that section maps every function of the modules named in backticks in its paragraph that begins with 'Code:'.
"""
from __future__ import annotations

import ast
import datetime
import functools
import hashlib
import os
import platform
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = "docs/proofs/runs"
FORMAT = "run record (tools/run_record.py)"
_V = r"(AGREES-WITH-REMARKS|AGREES|GAP|ERROR)"
_EVIDENCE = (r"content identical to ([0-9a-f]{7,40}) \(machine check: docs/proofs/runs/(\S+); independent "
             r"re-derivation: VERDICTS\.md row (\S+), " + _V + r"(?:; further re-derivation: (\S+), " + _V + r")?")
# the status line of D-62 (the form the decision gives) and the line of a document for which legs (1) and (2) hold
FINAL = re.compile(r"Status: Verified under D-62 on (\d{4}-\d{2}-\d{2}); " + _EVIDENCE
                   + r"; review: round (\w+); open conditions: (.*?)\)\. Not a human check\.")
INTERIM = re.compile(r"Status: UNVERIFIED \(D-12\)\. Legs \(1\) and \(2\) of D-62 hold; " + _EVIDENCE
                     + r"\)\. Leg \(3\) is missing: ([^.]*)\.")
PHRASE = "verified under d-62"

# the summary line that each verify script prints when it found no violation
RESULT = {
    "verify_C-04.py": r"^TOTAL: \d+ cases, 0 violations$",
    "verify_C-07b.py": r"^TOTAL: \d+ random \+ \d+ adversarial cases; violations: 0$",
    "verify_D-02.py": r"^D-02 matrix-free: .*, 0 violations$",
    "verify_D-03.py": r"^violations: \{[^}]*\} total 0 \(",
    "verify_E-04.py": r"^TOTAL: \d+ cases, 0 violations",
    "verify_E-05.py": r"^TOTAL: \d+ random \+ \d+ adversarial cases; violations: 0$",
    "verify_E-07.py": r"^TOTAL: \d+ cases, 0 violations$",
    "verify_c12_labels.py": r"^violations 0; controls detected \[[1-9]\d*(, [1-9]\d*)*\]$",
    "verify_int05_underflow.py": r"^RESULT: 0 violations$",
    "verify_modulus-up.py": r"^RESULT: 0 violations$",
    "verify_s4_quantum-numbers.py": r"^violations 0; controls detected \[[1-9]\d*(, [1-9]\d*)*\]$",
    "verify_thm1_fp-accounting.py": r"^RESULT: 0 violations$",
}


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read().replace("\r\n", "\n")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------ content
def _sections(text: str) -> List[Tuple[str, List[str]]]:
    """(heading, lines) pairs; the part before the first '## ' heading has the heading ''."""
    out: List[Tuple[str, List[str]]] = [("", [])]
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.startswith("## "):
            out.append((line, []))
        out[-1][1].append(line)
    return out


def _is_status(heading: str) -> bool:
    return re.match(r"## (\d+\.? )?Status\b", heading) is not None


def _is_mapping(heading: str) -> bool:
    return re.match(r"## \d+\.? Where the code implements it", heading) is not None


def _drop_status_paragraph(lines: List[str]) -> List[str]:
    out, skip = [], False
    for line in lines:
        if line.startswith("Status:"):
            skip = True
        if skip and not line.strip():
            skip = False
        if not skip:
            out.append(line)
    return out


_LINE_REF = [
    (re.compile(r"(\.py|\.md)(:| )\d+(\s*[–-]\s*\d+)?"), r"\1\2#"),
    (re.compile(r"\b(lines?) \d+(\s*[–-]\s*\d+)?((,| and) \d+(\s*[–-]\s*\d+)?)*"), r"\1 #"),
]


def content_text(text: str) -> str:
    """The content of a derivation document in the sense of D-62, normalized as the module docstring says."""
    parts = []
    for heading, lines in _sections(text):
        if _is_status(heading):
            continue
        if heading == "":
            lines = _drop_status_paragraph(lines)
        block = "\n".join(lines)
        if _is_mapping(heading):
            block = re.sub(r"\d+", "#", block)
        else:
            for pattern, repl in _LINE_REF:
                block = pattern.sub(repl, block)
        parts.append(block)
    return " ".join(" ".join(parts).split())


def content_fingerprint(text: str) -> str:
    return _sha(content_text(text))


# ------------------------------------------------------------------------------------------------ functions
@functools.lru_cache(maxsize=None)
def _definitions(root: str) -> Dict[str, List[Tuple[str, str]]]:
    """name -> [(path, qualified name)] for every function and method of certify_ed; a method is listed under its own
    name and under Class.method."""
    out: Dict[str, List[Tuple[str, str]]] = {}
    for folder, _, files in os.walk(os.path.join(root, "certify_ed")):
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
            for node in ast.parse(_read(os.path.join(root, rel))).body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.setdefault(node.name, []).append((rel, node.name))
                elif isinstance(node, ast.ClassDef):
                    for sub in node.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qual = node.name + "." + sub.name
                            out.setdefault(qual, []).append((rel, qual))
                            out.setdefault(sub.name, []).append((rel, qual))
    return out


def _resolve(token: str, defs: Dict[str, List[Tuple[str, str]]]) -> List[Tuple[str, str]]:
    parts = token.split(".")
    for k in range(len(parts)):
        name, prefix = ".".join(parts[k:]), parts[:k]
        if name in defs and not name.startswith("__"):
            found = defs[name]
            if prefix:
                found = [d for d in found if d[0][:-3].replace("/", ".").endswith(".".join(prefix))]
            if found:
                return found
    return []


def mapped_functions(text: str, root: str = ROOT) -> List[str]:
    """The mapped functions of a document as 'path::qualified name' (see the module docstring)."""
    defs = _definitions(root)
    found = set()
    mapping = [lines for heading, lines in _sections(text) if _is_mapping(heading)]
    if mapping:
        for lines in mapping:
            for token in re.findall(r"`([^`\n]+)`", "\n".join(lines)):
                token = re.sub(r"\(.*$", "", token.strip())
                if re.fullmatch(r"[A-Za-z_][\w.]*", token):
                    found.update(_resolve(token, defs))
    else:
        paragraph = re.search(r"(?ms)^Code:.*?(?:\n\s*\n|\Z)", text.replace("\r\n", "\n"))
        modules = re.findall(r"`(certify_ed/[\w/]+\.py)`", paragraph.group(0)) if paragraph else []
        for entries in defs.values():
            found.update(d for d in entries if d[0] in modules)
    return sorted(f"{path}::{qual}" for path, qual in found)


def function_source(source: str, qualname: str) -> Optional[str]:
    lines = source.split("\n")
    nodes = ast.parse(source).body
    *outer, name = qualname.split(".")
    for cls in outer:
        nodes = next((n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls), [])
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return "\n".join(lines[start - 1:node.end_lineno])
    return None


def function_fingerprint(source: str, qualname: str) -> Optional[str]:
    text = function_source(source, qualname)
    return None if text is None else _sha(text)


# ------------------------------------------------------------------------------------------------ records
def _git(root: str, *args: str) -> Optional[str]:
    try:
        out = subprocess.run([os.environ.get("GIT", "git"), *args], cwd=root, capture_output=True, text=True,
                             encoding="utf-8", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def fingerprints(document: str, script: str, root: str = ROOT, text: Optional[str] = None) -> Dict[str, str]:
    """The fingerprints of a record: the script, the content of the document, each mapped function."""
    text = _read(os.path.join(root, document)) if text is None else text
    out = {f"script {script}": _sha(_read(os.path.join(root, script))),
           f"content {document}": content_fingerprint(text)}
    for entry in mapped_functions(text, root):
        path, qual = entry.split("::")
        out[f"function {entry}"] = str(function_fingerprint(_read(os.path.join(root, path)), qual))
    return out


def scrub_paths(output: str, root: str = ROOT) -> str:
    """The output with the local folders replaced: the repository by '.', the Python installation by '<python>' (and
    any folder of installed packages by '<site-packages>'), the home folder by '~'."""
    output = re.sub(r"(?:[A-Za-z]:)?[\\/][^\s\"':]*?[\\/]site-packages(?=[\\/])", "<site-packages>", output)
    pairs = [(root, "."), (sys.prefix, "<python>"), (sys.base_prefix, "<python>"), (os.path.expanduser("~"), "~")]
    for local, short in pairs:
        for form in {local, local.replace("\\", "/")}:
            if len(form) > 3:
                output = output.replace(form, short)
    return output


def write_record(document: str, command: List[str], root: str = ROOT) -> str:
    """Run the command from the repository root and write its record; returns the record's path (relative)."""
    commit = (_git(root, "rev-parse", "HEAD") or "").strip()
    if not commit:
        raise SystemExit("git is needed to name the commit of the record (set GIT to its path)")
    dirty = _git(root, "status", "--porcelain", "--untracked-files=no")
    script = next(a for a in command if a.endswith(".py"))
    argv = [sys.executable if a == "python" else a for a in command]
    t0 = time.time()
    proc = subprocess.run(argv, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.time() - t0
    output = proc.stdout + (("\nstderr:\n" + proc.stderr) if proc.stderr.strip() else "")
    output = scrub_paths(output, root)
    versions = [f"Python {platform.python_version()}"]
    for mod in ("numpy", "scipy", "mpmath"):
        try:
            versions.append(f"{mod} {__import__(mod).__version__}")
        except ImportError:
            pass
    header = [FORMAT,
              f"command: {' '.join(command)}",
              f"document: {document}",
              f"date: {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')}",
              f"commit: {commit}",
              f"tracked changes: {'none' if dirty == '' else 'yes'}",
              f"exit status: {proc.returncode}",
              f"wall time: {wall:.0f} s",
              f"platform: {platform.system()}; {'; '.join(versions)}"]
    header += [f"fingerprint {k}: {v}" for k, v in fingerprints(document, script, root).items()]
    rel = f"{RUNS}/{os.path.splitext(os.path.basename(script))[0]}_{commit[:7]}.txt"
    with open(os.path.join(root, rel), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(header) + "\noutput:\n" + output.rstrip("\n") + "\n")
    return rel


def parse_record(text: str) -> Dict[str, object]:
    head, _, output = text.replace("\r\n", "\n").partition("\noutput:\n")
    lines = head.split("\n")
    prints: Dict[str, str] = {}
    rec: Dict[str, object] = {"format": lines[0] == FORMAT, "fingerprints": prints, "output": output}
    for line in lines[1:]:
        key, _, value = line.partition(": ")
        if key.startswith("fingerprint "):
            prints[key[len("fingerprint "):]] = value.strip()
        else:
            rec[key] = value.strip()
    return rec


_DETECTED = re.compile(r"[1-9]\d*(?: \d{3})*(?:/| of )\d|detected: true|in [1-9]\d* cases|controls detected \[|"
                       r"\b0 of them failed to detect")


def result_problems(script: str, output: str) -> List[str]:
    """Problems of a run's output: no summary line of a run without violations, a violation, a control that was not
    detected (a line that names a control and is not marked informational), or no detected control at all."""
    problems = []
    lines = output.split("\n")
    pattern = RESULT.get(script)
    if pattern is None:
        problems.append(f"no summary pattern for {script}")
    elif not any(re.search(pattern, line.strip()) for line in lines):
        problems.append(f"the summary line of a run without violations is missing ({pattern})")
    detected = 0
    for line in lines:
        low = line.lower()
        if re.search(r"\bVIOLATION\b", line) or re.search(r"violations[:\s]*[1-9]", low) \
                or re.search(r"\b[1-9]\d*(?:[ ,]\d{3})* violations?\b", low) \
                or ("violation" in low and re.search(r"': [1-9]", line)):
            problems.append(f"violation: {line.strip()[:160]}")
        if "not detected" in low or "detected: false" in low or re.search(r"expectations? not met: *[1-9]", low) \
                or re.search(r"\b[1-9]\d* of them failed to detect", low):
            problems.append(f"control not detected: {line.strip()[:160]}")
        if "control" in low and "informational" not in low:
            scrubbed = low.replace("0 of them failed to detect", "")
            if re.search(r"(?:\bin|detected|\bfails in|\bbroken in|\bundercut in) 0 (?:of|/|cases)|\b0/\d|"
                         r"(?<![\d.])0 of \d", scrubbed):
                problems.append(f"control not detected: {line.strip()[:160]}")
            elif _DETECTED.search(low):
                detected += 1
    if not detected:
        problems.append("no detected negative control in the output")
    return problems


# ------------------------------------------------------------------------------------------------ status lines
def status_paragraph(text: str) -> Optional[str]:
    """The first paragraph that begins with 'Status:' in the Status section or before the first section, on one
    line."""
    for heading, lines in _sections(text):
        if heading == "" or _is_status(heading):
            para: List[str] = []
            for line in lines:
                if line.startswith("Status:") and not para:
                    para = [line]
                elif para and line.strip():
                    para.append(line)
                elif para:
                    break
            if para:
                return " ".join(" ".join(para).split())
    return None


def _verdicts_row(root: str, doc: str) -> Optional[List[str]]:
    for line in _read(os.path.join(root, "docs/proofs/VERDICTS.md")).split("\n"):
        if line.startswith(f"| {doc}.md |"):
            return [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
    return None


def review_round(root: str, n: str, table: Optional[str] = None) -> Optional[Dict[str, str]]:
    """The row of round n in docs/proofs/REVIEW_ROUNDS.md (or in table): round, branch, head, A, B, C, date."""
    table = _read(os.path.join(root, "docs/proofs/REVIEW_ROUNDS.md")) if table is None else table
    for line in table.split("\n"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 7 and cells[0] == n:
            return dict(zip(("round", "branch", "head", "A", "B", "C", "date"), cells))
    return None


def check_record(document: str, run: str, commit: Optional[str] = None, root: str = ROOT, text: Optional[str] = None,
                 record: Optional[str] = None) -> Tuple[List[str], Dict[str, str]]:
    """Problems of the run record of a document's machine check (leg (1) of D-62) and the fingerprints of the tree:
    the record exists and is one of this tool, for this document, at the commit (if given) without tracked changes,
    with exit status 0 and a clean result, and its fingerprints equal those of the tree (text stands in for the
    document, record for the record file)."""
    document = document.replace(os.sep, "/")
    if record is None:
        path = os.path.join(root, RUNS, run)
        if not os.path.exists(path):
            return [f"the run record {run} does not exist"], {}
        record = _read(path)
    rec = parse_record(record)
    if not rec["format"]:
        return [f"{run} is not a record of tools/run_record.py"], {}
    problems = []
    if rec.get("document") != document:
        problems.append(f"{run} is the record of {rec.get('document')}")
    if commit is not None and not str(rec.get("commit", "")).startswith(commit):
        problems.append(f"{run} was made at {rec.get('commit')}, not at {commit}")
    if rec.get("tracked changes") != "none":
        problems.append(f"{run} was made with tracked changes")
    if rec.get("exit status") != "0":
        problems.append(f"{run} has the exit status {rec.get('exit status')}")
    script = next((a for a in str(rec.get("command", "")).split() if a.endswith(".py")), "")
    problems += [f"{run}: {p}" for p in result_problems(os.path.basename(script), str(rec["output"]))]
    try:
        current = fingerprints(document, script, root, text)
    except (OSError, SyntaxError) as exc:
        return problems + [f"fingerprints not computable: {exc}"], {}
    recorded = rec["fingerprints"]
    for key in sorted(set(current) | set(recorded)):
        if recorded.get(key) != current.get(key):
            problems.append(f"{run}: fingerprint {key} differs from the tree")
    return problems, current


def check_document(document: str, root: str = ROOT, text: Optional[str] = None, record: Optional[str] = None,
                   rounds: Optional[str] = None) -> Tuple[str, List[str]]:
    """('final' | 'interim' | 'none', problems) for the Status line of a document of docs/proofs; text, record and
    rounds stand in for the document, the run record and docs/proofs/REVIEW_ROUNDS.md (tests)."""
    document = document.replace(os.sep, "/")
    text = _read(os.path.join(root, document)) if text is None else text.replace("\r\n", "\n")
    doc = os.path.splitext(os.path.basename(document))[0]
    flat = " ".join(text.split())
    status = status_paragraph(text) or ""
    final, interim = FINAL.match(status), INTERIM.match(status)
    allowed = flat.find(final.group(0)) + len("Status: ") if final else -1
    problems = [f"'{PHRASE}' outside the status line of D-62 (character {m.start()})"
                for m in re.finditer(re.escape(PHRASE), flat.lower()) if m.start() != allowed]
    if final is None and interim is None:
        return "none", problems
    form, m = ("final", final) if final else ("interim", interim)
    g = m.groups()
    commit, run, row_doc, verdict, further, further_verdict = g[1:7] if form == "final" else g[0:6]
    if row_doc != doc:
        problems.append(f"VERDICTS.md row {row_doc} is not the row of {doc}")
    row = _verdicts_row(root, doc)
    if row is None or len(row) < 4:
        problems.append(f"VERDICTS.md has no row {doc}.md")
    elif row[3] != verdict:
        problems.append(f"the verdict {verdict} differs from the verdict {row[3]} of the row")
    if verdict in ("GAP", "ERROR") and further_verdict not in ("AGREES", "AGREES-WITH-REMARKS"):
        problems.append(f"a {verdict} counts only with a further re-derivation that agrees (D-62)")
    if further:
        if not os.path.exists(os.path.join(root, further)):
            problems.append(f"the further re-derivation {further} does not exist")
        elif further_verdict not in _read(os.path.join(root, further)).split("## Re-derivation of")[-1]:
            problems.append(f"{further} does not state {further_verdict} in its last re-derivation")
    found, current = check_record(document, run, commit, root, text, record)
    problems += found
    if form == "final":
        rnd = review_round(root, g[-2], rounds)
        if rnd is None:
            problems.append(f"round {g[-2]} is not listed in docs/proofs/REVIEW_ROUNDS.md")
        elif not all(rnd[k] == "APPROVE" for k in "ABC"):
            problems.append(f"round {g[-2]} did not end with three APPROVE verdicts")
        elif current:
            problems += _same_at(root, rnd["head"], current)
    return form, problems


def _same_at(root: str, head: str, current: Dict[str, str]) -> List[str]:
    """The content and the mapped functions at the approved head equal those of the tree (not checked without git or
    without the head in the repository)."""
    if _git(root, "cat-file", "-e", head + "^{commit}") is None:
        return []
    problems = []
    for key, value in current.items():
        kind, _, target = key.partition(" ")
        if kind == "script":
            continue
        path, _, qual = target.partition("::")
        old = _git(root, "show", f"{head}:{path}")
        then = None
        if old is not None:
            old = old.replace("\r\n", "\n")
            then = content_fingerprint(old) if kind == "content" else str(function_fingerprint(old, qual))
        if then != value:
            problems.append(f"{target} differs at the approved head {head}")
    return problems


def main(argv: List[str]) -> int:
    if len(argv) >= 4 and argv[0] == "run" and "--" in argv:
        k = argv.index("--")
        print(write_record(argv[1].replace(os.sep, "/"), argv[k + 1:]))
        return 0
    if len(argv) == 2 and argv[0] == "check":
        form, problems = check_document(argv[1])
        print(f"{argv[1]}: {form}")
        for p in problems:
            print("  " + p)
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
