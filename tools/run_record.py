"""Run records of the verify scripts of docs/proofs and the check of a D-62 Status line against them.

Decision D-62 (docs/project/decisions/06_d62_verified_derivations.md) asks for a machine check with a run record made
from a clean checkout that names its commit (the evidence commit), and for the content of the document and the source
of its mapped functions to be the same at the commit that carries the status. This tool writes such a record and
checks a Status line.

    python tools/run_record.py run docs/proofs/E-04_parameter_intervals.md -- python docs/proofs/verify_E-04.py 20261208
        checks out the commit of HEAD into a temporary git worktree (the package, docs/proofs and tools only), runs the
        command there and writes docs/proofs/runs/verify_E-04_<commit>.txt into the working tree: the command, the
        date, the commit, the clean checkout, the exit status, the wall time, the environment, the reference
        arithmetic of the script, the fingerprints (below) and the output, in which the folder of the checkout is
        replaced by '.', folders of installed packages by '<site-packages>', the Python installation by '<python>' and
        the home folder by '~' (git is needed; set GIT if it is not on the path)
    python tools/run_record.py check docs/proofs/E-04_parameter_intervals.md
        prints the problems of the document's Status line (exit status 1 if there are any)

Fingerprints are SHA-256 digests. The script: its text. The content (D-62): sections 1 to 3 of the D-59 form; for a
document in another form, its numbered sections 1 to 3, the paragraph that begins with 'Code:' and the other paragraphs
above section 1 except the title, the Status paragraph and the dated record ('Derived on', 'Independent re-derivation',
'Re-derivation'). It is compared up to
line wrapping (every run of white space counts as one space), line numbers (every digit of the code-mapping section and
the line references elsewhere: 'file.py 12-40', 'file.py:12', 'line 12', 'lines 12 and 14'), dates ('2026-12-08',
'8 December 2026') and the status labels of D-12 and D-62 ('UNVERIFIED (D-12)', 'UNVERIFIED, D-12', 'Sarang's check
(D-12) remains pending' or ': pending', 'Verified under D-62'), each replaced by a mark. A mapped function or
constant: its source (for a function from the first decorator to its last line), compared up to the same status labels.
The mapped functions are the functions, methods and module-level constants of certify_ed that the code-mapping section
('Where the code implements it', or the 'Code:' paragraph) names: a name in backticks that resolves to one (an
ambiguous name to every definition), every function, method and constant of a module that it names as a file
('certify_ed/fp.py', 'fp.py') and every method of a class that it names.
"""
from __future__ import annotations

import ast
import datetime
import functools
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = "docs/proofs/runs"
FORMAT = "run record (tools/run_record.py)"
CHECKOUT = ["/certify_ed/", "/docs/proofs/", "/tools/", "/pyproject.toml", "/setup.cfg", "/setup.py"]
_V = r"(AGREES-WITH-REMARKS|AGREES|GAP|ERROR)"
_C = r"([0-9a-f]{7,40})"
_FURTHER = re.compile(r"; further re-derivation: (\S+), " + _V + " at " + _C)
_EVIDENCE = (r"content and mapped functions identical to " + _C + r" \(machine check: docs/proofs/runs/(\S+); "
             r"independent re-derivation: VERDICTS\.md row (\S+), " + _V + " at " + _C
             + r"((?:; further re-derivation: \S+, (?:AGREES-WITH-REMARKS|AGREES|GAP|ERROR) at [0-9a-f]{7,40})*); "
             r"machine-check exceptions: (.*?)")
# the status line of D-62 (the form the decision gives) and the line of a document for which legs (1) and (2) hold
FINAL = re.compile(r"Status: Verified under D-62 on (\d{4}-\d{2}-\d{2}); " + _EVIDENCE + r"; review: round (\w+)"
                   r"(?:, (\w+) for ([^;]*?))?; rests on: (.*?); remarks: all resolved except the open conditions; "
                   r"open conditions: (.*?)\)\. Not a human check\.")
INTERIM = re.compile(r"Status: UNVERIFIED \(D-12\)\. Legs \(1\) and \(2\) of D-62 hold; " + _EVIDENCE
                     + r"\)\. Leg \(3\) is missing: ([^.]*)\.")
PHRASE = "verified under d-62"
_LABELS = re.compile(r"UNVERIFIED(?: \(D-12\)|, D-12)|Sarang's check \(D-12\)(?: remains pending|: pending)|"
                     r"Verified under D-62")
_DATES = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|"
                    r"October|November|December) \d{4}\b")

# the summary line that each verify script prints when it found no violation, and its reference arithmetic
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
    "verify_C-03.py": r"^TOTAL: \d+ cases, 0 violations$",
    "verify_C-07.py": r"^TOTAL: \d+ random \+ \d+ adversarial cases; violations: 0$",
    "verify_C06.py": r"^violations: 0$",
    "verify_C16.py": r"^violations: 0$",
    "verify_D-01.py": r"^D-01 sparse residual: .*, 0 violations$",
    "verify_E-02.py": r"^TOTAL: .*; violations: 0; negative controls detected: True$",
    "verify_E-03.py": r"^TOTAL: \d+ random \+ \d+ adversarial cases; violations: 0$",
    "verify_L17.py": r"^violations: 0$",
    "verify_P14.py": r"^violations: 0$",
    "verify_P15.py": r"^violations: 0$",
    "verify_P16.py": r"^violations: 0$",
    "verify_aklt_kernel.py": r"^TOTAL: \d+ checks, 0 violations, controls missed: 0$",
    "verify_appA_model-shift.py": r"^RESULT: 0 violations$",
    "verify_cor5_pairing.py": r"^RESULT: 0 violations$",
    "verify_exact_layer.py": r"^TOTAL: \d+ checks, 0 violations, controls missed: 0$",
    "verify_labels_underflow.py": r"^violations 0; controls detected \[[1-9]\d*(, [1-9]\d*)*\]$",
    "verify_moments_underflow.py": r"^violations 0; controls detected \[[1-9]\d*(, [1-9]\d*)*\]$",
    "verify_thm2_polar-factor.py": r"^RESULT: 0 violations$",
    "verify_thm2prime_eps-star.py": r"^RESULT: 0 violations$",
    "verify_thm6_projector.py": r"^TOTAL: \d+ checks, 0 violations, controls missed: 0$",
    "verify_thm8_rho.py": r"^RESULT: 0 violations$",
}
REFERENCE = {
    "verify_C-04.py": "exact rationals (fractions.Fraction); mpmath at 50 digits for irrational values",
    "verify_C-07b.py": "exact rationals (fractions.Fraction); mpmath at 60 digits for irrational values",
    "verify_D-02.py": "exact rationals (fractions.Fraction); mpmath at 60 digits for irrational values",
    "verify_D-03.py": "exact rationals (python-flint fmpq, fractions.Fraction)",
    "verify_E-04.py": "exact rationals (fractions.Fraction); mpmath at 50 digits for irrational values",
    "verify_E-05.py": "exact rationals (fractions.Fraction); mpmath at 60 digits for irrational values",
    "verify_E-07.py": "mpmath at 50 digits",
    "verify_c12_labels.py": "exact rationals (fractions.Fraction)",
    "verify_int05_underflow.py": "exact rationals (fractions.Fraction)",
    "verify_modulus-up.py": "exact rationals (fractions.Fraction)",
    "verify_s4_quantum-numbers.py": "exact rationals (fractions.Fraction)",
    "verify_thm1_fp-accounting.py": "exact rationals (fractions.Fraction)",
    "verify_C-03.py": "exact rationals (fractions.Fraction); mpmath at 50 digits",
    "verify_C-07.py": "exact rationals (fractions.Fraction); mpmath at 60 digits",
    "verify_C06.py": "mpmath interval arithmetic at 200 digits",
    "verify_C16.py": "exact integers and rationals (python-flint, fractions.Fraction); mpmath at 60 digits for part D",
    "verify_D-01.py": "exact rationals (fractions.Fraction); mpmath at 60 digits for eigenvalues",
    "verify_E-02.py": "exact rationals (fractions.Fraction); mpmath at 60 digits",
    "verify_E-03.py": "mpmath at 60 digits; exact rationals (fractions.Fraction)",
    "verify_L17.py": "exact rationals (fractions.Fraction); mpmath at 200 digits",
    "verify_P14.py": "exact rationals (fractions.Fraction)",
    "verify_P15.py": "exact rationals (fractions.Fraction); mpmath at 60 and 120 digits for phases and eigenvectors",
    "verify_P16.py": "mpmath interval arithmetic at 200 digits",
    "verify_aklt_kernel.py": "exact integers and rationals (python-flint, fractions.Fraction)",
    "verify_appA_model-shift.py": "exact rationals (fractions.Fraction); mpmath at 60 digits for eigenvalues",
    "verify_cor5_pairing.py": "exact rationals (fractions.Fraction); mpmath at 60 digits for eigenvalues",
    "verify_exact_layer.py": "exact rationals (fractions.Fraction); FLINT characteristic polynomials; mpmath at 60 digits",
    "verify_labels_underflow.py": "exact rationals (fractions.Fraction)",
    "verify_moments_underflow.py": "exact rationals (fractions.Fraction)",
    "verify_thm2_polar-factor.py": "mpmath at 60 digits, 120 for nearly dependent vectors",
    "verify_thm2prime_eps-star.py": "mpmath at 60 digits, 120 for nearly dependent vectors",
    "verify_thm6_projector.py": "mpmath at 60 digits; exact rationals (fractions.Fraction) for the rounding",
    "verify_thm8_rho.py": "mpmath at 60 digits on the exact rational matrix",
}


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read().replace("\r\n", "\n")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def unlabel(text: str) -> str:
    """The text with the status labels of D-12 and D-62 replaced by a mark."""
    return _LABELS.sub("#label", text)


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


def _code_paragraph(text: str) -> str:
    m = re.search(r"(?ms)^Code:.*?(?:\n\s*\n|\Z)", text.replace("\r\n", "\n"))
    return m.group(0) if m else ""


def mapping_text(text: str) -> str:
    """The code mapping of a document: its section 'Where the code implements it', else its 'Code:' paragraph."""
    mapping = ["\n".join(lines) for heading, lines in _sections(text) if _is_mapping(heading)]
    return "\n".join(mapping) if mapping else _code_paragraph(text)


_LINE_REF = [
    (re.compile(r"(\.py|\.md)(:| )\d+(\s*[–-]\s*\d+)?"), r"\1\2#"),
    (re.compile(r"\b(lines?) \d+(\s*[–-]\s*\d+)?((,| and) \d+(\s*[–-]\s*\d+)?)*"), r"\1 #"),
]


def content_text(text: str) -> str:
    """The content of a derivation document in the sense of D-62, normalized as the module docstring says."""
    parts = []
    sections = _sections(text)
    if not any(_is_mapping(heading) for heading, _ in sections):
        parts.append(_code_paragraph(text))
        for paragraph in "\n".join(sections[0][1]).split("\n\n"):
            if paragraph.strip() and not re.match(r"\s*(#|Status:|Derived on|Independent re-derivation|Re-derivation|"
                                                  r"Code:)", paragraph):
                parts.append(_DATES.sub("#date", unlabel(paragraph)))
    for heading, lines in sections:
        if not re.match(r"## [123]\.? ", heading):
            continue
        block = _DATES.sub("#date", unlabel("\n".join(lines)))
        if _is_mapping(heading):
            block = re.sub(r"\d+", "#", block)
        else:
            for pattern, repl in _LINE_REF:
                block = pattern.sub(repl, block)
        parts.append(block)
    return " ".join(" ".join(parts).split())


def content_fingerprint(text: str) -> str:
    return _sha(content_text(text))


# ------------------------------------------------------------------------------------------------ mapped functions
@functools.lru_cache(maxsize=64)
def _parse(source: str) -> ast.Module:
    """The syntax tree of a source text (cached: the fingerprints of a record parse each file once per text)."""
    return ast.parse(source)


def _module_definitions(source: str) -> List[Tuple[str, str]]:
    """(qualified name, kind) for the functions, methods, classes and module-level constants of a module."""
    out = []
    for node in _parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.name, "function"))
        elif isinstance(node, ast.ClassDef):
            out.append((node.name, "class"))
            out += [(node.name + "." + sub.name, "function") for sub in node.body
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        out.append((name.id, "constant"))
    return out


@functools.lru_cache(maxsize=None)
def _definitions(root: str) -> Dict[str, List[Tuple[str, str, str]]]:
    """name -> [(path, qualified name, kind)] for certify_ed; a method is listed under its own name and Class.method,
    a module under its file name ('fp.py') and its path ('certify_ed/fp.py') with the kind 'module'."""
    out: Dict[str, List[Tuple[str, str, str]]] = {}
    for folder, _, files in os.walk(os.path.join(root, "certify_ed")):
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
            for key in (rel, name):
                out.setdefault(key, []).append((rel, "", "module"))
            for qual, kind in _module_definitions(_read(os.path.join(root, rel))):
                out.setdefault(qual, []).append((rel, qual, kind))
                if "." in qual:
                    out.setdefault(qual.split(".")[-1], []).append((rel, qual, kind))
    return out


def _members(root: str, path: str, prefix: str = "") -> List[Tuple[str, str]]:
    return [(path, qual) for qual, kind in _module_definitions(_read(os.path.join(root, path)))
            if kind != "class" and qual.startswith(prefix)]


def _resolve(token: str, root: str) -> List[Tuple[str, str]]:
    defs = _definitions(root)
    if token.endswith(".py"):
        if "/" in token and not token.startswith("certify_ed/"):
            return []
        return [m for path, _, _ in defs.get(token, []) for m in _members(root, path)]
    parts = token.split(".")
    for k in range(len(parts)):
        name, prefix = ".".join(parts[k:]), parts[:k]
        if name in defs and not name.split(".")[-1].startswith("__"):
            found = [d for d in defs[name] if d[2] != "module"]
            if prefix:
                found = [d for d in found if d[0][:-3].replace("/", ".").endswith(".".join(prefix))]
            if found:
                out = []
                for path, qual, kind in found:
                    out += _members(root, path, qual + ".") if kind == "class" else [(path, qual)]
                return out
    return []


def mapped_functions(text: str, root: str = ROOT) -> List[str]:
    """The mapped functions and constants of a document as 'path::qualified name' (see the module docstring)."""
    mapping = mapping_text(text)
    tokens = [re.sub(r"\(.*$", "", t.strip()) for t in re.findall(r"`([^`\n]+)`", mapping)]
    tokens += re.findall(r"(?<![\w/.-])((?:certify_ed/)?[A-Za-z_]\w*\.py)\b", mapping)
    found = set()
    for token in tokens:
        if re.fullmatch(r"[A-Za-z_][\w./]*", token):
            found.update(_resolve(token, root))
    return sorted(f"{path}::{qual}" for path, qual in found)


def definition_source(source: str, qualname: str) -> Optional[str]:
    """The source of a function, method or module-level constant (for a function from its first decorator)."""
    lines = source.split("\n")
    nodes = _parse(source).body
    *outer, name = qualname.split(".")
    for cls in outer:
        nodes = next((n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls), [])
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return "\n".join(lines[start - 1:node.end_lineno])
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and not outer:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(n, ast.Name) and n.id == name for t in targets for n in ast.walk(t)):
                return "\n".join(lines[node.lineno - 1:node.end_lineno])
    return None


def function_fingerprint(source: str, qualname: str) -> Optional[str]:
    text = definition_source(source, qualname)
    return None if text is None else _sha(unlabel(text))


# ------------------------------------------------------------------------------------------------ records
def _git(root: str, *args: str) -> Optional[str]:
    try:
        out = subprocess.run([os.environ.get("GIT", "git"), *args], cwd=root, capture_output=True, text=True,
                             encoding="utf-8", timeout=600)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


@functools.lru_cache(maxsize=None)
def _show(root: str, commit: str, path: str) -> Optional[str]:
    """The text of a file at a commit, None without git, without the commit or without the file (cached: the commits
    named in Status lines are hashes, whose files do not change)."""
    old = _git(root, "show", f"{commit}:{path}")
    return None if old is None else old.replace("\r\n", "\n")


@functools.lru_cache(maxsize=None)
def _has_commit(root: str, commit: str) -> bool:
    return _git(root, "cat-file", "-e", commit + "^{commit}") is not None


def fingerprints(document: str, script: str, root: str = ROOT, text: Optional[str] = None) -> Dict[str, str]:
    """The fingerprints of a record: the script, the content of the document, each mapped function or constant."""
    text = _read(os.path.join(root, document)) if text is None else text
    out = {f"script {script}": _sha(_read(os.path.join(root, script))),
           f"content {document}": content_fingerprint(text)}
    for entry in mapped_functions(text, root):
        path, qual = entry.split("::")
        out[f"function {entry}"] = str(function_fingerprint(_read(os.path.join(root, path)), qual))
    return out


def scrub_paths(output: str, root: str = ROOT) -> str:
    """The output with the local folders replaced: the checkout by '.', any folder of installed packages by
    '<site-packages>', the Python installation by '<python>', the home folder by '~'."""
    output = re.sub(r"(?:[A-Za-z]:)?[\\/][^\s\"':]*?[\\/]site-packages(?=[\\/])", "<site-packages>", output)
    pairs = [(root, "."), (sys.prefix, "<python>"), (sys.base_prefix, "<python>"), (os.path.expanduser("~"), "~")]
    for local, short in pairs:
        for form in {local, local.replace("\\", "/")}:
            if len(form) > 3:
                output = output.replace(form, short)
    return output


def write_record(document: str, command: List[str], root: str = ROOT) -> str:
    """Run the command in a clean checkout of HEAD and write its record into the working tree; returns the record's
    path (relative)."""
    commit = (_git(root, "rev-parse", "HEAD") or "").strip()
    if not commit:
        raise SystemExit("git is needed to name the commit of the record (set GIT to its path)")
    tmp = tempfile.mkdtemp(prefix="run_record_")
    work = os.path.join(tmp, "checkout")
    try:
        if _git(root, "worktree", "add", "--no-checkout", "--detach", work, commit) is None:
            raise SystemExit("git worktree add failed")
        _git(work, "sparse-checkout", "set", "--no-cone", *CHECKOUT)
        _git(work, "checkout", "--detach", commit)
        dirty = _git(work, "status", "--porcelain", "--untracked-files=no")
        script = next(a for a in command if a.endswith(".py"))
        argv = [sys.executable if a == "python" else a for a in command]
        env = dict(os.environ, PYTHONPATH=work)
        t0 = time.time()
        proc = subprocess.run(argv, cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env=env)
        wall = time.time() - t0
        output = scrub_paths(proc.stdout + (("\nstderr:\n" + proc.stderr) if proc.stderr.strip() else ""), work)
        versions = [f"Python {platform.python_version()}"]
        for mod in ("numpy", "scipy", "mpmath", "flint"):
            try:
                versions.append(f"{mod} {__import__(mod).__version__}")
            except (ImportError, AttributeError):
                pass
        header = [FORMAT,
                  f"command: {' '.join(command)}",
                  f"document: {document}",
                  f"date: {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d')}",
                  f"commit: {commit}",
                  f"checkout: clean git worktree of the commit ({', '.join(CHECKOUT)})",
                  f"tracked changes: {'none' if dirty == '' else 'yes'}",
                  f"exit status: {proc.returncode}",
                  f"wall time: {wall:.0f} s",
                  f"environment: {platform.system()}; {'; '.join(versions)}",
                  f"reference arithmetic: {REFERENCE.get(os.path.basename(script), 'not named')}"]
        header += [f"fingerprint {k}: {v}" for k, v in fingerprints(document, script, work).items()]
    finally:
        _git(root, "worktree", "remove", "--force", work)
        shutil.rmtree(tmp, ignore_errors=True)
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


def round_documents(cell: str) -> List[str]:
    """The document names of the 'Documents covered' cell of a round, split on commas and 'and' (a name, not a
    substring of the cell: review round 17c, reviewer B), each without '.md'."""
    names = re.split(r",\s*(?:and\s+)?|\s+and\s+", cell)
    return [n.strip().strip("`")[:-3] if n.strip().strip("`").endswith(".md") else n.strip().strip("`")
            for n in names if n.strip()]


def review_round(root: str, n: str, table: Optional[str] = None) -> Optional[Dict[str, str]]:
    """The row of round n in docs/proofs/REVIEW_ROUNDS.md (or in table): round, branch, head, documents, A, B, C,
    date."""
    table = _read(os.path.join(root, "docs/proofs/REVIEW_ROUNDS.md")) if table is None else table
    for line in table.split("\n"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 8 and cells[0] == n:
            return dict(zip(("round", "branch", "head", "documents", "A", "B", "C", "date"), cells))
    return None


def check_record(document: str, run: str, commit: Optional[str] = None, root: str = ROOT, text: Optional[str] = None,
                 record: Optional[str] = None) -> Tuple[List[str], Dict[str, str]]:
    """Problems of the run record of a document's machine check (leg (1) of D-62) and the fingerprints of the tree:
    the record exists and is one of this tool, for this document, at the commit (if given), from a clean checkout
    without tracked changes, with exit status 0 and a clean result, and its fingerprints equal those of the tree (text
    stands in for the document, record for the record file)."""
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
    if not str(rec.get("checkout", "")).startswith("clean git worktree") or rec.get("tracked changes") != "none":
        problems.append(f"{run} was not made from a clean checkout")
    if rec.get("exit status") != "0":
        problems.append(f"{run} has the exit status {rec.get('exit status')}")
    if rec.get("reference arithmetic", "not named") == "not named":
        problems.append(f"{run} does not name its reference arithmetic")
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


_REST = re.compile(r"([A-Za-z0-9_.-]+)\.md at ([0-9a-f]{7,40})")


# statements cited by label in the content and their derivation documents: a cited label counts like the named file
# (review round 17b); the statements of docs/theory.md without a derivation document are named under 'rests on' as
# '<label> of docs/theory.md'
LABEL_DOCUMENTS = {"Theorem 1": "thm1_fp-accounting", "Theorem 2": "thm2_polar-factor",
                   "Theorem 2′": "thm2prime_eps-star", "Theorem 8": "thm8_rho", "Corollary 5": "cor5_pairing",
                   "Proposition 14": "P14_degeneracy_bracketing", "Proposition 15": "P15_summed_bounds",
                   "Proposition 16": "P16_thermo_intervals", "Proposition 16′": "C06_truncated_thermodynamics",
                   "Lemma 17": "L17_dyadic_exp_ln", "Theorem 6": "thm6_projector", "Proposition 7": "thm6_projector",
                   "Proposition 13": "exact_layer"}
THEORY_ONLY = ()
# a prime is ′ or an apostrophe that no letter follows ("Theorem 2's" cites Theorem 2; review round 17c, reviewer C)
_PRIME = r"(?:′|'(?![A-Za-z]))"
_CITED = re.compile(r"\b(Theorem|Corollar|Proposition|Lemma)(?:s|y|ies)? (\d+" + _PRIME + r"?(?:(?:, and |, | and )\d+"
                    + _PRIME + r"?)*)(?![\d′]|'(?![A-Za-z])|\.\d)")
# documents that the content names only as users of the document (call sites, places that cite it), declared in the
# 'rests on' field as '(X.md, Y.md and Z.md are named in the content as users of this document only)'; the round
# checks the declaration (review round 17b, reviewer A)
_USERS = re.compile(r"\(([^()]*)\bnamed in the content as users of this document only\)")
_OWN = re.compile(r"\*\*(Theorem|Corollary|Proposition|Lemma) (\d+" + _PRIME + "?)")


def _without_user_tables(part: str) -> str:
    """A part of the content without the rows of a table whose last column is headed 'document, place': such a table
    lists the call sites of the document and the documents that use it, not documents it uses (fp_modulus-up)."""
    out, skip = [], False
    for line in part.split("\n"):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not skip and cells and cells[-1].startswith("document, place"):
                skip = True
            if skip:
                continue
        else:
            skip = False
        out.append(line)
    return "\n".join(out)


def _content_parts(text: str) -> str:
    sections = _sections(text)
    parts = [_code_paragraph(text)] if not any(_is_mapping(heading) for heading, _ in sections) else []
    if parts:
        parts += [p for p in "\n".join(sections[0][1]).split("\n\n")
                  if p.strip() and not re.match(r"\s*(#|Status:|Derived on|Independent re-derivation|Re-derivation)", p)]
    parts += ["\n".join(lines) for heading, lines in sections if re.match(r"## [123]\.? ", heading)]
    return _without_user_tables("\n".join(parts))


def cited_labels(text: str) -> List[str]:
    """The statements of LABEL_DOCUMENTS and THEORY_ONLY that the content cites by label and does not state itself."""
    own = {f"{kind} {num.replace(chr(39), '′')}" for kind, num in _OWN.findall(text)}
    found = set()
    for kind, nums in _CITED.findall(_content_parts(text)):
        kind = "Corollary" if kind == "Corollar" else kind
        for num in re.split(r", and |, | and ", nums):
            label = f"{kind} {num.replace(chr(39), '′')}"
            if label not in own and (label in LABEL_DOCUMENTS or label in THEORY_ONLY):
                found.add(label)
    return sorted(found)


def named_documents(text: str, root: str = ROOT, own: str = "") -> List[str]:
    """The derivation documents of docs/proofs named in the content of a document (sections 1 to 3, or for another form
    the Code paragraph and the preamble paragraphs that count as content), by file or by a label of LABEL_DOCUMENTS,
    without the document itself and without the documents of a call-site table (_without_user_tables)."""
    names = set(re.findall(r"(?<![\w-])([A-Za-z0-9][A-Za-z0-9_.-]*)\.md\b", _content_parts(text)))
    names |= {LABEL_DOCUMENTS[label] for label in cited_labels(text) if label in LABEL_DOCUMENTS}
    return sorted(n for n in names if n not in (own, "VERDICTS", "REVIEW_ROUNDS")
                  and os.path.exists(os.path.join(root, "docs/proofs", n + ".md")))


def _content_at(root: str, name: str, commit: str) -> Optional[str]:
    old = _show(root, commit, f"docs/proofs/{name}.md")
    return None if old is None else content_fingerprint(old)


def check_rests_on(document: str, fields: Dict[str, object], text: str, root: str = ROOT,
                   documents: Optional[Dict[str, str]] = None) -> List[str]:
    """The 'rests on' field of a full Status line: every derivation document named in the content (by file or by a
    label of LABEL_DOCUMENTS) either has the status in the tree, is named in the field or is declared there as a user
    only (_USERS); every label of THEORY_ONLY
    cited in the content is named in the field as '<label> of docs/theory.md'; each commit of the field is the evidence
    commit; the content of each named document is the same as at that commit (not checked without git or without the
    commit: a problem). documents stands in for the text of other documents (tests)."""
    doc = os.path.splitext(os.path.basename(document))[0]
    documents = documents or {}
    def read(name):
        return documents.get(name) or _read(os.path.join(root, "docs/proofs", name + ".md"))
    problems = []
    rested = {}
    for name, commit in fields.get("rests_on") or []:
        rested[name] = commit
        if commit != fields["commit"]:
            problems.append(f"'rests on' names {name}.md at {commit}, not at the evidence commit {fields['commit']}")
        if not os.path.exists(os.path.join(root, "docs/proofs", name + ".md")):
            problems.append(f"'rests on' names {name}.md, which is not a document of docs/proofs")
            continue
        then = _content_at(root, name, commit)
        if then is None:
            problems.append(f"the content of {name}.md at {commit} not checked: git is unavailable, the commit is "
                            f"not in the repository or the document did not exist then")
        elif then != content_fingerprint(read(name).replace("\r\n", "\n")):
            problems.append(f"the content of {name}.md, named under 'rests on', changed after {commit}")
    labels = cited_labels(text)
    users = {n for part in _USERS.findall(str(fields.get("rests") or ""))
             for n in re.findall(r"([A-Za-z0-9][A-Za-z0-9_.-]*)\.md\b", part)}
    by_file = set(re.findall(r"(?<![\w-])([A-Za-z0-9][A-Za-z0-9_.-]*)\.md\b", _content_parts(text)))
    for name in named_documents(text, root, doc):
        if name in rested or name in users:
            continue
        other = parse_status(status_paragraph(read(name)) or "")
        if not (other and other["form"] == "final"):
            via = [label for label in labels if LABEL_DOCUMENTS.get(label) == name]
            how = "" if name in by_file or not via else f" (as {', '.join(via)})"
            problems.append(f"{name}.md is named in the content{how} but neither has the status nor is named under "
                            f"'rests on'")
    for label in labels:
        if label in THEORY_ONLY and f"{label} of docs/theory.md" not in str(fields.get("rests") or ""):
            problems.append(f"{label} of docs/theory.md is cited in the content but not named under 'rests on' (it has "
                            f"no derivation document)")
    return problems


def parse_status(status: str) -> Optional[Dict[str, object]]:
    """The fields of a Status line in the form of D-62 ('final') or in the form for legs (1) and (2) ('interim')."""
    for form, pattern in (("final", FINAL), ("interim", INTERIM)):
        m = pattern.match(status)
        if m:
            g = list(m.groups())
            if form == "final":
                date, g = g[0], g[1:]
            commit, run, row, verdict, at, chain, exceptions = g[:7]
            further = [(f, v, c) for f, v, c in _FURTHER.findall(chain or "")]
            out = {"form": form, "line": m.group(0), "commit": commit, "run": run, "row": row, "verdict": verdict,
                   "at": at, "further": further, "exceptions": exceptions}
            if form == "final":
                out.update(date=date, round=g[7], earlier=g[8], part=g[9], rests=g[10], conditions=g[11],
                           rests_on=_REST.findall(g[10] or ""))
            else:
                out.update(missing=g[7])
            return out
    return None


def check_document(document: str, root: str = ROOT, text: Optional[str] = None, record: Optional[str] = None,
                   rounds: Optional[str] = None, documents: Optional[Dict[str, str]] = None) -> Tuple[str, List[str]]:
    """('final' | 'interim' | 'none', problems) for the Status line of a document of docs/proofs; text, record and
    rounds stand in for the document, the run record and docs/proofs/REVIEW_ROUNDS.md (tests)."""
    document = document.replace(os.sep, "/")
    text = _read(os.path.join(root, document)) if text is None else text.replace("\r\n", "\n")
    doc = os.path.splitext(os.path.basename(document))[0]
    flat = " ".join(text.split())
    status = status_paragraph(text) or ""
    fields = parse_status(status)
    allowed = flat.find(fields["line"]) + len("Status: ") if fields and fields["form"] == "final" else -1
    problems = [f"'{PHRASE}' outside the status line of D-62 (character {m.start()})"
                for m in re.finditer(re.escape(PHRASE), flat.lower()) if m.start() != allowed]
    if fields is None:
        return "none", problems
    form = str(fields["form"])
    if fields["row"] != doc:
        problems.append(f"VERDICTS.md row {fields['row']} is not the row of {doc}")
    row = _verdicts_row(root, doc)
    if row is None or len(row) < 4:
        return form, problems + [f"VERDICTS.md has no row {doc}.md"]
    if row[3] != fields["verdict"]:
        problems.append(f"the verdict {fields['verdict']} differs from the verdict {row[3]} of the row")
    independent = os.path.join(root, "docs/proofs/independent", doc + ".md")
    named = " ".join(row) + (_read(independent) if os.path.exists(independent) else "")
    if str(fields["at"]) not in named:
        problems.append(f"neither the row nor the independent document gives the commit {fields['at']}")
    further = list(fields["further"])
    for path, _, at in further:
        if not os.path.exists(os.path.join(root, path)):
            problems.append(f"the further re-derivation {path} does not exist")
        elif at not in " ".join(row) + _read(os.path.join(root, path)):
            problems.append(f"neither the row nor {path} gives the commit {at}")
    # a GAP or ERROR counts only after its resolution is checked by a later re-derivation that agrees (D-62)
    chain = [(str(fields["verdict"]), str(fields["at"]))] + [(v, c) for _, v, c in further]
    for k, (verdict, at) in enumerate(chain):
        if verdict in ("GAP", "ERROR") and not any(v in ("AGREES", "AGREES-WITH-REMARKS") for v, _ in chain[k + 1:]):
            problems.append(f"the {verdict} at {at} is not followed by a further re-derivation that agrees (D-62)")
    found, current = check_record(document, str(fields["run"]), str(fields["commit"]), root, text, record)
    problems += found
    last = further[-1][2] if further else str(fields["at"])
    if current:
        problems += _same_at(root, last, current, "the last re-derivation")
    if form == "final":
        rnd = review_round(root, str(fields["round"]), rounds)
        if rnd is None:
            problems.append(f"round {fields['round']} is not listed in docs/proofs/REVIEW_ROUNDS.md")
        elif not all(rnd[k] == "APPROVE" for k in "ABC"):
            problems.append(f"round {fields['round']} did not end with three APPROVE verdicts")
        elif doc not in round_documents(rnd["documents"]):
            problems.append(f"round {fields['round']} does not list {doc} among the documents it covered")
        elif current:
            problems += _same_at(root, rnd["head"], current, "the approved head")
        if fields["earlier"]:
            earlier = review_round(root, str(fields["earlier"]), rounds)
            if earlier is None or not all(earlier[k] == "APPROVE" for k in "ABC") \
                    or doc not in round_documents(earlier["documents"]):
                problems.append(f"round {fields['earlier']} is not listed with three APPROVE verdicts for {doc}")
        problems += check_rests_on(document, fields, text, root, documents)
    return form, problems


def _same_at(root: str, commit: str, current: Dict[str, str], what: str) -> List[str]:
    """The content and the mapped functions at a commit equal those of the tree; without git or without the commit in
    the repository (a shallow clone) the comparison is reported as not made, which is a problem of the check."""
    if not _has_commit(root, commit):
        return [f"{what} {commit} not checked: git is unavailable or the commit is not in the repository"]
    problems = []
    for key, value in current.items():
        kind, _, target = key.partition(" ")
        if kind == "script":
            continue
        path, _, qual = target.partition("::")
        old = _show(root, commit, path)
        then = None
        if old is not None:
            then = content_fingerprint(old) if kind == "content" else str(function_fingerprint(old, qual))
        if then != value:
            problems.append(f"{target} differs at {what} {commit}")
    return problems


def main(argv: List[str]) -> int:
    if len(argv) >= 4 and argv[0] == "run" and "--" in argv:
        k = argv.index("--")
        rel = write_record(argv[1].replace(os.sep, "/"), argv[k + 1:])
        with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
            rec = parse_record(fh.read())
        problems = result_problems(os.path.basename(rel).rsplit("_", 1)[0] + ".py", str(rec["output"]))
        if rec.get("exit status") != "0":
            problems.insert(0, f"exit status {rec.get('exit status')}")
        print(rel + "".join(f"\n  {p}" for p in problems))
        return 1 if problems else 0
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
