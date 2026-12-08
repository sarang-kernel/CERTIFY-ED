# RFC 0002: environment capture and package hash in the certificate

Status: proposed (short form; for the lead maintainer's decision, `GOVERNANCE.md`). Schema version: shipped as a
field addition of certificate schema 2.2, the version prepared for the non-finite claims; the change itself adds
only optional fields and no enumeration value of the closed vocabularies, so on its own it needs no version bump
(table of `docs/SCHEMA_RFC_PROCESS.md`, first row) and can be merged before or after the 2.2 change.

## 1. Summary

The `environment` block of a certificate gains three optional fields: `capture`, a deterministic record
`certify-ed/environment/1.0` of the environment the certification ran in; `package_hash`, the hash of the code that
ran; and `capture_error`, the reason when the capture failed. The reserved field `distribution_sha256` is now
written: the SHA-256 of the sdist or wheel the package was installed from, when the installer recorded it.

## 2. Motivation

Roadmap items H-06 (deterministic environment capture in every certificate and a `certify-ed env --check` command)
and B-09 (the certificate records the package hash). The comparison of the 3.3.0 evidence run with the 3.2.3 run
had 33 MISMATCH leaves: 32 name the mechanism of the process memory cap (job object against RLIMIT_AS) and one is a
count of tracked files (`docs/results/RESULT_evidence_run_3.3.0.md`), found by reading the records. The environment
block of 3.3 names the library versions but not the CPU, the memory-cap mechanism, the thread settings or how the
package was installed, so a reader cannot tell whether a second environment could give other numbers.
No row of `docs/SCOPE_MATRIX.md` changes: no statement, status or reason code is added.

## 3. Specification

The JSON Schema fragments are `$defs/environment` (fields `capture`, `package_hash`, `capture_error`, and the new
description of `distribution_sha256`) and `$defs/environment_capture` in `certify_ed/schema.py`, rendered into
`schema/certificate-2.1.schema.json`. `docs/schema.md` (section `environment`) lists every key of the record.
`package_hash.kind` is one of `archive_sha256`, `content_sha256`, `source_hash` or null; `package.installed_as` one
of `checkout`, `editable`, `distribution`, `unknown`. These two enumerations belong to the new optional fields; the
closed vocabularies of the format (statement ids, statuses, reason codes, claim kinds) are unchanged. The writer is
`certificate_v2.environment_record`, which calls `envcapture.capture_environment` and `envcapture.package_hash`.

## 4. Mathematics

None. The record states facts about the environment; no statement, bound or status depends on it, and
`certify_ed/envcapture.py` is listed in `provenance.NON_COMPUTATIONAL`.

## 5. Compatibility

A 2.1 reader ignores the new fields (unknown fields are allowed). A certificate written by 3.1 to 3.3 has no
`capture` and `distribution_sha256` null; it validates against the new schema as before, and
`certify-ed env --check` compares the fields of its environment block that map to the record (Python, NumPy,
SciPy, python-flint, the FLINT library, certify-ed, the machine and the source hash) and says so. The body hash of a
new certificate covers the new fields; the canonicalization is unchanged.

## 6. Alternatives considered

Putting the record in `evidence` was not chosen: the environment concerns every statement, and the environment block
already exists for it. A separate sidecar file was not chosen: a certificate copied without it would lose the record.
Writing the hash of the installed `RECORD` file was rejected (it lists byte code and paths of entry points that
differ between platforms); the content hash covers the package files only and is computed from their bytes, so a
changed installed file shows.

## 7. Reference implementation

Branch `feat/wave8-small`: `certify_ed/envcapture.py`, `certify_ed/certificate_v2.py`, `certify_ed/schema.py` and
the rendered schema file, `docs/schema.md`, the command `certify-ed env --check` (`certify_ed/cli.py`), and
`tests/test_envcapture.py`, which validates a certificate with the new fields against the schema and has negative
controls for a wrong `package_hash.kind`, a wrong record schema id, a wrong `memory_cap.platform_mechanism` and a
record without its `package` key. The conformance references need no change: the fields are optional for
third-party writers.
