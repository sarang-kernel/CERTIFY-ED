# RFC 0001: certificate schema 2.2 (non-finite claim numbers, two enclosure methods, a reason code, a bundle field)

| field | value |
|---|---|
| status | proposed (opened 3 December 2026; reference implementation on branch `feat/schema-2.2`) |
| form | short (new enumeration values and newly accepted values of existing fields; nothing is removed or renamed) |
| version effect | certificate 2.1 to 2.2; producer bundle 1.0 unchanged (a new optional field); scope 1.0 unchanged |
| decision | announced in the 3.4.0 release notes; comment period of two weeks from the release date; decision for 3.5.0 (the lead maintainer, `GOVERNANCE.md`, 8 December 2026) |

The process asks for at least two weeks of comments after the RFC is announced. On 8 December 2026 the lead
maintainer decided that 3.4.0 ships on certificate schema 2.1: this RFC is announced in the release notes of 3.4.0,
its comment period of two weeks runs from the release date, and it is decided for 3.5.0. Until then the five values
below are a known issue of 3.4.0 (`docs/limitations.md`: such a certificate is read with
`Certificate.load(path, validate_schema=False)`), the false reasons of S4, S7 and S8 for a claim with eigenvectors
and a non-finite value are corrected in 3.4.0 with the existing code `NOT_APPLICABLE`, and the producer-bundle field
of this RFC ships with 3.4.0, since a new optional bundle field needs no RFC. This document is on `fix/records-3.4`
as a document only; the code it describes is on `feat/schema-2.2`.

## Summary

Schema 2.2 accepts five things that the writer of 3.3.1.dev0 already writes and that the 2.1 file rejects, and adds
one reason code and one producer-bundle field. First, the items of `claim.eigenvalues` and the field
`claim.accuracy_target` may be the strings `"nan"`, `"inf"` and `"-inf"` (the form in which `certificate_v2._jsonable`
writes every non-finite number, called number* in `docs/schema.md`). Second, `subject.operator.norm_upper_bound` may be
null (a black-box operator gives no bound). Third, the enumeration of `enclosures[].method` gains `existence-only` and
`estimate`. Fourth, the reason code `NONFINITE_CLAIM` is added to `scope.REASON_CODES`. Fifth, `meta.json` of a
producer bundle gains the optional field `dropped_imaginary_parts`, which `write_bundle` writes when it drops finite
nonzero imaginary parts of the claimed values.

## Motivation

`docs/project/failures/05_open_items.md` (section "Non-finite claimed values in certificates") lists three open items.
For a claim with eigenvectors and a non-finite claimed value, S4 and S8 said `NEEDS_EIGENVECTORS` ("the claim has
eigenvalues only"), which is false of such a claim, and S3 was INCONCLUSIVE without a code. A certificate whose claim
holds a non-finite value, or one with an enclosure of method `existence-only` (claimed vectors scaled by about 1e-170
or 1e155), did not load under the default schema validation; such files were read with
`Certificate.load(path, validate_schema=False)`. And `write_bundle` dropped finite imaginary parts without a record,
while every other entry point that drops them records them (`tests/test_dropped_parts_records.py`).

Ten certificates written at 8a60887 for this RFC (`tests/fixtures/certificates_2_1/`, made by `make_fixtures.py` in
that folder) show the extent: four of the ten do not load under the default validation of 3.3.1.dev0. Two hold a
non-finite claimed value (`claim/eigenvalues/1: 'nan' is not of type 'number'`, and the same for `"inf"`), one an
`existence-only` enclosure, and one, a claim on a `scipy.sparse.linalg.LinearOperator`, both an `estimate` enclosure and
a null `norm_upper_bound`. A fifth case was found while writing the tests: a claim with `accuracy_target=inf`, which
the `Claim` docstring documents as "no target", is written with `"accuracy_target": "inf"`, which 2.1 rejects. The rows
of `docs/SCOPE_MATRIX.md` that change are the reason-code table (one new row, `NONFINITE_CLAIM`).

## Specification

The certificate schema 2.2 (`schema/certificate-2.2.schema.json`, rendered from
`certify_ed.schema._certificate_schema(2)`) differs from 2.1 (`_certificate_schema(1)`, the file
`schema/certificate-2.1.schema.json`, unchanged byte for byte) in these fragments.

```json
"schema": {"enum": ["certify-ed/certificate/2.1", "certify-ed/certificate/2.2"]}
"claim": {"properties": {
  "eigenvalues": {"type": "array", "items": {"$ref": "#/$defs/number_or_special"}},
  "accuracy_target": {"oneOf": [{"$ref": "#/$defs/number_or_special"}, {"type": "null"}]}}}
"subject": {"properties": {"operator": {"properties": {
  "norm_upper_bound": {"oneOf": [{"$ref": "#/$defs/number_or_special"}, {"type": "null"}]}}}}}
"enclosure": {"properties": {
  "method": {"enum": ["single", "cluster", "residual interval", "existence-only", "estimate"]}}}
"reason_code": {"enum": [..., "NONFINITE_CLAIM", ...]}
```

`number_or_special` is the existing definition: a JSON number or one of the strings `"nan"`, `"inf"`, `"-inf"`.

| value | meaning | written by |
|---|---|---|
| `existence-only` | a group of overlapping Theorem 1 intervals for which no cluster bound was formed: each member keeps its own Theorem 1 radius, and the members are not matched to distinct eigenvalues | `enclosure.cluster_groups` (as in 3.3) |
| `estimate` | residuals of an operator whose rounding is not bounded (a black-box operator): estimates, no enclosure | `enclosure.cluster_groups` (as in 3.3) |
| `NONFINITE_CLAIM` | "a claimed value (its real or imaginary part) or an entry of a claimed eigenvector is NaN or infinite: no enclosure is formed, and no statement that rests on the claimed pairs is checked (3.4.0; schema 2.2)" (the `REASON_CODES` entry) | `certify`: S2, S3 and S6 INCONCLUSIVE; S4, S8 and, for a `lowest` or `all` claim, S7 NOT_CHECKED; `corroborate` (S5 evidence) |

An eigenvalue-only claim with a non-finite value keeps `NEEDS_EIGENVECTORS` in S4 and S8, which is true of it, and S2
of such a claim carries `NONFINITE_CLAIM` as an INCONCLUSIVE claim with vectors does. A claim with vectors whose S4 the
user narrowed (`Options(eigenspaces="none")`) gets `NARROWED_BY_USER` also when its values are not finite (before:
`NEEDS_EIGENVECTORS`).

The producer-bundle field (`schema/producer-bundle-1.0.schema.json`, `$id` unchanged):

```json
"dropped_imaginary_parts": {"type": "object", "required": ["count", "max_abs"],
  "properties": {"count": {"type": "integer", "minimum": 1}, "max_abs": {"type": "number", "exclusiveMinimum": 0}}}
```

`write_bundle` writes it when the eigenvalues it is given are complex with finite nonzero imaginary parts (the bundle
holds the real parts, as before). `read_bundle` refuses a malformed field with a `FormatError` and passes the record to
the new field `Claim.dropped_imaginary_parts`; `certify` writes it into `claim.dropped_imaginary_parts` of the
certificate, with `source` "declared by the producer (Claim.dropped_imaginary_parts)", and adds the line on the dropped
parts to `not_verified`, as for complex values given to `certify` directly. A record computed from complex values given
to `certify` takes precedence over a declared one.

## Mathematics

No statement and no status is added, and no bound changes. The new reason code labels statements that are not
CERTIFIED (INCONCLUSIVE or NOT_CHECKED), so no theorem is needed and no UNVERIFIED entry is added (D-12). The enclosure
methods name records that 3.3 already wrote; `existence-only` intervals rest on Theorem 1 only, as `docs/schema.md`
and `docs/theory.md` describe.

## Compatibility

Every body that is valid under 2.1 is valid under 2.2: 2.2 only adds values, and its `schema` field accepts the 2.1
string. `Certificate.load` therefore validates bodies of both versions under 2.2, and a 2.1 file that holds one of the
five values, written by 3.3, now loads with its default validation; its hashes are checked as before, and it keeps
its schema string. A 2.1 validator rejects 2.2 bodies (the `schema` constant), which is the intended signal to
upgrade; a writer that targets 2.1 validates against the 2.1 file and does not use what 2.2 adds. No migration
is needed. `tests/test_records_3_4.py` of the reference implementation loads the ten stored 2.1 certificates,
checks their hashes and their scope, and checks that the six that conform to the 2.1 file still do and that the 2.1
file refuses the other four for exactly the values listed above; it also pins the SHA-256 of the 2.1 file. On 3.4.0
that pin is a structural check instead: the 2.1 file keeps every key and value of the 3.3.0 file and may only gain
optional fields and definitions.

Two readers outside the package are affected. `cecheck` (`lean/CertifyCore/Check.lean`) already treats `single` and
`existence-only` groups alike and `cluster` groups with their bound, so nothing changes there. The C verifier
(`verifier/src/cev.c`) prints an INFO line for a schema string other than 2.1 and checks the rest as before; adding
2.2 to its known strings is left to its maintainer.

Three related files are not versioned by this RFC. The scope block stays `certify-ed/scope/1.0`: its structure is
unchanged, and `docs/schema.md` ties a new reason code to the minor version of the certificate. The statement-record
schema (`schema/statement-record-1.0.schema.json`) takes its reason-code list from `REASON_CODES`, so its rendered file
gains `NONFINITE_CLAIM`; no record writes it. The producer bundle stays 1.0, as the table of
`docs/SCHEMA_RFC_PROCESS.md` asks for a new optional field.

A record of earlier practice: seven reason codes (`MISSING_DEPENDENCY`, `UNDERFLOW_RISK`, `FP_GUARD_RANGE`,
`ILL_CONDITIONED_EIGENVECTORS`, `NONFINITE_BOUND`, `UNRESOLVED_VECTOR_NORM`, `DECLARED_ESTIMATE`) were added in 3.2 and
3.3 while the certificate stayed at 2.1, and the 2.1 file was re-rendered each time
(`git log -- schema/certificate-2.1.schema.json`). This RFC does not undo that; from 2.2 on, the 2.1 file gains no
enumeration value, constraint or required field (optional fields remain possible), which a test checks.

## Alternatives considered

"Put it in `evidence`" does not apply: the claimed values, the enclosure method and the reason code are not evidence
fields, and reason codes are a closed enumeration. Writing a non-finite claimed value as JSON null was rejected: null
does not say which non-finite value it was, and every other number of the body already uses the strings. Refusing to
write such a certificate was rejected: the INCONCLUSIVE statements are the information a reader needs. A major
version (3.0) was considered, because the item type of `claim.eigenvalues` widens; it was rejected because no valid
body becomes invalid and no field changes meaning, the widening being to the number* form that the other number
fields already have. Validating a 2.1 body against the 2.1 file only was rejected, because the files this RFC is meant
to make readable would still be refused. A scope schema 1.1 and a producer-bundle schema 1.1 were rejected for the
reasons in the previous section.

## Reference implementation

Branch `feat/schema-2.2` (from 8a60887; head 7803a25, the state of `fix/records-3.4` before the decision of
8 December 2026; its version marks say 3.4.0 and become 3.5.0 when it is merged, and its test that pins the 2.1 file
byte for byte becomes the structural check of 3.4.0, since 3.4.0 adds optional fields to that file):
`certify_ed/scope.py`
(`NONFINITE_CLAIM`), `certify_ed/certify.py` (the
statements, `Claim.dropped_imaginary_parts`, the claim record), `certify_ed/corroborate.py`, `certify_ed/diagnostics.py`
(next action), `certify_ed/certificate_v2.py` (`CERT_SCHEMA` 2.2, `READABLE_CERT_SCHEMAS`), `certify_ed/schema.py`
(both certificate schemas from one definition, the bundle field), `certify_ed/io/bundle.py`; the rendered files
(`python -m certify_ed.schema --write schema`, checked by `--check schema`); `docs/schema.md`, `docs/SCOPE_MATRIX.md`,
`docs/producer_bundle.md`, `docs/presets.md`, `docs/faq_inconclusive.md`; the reference bundle
`conformance/reference/complex-values/` (written by `conformance/make_reference_bundles.py`); the stored 2.1
certificates `tests/fixtures/certificates_2_1/`; and the tests `tests/test_records_3_4.py`, with the negative controls
of every new value (`test_negative_controls_of_the_new_values`: `NONFINITE_CLAIMS`, `NON_FINITE_CLAIM`, `"NaN"`,
`"Infinity"`, null, `existence_only`, schema 2.3, an accuracy target `"none"`), and the adjusted
`tests/test_schema_conformance.py` and `tests/test_dropped_parts_records.py`.
