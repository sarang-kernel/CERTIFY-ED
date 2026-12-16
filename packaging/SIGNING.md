# Signed releases

Release assets (the sdist, the wheel, the software bill of materials `certify_ed-X.Y.Z.cdx.json`, the hash file
`PACKAGE_HASHES`, `SHA256SUMS`, and the archived evidence run) are signed with
[sigstore](https://www.sigstore.dev/) using keyless signing: the signature is bound to an OpenID
identity (the release account's e-mail through GitHub or Google) and recorded in the public Rekor
transparency log, so there is no long-lived private key to protect or lose. The Python client is
`sigstore` (`pip install sigstore`).

## Signing (release manager)

```
python packaging/make_sbom.py --dist dist     # dist/certify_ed-X.Y.Z.cdx.json and dist/PACKAGE_HASHES
cd dist
sha256sum certify_ed-X.Y.Z.tar.gz certify_ed-X.Y.Z-py3-none-any.whl certify_ed-X.Y.Z.cdx.json PACKAGE_HASHES > SHA256SUMS
python -m sigstore sign certify_ed-X.Y.Z.tar.gz certify_ed-X.Y.Z-py3-none-any.whl certify_ed-X.Y.Z.cdx.json \
    PACKAGE_HASHES SHA256SUMS
```

`make_sbom.py` runs with the interpreter of the fresh environment the wheel was installed into (release checklist,
step 4), so the bill of materials lists the dependencies as they were installed for the release: a CycloneDX 1.5
document with certify-ed as the root component (one external reference per archive with its SHA-256, and the
content hash of the wheel) and every distribution it requires, with its extras, as components with version,
licence, package URL and scope. `PACKAGE_HASHES` holds the SHA-256 of each archive and the content hash of the wheel
(`content:<wheel>`), the number a certificate made by an install of that wheel records.

`sign` opens a browser for the OIDC flow and writes one `<asset>.sigstore.json` bundle per asset
(certificate, signature and the Rekor entry). Upload the bundles next to the assets on GitHub and Zenodo.
In GitHub Actions the same command signs with the workflow's OIDC token (`id-token: write`), which binds
the signature to the repository and workflow instead of a person; the release workflow is not part of
this version and a release is signed by hand.

## Verifying (anyone)

```
python -m sigstore verify identity \
    --cert-identity sarangvehale2@gmail.com \
    --cert-oidc-issuer https://accounts.google.com \
    certify_ed-X.Y.Z.tar.gz
sha256sum -c SHA256SUMS
```

The release assets are signed by sarangvehale2@gmail.com through Google (since 3.4.0), so their issuer is
`https://accounts.google.com`. The copy of this file in the tag `v3.4.0` names the GitHub issuer
`https://github.com/login/oauth`, which does not match the signatures of 3.4.0; the command above verifies them.

Both the identity and the issuer must match: a valid signature by someone else is a failure. The expected
identity for releases is the maintainer address above (`GOVERNANCE.md`); a change of identity is announced
in the CHANGELOG one release ahead.

## What a signature does and does not say

A signature says the file was produced by the holder of the identity at the time in the Rekor entry and
has not changed since. It does not say the computation behind a certificate was right; that is what
re-running `certify` does (`docs/schema.md`). The two mechanisms are independent: a certificate's
`integrity.body_sha256` protects the certificate body, the release signature protects the code that
wrote it.

## The package hash in certificates (since 3.4.0)

Every certificate records the hash of the code that ran, `environment.package_hash` (`kind`, `value`), written by
`certify_ed/envcapture.py` (roadmap B-09; `docs/schema.md`, section `environment`). Installed from a distribution,
the kind is `archive_sha256`, the SHA-256 of the sdist or wheel, when the installer recorded it (`direct_url.json`,
which pip writes for an install from a file or a URL; `environment.distribution_sha256` holds the same value) and the
installed files match the archive's `RECORD`, and otherwise `content_sha256`: the SHA-256 over the sorted lines
`<path>,sha256=<digest>` of the package files the
installed `RECORD` lists, with each digest taken from the file as it is on disk. Byte code, the entry-point scripts
and the platform's paths are not part of it, so an unmodified install of the released wheel on any platform gives
the number in `PACKAGE_HASHES`, and an install of the sdist gives it too when the build writes the same package files.
A changed installed file changes the content hash and is counted in `environment.capture.package.content_mismatches`;
the kind is then `content_sha256` even when the archive hash is known, because the archive hash comes from
`direct_url.json` and not from the files that ran (`distribution_sha256` and `capture.package.archive_sha256` still
name the archive).
Run from a checkout or an editable install, the kind is `source_hash`, the computational source fingerprint
(`provenance.py`) that the certificates of 3.1 to 3.3 already carried.

To tie a certificate to a release: check the signature of `PACKAGE_HASHES` (above), then compare the certificate's
`environment.package_hash.value` with the archive hash or with the `content:` line. `certify-ed env --check CERT.json`
compares the whole recorded environment (`environment.capture`) with the one it runs in.

`PACKAGE_HASHES` is in the format of `sha256sum`, but its last line names `content:<wheel>`, which is not a file, so
check the two parts separately. The archive lines, in the folder that holds the archives:

```
grep -v ' content:' PACKAGE_HASHES | sha256sum -c
```

The content line, against a wheel file or an installed package:

```
python -c "import sys; from certify_ed.envcapture import content_sha256_of_wheel as c; print(c(sys.argv[1])['content_sha256'])" certify_ed-X.Y.Z-py3-none-any.whl
certify-ed env --record | python -c "import json, sys; print(json.load(sys.stdin)['package']['content_sha256'])"
grep ' content:' PACKAGE_HASHES
```

The first prints the content hash of the wheel, the second that of the package installed in the running environment;
both must equal the hash on the `content:` line.
