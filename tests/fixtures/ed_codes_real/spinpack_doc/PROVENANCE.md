# SPINPACK result lines from the SPINPACK documentation

These two files are not output of a run made for certify-ed. They are the result lines that the SPINPACK author
printed in the examples of the SPINPACK documentation, copied character for character (HTML tags removed,
entities decoded) from the files of the SPINPACK 2.58a source archive (spinpack-2.58a.tgz, 1276586 bytes,
downloaded from https://hpc.ovgu.de/spinpack/spinpack-2.58a.tgz on 3 December 2026):

| file here | sha256 of the file here (bytes) | source file in the archive | sha256 of the source file | model |
|---|---|---|---|---|
| example_lc5_results.txt | e8c79db0fdfe7c3238c9063b5aa05cfc747282ce9b65e21f16b1e7b16cd80b66 (499) | spinpack/doc/example_lc5.html, block after "results:" up to the line before "#! attention" | 98eac58f51ccae682641003673abe22389e7a785b30265ee03ce516d12341605 | spin 1/2 Heisenberg chain, N = 5, periodic, J = 1 (`./m_1d 5`), all eigenvalues (`a4`) of the sectors nud=0,5, nud=1,4, nud=2,3 |
| example_lc2_results.txt | e72e1485c7fb59af561426a94e8a680dc4621fb7cc3b22e2dd82593923b4ee3a (142) | spinpack/doc/example_lc2-3.html, the two lines after "results:" | 6be640daa80c03d33c7ba755bd76b15cdbc6b22dada335e2def4a4e3e2e5fa97 | two sites from `./m_1d 2` (the bond appears twice), sectors nud=1,1 and nud=0,2 |

The extraction, which reproduces the two files from the source files: Python's `re.sub(r"<[^>]+>", "", text)` and
then `html.unescape`, and of the result the text after the first line `results:` up to the line before `#! attention`
(example_lc5) or the two lines after it (example_lc2-3), with LF line ends and the trailing blanks of the source.

`tests/test_io_ed_codes_real.py` reads them with `layout="output"` of `certify_ed.io.spinpack` and checks the
eigenvalues of the N = 5 sectors against the matrix that certify-ed builds for the same chain. What this shows
is that the reader parses the result lines in the form the documentation shows them; whether a current `spin`
binary prints exactly these lines was not checked, since no SPINPACK build was available (the build on the
Linux host stopped at the compiler step on 3 December 2026).
