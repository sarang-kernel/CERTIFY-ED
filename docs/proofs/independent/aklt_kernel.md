# aklt_kernel: independent re-derivation

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. For this document section 2 was seen before the statement had been derived, so this is a check of every step and not a blind derivation.

Derived: ker P_e = multiples of omega_e, irreducible and pairwise not associated, unique factorization, K' and N. Agrees. Tested: a 4-cycle with z = (3, 4, 2, 3): kernel = VBS range, dimension 12. Loops, multiple edges and deg > z are refused.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

The first reading found that the machine check stopped at its double-edge control, which the graph constructor had come to refuse; the control now builds the graph past the constructor.
