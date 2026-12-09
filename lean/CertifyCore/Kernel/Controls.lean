import CertifyCore.Kernel.Defs
/-
Negative controls of the two tests that 3.4.0 added to the kernel checks (`CertifyCore/Kernel/Defs.lean`): exact
symmetry of the stored matrix (item (0), `symmetricOK`) and a vector of the matrix's length that is nonzero (the last
two tests of `pairOK`). Each control is a 2 x 2 certificate that the checks of 3.3.1.dev0 accept (`pairOK33`,
`checkLowest33` below are those checks, copied unchanged) and that `checkLowest` rejects; `cecheck` rejects the first
two (H5.symmetric, E2). The third, a nonzero vector with one entry, fails only the length test. All evaluations are by
the Lean kernel (`decide +kernel`).
-/
namespace CertifyCore.K.Controls

open CertifyCore.K

/-- `pairOK` as of 3.3.1.dev0 (without the length and nonzero tests). -/
def pairOK33 (c : Cert) (p : Pair) : Bool :=
  let r2 := dotL (p.r c) (p.r c)
  let x2 := dotL p.x p.x
  decide (0 ≤ p.rb) && decide (r2 ≤ p.rb * p.rb) && decide (0 ≤ p.ex) && decide (r2 ≤ p.ex * p.ex * x2) &&
  decide (p.ex ≤ p.rad) && decide (p.rad + c.shift ≤ p.radArr) && decide (p.ex + c.shift ≤ p.exArr)

/-- `checkLowest` as of 3.3.1.dev0 (with `pairOK33` and without the symmetry test). -/
def checkLowest33 (c : Cert) : Bool :=
  let k := c.pairs.length
  let ups := c.pairs.map (fun p => p.mu + p.radArr)
  c.pairs.all (pairOK33 c) && c.groups.all (groupOK c) && disjoint c &&
  decide (maxL (c.pairs.map (·.radArr)) 0 ≤ c.target) &&
  ups.all (fun u => decide (u < c.bound)) && decide (c.bound + c.shift ≤ c.sigma) &&
  ups.all (fun u => decide (c.gap ≤ c.bound - u)) &&
  (negAtSigma c == some k)

/-- The upper triangular matrix [[0, 1], [0, 4]] (not symmetric) with the claimed pair (0, e_1), whose residual is 0:
one eigenvalue below sigma = 2 by the sign changes of the minors -2, -4 of A - 2 I. -/
def asymmetric : Cert :=
  { A := [[(0, 0), (1, 1)], [(1, 4)]], pairs := [⟨0, [1, 0], 0, 0, 0, 0, 0, 0⟩], groups := [[0]], shift := 0,
    target := 1, sigma := 2, bound := 1, gap := 1 / 2, scale := 0 }

/-- The diagonal matrix diag(0, 4) with the claimed pair (0, 0): a zero vector, whose residual and norm are both 0. -/
def zeroVector : Cert :=
  { A := [[(0, 0)], [(1, 4)]], pairs := [⟨0, [0, 0], 0, 0, 0, 0, 0, 0⟩], groups := [[0]], shift := 0,
    target := 1, sigma := 2, bound := 1, gap := 1 / 2, scale := 0 }

theorem asymmetric_accepted_by_33 : checkLowest33 asymmetric = true := by decide +kernel

theorem asymmetric_not_symmetric : symmetricOK asymmetric.A = false := by decide +kernel

theorem asymmetric_rejected : checkLowest asymmetric = false := by decide +kernel

theorem zeroVector_accepted_by_33 : checkLowest33 zeroVector = true := by decide +kernel

theorem zeroVector_pair_rejected : zeroVector.pairs.all (pairOK zeroVector) = false := by decide +kernel

theorem zeroVector_rejected : checkLowest zeroVector = false := by decide +kernel

/-- Positive control: with a nonzero vector the same diagonal certificate is accepted. -/
def unitVector : Cert := { zeroVector with pairs := [⟨0, [1, 0], 0, 0, 0, 0, 0, 0⟩] }

theorem unitVector_accepted : checkLowest unitVector = true := by decide +kernel

/-- The same diagonal certificate with the claimed vector [1], one entry for a matrix of order 2: its residual is
formed over the shorter list and is 0, and its squared norm is 1, so only the length test of `pairOK` refuses it. -/
def shortVector : Cert := { zeroVector with pairs := [⟨0, [1], 0, 0, 0, 0, 0, 0⟩] }

theorem shortVector_accepted_by_33 : checkLowest33 shortVector = true := by decide +kernel

theorem shortVector_pair_rejected : shortVector.pairs.all (pairOK shortVector) = false := by decide +kernel

theorem shortVector_rejected : checkLowest shortVector = false := by decide +kernel

end CertifyCore.K.Controls
