/-
Copyright (c) 2026 The Tau Ceti contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The Tau Ceti contributors
-/
module

public import TauCeti.Analysis.PDE.Parabolic.Existence
import TauCeti.Analysis.Calculus.ContinuousMap.FixedPoint
import TauCeti.Analysis.Normed.Module.Ball.Retraction
import TauCeti.Analysis.ODE.Gronwall.Integrable
import TauCeti.Analysis.PDE.Parabolic.EnergyEstimate.Basic
import TauCeti.MeasureTheory.Function.LocallyIntegrable
import TauCeti.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Semilinear parabolic equations

Let `ι : V →L[ℝ] H` be a continuous linear map with dense range from a separable real Banach space
`V` into a real Hilbert space `H`, inducing `H → V*` (`ContinuousLinearMap.gelfandDual`). This file
solves the abstract semilinear parabolic problem

`u' + A(t) u = f + N(ι u)`, `u(a) = u₀`

on a bounded time interval `(a, b)`, for every `u₀ ∈ H` and `f ∈ L²(a, b; V*)`. The operators
`A(t) : V →L[ℝ] V*` are bounded and satisfy Gårding's inequality
`α ‖v‖² - β ‖ι v‖² ≤ A(t) v v` with `α > 0`, as in the linear theory. The nonlinearity `N : H → V*`
is of lower order, in the sense that it is defined on `H`. Its values may be as singular as those of
`A(t)`, so it may contain derivatives of `u`.

* If `N` is Lipschitz, then there is a weak solution on the whole interval
  (`TauCeti.exists_hasWeakLineDerivOn_gelfandDual_of_lipschitzWith`). Neither the interval nor the
  Lipschitz constant has to be small.
* If `N` is only locally Lipschitz, then weak solutions are still unique
  (`TauCeti.HasWeakLineDerivOn.eqOn_and_ae_eq_of_gelfandDual_of_locallyLipschitz`). In general they
  may blow up in finite time. If `N` is Lipschitz on bounded sets and **dissipative**, which means
  that `N(ι v) v ≤ 0` for every `v ∈ V`, then they exist on the whole interval
  (`TauCeti.exists_hasWeakLineDerivOn_gelfandDual_of_apply_nonpos`).

The main example of a dissipative nonlinearity is the advection term of an incompressible fluid
whose advecting velocity has been smoothed. There `N(h)` is the divergence of `-(h ⊗ R h)` for a
smoothing operator `R` that maps into divergence-free fields. It is quadratic in `h`, so it is
Lipschitz on bounded sets but not Lipschitz. Integration by parts gives `N(ι v) v = 0`.
With Leray's mollification as `R`, this is his regularization of the Navier–Stokes equations.

## Main declarations

* `TauCeti.exists_hasWeakLineDerivOn_gelfandDual_of_lipschitzWith`: **existence** for a Lipschitz
  nonlinearity.
* `TauCeti.HasWeakLineDerivOn.eqOn_and_ae_eq_of_gelfandDual_of_locallyLipschitz`: **uniqueness**
  for a locally Lipschitz nonlinearity.
* `TauCeti.exists_hasWeakLineDerivOn_gelfandDual_of_apply_nonpos`: **existence** for a dissipative
  nonlinearity that is Lipschitz on bounded sets.

## The argument

For a path `y ∈ C([a, b]; H)`, let `Φ y ∈ C([a, b]; H)` be the solution of the linear equation with
the right-hand side `f + N(y)`. The energy estimate for the difference of two solutions
(`TauCeti.HasWeakLineDerivOn.norm_sub_sq_le_of_gelfandDual`) bounds
`‖Φ y t - Φ z t‖²` by a multiple of `∫ₐᵗ ‖y - z‖²`, so `Φ` has a fixed point
(`ContinuousMap.existsUnique_isFixedPt_of_dist_pow_le_integral`), which is a solution. The same
estimate and Grönwall's inequality give uniqueness.

For a dissipative `N`, let `M > 0` be larger than the energy bound, and compose `N` with the radial
retraction onto the ball of radius `M`. This makes `N` Lipschitz, so there is a solution. The
retraction multiplies `ι v` by a scalar `c > 0`, and `N(ι (c v)) v = c⁻¹ N(ι (c v)) (c v) ≤ 0`, so
the truncated nonlinearity is still dissipative. Hence the solution obeys the energy bound, which
needs the equation only tested with the solution and so ignores a dissipative term
(`TauCeti.HasWeakLineDerivOn.norm_sq_add_mul_integral_le_of_gelfandDual`), and never leaves the
ball, where the truncation has no effect.

## References

* L. C. Evans, *Partial Differential Equations*, 2nd ed., §9.2.1 (reaction–diffusion systems with a
  Lipschitz nonlinearity, by Banach's fixed point theorem).
* R. Temam, *Navier–Stokes Equations: Theory and Numerical Analysis*, AMS Chelsea, 2001, Chapter III
  (evolution equations in a Gelfand triple, and the Navier–Stokes nonlinearity).
-/

public section

open MeasureTheory Filter Set Metric Real
open scoped NNReal

namespace TauCeti

section Energy

variable {V H : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [CompleteSpace V]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H] {ι : V →L[ℝ] H} {A : ℝ → V →L[ℝ] StrongDual ℝ V}
  {a b α β : ℝ}

/-- **Difference estimate for semilinear parabolic equations.** Let `u₁` and `u₂` be weak
solutions of `u' + A(t) u = f + N yᵢ` on `(a, b)` with continuous representatives `w₁` and `w₂`
agreeing at `a`, where `N : H → V*` is `K`-Lipschitz on a set containing the values of `y₁` and
`y₂` on `[a, b]`. Then `‖w₁ t - w₂ t‖² ≤ exp (2 β (b - a)) α⁻¹ K² ∫ₐᵗ ‖y₁ - y₂‖²` for every
`t ∈ [a, b]`. -/
private theorem norm_sub_sq_le_of_lipschitzOn {u₁ u₂ : ℝ → V}
    {u₁' u₂' : ℝ → StrongDual ℝ V} {w₁ w₂ : ℝ → H} {N : H → StrongDual ℝ V} {y₁ y₂ : ℝ → H}
    (h₁ : HasWeakLineDerivOn volume ⟨Ioo a b, isOpen_Ioo⟩ (fun t ↦ ι.gelfandDual (ι (u₁ t))) u₁' 1)
    (h₂ : HasWeakLineDerivOn volume ⟨Ioo a b, isOpen_Ioo⟩ (fun t ↦ ι.gelfandDual (ι (u₂ t))) u₂' 1)
    (hu₁ : MemLp u₁ 2 (volume.restrict (Ioo a b))) (hu₁' : MemLp u₁' 2 (volume.restrict (Ioo a b)))
    (hu₂ : MemLp u₂ 2 (volume.restrict (Ioo a b))) (hu₂' : MemLp u₂' 2 (volume.restrict (Ioo a b)))
    (hα : 0 < α) (hβ : 0 ≤ β)
    (hA : ∀ᵐ t ∂volume.restrict (Ioo a b), ∀ v, α * ‖v‖ ^ 2 - β * ‖ι v‖ ^ 2 ≤ A t v v)
    {f : ℝ → StrongDual ℝ V}
    (heq₁ : ∀ᵐ t ∂volume.restrict (Ioo a b), u₁' t + A t (u₁ t) = f t + N (y₁ t))
    (heq₂ : ∀ᵐ t ∂volume.restrict (Ioo a b), u₂' t + A t (u₂ t) = f t + N (y₂ t))
    (hw₁ : ContinuousOn w₁ (Icc a b)) (hae₁ : (fun t ↦ ι (u₁ t)) =ᵐ[volume.restrict (Ioo a b)] w₁)
    (hw₂ : ContinuousOn w₂ (Icc a b)) (hae₂ : (fun t ↦ ι (u₂ t)) =ᵐ[volume.restrict (Ioo a b)] w₂)
    (h₀ : w₁ a = w₂ a) {K : ℝ≥0} {S : Set H} (hN : LipschitzOnWith K N S)
    (hy₁ : ContinuousOn y₁ (Icc a b)) (hy₂ : ContinuousOn y₂ (Icc a b))
    (hmaps₁ : MapsTo y₁ (Icc a b) S) (hmaps₂ : MapsTo y₂ (Icc a b) S) :
    ∀ t ∈ Icc a b, ‖w₁ t - w₂ t‖ ^ 2 ≤
      exp (2 * β * (b - a)) * α⁻¹ * K ^ 2 * ∫ s in a..t, ‖y₁ s - y₂ s‖ ^ 2 := by
  intro t ht
  have hsub : Icc a t ⊆ Icc a b := Icc_subset_Icc_right ht.2
  have hNw : ContinuousOn (fun s ↦ N (y₁ s) - N (y₂ s)) (Icc a b) :=
    (hN.continuousOn.comp hy₁ hmaps₁).sub (hN.continuousOn.comp hy₂ hmaps₂)
  have hdiff : ContinuousOn (fun s ↦ ‖y₁ s - y₂ s‖ ^ 2) (Icc a b) := (hy₁.sub hy₂).norm.pow 2
  have hf : MemLp ((fun s ↦ f s + N (y₁ s)) - (fun s ↦ f s + N (y₂ s))) 2
      (volume.restrict (Ioo a b)) := by
    simpa only [Pi.sub_def, add_sub_add_left_eq_sub] using
      ContinuousOn.memLp_restrict_of_subset_isCompact hNw isCompact_Icc measurableSet_Ioo
        Ioo_subset_Icc_self 2
  have hle := h₁.norm_sub_sq_le_of_gelfandDual h₂ hu₁ hu₁' hu₂ hu₂'
    (f₁ := fun s ↦ f s + N (y₁ s)) (f₂ := fun s ↦ f s + N (y₂ s)) hf hα hβ hA heq₁ heq₂ hw₁
    hae₁ hw₂ hae₂ h₀ ht
  refine hle.trans ?_
  simp only [add_sub_add_left_eq_sub]
  set C := exp (2 * β * (b - a)) * α⁻¹
  rw [mul_assoc C]
  gcongr
  exact hN.integral_norm_sub_sq_le ht.1 (hmaps₁.mono_left hsub) (hmaps₂.mono_left hsub)
    (((hNw.norm.pow 2).mono hsub).intervalIntegrable_of_Icc ht.1)
    ((hdiff.mono hsub).intervalIntegrable_of_Icc ht.1)

/-- **Uniqueness for semilinear parabolic equations.** Let `A(t)` satisfy Gårding's inequality, and
let `N : H → V*` be locally Lipschitz. If `u₁` and `u₂` are weak solutions of
`u' + A(t) u = f + N(ι u)` on `(a, b)` whose continuous representatives agree at `a`, then these
agree on `[a, b]`, and `u₁ = u₂` almost everywhere on `(a, b)`. -/
theorem HasWeakLineDerivOn.eqOn_and_ae_eq_of_gelfandDual_of_locallyLipschitz
    {N : H → StrongDual ℝ V} (hN : LocallyLipschitz N)
    {u₁ u₂ : ℝ → V} {u₁' u₂' f : ℝ → StrongDual ℝ V} {w₁ w₂ : ℝ → H}
    (h₁ : HasWeakLineDerivOn volume ⟨Ioo a b, isOpen_Ioo⟩ (fun t ↦ ι.gelfandDual (ι (u₁ t))) u₁' 1)
    (h₂ : HasWeakLineDerivOn volume ⟨Ioo a b, isOpen_Ioo⟩ (fun t ↦ ι.gelfandDual (ι (u₂ t))) u₂' 1)
    (hu₁ : MemLp u₁ 2 (volume.restrict (Ioo a b))) (hu₁' : MemLp u₁' 2 (volume.restrict (Ioo a b)))
    (hu₂ : MemLp u₂ 2 (volume.restrict (Ioo a b))) (hu₂' : MemLp u₂' 2 (volume.restrict (Ioo a b)))
    (hα : 0 < α) (hβ : 0 ≤ β)
    (hA : ∀ᵐ t ∂volume.restrict (Ioo a b), ∀ v, α * ‖v‖ ^ 2 - β * ‖ι v‖ ^ 2 ≤ A t v v)
    (heq₁ : ∀ᵐ t ∂volume.restrict (Ioo a b), u₁' t + A t (u₁ t) = f t + N (w₁ t))
    (heq₂ : ∀ᵐ t ∂volume.restrict (Ioo a b), u₂' t + A t (u₂ t) = f t + N (w₂ t))
    (hw₁ : ContinuousOn w₁ (Icc a b)) (hae₁ : (fun t ↦ ι (u₁ t)) =ᵐ[volume.restrict (Ioo a b)] w₁)
    (hw₂ : ContinuousOn w₂ (Icc a b)) (hae₂ : (fun t ↦ ι (u₂ t)) =ᵐ[volume.restrict (Ioo a b)] w₂)
    (h₀ : w₁ a = w₂ a) :
    EqOn w₁ w₂ (Icc a b) ∧ u₁ =ᵐ[volume.restrict (Ioo a b)] u₂ := by
  -- On the compact set of values of both solutions, `N` is Lipschitz.
  obtain ⟨K, hK⟩ := (hN.locallyLipschitzOn (s := w₁ '' Icc a b ∪ w₂ '' Icc a b))
    |>.exists_lipschitzOnWith_of_compact
      ((isCompact_Icc.image_of_continuousOn hw₁).union (isCompact_Icc.image_of_continuousOn hw₂))
  have hle := norm_sub_sq_le_of_lipschitzOn (y₁ := w₁) (y₂ := w₂) h₁ h₂ hu₁ hu₁' hu₂ hu₂' hα hβ
    hA heq₁ heq₂ hw₁ hae₁ hw₂ hae₂ h₀ hK hw₁ hw₂ (fun t ht ↦ .inl (mem_image_of_mem _ ht))
    (fun t ht ↦ .inr (mem_image_of_mem _ ht))
  have hK0 : 0 ≤ exp (2 * β * (b - a)) * α⁻¹ * (K : ℝ) ^ 2 := by positivity
  -- A nonnegative function on `[a, b]` bounded by a multiple of its integral vanishes there.
  have heq : EqOn w₁ w₂ (Icc a b) := fun t ht ↦ by
    have h := le_mul_exp_of_le_add_mul_integral (φ := fun s ↦ ‖w₁ s - w₂ s‖ ^ 2) (c := 0)
      ((hw₁.sub hw₂).norm.pow 2).integrableOn_Icc hK0
      (ae_restrict_of_forall_mem measurableSet_Icc fun s hs ↦ by simpa using hle s hs) ht
      (by simpa using hle t ht)
    have h0 : ‖w₁ t - w₂ t‖ ^ 2 = 0 := le_antisymm (by simpa using h) (by positivity)
    simpa [sub_eq_zero] using h0
  refine ⟨heq, h₁.ae_eq_of_gelfandDual h₂ hu₁ hu₁' hu₂ hu₂' hα hβ hA heq₁ ?_ hw₁ hae₁ hw₂ hae₂ h₀⟩
  filter_upwards [heq₂, ae_restrict_mem measurableSet_Ioo] with t e₂ ht
  rw [e₂, heq (Ioo_subset_Icc_self ht)]

end Energy

section Existence

variable {V H : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [CompleteSpace V]
  [TopologicalSpace.SeparableSpace V] [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [CompleteSpace H] {ι : V →L[ℝ] H} {A : ℝ → V →L[ℝ] StrongDual ℝ V} {f : ℝ → StrongDual ℝ V}
  {N : H → StrongDual ℝ V} {a b α β Λ : ℝ}

/-- **Existence for semilinear parabolic equations with a Lipschitz nonlinearity.** Let `A(t)` be
bounded and satisfy Gårding's inequality, let `f ∈ L²(a, b; V*)`, and let `N : H → V*` be Lipschitz.
For every `u₀ ∈ H` there is `u ∈ L²(a, b; V)` with weak derivative
`f + N(w) - A(t) u ∈ L²(a, b; V*)`, where `w` is the continuous representative of `ι u` and
`w a = u₀`. Neither the interval nor the Lipschitz constant has to be small. -/
theorem exists_hasWeakLineDerivOn_gelfandDual_of_lipschitzWith (hι : DenseRange ι) (hab : a ≤ b)
    (hA : ∀ u v, AEStronglyMeasurable (fun t ↦ A t u v) (volume.restrict (Ioo a b)))
    (hA_bound : ∀ᵐ t ∂volume.restrict (Ioo a b), ‖A t‖ ≤ Λ) (hα : 0 < α)
    (hA_garding : ∀ᵐ t ∂volume.restrict (Ioo a b), ∀ v, α * ‖v‖ ^ 2 - β * ‖ι v‖ ^ 2 ≤ A t v v)
    (hf : MemLp f 2 (volume.restrict (Ioo a b))) {K : ℝ≥0} (hN : LipschitzWith K N) (u₀ : H) :
    ∃ u : ℝ → V, ∃ w : ℝ → H, MemLp u 2 (volume.restrict (Ioo a b)) ∧
      MemLp (fun t ↦ f t + N (w t) - A t (u t)) 2 (volume.restrict (Ioo a b)) ∧
      HasWeakLineDerivOn volume ⟨Ioo a b, isOpen_Ioo⟩ (fun t ↦ ι.gelfandDual (ι (u t)))
        (fun t ↦ f t + N (w t) - A t (u t)) 1 ∧
      ContinuousOn w (Icc a b) ∧ (fun t ↦ ι (u t)) =ᵐ[volume.restrict (Ioo a b)] w ∧
      w a = u₀ := by
  have hA' := ae_garding_mono hA_garding (le_max_left β 0)
  have hcont (y : C(Icc a b, H)) : Continuous (IccExtend hab y) := y.continuous.Icc_extend'
  have hmem (y : C(Icc a b, H)) :
      MemLp (fun t ↦ f t + N (IccExtend hab y t)) 2 (volume.restrict (Ioo a b)) :=
    hf.add (ContinuousOn.memLp_restrict_of_subset_isCompact
      (hN.continuous.comp (hcont y)).continuousOn isCompact_Icc measurableSet_Ioo
      Ioo_subset_Icc_self 2)
  -- `Φ y` is the continuous representative of the solution with the right-hand side `f + N(y)`.
  choose U W hU hU' hd hW hae hW₀ using fun y ↦
    exists_hasWeakLineDerivOn_gelfandDual hι hab hA hA_bound hα hA_garding (hmem y) u₀
  let Φ : C(Icc a b, H) → C(Icc a b, H) := fun y ↦ ⟨(Icc a b).domRestrict (W y), (hW y).domRestrict⟩
  obtain ⟨y, hy, -⟩ := ContinuousMap.existsUnique_isFixedPt_of_dist_pow_le_integral (Φ := Φ) hab
    (K := exp (2 * max β 0 * (b - a)) * α⁻¹ * K ^ 2) two_ne_zero fun y z t ↦ by
      simp only [dist_eq_norm]
      exact norm_sub_sq_le_of_lipschitzOn (y₁ := IccExtend hab y) (y₂ := IccExtend hab z)
        (hd y) (hd z) (hU y) (hU' y) (hU z) (hU' z) hα (le_max_right β 0) hA'
        (.of_forall fun _ ↦ sub_add_cancel _ _) (.of_forall fun _ ↦ sub_add_cancel _ _)
        (hW y) (hae y) (hW z) (hae z) ((hW₀ y).trans (hW₀ z).symm) hN.lipschitzOnWith
        (hcont y).continuousOn (hcont z).continuousOn (mapsTo_univ _ _) (mapsTo_univ _ _)
        (t : ℝ) t.property
  have hyW {t : ℝ} (ht : t ∈ Icc a b) : W y t = IccExtend hab y t := by
    rw [IccExtend_of_mem hab _ ht]
    exact congrArg (fun z : C(Icc a b, H) ↦ z ⟨t, ht⟩) hy.eq
  refine ⟨U y, IccExtend hab y, hU y, hU' y, hd y, (hcont y).continuousOn, ?_, ?_⟩
  · filter_upwards [hae y, ae_restrict_mem measurableSet_Ioo] with t ht htI
    rw [ht, hyW (Ioo_subset_Icc_self htI)]
  · rw [← hyW (left_mem_Icc.2 hab), hW₀]

omit [CompleteSpace V] [TopologicalSpace.SeparableSpace V] [InnerProductSpace ℝ H]
  [CompleteSpace H] in
/-- **A trajectory obeying the energy estimate stays in a ball.** Let `w` and `u` satisfy
`‖w t‖² + α ∫ₐᵗ ‖u‖² ≤ exp (2 β (t - a)) (‖w a‖² + α⁻¹ ∫ₐᵗ ‖f‖²)` for all `t ∈ [a, b]`, with
`β ≥ 0`. If the right-hand side at `b` is at most `B`, then `‖w t‖ ≤ √B + 1` for all
`t ∈ [a, b]`. -/
private theorem norm_le_sqrt_add_one_of_energy_le {f : ℝ → StrongDual ℝ V} {u : ℝ → V}
    {w : ℝ → H} (hα : 0 < α) (hβ : 0 ≤ β)
    (hf : MemLp f 2 (volume.restrict (Ioo a b)))
    (h : ∀ t ∈ Icc a b, ‖w t‖ ^ 2 + α * ∫ s in a..t, ‖u s‖ ^ 2 ≤
      exp (2 * β * (t - a)) * (‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..t, ‖f s‖ ^ 2))
    {B : ℝ} (hB : exp (2 * β * (b - a)) * (‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..b, ‖f s‖ ^ 2) ≤ B)
    {t : ℝ} (ht : t ∈ Icc a b) : ‖w t‖ ≤ √B + 1 := by
  have hab' : a ≤ b := ht.1.trans ht.2
  have hIt : ∫ s in a..t, ‖f s‖ ^ 2 ≤ ∫ s in a..b, ‖f s‖ ^ 2 :=
    intervalIntegral.integral_mono_interval le_rfl ht.1 ht.2 (.of_forall fun _ ↦ by positivity)
      (IntegrableOn.intervalIntegrable_of_mem_Icc
        ((memLp_two_iff_integrable_sq_norm hf.aestronglyMeasurable).1 hf)
        (left_mem_Icc.2 hab') (right_mem_Icc.2 hab'))
  have hinner : ‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..t, ‖f s‖ ^ 2 ≤
      ‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..b, ‖f s‖ ^ 2 := by
    linarith [mul_le_mul_of_nonneg_left hIt (inv_nonneg.2 hα.le)]
  have hinner0 : 0 ≤ ‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..b, ‖f s‖ ^ 2 :=
    add_nonneg (sq_nonneg _) (mul_nonneg (inv_nonneg.2 hα.le)
      (intervalIntegral.integral_nonneg hab' fun _ _ ↦ by positivity))
  have hexp : exp (2 * β * (t - a)) ≤ exp (2 * β * (b - a)) :=
    exp_le_exp.2 (mul_le_mul_of_nonneg_left (by linarith [ht.2]) (by linarith [hβ]))
  have hpow : ‖w t‖ ^ 2 ≤ B := by
    calc ‖w t‖ ^ 2
        ≤ exp (2 * β * (t - a)) * (‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..t, ‖f s‖ ^ 2) :=
          (le_add_of_nonneg_right (mul_nonneg hα.le
            (intervalIntegral.integral_nonneg ht.1 fun _ _ ↦ by positivity))).trans (h t ht)
      _ ≤ exp (2 * β * (b - a)) * (‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..b, ‖f s‖ ^ 2) :=
          (mul_le_mul_of_nonneg_left hinner (exp_pos _).le).trans
            (mul_le_mul_of_nonneg_right hexp hinner0)
      _ ≤ B := hB
  exact (le_sqrt_of_sq_le hpow).trans (le_add_of_nonneg_right one_pos.le)

/-- **Existence for semilinear parabolic equations with a dissipative nonlinearity.** Let `A(t)` be
bounded and satisfy Gårding's inequality, and let `f ∈ L²(a, b; V*)`. Let `N : H → V*` be Lipschitz
on every ball about the origin, with `N(ι v) v ≤ 0` for every `v ∈ V`. For every `u₀ ∈ H` there is
`u ∈ L²(a, b; V)` with weak derivative `f + N(w) - A(t) u ∈ L²(a, b; V*)`, where `w` is the
continuous representative of `ι u` and `w a = u₀`. Neither the data nor the interval has to be
small, although `N` may grow arbitrarily fast. The solution is unique by
`TauCeti.HasWeakLineDerivOn.eqOn_and_ae_eq_of_gelfandDual_of_locallyLipschitz`, since `N` is
locally Lipschitz. -/
theorem exists_hasWeakLineDerivOn_gelfandDual_of_apply_nonpos (hι : DenseRange ι) (hab : a ≤ b)
    (hA : ∀ u v, AEStronglyMeasurable (fun t ↦ A t u v) (volume.restrict (Ioo a b)))
    (hA_bound : ∀ᵐ t ∂volume.restrict (Ioo a b), ‖A t‖ ≤ Λ) (hα : 0 < α)
    (hA_garding : ∀ᵐ t ∂volume.restrict (Ioo a b), ∀ v, α * ‖v‖ ^ 2 - β * ‖ι v‖ ^ 2 ≤ A t v v)
    (hf : MemLp f 2 (volume.restrict (Ioo a b)))
    (hN : ∀ r, ∃ K : ℝ≥0, LipschitzOnWith K N (closedBall 0 r)) (hN' : ∀ v, N (ι v) v ≤ 0)
    (u₀ : H) :
    ∃ u : ℝ → V, ∃ w : ℝ → H, MemLp u 2 (volume.restrict (Ioo a b)) ∧
      MemLp (fun t ↦ f t + N (w t) - A t (u t)) 2 (volume.restrict (Ioo a b)) ∧
      HasWeakLineDerivOn volume ⟨Ioo a b, isOpen_Ioo⟩ (fun t ↦ ι.gelfandDual (ι (u t)))
        (fun t ↦ f t + N (w t) - A t (u t)) 1 ∧
      ContinuousOn w (Icc a b) ∧ (fun t ↦ ι (u t)) =ᵐ[volume.restrict (Ioo a b)] w ∧
      w a = u₀ := by
  have hA' := ae_garding_mono hA_garding (le_max_left β 0)
  -- Truncate `N` outside the ball of radius `M > 0`, where `M` is larger than the energy bound.
  set B := exp (2 * max β 0 * (b - a)) * (‖u₀‖ ^ 2 + α⁻¹ * ∫ s in a..b, ‖f s‖ ^ 2)
  set M := √B + 1
  have hM : 0 < M := by positivity
  obtain ⟨K, hK⟩ := hN M
  have hNM : LipschitzWith (K * 2) (N ∘ radialRetraction M) :=
    lipschitzOnWith_univ.1 <| hK.comp (lipschitzWith_radialRetraction hM.le).lipschitzOnWith
      fun x _ ↦ radialRetraction_mem_closedBall hM.le x
  obtain ⟨u, w, hu, hu', hd, hw, hae, hw₀⟩ :=
    exists_hasWeakLineDerivOn_gelfandDual_of_lipschitzWith hι hab hA hA_bound hα hA' hf hNM u₀
  -- The truncated nonlinearity is still dissipative, so `w` stays in the ball.
  have hdiss (v : V) : N (radialRetraction M (ι v)) v ≤ 0 := by
    rcases le_or_gt ‖ι v‖ M with hv | hv
    · rw [radialRetraction_of_norm_le hv]
      exact hN' v
    have hc : 0 < min 1 (M / ‖ι v‖) := lt_min one_pos (div_pos hM (hM.trans hv))
    have h := hN' (min 1 (M / ‖ι v‖) • v)
    rw [map_smul, map_smul, smul_eq_mul, ← radialRetraction_def] at h
    exact nonpos_of_mul_nonpos_right h hc
  have hbound : ∀ t ∈ Icc a b, radialRetraction M (w t) = w t := by
    intro t ht
    have h : ∀ t ∈ Icc a b, ‖w t‖ ^ 2 + α * ∫ s in a..t, ‖u s‖ ^ 2 ≤
        exp (2 * max β 0 * (t - a)) * (‖w a‖ ^ 2 + α⁻¹ * ∫ s in a..t, ‖f s‖ ^ 2) :=
      fun t ht ↦
        hd.norm_sq_add_mul_integral_le_of_gelfandDual hu hu' hf hα (le_max_right β 0) hA' (by
          filter_upwards [hae] with s hs
          have := hdiss (u s)
          simp only [Function.comp_apply, ← hs, sub_apply, add_apply]
          linarith) hw hae ht
    exact radialRetraction_of_norm_le (norm_le_sqrt_add_one_of_energy_le hα (le_max_right β 0) hf h
      (B := B) (by simp only [hw₀, B]; exact le_rfl) ht)
  have hcongr : (fun t ↦ f t + (N ∘ radialRetraction M) (w t) - A t (u t))
      =ᵐ[volume.restrict (Ioo a b)] fun t ↦ f t + N (w t) - A t (u t) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with t ht
    rw [Function.comp_apply, hbound t (Ioo_subset_Icc_self ht)]
  exact ⟨u, w, hu, hu'.ae_eq hcongr, hd.congr_ae_deriv hcongr, hw, hae, hw₀⟩

end Existence

end TauCeti
