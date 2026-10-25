# Linewidth-Limited Resolvability of the Boundary Doublet in a Finite Su-Schrieffer-Heeger Chain with Sublattice Loss

**Author:** Hitesh Kumar Singh · [ORCID: 0009-0008-1583-4848](https://orcid.org/0009-0008-1583-4848)  
*Department of Physics, Kurukshetra University, Kurukshetra, Haryana, India*

---

## Abstract

In a finite Su-Schrieffer-Heeger (SSH) chain with loss on one sublattice, the hybridized boundary modes form an exact two-level block with an exceptional point at γ = 2δ₀, where δ₀ is the finite-size half-splitting. This block, the symmetry σ<sub>s</sub> H σ<sub>s</sub> = −H′ and zero-mode recovery, and the general distinction between an exceptional point and a resolved spectral doublet are known. We ask when a boundary probe of linewidth η resolves the doublet. The standard two-mode line shape gives two peaks if and only if (γ + η)³ < δ₀²(2γ + 3η), as confirmed at all 15,444 full-chain points tested. The peaks merge below the exceptional point, at γ = √2 δ₀ without broadening and at lower loss with broadening, so peak counting does not locate the exceptional point. Loss can change the number of peaks only if η < √3 δ₀(N), which bounds the chain length. The summed doublet residue stays constant.

**Keywords:** non-Hermitian photonics; Su-Schrieffer-Heeger model; exceptional point; local density of states; topological edge states

---

## Core Objectives

- Determine when a local boundary probe of finite linewidth η resolves the hybridized SSH edge doublet, whose splitting δ₀ is exponentially small.
- Keep three levels distinct: resolving the lossless doublet, observing loss-induced changes in the number of peaks, and identifying the exceptional point itself from data. This work addresses the first two, not the third.
- State the exact two-peak condition for the SSH edge two-level block and test it against the full finite chain.
- Use the exponential decay of δ₀ to convert the two-peak condition into a bound on chain length, and evaluate it for a microwave resonator platform.
- Clarify the eigenvalue-picture interpretation: the exceptional point changes each pole residue but not their sum, and the loss-induced decrease in the edge-to-bulk LDOS ratio comes from bulk broadening for the parameters studied.

## Scientific Significance

In a finite SSH chain with loss on one sublattice, the hybridized boundary modes form an exact two-level block with a boundary exceptional point at γ = 2δ₀. The symmetry σ<sub>s</sub> H σ<sub>s</sub> = −H′, zero-mode recovery, and the general distinction between an exceptional point and a resolved spectral doublet are known.

This work addresses a narrower and experimentally relevant question: when does a boundary probe of finite linewidth η resolve the exponentially small edge doublet? The paper derives and tests the two-peak condition for the exact SSH edge block, shows that the peaks merge before the exceptional point, and uses the exponential smallness of δ₀ to bound the chain length over which loss can change the number of boundary peaks. It also separates peak counting from exceptional-point identification and clarifies that the summed doublet residue stays constant across the exceptional point.

## Methodological Approach

- **Tight-binding model:** A finite SSH chain with intra-cell hopping t₁ = 0.8, inter-cell hopping t₂ = 1.2, and loss γ on every B site. The shifted Hamiltonian H̃ = H + iγ/2 satisfies the chiral relation used throughout.
- **Exact two-level reduction:** Each Hermitian pair ±ε becomes a two-level block with an exceptional point at γ = 2ε. The edge block is treated exactly in the left/right boundary-mode basis.
- **Boundary LDOS:** The doublet contribution to the boundary-site Green function and local density of states (LDOS) is derived with probe linewidth η as a uniform Lorentzian broadening. The curvature at ω = 0 gives the two-peak condition.
- **Full-chain test:** The full boundary LDOS, including bulk poles, is computed using the exact continued fraction of the tridiagonal resolvent. Peak counts are classified on a grid of 13 chain lengths, 36 loss values, and 33 linewidth values, totaling 15,444 points.
- **Disorder and platform checks:** Bond and on-site disorder are tested with seeded ensembles. A microwave resonator estimate uses reported couplings and assumed linewidths, while a two-dimensional (2D) TM finite-difference rod-chain calculation provides a qualitative full-wave example.

## Contributions

1. **Exact two-peak condition.** The SSH boundary LDOS two-level block has two resolved peaks if and only if

   (γ + η)³ < δ₀²(2γ + 3η).

2. **Full-chain validation.** The condition is confirmed at all 15,444 tested grid points, with identical peak counts on finer frequency grids and with a 1% central-dip criterion.

3. **Chain-length bound.** The resolution condition gives a chain-length bound through

   η < √3 δ₀(N),

   with the approximate maximum chain length

   N<sub>max</sub> ≈ ξ ln[√3 (t₂² − t₁²)/(t₂ η)],

   where

   ξ = 1/ln(t₂/t₁).

4. **Exceptional-point versus resolved-doublet physics.** The peaks merge below the exceptional point, peak counting does not locate the exceptional point, and the summed doublet residue remains constant.

5. **Positioning relative to prior work.** The standard two-mode line shape and the general distinction between spectral splitting and the exceptional point are known. The contribution here is the SSH-edge form of the two-peak condition, its full-chain test, its chain-length consequence, and the associated residue and edge-to-bulk LDOS interpretation.

## Key Findings

- The two-level block gives two resolved peaks if and only if (γ + η)³ < δ₀²(2γ + 3η).

- At γ = 0, the condition reduces to η < √3 δ₀, the Sparrow limit for two equal Lorentzians. At η = 0, it reduces to γ < √2 δ₀, and broadening lowers the merging loss further.

- The peaks merge before the exceptional point, and the edge LDOS is smooth through γ = 2δ₀. Therefore, the number of peaks does not locate the exceptional point.

- The full-chain LDOS agrees with the two-level condition at all 15,444 tested points. Of 4,011 zero-contrast two-peak points, 126 have a central dip below 1%. With a 1% dip criterion, the full chain and the two-level line shape give the same count of 3,885 two-peak points.

- Loss can change the number of boundary peaks only if the Hermitian doublet is already resolved: η < √3 δ₀(N). This condition bounds the chain length over which loss can change the peak count.

- **The summed doublet residue stays constant.** For N = 10, W₁₀ = 0.557032. At γ = 30δ₀, the protected pole carries 0.5577, while the lossy pole carries −6 × 10⁻⁴, with their sum fixed.

- **Edge-to-bulk LDOS ratio.** For N = 20 and η = 0.05, the gap-integrated edge-to-bulk LDOS ratio falls from 68.5 to 11.2 as γ increases from 0 to 0.3. The edge numerator rises by a factor of 1.035, while the bulk denominator grows by a factor of 6.30, accounting for 102% of ln[ℓ(0)/ℓ(0.3)].

- **Microwave resonator estimate.** With reported couplings and assumed half-widths of 0.1–3 MHz, the doublet is resolvable only in chains of at most three to six unit cells, and only if resonance scatter is small.

- **Two-dimensional full-wave example.** In the 2D rod-chain calculation, the gap-averaged edge-to-bulk ratio is 7.9 in the topological geometry and 0.69 in the trivial control. Sublattice loss with Im ε = 0.5, 1, 2 lowers the ratio to 3.9, 2.6, 1.6, respectively. This example is qualitative and does not test the two-peak condition or the chain-length bound.

## Scope and Limitations

The results rest on a nearest-neighbor tight-binding model with uniform loss and reciprocal couplings. The two-peak criterion neglects on-site detuning, and the full-wave rod-chain calculation is qualitative and does not resolve the doublet. The platform estimate is conditional on assumed linewidths and is not a demonstrated experimental limit.

Reflection probing adds a self-energy on the probed site, and next-nearest-neighbor couplings break the chiral relation; both effects are neglected. The full-chain test covers the stated numerical grid and is not a proof for all parameters or perturbations.

## Roles

Hitesh Kumar Singh is the sole author. Hitesh Kumar Singh conceived the study, derived the exact edge-block reduction and the two-peak condition, implemented the numerical and full-wave calculations, carried out the validation and data analysis, and wrote the manuscript.
