# StructureFactorCertify

Package used to produce numerical results and plots for the project "Convergent hierarchy of bounds for the structure factor of spin systems".

We acknowledge the use of generative AI (Anthropic Claude Opus 5.5) for building the package from unpolished code and notes. While most functionalities were working in our test environment before giving it to the AI, the optimizations found by the agent (the `symmetries.jl` part) allowed for considerable speed-up for the plot generation. 

## Package layout

This repository follows a standard Julia package structure:

- `Project.toml` — package metadata and test targets
- `src/` — package source code
  - `pauli.jl` — `PauliMonomial`, `PauliPolynomial`
  - `interactions.jl` — interactions, lattices, Hamiltonians. Chains: TFIM, XY, Heisenberg; square lattice: TFIM, Heisenberg, J₁-J₂ Heisenberg. A square-lattice model is defined by the terms attached to one site (`site_terms`), from which follow its Hamiltonian on a window, its energy per site (`energy_density`) and its interaction graph (`bond_offsets`), whose connected sets give the `"contiguous"` basis
  - `symmetries.jl` — detection of time reversal and global Z₂ symmetries
  - `moment_map.jl` — moment variables ρ(Q), created lazily, and symmetry-blocked PSD constraints
  - `relaxation.jl` — `Relaxation` parameters, KMS conditions, construction of the SDP. The moment basis is `basis = Full(d)` (all Pauli strings of degree ≤ d), `Contiguous(d)` (strings within d consecutive sites, or on connected sets of ≤ d sites in 2D), or a union such as `[Full(2), Contiguous(3)]`; `Relaxation(; L, d, basis = "full")` is the same as `basis = Full(d)`, and `basis_size(system, L, basis)` gives the size of the moment matrix before solving
  - `string_operators.jl` — string operators of arXiv:2606.06584 (`Relaxation(...; string_op = true)`), which exclude domain walls in 1D symmetry-broken phases
  - `reduced_density_matrix.jl` — PSD reduced density matrices on the placements of shapes of sites (`Relaxation(...; rdm_shape)`): k-site segments or k×k squares (`k`), rectangles (`(w, h)`), named shapes of `RDM_SHAPES` (`:plus`), and combinations (`[2, :plus]`)
  - `problems/` — `GS_Energy_Problem`, `GS_Observable_Problem`, `StructureFactor_Problem`
- `examples/` — runnable example scripts (own environment, with the solvers and Plots)
  - `chains_1d_plots.jl` — certified bounds vs exact thermodynamic-limit values, for the 1D TFIM (`:TFIM`, field g, Fejér test function at p₀ = 0) and the XY chain (`:XY`, anisotropy γ, p₀ = 1/2): exact correlators ⟨Z₀Z_x⟩ (free fermions) and figures, `table_theoretical`, SDP bounds `table_numerical`, joint plot `plot_bounds_vs_theory`, and `figure_correlator_vs_g`
- `notebooks/` — `structure_factor_figures.ipynb`: all the figures with some context (structure factor, Fejér test functions, exact overlaps, certified bounds with and without string operators, structure-factor sweep), drawn from the latest tables of `plots/` without solving any SDP; `square_lattice_tests.ipynb`: square-lattice models in the thermodynamic limit (certified bounds on the energy per site and on correlators against known values, symmetry checks, bounds at several levels of the relaxation with and without the 2×2 reduced density matrix, and a sweep of the transverse field of the TFIM). The bounds at several levels and the sweep are stored in `plots/table_square_levels_<date>.csv` and `plots/table_square_TFIM_X_<date>.csv`, and the figures are drawn from the latest table of each kind
- `plots/` — generated figures (`.png`) and data tables (`table_*.csv`)
- `test/` — unit tests (require a Mosek license)

## Quick start

```julia
using StructureFactorCertify
using Dualization, Mosek, MosekTools

system = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5))
prob   = StructureFactor_Problem(system, tf_single_correlator(1))   # bounds on ⟨Z₀Z₁⟩
relax  = Relaxation(L = 5, basis = Full(2), kms = CommutatorKMS())  # or AnticommutatorKMS(); basis = [Full(2), Contiguous(3)], ...

(lo, hi), model = compute_bounds(prob, relax; optimizer = Dualization.dual_optimizer(Mosek.Optimizer))
```

To run the examples, from the repository root:

```bash
julia --project=examples -e "using Pkg; Pkg.instantiate()"
julia --project=examples examples/structure_factor.jl
```

To produce the plots and tables for one model (here XY), in `julia --project=examples` from the repository root:

```julia
include("examples/chains_1d_plots.jl")
table_theoretical(:XY); figure_panels(:XY)
table_numerical(:XY; verbose = true)
plot_bounds_vs_theory(:XY)
```

