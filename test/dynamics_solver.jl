# Small SDPs of the two-time relaxation. Included from runtests.jl, which defines SFC and OPTIMIZER; alone:
#   julia --project -e 'using Test, StructureFactorCertify, JuMP, Dualization, Mosek, MosekTools;
#       const SFC = StructureFactorCertify; const OPTIMIZER = Dualization.dual_optimizer(Mosek.Optimizer);
#       include("test/dynamics_solver.jl")'

@testset "Two-time correlator" begin

    L = 4
    static = Relaxation(L = L, d = 2, basis = "contiguous", use_translation = true)
    trelax = TimeRelaxation(; static, kt = 1, d_time = 2)
    ZZ = from_monomial(PauliMonomial(L, [0, 3, 3, 0]))       # the placement of x = 1 in the window
    @test SFC.correlator_sites(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5)), L, 1) == (2, 3)
    @test_throws ErrorException SFC.correlator_sites(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5)), L, 3)

    # τ = 0: with d_time ≤ d, every solution of the static relaxation extends to the time relaxation (all the
    # times equal), and (C4) gives f(x, 0) = ρ(Z₀Zₓ): the bounds are the static ones, and Im f = 0
    @testset "τ = 0 gives the static bounds" begin
        system = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5))
        (re, im_), _ = compute_bounds(TwoTimeCorrelator_Problem(system, 1, 0.0), trelax; optimizer = OPTIMIZER, verbose = false)
        (lo, hi), _ = compute_bounds(GS_Observable_Problem(system, ZZ), static; optimizer = OPTIMIZER, verbose = false)
        @test re[1] ≈ lo atol = 1e-6
        @test re[2] ≈ hi atol = 1e-6
        @test abs(im_[1]) < 1e-6 && abs(im_[2]) < 1e-6
    end

    # g = 0: [H, Z] = 0, so Z(τ) = Z and (C4) gives f(x, τ) = ρ(Z₀Zₓ) at every τ: Re f within the static
    # bounds, Im f = 0
    @testset "Commuting dynamics (TFIM at g = 0)" begin
        system = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.0))
        (re, im_), _ = compute_bounds(TwoTimeCorrelator_Problem(system, 1, 0.7), trelax; optimizer = OPTIMIZER, verbose = false)
        (lo, hi), _ = compute_bounds(GS_Observable_Problem(system, ZZ), static; optimizer = OPTIMIZER, verbose = false)
        @test lo - 1e-6 ≤ re[1] ≤ re[2] ≤ hi + 1e-6
        @test abs(im_[1]) < 1e-6 && abs(im_[2]) < 1e-6
    end

    # g ≠ 0, τ > 0: valid intervals inside the unit disk
    @testset "Bounds at τ > 0" begin
        system = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5))
        (re, im_), _ = compute_bounds(TwoTimeCorrelator_Problem(system, 1, 0.5), trelax; optimizer = OPTIMIZER, verbose = false)
        @test -1 - 1e-6 ≤ re[1] ≤ re[2] ≤ 1 + 1e-6
        @test -1 - 1e-6 ≤ im_[1] ≤ im_[2] ≤ 1 + 1e-6
        @test im_[2] - im_[1] > 1e-4                               # Im f is no longer pinned
    end

end
