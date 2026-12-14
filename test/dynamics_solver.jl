# Small SDPs of the two-time relaxation. Included from runtests.jl, which defines SFC and OPTIMIZER; alone:
#   julia --project -e 'using Test, StructureFactorCertify, JuMP, Dualization, Mosek, MosekTools;
#       const SFC = StructureFactorCertify; const OPTIMIZER = Dualization.dual_optimizer(Mosek.Optimizer);
#       include("test/dynamics_solver.jl")'

@testset "Two-time correlator" begin

    L = 4
    static = Relaxation(L = L, d = 2, basis = "contiguous", use_translation = true)
    trelax = TimeRelaxation(; static, kt = 1, d_time = 2)
    ZZ = from_monomial(PauliMonomial(L, [0, 3, 3, 0]))       # the placement of x = 1 in the window
    tfim = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5))
    @test SFC.correlator_sites(tfim, L, 1) == (2, 3)
    @test_throws ErrorException SFC.correlator_sites(tfim, L, 3)
    bounds(system, t_f) = first(compute_bounds(TwoTimeCorrelator_Problem(system, 1, t_f), trelax; optimizer = OPTIMIZER, verbose = false))
    static_bounds(system) = first(compute_bounds(GS_Observable_Problem(system, ZZ), static; optimizer = OPTIMIZER, verbose = false))
    re₀, im₀ = bounds(tfim, 0.0)
    re₁, im₁ = bounds(tfim, 0.5)

    # t_f = 0: with d_time ≤ d, every solution of the static relaxation extends to the time relaxation (all the
    # times equal), and (C4) gives f(x, 0) = ρ(Z₀Zₓ): the bounds are the static ones, and Im f = 0
    @testset "t_f = 0 gives the static bounds" begin
        lo, hi = static_bounds(tfim)
        @test re₀[1] ≈ lo atol = 1e-6
        @test re₀[2] ≈ hi atol = 1e-6
        @test abs(im₀[1]) < 1e-6 && abs(im₀[2]) < 1e-6
    end

    # g = 0: [H, Z] = 0, so Z(t_f) = Z and (C4) gives f(x, t_f) = ρ(Z₀Zₓ) at every t_f: Re f within the static
    # bounds, Im f = 0
    @testset "Commuting dynamics (TFIM at g = 0)" begin
        classical = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.0))
        re, im_ = bounds(classical, 0.7)
        lo, hi = static_bounds(classical)
        @test lo - 1e-6 ≤ re[1] ≤ re[2] ≤ hi + 1e-6
        @test abs(im_[1]) < 1e-6 && abs(im_[2]) < 1e-6
    end

    # g ≠ 0, t_f > 0: valid intervals inside the unit disk
    @testset "Bounds at t_f > 0" begin
        @test -1 - 1e-6 ≤ re₁[1] ≤ re₁[2] ≤ 1 + 1e-6
        @test -1 - 1e-6 ≤ im₁[1] ≤ im₁[2] ≤ 1 + 1e-6
        @test im₁[2] - im₁[1] > 1e-4                               # Im f is no longer pinned
    end

    # One model for several t_f (set_time!): the same bounds as separate models
    @testset "Time sweep" begin
        (re, im_), _ = compute_time_sweep(TwoTimeCorrelator_Problem(tfim, 1, 0.0), trelax, [0.5, 0.0];
                                          optimizer = OPTIMIZER, verbose = false)
        @test all(isapprox.(re[1], re₁; atol = 1e-6)) && all(isapprox.(im_[1], im₁; atol = 1e-6))
        @test all(isapprox.(re[2], re₀; atol = 1e-6)) && all(isapprox.(im_[2], im₀; atol = 1e-6))
    end

end
