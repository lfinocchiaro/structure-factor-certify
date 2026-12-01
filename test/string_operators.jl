# String operators (arXiv:2606.06584). Included from runtests.jl, which defines SFC and OPTIMIZER.

@testset "String operators" begin

    tfim(g)   = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g))
    xy(γ)     = Spin_Lattice_1D(2, XY_1D_Interaction(1.0, γ))
    heis      = Spin_Lattice_1D(2, Heisenberg_1D_Interaction(1.0))
    sym_names(syms) = [sym.name for sym in syms]

    @testset "Symmetries and twists" begin
        @test [SFC.z2_letter(sym) for sym in SFC.Z2_CANDIDATES] == [1, 2, 3]
        @test sym_names(SFC.string_symmetries(get_hamiltonian(tfim(0.5).interaction, 5))) == ["∏X"]
        @test sym_names(SFC.string_symmetries(get_hamiltonian(xy(0.3).interaction, 5))) == ["∏X", "∏Y", "∏Z"]
        # TFIM: V_c = 2J Z_c Z_{c+1}
        H = get_hamiltonian(TFIM_1D_Interaction(1.5, 0.5), 5)
        V = SFC.string_twist(H, SFC.Z2_CANDIDATES[1], 2)
        @test V.coefs == Dict(unique_id(PauliMonomial(5, [0, 3, 3, 0, 0])) => 3.0 + 0im)
        # TFIM at g = 0: the zero coefficients of the field are not twisted (∏Z string: no twist)
        @test isempty(SFC.string_twist(get_hamiltonian(tfim(0.0).interaction, 5), SFC.Z2_CANDIDATES[3], 2).coefs)
        # S_c H S_c = H + V_c, with S_c = ∏_{j≤c} σ_j restricted to the window (no term crosses its left edge)
        for system in (tfim(0.7), xy(0.3), heis), c in 1:4
            H = get_hamiltonian(system.interaction, 5)
            for sym in SFC.string_symmetries(H)
                S = from_monomial(SFC.string_segment(sym, 5, 0, c))
                @test isempty((S * H * S - (H + SFC.string_twist(H, sym, c))).coefs)
            end
        end
    end

    @testset "Cuts" begin
        @test SFC.string_cuts(tfim(0.5), Relaxation(L = 7, d = 2)) == Int[]
        @test SFC.string_cuts(tfim(0.5), Relaxation(L = 7, d = 2, string_op = true)) == [3]
        @test SFC.string_cuts(tfim(0.5), Relaxation(L = 6, d = 2, string_op = true)) == [3]
        @test SFC.string_cuts(tfim(0.5), Relaxation(L = 7, d = 2, string_op = [4, 2, 4])) == [2, 4]
        @test SFC.string_cuts(tfim(0.5), Relaxation(L = 7, d = 2, string_op = Int[])) == Int[]
        @test_throws ErrorException SFC.string_cuts(tfim(0.5), Relaxation(L = 7, d = 2, string_op = [7]))
        @test_throws ErrorException SFC.string_cuts(tfim(0.5), Relaxation(L = 7, d = 2, string_op = [0]))
        system_2d = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, 0.5))
        @test_throws ErrorException SFC.string_cuts(system_2d, Relaxation(L = 3, d = 1, string_op = true))
    end

    bounds(system, relax) = first(compute_bounds(StructureFactor_Problem(system, tf_single_correlator(1)), relax;
                                                 optimizer = OPTIMIZER, verbose = false))

    # Classical Ising chain: the string removes the domain wall on the cut, so ⟨Z₂Z₃⟩ = 1 exactly
    @testset "TFIM g=0: exact with strings" begin
        lo, hi = bounds(tfim(0.0), Relaxation(L = 5, d = 2))
        lo_s, hi_s = bounds(tfim(0.0), Relaxation(L = 5, d = 2, string_op = true))
        @test lo < 1 - 1e-3
        @test lo_s ≈ 1 atol = 1e-5
        @test hi_s ≈ 1 atol = 1e-5
    end

    @testset "TFIM g=0.5: valid, tighter or equal, both KMS" begin
        exact = tfim_nn_correlator_numerical(0.5)
        for kms in (CommutatorKMS(), AnticommutatorKMS())
            lo, hi     = bounds(tfim(0.5), Relaxation(L = 5, d = 2, kms = kms, use_translation = true))
            lo_s, hi_s = bounds(tfim(0.5), Relaxation(L = 5, d = 2, kms = kms, use_translation = true, string_op = true))
            @test lo_s ≤ exact ≤ hi_s
            @test lo_s ≥ lo - 1e-6
            @test hi_s ≤ hi + 1e-6
        end
    end

    @testset "Joint block: same for one cut, tighter or equal for two" begin
        exact = tfim_nn_correlator_numerical(0.5)
        one   = bounds(tfim(0.5), Relaxation(L = 5, d = 2, string_op = [2]))
        joint = bounds(tfim(0.5), Relaxation(L = 5, d = 2, string_op = [2], string_joint = true))
        @test all(isapprox.(one, joint; atol = 1e-5))
        lo, hi     = bounds(tfim(0.5), Relaxation(L = 5, d = 2, string_op = [2, 3]))
        lo_j, hi_j = bounds(tfim(0.5), Relaxation(L = 5, d = 2, string_op = [2, 3], string_joint = true))
        @test lo_j ≤ exact ≤ hi_j
        @test lo_j ≥ lo - 1e-6
        @test hi_j ≤ hi + 1e-6
    end

    @testset "XY chain: valid with three strings" begin
        exact = exact_correlations(xy(0.5), 1)[2]   # ⟨Z₀Z₁⟩
        lo, hi = bounds(xy(0.5), Relaxation(L = 5, d = 2, use_translation = true, string_op = true))
        @test lo ≤ exact ≤ hi
    end
end
