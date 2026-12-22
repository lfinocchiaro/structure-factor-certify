using Test
using StructureFactorCertify
using JuMP
using Dualization, Mosek, MosekTools

const SFC = StructureFactorCertify
const OPTIMIZER = Dualization.dual_optimizer(Mosek.Optimizer)

@testset "StructureFactorCertify" begin

    @testset "Pauli algebra" begin
        X, Y = PauliMonomial(1, [1]), PauliMonomial(1, [2])
        phase, Q = X * Y
        @test phase == 1.0im && Q.term == [3]     # XY = iZ
        phase, Q = Y * X
        @test phase == -1.0im && Q.term == [3]    # YX = -iZ
        P = PauliMonomial(3, [0, 2, 3])
        @test pauli_from_id(3, unique_id(P)).term == P.term
        # Windows of more than 32 sites (6×6 to 11×11): distinct ids, also for the strings on the last sites
        for n in (36, 64, 100, SFC.MAX_PAULI_SITES)
            terms = [[k == s ? a : 0 for k in 1:n] for s in unique(filter(≤(n), [1, 32, 33, 64, 65, n])) for a in 1:3]
            push!(terms, fill(3, n), [isodd(k) ? 2 : 1 for k in 1:n])
            uids = [unique_id(PauliMonomial(n, t)) for t in terms]
            @test allunique(uids) && all(>(0), uids)
            @test all(pauli_from_id(n, u).term == t for (u, t) in zip(uids, terms))
        end
        n_max = SFC.MAX_PAULI_SITES
        @test_throws ErrorException unique_id(PauliMonomial(n_max + 1, zeros(Int, n_max + 1)))
        @test_throws ErrorException pauli_from_id(3, 4^3)   # id of a string on more than 3 sites
    end

    include("dynamics.jl")
    include("dynamics_solver.jl")

    @testset "Fejér test function" begin
        @test tf_fejer(3).phi ≈ [(1 - abs(x)/4)/4 for x in -3:3]
        @test tf_fejer(3, 0.5).phi == (-1.0) .^ (-3:3) .* tf_fejer(3).phi   # cos(πx) = (-1)^x exactly
        @test sum(tf_fejer(3, 0.5).phi .* cospi.(2 * 0.5 .* (-3:3))) ≈ 1.0   # φ̂(1/2) = 1
    end

    @testset "Jackson test function" begin
        for N in (1, 3, 6)
            tf = tf_jackson(N)
            J(p) = sum(phi_at(tf, x) * cospi(2p * x) for x in -N:N)
            @test J(0.0) ≈ 1.0                                           # peak 1
            @test minimum(J, range(0, 0.5, length = 501)) > -1e-12       # J_N ≥ 0
            @test phi_at(tf, 1) / phi_at(tf, 0) ≈ cospi(1 / (N + 2))     # g₁ = cos(π/(N+2))
            @test tf_jackson(N, 0.5).phi ≈ (-1.0) .^ (-N:N) .* tf.phi
        end
        @test tf_jackson(1).phi ≈ tf_fejer(1).phi                        # same kernel for N = 1
    end

    @testset "Symmetry detection, TFIM" begin
        H = get_hamiltonian(TFIM_1D_Interaction(1.0, 0.5), 5)
        sym = detect_symmetries([H, build_structure_factor_observable(tf_single_correlator(1), 5)])
        @test sym.time_reversal
        @test [s.name for s in sym.z2] == ["∏X"]
    end

    # 2-site chain, d = 2: the basis spans the whole algebra, so the bound is the exact minimal eigenvalue
    @testset "GS energy, TFIM, L=2" begin
        g = 0.75
        E_min, _ = compute_bounds(GS_Energy_Problem(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g))),
                                  Relaxation(L = 2, d = 2); optimizer = OPTIMIZER, verbose = false)
        @test E_min ≈ -sqrt(1 + 4g^2) atol = 1e-6
    end

    @testset "GS correlator ⟨Z₂Z₃⟩, TFIM, L=4" begin
        g, L = 0.8, 4
        prob = GS_Observable_Problem(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g)),
                                     from_monomial(PauliMonomial(L, [0, 3, 3, 0])))
        (lo, hi), _ = compute_bounds(prob, Relaxation(L = L, d = 2); optimizer = OPTIMIZER, verbose = false)
        @test lo ≤ tfim_nn_correlator_numerical(g) ≤ hi
    end

    g = 0.5
    system = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g))
    prob   = StructureFactor_Problem(system, tf_single_correlator(1))   # ⟨Z₀Z₁⟩
    exact  = tfim_nn_correlator_numerical(g)
    bounds(relax) = compute_bounds(prob, relax; optimizer = OPTIMIZER, verbose = false)

    @testset "Structure factor ⟨Z₀Z₁⟩, TFIM g=0.5, L=5, d=2" begin
        (lo, hi), _ = bounds(Relaxation(L = 5, d = 2))
        @test lo ≤ exact ≤ hi
        @test lo ≈ 0.2879368 atol = 1e-5   # values of structure_factor_optimized.jl
        @test hi ≈ 0.9372561 atol = 1e-5
    end

    @testset "Symmetry reduction leaves the bounds unchanged" begin
        (lo, hi), _   = bounds(Relaxation(L = 3, d = 2))
        (lo0, hi0), _ = bounds(Relaxation(L = 3, d = 2, use_time_reversal = false, use_parity = false))
        @test lo ≈ lo0 atol = 1e-5
        @test hi ≈ hi0 atol = 1e-5
    end

    # Both KMS matrices agree up to a factor 2; the double-monomial stationarity contains the single one
    @testset "Anticommutator KMS is at least as tight as commutator KMS" begin
        (lo, hi), _     = bounds(Relaxation(L = 5, d = 2, kms = CommutatorKMS()))
        (lo_a, hi_a), _ = bounds(Relaxation(L = 5, d = 2, kms = AnticommutatorKMS()))
        @test lo_a ≥ lo - 1e-6
        @test hi_a ≤ hi + 1e-6
        @test lo_a ≤ exact ≤ hi_a
    end

    ## Translation invariance and contiguous basis, 1D TFIM

    @testset "translate_to_origin" begin
        @test SFC.translate_to_origin(system, 5, [0, 3, 3, 0, 0]) == [3, 3, 0, 0, 0]
        @test SFC.translate_to_origin(system, 5, [0, 0, 1, 0, 2]) == [1, 0, 2, 0, 0]
        @test SFC.translate_to_origin(system, 5, [1, 0, 0, 0, 3]) == [1, 0, 0, 0, 3]
        @test SFC.translate_to_origin(system, 5, zeros(Int, 5))   == zeros(Int, 5)
    end

    @testset "Contiguous basis" begin
        L = 5
        full       = SFC.build_monomial_basis(system, L, Full(2))
        contiguous = SFC.build_monomial_basis(system, L, Contiguous(2))
        @test length(full) == 1 + 5*3 + 10*9         # identity, 1-site, all pairs
        @test length(contiguous) == 1 + 5*3 + 4*9    # identity, 1-site, nearest-neighbour pairs
        @test length(SFC.build_monomial_basis(system, L, Contiguous(2); edge = false)) == 1 + 3*3 + 2*9
        # supports fit in d consecutive sites
        for d in 1:3, P in SFC.build_monomial_basis(system, L, Contiguous(d))
            occupied = findall(!=(0), P.term)
            @test isempty(occupied) || last(occupied) - first(occupied) < d
        end
        # with d = L, Contiguous and Full coincide
        @test Set(unique_id.(SFC.build_monomial_basis(system, L, Contiguous(L)))) ==
              Set(unique_id.(SFC.build_monomial_basis(system, L, Full(L))))
    end

    @testset "Moment basis specifications" begin
        # keywords: the degree d with a basis name, or the specs
        @test Relaxation(L = 7, d = 3).basis == Full(3)
        @test Relaxation(L = 7, d = 3, basis = "contiguous").basis == Contiguous(3)
        @test Relaxation(L = 7).basis == Full(2)
        @test Relaxation(L = 7, basis = [Full(2), Contiguous(3)]).basis == [Full(2), Contiguous(3)]
        @test_throws ErrorException Relaxation(L = 7, d = 2, basis = Full(2))         # degree given twice
        @test_throws ErrorException Relaxation(L = 7, basis = "contiguous")           # no degree
        @test_throws ErrorException Relaxation(L = 7, d = 2, basis = "unknown")
        @test_throws ErrorException Relaxation(L = 7, basis = BasisSpec[])
        @test_throws ErrorException Relaxation(L = 7, basis = 2)
        @test_throws ErrorException Full(0)
        # sizes on a chain with L = 7 (basis_size counts without building)
        L = 7
        for (basis, size) in ((Full(2), 211), (Full(3), 1156), (Contiguous(2), 76), (Contiguous(3), 256),
                              ([Full(2), Contiguous(3)], 211 + 5*27))
            monomials = SFC.build_monomial_basis(system, L, basis)
            @test length(monomials) == basis_size(system, L, basis) == size
            @test allunique(unique_id.(monomials))
        end
        @test basis_size(system, L, [Full(2), Contiguous(3)]; edge = false) ==
              length(SFC.build_monomial_basis(system, L, [Full(2), Contiguous(3)]; edge = false))
        # a union is the union of the supports, each used once; one spec in a vector is the spec itself
        uids(basis) = unique_id.(SFC.build_monomial_basis(system, L, basis))   # in the order of the basis
        @test uids([Full(2)]) == uids(Full(2))
        @test uids([Full(2), Contiguous(2)]) == uids(Full(2))
        @test Set(uids([Contiguous(3), Full(2)])) == Set(uids([Full(2), Contiguous(3)]))
        # 2D: the connected sets are not sorted, and are still recognised in the full basis
        system_2d = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, g))
        @test basis_size(system_2d, 3, [Full(3), Contiguous(3)]) == basis_size(system_2d, 3, Full(3)) == 2620
        @test basis_size(system_2d, 3, [Contiguous(3), Full(2)]) == 1 + 9*3 + 36*9 + 22*27
        # labels, and the default time basis
        @test basis_label([Full(2), Contiguous(3)]) == "full d=2 + contiguous d=3"
        @test basis_tag([Full(2), Contiguous(3)]) == "F2+C3" && basis_tag(Contiguous(3)) == "C3"
        @test SFC.with_degree([Full(2), Contiguous(3)], 4) == [Full(4), Contiguous(4)]
        @test SFC.with_degree([Full(3), Full(2)], 2) == Full(2)
        static = Relaxation(L = 5, d = 3, basis = "contiguous")
        @test TimeRelaxation(; static).time_basis == Contiguous(2)
        @test TimeRelaxation(; static, d_time = 3).time_basis == Contiguous(3)
        @test TimeRelaxation(; static, time_basis = [Full(2), Contiguous(3)]).time_basis == [Full(2), Contiguous(3)]
        @test_throws ErrorException TimeRelaxation(; static, d_time = 2, time_basis = Full(2))
    end

    @testset "Translation invariance: fewer variables, tighter or equal bounds" begin
        (lo, hi), model          = bounds(Relaxation(L = 5, d = 2))
        (lo_ti, hi_ti), model_ti = bounds(Relaxation(L = 5, d = 2, use_translation = true))
        @test num_variables(model_ti) < num_variables(model)
        @test lo_ti ≥ lo - 1e-6
        @test hi_ti ≤ hi + 1e-6
        @test lo_ti ≤ exact ≤ hi_ti
    end

    @testset "Contiguous basis: valid bounds" begin
        (lo, hi), _ = bounds(Relaxation(L = 5, d = 2, basis = "contiguous"))
        @test lo ≤ exact ≤ hi
        # with d = L, same bounds as the full basis
        (lo_c, hi_c), _ = bounds(Relaxation(L = 4, d = 4, basis = "contiguous"))
        (lo_f, hi_f), _ = bounds(Relaxation(L = 4, d = 4, basis = "full"))
        @test lo_c ≈ lo_f atol = 1e-5
        @test hi_c ≈ hi_f atol = 1e-5
    end

    # A union contains each of its bases: its bounds are at least as tight as theirs
    @testset "Union of bases: tighter or equal, valid" begin
        (lo_f, hi_f), _ = bounds(Relaxation(L = 5, basis = Full(2), use_translation = true))
        (lo_c, hi_c), _ = bounds(Relaxation(L = 5, basis = Contiguous(3), use_translation = true))
        (lo, hi), _     = bounds(Relaxation(L = 5, basis = [Full(2), Contiguous(3)], use_translation = true))
        @test lo ≥ max(lo_f, lo_c) - 1e-6
        @test hi ≤ min(hi_f, hi_c) + 1e-6
        @test lo ≤ exact ≤ hi
    end

    @testset "Translation invariance + contiguous basis, both KMS conditions" begin
        for kms in (CommutatorKMS(), AnticommutatorKMS())
            (lo, hi), _ = bounds(Relaxation(L = 7, d = 3, basis = "contiguous", kms = kms, use_translation = true))
            @test lo ≤ exact ≤ hi
        end
    end

    @testset "Translation invariance with symmetries disabled gives the same bounds" begin
        (lo, hi), _   = bounds(Relaxation(L = 3, d = 2, use_translation = true))
        (lo0, hi0), _ = bounds(Relaxation(L = 3, d = 2, use_translation = true, use_time_reversal = false, use_parity = false))
        @test lo ≈ lo0 atol = 1e-5
        @test hi ≈ hi0 atol = 1e-5
    end

    ## Reduced density matrices

    @testset "RDM boxes" begin
        @test length(SFC.rdm_boxes(system, 5, 3, false)) == 3                      # segments 1:3, 2:4, 3:5
        @test length(SFC.rdm_boxes(system, 5, 3, true)) == 1
        @test SFC.rdm_boxes(system, 5, (3, 1), false) == SFC.rdm_boxes(system, 5, 3, false)
        @test isempty(SFC.rdm_boxes(system, 5, nothing, false))
        system_2d = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, g))
        @test sort(length.(SFC.rdm_boxes(system_2d, 3, 2, false))) == [4, 4, 4, 4]   # four 2x2 squares
        @test SFC.rdm_boxes(system_2d, 3, (2, 2), false) == SFC.rdm_boxes(system_2d, 3, 2, false)
        @test_throws ErrorException SFC.rdm_boxes(system, 3, 4, false)
        @test_throws ErrorException SFC.rdm_boxes(system, 5, 0, false)                # no RDM is `nothing`
        @test_throws ErrorException SFC.rdm_boxes(system, 5, :plus, false)            # 2D shape on a chain
        @test_throws ErrorException SFC.rdm_boxes(system, 5, (2, 2), false)
        @test_throws ErrorException SFC.rdm_boxes(system_2d, 5, :unknown, false)
        @test_throws ErrorException SFC.rdm_boxes(system_2d, 5, [2, "plus"], false)
        @test_throws ErrorException SFC.rdm_boxes(system_2d, 3, [2, (2, 4)], false)   # (2, 4) does not fit
    end

    @testset "RDM shapes on the square lattice" begin
        system_2d = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, g))
        # 2×3 rectangles (2 along x, 3 along y) in a 4×4 window: 3 × 2 placements; (3, 2) is the other orientation
        rect = SFC.rdm_boxes(system_2d, 4, (2, 3), false)
        @test length(rect) == 6 && all(==(6) ∘ length, rect)
        @test first(rect) == [1, 2, 5, 6, 9, 10]
        @test first(SFC.rdm_boxes(system_2d, 4, (3, 2), false)) == [1, 2, 3, 5, 6, 7]
        # plus: one placement in a 3×3 window (centre 5 and its neighbours), four in a 4×4 window
        @test SFC.rdm_boxes(system_2d, 3, :plus, false) == [[2, 4, 5, 6, 8]]
        @test length(SFC.rdm_boxes(system_2d, 4, :plus, false)) == 4
        @test SFC.rdm_offsets(system_2d, :plus) == [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]
        # combined shapes: the 2x2 squares and the plus are not contained in each other
        @test length(SFC.rdm_boxes(system_2d, 3, [2, :plus], false)) == 4 + 1
        @test sort(length.(SFC.rdm_boxes(system_2d, 3, [2, :plus], true))) == [4, 5]
        # implied blocks are dropped: every 2x2 square of the 3x3 window lies in a 2×3 rectangle
        @test sort(length.(SFC.rdm_boxes(system_2d, 3, [2, (2, 3)], false))) == [6, 6]
        @test length.(SFC.rdm_boxes(system_2d, 3, [2, (2, 3), (2, 2)], true)) == [6]
        @test length.(SFC.rdm_boxes(system_2d, 3, [(1, 3), :plus], true)) == [5]     # vertical bar of the plus
        @test sort(length.(SFC.rdm_boxes(system_2d, 4, [(2, 3), (3, 2)], true))) == [6, 6]
        # labels
        @test rdm_shape_label(nothing) == "none"
        @test rdm_shape_label(2) == "2"
        @test rdm_shape_label([(2, 3), :plus]) == "2x3+plus"
    end

    # The entries of the Pauli strings used for ρ_S are those of the dense Kronecker products (box[1] rightmost)
    @testset "Pauli string entries" begin
        for letters in Iterators.product(fill(0:3, 3)...)
            Q = kron((SFC.PAULI_MATRICES[t+1] for t in reverse(collect(letters)))...)
            Q2 = zeros(ComplexF64, 8, 8)
            for (r, c, q) in SFC.pauli_string_entries(letters)
                Q2[r, c] = q
            end
            @test Q2 == Q
        end
    end

    # The full d=2 basis contains every string on 2 sites, so M ≽ 0 already implies ρ_S ≽ 0
    @testset "RDM covered by the basis is redundant" begin
        (lo, hi), _         = bounds(Relaxation(L = 5, d = 2))
        (lo_r, hi_r), _     = bounds(Relaxation(L = 5, d = 2, rdm_shape = 2))
        @test lo_r ≈ lo atol = 1e-5
        @test hi_r ≈ hi atol = 1e-5
    end

    @testset "RDM larger than the basis: tighter or equal, valid" begin
        (lo, hi), _     = bounds(Relaxation(L = 5, d = 2))
        (lo_r, hi_r), _ = bounds(Relaxation(L = 5, d = 2, rdm_shape = 4))
        @test lo_r ≥ lo - 1e-6
        @test hi_r ≤ hi + 1e-6
        @test lo_r ≤ exact ≤ hi_r
    end

    @testset "RDM + translation invariance + contiguous basis" begin
        (lo, hi), _ = bounds(Relaxation(L = 7, d = 2, basis = "contiguous", rdm_shape = 4, use_translation = true))
        @test lo ≤ exact ≤ hi
    end

    # RDM on the whole 2x2 window: the bound is the exact ground energy of the plaquette
    @testset "RDM on the whole window gives the exact energy, 2D TFIM 2x2" begin
        system_2d = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, 0.7))
        E_min, _ = compute_bounds(GS_Energy_Problem(system_2d), Relaxation(L = 2, d = 1, rdm_shape = 2);
                                  optimizer = OPTIMIZER, verbose = false)
        @test E_min ≈ exact_ground_energy(get_hamiltonian(system_2d.interaction, 4)) atol = 1e-6
    end

    # More constraints give a larger lower bound, still below the exact ground energy of the 3×3 window
    @testset "Combined RDM shapes, 2D TFIM 3x3: monotone and valid" begin
        system_2d = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, 0.7))
        E(rdm_shape) = first(compute_bounds(GS_Energy_Problem(system_2d), Relaxation(L = 3, d = 1, rdm_shape = rdm_shape);
                                            optimizer = OPTIMIZER, verbose = false))
        E0, E_sq, E_comb = E(nothing), E(2), E([2, :plus])
        @test E0 ≤ E_sq + 1e-6
        @test E_sq ≤ E_comb + 1e-6
        @test E_comb ≤ exact_ground_energy(get_hamiltonian(system_2d.interaction, 9)) + 1e-6
    end

    ## Square-lattice models

    @testset "Square-lattice Hamiltonians" begin
        L, nb = 4, 2 * 4 * 3   # 4×4 window, 24 nearest-neighbour bonds
        heis, j1j2 = Heisenberg_2D_Interaction(1.0), J1J2_2D_Interaction(1.0, 0.5)
        @test length(get_hamiltonian(TFIM_2D_Interaction(1.0, 0.5), L^2).coefs) == nb + L^2
        @test length(get_hamiltonian(heis, L^2).coefs) == 3nb
        @test length(get_hamiltonian(j1j2, L^2).coefs) == 3(nb + 2(L-1)^2)   # + 18 diagonal bonds
        @test get_hamiltonian(J1J2_2D_Interaction(1.0, 0.0), L^2).coefs == get_hamiltonian(heis, L^2).coefs
        @test interaction_range(j1j2) == 2
        @test square_term(3, (1, 1, 3), (3, 2, 1)) == [3, 0, 0, 0, 0, 1, 0, 0, 0]
        # 2×2 plaquette: E₀ = -2J₁ + J₂/2 (Néel-like singlet) for J₂ ≤ J₁, -3J₂/2 (two diagonal singlets) beyond
        for J2 in (0.0, 0.5, 2.0)
            @test exact_ground_energy(get_hamiltonian(J1J2_2D_Interaction(1.0, J2), 4)) ≈ min(-2 + J2/2, -3J2/2) atol = 1e-10
        end
        # energy_density: the 12 terms of one site, all terms of the window Hamiltonian
        h, H = energy_density(j1j2, 3), get_hamiltonian(j1j2, 9)
        @test length(h.coefs) == 12
        @test all(uid -> H.coefs[uid] == h.coefs[uid], keys(h.coefs))
        @test_throws ErrorException energy_density(j1j2, 2)   # the diagonal bonds span 3 rows
    end

    # The 2D contiguous basis uses the connected sets of the interaction graph
    @testset "Contiguous basis on the square lattice" begin
        nn, diag = [(-1, 0), (0, -1), (0, 1), (1, 0)], [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        @test bond_offsets(TFIM_2D_Interaction(1.0, 0.5)) == nn
        @test bond_offsets(Heisenberg_2D_Interaction(1.0)) == nn
        @test bond_offsets(J1J2_2D_Interaction(1.0, 0.0)) == nn          # zero couplings are not bonds
        @test bond_offsets(J1J2_2D_Interaction(0.0, 1.0)) == diag
        @test bond_offsets(J1J2_2D_Interaction(1.0, 0.5)) == sort([nn; diag])
        contiguous_size(int, L, d; edge = true) =
            length(SFC.build_monomial_basis(Square_Lattice_2D(2, int), L, Contiguous(d); edge))
        # 3×3 window, d = 2: identity, 9 sites, 12 nearest-neighbour and 8 diagonal pairs
        @test contiguous_size(Heisenberg_2D_Interaction(1.0), 3, 2) == 1 + 9*3 + 12*9
        @test contiguous_size(J1J2_2D_Interaction(1.0, 0.5), 3, 2) == 1 + 9*3 + 20*9
        @test contiguous_size(J1J2_2D_Interaction(0.0, 1.0), 3, 2) == 1 + 9*3 + 8*9
        # 4×4 window, inner 2×2 square: every pair is a nearest or diagonal neighbour, as in the full basis
        @test contiguous_size(J1J2_2D_Interaction(1.0, 0.5), 4, 2; edge = false) == 1 + 4*3 + 6*9
        # connected sets of size 3 on the 3×3 window: 22 for the 4-neighbourhood (straight and bent trominoes)
        @test length(filter(s -> length(s) == 3, SFC.connected_sets(3, 3, collect(1:9)))) == 22
        @test_throws ErrorException SFC.connected_sets(3, 2, collect(1:9); offsets = [(1, 0)])
    end

    @testset "RDM on the whole window gives the exact energy, J1-J2 2x2" begin
        E_min, _ = compute_bounds(GS_Energy_Problem(Square_Lattice_2D(2, J1J2_2D_Interaction(1.0, 0.5))),
                                  Relaxation(L = 2, d = 1, rdm_shape = 2); optimizer = OPTIMIZER, verbose = false)
        @test E_min ≈ -1.75 atol = 1e-6
    end

    include("string_operators.jl")

end
