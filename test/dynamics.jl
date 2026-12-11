# Time-dependent correlators. Included from runtests.jl, which defines SFC.
# The "Time words and derivations" tests are pure algebra (no solver) and can be run alone with
#   julia --project -e 'using Test, StructureFactorCertify; const SFC = StructureFactorCertify; include("test/dynamics.jl")'

@testset "Time words and derivations" begin

    n = 3
    P(term) = PauliMonomial(length(term), term)
    word(fam, term; tpow = 0) = TimeWord(fam, P(term); tpow)
    approx_eq(A, B; tol = 1e-9) = maximum(abs, A - B) < tol

    # Dense representation on n qubits: σ̃(0) ↦ σ, σ̃ ↦ σ(t) = e^{iHτt} σ e^{-iHτt}, σ̃(1) ↦ σ(1), t̃ ↦ t.
    # Each family satisfies the Pauli algebra, so evaluating normal forms must be multiplicative.
    Hm = dense_matrix(get_hamiltonian(TFIM_1D_Interaction(1.0, 0.7), n))
    pauli_matrices = Dict(uid => dense_matrix(from_monomial(pauli_from_id(n, uid))) for uid in 0:4^n-1)
    pauli_matrix(uid) = pauli_matrices[uid]
    function evaluator(; τ = 0.8, t = 0.3)
        U = Dict(FROZEN => one(Hm), RUN => exp(-1im * τ * t * Hm), FINAL => exp(-1im * τ * Hm))
        return function (p::TimePolynomial)
            total = zero(Hm)
            for (w, c) in p.coefs
                M = c * t^w.tpow * one(Hm)
                for (fam, uid) in zip(w.fams, w.uids)
                    M = M * (U[fam]' * pauli_matrix(uid) * U[fam])
                end
                total += M
            end
            return total
        end
    end
    evaluate = evaluator()

    # Single blocks of every family, t̃, and all their products (one word each)
    strings = ([1, 0, 0], [0, 3, 0], [2, 0, 1], [3, 3, 0])
    base = [word(fam, s) for fam in instances(TimeFamily) for s in strings]
    push!(base, TimeWord(n; tpow = 1))
    polys = [TimePolynomial(w) for w in base]
    append!(polys, [TimePolynomial(a) * TimePolynomial(b) for a in base for b in base])

    @testset "Normal form" begin
        X, Y, Z = word(RUN, [1, 0, 0]), word(RUN, [2, 0, 0]), word(RUN, [3, 0, 0])
        @test X * Y == (1.0im, Z)                         # X(t)Y(t) = iZ(t)
        @test X * X == (1.0 + 0im, TimeWord(n))           # X(t)² = 1
        phase, w = word(FROZEN, [1, 0, 0]) * X            # X(0)X(t): no relation between families
        @test phase == 1 && w.fams == [FROZEN, RUN]
        # (Z(0) B(t)) (B(t) X(0)) = Z(0)X(0) = iY(0): the merge cascades through the identity
        A, B, C = word(FROZEN, [3, 0, 0]), word(RUN, [0, 1, 2]), word(FROZEN, [1, 0, 0])
        @test last(A * B) * last(B * C) == (1.0im, word(FROZEN, [2, 0, 0]))
        @test time_word(n, [(FROZEN, P([3, 0, 0])), (RUN, P([0, 1, 2])), (RUN, P([0, 1, 2])), (FROZEN, P([1, 0, 0]))]) ==
              (1.0im, word(FROZEN, [2, 0, 0]))
        @test word(RUN, [0, 0, 0]; tpow = 2) == TimeWord(n; tpow = 2)
        @test last(word(RUN, [1, 0, 0]; tpow = 1) * word(FINAL, [1, 0, 0]; tpow = 2)).tpow == 3
        @test_throws ErrorException TimeWord(n, 0, [RUN, RUN], [1, 2])      # consecutive blocks of one family
        @test_throws ErrorException TimeWord(n, 0, [RUN], [0])              # identity block
        @test_throws ErrorException TimeWord(n, -1, TimeFamily[], Int[])    # negative power of t̃
    end

    @testset "Products and adjoints match the dense representation" begin
        @test all(approx_eq(evaluate(p * q), evaluate(p) * evaluate(q)) for p in polys, q in polys)
        @test all(approx_eq(evaluate(p'), evaluate(p)') for p in polys)
        @test all(iszero((p * q)' - q' * p') for p in polys, q in polys)
        few = polys[1:25]
        @test all(iszero((p * q) * r - p * (q * r)) for p in few, q in few, r in few)
        Zs, Xs = P([3, 0, 0]), P([0, 1, 0])
        @test SFC.ishermitian(last(time_word(n, [(FROZEN, Zs), (RUN, Xs), (FROZEN, Zs)])))
        @test !SFC.ishermitian(last(time_word(n, [(FROZEN, Zs), (RUN, Xs)])))
    end

    @testset "Collapse and retag" begin
        untimed = filter(p -> all(w -> w.tpow == 0, keys(p.coefs)), polys)
        @test all(approx_eq(evaluator(τ = 0.0)(p), dense_matrix(SFC.collapse(p))) for p in untimed)   # one time
        @test all(approx_eq(evaluate(SFC.retag(p, RUN => FINAL)), evaluator(t = 1.0)(p)) for p in untimed)
        @test all(approx_eq(evaluate(SFC.retag(p, RUN => FROZEN)), evaluator(t = 0.0)(p)) for p in untimed)
        @test_throws ErrorException SFC.collapse(TimeWord(n; tpow = 1))
    end

    @testset "Joint translation" begin
        chain = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5))
        w5(fam, term) = TimeWord(fam, PauliMonomial(5, term))
        expected = last(w5(FROZEN, [0, 3, 0, 0, 0]) * w5(RUN, [1, 0, 2, 0, 0]))                 # Z₂(0) X₁Y₃(t)
        @test SFC.translate_to_origin(chain, 5, last(w5(FROZEN, [0, 0, 3, 0, 0]) * w5(RUN, [0, 1, 0, 2, 0]))) == expected
        @test SFC.translate_to_origin(chain, 5, last(w5(FROZEN, [0, 0, 0, 3, 0]) * w5(RUN, [0, 0, 1, 0, 2]))) == expected
        @test SFC.translate_to_origin(chain, 5, expected) == expected
        # 2D, L = 3, site (x, y) has index (y-1)L + x: the blocks are shifted together, not separately
        square = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, 0.5))
        site(x, y) = (y - 1) * 3 + x
        function w9(fam, letters::Pair...)
            term = zeros(Int, 9)
            for (s, a) in letters
                term[s] = a
            end
            return TimeWord(fam, PauliMonomial(9, term))
        end
        w = last(w9(FROZEN, site(2, 2) => 3) * w9(RUN, site(3, 3) => 1))
        @test SFC.translate_to_origin(square, 3, w) == last(w9(FROZEN, site(1, 1) => 3) * w9(RUN, site(2, 2) => 1))
        w = last(w9(FROZEN, site(3, 1) => 3) * w9(RUN, site(1, 2) => 1))    # touches x = 1 and y = 1: no shift
        @test SFC.translate_to_origin(square, 3, w) == w
    end

    @testset "Z₂ parity" begin
        prodX = SFC.Z2_CANDIDATES[1]
        @test SFC.z2_parity(last(word(FROZEN, [3, 0, 0]) * word(RUN, [0, 3, 0])), prodX) == 0   # Z(0)Z(t)
        @test SFC.z2_parity(last(word(FROZEN, [1, 0, 0]) * word(RUN, [3, 0, 0])), prodX) == 1   # X(0)Z(t)
        @test all(SFC.z2_parity(last(a * b), sym) == (SFC.z2_parity(a, sym) + SFC.z2_parity(b, sym)) % 2
                  for a in base, b in base, sym in SFC.Z2_CANDIDATES)
    end

    @testset "Keys, order and printing" begin
        w = TimeWord(n, 2, [FROZEN, RUN], [unique_id(P([3, 0, 0])), unique_id(P([0, 1, 2]))])
        w′ = last(time_word(n, [(FROZEN, P([3, 0, 0])), (RUN, P([0, 1, 2]))]; tpow = 2))
        @test w == w′ && hash(w) == hash(w′) && Dict(w => 1)[w′] == 1
        @test TimeWord(n; tpow = 1) != TimeWord(n)
        @test string(w) == "t^2 [Z1](0) [X2 Y3](t)"
        @test string(TimeWord(n)) == "1"
        @test issorted(sort([only(keys(p.coefs)) for p in polys]))
    end

    @testset "Time polynomials" begin
        f = TimePolynomial(FROZEN, P([3, 0, 0])) * TimePolynomial(FINAL, P([0, 3, 0]))   # Z₁(0) Z₂(1)
        @test string(f) == "(1.0 + 0.0im) [Z1](0) [Z2](1)"
        @test iszero(f' - TimePolynomial(FINAL, P([0, 3, 0])) * TimePolynomial(FROZEN, P([3, 0, 0])))
        @test iszero(f - f) && isempty((f - f).coefs)
        t = TimePolynomial(TimeWord(n; tpow = 1))
        @test (t - t * t).coefs == Dict(TimeWord(n; tpow = 1) => 1.0 + 0im, TimeWord(n; tpow = 2) => -1.0 + 0im)
        @test (2 + t).coefs == Dict(TimeWord(n) => 2.0 + 0im, TimeWord(n; tpow = 1) => 1.0 + 0im)
        h = TimePolynomial(RUN, get_hamiltonian(TFIM_1D_Interaction(1.0, 0.7), n))      # H(σ̃)
        @test approx_eq(dense_matrix(SFC.collapse(h)), Hm)
        @test approx_eq(evaluate(h), Hm)   # H(σ(t)) = H
    end

    # Derivations, with the τ of `evaluate`
    τ = 0.8
    cache = CommutatorCache(get_hamiltonian(TFIM_1D_Interaction(1.0, 0.7), n))
    δ(p; families = instances(TimeFamily)) = hamiltonian_derivation(cache, p; families)
    D(p) = time_derivative(cache, p, τ)
    few = polys[1:40]

    @testset "Hamiltonian derivation" begin
        # Every family at its own time is U' P U with U commuting with H, so δ over all the families is [H, ·]
        @test all(approx_eq(evaluate(δ(p)), Hm * evaluate(p) - evaluate(p) * Hm) for p in polys)
        subsets = ((FROZEN,), (RUN,), (FINAL,), (FROZEN, RUN), instances(TimeFamily))
        @test all(iszero(δ(p * q; families) - δ(p; families) * q - p * δ(q; families)) for p in few, q in few, families in subsets)
        @test all(iszero(δ(p)' + δ(p')) for p in polys)             # [H, A]† = -[H, A†]
        # [H, Z₁] = g[X₁, Z₁] = -2ig Y₁, in each family; only the blocks of the chosen families are derived
        @test iszero(δ(word(RUN, [3, 0, 0])) - TimePolynomial(word(RUN, [2, 0, 0]), -1.4im))
        Z0, Zt = TimePolynomial(word(FROZEN, [3, 0, 0])), TimePolynomial(word(RUN, [3, 0, 0]))
        @test iszero(δ(Z0 * Zt; families = (RUN,)) - Z0 * δ(Zt))
        @test iszero(δ(Z0 * Zt; families = (FINAL,)))
        @test iszero(δ(TimePolynomial(TimeWord(n; tpow = 2))))
        @test_throws ErrorException CommutatorCache(PauliPolynomial(n, Dict(1 => 1.0im)))
    end

    @testset "Time derivative" begin
        # D is d/dt of the dense representation (fourth-order central differences at t = 0.3)
        h = 1e-3
        E = [evaluator(t = 0.3 + k * h) for k in (-2, -1, 1, 2)]
        finite_difference(p) = (E[1](p) - 8E[2](p) + 8E[3](p) - E[4](p)) / (12h)
        @test all(approx_eq(finite_difference(p), evaluate(D(p)); tol = 1e-6) for p in polys)
        @test all(iszero(D(p * q) - D(p) * q - p * D(q)) for p in few, q in few)   # Leibniz rule
        @test all(iszero(D(p)' - D(p')) for p in polys)                             # D(A)† = D(A†)
        @test D(TimePolynomial(TimeWord(n; tpow = 1))).coefs == Dict(TimeWord(n) => 1.0 + 0im)
        @test SFC.t_derivative(TimeWord(n; tpow = 3)).coefs == Dict(TimeWord(n; tpow = 2) => 3.0 + 0im)
        @test iszero(D(TimePolynomial(word(FROZEN, [3, 0, 0])))) && iszero(D(TimePolynomial(word(FINAL, [3, 0, 0]))))
        @test iszero(time_derivative(cache, word(RUN, [3, 0, 0]), 0.0))
        @test iszero(time_derivative(cache, word(RUN, [3, 0, 0]), τ) - 1im * τ * δ(word(RUN, [3, 0, 0])))
    end

    @testset "Fundamental theorem of calculus" begin
        # ∫₀¹ D(t̃ʲ w) dt = w(1) - δ_{j0} w(0) for w in ⟨σ̃, σ̃(0)⟩, with w(1) = retag(w, RUN => FINAL) and
        # w(0) = retag(w, RUN => FROZEN). Composite Simpson rule on N intervals.
        N = 200
        weights = [(k == 0 || k == N ? 1 : isodd(k) ? 4 : 2) / (3N) for k in 0:N]
        slices = [evaluator(t = k / N) for k in 0:N]
        integral(p) = sum(a * ev(p) for (a, ev) in zip(weights, slices))
        words = filter(p -> all(w -> w.tpow == 0 && FINAL ∉ w.fams, keys(p.coefs)), polys)
        @test all(0:2) do j
            all(words) do p
                boundary = evaluate(SFC.retag(p, RUN => FINAL)) - (j == 0) * evaluate(SFC.retag(p, RUN => FROZEN))
                approx_eq(integral(D(p * TimeWord(n; tpow = j))), boundary; tol = 1e-6)
            end
        end
    end

    @testset "Window exactness" begin
        # On the inner sites of the window, [H_W, B] is the commutator with the Hamiltonian of a larger window
        chain = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.7))
        L = 5
        inner = SFC.window_sites(chain, L; edge = false)
        small = CommutatorCache(get_hamiltonian(chain.interaction, L))
        large = CommutatorCache(get_hamiltonian(chain.interaction, L + 2))
        embed(w::TimeWord) = TimeWord(L + 2, w.tpow, copy(w.fams),
                                      [unique_id(PauliMonomial(L + 2, [0; pauli_from_id(L, u).term; 0])) for u in w.uids])
        embed(p::TimePolynomial) = TimePolynomial(L + 2, Dict(embed(w) => c for (w, c) in p.coefs))
        block(fam, s, a, b) = TimeWord(fam, PauliMonomial(L, [i == s ? a : i == s + 1 ? b : 0 for i in 1:L]))
        Z1 = block(FROZEN, 1, 3, 0)      # on the edge, but D does not act on σ̃(0)
        candidates = [last(Z1 * block(RUN, s, a, b)) for s in 1:L-1 for a in 0:3 for b in 0:3 if a + b > 0]
        exact = filter(w -> SFC.supported_on(w, inner; families = (RUN,)), candidates)
        @test length(exact) == 3 + 15 + 15 + 3    # blocks on site 2, on (2, 3), on (3, 4), on site 4
        @test all(iszero(embed(time_derivative(small, w, τ)) - time_derivative(large, embed(w), τ)) for w in exact)
        X1 = last(Z1 * block(RUN, 1, 1, 0))                              # X₁(t) misses the bond (0, 1)
        @test !iszero(embed(time_derivative(small, X1, τ)) - time_derivative(large, embed(X1), τ))
        @test !SFC.supported_on(X1, inner; families = (RUN,))
        @test SFC.supported_on(Z1, inner; families = (RUN,)) && !SFC.supported_on(Z1, inner)
        @test SFC.supported_on(TimePolynomial(exact[1]) + TimePolynomial(exact[end]), inner; families = (RUN,))
    end

end
