# Time-dependent correlators. Included from runtests.jl, which defines SFC.
# The "Time words and derivations" tests build JuMP expressions but solve nothing; they can be run alone with
#   julia --project -e 'using Test, StructureFactorCertify; const SFC = StructureFactorCertify; include("test/dynamics.jl")'

using JuMP
using LinearAlgebra: Diagonal, Hermitian, SymTridiagonal, eigen, eigmin

@testset "Time words and derivations" begin

    n = 3
    P(term) = PauliMonomial(length(term), term)
    word(fam, term; tpow = 0) = TimeWord(fam, P(term); tpow)
    approx_eq(A, B; tol = 1e-9) = maximum(abs, A - B) < tol

    # Dense representation on n qubits: σ̃(0) ↦ σ, σ̃ ↦ σ(t) = e^{iH t_f t} σ e^{-iH t_f t}, σ̃(1) ↦ σ(1), t̃ ↦ t.
    # Each family satisfies the Pauli algebra, so evaluating normal forms must be multiplicative.
    Hm = dense_matrix(get_hamiltonian(TFIM_1D_Interaction(1.0, 0.7), n))
    pauli_matrices = Dict(uid => dense_matrix(from_monomial(pauli_from_id(n, uid))) for uid in 0:4^n-1)
    pauli_matrix(uid) = pauli_matrices[uid]
    function evaluator(; t_f = 0.8, t = 0.3)
        U = Dict(FROZEN => one(Hm), RUN => exp(-1im * t_f * t * Hm), FINAL => exp(-1im * t_f * Hm))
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
        @test all(approx_eq(evaluator(t_f = 0.0)(p), dense_matrix(SFC.collapse(p))) for p in untimed)   # one time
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

    # Derivations, with the t_f of `evaluate`
    t_f = 0.8
    cache = CommutatorCache(get_hamiltonian(TFIM_1D_Interaction(1.0, 0.7), n))
    δ(p; families = instances(TimeFamily)) = hamiltonian_derivation(cache, p; families)
    D(p) = time_derivative(cache, p, t_f)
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
        @test iszero(time_derivative(cache, word(RUN, [3, 0, 0]), t_f) - 1im * t_f * δ(word(RUN, [3, 0, 0])))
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
        @test all(iszero(embed(time_derivative(small, w, t_f)) - time_derivative(large, embed(w), t_f)) for w in exact)
        X1 = last(Z1 * block(RUN, 1, 1, 0))                              # X₁(t) misses the bond (0, 1)
        @test !iszero(embed(time_derivative(small, X1, t_f)) - time_derivative(large, embed(X1), t_f))
        @test !SFC.supported_on(X1, inner; families = (RUN,))
        @test SFC.supported_on(Z1, inner; families = (RUN,)) && !SFC.supported_on(Z1, inner)
        @test SFC.supported_on(TimePolynomial(exact[1]) + TimePolynomial(exact[end]), inner; families = (RUN,))
    end

    @testset "Time moment map: classes and functionals" begin
        chain = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.7))
        translate(uid) = unique_id(PauliMonomial(5, SFC.translate_to_origin(chain, 5, pauli_from_id(5, uid).term)))
        prodX = SFC.Z2_CANDIDATES[1]           # Z and Y odd, X even
        static = MomentMap(Model(), 5, Symmetries(false, [prodX]), translate)
        tm = TimeMomentMap(static, chain, 5; use_translation = true)
        @test_throws ErrorException TimeMomentMap(static, chain, 4)
        w5(fam, term; tpow = 0) = TimeWord(fam, PauliMonomial(5, term); tpow)
        E(p::TimePolynomial) = SFC.expectation(tm, p)
        E(w::TimeWord) = E(TimePolynomial(w))
        same(a, b) = JuMP.isequal_canonical(a[1], b[1]) && JuMP.isequal_canonical(a[2], b[2])
        conjugate(a, b) = JuMP.isequal_canonical(a[1], b[1]) && JuMP.isequal_canonical(a[2], -b[2])

        # Z₁(0) Z₂(t): one class with its adjoint and its translates, Re and Im variables
        w = last(w5(FROZEN, [3, 0, 0, 0, 0]) * w5(RUN, [0, 3, 0, 0, 0]))
        @test !SFC.has_moment(tm, w)
        e = E(w)
        @test SFC.has_moment(tm, w) && length(tm.re) == 1 && length(tm.im) == 1
        @test name(only(values(tm.re))) == "Re ω[[Z1](0) [Z2](t)]"
        @test same(E(last(w5(FROZEN, [0, 0, 3, 0, 0]) * w5(RUN, [0, 0, 0, 3, 0]))), e)        # translate
        @test conjugate(E(w'), e)                                                             # ψ(w†) = conj ψ(w)
        @test same(E(2im * TimePolynomial(w)), (-2 * e[2], 2 * e[1]))
        @test length(tm.re) == 1
        # Hermitian word: real, no Im variable
        h = last(time_word(5, [(FROZEN, PauliMonomial(5, [3, 0, 0, 0, 0])), (RUN, PauliMonomial(5, [0, 1, 0, 0, 0])),
                               (FROZEN, PauliMonomial(5, [3, 0, 0, 0, 0]))]))
        @test SFC.is_zero_expr(E(h)[2]) && length(tm.re) == 2 && length(tm.im) == 1
        # b̃₁ words have their own variables
        f = last(w5(FROZEN, [3, 0, 0, 0, 0]) * w5(FINAL, [0, 3, 0, 0, 0]))
        E(f)
        @test name(tm.re[f]) == "Re b₁[[Z1](0) [Z2](1)]"
        # odd words vanish
        @test all(SFC.is_zero_expr, E(last(w5(FROZEN, [3, 0, 0, 0, 0]) * w5(RUN, [0, 1, 0, 0, 0]))))
        @test SFC.has_moment(tm, last(w5(FROZEN, [3, 0, 0, 0, 0]) * w5(RUN, [0, 1, 0, 0, 0])))
        # σ̃(0)-only words: ρ(Q)/(r+1), from the static map (with its translation invariance)
        X1, X2 = PauliMonomial(5, [1, 0, 0, 0, 0]), PauliMonomial(5, [0, 1, 0, 0, 0])
        @test !SFC.has_moment(tm, TimeWord(FROZEN, X2; tpow = 2))
        @test same(E(TimeWord(FROZEN, X2; tpow = 2)), SFC.expectation(static, from_monomial(X1), (1 / 3) + 0im))
        @test SFC.has_moment(tm, TimeWord(FROZEN, X1)) && length(static.moments) == 1
        @test same(E(TimePolynomial(TimeWord(5; tpow = 3), 2.0)), (zero(AffExpr) + 0.5, zero(AffExpr)))   # 2/(3+1)
        @test SFC.has_moment(tm, TimeWord(5; tpow = 1))
        # no functional evaluates σ̃(1) with σ̃ or t̃
        @test_throws ErrorException E(last(w5(RUN, [3, 0, 0, 0, 0]) * w5(FINAL, [0, 3, 0, 0, 0])))
        @test_throws ErrorException E(w5(FINAL, [3, 0, 0, 0, 0]; tpow = 1))
        @test SFC.word_functional.([w, f, TimeWord(FROZEN, X1; tpow = 1), TimeWord(FROZEN, X1)]) == [:omega, :b1, :omega, :rho]
        @test !any(startswith(name(x), "Re ω[t") for x in values(tm.re))     # t̃ʳ Q(σ̃(0)) never gets a variable
        # PSD blocks over a basis of time words: sectors of ∏X
        basis = [TimeWord(5), TimeWord(FROZEN, X1), w5(RUN, [0, 1, 0, 0, 0]), w5(FROZEN, [3, 0, 0, 0, 0]), w5(RUN, [0, 3, 0, 0, 0])]
        sizes = SFC.add_psd_blocks!(tm, basis, (i, j) -> TimePolynomial(basis[i])' * TimePolynomial(basis[j]))
        @test sizes == [3, 2]
        @test num_constraints(tm.model, Vector{AffExpr}, MOI.HermitianPositiveSemidefiniteConeTriangle) == 2
    end

    @testset "Time moment map: exact moments of a state" begin
        # ψ: ground state of the 3-site chain (unique, ∏X-even). With the variables set to its moments,
        # ρ(Q) = ⟨Q⟩, b̃₁(w) = ⟨w(1)⟩ and ω̃(w) = ∫₀¹ ⟨w(t)⟩ dt (Simpson rule), every expectation is the exact
        # value, and the differential constraint (C4) holds:
        #   ψ(D(t̃ʲ w) - w|σ̃→σ̃(1) + δ_{j0} w|σ̃→σ̃(0)) = 0   for w in ⟨σ̃, σ̃(0)⟩.
        chain = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.7))
        static = MomentMap(Model(), n, Symmetries(false, [SFC.Z2_CANDIDATES[1]]))
        tm = TimeMomentMap(static, chain, n)
        ψ0 = eigen(Hermitian(Hm)).vectors[:, 1]
        state(M) = ψ0' * M * ψ0
        N = 200
        weights = [(k == 0 || k == N ? 1 : isodd(k) ? 4 : 2) / (3N) for k in 0:N]
        slices = [evaluator(t = k / N) for k in 0:N]
        exact(w::TimeWord) = FINAL in w.fams ? state(evaluate(TimePolynomial(w))) :
                             sum(a * state(ev(TimePolynomial(w))) for (a, ev) in zip(weights, slices))
        exact(p::TimePolynomial) = sum((c * exact(w) for (w, c) in p.coefs); init = 0.0im)

        evaluable(p) = all(w -> !(FINAL in w.fams && (RUN in w.fams || w.tpow > 0)), keys(p.coefs))
        words = filter(evaluable, polys)
        expressions = [SFC.expectation(tm, p) for p in words]
        ftc = [D(p * TimeWord(n; tpow = j)) - SFC.retag(p, RUN => FINAL) + (j == 0) * SFC.retag(p, RUN => FROZEN)
               for j in 0:2 for p in polys if all(w -> w.tpow == 0 && FINAL ∉ w.fams, keys(p.coefs))]
        ftc_expressions = [SFC.expectation(tm, F) for F in ftc]
        @test length(words) > 100 && length(ftc) > 200            # not vacuous: many words, classes and constraints
        @test length(tm.re) > 80 && length(tm.im) > 50

        moment_values = Dict{VariableRef,Float64}(v => real(state(pauli_matrix(uid))) for (uid, v) in static.moments)
        for (rep, x) in tm.re
            m = exact(rep)
            moment_values[x] = real(m)
            haskey(tm.im, rep) && (moment_values[tm.im[rep]] = imag(m))
        end
        @test all(abs(imag(exact(rep))) < 1e-9 for rep in keys(tm.re) if !haskey(tm.im, rep))   # real classes
        val(e) = value(v -> moment_values[v], e)
        @test all(abs(val(re) + 1im * val(im_) - exact(p)) < 1e-9 for (p, (re, im_)) in zip(words, expressions))
        @test all(abs(val(re)) < 1e-6 && abs(val(im_)) < 1e-6 for (re, im_) in ftc_expressions)
    end

    @testset "Static part is the static relaxation" begin
        # build_static_part! copies the first part of build_relaxation!: with the objective added, both must
        # build the same model (same variables, constraints and coefficients, in the same order)
        expr_string(e) = join([repr(constant(e)); [string(repr(c), "*", name(v))
                               for (c, v) in sort!(collect(linear_terms(e)); by = t -> index(t[2]).value)]], " + ")
        function fingerprint(model, obj)
            io = IOBuffer()
            println(io, join(name.(all_variables(model)), " "))
            for (F, S) in list_of_constraint_types(model), c in all_constraints(model, F, S)
                f = constraint_object(c).func
                println(io, F, " in ", S, ": ", f isa AbstractVector ? join(expr_string.(f), "; ") : expr_string(f),
                        " in ", repr(constraint_object(c).set))
            end
            println(io, "objective ", expr_string(obj))
            return String(take!(io))
        end
        tfim = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5))
        square = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, 0.7))
        zz(n, a, b) = from_monomial(PauliMonomial(n, [i in (a, b) ? 3 : 0 for i in 1:n]))
        configs = [
            (tfim, Relaxation(L = 5, d = 2), zz(5, 2, 3), true),
            (tfim, Relaxation(L = 5, d = 2, use_time_reversal = false, rdm_shape = 3), zz(5, 2, 3), true),
            (tfim, Relaxation(L = 7, d = 2, basis = "contiguous", kms = AnticommutatorKMS(), use_translation = true,
                              string_op = true), zz(7, 3, 4), true),
            (square, Relaxation(L = 3, d = 2, basis = "contiguous"), zz(9, 5, 6), true),
            (tfim, Relaxation(L = 4, d = 2), zz(4, 2, 3), false),
        ]
        for (system, relax, objective, with_kms) in configs
            model, model′ = Model(), Model()
            obj = SFC.build_relaxation!(model, system, relax, objective; with_kms, verbose = false)
            mm, H, info = SFC.build_static_part!(model′, system, relax, [objective]; with_kms)
            @test fingerprint(model′, first(SFC.expectation(mm, objective))) == fingerprint(model, obj)
        end
        # use_time_reversal overrides the field of the relaxation
        model, model′ = Model(), Model()
        obj = SFC.build_relaxation!(model, tfim, Relaxation(L = 5, d = 2, use_time_reversal = false), zz(5, 2, 3);
                                    with_kms = true, verbose = false)
        mm, H, info = SFC.build_static_part!(model′, tfim, Relaxation(L = 5, d = 2), [zz(5, 2, 3)];
                                             with_kms = true, use_time_reversal = false)
        @test fingerprint(model′, first(SFC.expectation(mm, zz(5, 2, 3)))) == fingerprint(model, obj)
        @test !info.symmetries.time_reversal && !mm.symmetries.time_reversal && [s.name for s in info.symmetries.z2] == ["∏X"]
        @test H.coefs == get_hamiltonian(tfim.interaction, 5).coefs
        @test info.basis_size == 1 + 5 * 3 + 10 * 9 && info.n_stat > 0 && !isempty(info.sizes_N)
        @test redirect_stdout(() -> SFC.print_static_part(tfim, Relaxation(L = 5, d = 2), info), devnull) === nothing
    end

    @testset "Time relaxation: the ground state of the window is feasible" begin
        # On the open chain of L sites, the ground state of H_W evolved with H_W gives a value to every
        # variable: ρ(Q) = ⟨Q⟩, b̃₁(w) = ⟨w(1)⟩, ω̃(w) = ∫₀¹ ⟨w(t)⟩ dt (Gauss–Legendre). This point must satisfy all
        # the constraints (C1)–(C5): equalities, and PSD blocks of ρ, ω̃, b̃₁ and (C3). (No translation
        # invariance: the open chain does not have it.) With the wrong sign of t_f, (C4) must fail.
        L, t_f₄ = 4, 0.9
        chain = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.7))
        E, V = eigen(Hermitian(dense_matrix(get_hamiltonian(chain.interaction, L))))
        ψ₀ = V[:, 1]
        U(s) = V * Diagonal(exp.(-1im * s .* E)) * V'                      # e^{-iHs}
        pm = Dict(uid => dense_matrix(from_monomial(pauli_from_id(L, uid))) for uid in 0:4^L-1)
        m = 20                                                             # Gauss–Legendre on [0, 1] (Golub–Welsch)
        GL = eigen(SymTridiagonal(zeros(m), [k / sqrt(4k^2 - 1) for k in 1:m-1]))
        nodes, gl_weights = (GL.values .+ 1) ./ 2, GL.vectors[1, :] .^ 2
        U_nodes, U₁ = [U(t_f₄ * t) for t in nodes], U(t_f₄)
        function word_value(w, U_run)
            M = one(U₁)
            for (fam, uid) in zip(w.fams, w.uids)
                Uf = fam == FROZEN ? one(U₁) : fam == RUN ? U_run : U₁
                M = M * (Uf' * pm[uid] * Uf)
            end
            return ψ₀' * M * ψ₀
        end
        exact(w) = FINAL in w.fams ? word_value(w, U₁) :
                   sum(a * t^w.tpow * word_value(w, Ut) for (a, t, Ut) in zip(gl_weights, nodes, U_nodes))

        Z(s) = PauliMonomial(L, [i == s ? 3 : 0 for i in 1:L])
        objective = TimePolynomial(FROZEN, Z(2)) * TimePolynomial(FINAL, Z(3))       # Z₂(0) Z₃(1)
        exact_objective = ψ₀' * pm[unique_id(Z(2))] * U₁' * pm[unique_id(Z(3))] * U₁ * ψ₀

        # Matrix of a PSD constraint from the values of its vectorized upper triangle (MOI conventions)
        function constraint_matrix(x, set)
            d = MOI.side_dimension(set)
            M, k = zeros(ComplexF64, d, d), 0
            for j in 1:d, i in 1:j
                k += 1
                M[i, j] = M[j, i] = x[k]
            end
            if set isa MOI.HermitianPositiveSemidefiniteConeTriangle
                for j in 2:d, i in 1:j-1
                    k += 1
                    M[i, j] += 1im * x[k]
                    M[j, i] -= 1im * x[k]
                end
            end
            return Hermitian(M)
        end

        # Build at time t_f_build and move to t_f (set_time!), set the variables to the moments of the state at t_f₄,
        # and return the largest violation of an equality, the smallest eigenvalue of a PSD block, ψ(objective)
        # and the summary
        function check_state(trelax, t_f; t_f_build = t_f)
            model = Model()
            (re, im_), tm, info = SFC.build_time_relaxation!(model, chain, trelax, t_f_build, objective)
            t_f_build == t_f || SFC.set_time!(info.ftc, t_f)
            vals = Dict{VariableRef,Float64}(v => real(ψ₀' * pm[uid] * ψ₀) for (uid, v) in tm.static.moments)
            for (rep, x) in tm.re
                value_rep = exact(rep)
                vals[x] = real(value_rep)
                haskey(tm.im, rep) && (vals[tm.im[rep]] = imag(value_rep))
            end
            @assert length(vals) == num_variables(model)
            val(e) = value(v -> vals[v], e)
            equalities = all_constraints(model, AffExpr, MOI.EqualTo{Float64})
            blocks = [c for (F, S) in list_of_constraint_types(model) if F == Vector{AffExpr} for c in all_constraints(model, F, S)]
            violation = maximum(abs(val(constraint_object(c).func) - constraint_object(c).set.value) for c in equalities)
            λ = minimum(eigmin(constraint_matrix(val.(constraint_object(c).func), constraint_object(c).set)) for c in blocks)
            # static M, N (two ∏X sectors each), Γ[ω̃], Γ[b̃₁], (C3) (two sectors each)
            @test length(blocks) == 10 && length(equalities) > length(info.ftc)
            return violation, λ, val(re) + 1im * val(im_), info
        end

        static = Relaxation(L = L, d = 2, basis = "contiguous")
        for time_reversal in (false, true)
            trelax = TimeRelaxation(; static, kt = 1, d_time = 2, time_reversal)
            violation, λ, value_objective, info = check_state(trelax, t_f₄)
            @test length(info.ftc) > 100 && !isempty(info.sizes_loc) && info.static.symmetries.time_reversal == time_reversal
            @test violation < 1e-9
            @test λ > -1e-9
            @test abs(value_objective - exact_objective) < 1e-12
        end
        violation, _, _, _ = check_state(TimeRelaxation(; static, kt = 1, d_time = 2), -t_f₄)
        @test violation > 1e-3                                             # (C4) detects the wrong dynamics
        violation, λ, _, _ = check_state(TimeRelaxation(; static, kt = 1, d_time = 2), t_f₄; t_f_build = 0.3)
        @test violation < 1e-9 && λ > -1e-9                                # built at another t_f, moved to t_f₄
    end

    @testset "Time relaxation: changing t_f in place" begin
        # The model built at t_f = 0.3 and moved to t_f = 0.8 by set_time! is the model built at t_f = 0.8
        chain = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.7))
        objective = TimePolynomial(FROZEN, PauliMonomial(5, [0, 3, 0, 0, 0])) * TimePolynomial(FINAL, PauliMonomial(5, [0, 0, 3, 0, 0]))
        trelax = TimeRelaxation(static = Relaxation(L = 5, d = 2, basis = "contiguous", use_translation = true))
        function built(t_f)
            model = Model()
            _, _, info = SFC.build_time_relaxation!(model, chain, trelax, t_f, objective)
            return model, info
        end
        model, info = built(0.3)
        SFC.set_time!(info.ftc, 0.8)
        model′, info′ = built(0.8)
        function normal_form(c)
            o = constraint_object(c.ref)
            return Dict(name(v) => a for (a, v) in linear_terms(o.func) if abs(a) > 1e-14), o.set.value
        end
        @test num_variables(model) == num_variables(model′)
        @test length(info.ftc) == length(info′.ftc) > 100
        @test all(zip(info.ftc, info′.ftc)) do (c, c′)
            (f, r), (f′, r′) = normal_form(c), normal_form(c′)
            keys(f) == keys(f′) && all(abs(f[k] - f′[k]) < 1e-12 for k in keys(f)) && abs(r - r′) < 1e-12
        end
        _, _, info₀ = SFC.build_time_relaxation!(Model(), chain, trelax, 0.0, objective)
        @test length(info₀.ftc) == length(info.ftc)                        # the same constraints at t_f = 0
    end

end
