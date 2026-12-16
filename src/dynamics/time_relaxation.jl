## -------
# Relaxation of two-time ground-state problems
#
# Time is rescaled to t ∈ [0, 1], σ(t) = e^{iH t_f t} σ e^{-iH t_f t}, and the relaxation has three functionals (see
# words.jl and time_moment_map.jl): ρ = b̃₀ on σ̃(0), ω̃ on (t̃, σ̃, σ̃(0)) and b̃₁ on (σ̃(1), σ̃(0)). With P
# running over the Pauli strings of the time basis on the inner sites of the window (where 𝒟 is exact),
# and Q over those on the whole window:
#   (C1) Γ[ω̃] = (ω̃(uᵢ†uⱼ)) ≽ 0, uᵢ ∈ {t̃ʳ P(σ̃)} ∪ {t̃ʳ Q(σ̃(0)), Q ≠ I}, r ≤ kt,
#        Γ[b̃₁] = (b̃₁(vᵢ†vⱼ)) ≽ 0, vᵢ ∈ {P(σ̃(1))} ∪ {Q(σ̃(0)), Q ≠ I};
#   (C2) ω̃(t̃ʳ Q(σ̃(0))) = ρ(Q)/(r+1), b̃₁(Q(σ̃(0))) = ρ(Q): built into the moment map;
#   (C3) (ω̃(uᵢ†(t̃ - t̃²)uⱼ)) ≽ 0, uᵢ in the basis of Γ[ω̃] with r ≤ kt - 1;
#   (C4) ω̃(𝒟(t̃ʲ w)) = b̃₁(w|σ̃→σ̃(1)) - δ_{j0} ρ(w|σ̃→σ̃(0)), for the words w of the entries of Γ[ω̃] (without
#        t̃) and j ≤ 2kt, imposed only when every word of the equation already has a moment (closure rule).
#        t_f enters only as the coefficient of the i t_f δ part of 𝒟, so the model at another t_f is obtained by
#        changing these coefficients (`set_time!`);
#   (C5) the static relaxation of ρ (moment matrix, KMS, stationarity, RDMs, strings): build_static_part!.
# The optional constraints of the plan (stationary marginals, KMS of mixed words) are not included.
# --------

"""
    TimeRelaxation(; static, kt = 1, d_time = 2, t_localizing = true, time_reversal = false)
    TimeRelaxation(; static, kt = 1, time_basis, t_localizing = true, time_reversal = false)

Level of the relaxation of two-time ground-state problems (see the header of `time_relaxation.jl`):
- `static::Relaxation`: the static relaxation of ρ (window `L`, moment basis, KMS, RDMs, strings,
  translation invariance, parity). Its `use_time_reversal` is ignored, see `time_reversal`.
- `kt`: highest power of t̃ in the basis of Γ[ω̃].
- `time_basis`: the Pauli strings of the time bases, for every family, as a `MomentBasis` (e.g. `Contiguous(2)`
  or `[Full(2), Contiguous(3)]`, see `BasisSpec`). The strings of σ̃ and σ̃(1) lie on the inner sites of the
  window, where the time derivative is exact; those of σ̃(0) on the whole window.
- `d_time`, in place of `time_basis`: the families of the static basis with degree `d_time`,
  `with_degree(static.basis, d_time)` (e.g. `Contiguous(d_time)` for a `Contiguous(d)` static basis). This is
  the default, with `d_time = 2`.
- `t_localizing`: impose the time-localizing matrix (C3).
- `time_reversal`: reduce ρ by time reversal (real static moment matrices). This assumes that the ground
  state is invariant under time reversal (e.g. unique, with a real Hamiltonian): unlike for the static
  problems, the symmetrisation argument does not extend to ω̃ and b̃₁. Off by default.
"""
struct TimeRelaxation
    static::Relaxation
    kt::Int
    time_basis::MomentBasis
    t_localizing::Bool
    time_reversal::Bool
end

function TimeRelaxation(; static::Relaxation, kt = 1, d_time = nothing, time_basis = nothing, t_localizing = true,
                        time_reversal = false)
    if time_basis === nothing
        time_basis = with_degree(static.basis, something(d_time, 2))
    else
        d_time === nothing || error("TimeRelaxation: give d_time or time_basis, not both")
        time_basis = moment_basis(time_basis, nothing)   # checks it is a non-empty MomentBasis
    end
    return TimeRelaxation(static, kt, time_basis, t_localizing, time_reversal)
end

# t̃ᵏ w
_tshift(w::TimeWord, k::Int) = TimeWord(w.n, w.tpow + k, w.fams, w.uids)
# w without its power of t̃
_untimed(w::TimeWord) = _tshift(w, -w.tpow)

"""
    time_bases(system, trelax) -> (omega, b1, localizing)

Bases (vectors of `TimeWord`s) of Γ[ω̃], Γ[b̃₁] and of the time-localizing matrix (C3), identity first.
"""
function time_bases(system::Spin_Lattice, trelax::TimeRelaxation)
    relax = trelax.static
    trelax.kt ≥ 0 || error("kt must be ≥ 0")
    run = build_monomial_basis(system, relax.L, trelax.time_basis; edge = false)        # identity first
    frozen = build_monomial_basis(system, relax.L, trelax.time_basis; edge = true)[2:end]
    omega(rmax) = [[TimeWord(RUN, P; tpow = r) for r in 0:rmax for P in run];
                   [TimeWord(FROZEN, Q; tpow = r) for r in 0:rmax for Q in frozen]]
    b1 = [[TimeWord(FINAL, P) for P in run]; [TimeWord(FROZEN, Q) for Q in frozen]]
    return omega(trelax.kt), b1, (trelax.kt ≥ 1 ? omega(trelax.kt - 1) : TimeWord[])
end

# Entries uᵢ† t̃ᵏ uⱼ (k = 0) or uᵢ†(t̃ - t̃²)uⱼ (localizing) of the matrices indexed by `basis`
function _gram_entry(basis::Vector{TimeWord})
    return (i, j) -> begin
        phase, w = basis[i]' * basis[j]
        TimePolynomial(w, phase)
    end
end

function _localizing_entry(basis::Vector{TimeWord})
    return (i, j) -> begin
        phase, w = basis[i]' * basis[j]
        TimePolynomial(w.n, Dict(_tshift(w, 1) => phase, _tshift(w, 2) => -phase))
    end
end

"""
    differential_constraint_parts(cache, w, j) -> (F₀::TimePolynomial, F₁::TimePolynomial)

The fundamental theorem of calculus ∫₀¹ dt d/dt[tʲ w(t)] = w(1) - δ_{j0} w(0), for a word `w` of σ̃ and σ̃(0)
without t̃, is the constraint ψ(F₀ + t_f F₁) = 0 (C4), with
    F₀ = ∂_t̃(t̃ʲ w) - w|σ̃→σ̃(1) + δ_{j0} w|σ̃→σ̃(0),    F₁ = i t̃ʲ δ_RUN(w),
since 𝒟 = ∂_t̃ + i t_f δ_RUN. Only the coefficient t_f of F₁ depends on the time.
"""
function differential_constraint_parts(cache::CommutatorCache, w::TimeWord, j::Int)
    (w.tpow == 0 && FINAL ∉ w.fams) || error("The fundamental theorem of calculus applies to words of σ̃, σ̃(0) without t̃, not to $w")
    tw = _tshift(w, j)
    F₀ = t_derivative(tw) - retag(TimePolynomial(w), RUN => FINAL)
    j == 0 && (F₀ = F₀ + retag(TimePolynomial(w), RUN => FROZEN))
    F₁ = 1im * hamiltonian_derivation(cache, tw; families = (RUN,))
    return F₀, F₁
end

"F₀ + t_f F₁ = 𝒟(t̃ʲ w) - w|σ̃→σ̃(1) + δ_{j0} w|σ̃→σ̃(0): ψ(F) = 0 is the constraint (C4) (see `differential_constraint_parts`)."
function differential_constraint(cache::CommutatorCache, w::TimeWord, j::Int, t_f::Real)
    F₀, F₁ = differential_constraint_parts(cache, w, j)
    return F₀ + t_f * F₁
end

"""
    DifferentialConstraint(ref, e₀, e₁)

A constraint (C4) of the model, e₀ + t_f e₁ = 0, with e₀ and e₁ the real (or imaginary) parts of ψ(F₀) and
ψ(F₁) (`differential_constraint_parts`). `set_time!` changes t_f in place.
"""
struct DifferentialConstraint
    ref::ConstraintRef
    e₀::AffExpr
    e₁::AffExpr
end

"""
    set_time!(constraints::Vector{DifferentialConstraint}, t_f)

Set the time of the constraints (C4) to t_f, by changing their coefficients: the model is then the relaxation
at time t_f (every other constraint, and the set of constraints (C4), are independent of t_f).
"""
function set_time!(constraints::Vector{DifferentialConstraint}, t_f::Real)
    for c in constraints
        e = c.e₀ + t_f * c.e₁
        for v in union(keys(c.e₀.terms), keys(c.e₁.terms))
            set_normalized_coefficient(c.ref, v, get(e.terms, v, 0.0))
        end
        set_normalized_rhs(c.ref, -constant(e))
    end
    return constraints
end

"""
    add_differential_constraints!(tm, cache, t_f, candidates, inner, jmax) -> Vector{DifferentialConstraint}

Impose (C4), ψ(F₀ + t_f F₁) = 0 (real and imaginary parts, `differential_constraint_parts`), for the words `w`
of `candidates` and 0 ≤ j ≤ `jmax`: once per class of w (w†, and translates), on an instance whose running
blocks lie on the sites `inner`, and only if every word of F₀ and F₁ already has a moment (closure rule; it
is applied to both parts, so that the constraints are the same at every t_f). Words without running blocks
give trivial equations and are skipped.
"""
function add_differential_constraints!(tm::TimeMomentMap, cache::CommutatorCache, t_f::Real, candidates, inner, jmax::Int)
    constraints = DifferentialConstraint[]
    done = Set{TimeWord}()
    for w in sort!(collect(candidates))
        RUN in w.fams || continue                                    # 𝒟 acts on t̃ only: 0 = 0
        vanishes_by_symmetry(tm, w) && continue                       # every term vanishes
        supported_on(w, inner; families = (RUN,)) || continue        # 𝒟w would miss terms of H outside the window
        key = first(canonical_word(tm, w))
        key in done && continue
        push!(done, key)
        for j in 0:jmax
            F₀, F₁ = differential_constraint_parts(cache, w, j)
            (has_moment(tm, F₀) && has_moment(tm, F₁)) || continue
            (re₀, im₀), (re₁, im₁) = expectation(tm, F₀), expectation(tm, F₁)
            for (e₀, e₁) in ((re₀, re₁), (im₀, im₁))
                is_zero_expr(e₀) && is_zero_expr(e₁) && continue
                ref = @constraint(tm.model, e₀ + t_f * e₁ == 0)
                push!(constraints, DifferentialConstraint(ref, e₀, e₁))
            end
        end
    end
    return constraints
end

"""
    build_time_relaxation!(model, system, trelax, t_f, objective::TimePolynomial; verbose = false)
        -> ((re, im), tm::TimeMomentMap, info::NamedTuple)

Add the variables and constraints (C1)–(C5) of the relaxation `trelax` at time t_f to `model` (see the
header of `time_relaxation.jl`), and return the real and imaginary parts of ψ(objective) as affine
expressions, the time moment map and a summary `info`: block sizes, and the constraints (C4) `info.ftc`,
the only ones that depend on t_f (`set_time!(info.ftc, t_f′)` turns the model into the relaxation at t_f′). The
set of constraints does not depend on t_f. The Z₂ symmetries are those of the Hamiltonian under
which every word of `objective` is even. Errors if the objective contains words absent from the relaxation.
"""
function build_time_relaxation!(model::Model, system::Spin_Lattice, trelax::TimeRelaxation, t_f::Real,
                                objective::TimePolynomial; verbose::Bool = false)
    relax = trelax.static
    n = num_sites(system, relax.L)
    objective.n == n || error("The objective is defined on $(objective.n) sites, but the relaxation window has $n sites (L=$(relax.L))")
    t0 = time()

    # (C5) static part. Symmetries: the parity of a word is that of the product of its blocks
    sym_polys = [from_monomial(last(collapse(_untimed(w)))) for w in keys(objective.coefs)]
    mm, H, static_info = build_static_part!(model, system, relax, sym_polys; with_kms = true,
                                            use_time_reversal = trelax.time_reversal)
    tm = TimeMomentMap(mm, system, relax.L; use_translation = relax.use_translation)

    # (C1) moment matrices of ω̃ and b̃₁, (C3) time-localizing matrix
    omega, b1, localizing = time_bases(system, trelax)
    sizes_omega = add_psd_blocks!(tm, omega, _gram_entry(omega))
    sizes_b1 = add_psd_blocks!(tm, b1, _gram_entry(b1))
    sizes_loc = trelax.t_localizing && !isempty(localizing) ? add_psd_blocks!(tm, localizing, _localizing_entry(localizing)) : Int[]

    # (C4) fundamental theorem of calculus, on the words of Γ[ω̃]
    candidates = Set(_untimed(last(u' * v)) for u in omega for v in omega)
    inner = window_sites(system, relax.L; edge = false)
    ftc = add_differential_constraints!(tm, CommutatorCache(H), t_f, candidates, inner, 2 * trelax.kt)

    n_variables = num_variables(model)
    re, im_ = expectation(tm, objective)
    num_variables(model) == n_variables ||
        error("The objective contains words that do not appear in the relaxation (enlarge the time basis, kt or L)")

    info = (; static = static_info, basis_omega = length(omega), basis_b1 = length(b1), basis_loc = length(localizing),
            sizes_omega, sizes_b1, sizes_loc, ftc, n_static_moments = length(mm.moments),
            n_time_moments = length(tm.re) + length(tm.im), build_time = time() - t0)
    verbose && print_time_relaxation(system, trelax, t_f, info)
    return (re, im_), tm, info
end

"Print the summary `info` of `build_time_relaxation!`."
function print_time_relaxation(system::Spin_Lattice, trelax::TimeRelaxation, t_f::Real, info::NamedTuple)
    println("  Static part (ρ), time reversal = $(trelax.time_reversal):")
    print_static_part(system, trelax.static, info.static)
    println("  Time part, t_f = $t_f, kt = $(trelax.kt), time basis $(basis_label(trelax.time_basis)):")
    println("  Γ[ω̃] blocks      : $(info.sizes_omega)  (basis $(info.basis_omega), complex)")
    println("  Γ[b̃₁] blocks     : $(info.sizes_b1)  (basis $(info.basis_b1), complex)")
    isempty(info.sizes_loc) || println("  (C3) blocks      : $(info.sizes_loc)  (basis $(info.basis_loc))")
    println("  (C4) equations   : $(length(info.ftc))")
    println("  Moment variables : $(info.n_static_moments) static, $(info.n_time_moments) time (real parts and imaginary parts)")
    @printf("  Model built in %.2f s\n", info.build_time)
end
