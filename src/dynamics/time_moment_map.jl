## -------
# Moment map for time words
#
# A single map serves the three functionals of the relaxation (words.jl). The functional of a word
# w = t̃ʳ B₁⋯Bₘ is read off its families:
#   - with σ̃(1) blocks: b̃₁(w) = ψ(w(σ(1), σ(0)))                (then neither σ̃ nor t̃ may appear),
#   - with σ̃ blocks or t̃: ω̃(w) = ∫₀¹ dt ψ(w(t, σ(t), σ(0))),
#   - with σ̃(0) blocks only, w = t̃ʳ Q(σ̃(0)): ω̃(w) = ρ(Q)/(r+1) and b̃₁(w) = ρ(Q), with ρ = b̃₀ the static
#     functional (the consistency conditions (C2), valid for any state). Both agree at r = 0, so these words
#     are replaced by ρ whichever functional they come from.
# The moments of ω̃ and b̃₁ are complex, with ψ(w†) = conj ψ(w): the class of w and w† (and of their joint
# translates, with translation invariance) shares a real variable Re ψ and a real variable Im ψ. A class
# that contains w† together with w is real, and has no Im variable. Words odd under a Z₂ symmetry of the
# static map vanish (a unitary symmetry commuting with H maps σ(t) to σ(t) family by family).
# --------

"""
    TimeMomentMap(static::MomentMap, system, L; use_translation = false)

Lazy map from `TimeWord`s on the window of linear size `L` of `system` to affine expressions in JuMP
variables, for the functionals ρ, ω̃ and b̃₁ (see the header of `time_moment_map.jl`). The static map
`static` provides ρ, on the same window and the same model, and its Z₂ symmetries are used for the time
words too. With `use_translation`, jointly translated words share their variables (as `static` should then
do with `canonical_uid`). The variables of a class are stored under its representative, the smaller of the
translated w and w† (`canonical_word`): `re[rep]` always, `im[rep]` unless the class is real.
"""
struct TimeMomentMap <: AbstractMomentMap
    model::Model
    static::MomentMap
    system::Spin_Lattice
    L::Int
    use_translation::Bool
    re::Dict{TimeWord,VariableRef}
    im::Dict{TimeWord,VariableRef}
end

function TimeMomentMap(static::MomentMap, system::Spin_Lattice, L::Int; use_translation::Bool = false)
    static.L == num_sites(system, L) ||
        error("The static map is on $(static.L) sites, but the window has $(num_sites(system, L)) sites (L=$L)")
    return TimeMomentMap(static.model, static, system, L, use_translation,
                         Dict{TimeWord,VariableRef}(), Dict{TimeWord,VariableRef}())
end

"""
    word_functional(w) -> Symbol

Functional that evaluates the word `w`: `:b1` if it has σ̃(1) blocks, `:omega` if it has σ̃ blocks or t̃,
`:rho` otherwise (σ̃(0) blocks only, or none, and no t̃). Errors if σ̃(1) appears together with σ̃ or t̃.
Whatever the functional, a word with σ̃(0) blocks only is evaluated with ρ (`frozen_only`).
"""
function word_functional(w::TimeWord)
    if FINAL in w.fams
        (w.tpow == 0 && RUN ∉ w.fams) || error("The word $w mixes σ̃(1) with σ̃ or t̃: no functional evaluates it")
        return :b1
    end
    return (w.tpow > 0 || RUN in w.fams) ? :omega : :rho
end

"Whether `w` = t̃ʳ Q(σ̃(0)) has σ̃(0) blocks only (or none): then ψ(w) = ρ(Q)/(r+1) by (C2)."
frozen_only(w::TimeWord) = all(==(FROZEN), w.fams)

"Whether ψ(w) = 0 is enforced by a Z₂ symmetry of the static map."
vanishes_by_symmetry(tm::TimeMomentMap, w::TimeWord) = any(sym -> z2_parity(w, sym) == 1, tm.static.symmetries.z2)

"""
    canonical_word(tm, w) -> (rep::TimeWord, s::Int, real_class::Bool)

Representative of the class of `w` (with w†, and their joint translates if `tm.use_translation`):
ψ(w) = Re ψ(rep) + i s Im ψ(rep), with s = -1 if `rep` comes from w†. `real_class` if w† is in the class
of w, so that ψ(w) is real.
"""
function canonical_word(tm::TimeMomentMap, w::TimeWord)
    a, b = w, w'
    if tm.use_translation
        a, b = translate_to_origin(tm.system, tm.L, a), translate_to_origin(tm.system, tm.L, b)
    end
    a == b && return a, 1, true
    return a < b ? (a, 1, false) : (b, -1, false)
end

# Variables Re ψ(rep) and Im ψ(rep) (`nothing` for a real class), created on first call
function moment_variables!(tm::TimeMomentMap, rep::TimeWord, real_class::Bool)
    label = word_functional(rep) == :b1 ? "b₁" : "ω"
    x = get!(() -> @variable(tm.model, base_name = "Re $label[$rep]"), tm.re, rep)
    real_class && return x, nothing
    y = get!(() -> @variable(tm.model, base_name = "Im $label[$rep]"), tm.im, rep)
    return x, y
end

# Add c ψ(w) to the real and imaginary parts (re, im_)
function _add_moment!(re::AffExpr, im_::AffExpr, tm::TimeMomentMap, w::TimeWord, c::ComplexF64)
    word_functional(w)                       # errors if no functional evaluates w
    if frozen_only(w)                        # t̃ʳ Q(σ̃(0)) ↦ ρ(Q)/(r+1)   (C2)
        c /= w.tpow + 1
        if isempty(w.uids)
            add_to_expression!(re, real(c))
            add_to_expression!(im_, imag(c))
        else
            r, i = expectation(tm.static, from_monomial(pauli_from_id(w.n, only(w.uids))), c)
            add_to_expression!(re, r)
            add_to_expression!(im_, i)
        end
        return
    end
    vanishes_by_symmetry(tm, w) && return
    rep, s, real_class = canonical_word(tm, w)
    x, y = moment_variables!(tm, rep, real_class)
    # c (x + i s y) = (Re c · x - s Im c · y) + i (Im c · x + s Re c · y)
    add_to_expression!(re, real(c), x)
    add_to_expression!(im_, imag(c), x)
    if y !== nothing
        add_to_expression!(re, -s * imag(c), y)
        add_to_expression!(im_, s * real(c), y)
    end
    return
end

"""
    expectation(tm::TimeMomentMap, p::TimePolynomial, phase = 1) -> (re::AffExpr, im::AffExpr)

Real and imaginary parts of ψ(phase · p), each word being evaluated by its functional (`word_functional`).
Creates the variables of the words met for the first time.
"""
function expectation(tm::TimeMomentMap, p::TimePolynomial, phase::ComplexF64 = 1.0 + 0im)
    p.n == tm.static.L || error("The polynomial is on $(p.n) sites, but the window has $(tm.static.L) sites")
    re, im_ = zero(AffExpr), zero(AffExpr)
    for (w, c) in p.coefs
        c *= phase
        abs(c) < ZERO_TOL && continue
        _add_moment!(re, im_, tm, w, c)
    end
    return re, im_
end

"""
    has_moment(tm::TimeMomentMap, w) -> Bool

Whether ψ(w) is expressed without a new variable: a constant, a static moment that exists or vanishes, a
word odd under a symmetry, or a class whose variables exist. `w` can also be a `TimePolynomial` (then every
word must satisfy it). This is the closure rule for the differential constraints.
"""
function has_moment(tm::TimeMomentMap, w::TimeWord)
    word_functional(w)
    frozen_only(w) && return isempty(w.uids) || has_moment(tm.static, only(w.uids))
    vanishes_by_symmetry(tm, w) && return true
    return haskey(tm.re, first(canonical_word(tm, w)))
end

has_moment(tm::TimeMomentMap, p::TimePolynomial) = all(w -> has_moment(tm, w), keys(p.coefs))

# Interface of add_psd_blocks!: bases of TimeWords, entries TimePolynomials, complex PSD matrices
symmetry_sector(tm::TimeMomentMap, w::TimeWord) = Tuple(z2_parity(w, sym) for sym in tm.static.symmetries.z2)
basis_phase(::TimeMomentMap, ::TimeWord) = 1.0 + 0im
real_moment_matrices(::TimeMomentMap) = false
