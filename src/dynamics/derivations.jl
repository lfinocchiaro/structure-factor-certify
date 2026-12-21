## -------
# Derivations on time words
#
# Two linear maps act on the algebra of TimeWords (words.jl), both as derivations (Leibniz rule):
#   - δ_F, the commutator with the Hamiltonian taken slice by slice, on the blocks of the families in F:
#       δ_F(t̃ʲ B₁⋯Bₘ) = ∑_{k : Bₖ ∈ F} t̃ʲ B₁⋯[H, Bₖ]⋯Bₘ,
#     where [H, Bₖ] is the commutator of the Pauli polynomial H with the Pauli string Bₖ, both in the family
#     of Bₖ. Each family satisfies the Pauli algebra and H is the same polynomial in every family, so this is
#     a derivation of the whole algebra. Every [H, Bₖ] is a combination of Pauli strings different from the
#     identity, so the words of δ_F(w) are in normal form: no block merges with its neighbours.
#   - 𝒟, the derivative in the rescaled time t ∈ [0, 1]: 𝒟t̃ = 1, 𝒟σ̃(0) = 𝒟σ̃(1) = 0 and 𝒟σ̃ = i t_f[H, σ̃], since
#     σ(t) = e^{iH t_f t} σ e^{-iH t_f t}. Hence 𝒟 = ∂_t̃ + i t_f δ_RUN, with ∂_t̃(t̃ʲ w) = j t̃ʲ⁻¹ w.
# The Hamiltonian is the one of the window, `get_hamiltonian(interaction, n)` (open boundaries): [H, B]
# equals the commutator with the infinite-lattice Hamiltonian only if B is supported on the inner sites
# `window_sites(system, L; edge = false)`. Use `supported_on` to check it.
# --------

"""
    CommutatorCache(H::PauliPolynomial)

The Hamiltonian `H` of the window (Hermitian: real coefficients), with a cache of the commutators [H, P] of
the Pauli strings P met so far, indexed by `unique_id(P)`.
"""
struct CommutatorCache
    H::PauliPolynomial
    cache::Dict{PauliId,PauliPolynomial}
    function CommutatorCache(H::PauliPolynomial)
        all(c -> abs(imag(c)) < ZERO_TOL, values(H.coefs)) || error("CommutatorCache: the Hamiltonian must be Hermitian (real coefficients)")
        return new(H, Dict{PauliId,PauliPolynomial}())
    end
end

"Commutator [H, P] of the Hamiltonian with the Pauli string of id `uid`, cached."
hamiltonian_commutator!(c::CommutatorCache, uid::Integer) =
    get!(() -> remove_zeros(commutator(c.H, from_monomial(pauli_from_id(c.H.n, uid)))), c.cache, uid)

# Extend the map f (TimeWord -> TimePolynomial) linearly to the polynomial p
function _extend_linearly(f, p::TimePolynomial)
    coefs = Dict{TimeWord,ComplexF64}()
    for (w, a) in p.coefs, (w′, b) in f(w).coefs
        coefs[w′] = get(coefs, w′, 0.0 + 0im) + a * b
    end
    return remove_zeros(TimePolynomial(p.n, coefs))
end

"""
    hamiltonian_derivation(c::CommutatorCache, w; families = instances(TimeFamily)) -> TimePolynomial

δ_F(w) = ∑_k B₁⋯[H, Bₖ]⋯Bₘ, the sum running over the blocks Bₖ of `w` whose family is in `families` (and
the power of t̃ unchanged). With all the families, δ(w) is the commutator [H, w] when every family is
evaluated at its own time; with `families = (RUN,)` it is the Hamiltonian part of the time derivative 𝒟.
`w` can also be a `TimePolynomial`.
"""
function hamiltonian_derivation(c::CommutatorCache, w::TimeWord; families = instances(TimeFamily))
    c.H.n == w.n || error("The word is on $(w.n) sites, but the Hamiltonian on $(c.H.n)")
    coefs = Dict{TimeWord,ComplexF64}()
    for k in eachindex(w.uids)
        w.fams[k] in families || continue
        for (uid, a) in hamiltonian_commutator!(c, w.uids[k]).coefs
            uids = copy(w.uids)
            uids[k] = uid      # not the identity, same family as Bₖ: the word stays in normal form
            w′ = TimeWord(w.n, w.tpow, copy(w.fams), uids)
            coefs[w′] = get(coefs, w′, 0.0 + 0im) + a
        end
    end
    return remove_zeros(TimePolynomial(w.n, coefs))
end

hamiltonian_derivation(c::CommutatorCache, p::TimePolynomial; families = instances(TimeFamily)) =
    _extend_linearly(w -> hamiltonian_derivation(c, w; families), p)

"""
    t_derivative(w) -> TimePolynomial

Derivative with respect to t̃ alone: ∂_t̃(t̃ʲ B₁⋯Bₘ) = j t̃ʲ⁻¹ B₁⋯Bₘ (zero for j = 0). `w` can also be a
`TimePolynomial`.
"""
t_derivative(w::TimeWord) =
    w.tpow == 0 ? TimePolynomial(w.n, Dict{TimeWord,ComplexF64}()) :
                  TimePolynomial(TimeWord(w.n, w.tpow - 1, w.fams, w.uids), w.tpow)

t_derivative(p::TimePolynomial) = _extend_linearly(t_derivative, p)

"""
    time_derivative(c::CommutatorCache, w, t_f) -> TimePolynomial

𝒟w = ∂_t̃ w + i t_f δ_RUN(w), the derivative of `w` with respect to the rescaled time t ∈ [0, 1] when the
running operators evolve as σ(t) = e^{iH t_f t} σ e^{-iH t_f t} and σ̃(0), σ̃(1) are constant. `w` can also be a
`TimePolynomial`. The two parts are `t_derivative` and `hamiltonian_derivation(c, w; families = (RUN,))`.
"""
time_derivative(c::CommutatorCache, w::Union{TimeWord,TimePolynomial}, t_f::Real) =
    t_derivative(w) + (1im * t_f) * hamiltonian_derivation(c, w; families = (RUN,))

"""
    supported_on(w, sites; families = instances(TimeFamily)) -> Bool

Whether every block of `w` whose family is in `families` acts only on the sites `sites`. With the inner
sites `window_sites(system, L; edge = false)` and `families = (RUN,)`, this says that 𝒟w is computed with
the commutator of the infinite lattice. `w` can also be a `TimePolynomial` (then every word must satisfy it).
"""
function supported_on(w::TimeWord, sites; families = instances(TimeFamily))
    allowed = falses(w.n)
    allowed[collect(sites)] .= true
    return all(zip(w.fams, w.uids)) do (fam, uid)
        fam in families || return true
        term = pauli_from_id(w.n, uid).term
        return all(s -> term[s] == 0 || allowed[s], eachindex(term))
    end
end

supported_on(p::TimePolynomial, sites; families = instances(TimeFamily)) =
    all(w -> supported_on(w, sites; families), keys(p.coefs))
