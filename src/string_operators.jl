## -------
# String operators (Chadha, Scheer, Khalaf, arXiv:2606.06584), 1D chains only
#
# For a Z₂ symmetry ∏σ of H, the string S_c = ∏_{j≤c} σ_j flips every site left of the bond (c, c+1): on a
# state with a domain wall on that bond, S_c (1 - Z_c Z_{c+1})/2 removes it. Since S_c² = I and
# S_c H S_c = H + V_c with V_c local, the KMS matrix of the operators Oᵢ = S_c Pᵢ only involves local moments:
#   AnticommutatorKMS:  ρ(Oᵢ†HOⱼ) - ½ρ({H, Oᵢ†Oⱼ}) = [entry of (Pᵢ, Pⱼ)] + ρ(Pᵢ V_c Pⱼ),
#   CommutatorKMS:      twice the above, so V_c enters with weight 2.
# V_c = -2 ∑ h over the terms h of H whose restriction to the sites ≤ c is odd under ∏σ (TFIM: V_c = 2J Z_c Z_{c+1}).
# The terms of H on the left of the window are even, so V_c is exact as soon as every term crossing the bond
# lies in the window. In 2D the analogue (flip of a half-plane) has a twist on an infinite line of bonds.
#
# Validity. The condition is perturbative positivity for O = S_c Pᵢ. It holds for the ground state of every
# open chain containing the window, hence for their limits, but it is not implied by local perturbative
# positivity: an isolated domain wall of the classical Ising chain satisfies the latter and not the former.
# It is compatible with translation invariance: such limits satisfy it at every bulk cut, and so do their
# translation averages.
#
# Mixed blocks. The KMS and moment matrices over {Pᵢ} ∪ {S_c Pᵢ} also have entries ρ(S_c Q), Q local, which
# only enter homogeneous constraints (stationarity, translation): setting them to 0 is always feasible, so for
# one cut the block below is equivalent to adding the operators S_c Pᵢ to the relaxation, as in the paper.
# For several cuts, S_c S_c' = ∏_{c<j≤c'} σ_j is local, and `string_joint = true` keeps the cross entries:
# the joint block is the block of the single cut c₀ = min(cuts) over the local basis {S_{c₀} S_c Pᵢ}.
# --------

"Pauli letter σ of the Z₂ symmetry ∏σ (the letter that `sym` does not flip)."
z2_letter(sym::Z2Symmetry) = 6 - sum(sym.flipped)

"""
    string_symmetries(H) -> Vector{Z2Symmetry}

All the Z₂ symmetries ∏X, ∏Y, ∏Z of the Hamiltonian `H` (not only independent generators): each gives a
string operator ∏_{j≤c} σ_j.
"""
function string_symmetries(H::PauliPolynomial)
    terms = [pauli_from_id(H.n, uid).term for (uid, c) in H.coefs if abs(c) > ZERO_TOL]
    return [sym for sym in Z2_CANDIDATES if all(t -> z2_parity(t, sym) == 0, terms)]
end

"""
    string_cuts(system, relax) -> Vector{Int}

Cuts c requested by `relax.string_op`, each string ending on the bond between sites c and c+1: none for
`false`, the central bond c = L÷2 for `true`, the given bonds (sorted) for a vector. Every Hamiltonian term
crossing a cut must lie in the window.
"""
function string_cuts(system::Spin_Lattice, relax::Relaxation)
    op, L = relax.string_op, relax.L
    cuts = op === false ? Int[] : op === true ? [L ÷ 2] : sort(unique(op))
    isempty(cuts) && return cuts
    system isa Spin_Lattice_1D || error("string_op is only defined for 1D chains")
    ℓ = interaction_range(system.interaction)
    allowed = max(1, ℓ-1):min(L-1, L+1-ℓ)
    bad = filter(∉(allowed), cuts)
    isempty(bad) || error("String cuts $bad out of range for L=$L: the bond (c, c+1) needs c ∈ $allowed")
    return cuts
end

"""
    string_twist(H, sym, c) -> PauliPolynomial

V_c = S_c H S_c - H for the string S_c = ∏_{j≤c} σ_j of the Z₂ symmetry `sym` of `H`: minus twice the terms
of `H` whose restriction to the sites 1..c is odd under `sym`.
"""
function string_twist(H::PauliPolynomial, sym::Z2Symmetry, c::Int)
    coefs = Dict{PauliId,ComplexF64}()
    for (uid, coef) in H.coefs
        abs(coef) > ZERO_TOL || continue   # Hamiltonians may store zero coefficients (e.g. g = 0)
        z2_parity(view(pauli_from_id(H.n, uid).term, 1:c), sym) == 1 && (coefs[uid] = -2coef)
    end
    return PauliPolynomial(H.n, coefs)
end

"""
    string_segment(sym, n, c₀, c) -> PauliMonomial

S_{c₀} S_c = ∏_{c₀<j≤c} σ_j (for c₀ ≤ c), on a chain of `n` sites.
"""
function string_segment(sym::Z2Symmetry, n::Int, c₀::Int, c::Int)
    term = zeros(Int, n)
    term[(c₀+1):c] .= z2_letter(sym)
    return PauliMonomial(n, term)
end

"Weight of the twist V in the KMS entries of the string-dressed operators (see the header)."
twist_weight(::CommutatorKMS) = 2.0
twist_weight(::AnticommutatorKMS) = 1.0

"""
    add_twisted_kms_block!(mm, kms, H, V, basis) -> Vector{Int}

PSD constraint on the KMS matrix of the operators S Pᵢ, Pᵢ ∈ `basis`, for a string S with S² = I and
S H S = H + V: the KMS entry of (Pᵢ, Pⱼ) plus `twist_weight(kms)` · Pᵢ V Pⱼ. Returns the block sizes.
"""
function add_twisted_kms_block!(mm::MomentMap, kms::KMSCondition, H::PauliPolynomial, V::PauliPolynomial,
                                basis::Vector{PauliMonomial})
    P = from_monomial.(basis)
    entry = kms_entry_function(kms, H, P)
    VP = [V * Pⱼ for Pⱼ in P]   # cached V Pⱼ
    κ = twist_weight(kms)
    return add_psd_blocks!(mm, basis, (i, j) -> entry(i, j) + κ * (P[i] * VP[j]))
end

"""
    add_string_blocks!(mm, system, relax, H, inner) -> (sizes, used)

KMS blocks of the string-dressed operators S_c Pᵢ, Pᵢ ∈ `inner`, for every cut c of `string_cuts(system,
relax)` and every Z₂ symmetry of `H`: one block per cut, or a single block over all cuts if
`relax.string_joint`. Strings with a trivial or repeated twist are skipped (their block is the ordinary KMS
block, or a copy). Returns the block sizes and the names of the symmetries whose strings were used.
"""
function add_string_blocks!(mm::MomentMap, system::Spin_Lattice, relax::Relaxation, H::PauliPolynomial,
                            inner::Vector{PauliMonomial})
    sizes, used = Int[], String[]
    cuts = string_cuts(system, relax)
    isempty(cuts) && return sizes, used
    syms = string_symmetries(H)
    isempty(syms) && error("string_op needs a Z₂ symmetry ∏X, ∏Y or ∏Z of the Hamiltonian")
    seen = Set{Dict{PauliId,ComplexF64}}()   # twists already used, with the basis `inner`
    for sym in syms
        n_blocks = length(sizes)
        if relax.string_joint
            c₀ = first(cuts)
            V = string_twist(H, sym, c₀)
            isempty(V.coefs) && continue
            basis = unique(unique_id, [last(string_segment(sym, H.n, c₀, c) * P) for c in cuts for P in inner])
            append!(sizes, add_twisted_kms_block!(mm, relax.kms, H, V, basis))
        else
            for c in cuts
                V = string_twist(H, sym, c)
                (isempty(V.coefs) || V.coefs in seen) && continue
                push!(seen, V.coefs)
                append!(sizes, add_twisted_kms_block!(mm, relax.kms, H, V, inner))
            end
        end
        length(sizes) > n_blocks && push!(used, sym.name)
    end
    return sizes, used
end
