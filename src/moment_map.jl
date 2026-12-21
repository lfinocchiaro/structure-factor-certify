## -------
# Moment map: Pauli string → affine expression in the moment variables
#
# One real JuMP variable ρ(Q) per distinct Pauli string Q, created only when Q first appears and
# never for strings forced to 0 by symmetry. PSD matrices are affine expressions in these variables,
# so the algebraic equalities of the moment matrix (Mᵢᵢ = 1, Mᵢⱼ ∝ Mₖₗ when PᵢPⱼ ∝ PₖPₗ) are built in.
# --------

"""
    AbstractMomentMap

Map from operators to affine expressions in the moment variables of a JuMP model, as needed by
`add_psd_blocks!`. A subtype `M` has a field `model::Model` and provides, for the operators `entry` and the
basis elements `b` it is used with:
- `expectation(mm::M, entry, phase) -> (re, im)`, the real and imaginary parts of the expectation of
  phase · entry;
- `symmetry_sector(mm::M, b)`, a label of the symmetry sector of `b` (entries between different sectors vanish);
- `basis_phase(mm::M, b)`, the phase c_b such that the PSD matrix is indexed by c_b b;
- `real_moment_matrices(mm::M)`, whether these phases make every entry real.
`MomentMap` implements it for Pauli strings.
"""
abstract type AbstractMomentMap end

"""
    MomentMap(model, L, symmetries, canonical_uid = identity)

Lazy map from Pauli strings on `L` sites to real JuMP variables `moments[uid] = ρ(Q)` of `model`.
Strings with the same `canonical_uid` (e.g. translates of each other) share the same variable.
"""
struct MomentMap <: AbstractMomentMap
    model::Model
    L::Int
    symmetries::Symmetries
    canonical_uid::Function           # uid → uid of the representative of its equivalence class
    moments::Dict{PauliId,VariableRef}   # canonical uid → ρ(Q), only for Q not forced to 0
end

MomentMap(model::Model, L::Int, symmetries::Symmetries, canonical_uid::Function = identity) =
    MomentMap(model, L, symmetries, canonical_uid, Dict{PauliId,VariableRef}())

"Tuple of Z₂ parities labelling the symmetry sector of the Pauli string `term` (or `PauliMonomial`)."
symmetry_sector(mm::MomentMap, term) = Tuple(z2_parity(term, sym) for sym in mm.symmetries.z2)
symmetry_sector(mm::MomentMap, P::PauliMonomial) = symmetry_sector(mm, P.term)

"Whether ρ(Q) = 0 is enforced by symmetry for the Pauli string `term`."
function vanishes_by_symmetry(mm::MomentMap, term)
    return (mm.symmetries.time_reversal && isodd(count_Y(term))) || any(sym -> z2_parity(term, sym) == 1, mm.symmetries.z2)
end

"Whether ρ(Q) for the Pauli string with id `uid` needs no new variable: Q = I, ρ(Q) = 0 by symmetry, or the variable exists."
has_moment(mm::MomentMap, uid::Integer) =
    uid == 0 || vanishes_by_symmetry(mm, pauli_from_id(mm.L, uid).term) || haskey(mm.moments, mm.canonical_uid(uid))

"JuMP variable ρ(Q) for the Pauli string with id `uid`, created on first call."
function moment_variable!(mm::MomentMap, uid::Integer)
    return get!(mm.moments, uid) do
        @variable(mm.model, base_name = "y[$uid]")
    end
end

"""
    expectation(mm, poly, phase = 1) -> (re::AffExpr, im::AffExpr)

Real and imaginary parts of ρ(phase · poly), as affine expressions in the moment variables.
"""
function expectation(mm::MomentMap, poly::PauliPolynomial, phase::ComplexF64 = 1.0 + 0im)
    re, im_ = zero(AffExpr), zero(AffExpr)
    for (uid, c) in poly.coefs
        c *= phase
        abs(c) < ZERO_TOL && continue
        if uid == 0   # ρ(I) = 1
            add_to_expression!(re, real(c))
            add_to_expression!(im_, imag(c))
            continue
        end
        vanishes_by_symmetry(mm, pauli_from_id(mm.L, uid).term) && continue
        y = moment_variable!(mm, mm.canonical_uid(uid))
        add_to_expression!(re, real(c), y)
        add_to_expression!(im_, imag(c), y)
    end
    return re, im_
end

"Whether the affine expression `e` is (numerically) identically zero."
is_zero_expr(e::AffExpr) = abs(constant(e)) < ZERO_TOL && all(abs(c) < ZERO_TOL for c in values(e.terms))

# Phase of the real basis element B = i^{#Y} P  (1 when time reversal is not used)
real_basis_phase(mm::MomentMap, term) = mm.symmetries.time_reversal ? (1.0im)^count_Y(term) : 1.0 + 0im

"Phase c of the element c·P indexing the PSD matrices: i^{#Y} with time reversal (real entries), else 1."
basis_phase(mm::MomentMap, P::PauliMonomial) = real_basis_phase(mm, P.term)

"Whether the PSD matrices built by `mm` are real: with time reversal, in the basis i^{#Y} P."
real_moment_matrices(mm::MomentMap) = mm.symmetries.time_reversal

"""
    add_psd_blocks!(mm::AbstractMomentMap, basis, entry) -> Vector{Int}

Constrain the matrix X[i,j] = ρ(entry(i,j)), indexed by `basis`, to be PSD, with one block per symmetry
sector. `entry(i,j)` returns the operator whose expectation is the entry, with entry(j,i) = entry(i,j)†:
a PauliPolynomial, with a basis of `PauliMonomial`s, for a `MomentMap`. In general the basis elements and
the entries can be of any types that `mm` handles (see `AbstractMomentMap`).
Returns the block sizes, largest first.
"""
function add_psd_blocks!(mm::AbstractMomentMap, basis::AbstractVector, entry::Function)
    sectors = Dict{Any,Vector{Int}}()
    for i in eachindex(basis)
        push!(get!(sectors, symmetry_sector(mm, basis[i]), Int[]), i)
    end
    real_entries = real_moment_matrices(mm)
    sizes = Int[]
    for idx in values(sectors)
        n = length(idx)
        push!(sizes, n)
        X = Matrix{real_entries ? AffExpr : GenericAffExpr{ComplexF64,VariableRef}}(undef, n, n)
        for a in 1:n, b in a:n
            i, j = idx[a], idx[b]
            phase = conj(basis_phase(mm, basis[i])) * basis_phase(mm, basis[j])
            re, im_ = expectation(mm, entry(i, j), phase)
            if real_entries
                is_zero_expr(im_) || error("Entry ($i,$j) is not real: the real-basis (time-reversal) reduction is invalid here")
                X[a, b] = X[b, a] = re
            else
                X[a, b] = re + 1.0im * im_
                X[b, a] = re - 1.0im * im_
            end
        end
        if real_entries
            @constraint(mm.model, Symmetric(X) in PSDCone())
        else
            @constraint(mm.model, Hermitian(X) in HermitianPSDCone())
        end
    end
    return sort(sizes; rev = true)
end
