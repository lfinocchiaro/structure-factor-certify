## -----------
# Interactions
# ------------

abstract type Interaction end

"""
    interaction_range(int::Interaction) -> Int

Number of consecutive sites coupled by a single term of the Hamiltonian (1D), or linear size of the smallest
square containing a term (square lattice). Every term touching a site at distance ≥ ℓ-1 from the edges of the
window lies inside the window.
"""
interaction_range(int::Interaction) = error("Interaction range of $int has not been specified")

"Transverse-field Ising chain, H = -J ∑ Z_i Z_{i+1} + g ∑ X_i."
struct TFIM_1D_Interaction <: Interaction
    J::Float64
    g::Float64
end

interaction_range(::TFIM_1D_Interaction) = 2

"XY chain, H = J ∑ (1+γ) X_i X_{i+1} + (1-γ) Y_i Y_{i+1}."
struct XY_1D_Interaction <: Interaction
    J::Float64
    γ::Float64
end

interaction_range(::XY_1D_Interaction) = 2

"Heisenberg chain, H = (J/4) ∑ X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1}."
struct Heisenberg_1D_Interaction <: Interaction
    J::Float64
end

interaction_range(::Heisenberg_1D_Interaction) = 2

"""
Interaction on the square lattice, H = ∑_r h_r, where h_r is given by `site_terms` (the terms attached to site r).
A new model only needs a subtype and a `site_terms` method: `get_hamiltonian`, `interaction_range` and
`energy_density` follow.
"""
abstract type Square_Lattice_Interaction <: Interaction end

"Transverse-field Ising model on the square lattice, H = -J ∑_⟨ij⟩ Z_i Z_j + g ∑ X_i."
struct TFIM_2D_Interaction <: Square_Lattice_Interaction
    J::Float64
    g::Float64
end

"""
Heisenberg model on the square lattice, H = (J/4) ∑_⟨ij⟩ (X_i X_j + Y_i Y_j + Z_i Z_j) = J ∑_⟨ij⟩ S_i⋅S_j, with S = σ/2
and ⟨ij⟩ the nearest-neighbour bonds.
"""
struct Heisenberg_2D_Interaction <: Square_Lattice_Interaction
    J::Float64
end

"""
J₁-J₂ Heisenberg model on the square lattice, H = (J₁/4) ∑_⟨ij⟩ σ_i⋅σ_j + (J₂/4) ∑_⟨⟨ij⟩⟩ σ_i⋅σ_j, with ⟨ij⟩ the
nearest-neighbour bonds and ⟨⟨ij⟩⟩ the diagonal (next-nearest-neighbour) bonds. J₂ = 0 gives `Heisenberg_2D_Interaction(J₁)`.
"""
struct J1J2_2D_Interaction <: Square_Lattice_Interaction
    J1::Float64
    J2::Float64
end

## -------
# Lattices
# --------

abstract type Spin_Lattice end

"""
    Spin_Lattice_1D(local_algebra_dimension, interaction)

Infinite 1D chain of spins with nearest-neighbour `interaction`. Only qubits (`local_algebra_dimension = 2`) are supported.
"""
struct Spin_Lattice_1D <: Spin_Lattice
    local_algebra_dimension::Int
    interaction::Interaction
    Spin_Lattice_1D(lad::Int, int::Interaction) = lad != 2 ? error("Not implemented yet for non-qubits") : new(lad, int)
end

"""
    Square_Lattice_2D(local_algebra_dimension, interaction)

Infinite square lattice of spins with a square-lattice `interaction` (see `Square_Lattice_Interaction`). Site
(x, y) of an L×L window has the linear index (y-1)L + x. Only qubits (`local_algebra_dimension = 2`) are supported.
"""
struct Square_Lattice_2D <: Spin_Lattice
    local_algebra_dimension::Int
    interaction::Interaction
    Square_Lattice_2D(lad::Int, int::Interaction) = lad != 2 ? error("Not implemented yet for non-qubits") : new(lad, int)
end

"""
    num_sites(system, L) -> Int

Number of sites of the window of linear size `L`: L for a chain, L² for a square lattice.
"""
num_sites(::Spin_Lattice_1D, L::Int) = L
num_sites(::Square_Lattice_2D, L::Int) = L^2


# -----
# Convert interactions into Hamiltonians (pauli polynomials)
# -----

# Polynomial ∑ c · term from a list of (c, term) pairs (the coefficients of a repeated term add up)
function hamiltonian_from_terms(n::Int, terms::Vector{Tuple{ComplexF64,Vector{Int}}})
    coefs = Dict{PauliId,ComplexF64}()
    for (c, t) in terms
        uid = unique_id(PauliMonomial(n, t))
        coefs[uid] = get(coefs, uid, 0.0 + 0im) + c
    end
    return PauliPolynomial(n, coefs)
end

"""
    local_term(n, i, ops...) -> Vector{Int}

Pauli string on `n` sites with letters `ops` on consecutive sites starting at site `i`, identity elsewhere.
"""
local_term(n::Int, i::Int, ops::Int...) = [zeros(Int, i-1); collect(ops); zeros(Int, n-i-length(ops)+1)]

"""
    get_hamiltonian(int::Interaction, n) -> PauliPolynomial

Hamiltonian of the interaction restricted to an open chain of `n` sites, or, for a square-lattice
interaction, to the open L×L window with n = L² (all the terms lying entirely inside the window).
"""
get_hamiltonian(int::Interaction, n::Int) = error("get_hamiltonian() not implemented for Interaction $int")

function get_hamiltonian(int::TFIM_1D_Interaction, n::Int)
    terms = Tuple{ComplexF64,Vector{Int}}[]
    for i in 1:(n-1)
        push!(terms, (-int.J, local_term(n, i, 3, 3)))   # -J Z_i Z_{i+1}
    end
    for i in 1:n
        push!(terms, (int.g, local_term(n, i, 1)))       # g X_i
    end
    return hamiltonian_from_terms(n, terms)
end

function get_hamiltonian(int::XY_1D_Interaction, n::Int)
    terms = Tuple{ComplexF64,Vector{Int}}[]
    for i in 1:(n-1)
        push!(terms, (int.J*(1+int.γ), local_term(n, i, 1, 1)))   # J (1+γ) X_i X_{i+1}
        push!(terms, (int.J*(1-int.γ), local_term(n, i, 2, 2)))   # J (1-γ) Y_i Y_{i+1}
    end
    return hamiltonian_from_terms(n, terms)
end

function get_hamiltonian(int::Heisenberg_1D_Interaction, n::Int)
    terms = Tuple{ComplexF64,Vector{Int}}[]
    for i in 1:(n-1), a in 1:3
        push!(terms, (int.J/4, local_term(n, i, a, a)))           # (J/4) σ^a_i σ^a_{i+1}
    end
    return hamiltonian_from_terms(n, terms)
end


## Square lattice

"""
    site_terms(int::Square_Lattice_Interaction) -> Vector{Tuple{Float64,Vector{Tuple{Int,Int,Int}}}}

Terms h_r of the Hamiltonian H = ∑_r h_r attached to a site r, as pairs `(c, ops)`: each is the term
c ∏ σ^a_{r+(dx,dy)}, the product running over the triples `(dx, dy, a)` of `ops` (letters a = 1, 2, 3 for X, Y, Z).
"""
site_terms(int::Square_Lattice_Interaction) = error("site_terms() not implemented for Interaction $int")

site_terms(int::TFIM_2D_Interaction) = [
    (-int.J, [(0, 0, 3), (1, 0, 3)]),   # -J Z_r Z_{r+x̂}
    (-int.J, [(0, 0, 3), (0, 1, 3)]),   # -J Z_r Z_{r+ŷ}
    (int.g,  [(0, 0, 1)]),              #  g X_r
]

# (J/4) σ_r⋅σ_{r+δ} for each pair (J, δ) of `bonds`
_heisenberg_terms(bonds) = [(J/4, [(0, 0, a), (dx, dy, a)]) for (J, (dx, dy)) in bonds for a in 1:3]

site_terms(int::Heisenberg_2D_Interaction) = _heisenberg_terms(((int.J, (1, 0)), (int.J, (0, 1))))

site_terms(int::J1J2_2D_Interaction) =
    _heisenberg_terms(((int.J1, (1, 0)), (int.J1, (0, 1)), (int.J2, (1, 1)), (int.J2, (1, -1))))

function interaction_range(int::Square_Lattice_Interaction)
    span(ops, k) = maximum(op[k] for op in ops) - minimum(op[k] for op in ops)
    return 1 + maximum(max(span(ops, 1), span(ops, 2)) for (_, ops) in site_terms(int))
end

"""
    bond_offsets(int::Square_Lattice_Interaction) -> Vector{Tuple{Int,Int}}

Edges of the interaction graph, in which two sites are adjacent if a term of H with a non-zero coefficient acts on
both: the offsets δ = (dx, dy) between such sites, with both δ and -δ, sorted. Used by the `"contiguous"` basis.
"""
function bond_offsets(int::Square_Lattice_Interaction)
    offsets = Set{Tuple{Int,Int}}()
    for (c, ops) in site_terms(int), (dx1, dy1, _) in ops, (dx2, dy2, _) in ops
        iszero(c) || (dx1, dy1) == (dx2, dy2) || push!(offsets, (dx2 - dx1, dy2 - dy1))
    end
    return sort!(collect(offsets))
end

"""
    square_term(L, ops...) -> Vector{Int}

Pauli string on the L×L window with letter `a` on site (x, y) for each triple `(x, y, a)` of `ops`, identity
elsewhere. Site (x, y) has the linear index (y-1)L + x.
"""
function square_term(L::Int, ops::Tuple{Int,Int,Int}...)
    term = zeros(Int, L^2)
    for (x, y, a) in ops
        (1 ≤ x ≤ L && 1 ≤ y ≤ L) || error("Site ($x, $y) is outside the $L×$L window")
        i = (y-1)*L + x
        term[i] == 0 || error("Site ($x, $y) appears twice")
        term[i] = a
    end
    return term
end

# Pauli string of the site term `ops` placed at site (x, y) of the L×L window, or `nothing` if it leaves the window
function _place_term(L::Int, x::Int, y::Int, ops::Vector{Tuple{Int,Int,Int}})
    all(op -> 1 ≤ x + op[1] ≤ L && 1 ≤ y + op[2] ≤ L, ops) || return nothing
    return square_term(L, ((x + dx, y + dy, a) for (dx, dy, a) in ops)...)
end

function get_hamiltonian(int::Square_Lattice_Interaction, n::Int)
    L = isqrt(n)
    L^2 == n || error("n must be a perfect square for 2D lattice (n = $n)")
    terms = Tuple{ComplexF64,Vector{Int}}[]
    for y in 1:L, x in 1:L, (c, ops) in site_terms(int)
        iszero(c) && continue
        term = _place_term(L, x, y, ops)
        term === nothing || push!(terms, (c, term))
    end
    return hamiltonian_from_terms(n, terms)
end

"""
    energy_density(int::Square_Lattice_Interaction, L) -> PauliPolynomial

The terms h_r = `site_terms(int)` of one site r of the L×L window, with r chosen so that h_r is centred in the
window. For a translation-invariant state ρ, ρ(h_r) is the energy per site: with
`GS_Observable_Problem(system, energy_density(int, L))` and `use_translation = true`, the certified interval
contains the ground-state energy per site of the infinite lattice.
"""
function energy_density(int::Square_Lattice_Interaction, L::Int)
    terms = filter(t -> !iszero(first(t)), site_terms(int))
    isempty(terms) && return PauliPolynomial(L^2, Dict{PauliId,ComplexF64}())
    r = map((1, 2)) do k   # the bounding box of h_r, of width w along axis k, starts at (L-w+1)÷2 + 1
        lo, hi = extrema(op[k] for (_, ops) in terms for op in ops)
        hi - lo < L || error("The terms of one site span $(hi - lo + 1) sites along axis $k: need L ≥ $(hi - lo + 1), got L=$L")
        (L - (hi - lo)) ÷ 2 + 1 - lo
    end
    return hamiltonian_from_terms(L^2, Tuple{ComplexF64,Vector{Int}}[(c, _place_term(L, r..., ops)) for (c, ops) in terms])
end
