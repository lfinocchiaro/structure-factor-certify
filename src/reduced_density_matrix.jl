## -------
# Reduced density matrices
#
# For a set S of k sites, ρ_S = 2⁻ᵏ ∑_Q ρ(Q) Q ≽ 0, Q running over the 4ᵏ Pauli strings on S. Its entries
# are linear in the same moment variables as the moment matrix, so it is automatically consistent with it.
# The constraint is implied by M ≽ 0 when the basis contains every string on S, and is useful (and much
# cheaper than the equivalent 4ᵏ × 4ᵏ moment block) when S is larger than what the basis covers.
#
# The sets S are the placements in the window of one or several shapes, `rdm_shape` in `Relaxation`.
# --------

"""
    RDM_SHAPES

Named shapes of reduced density matrices, for `Relaxation(; rdm_shape = name)`: the offsets (dx, dy) of their
sites, with any origin (all dy = 0 for a shape that can be used on a chain). A new shape only needs an entry, e.g.
`StructureFactorCertify.RDM_SHAPES[:T] = [(0, 0), (1, 0), (2, 0), (1, 1)]`.
- `:plus`: a site and its four nearest neighbours (5 sites, square lattice).
"""
const RDM_SHAPES = Dict{Symbol,Vector{Tuple{Int,Int}}}(
    :plus => [(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)],
)

"""
One shape of reduced density matrix (see `Relaxation`): an `Int` k (k consecutive sites in 1D, k×k square in 2D),
a `Tuple{Int,Int}` (w, h) (rectangle of w sites along x and h along y; h = 1 in 1D), or a `Symbol`, the name of an
entry of `RDM_SHAPES`.
"""
const RDMShape = Union{Int,Tuple{Int,Int},Symbol}

"""
    rdm_shape_list(rdm_shape) -> Vector{RDMShape}

The shapes of `rdm_shape`: none for `nothing`, the elements of a vector, otherwise the single shape.
"""
rdm_shape_list(::Nothing) = RDMShape[]
rdm_shape_list(shape::RDMShape) = RDMShape[shape]
function rdm_shape_list(shapes::AbstractVector)
    for s in shapes
        s isa RDMShape || error("Invalid RDM shape $(repr(s)) in rdm_shape = $(repr(shapes)): use an Int, a Tuple{Int,Int} or a Symbol")
    end
    return RDMShape[s for s in shapes]
end
rdm_shape_list(x) = error("Invalid rdm_shape = $(repr(x)): use nothing, an Int, a Tuple{Int,Int}, a Symbol or a vector of them")

"""
    rdm_shape_label(rdm_shape) -> String

Short ASCII label of `rdm_shape`, for tables and file names: "none" for no RDM, "k" for an `Int` k, "wxh" for a
rectangle, the name of a named shape, and the labels of several shapes joined by "+" (e.g. "2+plus").
"""
function rdm_shape_label(rdm_shape)
    shapes = rdm_shape_list(rdm_shape)
    return isempty(shapes) ? "none" : join(map(_shape_label, shapes), "+")
end
_shape_label(k::Int) = string(k)
_shape_label((w, h)::Tuple{Int,Int}) = "$(w)x$(h)"
_shape_label(name::Symbol) = string(name)

function _rectangle(w::Int, h::Int)
    (w ≥ 1 && h ≥ 1) || error("RDM shape sizes must be ≥ 1, got $w×$h (rdm_shape = nothing: no RDM)")
    return [(dx, dy) for dy in 0:h-1 for dx in 0:w-1]
end

_raw_offsets(::Spin_Lattice_1D, k::Int) = _rectangle(k, 1)
_raw_offsets(::Square_Lattice_2D, k::Int) = _rectangle(k, k)
_raw_offsets(::Spin_Lattice, (w, h)::Tuple{Int,Int}) = _rectangle(w, h)
function _raw_offsets(::Spin_Lattice, name::Symbol)
    haskey(RDM_SHAPES, name) || error("Unknown RDM shape :$name: use one of $(sort!(collect(keys(RDM_SHAPES)))) or add it to RDM_SHAPES")
    return RDM_SHAPES[name]
end

"""
    rdm_offsets(system, shape::RDMShape) -> Vector{Tuple{Int,Int}}

Sites (dx, dy) of `shape`, translated so that the smallest dx and dy are 0, and sorted: two shapes are translates
of each other if and only if they have the same offsets. On a chain, all dy are 0.
"""
function rdm_offsets(system::Spin_Lattice, shape::RDMShape)
    offsets = _raw_offsets(system, shape)
    isempty(offsets) && error("RDM shape $(repr(shape)) has no sites")
    allunique(offsets) || error("RDM shape $(repr(shape)) has repeated sites")
    x0, y0 = minimum(first, offsets), minimum(last, offsets)
    offsets = sort!([(dx - x0, dy - y0) for (dx, dy) in offsets])
    system isa Spin_Lattice_1D && any(o -> o[2] != 0, offsets) &&
        error("RDM shape $(repr(shape)) is two-dimensional: not available on a chain")
    return offsets
end

"""
    rdm_placements(system, L, offsets) -> Vector{Vector{Int}}

Sites (sorted linear indices) of every translate inside the window of linear size `L` of the shape `offsets`
(from `rdm_offsets`). Empty if the shape does not fit in the window.
"""
function rdm_placements(::Spin_Lattice_1D, L::Int, offsets::Vector{Tuple{Int,Int}})
    w = maximum(first, offsets) + 1
    return [sort!([x0 + dx for (dx, _) in offsets]) for x0 in 1:L-w+1]
end

function rdm_placements(::Square_Lattice_2D, L::Int, offsets::Vector{Tuple{Int,Int}})
    w, h = maximum(first, offsets) + 1, maximum(last, offsets) + 1
    return [sort!([(y0 + dy - 1) * L + x0 + dx for (dx, dy) in offsets]) for y0 in 1:L-h+1 for x0 in 1:L-w+1]
end

# Whether a translate of the shape A is contained in the shape B (offsets from `rdm_offsets`)
function _fits_in(A::Vector{Tuple{Int,Int}}, B::Vector{Tuple{Int,Int}})
    Bset = Set(B)
    a0 = first(A)
    return any(b -> all(a -> (a[1] - a0[1] + b[1], a[2] - a0[2] + b[2]) in Bset, A), B)
end

"""
    rdm_boxes(system, L, rdm_shape, use_translation) -> Vector{Vector{Int}}

Sites (sorted linear indices) of the reduced density matrices: every placement in the window of each shape of
`rdm_shape` (see `Relaxation` and `RDMShape`). A box contained in another one is dropped, its constraint being
implied (ρ_S is a partial trace of ρ_S′ for S ⊂ S′). With translation invariance, all the placements of a shape give
the same matrix: one per shape is kept, and a shape is dropped if one of its translates is contained in another one.
"""
function rdm_boxes(system::Spin_Lattice, L::Int, rdm_shape, use_translation::Bool)
    specs = rdm_shape_list(rdm_shape)
    shapes = [rdm_offsets(system, s) for s in specs]
    for (spec, offsets) in zip(specs, shapes)
        isempty(rdm_placements(system, L, offsets)) && error("RDM shape $(repr(spec)) does not fit in the window (L=$L)")
    end
    unique!(shapes)
    if use_translation
        kept = [A for A in shapes if !any(B -> B != A && _fits_in(A, B), shapes)]
        return [first(rdm_placements(system, L, A)) for A in kept]
    else
        boxes = unique!(reduce(vcat, (rdm_placements(system, L, A) for A in shapes); init = Vector{Int}[]))
        return [S for S in boxes if !any(T -> length(T) > length(S) && issubset(S, T), boxes)]
    end
end

"""
    pauli_string_entries(letters) -> Vector{Tuple{Int,Int,ComplexF64}}

Non-zero entries (row, column, value) of the Pauli string σ_{letters[k]} ⊗ ⋯ ⊗ σ_{letters[1]} (letters 0:3 for
I, X, Y, Z; letters[1] is the rightmost factor, i.e. the lowest bit of the indices): one per column, in the row
obtained by flipping the bits of the X and Y letters. Same matrix as the `kron` of `PAULI_MATRICES`, in O(k 2ᵏ)
operations instead of O(4ᵏ).
"""
function pauli_string_entries(letters)
    k = length(letters)
    flip = sum((1 << (j-1) for j in 1:k if letters[j] in (1, 2)); init = 0)
    entries = Vector{Tuple{Int,Int,ComplexF64}}(undef, 2^k)
    for c in 0:(2^k - 1)
        r = c ⊻ flip
        v = one(ComplexF64)
        for j in 1:k
            v *= PAULI_MATRICES[letters[j]+1][((r >> (j-1)) & 1) + 1, ((c >> (j-1)) & 1) + 1]
        end
        entries[c+1] = (r + 1, c + 1, v)
    end
    return entries
end

"""
    add_rdm_constraint!(mm, box) -> Int

Constrain the reduced density matrix ρ_S on the sites `box` to be PSD (real symmetric if time reversal is
used, Hermitian otherwise). Returns its size 2ᵏ.
"""
function add_rdm_constraint!(mm::MomentMap, box::Vector{Int})
    k = length(box)
    dim = 2^k
    R_re = [zero(AffExpr) for _ in 1:dim, _ in 1:dim]   # real and imaginary parts of ρ_S
    R_im = [zero(AffExpr) for _ in 1:dim, _ in 1:dim]
    for letters in Iterators.product(fill(0:3, k)...)
        term = zeros(Int, mm.L)
        term[box] .= letters
        ρQ, _ = expectation(mm, from_monomial(PauliMonomial(mm.L, term)))   # ρ(Q) is real (Q Hermitian)
        is_zero_expr(ρQ) && continue
        for (r, c, q) in pauli_string_entries(letters)   # box[1] is the rightmost factor
            iszero(real(q)) || add_to_expression!(R_re[r, c], real(q) / dim, ρQ)
            iszero(imag(q)) || add_to_expression!(R_im[r, c], imag(q) / dim, ρQ)
        end
    end
    if mm.symmetries.time_reversal
        all(is_zero_expr, R_im) || error("Reduced density matrix on $box is not real: time-reversal reduction is invalid here")
        @constraint(mm.model, Symmetric(R_re) in PSDCone())
    else
        @constraint(mm.model, Hermitian(R_re .+ 1.0im .* R_im) in HermitianPSDCone())
    end
    return dim
end

"""
    add_rdm_constraints!(mm, system, L, rdm_shape; use_translation) -> Vector{Int}

Add the PSD constraints of the reduced density matrices on `rdm_boxes(system, L, rdm_shape, use_translation)`.
Returns their sizes (empty for `rdm_shape = nothing`).
"""
function add_rdm_constraints!(mm::MomentMap, system::Spin_Lattice, L::Int, rdm_shape; use_translation::Bool)
    return Int[add_rdm_constraint!(mm, box) for box in rdm_boxes(system, L, rdm_shape, use_translation)]
end
