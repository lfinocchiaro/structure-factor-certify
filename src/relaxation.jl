## -------
# SDP relaxation shared by all problems
#
#   (P)+(A) moment matrix   M[i,j] = ρ(Pᵢ Pⱼ) ≽ 0,  Pᵢ in the full basis (all L sites)
#   (K)     KMS matrix      N[i,j] = ρ(KMS entry) ≽ 0,  Pᵢ in the inner basis (away from the edges)
#           + stationarity  ρ([H, ·]) = 0
# --------

## KMS conditions

abstract type KMSCondition end

"""
    CommutatorKMS()

KMS matrix N[i,j] = ρ(Pᵢ[H,Pⱼ] - [H,Pᵢ]Pⱼ), with single-monomial stationarity ρ([H,Pᵢ]) = 0.
"""
struct CommutatorKMS <: KMSCondition end

"""
    AnticommutatorKMS()

KMS matrix N[i,j] = ρ(PᵢHPⱼ - ½(PᵢPⱼH + HPᵢPⱼ)), with double-monomial stationarity ρ([H,PᵢPⱼ]) = 0.
"""
struct AnticommutatorKMS <: KMSCondition end

"""
    kms_entry_function(kms, H, P::Vector{PauliPolynomial}) -> (i, j) -> PauliPolynomial

Entries of the KMS matrix indexed by the inner basis `P`.
"""
function kms_entry_function(::CommutatorKMS, H::PauliPolynomial, P::Vector{PauliPolynomial})
    C = [commutator(H, Pᵢ) for Pᵢ in P]   # cached [H, Pᵢ]
    return (i, j) -> P[i] * C[j] - C[i] * P[j]
end

function kms_entry_function(::AnticommutatorKMS, H::PauliPolynomial, P::Vector{PauliPolynomial})
    HP = [H * Pᵢ for Pᵢ in P]   # cached H Pᵢ
    PH = [Pᵢ * H for Pᵢ in P]   # cached Pᵢ H
    return (i, j) -> PH[i] * P[j] - 0.5 * (P[i] * PH[j] + HP[i] * P[j])
end

"""
    stationarity_polynomials(kms, H, inner::Vector{PauliMonomial}) -> Vector{PauliPolynomial}

Polynomials A such that the relaxation imposes ρ(A) = 0.
"""
function stationarity_polynomials(::CommutatorKMS, H::PauliPolynomial, inner::Vector{PauliMonomial})
    return [commutator(H, from_monomial(P)) for P in inner]
end

function stationarity_polynomials(::AnticommutatorKMS, H::PauliPolynomial, inner::Vector{PauliMonomial})
    products = Dict{Int,PauliMonomial}()   # distinct PᵢPⱼ, up to a phase
    for i in eachindex(inner), j in i:lastindex(inner)
        _, Q = inner[i] * inner[j]
        products[unique_id(Q)] = Q
    end
    return [commutator(H, from_monomial(Q)) for Q in values(products)]
end


## Relaxation parameters

"""
    Relaxation(; L, d, basis = "full", kms = CommutatorKMS(), rdm_shape = nothing, use_time_reversal = true,
                 use_parity = true, use_translation = false, string_op = false, string_joint = false)

Level of the hierarchy: lattice truncated to a window of linear size `L` (L sites for a chain, L×L for a
square lattice), and monomial basis `basis`:
- `"full"`: all Pauli strings of degree ≤ `d` in the window,
- `"contiguous"`: all Pauli strings supported within `d` consecutive sites (1D), or on a connected set of at
  most `d` sites of the interaction graph (2D: two sites are adjacent if a term of the Hamiltonian acts on both,
  see `bond_offsets`; nearest neighbours for the TFIM and Heisenberg models, nearest and diagonal neighbours for
  the J₁-J₂ model).
KMS condition `kms` (`CommutatorKMS()` or `AnticommutatorKMS()`).

With `rdm_shape`, the reduced density matrices ρ_S on every placement S in the window of a shape are constrained to
be PSD (2^|S| × 2^|S| matrices, see `reduced_density_matrix.jl`). A shape (`RDMShape`) is
- an `Int` k: k consecutive sites (1D) or a k×k square (2D),
- a `Tuple{Int,Int}` (w, h): a rectangle of w sites along x and h along y ((k, 1) in 1D). (2, 3) and (3, 2) are
  different shapes: `[(2, 3), (3, 2)]` gives both orientations,
- a `Symbol`: a named shape of `RDM_SHAPES`, e.g. `:plus` (a site and its four nearest neighbours, 2D),
and a vector of shapes combines them, e.g. `rdm_shape = [2, :plus]`. Default `nothing`: no RDM. The blocks implied
by larger ones are skipped (see `rdm_boxes`).

The exact symmetry reductions can be disabled for checking. `use_translation = true` restricts to
translation-invariant states.

`string_op` (1D only, with the KMS condition) adds the string operators of arXiv:2606.06584, which exclude
domain walls: for every Z₂ symmetry ∏σ of the Hamiltonian and every cut c, the KMS matrix of the operators
S_c Pᵢ, with S_c = ∏_{j≤c} σ_j and Pᵢ in the inner basis, is constrained to be PSD (see `string_operators.jl`).
`string_op = true` cuts the central bond c = L÷2; a vector lists the cuts c (bond between sites c and c+1).
With `string_joint = true`, the operators of all cuts share one PSD block (tighter, larger) instead of one
block per cut.
"""
Base.@kwdef struct Relaxation
    L::Int
    d::Int
    basis::String = "full"
    kms::KMSCondition = CommutatorKMS()
    rdm_shape::Union{Nothing,RDMShape,AbstractVector} = nothing
    use_time_reversal::Bool = true
    use_parity::Bool = true
    use_translation::Bool = false
    string_op::Union{Bool,Vector{Int}} = false
    string_joint::Bool = false
end

abstract type Abstract_Problem end

compute_bounds(pb::Abstract_Problem, relax::Relaxation; kwargs...) = error("$pb not implemented yet")


"""
    window_sites(system, L; edge = true) -> Vector{Int}

Linear indices of the sites of the window of linear size `L`. With `edge = false`, only the sites whose
coordinates all lie in ℓ:(L+1-ℓ), with ℓ = interaction_range(system.interaction), so that every
Hamiltonian term touching them is inside the window.
"""
function window_sites(system::Spin_Lattice_1D, L::Int; edge::Bool = true)
    ℓ = interaction_range(system.interaction)
    return collect(edge ? (1:L) : (ℓ:(L+1-ℓ)))
end

function window_sites(system::Square_Lattice_2D, L::Int; edge::Bool = true)
    ℓ = interaction_range(system.interaction)
    r = edge ? (1:L) : (ℓ:(L+1-ℓ))
    return [(y-1)*L + x for y in r for x in r]
end

"""
    local_boxes(system::Spin_Lattice_1D, L, sites, d) -> Vector{Vector{Int}}

All segments of `d` consecutive sites of the chain window, intersected with `sites`. Used for the 1D contiguous
basis (the reduced density matrices use `rdm_boxes`).
"""
function local_boxes(::Spin_Lattice_1D, L::Int, sites::Vector{Int}, d::Int)
    return [filter(s -> x0 ≤ s < x0 + d, sites) for x0 in 1:L]
end

"""
    local_supports(system, L, sites, d) -> Vector{Vector{Int}}

Supports of the `"contiguous"` basis among `sites`: the non-empty subsets of the segments of `d` consecutive
sites (1D, sorted by size then sites), or the connected sets of at most `d` sites of the interaction graph (2D,
see `connected_sets` and `bond_offsets`).
"""
function local_supports(system::Spin_Lattice_1D, L::Int, sites::Vector{Int}, d::Int)
    supports = Set{Vector{Int}}()
    for box in local_boxes(system, L, sites, d), k in 1:length(box), locs in combinations(box, k)
        push!(supports, locs)
    end
    return sort!(collect(supports); by = locs -> (length(locs), locs))
end


"""
    connected_sets(L, d, sites; offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)])

Return all connected sets of size ≤ d of nodes in an L×L grid (nodes 1..L², node (x, y) has index (y-1)L + x),
in which node (x, y) is adjacent to (x, y) + δ for each δ of `offsets` (default: 4-neighbourhood; `offsets` must
contain -δ along with δ), using only the nodes in `sites` (connectivity within `sites`). Each set is returned
exactly once, as a Vector{Int} (not sorted).
Redelmeier's algorithm (Redelmeier, Discrete Math. 36, 1981).
"""
function connected_sets(L::Int, d::Int, sites::Vector{Int}; offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)])
    N = L * L
    d < 1 && return Vector{Vector{Int}}()
    all(δ -> (-δ[1], -δ[2]) in offsets, offsets) || error("The offsets $offsets do not define an undirected graph")
    allowed = falses(N)
    allowed[collect(sites)] .= true

    # Precompute neighbor lists
    nbrs = Vector{Vector{Int}}(undef, N)
    for v in 1:N
        x, y = (v - 1) % L + 1, (v - 1) ÷ L + 1
        nbrs[v] = [(y + dy - 1) * L + x + dx for (dx, dy) in offsets
                   if 1 ≤ x + dx ≤ L && 1 ≤ y + dy ≤ L && allowed[(y + dy - 1) * L + x + dx]]
    end

    reached = falses(N)
    S = Int[]
    results = Vector{Vector{Int}}()

    # `untried` is consumed (pop!) here, so callers must pass a copy they don't reuse.
    function grow!(untried::Vector{Int}, root::Int)
        while !isempty(untried)
            u = pop!(untried)              # u stays marked: excluded from later siblings
            push!(S, u)
            push!(results, copy(S))
            if length(S) < d
                new = [w for w in nbrs[u] if w > root && !reached[w]]
                reached[new] .= true
                grow!(vcat(untried, new), root)   # vcat allocates a fresh vector
                reached[new] .= false             # backtrack
            end
            pop!(S)
        end
    end

    for root in 1:N
        allowed[root] || continue
        reached[root] = true
        push!(S, root)
        push!(results, copy(S))            # size-1 set
        if d > 1
            new = [w for w in nbrs[root] if w > root]
            reached[new] .= true
            grow!(copy(new), root)         # copy: `new` is needed intact for unmarking
            reached[new] .= false
        end
        pop!(S)
        reached[root] = false
    end
    return results
end

function local_supports(system::Square_Lattice_2D, L::Int, sites::Vector{Int}, d::Int)
    return connected_sets(L, d, sites; offsets = bond_offsets(system.interaction))
end

"""
    monomial_supports(system, L, sites, d, basis) -> Vector{Vector{Int}}

Supports (sorted lists of sites among `sites`) of the non-identity monomials of the basis:
all sets of ≤ `d` sites for `"full"`, `local_supports(system, L, sites, d)` for `"contiguous"`.
"""
function monomial_supports(system::Spin_Lattice, L::Int, sites::Vector{Int}, d::Int, basis::String)
    if basis == "full"
        return [locs for k in 1:min(d, length(sites)) for locs in combinations(sites, k)]
    elseif basis == "contiguous"
        return local_supports(system, L, sites, d)
    else
        error("Unknown basis \"$basis\": use \"full\" or \"contiguous\"")
    end
end

"""
    build_monomial_basis(system, L, d; edge = true, basis = "full") -> Vector{PauliMonomial}

Pauli strings with supports `monomial_supports(system, L, window_sites(system, L; edge), d, basis)`,
identity first.
"""
function build_monomial_basis(system::Spin_Lattice, L::Int, d::Int; edge::Bool = true, basis::String = "full")
    system.local_algebra_dimension == 2 || error("Not implemented") # Assert qubits
    n = num_sites(system, L)
    monomials = [PauliMonomial(n, zeros(Int, n))]
    for locs in monomial_supports(system, L, window_sites(system, L; edge), d, basis), ops in Iterators.product(fill(1:3, length(locs))...)
        term = zeros(Int, n)
        term[locs] .= ops
        push!(monomials, PauliMonomial(n, term))
    end
    return monomials
end


"""
    build_relaxation!(model, system, relax, objective; with_kms, verbose) -> AffExpr

Add the moment variables and the PSD (and, if `with_kms`, KMS and stationarity) constraints of the
relaxation to `model`. Returns ρ(objective) as an affine expression.
"""
function build_relaxation!(model::Model, system::Spin_Lattice, relax::Relaxation, objective::PauliPolynomial;
                           with_kms::Bool, verbose::Bool)
    L, d = relax.L, relax.d
    n = num_sites(system, L)
    d ≥ 1 || error("d must be ≥ 1")
    objective.n == n || error("The objective is defined on $(objective.n) sites, but the relaxation window has $n sites (L=$L)")
    t0 = time()

    H = get_hamiltonian(system.interaction, n)
    detected = detect_symmetries([H, objective])
    symmetries = Symmetries(detected.time_reversal && relax.use_time_reversal, relax.use_parity ? detected.z2 : Z2Symmetry[])
    canonical_uid = relax.use_translation ?
        (uid -> unique_id(PauliMonomial(n, translate_to_origin(system, L, pauli_from_id(n, uid).term)))) : identity
    mm = MomentMap(model, n, symmetries, canonical_uid)

    # (P)+(A) moment matrix M[i,j] = ρ(Pᵢ Pⱼ)
    full = build_monomial_basis(system, L, d; edge = true, basis = relax.basis)
    sizes_M = add_psd_blocks!(mm, full, (i, j) -> begin
        phase, Q = full[i] * full[j]
        from_monomial(Q, phase)
    end)

    # (R) reduced density matrices ρ_S ≽ 0
    sizes_R = add_rdm_constraints!(mm, system, L, relax.rdm_shape; relax.use_translation)

    # (K) KMS matrix and stationarity
    sizes_N, sizes_S, strings, n_stat = Int[], Int[], String[], 0
    if with_kms
        ℓ = interaction_range(system.interaction)
        L ≥ 2ℓ-1 || error("L=$L too small for interaction range ℓ=$ℓ. Need L ≥ $(2ℓ-1).")
        inner = build_monomial_basis(system, L, d; edge = false, basis = relax.basis)
        sizes_N = add_psd_blocks!(mm, inner, kms_entry_function(relax.kms, H, from_monomial.(inner)))
        for A in stationarity_polynomials(relax.kms, H, inner), e in expectation(mm, A)
            is_zero_expr(e) && continue
            @constraint(model, e == 0)
            n_stat += 1
        end
        # (S) KMS matrices of the string-dressed operators S_c Pᵢ (string_operators.jl)
        sizes_S, strings = add_string_blocks!(mm, system, relax, H, inner)
    elseif !isempty(string_cuts(system, relax))
        @warn "string_op is ignored without the KMS condition (e.g. GS_Energy_Problem)"
    end

    n_moments = length(mm.moments)
    obj, obj_im = expectation(mm, objective)
    length(mm.moments) == n_moments || error("The objective contains Pauli strings that do not appear in the relaxation (increase d or L)")
    is_zero_expr(obj_im) || @warn "Objective has a non-zero imaginary part; using its real part"

    if verbose
        println("  Symmetries used  : $symmetries, translation = $(relax.use_translation)")
        println("  Moment variables : $(length(mm.moments))")
        println("  M blocks         : $sizes_M  (full basis $(length(full)), $(symmetries.time_reversal ? "real" : "complex"))")
        isempty(sizes_R) || println("  RDM blocks       : ", join(("$(count(==(s), sizes_R)) × $s" for s in unique(sizes_R)), ", "),
                                    "  (rdm_shape = $(rdm_shape_label(relax.rdm_shape)))")
        if with_kms
            println("  N blocks         : $sizes_N  ($(nameof(typeof(relax.kms))))")
            println("  Stationarity eqs : $n_stat")
            if !isempty(sizes_S)
                println("  String blocks    : $sizes_S  (strings $(join(strings, ", ")), cuts $(string_cuts(system, relax))",
                        relax.string_joint ? ", joint)" : ")")
            end
        end
        @printf("  Model built in %.2f s\n", time() - t0)
    end
    return obj
end


"Warn if the last solve of `model` did not terminate properly."
function check_status(model::Model, label::String)
    st = termination_status(model)
    st in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.SLOW_PROGRESS) || @warn "Solver status for $label: $st (result may be unreliable)"
end

"""
    optimize_objective!(model, sense, obj, label) -> Float64

Optimise `obj` in direction `sense` (MIN_SENSE or MAX_SENSE) and return the optimal value.
"""
function optimize_objective!(model::Model, sense::MOI.OptimizationSense, obj::AffExpr, label::String)
    @objective(model, sense, obj)
    optimize!(model)
    check_status(model, label)
    return objective_value(model)
end
