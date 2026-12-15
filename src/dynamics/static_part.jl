## -------
# Static part of the relaxation, for the time-dependent problems
#
# The relaxation of the time problems contains the static relaxation of ρ = b̃₀ (moment matrix, RDMs, KMS,
# stationarity, string operators), built on its own moment map so that the time moment map can wrap it.
# `build_relaxation!` builds the same constraints but keeps the moment map internal, so its first part is
# copied here.
#
# KEEP IN SYNC with `build_relaxation!` (relaxation.jl): test/dynamics.jl checks that both build the same
# model. TODO: make `build_relaxation!` call `build_static_part!` instead of keeping two copies.
# --------

"""
    build_static_part!(model, system, relax, sym_polys; with_kms, use_time_reversal = relax.use_time_reversal)
        -> (mm::MomentMap, H::PauliPolynomial, info::NamedTuple)

Add the variables and constraints of the static relaxation `relax` to `model`, exactly as `build_relaxation!`
does, and return the moment map, the Hamiltonian of the window and a summary `info` (symmetries and block
sizes, see `print_static_part`). The symmetries are those shared by the Hamiltonian and the polynomials
`sym_polys` (e.g. the Pauli strings appearing in the objective). Time reversal is used if `use_time_reversal`
and it is a symmetry of all of them.
"""
function build_static_part!(model::Model, system::Spin_Lattice, relax::Relaxation, sym_polys::Vector{PauliPolynomial};
                            with_kms::Bool, use_time_reversal::Bool = relax.use_time_reversal)
    L, d = relax.L, relax.d
    n = num_sites(system, L)
    d ≥ 1 || error("d must be ≥ 1")
    all(p -> p.n == n, sym_polys) || error("The polynomials for the symmetries must be on the $n sites of the window (L=$L)")

    H = get_hamiltonian(system.interaction, n)
    detected = detect_symmetries([H; sym_polys])
    symmetries = Symmetries(detected.time_reversal && use_time_reversal, relax.use_parity ? detected.z2 : Z2Symmetry[])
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

    info = (; symmetries, with_kms, basis_size = length(full), sizes_M, sizes_R, sizes_N, sizes_S, strings, n_stat)
    return mm, H, info
end

"Print the summary `info` of `build_static_part!`, as `build_relaxation!` does with `verbose`."
function print_static_part(system::Spin_Lattice, relax::Relaxation, info::NamedTuple)
    println("  Symmetries used  : $(info.symmetries), translation = $(relax.use_translation)")
    println("  M blocks         : $(info.sizes_M)  (full basis $(info.basis_size), $(info.symmetries.time_reversal ? "real" : "complex"))")
    isempty(info.sizes_R) || println("  RDM blocks       : ", join(("$(count(==(s), info.sizes_R)) × $s" for s in unique(info.sizes_R)), ", "),
                                     "  (rdm_shape = $(rdm_shape_label(relax.rdm_shape)))")
    if info.with_kms
        println("  N blocks         : $(info.sizes_N)  ($(nameof(typeof(relax.kms))))")
        println("  Stationarity eqs : $(info.n_stat)")
        if !isempty(info.sizes_S)
            println("  String blocks    : $(info.sizes_S)  (strings $(join(info.strings, ", ")), cuts $(string_cuts(system, relax))",
                    relax.string_joint ? ", joint)" : ")")
        end
    end
end
