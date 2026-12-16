## -------
# Two-time correlator
#
# Bounds on the ground-state correlator f(x, t_f) = ⟨σᵃ₀(0) σᵇₓ(t_f)⟩ of a chain, with σ(t_f) = e^{iH t_f} σ e^{-iH t_f},
# from the relaxation of `time_relaxation.jl`, where f(x, t_f) = b̃₁(σᵃ₀(σ̃(0)) σᵇₓ(σ̃(1))). f is complex: the real
# and imaginary parts are bounded separately (Im f = ⟨[σᵃ₀, σᵇₓ(t_f)]⟩/2i is the response function).
# --------

"""
    TwoTimeCorrelator_Problem(system, x, t_f; a = 3, b = 3)

Bounds on the real and imaginary parts of f(x, t_f) = ⟨σᵃ₀(0) σᵇₓ(t_f)⟩ in the ground state of the chain `system`,
with σ(t_f) = e^{iH t_f} σ e^{-iH t_f} and σ¹, σ², σ³ = X, Y, Z.
"""
struct TwoTimeCorrelator_Problem{T<:Spin_Lattice_1D} <: Abstract_Problem
    system::T
    x::Int
    t_f::Float64
    a::Int
    b::Int
    function TwoTimeCorrelator_Problem(system::T, x::Integer, t_f::Real; a::Integer = 3, b::Integer = 3) where {T<:Spin_Lattice_1D}
        (a in 1:3 && b in 1:3) || error("a and b must be 1, 2 or 3 (X, Y, Z)")
        return new{T}(system, x, t_f, a, b)
    end
end

"""
    correlator_sites(system, L, x) -> (s₀, sₓ)

Sites of σᵃ₀(0) and σᵇₓ(t_f) in the window of `L` sites: the final-time operators live on the inner sites, so
sₓ = s₀ + x must be inner, and s₀ can be any site. Among the placements, the most central one (with
translation invariance, they are all equivalent).
"""
function correlator_sites(system::Spin_Lattice_1D, L::Int, x::Int)
    inner = window_sites(system, L; edge = false)
    placements = [(s, s + x) for s in 1:L if (s + x) in inner]
    isempty(placements) && error("|x| = $(abs(x)) is too large for the window L = $L (σₓ must be on an inner site): increase L")
    centre = (L + 1) / 2
    return argmin(p -> abs((p[1] + p[2]) / 2 - centre), placements)
end

"The objective σᵃ_{s₀}(σ̃(0)) σᵇ_{sₓ}(σ̃(1)) of `prob` on the window of linear size `L`."
function two_time_objective(prob::TwoTimeCorrelator_Problem, L::Int)
    n = num_sites(prob.system, L)
    s₀, sₓ = correlator_sites(prob.system, L, prob.x)
    σ(a, s) = PauliMonomial(n, [i == s ? a : 0 for i in 1:n])
    return TimePolynomial(FROZEN, σ(prob.a, s₀)) * TimePolynomial(FINAL, σ(prob.b, sₓ))
end

# Lower and upper bounds on the affine expression e over the feasible set of `model` (no solve if e is constant)
function expression_bounds!(model::Model, e::AffExpr, label::String)
    all(c -> abs(c) < ZERO_TOL, values(e.terms)) && return (constant(e), constant(e))
    return (optimize_objective!(model, MIN_SENSE, e, "lower bound on $label"),
            optimize_objective!(model, MAX_SENSE, e, "upper bound on $label"))
end

"""
    compute_bounds(prob::TwoTimeCorrelator_Problem, trelax::TimeRelaxation; optimizer, verbose = true)
        -> (((Re_min, Re_max), (Im_min, Im_max)), model)

Minimise and maximise the real and imaginary parts of f(x, t_f) over the relaxation `trelax` (four solves of
one model), solved with `optimizer`.
"""
function compute_bounds(prob::TwoTimeCorrelator_Problem, trelax::TimeRelaxation; optimizer, verbose::Bool = true)
    relax = trelax.static
    letter(a) = "XYZ"[a]
    verbose && println("── Two-time correlator ⟨$(letter(prob.a))₀(0) $(letter(prob.b))ₓ(t_f)⟩, x = $(prob.x), t_f = $(prob.t_f), ",
                       "$(prob.system.interaction), L=$(relax.L), $(basis_label(relax.basis)), kt=$(trelax.kt), ",
                       "time basis $(basis_label(trelax.time_basis)) ──")
    model = Model(optimizer)
    verbose || set_silent(model)
    (re, im_), _, _ = build_time_relaxation!(model, prob.system, trelax, prob.t_f, two_time_objective(prob, relax.L); verbose)
    re_bounds = expression_bounds!(model, re, "Re f")
    im_bounds = expression_bounds!(model, im_, "Im f")
    verbose && @printf("  Certified bounds: %.7f ≤ Re f ≤ %.7f,  %.7f ≤ Im f ≤ %.7f\n",
                       re_bounds[1], re_bounds[2], im_bounds[1], im_bounds[2])
    return (re_bounds, im_bounds), model
end

"""
    compute_time_sweep(prob::TwoTimeCorrelator_Problem, trelax, t_f_list; optimizer, verbose = true)
        -> ((re_bounds, im_bounds), model)

Bounds on Re f(x, t_f) and Im f(x, t_f) for every t_f of `t_f_list` (`prob.t_f` is ignored): `re_bounds[k]` and
`im_bounds[k]` are the pairs (min, max) at `t_f_list[k]`. The relaxation is built once; from one t_f to the next only
the coefficients of the constraints (C4) change (`set_time!`). The solver log is silenced; with `verbose`,
one line per t_f is printed. If given, `callback(t_f, re_bounds[k], im_bounds[k])` is called as soon as the
bounds at t_f are known (e.g. to write them to a file).
"""
function compute_time_sweep(prob::TwoTimeCorrelator_Problem, trelax::TimeRelaxation, t_f_list::AbstractVector{<:Real};
                            optimizer, verbose::Bool = true, callback = nothing)
    isempty(t_f_list) && error("No time t_f to compute")
    relax = trelax.static
    letter(a) = "XYZ"[a]
    verbose && println("── Two-time correlator ⟨$(letter(prob.a))₀(0) $(letter(prob.b))ₓ(t_f)⟩, x = $(prob.x), $(length(t_f_list)) times, ",
                       "$(prob.system.interaction), L=$(relax.L), $(basis_label(relax.basis)), kt=$(trelax.kt), ",
                       "time basis $(basis_label(trelax.time_basis)) ──")
    model = Model(optimizer)
    set_silent(model)
    (re, im_), _, info = build_time_relaxation!(model, prob.system, trelax, first(t_f_list), two_time_objective(prob, relax.L); verbose)
    verbose && flush(stdout)
    re_bounds, im_bounds = NTuple{2,Float64}[], NTuple{2,Float64}[]
    for t_f in t_f_list
        set_time!(info.ftc, t_f)
        elapsed = @elapsed begin
            push!(re_bounds, expression_bounds!(model, re, "Re f at t_f = $t_f"))
            push!(im_bounds, expression_bounds!(model, im_, "Im f at t_f = $t_f"))
        end
        verbose && @printf("  t_f = %-8.4g %.7f ≤ Re f ≤ %.7f,  %.7f ≤ Im f ≤ %.7f  (%.1f s)\n",
                           t_f, re_bounds[end][1], re_bounds[end][2], im_bounds[end][1], im_bounds[end][2], elapsed)
        verbose && flush(stdout)   # shown at once, also in notebooks
        callback === nothing || callback(t_f, re_bounds[end], im_bounds[end])
    end
    return (re_bounds, im_bounds), model
end
