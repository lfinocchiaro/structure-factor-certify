## -------
# Two-time correlator
#
# Bounds on the ground-state correlator f(x, τ) = ⟨σᵃ₀(0) σᵇₓ(τ)⟩ of a chain, with σ(τ) = e^{iHτ} σ e^{-iHτ},
# from the relaxation of `time_relaxation.jl`, where f(x, τ) = b̃₁(σᵃ₀(σ̃(0)) σᵇₓ(σ̃(1))). f is complex: the real
# and imaginary parts are bounded separately (Im f = ⟨[σᵃ₀, σᵇₓ(τ)]⟩/2i is the response function).
# --------

"""
    TwoTimeCorrelator_Problem(system, x, τ; a = 3, b = 3)

Bounds on the real and imaginary parts of f(x, τ) = ⟨σᵃ₀(0) σᵇₓ(τ)⟩ in the ground state of the chain `system`,
with σ(τ) = e^{iHτ} σ e^{-iHτ} and σ¹, σ², σ³ = X, Y, Z.
"""
struct TwoTimeCorrelator_Problem{T<:Spin_Lattice_1D} <: Abstract_Problem
    system::T
    x::Int
    τ::Float64
    a::Int
    b::Int
    function TwoTimeCorrelator_Problem(system::T, x::Integer, τ::Real; a::Integer = 3, b::Integer = 3) where {T<:Spin_Lattice_1D}
        (a in 1:3 && b in 1:3) || error("a and b must be 1, 2 or 3 (X, Y, Z)")
        return new{T}(system, x, τ, a, b)
    end
end

"""
    correlator_sites(system, L, x) -> (s₀, sₓ)

Sites of σᵃ₀(0) and σᵇₓ(τ) in the window of `L` sites: the final-time operators live on the inner sites, so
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

Minimise and maximise the real and imaginary parts of f(x, τ) over the relaxation `trelax` (four solves of
one model), solved with `optimizer`.
"""
function compute_bounds(prob::TwoTimeCorrelator_Problem, trelax::TimeRelaxation; optimizer, verbose::Bool = true)
    relax = trelax.static
    letter(a) = "XYZ"[a]
    verbose && println("── Two-time correlator ⟨$(letter(prob.a))₀(0) $(letter(prob.b))ₓ(τ)⟩, x = $(prob.x), τ = $(prob.τ), ",
                       "$(prob.system.interaction), L=$(relax.L), d=$(relax.d), kt=$(trelax.kt), d_time=$(trelax.d_time) ──")
    model = Model(optimizer)
    verbose || set_silent(model)
    (re, im_), _, _ = build_time_relaxation!(model, prob.system, trelax, prob.τ, two_time_objective(prob, relax.L); verbose)
    re_bounds = expression_bounds!(model, re, "Re f")
    im_bounds = expression_bounds!(model, im_, "Im f")
    verbose && @printf("  Certified bounds: %.7f ≤ Re f ≤ %.7f,  %.7f ≤ Im f ≤ %.7f\n",
                       re_bounds[1], re_bounds[2], im_bounds[1], im_bounds[2])
    return (re_bounds, im_bounds), model
end
