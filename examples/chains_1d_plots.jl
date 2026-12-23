#=
Certified bounds vs exact thermodynamic-limit values for two example chains, tested with Fejér
kernels centred at p0. Produces the CSV tables stored in plots/tables/ and the figures stored in plots/1d/
(at the repository root).

TFIM  H = Σ_x (-Z_x Z_{x+1} + g X_x)                       (model = :TFIM, parameter θ = g, p0 = 0: ferromagnetic)
  f(x) = Toeplitz determinant (Pfeuty 1970, Barouch–McCoy 1971)
  f̂(p) = m² δ(p) + f̂_reg(p),  m² = (1-g²)^{1/4} for g<1, 0 otherwise

XY    H = Σ_x ((1+γ) X_x X_{x+1} + (1-γ) Y_x Y_{x+1})       (model = :XY, parameter θ = γ, p0 = 1/2: antiferromagnetic in Z)
  f(x) = -G_x G_{-x} for x ≠ 0 (Wick, Lieb–Schultz–Mattis 1961 §4, Barouch–McCoy 1971 at h = 0)
  G_r  = (1/2π) ∫ e^{-ikr} (cos k - iγ sin k)/Λ_k dk,  Λ_k = √(cos²k + γ² sin²k)
  f(x) = 0 for even x ≠ 0, f is even in γ, and f̂ has no Dirac part (gapped for γ ≠ 0, f ∼ 1/x² at γ = 0)

O_N = (f̂, φ̂_N) = Σ_{|x|≤N} φ_N(x) f(x)    exact finite sum = SDP target value

Test function: Fejér kernel centred at ±p0 (same as tf_fejer in src), normalised so that φ̂_N(p0) = 1 for p0 ∈ {0, 1/2},
  φ_N(x) = (1 - |x|/(N+1)) / (N+1) · cos(2π p0 x),   φ̂_N(p) = [K_N(p-p0) + K_N(p+p0)]/2,
  K_N(p) = [sin((N+1)πp) / ((N+1) sin πp)]².

Sections
  1. Exact correlation functions and overlaps (no solver)
  2. Figures of the exact structure factor and overlaps:   plot_theoretical_sf, figure_panels, figure_overlap
  3. Tables:  table_theoretical (exact O_N),  table_numerical (SDP bounds, Mosek; string_op = true for strings)
  4. Joint plot of the two tables:                        plot_bounds_vs_theory (strings_file: overlay with strings)
  5. Bounds on ⟨Z₀Z₁⟩ for the TFIM vs g, several relaxations: figure_correlator_vs_g
  6. Gap upper − lower bound on a log scale, per L, without/with strings: plot_bound_gap

Usage (from the repository root, `julia --project=examples`):
  include("examples/chains_1d_plots.jl")
  table_theoretical(:XY); table_numerical(:XY; verbose = true); plot_bounds_vs_theory(:XY)
=#
using StructureFactorCertify
using Dualization, Mosek, MosekTools
using Printf, DelimitedFiles, Plots, LaTeXStrings

const OPTIMIZER    = Dualization.dual_optimizer(Mosek.Optimizer)
const TABLES_DIR   = joinpath(@__DIR__, "..", "plots", "tables")   # CSV tables
const PLOTS_1D_DIR = joinpath(@__DIR__, "..", "plots", "1d")       # figures

timestamp() = Libc.strftime("%d%m_%Hh%M", time())
table_path(name)  = joinpath(mkpath(TABLES_DIR), name)
figure_path(name) = joinpath(mkpath(PLOTS_1D_DIR), name)

# Per-model data: parameter name and label, critical point, default sweep, default test-function centre,
# y-range of the joint plot (:auto lets Plots choose), title of the joint plot,
# upper y-limit of the structure-factor plots (plot_theoretical_sf)
const MODELS = Dict(
    :TFIM => (param = "g", label = L"g",      crit = 1.0, range = range(0.05, 2.5, length = 30), p0 = 0.0,
              ylims = (0.0, 1.0), title = "TFIM ferromagnetic",       sf_ymax = 3.0),
    :XY   => (param = "γ", label = L"\gamma", crit = 0.0, range = range(0.0, 1.5, length = 31),  p0 = 0.5,
              ylims = :auto,      title = "XY antiferromagnetic (Z)", sf_ymax = 2.2),
)

function lattice(model::Symbol, θ)
    model == :TFIM && return Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, θ))
    model == :XY   && return Spin_Lattice_1D(2, XY_1D_Interaction(1.0, θ))
    error("Unsupported model $model")
end


# =====================================================================================================
# 1. Exact correlation functions and overlaps
# =====================================================================================================

# The numerics live in src/exact_chains.jl (exact_correlations, exact_dirac_weight, exact_overlap,
# exact_structure_factor). The wrappers below take a model symbol and parameter θ instead of a lattice.
corr(model::Symbol, θ, R) = exact_correlations(lattice(model, θ), R)
m2(model::Symbol, θ)      = exact_dirac_weight(lattice(model, θ))
tfim_corr(g, R) = corr(:TFIM, g, R)
xy_corr(γ, R)   = corr(:XY, γ, R)
tfim_m2(g)      = m2(:TFIM, g)

"""Σ_x (f(x) - m²) cos(2πpx), |x| ≤ R. Cesàro (Fejér) window removes Gibbs ringing (used at criticality)."""
S_reg(model, θ, p; R = 400, cesaro = false, f = corr(model, θ, R)) = exact_structure_factor(lattice(model, θ), p; R, cesaro, f)

# Fejér kernel in momentum space, φ̂_N(p) = Σ_x φ_N(x) cos(2πpx), with φ_N = tf_fejer(N, p0)
fejer_hat(N, p; p0 = 0.0) = (tf = tf_fejer(N, p0); [sum(phi_at(tf, x) * cospi(2pp * x) for x in -N:N) for pp in p])

overlap(model, θ, N; p0 = MODELS[model].p0, f = corr(model, θ, N)) = exact_overlap(lattice(model, θ), tf_fejer(N, p0); f)

# ---------------- self-checks ----------------
function tfim_selfcheck()
    ref = [(0.5, 4, 0.9457450592), (0.5, 16, 0.9351347149), (1.0, 4, 0.6481440454),
           (1.0, 16, 0.4802440636), (1.5, 4, 0.3789264881), (1.5, 16, 0.1394296768)]
    for (g, N, v) in ref
        o = overlap(:TFIM, g, N; p0 = 0.0)
        @printf("g=%.1f N=%2d  O_N=%.10f  ref=%.10f  %s\n", g, N, o, v, abs(o - v) < 1e-8 ? "ok" : "MISMATCH")
    end
end

"""Closed forms (γ = 0: f(r) = -4/(πr)² for odd r; γ = ±1: f(r) = δ_{r0}), the γ → 0 limit of the
trapezoid rule, and the symmetry γ → -γ."""
function xy_selfcheck(; R = 9)
    ok(b) = b ? "ok" : "MISMATCH"
    xx = [r == 0 ? 1.0 : isodd(r) ? -4 / (π * r)^2 : 0.0 for r in 0:R]
    @printf("γ=0     closed form XX          %s\n", ok(maximum(abs.(xy_corr(0.0, R) .- xx)) < 1e-12))
    ising = [r == 0 ? 1.0 : 0.0 for r in 0:R]
    @printf("γ=±1    δ_{r0}                  %s\n", ok(maximum(abs.(xy_corr(1.0, R) .- ising)) < 1e-12 &&
                                                       maximum(abs.(xy_corr(-1.0, R) .- ising)) < 1e-12))
    @printf("γ=0.01  close to γ=0            %s\n", ok(maximum(abs.(xy_corr(0.01, R) .- xx)) < 0.02))
    @printf("γ=0.6   even in γ               %s\n", ok(xy_corr(0.6, R) ≈ xy_corr(-0.6, R)))
    @printf("γ=0.6   f(1) = %.6f  (ED, 12 sites periodic: -0.12423)\n", xy_corr(0.6, 1)[2])
end


# =====================================================================================================
# 2. Figures of the exact structure factor and overlaps
# =====================================================================================================

# ---------------- Structure factor alone ----------------
"""Momentum grid of the structure-factor plots: one period centred on the default test-function centre p0,
i.e. p ∈ [-1/2, 1/2] for the TFIM and p ∈ [0, 1] for the XY model."""
sf_grid(model; length = 801) = (p0 = MODELS[model].p0; range(p0 - 0.5, p0 + 0.5; length))

"""
    plot_theoretical_sf(model, θ; R = 400, f = corr(model, θ, R), p = sf_grid(model),
                        ymax = MODELS[model].sf_ymax, cesaro = (TFIM at g = 1), kwargs...)

Plot of the exact structure factor f̂(p) of `model` (:TFIM or :XY) at parameter θ, with no test function.
The regular part is drawn as a curve. When the Dirac weight m² is nonzero (TFIM, g < 1), m² δ(p) is drawn
as an arrow at p = 0. The TFIM at g = 1, where f ∼ x^{-1/4}, gets a Cesàro window by default.
Pass `f` to reuse precomputed correlations. Other keywords go to `plot` (e.g. `title`, `size`).

    plot_theoretical_sf(:TFIM, 0.5)
    plot_theoretical_sf(:XY, 0.3; title = "XY chain")
"""
function plot_theoretical_sf(model::Symbol, θ; R = 400, f = corr(model, θ, R), p = sf_grid(model),
                             ymax = MODELS[model].sf_ymax,
                             cesaro = model == :TFIM && isapprox(θ, MODELS[:TFIM].crit), kwargs...)
    S = S_reg(model, θ, p; R, cesaro, f)
    pl = plot(p, S; lw = 2, color = :firebrick, xlabel = L"p", ylabel = L"\hat f(p)",
              ylims = (0, ymax), xlims = extrema(p), legend = :topright, framestyle = :box,
              label = L"\hat f(p)", # cesaro ? "Cesàro-summed, R=$R (true: ∼|p|^-3/4)" : L"\hat f_{\rm reg}(p)",
              title = "$(MODELS[model].param) = $θ", kwargs...)
    w = m2(model, θ)
    if w > 0   # Dirac peak: arrow, weight m² written next to it
        plot!(pl, [0, 0], [0, 0.92ymax]; arrow = true, lw = 3, color = :firebrick,
              label = @sprintf("m² δ(p),  m² = %.4f", w))
    end
    return pl
end

# ---------------- Figure 1: three panels ----------------
"""TFIM panel on p ∈ [-1/2, 1/2]: f̂ (with the m² δ(p) arrow for g < 1) and, if `fejer = true`, the Fejér
kernel φ̂_N centred at p0 = 0, with the target value O_N in the title. With `fejer = false` only f̂ is
drawn, the title shows g alone, and N is unused."""
function tfim_panel(g; N = 8, R = 400, fejer = true)
    f = tfim_corr(g, R)
    fejer || return plot_theoretical_sf(:TFIM, g; R, f, title = @sprintf("g = %.1f", g))
    O = overlap(:TFIM, g, N; p0 = 0.0, f = f)
    pl = plot_theoretical_sf(:TFIM, g; R, f, title = @sprintf("g = %.1f    O_%d = %.4f", g, N, O))
    # Fejér kernel, rescaled ×2 for visibility (true peak value: 1)
    p = sf_grid(:TFIM)
    plot!(pl, p, 2.0 .* fejer_hat(N, p); fillrange = 0, fillalpha = 0.15, lw = 1.5,
          ls = :dash, color = :black, label = "Fejér kernel N=$N (×2)")
    return pl
end

"""XY panel on p ∈ [0, 1], centred on the kernel bump at p0 = 1/2. f̂ has no Dirac part, so
O_N = ∫ f̂ φ̂_N dp exactly (Parseval): the shaded area under f̂·φ̂_N is O_N. No Cesàro window is needed,
since f ∼ 1/x² is absolutely summable even at γ = 0, where f̂(p) = 4|p| on [-1/2, 1/2].
With `fejer = false` only f̂ is drawn, the title shows γ alone, and N, p0 are unused."""
function xy_panel(γ; N = 8, R = 400, p0 = 0.5, fejer = true)
    f = xy_corr(γ, R)
    fejer || return plot_theoretical_sf(:XY, γ; R, f, title = @sprintf("γ = %.1f", γ))
    O = overlap(:XY, γ, N; p0, f = f)
    pl = plot_theoretical_sf(:XY, γ; R, f, title = @sprintf("γ = %.1f    O_%d = %.4f", γ, N, O))
    p = sf_grid(:XY)
    S = S_reg(:XY, γ, p; R, f)          # m² = 0: this is the full f̂ (cheap to recompute from f)
    φ̂ = fejer_hat(N, p; p0)
    plot!(pl, p, φ̂; fillrange = 0, fillalpha = 0.10, lw = 1.5, ls = :dash, color = :black,
          label = "Fejér kernel N=$N, p0=$p0")
    plot!(pl, p, S .* φ̂; fillrange = 0, fillalpha = 0.35, lw = 0, color = :firebrick,
          label = L"\hat f\,\hat\varphi_N\ \ (\mathrm{area} = O_N)")
    return pl
end

"""One panel per parameter value in `vals`. `fejer = true` adds the Fejér kernel and O_N to each panel
(saved as <model>_panels_fejer_<date>.png if `save`); `fejer = false` draws the structure factor alone
(saved as <model>_panels_<date>.png if `save`)."""
function figure_panels(model = :TFIM; N = 8, vals = model == :XY ? [0.0, 0.5, 1.5] : [0.9, 1.0, 2.0], fejer = true,
                       save = true)
    panel = model == :TFIM ? tfim_panel : model == :XY ? xy_panel : error("Unknown model $model")
    plt = plot((panel(θ; N = N, fejer = fejer) for θ in vals)...;
               layout = (1, length(vals)), size = (530 * length(vals), 480), margin = 6Plots.mm)
    save && savefig(plt, figure_path("$(lowercase(string(model)))_panels$(fejer ? "_fejer" : "")_$(timestamp()).png"))
    return plt
end

# ---------------- Figure 2: target overlaps vs parameter ----------------
"""O_N(θ) for several N. For N → ∞ the overlap tends to the Dirac weight at p0 (φ̂_N(p0) = 1 but ∫ φ̂_N → 0):
m² for the TFIM at p0 = 0, and 0 for the XY model, which is not drawn. Saved in plots/1d/ if `save`."""
function figure_overlap(model = :TFIM; Ns = [2, 4, 8, 16, 32, 64], θs = range(MODELS[model].range[1], MODELS[model].range[end], length = 120),
                        p0 = MODELS[model].p0, save = true)
    info = MODELS[model]
    Nmax = maximum(Ns)
    F = [corr(model, θ, Nmax) for θ in θs]           # one correlation sweep per θ, reused for all N
    plt = plot(xlabel = info.label, ylabel = L"(\hat f, \hat{\varphi_N}) = \sum_x f(x)\varphi_N(x)",
               title = "$model: Exact overlaps (Fejér centered at p=$p0)", size = (700, 500), framestyle = :box)
    cols = palette(:viridis, length(Ns) + 1)
    for (i, N) in enumerate(Ns)
        plot!(plt, θs, [overlap(model, θ, N; p0, f = F[j]) for (j, θ) in enumerate(θs)];
              lw = 2, color = cols[i], label = "N = $N")
    end
    if model == :TFIM && iszero(p0)
        plot!(plt, θs, tfim_m2.(θs); lw = 2.5, ls = :dash, color = :black, label = L"N\to\infty:\ (1-g^2)^{1/4}")
    end
    save && savefig(plt, figure_path("$(lowercase(string(model)))_overlap_p0_$(p0)_$(timestamp()).png"))
    return plt
end


# =====================================================================================================
# 3. Tables: exact overlaps and certified bounds
# =====================================================================================================

"""Store the exact overlaps (f̂, φ̂_N) = Σ_{|x|≤N} φ_N(x) f(x) for several N and θ in
plots/tables/table_theoretical_<model>_<date>.csv. Header: `θ/N,N1,N2,...`."""
function table_theoretical(model = :TFIM; N_list = [1,2,3], θ_list = MODELS[model].range, p0 = MODELS[model].p0)
    filename = table_path("table_theoretical_$(model)_$(timestamp()).csv")

    F = [corr(model, θ, maximum(N_list)) for θ in θ_list]       # one correlation sweep per θ, reused for all N
    data = [overlap(model, θ, N; p0, f = F[j]) for (j, θ) in enumerate(θ_list), N in N_list]

    open(filename, "w") do io
        writedlm(io, permutedims(["$(MODELS[model].param)/N"; string.(N_list)]), ',')   # header: corner label + N values
        writedlm(io, hcat(θ_list, data), ',')                                          # each row: θ, then data[i, :]
    end
    return filename
end

"""Certified bounds on (f̂, φ̂_N) for several N and θ, stored in
plots/tables/table_numerical_<model>_L<L>_<date>.csv, or
plots/tables/table_numerical_strings_<model>_L<L>_<date>.csv with `string_op = true` (string operator on the
central bond, see `Relaxation`). Columns: θ, lo_N1, hi_N1, lo_N2, hi_N2, ...
`basis` is the moment basis (see `BasisSpec`), e.g. `Full(3)` or `[Full(2), Contiguous(3)]`. A basis other than
the default `Full(2)` adds its tag to the file name: table_numerical_<model>_L<L>_<tag>_<date>.csv, with tag
`basis_tag(basis)` (e.g. F2+C3). `latest_table("table_numerical_TFIM_L7_")` also matches these tables: pass the
path, or the prefix with the tag, to select one basis."""
function table_numerical(model = :TFIM; N_list = [1,2,3], θ_list = MODELS[model].range, p0 = MODELS[model].p0,
                         L = 7, basis = Full(2), string_op = false, verbose = false, optimizer = OPTIMIZER)
    @assert L ≥ 2maximum(N_list) + 1 "table_numerical: L must be at least 2N+1 for the largest N in N_list"
    tag = basis_tag(basis) == "F2" ? "" : "_$(basis_tag(basis))"
    filename = table_path("table_numerical_$(string_op ? "strings_" : "")$(model)_L$(L)$(tag)_$(timestamp()).csv")
    relax = Relaxation(; L, basis, use_translation = true, string_op)
    verbose && println("Moment basis $(basis_label(basis)): $(basis_size(lattice(model, first(θ_list)), L, basis)) monomials")

    data = zeros(Float64, length(θ_list), length(N_list), 2)
    for (j, θ) in enumerate(θ_list)
        system = lattice(model, θ)
        for (i, N) in enumerate(N_list)
            verbose && print("Computing bounds for θ=$(θ), N=$(N), L=$(L)$(string_op ? ", strings" : "")...")
            tf = tf_fejer(N, p0)
            (lo, hi), _ = compute_bounds(StructureFactor_Problem(system, tf), relax; optimizer, verbose = false)
            data[j, i, 1] = lo
            data[j, i, 2] = hi
            verbose && println("done: [$(lo), $(hi)]")
        end
    end

    header = ["θ"; vec(["$(s)_$N" for s in ("lo", "hi"), N in N_list])]
    body   = hcat(θ_list, reshape(permutedims(data, (1, 3, 2)), length(θ_list), :))
    open(filename, "w") do io
        writedlm(io, permutedims(header), ',')
        writedlm(io, body, ',')
    end
    return filename
end


# =====================================================================================================
# 4. Joint plot of the certified bounds and the exact overlaps (reads the CSV tables, no solver)
# =====================================================================================================

"""
    read_table(filename)

Read a table written by `table_theoretical` or `table_numerical`.
- theoretical (header `θ/N,2,3,...`):            returns (; g, N, values), values[i, j] = O_{N[j]}(g[i])
- numerical   (header `θ,lo_2,hi_2,lo_3,...`):   returns (; g, N, lo, hi)
The first column `g` holds the model parameter θ (g for the TFIM, γ for the XY model).
"""
function read_table(filename)
    M, hdr = readdlm(filename, ',', Float64; header = true)
    cols = vec(hdr)[2:end]
    g = M[:, 1]
    if all(c -> startswith(c, "lo_") || startswith(c, "hi_"), cols)
        N = parse.(Int, [c[4:end] for c in cols[1:2:end]])
        return (; g, N, lo = M[:, 2:2:end], hi = M[:, 3:2:end])
    else
        return (; g, N = parse.(Int, cols), values = M[:, 2:end])
    end
end

"""
    latest_table(prefix; dir = TABLES_DIR)

Most recently modified `<prefix>*.csv` file in `dir` that contains data (header-only files,
e.g. from an interrupted run, are skipped). Uses the modification time rather than the
date in the filename, since `%d%m_%Hh%M` does not sort chronologically.
Use e.g. `latest_table("table_theoretical_XY_p0_0.5_")` for one model and test-function centre.
"""
function latest_table(prefix; dir = TABLES_DIR)
    files = [joinpath(dir, f) for f in readdir(dir) if startswith(f, prefix) && endswith(f, ".csv")]
    filter!(f -> countlines(f) ≥ 2, files)
    isempty(files) && error("latest_table: no non-empty $(prefix)*.csv file in $dir")
    return files[argmax(mtime.(files))]
end

"""
    plot_bounds_vs_theory(model = :TFIM, theo_file = :latest, num_file = :latest; Ns = nothing, save = true, L = 7,
                          strings_file = nothing)

One shaded band [lo, hi] per N from the numerical table, with the exact overlap O_N(θ)
from the theoretical table as a dashed line of the same colour.
Pass `:latest` (default) to use the most recent table of each kind for `model` in plots/tables/,
or a path to use a specific file. `Ns` selects which N to plot (default: all N of the numerical table).
`L` is only used in the title and the name of the saved figure (to pick the tables of one L, pass e.g.
`latest_table("table_numerical_TFIM_L9_")`). With `strings_file` (`:latest` or a path), the bounds of a table written by
`table_numerical(model; string_op = true)` are drawn on top, in the same colour with a darker fill.
With `num_file = nothing`, only the bounds with strings are drawn (then `strings_file` is required).
"""
function plot_bounds_vs_theory(model = :TFIM, theo_file = :latest, num_file = :latest; Ns = nothing, save = true, L = 7,
                               strings_file = nothing)
    info = MODELS[model]
    num_file === nothing && strings_file === nothing &&
        error("plot_bounds_vs_theory: num_file = nothing needs a strings_file")
    theo_file    === :latest && (theo_file    = latest_table("table_theoretical_$(model)_"))
    num_file     === :latest && (num_file     = latest_table("table_numerical_$(model)_"))
    strings_file === :latest && (strings_file = latest_table("table_numerical_strings_$(model)_"))
    println("Theoretical table: $theo_file")
    num_file     === nothing || println("Numerical table:   $num_file")
    strings_file === nothing || println("With strings:      $strings_file")

    th = read_table(theo_file)
    bands = Tuple{Any,String,Float64}[]                  # (table, label, fill opacity)
    num_file     === nothing || push!(bands, (read_table(num_file), "bounds", 0.25))
    strings_file === nothing || push!(bands, (read_table(strings_file), "bounds with strings", 0.55))
    Ns = something(Ns, first(bands)[1].N)
    cols = palette(:viridis, length(Ns) + 1)

    plt = plot(xlabel = info.label, ylabel = L"(\hat f, \hat\varphi_N)",
               title = "$(info.title), Fejér kernel, L = $L", legend = :topright,
               framestyle = :box, size = (700, 500), dpi = 150)
    for (k, N) in enumerate(Ns)
        for (tab, label, alpha) in bands
            j = findfirst(==(N), tab.N)
            j === nothing && continue
            plot!(plt, tab.g, tab.lo[:, j]; fillrange = tab.hi[:, j], fillalpha = alpha, lw = 1,
                  color = cols[k], marker = :circle, ms = 2, msw = 0, label = "$label, N = $N")
            plot!(plt, tab.g, tab.hi[:, j]; lw = 1, color = cols[k], marker = :circle, ms = 2, msw = 0, label = "")
        end
        j = findfirst(==(N), th.N)
        j === nothing || plot!(plt, th.g, th.values[:, j]; lw = 2, ls = :dash, color = cols[k],
                               label = "exact, N = $N")
    end
    vline!(plt, [info.crit]; color = :gray, ls = :dot, label = "")   # critical point
    plot!(plt; ylims = info.ylims)   # the attribute accepts :auto, ylims!(plt, ::Symbol) does not

    save && savefig(plt, figure_path("$(lowercase(string(model)))_bounds_vs_exact_L$(L)_$(timestamp()).png"))
    return plt
end


# =====================================================================================================
# 5. Certified bounds on ⟨Z₀Z₁⟩ for the TFIM vs g, for several relaxation levels, vs the exact value
# =====================================================================================================

"""`Ld_list` holds tuples (L, d, rdm_shape) or (L, d, rdm_shape, string_op); rdm_shape = nothing means no RDM
constraints, an Int k the RDMs of k consecutive sites (see `Relaxation`), string_op = true adds the string operator
on the central bond (default false). The figure is saved in plots/1d/ if `save`."""
function figure_correlator_vs_g(; g_list = range(start = 0.1, stop = 2.0, length = 20),
                                Ld_list = ((3, 2, nothing), (5, 2, nothing), (7, 2, nothing), (7, 2, 4), (7, 2, nothing, true)),
                                kms = CommutatorKMS(),   # or AnticommutatorKMS()
                                optimizer = OPTIMIZER, save = true)
    levels = [(lvl[1], lvl[2], lvl[3], length(lvl) ≥ 4 && lvl[4]) for lvl in Ld_list]   # (L, d, rdm_shape, string_op)
    function level_label(L, d, rdm_shape, string_op)
        rdm = rdm_shape_label(rdm_shape)
        return "L = $L, d = $d" * (rdm == "none" ? "" : ", RDM size $rdm") * (string_op ? ", strings" : "")
    end

    # Compute the bounds
    all_results = zeros(Float64, length(g_list), length(levels), 2)  # g, (L,d,rdm_shape,string_op), (lo, hi)
    for (ig, g) in enumerate(g_list)
        prob = StructureFactor_Problem(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g)), tf_single_correlator(1))
        for (ild, (L, d, rdm_shape, string_op)) in enumerate(levels)
            t = @elapsed (lo, hi), _ = compute_bounds(prob, Relaxation(; L, d, kms, rdm_shape, string_op); optimizer, verbose = false)
            @printf("g = %.2f, %s : [%.7f, %.7f]  %.1f s\n", g, level_label(L, d, rdm_shape, string_op), lo, hi, t)
            all_results[ig, ild, :] = [lo, hi]
        end
    end

    # Plot: one shaded band [lo, hi] per relaxation level, plus the exact value
    colors = palette(:viridis, length(levels) + 1)
    p = plot(xlabel = "g", ylabel = raw"$\langle Z_0 Z_1 \rangle$", title = raw"TFIM (J = 1): certified bounds on $\langle Z_0 Z_1 \rangle$",
             legend = :bottomright, framestyle = :box, size = (450, 450), dpi = 150)
    for (ild, level) in enumerate(levels)
        lo, hi = all_results[:, ild, 1], all_results[:, ild, 2]
        plot!(p, g_list, lo; fillrange = hi, fillalpha = 0.25, color = colors[ild],
              lw = 1.5, marker = :circle, ms = 3, msw = 0, label = level_label(level...))
        plot!(p, g_list, hi; color = colors[ild], lw = 1.5, marker = :circle, ms = 3, msw = 0, label = "")
    end
    g_fine = range(first(g_list), last(g_list), length = 300)
    plot!(p, g_fine, tfim_nn_correlator_numerical.(g_fine); color = :black, ls = :dash, lw = 2,
          label = "exact (thermodynamic limit)")
    vline!(p, [1.0]; color = :gray, ls = :dot, label = "")   # critical point g = 1

    if save
        filename = figure_path("tfim_correlator_vs_g_$(timestamp()).png")
        savefig(p, filename)
        println("Figure saved to $filename")
    end
    return p
end


# =====================================================================================================
# 6. Gap between the certified bounds on a log scale, without and with strings (reads the CSV tables, no solver)
# =====================================================================================================

"`latest_table(prefix)`, or `nothing` if plots/tables/ has no non-empty `<prefix>*.csv` file."
function latest_table_or_nothing(prefix)
    try
        return latest_table(prefix)
    catch e
        e isa ErrorException || rethrow()
        return nothing
    end
end

"""
    plot_bound_gap(model = :TFIM; N = 3, Ls = (7, 9, 11), without_strings = true, gap_floor = 1e-9,
                   legend = :bottomright, save = true)

Gap hi - lo between the certified bounds on (f̂, φ̂_N) as a function of θ, on a log scale: for each L
of `Ls`, a solid line with strings and, if `without_strings`, a dashed line without strings, in the same
colour. Reads the most recent tables plots/tables/table_numerical_strings_<model>_L<L>_*.csv and
plots/tables/table_numerical_<model>_L<L>_*.csv (written by `table_numerical(model; L, N_list, string_op)`); a
missing table, or one without N, is skipped with a message. Gaps below `gap_floor` (solver precision; they
can be slightly negative) are drawn at `gap_floor`. The figure is saved in plots/1d/ if `save`.
"""
function plot_bound_gap(model = :TFIM; N = 3, Ls = (7, 9, 11), without_strings = true, gap_floor = 1e-9,
                        legend = :bottomright, save = true)
    info = MODELS[model]
    cols = palette(:viridis, length(Ls) + 1)
    plt = plot(xlabel = info.label, ylabel = "upper bound − lower bound", yscale = :log10,
               title = "$(info.title), Fejér kernel, N = $N", legend = legend,
               framestyle = :box, size = (700, 500), dpi = 150)
    n_curves = 0
    for (k, L) in enumerate(Ls), string_op in (without_strings ? (false, true) : (true,))
        prefix = "table_numerical_$(string_op ? "strings_" : "")$(model)_L$(L)_"
        file = latest_table_or_nothing(prefix)
        if file === nothing
            println("No table $(prefix)*.csv in plots/tables/: skipped")
            continue
        end
        tab = read_table(file)
        j = findfirst(==(N), tab.N)
        if j === nothing
            println("No N = $N in $file: skipped")
            continue
        end
        println("L = $L, $(string_op ? "with" : "without") strings: $file")
        gap = max.(tab.hi[:, j] .- tab.lo[:, j], gap_floor)
        plot!(plt, tab.g, gap; lw = 1.5, ls = string_op ? :solid : :dash, color = cols[k],
              marker = :circle, ms = 2, msw = 0, label = "L = $L, " * (string_op ? "with strings" : "without strings"))
        n_curves += 1
    end
    n_curves == 0 && error("plot_bound_gap: no table with N = $N for $model and L ∈ $Ls in $TABLES_DIR")
    vline!(plt, [info.crit]; color = :gray, ls = :dot, label = "")   # critical point

    save && savefig(plt, figure_path("$(lowercase(string(model)))_bound_gap_N$(N)_$(timestamp()).png"))
    return plt
end


# =====================================================================================================
# Usage
# =====================================================================================================

# tfim_selfcheck()
# xy_selfcheck()
# plot_theoretical_sf(:TFIM, 0.5);  plot_theoretical_sf(:XY, 0.3)      # structure factor alone
# figure_panels(:TFIM; N = 12, vals = [0.8, 1.0, 2.5])
# figure_panels(:XY; N = 8)
# figure_panels(:TFIM; fejer = false)                                    # structure factor alone
# figure_overlap(:TFIM)
# figure_overlap(:XY)

# table_theoretical(:TFIM);  table_numerical(:TFIM; verbose = true);  plot_bounds_vs_theory(:TFIM)
# table_theoretical(:XY);    table_numerical(:XY;   verbose = true);  plot_bounds_vs_theory(:XY)
# plot_bounds_vs_theory(:TFIM, joinpath(TABLES_DIR, "table_theoretical_0810_17h37.csv"))   # specific theoretical, latest numerical
# table_numerical(:TFIM; basis = [Full(2), Contiguous(3)], verbose = true)   # larger moment basis: table_numerical_TFIM_L7_F2+C3_<date>.csv
# table_numerical(:TFIM; string_op = true, verbose = true);  plot_bounds_vs_theory(:TFIM; strings_file = :latest)   # with vs without strings
# table_numerical(:XY;   string_op = true, verbose = true);  plot_bounds_vs_theory(:XY;   strings_file = :latest)
# figure_correlator_vs_g()                                                # last level (7, 2, 0, true) uses strings
# plot_bound_gap(:TFIM; N = 3);  plot_bound_gap(:TFIM; N = 5, Ls = (11,))   # log-scale gap, latest tables of each L
