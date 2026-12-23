# Computation of the convolution f ⋆ ϕ_N, i.e. a smooth version of f where ϕ_N is a kernel of order N:
# Fejér by default, or Jackson (keyword `kernel`, see `sweep_kernel`)
# Plot: theoretical structure factor (with δ peak), then one panel per N with certified bounds for different (L, d)


using StructureFactorCertify
using Dualization, Mosek, MosekTools
using Printf, DelimitedFiles, Plots, LaTeXStrings

const TABLES_DIR   = joinpath(@__DIR__, "..", "plots", "tables")   # CSV tables
const PLOTS_1D_DIR = joinpath(@__DIR__, "..", "plots", "1d")       # figures

optimizer = Dualization.dual_optimizer(Mosek.Optimizer)

g = 0.5
system = Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g))

"""
    sweep_kernel(kernel) -> (; tf, name)

Test function of the sweeps for the keyword `kernel`: `tf(N, p₀)` is the `TestFunction` of a kernel ϕ_N ≥ 0
of order N centred at ±p₀, normalized to peak 1 like `tf_fejer`, and `name` is its name in the figures.
`kernel` is `:fejer` (`tf_fejer`, default of the sweeps) or `:jackson` (`tf_jackson`): to sweep another
test function, add it here.
"""
function sweep_kernel(kernel::Symbol)
    kernel === :fejer   && return (tf = tf_fejer,   name = "Fejér")
    kernel === :jackson && return (tf = tf_jackson, name = "Jackson")
    error("sweep_kernel: unknown kernel :$kernel (:fejer or :jackson)")
end

# Tag of the table and figure names: none for :fejer
kernel_tag(kernel::Symbol) = kernel === :fejer ? "" : "$(kernel)_"

""" Compute the list of bounds on (f ⋆ ϕ_N)(p) for p in p_list with given relaxation parameters, for the
kernel ϕ_N of `sweep_kernel(kernel)`. This is equivalent to computing the overlap (f, ϕᵖ_N) for the shifted
kernel ϕᵖ_N. Returns a length(p_list) × 2 matrix whose rows are [lo, hi]. """
function convolution_bounds(system::Spin_Lattice_1D, N::Int, p_list::AbstractVector{<:Real}, relaxation::Relaxation;
                            kernel::Symbol = :fejer, optimizer = optimizer, verbose = false)
    tf  = sweep_kernel(kernel).tf
    res = zeros(Float64, length(p_list), 2)
    for (ip, p) in enumerate(p_list)
        (lo, hi), _ = compute_bounds(StructureFactor_Problem(system, tf(N, p)), relaxation; optimizer, verbose)
        res[ip, :] .= (lo, hi)
    end
    return res
end

""" Return the list of theoretical values for (f ⋆ ϕ_N)(p) for p in p_list, for the kernel ϕ_N of
`sweep_kernel(kernel)`. This is the same as the overlaps (f, ϕᵖ_N) = Σ_{|x|≤N} ϕᵖ_N(x) f(x), with the exact
thermodynamic-limit correlations f(x) = ⟨Z_0 Z_x⟩ (TFIM with J > 0, or XY chain). """
function convolution_th(system::Spin_Lattice_1D, N::Int, p_list::AbstractVector{<:Real}; kernel::Symbol = :fejer)
    tf = sweep_kernel(kernel).tf
    f  = exact_correlations(system, N)          # f(0), …, f(N), computed once for all p
    return [exact_overlap(system, tf(N, p); f) for p in p_list]
end


# =====================================================================================================
# Table: exact values and certified bounds on (f ⋆ ϕ_N)(p), stored in a single CSV file
# =====================================================================================================

# (model name, J, parameter θ) of a chain, and back
function model_params(system::Spin_Lattice_1D)
    int = system.interaction
    int isa TFIM_1D_Interaction && return ("TFIM", int.J, int.g)
    int isa XY_1D_Interaction   && return ("XY", int.J, int.γ)
    error("sf_sweep: unsupported interaction $int")
end

function system_from_params(model, J, θ)
    model == "TFIM" && return Spin_Lattice_1D(2, TFIM_1D_Interaction(J, θ))
    model == "XY"   && return Spin_Lattice_1D(2, XY_1D_Interaction(J, θ))
    error("sf_sweep: unsupported model $model")
end

"""
    sf_sweep_table(system; kernel = :fejer, N_list = [3, 4], p_list = range(0, 0.5, length = 21),
                   Ld_list = [(7, 2), (9, 2)], string_op_list = [false],
                   relaxation = (L, d, string_op) -> Relaxation(; L, d, use_translation = true, string_op),
                   optimizer, verbose = true)

Compute the exact value and the certified bounds of (f ⋆ ϕ_N)(p) for the kernel ϕ_N of `kernel` (`:fejer` or
`:jackson`, see `sweep_kernel`), every N in `N_list`, p in `p_list`, relaxation level (L, d) in `Ld_list` and
`string_op` in `string_op_list` (`true`: string operator on the central bond, see `Relaxation`), and store
them in plots/tables/sf_sweep_<model>_<θ>_<date>.csv for the Fejér kernel,
plots/tables/sf_sweep_<kernel>_<model>_<θ>_<date>.csv for the others.
Use `string_op_list = [false, true]` to compare the bounds without and with strings.
Levels with L < 2N+1 are skipped for that N (the test function does not fit in the window).
Since f̂ and the kernels are even, p ∈ [0, 1/2] is enough: `plot_sf_sweep` mirrors the data to p < 0.

One row per (N, L, d, string_op, p), with columns `model,J,theta,kernel,N,L,d,string_op,p,th,lo,hi`
(string_op written as 0/1). Rows are written as soon as they are computed, so an interrupted run leaves a
usable (partial) file. Returns the file name.
"""
function sf_sweep_table(system::Spin_Lattice_1D; kernel::Symbol = :fejer, N_list = [3, 4],
                        p_list = range(0, 0.5, length = 21), Ld_list = [(7, 2), (9, 2)], string_op_list = [false],
                        relaxation = (L, d, string_op) -> Relaxation(; L, d, use_translation = true, string_op),
                        optimizer = optimizer, verbose = true)
    model, J, θ = model_params(system)
    p_list = collect(p_list)
    name   = sweep_kernel(kernel).name
    filename = joinpath(mkpath(TABLES_DIR),
                        "sf_sweep_$(kernel_tag(kernel))$(model)_$(θ)_$(Libc.strftime("%d%m_%Hh%M", time())).csv")
    verbose && println("$name kernel, table $filename")

    open(filename, "w") do io
        println(io, "model,J,theta,kernel,N,L,d,string_op,p,th,lo,hi")
        for N in N_list
            th = convolution_th(system, N, p_list; kernel)
            for (L, d) in Ld_list, string_op in string_op_list
                if L < 2N + 1
                    @warn "sf_sweep_table: skipping (L, d) = ($L, $d) for N = $N, need L ≥ $(2N + 1)"
                    continue
                end
                relax = relaxation(L, d, string_op)
                for (ip, p) in enumerate(p_list)
                    t = @elapsed bounds = convolution_bounds(system, N, [p], relax; kernel, optimizer)
                    lo, hi = bounds[1, 1], bounds[1, 2]
                    verbose && @printf("N = %d, L = %d, d = %d%s, p = %.4f : [%.7f, %.7f]  exact %.7f  %.1f s\n",
                                       N, L, d, string_op ? ", strings" : "", p, lo, hi, th[ip], t)
                    println(io, join((model, J, θ, kernel, N, L, d, Int(string_op), p, th[ip], lo, hi), ','))
                    flush(io)
                end
            end
        end
    end
    return filename
end


# =====================================================================================================
# Figure: exact structure factor, then one panel per N with the smoothed f ⋆ ϕ_N and its certified bounds
# =====================================================================================================

# Kernel of the non-empty table `file`, from its `kernel` column (tables written before it existed are Fejér)
function table_kernel(file)
    hdr, row = open(io -> (split(readline(io), ','), split(readline(io), ',')), file)
    k = findfirst(==("kernel"), hdr)
    return k === nothing ? :fejer : Symbol(row[k])
end

"""Most recently modified `<prefix>*.csv` file in `dir` that contains data, and whose test function is
`kernel` (`nothing`: any kernel). By default any sf_sweep table, e.g. `prefix = "sf_sweep_TFIM_0.5_"` for
the TFIM at g = 0.5 with the Fejér kernel, `"sf_sweep_jackson_TFIM_0.5_"` with the Jackson kernel."""
function latest_sf_sweep(; prefix = "sf_sweep_", kernel::Union{Symbol,Nothing} = nothing, dir = TABLES_DIR)
    files = [joinpath(dir, f) for f in readdir(dir) if startswith(f, prefix) && endswith(f, ".csv")]
    filter!(f -> countlines(f) ≥ 2, files)
    kernel === nothing || filter!(f -> table_kernel(f) === kernel, files)
    isempty(files) && error("latest_sf_sweep: no non-empty $(prefix)*.csv file" *
                            (kernel === nothing ? "" : " with the kernel :$kernel") * " in $dir")
    return files[argmax(mtime.(files))]
end

"""
    read_sf_sweep(filename = :latest; kernel = nothing)

Read a table written by `sf_sweep_table` into a named tuple: `file`, the chain (`model`, `J`, `θ`, `system`),
the `kernel` of the test function (a Symbol, see `sweep_kernel`) and the columns `N`, `L`, `d`,
`s` (string_op, as Bool), `p`, `th`, `lo`, `hi`, one entry per row.
`:latest` uses the most recent sf_sweep_*.csv file of plots/tables/ with the test function `kernel` (`nothing`: any).
For a given file, a `kernel` other than `nothing` must be that of the table, else an error is thrown.
Tables written before the `string_op` (resp. `kernel`) column existed are read as `string_op = false`
(resp. `kernel = :fejer`).
"""
function read_sf_sweep(filename = :latest; kernel::Union{Symbol,Nothing} = nothing)
    filename === :latest && (filename = latest_sf_sweep(; kernel))
    M, hdr = readdlm(filename, ','; header = true)      # columns: model, J, theta, [kernel,] N, L, d, [string_op,] p, th, lo, hi
    col = Dict(string(h) => k for (k, h) in enumerate(vec(hdr)))
    column(name) = M[:, col[name]]
    model, J, θ = string(M[1, col["model"]]), Float64(M[1, col["J"]]), Float64(M[1, col["theta"]])
    tab_kernel = haskey(col, "kernel") ? Symbol(M[1, col["kernel"]]) : :fejer
    kernel === nothing || kernel === tab_kernel ||
        error("read_sf_sweep: $filename is a table of the kernel :$tab_kernel, not :$kernel")
    kernel = tab_kernel
    s = haskey(col, "string_op") ? Int.(column("string_op")) .== 1 : falses(size(M, 1))
    return (; file = filename, model, J, θ, system = system_from_params(model, J, θ), kernel,
            N = Int.(column("N")), L = Int.(column("L")), d = Int.(column("d")), s,
            p = Float64.(column("p")), th = Float64.(column("th")), lo = Float64.(column("lo")), hi = Float64.(column("hi")))
end

"Rows of the table `tab` (from `read_sf_sweep`) for N and the level (L, d, s), sorted by p."
function level_rows(tab, N, L, d, s)
    rows = findall(i -> tab.N[i] == N && tab.L[i] == L && tab.d[i] == d && tab.s[i] == s, eachindex(tab.N))
    return rows[sortperm(tab.p[rows])]
end

"Highest relaxation level (L, d, s) of the table for N: largest L, then with strings, then largest d."
function tightest_level(tab, N)
    levels = unique((tab.L[i], tab.s[i], tab.d[i]) for i in eachindex(tab.N) if tab.N[i] == N)
    isempty(levels) && error("tightest_level: no row with N = $N in $(tab.file)")
    L, s, d = maximum(levels)
    return (L, d, s)
end

"""
    normalize_sweep(tab, normalization) -> tab

The table `tab` (from `read_sf_sweep`) with the values `th`, `lo`, `hi` for the kernel normalization
`normalization`:
- `:peak`: as stored, for the kernel ϕ̂_N of `sweep_kernel(tab.kernel)`, of peak ϕ̂_N(0) = 1 and area ϕ_N(0)
  (1/(N+1) for the Fejér kernel);
- `:area`: divided by ϕ_N(0), for the kernel ϕ̂_N/ϕ_N(0) of area 1. The smoothed curve is then
  Σ_{|x|≤N} g_x f(x) e^{2iπpx} with g_0 = 1, which tends to f̂ as N → ∞ and has the same area f(0) = 1 as f̂
  (for the Fejér kernel, g_x = 1 - |x|/(N+1): the Cesàro mean of the Fourier series).
The rescaling is exact for the bounds: the feasible set of the SDP does not depend on the test function,
and the objective is linear in it.
"""
function normalize_sweep(tab, normalization::Symbol)
    normalization === :peak && return tab
    normalization === :area || error("normalize_sweep: normalization must be :peak or :area, got :$normalization")
    tf = sweep_kernel(tab.kernel).tf
    c  = Dict(N => 1 / phi_at(tf(N, 0.0), 0) for N in unique(tab.N))
    return merge(tab, (; th = [c[N] * v for (N, v) in zip(tab.N, tab.th)],
                         lo = [c[N] * v for (N, v) in zip(tab.N, tab.lo)],
                         hi = [c[N] * v for (N, v) in zip(tab.N, tab.hi)]))
end

"""
    sweep_ylims(tab, rows, normalization; n_legend = 2) -> (ymin, ymax)

Default y-range of a row of panels drawn from `tab` (already normalized), whose bands are those of the rows
`rows` of the table. It contains every exact value and bound drawn, from 0 (lower if a bound is negative), and
leaves room above the data for the legend, of at most `n_legend` entries: in the top-right corner, it spans
most of the panel width, so it would hide the peak at p = 0. For `:peak` the range contains at least (0, 1),
where the smoothed values lie (f̂ ≥ 0 has area f(0) = 1 and 0 ≤ ϕ̂_N ≤ 1).
"""
function sweep_ylims(tab, rows, normalization::Symbol; n_legend::Int = 2)
    vals = [tab.th; tab.lo[rows]; tab.hi[rows]]
    ymin, ymax = min(0.0, minimum(vals)), maximum(vals)
    ymin < 0 && (ymin -= 0.05 * (ymax - ymin))
    ymax = legend_headroom(ymin, ymax, n_legend)
    return normalization === :peak ? (ymin, max(ymax, 1.0)) : (ymin, ymax)
end

"Top of a y-range from `ymin` whose data end at `ymax`, with room above for a legend of `n_legend` entries."
legend_headroom(ymin, ymax, n_legend) = ymin + (ymax - ymin) / (1 - (0.1 + 0.05 * n_legend))

# Suffix of the figure names: none for :peak
norm_tag(normalization::Symbol) = normalization === :peak ? "" : "_$(normalization)"

# Certified band [lo, hi] of N and the level (L, d, s) on the panel `pl`, mirrored to p < 0, labelled
# "<name>, L = …, d = …"; the label says ", strings" for s = true only if `show_strings`
function plot_band!(pl, tab, N, L, d, s; color, show_strings = true, name = "bounds")
    rows = level_rows(tab, N, L, d, s)
    isempty(rows) && return pl
    pm, lom = mirror(tab.p[rows], tab.lo[rows])
    _,  him = mirror(tab.p[rows], tab.hi[rows])
    plot!(pl, pm, lom; fillrange = him, fillalpha = 0.25, lw = 1, color, marker = :circle, ms = 2, msw = 0,
          label = "$name, L = $L, d = $d" * (s && show_strings ? ", strings" : ""))
    return plot!(pl, pm, him; lw = 1, color, marker = :circle, ms = 2, msw = 0, label = "")
end

# Exact smoothed curve (f ⋆ ϕ_N)(p) on the panel `pl` (identical for all levels: each p is taken once)
function plot_exact_smoothed!(pl, tab, N; color = :black, label = "exact")
    rows = findall(==(N), tab.N)
    rows = rows[unique(i -> tab.p[rows[i]], eachindex(rows))]
    rows = rows[sortperm(tab.p[rows])]
    pm, thm = mirror(tab.p[rows], tab.th[rows])
    return plot!(pl, pm, thm; lw = 2, ls = :dash, color, label)
end

# "Fejér kernel", "Fejér vs Jackson kernels"
kernels_title(kernels) = join((sweep_kernel(k).name for k in kernels), " vs ") * (length(kernels) > 1 ? " kernels" : " kernel")

# Empty panel for the smoothed structure factor at N, for the kernels `kernels` and the normalization
# `normalization` (see `normalize_sweep`: φ_N(0) is the area of the kernel of peak 1)
function panel_smoothed(N, ylims; kernels = [:fejer], normalization = :peak)
    ylabel = normalization === :area ? L"(\hat f \star \hat\varphi_N)(p)\,/\,\varphi_N(0)" : L"(\hat f \star \hat\varphi_N)(p)"
    return plot(; xlabel = L"p", ylabel, title = "N = $N, $(kernels_title(kernels))", xlims = (-0.5, 0.5),
                ylims, legend = :topright, framestyle = :box)
end

# One row of panels per entry of `rows`, padded with blank panels to the longest row
function rows_figure(rows)
    ncols = maximum(length, rows)
    for panels in rows, _ in length(panels)+1:ncols
        push!(panels, plot(framestyle = :none, legend = false))
    end
    return plot(reduce(vcat, rows)...; layout = (length(rows), ncols), size = (530 * ncols, 430 * length(rows)),
                margin = 6Plots.mm, dpi = 150)
end

function save_figure(plt, name)
    figname = joinpath(mkpath(PLOTS_1D_DIR),"$(name)_$(Libc.strftime("%d%m_%Hh%M", time())).png")
    savefig(plt, figname)
    println("Figure saved to $figname")
end

# Extend data given on p ≥ 0 to -p by parity (the point p = 0 is not duplicated)
function mirror(p, v)
    idx = [i for i in reverse(eachindex(p)) if p[i] > 0]
    return [-p[idx]; p], [v[idx]; v]
end

# Exact structure factor f̂(p) on [-1/2, 1/2]: regular part, plus an arrow for the Dirac peak m² δ(p) if any
function panel_exact(system, title; R = 400, ylims = (0.0, 1.0))
    model, J, θ = model_params(system)
    p  = range(-0.5, 0.5, length = 801)
    m² = exact_dirac_weight(system)
    critical = model == "TFIM" ? isapprox(abs(θ), J) : iszero(θ)
    S  = exact_structure_factor(system, p; R, cesaro = critical)   # Cesàro window removes the ringing at criticality
    ymax = ylims[2]

    pl = plot(p, S; lw = 2, color = :firebrick, xlabel = L"p", ylabel = L"\hat f(p)", title,
              xlims = (-0.5, 0.5), ylims, legend = :topright, framestyle = :box,
              label = m² > 0 ? L"\hat f_{\rm reg}(p)" : L"\hat f(p)")
    if m² > 0
        plot!(pl, [0, 0], [0, 0.92ymax]; arrow = true, lw = 3, color = :firebrick,
              label = @sprintf("m² δ(p),  m² = %.4f", m²))
    end
    return pl
end

"""
    plot_sf_sweep(filename = :latest; kernel = nothing, normalization = :peak, ylims = nothing, save = true,
                  string_op = nothing)

Read a table written by `sf_sweep_table` and draw one row of panels: the exact structure factor f̂
(with its Dirac peak), then for each N of the table the exact smoothed version (f ⋆ ϕ_N)(p) as a dashed
line, with one shaded band [lo, hi] of certified bounds per relaxation level (L, d, string_op). The kernel
ϕ_N (Fejér, Jackson) is that of the table.
`:latest` uses the most recent sf_sweep_*.csv file of plots/tables/ with the test function `kernel` (`:fejer`,
`:jackson`, or `nothing` for any kernel); for a given file, `kernel` is checked against the table (see
`read_sf_sweep`). The figure is saved in plots/1d/ if `save`.
`normalization = :peak` draws the values as computed, for the kernel ϕ̂_N of peak 1 (area ϕ_N(0), 1/(N+1)
for Fejér); `:area` divides them by ϕ_N(0), for the kernel of area 1, so that the smoothed curves are directly
comparable with f̂ and with each other (see `normalize_sweep`).
All panels share the y-range `ylims`. With `ylims = nothing` it is fitted to the smoothed panels, with room
for the legend above the data, and contains (0, 1) for `:peak` (see `sweep_ylims`). The exact f̂ may then be
cut off at the top, as at the critical point, where it diverges at p = 0.
Tables written before the `string_op` column existed are read as `string_op = false`.
`string_op = true` (resp. `false`) draws only the bands with (resp. without) strings; `nothing` draws all.
The legend says which bands use strings only if the figure also has bands without them.
"""
function plot_sf_sweep(filename = :latest; kernel::Union{Symbol,Nothing} = nothing, normalization = :peak,
                       ylims = nothing, save = true, string_op = nothing)
    tab = normalize_sweep(read_sf_sweep(filename; kernel), normalization)
    println("Table: $(tab.file)")
    model, θ = tab.model, tab.θ

    Ld_list = unique(collect(zip(tab.L, tab.d, tab.s)))   # same colour for a level (L, d, string_op) in all panels
    string_op === nothing || filter!(lvl -> lvl[3] == string_op, Ld_list)
    isempty(Ld_list) && error("plot_sf_sweep: no level with string_op = $string_op in $(tab.file)")
    colors  = palette(:viridis, length(Ld_list) + 1)
    param   = model == "TFIM" ? "g" : "γ"
    show_strings = length(unique(last.(Ld_list))) > 1
    if ylims === nothing
        drawn = findall(i -> (tab.L[i], tab.d[i], tab.s[i]) in Ld_list, eachindex(tab.N))
        n_legend = 1 + maximum(N -> count(lvl -> !isempty(level_rows(tab, N, lvl...)), Ld_list), unique(tab.N))
        ylims = sweep_ylims(tab, drawn, normalization; n_legend)
    end

    panels = Any[panel_exact(tab.system, "$model, $param = $θ: exact structure factor"; ylims)]
    for N in unique(tab.N)
        pl = panel_smoothed(N, ylims; kernels = [tab.kernel], normalization)
        for (k, (L, d, s)) in enumerate(Ld_list)
            plot_band!(pl, tab, N, L, d, s; color = colors[k], show_strings)
        end
        plot_exact_smoothed!(pl, tab, N)
        push!(panels, pl)
    end

    plt = plot(panels...; layout = (1, length(panels)), size = (530 * length(panels), 480), margin = 6Plots.mm, dpi = 150)
    save && save_figure(plt, "sf_sweep_$(kernel_tag(tab.kernel))$(model)_$(θ)$(norm_tag(normalization))")
    return plt
end

"""
    plot_sf_sweep_stack(θ_list = [0.5, 1.0, 1.5]; model = "TFIM", kernel = :fejer, normalization = :peak,
                        ylims = nothing, save = true)

One row of panels per parameter θ of `θ_list` (g for the TFIM, γ for the XY chain), stacked on top of each
other: the exact structure factor f̂, then for each N of the table the exact smoothed curve and the band of
the highest relaxation level only (see `tightest_level`). Row θ reads the most recent table of `kernel` for θ,
plots/tables/sf_sweep_<model>_<θ>_*.csv for `:fejer`, plots/tables/sf_sweep_<kernel>_<model>_<θ>_*.csv for the
others. The figure is saved in plots/1d/ if `save`.
`normalization` is `:peak` or `:area`, as in `plot_sf_sweep`. All panels of a row share the y-range: `ylims`
if given, else the default of `sweep_ylims`, fitted to each row separately. The legend does not say whether
the band uses strings.
"""
function plot_sf_sweep_stack(θ_list = [0.5, 1.0, 1.5]; model = "TFIM", kernel::Symbol = :fejer, normalization = :peak,
                             ylims = nothing, save = true)
    param = model == "TFIM" ? "g" : "γ"
    color = palette(:viridis, 3)[2]
    rows = map(θ_list) do θ
        tab = latest_normalized(model, θ, kernel, normalization)
        println("$param = $θ: $(tab.file)")
        drawn  = mapreduce(N -> level_rows(tab, N, tightest_level(tab, N)...), vcat, unique(tab.N))
        ylims_ = ylims === nothing ? sweep_ylims(tab, drawn, normalization) : ylims
        panels = Any[panel_exact(tab.system, "$model, $param = $(tab.θ): exact structure factor"; ylims = ylims_)]
        for N in unique(tab.N)
            pl = panel_smoothed(N, ylims_; kernels = [kernel], normalization)
            plot_band!(pl, tab, N, tightest_level(tab, N)...; color, show_strings = false)
            plot_exact_smoothed!(pl, tab, N)
            push!(panels, pl)
        end
        panels
    end
    plt = rows_figure(rows)
    save && save_figure(plt, "sf_sweep_stack_$(kernel_tag(kernel))$(model)$(norm_tag(normalization))")
    return plt
end

# Most recent table of `kernel` for the chain `model` at θ, normalized by `normalization`
function latest_normalized(model, θ, kernel, normalization)
    prefix = "sf_sweep_$(kernel_tag(kernel))$(model)_$(Float64(θ))_"
    return normalize_sweep(read_sf_sweep(latest_sf_sweep(; prefix, kernel)), normalization)
end

"""
    plot_sf_sweep_compare(θ_list = [0.5, 1.0, 1.5]; model = "TFIM", kernels = [:fejer, :jackson], ylims = nothing,
                          save = true)

Comparison of the test functions `kernels`, one row of panels per parameter θ of `θ_list`: the exact structure
factor f̂, then for each N common to the most recent tables of all kernels for θ, the exact smoothed curve
(dashed) and the band of the highest relaxation level (see `tightest_level`) of each kernel, one colour per
kernel. The kernels are normalized to area 1 (see `normalize_sweep`), so that every curve approximates f̂.
All panels of a row share the y-range: `ylims` if given, else fitted to the row as in `sweep_ylims`.
The figure is saved in plots/1d/ if `save`.
"""
function plot_sf_sweep_compare(θ_list = [0.5, 1.0, 1.5]; model = "TFIM", kernels = [:fejer, :jackson], ylims = nothing,
                               save = true)
    param  = model == "TFIM" ? "g" : "γ"
    colors = [palette(:default)[k] for k in eachindex(kernels)]
    rows = map(θ_list) do θ
        tabs = [latest_normalized(model, θ, kernel, :area) for kernel in kernels]
        foreach(tab -> println("$param = $θ, $(sweep_kernel(tab.kernel).name) kernel: $(tab.file)"), tabs)
        Ns = intersect((unique(tab.N) for tab in tabs)...)
        isempty(Ns) && error("plot_sf_sweep_compare: no N common to the tables of $param = $θ")
        lims = [sweep_ylims(tab, mapreduce(N -> level_rows(tab, N, tightest_level(tab, N)...), vcat, Ns), :area;
                            n_legend = 2 * length(kernels)) for tab in tabs]
        ylims_ = ylims === nothing ? (minimum(first, lims), maximum(last, lims)) : ylims
        panels = Any[panel_exact(tabs[1].system, "$model, $param = $(tabs[1].θ): exact structure factor"; ylims = ylims_)]
        for N in Ns
            pl = panel_smoothed(N, ylims_; kernels, normalization = :area)
            for (tab, color) in zip(tabs, colors)
                name = sweep_kernel(tab.kernel).name
                plot_band!(pl, tab, N, tightest_level(tab, N)...; color, show_strings = false, name = "$name bounds")
                plot_exact_smoothed!(pl, tab, N; color, label = "$name exact")
            end
            push!(panels, pl)
        end
        panels
    end
    plt = rows_figure(rows)
    save && save_figure(plt, "sf_sweep_compare_$(join(kernels, '_'))_$(model)")
    return plt
end

"""
    plot_sf_sweep_gaps(θ_list = [0.5, 1.0, 1.5]; model = "TFIM", kernels = [:fejer, :jackson], normalization = :area,
                       gap_floor = 1e-9, save = true)

Width hi - lo of the band of the highest relaxation level (see `tightest_level`) against p ∈ [0, 1/2], on a log
scale shared by the panels: one panel per parameter θ of `θ_list`, one colour per N and one line style per
kernel (most recent table of each kernel for θ). The legend gives N and the level of the first kernel, and in
its title the line style of each kernel; the y-range leaves room above the data for it. With
`normalization = :area` the widths of different kernels are comparable (see `normalize_sweep`). Widths below
`gap_floor` (solver precision) are drawn at `gap_floor`. The figure is saved in plots/1d/ if `save`.
"""
function plot_sf_sweep_gaps(θ_list = [0.5, 1.0, 1.5]; model = "TFIM", kernels = [:fejer, :jackson],
                            normalization = :area, gap_floor = 1e-9, save = true)
    param  = model == "TFIM" ? "g" : "γ"
    styles = [(:solid, "solid"), (:dash, "dashed"), (:dot, "dotted"), (:dashdot, "dash-dot")]
    legendtitle = length(kernels) > 1 ?
                  join(("$(sweep_kernel(k).name) $name" for (k, (_, name)) in zip(kernels, styles)), ", ") : nothing
    gaps, n_legend = Float64[], 0
    panels = map(θ_list) do θ
        tabs   = [latest_normalized(model, θ, kernel, normalization) for kernel in kernels]
        Ns     = sort!(union((unique(tab.N) for tab in tabs)...))
        colors = palette(:viridis, length(Ns) + 1)
        pl = plot(xlabel = L"p", ylabel = "upper bound − lower bound", yscale = :log10,
                  title = "$model, $param = $θ, $(kernels_title(kernels))", xlims = (0, 0.5), legend = :topright,
                  legend_title = legendtitle, framestyle = :box)
        for (k, (tab, (ls, _))) in enumerate(zip(tabs, styles)), N in unique(tab.N)
            L, d, s = tightest_level(tab, N)
            rows = level_rows(tab, N, L, d, s)
            gap  = max.(tab.hi[rows] .- tab.lo[rows], gap_floor)
            append!(gaps, gap)
            plot!(pl, tab.p[rows], gap; lw = 1.5, ls, color = colors[searchsortedfirst(Ns, N)], marker = :circle,
                  ms = 3, msw = 0, label = k == 1 ? "N = $N, L = $L" : "")
        end
        n_legend = max(n_legend, length(unique(tabs[1].N)) + (legendtitle === nothing ? 0 : 1))
        pl
    end
    lo, hi = log10.(extrema(gaps))
    ylims  = exp10.((lo - 0.05 * (hi - lo), legend_headroom(lo, hi, n_legend)))
    plt = plot(panels...; layout = (1, length(panels)), link = :y, ylims, size = (530 * length(panels), 450),
               margin = 6Plots.mm, dpi = 150)
    save && save_figure(plt, "sf_sweep_gaps_$(join(kernels, '_'))_$(model)$(norm_tag(normalization))")
    return plt
end

# sf_sweep_table(system; kernel = :fejer)                  # long: one SDP per (N, L, d, p)
# sf_sweep_table(system; kernel = :fejer, string_op_list = [false, true])   # twice as many SDPs: without and with strings
# sf_sweep_table(system; kernel = :jackson)
# plot_sf_sweep(; kernel = :fejer)                         # most recent table of plots/tables/
# plot_sf_sweep(; kernel = :fejer, string_op = true)       # only the bands with strings
# plot_sf_sweep(; kernel = :jackson, normalization = :area)
# plot_sf_sweep_stack([0.5, 1.0, 1.5]; kernel = :fejer)    # one row per g, highest level only
# plot_sf_sweep_stack([0.5, 1.0, 1.5]; kernel = :jackson, normalization = :area)
# plot_sf_sweep_compare([0.5, 1.0, 1.5]; kernels = [:fejer, :jackson])
# plot_sf_sweep_gaps([0.5, 1.0, 1.5]; kernels = [:fejer, :jackson])


