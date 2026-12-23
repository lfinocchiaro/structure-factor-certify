#=
Certified bounds for square-lattice models in the thermodynamic limit: the observables and the tables and figures of
notebooks/square_lattice_tests.ipynb (sections 3 and 4), which includes this file, with the notebook's parameters as
defaults. Also run by runs/main.jl. Tables go to plots/tables/, figures to plots/2d/.

  square_levels_table / plot_square_levels:  energy per site and one observable per model (Heisenberg, J₁-J₂ at
                                             J₂ = 0.5, TFIM at g = 3), at several levels (L, basis), without and
                                             with the RDM constraints of `rdm_shape`, or with each level's own
                                             RDM variants (L, basis, rdms)
  square_tfim_X_table / plot_square_tfim_X:  ⟨X⟩ of the TFIM vs g across g_c ≈ 3.044, at several levels

Usage (from the repository root, `julia --project=examples`):
  include("examples/square_lattice_plots.jl")
  plot_square_levels(square_levels_table());  plot_square_tfim_X(square_tfim_X_table())
=#
using StructureFactorCertify
using Dualization, Mosek, MosekTools
using Printf, DelimitedFiles, Plots

const TABLES_DIR   = joinpath(@__DIR__, "..", "plots", "tables")   # CSV tables
const PLOTS_2D_DIR = joinpath(@__DIR__, "..", "plots", "2d")       # figures

optimizer = Dualization.dual_optimizer(Mosek.Optimizer)

const E0_HEIS = -0.66944   # Heisenberg energy per site (QMC: Sandvik, PRB 56, 11678 (1997))
const G_C     = 3.044      # critical field of the square TFIM (QMC: Blöte and Deng, PRE 66, 066110 (2002))

const SQUARE_LEVELS = [(3, "contiguous"), (4, "contiguous"), (5, "contiguous")]   # (L, basis), d = 2

square_stamp() = Libc.strftime("%d%m_%Hh%M", time())

# Name of the basis of a level in tables and figures: "contiguous" or "full" (with d = 2), or the tag of a moment
# basis, e.g. "F2+C3" for [Full(2), Contiguous(3)]
basis_name(basis::AbstractString) = basis
basis_name(basis) = basis_tag(basis)

# RDM variants of a level (L, basis) or (L, basis, rdms): its own vector rdms, otherwise `default`
level_rdms(level, default) = length(level) ≥ 3 ? level[3] : default

# σᵃ_r at the centre of the L×L window
site_observable(L, a) = from_monomial(PauliMonomial(L^2, square_term(L, (L ÷ 2 + 1, L ÷ 2 + 1, a))))

# σᵃ_r σᵃ_{r+δ}, with the pair centred in the window
function correlator(L, δ, a = 3)
    r = [(L - abs(δ[k])) ÷ 2 + 1 - min(0, δ[k]) for k in 1:2]
    return from_monomial(PauliMonomial(L^2, square_term(L, (r[1], r[2], a), (r[1] + δ[1], r[2] + δ[2], a))))
end

"""Certified interval (lo, hi) ∋ ⟨obs⟩ at the level (L, d, basis), with translation invariance, and the solve time.
`basis` is "contiguous" or "full" with the degree `d`, or a moment basis such as `[Full(2), Contiguous(3)]` (then
`d` is not used)."""
function tl_bounds(int, obs; L, d = 2, basis = "contiguous", rdm_shape = nothing, optimizer = optimizer)
    relax = basis isa AbstractString ? Relaxation(; L, d, basis, rdm_shape, use_translation = true) :
                                       Relaxation(; L, basis, rdm_shape, use_translation = true)
    t = @elapsed (lo, hi), _ = compute_bounds(GS_Observable_Problem(Square_Lattice_2D(2, int), obs), relax;
                                              optimizer, verbose = false)
    return lo, hi, t
end

# Display name of an RDM shape or of its label (`rdm_shape_label`): "no RDM", "2×2 RDM", "2×3 RDM", "2×2 + plus RDM"
function rdm_label(label::AbstractString)
    label == "none" && return "no RDM"
    name(s) = occursin(r"^\d+$", s) ? "$s×$s" : occursin(r"^\d+x\d+$", s) ? replace(s, "x" => "×") : s
    return join(name.(split(label, "+")), " + ") * " RDM"
end
rdm_label(rdm_shape) = rdm_label(rdm_shape_label(rdm_shape))

"Most recently modified non-empty `<prefix>*.csv` file in `dir`."
function latest_square(prefix; dir = TABLES_DIR)
    files = [joinpath(dir, f) for f in readdir(dir) if startswith(f, prefix) && endswith(f, ".csv")]
    filter!(f -> countlines(f) ≥ 2, files)
    isempty(files) && error("latest_square: no non-empty $(prefix)*.csv file in $dir")
    return files[argmax(mtime.(files))]
end

csv_text(s) = "\"" * replace(string(s), "\"" => "\"\"") * "\""   # quoted CSV field (the names contain commas)


# =====================================================================================================
# Bounds at several levels of the relaxation
# =====================================================================================================

"""Cases (model, interaction, observable name, L -> observable, reference (value, label) or nothing) of
`square_levels_table`. The Heisenberg references assume J = 1."""
function square_level_cases(; heis = Heisenberg_2D_Interaction(1.0), j1j2 = J1J2_2D_Interaction(1.0, 0.5),
                            tfim = TFIM_2D_Interaction(1.0, 3.0))
    return [
        ("Heisenberg", heis, "energy per site", L -> energy_density(heis, L), (E0_HEIS, "QMC")),
        ("Heisenberg", heis, "⟨ZZ⟩, nearest neighbours", L -> correlator(L, (1, 0)), (2 * E0_HEIS / 3, "symmetric ground state")),
        ("J₁-J₂, J₂ = $(j1j2.J2)", j1j2, "energy per site", L -> energy_density(j1j2, L), nothing),
        ("J₁-J₂, J₂ = $(j1j2.J2)", j1j2, "⟨ZZ⟩, diagonal neighbours", L -> correlator(L, (1, 1)), nothing),
        ("TFIM, g = $(tfim.g)", tfim, "energy per site", L -> energy_density(tfim, L), nothing),
        ("TFIM, g = $(tfim.g)", tfim, "⟨X⟩", L -> site_observable(L, 1), nothing),
    ]
end

"""
    square_levels_table(; levels = SQUARE_LEVELS, rdm_shape = [2, :plus], cases = square_level_cases(), optimizer,
                        dir = TABLES_DIR, file = nothing)

Certified intervals for each level, case and RDM variant, in `dir`/table_square_levels_<date>.csv, one row each,
written as soon as it is computed. With `file`, the rows are appended to that existing table instead. Returns the
file name.

A level is (L, basis) or (L, basis, rdms):
- `basis` as in `tl_bounds`: "contiguous" or "full" with d = 2, or a moment basis such as `[Full(2), Contiguous(3)]`,
- `rdms` the RDM variants of the level, each `nothing` or an `rdm_shape` of `Relaxation`: e.g. `[nothing, [2, :plus]]`,
  or `[3]` for 3×3 squares only. Without it: no RDM, then `rdm_shape`.
A level may appear several times with different variants, e.g. a costly variant at the end of `levels`: the figure
groups them.
"""
function square_levels_table(; levels = SQUARE_LEVELS, rdm_shape = [2, :plus], cases = square_level_cases(),
                             optimizer = optimizer, dir = TABLES_DIR, file = nothing)
    append = file !== nothing
    append || (file = joinpath(mkpath(dir), "table_square_levels_$(square_stamp()).csv"))
    rdms = rdm_shape === nothing ? (nothing,) : (nothing, rdm_shape)
    open(file, append ? "a" : "w") do io
        append || println(io, "model,observable,L,basis,rdm_shape,lo,hi,time_s,ref,ref_label")
        for level in levels, (model, int, name, obs, ref) in cases, rdm in level_rdms(level, rdms)
            L, basis = level[1], level[2]
            lo, hi, t = tl_bounds(int, obs(L); L, basis, rdm_shape = rdm, optimizer)
            @printf("%-18s %-26s L=%d %-10s %-20s: %9.5f ≤ ⟨O⟩ ≤ %9.5f   (%.1f s)\n",
                    model, name, L, basis_name(basis), rdm_label(rdm), lo, hi, t)
            flush(stdout)
            r, r_label = ref === nothing ? ("", "") : (ref[1], csv_text(ref[2]))
            println(io, join((csv_text(model), csv_text(name), L, basis_name(basis), rdm_shape_label(rdm), lo, hi, t, r,
                              r_label), ','))
            flush(io)
        end
    end
    println(append ? "Rows appended to $file" : "Table written to $file")
    return file
end

"""Table of `square_levels_table`: cases (model, observable), levels (L, basis) and RDM labels in order of
appearance, bounds[case][(level, rdm)] = (lo, hi), refs[case] = (value, label) or nothing."""
function read_square_levels(file)
    M, header = readdlm(file, ',', Any; header = true)
    col = Dict(String(h) => j for (j, h) in enumerate(vec(header)))
    rows = axes(M, 1)
    case(i)  = (String(M[i, col["model"]]), String(M[i, col["observable"]]))
    level(i) = (Int(M[i, col["L"]]), String(M[i, col["basis"]]))
    function rdm(i)   # older tables: column rdm_size (k for a k×k square, 0 without), or no column (no RDM)
        haskey(col, "rdm_shape") && return string(M[i, col["rdm_shape"]])   # readdlm parses the label "2" as 2
        k = haskey(col, "rdm_size") ? Int(M[i, col["rdm_size"]]) : 0
        return k == 0 ? "none" : string(k)
    end
    cases = unique(case.(rows))
    bounds = Dict(c => Dict((level(i), rdm(i)) => (Float64(M[i, col["lo"]]), Float64(M[i, col["hi"]]))
                            for i in rows if case(i) == c) for c in cases)
    refs = Dict(case(i) => (M[i, col["ref"]] == "" ? nothing : (Float64(M[i, col["ref"]]), String(M[i, col["ref_label"]])))
                for i in rows)
    return (; cases, levels = unique(level.(rows)), rdms = unique(rdm.(rows)), bounds, refs)
end

# Intervals of one observable: at each level, one bar per RDM shape, side by side; `ref` = (value, label) adds a
# dashed line, `labels = false` hides the labels of the bars
function plot_level_bars(bounds, levels, rdms; ref = nothing, labels = true, kwargs...)
    n, m = length(levels), length(rdms)
    plt = plot(; xticks = (1:n, ["L=$L $basis" for (L, basis) in levels]), xlims = (0.5, n + 0.5), xrotation = 20, kwargs...)
    for (j, rdm) in enumerate(rdms)
        shift = m == 1 ? 0.0 : 0.3 * ((j - 1) / (m - 1) - 0.5)
        bars = [(i + shift, bounds[(level, rdm)]...) for (i, level) in enumerate(levels) if haskey(bounds, (level, rdm))]
        for (p, (x, lo, hi)) in enumerate(bars)
            plot!(plt, [x, x], [lo, hi]; lw = 3, color = j, label = labels && p == 1 ? rdm_label(rdm) : "")
            scatter!(plt, [x, x], [lo, hi]; marker = :hline, ms = 10, color = j, label = "")
        end
    end
    ref === nothing || hline!(plt, [ref[1]]; ls = :dash, color = :red, label = ref[2])
    plot!(plt; legend = labels || ref !== nothing ? :best : false)
    return plt
end

"One panel per case of a `square_levels_table` table (`:latest`: the most recent one in plots/tables/)."
function plot_square_levels(file = :latest; save = true)
    file === :latest && (file = latest_square("table_square_levels_"))
    println("Table: $file")
    tab = read_square_levels(file)
    # a case keeps only the levels it has results for (e.g. a run that stopped during the last level)
    levels(c) = filter(l -> any(haskey(tab.bounds[c], (l, r)) for r in tab.rdms), tab.levels)
    panels = [plot_level_bars(tab.bounds[c], levels(c), tab.rdms; ref = tab.refs[c], labels = i == 1,
                              title = "$(c[1]): $(c[2])") for (i, c) in enumerate(tab.cases)]
    isodd(length(panels)) && push!(panels, plot(; framestyle = :none))
    rows = length(panels) ÷ 2
    fig = plot(panels...; layout = (rows, 2), size = (950, 335rows), titlefontsize = 10)
    if save   # the figure gets the stamp of its table
        m = match(r"_(\d{4}_\d{2}h\d{2})\.csv$", basename(file))
        stamp = m === nothing ? square_stamp() : m[1]
        figname = joinpath(mkpath(PLOTS_2D_DIR), "square_lattice_levels_$(stamp).png")
        savefig(fig, figname)
        println("Figure saved to $figname")
    end
    return fig
end


# =====================================================================================================
# Transverse magnetisation of the TFIM across the transition
# =====================================================================================================

"""
    square_tfim_X_table(; g_list = 2.0:0.1:4.0, levels = SQUARE_LEVELS, rdm_shape = [2, :plus], optimizer,
                        dir = TABLES_DIR)

Certified intervals for ⟨X⟩ of the square TFIM (J = 1) for each g, level and RDM variant, in
`dir`/table_square_TFIM_X_<date>.csv: one row per g, written as soon as it is computed, columns `g`,
`lo_L<L>_<basis>_rdm<shape>`, `hi_...`. Levels (L, basis) or (L, basis, rdms) as in `square_levels_table`; a level
without its own variants rdms is computed with the RDM constraints of `rdm_shape` only. Returns the file name.
"""
function square_tfim_X_table(; g_list = 2.0:0.1:4.0, levels = SQUARE_LEVELS, rdm_shape = [2, :plus],
                             optimizer = optimizer, dir = TABLES_DIR)
    file = joinpath(mkpath(dir), "table_square_TFIM_X_$(square_stamp()).csv")
    columns = [(level[1], level[2], rdm) for level in levels for rdm in level_rdms(level, (rdm_shape,))]
    header = ["g"; vec(["$(s)_L$(L)_$(basis_name(basis))_rdm$(rdm_shape_label(rdm))" for s in ("lo", "hi"), (L, basis, rdm) in columns])]
    open(file, "w") do io
        writedlm(io, permutedims(header), ',')
        for g in g_list
            int = TFIM_2D_Interaction(1.0, g)
            t = @elapsed row = [tl_bounds(int, site_observable(L, 1); L, basis, rdm_shape = rdm, optimizer)[1:2]
                                for (L, basis, rdm) in columns]
            writedlm(io, permutedims([g; collect(Iterators.flatten(row))]), ',')
            flush(io)
            @printf("g = %.2f:%s   (%.1f s)\n", g, join([@sprintf("  [%.5f, %.5f]", lo, hi) for (lo, hi) in row]), t)
            flush(stdout)
        end
    end
    println("Table written to $file")
    return file
end

"""Table of `square_tfim_X_table`: g, levels (L, basis, rdm label), lo[i, k] ≤ ⟨X⟩ ≤ hi[i, k] at g[i] and level k.
Older columns without the suffix _rdm<label> have no RDM."""
function read_square_sweep(file)
    M, header = readdlm(file, ',', Float64; header = true)
    levels = map(vec(header)[2:2:end]) do c
        m = match(r"^lo_L(\d+)_([^_]+)(?:_rdm(.+))?$", c)   # basis: "contiguous", "full" or a tag such as "F2+C3"
        (parse(Int, m[1]), String(m[2]), m[3] === nothing ? "none" : String(m[3]))
    end
    return (; g = M[:, 1], levels, lo = M[:, 2:2:end], hi = M[:, 3:2:end])
end

"""One band [lo, hi] of ⟨X⟩ vs g per level of a `square_tfim_X_table` table (`:latest`: the most recent one in
plots/tables/), or of several tables, given as a vector of files (e.g. tables with different g grids)."""
function plot_square_tfim_X(file = :latest; save = true)
    file === :latest && (file = latest_square("table_square_TFIM_X_"))
    files = file isa AbstractVector ? file : [file]
    fig = plot(; xlabel = "g", ylabel = "⟨X⟩", title = "Square TFIM (J = 1): certified bounds on ⟨X⟩",
               legend = :topright, framestyle = :box, size = (700, 500))
    k = 0   # colour: one per band, across the tables
    for f in files
        println("Table: $f")
        tab = read_square_sweep(f)
        for (j, (L, basis, rdm)) in enumerate(tab.levels)
            k += 1
            plot!(fig, tab.g, tab.lo[:, j]; fillrange = tab.hi[:, j], fillalpha = 0.25, lw = 1, color = k,
                  marker = :circle, ms = 2, msw = 0, label = "L=$L $basis, $(rdm_label(rdm))")
            plot!(fig, tab.g, tab.hi[:, j]; lw = 1, color = k, marker = :circle, ms = 2, msw = 0, label = "")
        end
    end
    vline!(fig, [G_C]; color = :gray, ls = :dot, label = "g_c ≈ $G_C")
    if save
        figname = joinpath(mkpath(PLOTS_2D_DIR), "square_tfim_X_sweep_$(square_stamp()).png")
        savefig(fig, figname)
        println("Figure saved to $figname")
    end
    return fig
end
