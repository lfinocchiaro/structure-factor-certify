# Two-time correlators f(x, t_f) = ⟨σᵃ₀(0) σᵇₓ(t_f)⟩ in the ground state of a chain: certified bounds on Re f and
# Im f as functions of t_f, for several relaxation levels, stored in a CSV table of plots/tables/ and plotted from
# it (figures in plots/1d/). Used by notebooks/two_time_correlators.ipynb.

using StructureFactorCertify
using Dualization, Mosek, MosekTools
using Printf, DelimitedFiles, Plots, LaTeXStrings

const SFC = StructureFactorCertify
const TABLES_DIR   = joinpath(@__DIR__, "..", "plots", "tables")   # CSV tables
const PLOTS_1D_DIR = joinpath(@__DIR__, "..", "plots", "1d")       # figures

optimizer = Dualization.dual_optimizer(Mosek.Optimizer)

# (model name, J, parameter θ) of a chain, and back
function chain_params(system::Spin_Lattice_1D)
    int = system.interaction
    int isa TFIM_1D_Interaction && return ("TFIM", int.J, int.g)
    int isa XY_1D_Interaction   && return ("XY", int.J, int.γ)
    error("two_time_plots: unsupported interaction $int")
end

function chain_from_params(model, J, θ)
    model == "TFIM" && return Spin_Lattice_1D(2, TFIM_1D_Interaction(J, θ))
    model == "XY"   && return Spin_Lattice_1D(2, XY_1D_Interaction(J, θ))
    error("two_time_plots: unsupported model $model")
end

"""
    time_level(L, d, kt, d_time; string_op = true)

Relaxation level (L, d, kt, d_time): contiguous bases, translation invariance and, unless `string_op = false`,
the string operators on the central bond in the static part (C5) (see `Relaxation`).
"""
time_level(L, d, kt, d_time; string_op::Bool = true) =
    TimeRelaxation(; static = Relaxation(; L, d, basis = "contiguous", use_translation = true, string_op), kt, d_time)

"""
    relaxation_summary(system, level = (5, 2, 1, 2); x = 1, t_f = 1.0, string_op = true)

Build (without solving) the relaxation of f(x, t_f) at the level (L, d, kt, d_time) and print its blocks and
constraints.
"""
function relaxation_summary(system::Spin_Lattice_1D, level = (5, 2, 1, 2); x = 1, t_f = 1.0, string_op::Bool = true)
    trelax = time_level(level...; string_op)
    prob = TwoTimeCorrelator_Problem(system, x, t_f)
    SFC.build_time_relaxation!(SFC.JuMP.Model(), system, trelax, t_f, SFC.two_time_objective(prob, level[1]); verbose = true)
    return nothing
end


# =====================================================================================================
# Table: certified bounds on Re f(x, t_f) and Im f(x, t_f), stored in a single CSV file
# =====================================================================================================

"""
    two_time_table(system; x_list = [0, 1], t_f_list = 0:0.25:2, levels = [(5, 2, 1, 2), (7, 2, 1, 2), (5, 2, 2, 2)],
                   a = 3, b = 3, string_op = true, optimizer, verbose = true, dir = TABLES_DIR)

Certified bounds on Re f(x, t_f) and Im f(x, t_f), f(x, t_f) = ⟨σᵃ₀(0) σᵇₓ(t_f)⟩, for every x in `x_list`, t_f in
`t_f_list` and relaxation level (L, d, kt, d_time) in `levels` (`time_level`, with string operators unless
`string_op = false`), stored in `dir`/two_time_<model>_<θ>_<date>.csv. One model per (x, level), reused for all
t_f (`compute_time_sweep`). One row per (x, level, t_f), with columns
`model,J,theta,a,b,strings,x,L,d,kt,d_time,t_f,re_lo,re_hi,im_lo,im_hi`, written as soon as it is computed (an
interrupted run leaves a usable partial file). Returns the file name.
"""
function two_time_table(system::Spin_Lattice_1D; x_list = [0, 1], t_f_list = 0:0.25:2,
                        levels = [(5, 2, 1, 2), (7, 2, 1, 2), (5, 2, 2, 2)], a = 3, b = 3, string_op::Bool = true,
                        optimizer = optimizer, verbose = true, dir = TABLES_DIR)
    model, J, θ = chain_params(system)
    filename = joinpath(mkpath(dir), "two_time_$(model)_$(θ)_$(Libc.strftime("%d%m_%Hh%M", time())).csv")
    t0 = time()
    open(filename, "w") do io
        println(io, "model,J,theta,a,b,strings,x,L,d,kt,d_time,t_f,re_lo,re_hi,im_lo,im_hi")
        blocks = [(level, x) for level in levels for x in x_list]   # x varies fastest
        for (k, ((L, d, kt, d_time), x)) in enumerate(blocks)
            verbose && (println("\n[$k/$(length(blocks))] x = $x, (L, d, kt, d_time) = $((L, d, kt, d_time)), ",
                                "$(round((time() - t0) / 60; digits = 1)) min elapsed"); flush(stdout))
            prob = TwoTimeCorrelator_Problem(system, x, first(t_f_list); a, b)
            write_row(t_f, re, im_) =
                (println(io, join((model, J, θ, a, b, string_op, x, L, d, kt, d_time, t_f, re..., im_...), ',')); flush(io))
            compute_time_sweep(prob, time_level(L, d, kt, d_time; string_op), collect(t_f_list); optimizer, verbose,
                               callback = write_row)
        end
    end
    verbose && println("\nTable written in $(round((time() - t0) / 60; digits = 1)) min: $filename")
    return filename
end


# =====================================================================================================
# Figures
# =====================================================================================================

"Most recently modified two_time_*.csv file in `dir` that contains data."
function latest_two_time(; dir = TABLES_DIR)
    files = [joinpath(dir, f) for f in readdir(dir) if startswith(f, "two_time_") && endswith(f, ".csv")]
    filter!(f -> countlines(f) ≥ 2, files)
    isempty(files) && error("latest_two_time: no non-empty two_time_*.csv file in $dir")
    return files[argmax(mtime.(files))]
end

# Columns of a table written by two_time_table, and its levels (L, d, kt, d_time) in order of appearance
function read_two_time(filename)
    println("Table: $filename")
    M, hdr = readdlm(filename, ','; header = true)
    col = Dict(string(h) => k for (k, h) in enumerate(vec(hdr)))
    haskey(col, "tau") && (col["t_f"] = col["tau"])   # tables written before the column was renamed
    column(name) = M[:, col[name]]
    t = (model = string(M[1, col["model"]]), J = Float64(M[1, col["J"]]), θ = Float64(M[1, col["theta"]]),
         a = Int(M[1, col["a"]]), b = Int(M[1, col["b"]]),
         strings = haskey(col, "strings") && string(M[1, col["strings"]]) == "true")   # older tables: no strings
    t.strings && println("  (with string operators)")
    data = Dict(c => (c in ("t_f", "re_lo", "re_hi", "im_lo", "im_hi") ? Float64 : Int).(column(c))
                for c in ("x", "L", "d", "kt", "d_time", "t_f", "re_lo", "re_hi", "im_lo", "im_hi"))
    levels = unique(collect(zip(data["L"], data["d"], data["kt"], data["d_time"])))
    return t, data, levels
end

level_label(L, d, kt, d_time) = "L = $L, d = $d, kₜ = $kt" * (d_time == d ? "" : ", d_time = $d_time")
correlator_label(a, b) = "\\langle $("XYZ"[a])_0(0)\\, $("XYZ"[b])_x(t_f) \\rangle"   # LaTeX

# Rows of the table for x and a level, sorted by t_f
function level_rows(data, x, level)
    rows = findall(i -> data["x"][i] == x && (data["L"][i], data["d"][i], data["kt"][i], data["d_time"][i]) == level,
                   eachindex(data["x"]))
    return rows[sortperm(data["t_f"][rows])]
end

"""
    print_equal_time(filename = :latest)

At t_f = 0, f(x, 0) = ⟨Z₀Zₓ⟩ is real and the bounds on Re f are the static bounds: print them next to the
exact equal-time correlation of the infinite chain (`exact_correlations`), for each x and level of the table.
"""
function print_equal_time(filename = :latest)
    filename === :latest && (filename = latest_two_time())
    t, data, levels = read_two_time(filename)
    (t.a, t.b) == (3, 3) || error("print_equal_time: exact values only for ⟨Z₀(0) Zₓ(t_f)⟩")
    f_exact = exact_correlations(chain_from_params(t.model, t.J, t.θ), maximum(data["x"]))
    for x in sort(unique(data["x"])), level in levels, i in level_rows(data, x, level)
        iszero(data["t_f"][i]) || continue
        @printf("x = %d, %-18s  %.5f ≤ Re f(x, 0) ≤ %.5f    |Im f| ≤ %.0e    exact ⟨Z₀Zₓ⟩ = %.5f\n", x,
                level_label(level...), data["re_lo"][i], data["re_hi"][i],
                max(abs(data["im_lo"][i]), abs(data["im_hi"][i])), f_exact[x + 1])
    end
end

"""
    plot_two_time(filename = :latest; save = true)

Read a table written by `two_time_table` and draw, for each x (columns), the certified bounds on Re f(x, t_f)
(top) and Im f(x, t_f) (bottom) as functions of t_f, one shaded band per relaxation level. `:latest` uses the
most recent two_time_*.csv file of plots/tables/. The figure is saved in plots/1d/ if `save`.
"""
function plot_two_time(filename = :latest; save = true)
    filename === :latest && (filename = latest_two_time())
    t, data, levels = read_two_time(filename)
    x_list = sort(unique(data["x"]))
    colors = palette(:viridis, length(levels) + 1)
    param = t.model == "TFIM" ? "g" : "γ"
    panels = Any[]
    for (part, ylabel) in (("re", L"\mathrm{Re}\, f(x, t_f)"), ("im", L"\mathrm{Im}\, f(x, t_f)")), x in x_list
        pl = plot(xlabel = L"t_f", ylabel = ylabel, title = "$(t.model), $param = $(t.θ), x = $x",
                  ylims = (-1.05, 1.05), legend = :bottomleft, framestyle = :box)
        for (k, level) in enumerate(levels)
            rows = level_rows(data, x, level)
            isempty(rows) && continue
            t_f, lo, hi = data["t_f"][rows], data["$(part)_lo"][rows], data["$(part)_hi"][rows]
            plot!(pl, t_f, lo; fillrange = hi, fillalpha = 0.25, lw = 1, color = colors[k], marker = :circle, ms = 2,
                  msw = 0, label = level_label(level...))
            plot!(pl, t_f, hi; lw = 1, color = colors[k], marker = :circle, ms = 2, msw = 0, label = "")
        end
        push!(panels, pl)
    end
    plt = plot(panels...; layout = (2, length(x_list)), size = (520 * length(x_list), 880), margin = 6Plots.mm, dpi = 150,
               plot_title = latexstring("\\mathrm{Certified\\ bounds\\ on}\\ f(x, t_f) = ", correlator_label(t.a, t.b),
                                        "\\mathrm{,\\ ", t.strings ? "with" : "without", "\\ string\\ operators}"))
    save && save_figure(plt, "two_time_$(t.model)_$(t.θ)")
    return plt
end

"""
    plot_two_time_widths(filename = :latest; save = true, width_floor = 1e-9)

Width of the certified intervals on Re f(x, t_f) and Im f(x, t_f) as a function of t_f, on a log scale, one line
per relaxation level (solid: Re, dashed: Im), one panel per x: how fast the bounds loosen in time, and how much a
level helps. Widths below `width_floor` (solver precision; they can be slightly negative) are drawn at
`width_floor`.
"""
function plot_two_time_widths(filename = :latest; save = true, width_floor = 1e-9)
    filename === :latest && (filename = latest_two_time())
    t, data, levels = read_two_time(filename)
    x_list = sort(unique(data["x"]))
    colors = palette(:viridis, length(levels) + 1)
    panels = Any[]
    for x in x_list
        pl = plot(xlabel = L"t_f", ylabel = "width of the bounds", yscale = :log10,
                  title = "x = $x, $(t.strings ? "with" : "without") string operators",
                  ylims = (width_floor / 3, 5), yticks = 10.0 .^ reverse(0:-2:floor(Int, log10(width_floor))),
                  legend = :bottomright, framestyle = :box)
        for (k, level) in enumerate(levels)
            rows = level_rows(data, x, level)
            isempty(rows) && continue
            width(part) = max.(data["$(part)_hi"][rows] .- data["$(part)_lo"][rows], width_floor)
            plot!(pl, data["t_f"][rows], width("re"); lw = 2, color = colors[k], marker = :circle, ms = 2, msw = 0,
                  label = "Re, " * level_label(level...))
            plot!(pl, data["t_f"][rows], width("im"); lw = 2, ls = :dash, color = colors[k], marker = :circle, ms = 2,
                  msw = 0, label = "Im")
        end
        push!(panels, pl)
    end
    plt = plot(panels...; layout = (1, length(x_list)), size = (520 * length(x_list), 440), margin = 6Plots.mm, dpi = 150)
    save && save_figure(plt, "two_time_widths_$(t.model)_$(t.θ)")
    return plt
end

function save_figure(plt, stem)
    figname = joinpath(mkpath(PLOTS_1D_DIR),"$(stem)_$(Libc.strftime("%d%m_%Hh%M", time())).png")
    savefig(plt, figname)
    println("Figure saved to $figname")
end

# two_time_table(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5)))   # long: 4 SDPs per (x, level, t_f); string_op = false: no strings
# plot_two_time()             # most recent table of plots/tables/
# plot_two_time_widths()
# print_equal_time()
