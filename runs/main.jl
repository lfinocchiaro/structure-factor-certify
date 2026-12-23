# Long computations: tables (CSV) go to plots/tables/, figures (PNG) to plots/1d/ (chains) and plots/2d/ (square
# lattice), all the output to runs/mainDDMM.log (day and month of the start; a second run on the same day overwrites
# it). From the repository root:
#   julia --project=examples runs/main.jl
# detached (follow it with tail -f runs/mainDDMM.log; nohup.out only gets errors from before main.jl starts):
#   nohup julia --project=examples runs/main.jl &

const LOG_IO = open(joinpath(@__DIR__, "main$(Libc.strftime("%d%m", time())).log"), "w")
redirect_stdio(; stdout = LOG_IO, stderr = LOG_IO)   # also the warnings, errors and solver messages
atexit(() -> flush(LOG_IO))

ENV["GKSwstype"] = "100"   # figures without a display

include(joinpath(@__DIR__, "..", "examples", "chains_1d_plots.jl"))
include(joinpath(@__DIR__, "..", "examples", "sf_sweep.jl"))
include(joinpath(@__DIR__, "..", "examples", "two_time_plots.jl"))
include(joinpath(@__DIR__, "..", "examples", "square_lattice_plots.jl"))

const RUN = (exact = false, square = false, square_X = false, tfim = false, sf_sweep = false, sf_sweep_jackson = true,
             two_time = false)

const LS      = (9, 11, 13)   # window sizes for the bounds vs Fejér N
const N_LIST  = [4, 6]        # Fejér N, each computed at the L with 2N + 1 ≤ L
const STRINGS = (true,)       # (false, true): also the bounds without strings

# Structure-factor sweeps, the same for every kernel so that they can be compared
const SF_G      = [0.5, 1.0, 1.5]
const SF_N_LIST = [4, 5, 6]
const SF_LEVELS = [(11, 2), (13, 2)]

# Square lattice, no RDM: levels (L, basis), from the cheapest. Size of the moment matrix: TFIM and Heisenberg
# (nearest neighbours) / J₁-J₂
const SQ_LEVELS = [(5, "contiguous"),       #  436 /  724
                   (6, "contiguous"),       #  649 / 1099
                   (7, "contiguous"),       #  904 / 1552
                   (8, "contiguous"),       # 1201 / 2083
                   (9, "contiguous"),       # 1540 / 2692
                   (10, "contiguous"),      # 1921 / 3379
                   (4, Contiguous(3))]      # 1669 / 3991: degree 3 (connected sets of ≤ 3 sites)
const SQ_SWEEP_LEVELS = [(5, "contiguous"), (6, "contiguous"), (7, "contiguous")]   # ⟨X⟩ vs g

function run_step(f, name)
    RUN[name] || return
    println("\n========== $name =========="); flush(stdout)
    t = @elapsed try
        f()
    catch e
        @error "Step $name failed" exception = (e, catch_backtrace())
    end
    @printf("========== %s done in %.1f min\n", name, t / 60); flush(stdout)
end

# Bounds on O_N = (f̂, φ̂_N) vs the model parameter: one figure per L, one gap figure per N
function bounds_vs_N(model)
    theo = table_theoretical(model; N_list = N_LIST)
    for L in LS
        Ns = filter(N -> 2N + 1 ≤ L, N_LIST)
        isempty(Ns) && continue
        tab = Dict(s => table_numerical(model; L, N_list = Ns, string_op = s, verbose = true) for s in STRINGS)
        plot_bounds_vs_theory(model, theo, get(tab, false, nothing); L, strings_file = get(tab, true, nothing))
    end
    for N in N_LIST
        Ls = filter(L -> 2N + 1 ≤ L, LS)
        isempty(Ls) || plot_bound_gap(model; N, Ls, without_strings = false in STRINGS)
    end
end


run_step(:exact) do        # exact structure factor, Fejér kernels and overlaps (no solver)
    tfim_selfcheck(); 
    for model in (:TFIM, )
        figure_panels(model; fejer = false)
        figure_panels(model; N = 8)
        figure_overlap(model)
    end
end

run_step(:square_X) do     # square lattice: ⟨X⟩ of the TFIM vs g
    plot_square_tfim_X(square_tfim_X_table(; levels = SQ_SWEEP_LEVELS, rdm_shape = nothing,
                                           g_list = range(2.0, 4.0; length = 15)))
end

run_step(:square) do       # square lattice: bounds at several levels
    plot_square_levels(square_levels_table(; levels = SQ_LEVELS, rdm_shape = nothing))
end

run_step(() -> bounds_vs_N(:TFIM), :tfim)

run_step(:sf_sweep) do     # (f ⋆ φ_N)(p) vs p, TFIM
    for g in SF_G
        file = sf_sweep_table(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g)); kernel = :fejer, N_list = SF_N_LIST,
                              Ld_list = SF_LEVELS, string_op_list = STRINGS)
        plot_sf_sweep(file)
    end
end

run_step(:sf_sweep_jackson) do
    for g in SF_G
        file = sf_sweep_table(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g)); kernel = :jackson, N_list = SF_N_LIST,
                              Ld_list = SF_LEVELS, string_op_list = STRINGS)
        plot_sf_sweep(file; normalization = :area)
    end
    plot_sf_sweep_stack(SF_G; kernel = :jackson, normalization = :area)
    plot_sf_sweep_compare(SF_G; kernels = [:fejer, :jackson])
    plot_sf_sweep_gaps(SF_G; kernels = [:fejer, :jackson])
end

run_step(:two_time) do     # ⟨Z₀(0) Zₓ(t_f)⟩ vs t_f, TFIM g = 0.5, with strings
    file = two_time_table(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5)); x_list = [0, 1, 2], t_f_list = 0:0.25:3,
                          levels = [(5, 2, 1, 2), (7, 2, 1, 2), (9, 2, 1, 2), (5, 2, 2, 2), (7, 2, 2, 2)])
    print_equal_time(file); plot_two_time(file); plot_two_time_widths(file)
end
