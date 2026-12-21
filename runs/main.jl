# Long computations: tables (CSV) and figures (PNG) go to plots/, all the output to runs/mainDDMM.log (day and month
# of the start; a second run on the same day overwrites it). From the repository root:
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

const RUN = (exact = false, square = true, tfim = false, sf_sweep = false, two_time = false)

const LS      = (9, 11, 13)   # window sizes for the bounds vs Fejér N
const N_LIST  = [4, 6]        # Fejér N, each computed at the L with 2N + 1 ≤ L
const STRINGS = (true,)       # (false, true): also the bounds without strings

# Square lattice: levels (L, basis), from the cheapest. Size of the moment matrix: TFIM and Heisenberg (nearest
# neighbours) / J₁-J₂
const SQ_LEVELS = [(3, "contiguous"),               #  136 /  208
                   (4, "contiguous"),               #  265 /  427
                   (5, "contiguous"),               #  436 /  724
                   (3, "full"),                     #  352 /  352
                   (6, "contiguous"),               #  649 / 1099
                   (7, "contiguous"),               #  904 / 1552
                   (3, [Full(2), Contiguous(3)])]   #  946 / 1648
const SQ_RDM23 = [(2, 3), (3, 2), :plus]   # 2×3 rectangles, both orientations (they contain the 2×2 squares), and plus
const SQ_RDMS  = [nothing, [2, :plus], SQ_RDM23]   # RDM variants of each level in the levels table
const SQ_SWEEP_LEVELS = filter(!=((3, "full")), SQ_LEVELS)   # ⟨X⟩ vs g, with the SQ_RDM23 RDM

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

run_step(:square) do       # square lattice: bounds at several levels, and ⟨X⟩ of the TFIM vs g
    plot_square_levels(square_levels_table(; levels = [(L, basis, SQ_RDMS) for (L, basis) in SQ_LEVELS]))
    plot_square_tfim_X(square_tfim_X_table(; levels = SQ_SWEEP_LEVELS, rdm_shape = SQ_RDM23, g_list = 2.0:0.1:4.0))
end

run_step(() -> bounds_vs_N(:TFIM), :tfim)

run_step(:sf_sweep) do     # (f ⋆ φ_N)(p) vs p, TFIM
    for g in (0.5, 1.0, 1.5)
        file = sf_sweep_table(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, g)); N_list = [4, 5, 6],
                              Ld_list = [(7, 3), (11, 2), (13, 2)], string_op_list = STRINGS)
        plot_sf_sweep(file)
    end
end

run_step(:two_time) do     # ⟨Z₀(0) Zₓ(t_f)⟩ vs t_f, TFIM g = 0.5, with strings
    file = two_time_table(Spin_Lattice_1D(2, TFIM_1D_Interaction(1.0, 0.5)); x_list = [0, 1, 2], t_f_list = 0:0.25:3,
                          levels = [(5, 2, 1, 2), (7, 2, 1, 2), (9, 2, 1, 2), (5, 2, 2, 2), (7, 2, 2, 2)])
    print_equal_time(file); plot_two_time(file); plot_two_time_widths(file)
end
