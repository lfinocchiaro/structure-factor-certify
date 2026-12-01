# Tests on 2D lattice with TFIM

using StructureFactorCertify
using SCS
using Dualization, Mosek, MosekTools
using Printf

optimizer_scs   = SCS.Optimizer   # Mosek crashes on the ⟨Z₁₁⟩ problem below with the full basis (single 352×352 block)
optimizer_mosek = Dualization.dual_optimizer(Mosek.Optimizer)

g = 2.0
system = Square_Lattice_2D(2, TFIM_2D_Interaction(1.0, g))


## Average magnetization ⟨ Z ⟩ on a 3x3 lattice 0,1,2 x 0,1,2
# Using translation invariance gives the average over all sites

function magnetization_example()
    L = 3
    obs_vect = local_term(L^2, (L÷2)*L + L÷2 + 1, 3) # Z₁₁
    prob = GS_Observable_Problem(system, from_monomial(PauliMonomial(L^2, obs_vect)))

    (lo, hi), _ = compute_bounds(prob, Relaxation(L = L, d = 2, use_translation = true); optimizer = optimizer_scs, verbose = true)
    println("$lo ≤ ⟨Z⟩ ≤ $hi")
end

#magnetization_example()


## Nearest-neighbour correlator ⟨ Z₁₁ Z₂₁ ⟩ on a 3x3 lattice (even under ∏X: two blocks, Mosek works)
# Basis sizes on the 3x3 window: "full" d=2 → 352 monomials, "contiguous" d=3 (all strings of ≤d connected)→ 730 monomials

function correlator_example(; L=3, relax_params=(), verbose=false)
    obs_vect = local_term(L^2, (L÷2)*L + L÷2 + 1, 3, 3) # Z₁₁ Z₂₁
    prob = GS_Observable_Problem(system, from_monomial(PauliMonomial(L^2, obs_vect)))


    for (basis, d, use_translation) in relax_params
        relax = Relaxation(L = L, d = d; basis, use_translation)
        t = @elapsed (lo, hi), _ = compute_bounds(prob, relax; optimizer = optimizer_mosek, verbose = verbose)
        #optimizer_mosek crashes! Not enough RAM?
        @printf("  %-10s L=%d, d=%d, translation = %-5s : %.7f ≤ ⟨Z₁₁Z₂₁⟩ ≤ %.7f  %.1f s\n",
            basis, L, d, use_translation, lo, hi, t)
    end
    #println("Careful, when we use translation invariance the meaning of ⟨Z₁₁Z₂₁⟩ is the average over all nearest-neighbour pairs, not just the one at (1,1)-(2,1).")
end

#correlator_example(L=3, relax_params=(("full", 2, false), ("full", 2, true), ("contiguous", 3, false), ("contiguous", 3, true)))
#correlator_example(L=4, relax_params=( ("contiguous", 3, false), ("contiguous", 3, true)), verbose=true)

# nb of monomials for (L,d):
# "full":       (3,2) 352     (3,3) 2620      (3,4) 12826     (4,2) 1129      (4,3) 16249
# "contiguous": (3,2) 136     (3,3) 730       (3,4) 3646      (4,2) 265       (4,3) 1669

correlator_example(L=4, relax_params=(("contiguous", 2, false),), verbose=true) # -0.6369515 ≤ ⟨Z₁₁Z₂₁⟩ ≤ 0.8788730  (54.5 s)