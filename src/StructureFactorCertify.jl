# -------------------------------------------
# The goal of this package is to provide a structured framework to deal with spin lattices in the thermodynamic limit, and use semidefinite relaxation tools (based on the NPA hierarchy) to compute bounds on relevant quantities, such as the ground state energy, expectation value of observables in the ground state, or dynamical quantities such as the structure factor
# -------------------------------------------

module StructureFactorCertify

using JuMP
using Combinatorics
using LinearAlgebra
using Printf
using BitIntegers: UInt256   # ids of Pauli strings on up to 128 sites (`PauliId`)

# Pauli algebra
export PauliMonomial, PauliPolynomial, PauliId
export unique_id, pauli_from_id, from_monomial, commutator

# Interactions, lattices and Hamiltonians
export Interaction, TFIM_1D_Interaction, XY_1D_Interaction, Heisenberg_1D_Interaction
export Square_Lattice_Interaction, TFIM_2D_Interaction, Heisenberg_2D_Interaction, J1J2_2D_Interaction
export interaction_range, get_hamiltonian, local_term, site_terms, bond_offsets, square_term, energy_density
export Spin_Lattice, Spin_Lattice_1D, Square_Lattice_2D, num_sites

# Symmetries and moment variables
export Z2Symmetry, Symmetries, detect_symmetries
export MomentMap

# Relaxation
export Relaxation, KMSCondition, CommutatorKMS, AnticommutatorKMS
export BasisSpec, Full, Contiguous, MomentBasis, basis_size, basis_label, basis_tag
export RDMShape, RDM_SHAPES, rdm_shape_label
export Abstract_Problem, compute_bounds

# Problems
export GS_Energy_Problem, GS_Observable_Problem
export StructureFactor_Problem, TestFunction, phi_at, build_structure_factor_observable
export tf_dirichlet, tf_point_mass, tf_fejer, tf_jackson, tf_custom, tf_single_correlator

# Reference values
export tfim_nn_correlator_numerical, dense_matrix, exact_ground_energy
export exact_correlations, exact_dirac_weight, exact_overlap, exact_structure_factor

include("pauli.jl")
include("interactions.jl")
include("symmetries.jl")
include("moment_map.jl")
include("reduced_density_matrix.jl")   # before relaxation.jl, which uses RDMShape
include("relaxation.jl")
include("string_operators.jl")
include("problems/gs_energy.jl")
include("problems/gs_observable.jl")
include("problems/structure_factor.jl")
include("reference_values.jl")
include("exact_chains.jl")

# Time-dependent correlators: differential constraints (Araújo, Garner, Navascués, arXiv:2408.02572)
export TimeFamily, FROZEN, RUN, FINAL, TimeWord, TimePolynomial, time_word
export CommutatorCache, hamiltonian_derivation, time_derivative
export TimeMomentMap, TimeRelaxation, TwoTimeCorrelator_Problem, compute_time_sweep
include("dynamics/words.jl")
include("dynamics/derivations.jl")
include("dynamics/time_moment_map.jl")
include("dynamics/static_part.jl")
include("dynamics/time_relaxation.jl")
include("problems/two_time_correlator.jl")

end
