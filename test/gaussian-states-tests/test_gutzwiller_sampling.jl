using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using LinearAlgebra
using Random
using Test

#=
    Gutzwiller-projected parton state: the projection itself and its direct sampling.

    The state. Every spin 1/2 is written with two fermions (partons), up and down, on its site. The parent state is a
    Gaussian state of these partons: the ground state of a Hamiltonian that is quadratic in them. The Gutzwiller
    projection keeps the configurations with exactly one parton on every site: an up parton is a spin up (0), a down
    parton a spin down (1) (using the convention from the PEPS implementation).
    A site that is empty or doubly occupied is no spin, so such configurations are not part of the projected state.

    The two parents used here. Both come from the same function `build_parton_H_BdG`, and every test runs for both.
    1. Hopping only. The partons hop between the neighbours of the triangular lattice, with the flux 0 and π
       through its two kinds of triangles (the parent of test_Heisenberg_model.jl). The ground state is a Slater
       determinant of N partons on N sites. It is chosen for two reasons: it has a gap at half filling on all
       lattices used here, and on these open lattices it is far from one parton per site (0.64 to 1.36 partons on
       the 4×4 lattice). Plain hopping between the neighbours of a square lattice would not do: particle-hole
       symmetry gives it exactly one parton on every site, so the tilt below would have nothing to do, and it has
       no gap on larger lattices.
    2. Hopping + pairing. The same hopping, and in addition a singlet pair of partons on every bond in the x and in
       the y direction, with opposite signs (±0.5 in units of the hopping). The ground state is then no Slater
       determinant: the number of partons is not fixed (on the 2×4 lattice only 75 % of its weight has N partons).
       It keeps a gap on all lattices used here, and it is also far from one parton per site (0.80 to 1.33 partons
       on the 4×4 lattice).
    The first parent is the second one with a mask on the pairing block of the Hamiltonian (`pairing=false`), which
    sets this block to zero.

    Both parents with a staggered field. Both parents have as many up as down partons, so they do not mix up and
    down. Some tests add a field in the y direction of the spin with alternating sign from site to site
    (`staggered_field`, in units of the hopping). It turns up into down partons on every site. Then the amplitudes
    are complex, the terms of the sampler that couple up and down are not zero, and the projected state has weight
    in all sectors of Sz, so that fixing Nup really removes something. Without pairing and with the field the state
    is built from the occupied orbitals directly, so that this way to build it is tested as well. All other states
    are built from a GaussianState.
    With the field and a fixed Nup the proposal is weak (effective share 0.65 on 4×4 and 0.33 on 8×8): the sampler
    only excludes the spins that can no longer reach the sector, it does not steer towards it. This is a known
    limit and no test here uses that combination for the sampling.

    The sampling. The sampler draws the spins site by site. The exact conditional probability of the projected state
    would need the probability that all sites not drawn yet hold exactly one parton, which has no closed form. So the
    sampler draws from a proposal q(σ) and corrects it with the importance weight P(σ) / q(σ), where
    P(σ) = |amplitude(σ)|^2 is the weight of the projected state. Two things make q close to P:
    1. The static tilt. Every parton configuration is weighted with ∏_l z_l^(n_l / 2): a fugacity z_l > 0 per site
       and n_l partons on the site l. On the configurations that survive the projection n_l = 1 on every site, so
       they all get the same factor and the projected state does not change. The parent does change, and the z_l
       are chosen such that it has one parton per site on average. The tilted parent is again a Gaussian state.
       The sampler draws from it.
       (A fugacity as in the Gutzwiller projector of doped states. There it is part of the state. Here, with
       exactly one parton per site, it is a freedom that only the sampling uses.)
    2. The probability for the sites not drawn yet is estimated in closed form from the parent, from single sites
       and from pairs of sites (ProjectedGaussianSchurCache). The state picks the pairs itself: every site with the
       three sites it is correlated with most strongly in the tilted parent. No spins of later sites are drawn or tried
       out for this.
    q is a proposal, not the exact distribution. Its quality is the effective share of the samples,

        N_eff / N = (Σ_σ P(σ))^2 / Σ_σ (P(σ)^2 / q(σ)),

    which is 1 if the sampler draws exactly from the state.

    What is tested, each for both parents ("hopping only" and "hopping + pairing"):
    1. Amplitude and probability, 2×4 lattice, exact, with the staggered field. The parent is built in the Fock
       space of its 16 parton modes from the eigenvectors of its Hamiltonian, without the determinant and Pfaffian
       formulas of the package. For all 256 spin configurations get_amplitude is the amplitude of the parent on the
       configuration with one parton per site, up to the phase of the parent, which is free, and get_prob is its
       square. The parent has 97.5 % of its weight on configurations with an empty or doubly occupied site; the
       weights of the projected state add up to exactly the rest. A third of that rest lies outside Sz = 0: with
       Nup fixed these amplitudes are zero and the others are unchanged.
    2. Static tilt, 4×4 lattice, exact, with the staggered field. The parent is far from one parton per site, the
       tilted parent from which the state draws has exactly one, and the weights of all 65 536 configurations
       change by one common factor: the projected state is the same.
    3. Proposal of the sampler, 4×4 lattice, exact. All configurations are pushed through the sampler: the 12 870
       with Sz = 0 for the parent without the field and Nup fixed, and all 65 536 for the parent with the field and
       no fixed Nup. Their probabilities q sum to 1, every configuration of the state can be drawn (otherwise the
       importance weights would be biased), and the effective share is as high as it was when this test was written.
    4. The sampler of the package (get_sample) reports exactly this probability q for the samples it draws.
    5. Larger lattice, 8×8, sampled. The effective share stays high: 0.94 for hopping only (about 0.10 without tilt
       and pairs) and 0.83 with pairing. It still falls with the lattice size (about 0.66 on 12×12 for hopping only), so
       this is a check of this size, not of all sizes.
    6. Gauge rotation, 4×4 lattice with the staggered field, exact, and 8×8 lattice with 50 configurations. The
       partons of every site are rotated with an angle θ, which is π/4 and π/8 in turn from site to site:
       f_↑ -> cos θ f_↑ + i sin θ f†_↓ and f_↓ -> cos θ f_↓ - i sin θ f†_↑. This mixes the empty and the doubly
       occupied site and leaves a site with one parton as it is. A hopping t between the sites k and l becomes the
       hopping t cos(θ_k + θ_l) and a singlet pair with the amplitude i t sin(θ_k + θ_l), which is tested first.
       So the rotated parent is another state, with pairing also if the parent has none, but its projection is the
       same state: the amplitudes agree up to one common phase, and the log-derivatives agree up to a part that
       is the same for all configurations. For hopping only this compares the parent without pairing with a
       parent with pairing.
    7. Log-derivatives, 2×4 lattice, with the staggered field. The log-derivative of the amplitude with respect to
       every parameter, the hoppings and the pair amplitudes, is compared with the exact one. The exact one comes
       from first-order perturbation theory in the Fock space of the 16 parton modes: a change of the Hamiltonian
       creates two quasiparticles on top of the parent. No finite difference is used. Only differences between
       two configurations are compared: the phase and the norm of the state are free and can change with the
       parameters, which adds the same number to the log-derivatives of all configurations.
       This is done for real and for imaginary hoppings. With real hoppings the log-derivatives are real: the field
       makes the amplitudes complex, but only by phases that do not depend on the parameters. With imaginary hoppings
       the flux through the triangles is ±π/2 instead of 0 and π. No choice of phases makes such a Hamiltonian real,
       and the log-derivatives are complex.
       With complex parameters η the Hamiltonian contains η and conj(η). The state then returns the log-derivatives
       with respect to the real part of every parameter and after them those with respect to every imaginary part.
       They are compared with finite differences of the amplitudes. The four cases, with and without the staggered
       field for both parents, cover every route on which the package computes them.
    8. Determinant and Pfaffian, 4×4 lattice, exact, with the staggered field. For a parent without pairing the state
       uses determinants, for a parent with pairing Pfaffians. The Pfaffians also hold without pairing. Both are
       applied to the same hopping Hamiltonian: the amplitudes of all configurations agree up to one common phase,
       and the log-derivatives agree, also those with respect to the pair amplitudes, which are zero here. (A small
       pair amplitude adds or removes two partons, and such a state has no weight at one parton per site.)
    9. Weak pairing, 2×4 lattice, exact, with the staggered field. The pair amplitudes are 10^-4 times those of the
       other tests. The occupations of the parent are then almost 0 or 1, and an amplitude that is computed from
       them loses its accuracy. The amplitudes are compared with the parton Fock space, as in test 1.
    10. Both routes for a parent that conserves Sz, 4×4 lattice, exact, without the field. The state chooses its
        route itself. If the parent conserves Sz, it takes the fast route: the parent in the particle-hole picture,
        whose amplitudes are determinants also with pairing. If not (here: with the staggered field), it takes the
        general route: determinants of the partons without pairing and Pfaffians with pairing. The general route also
        holds for a parent that conserves Sz, it is only slower. Both routes are applied to the same parent: the
        amplitudes of all 12 870 configurations with Sz = 0 agree up to one common phase, and the log-derivatives
        agree. The tests 1, 7 and 9 compare the general route with the parton Fock space, so this ties the fast
        route to the Fock space as well.
        Each route has its own sampler. Both take the same steps, so they draw a configuration with the same
        probability q if they use the same pairs of sites. With pairing this is tested for the pairs the state picks
        itself (three partners per site). For hopping only several sites have a third and a fourth partner that are
        equally strong by the symmetry of the lattice, and rounding decides which of the two a route takes: the two
        routes then use different pairs, and q differs by a few percent, although both are valid proposals. So for
        hopping only q is compared with all pairs of sites, which leaves no choice.
    12. Random parton Hamiltonians on 3 to 5 sites, for every kind of parton state: with and without conservation of Sz,
        with and without pairing, real and complex. No symmetry of a lattice can hide an error there. Tested are the
        proposal, which is exact on three sites, also with a field; the amplitudes and log-derivatives; the state after
        `write!`; the amplitudes relative to a sample; the sector of a Gaussian state with `target_Sz`; and that the
        samples follow the probability that is reported.
    13. The parts that a PEPS uses: its field in the proposal, the joint draw of a spin, and what is refused for complex
        hoppings. The tilt that the sweep starts from.
    14. Steps close to a level crossing. The bound that stops the optimizer in front of a crossing is compared with the
        levels of the Hamiltonian, for every kind of parton state, and allowed steps must not change the filled levels.
=#

Random.seed!(1234)

# the sign of the hopping on a bond: no flux through one kind of triangle and the flux π through the other kind
function get_flux_sign(bond)
    x = bond.source[1]
    bond.displacement == (1, 0) && return 1.0
    bond.displacement == (0, 1) && return (-1.0)^x
    return (-1.0)^(x + 1) # displacement (1, 1)
end

# the amplitude of the singlet pair of partons on a bond, in units of the hopping: opposite signs on the bonds in the x
# and in the y direction, no pairs on the diagonal bonds
function get_pair_amplitude(bond)
    bond.displacement == (1, 0) && return 0.5
    bond.displacement == (0, 1) && return -0.5
    return 0.0 # displacement (1, 1)
end

# Hamiltonian of the partons as BdG matrix [T D; D† -Tᵀ]: H = 1/2 Ψ† H_BdG Ψ with Ψ = (f_1, ..., f_2N, f†_1, ..., f†_2N).
# Mode 2k-1 is the up and mode 2k the down parton of the site k.
# `η` holds one hopping per bond and after them one pair amplitude per bond.
# T is the hopping. D is the pairing: a bond between the sites k and l with the pair amplitude Δ adds the singlet pair
# Δ (f†_k↑ f†_l↓ - f†_k↓ f†_l↑) + h.c.
# `pairing=false` is a mask on the pairing block: it sets D to zero, which leaves the hopping Hamiltonian [T 0; 0 -Tᵀ].
# `staggered_field` adds the field ±staggered_field in the y direction of the spin, with alternating sign from site to
# site: the term ±staggered_field σ_y between the up and the down parton of each site.
# `complex_hopping=true` multiplies every hopping by i. The parameters in `η` stay real.
function build_parton_H_BdG(η, Lx, Ly; pairing=true, staggered_field=0.0, complex_hopping=false)
    n_modes = 2 * Lx * Ly
    bonds = QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell=1)
    hoppings, pair_amplitudes = η[1:length(bonds)], η[length(bonds)+1:end]
    complex_hopping && (hoppings = im .* hoppings)
    element_type = staggered_field == 0 && !complex_hopping ? eltype(η) : complex(eltype(η))
    T = zeros(element_type, n_modes, n_modes)
    D = zeros(element_type, n_modes, n_modes)
    for (bond, hopping, pair_amplitude) in zip(bonds, hoppings, pair_amplitudes)
        k = QuantumNaturalfPEPS.col_major_site(bond.source..., Lx)
        l = QuantumNaturalfPEPS.col_major_site(bond.target..., Lx)
        for flavour in 1:2 # up and down
            T[2 * (k - 1) + flavour, 2 * (l - 1) + flavour] = hopping
            T[2 * (l - 1) + flavour, 2 * (k - 1) + flavour] = conj(hopping)
        end
        # 1/2 Σ_ab D[a, b] f†_a f†_b with D[a, b] = -D[b, a] gives the two terms of the singlet pair
        D[2k - 1, 2l] = pair_amplitude
        D[2l, 2k - 1] = -pair_amplitude
        D[2k, 2l - 1] = -pair_amplitude
        D[2l - 1, 2k] = pair_amplitude
    end
    if staggered_field != 0
        for x in 1:Lx, y in 1:Ly
            k = QuantumNaturalfPEPS.col_major_site(x, y, Lx)
            T[2k - 1, 2k] = -im * staggered_field * (-1)^(x + y) # σ_y = [0 -i; i 0]
            T[2k, 2k - 1] = conj(T[2k - 1, 2k])
        end
    end
    pairing || fill!(D, 0) # the mask on the pairing block
    return Hermitian([T D; D' -transpose(T)])
end

# The Hamiltonian of the parent as function of its parameters and of the number of its modes, as a GaussianState takes
# it, and the parameters η: the hopping and the pair amplitude of every bond.
function get_parton_hamiltonian(Lx, Ly; pairing, staggered_field=0.0, complex_hopping=false)
    bonds = QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell=1)
    η = vcat([get_flux_sign(bond) for bond in bonds], [get_pair_amplitude(bond) for bond in bonds])
    return (η, _) -> build_parton_H_BdG(η, Lx, Ly; pairing, staggered_field, complex_hopping), η
end

# The Gutzwiller-projected parton state. `pairing` chooses the parent: hopping only (false) or hopping + pairing (true).
# `Nup` fixes the number of up spins (Sz = 0 by default, `nothing` for no restriction). `staggered_field` adds the field
# that mixes up and down partons.
function get_projected_parton_state(Lx, Ly; pairing, Nup=(Lx * Ly) ÷ 2, staggered_field=0.0)
    N = Lx * Ly
    H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing, staggered_field)
    if !pairing && staggered_field != 0
        # Without pairing the parent is given by its occupied orbitals alone: the lowest N levels of the hopping matrix
        # T are filled. This case builds the state from these orbitals.
        T = Hermitian(Matrix(H_BdG_func(η, 2N))[1:2N, 1:2N])
        occupied_orbitals = eigen(T).vectors[:, 1:N]
        return QuantumNaturalfPEPS.gutzwiller_project(occupied_orbitals; Nup)
    end
    # A GaussianState that is told that its modes are up and down partons (n_flavours=2) accepts only parents that
    # conserve Sz. The field does not conserve Sz.
    n_flavours = staggered_field == 0 ? 2 : 1
    GS = QuantumNaturalfPEPS.GaussianState(H_BdG_func, 2N; η, n_flavours)
    return QuantumNaturalfPEPS.gutzwiller_project(GS; Nup)
end

#=
    The parent state in the Fock space of its parton modes, as reference for the amplitude.
    A basis state is the set of occupied modes, stored as the bits of an integer (bit m-1 for the mode m), and stands
    for f†_a f†_b ... |0> with the occupied modes a < b < ... in rising order.
=#

# apply the operator Σ_m (creation[m] f†_m + annihilation[m] f_m) to a vector of the Fock space
function apply_parton_operator(creation, annihilation, fock_state)
    result = zero(fock_state)
    for occupied_modes in 0:length(fock_state)-1
        fock_state[occupied_modes + 1] == 0 && continue
        for mode in eachindex(creation)
            # f†_mode and f_mode have to pass the creation operators of the occupied modes before it: one sign for each
            sign = (-1)^count_ones(occupied_modes & ((1 << (mode - 1)) - 1))
            if (occupied_modes >> (mode - 1)) & 1 == 0 # the mode is empty: f†_mode fills it
                result[(occupied_modes | (1 << (mode - 1))) + 1] += sign * creation[mode] * fock_state[occupied_modes + 1]
            else # the mode is occupied: f_mode empties it
                result[(occupied_modes & ~(1 << (mode - 1))) + 1] += sign * annihilation[mode] * fock_state[occupied_modes + 1]
            end
        end
    end
    return result
end

# The ground state of the BdG Hamiltonian H = 1/2 Ψ† H_BdG Ψ in the Fock space of its modes, normalized.
# An eigenvector (u, v) of H_BdG with the energy E gives the operator γ† = Σ_m (u[m] f†_m + v[m] f_m), which changes the
# energy of a state by E. Half of the levels have E < 0. Their operators lower the energy, anticommute with each other
# and give zero when applied twice. So the product of all of them, applied to any state, leaves a state that none of
# them can lower any further: the ground state, times the overlap of the start vector with the state of the highest
# energy.
# Without pairing these operators create the partons of the filled orbitals and remove those of the empty orbitals:
# the ground state is the Slater determinant of the filled orbitals.
#
# The start vector and the parity. Every operator changes the number of partons by one, so it maps even onto odd
# numbers of partons and back. The number of operators is even, so the result has the parity of the part of the start
# vector that survives. The ground state has one of the two parities, and a start vector of the other parity alone
# gives zero: after dividing by its norm, only rounding noise would be left. The random start vector has a part of
# both parities, so it does not matter which parity the ground state has. Two checks make sure of the result:
# 1. no operator may remove (almost) all of the vector, and
# 2. none of the operators can lower the result any further, which only holds for the ground state.
function get_parent_fock_state(H_BdG)
    n_modes = size(H_BdG, 1) ÷ 2
    spectrum = eigen(Hermitian(Matrix(H_BdG)))
    lowering_operators = [(spectrum.vectors[1:n_modes, level], spectrum.vectors[n_modes+1:end, level]) for level in 1:n_modes] # the levels with E < 0

    fock_state = randn(ComplexF64, 2^n_modes)
    fock_state ./= norm(fock_state)
    for (creation, annihilation) in lowering_operators
        fock_state = apply_parton_operator(creation, annihilation, fock_state)
        norm(fock_state) > 1e-6 || error("the start vector has no overlap with the state of the highest energy")
        fock_state ./= norm(fock_state)
    end

    largest_remainder = maximum(norm(apply_parton_operator(creation, annihilation, fock_state)) for (creation, annihilation) in lowering_operators)
    largest_remainder < 1e-10 || error("the vector is not the ground state: an operator lowers it further, with norm $largest_remainder")
    return fock_state
end

# index in the Fock space of the configuration with one parton per site: an up parton for the spin 0, a down parton for the spin 1
get_fock_index(spin_configuration) = sum(1 << (2 * (site - 1) + spin) for (site, spin) in enumerate(spin_configuration)) + 1

#=
    The tilted parent, from which the state draws.
    `_tilted_covariance_matrix` gives its covariance matrix in the Majorana basis, in the convention of `Γ` of a
    GaussianState: the mode m has the Majorana modes 2m-1 and 2m, and Γ[2m-1, 2m] = 1/2 - n_m with the mean number
    n_m of partons in the mode.
=#

# mean number of partons on every site in the ground state of the BdG Hamiltonian: the mode m holds Σ |u[m]|^2 partons,
# summed over the eigenvectors (u, v) with E < 0
function get_partons_per_site(H_BdG)
    n_modes = size(H_BdG, 1) ÷ 2
    negative_levels = eigen(Hermitian(Matrix(H_BdG))).vectors[:, 1:n_modes]
    partons_per_mode = vec(sum(abs2, negative_levels[1:n_modes, :]; dims=2))
    return partons_per_mode[1:2:end] .+ partons_per_mode[2:2:end] # the up and the down parton of every site
end

"""
    get_partons_per_site_from_covariance(covariance_matrix)

Mean number of partons on every site in the Gaussian state with this covariance matrix.

Every mode `m` with the operators `f_m`, `f†_m` has two Majorana modes,

    γ_{2m-1} = f_m + f†_m,    γ_{2m} = -i (f_m - f†_m),

which is `f_m = (γ_{2m-1} + i γ_{2m}) / 2`. The entry of the covariance matrix between these two is

    Γ[2m-1, 2m] = -(i/2) ⟨γ_{2m-1} γ_{2m}⟩.

The product of the two Majorana modes is, with `f_m f_m = f†_m f†_m = 0` and `f_m f†_m = 1 - f†_m f_m`,

    γ_{2m-1} γ_{2m} = -i (f_m + f†_m) (f_m - f†_m) = -i (f†_m f_m - f_m f†_m) = -i (2 n_m - 1),

with the number `n_m = f†_m f_m` of partons in the mode. So

    Γ[2m-1, 2m] = -(i/2) (-i) (2 ⟨n_m⟩ - 1) = 1/2 - ⟨n_m⟩,    or    ⟨n_m⟩ = 1/2 - Γ[2m-1, 2m].

The site `l` has the modes `2l-1` (up) and `2l` (down), whose Majorana modes are `4l-3, 4l-2` and `4l-1, 4l`. Their
sum gives the partons on the site: `1 - Γ[4l-3, 4l-2] - Γ[4l-1, 4l]`.
"""
get_partons_per_site_from_covariance(covariance_matrix) =
    [1 - covariance_matrix[4l-3, 4l-2] - covariance_matrix[4l-1, 4l] for l in 1:size(covariance_matrix, 1)÷4]

# Weight of the configuration with one parton per site in the Gaussian state with this covariance matrix:
# sqrt|det(Γ + M / 2)|, where M has the block [0 s; -s 0] for every mode, with s = -1 for an occupied and s = +1 for an
# empty mode (the formula of get_prob of a GaussianState).
function get_weight_from_covariance(covariance_matrix, spin_configuration)
    M = zero(covariance_matrix)
    for (site, spin) in enumerate(spin_configuration), flavour in 0:1 # the up (0) and the down (1) parton of the site
        mode = 2 * (site - 1) + flavour + 1
        s = flavour == spin ? -1 : 1
        M[2mode - 1, 2mode] = s
        M[2mode, 2mode - 1] = -s
    end
    return sqrt(abs(det(covariance_matrix + M / 2)))
end

#=
    The proposal of the direct sampling.
=#

# the order in which get_sample visits the sites
get_sampling_order(Lx, Ly) = [QuantumNaturalfPEPS.col_major_site(i, j, Lx) for i in 1:Lx for j in 1:Ly]

# a configuration given in the sampling order, as vector over the sites
function get_configuration_by_site(configuration, order)
    configuration_by_site = zeros(Int, length(order))
    configuration_by_site[order] .= configuration
    return configuration_by_site
end

# log of the probability q with which the sampler draws the configuration (given in the sampling order)
function get_log_proposal(state, order, configuration)
    cache = QuantumNaturalfPEPS._direct_sampling_cache(state, order)
    log_proposal = 0.0
    for spin in configuration
        probabilities = QuantumNaturalfPEPS.projected_conditional_probabilities(cache)
        probabilities[spin + 1] > 0 || return -Inf
        log_proposal += log(probabilities[spin + 1] / sum(probabilities))
        QuantumNaturalfPEPS.condition_projected_gaussian!(cache, spin)
    end
    return log_proposal
end

# Draw one configuration S[i, j] with the functions of get_sample and return it with the log of its probability q.
# The PEPS is left out: its reduced density matrix ρ_r is replaced by the identity, which is what a PEPS with the same
# amplitude for all configurations gives. `sample_ρr` draws the spin of the site and updates the cache of the state.
function draw_configuration(state, Lx, Ly)
    S = Array{Int}(undef, Lx, Ly)
    trial_sampling_cache = QuantumNaturalfPEPS._direct_sampling_cache(state, get_sampling_order(Lx, Ly))
    ρ_r = Matrix{Float64}(I, 2, 2)
    logpc = 0.0
    for i in 1:Lx, j in 1:Ly
        S[i, j], pc = QuantumNaturalfPEPS.sample_ρr(ρ_r, S, i, j; trial_state=state, trial_sampling_cache)
        logpc += log(pc)
    end
    return S, logpc
end

#=
    A gauge rotation of the partons, and the log-derivatives.
=#

# The Gutzwiller-projected state of the ground state of a parton Hamiltonian with the parameters η, from a
# GaussianState. No conservation of Sz is asked for (n_flavours=1). `partners_per_site` is the number of partners of
# every site in the pairs of sites that the sampler uses (3 is the default of the state).
get_projected_state(H_BdG_func, η, N; Nup=nothing, partners_per_site=3) =
    QuantumNaturalfPEPS.gutzwiller_project(QuantumNaturalfPEPS.GaussianState(H_BdG_func, 2N; η, n_flavours=1); Nup, partners_per_site)

# An SU(2) gauge rotation of the partons with one angle θ per site,
#     f_↑ -> cos θ f_↑ + i sin θ f†_↓,    f_↓ -> cos θ f_↓ - i sin θ f†_↑,
# as the matrix B that acts on Ψ = (f_1, ..., f_2N, f†_1, ..., f†_2N). It mixes the empty and the doubly occupied site
# and leaves a site with one parton as it is.
function get_gauge_rotation(angles)
    n_modes = 2 * length(angles)
    B = zeros(ComplexF64, 2n_modes, 2n_modes)
    for (site, angle) in enumerate(angles)
        up, down = 2site - 1, 2site # the modes of the site; n_modes + mode is the row of f†_mode
        B[up, up] = B[down, down] = B[n_modes + up, n_modes + up] = B[n_modes + down, n_modes + down] = cos(angle)
        B[up, n_modes + down] = im * sin(angle)
        B[down, n_modes + up] = -im * sin(angle)
        B[n_modes + up, down] = -im * sin(angle) # the adjoint of the row of f_↑
        B[n_modes + down, up] = im * sin(angle)  # the adjoint of the row of f_↓
    end
    return B
end

# The angles of the gauge rotation used here: π/4 and π/8 in turn from site to site, so that the rotation is not the
# same on all sites.
get_gauge_angles(N) = [isodd(site) ? π / 4 : π / 8 for site in 1:N]

# the Hamiltonian of the rotated partons: Ψ† H_BdG Ψ with Ψ -> B Ψ is Ψ† (B† H_BdG B) Ψ
get_rotated_hamiltonian(H_BdG_func, B) = (η, n_modes) -> Hermitian(B' * Matrix(H_BdG_func(η, n_modes)) * B)

# the log-derivatives ∂ log(amplitude) / ∂η_i of the amplitude of a spin configuration (a vector over the sites), from
# get_Ok, which the optimization uses
function get_log_gradient(state, configuration, Lx, Ly)
    Ok = zeros(ComplexF64, QuantumNaturalfPEPS.nr_log_derivatives(state))
    QuantumNaturalfPEPS.get_Ok(state, reshape(configuration, Lx, Ly), Ok)
    return Ok
end

"""
    get_exact_log_gradients(H_BdG_func, η, configurations)

The log-derivatives `∂ log(amplitude) / ∂η_i` of the amplitudes of the spin configurations in the ground state of the
parton Hamiltonian, exact, from first-order perturbation theory in the Fock space. They come without the formulas of
the package. Returns a matrix with one row per configuration and one column per parameter.

The Hamiltonian is `H = 1/2 Ψ† H_BdG Ψ`. An eigenvector `(u, v)` of `H_BdG` with the energy `E_k > 0` gives the operator

    a†_k = Σ_m (u[m] f†_m + v[m] f_m),

which creates a quasiparticle with this energy: `H = Σ_k E_k a†_k a_k` plus a number, and the ground state `|ψ⟩` has
no quasiparticle. The partner `(conj(v), conj(u))` of the eigenvector has the energy `-E_k` and gives `a_k`.

A change `dH_BdG` of the matrix changes the Hamiltonian by `1/2 Ψ† dH_BdG Ψ`. Written in the quasiparticles, and
applied to the ground state, this gives the ground state times a number and the states with two quasiparticles,

    Σ_{k<l} C[k, l] a†_k a†_l |ψ⟩,    C[k, l] = (u_k, v_k)† dH_BdG (conj(v_l), conj(u_l)).

A state with the quasiparticles k and l lies `E_k + E_l` above the ground state. So in first order

    |dψ⟩ = - Σ_{k<l} C[k, l] / (E_k + E_l) a†_k a†_l |ψ⟩,

and the log-derivative of the amplitude of the configuration S is `⟨S|dψ⟩ / ⟨S|ψ⟩`. This fixes the phase and the norm
of the state such that `⟨ψ|dψ⟩ = 0`. Another choice adds the same number for all configurations.

The parameters are real, and the Hamiltonian is linear in them apart from a part without parameters. So `dH_BdG` for
the parameter `η_i` is `H_BdG(e_i) - H_BdG(0)`, with `e_i` one in the entry i and zero elsewhere.
"""
function get_exact_log_gradients(H_BdG_func, η, configurations)
    n_modes = 2 * length(first(configurations))
    H_BdG = Matrix(H_BdG_func(η, n_modes))
    spectrum = eigen(Hermitian(H_BdG))
    energies = spectrum.values[n_modes+1:end] # the levels with E > 0
    quasiparticles = spectrum.vectors[:, n_modes+1:end] # their eigenvectors (u, v) as columns
    partners = vcat(conj.(quasiparticles[n_modes+1:end, :]), conj.(quasiparticles[1:n_modes, :])) # (conj(v), conj(u))
    create_quasiparticle(k, fock_state) = apply_parton_operator(quasiparticles[1:n_modes, k], quasiparticles[n_modes+1:end, k], fock_state)

    ground_state = get_parent_fock_state(H_BdG)
    fock_indices = [get_fock_index(configuration) for configuration in configurations]
    amplitudes = ground_state[fock_indices]
    # ⟨S| a†_k a†_l |ψ⟩ for all configurations S and all pairs k < l
    one_quasiparticle = [create_quasiparticle(l, ground_state) for l in 1:n_modes]
    two_quasiparticles = Dict((k, l) => create_quasiparticle(k, one_quasiparticle[l])[fock_indices] for l in 1:n_modes for k in 1:l-1)

    log_gradients = zeros(ComplexF64, length(configurations), length(η))
    H_BdG_without_parameters = Matrix(H_BdG_func(zero(η), n_modes))
    for i in eachindex(η)
        unit_parameter = zero(η)
        unit_parameter[i] = 1
        dH_BdG = Matrix(H_BdG_func(unit_parameter, n_modes)) .- H_BdG_without_parameters
        C = quasiparticles' * dH_BdG * partners
        for l in 1:n_modes, k in 1:l-1
            log_gradients[:, i] .-= C[k, l] / (energies[k] + energies[l]) .* two_quasiparticles[(k, l)] ./ amplitudes
        end
    end
    return log_gradients
end

# The largest difference between the log-derivatives of two states, over the given configurations and all parameters.
# The log-derivatives are taken relative to those of the configuration `reference`: a part that is the same for all
# configurations comes from the phase and the norm of the state, which are free.
function get_largest_gradient_deviation(state_1, state_2, configurations, reference, Lx, Ly)
    relative_gradient(state, configuration) = get_log_gradient(state, configuration, Lx, Ly) .- get_log_gradient(state, reference, Lx, Ly)
    return maximum(maximum(abs, relative_gradient(state_1, configuration) .- relative_gradient(state_2, configuration)) for configuration in configurations)
end

# every test runs for both parents
parents = (
    (name="hopping only", pairing=false),
    (name="hopping + pairing", pairing=true),
)

# A parton Hamiltonian H(η) = η_1 H_1 + η_2 H_2 + η_3 H_3 on N sites with random matrices H_i: no symmetry can hide an
# error. `conserve_Sz` leaves out every term that turns an up into a down parton or changes n_up - n_down.
function get_random_parton_hamiltonian(N; conserve_Sz, pairing, complex_entries)
    n_modes = 2N
    random_matrix() = complex_entries ? randn(ComplexF64, n_modes, n_modes) : randn(n_modes, n_modes)
    changes_Sz(a, b) = isodd(a) != isodd(b) # for a hopping between the modes a and b; for a pair it is the opposite
    matrices = map(1:3) do _
        T, D = random_matrix(), random_matrix()
        T, D = T + T', D - transpose(D)
        pairing || fill!(D, 0)
        if conserve_Sz
            for a in 1:n_modes, b in 1:n_modes
                changes_Sz(a, b) ? (T[a, b] = 0) : (D[a, b] = 0)
            end
        end
        [T D; D' -transpose(T)]
    end
    return (η, _) -> Hermitian(sum(η .* matrices))
end

# The projected state of a random Hamiltonian. The next Hamiltonian is taken if the projection of the ground state is
# zero or trivial: with the wrong parity, without pairing if the number of partons is not N, and with conservation of Sz
# if all spins are equal.
function get_random_projected_state(N; conserve_Sz, pairing, complex_entries, kwargs...)
    η = [1.0, 0.4, -0.7]
    while true
        H_BdG_func = get_random_parton_hamiltonian(N; conserve_Sz, pairing, complex_entries)
        GS = QuantumNaturalfPEPS.GaussianState(H_BdG_func, 2N; η, parity_sector=N % 2)
        all(iszero, GS.occ_ref) || continue
        occupations = [0.5 - real(GS.Γ[2m-1, 2m]) for m in 1:2N]
        pairing || abs(sum(occupations) - N) < 1e-6 || continue
        if conserve_Sz
            Nup = (N + sum(occupations[1:2:end]) - sum(occupations[2:2:end])) / 2
            1 - 1e-6 < Nup < N - 1 + 1e-6 || continue
        end
        return QuantumNaturalfPEPS.gutzwiller_project(GS; kwargs...), H_BdG_func, η
    end
end
get_all_configurations(N) = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1]

random_cases = [(; conserve_Sz, pairing, complex_entries) for conserve_Sz in (true, false) for pairing in (false, true) for complex_entries in (false, true)]
tilt_cases = (
    (name="real hopping", staggered_field=0.0, complex_hopping=false),
    (name="complex hopping", staggered_field=0.0, complex_hopping=true),
    (name="staggered field", staggered_field=0.5, complex_hopping=false),
)
case_name(case) = join([case.conserve_Sz ? "conserves Sz" : "mixes up and down", case.pairing ? "pairing" : "hopping", case.complex_entries ? "complex" : "real"], ", ")

# The same BdG matrix with a closed gap. With pairing the smallest quasiparticle energy becomes zero; without pairing the
# levels N and N + 1 of the hopping matrix become equal. Both keep the conservation of Sz and the pairing or its absence.
function close_gap(H_BdG, N; pairing)
    n_modes = 2N
    block = pairing ? H_BdG : H_BdG[1:n_modes, 1:n_modes]
    middle = pairing ? n_modes : N
    (; values, vectors) = eigen(Hermitian(Matrix(block)))
    values[middle:middle+1] .= sum(values[middle:middle+1]) / 2
    closed = vectors * Diagonal(values) * vectors'
    pairing || (closed = [closed zeros(n_modes, n_modes); zeros(n_modes, n_modes) -transpose(closed)])
    return Hermitian(closed)
end

# The blocks of the BdG matrix whose lowest levels are filled, as pairs (modes, number of filled levels). With `Nup` the
# lowest state with Nup up partons is taken, otherwise the ground state of all sectors.
function get_filled_blocks(N, Nup; pairing)
    up, down = 1:2:2N, 2:2:2N
    isnothing(Nup) && return pairing ? [(1:4N, 2N)] : [(1:2N, N)]
    return pairing ? [([up; 2N .+ down], 2Nup)] : [(up, Nup), (down, N - Nup)] # with pairing: up partons and down holes
end

# The smallest gap between the filled and the empty levels of a BdG matrix, and the change of this matrix (with the
# largest absolute eigenvalue 1) that closes it: it raises the highest filled level |o⟩ and lowers the lowest empty one |u⟩.
function get_closing_change(H_BdG, N, Nup; pairing)
    n_modes = 2N
    gaps_and_changes = map(get_filled_blocks(N, Nup; pairing)) do (modes, filled)
        (; values, vectors) = eigen(Hermitian(H_BdG[modes, modes]))
        o, u = vectors[:, filled], vectors[:, filled+1]
        change = zero(H_BdG)
        change[modes, modes] = o * o' - u * u'
        partners = mod1.(modes .+ n_modes, 2n_modes) # the same term once more, as every BdG matrix contains it
        change[partners, partners] = -transpose(change[modes, modes])
        return values[filled+1] - values[filled], change
    end
    return argmin(first, gaps_and_changes)
end

# the orbitals that change if a filled and an empty level are exchanged
get_filled_orbitals(parent) = parent.occupied_orbitals
get_filled_orbitals(parent::QuantumNaturalfPEPS.PairedParent) = parent.quasiparticles

# a PEPS with the same amplitude for all configurations
constant_tensor(::Type{S}, incoming, outgoing) where {S<:Number} = ITensor(ones(S, dim.(incoming)..., dim.(outgoing)...), incoming..., outgoing...)

@testset "Gutzwiller projected state sampling" begin
    @testset "Amplitude and probability against the parton Fock space (2x4, exact) ($(parent.name))" for parent in parents
        (; pairing) = parent
        Lx, Ly = 2, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        state = get_projected_parton_state(Lx, Ly; pairing, Nup=nothing, staggered_field)

        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing, staggered_field)
        H_BdG = Matrix(H_BdG_func(η, 2N))
        pairing_block = H_BdG[1:2N, 2N+1:end]
        @test pairing_block == -transpose(pairing_block) # a pairing block is antisymmetric
        @test iszero(pairing_block) == !pairing # the mask

        # The parent. Without pairing it is a Slater determinant with exactly N partons. With pairing the number of
        # partons is not fixed: 75 % of the weight has N partons.
        parent_fock_state = get_parent_fock_state(H_BdG)
        parton_numbers = [count_ones(occupied_modes) for occupied_modes in 0:2^(2N)-1]
        weight_N_partons = sum(abs2, parent_fock_state[parton_numbers .== N])
        if pairing
            @test 0.5 < weight_N_partons < 0.9
        else
            @test isapprox(weight_N_partons, 1; atol=1e-12)
        end
        # The parent has the parity of N partons. With the other parity it would have no weight at one parton per site,
        # and the projected state would be zero.
        @test isapprox(sum(abs2, parent_fock_state[isodd.(parton_numbers) .== isodd(N)]), 1; atol=1e-12)

        # all spin configurations, as vectors over the sites (0 = up, 1 = down)
        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1]
        amplitudes_exact = [parent_fock_state[get_fock_index(configuration)] for configuration in configurations]

        # The phase of the ground state of a Hamiltonian is free: the amplitudes agree up to one common phase.
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        common_phase = amplitudes[argmax(abs.(amplitudes_exact))] / amplitudes_exact[argmax(abs.(amplitudes_exact))]
        @test isapprox(abs(common_phase), 1; atol=1e-12)
        @test maximum(abs, amplitudes .- common_phase .* amplitudes_exact) < 1e-12

        probabilities = [QuantumNaturalfPEPS.get_prob(state, configuration) for configuration in configurations]
        @test maximum(abs, probabilities .- abs2.(amplitudes_exact)) < 1e-12

        # The projection.
        weight_one_parton_per_site = sum(abs2, amplitudes_exact)
        @test isapprox(sum(probabilities), weight_one_parton_per_site; atol=1e-12)

        # Fixing Nup. With Nup fixed these amplitudes are zero, and the amplitudes inside the sector are unchanged.
        in_sector = [sum(configuration) == N ÷ 2 for configuration in configurations]
        state_with_Nup = get_projected_parton_state(Lx, Ly; pairing, staggered_field)
        amplitudes_with_Nup = [QuantumNaturalfPEPS.get_amplitude(state_with_Nup, configuration) for configuration in configurations]
        @test all(iszero, amplitudes_with_Nup[.!in_sector])
        @test maximum(abs, amplitudes_with_Nup[in_sector] .- common_phase .* amplitudes_exact[in_sector]) < 1e-12
    end

    @testset "Static tilt of the parent state only differs by a common factor (4x4, exact) ($(parent.name))" for parent in parents
        (; pairing) = parent
        Lx, Ly = 4, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        state = get_projected_parton_state(Lx, Ly; pairing, Nup=nothing, staggered_field)

        # the parent is far from one parton per site (0.71 to 1.29 partons for hopping only, 0.84 to 1.27 with pairing)
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing, staggered_field)
        @test maximum(abs, get_partons_per_site(H_BdG_func(η, 2N)) .- 1) > 0.2

        # The state draws from the tilted parent. It is a Gaussian state again, and it has exactly one parton per site.
        @test maximum(abs, imag.(QuantumNaturalfPEPS._tilted_covariance_matrix(state.parent, state.tilt))) < 1e-12
        covariance_matrix = real.(QuantumNaturalfPEPS._tilted_covariance_matrix(state.parent, state.tilt))
        @test maximum(abs, covariance_matrix .+ transpose(covariance_matrix)) < 1e-12
        @test maximum(abs, (2 * covariance_matrix)^2 + I) < 1e-12 # the covariance matrix of a pure Gaussian state
        @test maximum(abs, get_partons_per_site_from_covariance(covariance_matrix) .- 1) < 1e-10 # the tolerance of the tilt

        # The projected state is the same: the weights of all spin configurations in the tilted parent and in the
        # state differ by one common factor.
        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1] # all spin configurations, as vectors over the sites
        probabilities = [QuantumNaturalfPEPS.get_prob(state, configuration) for configuration in configurations]
        tilted_weights = [get_weight_from_covariance(covariance_matrix, configuration) for configuration in configurations]
        common_factor = tilted_weights[argmax(probabilities)] / maximum(probabilities)
        @test maximum(abs, tilted_weights .- common_factor .* probabilities) < 1e-10 * maximum(tilted_weights)
    end

    @testset "proposal of the direct sampling (4x4, exact)" begin
        Lx, Ly = 4, 4
        N = Lx * Ly
        order = get_sampling_order(Lx, Ly)
        # all spin configurations, in the sampling order (0 = up, 1 = down)
        all_configurations = [[(s >> (k - 1)) & 1 for k in 1:N] for s in 0:2^N-1]

        cases = (
            (name="Sz = 0", staggered_field=0.0, Nup=N ÷ 2),
            (name="staggered field, all Sz", staggered_field=0.5, Nup=nothing),
        )
        @testset "$(case.name) ($(parent.name))" for case in cases, parent in parents
            (; staggered_field, Nup) = case
            (; pairing) = parent
            state = get_projected_parton_state(Lx, Ly; pairing, Nup, staggered_field)
            configurations = isnothing(Nup) ? all_configurations : filter(configuration -> count(==(0), configuration) == Nup, all_configurations)
            target = [QuantumNaturalfPEPS.get_prob(state, get_configuration_by_site(configuration, order)) for configuration in configurations]
            proposal = [exp(get_log_proposal(state, order, configuration)) for configuration in configurations]

            # the sampler draws with a normalized probability
            @test isapprox(sum(proposal), 1; atol=1e-12)
            # every configuration of the state can be drawn (otherwise the importance weights would be biased)
            @test sum(target[proposal .== 0]) / sum(target) < 1e-12

            drawn = proposal .> 0
            effective_share = sum(target[drawn])^2 / sum(target[drawn] .^ 2 ./ proposal[drawn])
            # The share has no exact value to compare with. All configurations are summed, so it has no error bar: 0.985 for
            # hopping only and 0.988 with pairing (Sz = 0), 0.997 and 0.998 (staggered field, all Sz). The limits are these
            # values rounded down: a change of the proposal that makes it worse must be noticed.
            @test effective_share > (isnothing(Nup) ? 0.995 : 0.98)
        end
    end

    @testset "get_sample reports the probability of the proposal ($(parent.name))" for parent in parents
        (; pairing) = parent
        Lx, Ly = 4, 4
        order = get_sampling_order(Lx, Ly)
        state = get_projected_parton_state(Lx, Ly; pairing)
        # a constant PEPS with bond dimension 1 has the same amplitude for all configurations: only the trial state is sampled
        peps = PEPS(ITensors.siteinds("S=1/2", Lx, Ly); bond_dim=1, tensor_init=constant_tensor)

        for _ in 1:20
            S, logpc, _ = QuantumNaturalfPEPS.get_sample(peps; trial_state=state)
            @test sum(S) == (Lx * Ly) ÷ 2 # Sz = 0
            @test isapprox(logpc, get_log_proposal(state, order, vec(S)[order]); atol=1e-12)
        end
    end

    @testset "effective share of the samples (8x8, sampled) ($(parent.name))" for parent in parents
        (; pairing) = parent
        Lx, Ly = 8, 8
        nsamples = 2000
        state = get_projected_parton_state(Lx, Ly; pairing)

        # log of the importance weight P(S) / q(S) of every sample; vec(S) is the configuration as vector over the sites
        log_weights = map(1:nsamples) do _
            S, logpc = draw_configuration(state, Lx, Ly)
            return log(QuantumNaturalfPEPS.get_prob(state, vec(S))) - logpc
        end
        weights = exp.(log_weights .- maximum(log_weights))
        effective_share = sum(weights)^2 / sum(weights .^ 2) / nsamples

        # Four other seeds gave 0.935 to 0.943 for hopping only (standard error 0.0025) and 0.830 to 0.838 with pairing
        # (0.0055). The limits are the smallest of them minus three standard errors, rounded down.
        @test effective_share > (pairing ? 0.81 : 0.925)
    end

    @testset "A gauge rotation turns a hopping into a hopping and a pair amplitude (4x4)" begin
        Lx, Ly = 4, 4
        N = Lx * Ly
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing=false)
        angles = get_gauge_angles(N)
        rotated_H_BdG = get_rotated_hamiltonian(H_BdG_func, get_gauge_rotation(angles))(η, 2N)

        # The hopping t between the sites k and l becomes the hopping t cos(θ_k + θ_l) and the singlet pair with the
        # amplitude i t sin(θ_k + θ_l): the rotated hopping Hamiltonian is the Hamiltonian with these parameters.
        bonds = QuantumNaturalfPEPS.triangular_lattice_bonds(Lx, Ly; shell=1)
        hoppings = η[1:length(bonds)]
        angle_sums = [angles[QuantumNaturalfPEPS.col_major_site(bond.source..., Lx)] + angles[QuantumNaturalfPEPS.col_major_site(bond.target..., Lx)] for bond in bonds]
        rotated_η = vcat(hoppings .* cos.(angle_sums), im .* hoppings .* sin.(angle_sums))
        @test rotated_H_BdG ≈ build_parton_H_BdG(rotated_η, Lx, Ly)
    end

    @testset "A gauge rotation of the partons does not change the projected state (4x4, exact) ($(parent.name))" for parent in parents
        (; pairing) = parent
        Lx, Ly = 4, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing, staggered_field)
        gauge_rotation = get_gauge_rotation(get_gauge_angles(N))
        rotated_H_BdG_func = get_rotated_hamiltonian(H_BdG_func, gauge_rotation)

        # the rotation keeps the anticommutators of the partons, and the rotated Hamiltonian is a BdG matrix again
        @test gauge_rotation' * gauge_rotation ≈ I
        rotated_H_BdG = Matrix(rotated_H_BdG_func(η, 2N))
        @test rotated_H_BdG[2N+1:end, 2N+1:end] ≈ -transpose(rotated_H_BdG[1:2N, 1:2N])
        @test rotated_H_BdG[1:2N, 2N+1:end] ≈ -transpose(rotated_H_BdG[1:2N, 2N+1:end])

        state = get_projected_state(H_BdG_func, η, N)
        rotated_state = get_projected_state(rotated_H_BdG_func, η, N)

        # the amplitudes of all spin configurations agree up to one common phase
        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1] # as vectors over the sites
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        rotated_amplitudes = [QuantumNaturalfPEPS.get_amplitude(rotated_state, configuration) for configuration in configurations]
        common_phase = rotated_amplitudes[argmax(abs.(amplitudes))] / amplitudes[argmax(abs.(amplitudes))]
        @test isapprox(abs(common_phase), 1; atol=1e-12)
        @test maximum(abs, rotated_amplitudes .- common_phase .* amplitudes) < 1e-12 * maximum(abs, amplitudes)

        # The log-derivatives agree as well. They are compared for the 20 configurations with the largest weight after
        # the reference, which is the one with the largest weight.
        by_weight = sortperm(abs.(amplitudes); rev=true)
        largest_deviation = get_largest_gradient_deviation(state, rotated_state, configurations[by_weight[2:21]], configurations[by_weight[1]], Lx, Ly)
        @test largest_deviation < 1e-12 # rounding: 1e-14 for log-derivatives of order 1
    end

    @testset "A gauge rotation of the partons does not change the projected state (8x8, 50 configurations) ($(parent.name))" for parent in parents
        (; pairing) = parent
        Lx, Ly = 8, 8
        N = Lx * Ly
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing)
        rotated_H_BdG_func = get_rotated_hamiltonian(H_BdG_func, get_gauge_rotation(get_gauge_angles(N)))
        state = get_projected_state(H_BdG_func, η, N; Nup=N ÷ 2)
        rotated_state = get_projected_state(rotated_H_BdG_func, η, N; Nup=N ÷ 2)

        # random configurations with Sz = 0, as vectors over the sites
        configurations = [shuffle(vcat(zeros(Int, N ÷ 2), ones(Int, N ÷ 2))) for _ in 1:50]
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        rotated_amplitudes = [QuantumNaturalfPEPS.get_amplitude(rotated_state, configuration) for configuration in configurations]
        common_phase = rotated_amplitudes[argmax(abs.(amplitudes))] / amplitudes[argmax(abs.(amplitudes))]
        @test isapprox(abs(common_phase), 1; atol=1e-11)
        # The amplitudes of random configurations differ by many orders of magnitude, so every one is compared relative
        # to its own size. The smallest are 1e-18 times the largest one and keep fewer digits: the largest relative deviation
        # for five seeds is 6.5e-10.
        @test maximum(abs.(rotated_amplitudes .- common_phase .* amplitudes) ./ abs.(amplitudes)) < 1e-8
    end

    hopping_cases = (
        (name="real hopping", complex_hopping=false),
        (name="imaginary hopping", complex_hopping=true),
    )
    @testset "Log-derivatives against the exact ones from the parton Fock space (2x4) ($(case.name), $(parent.name))" for case in hopping_cases, parent in parents
        (; complex_hopping) = case
        (; pairing) = parent
        Lx, Ly = 2, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing, staggered_field, complex_hopping)
        state = get_projected_state(H_BdG_func, η, N)

        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1] # all spin configurations, as vectors over the sites
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        reference = configurations[argmax(abs.(amplitudes))]
        # The log-derivative divides by the amplitude, so for a very small amplitude it has few accurate digits. The
        # configurations with at least 0.1 % of the largest weight are tested: 228 to 234 of 256.
        tested = configurations[abs2.(amplitudes) .> 1e-3 * maximum(abs2, amplitudes)]
        @test length(tested) > 200

        # Log-derivatives relative to those of the reference configuration, as matrix with one row per configuration
        # and one column per parameter. The part that is the same for all configurations comes from the phase and the
        # norm of the state, which are free and can change with the parameters.
        reference_gradient = get_log_gradient(state, reference, Lx, Ly)
        relative_gradients = reduce(vcat, [transpose(get_log_gradient(state, configuration, Lx, Ly) .- reference_gradient) for configuration in tested])

        # the same, exact, from perturbation theory in the Fock space of the partons; the reference is its first row
        exact_gradients = get_exact_log_gradients(H_BdG_func, η, vcat([reference], tested))
        exact_relative_gradients = exact_gradients[2:end, :] .- transpose(exact_gradients[1, :])

        # Both are exact, so they differ only by rounding: at most 2e-13 in the four cases, with log-derivatives of order 1.
        @test maximum(abs, relative_gradients .- exact_relative_gradients) < 1e-11

        # With imaginary hoppings the log-derivatives have an imaginary part of order 1 (measured: up to 3.7 for hopping
        # only and 2.2 with pairing). With real hoppings they are real.
        largest_imaginary_part = maximum(abs, imag.(exact_relative_gradients))
        if complex_hopping
            @test largest_imaginary_part > 0.1
        else
            @test largest_imaginary_part < 1e-10
        end

        # The pair amplitudes are the second half of the parameters. The amplitudes depend on them exactly if the mask
        # on the pairing block is off.
        pair_parameters = length(η)÷2+1:length(η)
        @test (maximum(abs, exact_relative_gradients[:, pair_parameters]) > 0) == pairing
    end

    @testset "Log-derivatives of complex parameters against finite differences (2x4) (staggered field $staggered_field, $(parent.name))" for staggered_field in (0.0, 0.5), parent in parents
        Lx, Ly = 2, 4
        N = Lx * Ly
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; parent.pairing, staggered_field)
        η = η .* cis.(range(-π / 4, π / 4; length=length(η))) # the same hoppings and pair amplitudes, each with its own phase
        state = get_projected_state(H_BdG_func, η, N; Nup=N ÷ 2)

        # The configurations with Sz = 0 and at least 1 % of the largest weight. As in the test above, a very small
        # amplitude has few accurate digits, and the log-derivatives are taken relative to those of one configuration.
        configurations = [configuration for configuration in ([(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1) if sum(configuration) == N ÷ 2]
        get_amplitudes(state) = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        amplitudes = get_amplitudes(state)
        filter!(configuration -> abs2(QuantumNaturalfPEPS.get_amplitude(state, configuration)) > 1e-2 * maximum(abs2, amplitudes), configurations)
        reference = argmax(abs.(get_amplitudes(state)))
        gradients = reduce(vcat, [transpose(get_log_gradient(state, configuration, Lx, Ly)) for configuration in configurations])
        relative_gradients = gradients .- transpose(gradients[reference, :])
        @test size(gradients, 2) == 2 * length(η)

        # The central difference (log ψ(x + h) - log ψ(x - h)) / 2h for the real and the imaginary part x of every
        # parameter. The ratio to the reference configuration removes the free phase and norm of the two states.
        function get_finite_differences(h)
            columns = map([(i, direction) for direction in (1, im) for i in eachindex(η)]) do (i, direction)
                change = zero(η)
                change[i] = direction * h
                ratios = get_amplitudes(get_projected_state(H_BdG_func, η .+ change, N; Nup=N ÷ 2)) ./ get_amplitudes(get_projected_state(H_BdG_func, η .- change, N; Nup=N ÷ 2))
                return log.(ratios ./ ratios[reference]) ./ 2h
            end
            return reduce(hcat, columns)
        end

        # The error of a central difference is c h² with an unknown c, so (4 D(h) - D(2h)) / 3 removes it and leaves an
        # error of order h⁴. The largest deviation is 1.3e-11 in the four cases; the tolerance is ten times that,
        # rounded up. The log-derivatives themselves are of order 1.
        h = 1e-3
        finite_differences = (4 .* get_finite_differences(h) .- get_finite_differences(2h)) ./ 3
        @test maximum(abs, relative_gradients .- finite_differences) < 2e-10
    end

    # The natural gradient for complex parameters that enter together with their complex conjugates (`real_problem` of
    # QuantumNaturalGradient), on random numbers. The random numbers come from their own generator, so that they do not
    # change the samples of the other tests.
    @testset "Real problem of complex parameters: statistics, outliers and errors" begin
        rng = Random.Xoshiro(1)
        n_parameters, n_doubled = 5, 2
        # exact up to rounding: the cut-off is far below the eigenvalues of these random metrics
        solver = QuantumNaturalGradient.EigenSolver(1e-9)
        # the log-derivatives are stored as the drivers store them, as a transposed matrix
        natural_gradient(Oks, Eks; weights=nothing, kwargs...) = QuantumNaturalGradient.NaturalGradient(
            transpose(permutedims(Oks)), copy(Eks), zeros(ComplexF64, length(Eks)), collect(1:length(Eks)); importance_weights=isnothing(weights) ? nothing : copy(weights), solver, verbose=false, kwargs...)
        get_step(natural_gradient) = QuantumNaturalGradient.get_θdot(natural_gradient)

        # A holomorphic parameter has the derivatives O and iO with respect to its real and its imaginary part. The
        # same problem is solved directly and with the last two parameters given in this way. The 4 samples are fewer
        # than the parameters: the step then solves the problem exactly, and its tdvp_error is 0.
        @testset "statistics ($nsamples samples, weights: $weighted)" for nsamples in (60, 4), weighted in (false, true)
            Oks, Eks = randn(rng, ComplexF64, nsamples, n_parameters), randn(rng, ComplexF64, nsamples)
            weights = weighted ? 0.1 .+ rand(rng, nsamples) : nothing
            direct = natural_gradient(Oks, Eks; weights)
            doubled = natural_gradient(hcat(Oks, im .* Oks[:, end-n_doubled+1:end]), Eks; weights, nr_nonholomorphic=n_doubled)
            for statistic in (QuantumNaturalGradient.energy_error, QuantumNaturalGradient.energy_var_error, QuantumNaturalGradient.var, QuantumNaturalGradient.weight_effective_sample_nr)
                @test isapprox(statistic(doubled.Es), statistic(direct.Es); rtol=1e-12)
            end
            @test isapprox(get_step(doubled), get_step(direct); rtol=1e-10)
            @test isapprox(doubled.tdvp_error, direct.tdvp_error; atol=1e-10)
            nsamples < n_parameters && @test abs(doubled.tdvp_error) < 1e-10
            @test length(doubled) == nsamples
            @test occursin("Nₛ=$nsamples", string(doubled))
            @test_throws ArgumentError QuantumNaturalGradient.get_θdot(doubled; mode="REAL") # real-time evolution
        end

        # One of 300 energies is far away and has a large weight. The step after its removal is the one of the other 299
        # samples alone. Without weights it is the one with equal weights.
        @testset "removal of outliers" begin
            nsamples, outlier = 300, 7
            Oks, Eks, weights = randn(rng, ComplexF64, nsamples, n_parameters), randn(rng, ComplexF64, nsamples) .- 5, 0.1 .+ rand(rng, nsamples)
            Eks[outlier], weights[outlier] = 60, 20
            kept = setdiff(1:nsamples, outlier)
            without_outlier = natural_gradient(Oks, Eks; weights, discard_outliers=0.2)
            @test without_outlier.samples == kept
            @test isapprox(get_step(without_outlier), get_step(natural_gradient(Oks[kept, :], Eks[kept]; weights=weights[kept])); rtol=1e-10)

            without_weights = natural_gradient(Oks, Eks; discard_outliers=0.05)
            @test without_weights.samples == kept
            @test isapprox(get_step(without_weights), get_step(natural_gradient(Oks[kept, :], Eks[kept])); rtol=1e-10)

            # Normally distributed complex energies of variance 1 around -5 have no outlier: with 500 of them no single
            # one changes the mean or the variance by 5 %.
            nsamples = 500
            @test length(natural_gradient(randn(rng, ComplexF64, nsamples, n_parameters), randn(rng, ComplexF64, nsamples) .- 5; weights=ones(nsamples), discard_outliers=0.05)) == nsamples
        end

        # The complex conjugate of all log-derivatives and energies gives the complex conjugate of the step, also if all
        # imaginary parts of the energies are negative.
        @testset "energies with negative imaginary parts" begin
            Oks, Eks = randn(rng, ComplexF64, 60, n_parameters), randn(rng, 60) .- im .* rand(rng, 60)
            @test isapprox(get_step(natural_gradient(Oks, Eks)), conj(get_step(natural_gradient(conj(Oks), conj(Eks)))); rtol=1e-10)
        end

        # What does not fit together is refused with a message: a driver without the entry :nr_nonholomorphic, a vector
        # of the wrong length for the log-derivatives, and a real PEPS next to complex hoppings.
        @testset "errors" begin
            driver = (θ, nsamples) -> Dict(:Oks => randn(rng, ComplexF64, nsamples, n_parameters + n_doubled), :Eks => randn(rng, ComplexF64, nsamples),
                                           :logψs => zeros(ComplexF64, nsamples), :samples => collect(1:nsamples))
            @test_throws DimensionMismatch QuantumNaturalGradient.NaturalGradient(zeros(ComplexF64, n_parameters), driver; sample_nr=10)

            Lx, Ly = 2, 2
            H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing=true)
            state = get_projected_state(H_BdG_func, complex(η), Lx * Ly; Nup=Lx * Ly ÷ 2)
            hilbert = ITensors.siteinds("S=1/2", Lx, Ly)
            S = [0 1; 1 0]
            peps = PEPS(ComplexF64, hilbert; bond_dim=1)
            logψ, env_top, env_down, _ = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
            too_short = zeros(ComplexF64, length(peps) + length(η)) # one entry per complex parameter instead of two
            @test_throws DimensionMismatch QuantumNaturalfPEPS.get_Ok(peps, env_top, env_down, S, logψ; trial_state=state, Ok=too_short)

            hamiltonian = QuantumNaturalfPEPS.hamiltonian_J1J2_H(Lx, Ly; J1=1.0, J2=0.0, H=0.0)
            @test_throws ArgumentError QuantumNaturalfPEPS.generate_Oks_and_Eks(PEPS(Float64, hilbert; bond_dim=1), hamiltonian; trial_state=state)
        end

        # The error of the real mean μ = Re(Σ w E) / Σ w is sqrt(Σ w² Re(E - μ)²) / Σ w to first order. The imaginary part
        # of the energies does not count. QuantumNaturalGradient divides by N - 1 instead of N.
        @testset "error of the mean energy ($T, weights: $name)" for T in (Float64, ComplexF64), (name, weights) in (("none", nothing), ("equal", ones(60)), ("uneven", 0.1 .+ rand(rng, 60)))
            nsamples = 60
            Eks = randn(rng, T, nsamples) .- 5
            w = isnothing(weights) ? ones(nsamples) : weights
            energy = real(sum(w .* Eks)) / sum(w)
            exact_error = sqrt(sum(w .^ 2 .* real.(Eks .- energy) .^ 2)) / sum(w)
            sampled_energy, sampled_error, _ = QuantumNaturalfPEPS.weighted_mean_error(Eks, w)
            @test isapprox(sampled_energy, energy; rtol=1e-12)
            @test isapprox(sampled_error, exact_error; rtol=1e-12)
            summary = QuantumNaturalGradient.EnergySummary(Eks; importance_weights=weights)
            @test isapprox(real(summary.mean), energy; rtol=1e-12)
            @test isapprox(QuantumNaturalGradient.energy_error(summary), exact_error * sqrt(nsamples / (nsamples - 1)); rtol=1e-12)
        end
    end

    @testset "Determinant and Pfaffian give the same projected state for a parent without pairing (4x4, exact)" begin
        Lx, Ly = 4, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        # the Hamiltonian with pairing, without the mask, at pair amplitudes that are all zero
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing=true, staggered_field)
        η[length(η)÷2+1:end] .= 0

        # The state chooses the determinants itself, because the pairing block is zero. The second state is the same,
        # but its parent is built for the Pfaffians.
        determinant_state = get_projected_state(H_BdG_func, η, N)
        pfaffian_state = get_projected_state(H_BdG_func, η, N)
        pfaffian_state.parent = QuantumNaturalfPEPS._paired_parent(Matrix(H_BdG_func(η, 2N)), N, pfaffian_state.gap_tolerance)
        @test determinant_state.parent isa QuantumNaturalfPEPS.SlaterParent
        @test pfaffian_state.parent isa QuantumNaturalfPEPS.PairedParent

        # the amplitudes of all spin configurations agree up to one common phase
        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1] # as vectors over the sites
        determinants = [QuantumNaturalfPEPS.get_amplitude(determinant_state, configuration) for configuration in configurations]
        pfaffians = [QuantumNaturalfPEPS.get_amplitude(pfaffian_state, configuration) for configuration in configurations]
        common_phase = pfaffians[argmax(abs.(determinants))] / determinants[argmax(abs.(determinants))]
        @test isapprox(abs(common_phase), 1; atol=1e-12)
        @test maximum(abs, pfaffians .- common_phase .* determinants) < 1e-12 * maximum(abs, determinants)

        # The log-derivatives agree as well, with respect to the hoppings and to the pair amplitudes. They are compared
        # for the 20 configurations with the largest weight after the reference, which is the one with the largest weight.
        by_weight = sortperm(abs.(determinants); rev=true)
        largest_deviation = get_largest_gradient_deviation(determinant_state, pfaffian_state, configurations[by_weight[2:21]], configurations[by_weight[1]], Lx, Ly)
        @test largest_deviation < 1e-11
    end

    @testset "Weak pairing against the parton Fock space (2x4, exact)" begin
        Lx, Ly = 2, 4
        N = Lx * Ly
        staggered_field = 0.5 # in units of the hopping
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing=true, staggered_field)
        η[length(η)÷2+1:end] .*= 1e-4 # the pair amplitudes
        state = get_projected_state(H_BdG_func, η, N)
        @test state.parent isa QuantumNaturalfPEPS.PairedParent # the weak pairing is not taken as zero

        # the amplitudes of all spin configurations agree with the exact ones up to one common phase
        parent_fock_state = get_parent_fock_state(H_BdG_func(η, 2N))
        configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1] # as vectors over the sites
        amplitudes_exact = [parent_fock_state[get_fock_index(configuration)] for configuration in configurations]
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations]
        common_phase = amplitudes[argmax(abs.(amplitudes_exact))] / amplitudes_exact[argmax(abs.(amplitudes_exact))]
        @test isapprox(abs(common_phase), 1; atol=1e-12)
        @test maximum(abs, amplitudes .- common_phase .* amplitudes_exact) < 1e-12
    end

    @testset "Both routes give the same projected state for a parent that conserves Sz (4x4, exact) ($(parent.name))" for parent in parents
        (; pairing) = parent
        Lx, Ly = 4, 4
        N = Lx * Ly
        order = get_sampling_order(Lx, Ly)
        general_parent_type = pairing ? QuantumNaturalfPEPS.PairedParent : QuantumNaturalfPEPS.SlaterParent
        # The pairs of sites of the sampler. With pairing every site has its three strongest partners, which is the
        # default. For hopping only 6 of the 16 sites have a third and a fourth partner of equal strength, and rounding
        # decides which of the two a route takes. All pairs of sites leave no choice.
        partners_per_site = pairing ? 3 : N - 1

        # The state chooses its route itself. Without the field the parent conserves Sz, so the state takes the fast
        # route: the parent in the particle-hole picture and the proposal of this picture.
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing)
        fast_state = get_projected_state(H_BdG_func, η, N; Nup=N ÷ 2, partners_per_site)
        @test fast_state.parent isa QuantumNaturalfPEPS.ParticleHoleParent
        @test QuantumNaturalfPEPS._direct_sampling_cache(fast_state, order) isa QuantumNaturalfPEPS.ParticleHoleSamplingCache

        # With the staggered field the parent does not conserve Sz, so the state takes the general route.
        H_BdG_func_with_field, _ = get_parton_hamiltonian(Lx, Ly; pairing, staggered_field=0.5)
        state_with_field = get_projected_state(H_BdG_func_with_field, η, N)
        @test state_with_field.parent isa general_parent_type
        @test QuantumNaturalfPEPS._direct_sampling_cache(state_with_field, order) isa QuantumNaturalfPEPS.MajoranaSamplingCache

        # The general route also holds for a parent that conserves Sz. The second state is the same as the first, but
        # its parent is built for the general route.
        general_state = get_projected_state(H_BdG_func, η, N; Nup=N ÷ 2, partners_per_site)
        H_BdG = Matrix(H_BdG_func(η, 2N))
        general_state.parent = pairing ?
            QuantumNaturalfPEPS._paired_parent(H_BdG, N, general_state.gap_tolerance) :
            QuantumNaturalfPEPS._slater_parent(H_BdG[1:2N, 1:2N], N, general_state.gap_tolerance)
        @test general_state.parent isa general_parent_type
        @test QuantumNaturalfPEPS._direct_sampling_cache(general_state, order) isa QuantumNaturalfPEPS.MajoranaSamplingCache

        # the amplitudes of all spin configurations with Sz = 0 agree up to one common phase
        all_configurations = [[(s >> (site - 1)) & 1 for site in 1:N] for s in 0:2^N-1] # as vectors over the sites
        configurations = filter(configuration -> count(==(0), configuration) == N ÷ 2, all_configurations)
        fast_amplitudes = [QuantumNaturalfPEPS.get_amplitude(fast_state, configuration) for configuration in configurations]
        general_amplitudes = [QuantumNaturalfPEPS.get_amplitude(general_state, configuration) for configuration in configurations]
        common_phase = general_amplitudes[argmax(abs.(fast_amplitudes))] / fast_amplitudes[argmax(abs.(fast_amplitudes))]
        @test isapprox(abs(common_phase), 1; atol=1e-12)
        @test maximum(abs, general_amplitudes .- common_phase .* fast_amplitudes) < 1e-12 * maximum(abs, fast_amplitudes)

        # The log-derivatives agree as well. They are compared for the 20 configurations with the largest weight after
        # the reference, which is the one with the largest weight.
        by_weight = sortperm(abs.(fast_amplitudes); rev=true)
        largest_deviation = get_largest_gradient_deviation(fast_state, general_state, configurations[by_weight[2:21]], configurations[by_weight[1]], Lx, Ly)
        @test largest_deviation < 1e-11

        # The samplers of the two routes draw a configuration with the same probability q. Every 25th configuration is
        # tested (515 of them). get_log_proposal takes a configuration in the sampling order.
        # Measured: the two q differ by at most 2e-12 of the largest q. With different pairs of sites they differ by 3 %.
        tested = configurations[1:25:end]
        fast_proposal = [exp(get_log_proposal(fast_state, order, configuration[order])) for configuration in tested]
        general_proposal = [exp(get_log_proposal(general_state, order, configuration[order])) for configuration in tested]
        @test maximum(abs, general_proposal .- fast_proposal) < 1e-10 * maximum(fast_proposal)
    end

    #=
        With at most two sites left after the drawn one, the factor F_k is exact: it is the probability that these
        two hold one parton each, W_l W_m (P_lm / (W_l W_m)) = P_lm. On three sites the proposal is then no estimate:
        with the field h (s = +1 for up, -1 for down) the first k spins are drawn with the weight
            Σ_{later spins} P(σ) exp(Σ_{l>k} h_l s_l),
        and without a field q(σ) = P(σ) / Σ P. This holds for every tilt and every tilt update. N = 3 is odd as well.
        Tolerance: rounding (largest deviation 2.4e-15).
    =#
    @testset "On three sites the proposal is exact ($(case_name(case)), $(with_field ? "field" : "no field"))" for case in random_cases, with_field in (false, true)
        N, order = 3, [2, 3, 1]
        for _ in 1:5
            state, _, _ = get_random_projected_state(N; case...)
            field = with_field ? randn(N) : zeros(N) # one value per site, in the order of the sweep
            QuantumNaturalfPEPS.set_sweep_start!(state, order, field)
            configurations = [c[order] for c in get_all_configurations(N)] # in the order of the sweep
            target = [QuantumNaturalfPEPS.get_prob(state, get_configuration_by_site(c, order)) for c in configurations]
            weight(drawn) = sum(P * exp(sum((1 - 2c[l]) * field[l] for l in length(drawn)+1:N; init=0.0)) for (c, P) in zip(configurations, target) if c[1:length(drawn)] == drawn)
            exact = [prod(weight(c[1:k]) / (weight([c[1:k-1]; 0]) + weight([c[1:k-1]; 1])) for k in 1:N if weight(c[1:k]) > 0; init=1.0) * (all(weight(c[1:k]) > 0 for k in 1:N)) for c in configurations]
            proposal = [exp(get_log_proposal(state, order, c)) for c in configurations]
            deviation = maximum(abs, proposal .- exact)
            @test deviation < 1e-12
        end
    end

    #=
        Without the factor F_k the weights are norms of the GS: the product of the weights of the drawn spins is the
        weight P(σ) of the configuration times one factor for all configurations. Tilt, tilt update and field drop out.
        The logs of weights P > 1e-6 are compared: their rounding error grows with 1/P (largest deviation 1.3e-13).
    =#
    @testset "The weights without F_k multiply to P(σ) ($(case_name(case)))" for case in random_cases
        N, order = 4, [3, 1, 4, 2]
        for tilt in (false, true), tilt_update_sites in (0, 1, 3)
            state, _, _ = get_random_projected_state(N; case..., tilt, tilt_update_sites, partners_per_site=0)
            QuantumNaturalfPEPS.set_sweep_start!(state, order, randn(N))
            log_ratios = Float64[]
            for c in get_all_configurations(N)
                P = QuantumNaturalfPEPS.get_prob(state, c)
                P > 1e-6 || continue
                cache = QuantumNaturalfPEPS._direct_sampling_cache(state, order)
                total = 0.0
                for spin in c[order]
                    total += QuantumNaturalfPEPS._candidate_log_weights!(cache)[spin+1]
                    QuantumNaturalfPEPS.condition_projected_gaussian!(cache, spin)
                end
                push!(log_ratios, total - log(P))
            end
            @test length(log_ratios) > 3
            deviation = maximum(log_ratios) - minimum(log_ratios)
            @test deviation < 1e-10
        end
    end

    #=
        The message to a PEPS (step 5) is a chain of the columns of the lattice. With two columns and at most two rows left, its links
        cover all sites that are not drawn, so the chain is no estimate: for the spins a and b of the two columns it is
            P(drawn, a, b) exp(Σ_l h_l s_l)  times one factor for all a and b
        with the field h in the GS (s = +1 for up, -1 for down, the sum runs over the sites that are not drawn). In the last row the
        values of a column also count the up spins, if their number is fixed: a wrong number must have the weight 0.
        Tolerance: a link is at least PROBABILITY_FLOOR = 1e-13, so impossible spins get this weight and not 0. The sum of the chain is
        only a few percent, which makes it larger after the normalization (largest deviation 2.3e-12).
    =#
    @testset "The links of the message are exact ($(case_name(case)))" for case in random_cases
        Lx, Ly = 3, 2
        N, order = Lx * Ly, get_sampling_order(Lx, Ly)
        for _ in 1:5
            state, _, _ = get_random_projected_state(N; case...)
            field = randn(N)
            QuantumNaturalfPEPS.set_sweep_start!(state, order, field)
            cache = QuantumNaturalfPEPS._direct_sampling_cache(state, order)
            drawn = Int[]
            for i in 1:Lx
                if i > 1 # at most two rows are left
                    columns = [[Ly * (row - 1) + j for row in i:min(i+1, Lx)] for j in 1:Ly]
                    message = QuantumNaturalfPEPS.GutzwillerMessage(cache, columns)
                    before, between, after = (QuantumNaturalfPEPS.column_links(message, j) for j in 0:Ly)
                    k = 2^length(columns[1])
                    chain = zeros(k, k) # summed over the counts of the last row
                    for a in axes(between.links, 1), b in axes(between.links, 2)
                        chain[(a-1)%k+1, (b-1)%k+1] += before.links[1, a] * between.links[a, b] / between.alone[a] * after.links[b, 1] / after.alone[b]
                    end
                    exact = map(Iterators.product(1:k, 1:k)) do (a, b)
                        c = [drawn; zeros(Int, N - length(drawn))]
                        c[columns[1]] .= digits(a - 1; base=2, pad=length(columns[1]))
                        c[columns[2]] .= digits(b - 1; base=2, pad=length(columns[2]))
                        QuantumNaturalfPEPS.get_prob(state, get_configuration_by_site(c, order)) * exp(sum((1 - 2c[l]) * field[l] for l in length(drawn)+1:N))
                    end
                    deviation = maximum(abs, chain ./ sum(chain) .- exact ./ sum(exact))
                    @test deviation < 1e-11

                    # the links for the PEPS are without the field of the first site of the next column
                    without_field = [exp(-field[columns[2][1]] * (1 - 2((b - 1) % 2))) for b in axes(between.links, 2)]
                    @test between.peps_links ≈ between.links .* transpose(without_field) rtol = 1e-12
                end
                for _ in 1:Ly
                    p = QuantumNaturalfPEPS.projected_conditional_probabilities(cache)
                    push!(drawn, rand() < p[1] / sum(p) ? 0 : 1)
                    QuantumNaturalfPEPS.condition_projected_gaussian!(cache, drawn[end])
                end
            end
        end
    end

    # Amplitudes and log-derivatives of random Hamiltonians against the Fock space, for every kind of parton state. The
    # log-derivatives divide by amplitudes down to 3 % of the largest one, so their rounding error is larger (1.1e-13).
    @testset "Amplitudes and log-derivatives against the Fock space ($(case_name(case)), N=$N)" for case in random_cases, N in (3, 4)
        state, H_BdG_func, η = get_random_projected_state(N; case...)
        configurations = get_all_configurations(N)
        fock_state = get_parent_fock_state(H_BdG_func(η, 2N))
        exact = [fock_state[get_fock_index(c)] for c in configurations]
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, c) for c in configurations]
        k = argmax(abs.(exact))
        phase = amplitudes[k] / exact[k]
        deviation = max(abs(abs(phase) - 1), maximum(abs, amplitudes .- phase .* exact))
        @test deviation < 1e-12
        tested = findall(abs2.(exact) .> 1e-3 * abs2(exact[k]))
        gradients = [get_log_gradient(state, configurations[c], N, 1) for c in tested]
        exact_gradients = get_exact_log_gradients(H_BdG_func, η, configurations[tested])
        deviation = maximum(maximum(abs, (gradients[i] .- gradients[1]) .- (exact_gradients[i, :] .- exact_gradients[1, :])) for i in eachindex(tested))
        @test deviation < 1e-11
        # get_Ok writes into the last entries and leaves those of the PEPS alone
        Ok = fill(7.0 + 0im, 2 + length(η))
        QuantumNaturalfPEPS.get_Ok(state, reshape(configurations[tested[1]], N, 1), Ok)
        @test Ok[1:2] == [7, 7] && Ok[3:end] == gradients[1]
    end

    # After write! the state is the state that is built with the new parameters: bit for bit, also its proposal.
    @testset "Write! gives the state of the new parameters ($(case_name(case)))" for case in random_cases
        N, order = 4, [1, 3, 2, 4]
        state, H_BdG_func, η = get_random_projected_state(N; case...)
        log_proposals(s) = [get_log_proposal(s, order, c) for c in get_all_configurations(N)]
        old = log_proposals(state) # builds the sweep start of the old parameters
        new_η = η .+ 1e-3 .* [1, -2, 3] # so small that the ground state keeps its parity
        QuantumNaturalfPEPS.write!(state, new_η)
        fresh = QuantumNaturalfPEPS.gutzwiller_project(QuantumNaturalfPEPS.GaussianState(H_BdG_func, 2N; η=new_η, parity_sector=N % 2))
        amplitudes(s) = [QuantumNaturalfPEPS.get_amplitude(s, c) for c in get_all_configurations(N)]
        @test amplitudes(state) == amplitudes(fresh)
        @test log_proposals(state) == log_proposals(fresh)
        @test log_proposals(state) != old
    end

    # The amplitudes from the cache of a sample, which the local energy uses, are those of the state.
    @testset "Amplitudes from the cache of a sample ($(case_name(case)))" for case in random_cases
        N = 5
        state, _, _ = get_random_projected_state(N; case...)
        configurations = get_all_configurations(N)
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, c) for c in configurations]
        for k in sortperm(abs.(amplitudes); rev=true)[1:4]
            cache = QuantumNaturalfPEPS.trial_amplitude_cache(state, reshape(configurations[k], N, 1))
            deviation = maximum(abs(QuantumNaturalfPEPS.get_amplitude(cache, c) - a) for (c, a) in zip(configurations, amplitudes)) / maximum(abs, amplitudes)
            @test deviation < 1e-12
        end
    end

    #=
        The Sz sector of a Gaussian state with target_Sz, on three sites. Reference: the many-body Hamiltonian of the
        partons. With pairing the GS is its lowest state with n_up - n_down = 2Nup - N and the parity of N. Without
        pairing it is the lowest state with Nup up and N - Nup down partons.
    =#
    @testset "Sz sector of target_Sz ($(pairing ? "pairing" : "hopping"), $(complex_entries ? "complex" : "real"), Nup=$Nup)" for pairing in (false, true), complex_entries in (false, true), Nup in (1, 2)
        N = 3
        η = [1.0, 0.4, -0.7]
        H_BdG_func = get_random_parton_hamiltonian(N; conserve_Sz=true, pairing, complex_entries)
        GS = QuantumNaturalfPEPS.GaussianState(H_BdG_func, 2N; η, n_flavours=2, parity_sector=N % 2, target_Sz=Nup - N / 2)
        state = QuantumNaturalfPEPS.gutzwiller_project(GS)
        @test state.Nup == Nup
        H_BdG = Matrix(H_BdG_func(η, 2N))
        dim = 2^(2N)
        # the many-body Hamiltonian 1/2 Ψ† H_BdG Ψ, column by column
        unit(a, n) = [i == a ? 1.0 : 0.0 for i in 1:n]
        apply_Ψ(a, v; dagger) = (a <= 2N) == !dagger ? apply_parton_operator(zeros(2N), unit(mod1(a, 2N), 2N), v) : apply_parton_operator(unit(mod1(a, 2N), 2N), zeros(2N), v)
        H = reduce(hcat, [sum(H_BdG[a, b] / 2 * apply_Ψ(a, apply_Ψ(b, complex(unit(s, dim)); dagger=false); dagger=true) for a in 1:4N, b in 1:4N) for s in 1:dim])
        n_up(s) = sum((s >> (2l - 2)) & 1 for l in 1:N)
        n_down(s) = sum((s >> (2l - 1)) & 1 for l in 1:N)
        sector = [s + 1 for s in 0:dim-1 if (pairing ? n_up(s) - n_down(s) == 2Nup - N : (n_up(s), n_down(s)) == (Nup, N - Nup))]
        ground_state = zeros(ComplexF64, dim)
        ground_state[sector] = eigen(Hermitian(H[sector, sector])).vectors[:, 1]
        configurations = get_all_configurations(N)
        exact = [ground_state[get_fock_index(c)] for c in configurations]
        amplitudes = [QuantumNaturalfPEPS.get_amplitude(state, c) for c in configurations]
        k = argmax(abs.(exact))
        phase = amplitudes[k] / exact[k]
        deviation = max(abs(abs(phase) - 1), maximum(abs, amplitudes .- phase .* exact))
        @test deviation < 1e-12
    end

    # The field of a PEPS: h = log(m / (1 - m)) / 2 with the probability m of spin up on the site, here summed over
    # all configurations. Lx = 2 and D = 2: the double-layer environments have the dimension 4 < 8 and are exact.
    @testset "The field of a PEPS reaches the sweep" begin
        Lx, Ly = 2, 3
        N = Lx * Ly
        peps = PEPS(ITensors.siteinds("S=1/2", Lx, Ly); bond_dim=2, tensor_init=(T, incoming, outgoing) -> ITensor(randn(dim.(incoming)..., dim.(outgoing)...) .+ 0.3, incoming..., outgoing...))
        order = get_sampling_order(Lx, Ly)
        configurations = get_all_configurations(N)
        weights = [abs2(exp(QuantumNaturalfPEPS.logψ_exact(peps, reshape(c, Lx, Ly)))) for c in configurations]
        up_probability = [sum(w for (c, w) in zip(configurations, weights) if c[site] == 0) / sum(weights) for site in order]
        exact = log.(up_probability ./ (1 .- up_probability)) ./ 2
        @test maximum(abs, exact) > 0.05
        state = get_projected_parton_state(Lx, Ly; pairing=true)
        QuantumNaturalfPEPS.prepare_sampling!(state, peps)
        start = QuantumNaturalfPEPS.get_sweep_start(state, order)
        # the number of up spins is fixed: the lean of the tensors to spin up in place of the mean
        lean = sum(log(norm(A * onehot(s => 1)) / norm(A * onehot(s => 2))) for (A, s) in zip(peps.tensors, QuantumNaturalfPEPS.siteinds(peps))) / N
        deviation = maximum(abs, start.field .- (exact .- sum(exact) / N .+ lean))
        @test deviation < 1e-12
        QuantumNaturalfPEPS.prepare_sampling!(state, peps; field=false)
        @test iszero(QuantumNaturalfPEPS.get_sweep_start(state, order).field)
    end

    # The joint draw with a PEPS: a spin is drawn with the product of its weight in the PEPS (the diagonal of ρ_r)
    # and its weight in the trial state, and the reported number is the probability of the spin that was drawn.
    @testset "The joint draw uses both weights ($(parent.name))" for parent in parents
        Lx, Ly = 2, 3
        order = get_sampling_order(Lx, Ly)
        state = get_projected_parton_state(Lx, Ly; parent.pairing, Nup=nothing, staggered_field=0.5)
        for _ in 1:20
            cache, reference = QuantumNaturalfPEPS._direct_sampling_cache(state, order), QuantumNaturalfPEPS._direct_sampling_cache(state, order)
            S = zeros(Int, Lx, Ly)
            for i in 1:Lx, j in 1:Ly
                p = rand(2)
                weights = p ./ sum(p) .* QuantumNaturalfPEPS.projected_conditional_probabilities(reference)
                S[i, j], pc = QuantumNaturalfPEPS.sample_ρr(Matrix(Diagonal(p)), S, i, j; trial_state=state, trial_sampling_cache=cache)
                @test isapprox(pc, weights[S[i, j]+1] / sum(weights); atol=1e-12)
                QuantumNaturalfPEPS.condition_projected_gaussian!(reference, S[i, j])
            end
        end
    end

    # The spins are drawn with the probability q that is reported: the mean of X = log q over the samples is
    # Σ_σ q(σ) log q(σ), here from all configurations, within 3 standard errors, which are exact too.
    @testset "The samples follow the reported probability ($(case_name(case)))" for case in random_cases
        N, order, n_samples = 4, get_sampling_order(2, 2), 4000
        state, _, _ = get_random_projected_state(N; case...)
        log_q = [get_log_proposal(state, order, c) for c in get_all_configurations(N)]
        log_q = log_q[log_q .> -Inf]
        exact = sum(exp.(log_q) .* log_q)
        variance = sum(exp.(log_q) .* (log_q .- exact) .^ 2)
        deviation = abs(sum(draw_configuration(state, 2, 2)[2] for _ in 1:n_samples) / n_samples - exact)
        @test deviation < 3 * sqrt(variance / n_samples)
    end

    # The tilt is there to give every site one parton on average, and no pair of partons is created or removed on a site
    # on average. This is a property of the matrix from which the sweep starts, for both pictures (see GutzwillerSweepStart).
    # Tolerance: the Newton iteration of the tilt stops below TILT_TOLERANCE = 1e-10.
    @testset "The sweep starts from a state with one parton per site ($(parent.name), $(case.name))" for parent in parents, case in tilt_cases
        Lx, Ly = 4, 4
        N = Lx * Ly
        order = get_sampling_order(Lx, Ly)
        real_H, η = get_parton_hamiltonian(Lx, Ly; parent.pairing, case.staggered_field)
        imaginary_H, _ = get_parton_hamiltonian(Lx, Ly; pairing=false, complex_hopping=true)
        H_BdG_func(η, n) = case.complex_hopping ? Hermitian(cos(0.6) * real_H(η, n) + sin(0.6) * imaginary_H(η, n)) : real_H(η, n) # hopping times exp(0.6 i)
        @test maximum(abs, get_partons_per_site(H_BdG_func(η, 2N)) .- 1) > 0.1 # the tilt has something to do
        start = QuantumNaturalfPEPS.get_sweep_start(get_projected_state(H_BdG_func, η, N), order)
        if case.staggered_field == 0 # correlation matrix of the up partons and of the holes of the down partons
            C = start.matrix
            @test eltype(C) == (case.complex_hopping ? ComplexF64 : Float64)
            @test maximum(abs(C[2l-1, 2l-1] - C[2l, 2l]) for l in 1:N) < 1e-10 # n_up + n_down - 1
            @test maximum(abs(C[2l-1, 2l]) for l in 1:N) < 1e-10               # pair amplitude of the site
        else # G = 2Γ
            @test maximum(abs, get_partons_per_site_from_covariance(start.matrix ./ 2) .- 1) < 1e-10
        end
    end

    # `write!` with parameters that give no valid GS throws and leaves the state as it was: every field is still the same
    # object. An optimizer that tries a step and takes it back relies on this.
    @testset "write! with a closed gap throws and changes nothing ($(case_name(case)))" for case in random_cases
        N, order = 4, [1, 3, 2, 4]
        _, H_BdG_func, η = get_random_projected_state(N; case...)
        H = Matrix(H_BdG_func(η, 2N))
        closed = Matrix(close_gap(H, N; case.pairing))
        # a second state with one parameter that leads from the first Hamiltonian to the one with the closed gap
        path(x, _) = Hermitian((1 - x[1]) * H + x[1] * closed)
        state = QuantumNaturalfPEPS.gutzwiller_project(QuantumNaturalfPEPS.GaussianState(path, 2N; η=[0.0], parity_sector=N % 2))
        kind = case.conserve_Sz ? QuantumNaturalfPEPS.ParticleHoleParent : case.pairing ? QuantumNaturalfPEPS.PairedParent : QuantumNaturalfPEPS.SlaterParent
        @test state.parent isa kind
        QuantumNaturalfPEPS.get_sweep_start(state, order)
        read_field(name) = Base.isfieldatomic(typeof(state), name) ? getfield(state, name, :sequentially_consistent) : getfield(state, name)
        before = map(read_field, fieldnames(typeof(state)))
        @test_throws ArgumentError QuantumNaturalfPEPS.write!(state, [1.0])
        @test all(map(===, before, map(read_field, fieldnames(typeof(state)))))
        @test state.η == [0.0]
    end

    # Complex hoppings enter the Hamiltonian with their complex conjugates. A real PEPS cannot take up the phases of the
    # amplitudes, and a step in real time is not i times the step in imaginary time. Both must be refused.
    @testset "complex hoppings: a real PEPS and real time are refused" begin
        Lx, Ly = 2, 2
        N = Lx * Ly
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing=false)
        state = get_projected_state(H_BdG_func, η .* cis(0.3), N; Nup=N ÷ 2)
        hilbert = ITensors.siteinds("S=1/2", Lx, Ly)
        ham = ITensors.OpSum()
        ham .+= (1.0, "Sz", (1, 1), "Sz", (2, 1))
        ham_op = QuantumNaturalfPEPS.TensorOperatorSum(ham, hilbert)
        real_peps = PEPS(hilbert; bond_dim=1, tensor_init=constant_tensor)
        complex_peps = PEPS(ComplexF64, hilbert; bond_dim=1, tensor_init=constant_tensor)
        @test_throws ArgumentError QuantumNaturalfPEPS.generate_Oks_and_Eks(real_peps, ham_op; trial_state=state)
        Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(complex_peps, ham_op; trial_state=state)
        Θ = vcat(vec(complex_peps), QuantumNaturalfPEPS.Parameters(state))
        evolve(mode) = QuantumNaturalGradient.evolve(Oks_and_Eks, copy(Θ), mode; integrator=QuantumNaturalGradient.Euler(lr=0.01), sample_nr=20, maxiter=1)
        @test_throws ArgumentError evolve("REAL")
        @test evolve("IMAG")[2] != Θ # the same call in imaginary time makes a step
    end

    #=
        Steps close to a level crossing. If a filled and an empty level cross, the state jumps to an orthogonal one. A
        change dH of the Hamiltonian moves a level by at most its largest absolute eigenvalue |dH|, so a step is
        allowed exactly for 2 |dH| <= gap. The gap is computed from the Hamiltonian, not taken from the state.
        The steps have 0.3 to 3 times the length of the bound. Every second one goes in the direction that closes the
        gap: there the levels cross exactly at the bound. The others are random.
        The overlap of the old and the new filled orbitals is their smallest singular value: 0 if a level was exchanged.
        For 2 |dH| <= gap the angle θ between the two spaces obeys sin(2θ) <= 2 |dH| / gap <= 1 (Davis and Kahan), so
        the overlap is at least cos(π/4).
    =#
    @testset "No step over a level crossing ($(case_name(case)), Nup=$Nup)" for case in random_cases, Nup in (case.conserve_Sz ? (nothing, 1) : (nothing,))
        (; pairing) = case
        N, order = 4, [1, 3, 2, 4]
        η = [1.0, 0.4, -0.7]
        sector = isnothing(Nup) ? (;) : (n_flavours=2, target_Sz=Nup - N / 2)
        nr_jumps = 0 # among the refused steps
        for step in 1:20
            _, H_BdG_func, _ = get_random_projected_state(N; case...)
            H = Matrix(H_BdG_func(η, 2N))
            gap, closing = get_closing_change(H, N, Nup; pairing)
            small_gap = gap * 10.0^(-3rand())
            η_start, δη = [(gap - small_gap) / 2, 0.0], [0.0, (0.3 + 2.7rand()) * small_gap / 2]
            _, direction = get_closing_change(H + η_start[1] * closing, N, Nup; pairing)
            if iseven(step)
                direction = Matrix(get_random_parton_hamiltonian(N; case...)(randn(3), 2N))
                direction ./= opnorm(direction)
            end
            # The first parameter leads to a small gap with the same filled levels, the second one makes the step. The state
            # is built with the wide gap.
            step_Hamiltonian(x, _) = Hermitian(H + x[1] * closing + x[2] * direction)
            state = QuantumNaturalfPEPS.gutzwiller_project(QuantumNaturalfPEPS.GaussianState(step_Hamiltonian, 2N; η=[0.0, 0.0], parity_sector=N % 2, sector...))
            # This step stays inside the bound, but it leaves only 1e-9 of the gap. That is below the smallest gap that write!
            # accepts (gap_tolerance = 1e-8 of the width of the spectrum), so it must be refused as well.
            closing_step = [(1 - 1e-9) * gap / 2, 0.0]
            @test !QuantumNaturalfPEPS.step_is_allowed(state, closing_step)
            @test_throws ArgumentError QuantumNaturalfPEPS.write!(state, closing_step)
            QuantumNaturalfPEPS.write!(state, η_start)
            old_parent, old_orbitals = state.parent, copy(get_filled_orbitals(state.parent))
            old_start = QuantumNaturalfPEPS.get_sweep_start(state, order)

            allowed = QuantumNaturalfPEPS.step_is_allowed(state, δη)
            @test allowed == (2δη[2] <= small_gap)
            # the question changes nothing
            @test state.η == η_start && state.parent === old_parent && get_filled_orbitals(old_parent) == old_orbitals
            @test (@atomic state.sweep_start) === old_start

            overlap = try
                QuantumNaturalfPEPS.write!(state, η_start + δη)
                orbitals = get_filled_orbitals(state.parent)
                size(orbitals) == size(old_orbitals) ? minimum(svdvals(old_orbitals' * orbitals)) : 0.0
            catch err # after a jump the new state can have the wrong parity or the wrong number of up spins
                err isa ArgumentError || rethrow()
                0.0
            end
            allowed && @test overlap >= cos(π / 4) - 1e-10
            nr_jumps += !allowed && overlap < cos(π / 4)
        end
        @test nr_jumps > 0 # otherwise this test would prove nothing
    end

    # The parameters of the trial state are the last ones of Θ. The PEPS is complex and the hoppings are real, so their
    # step gets an imaginary part. The integrator must stop with an error before it changes Θ.
    @testset "The driver asks for the step of the hoppings, an imaginary part is an error" begin
        Lx, Ly = 2, 2
        N = Lx * Ly
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing=false)
        state = get_projected_state(H_BdG_func, η, N; Nup=N ÷ 2)
        hilbert = ITensors.siteinds("S=1/2", Lx, Ly)
        peps = PEPS(ComplexF64, hilbert; bond_dim=2)
        Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, QuantumNaturalfPEPS.hamiltonian_J1J2_H(Lx, Ly; J1=1.0, J2=0.0, H=0.0); trial_state=state)
        Θ = vcat(vec(peps), η)
        step_is_allowed = Oks_and_Eks(Θ, 4)[:step_is_allowed]
        no_step, long_step = zeros(length(η)), -2η # the long step exchanges the filled and the empty levels
        @test step_is_allowed([fill(100.0, length(peps)); no_step])
        @test !step_is_allowed([zeros(length(peps)); long_step])

        new_Θ = copy(Θ)
        @test_throws "real parameters received an imaginary part" QuantumNaturalGradient.AdaptiveEuler()(new_Θ, Oks_and_Eks; sample_nr=20)
        @test new_Θ == Θ
        @test state.η == η
    end

    # Integers are as good as Float64, for the parameters and for the entries of the Hamiltonian.
    @testset "integer parameters and an integer hopping matrix give the same state (staggered field $staggered_field)" for staggered_field in (0.0, 1.0)
        Lx, Ly = 2, 3
        N = Lx * Ly
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; pairing=false, staggered_field)
        configurations = get_all_configurations(N)
        get_amplitudes(H_BdG_func, η) = (state = get_projected_state(H_BdG_func, η, N); [QuantumNaturalfPEPS.get_amplitude(state, configuration) for configuration in configurations])
        integer_η = round.(Int, η .* (abs.(η) .== 1)) # the hoppings are ±1; the pair amplitudes ±0.5 are masked, zero does the same
        amplitudes = get_amplitudes(H_BdG_func, float.(integer_η))
        same_state(other) = (phase = dot(amplitudes, other) / dot(amplitudes, amplitudes); isapprox(abs(phase), 1; atol=1e-12) && maximum(abs, other .- phase .* amplitudes) < 1e-12)
        @test same_state(get_amplitudes(H_BdG_func, integer_η))
        @test eltype(H_BdG_func(integer_η, 2N)) <: Union{Int,Complex{Int}} # the matrix holds integers, too
    end

    # Complex parameters stay complex, also if `write!` gets real numbers.
    @testset "write! with real numbers keeps complex parameters ($(parent.name))" for parent in parents
        Lx, Ly = 2, 2
        N = Lx * Ly
        H_BdG_func, η = get_parton_hamiltonian(Lx, Ly; parent.pairing)
        state = get_projected_state(H_BdG_func, η .* cis(0.3), N; Nup=N ÷ 2)
        new_η = 1.1 .* η
        QuantumNaturalfPEPS.write!(state, new_η)
        @test eltype(QuantumNaturalfPEPS.Parameters(state)) == ComplexF64
        @test QuantumNaturalfPEPS.Parameters(state) == new_η
        @test QuantumNaturalfPEPS.nr_log_derivatives(state) == 2 * length(η)
    end
end;
