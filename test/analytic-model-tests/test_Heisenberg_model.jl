using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using ITensorMPS
using LinearAlgebra
using Random
using Statistics
using Test

#=
    Joint optimization (PEPS × Gutzwiller-projected parton state) for the spin-1/2 Heisenberg model on a small
    triangular lattice with open boundaries,

        H = J1 Σ_<i,j> S_i·S_j + J2 Σ_<<i,k>> S_i·S_k - h Σ_i Sz_i,        here with J2 = 0 and J2 = 0.125, and h = 0.

    The triangular lattice is drawn on a square grid: the neighbours of the site (x, y) are (x+1, y), (x, y+1)
    and (x+1, y+1). The second neighbours are (x+1, y-1), (x+1, y+2) and (x+2, y+1).

    Reference. The ground state is computed with DMRG. On a lattice with an even number of sites it is a singlet (total spin 0)
    and not degenerate, so every expectation value below is well defined. The exact energy of a joint state is the sum over
    all configurations of its sector (924 for Sz = 0 on the 3×4 lattice), with H as a matrix from bonds that are listed in
    this file and not taken from the package: a wrong bond in the package is then not on both sides of a check.

    Test 1, no optimization. A joint state on a small lattice that is NOT an eigenstate and has uneven importance weights:
    near the ground state all local energies are equal, and then also wrong weights give the right energy.
    - the local energy of the package for every configuration, against (Hψ)(S) / ψ(S). H has J2 and a field here,
    - the samples: their weights, energy, other observables, and the size of the error bar against the exact one,
    - the log-derivatives: the slope of the energy that follows from them, against finite differences of the exact energy.
      Test 2 cannot see wrong log-derivatives: a common factor in them only changes the step size, and the ground state is
      an eigenstate, where also a wrong step can end.

    Test 2, the optimization. It has three steps:
    1. The start is a parton state that is chosen by hand and has the symmetries of the ground state. It is not
       optimized before the projection: the best state before the projection is not the best one after it.
       Then the Gutzwiller projection is applied (get_projected_parton_state).
    2. The PEPS is kept fixed and close to the uniform PEPS, so that the joint state is nearly the projected parton
       state alone. Only the parameters of the parton state are optimized, by sampling.
    3. The PEPS and the parton state are optimized together.

    Both optimizations use QuantumNaturalGradient.AdaptiveEuler: Euler steps in which the log-derivatives of the PEPS and
    of the Gutzwiller projected Gaussian state (GWGS) are each measured in their own unit, and in which no filled and
    empty level of the partons can cross.

    Tested. "Sampled" values have a tolerance of 3 standard errors.
    - the exact energy of the final state against the ground state energy, to 5e-3 (0.09 %),
    - the total Sz. The parton state is restricted to Sz = 0, so every sample must give 0,
    - the sum of Sz_i Sz_j over all neighbours. In a singlet all three spin directions are equal, so this is E / (3 J1) at J2 = 0.
      The energy alone does not see if the state prefers one direction, this value does,
    - the sum of S_i·S_k over all second neighbours. These bonds are not part of H at J2 = 0, so the optimization
      does not fit this value directly. It is not diagonal in Sz, so it also needs the signs of the amplitudes,
    - the structure factor of Sz at the wave vector of the 120° order. It contains the correlations at all distances.
=#

Random.seed!(1234)

# The bonds of the neighbours (shell 1) and of the second neighbours (shell 2), see the comment at the top
const DISPLACEMENTS = (((1, 0), (0, 1), (1, 1)), ((1, -1), (1, 2), (2, 1)))
function get_bonds(Lx, Ly; shell)
    is_inside((x, y)) = 1 <= x <= Lx && 1 <= y <= Ly
    return [(; source=(x, y), target=(x, y) .+ displacement, displacement)
            for y in 1:Ly for x in 1:Lx for displacement in DISPLACEMENTS[shell] if is_inside((x, y) .+ displacement)]
end

# The operators below are sums over pairs of sites, Σ c_ab S_a·S_b or Σ c_ab Sz_a Sz_b. A pair is (c_ab, a, b).
get_bond_pairs(Lx, Ly; shell, coupling=1.0) = [(coupling, bond.source, bond.target) for bond in get_bonds(Lx, Ly; shell)]

# Structure factor of Sz at the wave vector K of the 120° order, without its constant part 1/4:
#   (1/N) Σ_{a ≠ b} cos(K·(r_a - r_b)) Sz_a Sz_b
# The 120° order has three sublattices. The site (x, y) is on the sublattice (x + y) mod 3, because its three
# neighbours (x+1, y), (x, y+1), (x+1, y+1) are then on the two other ones. So K·(r_a - r_b) is 2π/3 times the
# difference of the sublattices.
function get_structure_factor_120_pairs(Lx, Ly)
    sites = [(x, y) for x in 1:Lx for y in 1:Ly]
    return [(2 * cos(2π / 3 * (sum(a) - sum(b))) / (Lx * Ly), a, b) for (k, a) in enumerate(sites) for b in sites[k+1:end]]
end

# The operator of the pairs as OpSum for the package: S_a·S_b with all three components, or Sz_a Sz_b alone
function build_pair_op(pairs; components)
    pair_op = ITensors.OpSum()
    for (coupling, a, b) in pairs, component in components
        pair_op .+= (coupling, component, a, component, b)
    end
    return pair_op
end

# An operator (OpSum on the sites (x, y)) as an MPO for DMRG. DMRG needs the sites in one line, so the site (x, y)
# becomes the site col_major_site(x, y, Lx) of the chain vec(hilbert).
function get_mpo(operator, hilbert)
    operator_chain = ITensors.OpSum()
    for term in ITensors.terms(operator)
        factors = ITensors.terms(ITensors.argument(term))
        names_and_sites = Tuple(Iterators.flatten((ITensors.which_op(factor), QuantumNaturalfPEPS.col_major_site(ITensors.site(factor)..., size(hilbert, 1))) for factor in factors))
        operator_chain .+= (ITensors.coefficient(term), names_and_sites...)
    end
    return MPO(operator_chain, vec(hilbert))
end

# The exact ground state energy and the ground state from DMRG. The bond dimension is not limited: 2^(N/2) is the largest
# one that a chain of N sites needs. On the 3×4 lattice the energy agrees with exact diagonalization to 1e-13.
function get_ground_state(hamiltonian, hilbert)
    maxdim = 2^(length(hilbert) ÷ 2)
    return dmrg(get_mpo(hamiltonian, hilbert), random_mps(vec(hilbert); linkdims=10); nsweeps=20, maxdim, cutoff=1e-10, outputlevel=0)
end

# total Sz
function build_Sz_tot_op(Lx, Ly)
    Sz_tot_op = ITensors.OpSum()
    for x in 1:Lx, y in 1:Ly
        Sz_tot_op .+= (1.0, "Sz", (x, y))
    end
    return Sz_tot_op
end

# All configurations of the lattice with Nup up spins. An up spin is 0 and a down spin is 1.
function get_sector_configurations(Lx, Ly, Nup)
    all_configurations = Iterators.product(fill(0:1, Lx * Ly)...)
    return [reshape(collect(spins), Lx, Ly) for spins in all_configurations if count(iszero, spins) == Nup]
end

# The same operator as a matrix between the configurations. Sz_a Sz_b is 1/4 for equal and -1/4 for opposite spins, and
# S_a·S_b = Sz_a Sz_b + (S+_a S-_b + S-_a S+_b) / 2 also exchanges opposite spins, with the amplitude 1/2.
function get_pair_matrix(configurations, pairs; components)
    index = Dict(S => i for (i, S) in enumerate(configurations))
    matrix = zeros(length(configurations), length(configurations))
    for (i, S) in enumerate(configurations), (coupling, a, b) in pairs
        matrix[i, i] += (S[a...] == S[b...] ? 1 : -1) * coupling / 4
        if length(components) == 3 && S[a...] != S[b...]
            exchanged = copy(S)
            exchanged[a...], exchanged[b...] = S[b...], S[a...]
            matrix[index[exchanged], i] += coupling / 2
        end
    end
    return matrix
end

# H as a matrix. The field term -h Σ Sz is a number in a sector of fixed Nup.
function get_H_matrix(Lx, Ly, configurations; J1, J2, h)
    pairs = vcat(get_bond_pairs(Lx, Ly; shell=1, coupling=J1), get_bond_pairs(Lx, Ly; shell=2, coupling=J2))
    Sz_tot = count(iszero, configurations[1]) - Lx * Ly / 2
    return Symmetric(get_pair_matrix(configurations, pairs; components=("Sx", "Sy", "Sz")) - h * Sz_tot * I)
end

# mean and variance of an operator in the state with the amplitudes ψ
function get_mean_and_variance(matrix, ψ)
    mean = real(dot(ψ, matrix * ψ)) / sum(abs2, ψ)
    return mean, sum(abs2, matrix * ψ - mean * ψ) / sum(abs2, ψ)
end

# the observables besides energy and total Sz: the pairs and the spin components
get_observables(Lx, Ly) = (
    (get_bond_pairs(Lx, Ly; shell=1), ("Sz",)),           # Sz Sz of all neighbours
    (get_bond_pairs(Lx, Ly; shell=2), ("Sx", "Sy", "Sz")), # S·S of all second neighbours
    (get_structure_factor_120_pairs(Lx, Ly), ("Sz",)),    # structure factor of the 120° order
)

# The sign of the hopping of the partons on a bond of the triangular lattice. The product of the three signs around
# a triangle is +1 for the triangles (x, y), (x+1, y), (x+1, y+1) and -1 for the triangles (x, y), (x+1, y+1), (x, y+1):
# no flux through one kind of triangle and the flux π through the other kind. With these signs the partons have a
# gap at half filling on the open lattices used here (uniform hopping has none on the 4×4 lattice), so the state
# is unique. This pattern is known as the Dirac spin liquid of the triangular lattice.
function get_flux_sign(bond)
    x = bond.source[1]
    bond.displacement == (1, 0) && return 1.0
    bond.displacement == (0, 1) && return (-1.0)^x
    return (-1.0)^(x + 1) # displacement (1, 1)
end

# The hopping Hamiltonian of the partons as BdG matrix [T 0; 0 -Tᵀ], without pairing. Every spin is written with two
# fermions: the mode 2k-1 is the up fermion and the mode 2k the down fermion of the site k = col_major_site(x, y, Lx).
# η has one hopping per bond of the triangular lattice. Up and down fermions hop with the same amplitude.
function build_parton_hopping_H_BdG(η, Lx, Ly)
    n_modes = 2 * Lx * Ly
    T = zeros(eltype(η), n_modes, n_modes)
    for (bond, hopping) in zip(get_bonds(Lx, Ly; shell=1), η)
        k = QuantumNaturalfPEPS.col_major_site(bond.source..., Lx)
        l = QuantumNaturalfPEPS.col_major_site(bond.target..., Lx)
        for flavour in 1:2 # up and down
            T[2 * (k - 1) + flavour, 2 * (l - 1) + flavour] = hopping
            T[2 * (l - 1) + flavour, 2 * (k - 1) + flavour] = conj(hopping)
        end
    end
    return Hermitian([T zero(T); zero(T) -transpose(T)])
end

# The Gutzwiller-projected parton state the optimization starts from. Before the projection the partons fill the
# lower half of the levels of the hopping Hamiltonian above, with the same hopping for up and down and without a
# magnetic field. The projection keeps the configurations with exactly one fermion per site, and Nup fixes the
# sector, Sz = 0 for the ground state. The projected state is then a singlet, as the exact ground state.
function get_projected_parton_state(Lx, Ly; Nup=(Lx * Ly) ÷ 2)
    N = Lx * Ly
    n_flavours = 2 # up and down
    η = [get_flux_sign(bond) for bond in get_bonds(Lx, Ly; shell=1)]
    H_BdG_func = (η, _) -> build_parton_hopping_H_BdG(η, Lx, Ly)
    GS = QuantumNaturalfPEPS.GaussianState(H_BdG_func, n_flavours * Lx * Ly; η, n_flavours, parity_sector=N % 2, target_Sz=Nup - N / 2)
    return QuantumNaturalfPEPS.gutzwiller_project(GS; Nup)
end

# The logarithm of the amplitude of the joint state for every configuration
function get_logψs(peps, trial_state, configurations)
    logψs = Vector{ComplexF64}(undef, length(configurations))
    Threads.@threads for i in eachindex(configurations)
        S = configurations[i]
        logψs[i] = first(QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)) + log(complex(QuantumNaturalfPEPS.get_amplitude(trial_state, vec(S))))
    end
    return logψs
end
get_ψ(logψs) = exp.(logψs .- maximum(real, logψs)) # divided by the largest one so that the exponential cannot overflow

# The local energy and the log-derivatives of the package for a given configuration S. These are the steps of
# QuantumNaturalfPEPS.Ok_and_Ek, which draws its configuration itself.
function get_Ek_and_Ok_of_configuration(peps, ham_op, trial_state, S)
    logψ, env_top, env_down, _ = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
    Ok = QuantumNaturalfPEPS.get_Ok(peps, env_top, env_down, S, logψ; trial_state)
    # up to here logψ belongs to the PEPS alone, now the amplitude of the parton state is added
    trial_amplitudes = QuantumNaturalfPEPS.trial_amplitude_cache(trial_state, S)
    logψ += log(complex(QuantumNaturalfPEPS.get_amplitude(trial_amplitudes, vec(S))))
    return QuantumNaturalfPEPS.get_Ek(peps, ham_op, env_top, env_down, S, logψ; trial_state, trial_amplitudes), Ok
end

# The derivative of f at 0 from the five-point formula, whose error falls with the fourth power of the step. With the
# double step the error is 16 times larger, so the difference between the two results is an upper bound for it.
function get_finite_difference(f; step=0.01)
    difference(h) = (8 * (f(h) - f(-h)) - (f(2h) - f(-2h))) / 12h
    return difference(step), abs(difference(step) - difference(2step))
end

# Test 1 of the comment at the top. The large random part of the PEPS (peps_noise) makes the weights uneven. J2, the
# field and Sz are not zero, so that every term of the Hamiltonian counts.
function run_heisenberg_test_estimators(Lx, Ly; J1=1.0, J2=0.5, h=0.3, Nup=(Lx * Ly) ÷ 2 + 1, bdim=2, peps_noise=3.0, nsamples=4000)
    hilbert = ITensors.siteinds("S=1/2", Lx, Ly)
    peps = QuantumNaturalfPEPS.near_uniform_peps(hilbert; bond_dim=bdim, noise=peps_noise)
    trial_state = get_projected_parton_state(Lx, Ly; Nup)
    ham = QuantumNaturalfPEPS.hamiltonian_J1J2_H(Lx, Ly; J1, J2, H=h)

    configurations = get_sector_configurations(Lx, Ly, Nup)
    H_matrix = get_H_matrix(Lx, Ly, configurations; J1, J2, h)
    logψs = get_logψs(peps, trial_state, configurations)
    ψ = get_ψ(logψs)
    probabilities = abs2.(ψ) ./ sum(abs2, ψ)
    energy, _ = get_mean_and_variance(H_matrix, ψ)

    # The local energy for every configuration: E_loc(S) ψ(S) = (Hψ)(S). The rounding error of a sum over the terms of H.
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(ham, hilbert)
    Eks_and_Oks = [get_Ek_and_Ok_of_configuration(peps, ham_op, trial_state, S) for S in configurations]
    Eks = first.(Eks_and_Oks)
    @test maximum(abs, Eks .* ψ .- H_matrix * ψ) <= length(ITensors.terms(ham)) * eps() * opnorm(H_matrix, 1)

    # The log-derivatives O_k(S) = ∂ log ψ(S) / ∂θ_k give the slope of the energy along a direction v in the space of the
    # parameters, 2 Σ_k v_k <O_k (E_loc - E)>. Random directions, in the PEPS alone and in the hoppings alone.
    Oks = reduce(hcat, last.(Eks_and_Oks))
    θ_peps, θ_hoppings = copy(vec(QuantumNaturalGradient.Parameters(peps).obj)), copy(QuantumNaturalfPEPS.Parameters(trial_state))
    n_peps_params = length(θ_peps)
    function get_energy(direction_peps, direction_hoppings, x)
        QuantumNaturalfPEPS.write!(peps, θ_peps .+ x .* direction_peps)
        QuantumNaturalfPEPS.write!(trial_state, θ_hoppings .+ x .* direction_hoppings)
        return first(get_mean_and_variance(H_matrix, get_ψ(get_logψs(peps, trial_state, configurations))))
    end
    for (in_peps, in_hoppings) in ((1, 0), (0, 1)), _ in 1:3
        direction_peps, direction_hoppings = in_peps .* normalize(randn(n_peps_params)), in_hoppings .* normalize(randn(length(θ_hoppings)))
        slope = 2 * sum(probabilities .* (Oks' * vcat(direction_peps, direction_hoppings)) .* real.(Eks .- energy))
        expected, atol = get_finite_difference(x -> get_energy(direction_peps, direction_hoppings, x))
        @test isapprox(slope, expected; atol)
    end
    QuantumNaturalfPEPS.write!(peps, θ_peps)
    QuantumNaturalfPEPS.write!(trial_state, θ_hoppings)

    # The samples: S is drawn with the probability p_c(S), which the package returns as logarithm. The ratio
    # r = |ψ(S)|^2 / p_c(S) has the mean Σ_S |ψ(S)|^2, and the importance weight is r divided by its mean.
    draw_samples() = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, ham; trial_state, threaded=true)(vcat(θ_peps, θ_hoppings), nsamples)
    out = draw_samples()
    index = Dict(S => i for (i, S) in enumerate(configurations))
    drawn = [index[S] for S in out[:samples]]
    ratios = exp.(2 .* real.(logψs[drawn]) .- out[:logpcs])
    @test isapprox(mean(ratios), sum(abs2, exp.(logψs)); atol=3 * std(ratios) / sqrt(length(ratios)))
    @test isapprox(out[:weights], ratios ./ mean(ratios); rtol=1e-12)
    sampled_energy, sampled_energy_error, _ = QuantumNaturalfPEPS.weighted_mean_error(out[:Eks], out[:weights])
    @test isapprox(sampled_energy, energy; atol=3 * sampled_energy_error)
    # the error bar that the optimization prints: the same, but with n - 1 in place of n
    energy_summary = QuantumNaturalGradient.EnergySummary(out[:Eks]; importance_weights=out[:weights])
    @test isapprox(QuantumNaturalGradient.energy_error(energy_summary), sampled_energy_error * sqrt(nsamples / (nsamples - 1)); rtol=1e-12)

    # The probabilities p_c of all configurations that were drawn. Their sum is 1 minus the share of the others. A
    # configuration is missed by n samples with the probability (1 - p_c)^n, about exp(-n p_c). That is below 0.3 % (as for
    # 3 standard errors) if p_c is above 5.9 / n. This check comes before more samples are drawn: they would hide that a
    # configuration is drawn too rarely.
    p_c = zeros(length(configurations))
    p_c[drawn] .= exp.(out[:logpcs])
    @test -length(p_c) * eps() <= 1 - sum(p_c) <= length(p_c) * eps() + count(iszero, p_c) * 5.9 / nsamples

    # The exact error bars below need the rare configurations too: more samples, until every configuration was there. One that
    # is still missing needs a small probability above zero: the others add up to a bit less than 1.
    n_drawn = nsamples
    while any(iszero, p_c) && n_drawn < 100 * nsamples
        more = draw_samples()
        p_c[[index[S] for S in more[:samples]]] .= exp.(more[:logpcs])
        n_drawn += nsamples
    end
    is_drawn = p_c .> 0
    @test -length(p_c) * eps() <= 1 - sum(p_c) <= length(p_c) * eps() + count(!, is_drawn) * 5.9 / n_drawn
    @test all(is_drawn) || 1 - sum(p_c) > length(p_c) * eps()

    # Energy and observables, sampled, against their exact values in this state, and the size of their error bars. The local
    # value of an operator M is O(S) = (Mψ)(S) / ψ(S). For many samples the variance of the mean of n samples with the weights
    # w = probabilities / p_c is <y> / n with y = w^2 (O - <O>)^2 and the average over p_c (A. Owen, "Monte Carlo theory,
    # methods and examples", Section 9.2, Eq. (9.8), https://artowen.su.domains/mc/Ch-var-is.pdf). n times the squared error
    # bar is a sampled <y> / <w>^2, Eq. (9.9), with the sampled mean of O in y. So the relative error of the error bar is half
    # of the one of this ratio. To first order, the relative deviation of the ratio is the mean of `change` over the samples,
    # with one part from <y>, one from <w> and one from the mean of O. The formula sqrt(var / n_eff), which holds only for
    # weights that do not depend on O, is wrong here: it gives 1.09 times the error of the energy, 1.25 times the one of S·S,
    # 0.95 times the one of Sz Sz and 1.08 times the one of the structure factor. Without the message of the Gaussian state
    # (`peps_message`) it gives 1.30, 1.29, 0.90 and 0.84 times these errors.
    observables = get_observables(Lx, Ly)
    ops = [ham; [build_pair_op(pairs; components) for (pairs, components) in observables]]
    matrices = [H_matrix, (get_pair_matrix(configurations, pairs; components) for (pairs, components) in observables)...]
    O_loc, importance_weights = QuantumNaturalfPEPS.get_ExpectationValue(peps, ops; trial_state, it=nsamples)
    for (k, matrix) in enumerate(matrices)
        O_exact, _ = get_mean_and_variance(matrix, ψ)
        O, O_err, _ = QuantumNaturalfPEPS.weighted_mean_error(O_loc[:, k:k], importance_weights)
        @test isapprox(O, O_exact; atol=3 * O_err)
        w, ΔO = (probabilities ./ p_c)[is_drawn], real.(matrix * ψ ./ ψ .- O_exact)[is_drawn]
        average(x) = sum(p_c[is_drawn] .* x)
        y = (w .* ΔO) .^ 2
        change = y ./ average(y) .- 1 .- 2 .* (w .- 1) .- 2 * average(w .^ 2 .* ΔO) / average(y) .* w .* ΔO
        @test isapprox(O_err, sqrt(average(y) / nsamples); rtol=3 * sqrt(average(change .^ 2) / nsamples) / 2)
    end
end

# Both optimizations use the integrator AdaptiveEuler. It keeps nothing from one step to the next.
function run_heisenberg_test_joint_optimization(Lx, Ly, J1, J2, h;
    # The settings of the two optimizations: the hoppings alone, and the joint steps, one call of evolve per line. shift is the
    # regularization of the metric. Its noise falls with the number of samples, hence shift = 0.05 / nsamples.
    hopping_steps=(nsamples=500, maxiter=50, lr=0.05, shift=1e-4),
    n_joint_steps=J2 == 0 ? 110 : 80, # with J2 = 0.125 the state is nearer to the ground state after the same number of steps
    joint_steps=(
        (nsamples=5000, maxiter=n_joint_steps, lr=0.15, shift=1e-5),
        (nsamples=5000, maxiter=20, lr=0.03, shift=1e-5), # small steps at the end remove the noise of the samples and repair a jump
    ),
    bdim=4,
    contract_dim=bdim^2, # exact on the 3x4 lattice; with the default 3 bdim single local energies are wrong by up to 4e-2
    nsamples_measure=2000,
    verbosity=0,
)
    hilbert = ITensors.siteinds("S=1/2", Lx, Ly)
    # A PEPS close to the uniform one. Without its random part the joint state is exactly the parton state.
    peps = QuantumNaturalfPEPS.near_uniform_peps(hilbert; bond_dim=bdim, contract_dim)

    Heisenberg_ham = QuantumNaturalfPEPS.hamiltonian_J1J2_H(Lx, Ly; J1, J2, H=h)

    E_exact, ψ_exact = get_ground_state(Heisenberg_ham, hilbert)

    # step 1: the Gutzwiller-projected parton state as starting point. The optimization changes it in place.
    trial_state = get_projected_parton_state(Lx, Ly)

    optimize(Oks_and_Eks, θ, (; nsamples, maxiter, lr, shift)) = QuantumNaturalGradient.evolve(Oks_and_Eks, θ;
            integrator=QuantumNaturalGradient.AdaptiveEuler(; lr, shift), verbosity, sample_nr=nsamples, maxiter)

    # step 2: the PEPS is fixed, only the parameters of the parton state are optimized
    Oks_and_Eks_parton = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, Heisenberg_ham; trial_state, threaded=true, fix_peps=true)
    _, trained_θ_parton, _ = optimize(Oks_and_Eks_parton, copy(QuantumNaturalfPEPS.Parameters(trial_state)), hopping_steps)
    QuantumNaturalfPEPS.write!(trial_state, trained_θ_parton)

    # step 3: the joint optimization of the PEPS and the parton state
    # All parameters are in one vector: first the ones of the PEPS, then the parameters of the parton state.
    # resample=true moves every sample by one term of H and gives it the exact weight. Configurations with a small amplitude
    # and a large local energy, which dominate the force near the ground state, are then drawn more often.
    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, Heisenberg_ham; trial_state, threaded=true, resample=true)
    n_peps_params = length(QuantumNaturalGradient.Parameters(peps).obj)
    θ = vcat(vec(QuantumNaturalGradient.Parameters(peps).obj), QuantumNaturalfPEPS.Parameters(trial_state))

    for settings in joint_steps
        _, θ, _ = optimize(Oks_and_Eks, θ, settings)
    end

    # write the optimized parameters into the PEPS and the parton state
    QuantumNaturalfPEPS.write!(peps, θ[1:n_peps_params])
    QuantumNaturalfPEPS.write!(trial_state, θ[n_peps_params+1:end])

    # the exact energy of the final state against the ground state
    configurations = get_sector_configurations(Lx, Ly, (Lx * Ly) ÷ 2)
    ψ = get_ψ(get_logψs(peps, trial_state, configurations))
    energy, _ = get_mean_and_variance(get_H_matrix(Lx, Ly, configurations; J1, J2, h), ψ)
    @info "Heisenberg $(Lx)x$(Ly): exact energy above the ground state: $(energy - E_exact)"
    @test isapprox(energy, E_exact; atol=5e-3)

    # other observables of the final state: sampled, and compared with their exact values in the ground state
    Sz_tot, _ = QuantumNaturalfPEPS.get_ExpectationValue(peps, build_Sz_tot_op(Lx, Ly); trial_state, it=nsamples_measure)
    @test all(iszero, Sz_tot)
    for (pairs, components) in get_observables(Lx, Ly)
        observable = build_pair_op(pairs; components)
        O_exact = real(inner(ψ_exact', get_mpo(observable, hilbert), ψ_exact))
        O, O_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, observable; trial_state, it=nsamples_measure)...)
        @test isapprox(O, O_exact; atol=3 * O_err)
    end
end

@testset "Triangular Heisenberg model: local energy, samples and log-derivatives of a state that is not an eigenstate" begin
    run_heisenberg_test_estimators(2, 3)
end

@testset "Triangular Heisenberg model: bonds of the package" for shell in (1, 2)
    @test [(bond.source, bond.target) for bond in QuantumNaturalfPEPS.triangular_lattice_bonds(3, 4; shell)] == [(bond.source, bond.target) for bond in get_bonds(3, 4; shell)]
end

@testset "Joint optimization of the triangular Heisenberg model (J1 = 1.0, J2 = 0.0)" begin
    J1 = 1.0
    J2 = 0.0
    h = 0.0
    run_heisenberg_test_joint_optimization(3, 4, J1, J2, h; verbosity=2)
end

@testset "Joint optimization of the triangular Heisenberg model (J1 = 1.0, J2 = 0.125)" begin
    J1 = 1.0
    J2 = 0.125
    h = 0.0
    run_heisenberg_test_joint_optimization(3, 4, J1, J2, h; verbosity=2)
end