using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using LinearAlgebra
using Logging
using Random
using Test

#=
    Haldane-Shastry model: a ring of N spins 1/2 (N even) with an exchange that falls off with the inverse square of
    the chord distance. The conventions and the equation numbers (2.2.x) are the ones of
        M. Greiter, "Mapping of Parent Hamiltonians", Section 2.2, https://arxiv.org/abs/1109.6104

    The sites lie on the unit circle, η_α = exp(2πi α / N) for α = 1, ..., N, and the Hamiltonian is

        H = (2π/N)^2 Σ_{α<β} S_α·S_β / |η_α - η_β|^2.                                            (2.2.1)

    |η_α - η_β| is the chord between the two sites. Other papers write it with a sine. With the angle
    θ = 2π (α - β) / N between the sites,

        η_α - η_β = η_β (e^{iθ} - 1) = η_β e^{iθ/2} (e^{iθ/2} - e^{-iθ/2}) = η_β e^{iθ/2} 2i sin(θ/2),

    and the first two factors have modulus 1, so |η_α - η_β|^2 = 4 sin^2(π (α - β) / N) and

        H = Σ_{α<β} S_α·S_β / ((N/π) sin(π (α - β) / N))^2.

    This is the form of Haldane, Phys. Rev. Lett. 60, 635 (1988), Eq. (1). Stéphan and Pollmann (see below) sum in
    their Eq. (2) over all α ≠ β, so over every pair twice: their Hamiltonian is twice (2.2.1). It has the same
    ground state, so the correlations below hold unchanged.

    Its ground state is known exactly: it is the Gutzwiller projection of a filled band with as many fermions as
    sites, in which each spin species fills N/2 adjacent momenta (2.2.18), (2.2.19). It is a singlet,
    S_tot |ψ_0> = 0 (2.2.30), and its energy is

        E_0 = -(π^2 / 24) (N + 5 / N).                                                            (2.2.5)

    Greiter gives no spin correlations. For finite N they are in
        J.-M. Stéphan and F. Pollmann, "Full counting statistics in the Haldane-Shastry chain",
        https://arxiv.org/abs/1608.06856, Eqs. (5) to (7) (the number of sites is called L there):

        <Sz_α Sz_β> = a(α - β) d(α - β),                                          Eq. (5) for two spins
        a(x) = Σ_{k=1}^{N/2} sin((2k - 1) π x / N) / (π (2k - 1)),                Eq. (6)
        d(x) = (-1)^x π / (2N sin(π x / N)).                                      Eq. (7)

    Because the state is a singlet (2.2.30), <S_α·S_β> = 3 <Sz_α Sz_β>.

    Choice of N. The partons hop here with the same real amplitude between the neighbours of the periodic ring. Their
    levels are the momentum 0 (once) and the pairs of momenta ±q with equal energy. Each spin species fills N/2
    levels. If N/2 is odd, these are the momentum 0 and complete pairs: the Fermi sea is unique and consists of
    adjacent momenta, as (2.2.18) asks for. That is the case for N = 10, 14, 18 (N/2 = 5, 7, 9). If N/2 is even
    (N = 8, 12, 16), one pair would be half filled and the Fermi sea would not be unique.
    (B. S. Shastry, Phys. Rev. Lett. 60, 639 (1988), lists the filled momenta for both cases below his Eq. (7).)

    No PEPS is tested here: the model is one-dimensional and its ground state is the projected parton state alone.
    The package samples a trial state only together with a PEPS, so a constant PEPS of bond dimension 1 carries it:
    its amplitude is 1 for every configuration and none of its parameters is optimized. A PEPS needs two rows, so the
    ring is folded onto a 2 × N/2 lattice: it runs along the first row and back along the second row. Most pairs of
    sites are then far apart on the lattice. The package contracts the PEPS exactly for these terms (it says so in a
    warning), which costs nothing for bond dimension 1.

    Three tests:
    1. The projected Fermi sea is the exact ground state: every sample has the local energy E_0 (2.2.5), and the
       effective share of the samples is close to 1.
    2. The log-derivatives, for perturbed hoppings: the slope of the energy that follows from them, against finite
       differences of the exact energy (all configurations, with H as a matrix that is built here). Test 3 cannot see
       wrong log-derivatives: a common factor in them only changes the step size, and the ground state is an eigenstate,
       where also a wrong step can end.
    3. Optimization of the projected parton state: the hoppings start perturbed, so the start is not the ground
       state. Only the hoppings are optimized, by sampling. The exact energy of the final state (all configurations)
       must agree with (2.2.5) to 1e-10. Tested against the analytic values of the ground state, within
       3 standard errors of the sampled value:
       - the total Sz, which is 0 for every sample                 (2.2.30),
       - the sum of Sz_α Sz_β over the neighbours of the ring      (Stéphan and Pollmann, Eqs. (5) to (7)),
       - the sum of S_α·S_β over the second neighbours of the ring (the same, times 3 because of (2.2.30)),
       - the structure factor of Sz at the wave vector π           (Stéphan and Pollmann, Eqs. (5) to (7)).
=#

Random.seed!(1234)

# the site α of the ring on the unit circle: η_α of (2.2.1)
get_unit_circle_site(α, N) = exp(2π * im * α / N)

# the site α of the ring on the 2 × N/2 lattice: along the first row and back along the second row
get_ring_coordinates(α, N) = α <= N ÷ 2 ? (1, α) : (2, N + 1 - α)

# the Hamiltonian (2.2.1)
function hamiltonian_haldane_shastry(N)
    hamiltonian = ITensors.OpSum()
    for α in 1:N, β in α+1:N, component in ("Sx", "Sy", "Sz")
        exchange = (2π / N)^2 / abs2(get_unit_circle_site(α, N) - get_unit_circle_site(β, N))
        hamiltonian .+= (exchange, component, get_ring_coordinates(α, N), component, get_ring_coordinates(β, N))
    end
    return hamiltonian
end

# the ground state energy (2.2.5)
get_energy_haldane_shastry(N) = -(π^2 / 24) * (N + 5 / N)

# <Sz_α Sz_β> in the ground state for two sites at the distance x on the ring: Stéphan and Pollmann, Eqs. (5) to (7)
function get_SzSz_haldane_shastry(N, x)
    a = sum(sin((2k - 1) * π * x / N) / (π * (2k - 1)) for k in 1:N÷2) # Eq. (6)
    d = (-1)^x * π / (2N * sin(π * x / N))                                # Eq. (7)
    return a * d                                                            # Eq. (5) for two spins
end

# total Sz
function build_Sz_tot_op(N)
    Sz_tot_op = ITensors.OpSum()
    for α in 1:N
        Sz_tot_op .+= (1.0, "Sz", get_ring_coordinates(α, N))
    end
    return Sz_tot_op
end

# sum of Sz_α Sz_β over the N pairs of sites at the distance `distance` on the ring
function build_SzSz_op(N; distance)
    SzSz_op = ITensors.OpSum()
    for α in 1:N
        SzSz_op .+= (1.0, "Sz", get_ring_coordinates(α, N), "Sz", get_ring_coordinates(mod1(α + distance, N), N))
    end
    return SzSz_op
end

# sum of S_α·S_β over the N pairs of sites at the distance `distance` on the ring
function build_SS_op(N; distance)
    SS_op = ITensors.OpSum()
    for α in 1:N, component in ("Sx", "Sy", "Sz")
        SS_op .+= (1.0, component, get_ring_coordinates(α, N), component, get_ring_coordinates(mod1(α + distance, N), N))
    end
    return SS_op
end

# Structure factor of Sz at the wave vector π, without its constant part 1/4:
#   (1/N) Σ_{α ≠ β} (-1)^(α - β) Sz_α Sz_β
function build_structure_factor_pi_op(N)
    structure_factor_op = ITensors.OpSum()
    for α in 1:N, β in α+1:N
        structure_factor_op .+= (2 * (-1.0)^(β - α) / N, "Sz", get_ring_coordinates(α, N), "Sz", get_ring_coordinates(β, N))
    end
    return structure_factor_op
end

# The hopping Hamiltonian of the partons on the ring as BdG matrix [T 0; 0 -Tᵀ], without pairing. Every spin is written
# with two fermions: the mode 2s-1 is the up fermion and the mode 2s the down fermion of the site s of the lattice.
# `hoppings` has one amplitude per bond of the ring (hoppings[α] between the sites α and α+1 of the ring). Up and down
# hop equally.
function build_ring_hopping_H_BdG(hoppings, N)
    Lx = 2
    T = zeros(eltype(hoppings), 2N, 2N)
    for α in 1:N
        s1 = QuantumNaturalfPEPS.col_major_site(get_ring_coordinates(α, N)..., Lx)
        s2 = QuantumNaturalfPEPS.col_major_site(get_ring_coordinates(mod1(α + 1, N), N)..., Lx)
        for flavour in 1:2 # up and down
            T[2 * (s1 - 1) + flavour, 2 * (s2 - 1) + flavour] = hoppings[α]
            T[2 * (s2 - 1) + flavour, 2 * (s1 - 1) + flavour] = conj(hoppings[α])
        end
    end
    return Hermitian([T zero(T); zero(T) -transpose(T)])
end

# The Gutzwiller-projected parton state (2.2.18): the partons hop between the neighbours of the ring and fill the
# lower half of the levels. The projection (2.2.19) keeps the configurations with one fermion per site, and Nup fixes
# Sz = 0. With the same amplitude on all bonds this is the projected Fermi sea, the exact ground state.
function get_projected_parton_state(N; hoppings=-ones(N))
    n_flavours = 2 # up and down
    H_BdG_func = (hoppings, _) -> build_ring_hopping_H_BdG(hoppings, N)
    GS = QuantumNaturalfPEPS.GaussianState(H_BdG_func, n_flavours * N; η=hoppings, n_flavours)
    return QuantumNaturalfPEPS.gutzwiller_project(GS; Nup=N ÷ 2)
end

# The PEPS that only carries the parton state: bond dimension 1 and amplitude 1 for every configuration.
function get_constant_peps(N)
    hilbert = ITensors.siteinds("S=1/2", 2, N ÷ 2)
    constant_peps_tensor(::Type{S}, incoming, outgoing) where {S<:Number} = ITensor(ones(S, dim.(incoming)..., dim.(outgoing)...), incoming..., outgoing...)
    return PEPS(hilbert; bond_dim=1, tensor_init=constant_peps_tensor)
end

# The start of the tests away from the ground state: every hopping is changed by up to half of its size. The hoppings keep
# their sign, so the Fermi sea stays a closed shell, but the projected state is no longer the ground state.
get_perturbed_hoppings(N; largest_relative_change=0.5) = -(1 .+ largest_relative_change .* (2 .* rand(N) .- 1))

# The projected Fermi sea is the exact ground state.
function run_haldane_shastry_test(N; nsamples_measure=200)
    peps = get_constant_peps(N)
    trial_state = get_projected_parton_state(N)
    E_exact = get_energy_haldane_shastry(N)

    E_loc, importance_weights = QuantumNaturalfPEPS.get_ExpectationValue(peps, hamiltonian_haldane_shastry(N); trial_state, it=nsamples_measure)
    energy, _, _, n_effective = QuantumNaturalfPEPS.weighted_mean_error(E_loc, importance_weights)

    @test maximum(abs, E_loc[:, 1] .- E_exact) < 1e-10
    @test isapprox(energy, E_exact; atol=1e-10)
    # The direct sampling of the projected state draws almost exactly from the state. This is a statement on its
    # efficiency, not on a value: measured between 0.989 (N = 18) and 0.995 (N = 10).
    @test n_effective / nsamples_measure > 0.98
end

# all configurations of the ring with Sz = 0 on the 2 × N/2 lattice
get_configurations(N) = [reshape(collect(S), 2, N ÷ 2) for S in Iterators.product(fill(0:1, N)...) if sum(S) == N ÷ 2]

# the exact amplitudes of a state for these configurations, and its exact energy with the matrix H
get_ψ(trial_state, configurations) = [real(QuantumNaturalfPEPS.get_amplitude(trial_state, vec(S))) for S in configurations]
get_exact_energy(ψ, H) = dot(ψ, H * ψ) / dot(ψ, ψ)

# The Hamiltonian (2.2.1) as a matrix between the configurations with Sz = 0 (up spin 0, down spin 1, in the order of the
# sites of the lattice): S_α·S_β = Sz_α Sz_β + 1/2 (S+_α S-_β + S-_α S+_β).
function get_haldane_shastry_matrix(N, configurations)
    index = Dict(S => i for (i, S) in enumerate(configurations))
    matrix = zeros(length(configurations), length(configurations))
    for (i, S) in enumerate(configurations), α in 1:N, β in α+1:N
        exchange = (2π / N)^2 / abs2(get_unit_circle_site(α, N) - get_unit_circle_site(β, N))
        a, b = get_ring_coordinates(α, N), get_ring_coordinates(β, N)
        matrix[i, i] += (S[a...] == S[b...] ? 1 : -1) * exchange / 4
        if S[a...] != S[b...]
            exchanged = copy(S)
            exchanged[a...], exchanged[b...] = S[b...], S[a...]
            matrix[index[exchanged], i] += exchange / 2
        end
    end
    return matrix
end

# The log-derivatives O_k(S) = ∂ log ψ(S) / ∂η_k of the package give the slope of the energy, ∂E/∂η_k = 2 <O_k (E_loc - E)>.
function run_haldane_shastry_test_log_derivatives(N)
    configurations = get_configurations(N)
    H = get_haldane_shastry_matrix(N, configurations)
    hoppings = get_perturbed_hoppings(N)
    trial_state = get_projected_parton_state(N; hoppings)
    get_energy(η) = (QuantumNaturalfPEPS.write!(trial_state, η); get_exact_energy(get_ψ(trial_state, configurations), H))

    ψ = get_ψ(trial_state, configurations)
    Oks = reduce(hcat, QuantumNaturalfPEPS.get_Ok(trial_state, S, zeros(N)) for S in configurations)
    slope = 2 * Oks * (ψ .* (H * ψ - get_energy(hoppings) * ψ)) / dot(ψ, ψ)
    for k in 1:N
        expected, atol = get_finite_difference(x -> get_energy(hoppings .+ x .* (1:N .== k)))
        @test isapprox(slope[k], expected; atol)
    end
end

# The derivative of f at 0 from the five-point formula, whose error falls with the fourth power of the step. With the
# double step the error is 16 times larger, so the difference between the two results is an upper bound for it.
function get_finite_difference(f; step=0.01)
    difference(h) = (8 * (f(h) - f(-h)) - (f(2h) - f(-2h))) / 12h
    return difference(step), abs(difference(step) - difference(2step))
end

# Optimization of the hoppings of the projected parton state, from perturbed hoppings to the ground state.
function run_haldane_shastry_test_parton_optimization(N; nsamples=250, maxiter=200, nsamples_measure=2000, verbosity=0)
    peps = get_constant_peps(N)
    haldane_shastry_ham = hamiltonian_haldane_shastry(N)
    E_exact = get_energy_haldane_shastry(N)

    trial_state = get_projected_parton_state(N; hoppings=get_perturbed_hoppings(N))

    # the PEPS is fixed, only the hoppings are optimized
    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, haldane_shastry_ham; trial_state, threaded=true, fix_peps=true)
    # Some changes of the hoppings hardly change the projected state (a common factor of all hoppings does not change
    # it at all). The solver leaves out these directions: the eigenvalues of the metric below 1e-3 of the largest one.
    # With the default of the solver (1e-6) the sampling noise in these directions makes the optimization unstable.
    solver = QuantumNaturalGradient.EigenSolver(1e-3)
    _, trained_hoppings, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, copy(QuantumNaturalfPEPS.Parameters(trial_state));
            integrator=QuantumNaturalGradient.Euler(lr=0.2),
            solver,
            verbosity=verbosity,
            sample_nr=nsamples,
            maxiter=maxiter,
    )

    # write the optimized hoppings into the parton state
    QuantumNaturalfPEPS.write!(trial_state, trained_hoppings)

    # The exact energy of the final state against the ground state. Near the ground state a step of size lr leaves at most
    # the share 1 - lr Δ of every excitation, with the gap Δ, and the square of it of the energy error. The gap of the ring
    # is Δ = π^2 / (2N) (checked by exact diagonalization for N = 6 and N = 14). The start is at most
    # W = (π^2 / 24) (2N + 4 / N) above E_0, the energy of the ferromagnet, the highest level. So for N = 14 and lr = 0.2
    # at most (1 - lr Δ)^400 W = 2e-12 is left after 200 steps.
    configurations = get_configurations(N)
    energy = get_exact_energy(get_ψ(trial_state, configurations), get_haldane_shastry_matrix(N, configurations))
    @test isapprox(energy, E_exact; atol=1e-10)

    # other observables of the final state: sampled, and compared with their analytic values in the ground state
    observables_and_exact_values = (
        (build_Sz_tot_op(N), 0.0),                                                              # total Sz
        (build_SzSz_op(N; distance=1), N * get_SzSz_haldane_shastry(N, 1)),                     # Sz Sz of all neighbours of the ring
        (build_SS_op(N; distance=2), 3N * get_SzSz_haldane_shastry(N, 2)),                      # S·S of all second neighbours of the ring
        (build_structure_factor_pi_op(N), sum((-1)^x * get_SzSz_haldane_shastry(N, x) for x in 1:N-1)), # structure factor at the wave vector π
    )
    for (observable, O_exact) in observables_and_exact_values
        O, O_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, observable; trial_state, it=nsamples_measure)...)
        # 3 standard errors of the sampled value. If every sample gives the same value (the total Sz), the standard
        # error is zero. Then only the rounding of a sum over N sites remains.
        atol = max(N * eps(), 3 * O_err)
        @test isapprox(O, O_exact; atol=atol)
    end
end

# A logger that lets every log statement through only the first time it is reached and hands that message to `logger`.
# It is needed because of the constant PEPS: most pairs of sites of the ring are far apart on the 2 × N/2 lattice, so
# the package contracts the PEPS exactly for these terms of the Hamiltonian and warns about it for every sample.
struct FirstOccurrenceLogger{L<:AbstractLogger} <: AbstractLogger
    logger::L
    seen_statements::Set{Any}
    lock::ReentrantLock # the samples are drawn on several threads
end
FirstOccurrenceLogger(logger) = FirstOccurrenceLogger(logger, Set{Any}(), ReentrantLock())

Logging.min_enabled_level(first_occurrence::FirstOccurrenceLogger) = Logging.min_enabled_level(first_occurrence.logger)
Logging.catch_exceptions(first_occurrence::FirstOccurrenceLogger) = Logging.catch_exceptions(first_occurrence.logger)
Logging.handle_message(first_occurrence::FirstOccurrenceLogger, args...; kwargs...) = Logging.handle_message(first_occurrence.logger, args...; kwargs...)

# `statement` identifies the log statement in the code, not the text of its message
function Logging.shouldlog(first_occurrence::FirstOccurrenceLogger, level, _module, group, statement)
    is_first_occurrence = lock(first_occurrence.lock) do
        statement in first_occurrence.seen_statements ? false : (push!(first_occurrence.seen_statements, statement); true)
    end
    return is_first_occurrence && Logging.shouldlog(first_occurrence.logger, level, _module, group, statement)
end

with_logger(FirstOccurrenceLogger(current_logger())) do
    @testset "Haldane-Shastry model" begin
        @testset "Haldane-Shastry model: the projected Fermi sea is the exact ground state" begin
            @testset "N=$N" for N in (10, 14, 18)
                run_haldane_shastry_test(N)
            end
        end

        @testset "Haldane-Shastry model: log-derivatives of the projected parton state" begin
            run_haldane_shastry_test_log_derivatives(10)
        end

        @testset "Haldane-Shastry model: optimization of the projected parton state" begin
            run_haldane_shastry_test_parton_optimization(14)
        end
    end
end;
