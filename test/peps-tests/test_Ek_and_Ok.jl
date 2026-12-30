using Test
using QuantumNaturalfPEPS
using QuantumNaturalGradient
using Random
using Distributed
using ITensors
using LinearAlgebra
using Statistics

import QuantumNaturalfPEPS: AbstractPEPS
import ITensorMPS: siteinds, OpSum

Random.seed!(1234)

function Test_Ok(peps::AbstractPEPS, S::Matrix{Int64}, direction; env_top=nothing, env_down=nothing, h_envs_r=nothing, h_envs_l=nothing, logψ=nothing, dt=0.0001)
    if logψ === nothing || env_top === nothing || env_down === nothing
        logψ, env_top, env_down = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
    end
    if h_envs_r === nothing || h_envs_l === nothing
        h_envs_r, h_envs_l = QuantumNaturalfPEPS.get_all_horizontal_envs(peps, env_top, env_down, S) 
    end

    Ok = transpose(QuantumNaturalfPEPS.get_Ok(peps, env_top, env_down, S, logψ; h_envs_r, h_envs_l)) * direction
    Oknum = QuantumNaturalfPEPS.numerical_Ok(peps, S, direction; dt=dt)

    @test Ok ≈ Oknum rtol=1e-5
end

function Test_logψ(peps::AbstractPEPS, S)
    logψ, et, ed = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
    logψex = QuantumNaturalfPEPS.logψ_exact(peps, S)

    @test logψ ≈ logψex rtol=1e-10
end

function Test_Ek(peps::AbstractPEPS, ham::OpSum; it=1)
    hilbert = siteinds(peps)
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(ham, hilbert)

    return Test_Ek(peps::AbstractPEPS, ham_op; it)
end

function Test_Ek(peps::AbstractPEPS, ham_op; it=1)
    E = Array{eltype(peps)}(undef, it)
    Enum = Array{eltype(peps)}(undef, it)

    func = get_logψ_func(peps)
    for i in 1:it
        S = rand([0,1], size(peps)) 
        logψ, env_top, env_down = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
        h_envs_r, h_envs_l = QuantumNaturalfPEPS.get_all_horizontal_envs(peps, env_top, env_down, S) 
        fourb_envs_r, fourb_envs_l = QuantumNaturalfPEPS.get_all_4b_envs(peps, env_top, env_down, S)

        E[i] = QuantumNaturalfPEPS.get_Ek(peps, ham_op, env_top, env_down, S, logψ; h_envs_r, h_envs_l, fourb_envs_r, fourb_envs_l)
        Enum[i] = QuantumNaturalfPEPS.convert_if_real(QuantumNaturalGradient.get_Ek(S, ham_op, func))
    end

    @test E ≈ Enum rtol=1e-5
end

function get_logψ_func(peps)
    function logψ_func(sample)
        return (QuantumNaturalfPEPS.logψ_exact(peps, sample))
    end
    return logψ_func
end

function get_Ek(peps::AbstractPEPS, ham::OpSum; it=100)
    hilbert = siteinds(peps)
    ham_op = TensorOperatorSum(ham, hilbert)
    return get_Ek(peps::AbstractPEPS, ham_op; it)
end

function get_Ek(peps, ham_op; it=100)
    E = Array{eltype(peps)}(undef, it)

    QuantumNaturalfPEPS.update_double_layer_envs!(peps)

    for i in 1:it
        S, _ = QuantumNaturalfPEPS.get_sample(peps)
        logψ, env_top, env_down = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
        h_envs_r, h_envs_l = QuantumNaturalfPEPS.get_all_horizontal_envs(peps, env_top, env_down, S) 
        fourb_envs_r, fourb_envs_l = QuantumNaturalfPEPS.get_all_4b_envs(peps, env_top, env_down, S)

        E[i] = QuantumNaturalfPEPS.get_Ek(peps, ham_op, env_top, env_down, S, logψ; h_envs_r, h_envs_l, fourb_envs_r, fourb_envs_l)
    end

    return E
end

@testset "Ok and Ek tests" begin
    L = 3
    hilbert = siteinds("S=1/2", L, L)
    peps = PEPS(hilbert; bond_dim=2)
    S = rand([0,1], size(peps))
    
    @testset "Test Ok" begin
        Test_Ok(peps, S, randn(length(peps)); dt=1e-5)
    end
    @testset "Test logψ" begin
        Test_logψ(peps, S)
    end
    @testset "Test Ek" begin
        ham_J1J2 = QuantumNaturalfPEPS.hamiltonain_J1J2(1.0, 0.5, L, L)
        Test_Ek(peps, ham_J1J2; it=10)
    end
end;

#=
    Additions with exact values. Each one looks at something that the tests above cannot see:
        1. A complex PEPS: the tests above are real, so a missing or wrong complex conjugation is invisible. And the whole
           gradient: a fault in a few of its entries can be too small to see in one random direction with a limit of 1e-5.
        2. The drivers that every optimization uses, with one thread, with several threads and with several processes. The
           tests above call the functions for one configuration and no driver, so they do not see old parameters, results in
           the wrong order, wrong weights, or a keyword that stays for the next call.
        3. The option `resample=true` of the drivers, which moves every sample with H and gives it another weight.
    1. and 2. take the exact values from helpers/exact_reference.jl, 3. has its own ones.
=#

# Two processes with two threads each: the results of the processes and of their threads have to be put together in the right
# order. The processes need the package and the Hamiltonian function of the trial state. @everywhere loads them into Main.
process_ids = addprocs(2; exeflags=["--project=$(Base.active_project())", "-t2"])
@everywhere using QuantumNaturalfPEPS
@everywhere isdefined(Main, :ExactReference) || include(joinpath($(@__DIR__), "helpers", "exact_reference.jl"))
using Main.ExactReference

@testset "logψ, the whole gradient Ok and Ek ($type)" for type in (Float64, ComplexF64)
    L = 3
    peps = PEPS(type, siteinds("S=1/2", L, L); bond_dim=2)
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.hamiltonain_J1J2(1.0, 0.5, L, L), siteinds(peps))

    for _ in 1:10
        S = rand([0, 1], size(peps))
        logψ, env_top, env_down = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
        h_envs_r, h_envs_l = QuantumNaturalfPEPS.get_all_horizontal_envs(peps, env_top, env_down, S)
        fourb_envs_r, fourb_envs_l = QuantumNaturalfPEPS.get_all_4b_envs(peps, env_top, env_down, S)

        # an error of log ψ is a relative error of ψ. The factor keeps the bound below 1e-10 of log ψ itself as well.
        @test relative_deviation(exp(logψ), get_exact_amplitude(peps, S)) < ROUNDING * min(1, abs(logψ))

        Ok = QuantumNaturalfPEPS.get_Ok(peps, env_top, env_down, S, logψ; h_envs_r, h_envs_l)
        @test relative_deviation(Ok, get_exact_gradient(peps, S)) < ROUNDING

        E = QuantumNaturalfPEPS.get_Ek(peps, ham_op, env_top, env_down, S, logψ; h_envs_r, h_envs_l, fourb_envs_r, fourb_envs_l)
        exact_E = QuantumNaturalGradient.get_Ek(S, ham_op, S -> log(complex(get_exact_amplitude(peps, S))))
        @test relative_deviation(E, exact_E) < ROUNDING
    end
end

# The drivers: name, the keywords that choose it, and ten samples for every thread (for check_number_of_samples)
drivers = (
    ("single thread", (;), 10),
    ("threads", (; threaded=true), 10 * Threads.nthreads()),
    ("processes", (; multiproc=true), 40),
    ("processes without a shared array", (; multiproc=true, shared_array=false), 40),
)

@testset "Drivers for Ok and Ek of |PEPS> ⊗ |GWGS> ($name)" for (name, setting, nsamples) in drivers
    peps = get_peps()
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.hamiltonain_J1J2(1.0, 0.5, Lx, Ly), siteinds(peps))
    trial_state = get_gwgs()
    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, ham_op; trial_state, setting...)

    @testset "Called with a vector" begin
        θ = [reverse(vec(peps)); 1.1 .* get_hoppings() .+ 0.05] # not the parameters of `peps` and `trial_state`: the driver has to write them
        batch = Oks_and_Eks(copy(θ), nsamples)
        @test [vec(peps); trial_state.η] == θ
        check_number_of_samples(batch[:samples], nsamples)
        check_field(trial_state, peps)
        check_samples(batch, peps, trial_state, ham_op)
        check_gradients(batch, peps, trial_state)
    end
    @testset "Called with Parameters(peps)" begin
        write!(peps, reverse(vec(peps))) # a new PEPS: the field of the old one must not stay in the proposal
        batch = Oks_and_Eks(QuantumNaturalGradient.Parameters(peps), nsamples)
        check_field(trial_state, peps)
        check_samples(batch, peps, trial_state, ham_op)
        check_gradients(batch, peps, trial_state)
    end
    @testset "Complex PEPS with a frozen GWGS" begin
        complex_peps = get_peps(; type=ComplexF64)
        complex_ham_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.hamiltonain_J1J2(1.0, 0.5, Lx, Ly), siteinds(complex_peps))
        θ = reverse(vec(complex_peps))
        batch = QuantumNaturalfPEPS.generate_Oks_and_Eks(complex_peps, complex_ham_op; trial_state, fix_trial_state=true, setting...)(copy(θ), nsamples)
        @test vec(complex_peps) == θ
        check_samples(batch, complex_peps, trial_state, complex_ham_op)
        check_gradients(batch, complex_peps, trial_state; state_free=false)
    end
    @testset "A keyword holds for one call" begin
        for parameters in ([vec(peps); trial_state.η], QuantumNaturalGradient.Parameters(peps))
            draw(; keywords...) = Oks_and_Eks(parameters, nsamples; keywords...)
            haskey(setting, :multiproc) || check_keyword(draw; correct_sampling_error=false)
            isempty(setting) || check_keyword(draw; importance_weights=false) # a single thread does not have this keyword
            haskey(setting, :threaded) || check_timer_keyword(draw)
        end
    end
end

@testset "Drivers for Ek, expectation values and a Gaussian state alone ($name)" for (name, setting, nsamples) in drivers[1:3]
    peps = get_peps()
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.hamiltonain_J1J2(1.0, 0.5, Lx, Ly), siteinds(peps))
    trial_state = get_gwgs()
    Eks = QuantumNaturalfPEPS.generate_Eks(peps, ham_op; trial_state, setting...)

    @testset "Ek only" begin
        θ = reverse(vec(peps))
        batch = Eks(copy(θ), nsamples)
        @test vec(peps) == θ
        check_number_of_samples(batch[:samples], nsamples)
        check_field(trial_state, peps)
        check_samples(batch, peps, trial_state, ham_op)
    end
    @testset "Expectation value" begin
        write!(peps, reverse(vec(peps)))
        operators = [ham_op, QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.hamiltonain_J1J2(0.3, 1.0, Lx, Ly), siteinds(peps))]
        local_values, weights = QuantumNaturalfPEPS.get_ExpectationValue(peps, operators; trial_state, setting..., it=nsamples)
        check_field(trial_state, peps)
        check_expectation_value(local_values, weights, peps, trial_state, operators, nsamples)
    end
    @testset "A keyword holds for one call" begin
        θ = [vec(peps); trial_state.η]
        # only the driver with processes can be called with Parameters(peps)
        for parameters in (haskey(setting, :multiproc) ? (θ, QuantumNaturalGradient.Parameters(peps)) : (θ,))
            draw(; keywords...) = Eks(parameters, nsamples; keywords...)
            isempty(setting) || check_keyword(draw; importance_weights=false)
            haskey(setting, :threaded) || check_timer_keyword(draw)
        end
        if haskey(setting, :threaded) # one sample for each of 17 tasks
            check_keyword((; keywords...) -> Eks(θ, 16; keywords...); is_changed=batch -> length(batch[:samples]) == 17, nr_threads=17)
        end

        # the driver for a Gaussian state without a PEPS (square lattice). Its weights are always 1.
        η = [1.0, 0.6, 0.3]
        gaussian_driver = QuantumNaturalfPEPS.generate_Oks_and_Eks(build_chain_H_BdG(η, 4), build_chain_H_BdG, 4; setting...)
        check_timer_keyword((; keywords...) -> gaussian_driver(η, nsamples; keywords...))
    end
end

rmprocs(process_ids)

#=
    The option `resample=true` of `generate_Oks_and_Eks` (see src/Ok_and_Ek.jl) against sums over all configurations. The
    state is a PEPS times a Gutzwiller projected Gaussian state on a 2×3 lattice, not an eigenstate of the Heisenberg
    Hamiltonian. The sector Sz = 0 has 20 configurations, so the probability K of a move and the distribution p after it are a
    small matrix and a vector, written down here a second time from the matrix of H:

        K[S, S₀] = |(H - e)[S, S₀]|² / Σ_S |(H - e)[S, S₀]|²,   p = K |ψ|²,   e = `resample_energy`.

    1. Exact, to rounding: p(S) of the package for every S, and the sums over S with the weights |ψ|²/p.
       H names one bond twice, with its sites in both orders: the same spin flip must count as one move.
    2. The frequency of the moves is K (chi square).
    3. Every sample has the weight |ψ(S₀)|² / q(S₀) |ψ(S)|² / p(S) of one S₀ from which S can come. The probability q(S₀) of
       the sampler is known from samples without the option.
    4. The weighted means over the samples are the exact energy and force, within 3 standard errors.
    5. A move can lead to a configuration with ψ = 0. Its local energy is infinite, so the sample must get the weight zero.
    6. H can have no move and no diagonal element for a configuration. The sample then stays where it is.
       With `resample_energy` ≠ 0 a configuration without a diagonal element can stay or move: p(S) again as in 1.
=#

const QN = QuantumNaturalfPEPS

function get_resample_test_state(T::Type, Lx, Ly)
    bonds = QN.triangular_lattice_bonds(Lx, Ly; shell=1)
    N = Lx * Ly
    function H_BdG(η, _)
        h = zeros(eltype(η), 2N, 2N)
        for (hopping, bond) in zip(η, bonds), flavour in 1:2
            k, l = (2 * (QN.col_major_site(x..., Lx) - 1) + flavour for x in (bond.source, bond.target))
            h[k, l], h[l, k] = hopping, conj(hopping)
        end
        return Hermitian([h zero(h); zero(h) -transpose(h)])
    end
    η = -(1 .+ 0.3 .* randn(T, length(bonds)))
    trial_state = QN.gutzwiller_project(QN.GaussianState(H_BdG, 2N; η, n_flavours=2, parity_sector=0, target_Sz=0); Nup=N ÷ 2)
    return QN.near_uniform_peps(T, ITensors.siteinds("S=1/2", Lx, Ly); bond_dim=2), trial_state
end

@testset "Resampling with H, $T" for T in (Float64, ComplexF64)
    Random.seed!(1234)
    Lx, Ly = 2, 3
    peps, trial_state = get_resample_test_state(T, Lx, Ly)
    ham = QN.hamiltonian_J1J2_H(Lx, Ly; J1=1.0, J2=0.5, H=0.0)
    for spin in ("Sx", "Sy", "Sz")
        ham += 0.5, spin, (2, 1), spin, (1, 1) # J1 has this bond as (1, 1), (2, 1)
    end
    ham_op = QN.TensorOperatorSum(ham, QN.siteinds(peps))
    θ = vcat(vec(QuantumNaturalGradient.Parameters(peps).obj), QN.Parameters(trial_state))

    configurations = [reshape(collect(s), Lx, Ly) for s in Iterators.product(fill(0:1, Lx * Ly)...) if sum(s) == Lx * Ly ÷ 2]
    number = Dict(S => i for (i, S) in enumerate(configurations))
    H = zeros(length(configurations), length(configurations))
    for (S, i) in number, (S2, element) in QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S)
        H[i, number[S2]] = element
    end

    # amplitudes, local energies and log-derivatives of the package for all configurations
    exact = map(configurations) do S
        logψ, env_top, env_down = QN.get_logψ_and_envs(peps, S)
        O = copy(QN.get_Ok(peps, env_top, env_down, S, logψ; trial_state))
        logψ += log(QN.get_amplitude(trial_state, vec(S)))
        Ek_terms = QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
        logψ_flipped = Dict{Any,Number}(() => logψ)
        E = QN.get_Ek(peps, ham_op, env_top, env_down, S, logψ; trial_state, logψ_flipped, Ek_terms)
        (; logψ, O, E, logψ_flipped, Ek_terms)
    end
    prob = [exp(2real(x.logψ)) for x in exact]
    prob ./= sum(prob)
    Es = [x.E for x in exact]
    Os = transpose(reduce(hcat, [x.O for x in exact]))
    energy = sum(prob .* Es)
    centered_O = Os .- sum(prob .* Os; dims=1)
    force = vec(sum(prob .* conj.(centered_O) .* Es; dims=1))
    metric = centered_O' * (prob .* centered_O)

    generate(; kwargs...) = QN.generate_Oks_and_Eks(peps, ham; trial_state, kwargs...)
    QN.update_double_layer_envs!(peps); QN.prepare_sampling!(trial_state, peps)
    logq = Dict{Int,Float64}() # the probability of every configuration in the sampler without the option
    while length(logq) < length(configurations)
        S, logpc = QN.get_sample(peps; trial_state)
        logq[number[S]] = logpc
    end
    lognorm = log(sum(exp(2real(x.logψ)) for x in exact))
    @testset "resample_energy = $resample_energy" for resample_energy in (0.0, -1.0)
        K = abs2.(H - resample_energy * I)
        K ./= sum(K; dims=1)
        p = K * prob

        # 1. every weight, and the sums over all configurations
        ratio = map(configurations, exact) do S, x
            exp(QuantumNaturalGradient.get_logprob_resample(S, x.Ek_terms, x.logψ_flipped, ham_op; resample_energy) - 2real(x.logψ))
        end
        @test ratio .* prob ≈ p rtol = 1e-10
        weighted = p ./ ratio
        @test sum(weighted) ≈ 1 rtol = 1e-10
        @test sum(weighted .* Es) ≈ energy rtol = 1e-10
        @test vec(sum(weighted .* conj.(centered_O) .* Es; dims=1)) ≈ force rtol = 1e-10
        @test centered_O' * (weighted .* centered_O) ≈ metric rtol = 1e-10

        # 2. the moves, from every configuration
        n = 600
        counts = zeros(size(K))
        for (S0, j) in number, _ in 1:n
            counts[number[QuantumNaturalGradient.resample_with_H(S0, ham_op; resample_energy)], j] += 1
        end
        possible = K .> 0
        @test sum(counts[.!possible]) == 0
        # χ² has the mean ν = number of cells - number of configurations S₀ and the variance 2ν: accepted up to 3 standard
        # deviations above the mean. This holds if no cell has a small expected count: 10 or more here.
        expected = n .* K[possible]
        @test minimum(expected) >= 10
        χ² = sum((counts[possible] .- expected) .^ 2 ./ expected)
        ν = count(possible) - length(configurations)
        @test χ² < ν + 3sqrt(2ν)
        # and more moves from the most probable configuration: χ² sums over all cells and can miss a single wrong probability
        n = 4000
        S0 = argmax(prob)
        moved = [number[QuantumNaturalGradient.resample_with_H(configurations[S0], ham_op; resample_energy)] for _ in 1:n]
        for i in eachindex(configurations)
            @test abs(count(==(i), moved) / n - K[i, S0]) <= 4 * sqrt(K[i, S0] * (1 - K[i, S0]) / n)
        end

        # 3. and 4. the driver
        for (_, _, logψ, S, logpc) in (QN.Ok_and_Ek(peps, ham_op; trial_state, resample=true, resample_energy) for _ in 1:300)
            i = number[S]
            expected = [prob[i] / p[i] * prob[j] / exp(logq[j]) for j in keys(logq) if K[i, j] > 0]
            @test minimum(abs.(exp(2real(logψ) - lognorm - logpc) ./ expected .- 1)) < 1e-10
        end
        # S₀ taken as drawn exactly from |ψ|²: the weight is |ψ(S)|² / p(S) alone, whose sums over all S are tested in 1.
        for _ in 1:100
            _, _, logψ, S, logpc = QN.Ok_and_Ek(peps, ham_op; trial_state, resample=true, resample_energy, correct_sampling_error=false)
            @test exp(2real(logψ) - logpc) ≈ prob[number[S]] / p[number[S]] rtol = 1e-10
        end
        for threaded in (false, true)
            out = generate(; resample=true, resample_energy, threaded)(θ, 1250)
            w = out[:weights]
            i = [number[S] for S in out[:samples]]
            @test out[:Eks] ≈ Es[i] rtol = 1e-10
            @test out[:Oks] ≈ Os[i, :] rtol = 1e-10
            # The weights w are divided by their mean, so the mean of w x over N samples has the variance Σ P (W (x - X))² / N to
            # leading order in 1/N. X is the exact mean of x, P the probability q(S₀) K(S₀ → S) of a pair (S, S₀), W its weight.
            # A correct mean is off by more than 3 of these standard errors in 0.3 % of the cases (100000 repetitions of 1000 pairs
            # drawn from P). The standard deviation of w x is not the right one if X is not 0: it misses that the mean weight varies too.
            q = [exp(logq[j]) for j in eachindex(configurations)]
            P, W = K .* q', (prob ./ p) .* (prob ./ q)'
            # the energy, and for the force one number: its component along the exact force
            for x in (real.(Es .- energy), real.((centered_O * force) .* conj.(Es .- energy)))
                x_exact = sum(prob .* x)
                @test abs(mean(w .* x[i]) - x_exact) < 3 * sqrt(sum(P .* (W .* (x .- x_exact)) .^ 2) / length(w))
            end
        end
    end
end

# a trial state that is zero on one configuration and one on all others
struct TrialStateWithZero <: QN.AbstractTrialState
    zero_configuration::Vector{Int}
end
QN.get_amplitude(state::TrialStateWithZero, configuration::Vector{Int}) = configuration == state.zero_configuration ? 0.0 : 1.0
QN.get_prob(::TrialStateWithZero, ::Dict{Int,Int}) = 1
QN.get_Ok(::TrialStateWithZero, ::Matrix{Int64}, Ok) = Ok
QN.Parameters(::TrialStateWithZero) = []
QN.write!(::TrialStateWithZero, _) = nothing

@testset "Resampling with H, a configuration with zero amplitude" begin
    Random.seed!(1234)
    peps = QN.near_uniform_peps(ITensors.siteinds("S=1/2", 2, 2); bond_dim=2)
    trial_state = TrialStateWithZero([0, 1, 1, 0])
    ham = QN.hamiltonian_J1J2_H(2, 2; J1=1.0, J2=0.0, H=0.0)
    out = QN.generate_Oks_and_Eks(peps, ham; trial_state, resample=true)(vec(QuantumNaturalGradient.Parameters(peps).obj), 1000)
    is_zero = [vec(S) == trial_state.zero_configuration for S in out[:samples]]
    @test any(is_zero) && all(iszero, out[:weights][is_zero]) && all(isfinite, out[:weights])
    @test all(isfinite, out[:Eks]) && all(isfinite, out[:Oks])

    function ψ(S)
        logψ, = QN.get_logψ_and_envs(peps, S)
        return real(exp(logψ)) * QN.get_amplitude(trial_state, vec(S))
    end
    ham_op = QN.TensorOperatorSum(ham, QN.siteinds(peps))
    configurations = [reshape(collect(s), 2, 2) for s in Iterators.product(fill(0:1, 4)...)]
    Hψ(S) = sum(element * ψ(S2) for (S2, element) in QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S))
    energy = sum(ψ(S) * Hψ(S) for S in configurations) / sum(ψ(S)^2 for S in configurations)
    x = out[:weights] .* (out[:Eks] .- energy)
    @test abs(mean(x)) < 3 * std(x) / sqrt(length(x))
end

@testset "Resampling with H, a configuration without moves" begin
    Random.seed!(1234)
    peps = QN.near_uniform_peps(ITensors.siteinds("S=1/2", 2, 2); bond_dim=2)
    ham = ITensors.OpSum() # it only exchanges the spins of two neighbours: the polarized configurations have no term at all
    for (a, b) in (((1, 1), (2, 1)), ((1, 2), (2, 2)), ((1, 1), (1, 2)), ((2, 1), (2, 2)))
        ham += "S+", a, "S-", b
        ham += "S-", a, "S+", b
    end
    ham_op = QN.TensorOperatorSum(ham, QN.siteinds(peps))
    QN.update_double_layer_envs!(peps)
    logweights = map((false, true)) do resample
        polarized = (x for x in (QN.Ok_and_Ek(peps, ham_op; resample) for _ in 1:1000) if all(iszero, x[4]))
        _, E, logψ, _, logpc = first(polarized)
        @test iszero(E)
        2real(logψ) - logpc
    end
    @test logweights[1] ≈ logweights[2] atol = 1e-10

    configurations = [reshape(collect(s), 2, 2) for s in Iterators.product(fill(0:1, 4)...)]
    number = Dict(S => i for (i, S) in enumerate(configurations))
    K = Matrix(1.0I, 16, 16) # |H - e|² with e = -1: H has no diagonal element
    for (S, i) in number, (S2, element) in QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S)
        K[i, number[S2]] = abs2(element)
    end
    K ./= sum(K; dims=1)
    p = K * [exp(2real(first(QN.get_logψ_and_envs(peps, S)))) for S in vec(configurations)]
    for _ in 1:100
        _, _, _, S, logpc = QN.Ok_and_Ek(peps, ham_op; resample=true, resample_energy=-1, correct_sampling_error=false)
        @test exp(logpc) ≈ p[number[S]] rtol = 1e-10
    end
end
