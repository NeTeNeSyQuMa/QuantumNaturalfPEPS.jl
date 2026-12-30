#=
    Exact references for a small PEPS times a trial state, shared by the tests of the sampling, of the local energies and
    gradients, and of the drivers (single thread, threads, processes). runtests.jl does not run the files of this folder.

    All configurations of a 3x2 lattice can be listed, so every number of every sample can be compared with its exact
    value. Only the two checks of the drawn samples in test_sampling.jl have a statistical tolerance. The lattice is not square on purpose: with Lx = Ly
    a mix-up of Lx and Ly in the numbering of the sites is invisible.

    The PEPS has the bond dimension 2 and nothing is truncated, so the values of the package are wrong only by rounding:
    with the cut-offs 1e-13 (default) and 0 the largest deviations agree in every digit (seeds 1 to 150, real and complex).
=#
module ExactReference

using Test, LinearAlgebra, Statistics
using ITensors, QuantumNaturalGradient, QuantumNaturalfPEPS
using TimerOutputs: TimerOutput, reset_timer!
const QNfPEPS = QuantumNaturalfPEPS

export Lx, Ly, N, configurations, sampling_order, bonds, relative_deviation, ROUNDING
export get_peps, get_gaussian_state, get_gwgs, get_hoppings, get_annihilation_operators
export get_exact_amplitude, get_exact_weights, get_exact_gradient, get_exact_field, get_gaussian_conditionals, get_gwgs_conditionals, no_message, get_gwgs_message, get_exact_log_proposal
export build_chain_H_BdG, check_field, check_samples, check_number_of_samples, check_expectation_value, check_gradients, check_keyword, check_timer_keyword

const Lx, Ly = 3, 2
const N = Lx * Ly
const configurations = [reshape(digits(s, base=2, pad=N), Lx, Ly) for s in 0:2^N-1] # vec(S) has the sites column by column
const sampling_order = [i + (j - 1) * Lx for i in 1:Lx for j in 1:Ly] # the sampler goes row by row
const bonds = [(i + (j - 1) * Lx, i + di + (j + dj - 1) * Lx) for i in 1:Lx for j in 1:Ly for (di, dj) in ((1, 0), (0, 1)) if i + di <= Lx && j + dj <= Ly]

# Largest relative deviation that counts as rounding. This is a margin above the measured rounding and no derived bound.
# Measured with the seed 1234: 2.4e-14 at most. With 20 other seeds: 6e-14 at most, but once 1.1e-12, for the local energy of
# a configuration with a small amplitude, by which the energy is divided.
const ROUNDING = 1e-10
relative_deviation(value, exact) = norm(value - exact) / norm(exact)

get_peps(; type=Float64, sitetype="S=1/2") =
    PEPS(type, ITensors.siteinds(sitetype, Lx, Ly); bond_dim=2, sample_dim=32, contract_dim=32, double_contract_dim=32)

# Gaussian state of a chain with hopping, pairing and chemical potential: all configurations of even parity have weight
function build_chain_H_BdG(η, M)
    t, Δ, μ = η
    T = diagm(0 => fill(-μ, M), 1 => fill(-t, M-1), -1 => fill(-t, M-1))
    D = diagm(1 => fill(Δ, M-1), -1 => fill(-Δ, M-1))
    return Hermitian([T D; D' -transpose(T)])
end
get_gaussian_state() = QNfPEPS.GaussianState(build_chain_H_BdG, N; η=[1.0, 0.6, 0.3])

# GWGS with Sz = 0 from partons that hop between neighbours, one parameter per bond. Modes: (1 up, 1 down, 2 up, 2 down, ...)
function build_parton_H_BdG(η, _)
    T = zeros(eltype(η), 2N, 2N)
    for (hopping, (a, b)) in zip(η, bonds), spin in (1, 0)
        T[2a-spin, 2b-spin] = T[2b-spin, 2a-spin] = -hopping
    end
    return Hermitian([T zero(T); zero(T) -transpose(T)])
end
get_hoppings() = [1.0, 0.7, 1.3, 0.9, 1.2, 0.8, 1.1]
get_gwgs() = QNfPEPS.gutzwiller_project(QNfPEPS.GaussianState(build_parton_H_BdG, 2N; η=get_hoppings(), n_flavours=2); Nup=N ÷ 2)

# Annihilation operators of M fermion modes as matrices, c_n = F ⊗ ... ⊗ F ⊗ c ⊗ 1 ⊗ ... with F = diag(1, -1) on the modes
# before n (Jordan-Wigner). Mode 1 is the fastest index. Without the strings they are hardcore bosons.
function get_annihilation_operators(M; strings=true)
    string_operator, identity, lower = [1.0 0.0; 0.0 -1.0], [1.0 0.0; 0.0 1.0], [0.0 1.0; 0.0 0.0]
    return [reduce(kron, reverse([k == n ? lower : k < n && strings ? string_operator : identity for k in 1:M])) for n in 1:M]
end

get_exact_amplitude(peps, S) = QNfPEPS.contract_peps_exact(QNfPEPS.get_projected(peps, S))
get_exact_amplitude(peps, state, S) = get_exact_amplitude(peps, S) * QNfPEPS.get_amplitude(state, collect(vec(S)))

# |amplitude|² of the PEPS alone for all configurations
get_exact_weights(peps) = [abs2(get_exact_amplitude(peps, S)) for S in configurations]

# The amplitude is linear in every single tensor entry, so a step of one gives the exact log-derivative: ψ(θ + e_k) / ψ(θ) - 1
function get_exact_gradient(peps, S)
    θ = vec(peps)
    shifted = deepcopy(peps)
    return map(eachindex(θ)) do k
        write!(shifted, [θ[l] + (l == k) for l in eachindex(θ)])
        get_exact_amplitude(shifted, S) / get_exact_amplitude(peps, S) - 1
    end
end

# The field h = log(m / (1 - m)) / 2 of the PEPS alone in the order of the sampling, m = probability of spin up (0)
function get_exact_field(peps)
    weights = get_exact_weights(peps)
    return map(sampling_order) do site
        up = sum(weights[[S[site] == 0 for S in configurations]])
        log(up / (sum(weights) - up)) / 2
    end
end

# Conditional probabilities of the trial state for the k-th drawn site, given the sites that S fixes before it. Gaussian
# state: from the table of all probabilities. GWGS: its proposal is approximate on purpose (test_gutzwiller_sampling.jl
# tests how good it is), so its own steps are repeated with the drawn spins.
function get_gaussian_conditionals(state)
    probabilities = [QNfPEPS.get_prob(state, collect(vec(S))) for S in configurations]
    return (S, k) -> [sum(probabilities[[C[sampling_order[1:k]] == [S[sampling_order[1:k-1]]; n] for C in configurations]]) for n in 0:1]
end
get_gwgs_conditionals(state) = function (S, k)
    cache = QNfPEPS._direct_sampling_cache(state, sampling_order)
    for site in sampling_order[1:k-1]
        QNfPEPS.projected_conditional_probabilities(cache)
        QNfPEPS.condition_projected_gaussian!(cache, S[site])
    end
    return collect(QNfPEPS.projected_conditional_probabilities(cache))
end

# The weights of all configurations in the sum of the PEPS for the k-th drawn site, given the sites that S fixes before it, and
# exp(-Σ h σ) over the sites that are summed: without a message all of them are 1.
no_message(S, k) = (ones(length(configurations)), ones(length(configurations)))

# The message of a GWGS: the spins of this row i and of the next one have the weights of a chain of the columns. The links of the
# chain are repeated with the drawn spins, like the conditional probabilities above; the sum over the configurations is exact here.
# A link (j, j+1) up to the column of the k-th site is that of its own step, with the drawn spins, and those to the right of it
# are from the start of the row. The rows further below have equal weights.
get_gwgs_message(state) = function (S, k)
    i, j = (k - 1) ÷ Ly + 1, (k - 1) % Ly + 1
    cache = QNfPEPS._direct_sampling_cache(state, sampling_order)
    draw!(site) = (QNfPEPS.projected_conditional_probabilities(cache); QNfPEPS.condition_projected_gaussian!(cache, S[site]))
    foreach(draw!, sampling_order[1:(i-1)*Ly])
    message = QNfPEPS.GutzwillerMessage(cache, [[Ly * (row - 1) + column for row in i:min(i+1, Lx)] for column in 1:Ly])
    get_links() = [QNfPEPS.column_links(message, column) for column in 0:Ly]
    at_start = get_links()
    links = [at_start[1].links] # links[l]: from the column l-1 to the column l
    for column in 1:j
        push!(links, get_links()[column+1].links)
        column < j && draw!(sampling_order[(i-1)*Ly+column])
    end

    # The value of a column: its spin and the spin below, or in the last row the number of up spins up to this column
    value(C, l) = 1 <= l <= Ly ? 1 + C[i, l] + 2 * (i < Lx ? C[i+1, l] : count(==(0), C[i, 1:l])) : 1
    entry(matrix, a, b) = checkbounds(Bool, matrix, a, b) ? matrix[a, b] : 0.0 # more up spins than the state has
    drawn_before(l) = [a for a in axes(links[l+1], 1) if (a - 1) % 2 == S[i, l]] # the values of the column l with its drawn spin
    probability(l, a) = sum(l == 1 ? links[1][1:1, a] : links[l][drawn_before(l-1), a]) # of the value a, given the drawn spins
    weights = map(configurations) do C
        left = prod(entry(links[l], value(C, l-1), value(C, l)) for l in 1:j+1)
        right = prod((entry(at_start[l+1].links, value(C, l), value(C, l+1)) for l in j+1:Ly); init=1.0)
        left * right == 0 && return 0.0
        left * right / prod(probability(l, value(C, l)) for l in 1:j) / prod((at_start[l+1].alone[value(C, l)] for l in j+1:Ly); init=1.0)
    end
    summed = k+1:min(i+1, Lx)*Ly
    without_field = [exp(-sum(state.sweep_start.field[l] * (1 - 2C[sampling_order[l]]) for l in summed; init=0.0)) for C in configurations]
    return weights, without_field
end

# log of the probability with which the sampler has to draw S: on every site the mean of the weights of the PEPS over the spins
# that are not drawn yet times the conditional probability of the trial state, normalized. With a message, the part 1/N of the
# probability is that of the trial state alone. peps_weights = get_exact_weights(peps)
function get_exact_log_proposal(peps_weights, conditionals, S; message=no_message)
    return sum(1:N) do k
        drawn = sampling_order[1:k]
        weights, without_field = message(S, k)
        means = map(0:1) do n
            possible = [C[drawn] == [S[drawn[1:end-1]]; n] for C in configurations]
            total = sum(weights[possible])
            total > 0 ? sum((peps_weights .* weights .* without_field)[possible]) / total : 0.0
        end
        of_trial_state = conditionals(S, k)
        p = means .* of_trial_state
        part = message === no_message ? 0 : 1 / N
        n = S[drawn[end]] + 1
        log((1 - part) * p[n] / sum(p) + part * of_trial_state[n] / sum(of_trial_state))
    end
end

# Did the driver build the proposal of the GWGS with the field of the current PEPS?
# The number of up spins is fixed here: then the mean of the field is replaced by the lean of the tensors to spin up.
function check_field(state, peps)
    field = get_exact_field(peps)
    lean = mean(log(norm(A * onehot(s => 1)) / norm(A * onehot(s => 2))) for (A, s) in zip(peps.tensors, QNfPEPS.siteinds(peps)))
    @test state.sweep_start !== nothing && relative_deviation(state.sweep_start.field, field .- mean(field) .+ lean) < ROUNDING
end

# Local energies and importance weights of samples that were drawn from the PEPS and the GWGS `state`. The weights are
# |ψ|² over the probability of the draw, with mean 1.
function check_samples(samples, local_energies, weights, peps, state, ham_op)
    logψ(S) = log(complex(get_exact_amplitude(peps, state, S)))
    @test relative_deviation(local_energies, [QuantumNaturalGradient.get_Ek(S, ham_op, logψ) for S in samples]) < ROUNDING
    conditionals = get_gwgs_conditionals(state)
    peps_weights = get_exact_weights(peps)
    exact_weights = [exp(2real(logψ(S)) - get_exact_log_proposal(peps_weights, conditionals, S; message=get_gwgs_message(state))) for S in samples]
    @test relative_deviation(weights, exact_weights .* length(samples) ./ sum(exact_weights)) < ROUNDING
end
function check_samples(batch, peps, state, ham_op)
    @test relative_deviation(exp.(batch[:logψs]), [get_exact_amplitude(peps, state, S) for S in batch[:samples]]) < ROUNDING
    check_samples(batch[:samples], batch[:Eks], batch[:weights], peps, state, ham_op)
end

# get_ExpectationValue does not return the samples. The local energies of all configurations are different, so the value of
# the first operator tells which configuration was drawn. Every operator has its own column.
function check_expectation_value(local_values, weights, peps, state, operators, nsamples)
    candidates = filter(S -> sum(S) == N ÷ 2, configurations) # Sz = 0
    logψ(S) = log(complex(get_exact_amplitude(peps, state, S)))
    exact_values = [QuantumNaturalGradient.get_Ek(S, operator, logψ) for S in candidates, operator in operators]
    drawn = [argmin(abs.(exact_values[:, 1] .- value)) for value in local_values[:, 1]]
    check_number_of_samples(candidates[drawn], nsamples)
    @test relative_deviation(local_values, exact_values[drawn, :]) < ROUNDING
    check_samples(candidates[drawn], local_values[:, 1], weights, peps, state, operators[1])
end

# As many samples as asked for, and every thread of every process has its own random numbers: with ten samples per thread no
# block of ten samples appears twice.
check_number_of_samples(samples, nsamples) = @test length(samples) == nsamples && allunique(samples[i:i+9] for i in 1:10:nsamples)

# Gradients of the free parameters, one row per sample. The log-derivatives of the GWGS alone are tested in test_gutzwiller_sampling.jl.
function check_gradients(batch, peps, state; peps_free=true, state_free=true)
    exact = map(batch[:samples]) do S
        [peps_free ? get_exact_gradient(peps, S) : Float64[]; state_free ? QNfPEPS.get_Ok(state, S, zeros(length(state.η))) : Float64[]]
    end
    @test size(batch[:Oks]) == (length(exact), length(exact[1]))
    @test relative_deviation(batch[:Oks], transpose(reduce(hcat, exact))) < ROUNDING
end

# A keyword that is given in one call of a driver holds for this call only. `draw(; keywords...)` calls the driver, and
# `is_changed(batch)` tells whether the keyword had its effect. By default the keyword switches off the importance weights: they
# are all 1. With a GWGS they differ from sample to sample.
function check_keyword(draw; is_changed=batch -> maximum(abs, batch[:weights] .- 1) < ROUNDING, keyword...)
    @test is_changed(draw(; keyword...))
    @test !is_changed(draw())
end
# the same for `timer`: the next call must not write into the timer of this one
function check_timer_keyword(draw)
    timer = TimerOutput()
    is_used(_) = (used = !isempty(timer.inner_timers); reset_timer!(timer); used)
    check_keyword(draw; is_changed=is_used, timer)
end

end
