"""
    GaussianSuperposition(states, coefficients)

A trial state whose amplitude is a fixed linear combination of the amplitudes of several Gaussian states,
```
    Φ(S) = Σₖ coefficients[k] * phases[k] * Gₖ(S).
```
It is meant for the symmetry-broken states of `get_optimal_gaussian_state` (`return_all_symmetry_broken_states=true`).
If the mean field breaks a symmetry of the Hamiltonian, each of these states is only one part of the symmetric ground
state, and their superposition is a much better trial state. To find the coefficients, use
`GaussianSuperposition(states, H, Lx, Ly)`.

The variational parameters are the mean-field parameters `η` of all states, one after the other. The coefficients
are fixed. They are not optimized.

# Phase of a state
The common phase of the amplitudes of a Gaussian state, as `get_amplitude` returns them, is arbitrary, and it can jump
under a tiny change of `η` (for real amplitudes it is a sign). For one state this does not matter, in a sum it does. So
`write!` chooses `phases[k]` such that the overlap of the old state `k` with the new one is positive. This keeps every
state continuous when its parameters change a little, and the change of a state is then orthogonal to the state, as the
log-derivatives of `log_gradient` assume.
At construction all phases are 1, so `coefficients` refer to the amplitudes that `get_amplitude` returns then.

# Arguments
- `states::Vector{GaussianState}`: the Gaussian states, with one mode per site (`n_flavours = 1`), the same number of
  sites and the same parity sector. Their mean-field parameters are all real or all complex. `write!` changes the states.
- `coefficients::AbstractVector{<:Number}`: the fixed coefficient of each state.

# Fields
- `states::Vector{GaussianState}`: the Gaussian states.
- `coefficients::Vector{ComplexF64}`: the fixed coefficient of each state.
- `phases::Vector{ComplexF64}`: the phase of each state in the sum, updated by `write!`.
"""
mutable struct GaussianSuperposition <: AbstractTrialState
    states::Vector{GaussianState}
    coefficients::Vector{ComplexF64}
    phases::Vector{ComplexF64}

    function GaussianSuperposition(states::Vector{GaussianState}, coefficients::AbstractVector{<:Number})
        isempty(states) && throw(ArgumentError("at least one Gaussian state is needed"))
        length(coefficients) == length(states) || throw(DimensionMismatch(
            "$(length(states)) states but $(length(coefficients)) coefficients",
        ))
        allequal(eltype(GS.η) <: Real for GS in states) || throw(ArgumentError(
            "the mean-field parameters of the states must be all real or all complex",
        ))
        for GS in states
            GS.n_flavours == 1 || throw(ArgumentError(
                "GaussianSuperposition needs one mode per site, got n_flavours=$(GS.n_flavours)",
            ))
            (GS.N, GS.parity_sector) == (states[1].N, states[1].parity_sector) || throw(ArgumentError(
                "all states must have the same number of sites and the same parity sector, got N=$(GS.N), parity_sector=$(GS.parity_sector) and N=$(states[1].N), parity_sector=$(states[1].parity_sector)",
            ))
        end
        return new(states, coefficients, ones(length(states)))
    end
end

"""
    GaussianSuperposition(states, H, Lx, Ly; nsamples=50_000, min_overlap=0.01)

The superposition of `states` with the coefficients of lowest energy for the Hamiltonian `H`.

The coefficients `c` are the lowest solution of `H c = E S c`, where `S` and `H` are the overlaps `⟨Gₐ|G_b⟩` and the
matrix elements `⟨Gₐ|H|G_b⟩` of the states:
- The diagonal is exact: overlap 1 and the mean-field energy of each state (Wick's theorem). So states related by a
  symmetry have exactly the same energy.
- The size of an overlap is exact as well, from the covariance matrices. If it is below `min_overlap`, the two states
  are uncoupled: both entries are set to zero and nothing is sampled.
- For two coupled states, `nsamples` configurations are drawn from each of them. They give the phase of the overlap and
  the matrix element. If the overlap cannot be told from zero (less than 3 standard errors), the states are uncoupled.
The coupled states form groups, and `H c = E S c` is solved on each group. Its lowest eigenvector is scaled such that
its largest entry is +1. A state coupled to no other state gets the coefficient 1.

For two states related by a symmetry this gives `(1, 1)` or `(1, -1)` (or `(-1, 1)`, which is the same state). For two
uncoupled states it gives `(1, 1)`:
their relative phase changes the energy by less than can be measured.

# Arguments
- `states::Vector{GaussianState}`: the Gaussian states, as for `GaussianSuperposition(states, coefficients)`. With one
  state its coefficient is 1 and nothing is computed.
- `H::ITensors.OpSum`: the Hamiltonian, with the sites `(i, j)`.
- `Lx`, `Ly`: the lattice size.

# Keyword arguments
- `nsamples=50_000`: the number of configurations drawn from each state of a coupled pair.
- `min_overlap=0.01`: the smallest overlap `|⟨Gₐ|G_b⟩|` for which two states are coupled. The energy difference between
  the combinations `Gₐ + G_b` and `Gₐ - G_b` is roughly proportional to their overlap. So `min_overlap` should be about
  the statistical error of the energy in the later optimization, `sqrt(var(E) / sample_nr)`: below it the choice of
  the combination cannot be seen in the energy.

# Returns
- `GaussianSuperposition`: the superposition with these coefficients. The coefficients refer to the
  amplitudes of the states at this moment.
"""
function GaussianSuperposition(
    states::Vector{GaussianState},
    H::ITensors.OpSum,
    Lx::Int,
    Ly::Int;
    nsamples::Int=50_000,
    min_overlap::Real=0.01,
)
    superposition = GaussianSuperposition(states, ones(length(states)))
    n_states = length(states)
    n_states == 1 && return superposition
    states[1].N == Lx * Ly || throw(DimensionMismatch(
        "the states have $(states[1].N) sites, the lattice $Lx × $Ly",
    ))

    # the diagonal: overlap 1 and the exact mean-field energy of every state
    cost_function = build_cost_function(decouple_Hamiltonian_into_mf_channels(H, Lx, Ly)...)
    overlap = Matrix{ComplexF64}(I, n_states, n_states)
    energy = diagm([complex(cost_function(GS.Γ)) for GS in states])

    # Configurations S drawn from |G_from|², with the ratios G_to(S) / G_from(S) and (H G_to)(S) / G_from(S). Their means
    # are ⟨G_from|G_to⟩ and ⟨G_from|H|G_to⟩. (H G_to)(S) = Σ_S' ⟨S|H|S'⟩ G_to(S') is summed over the configurations S'
    # of the local energy of the drivers, without logarithms, so it is also right where G_to vanishes.
    ham_op = TensorOperatorSum(H, siteinds("Fermion", Lx, Ly))
    function sampled_ratios(from::Int, to::Int)
        ratios = zeros(ComplexF64, nsamples)
        local_energies = zeros(ComplexF64, nsamples)
        for n in 1:nsamples
            S = reshape(first(sample_occupations(states[from])), Lx, Ly)
            amplitudes_to = trial_amplitude_cache(states[to], S)
            H_amplitude = zero(ComplexF64)
            for (flip_term, coefficient) in QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
                S_flipped = flip_term == () ? S : QuantumNaturalGradient.apply_flip_site(S, flip_term)
                H_amplitude += coefficient * get_amplitude(amplitudes_to, collect(vec(S_flipped)))
            end
            G_from = get_amplitude(states[from], collect(vec(S)))
            ratios[n] = get_amplitude(amplitudes_to, collect(vec(S))) / G_from
            local_energies[n] = H_amplitude / G_from
        end
        return ratios, local_energies
    end

    for a in 1:n_states, b in a+1:n_states
        # |⟨Gₐ|G_b⟩| = det((I - 4 Γₐ Γ_b) / 2)^(1/4), as a log-determinant so that it does not underflow on large lattices
        Γ_a, Γ_b = states[a].Γ, states[b].Γ
        overlap_size = exp(logabsdet((I - 4 * Γ_a * Γ_b) / 2)[1] / 4)
        overlap_size < min_overlap && continue

        # Both directions estimate the same numbers: ⟨G_b|G_a⟩ and ⟨G_b|H|G_a⟩ are the complex conjugates of the others.
        ratios_ab, local_energies_ab = sampled_ratios(a, b)
        ratios_ba, local_energies_ba = sampled_ratios(b, a)
        ratios = [ratios_ab; conj(ratios_ba)]
        local_energies = [local_energies_ab; conj(local_energies_ba)]

        # the phase of the overlap is not determined if its sampled mean is less than 3 standard errors from zero
        abs(mean(ratios)) >= 3 * std(ratios) / sqrt(length(ratios)) || continue
        overlap[a, b] = sign(mean(ratios)) * overlap_size # for a complex number `sign` is its phase
        overlap[b, a] = conj(overlap[a, b])
        # ⟨Gₐ|H|G_b⟩ = (⟨Gₐ|H|G_b⟩ / ⟨Gₐ|G_b⟩) ⟨Gₐ|G_b⟩. The errors of the two means are correlated, so their ratio is
        # more accurate than each of them.
        energy[a, b] = mean(local_energies) / mean(ratios) * overlap[a, b]
        energy[b, a] = conj(energy[a, b])
    end

    # the groups of coupled states: every state starts in its own group, and a coupled pair joins two groups
    group = collect(1:n_states)
    for a in 1:n_states, b in a+1:n_states
        iszero(overlap[a, b]) || replace!(group, group[b] => group[a])
    end
    coefficients = ones(ComplexF64, n_states)
    for label in unique(group)
        members = findall(==(label), group)
        length(members) == 1 && continue
        eigenvalues, eigenvectors = eigen(Hermitian(energy[members, members]), Hermitian(overlap[members, members]))
        c = eigenvectors[:, argmin(eigenvalues)]
        coefficients[members] = c ./ c[argmax(abs.(c))]
    end
    superposition.coefficients = coefficients
    return superposition
end

Base.eltype(::GaussianSuperposition) = ComplexF64
Parameters(state::GaussianSuperposition) = reduce(vcat, [GS.η for GS in state.states])

# the factor of every state in the sum: its coefficient times its phase
amplitude_weights(state::GaussianSuperposition) = state.coefficients .* state.phases

"""
    write!(state::GaussianSuperposition, θ::AbstractVector{<:Number})

Writes the parameters `θ` (those of all states, one after the other, as `Parameters`) to the states and updates their
phases (see `GaussianSuperposition`).
"""
function write!(state::GaussianSuperposition, θ::AbstractVector{<:Number})
    θ = parameters_like(Parameters(state), θ)
    offset = 0
    for (k, GS) in enumerate(state.states)
        old_amplitudes = GS.amplitude_cache
        write!(GS, θ[offset+1:offset+length(GS.η)])
        offset += length(GS.η)

        # the new phase: the overlap of the old state in the sum with the new one is positive
        overlap = conj(state.phases[k]) * gaussian_overlap(old_amplitudes, GS.amplitude_cache)
        isfinite(overlap) && !iszero(overlap) || throw(ArgumentError(
            "The phase of state $k cannot be fixed: the overlap of the old and the new state is $overlap. The change of the parameters is too large.",
        ))
        state.phases[k] = conj(sign(overlap))
    end
    return nothing
end

get_amplitude(state::GaussianSuperposition, occ_string::Vector{Int}) =
    sum(w * get_amplitude(GS, occ_string) for (w, GS) in zip(amplitude_weights(state), state.states))

# The weight that the joint sampler uses for a part of the lattice (the get_prob branch of `sample_ρr`): Σₖ |cₖ|² Pₖ.
# It is not the square of the summed amplitude, which has no cheap formula for a part of the lattice, and it need not
# be: the sampler only needs a positive weight, and the importance weights correct the rest.
get_prob(state::GaussianSuperposition, occ_dict::Dict{Int,Int}) =
    sum(abs2(c) * get_prob(GS, occ_dict) for (c, GS) in zip(state.coefficients, state.states))

"""
    GaussianSuperpositionSamplingCache(state::GaussianSuperposition; order)

Direct-sampling cache for the weight `Σₖ |cₖ|² Pₖ` of `get_prob`, the counterpart of `GaussianSchurSamplingCache`: one such
cache per state, and `|cₖ|² Pₖ` of the sites measured so far, up to a common factor.
"""
struct GaussianSuperpositionSamplingCache
    caches::Vector{GaussianSchurSamplingCache}
    shares::Vector{Float64}
end
GaussianSuperpositionSamplingCache(state::GaussianSuperposition; order) =
    GaussianSuperpositionSamplingCache([GaussianSchurSamplingCache(GS; order) for GS in state.states], abs2.(state.coefficients))

const GaussianSamplingCache = Union{GaussianSchurSamplingCache,GaussianSuperpositionSamplingCache}

next_site(cache::GaussianSuperpositionSamplingCache) = next_site(cache.caches[argmax(cache.shares)])

gaussian_conditional_probabilities(cache::GaussianSuperpositionSamplingCache) =
    sum(share .* gaussian_conditional_probabilities(c) for (share, c) in zip(cache.shares, cache.caches) if share > 0)

function condition_gaussian!(cache::GaussianSuperpositionSamplingCache, n::Integer)
    for (k, c) in enumerate(cache.caches)
        cache.shares[k] > 0 || continue # a state without weight stays without weight, and cannot be conditioned
        cache.shares[k] *= gaussian_conditional_probabilities(c)[n+1]
        cache.shares[k] > 0 && condition_gaussian!(c, n)
    end
    cache.shares ./= sum(cache.shares)
    return cache
end

"""
    GaussianSuperpositionAmplitudeCache

Amplitudes of a `GaussianSuperposition` for the configurations close to one sample (the flipped configurations of a
local energy): one `trial_amplitude_cache` per state, and the factor of every state (see `amplitude_weights`).
"""
struct GaussianSuperpositionAmplitudeCache
    caches::Vector{GaussianAmplitudeCache}
    weights::Vector{ComplexF64}
end

trial_amplitude_cache(state::GaussianSuperposition, sample) = GaussianSuperpositionAmplitudeCache(
    [trial_amplitude_cache(GS, sample) for GS in state.states],
    amplitude_weights(state),
)

get_amplitude(cache::GaussianSuperpositionAmplitudeCache, occ_string::Vector{Int}) =
    sum(w * get_amplitude(c, occ_string) for (w, c) in zip(cache.weights, cache.caches))

"""
    log_gradient(state::GaussianSuperposition, S)

The log-derivatives of the amplitude of the sum. For the parameters `ηₖ` of the state `k` with the weight `wₖ`
```
    ∂ ln Φ / ∂ηₖ = (wₖ Gₖ / Φ) ∂ ln Gₖ / ∂ηₖ.
```
The order is that of `Parameters`. For complex parameters come first the derivatives with respect to the real parts of the
parameters of all states, then those with respect to their imaginary parts.

A state `k` with `Gₖ(S) = 0` is left out, although its amplitude can change in first order there. So a parameter at a
symmetric point, where a symmetry makes amplitudes of its state zero, does not get its full derivative. Example: a pairing
that starts at exactly zero gets none at all and stays zero. Start it at a small value instead.

A configuration on which the states cancel exactly gets zeros instead of NaN. This drops the change of the amplitude there as
well, which need not be zero.
"""
function log_gradient(state::GaussianSuperposition, S::AbstractArray{<:Integer})
    weighted_amplitudes = [w * get_amplitude(GS, collect(vec(S))) for (w, GS) in zip(amplitude_weights(state), state.states)]
    total = sum(weighted_amplitudes)
    iszero(total) && return zeros(ComplexF64, nr_log_derivatives(state))
    blocks = map(state.states, weighted_amplitudes) do GS, weighted_amplitude
        # The log-derivative of a state is singular where its amplitude is zero, so such a state is left out. This drops
        # the change ∂Gₖ(S) / Φ(S), which need not be zero (see the docstring). A share below sqrt(eps) of |Φ(S)| counts
        # as zero: it can be a rounded zero, and the log-derivative of the state is then dominated by rounding errors.
        gradient = abs(weighted_amplitude) <= sqrt(eps()) * abs(total) ? zeros(ComplexF64, nr_log_derivatives(GS)) :
            weighted_amplitude / total .* log_gradient(GS, S)
        return reshape(gradient, length(GS.η), :) # one column for the real parts, one for the imaginary parts
    end
    return vec(reduce(vcat, blocks))
end

# Occupations of the modes of a Gaussian state, drawn from the square of the amplitudes, and the log of their probability.
# The sites are drawn one after the other in `order`.
function sample_occupations(GS::GaussianState; order=1:GS.N)
    cache = GaussianSchurSamplingCache(GS; order)
    occupations = zeros(Int, GS.N)
    logpc = 0.0
    for site in order
        p = gaussian_conditional_probabilities(cache)
        k = sample_p(p; normalize=true)
        condition_gaussian!(cache, k - 1)
        occupations[site] = k - 1
        logpc += log(p[k])
    end
    return occupations, logpc
end
