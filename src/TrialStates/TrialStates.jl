abstract type AbstractTrialState end

# Defaults to Bool for IdentityState so it is neutral under `promote_type` (i.e. a real-amplitude trial state never widens the PEPS eltype).
Base.eltype(::AbstractTrialState) = Bool

# Default Trial state is just the identity, which does not change the PEPS optimization
struct IdentityState <: AbstractTrialState
    phys_dim::Int
end
write!(Id::IdentityState, x) = nothing # writing to the identity state does nothing

#= 
    The IdentityState should leave the optimization unchanged so its just a pure PEPS optimization without trial state
=#
function get_prob(Id::IdentityState, occ_dict::Dict{Int, Int})
    return 1
end
function get_amplitude(Id::IdentityState, occ_string::Vector{Int})
    return 1
end

# identity state has no variational parameters
Parameters(Id::IdentityState) = []

"""
    FrozenTrialState

Wraps a trial state so that it still contributes its amplitudes/probabilities to the joint
wavefunction, but exposes no variational parameters. The variational parameter vector Θ then
only contains the PEPS parameters and the trial state stays fixed during optimization.
Used via the `fix_trial_state=true` keyword of `generate_Oks_and_Eks`.
"""
struct FrozenTrialState{T<:AbstractTrialState} <: AbstractTrialState
    state::T
end

write!(::FrozenTrialState, _) = nothing
get_prob(state::FrozenTrialState, args...) = get_prob(state.state, args...)
get_amplitude(state::FrozenTrialState, args...) = get_amplitude(state.state, args...)
Parameters(::FrozenTrialState) = []
Base.eltype(state::FrozenTrialState) = eltype(state.state)

# The number of log-derivatives that `get_Ok` writes for the trial state: one per real parameter. A complex parameter has two,
# because the amplitude depends on it and on its complex conjugate: first come the derivatives with respect to the real parts
# of all parameters, then those with respect to their imaginary parts.
nr_log_derivatives(state::AbstractTrialState) = (eltype(Parameters(state)) <: Real ? 1 : 2) * length(Parameters(state))

# The largest imaginary part that `parameters_like` ignores when real parameters are handed in as complex numbers,
# relative to the norm of the parameters.
const REAL_PARAMETER_TOLERANCE = 1e-12

# The new parameters `η` of a trial state as numbers of the same kind as its present ones, `old`. The optimizer hands in
# complex numbers next to a complex PEPS. A state with real parameters keeps real ones and refuses an imaginary part.
function parameters_like(old::AbstractVector{<:Number}, η::AbstractVector{<:Number})
    length(η) == length(old) || throw(DimensionMismatch("the state has $(length(old)) parameters, got $(length(η))"))
    all(isfinite, η) || throw(ArgumentError("the parameters of the trial state are not finite"))
    eltype(old) <: Real || return ComplexF64.(η)
    tolerance = REAL_PARAMETER_TOLERANCE * max(1.0, norm(η))
    maximum(abs, imag.(η); init=0.0) <= tolerance || throw(ArgumentError(
        "real parameters received an imaginary part. Next to a complex PEPS the parameters must be complex: build " *
        "the Gaussian state with η=complex(η)",
    ))
    return Float64.(real.(η))
end

# `false` if the change `δη` of the parameters could make the trial state jump to another one. The integrator
# AdaptiveEuler of QuantumNaturalGradient asks this before it takes a step. Only the GutzwillerProjectedState has such a
# check. A GaussianState jumps in the same way if a filled and an empty level cross, but its steps are always allowed.
step_is_allowed(::AbstractTrialState, δη) = true

# Evaluates the trial-state amplitudes of configurations close to `sample` (the flipped configurations of a
# local energy) with `get_amplitude`. States without a dedicated cache return themselves.
trial_amplitude_cache(state::AbstractTrialState, sample) = state
trial_amplitude_cache(state::FrozenTrialState, sample) = trial_amplitude_cache(state.state, sample)

include("GaussianState.jl")
include("GaussianSuperposition.jl")
include("GutzwillerProjectedState.jl")
