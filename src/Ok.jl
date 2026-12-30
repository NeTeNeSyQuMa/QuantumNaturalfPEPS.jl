function get_Ok(peps::AbstractPEPS, env_top::Vector{Environment}, env_down::Vector{Environment}, logψ::Number, h_envs_r, h_envs_l, i::Int, j::Int,
                arrays=get_arrays(peps, env_top, env_down))
    Lx, Ly = size(peps)
    right = j == Ly ? ones(eltype(peps), 1, 1) : h_envs_r[i, j]
    left = j == 1 ? ones(eltype(peps), 1, 1) : h_envs_l[i, j-1]
    f = (i == 1 ? 0 : env_top[i-1].f) + (i == Lx ? 0 : env_down[end-i+1].f)
    g = exp(f - logψ)
    # if the tensor is real, we only want the real part of the gradient
    ok_array = contract_around(arrays.above[i][j], arrays.below[i][j], right, left) .* (eltype(peps) <: Real ? real(g) : g)
    return itensor(ok_array, reduce(vcat, arrays.legs[i, j][[1, 3, 2, 4]])) # up, right, left, down
end

# Everything around one tensor of the PEPS: boundaries above and below it, environments right and left. The result has the legs (up and right, left and down).
function contract_around(above, below, right, left)
    # First the right with the top environment and the left with the bottom one, then both halves. With bond dimension χ of the
    # environments this costs χ^3 D^2 + χ^2 D^4, one tensor after the other costs χ^3 D^3 + χ^2 D^4.
    right_top = reshape(above, :, size(above, 3)) * reshape(right, size(above, 3), :)
    left_bottom = reshape(left, :, size(below, 1)) * reshape(below, size(below, 1), :)
    # both with the legs (left bond above, two legs of the tensor, right bond below)
    right_top, left_bottom = reshape.((right_top, left_bottom), size(above, 1), :, size(below, 3))
    around = zeros(eltype(right_top), size(right_top, 2), size(left_bottom, 2)) # not eltype(above): the tensors can have different number types
    for k in axes(right_top, 3)
        @views mul!(around, transpose(right_top[:, :, k]), left_bottom[:, :, k], true, true)
    end
    return around
end


# calculates the gradient: d(<ψ|S>)/d(Θ) / <ψ|S>
function get_Ok(peps::AbstractPEPS, env_top::Vector{Environment}, env_down::Vector{Environment}, S::Matrix{Int64}, logψ::Number;
                trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])), h_envs_r=nothing, h_envs_l=nothing, Ok=nothing, mask=peps.mask,
                arrays=get_arrays(peps, env_top, env_down))
    if Ok === nothing
        Ok = Vector{eltype(peps)}(undef, length(peps) + nr_log_derivatives(trial_state))
    end
    length(Ok) == length(peps) + nr_log_derivatives(trial_state) || throw(DimensionMismatch("Ok has $(length(Ok)) entries"))
    if h_envs_r === nothing || h_envs_l === nothing
        h_envs_r, h_envs_l = get_all_horizontal_envs(peps, env_top, env_down, S; arrays) # computes the horizontal environments of the already sampled peps
    end

    pos = 1
    shift = 0
    
    for j in 1:size(peps, 2), i in 1:size(peps, 1) # use column major ordering of PEPS here
        if mask[i,j] != 0
            ok_tensor = get_Ok(peps, env_top, env_down, logψ, h_envs_r, h_envs_l, i, j, arrays)
            # lastly we reshape the tensor to a vector to obtain the gradient
            shift = prod(dim.(inds(ok_tensor)))
            loc_dim = dim(siteind(peps, i,j))
            
            # loop through every possible sample
            for spin in 0:loc_dim-1
                # if we get to the actually sampled value write the tensor in the gradient, else fill with zeros
                if S[i,j] == spin
                    # Write in Gradient
                    x = @view Ok[pos+spin:loc_dim:pos+loc_dim*shift-1]
                    permute_reshape_and_copy!(x, ok_tensor, linkinds(peps, i, j))
                else
                    # Fill with zeros instead
                    Ok[pos+spin:loc_dim:pos+loc_dim*shift-1] .= 0
                end
            end
            pos = pos + loc_dim * shift
        end
    end

    # gradient part of the trial state
    Ok = get_Ok(trial_state, S, Ok)

    return Ok
end

#= 
    Here Ok funcitons for trial states
=#
function get_Ok(trial_state::IdentityState, S::Matrix{Int64}, Ok)
    return Ok # identity state has no variational parameters, so return the Ok object unchanged
end

get_Ok(::FrozenTrialState, ::Matrix{Int64}, Ok) = Ok

"""
    get_Ok(state::Union{GaussianState,GaussianSuperposition,GutzwillerProjectedState}, S::Matrix{Int64}, Ok)

Writes the log-derivatives `∂ log(amplitude) / ∂ηᵢ` of the sample `S` with respect to the parameters of the state into the
last entries of `Ok` (see [`log_gradient`](@ref)) and returns `Ok`.

A real `Ok` (a real PEPS, or a Gaussian state alone with a real Hamiltonian) takes the real parts. This needs log-derivatives
that are real up to rounding (`REAL_GRADIENT_TOLERANCE`); otherwise an error says what to do. A Gutzwiller projected state
with a real Hamiltonian in the particle-hole picture (`ParticleHoleParent{Float64}`) is not tested: if a parameter has an
imaginary derivative of the Hamiltonian there (a parameter on an imaginary hopping that stands at exactly zero), its
log-derivative is lost. Complex parameters are always tested.
"""
function get_Ok(state::Union{GaussianState,GaussianSuperposition,GutzwillerProjectedState}, S::Matrix{Int64}, Ok)
    gradient = log_gradient(state, S)
    is_real_state = state isa GutzwillerProjectedState && state.parent isa ParticleHoleParent{Float64} && eltype(state.η) <: Real
    if eltype(Ok) <: Real && !is_real_state
        # The log-derivatives are computed with complex numbers, so they are real up to rounding at best. Imaginary parts
        # that are exactly zero pass in any case.
        largest_imaginary = _largest_entry(imag.(gradient))
        tolerance = REAL_GRADIENT_TOLERANCE * max(1.0, _largest_entry(gradient))
        largest_imaginary == 0 || largest_imaginary <= tolerance || throw(ArgumentError(
            "the log-derivatives of the state are complex (largest imaginary part $largest_imaginary): they do not fit " *
            "into a real gradient. A complex PEPS is needed, and then complex parameters (η=complex(η), with a builder of the " *
            "form K + K')",
        ))
    end
    Ok[end-length(gradient)+1:end] .= eltype(Ok) <: Real ? real.(gradient) : gradient
    return Ok
end

function numerical_Ok_exact(peps::AbstractPEPS, S::Matrix{Int64}, direction; dt=0.001)
    p2 = deepcopy(peps)
    θ = vec(peps)
    f = 0
    for i in [-1/2, 1/2]
        write!(p2, θ .+ i .* dt .* direction)
        x = get_projected(p2, S)
        logψ = log(contract_peps_exact(x)+0im)
        f += sign(i) * logψ
    end
    return f / dt
end


function numerical_Ok(peps::AbstractPEPS, S::Matrix{Int64}, direction; dt=0.001)
    p2 = deepcopy(peps)
    θ = vec(peps)
    f = 0
    for i in [-1/2, 1/2]
        write!(p2, θ .+ i .* dt .* direction)
        x = get_projected(p2, S)
        logψ, = QuantumNaturalfPEPS.get_logψ_and_envs(p2, S);
        f += sign(i) * logψ
    end
    return f / dt
end
