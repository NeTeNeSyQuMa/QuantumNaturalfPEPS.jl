###### Multiple threads
function generate_Oks_and_Eks_threaded(peps::AbstractPEPS, ham_op::TensorOperatorSum; trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])), 
                                       timer=TimerOutput(),
                                       double_layer_update=update_double_layer_envs!,
                                       kwargs...)
    function Oks_and_Eks_(Θ::Vector{T}, sample_nr::Integer; reset_double_layer=true, kwargs2...) where T
        # write!(peps, Θ; reset_double_layer)
        write!(peps, Θ[1:(length(Θ)-length(Parameters(trial_state)))]; reset_double_layer)
        write!(trial_state, Θ[(length(Θ)-length(Parameters(trial_state))+1):end])
        if reset_double_layer
            @timeit timer "double_layer_envs" double_layer_update(peps) # update the double layer environments once for the peps
        end
        prepare_sampling!(trial_state, peps) # once per call: the trial state builds its proposal for the new parameters
        return Oks_and_Eks_threaded(peps, ham_op, sample_nr; trial_state=trial_state, timer, kwargs..., kwargs2...)
    end
    function Oks_and_Eks_(peps_::Parameters{<:AbstractPEPS}, sample_nr::Integer; reset_double_layer=false, kwargs2...)
        peps_ = peps_.obj
        if getfield(peps_, :double_layer_envs) === nothing
            @timeit timer "double_layer_envs" double_layer_update(peps_)
        end
        

        prepare_sampling!(trial_state, peps_) # once per call: the trial state builds its proposal for the new parameters
        return Oks_and_Eks_threaded(peps_, ham_op, sample_nr; trial_state = trial_state, timer, kwargs..., kwargs2...)
    end
    return Oks_and_Eks_
end

function Oks_and_Eks_threaded(peps, ham_op, sample_nr; trial_state =IdentityState(dim(siteinds(peps)[1])), Oks=nothing, importance_weights=true,
                              timer=TimerOutput(), nr_threads=Threads.nthreads(), seed=nothing,
                              return_Oks=true,
                              kwargs...)
    
    
    if seed !== nothing
        Random.seed!(seed)
    end

    nr_parameters = length(peps)
    k = ceil(Int, sample_nr / nr_threads)
    
    eltype_ = eltype(peps)

    if Oks === nothing
        Oks = Array{eltype_, 3}(undef, nr_parameters + nr_log_derivatives(trial_state), k, nr_threads)
    elseif Oks isa AbstractArray
        if ndims(Oks) == 2
            Oks = reshape(Oks, nr_parameters + nr_log_derivatives(trial_state), k, nr_threads)
        end
    else
        error("Oks must be either nothing or a Array")
    end
    
    seed = rand(UInt)
    Oks = reshape(Oks, size(Oks, 1), :)
    Eks, logψs, samples, logpcs, contract_dims = sample_rows!(Oks, peps, ham_op, foreach_thread, nr_threads; trial_state=trial_state, seed, kwargs...)
    
    if importance_weights
        weights = compute_importance_weights(logψs, logpcs)
    else
        weights = ones(length(logpcs))
    end
    
    # data = Dict{Symbol, Any}(:Eks => Eks, :logψs => logψs, :samples => samples, :weights => weights, :contract_dims => contract_dims)
    data = Dict{Symbol, Any}(:Eks => Eks, :logψs => logψs, :logpcs => logpcs, :samples => samples, :weights => weights, :contract_dims => contract_dims)


    if return_Oks
        data[:Oks] = transpose(Oks)
    end
    return data
end

###### Trial-state-only variant: optimizes the trial state without a PEPS
function generate_Oks_and_Eks_threaded(H_BdG_exact::Hermitian, H_BdG_func::Function, N::Int;
                                       trial_state_type::Type{<:AbstractTrialState}=GaussianState,
                                       parity_sector::Int=0, target_state::Int=0,
                                       timer=TimerOutput(), kwargs...)
    if trial_state_type == GaussianState
        function Oks_and_Eks_(η::Vector{T}, sample_nr::Integer; kwargs2...) where T
            # create the trial state from η
            GS = GaussianState(H_BdG_func, N; η=η, parity_sector=parity_sector, target_state=target_state)
            return @timeit timer "Oks_and_Eks" Oks_and_Eks_threaded(GS, H_BdG_exact, sample_nr; timer, kwargs..., kwargs2...)
        end
        return Oks_and_Eks_
    end

    # add more trial states here
    error("Trial state type $(trial_state_type) not implemented for trial-state-only optimization.")
end

function Oks_and_Eks_threaded(GS::GaussianState, H_BdG_exact::Hermitian, sample_nr::Integer;
                              Oks=nothing, importance_weights=true,
                              timer=TimerOutput(), nr_threads=Threads.nthreads(), seed=nothing,
                              return_Oks=true,
                              kwargs...)
    if seed !== nothing
        Random.seed!(seed)
    end

    nr_parameters = nr_log_derivatives(GS)
    k = ceil(Int, sample_nr / nr_threads)

    # read-only caches shared by all threads
    SlaterConnections = @timeit timer "SlaterConnections" get_Slater_Ek_terms(H_BdG_exact)

    if Oks === nothing
        Oks = Array{eltype_Oks(GS), 3}(undef, nr_parameters, k, nr_threads)
    elseif Oks isa AbstractArray
        if ndims(Oks) == 2
            Oks = reshape(Oks, nr_parameters, k, nr_threads)
        end
    else
        error("Oks must be either nothing or a Array")
    end

    seed = rand(UInt)
    Oks = reshape(Oks, size(Oks, 1), :)
    Eks, logψs, samples, logpcs, contract_dims = sample_rows!(Oks, GS, H_BdG_exact, foreach_thread, nr_threads; SlaterConnections, seed, kwargs...)

    if importance_weights
        weights = compute_importance_weights(logψs, logpcs)
    else
        weights = ones(length(logpcs))
    end

    # data = Dict{Symbol, Any}(:Eks => Eks, :logψs => logψs, :samples => samples, :weights => weights, :contract_dims => contract_dims)
    data = Dict{Symbol, Any}(:Eks => Eks, :logψs => logψs, :logpcs => logpcs, :samples => samples, :weights => weights, :contract_dims => contract_dims)


    if return_Oks
        data[:Oks] = transpose(Oks)
    end
    return data
end
