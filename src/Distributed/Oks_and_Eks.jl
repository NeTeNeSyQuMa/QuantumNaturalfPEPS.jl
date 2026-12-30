function compute_importance_weights(logψs, logpcs)
    log_ratios =  2 .* real.(logψs) .- logpcs
    logZ = logsumexp(log_ratios) - log(length(logpcs))

    return exp.(log_ratios .- logZ)
end

# Runs f(1), ..., f(n) on the Julia threads, with one BLAS thread, because the Julia threads already use the cores.
# Afterwards BLAS gets its old number of threads back. With one Julia thread BLAS keeps its threads.
function foreach_thread(f, n)
    blas_threads = BLAS.get_num_threads()
    Threads.nthreads() > 1 && BLAS.set_num_threads(1)
    try
        Threads.@threads for i in 1:n
            f(i)
        end
    finally
        BLAS.set_num_threads(blas_threads)
    end
end

function generate_Oks_and_Eks(peps::AbstractPEPS, ham::OpSum; kwargs...)
    hilbert = siteinds(peps)
    ham_op = TensorOperatorSum(ham, hilbert)
    return generate_Oks_and_Eks(peps, ham_op; kwargs...)
end

function generate_Oks_and_Eks(peps::AbstractPEPS, ham_op::TensorOperatorSum;
                              trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])),
                              threaded=false, multiproc=false, shared_array=true, async_double_layers=false, verbose=false,
                              fix_trial_state=false, fix_peps=false, kwargs...)
    fix_peps && fix_trial_state && throw(ArgumentError(
        "fix_peps=true and fix_trial_state=true leaves nothing to optimize",
    ))

    if fix_trial_state
        # freeze the trial state: Θ then only contains the PEPS parameters and only those are updated
        trial_state = FrozenTrialState(trial_state)
    end

    if fix_peps
        # freeze the PEPS: with an all-zero mask it still contributes its amplitudes but exposes no
        # variational parameters (length(peps) == 0, write! and get_Ok skip every tensor), so Θ then
        # only contains the trial-state parameters. Work on a copy so the caller's PEPS keeps its mask.
        peps = deepcopy(peps)
        peps.mask = zeros(size(peps.mask))
    end

    # states that do not fit together are refused here, before a background task is started
    nr_trial_parameters = length(Parameters(trial_state))
    nr_nonholomorphic = nr_log_derivatives(trial_state) - nr_trial_parameters
    nr_nonholomorphic > 0 && !(eltype(peps) <: Complex) && throw(ArgumentError("a trial state with complex parameters needs a complex PEPS, got a PEPS of $(eltype(peps))"))

    local double_layer_update, stop_thread
    if async_double_layers
        double_layer_update, stop_thread = generate_async_double_layer_envs(peps; verbose)
    else
        double_layer_update = update_double_layer_envs!
    end

    local Oks_and_Eks_func
    
    if multiproc
        if shared_array
            Oks_and_Eks_func = generate_Oks_and_Eks_multiproc_sharedarrays(peps, ham_op; trial_state=trial_state, threaded, double_layer_update, kwargs...)
        else
            Oks_and_Eks_func = generate_Oks_and_Eks_multiproc(peps, ham_op; trial_state=trial_state, threaded, double_layer_update, kwargs...)
        end
    elseif threaded
        Oks_and_Eks_func = generate_Oks_and_Eks_threaded(peps, ham_op; trial_state=trial_state, double_layer_update, kwargs...)
    else
        Oks_and_Eks_func = generate_Oks_and_Eks_singlethread(peps, ham_op; trial_state=trial_state, double_layer_update, kwargs...)
    end

    # What QuantumNaturalGradient has to know about the trial state besides the samples. AdaptiveEuler reads the first two.
    extra_entries = Dict{Symbol,Any}()
    if nr_trial_parameters > 0
        extra_entries[:nr_trial_parameters] = nr_trial_parameters
        extra_entries[:step_is_allowed] = Δθ -> step_is_allowed(trial_state, Δθ[end-nr_trial_parameters+1:end])
    end
    if nr_nonholomorphic > 0
        # Complex hoppings: the trial state returns the derivatives with respect to their real and to their imaginary
        # parts. The entry :nr_nonholomorphic tells QuantumNaturalGradient so, which then solves for real parameters.
        extra_entries[:nr_nonholomorphic] = nr_nonholomorphic
    end
    if !isempty(extra_entries)
        driver = Oks_and_Eks_func
        Oks_and_Eks_func = (Θ, sample_nr; kwargs...) -> merge(driver(Θ, sample_nr; kwargs...), extra_entries)
    end

    if async_double_layers
        return Oks_and_Eks_func, stop_thread
    end

    return Oks_and_Eks_func
end

# Trial-state-only optimization (no PEPS): same dispatcher interface as the joint PEPS version,
# routing to the singlethread/threaded/multiproc/sharedarray Slater variants.
# For the same step `Euler` needs twice the lr of before 2026-12-22: the log-derivatives were half of the true ones.
function generate_Oks_and_Eks(H_BdG_exact::Hermitian, H_BdG_func::Function, N::Int;
                            trial_state_type::Type{<:AbstractTrialState}=GaussianState,
                            threaded=false, multiproc=false, shared_array=true,
                            kwargs...)
    local driver
    if multiproc
        if shared_array
            driver = generate_Oks_and_Eks_multiproc_sharedarrays(H_BdG_exact, H_BdG_func, N; trial_state_type, kwargs...)
        else
            driver = generate_Oks_and_Eks_multiproc(H_BdG_exact, H_BdG_func, N; trial_state_type, kwargs...)
        end
    elseif threaded
        driver = generate_Oks_and_Eks_threaded(H_BdG_exact, H_BdG_func, N; trial_state_type, kwargs...)
    else
        driver = generate_Oks_and_Eks_singlethread(H_BdG_exact, H_BdG_func, N; trial_state_type, kwargs...)
    end

    # What QuantumNaturalGradient has to know (see its `real_problem`): complex parameters have two log-derivatives each, as next
    # to a PEPS, and real parameters with complex log-derivatives need a real step.
    return function (η, sample_nr; kwargs2...)
        result = driver(η, sample_nr; kwargs2...)
        eltype(η) <: Real || return merge(result, Dict(:nr_nonholomorphic => length(η)))
        return eltype(get(result, :Oks, Float64[])) <: Real ? result : merge(result, Dict(:real_parameters => true))
    end
end


###### Single threaded
# this function returns a Ok_and_Eks function wich can be used to optimise via QNG.evolve
function generate_Oks_and_Eks_singlethread(peps::AbstractPEPS, ham_op::TensorOperatorSum;
                                           trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])),
                                           timer=TimerOutput(), double_layer_update=update_double_layer_envs!,
                                           kwargs...)
    function Oks_and_Eks_(Θ::Vector{T}, sample_nr::Integer; kwargs2...) where T
        write!(peps, Θ[1:(length(Θ)-length(Parameters(trial_state)))])
        write!(trial_state, Θ[(length(Θ)-length(Parameters(trial_state))+1):end])

        @timeit timer "double_layer_envs" double_layer_update(peps) # update the double layer environments once for the peps 
        
        prepare_sampling!(trial_state, peps) # once per call: the trial state builds its proposal for the new parameters
        return @timeit timer "Oks_and_Eks" Oks_and_Eks_singlethread(peps, ham_op, sample_nr; trial_state=trial_state, timer=timer, kwargs..., kwargs2...)
    end

    function Oks_and_Eks_(peps_::Parameters{<:AbstractPEPS}, sample_nr::Integer; kwargs2...)
        peps_ = peps_.obj
        if getfield(peps_, :double_layer_envs) === nothing
            @timeit timer "double_layer_envs" double_layer_update(peps_)
        end

        prepare_sampling!(trial_state, peps_) # once per call: the trial state builds its proposal for the new parameters
        return @timeit timer "Oks_and_Eks" Oks_and_Eks_singlethread(peps_, ham_op, sample_nr; trial_state=trial_state, timer=timer, kwargs..., kwargs2...)
    end

    return Oks_and_Eks_
end

# this function returns a Ok_and_Eks function for the trial_state only wich can be used to optimise via QNG.evolve
function generate_Oks_and_Eks_singlethread(H_BdG_exact::Hermitian, H_BdG_func::Function, N::Int;
                                           trial_state_type::Type{<:AbstractTrialState}=GaussianState,
                                           parity_sector::Int=0, target_state::Int=0,
                                           timer=TimerOutput(), kwargs...)
    @assert parity_sector == 0 || parity_sector == 1 "Parity sector must be either 0 (even) or 1 (odd)"

    if trial_state_type == GaussianState
        function Oks_and_Eks_(η::Vector{T}, sample_nr::Integer; kwargs2...) where T
            # create the trial state from η
            GS = GaussianState(H_BdG_func, N; η=η, parity_sector=parity_sector, target_state=target_state)
            return @timeit timer "Oks_and_Eks" Oks_and_Eks_singlethread_Slater(GS, H_BdG_exact, sample_nr; timer=timer, kwargs..., kwargs2...)
        end
        return Oks_and_Eks_
    end

    # add more trial states here
    error("Trial state type $(trial_state_type) not implemented for trial-state-only optimization.")
end

# Draws one sample for every column of `Oks` and writes its log-derivatives there. Samples with the same configuration are
# evaluated once: the first one is, the others get a copy of its values. The columns are shared out equally among `n_tasks` tasks,
# which `loop` runs (`foreach_thread`, or `foreach_serial` for one task). With a `seed` the task i starts with the random seed `seed + i`.
function sample_rows!(Oks, state, ham, loop, n_tasks; seed=nothing, kwargs...)
    state isa AbstractPEPS && (state = ProjectedPEPS(state)) # computes the projected tensors once for all samples
    n = size(Oks, 2)
    eltype_ = eltype(state)
    samples, drawn = Vector{Matrix{Int}}(undef, n), Vector{Matrix{Int}}(undef, n) # S and the S₀ it comes from
    Eks = Vector{eltype_}(undef, n)
    logψs = Vector{Complex{real(eltype_)}}(undef, n)
    logpcs = Vector{real(eltype_)}(undef, n)
    contract_dims = Vector{Int}(undef, n)
    logpc_of = Vector{Any}(undef, n)
    first_column = Dict{Matrix{Int},Int}() # configuration => the column where it is evaluated
    first_column_lock = ReentrantLock()
    shared_rows = SharedRows()
    columns(i) = (i-1)*(n÷n_tasks)+1:i*(n÷n_tasks)

    loop(n_tasks) do i
        seed === nothing || Random.seed!(seed + i)
        for j in columns(i)
            S, S0, logpcs[j], env_top = draw_configuration(state, ham; shared_rows, kwargs...)
            samples[j], drawn[j] = S, S0
            lock(() -> get!(first_column, S, j), first_column_lock) == j || continue
            _, E, logψs[j], contract_dims[j], logpc_of[j] = evaluate_configuration(state, ham, S, S0, env_top; Ok=view(Oks, :, j), kwargs...)
            if eltype_ <: Real && abs(imag(E)) > 10^-6
                @warn "Large imaginary part detected"
            end
            Eks[j] = eltype_ <: Real ? real(E) : E
        end
    end
    loop(n_tasks) do i
        for j in columns(i)
            s = first_column[samples[j]]
            logpcs[j] = logpc_of[s](drawn[j], logpcs[j])
            s == j && continue
            Eks[j], logψs[j], contract_dims[j] = Eks[s], logψs[s], contract_dims[s]
            Oks[:, j] .= view(Oks, :, s)
        end
    end
    return Eks, logψs, samples, logpcs, contract_dims
end
foreach_serial(f, n) = foreach(f, 1:n)

# The number type of the log-derivatives of a sample. Those of a Gaussian state are real if its parameters and its Hamiltonian
# are real for all values of the parameters: H(η) and the derivatives, which do not depend on η.
eltype_Oks(state) = eltype(state)
function eltype_Oks(GS::GaussianState)
    is_real = eltype(GS.η) <: Real && all(isreal(value) for dH in GS.loggrad_cache.hamiltonian_derivatives for (_, _, value) in dH) &&
        isreal(GS.H_BdG_func(GS.η, GS.N))
    return is_real ? Float64 : ComplexF64
end

# The central function is Oks and Eks
function Oks_and_Eks_singlethread(peps::AbstractPEPS, ham_op::TensorOperatorSum, sample_nr::Integer; trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])), timer=TimerOutput(), kwargs...)
    eltype_ = eltype(peps)
    
    Oks = Matrix{eltype_}(undef, length(peps)+nr_log_derivatives(trial_state), sample_nr)
    Eks, logψs, samples, logpc, contract_dims = sample_rows!(Oks, peps, ham_op, foreach_serial, 1; trial_state=trial_state, timer, kwargs...)
    
    #return Ok, E_loc, logψ, samples, compute_importance_weights(logψ, logpc)
    Dict(:Oks => transpose(Oks), :Eks => Eks, :logψs => logψs, :samples => samples, :weights => compute_importance_weights(logψs, logpc), :contract_dims => contract_dims)
    # returns Gradient, local Energy, log(<ψ|S>), samples S, p
end

#= 
    Add more trial states here
=#

# The central function is Oks and Eks
function Oks_and_Eks_singlethread_Slater(GS::GaussianState, H_BdG_exact::Hermitian, sample_nr::Integer; timer=TimerOutput(), kwargs...)
    SlaterConnections = @timeit timer "SlaterConnections" get_Slater_Ek_terms(H_BdG_exact)
    
    Oks = Matrix{eltype_Oks(GS)}(undef, nr_log_derivatives(GS), sample_nr)
    Eks, logψs, samples, logpc, contract_dims = sample_rows!(Oks, GS, H_BdG_exact, foreach_serial, 1; timer, SlaterConnections, kwargs...)
    
    #return Ok, E_loc, logψ, samples, compute_importance_weights(logψ, logpc)
    Dict(:Oks => transpose(Oks), :Eks => Eks, :logψs => logψs, :samples => samples, :weights => compute_importance_weights(logψs, logpc), :contract_dims => contract_dims)
    # returns Gradient, local Energy, log(<ψ|S>), samples S, p
end

include("double_layer_async.jl")
include("Oks_and_Eks_threaded.jl")
include("Oks_and_Eks_multiproc.jl")
include("Oks_and_Eks_sharedarray.jl")
