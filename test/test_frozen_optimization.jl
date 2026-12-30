using Test
using ITensors
using QuantumNaturalGradient
using QuantumNaturalfPEPS
using Random

import ITensorMPS: siteinds

isdefined(@__MODULE__, :ExactReference) || include(joinpath(@__DIR__, "peps-tests", "helpers", "exact_reference.jl"))
using .ExactReference

#= 
    This test file checks if the frozen optimization works correctly.
    It tests if the gradient matrix only contains the parameters that are not frozen, for a Gaussian state and for a GWGS.

=#

@testset "Frozen PEPS/trial-state optimization" begin
    Lx = Ly = 2
    N = Lx * Ly
    sites = ITensors.siteinds("Fermion", Lx, Ly)

    function constant_tensor(::Type{T}, incoming, outgoing) where {T<:Number}
        indices = (incoming..., outgoing...)
        return ITensor(ones(T, ITensors.dim.(indices)), indices...)
    end

    peps = PEPS(sites; bond_dim=1, tensor_init=constant_tensor)
    original_mask = copy(peps.mask)
    ham = QuantumNaturalfPEPS.hamiltonian_hubbard(0.0, 1.0, Lx, Ly)

    η = zeros(QuantumNaturalfPEPS.get_max_num_MF_params_NN(Lx, Ly))
    η[1:N] .= [-2.0, 2.0, 2.0, -2.0]
    trial_state = QuantumNaturalfPEPS.GaussianState(
        QuantumNaturalfPEPS.build_general_H_BdG_2D_NN,
        N;
        η,
    )

    peps_parameters = vec(QuantumNaturalGradient.Parameters(peps).obj)

    fixed_trial = QuantumNaturalfPEPS.generate_Oks_and_Eks(
        peps,
        ham;
        trial_state,
        fix_trial_state=true,
    )
    fixed_trial_batch = fixed_trial(peps_parameters, 2) # (θ, n_samples)
    @test size(fixed_trial_batch[:Oks]) == (2, length(peps_parameters))

    fixed_peps = QuantumNaturalfPEPS.generate_Oks_and_Eks(
        peps,
        ham;
        trial_state,
        fix_peps=true,
    )
    fixed_peps_batch = fixed_peps(copy(η), 2)
    @test size(fixed_peps_batch[:Oks]) == (2, length(η))
    @test peps.mask == original_mask

    @test_throws ArgumentError QuantumNaturalfPEPS.generate_Oks_and_Eks(
        peps,
        ham;
        trial_state,
        fix_peps=true,
        fix_trial_state=true,
    )
end

#=
    The frozen part still belongs to the state: samples, energies, weights and the free gradients are compared with the exact
    values. The parameters given to the driver differ from those of the PEPS and of the GWGS, so writing them is tested too.
=#
@testset "Frozen PEPS/trial state, exact values ($name, $type)" for (name, threaded) in (("single thread", false), ("threaded", true)), type in (Float64, ComplexF64)
    Random.seed!(1234)
    peps = get_peps(; type)
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(QuantumNaturalfPEPS.hamiltonain_J1J2(1.0, 0.5, Lx, Ly), siteinds(peps))
    new_peps_parameters, new_hoppings = reverse(vec(peps)), 1.1 .* get_hoppings() .+ 0.05

    trial_state = get_gwgs()
    batch = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, ham_op; trial_state, fix_trial_state=true, threaded)(copy(new_peps_parameters), 8)
    @test vec(peps) == new_peps_parameters
    @test trial_state.η == get_hoppings()
    check_field(trial_state, peps)
    check_samples(batch, peps, trial_state, ham_op)
    check_gradients(batch, peps, trial_state; state_free=false)

    type == Float64 || continue # the hoppings are real, and a driver wants all parameters in the type of the PEPS
    batch = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, ham_op; trial_state, fix_peps=true, threaded)(copy(new_hoppings), 8)
    @test vec(peps) == new_peps_parameters
    @test trial_state.η == new_hoppings
    check_field(trial_state, peps)
    check_samples(batch, peps, trial_state, ham_op)
    check_gradients(batch, peps, trial_state; peps_free=false)
end
