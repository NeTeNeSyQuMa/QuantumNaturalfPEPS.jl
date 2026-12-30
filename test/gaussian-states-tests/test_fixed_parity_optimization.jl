using QuantumNaturalfPEPS
using QuantumNaturalGradient
using LinearAlgebra
using Random
using Test

#= 
    This test file checks if the fixed parity optimization of the fermionic Gaussian state works correctly.
    We test both the sampling optimization and the mf only optimization here.
    The Hamiltonian is a uniform chain with one hopping, one pairing and one chemical potential.
=#

Random.seed!(1234)

function _build_H_BdG_mat(η, N)
    t = η[1]
    Δ = η[2]
    μ = η[3]

    T = diagm(0 => fill(-μ, N), 1 => fill(-t, N-1), -1 => fill(-t, N-1))
    D = diagm(1 => fill(Δ, N-1), -1 => fill(-Δ, N-1))

    H = [T D; D' -transpose(T)]
    return Hermitian(H)
end

function build_history_callback()
    η_history = Vector{Vector{Float64}}()

    callback = function (; state, misc, niter)
        # @show state.θ
        push!(η_history, copy(Float64.(state.θ)))
        return true
    end

    return callback, η_history
end

# The exact energy of the Gaussian state with the parameters η for H = 1/2 Ψ† H_BdG Ψ + 1/2 Tr T, H_BdG = [T D; D† -Tᵀ] real,
# from its covariance matrix, without samples: Σ T_ij ⟨c†_i c_j⟩ + Σ D_ij Re ⟨c†_i c†_j⟩ with ⟨c†_i c†_j⟩ = -conj(⟨c_i c_j⟩).
function get_exact_energy(η, H_BdG, N, parity)
    C, F = QuantumNaturalfPEPS.get_correlators(QuantumNaturalfPEPS.GaussianState(_build_H_BdG_mat, N; η, parity_sector=parity).Γ)
    return real(sum(H_BdG[1:N, 1:N] .* C) - sum(H_BdG[1:N, N+1:2N] .* conj.(F)))
end

# The Hamiltonians are fixed and not random. If the pairing is weak and μ is large, the ground state is nearly one single
# configuration: all samples are then the same, the sampled variance is zero and `evolve` stops at once, far from the
# minimum. This happens for about one in ten random Hamiltonians.
# The start is 20 % away from η_exact in every parameter. `evolve` changes the vector it starts from, so it gets a copy.
function run_fixed_parity_test_sampling(N; tol=1e-10, Nsamples=100, lr=0.09, maxiter=1000)
    for η_exact in ([0.5, 0.5, 0.5], [1.0, 0.5, 0.7], [0.4, 0.8, 0.6])
        η0 = η_exact .* [1.2, 0.8, 1.2]
        H_BdG = _build_H_BdG_mat(η_exact, N)

        # the exact ground state energy, and the energy with one quasiparticle more: the lowest of the other parity
        eigenvalues = eigvals(H_BdG)
        E_exact = real(sum(eigenvalues[1:N]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)
        E_excited = E_exact + minimum(abs.(eigenvalues))
        E_sector = [get_exact_energy(η_exact, H_BdG, N, parity) for parity in (0, 1)]
        @test maximum(abs, sort(E_sector) .- [E_exact, E_excited]) < 1e-12
        parity_sector_GS = argmin(E_sector) - 1

        for parity in (0, 1)
            E_target = parity == parity_sector_GS ? E_exact : E_excited
            @test get_exact_energy(η0, H_BdG, N, parity) > E_target + 1e-6 # we do not start at the solution

            # Generate Operators for QNG
            Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(H_BdG, _build_H_BdG_mat, N; parity_sector=parity, threaded=true)

            # Setup the Integrator and Solver
            integrator = QuantumNaturalGradient.Euler(; lr)
            solver = QuantumNaturalGradient.EigenSolver()
            callback, η_history = build_history_callback()

            _, trained_η, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, copy(η0);
                    integrator,
                    verbosity=0,
                    callback,
                    solver,
                    sample_nr=Nsamples,
                    maxiter,
            )

            # The runs stop after 50 to 150 steps (gradtol of `evolve`), and only rounding remains.
            @test isapprox(get_exact_energy(trained_η, H_BdG, N, parity), E_target; atol=tol)

            # The sampled energy. At η_exact the state is an eigenstate, so every sample gives its energy without noise.
            sampled_energy, _, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, copy(η_exact); integrator, verbosity=0, solver, sample_nr=Nsamples, maxiter=1)
            @test isapprox(sampled_energy, E_target; atol=tol)

            parities = [QuantumNaturalfPEPS.getParity(QuantumNaturalfPEPS.GaussianState(_build_H_BdG_mat, N; η, parity_sector=parity)) for η in η_history]
            @test all(parities .== parity)
        end
    end
end

function run_fixed_parity_test_mf_only(Lx, Ly, η_exact; nruns=1, gradtol=1e-8, maxiter=500)
    N = Lx * Ly
    H_BdG = _build_H_BdG_mat(η_exact, N)

    eigenvalues = eigvals(H_BdG)
    E_exact = real(sum(eigenvalues[1:N]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)

    # get energy of first excited state
    E_excited = E_exact + minimum(abs.(eigenvalues))

    for _ in 1:nruns
        E_opt_arr = [QuantumNaturalfPEPS.get_optimal_gaussian_state(H_BdG, Lx, Ly; gradtol=gradtol, maxiter=maxiter, parity_sector=parity)[2] for parity in (0,1)]

        @test isapprox(minimum(E_opt_arr), E_exact; atol=1e-10)
        @test isapprox(maximum(E_opt_arr), E_excited; atol=1e-10)
    end
end

@testset "Fixed parity optimization test" begin
    for (Lx,Ly) in ((3,3), (4,4))
        @testset "Lx=$Lx, Ly=$Ly" begin
            η_exact = rand(3)

            @testset "Sampling optimization" begin
                run_fixed_parity_test_sampling(Lx * Ly)
            end
            @testset "Mean-field only optimization" begin
                run_fixed_parity_test_mf_only(Lx,Ly,η_exact; nruns=5)
            end
        end
    end
end;