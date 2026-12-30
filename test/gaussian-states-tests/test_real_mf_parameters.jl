using QuantumNaturalfPEPS
using LinearAlgebra
using Random
using Test

#=
    In this file we test quadratic Hamiltonians with random real mean-field parameters on an open Lx × Ly lattice:
    a random on-site term on every site and a random hopping and a random pairing on every nearest-neighbor bond.
    The ground state of a quadratic Hamiltonian is a Gaussian state, so the mean-field optimization
    (`get_optimal_gaussian_state`) should find it exactly.
=#

Random.seed!(1234)

# The bonds ((i, j), (i', j')) of the open Lx × Ly lattice, x-bonds before y-bonds, in the order of the parameters η
function get_nn_bonds(Lx, Ly)
    x_bonds = [((i, j), (i + 1, j)) for j in 1:Ly for i in 1:Lx-1]
    y_bonds = [((i, j), (i, j + 1)) for j in 1:Ly-1 for i in 1:Lx]
    return vcat(x_bonds, y_bonds)
end

# The parameters η split into on-site terms (per mode), hoppings (per bond) and pairings (per bond)
function split_mf_parameters(η, Lx, Ly)
    N = Lx * Ly
    N_bonds = length(get_nn_bonds(Lx, Ly))
    length(η) == N + 2 * N_bonds || throw(ArgumentError("η must have $(N + 2 * N_bonds) entries, got $(length(η))"))
    return η[1:N], η[N+1:N+N_bonds], η[N+N_bonds+1:end]
end

# The BdG matrix H_BdG = [T D; D† -Tᵀ] for the mean-field parameters η, built by hand and not with the package:
# T_kk = on-site term, T_kl = hopping and D_kl = -pairing on the bond (k, l) with k < l
function get_BdG_matrix(η, Lx, Ly)
    N = Lx * Ly
    on_site, hopping, pairing = split_mf_parameters(η, Lx, Ly)
    T = zeros(N, N)
    D = zeros(N, N)
    for k in 1:N
        T[k, k] = on_site[k]
    end
    for (b, (site_k, site_l)) in enumerate(get_nn_bonds(Lx, Ly))
        k = QuantumNaturalfPEPS.col_major_site(site_k..., Lx)
        l = QuantumNaturalfPEPS.col_major_site(site_l..., Lx)
        T[k, l] = T[l, k] = hopping[b]
        D[k, l] = -pairing[b]
        D[l, k] = pairing[b]
    end
    return Hermitian([T D; D' -transpose(T)])
end

function run_real_mf_optimization_test(Lx, Ly; nruns=20, gradtol=1e-8, maxiter=500, tol=1e-10)
    N = Lx * Ly
    n_mf_params = QuantumNaturalfPEPS.get_max_num_MF_params_NN(Lx, Ly)

    # run with different random mean-field parameters
    for _ in 1:nruns
        η_exact = randn(n_mf_params)

        # get exact ground state energy for comparison
        H_BdG = get_BdG_matrix(η_exact, Lx, Ly)
        eigenvalues = eigvals(H_BdG)
        E_exact = real(sum(eigenvalues[1:N]) / 2 + sum(diag(H_BdG[1:N, 1:N])) / 2)

        _, E_GS = QuantumNaturalfPEPS.get_optimal_gaussian_state(H_BdG, Lx, Ly; gradtol=gradtol, maxiter=maxiter)

        @test isapprox(E_GS, E_exact; atol=tol)
    end
end

@testset "random real mean-field parameters" begin
    @testset "$(Lx)x$(Ly)" for (Lx, Ly) in ((3, 3), (4, 4), (3, 4))
        run_real_mf_optimization_test(Lx, Ly)
    end
end;
