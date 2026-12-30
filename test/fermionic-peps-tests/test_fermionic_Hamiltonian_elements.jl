using QuantumNaturalfPEPS
using QuantumNaturalGradient
using LinearAlgebra
using Test
using ITensors, ITensorMPS

isdefined(@__MODULE__, :ExactReference) || include(joinpath(@__DIR__, "..", "peps-tests", "helpers", "exact_reference.jl"))
using .ExactReference

#=
    This test file checks the matrix elements <s|H|s'> of a fermionic Hamiltonian stored in a TensorOperatorSum.
    For sites with the tag "Fermion", TensorOperatorSum (QuantumNaturalGradient.jl, insert_JW_string)
    inserts Jordan-Wigner F strings between the first and the second fermionic operator of a term, the third and the fourth, ...
    This keeps the PEPS bosonic: the fermionic signs sit in the Hamiltonian, so sampling is unchanged.

    The test compares all elements of a spinless BdG Hamiltonian (hopping, pairing, chemical potential) with matrices
    of the fermion operators. The elements come from get_precomp_sOψ_elems, the function from which the local energy is
    built. On the 3x2 lattice the string of a horizontal bond covers two sites. A few elements of the reference are
    checked by hand first. The last part compares single terms with up to four fermionic operators, in any order of the sites.
=#

@testset "Fermionic Hamiltonian matrix elements" begin
    t, Δ, μ = 2.0, 0.5, 1.0
    index(S) = evalpoly(2, vec(S)) + 1 # the first mode is the fastest index

    # reference: H = -t Σ (c†_a c_b + h.c.) + Δ Σ (c†_a c†_b + h.c.) - μ Σ n_a, with a < b for every bond
    c = get_annihilation_operators(N)
    H = sum(-t .* (c[a]' * c[b] + c[b]' * c[a]) + Δ .* (c[a]' * c[b]' + c[b] * c[a]) for (a, b) in bonds) - μ .* sum(c_a' * c_a for c_a in c)

    @testset "Reference" begin
        # anticommutators of fermions: {c_a, c†_b} = δ_ab and {c_a, c_b} = 0
        @test all(c[a] * c[b]' + c[b]' * c[a] == (a == b) * I && c[a] * c[b] + c[b] * c[a] == zero(H) for a in 1:N, b in 1:N)

        # the sites 1 to 6 are |s1 s2 s3 s4 s5 s6>, the horizontal bond (2, 5) has the string on the sites 3 and 4
        element(S, S_prime) = H[index(S), index(S_prime)]
        @test element([1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]) == -2μ
        # vertical bond, no string: <110000| -t c†_2 c_3 |101000> = -t
        @test element([1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0]) == -t
        # one fermion between the sites 2 and 5: <011000| -t c†_2 c_5 |001010> = -(-t)
        @test element([0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0]) == t
        # two fermions between them, the signs cancel
        @test element([0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0]) == -t
        # pairing with one fermion in between: <011010| Δ c†_2 c†_5 |001000> = -Δ
        @test element([0, 1, 1, 0, 1, 0], [0, 0, 1, 0, 0, 0]) == -Δ
    end

    position(n) = Tuple(CartesianIndices((Lx, Ly))[n])
    function get_package_matrix(ham)
        ham_op = QuantumNaturalfPEPS.TensorOperatorSum(ham, siteinds("Fermion", Lx, Ly))
        H_package = zeros(2^N, 2^N)
        for S in configurations, (flips, value) in QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, S; get_flip_sites=true)
            H_package[index(S), index(QuantumNaturalGradient.apply_flip_site(S, flips))] += value
        end
        return H_package
    end

    @testset "TensorOperatorSum" begin
        ham = OpSum()
        for (a, b) in bonds
            ham += (-t, "Cdag", position(a), "C", position(b))
            ham += (-t, "Cdag", position(b), "C", position(a))
            ham += (Δ, "Cdag", position(a), "Cdag", position(b))
            ham += (Δ, "C", position(b), "C", position(a))
        end
        for n in 1:N
            ham += (-μ, "N", position(n))
        end
        # an element is a sum of at most N numbers of the size of the largest one, so it has at most N roundings of eps
        @test maximum(abs, get_package_matrix(ham) - H) <= N * eps() * maximum(abs, H)
    end

    @testset "One term: $term" for term in (
        (("C", 3), ("Cdag", 1)),                                   # annihilator first
        (("Cdag", 1), ("N", 2), ("C", 3)),                         # N on a site of the string
        (("Cdag", 1), ("Cdag", 2), ("C", 4), ("C", 5)),            # pair hopping, no string on site 3
        (("Cdag", 5), ("C", 2), ("Cdag", 1), ("C", 4)),            # two strings on the sites 2 and 3
        (("Cdag", 1), ("C", 2), ("Cdag", 2), ("C", 3)),            # two operators on one site
        (("Cdag", 1), ("C", 1), ("Cdag", 3), ("C", 3)),            # diagonal
    )
        matrix(name, n) = name == "Cdag" ? c[n]' : name == "C" ? c[n] : c[n]' * c[n]
        ham = OpSum()
        ham += (1.0, Iterators.flatten((name, position(n)) for (name, n) in term)...)
        @test get_package_matrix(ham) == prod(matrix(name, n) for (name, n) in term) # all elements are 0, 1 or -1
    end

    @testset "Odd number of fermionic operators" begin
        ham = OpSum()
        ham += (1.0, "Cdag", (1, 1), "N", (2, 1))
        @test_throws ArgumentError get_package_matrix(ham)
    end
end
