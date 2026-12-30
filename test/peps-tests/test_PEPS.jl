using Test
using ITensors, ITensorMPS
using QuantumNaturalfPEPS

#= 
    This test file tests the PEPS helper functions such as writing and reading the tensors.
    This also tests the site ordering convention.
=#

@testset "PEPS structure and helper functions" begin

    @testset "PEPS ordering is column-major" begin
        Lx = 2
        Ly = 3
        hilbert = ITensors.siteinds("S=1/2", Lx, Ly)
        peps = PEPS(hilbert; bond_dim=1)

        theta_vec = Float64[i for i in 1:2*Lx*Ly]
        write!(peps, theta_vec)

        @test vec(peps) == theta_vec
        # site (i, j) has the number n = i + (j-1)*Lx and holds the two entries 2n-1 and 2n
        for i in 1:Lx, j in 1:Ly
            n = i + (j - 1) * Lx
            @test vec(Array(peps[i, j], siteind(peps, i, j), linkinds(peps, i, j)...)) == theta_vec[2n-1:2n]
        end
    end

    @testset "Write a raw array into a local PEPS tensor with write_Tensor!" begin
        hilbert = ITensors.siteinds("S=1/2", 2, 1)
        peps = PEPS(hilbert; bond_dim=2) # 2-site peps

        # write data to the tensor at (2, 1) w/ total dimension 4 (2 physical x 2 virtual)
        data = [1.0 2.0; 3.0 4.0]
        QuantumNaturalfPEPS.write_Tensor!(peps, data, 2, 1)

        link = only(linkinds(peps, 2, 1))
        site = siteind(peps, 2, 1)

        @test collect(inds(peps[2, 1])) == [site, link]
        @test peps[2, 1][site => 1, link => 1] == data[1, 1]
        @test peps[2, 1][site => 1, link => 2] == data[2, 1]
        @test peps[2, 1][site => 2, link => 1] == data[1, 2]
        @test peps[2, 1][site => 2, link => 2] == data[2, 2]
    end

    @testset "Write an ITensor tensor into a local PEPS tensor with write_Tensor!" begin
        hilbert = siteinds("S=1/2", 2, 1)
        peps = PEPS(hilbert; bond_dim=2)

        data = [1.0 2.0; 3.0 4.0]
        input_link = Index(2, "input_link")
        input_site = Index(2, "input_site")
        tensor = ITensor(data, input_link, input_site)
        QuantumNaturalfPEPS.write_Tensor!(peps, tensor, 2, 1)

        link = only(linkinds(peps, 2, 1))
        site = siteind(peps, 2, 1)

        @test collect(inds(peps[2, 1])) == [site, link]
        @test peps[2, 1][site => 1, link => 1] == data[1, 1]
        @test peps[2, 1][site => 1, link => 2] == data[2, 1]
        @test peps[2, 1][site => 2, link => 1] == data[1, 2]
        @test peps[2, 1][site => 2, link => 2] == data[2, 2]
    end

    @testset "$name discards the double layer environments of the old tensors" for (name, change!) in (
            ("set_params!", peps -> QuantumNaturalfPEPS.set_params!(peps, 2 .* QuantumNaturalfPEPS.all_params(peps))),
            ("multiply_spectrum!", peps -> QuantumNaturalfPEPS.multiply_spectrum!(peps, [1.0, 0.5])),
            ("split_merge!", QuantumNaturalfPEPS.split_merge!))
        peps = PEPS(ITensors.siteinds("S=1/2", 2, 2); bond_dim=2)
        QuantumNaturalfPEPS.update_double_layer_envs!(peps)
        change!(peps)
        @test getfield(peps, :double_layer_envs) === nothing # peps.double_layer_envs would build them again
    end
    
end;