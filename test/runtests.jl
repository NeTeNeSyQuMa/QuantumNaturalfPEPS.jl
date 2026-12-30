using Test
using QuantumNaturalfPEPS

# Every test file runs in a module of its own, so that a helper function of one file cannot replace the one of another.
# The random numbers depend on the number of threads (every thread draws its own samples): the fixed seeds of the files
# give the same samples only for the same number of threads. The checks have to hold for every number of threads; a
# sampled check with 3 standard errors fails by chance in 0.3 % of all cases if it compares with the exact value of the
# same state, and more often if it compares an optimized state, which lies above the ground state, with the ground-state energy.
function run_test_file(path)
    file = basename(path)
    @testset "$file" begin
        @info "Running test file: $file"
        # `module ... end` and not `Module(...)`: only the first one has an `include`, which a test file with a helper file needs
        file_module = Core.eval(Main, :(module $(gensym(file)) end))
        Base.include(file_module, path)
    end
end

@testset "QuantumNaturalfPEPS tests" begin
    @info "Running the tests with $(Threads.nthreads()) threads"
    # all files test_*.jl in this directory and in its subdirectories; files with other names are helpers of a test file
    for (directory, _, files) in walkdir(@__DIR__), file in sort(files)
        if startswith(file, "test_") && endswith(file, ".jl")
            run_test_file(joinpath(directory, file))
        end
    end
end;