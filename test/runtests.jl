using AugmentedMixing
using Test

using LinearAlgebra, SparseArrays, DoubleFloats, Random

Random.seed!(12345)

@inline function vecInd(n::Int, i::Int, j::Int)
    @assert n >= 1
    @assert 1 <= i && i <= n
    @assert 1 <= j && j <= n
    return i + n * (j - 1)
end

function random_qubo_instance(n, cuts::Bool, T)
    C::Matrix{Float64} = Symmetric(rand(Float64, n, n))

    num_cuts::Int = 4 * n * (n - 1) * (n - 2) / 6
    m::Int = cuts ? n + num_cuts : n
    b::Vector{T} = cuts ? [ones(T, n); -ones(T, num_cuts)] : ones(T, n)

    I::Vector{Int} = []
    J::Vector{Int} = []
    V::Vector{T} = []

    sizehint!(I, cuts ? n + 6 * num_cuts : n)
    sizehint!(J, cuts ? n + 6 * num_cuts : n)
    sizehint!(V, cuts ? n + 6 * num_cuts : n)

    for i in 1:n
        push!(I, i)
        push!(J, vecInd(n, i, i))
        push!(V, one(T))
    end

    if cuts
        next::Int = n + 1
        for i in 1:n
            for j in (i + 1):n
                for k in (j + 1):n
                    push!(I, next)
                    push!(J, vecInd(n, i, j))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, i))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, i, k))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, i))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, k))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, j))
                    push!(V, T(0.5))
                    next += 1

                    push!(I, next)
                    push!(J, vecInd(n, i, j))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, i))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, i, k))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, i))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, k))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, j))
                    push!(V, -T(0.5))
                    next += 1

                    push!(I, next)
                    push!(J, vecInd(n, i, j))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, i))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, i, k))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, i))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, k))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, j))
                    push!(V, -T(0.5))
                    next += 1

                    push!(I, next)
                    push!(J, vecInd(n, i, j))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, i))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, i, k))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, i))
                    push!(V, -T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, j, k))
                    push!(V, T(0.5))
                    push!(I, next)
                    push!(J, vecInd(n, k, j))
                    push!(V, T(0.5))
                    next += 1
                end
            end
        end
    end

    return SdpData(SparseArrays.sparse!(I, J, V, m, n * n), b, -C, n + 1)
end

# Random SDP with two blocks, three equality constraints, and two inequality constraints.
# The primal and the dual SDP are strictly feasible by construction.
function random_two_block_instance()
    ns = [4, 3]
    m = 5
    index_ineq_start = 4

    random_symmetric(n) = Matrix(Symmetric(randn(n, n)))
    random_positive_definite(n) = (V = randn(n, n); Matrix(Symmetric(V' * V + I)))

    As = [[random_symmetric(n) for _ in 1:m] for n in ns]

    # The matrices X_1 and X_2 are strictly feasible for the primal SDP.
    Xs = random_positive_definite.(ns)
    b = [dot(As[1][j], Xs[1]) + dot(As[2][j], Xs[2]) for j in 1:m]
    b[index_ineq_start:m] .-= 1

    # The vector y is strictly feasible for the dual SDP.
    y = abs.(randn(m)) .+ 0.1
    Cs = [
        Matrix(Symmetric(random_positive_definite(n) + sum(y .* A))) for (n, A) in zip(ns, As)
    ]

    return As, b, Cs, index_ineq_start
end

# Solves an SDP without printing the log.
function solve(sdp::SdpData; max_iters=10_000, kwargs...)
    return redirect_stdout(devnull) do
        augmented_mixing(sdp; max_iters, kwargs...)
    end
end

# Tests whether X, y, and Z satisfy the optimality conditions of the SDP up to the tolerance "tol".
function test_solution(sdp::SdpData, Xs, y, Zs; tol=1e-9)
    (; As_vec, b, Cs, m, index_ineq_start) = sdp
    ineqs = index_ineq_start:m

    # primal feasibility
    residual = b - sum(A * vec(X) for (A, X) in zip(As_vec, Xs))
    residual[ineqs] .= max.(residual[ineqs], 0)
    @test norm(residual, Inf) <= tol * (1 + norm(b, Inf))

    # dual feasibility
    @test all(y[ineqs] .>= 0)
    for (A, C, Z) in zip(As_vec, Cs, Zs)
        @test norm(vec(C) - transpose(A) * y - vec(Z), Inf) <= tol * (1 + norm(C, Inf))
    end

    # equal objective values
    primal_obj = dot(Cs, Xs)
    dual_obj = dot(b, y)
    @test abs(primal_obj - dual_obj) <= tol * (1 + abs(primal_obj) + abs(dual_obj))

    # X and Z are symmetric and psd
    for M in [Xs; Zs]
        @test issymmetric(M)
        @test eigmin(Symmetric(Float64.(M))) >= -1e-10 * (1 + norm(M))
    end
end

# Solves an SDP whose optimal value is known.
function test_optimal_value(name::String, sdp::SdpData, optimal_value)
    @testset "$name" begin
        Xs, y, Zs, status, ws = solve(sdp)
        @test status == :tol
        @test dot(sdp.Cs, Xs) ≈ optimal_value atol = 1e-9
        test_solution(sdp, Xs, y, Zs)
    end
end

@testset verbose = true "AugmentedMixing.jl" begin
    # SDP with equality and inequality constraints that is used in several tests
    qubo = random_qubo_instance(5, true, Float64)

    @testset "README example" begin
        readme = read(joinpath(pkgdir(AugmentedMixing), "README.md"), String)
        code = match(r"```julia\n(.*?)```"s, readme)[1]
        Xs, y, Zs, status, ws = redirect_stdout(devnull) do
            include_string(Module(), code) # returns the value of the last line
        end
        @test status == :tol
        @test tr(Xs[1]) ≈ 5
        @test sum(y) ≈ -17 # optimal value
    end

    @testset "known optimal values" begin
        # Max-Cut relaxation of the 5-cycle (only the constraints of the QUBO instances are used)
        W = [mod(i - j, 5) in (1, 4) ? 1.0 : 0.0 for i in 1:5, j in 1:5]
        C = (W - 2I) / 4
        basic = random_qubo_instance(5, false, Float64)
        sdp = SdpData(basic.As_vec[1], basic.b, C, 6)
        test_optimal_value("Max-Cut", sdp, -(25 + 5 * sqrt(5)) / 8)

        # with all triangle inequalities, we obtain the maximum cut
        sdp = SdpData(qubo.As_vec[1], qubo.b, C, 6)
        test_optimal_value("Max-Cut with triangle inequalities", sdp, -4)

        # Lovász theta function of the 5-cycle
        A = [sparse(1.0I, 5, 5)]
        for i in 1:5, j in 1:(i - 1)
            W[i, j] == 1 && push!(A, sparse([i, j], [j, i], [1.0, 1.0], 5, 5))
        end
        sdp = SdpData(A, [1.0; zeros(5)], -ones(5, 5), 7)
        test_optimal_value("theta function", sdp, -sqrt(5))

        E11 = sparse([1], [1], [1.0], 2, 2)
        E22 = sparse([2], [2], [1.0], 2, 2)

        # X_11 + X_22 <= 1: smallest eigenvalue of C
        sdp = SdpData([-E11 - E22], [-1.0], [1.0 2; 2 1], 1)
        test_optimal_value("only inequalities", sdp, -1)

        # X_11 = 1: the second column is not involved in any constraint
        sdp = SdpData([E11], [1.0], [1.0 0.5; 0.5 1], 2)
        test_optimal_value("column without constraints", sdp, 0.75)

        # X_11 = 1, <0, X> = 0, X_22 = 1
        sdp = SdpData([E11, spzeros(2, 2), E22], [1.0, 0.0, 1.0], [0.0 1; 1 0], 4)
        test_optimal_value("zero constraint matrix", sdp, -2)

        # X_11 - X_22 = 0 and C is positive definite: X = 0 is optimal
        sdp = SdpData([E11 - E22], [0.0], [2.0 1; 1 2], 2)
        test_optimal_value("b = 0", sdp, 0)

        # X_11 = 1, X_22 = 1: every feasible X is optimal
        sdp = SdpData([E11, E22], [1.0, 1.0], zeros(2, 2), 3)
        test_optimal_value("C = 0", sdp, 0)

        # linear program: minimize x_1 + 2 * x_2 subject to x_1 + x_2 = 1 and x_1, x_2 >= 0
        A = [sparse([1.0;;])]
        sdp = SdpData([A, A], [1.0], [[1.0;;], [2.0;;]], 2)
        test_optimal_value("blocks of size 1", sdp, 1)
    end

    @testset "dense and sparse matrices" begin
        As, b, Cs, index_ineq_start = random_two_block_instance()
        for type_A in (Matrix, sparse), type_C in (Matrix, sparse)
            @testset "A: $type_A, C: $type_C" begin
                sdp = SdpData([type_A.(A) for A in As], b, type_C.(Cs), index_ineq_start)
                @test sdp.As_vec == [stack(vec, A; dims=1) for A in As]

                # vectorized constraint matrices lead to the same SDP
                @test SdpData(sdp.As_vec, b, sdp.Cs, index_ineq_start).As_vec == sdp.As_vec

                Xs, y, Zs, status, ws = solve(sdp)
                @test status == :tol
                test_solution(sdp, Xs, y, Zs)
            end
        end
    end

    @testset "one dense block and one sparse block" begin
        As, b, Cs, index_ineq_start = random_two_block_instance()
        DenseOrSparse = Union{Matrix{Float64},SparseMatrixCSC{Float64,Int}}
        mixed_As = Vector{DenseOrSparse}[As[1], sparse.(As[2])]
        mixed_Cs = DenseOrSparse[Cs[1], sparse(Cs[2])]
        sdp = SdpData(mixed_As, b, mixed_Cs, index_ineq_start)
        Xs, y, Zs, status, ws = solve(sdp)
        @test status == :tol
        test_solution(sdp, Xs, y, Zs)
    end

    @testset "keyword arguments" begin
        for kwargs in (
            (; tol=1e-8),
            (; mu_start=10.0),
            (; time_limit=600.0),
            (; time_limit=600),
            (; iters_Z=1),
            (; scaling=false),
            (; shuffling=true),
            (; double_sweep=true),
            (; shuffling=true, double_sweep=true),
            (; p=1.5),
            (; delta=0.1, epsilon=1e-4),
            (; max_evals=20),
            (; tau=1.1, rat_min=0.5, rat_max=2.0),
        )
            @testset "$kwargs" begin
                Xs, y, Zs, status, ws = solve(qubo; kwargs...)
                @test status == :tol
                test_solution(qubo, Xs, y, Zs; tol=100 * get(kwargs, :tol, 1e-12))
            end
        end
    end

    @testset "termination" begin
        for (kwargs, expected_status) in (((; max_iters=3), :iter), ((; time_limit=1e-9), :time))
            Xs, y, Zs, status, ws = solve(qubo; kwargs...)
            @test status == expected_status
            @test !iszero(Zs[1]) # Z is always computed at the end
            @test eigmin(Symmetric(Zs[1])) >= -1e-10
        end
    end

    @testset "warm start" begin
        ws = solve(qubo; max_iters=20)[5]
        ws_copy = deepcopy(ws)
        for warm_start in (ws, WarmStart(ws.mu, ws.Vs, ws.y))
            Xs, y, Zs, status, _ = solve(qubo; warm_start)
            @test status == :tol
            test_solution(qubo, Xs, y, Zs)
        end

        # the given warm start is never modified
        @test ws.mu == ws_copy.mu
        @test ws.Vs == ws_copy.Vs
        @test ws.y == ws_copy.y
    end

    @testset "extended precision" begin
        # start from a solution in double precision
        ws = solve(qubo)[5]
        for (T, tol) in ((Double64, 1e-20), (BigFloat, 1e-30))
            @testset "$T" begin
                sdp = SdpData(qubo, T)
                Xs, y, Zs, status, _ = solve(sdp; tol=T(tol), warm_start=WarmStart(ws, T))
                @test status == :tol
                @test eltype(Xs[1]) == eltype(y) == eltype(Zs[1]) == T
                test_solution(sdp, Xs, y, Zs; tol=100 * tol)
            end
        end

        # start from scratch
        @testset "without warm start" begin
            sdp = SdpData(qubo, Double64)
            Xs, y, Zs, status, _ = solve(sdp; tol=Double64(1e-20))
            @test status == :tol
            test_solution(sdp, Xs, y, Zs; tol=1e-18)
        end
    end

    @testset "subproblems" begin
        # The subproblem for column i minimizes the augmented Lagrangian function over v_i.
        n, k, i, mu = 5, 4, 2, 2.0
        A, b, C, m = qubo.As_vec[1], qubo.b, qubo.Cs[1], qubo.m
        eqs, ineqs = 1:n, (n + 1):m

        point = AugmentedMixing.Point{Float64}([n], [k], m, mu)
        point.y .= [randn(n); rand(m - n)]
        point.AX .= A * vec(point.Xs[1])
        point.CX = dot(C, point.Xs[1])
        data = AugmentedMixing.Data(qubo, k)

        # entries that update_column! saves before it calls f_and_g!
        my_indices = data.my_indicess[1][i]
        data.b_minus_AXs[1][i] .= (b - point.AX)[my_indices]
        data.ys[1][i] .= point.y[my_indices]

        y = copy(point.y)
        V = copy(point.Vs[1])
        vi_old = V[:, i]

        # formula of the paper
        function augmented_lagrangian(vi)
            V[:, i] .= vi
            X = V' * V
            r = b - A * vec(X)
            return dot(C, X) + dot(y[eqs], r[eqs]) + mu / 2 * norm(r[eqs])^2 +
                   norm(max.(y[ineqs] + mu * r[ineqs], 0))^2 / (2 * mu) -
                   norm(y[ineqs])^2 / (2 * mu)
        end

        # implementation
        function subproblem(vi)
            grad = zeros(k)
            value = AugmentedMixing.f_and_g!(grad, vi, 1, i, qubo, point, vi_old, data)
            return value, grad
        end

        # The implementation omits all terms that do not depend on v_i.
        constant = augmented_lagrangian(vi_old) - subproblem(vi_old)[1]
        for _ in 1:20
            vi = randn(k)
            value, grad = subproblem(vi)
            @test value + constant ≈ augmented_lagrangian(vi)

            # compare the directional derivative with a central difference
            d, h = randn(k), 1e-6
            difference = augmented_lagrangian(vi + h * d) - augmented_lagrangian(vi - h * d)
            @test dot(grad, d) ≈ difference / (2 * h) atol = 1e-4
        end

        # After each column update, X, A(X), and <C, X> must match a computation from scratch.
        point.Vs[1][:, i] .= vi_old
        for j in 1:n
            AugmentedMixing.update_column!(point, qubo, 1, j, data, 0.01, 0.01, 1000)
            X = point.Vs[1]' * point.Vs[1]
            @test point.Xs[1] ≈ X
            @test point.AX ≈ A * vec(X)
            @test point.CX ≈ dot(C, X)
        end
    end

    @testset "invalid input" begin
        A = [sparse([1], [1], [1.0], 2, 2), sparse([2], [2], [1.0], 2, 2)]
        E12 = sparse([1], [2], [1.0], 2, 2)
        b = ones(2)
        C = [0.0 1; 1 0]
        @test_throws ArgumentError SdpData(A, b, [0.0 1; 0 0], 3) # C not symmetric
        @test_throws ArgumentError SdpData([E12, E12], b, C, 3) # A not symmetric
        @test_throws ArgumentError SdpData([1.0 0 0 0; 0 1 0 0], b, C, 3) # A not symmetric
        @test_throws DimensionMismatch SdpData(A, ones(3), C, 3) # wrong length of b
        @test_throws DimensionMismatch SdpData(A, b, ones(3, 3), 3) # wrong size of C
        @test_throws ArgumentError SdpData(A, b, C, 4) # wrong index_ineq_start
        @test_throws ArgumentError solve(SdpData(A, b, C, 3); tol=0.0)
        warm_start = solve(SdpData(A, b, C, 3); max_iters=1)[5]
        @test_throws DimensionMismatch solve(qubo; warm_start)
    end

    @testset "coefficient range of zero data" begin
        for type in (Matrix, sparse)
            sdp = SdpData([type(zeros(2, 2))], [0.0], type(zeros(2, 2)), 2)
            for data in (sdp.As_vec, sdp.b, sdp.Cs)
                @test AugmentedMixing.coefficient_range(data) == (0, 0)
            end
        end
    end

    @testset "random starting points" begin
        # SDP of the README example
        As = [sparse([i], [i], [1.0], 5, 5) for i in 1:5]
        C = [-3.0 1 1 0 1; 1 -2 1 0 0; 1 1 -3 1 0; 0 0 1 -1 0; 1 0 0 0 -1]
        sdp = SdpData(As, ones(5), C, 6)
        for seed in 1:300
            Random.seed!(seed)
            @test solve(sdp)[4] == :tol
        end
    end
end
