"""
AugmentedMixing.jl - Implementation of the Augmented Mixing Method for large-scale SDPs

This package implements a Burer-Monteiro factorization-based algorithm for arbitrary
semidefinite programs in which the factorization matrices are updated in a column-wise
fashion. Users can call [`augmented_mixing`](@ref), which solves an SDP specified by a
struct [`SdpData`](@ref) and returns an approximate primal-dual solution together with a
[`WarmStart`](@ref) object to work with extended precision.

# Public API
- [`augmented_mixing`](@ref) - main routine called by user
- [`SdpData`](@ref) - struct to specify the SDP to be solved
- [`WarmStart`](@ref) - struct returned by [`augmented_mixing`](@ref); can be used for doing
  a warm start

We refer to the paper <https://doi.org/10.1080/10556788.2026.2683647> for implementation
details and in-depth explanations of all parameters.
"""
module AugmentedMixing

using LinearAlgebra, Optim, Printf, SparseArrays
using Optim: NLSolversBase
using PrecompileTools: @compile_workload
using Random: shuffle!
using GenericLinearAlgebra: GenericLinearAlgebra # eigen() for extended precision types

export augmented_mixing, SdpData, WarmStart

include("SdpData.jl")
include("Point.jl")
include("ColumnUpdates.jl")
include("Printing.jl")

function barvinok_pataki_bound(sdp::SdpData)
    m::Int = sdp.m
    n::Int = maximum(sdp.ns)
    return min(n, ceil(Int, sqrt(2m)))
end

"""
    Xs, y, Zs, status, ws = augmented_mixing(sdp::SdpData{T,M,M2};
                     tol::T = T(1e-12),
                     mu_start::T = T(sqrt(maximum(sdp.ns))),
                     time_limit::Real = Inf,
                     max_iters::Int = typemax(Int),
                     iters_Z::Int = 50,
                     scaling::Bool = true,
                     shuffling::Bool = false,
                     double_sweep::Bool = false,
                     warm_start::Union{WarmStart,Nothing} = nothing,
                     p::T = one(T),
                     delta::T = T(1e-2),
                     epsilon::T = T(1e-2),
                     max_evals::Int = 1000,
                     tau::T = T(1.03),
                     rat_min::T = T(0.8),
                     rat_max::T = T(1.2))

Solve the SDP provided in `sdp` using the Augmented Mixing Method.

# Arguments
- `sdp`: SDP problem data. See [`SdpData`](@ref).

# Optional keyword arguments
- `tol`: stopping tolerance
- `mu_start`: initial value of penalty parameter (ignored if `warm_start` is specified)
- `time_limit`: maximum wall-clock time in seconds
- `max_iters`: maximum number of outer iterations
- `iters_Z`: frequency for computing psd projections (only computed if all other errors are
  below `tol`)
- `scaling`: whether automatic scaling is applied
- `shuffling`: whether column update order is randomized
- `double_sweep`: whether columns are updated in both forward and reverse order
- `warm_start`: can be specified for triggering a warm start
- `p`: dual step size
- `delta`: relative tolerance for solving subproblems
- `epsilon`: absolute tolerance for solving subproblems
- `max_evals`: maximum number of function and gradient evaluations per column update
  (checked after each L-BFGS iteration)
- `tau`: factor for updating the penalty parameter
- `rat_min`: lower bound for ratio-based balancing of penalty parameter
- `rat_max`: upper bound for ratio-based balancing of penalty parameter

# Return values
- `Xs::Vector{Matrix{T}}`: primal matrices (symmetric and psd)
- `y::Vector{T}`: dual multipliers (nonnegative for inequalities)
- `Zs::Vector{Matrix{T}}`: dual slack matrices (symmetric and psd)
- `status::Symbol`: one of `:tol`, `:time`, `:iter` (reason for termination)
- `ws::WarmStart{T}`: struct to allow warm start from last iterate

# Notes
We refer to the paper <https://doi.org/10.1080/10556788.2026.2683647> for implementation
details and further explanations of all optional keyword arguments.
"""
function augmented_mixing(
    original_sdp::SdpData{T,M,M2};
    tol::T=T(1e-12),
    mu_start::T=T(sqrt(maximum(original_sdp.ns))),
    time_limit::Real=Inf,
    max_iters::Int=typemax(Int),
    iters_Z::Int=50,
    scaling::Bool=true,
    shuffling::Bool=false,
    double_sweep::Bool=false,
    warm_start::Union{WarmStart,Nothing}=nothing,
    p::T=one(T),
    delta::T=T(1e-2),
    epsilon::T=T(1e-2),
    max_evals::Int=1000,
    tau::T=T(1.03),
    rat_min::T=T(0.8),
    rat_max::T=T(1.2),
) where {T,M,M2}
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    mu_start > 0 || throw(ArgumentError("mu_start must be positive, got $mu_start"))
    time_limit > 0 || throw(ArgumentError("time_limit must be positive, got $time_limit"))
    max_iters > 0 || throw(ArgumentError("max_iters must be positive, got $max_iters"))
    iters_Z > 0 || throw(ArgumentError("iters_Z must be positive, got $iters_Z"))
    p > 0 || throw(ArgumentError("p must be positive, got $p"))
    delta > 0 || throw(ArgumentError("delta must be positive, got $delta"))
    epsilon > 0 || throw(ArgumentError("epsilon must be positive, got $epsilon"))
    max_evals > 0 || throw(ArgumentError("max_evals must be positive, got $max_evals"))
    tau > 1 || throw(ArgumentError("tau must be larger than 1, got $tau"))
    rat_min > 0 || throw(ArgumentError("rat_min must be positive, got $rat_min"))
    rat_min < rat_max || throw(ArgumentError("rat_min must be smaller than rat_max"))

    tstart::Float64 = time()

    print_dashed_line()
    println("coefficient ranges of original SDP:")
    print_coefficient_ranges(original_sdp)

    sdp::SdpData{T,M,M2}, scale_constraints::Vector{T}, scale_A::T, scale_b::T, scale_C::T = scale_sdp(
        original_sdp, scaling
    ) # we work with this SDP internally
    if scaling
        println("\ncoefficient ranges after scaling:")
        print_coefficient_ranges(sdp)
    end

    (; m::Int, ns::Vector{Int}, index_ineq_start::Int) = sdp

    k::Int = barvinok_pataki_bound(sdp)
    print_sdp_info(sdp, k)

    point::Point{T} = starting_point(sdp, k, mu_start, warm_start)

    tstart_data::Float64 = time()
    data::Vector{BlockData{T,M}} = [BlockData(sdp, b, k) for b in eachindex(ns)]
    time_data::Float64 = time() - tstart_data
    @printf "\nCreating \"data\" took %.2f seconds\n\n" time_data

    Ss::Vector{Matrix{T}} = [zeros(T, n, n) for n in ns] # C - A^T(y)
    Zs::Vector{Matrix{T}} = [zeros(T, n, n) for n in ns]
    p_rat::Vector{T} = zeros(T, m)
    d_rat::Vector{T} = zeros(T, m)
    AX_old::Vector{T} = zeros(T, m)

    total_sum_evals::Int = 0
    iter::Int = 0

    last_iter_evals::Vector{Int} = zeros(Int, 10)
    last_max_evals::Vector{Int} = zeros(Int, length(last_iter_evals))

    # factor between the objective values of the scaled SDP and the original SDP
    scale_obj::T = scale_b * scale_C / scale_A

    print_header()
    errors = compute_errors(sdp, point)
    print_update(
        iter,
        time() - tstart,
        errors,
        scale_obj,
        point,
        total_sum_evals,
        0.0, # avg_evals
        0, # max_evals
        zero(T), # norm_p_rat
        zero(T), # norm_d_rat
    )

    status::Symbol = :in_progress # will be :tol, :time, or :iter on termination

    # all pairs (b, i) where b is a block and i is a column of this block
    columns::Vector{Tuple{Int,Int}} = [(b, i) for b in eachindex(ns) for i in 1:ns[b]]

    while true
        iter += 1

        @assert all(all.(isfinite, point.Xs))
        @assert all(all.(isfinite, point.Vs))

        AX_old .= point.AX # needed for computing d_rat

        if shuffling
            shuffle!(columns)
        end
        sweep::Vector{Tuple{Int,Int}} = double_sweep ? [columns; reverse(columns)] : columns

        iter_evals::Int = 0
        max_iter_evals::Int = 0
        for (b, i) in sweep
            evals::Int = update_column!(point, sdp, b, i, data, delta, epsilon, max_evals)
            iter_evals += evals
            max_iter_evals = max(max_iter_evals, evals)
        end
        total_sum_evals += iter_evals
        last_iter_evals[mod1(iter, length(last_iter_evals))] = iter_evals
        last_max_evals[mod1(iter, length(last_max_evals))] = max_iter_evals

        # point.Xs always is up-to-date: point.Xs[b] = point.Vs[b]' * point.Vs[b] for all b
        # however, rounding errors might accumulate in point.CX and point.AX
        compute_CX_and_AX!(point, sdp)

        errors = compute_errors(sdp, point)
        # we do not compute Z after every iteration as this is quite expensive
        max_error::T = max(errors.gap, errors.pinf, errors.compl_not_psd_abs)
        if iter % iters_Z == 0 && max_error < tol
            errors = compute_Z!(Zs, Ss, sdp, point, errors)
        end

        if max(errors.gap, errors.pinf, errors.dinf, errors.compl) < tol
            status = :tol
        elseif time() - tstart >= time_limit
            status = :time
        elseif iter >= max_iters
            status = :iter
        end
        done::Bool = status != :in_progress

        p_rat .= sdp.b .- point.AX
        d_rat .= point.mu .* (point.AX .- AX_old)

        for ineq in index_ineq_start:m
            if p_rat[ineq] < zero(T) && point.y[ineq] == zero(T)
                p_rat[ineq] = zero(T)
                d_rat[ineq] = zero(T)
            end
        end

        norm_p_rat::T = norm(p_rat)
        norm_d_rat::T = norm(d_rat)

        if iter % 150 == 0
            print_header()
        end
        if iter <= 10 || iter % 10 == 0 || done
            print_update(
                iter,
                time() - tstart,
                errors,
                scale_obj,
                point,
                total_sum_evals,
                sum(last_iter_evals) / length(sweep) / min(iter, length(last_iter_evals)),
                maximum(last_max_evals),
                norm_p_rat,
                norm_d_rat,
            )
        end

        if done
            if status != :tol
                # compute Z to get the best possible return triple (X, y, Z)
                compute_Z!(Zs, Ss, sdp, point, errors)
            end
            break
        end

        # update dual variables
        point.y .+= p .* point.mu .* (sdp.b .- point.AX)
        for ineq in index_ineq_start:m
            point.y[ineq] = max(zero(T), point.y[ineq])
        end

        # update penalty parameter
        ratio::T = norm_p_rat / norm_d_rat
        if ratio < rat_min
            point.mu /= tau
        elseif ratio > rat_max
            point.mu *= tau
        end
        point.mu = clamp(point.mu, T(1e-8), T(1e8))
    end

    print_dashed_line()

    # return approximate optimal solution X, y, Z
    Xs::Vector{Matrix{T}} = point.Xs .* (scale_b / scale_A)
    y::Vector{T} = point.y .* (scale_C / scale_A) ./ scale_constraints
    Zs .*= scale_C

    new_warm_start::WarmStart{T} = WarmStart(point.mu, point.Vs, point.y)
    return Xs, y, Zs, status, new_warm_start
end

# compute the objective values and all errors for which we do not need Z; dinf and compl are
# computed in compute_Z!
function compute_errors(sdp::SdpData{T}, point::Point{T}) where {T}
    primal_obj::T = point.CX
    dual_obj::T = dot(sdp.b, point.y)
    violations::Vector{T} = sdp.b .- point.AX
    for ineq in (sdp.index_ineq_start):(sdp.m)
        violations[ineq] = max(zero(T), violations[ineq])
    end
    pinf::T = norm(violations, Inf) / (one(T) + norm(sdp.b, Inf))
    denominator::T = one(T) + abs(primal_obj) + abs(dual_obj)
    gap::T = abs(primal_obj - dual_obj) / denominator
    compl_not_psd_abs::T = abs(primal_obj - dot(point.AX, point.y)) / denominator # <X, C - A^T(y)>
    @assert !isnan(gap) && !isnan(pinf) && !isnan(compl_not_psd_abs)
    dinf::T = typemax(T)
    compl::T = typemax(T)
    return (; primal_obj, dual_obj, gap, pinf, dinf, compl, compl_not_psd_abs)
end

# compute the projections Z of S = C - A^T(y) onto the cone of psd matrices; returns all
# errors including dinf and compl
function compute_Z!(
    Zs::Vector{Matrix{T}},
    Ss::Vector{Matrix{T}},
    sdp::SdpData{T},
    point::Point{T},
    errors::NamedTuple,
) where {T}
    max_diff::T = zero(T)
    for (Z, S, C, A) in zip(Zs, Ss, sdp.Cs, sdp.As_vec)
        S .= C
        mul!(vec(S), transpose(A), point.y, -one(T), one(T))
        values::Vector{T}, vectors::Matrix{T} = eigen!(Symmetric(S))
        Z .= psd_projection(values, vectors)
        # to avoid cancellation, we compute Z - S directly instead of subtracting S from Z
        max_diff = max(max_diff, norm(psd_projection(-values, vectors), Inf))
    end

    (; primal_obj, dual_obj) = errors
    dinf::T = max_diff / (one(T) + maximum(norm.(sdp.Cs, Inf)))
    compl::T = abs(dot(point.Xs, Zs)) / (one(T) + abs(primal_obj) + abs(dual_obj))
    return merge(errors, (; dinf, compl))
end

# project the symmetric matrix with these eigenvalues and eigenvectors onto the cone of psd
# matrices
function psd_projection(values::Vector{T}, vectors::Matrix{T}) where {T}
    W::Matrix{T} = vectors .* transpose(sqrt.(max.(values, zero(T))))
    return Symmetric(W * transpose(W))
end

# solve a small SDP during precompilation such that the first call of augmented_mixing is
# fast
@compile_workload begin
    n = 5
    diagonal = [sparse([i], [i], [1.0], n, n) for i in 1:n]
    others = [sparse([i, j], [j, i], [0.5, 0.5], n, n) for i in 1:n for j in 1:(i - 1)]
    b = [ones(n); fill(-0.4, length(others))]
    dense_C = [Float64((i * j) % n - 2) for i in 1:n, j in 1:n]
    redirect_stdout(devnull) do
        for C in (dense_C, sparse(dense_C))
            augmented_mixing(SdpData([diagonal; others], b, C, n + 1); max_iters=1000)
        end
    end
end

end # module
