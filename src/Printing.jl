# Terminal output

function print_dashed_line()
    println("-"^174)
    return nothing
end

function print_coefficient_ranges(sdp::SdpData)
    for (name, arrays) in (("A", sdp.As_vec), ("b", [sdp.b]), ("C", sdp.Cs))
        min_val, max_val = coefficient_range(arrays)
        @printf "%s range: [%.0e, %.0e]\n" name min_val max_val
    end
    return nothing
end

# smallest and largest absolute value of all nonzero entries
function coefficient_range(arrays::Vector{<:AbstractArray{T}}) where {T<:Real}
    min_val, max_val = typemax(T), zero(T)
    for A in arrays
        for x in (issparse(A) ? nonzeros(A) : A)
            ax = abs(x)
            min_val = ifelse(zero(T) < ax < min_val, ax, min_val)
            max_val = ifelse(ax > max_val, ax, max_val)
        end
    end
    return min(min_val, max_val), max_val
end

function print_sdp_info(sdp::SdpData, k::Int)
    (; As_vec, m, ns, index_ineq_start) = sdp
    matrix_type::String = all(issparse, As_vec) ? "sparse" : "dense"
    num_nnz::Int = sum(count(!iszero, A) for A in As_vec)
    @printf "\nThis is a %s SDP with %d nonzeros in A.\n" matrix_type num_nnz
    @printf "Density of A: %g %%\n\n" 100 * num_nnz / (m * sum(abs2, ns))
    println("n = ", sum(ns))
    if length(ns) > 1
        println("With block sizes $ns.")
    end
    println("m = ", m)
    println("equality constraints: ", index_ineq_start - 1)
    println("inequality constraints: ", m - index_ineq_start + 1)
    println("k = ", k)
    return nothing
end

function print_header()
    print_dashed_line()
    @printf(
        "|%7s %9s|%19s %19s|%7s %7s %7s %7s %7s|%7s|%10s %7s %6s|%8s|%7s %7s %7s %7s|\n",
        "iter",
        "secs",
        "primal",
        "dual",
        "gap",
        "pinf",
        "dinf",
        "compl",
        "compl*",
        "mu",
        "evals",
        "avg",
        "max",
        "nnz(y)",
        "p_rat",
        "d_rat",
        "sum",
        "ratio"
    )
    print_dashed_line()
    return nothing
end

function print_update(
    iter::Int,
    secs::Float64,
    errors::NamedTuple,
    scale_obj::T,
    point::Point{T},
    total_evals::Int,
    avg_evals::Float64,
    max_evals::Int,
    norm_p_rat::T,
    norm_d_rat::T,
) where {T}
    @printf(
        "|%7d %9.1f|%19.12e %19.12e|%7.1e %7.1e %7.1e %7.1e %7.1e|%7.1e|%10d %7.1f %6d|%8d|%7.1e %7.1e %7.1e %7.1e|\n",
        iter,
        secs,
        errors.primal_obj * scale_obj,
        errors.dual_obj * scale_obj,
        errors.gap,
        errors.pinf,
        errors.dinf,
        errors.compl,
        errors.compl_not_psd_abs,
        point.mu,
        total_evals,
        avg_evals,
        max_evals,
        count(!iszero, point.y),
        norm_p_rat,
        norm_d_rat,
        norm_p_rat + norm_d_rat,
        norm_p_rat / norm_d_rat
    )
    return nothing
end
