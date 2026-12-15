using LinearAlgebra: SingularException, PosDefException

"""
    AdjointGradient(; algorithm, primary=:backsolve, fallbacks=(:gauss, :quadrature), ...)

Optional checked adjoint backend for `gd_options.gradient_backend`. Load
SciMLSensitivity to enable it. `algorithm` is the ODE algorithm for both passes;
use a stiff-capable algorithm for stiff networks. For Rosenbrock/Rodas, configure
`autodiff=SciMLSensitivity.AutoFiniteDiff()` to avoid nested AD tag conflicts.
Forward sensitivities remain
the default when this option is absent or `:forward`.

Each evaluation checks two feasible finite-difference directions by default,
refining inconclusive probes by factors of ten up to `check_refinements` times
(default 2). Acceptance tolerances are unchanged during refinement.
These are diagnostics, not a proof of correctness in every parameter direction.
Set `forward_fallback=true` to retry numerical failures or inconclusive checks
using `ext_ode` at the same rates, controls and solve tolerances. Otherwise,
exhausting the adjoint methods raises an error. Forward fallback is opt-in.
"""
struct AdjointGradient{A}
    algorithm::A
    methods::Tuple{Vararg{Symbol}}
    reltol::Float64
    abstol::Float64
    maxiters::Int
    check_directions::Int
    check_step::Float64
    check_rtol::Float64
    check_atol::Float64
    check_refinements::Int
    forward_fallback::Bool
end

function AdjointGradient(; algorithm, primary=:backsolve, fallbacks=(:gauss, :quadrature),
        reltol=1e-8, abstol=1e-10, maxiters=100000,
        check_directions=2, check_step=1e-4, check_rtol=0.02, check_atol=1e-3,
        check_refinements=2, forward_fallback=false)
    methods = (primary, fallbacks...)
    all(m -> m in (:backsolve, :interpolating, :gauss, :quadrature), methods) ||
        throw(ArgumentError("Unknown adjoint method"))
    length(unique(methods)) == length(methods) || throw(ArgumentError("Adjoint methods must be unique"))
    all(x -> isfinite(x) && x > 0, (reltol, abstol, check_step, check_rtol, check_atol)) ||
        throw(ArgumentError("Adjoint tolerances and check_step must be finite and positive"))
    maxiters isa Integer && check_directions isa Integer && maxiters > 0 && check_directions > 0 ||
        throw(ArgumentError("Iteration and direction counts must be positive integers"))
    check_refinements isa Integer && check_refinements >= 0 ||
        throw(ArgumentError("check_refinements must be a nonnegative integer"))
    forward_fallback isa Bool || throw(ArgumentError("forward_fallback must be a Bool"))
    return AdjointGradient{typeof(algorithm)}(algorithm, methods, Float64(reltol), Float64(abstol), Int(maxiters),
        Int(check_directions), Float64(check_step), Float64(check_rtol), Float64(check_atol),
        Int(check_refinements), forward_fallback)
end

struct AdjointFailure <: Exception
    message::String
end
Base.showerror(io::IO, err::AdjointFailure) = print(io, err.message)

"""
    prepare_adjoint_gradient(C, p0, perturbation_options, backend)

Prepare a reusable `(rates, controls) -> (loss, gradient, method, failures)`
evaluator. Parameters and gradients use model order. The optional
SciMLSensitivity extension supplies the implementation.
"""
function prepare_adjoint_gradient(C, p0, perturbation_options, backend::AdjointGradient)
    throw(ArgumentError("Load SciMLSensitivity (`using SciMLSensitivity`) to enable AdjointGradient"))
end

function _gd_gradient_backend(gd_options, C, p0, perturbation_options)
    backend = hasproperty(gd_options, :gradient_backend) ? gd_options.gradient_backend : :forward
    backend === :forward && return nothing
    backend isa AdjointGradient || throw(ArgumentError("gradient_backend must be :forward or AdjointGradient(...)"))
    return prepare_adjoint_gradient(C, p0, perturbation_options, backend)
end

_adjoint_numerical_failure(err) = err isa Union{AdjointFailure,DomainError,OverflowError,ErrorException,SingularException,PosDefException}

function _with_forward_fallback(adjoint, forward, backend::AdjointGradient)
    try
        return adjoint()
    catch err
        backend.forward_fallback && _adjoint_numerical_failure(err) || rethrow()
        reason = sprint(showerror, err)
        result = try
            out = forward()
            isfinite(out.loss) && all(isfinite, out.gradient) ||
                throw(AdjointFailure("Non-finite forward sensitivity loss or gradient"))
            out
        catch forward_err
            _adjoint_numerical_failure(forward_err) || rethrow()
            throw(AdjointFailure("Adjoint evaluation failed: $reason; forward sensitivity fallback failed: " *
                sprint(showerror, forward_err)))
        end
        failures = [:adjoint => reason]
        @warn "Forward sensitivity fallback selected" failures
        return (; result..., method=:forward, failures)
    end
end

function _try_adjoint_methods(evaluate, validate, backend::AdjointGradient)
    failures = Pair{Symbol,String}[]
    for method in backend.methods
        try
            result = evaluate(method)
            isfinite(result.loss) && all(isfinite, result.gradient) ||
                throw(AdjointFailure("Non-finite adjoint loss or gradient"))
            validate(result.gradient) || throw(AdjointFailure("Directional gradient check failed"))
            if !isempty(failures)
                @warn "Adjoint fallback selected" method failures
            end
            return (; result..., method, failures)
        catch err
            # Configuration/programming errors and user interrupts are not
            # evidence of numerical instability and must not be swallowed.
            _adjoint_numerical_failure(err) || rethrow()
            push!(failures, method => sprint(showerror, err))
        end
    end
    throw(AdjointFailure("All adjoint methods failed: " * join(("$m: $reason" for (m,reason) in failures), "; ")))
end

function _adjoint_direction_checks(objective, p, value, backend::AdjointGradient)
    probes = Tuple{Vector{Float64},Float64}[]
    for k in 1:backend.check_directions
        direction = [sin(i*k + 0.5) for i in eachindex(p)]
        direction ./= sqrt(sum(abs2, direction))
        h = backend.check_step * max(1.0, maximum(abs, p))
        near_boundary = p .< 2h .* abs.(direction)
        direction[near_boundary] .= abs.(direction[near_boundary])
        h > eps(Float64)*max(1.0, maximum(abs,p)) ||
            throw(AdjointFailure("No numerically usable feasible finite-difference step"))
        central = all(p .- h .* direction .>= 0)
        estimate(step) = central ?
            (objective(p .+ step .* direction) - objective(p .- step .* direction))/(2step) :
            (objective(p .+ step .* direction) - value)/step
        conclusive = false
        for refinement in 0:backend.check_refinements
            step = h / 10.0^refinement
            step/2 > eps(Float64)*max(1.0, maximum(abs,p)) || break
            coarse, fine = estimate(step), estimate(step/2)
            if isfinite(coarse) && isfinite(fine) && isapprox(coarse, fine;
                    rtol=backend.check_rtol, atol=backend.check_atol)
                push!(probes, (direction, fine))
                conclusive = true
                break
            end
        end
        conclusive || throw(AdjointFailure("Finite-difference check is inconclusive after bounded probe refinement; tighten solve tolerances or adjust check_step (loss may be nonsmooth)"))
    end
    return gradient -> all(isapprox(sum(gradient .* d), target;
        rtol=backend.check_rtol, atol=backend.check_atol) for (d,target) in probes)
end
