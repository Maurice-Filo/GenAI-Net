const S = SynthEvo
const SS = SciMLSensitivity
const SB = SciMLSensitivity.SciMLBase

function _sensealg(method, options)
    # Explicit ForwardDiff avoids backend selection/tape compilation and
    # supports MTK parameters. Gauss/Quadrature need the full-Jacobian path.
    method===:backsolve && return SS.BacksolveAdjoint(autojacvec=true, checkpointing=true)
    method===:interpolating && return SS.InterpolatingAdjoint(autojacvec=true)
    method===:gauss && return SS.GaussAdjoint(autojacvec=false)
    return SS.QuadratureAdjoint(autojacvec=false, reltol=options.reltol, abstol=options.abstol)
end

function _segment_gradient(sol, jumps, method, options)
    isempty(jumps) && return zeros(length(sol.prob.u0)), zeros(length(first(SS.canonicalize(SS.Tunable(), sol.prob.p))))
    times = sort!(collect(keys(jumps)))
    dgdu(out, u, p, t, i) = copyto!(out, jumps[times[i]])
    finished = Ref(false)
    function finalize(callback, u, t, integrator)
        code = integrator.sol.retcode
        finished[] = t == first(sol.prob.tspan) && all(isfinite, u) &&
            (code==SB.ReturnCode.Default || SB.successful_retcode(code))
        finished[] || throw(S.AdjointFailure("Adjoint integration did not reach its initial time with finite states"))
    end
    monitor = SB.DiscreteCallback((u,t,integrator)->false, integrator->nothing;
        finalize, save_positions=(false,false))
    du0, dp = SS.adjoint_sensitivities(sol, options.algorithm;
        t=times, dgdu_discrete=dgdu, sensealg=_sensealg(method,options),
        callback=monitor, reltol=options.reltol, abstol=options.abstol,
        maxiters=options.maxiters)
    finished[] || throw(S.AdjointFailure("Adjoint integration completion was not confirmed"))
    all(isfinite,du0) && all(isfinite,dp) || throw(S.AdjointFailure("Non-finite segment gradient"))
    return vec(du0), vec(dp)
end

function _state_solutions(C, base, p, perturbations, controls, options)
    problem = SB.remake(base; p=deepcopy(base.p))
    S.update_problem_parameters!(problem, C, p)
    shared, tails = S.run_SF_CPU(C, problem, perturbations.t0, perturbations.t1,
        controls, options.reltol, options.abstol, true, nothing;
        algorithm=options.algorithm, maxiters=options.maxiters,
        saveat=Float64[], dense=true, save_everystep=true)
    all(sol -> SB.successful_retcode(sol) && all(u -> all(isfinite,u), sol.u), [shared;tails]) ||
        throw(S.AdjointFailure("Forward state integration failed"))
    return shared, tails
end

function _loss_partials(C, p, loss, shared, tails, t0, species_indices)
    shared_jumps = Dict{Float64,Vector{Float64}}()
    tail_jumps = [Dict{Float64,Vector{Float64}}() for _ in tails]
    direct = zeros(length(p))
    value = 0.0
    variables = [C.species...; C.control...]
    nstates = length(shared.prob.u0)
    weight = 1/length(tails)
    for j in eachindex(tails)
        trajectory = S.merge_solutions(shared,tails,j,t0)
        inputs = [t===nothing ? p : trajectory(t;idxs=variables) for t in loss.times]
        local_loss = loss.sub(inputs)
        value += weight*local_loss.val
        for (i,t) in enumerate(loss.times)
            derivative = local_loss.der[i]
            if t===nothing
                direct .+= weight .* derivative
            else
                length(derivative)==length(species_indices) ||
                    throw(ArgumentError("Adjoint loss state derivatives must follow model species order"))
                jumps = t<t0 ? shared_jumps : tail_jumps[j]
                jump = get!(()->zeros(nstates),jumps,Float64(t))
                jump[species_indices] .+= weight .* derivative
            end
        end
    end
    isfinite(value) && all(isfinite,direct) || throw(S.AdjointFailure("Non-finite loss partials"))
    return (; value, direct, shared_jumps, tail_jumps)
end

function _branched_gradient(shared, tails, partials, control_indices, permutation, method, options)
    jumps = deepcopy(partials.shared_jumps)
    tunable_gradient = zeros(length(permutation))
    for j in eachindex(tails)
        du0, dp = _segment_gradient(tails[j],partials.tail_jumps[j],method,options)
        tunable_gradient .+= dp
        # Controls are overwritten at the branch; species inherit the shared
        # endpoint. Tail initial-state gradients must traverse the shared solve.
        du0[control_indices] .= 0
        endpoint = get!(()->zeros(length(du0)),jumps,Float64(last(shared.prob.tspan)))
        endpoint .+= du0
    end
    _, dp = _segment_gradient(shared,jumps,method,options)
    tunable_gradient .+= dp
    gradient = copy(partials.direct)
    gradient[permutation] .+= tunable_gradient
    return (loss=partials.value, gradient=gradient)
end

function _forward_gradient(C, base, p, perturbations, controls, options)
    shared, tails = _state_solutions(C,base,p,perturbations,controls,options)
    outs = [S.eval_loss(C,perturbations.loss_fun,p,
        S.merge_solutions(shared,tails,j,perturbations.t0),true) for j in eachindex(tails)]
    return (loss=sum(out.loss for out in outs)/length(outs),
        gradient=sum(out.gradient for out in outs)/length(outs))
end

function S.prepare_adjoint_gradient(C::S.CRN, p0::AbstractVector, perturbations, options::S.AdjointGradient)
    0 < perturbations.t0 < perturbations.t1 || throw(ArgumentError("Require 0 < t0 < t1"))
    isempty(p0) && throw(ArgumentError("Adjoint parameters cannot be empty"))
    all(t -> t===nothing || 0<=t<=perturbations.t1, perturbations.loss_fun.times) ||
        throw(ArgumentError("Loss times must lie inside the simulated interval"))
    base = S.make_base_problem(C,C.ode,zeros(length(C.species)),[perturbations.input],
        p0,perturbations.t0,true,nothing)
    species_indices = [S.ModelingToolkit.variable_index(base,s) for s in C.species]
    control_indices = [S.ModelingToolkit.variable_index(base,s) for s in C.control]
    all(i -> i isa Integer, [species_indices;control_indices]) ||
        throw(ArgumentError("Adjoint backend requires species and controls to be retained ODE states"))
    # Probe the compiled tunable permutation rather than assume MTK storage order.
    marker = SB.remake(base;p=deepcopy(base.p))
    S.update_problem_parameters!(marker,C,Float64.(1:length(p0)))
    tunables = first(SS.canonicalize(SS.Tunable(),marker.p))
    sort(tunables)==collect(1:length(p0)) ||
        throw(ArgumentError("Adjoint tunables must correspond exactly to the model's rates"))
    permutation = Int.(tunables)
    # Compile the extended system only on first fallback. Shared evaluators may
    # be called concurrently; each solve below gets private parameter storage.
    forward_base = Ref{Any}(nothing)
    forward_lock = ReentrantLock()
    function forward(p, controls)
        problem = lock(forward_lock) do
            if forward_base[] === nothing
                forward_base[] = S.make_base_problem(C,S.complete(C.ext_ode),
                    zeros(length(C.species)+length(C.sensitivity_variables)),
                    [perturbations.input],p0,perturbations.t0,true,nothing)
            end
            forward_base[]
        end
        return _forward_gradient(C,problem,p,perturbations,controls,options)
    end
    function evaluate(p, controls)
        length(p)==length(p0) && all(x -> isfinite(x) && x>=0,p) ||
            throw(ArgumentError("Adjoint rates must be finite, nonnegative and in model order"))
        isempty(controls) && throw(ArgumentError("At least one perturbation is required"))
        function adjoint()
            shared, tails = _state_solutions(C,base,p,perturbations,controls,options)
            partials = _loss_partials(C,p,perturbations.loss_fun,shared,tails,
                perturbations.t0,species_indices)
            function objective(q)
                a,b = _state_solutions(C,base,q,perturbations,controls,options)
                sum(S.eval_loss(C,perturbations.loss_fun,q,
                    S.merge_solutions(a,b,j,perturbations.t0),false).loss for j in eachindex(b))/length(b)
            end
            validate = S._adjoint_direction_checks(objective,p,partials.value,options)
            return S._try_adjoint_methods(
                method -> _branched_gradient(shared,tails,partials,control_indices,permutation,method,options),
                validate, options)
        end
        return S._with_forward_fallback(adjoint,()->forward(p,controls),options)
    end
    return evaluate
end
