
function perturbation_events(input, perturbation_list)
    """
    Create a list of perturbation events.
    Basically samples a vector from: input + U(-p/2, p/2)


    """
    return [max.(0, input + rand()*p - p/2) for p in perturbation_list]
end



function make_base_problem(C, ode, state0, control0, parameters, t_shared, verbose=true, where0=nothing)
    """
    Assemble an ODEProblem from an ODE definition and the required parameters.

    Args:
    - `ode`: the ODE system
    - `state0`: the initial state
    - `control0`: the initial control
    - `parameters`: the parameters
    - `t_shared`: the shared time span
    - `verbose`: whether to save the trajectory at each step
    - `where0`: where to save the trajectory 

    Returns:
    - the ODEProblem
    """
    compiled_ode = ModelingToolkit.mtkcompile(ode)
    # Initial values are supplied in model order, not compiled solver order.
    control_variables = [C.control...]
    length(control0) == length(control_variables) ||
        throw(ArgumentError("control0 must contain one value per control variable."))
    length(parameters) == C.number_of_parameters ||
        throw(ArgumentError("parameters must be in model order and match the model size."))
    length(state0) in (C.N, C.N + length(C.sensitivity_variables)) ||
        throw(ArgumentError("state0 must contain species values, optionally followed by column-major sensitivities."))
    defaults = Dict{Any, Any}(C.species[i] => state0[i] for i in 1:C.N)
    for (variable, value) in zip(control_variables, control0)
        defaults[variable] = value
    end
    if length(state0) > C.N
        for (variable, value) in zip(vec(C.sensitivity_variables), state0[C.N+1:end])
            defaults[variable] = value
        end
    end
    for i in 1:C.number_of_parameters
        defaults[C.parameters[i]] = parameters[i]
    end
    return ODEProblem(compiled_ode, defaults, (0., t_shared), saveat=verbose ? true : where0, save_everystep=verbose)
end

function update_problem_parameters!(problem, hidden_parameters)
    """
    Update the numeric parameter vector of a compiled MTK ODEProblem.

    Rebuilding MTKParameters from a symbolic dictionary in every optimization
    step is much slower than mutating the already-compiled tunable vector.
    """
    if hasproperty(problem.p, :tunable)
        problem.p.tunable .= hidden_parameters
        return problem
    end
    return remake(problem, p=hidden_parameters)
end

function update_problem_parameters!(problem, C, parameters)
    """
    Update rates in model order using the compiled problem's symbolic mapping.
    Unlike the two-argument raw-storage overload, this handles reordered,
    scalarized, and array-valued MTK parameter storage.
    """
    length(parameters) == C.number_of_parameters ||
        throw(ArgumentError("parameters must match the model size."))
    set_parameters! = ModelingToolkit.setp(problem, [C.parameters...])
    set_parameters!(problem, parameters)
    return problem
end

function _problem_with_controls(C, problem, controls)
    variables = [C.control...]
    values = [controls...]
    length(values) == length(variables) ||
        throw(ArgumentError("Each perturbation must contain one value per control variable."))
    u0 = copy(problem.u0)
    for (variable, value) in zip(variables, values)
        index = ModelingToolkit.variable_index(problem, variable)
        index isa Integer && index >= 1 ||
            throw(ArgumentError("Control variable $variable is not a state of the compiled problem."))
        u0[index] = value
    end
    return remake(problem, u0=u0)
end

struct IntegrationFailure <: Exception
    reason::String
end
Base.showerror(io::IO, err::IntegrationFailure) = print(io, err.reason)

function _species_state_indices(C, problem)
    indices = [ModelingToolkit.variable_index(problem, variable) for variable in C.species]
    all(i -> i isa Integer && 1 <= i <= length(problem.u0), indices) ||
        throw(ArgumentError("Every species must map to a compiled state index."))
    return Int.(indices)
end

function _invalid_species(u, indices)
    return any(i -> !isfinite(u[i]) || u[i] < 0, indices)
end

function _check_nonnegative_solution(sol, indices, endpoint, times)
    SciMLBase.successful_retcode(sol.retcode) ||
        throw(IntegrationFailure("Unsuccessful concentration-constrained integration: $(sol.retcode)"))
    !isempty(sol.t) && last(sol.t) == endpoint ||
        throw(IntegrationFailure("Concentration-constrained integration did not reach $endpoint"))
    all(u -> all(isfinite, u), sol.u) ||
        throw(IntegrationFailure("Nonfinite saved state or sensitivity"))
    any(u -> _invalid_species(u, indices), sol.u) &&
        throw(IntegrationFailure("Negative saved concentration"))
    for t in times
        values = sol(t; idxs=indices)
        all(x -> isfinite(x) && x >= 0, values) ||
            throw(IntegrationFailure("Negative or nonfinite concentration at observation time $t"))
    end
    return sol
end

function _split_save_times(times, t_start, t_shared, t_unique)
    t_start <= t_shared <= t_unique || throw(ArgumentError("Invalid simulation time span."))
    requested = [t for t in times if t !== nothing]
    all(t -> t isa Real && !(t isa Bool) && isfinite(t) && t_start <= t <= t_unique, requested) ||
        throw(ArgumentError("Saved loss times must be finite real times within the simulation span."))
    requested = sort!(unique(requested))
    return ([t for t in requested if t <= t_shared],
            [t for t in requested if t >= t_shared])
end

function run_SF_CPU(C, base_problem, t_shared, t_unique, controls, reltol=1e-12, abstol=1e-12, verbose=true, where1=nothing;
                    algorithm=Tsit5(), save_times=nothing, nonnegative_species=false,
                    check_times=nothing, solver_kwargs...)
    """
    More efficient implementation of the simulation when a step function is applied at a fized time as input perturbation

    Args:
    - `C`: the CRN object
    - `base_problem`: the base problem (in this way, we can avoid to repeat some unuseful computations)
    - `t_shared`: the time up to which the trajectory is unperturbed (shared by all the simulations)
    - `t_unique`: the time up to which the trajectory is perturbed (NOTE: t_unique>t_shared)
    - `controls`: the list of controls to apply (arrays of values)
    - `reltol`: the relative tolerance
    - `abstol`: the absolute tolerance
    - `verbose`: whether to save the trajectory at each step
    - `where1`: where to save the trajectory (for the perturbed part)

    Keyword arguments:
    - `algorithm`: ODE solver algorithm (defaults to Tsit5)
    - `save_times`: optional loss observation times (`nothing` entries are ignored);
      saves only these times and segment endpoints, without dense output. Only
      query the returned trajectories at saved times when this option is used.
    - `nonnegative_species`: opt-in strict species-only step rejection, with no
      clipping. Sensitivities remain signed. Invalid/incomplete output raises
      `IntegrationFailure` (possibly wrapped by a failed threaded task).
    - `check_times`: optional additional observation times to validate when
      `nonnegative_species=true`; interpolation can undershoot between steps.
    - additional keywords are forwarded to both solve phases

    Returns: (a pair)
    - the solution of the shared part of the trajectory
    - the solutions of the perturbed part of the trajectory
    """
    shared_kwargs = tail_kwargs = (; solver_kwargs...)
    nonnegative_species isa Bool || throw(ArgumentError("nonnegative_species must be Boolean."))
    indices = nothing
    shared_checks = tail_checks = ()
    if nonnegative_species
        indices = _species_state_indices(C, base_problem)
        _invalid_species(base_problem.u0, indices) && throw(IntegrationFailure("Invalid initial concentration"))
        if check_times !== nothing
            shared_checks, tail_checks = _split_save_times(check_times, base_problem.tspan[1], t_shared, t_unique)
        end
        existing_domain = get(shared_kwargs, :isoutofdomain, (u,p,t)->false)
        domain = let indices=indices, existing_domain=existing_domain
            (u,p,t) -> _invalid_species(u, indices) || existing_domain(u,p,t)
        end
        shared_kwargs = tail_kwargs = merge(shared_kwargs, (isoutofdomain=domain,))
    end
    if save_times !== nothing
        shared_times, tail_times = _split_save_times(save_times, base_problem.tspan[1], t_shared, t_unique)
        # Saving settings override problem defaults, but do not force integration steps.
        saving = (save_everystep=false, dense=false, save_start=true, save_end=true)
        shared_kwargs = merge(shared_kwargs, saving, (saveat=shared_times,))
        tail_kwargs = merge(tail_kwargs, saving, (saveat=tail_times,))
    end
    solutions = Array{Any}(undef, length(controls))
    shared_solution = solve(base_problem, algorithm; reltol=reltol, abstol=abstol, shared_kwargs...)
    nonnegative_species && _check_nonnegative_solution(shared_solution, indices, t_shared, shared_checks)
    
    problem = remake(base_problem, tspan=(t_shared, t_unique), u0=shared_solution.u[end], saveat=verbose ? true : where1, save_everystep=verbose)

    Threads.@threads for i in 1:length(controls)
        local_problem = _problem_with_controls(C, problem, controls[i])
        sol = solve(local_problem, algorithm; reltol=reltol, abstol=abstol, tail_kwargs...)
        nonnegative_species && _check_nonnegative_solution(sol, indices, t_unique, tail_checks)
        solutions[i] = sol
    end
    return (shared_solution, solutions)
end


function runp_SF_CPU(C, base_problem, parameter_sets, t_shared, t_unique, controls, reltol=1e-12, abstol=1e-12, verbose=true, where1=nothing)
    """
    More efficient implementation of the simulation when a step function is applied at a fixed time as input perturbation
    This version operates on parameter sets.

    Args:
    - `C`: the CRN object
    - `base_problem`: the base problem (in this way, we can avoid to repeat some unuseful computations)
    - `parameter_sets`: operate on multiple parameter sets
    - `t_shared`: the time up to which the trajectory is unperturbed (shared by all the simulations)
    - `t_unique`: the time up to which the trajectory is perturbed (NOTE: t_unique>t_shared)
    - `controls`: the list of controls to apply (arrays of values)
    - `reltol`: the relative tolerance
    - `abstol`: the absolute tolerance
    - `verbose`: whether to save the trajectory at each step
    - `where1`: where to save the trajectory (for the perturbed part)

    Returns: (a pair)
    - the solution of the shared part of the trajectory
    - the solutions of the perturbed part of the trajectory
    """
    
    out = Array{Any}(undef, length(parameter_sets))
    for j in 1:length(parameter_sets)
        # Stored solutions retain their problem's parameters. Give each candidate
        # its own mutable parameter storage before updating MTK's tunable vector.
        candidate_problem = remake(base_problem, p=deepcopy(base_problem.p))
        unperturbed_problem = update_problem_parameters!(candidate_problem, C, parameter_sets[j])
        unperturbed_solution = solve(unperturbed_problem, Tsit5(), reltol=reltol, abstol=abstol)
        solutions = Array{Any}(undef, length(controls))
        
        problem = remake(unperturbed_problem, tspan=(t_shared, t_unique), u0=unperturbed_solution.u[end], saveat=verbose ? true : where1, save_everystep=verbose)

        Threads.@threads for i in 1:length(controls)
            local_problem = _problem_with_controls(C, problem, controls[i])
            sol = solve(local_problem, Tsit5(), reltol=reltol, abstol=abstol)
            solutions[i] = sol
        end
        out[j] = (unperturbed_solution, solutions)
    end
    return out
end

### Other utilities

function vec2mat(v)
    """
    Convert a vector to a (1xN) matrix

    Args:
    - `v`: the vector

    Returns:
    - the matrix
    """
    return mapreduce(permutedims, vcat, v)
end

function sortAndFilterReactions(C, p, threshold)
    """
    Sort and filter the reactions based on a threshold.

    Args:
    - `C`: the CRN
    - `p`: the parameters
    - `threshold`: the threshold

    Returns:
    - the sorted and filtered reactions
    """
    indexes = findall((x) -> x>threshold, p).+1
    picked_reactions = reactions(C.crn)[indexes]

    order = sortperm(p[indexes.-1], rev=true)

    return (
        reaction_selection = [(p[indexes[i]-1], picked_reactions[i]) for i in order],
        filtered_parameters = [ x > threshold ? x : 0. for x in p ]
    )
end

### --- discarded functions --- ###

# function dictator(C, p)
#     dict = Dict()
#     for i in 1:length(C.parameters)
#         dict[C.parameters[i]] = p[i]
#     end
#     return dict
# end

# using ModelingToolkit

# function reorder(C, par_v)
#     dict = Dict()
#     for i in 1:length(ModelingToolkit.parameters(C.ext_ode))
#         dict[ModelingToolkit.parameters(C.ext_ode)[i]] = par_v[i]
#     end
#     out = []
#     for i in 1:length(C.parameters)
#         push!(out, dict[C.parameters[i]])
#     end
#     return out
# end


# function dictator_u(C, u)
#     dict = Dict()
#     for i in 1:length(C.species)
#         dict[C.species[i]] = u[i]
#     end
#     for i in 1:length(C.control)
#         dict[C.control[i]] = u[i+length(C.species)]
#     end

#     for i in 1:size(C.sensitivity_variables)[1]
#         for j in 1:size(C.sensitivity_variables)[2]
#             dict[C.sensitivity_variables[i,j]] = u[(i-1)*size(C.sensitivity_variables)[1]+j+length(C.species)+length(C.control)]
#         end
#     end
#     println(dict)
#     return dict
# end


# function V(basename, zzz)
#     """
#     Function to create a variable given a basename and a number/suffix

#     Args:
#     - basename: the base name of the variable
#     - zzz: the suffix of the variable

#     Returns:
#     - the variable
#     """
#     return Meta.parse("$(basename)_$(zzz)")
# end

### events and integration

# function make_perturbation_event_random_step_function(input, intensity)
#     """
#     Define a callback function for a pertubation event.

#     Args:
#     - `input`: the input to the system
#     - `intensity`: the intensity of the perturbation

#     Returns:
#     - the callback function
#     """
#     function perturb!(integrator, input = input, intensity = intensity)
#         integrator[:U] = max(0., input + (rand()*intensity-intensity/2) )
#     end
#     return perturb!
# end


# function integrate(prob, tspan, callback, when, algorithm, reltol=1e-8, abstol=1e-8, maxiters=100)
#     """
#     Integrate the problem with a callback function 
#     that will be called only halfway through the time span.

#     Args:
#     - `prob`: the ODE problem
#     - `tspan`: the time span
#     - `callback`: the callback function
#     - `when`: the time when the callback should be called
#     - `algorithm`: the algorithm to use Tsit5() 
#     - `reltol`: the relative tolerance
#     - `abstol`: the absolute tolerance
#     - `maxiters`: the maximum number of iterations

#     Returns:
#     - the result of the numerical integration
#     """
#     condition = when #[(tspan[2] - tspan[1])/2]
#     ps_cb = PresetTimeCallback(condition, callback)
#     sol = solve(prob, algorithm, reltol=reltol, abstol=abstol, callback=ps_cb, maxiters=maxiters)
# end

### parameters and variables

# function assemble_opt_parameters_and_varables(p, N)
#     """
#     Assemble the optimization parameters and variables.
#     It will return a 0. initial condition for all the species.

#     Args:
#     - `p`: the parameters
#     - `N`: the number of species

#     Returns:
#     - a named tuple with the parameters and the initial conditions (p, u0)
#     """
#     np = count_parameters(N)
#     p = Dict([Meta.parse(string("k_", i)) => p[i] for i in 1:np])
#     p = push!(p, Meta.parse("U") => 1.)
#     u0 = [Meta.parse(string("x_", i)) => 0. for i in 1:N]
#     return (p = p, u0 = u0)
# end
