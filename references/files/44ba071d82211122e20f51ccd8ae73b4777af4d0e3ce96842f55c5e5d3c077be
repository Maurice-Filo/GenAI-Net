using SimpleDiffEq


function sensitivity(C::CRN)
    """
    Computes the symbolic sensitivity matrics of a CRN

    Args:
    - `C`: the CRN model

    Returns:
    - the sensitivity matrix (symbolic)
    """

    # retrieve the CRN information
    ode, parameters = C.ode, C.parameters
    sensitivity_variables = C.sensitivity_variables
    species = C.species
    N = C.N

    S = Matrix{Num}(undef, N, length(parameters)) # d(X)/d(theta)
    J = Matrix{Num}(undef, N, N) # jacobian
    V = Matrix{Num}(undef, N, length(parameters)) # d(X)/(d(theta)dt)

    # Match each equation to its species; equation order is not a state map.
    D = Differential(C.time)
    rhs_by_lhs = Dict(Symbolics.unwrap(eq.lhs) => eq.rhs for eq in equations(ode))
    for i in 1:N
        rhs = rhs_by_lhs[Symbolics.unwrap(D(species[i]))]
        # sensitivity 3xnp
        for j in 1:length(parameters)
            S[i, j] = Symbolics.derivative(rhs, parameters[j])
        end
        # jacobian 3x3
        for j in 1:N
            J[i, j] = Symbolics.derivative(rhs, species[j])
        end
        # sensitivity variables 3xnp
        for j in 1:length(parameters)
            V[i, j] = sensitivity_variables[i,j] # eval(Meta.parse(string("ks_$(i)_$j")))
        end

    end
    return S + J*V
end
        

function make_sensitivity_ode(C::CRN)
    """
    Extend the ODE system with the sensitivity equations.

    Args:
    - `C`: the CRN model

    Returns:
    - the sensitivity ODE system
    """

    S = sensitivity(C)

    D = Differential(C.time)
    # convert to ODESystem
    eqs = Equation[]
    for i in 1:length(equations(C.ode))
        push!(eqs, equations(C.ode)[i])
    end
    # push!(eqs, D(C.control) ~ Num(0))
    for i in 1:size(S,1)
        for j in 1:size(S,2)
            # if isequal(S[i,j], Num(0))
            #     continue
            # end
            push!(eqs, D(C.sensitivity_variables[i,j]) ~ S[i,j])
        end
    end
    sensitivity_unknowns = [ModelingToolkit.unknowns(C.ode); vec(C.sensitivity_variables)]
    @named senesitivity_ode = System(eqs, C.time, unique(sensitivity_unknowns), ModelingToolkit.parameters(C.ode))
    senesitivity_ode = complete(senesitivity_ode)
    return senesitivity_ode
end

function add_control_equations(C::CRN, controls)
    """
    Extends the ODE system with the control equations.

    Args:
    - `C`: the CRN model
    - `controls`: the list of control variables

    Returns:
    - the ODE system with the control equations
    """

    eqs = Equation[]
    for i in 1:length(equations(C.ode))
        push!(eqs, equations(C.ode)[i])
    end

    D = Differential(C.time)

    for c in controls
        push!(eqs, D(c) ~ Num(0))
    end

    control_unknowns = [ModelingToolkit.unknowns(C.ode); controls]
    @named control_ode = System(eqs, C.time, unique(control_unknowns), ModelingToolkit.parameters(C.ode))
    control_ode = complete(control_ode)
    return control_ode

end


function sensitivity_from_ode(C::CRN, sol, t) 
    """
    Compute the sensitivity matrix at time t.

    Args:
    - `ode`: the ODE system
    - `sol`: the solution of the ODE

    Returns: 
    - the sensitivity matrix
    """
    # Request symbolic variables in column-major order; the compiled solver may
    # store them in a different order or reconstruct them as observed variables.
    vars = [C.sensitivity_variables[i, j]
            for j in 1:C.number_of_parameters for i in 1:C.N]
    values = sol(t; idxs=vars)
    return reshape(values, C.N, C.number_of_parameters)
end

function _show_gd_progress(gd_options)
    return hasproperty(gd_options, :show_progress) && gd_options.show_progress
end

function _print_gd_progress(show_progress, iteration, total_iterations, loss)
    if !show_progress
        return nothing
    end

    interval = max(1, total_iterations ÷ 100)
    if iteration != 1 && iteration != total_iterations && iteration % interval != 0
        return nothing
    end

    width = 30
    filled = round(Int, width * iteration / total_iterations)
    bar = repeat("#", filled) * repeat("-", width - filled)
    pct = round(100 * iteration / total_iterations; digits=1)
    print("\rGD [$bar] $iteration/$total_iterations ($pct%) loss=$loss")
    flush(stdout)
    if iteration == total_iterations
        println()
    end
    return nothing
end

function _check_gd_tape_checkpoint(tape_checkpoint)
    required_fields = (:loss_tape, :parameter_tape, :gradient_tape, :optimizer_tape)
    if tape_checkpoint !== nothing && !all(field -> hasproperty(tape_checkpoint, field), required_fields)
        throw(ArgumentError("tape_checkpoint must be `nothing` or a result returned by symbolic_gradient_descent."))
    end
    return nothing
end

function symbolic_gradient_descent(p0, C, gd_options, gd_perturbation_options, tape_checkpoint=nothing, dt=0.1)
    """

    Perform a symbolic gradient descent on the parameters of a CRN model.

    Args:
    - `p0`: the initial parameters
    - `C`: the CRN model
    - `gd_options`: the gradient descent options
    - - `n_iter`: the number of iterations
    - - `verbose`: whether to record the loss and the parameters at each iteration
    - - `show_progress`: whether to print progress during optimization (optional)
    - - `use_random_perturbation`: whether to use random perturbations
    - - `use_pruning_heuristic`: whether to use a pruning heuristic
    - - `use_log_rates`: optimize positive rates in log space (optional, default false; requires pruning disabled)
    - - `clip_value`: the value to clip the gradient (nothing for no clipping)
    - - `use_gradient_normalization`: whether to normalize the gradient
    - - `use_gradient_noise`: whether to add noise to the gradient
    - - `alpha`: the base learning rate
    - - `use_adam`: whether to use adam 
    - - `use_adagrad`: whether to use adagrad (overrides use_adam, standard GD is the default)
    - - `gradient_backend`: `:forward` (default), or `AdjointGradient(...)` with SciMLSensitivity loaded
    - - `save_loss_times`: save only loss observation times and endpoints for forward sensitivities (optional, default false)
    - - `nonnegative_species`: reject negative concentration steps and observations, without constraining sensitivities (forward only, default false)
    - `gd_perturbation_options`: the perturbation options
    - - `t0`: final time of the unperturbed trajectory
    - - `t1`: final time of the perturbed trajectory
    - - `loss_fun`: the loss function (wrapped in loss_wrapper)
    - - `input`: the input (initial control)
    - - `perturbation_list`: the list of perturbations (if random pertubations sample U(0,perturbation_list[i]) around the input)
    - `tape_checkpoint` (optional): continue writing on previosly defined output tapes
    - `dt`: the time step for the ODE solver (default 0.1)

    # TODO you might also wanto to save the state of the optimizer for checkpointing. (not needed)

    Returns:
    - a named tuple:
    - - `parameters`: the optimized parameters
    # if verbose is false, the following fields are `nothing`
    - - `loss_tape`: the loss at each iteration
    - - `parameter_tape`: the parameters at each iteration
    - - `gradient_tape`: the gradient in optimization coordinates (log rates when enabled)
    - - `optimizer_tape`: signed proposed steps in optimization coordinates, before projection
    """

    tspan = (gd_perturbation_options.t0, gd_perturbation_options.t1)
    loss_fun = gd_perturbation_options.loss_fun 
    _check_gd_tape_checkpoint(tape_checkpoint)

    # output data structures
    grad_history_ada = vec(zeros(C.number_of_parameters))
    momentum_adam = vec(zeros(C.number_of_parameters))
    velocity_adam = vec(zeros(C.number_of_parameters))
    non_pruned_parameters = vec(ones(C.number_of_parameters)) # implement heuristic to strongly prune parameters
    if gd_options.use_pruning_heuristic
        non_pruned_parameters = (p0 .> 0.0001)
    end

    use_log_rates = hasproperty(gd_options, :use_log_rates) && gd_options.use_log_rates
    if use_log_rates
        all(k -> isfinite(k) && k >= 0, p0) ||
            throw(ArgumentError("Log-rate optimization requires finite, nonnegative rates."))
        gd_options.use_pruning_heuristic &&
            throw(ArgumentError("Disable pruning for fixed-topology log-rate refinement."))
    end

    # Fixed for this refinement call; exact zeros remain absent in log mode.
    active_parameters = p0 .> 0
    theta = zeros(length(p0))
    if use_log_rates
        theta[active_parameters] .= log.(p0[active_parameters])
    end

    # setup opt problem
    gradient_evaluator = _gd_gradient_backend(gd_options, C, p0, gd_perturbation_options)
    forward_solve_kwargs = gradient_evaluator === nothing ? _gd_forward_solve_kwargs(gd_options, loss_fun) : NamedTuple()
    base_problem = nothing
    if gradient_evaluator === nothing
        C.ext_ode = complete(C.ext_ode)
        base_problem = SynthEvo.make_base_problem(C, C.ext_ode, [0. for _ in 1:(length(C.species) + length(C.sensitivity_variables))], [gd_perturbation_options.input], p0, gd_perturbation_options.t0, true, dt)
    end

    if gd_options.verbose
        if tape_checkpoint === nothing
            loss_tape = []
            # loss_tape_array = [] # TODO: currently unsupported
            parameter_tape = []
            gradient_tape = []
            optimizer_tape = []
            push!(parameter_tape, p0)
            push!(gradient_tape, zeros(C.number_of_parameters))
            push!(optimizer_tape, zeros(C.number_of_parameters))
        else
            loss_tape = tape_checkpoint.loss_tape
            # loss_tape_array = tape_checkpoint.loss_tape_array
            parameter_tape = tape_checkpoint.parameter_tape
            gradient_tape = tape_checkpoint.gradient_tape
            optimizer_tape = tape_checkpoint.optimizer_tape
        end
    end

    show_progress = _show_gd_progress(gd_options)

    for iteration in 1:gd_options.n_iter
        gradient = zeros(C.number_of_parameters) # zero the gradient
        if gd_options.verbose
            loss_tape = push!(loss_tape, 0.)
            # loss_tape_array = push!(loss_tape_array, zeros(gd_loss_options.n_losses))
        end

        # prepare perturbations
        perturbation_list = nothing
        if gd_options.use_random_perturbation
            # here .perturbation_list contains the mean values of the perturbations
            perturbation_list = perturbation_events(gd_perturbation_options.input, gd_perturbation_options.perturbation_list)
        else
            perturbation_list = gd_perturbation_options.perturbation_list
        end
            
        # compute trajectories

        if gradient_evaluator === nothing
            problem = update_problem_parameters!(base_problem, C, p0)
            shared_solution, solutions = run_SF_CPU(C, problem, gd_perturbation_options.t0, gd_perturbation_options.t1, perturbation_list, 1e-5, 1e-5, true, 0.01; forward_solve_kwargs...)
            outs = []
            for i in eachindex(solutions)
                sol = merge_solutions(shared_solution, solutions, i, gd_perturbation_options.t0)
                push!(outs, eval_loss(C, loss_fun, p0, sol, true))
            end
            iter_loss = sum(out.loss for out in outs)/length(gd_perturbation_options.perturbation_list)
            gradient = sum(out.gradient for out in outs)/length(gd_perturbation_options.perturbation_list)
        else
            out = gradient_evaluator(p0, perturbation_list)
            iter_loss, gradient = out.loss, out.gradient
        end
        if gd_options.verbose
            loss_tape[end] = iter_loss
        end
        
        # Convert dL/dk to dL/dtheta before clipping and normalization.
        if use_log_rates
            gradient = p0 .* gradient
            gradient[.!active_parameters] .= 0.0
        end

        # pruning
        if gd_options.use_pruning_heuristic 
            gradient = gradient .* non_pruned_parameters
        end

        # clipping
        if gd_options.clip_value !== nothing
            gradient = clamp.(gradient, -gd_options.clip_value, gd_options.clip_value)
        end

        # normalization
        if gd_options.use_gradient_normalization
            m = maximum(abs.(gradient))
            if m > 1.
                gradient /= m
            end
        end

        # noise
        if gd_options.use_gradient_noise
            # add some noise to the gradient
            max_gradient = maximum(abs.(gradient))
            gradient = gradient + max_gradient*gd_options.fraction_gradient_noise.*randn(length(gradient)) .- max_gradient/2*gd_options.fraction_gradient_noise 
        end

        # Noise must not reactivate absent reactions.
        if use_log_rates
            gradient[.!active_parameters] .= 0.0
        end

        # Each optimizer produces a signed step to subtract exactly once.
        if gd_options.use_adagrad
            lr = adagrad_update_get_coefficient(p0, gradient, grad_history_ada, gd_options.alpha)
            step = lr .* gradient
        elseif gd_options.use_adam
            step = ADAM_update_get_coefficient(
                p0, gradient, momentum_adam, velocity_adam,
                gd_options.alpha, iteration,
                gd_options.ADAM_beta1, gd_options.ADAM_beta2, 1e-8,
            )
        else
            step = gd_options.alpha .* gradient
        end

        if gd_options.verbose
            push!(optimizer_tape, copy(step))
        end

        if use_log_rates
            next_theta = copy(theta)
            next_theta[active_parameters] .-= step[active_parameters]
            next_rates = exp.(next_theta[active_parameters])
            next_p = float.(p0)
            next_p[active_parameters] .= next_rates
            # Check after conversion too (e.g. Float64 exp results into Float32 rates).
            all(k -> isfinite(k) && k > 0, next_p[active_parameters]) ||
                throw(ArgumentError("Log-rate step overflowed or underflowed; reduce alpha."))
            theta = next_theta
        else
            next_p = max.(0.0, p0 - step)
            if gd_options.use_pruning_heuristic
                next_p .*= non_pruned_parameters
                non_pruned_parameters = next_p .> 0.0001
            end
        end
        p0 = next_p
        
        # store results
        if gd_options.verbose
            push!(parameter_tape, p0)
            push!(gradient_tape, gradient)
        end
        _print_gd_progress(show_progress, iteration, gd_options.n_iter, iter_loss)
    end

    if !gd_options.verbose
        return (
            parameters = p0,
            loss_tape = nothing,
            # loss_tape_array = nothing,
            parameter_tape = nothing,
            gradient_tape = nothing,
            optimizer_tape = nothing
        )
    else
        return (
            parameters = p0,
            loss_tape = loss_tape,
            # loss_tape_array = loss_tape_array,
            parameter_tape = parameter_tape,
            gradient_tape = gradient_tape,
            optimizer_tape = optimizer_tape
        )
    end
end

function joint_jacobian(i, j, jac, initial_conditions)
    """
    Compute the (value of the) joint jacobian (derivative of eq i w.r.t. species j) 
    of a CRN model.

    Args:
    - `i`: the index of the equation
    - `j`: the index of the species
    - `jac`: the jacobian
    - `initial_conditions`: the initial conditions
    """
    A_ij = substitute(jac[i, j], initial_conditions)
    return A_ij
end

function compute_homeostatic_coefficient(C, pars, input0, input1, t0, t1)
    """
    Compute the homeostatic coefficient of a CRN model.

    Args:
    - `C`: the CRN model
    - `pars`: the parameters
    - `input0`: the initial input
    - `input1`: the final input
    - `t0`: the initial time
    - `t1`: the final time

    NOTE: this procedure is very inefficient for multiple calls 
    as it requires multiple symbolic substitutions. It can be easily optimized if needed.

    Returns:
    - the homeostatic coefficient (and its components as a named tuple)
    - - `coefficient`: the homeostatic coefficient
    - - `A_21`: the A_21 matrix
    - - `A_32`: the A_32 matrix
    - - `A_22`: the A_22 matrix
    - - `A_31`: the A_31 matrix
    - - `A_22_A_31`: the A_22*A_31 matrix
    - - `A_21_A_32`: the A_21*A_32 matrix
    """
        
    opt_pars_v = pars
    opt_pars_l = Dict()
    for i in 1:length(opt_pars_v)
        opt_pars_l[C.parameters[i]] = opt_pars_v[i]
    end

    # get jacobian
    jac = Symbolics.substitute(calculate_jacobian(C.ode), (opt_pars_l))

    # simulate
    base_problem = SynthEvo.make_base_problem(C, C.ode, [0 for _ in 1:C.N], [input0], pars, t0, true, 0.1)
    shared_solution, solutions = SynthEvo.run_SF_CPU(C, base_problem, t0, t1, [input1], 1e-5, 1e-5, true, 0.25)
    sol = SynthEvo.merge_solutions(shared_solution, solutions, 1, t0)
                
    # prepare dictionaries for substitution
    steady_state_after_perturbation = sol(t1)[1:C.N]
    steady_state_after_perturbation = [
        C.species[i] => steady_state_after_perturbation[i] for i in 1:C.N
    ]

    # substitute
    A_21 = joint_jacobian(2, 1, jac, steady_state_after_perturbation)
    A_32 = joint_jacobian(3, 2, jac, steady_state_after_perturbation)
    A_22 = joint_jacobian(2, 2, jac, steady_state_after_perturbation)
    A_31 = joint_jacobian(3, 1, jac, steady_state_after_perturbation)

    return (
        coefficient = A_22*A_31 - A_21*A_32,
        A_21 = A_21,
        A_32 = A_32,
        A_22 = A_22,
        A_31 = A_31,
        A_22_A_31 = A_22*A_31,
        A_21_A_32 = A_21*A_32
    )
end


function _gd_forward_solve_kwargs(gd_options, loss)
    enabled = hasproperty(gd_options, :save_loss_times) ? gd_options.save_loss_times : false
    enabled isa Bool || throw(ArgumentError("save_loss_times must be Boolean."))
    nonnegative = hasproperty(gd_options, :nonnegative_species) ? gd_options.nonnegative_species : false
    nonnegative isa Bool || throw(ArgumentError("nonnegative_species must be Boolean."))
    kwargs = enabled ? (save_times=loss.times,) : NamedTuple()
    return nonnegative ? merge(kwargs, (nonnegative_species=true, check_times=loss.times)) : kwargs
end

function symbolic_gradient_descent_with_unavoidable_perturbations(p0, C, gd_options, gd_perturbation_options, freezed_parameters, unavoidable_perturbations, tape_checkpoint=nothing, dt=0.1)
    """

    Perform a symbolic gradient descent on the parameters of a CRN model.

    Args:
    - `p0`: the initial parameters
    - `C`: the CRN model
    - `gd_options`: the gradient descent options
    - - `n_iter`: the number of iterations
    - - `verbose`: whether to record the loss and the parameters at each iteration
    - - `use_random_perturbation`: whether to use random perturbations
    - - `use_pruning_heuristic`: whether to use a pruning heuristic
    - - `use_log_rates`: optimize positive rates in log space (optional, default false; requires pruning disabled)
    - - `save_loss_times`: save only loss observation times and endpoints for forward sensitivities (optional, default false)
    - - `nonnegative_species`: reject negative concentration steps and observations, without constraining sensitivities (forward only, default false)
    - - `clip_value`: the value to clip the gradient (nothing for no clipping)
    - - `use_gradient_normalization`: whether to normalize the gradient
    - - `use_gradient_noise`: whether to add noise to the gradient
    - - `alpha`: the base learning rate
    - - `use_adam`: whether to use adam 
    - - `use_adagrad`: whether to use adagrad (overrides use_adam, standard GD is the default)
    - `gd_perturbation_options`: the perturbation options
    - - `t0`: final time of the unperturbed trajectory
    - - `t1`: final time of the perturbed trajectory
    - - `loss_fun`: the loss function (wrapped in loss_wrapper)
    - - `input`: the input (initial control)
    - - `perturbation_list`: the list of perturbations (if random pertubations sample U(0,perturbation_list[i]) around the input)
    - freezed_parameters: a binary mask of parameters that should not be updated, in the same order as `p0`
    - unavoidable_perturbations: the perturbations (values) that should be applied to the frozen parameters (default nothing)
    - `tape_checkpoint` (optional): continue writing on previosly defined output tapes
    - `dt`: the time step for the ODE solver (default 0.1)
    


    # TODO you might also wanto to save the state of the optimizer for checkpointing. (not needed)

    Returns:
    - a named tuple:
    - - `parameters`: the optimized parameters
    # if verbose is false, the following fields are `nothing`
    - - `loss_tape`: the loss at each iteration
    - - `parameter_tape`: the parameters at each iteration
    - - `gradient_tape`: the gradient in optimization coordinates (log rates when enabled)
    - - `optimizer_tape`: signed proposed steps in optimization coordinates, before projection
    """

    tspan = (gd_perturbation_options.t0, gd_perturbation_options.t1)
    loss_fun = gd_perturbation_options.loss_fun 
    _check_gd_tape_checkpoint(tape_checkpoint)
    if freezed_parameters === nothing
        throw(ArgumentError("freezed_parameters must be a parameter mask vector for unavoidable perturbations."))
    end
    if length(freezed_parameters) != length(p0) ||
       !all(x -> x == 0 || x == 1, freezed_parameters)
        throw(ArgumentError("freezed_parameters must be a binary mask with the same length and order as p0."))
    end
    if unavoidable_perturbations isa Number
        throw(ArgumentError("unavoidable_perturbations must be an iterable of perturbation values, e.g. [0., 1., 2., 4.]."))
    end
    show_progress = _show_gd_progress(gd_options)

    # output data structures
    grad_history_ada = vec(zeros(C.number_of_parameters))
    momentum_adam = vec(zeros(C.number_of_parameters))
    velocity_adam = vec(zeros(C.number_of_parameters))
    non_pruned_parameters = vec(ones(C.number_of_parameters)) # implement heuristic to strongly prune parameters
    if gd_options.use_pruning_heuristic
        non_pruned_parameters = (p0 .> 0.0001)
    end

    use_log_rates = hasproperty(gd_options, :use_log_rates) && gd_options.use_log_rates
    if use_log_rates
        all(k -> isfinite(k) && k >= 0, p0) ||
            throw(ArgumentError("Log-rate optimization requires finite, nonnegative rates."))
        gd_options.use_pruning_heuristic &&
            throw(ArgumentError("Disable pruning for fixed-topology log-rate refinement."))
    end

    # Fixed for this refinement call; exact zeros remain absent in log mode.
    frozen_parameters = freezed_parameters .== 1
    active_parameters = (p0 .> 0) .& .!frozen_parameters
    theta = zeros(length(p0))
    if use_log_rates
        theta[active_parameters] .= log.(p0[active_parameters])
    end

    # setup opt problem
    
    gradient_evaluator = _gd_gradient_backend(gd_options, C, p0, gd_perturbation_options)
    forward_solve_kwargs = gradient_evaluator === nothing ? _gd_forward_solve_kwargs(gd_options, loss_fun) : NamedTuple()
    base_problem = gradient_evaluator === nothing ?
        SynthEvo.make_base_problem(C, C.ext_ode, [0. for _ in 1:(length(C.species) + length(C.sensitivity_variables))], [gd_perturbation_options.input], p0, gd_perturbation_options.t0, true, dt) : nothing

    if gd_options.verbose
        if tape_checkpoint === nothing
            loss_tape = []
            # loss_tape_array = [] # TODO: currently unsupported
            parameter_tape = []
            gradient_tape = []
            optimizer_tape = []
            push!(parameter_tape, p0)
            push!(gradient_tape, zeros(C.number_of_parameters))
            push!(optimizer_tape, zeros(C.number_of_parameters))
        else
            loss_tape = tape_checkpoint.loss_tape
            # loss_tape_array = tape_checkpoint.loss_tape_array
            parameter_tape = tape_checkpoint.parameter_tape
            gradient_tape = tape_checkpoint.gradient_tape
            optimizer_tape = tape_checkpoint.optimizer_tape
        end
    end

    for iteration in 1:gd_options.n_iter

        if gd_options.verbose
            loss_tape = push!(loss_tape, 0.)
            # loss_tape_array = push!(loss_tape_array, zeros(gd_loss_options.n_losses))
        end

        # prepare perturbations
        perturbation_list = nothing
        if gd_options.use_random_perturbation
            # here .perturbation_list contains the mean values of the perturbations
            perturbation_list = perturbation_events(gd_perturbation_options.input, gd_perturbation_options.perturbation_list)
        else
            perturbation_list = gd_perturbation_options.perturbation_list
        end

        # compute trajectories
        gradient = zeros(C.number_of_parameters) # zero the gradient
        loss = 0.
        for frozen_p_perturbation in unavoidable_perturbations
            p_hat = p0 .* (1 .- freezed_parameters) + (freezed_parameters .* frozen_p_perturbation) # add noise to the freezed parameters

            if gradient_evaluator === nothing
                problem = update_problem_parameters!(base_problem, C, p_hat)
                shared_solution, solutions = run_SF_CPU(C, problem, gd_perturbation_options.t0, gd_perturbation_options.t1, perturbation_list, 1e-5, 1e-5, true, 0.01; forward_solve_kwargs...)
                outs = []
                for i in eachindex(solutions)
                    sol = merge_solutions(shared_solution, solutions, i, gd_perturbation_options.t0)
                    push!(outs, eval_loss(C, loss_fun, p_hat, sol, true))
                end
                loss += sum(out.loss for out in outs)/length(gd_perturbation_options.perturbation_list)
                gradient += sum(out.gradient for out in outs)/length(gd_perturbation_options.perturbation_list)
            else
                out = gradient_evaluator(p_hat, perturbation_list)
                loss += out.loss
                gradient += out.gradient
            end
        end
        # compute average loss/grad on the unavoidable perturbations
        gradient /= length(unavoidable_perturbations)
        loss /= length(unavoidable_perturbations)

        if gd_options.verbose
            loss_tape[end] += loss
        end
        
        # Convert dL/dk to dL/dtheta before clipping and normalization.
        if use_log_rates
            gradient = p0 .* gradient
            gradient[.!active_parameters] .= 0.0
        end

        gradient[frozen_parameters] .= 0.0

        # pruning
        if gd_options.use_pruning_heuristic 
            gradient = gradient .* non_pruned_parameters
        end

        # clipping
        if gd_options.clip_value !== nothing
            gradient = clamp.(gradient, -gd_options.clip_value, gd_options.clip_value)
        end

        # normalization
        if gd_options.use_gradient_normalization
            m = maximum(abs.(gradient))
            if m > 1.
                gradient /= m
            end
        end

        # noise
        if gd_options.use_gradient_noise
            # add some noise to the gradient
            max_gradient = maximum(abs.(gradient))
            gradient = gradient + max_gradient*gd_options.fraction_gradient_noise.*randn(length(gradient)) .- max_gradient/2*gd_options.fraction_gradient_noise 
        end

        # Noise must not reactivate absent reactions.
        if use_log_rates
            gradient[.!active_parameters] .= 0.0
        end

        gradient[frozen_parameters] .= 0.0

        # Each optimizer produces a signed step to subtract exactly once.
        if gd_options.use_adagrad
            lr = adagrad_update_get_coefficient(p0, gradient, grad_history_ada, gd_options.alpha)
            step = lr .* gradient
        elseif gd_options.use_adam
            step = ADAM_update_get_coefficient(
                p0, gradient, momentum_adam, velocity_adam,
                gd_options.alpha, iteration,
                gd_options.ADAM_beta1, gd_options.ADAM_beta2, 1e-8,
            )
        else
            step = gd_options.alpha .* gradient
        end

        if gd_options.verbose
            push!(optimizer_tape, copy(step))
        end
        
        if use_log_rates
            next_theta = copy(theta)
            next_theta[active_parameters] .-= step[active_parameters]
            next_rates = exp.(next_theta[active_parameters])
            next_p = float.(p0)
            next_p[active_parameters] .= next_rates
            # Check after conversion too (e.g. Float64 exp results into Float32 rates).
            all(k -> isfinite(k) && k > 0, next_p[active_parameters]) ||
                throw(ArgumentError("Log-rate step overflowed or underflowed; reduce alpha."))
            theta = next_theta
        else
            next_p = max.(0.0, p0 - step)
            if gd_options.use_pruning_heuristic
                next_p .*= non_pruned_parameters
                non_pruned_parameters = next_p .> 0.0001
            end
        end
        # Preserve frozen rates exactly, including when pruning is enabled.
        next_p[frozen_parameters] .= p0[frozen_parameters]
        p0 = next_p
        
        # store results
        if gd_options.verbose
            push!(parameter_tape, p0)
            push!(gradient_tape, gradient)
        end
        _print_gd_progress(show_progress, iteration, gd_options.n_iter, loss)
    end

    if !gd_options.verbose
        return (
            parameters = p0,
            loss_tape = nothing,
            # loss_tape_array = nothing,
            parameter_tape = nothing,
            gradient_tape = nothing,
            optimizer_tape = nothing
        )
    else
        return (
            parameters = p0,
            loss_tape = loss_tape,
            # loss_tape_array = loss_tape_array,
            parameter_tape = parameter_tape,
            gradient_tape = gradient_tape,
            optimizer_tape = optimizer_tape
        )
    end
end
