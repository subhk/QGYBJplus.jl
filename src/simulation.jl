"""High-level composition-first model initialization and simulation lifecycle."""

using Printf

_model(model::QGYBJModel) = model
_model(simulation::Simulation) = simulation.model

_runtime(model::QGYBJModel) = model.runtime

architecture(simulation::Simulation) = architecture(simulation.model)
_time_step(simulation::Simulation) = simulation.timestepper.Δt
_advect_model_particles!(::Nothing, model::QGYBJModel, Δt, time; kwargs...) = nothing
_record_particle_velocity!(::Nothing, model::QGYBJModel, time) = nothing
_align_particle_time!(::Nothing, time, Δt) = nothing

_maybe_integer(value) = isinteger(value) ? Int(value) : value

function _prettytime_units(seconds)
    seconds < 1e-9 && return seconds, "seconds"
    seconds < 1e-6 && return seconds * 1e9, "ns"
    seconds < 1e-3 && return seconds * 1e6, "μs"
    seconds < 1 && return seconds * 1e3, "ms"
    seconds < 60 && return seconds, seconds == 1 ? "second" : "seconds"
    if seconds < 3600
        value = _maybe_integer(seconds / 60)
        return value, value == 1 ? "minute" : "minutes"
    elseif seconds < 86400
        value = _maybe_integer(seconds / 3600)
        return value, value == 1 ? "hour" : "hours"
    else
        value = _maybe_integer(seconds / 86400)
        return value, value == 1 ? "day" : "days"
    end
end

function _prettytime(seconds::Real)
    iszero(seconds) && return "0 seconds"
    seconds < 1e-9 && return @sprintf("%.3e seconds", seconds)

    value, units = _prettytime_units(_maybe_integer(seconds))
    return isinteger(value) ?
           @sprintf("%d %s", value, units) :
           @sprintf("%.3f %s", value, units)
end

"""
Whether the clock is still short of `stop_time`. A clock within a millionth
of a step of it has reached it: the time `t₀ + nΔt` carries rounding, and an
exact multiple of the step must not take one step more.
"""
function _before_stop_time(simulation::Simulation)
    stop_time = simulation.stop_time
    stop_time === nothing && return true
    return !_deadline_reached(simulation.clock.time, stop_time,
                              _time_step(simulation))
end

_nonfinite(value) = !isfinite(value)

"""Sum of the absolute real and imaginary parts; non-finite when an entry is."""
_l1_norm(array) = sum(value -> abs(real(value)) + abs(imag(value)), array)

"""Error when q, B, or ψ holds a NaN or an Inf."""
function _check_finite_state(fields::ModelFields)
    bad = any(_nonfinite, fields.q) ||
          any(_nonfinite, fields.B) ||
          any(_nonfinite, fields.psi)
    bad && error("non-finite value detected in the model state")
    return nothing
end

function _check_termination_conditions!(simulation::Simulation)
    model = simulation.model
    runtime = model.runtime
    fields = model.fields
    # This runs every step, so a healthy state costs one reduction per field.
    # A NaN or Inf makes its field's sum non-finite, and since the inverse
    # transform is ψ = Σ ψ̂ e^{ik·x} / (nx ny), Σ|ψ̂| / (nx ny) bounds max |ψ|.
    # The exact checks, with a transform of ψ, run only when these allow a
    # failure.
    nx, ny, _ = model.grid.size
    sums = (_l1_norm(fields.q), _l1_norm(fields.B), _l1_norm(fields.psi))
    all(isfinite, sums) || _check_finite_state(fields)
    last(sums) / (nx * ny) <= 1e10 && return simulation

    # Borrow from the runtime scratch pool rather than writing into the FFT
    # plan's own work arrays: this check must not allocate a grid-sized
    # physical field.
    maximum_psi = with_scratch(runtime.workspace) do
        psi_physical = scratch_physical(runtime.workspace, fields.psi, runtime.plans)
        fft_backward!(psi_physical, fields.psi, runtime)
        maximum(abs, psi_physical)
    end
    maximum_psi <= 1e10 || error(
        "solution appears to be blowing up (max |psi| = $maximum_psi)")
    return simulation
end

"""
Spectral wave velocity `LA` of `fields` stored in `LA`: `B` itself for the
original YBJ formulation, `B + kₕ²A/4` otherwise (`B = L⁺A = LA - kₕ²A/4`).
"""
function _spectral_wave_velocity!(LA, fields::ModelFields, model::QGYBJModel)
    formulation = model.physics.formulation
    if formulation isa YBJ
        copyto!(LA, fields.B)
    else
        geometry = model.runtime.geometry
        # The weight in the fields' precision keeps single-precision kernels single.
        weight = real(eltype(LA))(Operators._wave_velocity_weight(formulation))
        launch!(Operators._wave_velocity_kernel!, LA, size(LA),
                LA, fields.B, fields.A, geometry.kx, geometry.ky, weight)
    end
    return LA
end

function _progress_maxima(model::QGYBJModel)
    runtime = model.runtime

    # Recover the physical wave velocity LA from pooled scratch.
    return with_scratch(runtime.workspace) do
        _progress_maxima(model, runtime)
    end
end

function _progress_maxima(model::QGYBJModel, runtime)
    fields = model.fields
    LA = scratch_like(runtime.workspace, fields.B)
    _spectral_wave_velocity!(LA, fields, model)
    fft_backward!(LA, LA, runtime)
    return (
        wave_speed=maximum(abs, LA),
        flow_speed=mapreduce(hypot, max, fields.u, fields.v),
    )
end

function _print_detailed_progress(
    simulation::Simulation, run_wall_start::UInt64)

    maxima = _progress_maxima(simulation.model)
    wall_time = 1e-9 * (time_ns() - run_wall_start)
    @printf(stdout,
        "Iteration: %04d, time: %s, Δt: %s, max(|LA|) = %.3e m s⁻¹, max(|uₕ|) = %.3e m s⁻¹, wall time: %s\n",
        simulation.clock.iteration,
        _prettytime(simulation.clock.time),
        _prettytime(_time_step(simulation)),
        maxima.wave_speed,
        maxima.flow_speed,
        _prettytime(wall_time),
    )
    flush(stdout)
    return simulation
end

function _assert_mutable(owner::QGYBJModel)
    owner.runtime.finalized && error("cannot modify a finalized model")
    return owner
end

function _assert_mutable(simulation::Simulation)
    state = simulation.state
    if state === Running
        throw(InvalidStateException(
            "cannot modify a running simulation", :running))
    elseif state === Failed
        throw(InvalidStateException(
            "cannot modify a failed simulation", :failed))
    elseif state === Finalized
        throw(InvalidStateException(
            "cannot modify a finalized simulation", :finalized))
    end
    simulation.model.runtime.finalized &&
        throw(InvalidStateException(
            "model runtime has been finalized", :finalized))
    return simulation
end

"""The settings that `run!` keywords may change, to restore if one is rejected."""
_run_settings(simulation::Simulation) =
    (Δt=simulation.timestepper.Δt, stop_time=simulation.stop_time,
     stop_iteration=simulation.stop_iteration, options=copy(simulation.run_options))

function _restore_run_settings!(simulation::Simulation, saved)
    simulation.timestepper.Δt = saved.Δt
    simulation.stop_time = saved.stop_time
    simulation.stop_iteration = saved.stop_iteration
    simulation.run_options = saved.options
    return simulation
end

function _configure_time_stepping!(simulation::Simulation;
    Δt=nothing, stop_time=nothing, stop_iteration=nothing)

    if Δt !== nothing
        value = _time_value(Δt)
        isfinite(value) && value > zero(value) ||
            throw(ArgumentError("Δt must be finite and positive (got $Δt)"))
        simulation.timestepper.Δt = value
    end

    if stop_iteration !== nothing && stop_time !== nothing
        throw(ArgumentError(
            "pass stop_time or stop_iteration, not both " *
            "(got stop_time=$stop_time, stop_iteration=$stop_iteration)"))
    end

    if stop_iteration !== nothing
        stop_iteration > 0 || throw(ArgumentError("stop_iteration must be positive"))
        simulation.stop_iteration = Int(stop_iteration)
        simulation.stop_time = nothing
    elseif stop_time !== nothing
        value = _time_value(stop_time)
        isfinite(value) && value > zero(value) ||
            throw(ArgumentError(
                "stop_time must be finite and positive (got $stop_time)"))
        simulation.stop_time = value
        simulation.stop_iteration = nothing
    elseif simulation.stop_iteration === nothing && simulation.stop_time === nothing
        simulation.stop_iteration = 1000
    end

    return simulation
end

_saves_psi(fields) = any(field -> field in (:ψ, :psi, :q, :flow), fields)
_saves_waves(fields) = any(field -> field in (:waves, :wave, :B, :A), fields)

function _schedule_in_seconds(schedule, Δt)
    schedule === nothing && return nothing
    schedule isa TimeInterval && return schedule.interval
    schedule isa IterationInterval && return schedule.interval * Δt
    throw(ArgumentError("schedule must be a TimeInterval or IterationInterval"))
end

function _configure_output!(simulation::Simulation; output=nothing,
    diagnostics=nothing, verbose=nothing)

    options = simulation.run_options
    verbose !== nothing && (options.verbose = verbose)

    if output === false
        options.output = false
        # A diagnostics schedule then writes beneath the default directory,
        # not beneath the path of an earlier output.
        options.output_dir = _DEFAULT_OUTPUT_DIR
    elseif output !== nothing
        output isa NetCDFOutput ||
            throw(ArgumentError("output must be a NetCDFOutput or false"))
        options.output = output
        options.output_dir = output.path
        interval = _schedule_in_seconds(output.schedule, _time_step(simulation))
        options.save_interval = interval === nothing ? options.save_interval : interval
        options.save_psi = _saves_psi(output.fields)
        options.save_waves = _saves_waves(output.fields)
        options.save_velocities = output.velocities || :velocities in output.fields
    end

    diagnostic_schedule = diagnostics isa EnergyDiagnosticsOutput ?
                          diagnostics.schedule : diagnostics
    if diagnostics === false
        options.diagnostics = false
    elseif diagnostics isa EnergyDiagnosticsOutput
        options.diagnostics = diagnostics
    elseif diagnostics isa AbstractSchedule
        options.diagnostics = diagnostics
    elseif diagnostics isa Integer && !(diagnostics isa Bool)
        diagnostics > 0 || throw(ArgumentError("diagnostics interval must be positive"))
        options.diagnostics = IterationInterval(diagnostics)
    elseif diagnostics !== nothing
        throw(ArgumentError(
            "diagnostics must be an EnergyDiagnosticsOutput, schedule, integer, or false"))
    end

    if diagnostic_schedule isa IterationInterval
        options.diagnostics_interval = diagnostic_schedule.interval
    elseif diagnostic_schedule isa TimeInterval
        options.diagnostics_interval =
            _iterations_in(diagnostic_schedule, _time_step(simulation))
    elseif diagnostic_schedule isa Integer && !(diagnostic_schedule isa Bool)
        options.diagnostics_interval = Int(diagnostic_schedule)
    end
    return simulation
end

_iterations_in(schedule::TimeInterval, Δt) = max(1, round(Int, schedule.interval / Δt))

_schedule_of(specification) = specification isa AbstractSchedule ? specification :
    specification isa Union{NetCDFOutput, EnergyDiagnosticsOutput} ?
    specification.schedule : nothing

# The intervals worked out from a schedule and the time step follow a new time
# step: the iterations between progress reports under a diagnostics
# `TimeInterval`, and the seconds between saves under an output
# `IterationInterval`. A `diagnostics_interval` given to `run!` is not what the
# old time step gives, and stays as it is.
function _follow_time_step!(simulation::Simulation, previous_Δt)
    Δt = _time_step(simulation)
    Δt == previous_Δt && return simulation
    options = simulation.run_options
    schedule = _schedule_of(options.diagnostics)
    if schedule isa TimeInterval &&
       options.diagnostics_interval == _iterations_in(schedule, previous_Δt)
        options.diagnostics_interval = _iterations_in(schedule, Δt)
    end
    schedule = _schedule_of(options.output)
    schedule isa IterationInterval &&
        (options.save_interval = schedule.interval * Δt)
    return simulation
end

function Simulation(model::QGYBJModel; Δt::Real=1.0, stop_time=nothing,
    stop_iteration=nothing, output=nothing, diagnostics=nothing,
    particle_output=nothing, verbose=nothing)

    model.runtime.finalized && error("cannot create a simulation from a finalized model")
    # Time is kept in Float64 whatever the type of Δt: a Float32 clock rounds
    # every step, and after months of simulated time it no longer resolves Δt.
    value = _time_value(Δt)
    isfinite(value) && value > 0 ||
        throw(ArgumentError("Δt must be finite and positive (got $Δt)"))
    _check_particle_output_type(particle_output)
    options = default_run_options(Float64)
    simulation = Simulation(
        model,
        Clock(Float64),
        ExponentialRungeKutta2(Δt=value),
        nothing,
        nothing,
        options,
        nothing,
        nothing,
        particle_output,
        nothing,
        nothing,
        nothing,
        _new_series_id(),
        Ready,
    )
    _configure_time_stepping!(simulation; stop_time, stop_iteration)
    return _configure_output!(simulation; output, diagnostics, verbose)
end

"""
    set_mean_flow!(owner; psi_func, pv_method=:qg, verbose=true)
    set_mean_flow!(owner; method=:random, amplitude, spectral_slope=-3, seed=0, profile=nothing, pv_method=:qg)

Set the balanced streamfunction ψ of a model or its simulation, from a
function `psi_func(x, y, z)` (`method=:function`, the default), whose values
must be finite, or as a random flow (`method=:random`, see
[`RandomStreamfunction`](@ref): `amplitude` is the rms horizontal velocity).
`pv_method` selects how the potential vorticity follows from ψ: `:qg` (with
vortex stretching), `:barotropic` (relative vorticity only), or `:none` (q
unchanged, for a `FixedFlow` model).
"""
function set_mean_flow!(owner::Union{QGYBJModel, Simulation};
    psi_func=nothing,
    method::Symbol=:function,
    pv_method::Symbol=:qg,
    amplitude::Real=1.0,
    spectral_slope::Real=-3.0,
    seed::Int=0,
    profile=nothing,
    verbose::Bool=true)

    _assert_mutable(owner)
    model = _model(owner)
    _check_pv_method(model, pv_method; sets_flow=true)
    grid = model.runtime.geometry
    geometry = model.grid
    fields = model.fields

    if method in (:function, :analytical)
        psi_func === nothing &&
            throw(ArgumentError("psi_func must be provided when method=:function"))
        verbose && println("Setting mean flow from analytical ψ(x, y, z)")

        # User functions are evaluated on the host and checked like an array
        # before ψ changes, then copied to the model's architecture and
        # transformed there.
        psi = _initial_spectrum(model, _function_values(model, psi_func))
    elseif method === :random
        verbose &&
            println("Setting random mean flow: rms velocity=$amplitude, slope=$spectral_slope")
        weights = profile === nothing ? nothing : [profile(z) for z in geometry.z]
        psi = similar(fields.psi)
        init_random_psi!(psi, grid, amplitude;
                         slope=spectral_slope, seed, seed_offset=0,
                         profile=weights)
        _check_initial_spectrum(psi)
    else
        throw(ArgumentError("method must be :function or :random"))
    end

    copyto!(fields.psi, psi)
    _refresh_flow_diagnostics!(model, pv_method)
    return owner
end

"""
    set_surface_waves!(owner; amplitude, surface_depth, profile=:gaussian, pv_method=nothing, verbose=true)

Set a horizontally uniform, surface-confined wave envelope B, as
[`SurfaceWave`](@ref) does in [`set!`](@ref): `amplitude` times
`exp(-d²/surface_depth²)` (`profile=:gaussian`) or `exp(-d/surface_depth)`
(`:exponential`), with `d` the depth of each cell's upper face below the top
of the domain, its rigid lid (so the top cell has the full amplitude). The
depth mean of B is then removed (see [YBJ⁺ wave model](@ref ybj-plus)).
"""
function set_surface_waves!(owner::Union{QGYBJModel, Simulation};
    amplitude::Real,
    surface_depth::Real,
    profile::Symbol=:gaussian,
    pv_method::Union{Symbol, Nothing}=nothing,
    verbose::Bool=true)

    wave = SurfaceWave(; amplitude, scale=surface_depth, profile)
    return set!(owner; waves=wave, pv_method, verbose)
end

function _initial_spectrum(model::QGYBJModel, wave::SurfaceWave; verbose=false)
    geometry = model.grid
    verbose &&
        println("Setting surface waves: amplitude=$(wave.amplitude), scale=$(wave.scale)")

    nx, ny, nz = geometry.size
    # Only the horizontal mean is nonzero. Include the forward FFT's
    # normalization before checking the result in the model's precision.
    B_host = zeros(eltype(model.fields.B), nz, nx, ny)
    top = last(geometry.z_faces)
    for k in 1:nz
        d = (top - geometry.z_faces[k+1]) / wave.scale
        vertical_profile = wave.profile === :gaussian ? exp(-d^2) : exp(-d)
        B_host[k, 1, 1] = wave.amplitude * vertical_profile * (nx * ny)
    end
    return on_architecture(architecture(model), _check_initial_spectrum(B_host))
end

"""
    set_exponential_surface_waves!(owner; amplitude, efold_depth, pv_method=nothing, verbose=true)

[`set_surface_waves!`](@ref) with the exponential profile
`amplitude * exp(-d/efold_depth)`.
"""
function set_exponential_surface_waves!(owner::Union{QGYBJModel, Simulation};
    amplitude::Real, efold_depth::Real,
    pv_method::Union{Symbol, Nothing}=nothing, verbose::Bool=true)
    return set_surface_waves!(owner; amplitude, surface_depth=efold_depth,
                              profile=:exponential, pv_method, verbose)
end

"""Potential-vorticity rules that the setters accept."""
const _PV_METHODS = (:qg, :balanced, :barotropic, :asselin, :none)

"""
Error unless `pv_method` is known and, when the call sets the mean flow,
keeps that flow: `:none` leaves q unchanged, and an evolving flow is inverted
from q, so the streamfunction just set would be lost.
"""
function _check_pv_method(model::QGYBJModel, pv_method::Symbol; sets_flow::Bool)
    pv_method in _PV_METHODS || throw(ArgumentError(
        "pv_method must be :qg, :barotropic, or :none (got :$pv_method)"))
    sets_flow && pv_method === :none && !(model.physics.flow isa FixedFlow) &&
        throw(ArgumentError(
            "pv_method=:none leaves q unchanged, but an evolving flow is " *
            "inverted from q, so the streamfunction set here would be lost; " *
            "use pv_method=:qg or :barotropic, or flow=FixedFlow() to " *
            "prescribe ψ"))
    return nothing
end

_first_notnothing(values...) = begin
    for value in values
        value !== nothing && return value
    end
    return nothing
end

_field_initializer(source::AbstractArray) = FieldArray(source)
_field_initializer(source::Union{FieldArray, FieldFile}) = source

_field_description(source::FieldArray) = "the FieldArray"
_field_description(source::FieldFile) =
    "$(repr(source.variable)) in $(_source_description(source.path, source.group))"

"""
The values of `source` on the model's grid in z-x-y layout, interpolated from
the coordinates of its points when they are given and differ from the grid.
"""
function _field_values_zxy(model::QGYBJModel,
    source::Union{FieldArray, FieldFile})

    grid = model.grid
    zxy, coordinates = _read_field(source, grid)
    if coordinates !== nothing && !_on_model_grid(coordinates, grid)
        source.space === :physical || throw(ArgumentError(
            "$(_field_description(source)) is spectral and not on the model's " *
            "grid; only physical fields can be interpolated"))
        return _interpolate_to_grid(zxy, coordinates, grid, _field_description(source))
    end
    expected = (grid.size[3], grid.size[1], grid.size[2])
    size(zxy) == expected || throw(DimensionMismatch(
        "initial field has size $(size(zxy)); expected $expected in z-x-y " *
        "layout. A physical field on another grid is interpolated when the " *
        "coordinates x, y, and z of its points are given."))
    return ComplexF64.(zxy)
end

"""
The values of an initial field on the model's grid (z-x-y layout) and their
space (`:physical` or `:spectral`), read and checked without changing the
model.
"""
function _initial_values(model::QGYBJModel,
    source::Union{AbstractArray, FieldArray, FieldFile})

    initializer = _field_initializer(source)
    return (values=_field_values_zxy(model, initializer), space=initializer.space)
end

"""
The values of a function `source(x, y, z)` at the model's grid points, read
and checked as for an array of them.
"""
_initial_values(model::QGYBJModel, source::Function) =
    _function_values(model, source)

"""
The values of any callable `source(x, y, z)`, a function or an object such as
an interpolant, at the model's grid points (see `_initial_values`).
"""
function _function_values(model::QGYBJModel, source)
    applicable(source, model.grid.x[1], model.grid.y[1], model.grid.z[1]) ||
        throw(ArgumentError(
            "the initial condition must be callable as f(x, y, z); got " *
            "$(typeof(source))"))
    grid = model.grid
    nx, ny, nz = grid.size
    values = [source(grid.x[i], grid.y[j], grid.z[k])
              for k in 1:nz, i in 1:nx, j in 1:ny]
    all(isfinite, values) || throw(ArgumentError(
        "the initial-condition function returned non-finite values (NaN or Inf)"))
    return _initial_values(model, FieldArray(values))
end

function _check_initial_spectrum(values)
    all(isfinite, values) || throw(ArgumentError(
        "initial field has non-finite values in the model's precision ($(eltype(values)))"))
    return values
end

"""Convert and transform a private copy before changing any live field."""
function _initial_spectrum(model::QGYBJModel, initial)
    values = convert(Array{eltype(model.fields.B)}, initial.values)
    _check_initial_spectrum(values)
    spectrum = on_architecture(architecture(model), values)
    initial.space === :physical &&
        fft_forward!(spectrum, spectrum, model.runtime.plans)
    return _check_initial_spectrum(spectrum)
end

function _rebuild_total_q_from_psi!(fields::ModelFields,
    model::QGYBJModel, pv_method::Symbol)

    runtime = model.runtime
    if pv_method in (:qg, :balanced)
        coefficients = runtime.device_coefficients
        add_balanced_component!(fields, runtime.geometry, coefficients.a_ell;
                                workspace=runtime.workspace)
    elseif pv_method in (:barotropic, :asselin)
        compute_barotropic_q_from_psi!(fields.q, fields.psi, runtime.geometry)
    elseif pv_method !== :none
        throw(ArgumentError("pv_method must be :qg, :barotropic, or :none"))
    end

    pv_method === :none && return fields

    options = ETDModelOptions(model.physics, model.numerics)
    _wave_feedback_enabled(options) && _combine_wave_pv!(+, fields, model, options)
    return fields
end

"""Set q to `combine(q, qʷ)`, with qʷ the wave PV of the envelope `fields.B`."""
function _combine_wave_pv!(combine, fields::ModelFields, model::QGYBJModel,
    options::ETDModelOptions)

    runtime = model.runtime
    with_scratch(runtime.workspace) do
        qwave = scratch_like(runtime.workspace, fields.q)
        compute_qw_complex!(qwave, fields.B, runtime.geometry,
            runtime.plans; f=options.f, Lmask=runtime.dealias_mask,
            workspace=runtime.workspace)
        kernel_map!(combine, fields.q, fields.q, qwave)
    end
    return fields
end

"""
Assign `B` as the wave envelope and rebuild what follows from it. With a
`pv_method`, a model with wave feedback rebuilds q from ψ by that rule (see
`_refresh_wave_diagnostics!`). With `nothing` it keeps its balanced flow,
whatever rule set it: only the wave part of q changes, from the wave PV of
the old envelope to that of the new, and ψ stays as it is.
"""
function _set_wave_envelope!(model::QGYBJModel, B, pv_method::Union{Symbol, Nothing})
    fields = model.fields
    if pv_method !== nothing
        copyto!(fields.B, B)
        return _refresh_wave_diagnostics!(model; rebuild_total_q=true, pv_method)
    end
    options = ETDModelOptions(model.physics, model.numerics)
    feedback = _wave_feedback_enabled(options)
    feedback && _combine_wave_pv!(-, fields, model, options)
    copyto!(fields.B, B)
    feedback && _combine_wave_pv!(+, fields, model, options)
    _state_changed!(model)
    return _refresh_wave_diagnostics!(model)
end

function _refresh_flow_diagnostics!(model::QGYBJModel, pv_method::Symbol)
    _state_changed!(model)
    _rebuild_total_q_from_psi!(model.fields, model, pv_method)
    compute_velocities!(model; compute_w=false)
    # In original YBJ the solvability constraint fixes the depth mean of A
    # using the flow, even when the envelope itself has not changed.
    model.physics.formulation isa YBJ && _refresh_wave_diagnostics!(model)
    return model
end

"""
Rebuild the wave amplitude `A` (and `C = A_z`) from `B` by the formulation's
relation; ψ, u, v, and w are only read. The `YBJ()` recovery uses the
balanced flow, which it takes from q as a step diagnoses it (see
`_diagnosed_psi`) rather than from `fields.psi`: A then does not depend on
whether ψ has been inverted since q last changed. Initial conditions are
projected before assignment. This refresh leaves the prognostic `B` untouched.
With `rebuild_total_q`, a model with wave feedback rebuilds q for the new
waves, or, when `pv_method=:none` keeps q, inverts the flow from it again.
"""
function _refresh_wave_diagnostics!(fields::ModelFields,
    model::QGYBJModel; rebuild_total_q::Bool=false,
    pv_method::Symbol=:qg)

    context = _operator_context(model)
    options = ETDModelOptions(model.physics, model.numerics)
    fields === model.fields &&
        (rebuild_total_q ? _state_changed!(model) : _diagnostics_changed!(model))
    if rebuild_total_q && _wave_feedback_enabled(options)
        _rebuild_total_q_from_psi!(fields, model, pv_method)
        # A kept q holds the new wave PV, so the balanced flow changes.
        if pv_method === :none
            _invert_total_q_to_psi!(fields, context.grid, options,
                context.plans, context.a, context.mask;
                workspace=context.workspace)
            compute_velocities!(fields, context.grid; plans=context.plans,
                f=context.f, compute_w=false, N2_profile=context.N2,
                N2_face_profile=context.N2_face,
                workspace=context.workspace, dealias_mask=context.mask)
        end
    end
    with_scratch(context.workspace) do
        # B = L⁺A involves no flow, so only YBJ needs the streamfunction.
        psi = _ybj_plus(options) ? fields.psi :
              _diagnosed_psi(fields, context, options)
        _recover_wave_amplitude!((; psi, B=fields.B, A=fields.A, C=fields.C),
            context.grid, options, context.plans, context.a, context.mask,
            context.workspace, context.N2, context.N2_face; from_psi=true)
    end
    return fields
end

"""
Restrict `B` to what a wave amplitude can produce (see
`_project_wave_envelope!`), warning if nothing is left: a depth-uniform
envelope carries no wave velocity in either YBJ formulation. Subtract the
mean relative to a level of the column so that a resolved depth variation
survives even when the part being removed is much larger. Returns whether
the envelope was removed.
"""
function _project_initial_envelope!(B, model::QGYBJModel)
    context = _operator_context(model)
    options = ETDModelOptions(model.physics, model.numerics)
    before = maximum(abs, B)
    _project_wave_envelope!(B, context.grid, options, context.mask, context.workspace;
                            reference_centered=true)
    after = maximum(abs, B)
    isfinite(after) || throw(ArgumentError(
        "removing the wave depth mean produced non-finite values in $(eltype(B))"))
    removed = before > 0 && iszero(after)
    if removed
        @warn "The wave envelope is uniform in depth and was removed: B = L⁺A " *
              "(or LA) has zero depth mean in the horizontally uniform column " *
              "(every column for YBJ()), so a depth-uniform B carries no wave " *
              "velocity. Give the waves vertical structure." maxlog=1
    end
    return removed
end

function _refresh_wave_diagnostics!(model::QGYBJModel; kwargs...)
    _refresh_wave_diagnostics!(model.fields, model; kwargs...)
    return model
end

"""
    set!(owner; ψ, ζ, mean_flow, pv_method=nothing, waves, B, particles)

Set declarative initial conditions on a model or its simulation.

The mean flow is given by its streamfunction `ψ` (or `psi`, or
`mean_flow`, which also takes a `RandomStreamfunction`) or by its relative
vorticity `ζ` (or `zeta`), from which ψ follows by inverting `∇ₕ²ψ = ζ` at
each level. `pv_method` selects how the potential vorticity follows from ψ:
`:qg` (the default for a call that sets the flow), `:barotropic`, or `:none`.
`B` (or `waves`, which also takes a `SurfaceWave`) sets the wave envelope. A
call that sets only the waves keeps the flow as it is: with wave feedback,
the wave part of q is replaced and the balanced part, whatever rule set it,
is left alone. Give such a call a `pv_method` to rebuild q from ψ by that
rule instead. `ψ` and `ζ` may be functions of
`(x, y, z)`; all three may be arrays on the model's grid,
[`FieldArray`](@ref)s, or [`FieldFile`](@ref)s. `particles` takes a
[`ParticleConfig`](@ref) or [`ParticleConfig3D`](@ref) (see
[`initialize_particles!`](@ref)).

Every argument is checked, every function evaluated, and every array and file
read before the model changes, and their values must be finite, so a
rejected call leaves the model as it was.
"""
function set!(owner::Union{QGYBJModel, Simulation};
    ψ=nothing, psi=nothing, mean_flow=nothing,
    ζ=nothing, zeta=nothing,
    pv_method::Union{Symbol, Nothing}=nothing,
    waves=nothing, B=nothing,
    particles=nothing,
    verbose::Bool=false)

    _assert_mutable(owner)
    model = _model(owner)
    flow = _first_notnothing(mean_flow, ψ, psi)
    vorticity = _first_notnothing(ζ, zeta)
    wave = _first_notnothing(waves, B)
    flow !== nothing && vorticity !== nothing &&
        throw(ArgumentError("give the mean flow by ψ or by ζ, not both"))
    sets_flow = flow !== nothing || vorticity !== nothing
    flow_method = pv_method === nothing ? :qg : pv_method
    # Waves set with a flow follow that flow's rule; alone, they keep q's
    # balanced part unless a rule is asked for (see `_set_wave_envelope!`).
    wave_method = sets_flow ? flow_method : pv_method
    _check_pv_method(model, flow_method; sets_flow)
    vorticity === nothing ||
        vorticity isa Union{Function, AbstractArray, FieldArray, FieldFile} ||
        throw(ArgumentError("ζ must be a function, array, FieldArray, or FieldFile"))
    flow === nothing || flow isa Union{Function, RandomStreamfunction,
                                       AbstractArray, FieldArray, FieldFile} ||
        throw(ArgumentError(
            "mean_flow/ψ must be a function, RandomStreamfunction, " *
            "array, FieldArray, or FieldFile"))
    wave === nothing || wave isa Union{SurfaceWave, AbstractArray, FieldArray, FieldFile} ||
        throw(ArgumentError(
            "waves/B must be a SurfaceWave, array, FieldArray, or FieldFile"))
    particles === nothing || particles isa Union{ParticleConfig, ParticleConfig3D} ||
        throw(ArgumentError("particles must be a ParticleConfig or ParticleConfig3D"))

    # Read the fields and place the particles before anything is assigned.
    vorticity_values = vorticity === nothing ? nothing :
                       _vorticity_values(model, vorticity)
    flow_values = flow isa Union{AbstractArray, FieldArray, FieldFile} ?
                  _initial_values(model, flow) : nothing
    wave_spectrum = if wave isa SurfaceWave
        _initial_spectrum(model, wave; verbose)
    elseif wave !== nothing
        _initial_spectrum(model, _initial_values(model, wave))
    end
    wave_spectrum === nothing || _project_initial_envelope!(wave_spectrum, model)
    tracker = particles === nothing ? nothing :
              _new_particle_tracker(model, particles)

    vorticity_values === nothing ||
        _set_vorticity!(model, vorticity_values, flow_method)
    if flow isa Function
        set_mean_flow!(owner; psi_func=flow, pv_method=flow_method, verbose)
    elseif flow isa RandomStreamfunction
        set_mean_flow!(owner; method=:random, pv_method=flow_method,
            amplitude=flow.amplitude, spectral_slope=flow.spectral_slope,
            seed=flow.seed, profile=flow.profile, verbose)
    elseif flow_values !== nothing
        copyto!(model.fields.psi, _initial_spectrum(model, flow_values))
        _refresh_flow_diagnostics!(model, flow_method)
    end
    wave_spectrum === nothing ||
        _set_wave_envelope!(model, wave_spectrum, wave_method)
    if tracker !== nothing
        model.particles = tracker
        owner isa Simulation &&
            _align_particle_time!(tracker, owner.clock.time, _time_step(owner))
    end
    return owner
end

"""
The relative vorticity `source` on the model's grid, as `_initial_values`
gives it, warning when its horizontal mean will be dropped.
"""
function _vorticity_values(model::QGYBJModel, source)
    initial = _initial_values(model, source)
    _warn_horizontal_mean(initial.values, initial.space)
    return initial
end

"""
Set ψ from the relative vorticity `initial` (from `_vorticity_values`) by
inverting `∇ₕ²ψ = ζ` level by level, then rebuild q and the velocities as for
a streamfunction.
"""
function _set_vorticity!(model::QGYBJModel, initial, pv_method::Symbol)
    psi = _initial_spectrum(model, initial)
    compute_psi_from_vorticity!(psi, model.runtime.geometry)
    copyto!(model.fields.psi, _check_initial_spectrum(psi))
    _refresh_flow_diagnostics!(model, pv_method)
    return model
end

"""
Warn when the vorticity `values` (z-x-y layout) has a horizontal mean above 1%
of its rms at some level: the inversion drops it, since the circulation
around a doubly periodic domain vanishes.
"""
function _warn_horizontal_mean(values, space::Symbol)
    nz, nx, ny = size(values)
    points = nx * ny
    if space === :physical
        means = [abs(sum(view(values, k, :, :))) / points for k in 1:nz]
        rms = sqrt(sum(abs2, values) / length(values))
    else
        # Unnormalized FFT coefficients: the mean is the (0, 0) coefficient
        # over the number of points, and Parseval gives the rms.
        means = [abs(values[k, 1, 1]) / points for k in 1:nz]
        rms = sqrt(sum(abs2, values) / nz) / points
    end
    largest = maximum(means)
    largest > 0.01 * rms &&
        @warn "ζ has a horizontal mean of up to $(round(largest; sigdigits=3)) " *
              "(rms $(round(rms; sigdigits=3))), which is " *
              "removed: the circulation around a doubly periodic domain, and " *
              "with it the mean vorticity, vanishes."
    return nothing
end

"""
Least share of a wave packet's amplitude that the restriction to admissible
envelopes must leave for `set_wave_packet!` to scale the packet back to the
amplitude asked for.
"""
const _PACKET_RESCALE_LIMIT = 0.1

"""
    set_wave_packet!(owner; amplitude, kx, ky, sigma_k, center=nothing, z_center=nothing, z_width=nothing, pv_method=nothing)

Set the wave envelope B to a Gaussian wave packet: a plane wave of
wavenumber `(2π kx/Lx, 2π ky/Ly)` (`kx` and `ky` are integer mode indices)
under a horizontal Gaussian envelope centred at `center = (x, y)`, the middle
of the domain by default. The spectral width `sigma_k`, in mode indices,
sets the packet's width, about `Lx / (2π sigma_k)`. Vertically the envelope
is Gaussian, centred `z_center` below the top of the domain with width
`z_width` (half and a quarter of the depth by default). `amplitude` is the
largest |B| of the envelope set, which is first restricted to the modes a
wave amplitude can produce and then scaled back to `amplitude`. A packet
that is nearly uniform in depth loses most of itself to that restriction
(all of it for `YBJ()`, whose envelope has no depth mean in any column), and
scaling up what is left would set its vertical residual instead; such a
packet, with less than a tenth of its amplitude left, is not scaled, and a
warning gives the amplitude that was set. The packet involves no randomness.
With wave feedback the flow is kept and only the wave part of q is replaced;
a `pv_method` rebuilds q from ψ by that rule instead (see [`set!`](@ref)).
"""
function set_wave_packet!(owner::Union{QGYBJModel, Simulation};
    amplitude::Real, kx::Int, ky::Int, sigma_k::Real,
    center=nothing,
    z_center::Union{Real, Nothing}=nothing,
    z_width::Union{Real, Nothing}=nothing,
    pv_method::Union{Symbol, Nothing}=nothing)

    _assert_mutable(owner)
    model = _model(owner)
    pv_method === nothing || _check_pv_method(model, pv_method; sets_flow=false)
    runtime = model.runtime
    grid = runtime.geometry
    z_c = z_center === nothing ? grid.Lz / 2 : z_center
    z_w = z_width === nothing ? grid.Lz / 4 : z_width

    packet = create_wave_packet(grid, kx, ky, sigma_k, amplitude;
                                center, z_center=z_c, z_width=z_w)
    B = _initial_spectrum(model, (values=packet, space=:spectral))
    # The restriction lowers the packet's peak, so B is scaled back to
    # `amplitude` before the diagnostics are rebuilt from it. That holds for
    # a packet the restriction mostly keeps. What it leaves of a packet that
    # is nearly uniform in depth is the packet's small vertical residual (or
    # round-off), which scaling up would make the envelope; it stays as it
    # is, and an envelope that is removed (see `_project_initial_envelope!`)
    # stays removed.
    physical_peak() = with_scratch(runtime.workspace) do
        physical = scratch_like(runtime.workspace, B)
        maximum(abs, fft_backward!(physical, B, runtime))
    end
    before = physical_peak()
    removed = _project_initial_envelope!(B, model)
    peak = removed ? zero(before) : physical_peak()
    if peak >= _PACKET_RESCALE_LIMIT * before && peak > 0
        # B already has the sign of `amplitude`; only its size is restored.
        scale = real(eltype(B))(abs(amplitude) / peak)
        kernel_map!(value -> scale * value, B, B)
    elseif !removed && before > 0
        @warn "The wave packet is nearly uniform in depth: restricting it to " *
              "the envelopes a wave amplitude can produce left " *
              "$(round(100 * peak / before; sigdigits=2))% of its amplitude, " *
              "max |B| = $peak, which was not scaled back to $(abs(amplitude)). " *
              "Give the packet more vertical structure (a smaller z_width)."
    end
    _set_wave_envelope!(model, _check_initial_spectrum(B), pv_method)
    return owner
end

function _replace_output_field(fields::Tuple, aliases::Tuple,
    canonical::Symbol, enabled::Bool)

    filtered = Tuple(field for field in fields if !(field in aliases))
    return enabled ? (filtered..., canonical) : filtered
end

function _apply_output_overrides!(simulation::Simulation;
    output_dir=nothing, save_interval=nothing,
    save_psi=nothing, save_waves=nothing, save_velocities=nothing)

    any(value -> value !== nothing,
        (output_dir, save_interval, save_psi, save_waves, save_velocities)) ||
        return simulation

    options = simulation.run_options
    current = options.output
    current isa NetCDFOutput || throw(ArgumentError(
        "run-time output overrides require output=NetCDFOutput(...)"))

    path = output_dir === nothing ? current.path : String(output_dir)
    schedule = current.schedule
    if save_interval !== nothing
        save_interval > 0 ||
            throw(ArgumentError("save_interval must be positive"))
        schedule = TimeInterval(save_interval)
    end
    fields = current.fields
    save_psi !== nothing &&
        (fields = _replace_output_field(
            fields, (:ψ, :psi, :q, :flow), :ψ, save_psi))
    save_waves !== nothing &&
        (fields = _replace_output_field(
            fields, (:waves, :wave, :B, :A), :waves, save_waves))
    # Velocities are written for the flag or for a :velocities field, so
    # `save_velocities` sets both.
    save_velocities !== nothing &&
        (fields = _replace_output_field(
            fields, (:velocities,), :velocities, save_velocities))
    velocities = save_velocities === nothing ?
                 current.velocities : save_velocities
    specification = NetCDFOutput(; path, schedule, fields, velocities,
                                 overwrite=current.overwrite)
    return _configure_output!(simulation; output=specification)
end

"""
Hash of the prognostic fields, to tell whether anything has written to them.
"""
_state_fingerprint(model::QGYBJModel) =
    hash(Array(model.fields.B), hash(Array(model.fields.q)))

"""
Where the first step of a run starts. A step ends with B projected, and
projecting it again changes it by rounding, so a run restored from a
checkpoint written after a step starts `:projected` when the model still
holds exactly the restored q and B; any other run starts `:new`.
"""
function _restored_start(simulation::Simulation)
    fingerprint = simulation.restart_fingerprint
    simulation.restart_fingerprint = nothing
    fingerprint === nothing && return :new
    model = simulation.model
    model.runtime.step_state === :new && return :new
    return fingerprint == _state_fingerprint(model) ? :projected : :new
end

"""
The time and iteration a run's clock counts from, as `t₀ + (n - n₀)Δt`. A run
restored from a checkpoint keeps the origin of the run that wrote it, when
its time step is the same and the restored clock stands on it, so that its
times equal those of an uninterrupted run to the last bit. Any other run
counts from where its clock stands.
"""
function _clock_origin!(simulation::Simulation)
    clock = simulation.clock
    Δt = _time_step(simulation)
    origin = simulation.clock_origin
    if origin !== nothing
        time, iteration, step = origin
        step == Δt && clock.iteration >= iteration &&
            time + (clock.iteration - iteration) * Δt == clock.time &&
            return time, iteration
    end
    simulation.clock_origin = (Float64(clock.time), clock.iteration, Float64(Δt))
    return clock.time, clock.iteration
end

"""
Set up the output, energy diagnostics, and particle output of a run. Every
check, such as for output that already exists or a directory that cannot be
created or written, runs before any existing file is removed, so a run that
cannot start leaves the files as they were and the simulation ready to run
again with other settings. If setting up still fails, the managers this call
created are dropped and the error is rethrown.
"""
function _prepare_run_output!(simulation::Simulation)
    state_plan = _check_simulation_output(simulation)
    # Schedule-only diagnostics live under the state output path and share
    # its history. Replacing an unrelated state series starts them over too.
    replacing_history = state_plan !== nothing && state_plan.checkpoint === nothing &&
                        !isempty(state_plan.stale)
    resume_diagnostics = !(replacing_history &&
                           simulation.run_options.diagnostics isa AbstractSchedule)
    _check_simulation_diagnostics(simulation; resume=resume_diagnostics)
    _check_particle_output(simulation)
    _create_output_directories(simulation)
    output_manager = simulation.output_manager
    diagnostics_manager = simulation.diagnostics_manager
    try
        _prepare_simulation_output!(simulation, state_plan)
        _prepare_simulation_diagnostics!(simulation; resume=resume_diagnostics)
        _prepare_particle_output!(simulation)
        # Streaming particle setup opens and writes a NetCDF file. Keep the
        # existing checkpoints until that and all other manager setup succeed.
        if state_plan !== nothing
            foreach(file -> rm(file.path), state_plan.stale)
        end
    catch
        simulation.output_manager = output_manager
        simulation.diagnostics_manager = diagnostics_manager
        rethrow()
    end
    return simulation
end

"""
    run!(simulation; Δt, stop_time, stop_iteration, output, diagnostics,
         output_dir, save_interval, save_psi, save_waves, save_velocities,
         diagnostics_interval, verbose, progress)

Advance `simulation` with ETD-RK2 until its stop criterion, writing the
scheduled output, energy diagnostics, and particle output, and advancing the
model's particles after each step. After every step the state is checked for
non-finite values and a blowing-up streamfunction, which move the simulation
to `Failed`.

The keywords override the constructor's settings for this run (see
[`Simulation`](@ref)), all together or, if one is rejected, none:
- `Δt`, `stop_time`, `stop_iteration`, `output`, `diagnostics`: as for
  `Simulation`.
- `output_dir`, `save_interval`, `save_psi`, `save_waves`, `save_velocities`:
  change the path, a `TimeInterval` schedule, or the fields of the
  `NetCDFOutput`, which they require.
- `diagnostics_interval`: iterations between progress reports (10 by default).
- `verbose`: log progress.
- `progress`: `true` prints detailed progress lines instead, with the largest
  wave and flow speeds, whatever `verbose` is; `false` reports no progress in
  this run, unless `verbose=true` is given with it.

Output setup checks everything, such as for files left by another run or a
directory that cannot be written, before it removes a file, so a run that
cannot start leaves the files as they were and the simulation `Ready`, with
the settings it had before the call.
"""
function run!(simulation::Simulation;
    output_dir::Union{String, Nothing}=nothing,
    Δt=nothing,
    stop_time=nothing,
    stop_iteration=nothing,
    output=nothing,
    diagnostics=nothing,
    save_interval::Union{Real, Nothing}=nothing,
    diagnostics_interval::Union{Int, Nothing}=nothing,
    verbose::Union{Bool, Nothing}=nothing,
    progress::Union{Bool, Nothing}=nothing,
    save_psi::Union{Bool, Nothing}=nothing,
    save_waves::Union{Bool, Nothing}=nothing,
    save_velocities::Union{Bool, Nothing}=nothing)

    simulation.state === Running &&
        throw(InvalidStateException("simulation is already running", :running))
    simulation.state === Finalized &&
        throw(InvalidStateException("simulation has been finalized", :finalized))
    simulation.state === Failed &&
        throw(InvalidStateException("simulation is in a failed state", :failed))
    simulation.state === Stopped &&
        throw(InvalidStateException(
            "simulation has stopped; construct a new simulation to continue", :stopped))

    model = simulation.model
    runtime = model.runtime
    runtime.finalized &&
        throw(InvalidStateException("model runtime has been finalized", :finalized))
    # Apply the keyword overrides all together or not at all: a rejected
    # keyword, or output that cannot be set up, must not leave the others in
    # place for the next run!.
    run_wall_start = time_ns()
    saved = _run_settings(simulation)
    try
        previous_Δt = _time_step(simulation)
        _configure_time_stepping!(simulation; Δt, stop_time, stop_iteration)
        _follow_time_step!(simulation, previous_Δt)
        _configure_output!(simulation; output, diagnostics, verbose)
        _apply_output_overrides!(simulation;
            output_dir, save_interval, save_psi, save_waves, save_velocities)
        options = simulation.run_options
        diagnostics_interval !== nothing &&
            (options.diagnostics_interval = diagnostics_interval)
        options.diagnostics_interval > 0 ||
            throw(ArgumentError("diagnostics_interval must be positive"))
        # A non-finite initial state must not reach the initial records, nor
        # replace the files of an earlier run.
        (any(_nonfinite, model.fields.q) || any(_nonfinite, model.fields.B)) &&
            error("non-finite value detected in the initial model state")
        _prepare_run_output!(simulation)
    catch
        _restore_run_settings!(simulation, saved)
        rethrow()
    end
    options = simulation.run_options
    # The detailed lines replace the progress log, so `progress=true` reports
    # whatever `verbose` is. `progress=false` turns off this run's reports,
    # unless the same call asks for the log with `verbose=true`; it does not
    # change the simulation's `verbose` setting.
    detailed_progress = progress === true
    report_progress = detailed_progress || verbose === true ||
                      (options.verbose && progress !== false)

    simulation.state = Running
    try
        first_start = _restored_start(simulation)
        start_time, start_iteration = _clock_origin!(simulation)
        _maybe_write_simulation_output!(simulation; initial=true,
                                        projected=first_start === :projected)
        _maybe_record_simulation_diagnostics!(simulation; initial=true)
        # The particles take the run's time axis, then the velocity at the
        # start of the first particle step, also stored with the initial
        # particle positions.
        _align_particle_time!(model.particles, simulation.clock.time,
                              _time_step(simulation))
        _record_particle_velocity!(model.particles, model, simulation.clock.time)
        _maybe_write_particle_output!(simulation; initial=true)

        # The clock is t₀ + nΔt rather than a running sum, which would gather
        # rounding error every step and drift from the schedules.
        # (see `_clock_origin!`)
        Δt_run = _time_step(simulation)
        # A step ends with B projected and ψ, u, v, and A diagnosed from it,
        # and nothing in this loop changes q or B, so each step starts from
        # what the previous one left (see `_advance_etdrk2!`) rather than
        # projecting and diagnosing it again, and the particles, state
        # files, and energy records after it take those fields as they are
        # (`as_stepped`). The model keeps track of what is left (see
        # `_diagnostics_changed!`), so whatever overwrites a diagnostic is
        # followed by a new diagnosis from q and B. Only this loop may rely
        # on that record: outside it the fields can be written to directly,
        # which the model cannot see, so the first step starts from whatever
        # the model holds, and the records before it are rebuilt from q and B.
        # The one exception is a checkpoint restored and left untouched (see
        # `_restored_start`), whose B is the step's and is not projected
        # again, so that a restarted run repeats an uninterrupted one.
        start = first_start
        while (simulation.stop_iteration === nothing ||
               simulation.clock.iteration < simulation.stop_iteration) &&
              _before_stop_time(simulation)
            _step!(model, simulation.timestepper, start)
            start = :diagnosed
            _check_termination_conditions!(simulation)
            _advect_model_particles!(model.particles, model, Δt_run,
                                     simulation.clock.time; as_stepped=true)
            simulation.clock.iteration += 1
            simulation.clock.time =
                start_time + (simulation.clock.iteration - start_iteration) * Δt_run
            _maybe_write_simulation_output!(simulation; as_stepped=true)
            _maybe_record_simulation_diagnostics!(simulation; as_stepped=true)
            _maybe_write_particle_output!(simulation)

            if report_progress &&
               simulation.clock.iteration % options.diagnostics_interval == 0
                if detailed_progress
                    _print_detailed_progress(simulation, run_wall_start)
                else
                    @info "Simulation progress" iteration=simulation.clock.iteration time=simulation.clock.time
                end
            end
        end
        simulation.state = Stopped
    catch
        simulation.state = Failed
        rethrow()
    finally
        try
            # Nothing has written to the fields since the last step.
            _finish_simulation_output!(simulation; as_stepped=true)
        finally
            try
                _finish_simulation_diagnostics!(simulation)
            finally
                _finish_particle_output!(simulation)
            end
        end
    end
    return simulation
end

"""
    finalize_simulation!(simulation)

Close the simulation's state output, energy diagnostics, and particle output
(writing the final records of a run that stopped normally), and release its
time-stepping workspace. The simulation cannot run again, but its model is
left intact: a new simulation can continue from the model's fields. Release
the model's own memory with [`finalize_model!`](@ref) when it is no longer
needed. Repeated calls are safe; a running simulation cannot be finalized.

`finalize_simulation!(model)` is the same as `finalize_model!(model)`.
"""
function finalize_simulation!(simulation::Simulation)
    simulation.state === Finalized && return simulation
    simulation.state === Running &&
        throw(InvalidStateException("cannot finalize a running simulation", :running))
    try
        _finish_simulation_output!(simulation)
    finally
        try
            _finish_simulation_diagnostics!(simulation)
        finally
            _finish_particle_output!(simulation)
        end
    end
    # The ETD-RK2 workspace is the largest device allocation after the fields.
    simulation.timestepper.workspace = nothing
    simulation.timestepper.workspace_owner = nothing
    simulation.state = Finalized
    return simulation
end
finalize_simulation!(model::QGYBJModel) = finalize_model!(model)

"""
    get_time(simulation, step)

The time after `step` steps of the simulation's time step `Δt` from t = 0,
`step * Δt`. The current time is `simulation.clock.time`.
"""
get_time(simulation::Simulation, step::Int) = step * _time_step(simulation)

"""
    inertial_period(model)
    inertial_period(simulation)

The inertial period `2π / |f|` of the model's Coriolis parameter, in its time
units. `get_inertial_period` is the same.
"""
inertial_period(model::QGYBJModel) = get_inertial_period(model)
inertial_period(simulation::Simulation) = get_inertial_period(simulation)

"""
    get_inertial_period(model)
    get_inertial_period(simulation)

The inertial period `2π / |f|`; see [`inertial_period`](@ref).
"""
get_inertial_period(model::QGYBJModel) = 2π / abs(model.physics.coriolis.f)
get_inertial_period(simulation::Simulation) = get_inertial_period(simulation.model)

function Base.summary(io::IO, simulation::Simulation)
    model = simulation.model
    grid = model.grid
    println(io, "QGYBJplus Simulation")
    println(io, "="^40)
    @printf(io, "Resolution: %d × %d × %d\n", grid.size...)
    @printf(io, "Domain: %.1f km × %.1f km × %.1f m\n",
            grid.extent[1] / 1e3, grid.extent[2] / 1e3, grid.extent[3])
    @printf(io, "Coriolis: f₀ = %.2e s⁻¹\n", model.physics.coriolis.f)
    if simulation.stop_iteration === nothing
        @printf(io, "Time step: Δt = %.2f s, stop time = %.2f s\n",
                _time_step(simulation), simulation.stop_time)
    else
        @printf(io, "Time step: Δt = %.2f s, iterations = %d\n",
                _time_step(simulation), simulation.stop_iteration)
    end
    println(io, "Architecture: $(architecture(model))")
    println(io, "="^40)
end

function Base.show(io::IO, simulation::Simulation)
    print(io, "Simulation(model=$(simulation.model.grid.size), " *
              "Δt=$(_time_step(simulation)), stop_iteration=$(simulation.stop_iteration), " *
              "state=$(simulation.state))")
end
