using Test
using NCDatasets
using QGYBJplus

const UPA = QGYBJplus.UnifiedParticleAdvection

particle_test_model(; f=1.0, n=8, kwargs...) = QGYBJModel(;
    grid=RectilinearGrid(size=(n, n, 4), extent=(1e5, 1e5, 1000.0)),
    coriolis=FPlane(f=f), stratification=ConstantStratification(N²=1e-5),
    verbose=false, kwargs...)

cellular_flow(x, y, z) = 1e3 * sin(2π * x / 1e5) * cos(2π * y / 1e5)

@testset "Particle settings are times in Float64" begin
    config = particles_in_box(Float32, -500.0; x_max=1e5, y_max=1e5, nx=2, ny=2,
                              save_interval=0.1, particle_advec_time=0.3)
    @test config.save_interval === 0.1
    @test config.particle_advec_time === 0.3

    # Stored as Float32, 0.1 rounded up and the record at t = 0.1 was skipped,
    # and the release came a step late.
    model = particle_test_model()
    initialize_particles!(model, config)
    simulation = Simulation(model; Δt=0.1, stop_iteration=6, output=false,
                            diagnostics=false, verbose=false)
    set!(simulation; ψ=cellular_flow)
    run!(simulation)
    particles = model.particles.particles
    @test particles.time_history ≈ (0:6) .* 0.1
    @test particles.y_history[4] == particles.y_history[1]   # t = 0.3: not yet moved
    @test particles.y_history[5] != particles.y_history[4]   # moved over 0.3 to 0.4

    # The 3D helpers took no particle_advec_time (a MethodError).
    disk = particles_in_circle(-500.0; center=(5e4, 5e4), radius=1e4, n=4,
                               particle_advec_time=0.3f0)
    @test disk.particle_advec_time === 0.3
    model = particle_test_model()
    set!(model; ψ=cellular_flow)
    initialize_particles!(model, disk)
    @test model.particles.config.particle_advec_time === 0.3
    x₀ = copy(model.particles.particles.x)
    advect_particles!(model, 0.1; current_time=0.1)
    @test model.particles.particles.x == x₀
    advect_particles!(model, 0.1; current_time=0.3)
    @test model.particles.particles.x != x₀
end

@testset "A Float32 time step gives the decimal step's particle times" begin
    # 0.7f0 is 0.69999999. Read as such, it put the particle times off the
    # decimal ones, and the record due at 1.4 and the release at 2.1 came a
    # step late.
    config = particles_in_box(-500.0; x_max=1e5, y_max=1e5, nx=2, ny=1,
                              save_interval=1.4, particle_advec_time=2.1)
    model = particle_test_model()
    set!(model; ψ=cellular_flow)
    function advected(Δt)
        initialize_particles!(model, config)
        foreach(n -> advect_particles!(model, Δt; current_time=0.7n), 0:5)
        particles = model.particles.particles
        return (time=copy(particles.time_history), y=copy(particles.y_history))
    end
    decimal = advected(0.7)
    @test decimal.time ≈ [0.0, 1.4, 2.8, 4.2]
    @test advected(0.7f0) == decimal

    # And through a simulation, with the output manager's schedule.
    function simulated(Δt)
        simulated_model = particle_test_model()
        set!(simulated_model; ψ=cellular_flow)
        initialize_particles!(simulated_model, config)
        mktempdir() do directory
            simulation = Simulation(simulated_model; Δt, stop_iteration=6, output=false,
                diagnostics=false, verbose=false,
                particle_output=ParticleOutputManager(directory; save_interval_time=1.4))
            redirect_stdout(devnull) do
                run!(simulation)
            end
            file = joinpath(directory, "particles", "particles_trajectory.nc")
            NCDataset(dataset -> (time=dataset["time"][:], y=dataset["y"][:, :]), file)
        end
    end
    decimal = simulated(0.7)
    @test decimal.time ≈ [0.0, 1.4, 2.8, 4.2]
    @test decimal.y[:, 2] == decimal.y[:, 1] != decimal.y[:, 3]   # released at 2.1
    @test simulated(0.7f0) == decimal
end

@testset "Iteration-scheduled particle output keeps its iterations after restore!" begin
    iterations(path) = sort([NCDataset(file -> Int(file.attrib["iteration"]),
                                       joinpath(path, name))
                             for name in readdir(path) if endswith(name, ".nc")])
    mktempdir() do directory
        run!(Simulation(particle_test_model(f=1e-4); Δt=100.0, stop_iteration=7,
             output=NetCDFOutput(path=joinpath(directory, "first"),
                                 schedule=IterationInterval(7)),
             diagnostics=false, verbose=false))
        model = particle_test_model(f=1e-4)
        simulation = Simulation(model; Δt=100.0, stop_iteration=17,
            output=NetCDFOutput(path=joinpath(directory, "second"),
                                schedule=IterationInterval(5)),
            particle_output=ParticleOutputManager(joinpath(directory, "p");
                save_interval_iter=5, output_mode=:snapshots),
            diagnostics=false, verbose=false)
        restore!(simulation, joinpath(directory, "first", "state0002.nc"))
        initialize_particles!(simulation, particles_in_box(-500.0; x_max=1e5, y_max=1e5,
                                                           nx=2, ny=2))
        redirect_stdout(devnull) do
            run!(simulation)
        end
        # Counted from the restart at iteration 7, the records fell at 12 and
        # 17, between the state files.
        @test iterations(joinpath(directory, "second")) == [7, 10, 15, 17]
        @test iterations(joinpath(directory, "p", "particles")) == [7, 10, 15, 17]
    end
end

@testset "Particle helpers default to Float64" begin
    # Float32 positions near x = 1000 km round steps of a few cm away.
    @test particles_in_box(-500.0; x_max=1e6, y_max=1e6) isa ParticleConfig{Float64}
    @test particles_in_grid_3d(x_max=1e6, y_max=1e6, z_max=1000.0) isa ParticleConfig3D{Float64}
    @test particles_in_layers([-100.0]; x_max=1e6, y_max=1e6) isa ParticleConfig3D{Float64}
    @test particles_random_3d(4; x_max=1e6, y_max=1e6, z_max=1000.0) isa ParticleConfig3D{Float64}
    @test particles_custom([(1.0, 2.0, -3.0)]) isa ParticleConfig3D{Float64}
    @test particles_in_circle(-500.0; center=(5e5, 5e5), radius=1e4) isa ParticleConfig3D{Float64}
    @test particles_in_circle(-500.0; center=(5e5, 5e5), radius=1e4,
                              precision=Float32) isa ParticleConfig3D{Float32}

    # A slow, uniform flow on a large domain moves every particle the same way.
    model = QGYBJModel(grid=RectilinearGrid(size=(8, 8, 2), extent=(1e6, 1e6, 1000.0)),
        coriolis=FPlane(f=1e-4), stratification=ConstantStratification(N²=1e-5),
        flow=FixedFlow(), verbose=false)
    speed = 4e-4
    set!(model; ψ=(x, y, z) -> -speed * 1e6 / (2π) * sin(2π * y / 1e6), pv_method=:none)
    initialize_particles!(model, particles_in_box(-500.0; x_max=1e6, y_max=1e6, nx=4, ny=1))
    simulation = Simulation(model; Δt=60.0, stop_iteration=1440, output=false,
                            diagnostics=false, verbose=false)
    start = copy(model.particles.particles.x)
    run!(simulation)
    moved = model.particles.particles.x .- start
    @test all(isapprox.(moved, speed * 86400; rtol=1e-6))
end

@testset "Particle helpers place what they promise" begin
    # The top level used to be dropped.
    config = particles_in_grid_3d(x_max=1.0, y_max=1.0, z_min=-500.0, z_max=-100.0,
                                  nx=1, ny=1, nz=5)
    model = particle_test_model()
    initialize_particles!(model, config)
    @test sort(Array(model.particles.particles.z)) ≈ [-500.0, -400.0, -300.0, -200.0, -100.0]

    # The random disk honours its seed.
    disk(seed) = particles_in_circle(-500.0; center=(5e4, 5e4), radius=1e4, n=20,
                                     pattern=:random, seed)
    @test disk(1).custom_x == disk(1).custom_x
    @test disk(1).custom_x != disk(2).custom_x
    @test all(hypot.(disk(1).custom_x .- 5e4, disk(1).custom_y .- 5e4) .<= 1e4 * (1 + 1e-12))
    @test_throws ArgumentError particles_in_circle(-500.0; center=(0.0, 0.0), radius=-1.0)
    @test_throws ArgumentError particles_in_circle(-500.0; center=(0.0, 0.0), radius=1.0,
                                                   pattern=:spiral)

    # The rings' shares grow as their circumference and add up to n. They
    # used to overshoot n, which cut the outer ring short (16 of 25 for
    # n = 50) and left it half as dense as the others.
    for n in (8, 50, 300)
        rings = particles_in_circle(-500.0; center=(5e4, 5e4), radius=1e4, n=n,
                                    pattern=:rings)
        radii = round.(hypot.(rings.custom_x .- 5e4, rings.custom_y .- 5e4); sigdigits=8)
        levels = sort(unique(radii))
        counts = [count(==(r), radii) for r in levels]
        @test sum(counts) == n
        @test last(levels) ≈ 1e4
        @test all(abs.(counts .- n .* levels ./ sum(levels)) .<= 1)
    end

    # A single layer without z_levels lies mid-interval: range() rejected it.
    layer = ParticleConfig3D{Float64}(x_max=1e5, y_max=1e5, z_min=-500.0, z_max=-100.0,
                                      distribution_type=LAYERED, nx_particles=2,
                                      ny_particles=2, nz_particles=1)
    initialize_particles!(model, layer)
    @test model.particles.particles.np == 4
    @test all(==(-300.0), Array(model.particles.particles.z))
end

@testset "Particle configurations are validated" begin
    @test_throws ArgumentError particles_in_box(-500.0; x_max=1.0, y_max=1.0, save_interval=-1.0)
    @test_throws ArgumentError particles_in_box(-500.0; x_max=1.0, y_max=1.0, max_save_points=0)
    @test_throws ArgumentError particles_in_box(-500.0; x_max=1.0, y_max=1.0, nx=0)
    @test_throws ArgumentError particles_in_box(-500.0; x_max=1.0, y_max=1.0,
                                                particle_advec_time=NaN)
    @test_throws ArgumentError particles_in_box(NaN; x_max=1.0, y_max=1.0)
    # ParticleConfig3D raised AssertionErrors, which can be compiled out.
    @test_throws ArgumentError ParticleConfig3D{Float64}(x_max=1.0, y_max=1.0, z_min=0.0,
                                                         z_max=-1.0)
    @test_throws ArgumentError particles_in_layers([-1.0, -1.0]; x_max=1.0, y_max=1.0)
    @test_throws ArgumentError particles_custom(Tuple{Float64, Float64, Float64}[])
    # Invalid methods were accepted until the particles were initialized.
    @test_throws ArgumentError particles_in_box(-500.0; x_max=1.0, y_max=1.0,
                                                wave_motion=:mean)
    @test_throws ArgumentError particles_in_box(-500.0; x_max=1.0, y_max=1.0,
                                                integration_method=:rk3)
    @test_throws ArgumentError particles_in_grid_3d(x_max=1.0, y_max=1.0, z_max=1.0,
                                                    integration_method=:rk3)
    # The 3D release time is checked as in ParticleConfig.
    @test_throws ArgumentError particles_in_layers([-0.5]; x_max=1.0, y_max=1.0,
                                                   particle_advec_time=Inf)

    # A depth given as a positive number lies above the lid: an error, rather
    # than particles clamped to the surface.
    model = particle_test_model()
    @test_throws ArgumentError initialize_particles!(
        model, particles_in_box(500.0; x_max=1e5, y_max=1e5))
    @test model.particles === nothing
end

@testset "Re-initializing a tracker replaces its particles" begin
    model = particle_test_model()
    initialize_particles!(model, particles_in_box(-500.0; x_max=1e5, y_max=1e5,
                                                  nx=3, ny=3, save_interval=0.0))
    tracker = model.particles
    particles = tracker.particles
    smaller = particles_in_box(-200.0; x_max=1e5, y_max=1e5, nx=2, ny=1,
                               integration_method=:euler, wave_motion=:instantaneous)
    initialize_particles!(tracker, smaller)
    @test tracker.particles === particles
    @test particles.np == 2
    @test length(particles.x) == length(particles.z) == length(particles.id) == 2
    @test all(==(-200.0), Array(particles.z))
    @test tracker.config === smaller
    @test isempty(particles.time_history)   # the new config keeps no history
    @test !tracker.current.valid
end

@testset "Rejected particle positions leave the tracker intact" begin
    model = particle_test_model()
    try
        set!(model; ψ=cellular_flow)
        config = particles_in_box(-500.0; x_max=1e5, y_max=1e5, nx=2, ny=2,
                                  save_interval=0.0)
        initialize_particles!(model, config)
        advect_particles!(model, 0.1)
        tracker = model.particles
        particles = tracker.particles
        arrays = (particles.x, particles.y, particles.z)
        positions = map(copy, arrays)
        history = copy(particles.time_history)
        invalid_box = particles_in_box(-1500.0; x_max=1e5, y_max=1e5, nx=1, ny=1)
        invalid_volume = particles_custom([(0.0, 0.0, -1500.0)])

        for invalid in (invalid_box, invalid_volume)
            @test_throws ArgumentError initialize_particles!(tracker, invalid)
            @test tracker.config === config
            @test tracker.particles === particles
            @test all(map(===, (particles.x, particles.y, particles.z), arrays))
            @test (particles.x, particles.y, particles.z) == positions
            @test particles.time_history == history
            @test particles.time == 0.1
            @test tracker.released && tracker.current.valid
        end
        advect_particles!(model, 0.1)
        @test particles.time_history == [0.0, 0.1, 0.2]
    finally
        finalize_model!(model)
    end
end

@testset "Particles join the time axis of each run" begin
    # Restored: the initial record takes the restart time.
    mktempdir() do directory
        model = particle_test_model(f=1e-4)
        simulation = Simulation(model; Δt=10.0, stop_iteration=3,
            output=NetCDFOutput(path=directory, schedule=IterationInterval(1)),
            diagnostics=false, verbose=false)
        set!(simulation; ψ=cellular_flow)
        run!(simulation)

        restored_model = particle_test_model(f=1e-4)
        restored = Simulation(restored_model; Δt=10.0, stop_iteration=6,
                              output=false, diagnostics=false, verbose=false)
        initialize_particles!(restored, particles_in_box(-500.0; x_max=1e5, y_max=1e5,
                                                         nx=2, ny=2, save_interval=20.0))
        restore!(restored, joinpath(directory, "state0004.nc"))
        run!(restored)
        # Recorded at the restart time, then at multiples of 20 s.
        @test restored_model.particles.particles.time_history ≈ [30.0, 40.0, 60.0]
    end

    # Particles released within a step move over the rest of it. They keep
    # moving when a new simulation resets the clock.
    model = particle_test_model()
    initialize_particles!(model, particles_in_box(-500.0; x_max=1e5, y_max=1e5,
                                                  nx=2, ny=2, save_interval=0.1,
                                                  particle_advec_time=0.15))
    first_run = Simulation(model; Δt=0.1, stop_iteration=2, output=false,
                           diagnostics=false, verbose=false)
    set!(first_run; ψ=cellular_flow)
    before = copy(Array(model.particles.particles.y))
    run!(first_run)
    @test model.particles.released
    @test Array(model.particles.particles.y) != before
    before = copy(Array(model.particles.particles.y))
    records = length(model.particles.particles.time_history)
    second_run = Simulation(model; Δt=0.1, stop_iteration=1, output=false,
                            diagnostics=false, verbose=false)
    @test_logs (:warn, r"continue from t = 0.0") match_mode=:any run!(second_run)
    # The clock restarted below particle_advec_time, which no longer holds them.
    @test Array(model.particles.particles.y) != before
    @test model.particles.particles.time_history[(records + 1):end] ≈ [0.0, 0.1]
end

@testset "Tracker-level advection uses its model's coefficients" begin
    model = particle_test_model(f=1e-4)
    set!(model; ψ=cellular_flow, waves=SurfaceWave(amplitude=0.1, scale=200.0))
    config = particles_in_box(-100.0; x_max=1e5, y_max=1e5, nx=2, ny=2,
                              wave_motion=:instantaneous)
    initialize_particles!(model, config)
    advect_particles!(model, 60.0; current_time=0.0)
    expected = (copy(Array(model.particles.particles.x)),
                copy(Array(model.particles.particles.y)))

    initialize_particles!(model, config)
    tracker = model.particles
    # f = 1 and N² = 1 used to be the defaults here.
    advect_particles!(tracker, model.fields, model.runtime.geometry, 60.0, 0.0)
    @test Array(tracker.particles.x) == expected[1]
    @test Array(tracker.particles.y) == expected[2]
    @test tracker.inertial_frequency == 1e-4
end

@testset "Interpolation needs a recorded velocity" begin
    model = particle_test_model()
    initialize_particles!(model, particles_in_box(-500.0; x_max=1e5, y_max=1e5))
    # It returned (0, 0) before the first snapshot.
    @test_throws ArgumentError interpolate_velocity_at_position(
        5e4, 5e4, -500.0, model.particles)
    advect_particles!(model, 1.0)
    @test all(isfinite, interpolate_velocity_at_position(5e4, 5e4, -500.0, model.particles))
end

@testset "Particle files sort and are named uniquely" begin
    mktempdir() do directory
        model = particle_test_model()
        initialize_particles!(model, particles_in_box(-500.0; x_max=1e5, y_max=1e5,
                                                      nx=2, ny=2))
        manager = ParticleOutputManager(directory; save_interval_iter=1,
                                        output_mode=:snapshots)
        run!(Simulation(model; Δt=1.0, stop_iteration=2, output=false,
                        diagnostics=false, particle_output=manager, verbose=false))
        names = filter(endswith(".nc"), readdir(joinpath(directory, "particles")))
        @test names == ["particles_00000000.nc", "particles_00000001.nc",
                        "particles_00000002.nc"]
    end

    # Levels closer than the old 3-decimal rounding no longer collide.
    mktempdir() do directory
        model = particle_test_model()
        initialize_particles!(model, particles_in_layers(
            [-123.4, -123.1]; x_max=1e5, y_max=1e5, nx=2, ny=2, save_interval=0.0))
        files = write_particle_trajectories_by_zlevel(
            joinpath(directory, "levels"), model.particles)
        @test length(files) == 2
        @test allunique(values(files))
        @test all(isfile, values(files))
        @test sort(basename.(collect(values(files)))) ==
              ["levels_z-123p1.nc", "levels_z-123p4.nc"]
    end

    # Splitting needs a history.
    model = particle_test_model()
    initialize_particles!(model, particles_in_box(-500.0; x_max=1e5, y_max=1e5))
    @test_throws ArgumentError UPA.enable_auto_file_splitting!(model.particles, "unused")
end

# The integrators by themselves, with an analytic cellular velocity.
struct CellularVelocity end
UPA._particle_velocity(x, y, z, fraction, ::CellularVelocity) =
    (-sin(x) * cos(y), cos(x) * sin(y))

function integrate_cellular(method, Δt, duration)
    x, y = 0.3, 1.1
    for _ in 1:round(Int, duration / Δt)
        x, y = UPA._integrate(Val(method), x, y, 0.0, Δt, CellularVelocity())
    end
    return [x, y]
end

@testset "Particle integrators converge at their order" begin
    # A velocity that varies along the trajectory, so every stage position
    # matters (with RK2's midpoint at the start, all 169 earlier particle
    # tests still passed).
    for (method, low, high) in ((:euler, 1.8, 2.2), (:rk2, 3.6, 4.4), (:rk4, 12.0, 20.0))
        reference = integrate_cellular(method, 1e-4, 2.0)
        errors = [maximum(abs, integrate_cellular(method, Δt, 2.0) .- reference)
                  for Δt in (0.1, 0.05, 0.025)]
        ratios = errors[1:2] ./ errors[2:3]
        @test all(ratio -> low < ratio < high, ratios)
    end

    # The same through a model with the steady flow ψ = sin x sin y: the
    # particles follow its streamlines, and the errors fall at the method's order.
    grid = RectilinearGrid(size=(32, 32, 2), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
        closure=HorizontalHyperdiffusivity(flow=FlowHyperdiffusivity(coefficient=0),
                                           wave=WaveHyperdiffusivity(coefficient=0)),
        verbose=false)
    set!(model; ψ=(x, y, z) -> sin(x) * sin(y), pv_method=:none)
    starts = [(0.3, 1.1, -0.5), (2.0, 0.7, -0.5), (4.0, 5.0, -0.5)]
    function final_positions(method, interpolation, Δt)
        initialize_particles!(model, particles_custom(starts;
            integration_method=method, interpolation_method=interpolation))
        run!(Simulation(model; Δt, stop_time=2.0, output=false, diagnostics=false,
                        verbose=false))
        return copy(model.particles.particles.x), copy(model.particles.particles.y)
    end
    for (method, interpolation, low, high, drift) in
            ((:rk2, TRICUBIC, 3.6, 4.4, 1e-4), (:rk4, QUINTIC, 12.0, 20.0, 1e-8))
        x, y = final_positions(method, interpolation, 1 / 512)
        errors = map((1 / 8, 1 / 16, 1 / 32)) do Δt
            xΔ, yΔ = final_positions(method, interpolation, Δt)
            maximum(hypot.(xΔ .- x, yΔ .- y))
        end
        @test all(ratio -> low < ratio < high, errors[1:2] ./ errors[2:3])
        ψ₀ = [sin(x₀) * sin(y₀) for (x₀, y₀, _) in starts]
        @test maximum(abs, sin.(x) .* sin.(y) .- ψ₀) < drift
    end
end
