using Test
using JLD2
using NCDatasets
using QGYBJplus

@testset "Invalid cell-centre stratification with valid faces" begin
    grid = RectilinearGrid(size=(4, 4, 4), extent=(1., 1., 1.))
    for bad in (NaN, Inf, -Inf)
        profile = AnalyticalProfile(z -> z == last(grid.z) ? bad : 1.)
        @test_throws ArgumentError QGYBJModel(; grid, stratification=profile, verbose=false)
    end
end

@testset "File stratification coordinates" begin
    mktempdir() do directory
        path = joinpath(directory, "signed_z.nc")
        NCDataset(path, "c") do dataset
            dataset.dim["level"] = 3
            z = defVar(dataset, "z", Float64, ("level",))
            N² = defVar(dataset, "N2", Float64, ("level",))
            z[:] = [-100.0, -50.0, 0.0]
            N²[:] = [1.0, 2.0, 3.0]
        end

        profile = load_stratification_from_file(path)
        @test profile.z_data == [0.0, 50.0, 100.0]
        @test profile.N2_data == [3.0, 2.0, 1.0]
        @test evaluate_N2(profile, -50.0) == 2.0
        @test evaluate_N2(profile, -25.0) == 2.5
    end

    mktempdir() do directory
        path = joinpath(directory, "unsorted_depth.nc")
        NCDataset(path, "c") do dataset
            dataset.dim["level"] = 3
            depth = defVar(dataset, "depth", Float64, ("level",))
            N² = defVar(dataset, "N2", Float64, ("level",))
            depth[:] = [100.0, 0.0, 50.0]
            N²[:] = [1.0, 3.0, 2.0]
        end

        profile = load_stratification_from_file(path)
        @test profile.z_data == [0.0, 50.0, 100.0]
        @test profile.N2_data == [3.0, 2.0, 1.0]
    end

    mktempdir() do directory
        path = joinpath(directory, "legacy_positive_z.nc")
        NCDataset(path, "c") do dataset
            dataset.dim["level"] = 3
            z = defVar(dataset, "z", Float64, ("level",))
            N² = defVar(dataset, "N2", Float64, ("level",))
            z[:] = [0.0, 50.0, 100.0]
            N²[:] = [3.0, 2.0, 1.0]
        end

        profile = load_stratification_from_file(path)
        @test profile.z_data == [0.0, 50.0, 100.0]
        @test evaluate_N2(profile, -50.0) == 2.0
    end

    mktempdir() do directory
        path = joinpath(directory, "duplicate_depth.nc")
        NCDataset(path, "c") do dataset
            dataset.dim["level"] = 2
            depth = defVar(dataset, "depth", Float64, ("level",))
            N² = defVar(dataset, "N2", Float64, ("level",))
            depth[:] = [20.0, 20.0]
            N²[:] = [1.0, 2.0]
        end

        @test_throws ArgumentError load_stratification_from_file(path)
    end

    mktempdir() do directory
        path = joinpath(directory, "grouped.nc")
        NCDataset(path, "c") do dataset
            ocean = defGroup(dataset, "ocean")
            ocean.dim["level"] = 3
            defVar(ocean, "depth", Float64, ("level",))[:] = [100.0, 0.0, 50.0]
            defVar(ocean, "N2", Float64, ("level",))[:] = [1.0, 3.0, 2.0]
        end

        profile = load_stratification_from_file(path; group="ocean")
        @test profile.z_data == [0.0, 50.0, 100.0]
        @test profile.N2_data == [3.0, 2.0, 1.0]
        @test_throws "has no coordinate named z or depth" load_stratification_from_file(path)
        @test_throws "has no group" load_stratification_from_file(path; group="land")
    end
end

@testset "JLD2 stratification files" begin
    mktempdir() do directory
        path(name) = joinpath(directory, name)
        depth, N² = [100.0, 0.0, 50.0], [1.0, 3.0, 2.0]
        sorted(profile) = profile.z_data == [0.0, 50.0, 100.0] &&
                          profile.N2_data == [3.0, 2.0, 1.0]

        jldsave(path("plain.jld2"); depth, N2=N²)
        @test sorted(load_stratification_from_file(path("plain.jld2")))
        # The NetCDF sign convention applies, and ranges are accepted.
        jldsave(path("range.jld2"); z=range(-100, 0; length=3), N2=[1.0, 2.0, 3.0])
        @test sorted(load_stratification_from_file(path("range.jld2")))

        jldopen(path("nested.jld2"), "w") do file
            file["ocean/cast/depth"] = depth
            file["ocean/cast/N²"] = N²
            file["profile"] = (z=-depth, n2=Float32.(N²))
            file["table"] = Dict("depth" => depth, "N2" => N²)
            file["metadata"] = (source="CTD",)
        end
        for group in ("ocean/cast", "profile", "table")
            @test sorted(load_stratification_from_file(path("nested.jld2"); group))
        end
        @test_throws "it contains metadata, ocean, profile, table" load_stratification_from_file(path("nested.jld2"))
        @test_throws "has no group" load_stratification_from_file(
            path("nested.jld2"); group="ocean/ship")
        @test_throws "not a group" load_stratification_from_file(
            path("nested.jld2"); group="ocean/cast/depth")

        jldsave(path("gaps.jld2"); depth, N2=[1.0, missing, 2.0])
        @test_throws "without missing values" load_stratification_from_file(path("gaps.jld2"))
    end
end

@testset "File profiles are sampled on the model's vertical grid" begin
    mktempdir() do directory
        path = joinpath(directory, "profile.jld2")
        depth = [0.0, 50.0, 150.0, 400.0, 900.0, 1600.0, 2500.0]
        N² = [1e-5, 8e-5, 2e-5, 6e-6, 3e-6, 2e-6, 1.5e-6]
        jldsave(path; depth, N2=N²)
        profile = load_stratification_from_file(path)
        # Independent reference: linear in depth, end values held beyond the data.
        function interpolated(d)
            i = clamp(searchsortedlast(depth, d), 1, length(depth) - 1)
            α = clamp((d - depth[i]) / (depth[i + 1] - depth[i]), 0, 1)
            return (1 - α) * N²[i] + α * N²[i + 1]
        end
        build(grid) = QGYBJModel(; grid, coriolis=FPlane(f=1e-4),
                                 stratification=profile, verbose=false)

        grid = RectilinearGrid(size=(4, 4, 24), extent=(1e4, 1e4, 2500.0))
        model = @test_logs build(grid)
        try
            coefficients = model.runtime.coefficients
            @test coefficients.N² ≈ interpolated.(-grid.z)
            @test coefficients.N²_face ≈ interpolated.(-grid.z_faces[2:end])
        finally
            finalize_model!(model)
        end

        deeper = RectilinearGrid(size=(4, 4, 24), extent=(1e4, 1e4, 3000.0))
        model = @test_logs (:warn, r"cover depths 0\.0 to 2500\.0, but the domain spans depths 0\.0 to 3000\.0") build(deeper)
        try
            @test model.runtime.coefficients.N²[1] == N²[end]
        finally
            finalize_model!(model)
        end
    end
end

@testset "File heights are read in the grid's coordinates" begin
    # On a grid whose lid is at z = 1000, N² reloaded from a state file, or
    # read from a z stated to be positive up, came out upside down.
    grid = RectilinearGrid(size=(4, 4, 8), x=(0.0, 1e4), y=(0.0, 1e4), z=(0.0, 1000.0))
    build(stratification) = QGYBJModel(; grid, coriolis=FPlane(f=1e-4), stratification,
                                       flow=FixedFlow(), verbose=false)
    mktempdir() do directory
        model = build(TanhProfile{Float64}(0.01, 0.002, 300.0, 50.0))
        simulation = Simulation(model; Δt=1.0, stop_iteration=1, diagnostics=false,
                                output=NetCDFOutput(path=directory), verbose=false)
        run!(simulation)
        finalize_simulation!(simulation)
        path = joinpath(directory, "state0001.nc")
        state = load_stratification_from_file(path)
        coefficients = model.runtime.coefficients
        reloaded = build(state)
        rebuilt = reloaded.runtime.coefficients
        @test rebuilt.N² == coefficients.N²
        @test rebuilt.N²_face == coefficients.N²_face
        @test rebuilt.a_ell == coefficients.a_ell
        @test_logs restore!(reloaded, path)

        # Files without face samples still interpolate from their centers.
        legacy_path = joinpath(directory, "legacy_profile.nc")
        NCDataset(legacy_path, "c") do dataset
            dataset.attrib["wave_formulation"] = "YBJPlus"
            defVar(dataset, "z", grid.z, ("z",))
            defVar(dataset, "N2", coefficients.N², ("z",))
        end
        legacy = build(load_stratification_from_file(legacy_path))
        @test legacy.runtime.coefficients.N² == coefficients.N²
        @test legacy.runtime.coefficients.N²_face != coefficients.N²_face
        @test_logs (:warn, r"different N² profile \(N2_face\)") restore!(legacy, path)

        # N² = 1e-6 (1 + z / 500) at the heights z = 0, 500, and 1000.
        for (positive, coordinate) in (("up", [0.0, 500.0, 1000.0]),
                                       ("DOWN", [1000.0, 500.0, 0.0]))
            path = joinpath(directory, "$positive.nc")
            NCDataset(path, "c") do dataset
                dataset.dim["level"] = 3
                defVar(dataset, "z", coordinate, ("level",); attrib=Dict("positive" => positive))
                defVar(dataset, "N2", [1e-6, 2e-6, 3e-6], ("level",))
            end
            profile = load_stratification_from_file(path)
            @test compute_stratification_profile(profile, grid) ≈ 1e-6 .* (1 .+ grid.z ./ 500)
        end
    end
end

@testset "A stated direction does not move the surface" begin
    # `positive = "up"` gives the sign of z, not where it is measured from.
    # Ocean data carry it on heights below the surface, which were read as
    # heights in the grid's coordinates: on a grid from z = 0 to 1 every
    # level then lay above the data, and N² came out constant.
    heights, N² = [-0.9, -0.7, -0.5, -0.3, -0.1], [1.0, 2.0, 3.0, 4.0, 5.0]
    mktempdir() do directory
        for attributes in (Dict("positive" => "up"), Dict{String, String}())
            path = joinpath(directory, "$(length(attributes)).nc")
            NCDataset(path, "c") do dataset
                dataset.dim["z"] = 5
                defVar(dataset, "z", heights, ("z",); attrib=attributes)
                defVar(dataset, "N2", N², ("z",))
            end
            profile = load_stratification_from_file(path)
            @test profile.below_lid
            for z in ((0.0, 1.0), (-1.0, 0.0), (10.0, 11.0))
                grid = RectilinearGrid(size=(4, 4, 5), x=(0.0, 1.0), y=(0.0, 1.0), z=z)
                @test compute_stratification_profile(profile, grid) ≈ N²
            end
        end
    end
end

@testset "Single-level stratification validation" begin
    errors, warnings = validate_stratification([1.0])
    @test isempty(errors)
    @test isempty(warnings)
end

@testset "Piecewise profiles cover every depth" begin
    layers = PiecewiseProfile([10.0, 500.0, 4000.0], [0.01, 0.03])
    @test evaluate_N2(layers, -5.0) == 0.01^2      # above the first interface
    @test evaluate_N2(layers, -100.0) == 0.01^2
    @test evaluate_N2(layers, -1000.0) == 0.03^2
    @test evaluate_N2(layers, -5000.0) == 0.03^2   # below the last interface
    @test PiecewiseProfile([0, 500, 4000], [0.01, 0.03]) isa PiecewiseProfile{Float64}
    @test_throws ArgumentError PiecewiseProfile([0.0, 500.0], [0.01, 0.03])
    @test_throws ArgumentError PiecewiseProfile([0.0], Float64[])
    @test_throws ArgumentError PiecewiseProfile([500.0, 0.0, 1000.0], [0.01, 0.03])
end

@testset "Elliptic coefficients clamp N² relative to its range" begin
    # Abyssal N² of 1e-8 s⁻² is physical and must not be clamped.
    N² = [1e-8, 1e-6, 1e-5]
    @test a_ell_from_N2(N², 1e-4) ≈ 1e-8 ./ N²
    clamped = @test_logs (:warn, r"below √eps") a_ell_from_N2([1e-20, 1.0], 1.0)
    @test clamped[1] ≈ 1 / sqrt(eps(Float64))
    @test clamped[2] == 1
end

@testset "Analytic profiles check and promote their parameters" begin
    @test_throws ArgumentError ExponentialProfile(0.02, -0.3, 0.001)
    @test_throws ArgumentError ConstantN(-0.01)
    @test_throws ArgumentError TanhProfile(0.01, 0.02, 100.0, 0.0)
    @test_throws ArgumentError SkewedGaussian(1e-5, -1e-4, 100.0, 300.0, 1.0)
    @test_throws ArgumentError SkewedGaussian(1e-5, 1e-4, 100.0, NaN, 1.0)
    @test ExponentialProfile(1, 300, 2) isa ExponentialProfile{Float64}
    @test TanhProfile(0.01, 0.02, 100, 10.0) isa TanhProfile{Float64}
    @test ConstantN(1f0) isa ConstantN{Float32}
    @test SkewedGaussian{Float32}(1e-5, 1e-4, 100, 300, 1) isa SkewedGaussian{Float32}
    errors, _ = validate_stratification(range(1e-5, 1e-4; length=5))
    @test isempty(errors)
    errors, _ = validate_stratification(view([1e-5, -1e-5, 1e-5], 1:3))
    @test !isempty(errors)
end

@testset "Buoyancy frequencies cannot be negative" begin
    # N is squared, so a sign mistake passed for its magnitude.
    @test_throws ArgumentError PiecewiseProfile([0.0, 100.0], [-0.01])
    @test_throws ArgumentError PiecewiseProfile([0.0, 100.0], [NaN])
    @test_throws ArgumentError evaluate_N2(
        AnalyticalProfile(z -> -0.01; returns=:N), -10.0)
    @test evaluate_N2(AnalyticalProfile(z -> 0.01; returns=:N), -10.0) ≈ 1e-4
end

@testset "A single level may have no stratification at its lid" begin
    @test a_ell_from_N2([0.0], 2.0) == [4.0]
    @test_throws ArgumentError a_ell_from_N2([0.0, 0.0], 2.0)
end
