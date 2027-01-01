# [Stratification](@id stratification)

```@meta
CurrentModule = QGYBJplus
```

The vertical coordinate is cell centered and, by default, spans negative
depth to zero. Runtime coefficients contain `N²` evaluated at the cell
centers `model.grid.z`, together with `N²_face` evaluated at each cell's
upper face `model.grid.z_faces[2:end]`. The Boussinesq elliptic coefficient
is the face-based array `a_ell = f²/N²_face`.

Every profile except [`AnalyticalProfile`](@ref) is defined by depth below
the surface: `evaluate_N2(profile, z)` takes the depth as `-z`. A grid whose
top is not at z = 0, such as `z=(0, 4000)`, samples them at `z - z_top`, so
that depths are always measured below its lid. An `AnalyticalProfile` is a
function of the grid's own z.

## Constant profile

```julia
stratification = ConstantStratification(N²=1e-5)
model = QGYBJModel(grid=grid, stratification=stratification)
```

## Analytical profile

```julia
N²_function = z -> 1e-5 + 4e-5 * exp(-((z + 100.0) / 40.0)^2)
profile = AnalyticalProfile(N²_function; returns=:N²)
model = QGYBJModel(grid=grid, stratification=profile)
```

Use `returns=:N` when the function returns buoyancy frequency instead of its
square. `precision=Float32` selects a different profile precision.

## Built-in profiles

The exported profile families include `ConstantN`, `SkewedGaussian`,
`TanhProfile`, `ExponentialProfile`, `PiecewiseProfile`, and `FileProfile`.
They can be evaluated independently:

```julia
values = compute_stratification_profile(profile, grid)
value_at_depth = evaluate_N2(profile, -100.0)
```

`compute_stratification_profile` returns the cell-center samples used by
pointwise physics.

## File input

`load_stratification_from_file` reads a tabulated profile from a NetCDF file,
or from a JLD2 file when the name ends in `.jld2`:

```julia
profile = load_stratification_from_file("stratification.nc")
profile = load_stratification_from_file("ctd.jld2"; group="cast12")
model = QGYBJModel(grid=grid, stratification=profile)
```

The file holds a vertical coordinate named `z` or `depth` and N² named `N2`,
`N²`, or `n2`, as real arrays of equal length. `depth` is positive downward
and `z` positive upward, both from the surface, which is the top of the grid;
a `z` without negative values is read as depth. A CF `positive` attribute on
a NetCDF coordinate states its sign instead: `"down"` for depths below the
top of the grid, and `"up"` for heights, which are measured from the surface
when none of them is positive, as in ocean data, and are otherwise heights in
the grid's coordinates. The `z` of a QGYBJplus state file always holds
heights in the grid's coordinates, so N² reloaded from model output keeps its
place on any grid. When a state file includes `N2_face` and `z_face`, the
model uses those samples for its upper cell faces.
`group` selects a NetCDF group, or a JLD2 group, NamedTuple, or Dict; JLD2
arrays may also be ranges. Data in any other form can be passed as
`FileProfile{Float64}(name, depths, N²)`, with positive depths in increasing
order; the constructor checks them. The depths are measured below the top of
the grid, or below z = 0 in the grid's coordinates with `below_lid=false`.

The data need not be sorted or lie on the model's levels. The model
interpolates the profile linearly in depth to its own cell centers and upper
faces, so one file serves any vertical resolution. Each level takes the value
at its depth rather than an average over the cell, so smooth or bin-average a
finely sampled profile to the model's resolution first. Beyond the data, N²
is held at the nearest data value, and the model warns when this leaves more
than one grid spacing uncovered at the top or bottom of the domain.

Inspect external values before model construction:

```julia
errors, warnings = validate_stratification(values)
isempty(errors) || error(join(errors, "\n"))
```

Model construction requires finite, positive N² at cell centers and interior
faces. N² may vanish at the rigid lid. With one vertical layer, the model uses
the center sample to set the relative floor for a neutral lid. `validate_stratification`
returns as errors an empty profile, non-finite values, and N² ≤ 0; it warns
about N² above 100 or below 1e-6, which in s⁻² usually signal a units
mistake (abyssal N² can be below 1e-6, so judge that warning against your
data), and about jumps much larger than the profile's average change.
