# Compute spatial selectivity

For a cell located at `celldir`, we can compute the Spatial Information Criterion (SIC) like this

```julia
using Hipppocampus

sic = cd(celldir) do 
       Hippocampus.compute_skaggs_sic(Hippocampus.SpatialInformationContent, 1_000;smooth=true, 
                                                                                   smoothing_method=:laplace,
                                                                                   α=0.1, niter=50,trial_start=2,
                                                                                   min_speed=1.0, min_place_obs=5,
                                                                                   min_place_duration=0.05,
                                                                                   min_view_duration=0.02, min_view_obs=5,
                                                                                   nrefinements=(p=3,g=2))
end
```

This computes the SIC by first filtering out bins where the occupancy was at least 50ms for at least 5 trials (`min_place_duration`, `min_place_obs`), then smoothing the resulting map using a Laplace smoothing procedure with diffusion length α=0.1 with 50 iterations. We are also specifying that we want to only look at time points in the navigation phase (trial_start=2, i.e. after cue offset). 
The parameter `nrefinements` essentially specifies the bin size we will use when mapping spike counts to either position on the wall or gaze position; `p=3` essentially means using a 40 by 40 grid for the floor, while `g=2` means that we use a slightly coarser grid for the gaze space. With `nrefinments=(p=3,g=2)`, we get 1344 bins on the floor and a total of 1312 bins on the maze surfaces. 

To establish whether the computed SIC value is significant, we will be comparing it to the SIC value computed on surrogate data, obtained by randomly shifting spike times. For the example above, we will be creating 1,000 such surrogates. This is usually enough to get a sense of how much spatial information the cell contains compared to the shuffle, but to get real statistics, we would compare against at least 10,000 surrogates. 

To check whether the SIC is significant for this cell, we can compare the actual value, `sic.sic0` against the 97.5th percentile of the distribution of surrogate SIC values, `sic.sic`, like this:

```julia
sic.sic0 > percentile(sic.sic)
```

We can also conveniently compute this using the `issignficant` function in Hippocampus, which computes the significance at the specified p-value for most of the data the Hippocampus package computes. This is what it would look like here:

```julia

Hippocampus.issignificant(sic;pv_threshold=0.025)
```

We can plot the underlying spatial map used to compute the SIC. 

```julia
using CairoMakie
spm = cd(celldir) do
       Hippocampus.SpatialMapNew(;trial_start=2,min_speed=1.0, min_place_obs=5,min_place_duration=0.05, min_view_duration=0.02,
                                   min_view_obs=5,nrefinements=(p=3,g=2))
end

# smooth using the same parameters

spms = Hippocampus.SmoothedMap(spm;method=:laplace, α=0.1, niter=50)

with_theme(theme_minimal()) do
  fig = Figure(size=(600,250))
  Hippocampus.plotmap!(GridLayout(fig[1,1]), spm)
  Hippocampus.plotmap!(GridLayout(fig[1,2]), spms)
  Label(fig[1,1,Top()], "Raw map")
  Label(fig[1,2,Top()], "Smoothed map")
  fig
end
```
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/user-attachments/assets/aba30f57-4281-4d85-bb36-46a787e15dc0">
  <img width="600" height="250" alt="spatial_map_illustration" src="https://github.com/user-attachments/assets/7b2d0b12-68e3-4428-837f-8fb151637cd3#gh-light-mode-only" />
</picture>

The left panel shows the raw firing rate map, while the right panel shows the map after applying Laplace smoothing.

## Details on the smoothing
To get a better estimate of the *actual* spatial firing rate of a cell, we essentially treat each measured spike count and bin occupancy as samples from underlying distributions. To approximate these distributions, we smooth the spike counts and the occupancy separately, and then approximate the true underlying continuous firing rate as the ratio between the smoothed spike counts and the smoothed bin occupancy.

One challenge is applying smoothing in such a way that it respects the layout of the arena. For instance, when smoothing the floor, we want to make sure that we do not smooth inside the pillars. One way to achieve this would be to first smooth in an unconstrained manner, and then filter out the parts of the floor where the pillars are located. Depending on where activity in is located on the map, this approach could introduce distortion. For example, if a cell has a place field near one of the pillars, smoothing "over" that pillar using gaussian smoothing could allow activity to "bleed" over to the other side of the pillar. 
Another approach is to apply smoothing that respects the topology of the arena, i.e. that allows "mass" to "flow" naturally around boundaries. A natural candidate for this is the normalized Laplace matrix, which can be expressed in terms of the adjacency matrix $A_{ij}$ between two elements of the mesh,

$$ L_{ij} = I - D_{ik}A_{kl}D_{lj} $$

where 

$$ D_{ii} = \frac{1}{\sqrt{\sum_j A_{ij}}} $$

is a diagonal matrix with elements equal to the inverse of the sort of the degree of each element. Smoothing can then be done iteratively, by repeatedly multiplying the map $X$ with a smoothing matrix $G$ given by,

$$ G_{ij} = 1 - \alpha L_{ij} $$

where $\alpha$ is the smoothing factor.

In code, the smoothing function looks like this:

```julia
function laplace_smoothing(X::Matrix{T}, Ls::AbstractMatrix{T}, α::Real;niter=1000) where T <: Real
    G = I - α*Ls
    Xs = copy(X)
    # temporary storage
    Xs2 = copy(X)
    t0 = time()
    for _ in 1:niter
        # make sure we multiple with the columns of G since that is faster
        mul!(Xs2, Xs, G)
        Xs .= Xs2
    end
    t1 = time() - t0
    Xs
end
```

Here, we make use of the `BLAS` function `mul!` to perform the matrix multiplication in-place, thereby avoiding unnecessary memory allocation in the inner loop. 


To see why we should use Laplace smoothing over Gaussian smoothing on the un-occluded arena followed by masking, we'll consider a simple example. We create a toy cell with a spatial preference for locations right above the north-east pillar, along the pillar border. We can do that with following the code:

```julia
using Hippocampus, Meshes
m_floor = Hippocampus.repair_mesh(Shadow("xy")(Hippocampus.floor_topology3(;nrefinements=2)));    
# put a place field near one pillar
occupancy = zeros(nelements(m_floor))
weight = zeros(nelements(m_floor))

# this the center of the "pace field"
point = (5.0, 8.0)
# get the neighborhood
# choose a 7 element neighborhood around `point`
kn = KNearestSearch(m_floor,7)
idx = search(Meshes.Point(point...), kn) 

occupancy = ones(nelements(m_floor))
weight[idx] = rand(1:3, 7)
```

Next, we'll compare smoothing this map with a Laplace approach on the arena with the pillars, and compare the result to smoothing using a gaussian approach on the arena without the pillars. To make sure that the Laplace and Gaussian smoothing are equivalent on the same mesh, we'll also apply them both to the un-occluded arena. The result is shown below:

<picture>
 <img width="656" height="309" alt="spatial_smoothing_illustration_dark" src="https://github.com/user-attachments/assets/78eb88fa-89a8-49b2-a9ce-db00bd30db5e" />
</picture>

A) shows the original, unsmoothed map on the occluded maze, B) shows the map after applying Laplace smoothing with $\alpha=0.1$ and niter=100, E) shows D the map on the un-occluded arena after applying gaussian smoothing with a kernel size chosen to replicate the diffusion length of the Laplace smoothing as closely as possible, i.e.

$$ \sigma = h \sqrt{ \frac{n \alpha}{2}} $$

where $h$ is the spatial bin size and $n$ is the number of iterations. In E) we show the Laplace smoothing on the un-occluded arena, and F) shows that the difference between Gaussian and Laplace smoothing is negligible. However, C) shows the difference between Gaussian smoothing on the un-occluded map after masking (black area) and Laplace smoothing directly on the occluded map. This difference shows that the Gaussian smoothing tends to increase the value of the map around the edges of the pillar.
