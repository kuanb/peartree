# Map gallery

The same set of transit schedules can be viewed as straight graph edges or
as route alignments. Pass `include_route_geometry=True` when building the
graph to retain GTFS shapes. When a shape is missing or unusable, the route
layer connects the stops in sequence. Shape information lives separately
from travel weights.

![Straight graph edges and GTFS alignments share the same view](assets/gallery.png)

The side-by-side figure uses the repository's Caltrain fixture and a small
illustrative walk layer. Both panels use the same map bounds.

```python
graph = pt.load_feed_as_graph(feed, start, end, include_route_geometry=True)
fig, axes = plt.subplots(1, 2, layout="constrained")
pt.generate_plot(graph, style="graph", ax=axes[0])
pt.generate_plot(graph, style="route", ax=axes[1], walk_graph=walk_graph)
axes[1].set_xlim(axes[0].get_xlim())
axes[1].set_ylim(axes[0].get_ylim())
```

An existing directed OSMnx or NetworkX graph can supply street lines with
`walk_graph`. If a mixed graph is passed, `mode="walk"` edges supply the
walk network and `transfer=True` edges are drawn separately. The library
draws overlapping reverse street edges once and does not render street
nodes.

For a local georeferenced image, pass `peartree.plot.Raster` with the pixel
array, bounds, CRS and attribution. A caller can also pass a function as
`tile_provider`. The function receives the axes bounds and CRS and returns
a Raster. The default renderer uses no network access.

[Gallery script](https://github.com/kuanb/peartree/blob/master/examples/plot_gallery.py)
