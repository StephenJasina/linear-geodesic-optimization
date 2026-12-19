Toy examples where traffic volumes change.
* `two_clusters`: The traffic between two clusters increases. This effectively significantly increases the traffic along one particularly critical link. In terms of numbers, the traffic starts as a uniform distribution, and the traffic between the two clusters triples across the time span.
* `two_clusters_extreme`: This is identical to the `two_clusters` example, but the traffic sextuples instead.
* `die_out`: All traffic along a link dies out. This is a naive example of network behavior (compare to `../reroute/link_outage`)
* `two_clusters_die_out`: All traffic between two clusters (the same as in `two_clusters`) goes to $0$.
* `reroute_link_outage`: Traffic continuously shifts from the original routes to the routes avoiding link F-G. At each time step, every affected origin-destination pair splits its volume between its old and new route. The endpoints match `../reroute/link_outage/graph.json` and `../reroute/link_outage/graph_removed_FG.json`.
* `reroute_link_removed/<link>`: One directory per link. Frames 0 to 8 shift traffic from the original routes to the routes avoiding the link, exactly as in `reroute_link_outage` (so frame 8 carries no traffic on the link, matching `../reroute/link_outage/graph_removed_<link>.json`). Frame 9 then removes the drained link from the topology, matching `../reroute/link_removed/graph_removed_<link>.json`.

Run `python generate.py` to regenerate every example, or `python generate.py <name> ...` to regenerate only some.
