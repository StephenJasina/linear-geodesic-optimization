Toy examples where reroutes occur.
* `link_outage`: A single relatively critical link suffers an outage, so traffic is forced to be rerouted (the link stays in the topology with no traffic on it)
* `link_removed`: The same single-link outages as `link_outage`, but the failed link is also removed from the network topology (it is absent from `links`), so the network graph changes between snapshots.
* `partial_reroute`: Similar to `link_outage`, but only some of the routes passing through the affected link are affected. This example is inspired by the behavior of ESnet, where certain routes are preemptively changed when large amounts of data are expected.
