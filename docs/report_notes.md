# Report Notes

## What We Built

- A centralized Fashion-MNIST baseline using a convolutional neural network.
- A federated learning simulator with five logical clients.
- Two data partition modes:
  - IID split, where each client gets a balanced random subset.
  - Non-IID split, where clients get label-skewed shards.
- A server-side FedAvg aggregation step that combines client updates by sample count.
- A participation and dropout simulator so we can study unreliable client availability.

## Design Decisions And Trade-Offs

- We kept the same CNN architecture for centralized and federated runs so the comparison stays fair.
- We simulate clients in one process rather than deploying across machines. This keeps the project simple and reproducible, but it is not a production distributed system.
- We use FedAvg because it is the standard baseline for federated learning and easy to explain during a presentation.
- We support both IID and non-IID splits because federated learning usually looks much better under IID than in realistic skewed data settings.
- We model client unreliability with participation rate and dropout rate instead of building a full networking layer. This lets us test the main systems idea without spending the whole project on infrastructure.

## Security Gaps To Mention

These are important to say clearly during the presentation, because federated learning is often presented as "private by default," which is not fully true.

- No secure aggregation:
  The server directly receives each client model update, so in a real system the server could inspect individual client contributions.
- No client authentication:
  Our simulation assumes all clients are trusted. A real deployment would need authentication to prevent fake or malicious clients from joining.
- No encryption in transit:
  We are not sending real network traffic, but a production system would need TLS or another secure transport layer.
- No differential privacy:
  Model updates may still leak information about local data. Federated learning reduces raw data sharing, but it does not automatically guarantee privacy.
- No poisoning or Byzantine defenses:
  A malicious client could send harmful updates and distort the global model.
- No audit or trust layer:
  We do not log suspicious behavior, verify update norms, or quarantine abnormal clients.

## Security Improvements For Future Work

- Add secure aggregation so the server only sees the aggregated result.
- Add authenticated clients and signed updates.
- Add differential privacy noise or gradient clipping.
- Add anomaly detection or robust aggregation methods against poisoned updates.
- Add a real transport layer if the project evolves beyond local simulation.

## Experiment Story

- First, show the centralized baseline as the upper reference point for this architecture.
- Then run federated IID to show the cleanest federated case.
- Then run federated non-IID to show the harder and more realistic setting.
- Finally add partial participation and dropout to show how unreliable clients can hurt convergence.

## Good Result Framing

- If federated IID gets close to the centralized baseline, that is a success: it shows the basic pipeline works.
- If non-IID performs worse, that is expected and actually supports your understanding of federated challenges.
- If dropout hurts performance, frame that as an intentional systems stress test rather than a failure.
- The key message is not just final accuracy; it is how data heterogeneity and unreliable participation affect training dynamics.
