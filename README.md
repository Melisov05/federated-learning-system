## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows activation:

```bash
.venv\Scripts\activate
```


Trained centralized base model file is already in the repo. To test:

```bash
python -m src.evaluate_saved_model
```

if you get an error, type "which python" if it says something like "python: aliased to /usr/bin/python3", then type "unalias python" and run "python -m src.evaluate_saved_model" again

That loads `outputs/models/fashion_cnn_centralized.pt` and evaluates it on the Fashion-MNIST test set.


## Next Steps After The Baseline

1. Partition Fashion-MNIST into 5 logical clients with an IID split.
2. Add a non-IID partitioner so each client gets skewed label distributions.
3. Implement client local training from a shared global model.
4. Implement FedAvg aggregation on the server.
5. Add partial participation and client dropout simulation.
6. Compare:
   - centralized baseline
   - federated IID
   - federated non-IID
   - federated non-IID with dropouts
