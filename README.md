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

if you get an error, type `which python` if it says something like `python: aliased to /usr/bin/python3`, then type `unalias python` and run `python -m src.evaluate_saved_model` again

That loads `outputs/models/fashion_cnn_centralized.pt` and evaluates it on the Fashion-MNIST test set.


## Federated Training

Run an IID federated experiment:

```bash
python -m src.train_federated --split iid
```

Run a non-IID federated experiment:

```bash
python -m src.train_federated --split non_iid
```

Run a non-IID experiment with partial participation and client dropouts:

```bash
python -m src.train_federated --split non_iid --rounds 10 --participation-rate 0.6 --dropout-rate 0.2
```

## Distributed VM Version


- 1 VM runs the aggregation server
- 3 VMs run one client each (could be more clients, in demo there are 3 for demonstration purposes)
- clients communicate with the server over HTTP

Run on the server VM:

```bash
python -m src.vm_server --rounds 10 --num-clients 3 --participation-rate 1.0 --round-timeout 60
```

Run on each client VM after replacing `SERVER_VM_IP`:

```bash
python -m src.vm_client --server-ip SERVER_VM_IP --port 5000 --client-id client_1 --num-clients 3 --split iid
python -m src.vm_client --server-ip SERVER_VM_IP --port 5000 --client-id client_2 --num-clients 3 --split iid
python -m src.vm_client --server-ip SERVER_VM_IP --port 5000 --client-id client_3 --num-clients 3 --split iid
python -m src.vm_client --server-ip SERVER_VM_IP --port 5000 --client-id client_4 --num-clients 3 --split iid
python -m src.vm_client --server-ip SERVER_VM_IP --port 5000 --client-id client_5 --num-clients 3 --split iid
```

To demonstrate dropouts, either stop one client VM during a round or launch one client with:

```bash
python -m src.vm_client --server-ip SERVER_VM_IP --port 5000 --client-id client_5 --num-clients 3 --split iid --dropout-rate 0.5
```

Important:
- all clients must use the same `--split`, `--num-clients`, `--seed`, and `--shards-per-client`
- replace `SERVER_VM_IP` with the server VM address visible to the client VMs
- the VM server saves `outputs/metrics/federated_vm_metrics.json` and `outputs/models/fashion_cnn_vm.pt`

## Results Scripts

Generate the comparison table and chart:

```bash
python -m src.compare_results
```

Generate the per-round accuracy chart:

```bash
python -m src.plt_rounds
```

