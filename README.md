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


