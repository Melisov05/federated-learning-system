# Presentation Outline

## 3 Minutes: Architecture

- Start with the problem: we want to train an image classifier without centralizing all client data.
- Explain the baseline first:
  - one CNN
  - Fashion-MNIST
  - centralized training gives the reference accuracy
- Then explain the federated version:
  - server keeps the global model
  - five logical clients each hold a partition of the training data
  - in each round, selected clients train locally
  - the server averages client updates with FedAvg
  - the global model is evaluated on the shared test set
- Show the two partition modes:
  - IID
  - non-IID label-skewed shards
- Show the reliability layer:
  - partial participation
  - client dropouts

## 3 Minutes: Design Decisions

- Why a CNN:
  Fashion-MNIST is an image task, so a CNN is a stronger and more appropriate baseline than a fully connected network.
- Why FedAvg:
  It is the standard first algorithm in federated learning and gives an understandable baseline before trying more advanced methods.
- Why simulation instead of distributed deployment:
  The goal was to study federated behavior and trade-offs first, not spend all project time on socket engineering.
- Why IID and non-IID:
  IID shows the best-case setup, while non-IID reflects more realistic client heterogeneity.
- Why add dropouts:
  Federated systems often have unreliable clients, so this makes the experiment closer to real conditions.
- Security trade-off:
  We focused on the learning pipeline first, but we explicitly note that privacy and trust protections are still missing.

## 2 Minutes: Demo

- Show the repo structure briefly:
  - centralized baseline files
  - federated training script
  - saved metrics files
- Run one command such as:
  `python -m src.train_federated --split iid --rounds 3`
- Point out the live round output:
  - selected clients
  - active vs dropped clients
  - test accuracy improving across rounds
- Open the saved JSON metrics and show:
  - client label distribution
  - per-round test accuracy
  - final saved model path

## 2 Minutes: Q&A Prep

- If asked why federated learning is useful:
  It reduces raw data centralization and lets clients train locally.
- If asked whether federated learning guarantees privacy:
  No. Data stays local, but updates can still leak information without extra privacy mechanisms.
- If asked why non-IID matters:
  Real users do not generate balanced, identical data distributions.
- If asked why your federated model may underperform centralized training:
  Local updates, label skew, and partial participation make optimization harder.
- If asked what you would add next:
  secure aggregation, client authentication, poisoning defenses, and richer experiment plots.
