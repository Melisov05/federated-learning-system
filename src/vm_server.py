"""
vm_server.py — Central aggregation server for VM-based federated learning.

Run on VM1 (server):
    python -m src.vm_server --rounds 10 --num-clients 5 --participation-rate 1.0

The server:
  1. Waits for all clients to register
  2. Selects participating clients for the round
  3. Broadcasts the global model to selected clients
  4. Collects updates from clients
  5. Aggregates via FedAvg
  6. Continues even if some selected clients time out
"""

import argparse
import copy
import io
import os
import random
import threading
import time

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    DEVICE,
    FEDERATED_ROUNDS,
    METRICS_DIR,
    MODEL_DIR,
    NUM_CLIENTS,
    PARTICIPATION_RATE,
    RANDOM_SEED,
)
from src.data import get_fashion_mnist_datasets
from src.model import FashionCNN
from src.train_centralized import evaluate
from src.utils import save_metrics

app = Flask(__name__)

lock = threading.Lock()
server_rng = random.Random(RANDOM_SEED)
state = {
    "round":          1,
    "total_rounds":   FEDERATED_ROUNDS,
    "num_clients":    NUM_CLIENTS,
    "participation_rate": PARTICIPATION_RATE,
    "round_timeout":  60.0,
    "min_updates":    1,
    "registered":     {},
    "client_config":  None,
    "selected_clients": [],
    "updates":        {},
    "global_model":   None,
    "round_metrics":  [],
    "status":         "waiting",
}

model       = FashionCNN().to(DEVICE)
criterion   = nn.CrossEntropyLoss()
_, test_ds  = get_fashion_mnist_datasets()
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)


def state_dict_to_bytes(sd):
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getvalue()


def bytes_to_state_dict(b):
    buf = io.BytesIO(b)
    return torch.load(buf, map_location=DEVICE)


def weighted_average(client_updates):
    total = sum(u["data_size"] for u in client_updates)
    base  = copy.deepcopy(client_updates[0]["state_dict"])
    for key, tensor in base.items():
        if torch.is_floating_point(tensor):
            weighted = torch.zeros_like(tensor)
            for u in client_updates:
                weighted += u["state_dict"][key] * (u["data_size"] / total)
            base[key] = weighted
        else:
            base[key] = client_updates[-1]["state_dict"][key]
    return base


def _start_round_locked():
    selected_count = max(1, int(len(state["registered"]) * state["participation_rate"]))
    selected_count = min(selected_count, len(state["registered"]))
    selected_clients = sorted(server_rng.sample(list(state["registered"].keys()), selected_count))

    state["selected_clients"] = selected_clients
    state["updates"] = {}
    state["status"] = "training"

    round_number = state["round"]
    print(f"\n[Round {round_number}] selected clients: {selected_clients}")

    timeout_thread = threading.Thread(
        target=_round_timeout_watcher,
        args=(round_number,),
        daemon=True
    )
    timeout_thread.start()


def _advance_without_updates(round_number):
    with lock:
        if state["round"] != round_number:
            return
        selected_clients = list(state["selected_clients"])

    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"\n[Round {round_number}] no updates received before timeout. Keeping previous global model.")

    with lock:
        state["round_metrics"].append({
            "round": round_number,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "selected_clients": selected_clients,
            "active_clients": [],
            "dropped_clients": selected_clients,
            "num_clients": 0,
            "timeout_used": True,
        })
        state["selected_clients"] = []
        state["updates"] = {}

        if round_number >= state["total_rounds"]:
            state["status"] = "done"
            _save_metrics()
            print("\n✓ Training complete.")
        else:
            state["round"] += 1
            _start_round_locked()


def _round_timeout_watcher(round_number):
    time.sleep(state["round_timeout"])

    with lock:
        if state["status"] != "training" or state["round"] != round_number:
            return
        received_updates = len(state["updates"])
        state["status"] = "aggregating"

    if received_updates >= state["min_updates"]:
        print(f"\n[Round {round_number}] timeout reached. Aggregating {received_updates} update(s).")
        aggregate_and_advance(round_number, timeout_used=True)
    else:
        _advance_without_updates(round_number)


def aggregate_and_advance(round_number, timeout_used=False):
    """Called when enough client updates are received for this round."""
    with lock:
        if state["round"] != round_number:
            return
        updates = list(state["updates"].values())
        active_clients = list(state["updates"].keys())
        selected_clients = list(state["selected_clients"])

    new_sd = weighted_average(updates)
    model.load_state_dict(new_sd)

    test_loss, test_acc = evaluate(model, test_loader, criterion)

    print(f"\n[Round {round_number}] test_acc={test_acc:.4f}  test_loss={test_loss:.4f}")

    with lock:
        state["round_metrics"].append({
            "round":         round_number,
            "test_loss":     test_loss,
            "test_accuracy": test_acc,
            "selected_clients": selected_clients,
            "active_clients": active_clients,
            "dropped_clients": [client_id for client_id in selected_clients if client_id not in active_clients],
            "num_clients":   len(updates),
            "timeout_used":  timeout_used,
        })
        state["global_model"] = copy.deepcopy(new_sd)
        state["selected_clients"] = []
        state["updates"] = {}

        if round_number >= state["total_rounds"]:
            state["status"] = "done"
            _save_metrics()
            print("\n✓ Training complete.")
        else:
            state["round"] += 1
            _start_round_locked()


def _save_metrics():
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR,   exist_ok=True)
    rm   = state["round_metrics"]
    data = {
        "num_clients":        state["num_clients"],
        "rounds":             state["total_rounds"],
        "participation_rate": state["participation_rate"],
        "round_timeout_seconds": state["round_timeout"],
        "min_updates": state["min_updates"],
        "client_config": state["client_config"],
        "round_metrics":      rm,
        "final_test_loss":    rm[-1]["test_loss"]     if rm else None,
        "final_test_accuracy":rm[-1]["test_accuracy"] if rm else None,
        "best_test_accuracy": max(r["test_accuracy"] for r in rm) if rm else None,
    }
    save_metrics(data, os.path.join(METRICS_DIR, "federated_vm_metrics.json"))
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "fashion_cnn_vm.pt"))




@app.route("/register", methods=["POST"])
def register():
    """Client calls this once at startup."""
    data      = request.get_json()
    client_id = data["client_id"]
    data_size = data["data_size"]
    client_config = {
        "split": data.get("split"),
        "num_clients": data.get("num_clients"),
        "seed": data.get("seed"),
        "shards_per_client": data.get("shards_per_client"),
        "local_epochs": data.get("local_epochs"),
    }

    with lock:
        should_start = False
        if state["status"] != "waiting" and client_id not in state["registered"]:
            return jsonify({"error": "Registration closed"}), 400
        if state["client_config"] is None:
            state["client_config"] = client_config
        elif state["client_config"] != client_config:
            return jsonify({
                "error": "Client configuration does not match the existing federation config."
            }), 400
        state["registered"][client_id] = {"data_size": data_size}
        n_reg  = len(state["registered"])
        needed = state["num_clients"]
        print(f"[Register] client={client_id}  data_size={data_size}  ({n_reg}/{needed})")

        if state["status"] == "waiting" and n_reg >= needed:
            state["global_model"] = copy.deepcopy(model.state_dict())
            should_start = True

    if should_start:
        with lock:
            print(f"\n✓ All {needed} clients registered. Starting round 1.\n")
            _start_round_locked()

    return jsonify({"status": "ok", "client_id": client_id})


@app.route("/get_model", methods=["GET"])
def get_model():
    """Client polls this to get the current global model + round info."""
    with lock:
        status = state["status"]
        rnd    = state["round"]
        sd     = state["global_model"]
        selected_clients = list(state["selected_clients"])

    client_id = request.headers.get("X-Client-Id")

    if status == "waiting":
        return jsonify({"status": "waiting"}), 202
    if status == "done":
        return jsonify({"status": "done"}), 200
    if sd is None:
        return jsonify({"status": "waiting"}), 202
    if client_id not in selected_clients:
        return jsonify({"status": "idle", "round": rnd}), 200

    buf = io.BytesIO()
    torch.save(sd, buf)
    model_bytes = buf.getvalue()

    from flask import Response
    resp = Response(model_bytes, mimetype="application/octet-stream")
    resp.headers["X-Round"]  = str(rnd)
    resp.headers["X-Status"] = status
    return resp


@app.route("/submit_update", methods=["POST"])
def submit_update():
    """Client posts its updated weights after local training."""
    client_id = request.headers.get("X-Client-Id")
    data_size = int(request.headers.get("X-Data-Size", 0))
    rnd       = int(request.headers.get("X-Round", 0))

    sd = bytes_to_state_dict(request.data)

    with lock:
        if rnd != state["round"]:
            return jsonify({"error": f"Wrong round {rnd}, expected {state['round']}"}), 400
        if state["status"] != "training":
            return jsonify({"error": f"Server is not accepting updates in status={state['status']}"}), 409
        if client_id not in state["selected_clients"]:
            return jsonify({"error": f"Client {client_id} is not selected for round {rnd}"}), 400
        state["updates"][client_id] = {"state_dict": sd, "data_size": data_size}
        n_updates = len(state["updates"])
        n_clients = len(state["selected_clients"])
        print(f"[Round {rnd}] update from {client_id}  ({n_updates}/{n_clients})")
        ready = n_updates >= n_clients
        if ready:
            state["status"] = "aggregating"

    if ready:
        threading.Thread(
            target=aggregate_and_advance,
            args=(rnd, False),
            daemon=True
        ).start()

    return jsonify({"status": "ok"})


@app.route("/status", methods=["GET"])
def get_status():
    with lock:
        return jsonify({
            "status":     state["status"],
            "round":      state["round"],
            "total":      state["total_rounds"],
            "registered": list(state["registered"].keys()),
            "selected_clients": list(state["selected_clients"]),
            "updates":    list(state["updates"].keys()),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=FEDERATED_ROUNDS)
    parser.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--participation-rate", type=float, default=PARTICIPATION_RATE)
    parser.add_argument("--round-timeout", type=float, default=60.0)
    parser.add_argument("--min-updates", type=int, default=1)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    if args.num_clients <= 0:
        raise ValueError("num-clients must be positive.")
    if args.rounds <= 0:
        raise ValueError("rounds must be positive.")
    if not 0 < args.participation_rate <= 1:
        raise ValueError("participation-rate must be in the range (0, 1].")
    if args.round_timeout <= 0:
        raise ValueError("round-timeout must be positive.")
    if args.min_updates <= 0:
        raise ValueError("min-updates must be positive.")
    if args.min_updates > args.num_clients:
        raise ValueError("min-updates cannot exceed num-clients.")

    with lock:
        state["total_rounds"] = args.rounds
        state["num_clients"] = args.num_clients
        state["participation_rate"] = args.participation_rate
        state["round_timeout"] = args.round_timeout
        state["min_updates"] = args.min_updates
    server_rng.seed(args.seed)

    print(
        f"Server starting — waiting for {args.num_clients} clients on port {args.port} "
        f"(participation={args.participation_rate}, timeout={args.round_timeout}s)"
    )
    app.run(host="0.0.0.0", port=args.port, threaded=True)
