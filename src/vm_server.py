"""
vm_server.py — Central aggregation server for VM-based federated learning.

Run on VM1 (server):
    python vm_server.py --rounds 10 --num-clients 2

The server:
  1. Waits for all clients to register
  2. Broadcasts the global model
  3. Collects updates from clients
  4. Aggregates via FedAvg
  5. Repeats for N rounds
"""

import argparse
import copy
import io
import os
import threading
import time

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    DEVICE,
    METRICS_DIR,
    MODEL_DIR,
    FEDERATED_ROUNDS,
    NUM_CLIENTS,
)
from src.data import get_fashion_mnist_datasets
from src.model import FashionCNN
from src.train_centralized import evaluate
from src.utils import save_metrics

app = Flask(__name__)

lock = threading.Lock()
state = {
    "round":          1,
    "total_rounds":   FEDERATED_ROUNDS,
    "num_clients":    NUM_CLIENTS,
    "registered":     {},    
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


def aggregate_and_advance():
    """Called when all client updates are received for this round."""
    with lock:
        state["status"] = "aggregating"
        updates = list(state["updates"].values())

    new_sd = weighted_average(updates)
    model.load_state_dict(new_sd)

    test_loss, test_acc = evaluate(model, test_loader, criterion)
    rnd = state["round"]

    print(f"\n[Round {rnd}] test_acc={test_acc:.4f}  test_loss={test_loss:.4f}")

    with lock:
        state["round_metrics"].append({
            "round":         rnd,
            "test_loss":     test_loss,
            "test_accuracy": test_acc,
            "num_clients":   len(updates),
        })
        state["global_model"] = copy.deepcopy(new_sd)
        state["updates"]      = {}

        if rnd >= state["total_rounds"]:
            state["status"] = "done"
            _save_metrics()
            print("\n✓ Training complete.")
        else:
            state["round"]  += 1
            state["status"] = "training"


def _save_metrics():
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR,   exist_ok=True)
    rm   = state["round_metrics"]
    data = {
        "num_clients":        state["num_clients"],
        "rounds":             state["total_rounds"],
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

    with lock:
        if state["status"] != "waiting":
            return jsonify({"error": "Registration closed"}), 400
        state["registered"][client_id] = {"data_size": data_size}
        n_reg  = len(state["registered"])
        needed = state["num_clients"]
        print(f"[Register] client={client_id}  data_size={data_size}  ({n_reg}/{needed})")

        if n_reg >= needed:
            state["global_model"] = copy.deepcopy(model.state_dict())
            state["status"]       = "training"
            print(f"\n✓ All {needed} clients registered. Starting round 1.\n")

    return jsonify({"status": "ok", "client_id": client_id})


@app.route("/get_model", methods=["GET"])
def get_model():
    """Client polls this to get the current global model + round info."""
    with lock:
        status = state["status"]
        rnd    = state["round"]
        sd     = state["global_model"]

    if status == "waiting":
        return jsonify({"status": "waiting"}), 202
    if status == "done":
        return jsonify({"status": "done"}), 200
    if sd is None:
        return jsonify({"status": "waiting"}), 202

    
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
        state["updates"][client_id] = {"state_dict": sd, "data_size": data_size}
        n_updates = len(state["updates"])
        n_clients = state["num_clients"]
        print(f"[Round {rnd}] update from {client_id}  ({n_updates}/{n_clients})")
        ready = n_updates >= n_clients

    if ready:
        threading.Thread(target=aggregate_and_advance, daemon=True).start()

    return jsonify({"status": "ok"})


@app.route("/status", methods=["GET"])
def get_status():
    with lock:
        return jsonify({
            "status":     state["status"],
            "round":      state["round"],
            "total":      state["total_rounds"],
            "registered": list(state["registered"].keys()),
            "updates":    list(state["updates"].keys()),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds",      type=int, default=FEDERATED_ROUNDS)
    parser.add_argument("--num-clients", type=int, default=2)
    parser.add_argument("--port",        type=int, default=5000)
    args = parser.parse_args()

    with lock:
        state["total_rounds"] = args.rounds
        state["num_clients"]  = args.num_clients

    print(f"Server starting — waiting for {args.num_clients} clients on port {args.port}")
    app.run(host="0.0.0.0", port=args.port, threaded=True)