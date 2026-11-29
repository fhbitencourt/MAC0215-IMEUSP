import argparse
import copy
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from CentralizedLSTMForecaster import (
    CentralizedLSTMExperiment,
    LSTMForecaster,
)


def model_size_bytes(model: torch.nn.Module) -> int:
    """Retorna o tamanho exato em bytes dos tensores do state_dict()."""
    return sum(
        tensor.numel() * tensor.element_size()
        for tensor in model.state_dict().values()
    )


@dataclass
class FederatedClientData:
    edge_id: str
    rows: list
    x_train_raw: np.ndarray
    y_train_raw: np.ndarray
    x_test_raw: np.ndarray
    y_test_raw: np.ndarray
    test_indices: np.ndarray
    train_sample_count: int
    train_loader: DataLoader = None


class FederatedTrainer:
    """
    FedAvg / FedProx trainer para o modelo LSTM Encoder-Decoder Multi-step (PyTorch).
    """

    META_FIELDS = CentralizedLSTMExperiment.META_FIELDS
    TARGET_NAMES = CentralizedLSTMExperiment.TARGET_NAMES
    HORIZON_SIZE = CentralizedLSTMExperiment.HORIZON_SIZE
    HISTORY_SIZE = CentralizedLSTMExperiment.HISTORY_SIZE
    NUM_FEATURES = CentralizedLSTMExperiment.NUM_FEATURES

    def __init__(
        self,
        prediction_dataset_folder,
        output_folder,
        seed=1,
        hidden_size=100,
        algorithm="fedavg",
        number_of_rounds=40,
        local_epochs=1,
        learning_rate=0.001,
        batch_size=32,
        aggregation_frequency=1,
        proximal_mu=0.0,
        test_fraction=0.35,
    ):
        self.prediction_dataset_folder = Path(prediction_dataset_folder)
        self.output_folder = Path(output_folder)
        self.seed = int(seed)
        self.hidden_size = int(hidden_size)
        self.algorithm = str(algorithm)
        self.number_of_rounds = int(number_of_rounds)
        self.local_epochs = int(local_epochs)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.aggregation_frequency = int(aggregation_frequency)
        self.proximal_mu = float(proximal_mu)
        self.test_fraction = float(test_fraction)
        self._validate_config()

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def run(self):
        clients, feature_columns, target_columns = self._load_clients()
        x_scaler, y_scaler = self._global_minmax_scalers(clients)
        self._prepare_client_loaders(clients, x_scaler, y_scaler)

        global_model = LSTMForecaster(
            input_size=self.NUM_FEATURES,
            hidden_size=self.hidden_size,
            output_size=len(target_columns),
        )

        single_model_bytes = model_size_bytes(global_model)
        cumulative_comm_bytes = 0
        round_history = []

        total_start_time = time.perf_counter()

        print(
            f"Starting Federated LSTM ({self.algorithm}): "
            f"{len(clients)} clients, {self.number_of_rounds} rounds, "
            f"{self.local_epochs} local epochs | "
            f"Model size: {single_model_bytes / 1024:.1f} KB"
        )

        for round_index in range(1, self.number_of_rounds + 1):
            round_start_time = time.perf_counter()
            client_updates = []

            for client in clients:
                client_model = copy.deepcopy(global_model)
                client_model.train()

                train_loss = self._train_client(
                    client_model,
                    client.train_loader,
                    global_model.state_dict(),
                )

                update_params = {
                    k: v.detach().clone()
                    for k, v in client_model.state_dict().items()
                }

                client_updates.append({
                    "edge_id": client.edge_id,
                    "sample_count": client.train_sample_count,
                    "parameters": update_params,
                    "train_loss": train_loss,
                })

            aggregate_now = (
                round_index % self.aggregation_frequency == 0
                or round_index == self.number_of_rounds
            )

            if aggregate_now:
                self._fedavg(global_model, client_updates)

            num_clients = len(client_updates)
            downlink_bytes = num_clients * single_model_bytes
            uplink_bytes = num_clients * single_model_bytes if aggregate_now else 0
            round_comm_bytes = downlink_bytes + uplink_bytes
            cumulative_comm_bytes += round_comm_bytes
            round_duration_s = time.perf_counter() - round_start_time

            history_row = self._round_history_row(
                round_index,
                aggregate_now,
                client_updates,
                round_duration_s,
                downlink_bytes,
                uplink_bytes,
                round_comm_bytes,
                cumulative_comm_bytes,
            )
            round_history.append(history_row)

            if round_index % 10 == 0 or round_index == 1:
                print(
                    f"Round {round_index}/{self.number_of_rounds} | "
                    f"Weighted Train Loss: {history_row['weighted_train_loss']:.4f} | "
                    f"Time: {round_duration_s:.2f}s | "
                    f"Comm: {cumulative_comm_bytes / (1024 * 1024):.2f} MB"
                )

        total_training_time_s = time.perf_counter() - total_start_time

        metrics_rows, prediction_rows, client_metrics = self._evaluate_global(
            global_model,
            clients,
            x_scaler,
            y_scaler,
            target_columns,
        )

        self._write_outputs(
            global_model,
            x_scaler,
            y_scaler,
            feature_columns,
            target_columns,
            clients,
            round_history,
            metrics_rows,
            prediction_rows,
            client_metrics,
            single_model_bytes,
            cumulative_comm_bytes,
            total_training_time_s,
        )

        return {
            "clients": clients,
            "history": round_history,
            "metrics": metrics_rows,
            "client_metrics": client_metrics,
            "predictions": prediction_rows,
        }

    def _validate_config(self):
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be > 0")
        if self.algorithm not in {"fedavg", "fedprox"}:
            raise ValueError("algorithm must be fedavg or fedprox")
        for field, value in (
            ("number_of_rounds", self.number_of_rounds),
            ("local_epochs", self.local_epochs),
            ("aggregation_frequency", self.aggregation_frequency),
        ):
            if value <= 0:
                raise ValueError(f"{field} must be > 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.batch_size < 0:
            raise ValueError("batch_size must be >= 0")
        if self.proximal_mu < 0:
            raise ValueError("proximal_mu must be >= 0")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be between 0 and 1")

    def _load_clients(self):
        clients = []
        feature_columns = None
        target_columns = None

        for dataset_path in self._dataset_files():
            rows = self._read_rows(dataset_path)

            current_features = CentralizedLSTMExperiment._feature_columns(rows[0].keys())
            current_targets = CentralizedLSTMExperiment._target_columns(rows[0].keys())

            if feature_columns is None:
                feature_columns = current_features
                target_columns = current_targets
            elif feature_columns != current_features or target_columns != current_targets:
                raise ValueError("All clients must use the same feature/target columns")

            features_3d, targets = CentralizedLSTMExperiment._build_matrices(
                self, rows, feature_columns, target_columns
            )

            edge_id = self._edge_id_from_path(dataset_path)
            split = self._split_indices(len(rows))

            x_train = features_3d[split["train"]]
            y_train = targets[split["train"]]
            x_test = features_3d[split["test"]]
            y_test = targets[split["test"]]

            clients.append(
                FederatedClientData(
                    edge_id=edge_id,
                    rows=rows,
                    x_train_raw=x_train,
                    y_train_raw=y_train,
                    x_test_raw=x_test,
                    y_test_raw=y_test,
                    test_indices=split["test"],
                    train_sample_count=x_train.shape[0],
                )
            )

        if not clients:
            raise ValueError("At least one federated client is required")

        return clients, feature_columns, target_columns

    def _prepare_client_loaders(self, clients, x_scaler, y_scaler):
        for client in clients:
            x_train_scaled = (client.x_train_raw - x_scaler["min"]) / x_scaler["range"]
            y_train_scaled = (client.y_train_raw - y_scaler["min"]) / y_scaler["range"]

            train_dataset = TensorDataset(
                torch.tensor(x_train_scaled, dtype=torch.float32),
                torch.tensor(y_train_scaled, dtype=torch.float32),
            )
            bs = self.batch_size if self.batch_size > 0 else len(train_dataset)
            client.train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True)

    def _dataset_files(self):
        if not self.prediction_dataset_folder.exists():
            raise FileNotFoundError(
                f"Prediction dataset folder not found: {self.prediction_dataset_folder}"
            )
        paths = sorted(self.prediction_dataset_folder.glob("prediction_dataset_edge_*.csv"))
        if not paths:
            raise FileNotFoundError(
                f"No prediction_dataset_edge_*.csv files found in {self.prediction_dataset_folder}"
            )
        return paths

    def _read_rows(self, dataset_path):
        with dataset_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
        if len(rows) < 2:
            raise ValueError(f"At least two samples are required for {dataset_path}")
        rows.sort(
            key=lambda row: (
                int(float(row["load"])),
                int(float(row["round"])),
                int(float(row["seed"])),
                row["edge_id"],
                int(float(row["window"])),
            )
        )
        return rows

    def _split_indices(self, sample_count):
        split_point = int(sample_count * (1.0 - self.test_fraction))
        return {
            "train": np.arange(0, split_point, dtype=int),
            "test": np.arange(split_point, sample_count, dtype=int),
        }

    @staticmethod
    def _global_minmax_scalers(clients):
        # Cada cliente reporta apenas seus vetores min/max locais (somente treino)
        x_min = np.min([c.x_train_raw.min(axis=(0, 1)) for c in clients], axis=0)
        x_max = np.max([c.x_train_raw.max(axis=(0, 1)) for c in clients], axis=0)
        x_range = x_max - x_min
        x_range[x_range == 0.0] = 1.0
        x_scaler = {"min": x_min, "range": x_range}

        y_min = np.min([c.y_train_raw.min(axis=0) for c in clients], axis=0)
        y_max = np.max([c.y_train_raw.max(axis=0) for c in clients], axis=0)
        y_range = y_max - y_min
        y_range[y_range == 0.0] = 1.0
        y_scaler = {"min": y_min, "range": y_range}

        return x_scaler, y_scaler

    def _train_client(self, model, train_loader, global_parameters):
        criterion = nn.HuberLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)

        total_loss = 0.0
        total_samples = 0

        for _ in range(self.local_epochs):
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                output = model(batch_x)
                loss = criterion(output, batch_y)

                if self.algorithm == "fedprox" and self.proximal_mu > 0.0:
                    proximal_term = 0.0
                    for name, param in model.named_parameters():
                        proximal_term += (self.proximal_mu / 2.0) * torch.norm(
                            param - global_parameters[name]
                        ) ** 2
                    loss = loss + proximal_term

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * batch_x.size(0)
                total_samples += batch_x.size(0)

        return total_loss / total_samples

    def _fedavg(self, global_model, client_updates):
        total_samples = sum(update["sample_count"] for update in client_updates)
        if total_samples <= 0:
            raise ValueError("FedAvg requires at least one sample")

        global_dict = global_model.state_dict()
        for key in global_dict:
            global_dict[key] = torch.zeros_like(global_dict[key])

        for update in client_updates:
            weight = update["sample_count"] / total_samples
            for key in global_dict:
                global_dict[key] += update["parameters"][key] * weight

        global_model.load_state_dict(global_dict)

    def _evaluate_global(self, global_model, clients, x_scaler, y_scaler, target_columns):
        global_model.eval()
        all_actual = []
        all_predicted = []
        all_prediction_rows = []
        client_metrics = []
        model_name = self._model_name()

        with torch.no_grad():
            for client in clients:
                x_test_scaled = (client.x_test_raw - x_scaler["min"]) / x_scaler["range"]
                x_test_t = torch.tensor(x_test_scaled, dtype=torch.float32)

                predicted_scaled = global_model(x_test_t).numpy()
                predicted = CentralizedLSTMExperiment._unscale(predicted_scaled, y_scaler)

                all_actual.append(client.y_test_raw)
                all_predicted.append(predicted)

                prediction_rows = CentralizedLSTMExperiment._prediction_rows(
                    self,
                    client.rows,
                    client.test_indices,
                    client.y_test_raw,
                    predicted,
                    target_columns,
                )
                all_prediction_rows.extend(prediction_rows)

                rows = CentralizedLSTMExperiment._metrics_rows(
                    self, client.y_test_raw, predicted, target_columns
                )
                for row in rows:
                    row["model"] = model_name
                    row["edge_id"] = client.edge_id
                    client_metrics.append(row)

        metrics_rows = CentralizedLSTMExperiment._metrics_rows(
            self, np.vstack(all_actual), np.vstack(all_predicted), target_columns
        )
        for row in metrics_rows:
            row["model"] = model_name
            row["edge_id"] = "global"

        return metrics_rows, all_prediction_rows, client_metrics

    def _round_history_row(
        self,
        round_index,
        aggregate_now,
        client_updates,
        round_duration_s,
        downlink_bytes,
        uplink_bytes,
        round_comm_bytes,
        cumulative_comm_bytes,
    ):
        total_samples = sum(u["sample_count"] for u in client_updates)
        weighted_loss = sum(
            u["train_loss"] * u["sample_count"] for u in client_updates
        ) / total_samples

        return {
            "round": round_index,
            "algorithm": self.algorithm,
            "proximal_mu": self.proximal_mu,
            "aggregation_performed": aggregate_now,
            "client_count": len(client_updates),
            "total_train_samples": total_samples,
            "weighted_train_loss": weighted_loss,
            "round_duration_s": round_duration_s,
            "downlink_bytes": downlink_bytes,
            "uplink_bytes": uplink_bytes,
            "round_comm_bytes": round_comm_bytes,
            "cumulative_comm_bytes": cumulative_comm_bytes,
        }

    def _write_outputs(
        self,
        global_model,
        x_scaler,
        y_scaler,
        feature_columns,
        target_columns,
        clients,
        round_history,
        metrics_rows,
        prediction_rows,
        client_metrics,
        single_model_bytes,
        cumulative_comm_bytes,
        total_training_time_s,
    ):
        self.output_folder.mkdir(parents=True, exist_ok=True)
        prefix = self._output_prefix()

        torch.save(global_model.state_dict(), self.output_folder / f"{prefix}_model.pt")

        np.savez(
            self.output_folder / f"{prefix}_scalers.npz",
            x_min=x_scaler["min"],
            x_range=x_scaler["range"],
            y_min=y_scaler["min"],
            y_range=y_scaler["range"],
        )

        metadata = {
            "model": self._model_name(),
            "seed": self.seed,
            "single_model_bytes": single_model_bytes,
            "cumulative_comm_bytes": cumulative_comm_bytes,
            "total_training_time_s": total_training_time_s,
            "clients": [
                {
                    "edge_id": c.edge_id,
                    "train_samples": c.train_sample_count,
                    "test_samples": int(c.x_test_raw.shape[0]),
                }
                for c in clients
            ],
            "hyperparameters": {
                "algorithm": self.algorithm,
                "number_of_rounds": self.number_of_rounds,
                "local_epochs": self.local_epochs,
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "aggregation_frequency": self.aggregation_frequency,
                "proximal_mu": self.proximal_mu,
                "hidden_size": self.hidden_size,
                "test_fraction": self.test_fraction,
            },
            "feature_columns": feature_columns,
            "target_columns": target_columns,
        }
        with (self.output_folder / f"{prefix}_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)
            f.write("\n")

        self._write_csv(
            self.output_folder / f"{prefix}_history.csv",
            [
                "round",
                "algorithm",
                "proximal_mu",
                "aggregation_performed",
                "client_count",
                "total_train_samples",
                "weighted_train_loss",
                "round_duration_s",
                "downlink_bytes",
                "uplink_bytes",
                "round_comm_bytes",
                "cumulative_comm_bytes",
            ],
            round_history,
        )

        self._write_csv(
            self.output_folder / f"{prefix}_metrics.csv",
            ["model", "target", "step", "mae", "rmse", "r2", "edge_id"],
            metrics_rows,
        )

        self._write_csv(
            self.output_folder / f"{prefix}_client_metrics.csv",
            ["edge_id", "model", "target", "step", "mae", "rmse", "r2"],
            client_metrics,
        )

        pred_fieldnames = list(self.META_FIELDS)
        for col in target_columns:
            pred_fieldnames.append(f"actual_{col}")
            pred_fieldnames.append(f"predicted_{col}")

        self._write_csv(
            self.output_folder / f"{prefix}_predictions.csv",
            pred_fieldnames,
            prediction_rows,
        )

    @staticmethod
    def _edge_id_from_path(dataset_path):
        return dataset_path.stem.removeprefix("prediction_dataset_")

    def _model_name(self):
        if self.algorithm == "fedprox":
            return "federated_lstm_fedprox"
        return "federated_lstm_fedavg"

    def _output_prefix(self):
        if self.algorithm == "fedprox":
            return "fedprox_lstm"
        return "fedavg_lstm"

    @staticmethod
    def _write_csv(path, fieldnames, rows):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Train a federated LSTM multi-step forecasting model with FedAvg or FedProx."
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=100)
    parser.add_argument("--algorithm", choices=["fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--number-of-rounds", type=int, default=40)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--aggregation-frequency", type=int, default=1)
    parser.add_argument("--proximal-mu", type=float, default=0.0)
    parser.add_argument("--test-fraction", type=float, default=0.35)

    args = parser.parse_args()

    result = FederatedTrainer(
        args.input_dir,
        args.output_dir,
        seed=args.seed,
        hidden_size=args.hidden_size,
        algorithm=args.algorithm,
        number_of_rounds=args.number_of_rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        aggregation_frequency=args.aggregation_frequency,
        proximal_mu=args.proximal_mu,
        test_fraction=args.test_fraction,
    ).run()

    print(
        f"federated_training: "
        f"clients={len(result['clients'])} "
        f"rounds={len(result['history'])} "
        f"metrics={len(result['metrics'])}"
    )


if __name__ == "__main__":
    main()
