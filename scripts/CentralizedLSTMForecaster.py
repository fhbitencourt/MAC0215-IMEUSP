import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class LSTMForecaster(nn.Module):
    """
    LSTM Encoder-Decoder forecasting model.
    """
    def __init__(
        self,
        input_size=5,
        hidden_size=100,
        output_size=36,
    ):
        super(LSTMForecaster, self).__init__()
        self.hidden_size = hidden_size

        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.fc = nn.Linear(
            hidden_size,
            output_size,
        )

    def forward(self, x):
        _, (hidden, cell) = self.encoder(x)
        decoder_input = hidden.permute(1, 0, 2)
        decoder_out, _ = self.decoder(
            decoder_input,
            (hidden, cell),
        )
        out = self.fc(decoder_out[:, -1, :])
        return out


class CentralizedLSTMExperiment:
    META_FIELDS = [
        "load",
        "round",
        "seed",
        "edge_id",
        "window",
        "target_window",
    ]

    TARGET_NAMES = [
        "request_count",
        "bandwidth_sum",
        "compute_sum",
    ]

    HORIZON_SIZE = 12
    HISTORY_SIZE = 24
    NUM_FEATURES = 5

    def __init__(
        self,
        prediction_dataset_folder,
        output_folder,
        seed=1,
        hidden_size=100,
        epochs=40,
        learning_rate=0.001,
        test_fraction=0.35,
    ):
        self.prediction_dataset_folder = Path(prediction_dataset_folder)
        self.output_folder = Path(output_folder)
        self.seed = int(seed)
        self.hidden_size = int(hidden_size)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.test_fraction = float(test_fraction)

        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be > 0")
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be between 0 and 1")

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def run(self):
        rows = self._read_all_rows()
        feature_columns = self._feature_columns(rows[0].keys())
        target_columns = self._target_columns(rows[0].keys())

        features, targets = self._build_matrices(rows, feature_columns, target_columns)
        split = self._split_indices_for_rows(rows)

        x_train_raw = features[split["train"]]
        y_train_raw = targets[split["train"]]
        x_test_raw = features[split["test"]]
        y_test_raw = targets[split["test"]]

        x_train, x_test, x_scaler = self._scale_pair_3d(x_train_raw, x_test_raw)
        y_train, y_test, y_scaler = self._scale_pair(y_train_raw, y_test_raw)

        x_train_t = torch.tensor(x_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        x_test_t = torch.tensor(x_test, dtype=torch.float32)
        y_test_t = torch.tensor(y_test, dtype=torch.float32)

        train_dataset = TensorDataset(x_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        model = LSTMForecaster(
            input_size=self.NUM_FEATURES,
            hidden_size=self.hidden_size,
            output_size=len(target_columns),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.90)
        criterion = nn.HuberLoss()

        history = []

        print(f"Starting LSTM training: {self.epochs} epochs...")
        
        for epoch in range(1, self.epochs + 1):
            model.train()
            total_train_loss = 0.0

            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                output = model(batch_x)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item() * batch_x.size(0)

            train_loss = total_train_loss / len(train_loader.dataset)

            model.eval()
            with torch.no_grad():
                val_output = model(x_test_t)
                val_loss = criterion(val_output, y_test_t).item()

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
            })

            scheduler.step()

            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch}/{self.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        model.eval()
        with torch.no_grad():
            predicted_scaled = model(x_test_t).numpy()

        predictions = self._unscale(predicted_scaled, y_scaler)
        
        metrics_rows = self._metrics_rows(y_test_raw, predictions, target_columns)
        prediction_rows = self._prediction_rows(rows, split["test"], y_test_raw, predictions, target_columns)

        self._write_outputs(model, x_scaler, y_scaler, feature_columns, target_columns, history, metrics_rows, prediction_rows)

        return {"history": history, "metrics": metrics_rows, "predictions": prediction_rows}

    def _read_all_rows(self):
        rows = []
        for path in self._dataset_files():
            with path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows.extend(list(reader))

        rows.sort(key=lambda row: (
            int(float(row["load"])), int(float(row["round"])), int(float(row["seed"])), row["edge_id"], int(float(row["window"]))
        ))
        return rows

    def _dataset_files(self):
        return sorted(self.prediction_dataset_folder.glob("prediction_dataset_edge_*.csv"))

    @staticmethod
    def _feature_columns(fieldnames):
        fieldnames = list(fieldnames)
        ignored = set(CentralizedLSTMExperiment.META_FIELDS)
        return [field for field in fieldnames if field not in ignored and not field.startswith("target_")]

    @staticmethod
    def _target_columns(fieldnames):
        fieldnames = list(fieldnames)
        return [field for field in fieldnames if "_t_plus_" in field]

    def _build_matrices(self, rows, feature_columns, target_columns):
        features_flat = np.array([[float(row[column]) for column in feature_columns] for row in rows], dtype=float)
        targets = np.array([[float(row[column]) for column in target_columns] for row in rows], dtype=float)

        features_3d = features_flat.reshape(len(rows), self.HISTORY_SIZE, self.NUM_FEATURES)
        return features_3d, targets

    def _split_indices_for_rows(self, rows):
        rows_by_edge = {}
        for index, row in enumerate(rows):
            rows_by_edge.setdefault(row["edge_id"], []).append(index)

        train_indices = []
        test_indices = []

        for edge_id, row_indices in sorted(rows_by_edge.items()):
            split_point = int(len(row_indices) * (1.0 - self.test_fraction))
            train_indices.extend(row_indices[:split_point])
            test_indices.extend(row_indices[split_point:])

        return {
            "train": np.array(sorted(train_indices), dtype=int),
            "test": np.array(sorted(test_indices), dtype=int),
        }

    @staticmethod
    def _scale_pair(train_values, test_values):
        min_val = train_values.min(axis=0)
        max_val = train_values.max(axis=0)
        range_val = max_val - min_val
        range_val[range_val == 0.0] = 1.0
        scaler = {"min": min_val, "range": range_val}
        return (
            (train_values - min_val) / range_val,
            (test_values - min_val) / range_val,
            scaler,
        )

    @staticmethod
    def _scale_pair_3d(train_values, test_values):
        min_val = train_values.min(axis=(0, 1))
        max_val = train_values.max(axis=(0, 1))
        range_val = max_val - min_val
        range_val[range_val == 0.0] = 1.0
        scaler = {"min": min_val, "range": range_val}
        return (
            (train_values - min_val) / range_val,
            (test_values - min_val) / range_val,
            scaler,
        )

    @staticmethod
    def _unscale(scaled_values, scaler):
        return (scaled_values * scaler["range"] + scaler["min"])

    def _metrics_rows(self, actual_values, predicted_values, target_columns):
        rows = []
        for index, col_name in enumerate(target_columns):
            name_clean = col_name.replace("target_", "")
            target_name, step_str = name_clean.rsplit("_t_plus_", 1)

            actual = actual_values[:, index]
            predicted = predicted_values[:, index]

            mae = float(np.mean(np.abs(actual - predicted)))
            rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

            ss_res = float(np.sum((actual - predicted) ** 2))
            ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0

            rows.append({
                "model": "centralized_lstm_multistep",
                "target": target_name,
                "step": int(step_str),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            })
        return rows

    def _prediction_rows(self, source_rows, test_indices, actual_values, predicted_values, target_columns):
        rows = []
        for out_idx, src_idx in enumerate(test_indices):
            source = source_rows[int(src_idx)]
            row = {field: source[field] for field in self.META_FIELDS}

            for tgt_idx, col_name in enumerate(target_columns):
                row[f"actual_{col_name}"] = float(actual_values[out_idx, tgt_idx])
                row[f"predicted_{col_name}"] = float(predicted_values[out_idx, tgt_idx])
                
            rows.append(row)
        return rows

    def _write_outputs(self, model, x_scaler, y_scaler, feature_columns, target_columns, history, metrics_rows, prediction_rows):
        self.output_folder.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), self.output_folder / "centralized_lstm_model.pt")

        np.savez(self.output_folder / "centralized_lstm_scalers.npz",
            x_min=x_scaler["min"], x_range=x_scaler["range"],
            y_min=y_scaler["min"], y_range=y_scaler["range"],
        )

        self._write_csv(self.output_folder / "centralized_lstm_history.csv", ["epoch", "train_loss", "validation_loss"], history)
        self._write_csv(self.output_folder / "centralized_lstm_metrics.csv", ["model", "target", "step", "mae", "rmse", "r2"], metrics_rows)
        self._write_csv(self.output_folder / "centralized_lstm_predictions.csv", self._prediction_fieldnames(target_columns), prediction_rows)

    def _prediction_fieldnames(self, target_columns):
        fieldnames = list(self.META_FIELDS)
        for col_name in target_columns:
            fieldnames.append(f"actual_{col_name}")
            fieldnames.append(f"predicted_{col_name}")
        return fieldnames

    @staticmethod
    def _write_csv(path, fieldnames, rows):
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Train a centralized LSTM forecasting baseline.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden-size", type=int, default=100)

    args = parser.parse_args()

    experiment = CentralizedLSTMExperiment(
        args.input_dir,
        args.output_dir,
        epochs=args.epochs,
        hidden_size=args.hidden_size,
    )
    experiment.run()


if __name__ == "__main__":
    main()
