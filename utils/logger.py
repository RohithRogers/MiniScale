import csv
import time
import os

class Logger:
    """
    Structured logger for distributed training.

    Only the designated logging rank (the dp_root of the last PP stage) emits logs.
    All other ranks are silenced to avoid duplicate output.

    Tracks per-step and per-epoch:
      - Loss
      - Throughput (samples/sec)
      - Elapsed time

    Optionally writes a CSV log file for downstream plotting or monitoring.
    """

    def __init__(self, rank, pp_rank, pp_size, dp_group, log_dir=None, log_to_file=True):
        self.rank = rank
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.dp_group = dp_group
        self.dp_root = dp_group[0]

        # Only the last PP stage, first DP replica emits logs
        self.is_logging_rank = (pp_rank == pp_size - 1) and (rank == self.dp_root)

        self._train_start = None
        self._step_start = None

        self.log_file = None
        self.csv_writer = None

        if self.is_logging_rank and log_to_file:
            os.makedirs(log_dir or "logs", exist_ok=True)
            log_path = os.path.join(log_dir or "logs", f"training_log_rank{rank}.csv")
            self.log_file = open(log_path, "w", newline="")
            self.csv_writer = csv.writer(self.log_file)
            self.csv_writer.writerow(["epoch", "step", "loss", "throughput_samples_per_sec", "elapsed_sec"])
            print(f"[Logger] Writing training log to: {log_path}")

    def on_train_start(self):
        if not self.is_logging_rank:
            return
        self._train_start = time.time()
        print(f"\n{'='*60}")
        print(f"  Training Started")
        print(f"{'='*60}\n")

    def on_epoch_start(self, epoch, total_epochs):
        if not self.is_logging_rank:
            return
        print(f"[Epoch {epoch}/{total_epochs}]")

    def on_step_start(self):
        self._step_start = time.time()

    def on_step_end(self, epoch, step, loss, batch_size, num_microbatches, log_every=5):
        if not self.is_logging_rank:
            return

        step_time = time.time() - (self._step_start or time.time())
        elapsed = time.time() - (self._train_start or time.time())
        samples_processed = batch_size * num_microbatches
        throughput = samples_processed / step_time if step_time > 0 else 0.0

        if step % log_every == 0:
            print(
                f"  Step {step:>5} | Loss: {loss:.4f} | "
                f"Throughput: {throughput:>7.1f} samples/s | "
                f"Elapsed: {elapsed:>7.1f}s"
            )

        if self.csv_writer:
            self.csv_writer.writerow([epoch, step, f"{loss:.6f}", f"{throughput:.2f}", f"{elapsed:.2f}"])
            self.log_file.flush()

    def on_epoch_end(self, epoch, avg_loss):
        if not self.is_logging_rank:
            return
        elapsed = time.time() - (self._train_start or time.time())
        print(f"\n  -- Epoch {epoch} Complete | Avg Loss: {avg_loss:.4f} | Total Elapsed: {elapsed:.1f}s --\n")

    def on_train_end(self):
        if not self.is_logging_rank:
            return
        total_time = time.time() - (self._train_start or time.time())
        print(f"\n{'='*60}")
        print(f"  Training Complete | Total Time: {total_time:.1f}s")
        print(f"{'='*60}\n")
        if self.log_file:
            self.log_file.close()
