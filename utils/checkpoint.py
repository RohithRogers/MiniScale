import os
import torch

class CheckpointManager:
    """
    Handles saving and loading model/optimizer checkpoints.

    In a distributed setup:
    - Each pipeline stage saves its own parameter shard (since they hold different layers).
    - Only the first DP replica (dp_root) writes to disk to avoid redundant writes.
    """

    def __init__(self, checkpoint_dir, rank, pp_rank, dp_group):
        self.checkpoint_dir = checkpoint_dir
        self.rank = rank
        self.pp_rank = pp_rank
        self.dp_group = dp_group
        self.dp_root = dp_group[0]
        os.makedirs(checkpoint_dir, exist_ok=True)

    def _ckpt_path(self, epoch, step=None):
        step_tag = f"_step{step}" if step is not None else ""
        return os.path.join(
            self.checkpoint_dir,
            f"checkpoint_pp{self.pp_rank}_epoch{epoch}{step_tag}.pt"
        )

    def save(self, model, optimizer, epoch, step=None, loss=None, metadata=None):
        """
        Save checkpoint for this pipeline stage.
        Only the first DP replica writes to avoid duplicate writes.
        """
        if self.rank != self.dp_root:
            return  # only dp root saves

        state = {
            "epoch": epoch,
            "step": step,
            "pp_rank": self.pp_rank,
            "loss": loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        if metadata:
            state.update(metadata)

        path = self._ckpt_path(epoch, step)
        torch.save(state, path)
        print(f"[Rank {self.rank} | PP Stage {self.pp_rank}] Checkpoint saved -> {path}")

    def load(self, model, optimizer=None, epoch=None, step=None, path=None):
        """
        Load a checkpoint for this pipeline stage.

        Args:
            model: The model to load weights into.
            optimizer: The optimizer to restore state into (optional).
            epoch: Epoch number to load (if path not specified).
            step: Step number to load (if path not specified).
            path: Direct path to a checkpoint file.

        Returns:
            dict: The full checkpoint state (for metadata like epoch/step/loss).
        """
        if path is None:
            path = self._ckpt_path(epoch, step)

        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])

        print(f"[Rank {self.rank} | PP Stage {self.pp_rank}] Checkpoint loaded ← {path}")
        return state
