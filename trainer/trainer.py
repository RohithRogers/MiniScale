import torch
import torch.nn.functional as F

from utils.checkpoint import CheckpointManager
from utils.logger import Logger

class Trainer:
    def __init__(self, model, optimizer, train_loader, communicator,
                 pp_rank=0, pp_size=1, pp_next_rank=None, pp_prev_rank=None,
                 dp_group=None, num_microbatches=1, device='cpu',
                 checkpoint_dir=None, log_dir=None, save_every_n_epochs=1, log_every_n_steps=5):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.communicator = communicator

        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.pp_next_rank = pp_next_rank
        self.pp_prev_rank = pp_prev_rank
        self.dp_group = dp_group if dp_group is not None else [communicator.rank]
        self.num_microbatches = num_microbatches
        self.device = device

        self.save_every_n_epochs = save_every_n_epochs
        self.log_every_n_steps = log_every_n_steps

        self.checkpointer = CheckpointManager(
            checkpoint_dir=checkpoint_dir or "checkpoints",
            rank=communicator.rank,
            pp_rank=pp_rank,
            dp_group=self.dp_group,
        )

        self.logger = Logger(
            rank=communicator.rank,
            pp_rank=pp_rank,
            pp_size=pp_size,
            dp_group=self.dp_group,
            log_dir=log_dir or "logs",
            log_to_file=True,
        )

    def _sync_gradients(self):
        """
        Synchronizes gradients using Data Parallelism.
        Only syncs across nodes in the same dp_group (replicas of the same pipeline stage).
        """
        if len(self.dp_group) <= 1:
            return

        dp_root = self.dp_group[0]
        for param in self.model.parameters():
            if param.grad is not None:
                if self.communicator.rank == dp_root:
                    accumulated = param.grad.clone()
                    for peer in self.dp_group[1:]:
                        received = self.communicator.recv(peer)
                        accumulated += received
                    param.grad.copy_(accumulated)
                    for peer in self.dp_group[1:]:
                        self.communicator.send(param.grad, peer)
                else:
                    self.communicator.send(param.grad, dp_root)
                    result = self.communicator.recv(dp_root)
                    param.grad.copy_(result)
                param.grad /= len(self.dp_group)

    def train_step(self, batch):
        """Dispatches to micro-batched or naive pipeline step."""
        if self.num_microbatches > 1:
            return self._train_step_microbatch(batch)
        else:
            return self._train_step_naive(batch)

    def _train_step_naive(self, batch):
        """Naive pipeline step: one full batch passes through before backward begins."""
        inputs, targets = batch
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        # Forward Pass
        if self.pp_rank == 0:
            output_activations = self.model(inputs)
            if self.pp_next_rank is not None:
                self.communicator.send(output_activations, self.pp_next_rank)
        else:
            input_activations = self.communicator.recv(self.pp_prev_rank)
            input_activations = input_activations.to(self.device)
            input_activations.requires_grad_(True)
            input_activations.retain_grad()
            output_activations = self.model(input_activations)
            if self.pp_next_rank is not None:
                self.communicator.send(output_activations, self.pp_next_rank)

        # Backward Pass
        if self.pp_rank == self.pp_size - 1:
            B, T, V = output_activations.size()
            logits = output_activations.view(B * T, V)
            loss = F.cross_entropy(logits, targets.view(-1))
            loss.backward()
            if self.pp_prev_rank is not None:
                self.communicator.send(input_activations.grad, self.pp_prev_rank)
            loss_val = loss.item()
        else:
            grad_output = self.communicator.recv(self.pp_next_rank)
            output_activations.backward(grad_output.to(self.device))
            if self.pp_prev_rank is not None:
                self.communicator.send(input_activations.grad, self.pp_prev_rank)
            loss_val = 0.0

        self._sync_gradients()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return loss_val

    def _train_step_microbatch(self, batch):
        """
        GPipe-style micro-batching: runs a full forward sweep across all M micro-batches,
        then a full backward sweep in reverse order before a single optimizer step.
        This reduces pipeline bubbles compared to the naive approach.
        """
        inputs, targets = batch
        inputs = inputs.to(self.device)
        targets = targets.to(self.device)

        micro_inputs = inputs.chunk(self.num_microbatches, dim=0)
        micro_targets = targets.chunk(self.num_microbatches, dim=0)

        stored_input_acts = []
        stored_output_acts = []
        total_loss = 0.0

        # ---- FORWARD SWEEP ----
        for i in range(self.num_microbatches):
            if self.pp_rank == 0:
                out = self.model(micro_inputs[i])
                stored_output_acts.append(out)
                if self.pp_next_rank is not None:
                    self.communicator.send(out.detach(), self.pp_next_rank)
            else:
                act = self.communicator.recv(self.pp_prev_rank).to(self.device)
                act.requires_grad_(True)
                act.retain_grad()
                stored_input_acts.append(act)
                out = self.model(act)
                stored_output_acts.append(out)
                if self.pp_next_rank is not None:
                    self.communicator.send(out.detach(), self.pp_next_rank)

        # ---- BACKWARD SWEEP (reverse) ----
        for i in reversed(range(self.num_microbatches)):
            if self.pp_rank == self.pp_size - 1:
                out = stored_output_acts[i]
                B, T, V = out.size()
                loss = F.cross_entropy(out.view(B * T, V), micro_targets[i].view(-1))
                total_loss += loss.item()
                loss.backward()
                if self.pp_prev_rank is not None:
                    self.communicator.send(stored_input_acts[i].grad, self.pp_prev_rank)
            else:
                grad = self.communicator.recv(self.pp_next_rank).to(self.device)
                stored_output_acts[i].backward(grad)
                if self.pp_prev_rank is not None:
                    self.communicator.send(stored_input_acts[i].grad, self.pp_prev_rank)

        # ---- DP Grad Sync + Optimize ----
        self._sync_gradients()
        self.optimizer.step()
        self.optimizer.zero_grad()

        return total_loss / self.num_microbatches if self.pp_rank == self.pp_size - 1 else 0.0

    def train(self, epochs):
        self.model.train()
        self.logger.on_train_start()

        for epoch in range(1, epochs + 1):
            self.logger.on_epoch_start(epoch, epochs)
            total_loss = 0.0

            for step, batch in enumerate(self.train_loader):
                self.logger.on_step_start()
                loss = self.train_step(batch)
                total_loss += loss

                self.logger.on_step_end(
                    epoch=epoch, step=step, loss=loss,
                    batch_size=batch[0].size(0),
                    num_microbatches=self.num_microbatches,
                    log_every=self.log_every_n_steps,
                )

            avg_loss = total_loss / len(self.train_loader)
            self.logger.on_epoch_end(epoch, avg_loss)

            # Save checkpoint at the end of every N epochs
            if epoch % self.save_every_n_epochs == 0:
                self.checkpointer.save(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    loss=avg_loss,
                )

        self.logger.on_train_end()
