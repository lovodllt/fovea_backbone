"""Differentiable fixed-grid solver for the Read / Relax contract."""

from dataclasses import dataclass, replace

import torch
from torch import nn


@dataclass(frozen=True)
class State:
    b: torch.Tensor
    h: torch.Tensor
    aggregate: torch.Tensor
    messages: torch.Tensor
    bar_b: torch.Tensor
    bar_aggregate: torch.Tensor
    b_version: torch.Tensor
    aggregate_version: torch.Tensor
    consumed_b_version: torch.Tensor
    consumed_aggregate_version: torch.Tensor
    graph_version: int
    consumed_graph_version: torch.Tensor
    parameter_versions: tuple[int, ...]


class GridSolver(nn.Module):
    """Edges i→j have a shared learned operator per fixed grid offset j−i."""

    def __init__(self, height, width, channels, radius=1, contraction=0.8):
        super().__init__()
        if min(height, width, channels, radius) < 1 or not 0 < contraction < 1:
            raise ValueError("Invalid grid, width, radius or contraction")
        self.height, self.width, self.channels = height, width, channels
        self.nodes = height * width
        self.contraction = float(contraction)
        self.offsets = tuple((y, x) for y in range(-radius, radius + 1)
                             for x in range(-radius, radius + 1) if (y, x) != (0, 0))
        self.positions = tuple(divmod(index, width) for index in range(self.nodes))
        self.degree_bound = len(self.offsets)
        edges, slots = [], []
        for source, (y, x) in enumerate(self.positions):
            row = []
            for relation, (dy, dx) in enumerate(self.offsets):
                if 0 <= y + dy < height and 0 <= x + dx < width:
                    row.append(len(edges))
                    edges.append((source, (y + dy) * width + x + dx, relation))
            slots.append(row + [-1] * (self.degree_bound - len(row)))
        topology = torch.tensor(edges, dtype=torch.long).reshape(-1, 3)
        self.register_buffer("source", topology[:, 0], persistent=False)
        self.register_buffer("receiver", topology[:, 1], persistent=False)
        self.register_buffer("relation", topology[:, 2], persistent=False)
        self.register_buffer("outgoing", torch.tensor(slots, dtype=torch.long), persistent=False)
        self.edge_logits = nn.Parameter(torch.zeros(self.degree_bound))
        self.channel_gain = nn.Parameter(torch.full((self.degree_bound, channels), 0.5))

    def _parameter_versions(self):
        return tuple(parameter._version for parameter in self.parameters())

    def _message(self, hidden, relation):
        # Diagonal gain and tanh are both nonexpansive in channel l2.
        # Each source has at most D edges with weight <= q/D.
        gain = self.channel_gain[relation].tanh()
        weights = self.edge_logits[relation].sigmoid() * (self.contraction / self.degree_bound)
        return (hidden * gain).tanh() * weights.unsqueeze(-1)

    def _index(self, state, pairs):
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
            raise ValueError("Actions require [A,2] long (batch, node) indices")
        if pairs.device != state.b.device:
            raise ValueError("Indices and state must share a device")
        batch, node = pairs.unbind(1)
        if ((batch < 0) | (batch >= state.b.shape[0]) | (node < 0) | (node >= self.nodes)).any():
            raise ValueError("Action index outside the batch/grid")
        flat = batch * self.nodes + node
        if flat.unique().numel() != flat.numel():
            raise ValueError("A microbatch cannot write the same node twice")
        return batch, node, flat

    def cold(self, evidence):
        if (evidence.ndim != 3 or evidence.shape[0] < 1
                or evidence.shape[1:] != (self.nodes, self.channels)
                or not evidence.is_floating_point() or not evidence.isfinite().all()):
            raise ValueError("Cold evidence must be finite [B,N,C]")
        zeros = torch.zeros_like(evidence)
        versions = torch.zeros(evidence.shape[:2], device=evidence.device, dtype=torch.long)
        return State(
            b=evidence, h=zeros, aggregate=zeros,
            messages=evidence.new_zeros(evidence.shape[0], self.source.numel(), self.channels),
            bar_b=zeros, bar_aggregate=zeros,
            b_version=versions + 1, aggregate_version=versions,
            consumed_b_version=versions, consumed_aggregate_version=versions,
            graph_version=0, consumed_graph_version=versions,
            parameter_versions=self._parameter_versions(),
        )

    def read(self, state, pairs, evidence):
        _, _, flat = self._index(state, pairs)
        if (evidence.shape != (len(pairs), self.channels) or evidence.dtype != state.b.dtype
                or evidence.device != state.b.device or not evidence.isfinite().all()):
            raise ValueError("Read requires one finite evidence row per action")
        if not len(pairs):
            return state
        b = state.b.flatten(0, 1).index_copy(0, flat, evidence).view_as(state.b)
        versions = state.b_version.flatten().index_add(0, flat, torch.ones_like(flat))
        return replace(state, b=b, b_version=versions.view_as(state.b_version))

    def relax(self, state, pairs):
        if state.parameter_versions != self._parameter_versions():
            raise ValueError("Message parameters changed; rebuild the cache before Relax")
        batch, node, flat = self._index(state, pairs)
        if not len(pairs):
            return state
        evidence, aggregate = state.b[batch, node], state.aggregate[batch, node]
        b_version = state.b_version[batch, node]
        aggregate_version = state.aggregate_version[batch, node]
        hidden = (evidence + aggregate).tanh()

        # Publish every selected row from its frozen snapshots first.
        def write(field, values):
            return field.flatten(0, 1).index_copy(0, flat, values).view_as(field)

        updated = replace(
            state, h=write(state.h, hidden),
            bar_b=write(state.bar_b, evidence), bar_aggregate=write(state.bar_aggregate, aggregate),
            consumed_b_version=write(state.consumed_b_version, b_version),
            consumed_aggregate_version=write(state.consumed_aggregate_version, aggregate_version),
            consumed_graph_version=write(
                state.consumed_graph_version, torch.full_like(flat, state.graph_version)),
        )

        # Only selected source rows dispatch outgoing messages. Padded topology
        # slots are removed before any cache gather or write.
        destinations = self.outgoing[node]
        row, slot = torch.where(destinations >= 0)
        edge = destinations[row, slot]
        edge_batch = batch[row]
        edge_flat = edge_batch * self.source.numel() + edge
        recv_flat = edge_batch * self.nodes + self.receiver[edge]
        messages = self._message(hidden[row], self.relation[edge])
        delta = messages - state.messages[edge_batch, edge]
        message_cache = state.messages.flatten(0, 1).index_copy(0, edge_flat, messages)
        aggregate_cache = state.aggregate.flatten(0, 1).index_add(0, recv_flat, delta)
        receivers = recv_flat.unique()
        versions = state.aggregate_version.flatten().index_add(0, receivers, torch.ones_like(receivers))
        return replace(updated, messages=message_cache.view_as(state.messages),
                       aggregate=aggregate_cache.view_as(state.aggregate),
                       aggregate_version=versions.view_as(state.aggregate_version))

    def rebuild_messages(self, state):
        """Refresh a detached carried state after an optimizer parameter update."""
        messages = self._message(state.h[:, self.source], self.relation)
        aggregate = torch.zeros_like(state.aggregate).index_add(1, self.receiver, messages)
        return replace(state, messages=messages, aggregate=aggregate,
                       aggregate_version=state.aggregate_version + 1,
                       graph_version=state.graph_version + 1,
                       parameter_versions=self._parameter_versions())

    def dense_aggregate(self, hidden):
        """Slow independent traversal of the full spatial stencil."""
        contributions = []
        for y, x in self.positions:
            current = hidden.new_zeros(hidden.shape[0], self.channels)
            for relation, (dy, dx) in enumerate(self.offsets):
                src_y, src_x = y - dy, x - dx
                if 0 <= src_y < self.height and 0 <= src_x < self.width:
                    value = hidden[:, src_y * self.width + src_x]
                    weight = self.edge_logits[relation].sigmoid() * (self.contraction / len(self.offsets))
                    current = current + (value * self.channel_gain[relation].tanh()).tanh() * weight
            contributions.append(current)
        return torch.stack(contributions, dim=1)

    @staticmethod
    def residual_bound(state):
        return ((state.b - state.bar_b).norm(dim=-1)
                + (state.aggregate - state.bar_aggregate).norm(dim=-1))
