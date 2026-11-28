# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# MIT License

# Copyright (c) 2021 Tencent AI Lab.  All rights reserved.

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from argparse import Namespace

import pytest
import torch

from kermt.data.molgraph import BatchMolGraph, MolGraph
from kermt.model.layers import Readout
from kermt.model.models import KERMTEmbedding


def _reference_mean_readout(embeddings: torch.Tensor, scope) -> torch.Tensor:
    scope_list = scope.tolist() if isinstance(scope, torch.Tensor) else scope
    zero = embeddings.new_zeros(embeddings.shape[1])
    rows = [
        zero if size == 0 else embeddings.narrow(0, start, size).sum(dim=0) / size
        for start, size in scope_list
    ]
    return torch.stack(rows, dim=0) if rows else embeddings.new_zeros((0, embeddings.shape[1]))


@pytest.mark.parametrize("as_tensor", [True, False])
def test_readout_mean_matches_reference_forward_and_backward(as_tensor: bool):
    torch.manual_seed(0)
    sizes = [12, 27, 8, 35, 19]
    starts = [1]
    for sz in sizes[:-1]:
        starts.append(starts[-1] + sz)
    scope = list(zip(starts, sizes))
    if as_tensor:
        scope = torch.tensor(scope, dtype=torch.long)

    total = sum(sizes) + 1
    x_ref = torch.randn(total, 64, requires_grad=True)
    x_vec = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(len(sizes), 64)

    y_ref = _reference_mean_readout(x_ref, scope)
    (y_ref * grad_out).sum().backward()

    readout = Readout(rtype="mean", hidden_size=64)
    y_vec = readout(x_vec, scope)
    (y_vec * grad_out).sum().backward()

    assert torch.allclose(y_vec, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_vec.grad, x_ref.grad, atol=1e-6, rtol=1e-5)


def test_readout_mean_handles_zero_size_molecules_and_empty_scopes():
    torch.manual_seed(1)
    readout = Readout(rtype="mean", hidden_size=32)

    # Mixed zero-bond molecules (e.g. CH4, [Na+], H2O) interleaved with multi-bond molecules
    scope = torch.tensor([[1, 0], [1, 6], [7, 0], [7, 4], [11, 0]], dtype=torch.long)
    x_ref = torch.randn(11, 32, requires_grad=True)
    x_vec = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(5, 32)

    y_ref = _reference_mean_readout(x_ref, scope)
    (y_ref * grad_out).sum().backward()

    y_vec = readout(x_vec, scope)
    (y_vec * grad_out).sum().backward()

    assert torch.all(y_vec[0] == 0)
    assert torch.all(y_vec[2] == 0)
    assert torch.all(y_vec[4] == 0)
    assert torch.allclose(y_vec, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_vec.grad, x_ref.grad, atol=1e-6, rtol=1e-5)

    # All-zero bond batch and zero-molecule batch
    all_zero_scope = torch.tensor([[1, 0], [1, 0]], dtype=torch.long)
    y_zero = readout(torch.randn(1, 32), all_zero_scope)
    assert y_zero.shape == (2, 32) and torch.all(y_zero == 0)

    empty_scope = torch.zeros((0, 2), dtype=torch.long)
    y_empty = readout(torch.randn(1, 32), empty_scope)
    assert y_empty.shape == (0, 32)


def test_readout_mean_handles_non_contiguous_and_reordered_scopes():
    torch.manual_seed(2)
    readout = Readout(rtype="mean", hidden_size=48)
    # Out-of-order, gapped, and zero-length slices
    scope = torch.tensor([[10, 4], [2, 3], [6, 0], [0, 2]], dtype=torch.long)

    x_ref = torch.randn(16, 48, requires_grad=True)
    x_vec = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(4, 48)

    y_ref = _reference_mean_readout(x_ref, scope)
    (y_ref * grad_out).sum().backward()

    y_vec = readout(x_vec, scope)
    (y_vec * grad_out).sum().backward()

    assert torch.allclose(y_vec, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_vec.grad, x_ref.grad, atol=1e-6, rtol=1e-5)


def test_readout_self_attention_accepts_tensor_scope():
    torch.manual_seed(3)
    readout = Readout(rtype="self_attention", hidden_size=16, attn_hidden=4, attn_out=2)
    scope = torch.tensor([[1, 5], [6, 0], [6, 3]], dtype=torch.long)
    # cached_zero_vector in SelfAttention mode matches output shape when size > 0
    x = torch.randn(9, 16, requires_grad=True)
    out = readout(x, torch.tensor([[1, 5], [6, 3]], dtype=torch.long))
    assert out.shape == (2, 32)
    out.sum().backward()
    assert x.grad is not None


def test_gtrans_encoder_device_agnostic_forward():
    gargs = Namespace(use_cuikmolmaker_featurization=False, bond_drop_rate=0.0, no_cache=True, seed=0)
    batch = BatchMolGraph(
        [MolGraph("CCO", args=gargs), MolGraph("C", args=gargs)], gargs
    ).get_components()

    margs = Namespace(
        backbone="gtrans",
        embedding_output_type="both",
        hidden_size=32,
        depth=2,
        num_attn_head=2,
        num_mt_block=1,
        dropout=0.0,
        activation="PReLU",
        bias=False,
        undirected=False,
        dense=False,
        cuda=False,
    )
    model_cpu = KERMTEmbedding(margs).eval()
    with torch.no_grad():
        out_cpu = model_cpu(batch)
    assert out_cpu["atom_from_atom"].shape[1] == 32

    if torch.backends.mps.is_available():
        model_mps = KERMTEmbedding(margs).to("mps").eval()
        model_mps.load_state_dict(model_cpu.state_dict())
        readout_cpu = Readout(rtype="mean", hidden_size=32)
        readout_mps = Readout(rtype="mean", hidden_size=32).to("mps")
        with torch.no_grad():
            out_mps = model_mps(batch)
            pooled_cpu = readout_cpu(out_cpu["atom_from_atom"], batch[5])
            pooled_mps = readout_mps(out_mps["atom_from_atom"], batch[5]).cpu()
        assert torch.allclose(pooled_cpu, pooled_mps, atol=1e-4, rtol=1e-4)
