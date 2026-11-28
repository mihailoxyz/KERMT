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

from kermt.model.layers import GTransEncoder


def _build_batch_and_encoder(cuda_flag: bool = False):
    torch.manual_seed(0)
    f_atoms = torch.randn(4, 16)
    f_atoms[0].zero_()
    f_bonds = torch.randn(5, 24)
    f_bonds[0].zero_()
    a2b = torch.tensor([[0, 0], [2, 0], [1, 4], [3, 0]], dtype=torch.long)
    b2a = torch.tensor([0, 1, 2, 2, 3], dtype=torch.long)
    b2revb = torch.tensor([0, 2, 1, 4, 3], dtype=torch.long)
    batch = (f_atoms, f_bonds, a2b, b2a, b2revb, [[1, 3]], [[1, 4]], b2a[a2b])

    args = Namespace(depth=2, dropout=0.0, activation="PReLU", bias=False, undirected=False, dense=False)
    enc = GTransEncoder(args, hidden_size=32, edge_fdim=24, node_fdim=16, embedding_output_type="both", cuda=cuda_flag)
    return batch, enc.eval()


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + ([f"cuda:{torch.cuda.device_count() - 1}"] if torch.cuda.is_available() else [])
    + (["mps"] if torch.backends.mps.is_available() else []),
)
def test_gtrans_encoder_follows_parameter_device(device: str):
    batch, enc_ref = _build_batch_and_encoder(cuda_flag=False)
    _, enc = _build_batch_and_encoder(cuda_flag=False)
    enc.load_state_dict(enc_ref.state_dict())
    enc = enc.to(device)

    with torch.no_grad():
        (aa_ref, _), (_, bb_ref) = enc_ref(batch)
        (aa, _), (_, bb) = enc(batch)

    assert aa.device.type == torch.device(device).type
    assert torch.allclose(aa_ref, aa.cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(bb_ref, bb.cpu(), atol=1e-4, rtol=1e-4)
