###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks of the Wan AdaLN LayerNorm-family ops: input guards and the registered fake (meta) implementations."""

import pytest
import torch

pytest.importorskip("triton")
from primus_turbo.pytorch.ops import adaln_bsh as M  # noqa: E402

B, S, H = 2, 4, 64


def _t(dtype=torch.bfloat16, shape=(B, S, H)):
    return torch.zeros(*shape, dtype=dtype)


def test_modulate_guards_raise_value_error():
    x, sc, sh = _t(), _t(torch.float32, (B, 1, H)), _t(torch.float32, (B, 1, H))
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.float(), sc, sh)  # activations must be bf16
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x, sc.bfloat16(), sh)  # modulation must be fp32
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.transpose(0, 1), sc, sh)  # activations must be a contiguous [B, S, H]


def test_fake_implementations_have_the_registered_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        g, x = _t(), _t()
        mean, rstd = torch.empty(B, S, 1), torch.empty(B, S, 1)
        scale = torch.empty(B, 1, H)
        dx, dscale, dshift = torch.ops.primus_turbo.adaln_ln_bwd_bsh(g, x, None, mean, rstd, scale, 4)
        assert dx.shape == x.shape and dscale.shape == dshift.shape == (B, 1, H)
        a, gamma, gate = _t(), torch.empty(H), torch.empty(B, 1, H)
        dh, da, dgate, dgamma, dbeta = torch.ops.primus_turbo.ln2_gate_bwd_bsh(
            g, None, x, a, mean, rstd, gamma, gate, 4
        )
        assert (
            dh.shape == da.shape == x.shape
            and dgate.shape == (B, 1, H)
            and dgamma.shape == dbeta.shape == (H,)
        )
