"""Bit-identical faster forward pass for FlashTAP's folder (flash_abb 0.0.4).

FlashABB's StructureModule runs 8 blocks. Each block updates the single
representation `s` and the backbone frames `rigids`, then also runs the angle
ResNet, builds side-chain frames and places all 14 atoms. Only `s` and `rigids`
carry into the next block, and FlashTAP reads only the last block's backbone
atoms (`positions[-1, ..., :4, :]`). The per-block side-chain work in blocks
1-7 is therefore discarded; it was ~35-40% of FlashTAP's GPU time.

`fast_forward` runs that work for the last block only. Every op that produces
the returned values is the same op on the same inputs, so the outputs are
bit-identical, gradients included. The per-block entries have a leading
dimension of 1 (the last block) instead of 8, so `[-1]` indexing still works.
The pLDDT head is skipped: nothing in FlashTAP reads it, so "plddt" is absent.
"""
import importlib
import types

import numpy as np
import torch
from flash_abb.model.openfold.np.residue_constants import restype_order_with_x
from flash_abb.model.openfold.utils.rigid_utils import Rigid, Rotation


def fast_forward(self, evoformer_output_dict, aatype, res_idx, mask=None,
                 inplace_safe=False, _offload_inference=False):
    s = evoformer_output_dict["single"]
    aatype[aatype == restype_order_with_x["X"]] = restype_order_with_x["G"]
    if mask is None:
        mask = s.new_ones(s.shape[:-1])
    s = self.linear_in_node(s)
    s_initial = s
    rigids = Rigid.identity(s.shape[:-1], s.dtype, s.device, self.training, fmt="quat")
    last = self.no_blocks - 1
    for i in range(self.no_blocks):
        s = s + self.ipa_layers[i](s, res_idx, rigids, mask, inplace_safe=inplace_safe,
                                   _offload_inference=_offload_inference)
        s = self.ipa_dropout(s)
        s = self.layer_norm_ipa_layers[i](s)
        s = self.transition_layers[i](s)
        rigids = rigids.compose_q_update_vec(self.bb_update_layers[i](s))
        if i == last:
            backb_to_global = Rigid(
                Rotation(rot_mats=rigids.get_rots().get_rot_mats(), quats=None),
                rigids.get_trans(),
            ).scale_translation(self.trans_scale_factor)
            unnormalized_angles, angles = self.angle_resnet_layers[i](s, s_initial)
            all_frames_to_global = self.torsion_angles_to_frames(backb_to_global, angles, aatype)
            pred_xyz = self.frames_and_literature_positions_to_atom14_pos(all_frames_to_global,
                                                                          aatype)
            out = {
                "frames": rigids.scale_translation(self.trans_scale_factor).to_tensor_7()[None],
                "sidechain_frames": all_frames_to_global.to_tensor_4x4()[None],
                "unnormalized_angles": unnormalized_angles[None],
                "angles": angles[None],
                "positions": pred_xyz[None],
                "states": s[None],
            }
        if not self.rotation_propagation:
            rigids = rigids.stop_rot_gradient()
    out["single"] = s
    return out


_AA_LUT = np.full(256, -1, dtype=np.int64)
for _aa, _i in restype_order_with_x.items():
    _AA_LUT[ord(_aa)] = _i


def fast_featurize(seqs, device=None):
    """Same tensors as flash_abb.model.flash_abb.featurize, built with array ops.

    The original loops over residues in Python per sequence. Every output is an
    integer or a 0/1 float, so the vectorised version is exactly equal.
    """
    from flash_abb.model.flash_abb import _default_device
    if device is None:
        device = _default_device()
    chains = [s.split("|") for s in seqs]
    lens = [len(h) + len(l) for h, l in chains]
    B, L = len(seqs), max(lens)
    aatype = np.zeros((B, L), dtype=np.int64)
    is_heavy = np.zeros((B, L), dtype=np.int64)
    res_idx = np.zeros((B, L), dtype=np.int64)
    mask = np.zeros((B, L), dtype=np.int64)
    for i, ((h, l), n) in enumerate(zip(chains, lens)):
        idx = _AA_LUT[np.frombuffer((h + l).encode(), dtype=np.uint8)]
        if (idx < 0).any():
            bad = (h + l)[int(np.argmax(idx < 0))]
            raise KeyError(bad)
        aatype[i, :n] = idx
        is_heavy[i, :len(h)] = 1
        res_idx[i, :len(h)] = np.arange(len(h))
        res_idx[i, len(h):n] = np.arange(len(l)) + 500
        mask[i, :n] = 1
    feats = {k: torch.from_numpy(v).to(device) for k, v in
             (("aatype", aatype), ("is_heavy", is_heavy), ("res_idx", res_idx), ("mask", mask))}
    single = torch.cat((torch.nn.functional.one_hot(feats["aatype"], 21),
                        torch.nn.functional.one_hot(feats["is_heavy"], 2)), dim=-1).float()
    single *= feats["mask"][..., None]   # padded rows are all-zero, as pad_sequence gives
    feats["single"] = single
    return feats


def fast_tokens(alphabet, seqs):
    """Same tensor as alphabet(seqs, pad=True, w_extra_tkns=False)."""
    lut = np.full(256, -1, dtype=np.int64)
    for aa, t in alphabet.aa_to_token.items():
        lut[ord(aa)] = t
    L = max(len(s) for s in seqs)
    out = np.full((len(seqs), L), alphabet.pad_token, dtype=np.int64)
    for i, s in enumerate(seqs):
        idx = lut[np.frombuffer(s.encode(), dtype=np.uint8)]
        if (idx < 0).any():
            raise KeyError(s[int(np.argmax(idx < 0))])
        out[i, :len(s)] = idx
    return torch.from_numpy(out)


_STOCK = {}


def install(encoder):
    """Route this encoder's folder through `fast_forward` and featurisation through
    `fast_featurize`. Both are bit-identical to the stock code."""
    fp = importlib.import_module("flash_abb.pretrained")  # the package re-exports a class of this name
    folder = encoder.folder.flabb.model
    folder.forward = types.MethodType(fast_forward, folder)
    _STOCK.setdefault("featurize", fp.featurize)
    fp.featurize = fast_featurize
    encoder._fast_tokens = True
    return encoder


def uninstall(encoder):
    fp = importlib.import_module("flash_abb.pretrained")  # the package re-exports a class of this name
    folder = encoder.folder.flabb.model
    if "forward" in folder.__dict__:
        del folder.forward
    if "featurize" in _STOCK:
        fp.featurize = _STOCK["featurize"]
    encoder._fast_tokens = False
    return encoder
