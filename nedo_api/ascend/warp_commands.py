"""Reuse CPU Warp launch descriptors for one NeDO plugin solver."""
import warp as wp

from nedo.warp_utils import _param_key, _to_warp_arg


class CPUCommands:
    """Use the same argument keys as NeDO's cached CUDA commands.

    Only the plugin's CPU cloth gradients and DAT use this adapter. The
    energy-evaluation path passes a struct with an explicit device instead
    of separate arrays and scalars. Leave that path on the regular launcher.
    """
    def __init__(self, launcher):
        self.base = launcher
        self.max_blocks = launcher.max_blocks
        self.commands = {}

    def launch(self, kernel, count, inputs, *, device=None):
        if device is not None or count <= 0:
            return self.base.launch(kernel, count, inputs, device=device)
        keys = [_param_key(x) for x in inputs]
        cached = self.commands.get(kernel)
        if cached is None:
            args = [_to_warp_arg(x) for x in inputs]
            command = wp.launch(kernel, count, inputs=args, device="cpu", record_cmd=True)
        else:
            command, old_count, old_keys = cached
            if count != old_count:
                command.set_dim(count)
            for i, (prev, curr) in enumerate(zip(old_keys, keys, strict=True)):
                if prev != curr:
                    command.set_param_at_index(i, _to_warp_arg(inputs[i]))
        self.commands[kernel] = command, count, keys
        command.launch()
