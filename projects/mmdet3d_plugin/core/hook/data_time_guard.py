from mmcv.runner.hooks import HOOKS, Hook


@HOOKS.register_module()
class DataTimeGuardHook(Hook):
    """Backfill ``data_time`` when MMCV logger sees ``time`` without it.

    Some custom training/runtime combinations can reach the text logger with
    ``time`` recorded but ``data_time`` missing, which makes MMCV raise a
    ``KeyError``. This hook keeps training alive and logs a warning once so
    the underlying timing mismatch is still visible.
    """

    def __init__(self, fallback_value=0.0):
        super().__init__()
        self.fallback_value = float(fallback_value)
        self._warned = False

    def after_train_iter(self, runner):
        if 'data_time' in runner.log_buffer.val_history:
            return
        if 'time' not in runner.log_buffer.val_history:
            return

        count = runner.outputs.get('num_samples', 1) if hasattr(runner, 'outputs') else 1
        runner.log_buffer.update({'data_time': self.fallback_value}, count)

        if not self._warned:
            runner.logger.warning(
                'Missing `data_time` in runner.log_buffer; '
                'using %.3f as a fallback to keep logging alive.',
                self.fallback_value)
            self._warned = True
