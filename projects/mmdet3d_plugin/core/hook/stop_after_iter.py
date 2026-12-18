from mmcv.runner.hooks import HOOKS, Hook


@HOOKS.register_module()
class StopAfterIterHook(Hook):

    def __init__(self, stop_iter):
        self.stop_iter = int(stop_iter)

    def after_train_iter(self, runner):
        # `after_train_iter` is called before runner._iter is incremented.
        # Checkpoint/eval hooks can still run first at the same iteration,
        # then we shrink max_iters so the outer loop exits after this step.
        if runner.iter + 1 >= self.stop_iter:
            runner._max_iters = min(runner.max_iters, self.stop_iter)
