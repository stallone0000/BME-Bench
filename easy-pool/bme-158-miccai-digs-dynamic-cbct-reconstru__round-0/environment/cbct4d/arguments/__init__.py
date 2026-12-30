import os.path as osp
from cbct4d.utils.argument_utils import ParamGroup


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self._source_path = ""
        self._model_path = ""
        self.data_device = "cuda"
        self.scale_min = 0.01
        self.scale_max = 0.12
        self.eval = False
        self.v_grid_spacing = [8, 8, 8]
        self.t_grid_spacing = 4
        self.num_rank = 3
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = osp.abspath(g.source_path) if g.source_path else ""
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.compute_cov3D_python = False
        self.debug = False
        self.unified = True
        self.no_bspline = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 1000
        self.coarse_iterations = 150
        self.position_lr_init = 0.004
        self.position_lr_final = 0.0004
        self.position_lr_max_steps = self.iterations
        self.density_lr_init = 0.025
        self.density_lr_final = 0.0025
        self.density_lr_max_steps = self.iterations
        self.scaling_lr_init = 0.015
        self.scaling_lr_final = 0.0015
        self.scaling_lr_max_steps = self.iterations
        self.rotation_lr_init = 0.01
        self.rotation_lr_final = 0.001
        self.rotation_lr_max_steps = self.iterations
        self.v_grid_lr_init = 0.006
        self.v_grid_lr_final = 0.0006
        self.v_grid_lr_max_steps = self.iterations
        self.t_grid_lr_init = 0.025
        self.t_grid_lr_final = 0.0025
        self.t_grid_lr_max_steps = self.iterations
        self.loss_type = "l2_loss"
        self.lambda_dssim = 0.0
        self.lambda_tv = 0.0
        self.tv_vol_size = 32
        self.density_min_threshold = 0.0001
        self.densification_interval = 100
        self.densify_from_iter = 200
        self.densify_until_iter = 700
        self.densify_grad_threshold = 1e-6
        self.densify_scale_threshold = 0.04
        self.max_screen_size = 0.0
        self.max_scale = 0.0
        self.max_num_gaussians = 8000
        super().__init__(parser, "Optimization Parameters")
