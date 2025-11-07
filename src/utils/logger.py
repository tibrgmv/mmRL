import os
class Logger:
    def __init__(self, cfg):
        self.enabled = cfg.enabled and bool(cfg.api_key)
        if self.enabled:
            from comet_ml import Experiment
            self.exp = Experiment(project_name=cfg.project, workspace=cfg.workspace, auto_param_logging=False, auto_metric_logging=False)
            for t in cfg.tags: self.exp.add_tag(t)
        else:
            self.exp = None

    def log_metrics(self, d, step=None):
        if self.exp: self.exp.log_metrics(d, step=step)

    def log_params(self, d):
        if self.exp: self.exp.log_parameters(d)

    def set_name(self, n):
        if self.exp: self.exp.set_name(n)
        
    def log_asset(self, path):
        if self.exp and os.path.exists(path): self.exp.log_asset(path)
