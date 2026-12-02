"""Collects the test metrics of all trials and writes them with their mean and standard deviation."""
import os
from datetime import datetime

import numpy as np


class MetricsLogger:
    def __init__(self, out_dir, model_name):
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        self.out_file = os.path.join(out_dir, model_name, f"test_results_{timestamp}.txt")
        self.metrics = {}

    def update(self, result: dict):
        for k, v in result.items():
            self.metrics.setdefault(k, []).append(v.item())

    def write_intermediate(self, workdir, result):
        os.makedirs(workdir, exist_ok=True)
        with open(f'{workdir}/RESULTS.txt', mode='w') as w:
            for k, v in result.items():
                w.write(f'{k} {v:.4f}\n')

    def write(self):
        os.makedirs(os.path.dirname(self.out_file), exist_ok=True)
        with open(self.out_file, mode='a') as w:
            for k, v in self.metrics.items():
                w.write('{}: {}\n'.format(k, ['{:.4f}'.format(val) for val in v]))
                w.write('{}: mean = {:.2f}, std = {:.2f}\n'.format(k, np.mean(v).item(), np.std(v).item()))
        print(f'Results written to {self.out_file}')
