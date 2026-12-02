import torch
import torch.nn.functional as F

from .. import config
from ..checkpoint import load_trained_model
from ..data import PrecipDataPreprocessor
from .metrics import aggregate_metrics, calculate_metrics
from .plots import visualize_sample


class PrecipitationEvaluator:

    def __init__(self, checkpoint_path=config.CHECKPOINT_PATH, device="cuda"):
        self.device = device
        self.preprocessor = PrecipDataPreprocessor(coarsen_factor=config.COARSEN_FACTOR)
        self.model, self.diffusion, _ = load_trained_model(checkpoint_path, device)

    def _to_mmhr(self, tensor):
        return self.preprocessor.denormalize_precip(tensor.cpu().numpy().squeeze(), method="log")

    def generate_samples(self, low_res, num_samples=1):
        f = config.COARSEN_FACTOR
        with torch.no_grad():
            _, _, H, W = low_res.shape
            pad_h = (8 - H % 8) % 8
            pad_w = (8 - W % 8) % 8

            if pad_h or pad_w:
                low_res = F.pad(low_res, (0, pad_w, 0, pad_h), mode="reflect")

            generated = self.diffusion.sample(low_res, num_samples=num_samples)

            if pad_h or pad_w:
                generated = generated[:, :, :generated.shape[2] - pad_h * f,
                                      :generated.shape[3] - pad_w * f]
        return generated

    def calculate_metrics(self, generated, true_high_res):
        return calculate_metrics(self._to_mmhr(generated), self._to_mmhr(true_high_res))

    def visualize_sample(self, low_res, generated, true_high_res,
                         save_path="outputs/evaluation_comparison.png"):
        low_np = self.preprocessor.denormalize_precip(low_res[0, 0].cpu().numpy(), method="log")
        gen_np = self.preprocessor.denormalize_precip(generated[0, 0].cpu().numpy(), method="log")
        true_np = self.preprocessor.denormalize_precip(true_high_res[0, 0].cpu().numpy(), method="log")
        visualize_sample(low_np, gen_np, true_np, save_path)

    def evaluate_dataset(self, dataset, num_samples=50):
        num_samples = min(num_samples, len(dataset))
        all_metrics = []
        for i in range(num_samples):
            low_res, true_high_res = dataset[i]
            low_res = low_res.unsqueeze(0).to(self.device)
            true_high_res = true_high_res.unsqueeze(0).to(self.device)

            generated = self.generate_samples(low_res)
            all_metrics.append(self.calculate_metrics(generated, true_high_res))

        return aggregate_metrics(all_metrics)
