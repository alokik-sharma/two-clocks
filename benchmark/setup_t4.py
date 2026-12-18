"""Install and verify the pinned text-only Colab T4 environment."""
import subprocess
import sys
from pathlib import Path


def main():
    requirements = Path(__file__).resolve().with_name("requirements-t4.txt")
    pip = [sys.executable, "-m", "pip"]
    # Colab may ship TorchAudio built against a different CUDA version.
    # Qwen text inference does not require TorchAudio; keep the pinned TorchVision.
    subprocess.run([*pip, "uninstall", "-y", "torchaudio"], check=True)
    subprocess.run([*pip, "install", "-r", str(requirements)], check=True)
    # A fresh process avoids stale imports in the notebook kernel.
    subprocess.run([sys.executable, "-c", """
import torch
import transformers
import torchvision
from transformers import Qwen2ForCausalLM
assert torch.__version__ == '2.12.0+cu126', torch.__version__
assert torchvision.__version__ == '0.27.0+cu126', torchvision.__version__
assert transformers.__version__ == '5.15.1', transformers.__version__
assert torch.version.cuda == '12.6', torch.version.cuda
assert torch.cuda.device_count() == 1, 'Select one Colab T4 GPU.'
assert torch.cuda.get_device_name(0).split()[-1] == 'T4', torch.cuda.get_device_name(0)
assert torch.cuda.get_device_capability(0) == (7, 5)
x = torch.tensor([1], device='cuda')
assert (x + 1).item() == 2
print('T4 environment and Qwen2 import verified.')
"""], check=True)


if __name__ == "__main__":
    main()
