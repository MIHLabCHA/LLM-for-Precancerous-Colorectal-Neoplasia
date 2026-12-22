# LLM for Precancerous Colorectal Neoplasia

Research code for investigating large language models (LLMs) and machine-learning approaches to precancerous colorectal neoplasia, including biomarker-based classification, TabNet/SHAP analysis, and LLM-generated clinical narratives.

## Repository contents

| File | Purpose |
|---|---|
| `Serialization.ipynb` | Serialize clinical biomarkers using 27 features and prepare augmented cross-validation datasets. |
| `Serialization_10.ipynb` | Corresponding serialization and augmentation workflow using 10 features. |
| `Classification.ipynb` | Five-fold LLM-based classification with LoRA fine-tuning. |
| `utils_classification.py` | Shared random-seed, weighted training, and classification metric functions. |
| `SHAP10.ipynb` | TabNet training/evaluation, out-of-fold predictions, and SHAP analyses, including both 10- and 27-feature workflows. |
| `inference_zeroshot.ipynb` | Zero-shot LLM classification on the 6,146-case dataset and subsequent performance evaluation. |
| `inference_tabnet.ipynb` | LLM-generated narratives conditioned on TabNet predictions, SHAP attributions, and reference findings. |
| `inference_independent.ipynb` | Independent LLM clinical narratives without the TabNet-conditioned information. |

## Environment

The notebooks were written for a Python environment with GPU access. Main dependencies are listed in `requirements.txt`. Package versions and compatible CUDA/PyTorch builds should be selected to match the execution environment; the dependency list is not a lockfile.

The classification notebook defaults to a local BioMistral model directory, uses 4-bit quantization and PEFT/LoRA, and records runs through Weights & Biases (W&B). The inference notebooks default to the locally stored MedGemma 27B text model. Obtain model weights separately and follow the respective model terms. Configure GPU selection, paths, and W&B access for your environment before execution.

## Usage

1. Install the dependencies and configure the local model and data paths in the notebooks. The original server paths (e.g., `/data/yohan/`) and GPU selections are retained in the source files.
2. For fine-tuned classification, use the appropriate serialization notebook to prepare the fold-specific Excel files, then run `Classification.ipynb` with `utils_classification.py` in the same directory. Ensure the selected feature set and range/risk setting match the filenames expected by the classification notebook. Its default input filenames use the 27-feature raw variant; set `include_range_risk = False` in the corresponding serialization notebook to generate this variant.
3. Run `SHAP10.ipynb` for TabNet evaluation and SHAP attribution analysis using the required input data.
4. Run `inference_zeroshot.ipynb` for zero-shot inference and performance evaluation, or the two narrative inference notebooks for the paired clinical explanation experiments. Complete the serialization cells before their respective batch inference cells, and ensure their generated input CSVs are placed at the paths expected by the subsequent cells. The two narrative notebooks share the same default output filenames; retain their outputs separately or configure different paths.
5. For the optional single-case demonstration in either narrative notebook, create a local `example_patient_prompt.txt` containing a synthetic or otherwise authorized serialized patient prompt. This file is deliberately excluded from the repository.

## Data and scope

Patient-level datasets, model weights, generated responses, and saved notebook execution outputs are not included. Access to the required clinical datasets must be obtained through the appropriate authorized channels. The original research code is supplied without changes to the model logic, training configuration, or batch-inference prompts; the two optional single-case demonstrations read their input from a local file rather than containing an embedded patient record.

This repository contains the original research notebooks, not the later Google Colab adaptations. It is intended for research use.
