# Notice

This repository's own code is under the MIT licence (see `LICENSE`). It uses the third-party
libraries, model and dataset below through their public interfaces. None of their files are copied
into this repository. Licences were read on each project's page, model card or installed package on
9 December 2026.

## Dataset

- CORD v2, a consolidated receipt dataset for post-OCR parsing, by Clova AI (NAVER). Licence:
  Creative Commons Attribution 4.0 International (CC BY 4.0), as stated in
  https://github.com/clovaai/cord. Copy used: https://huggingface.co/datasets/naver-clova-ix/cord-v2
  at revision 7f0115a4b758a71d6473b8d085751692da2fef98 (test and validation splits only).
  Attribution: Park, Seunghyun and Shin, Seung and Lee, Bado and Lee, Junyeop and Surh, Jaeheung and
  Seo, Minjoon and Lee, Hwalsuk, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing",
  Document Intelligence Workshop at NeurIPS 2019. This repository does not redistribute the images.
  The files in `results/` quote field values and OCR text read from the receipts, which are shared
  under the same CC BY 4.0 licence with this attribution; no changes were made to the dataset itself.

## Model

- Qwen/Qwen3-VL-8B-Instruct by the Qwen team, Alibaba Cloud. Licence: Apache-2.0, per its model card
  at https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct.
- The 4-bit MLX conversion used here: https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit
  at revision defcdea7cc7a4b0858fea563cbbce171d328e457, Apache-2.0. The weights are downloaded at run
  time and are not part of this repository.

## Libraries

| Library | Licence | Link |
|---|---|---|
| MLX | MIT | https://github.com/ml-explore/mlx |
| mlx-vlm | MIT | https://github.com/Neywa-Labs/mlx-vlm |
| Transformers (processor used by mlx-vlm) | Apache-2.0 | https://github.com/huggingface/transformers |
| ocrmac (Python access to the Apple Vision text recogniser) | MIT | https://github.com/straussmaximilian/ocrmac |
| Pydantic | MIT | https://github.com/pydantic/pydantic |
| pandas | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| PyArrow | Apache-2.0 | https://github.com/apache/arrow |
| Pillow | MIT-CMU | https://github.com/python-pillow/Pillow |
| Hugging Face Hub client | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| pytest | MIT | https://github.com/pytest-dev/pytest |
| Ruff | MIT | https://github.com/astral-sh/ruff |

The OCR baseline calls the text recogniser built into macOS (Apple Vision framework) through
ocrmac. It is part of the operating system and is not distributed with this repository.
