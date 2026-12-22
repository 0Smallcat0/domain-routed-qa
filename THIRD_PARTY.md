# Third-party software and models

Nothing below is stored in this repository. `pip` installs the libraries, `submission/build.sh` fetches the encoder, and the challenge's server provides the language model.

| Part | Used for | Licence |
|---|---|---|
| [Olmo-3.1-32B-Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct) | Language model | Apache-2.0 |
| [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | Dense encoder; `build.sh` puts it into the zip | MIT |
| [PyMuPDF](https://pypi.org/project/PyMuPDF/) | PDF text and tables, in separate worker processes | AGPL-3.0 or Artifex commercial |
| [pypdf](https://pypi.org/project/pypdf/) | Fallback PDF reader | BSD-3-Clause |
| [PyTorch](https://pypi.org/project/torch/) | Inference | BSD-3-Clause |
| [Transformers](https://pypi.org/project/transformers/) | Inference | Apache-2.0 |
| [NLTK](https://pypi.org/project/nltk/) | Porter stemmer (optional) | Apache-2.0 |
| [NumPy](https://pypi.org/project/numpy/), [SciPy](https://pypi.org/project/scipy/) | Index | BSD |

The code in this repository is MIT. If you distribute or host a product that includes PyMuPDF, the AGPL applies to that product unless you hold a commercial licence; the pypdf fallback works without PyMuPDF, but it reads no tables.

The layout of `submission/` follows the organisers' [starter kit](https://github.com/jucls/IEEE-CIS-DSQA-Starter-Kit) (MIT, Copyright (c) 2026 jucls).
