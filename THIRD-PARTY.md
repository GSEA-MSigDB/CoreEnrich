# Third-party notices

CoreEnrich redistributes or depends on the following third-party software.
Runtime dependencies are listed in `CoreEnrich/pyproject.toml`. Each
dependency retains its own license, copyright, and notices. Consult the
installed package metadata for the authoritative text.

## Runtime dependencies

| Package | Typical license | Role |
|---|---|---|
| numpy | BSD-3-Clause | Numeric arrays |
| pandas | BSD-3-Clause | Tables and GSEA file handling |
| scikit-learn | BSD-3-Clause | K-means and text features |
| matplotlib | PSF-based | Cluster network figures |
| networkx | BSD-3-Clause | Graph utilities |
| python-igraph | GPL-2.0-or-later | Network clustering |
| leidenalg | GPL-3.0-or-later | Leiden communities |
| openai | Apache-2.0 | Hosted model client |
| huggingface-hub | Apache-2.0 | Model download |
| llama-cpp-python | MIT | Local GGUF runtime |
| diskcache | Apache-2.0 | Transitive local cache from llama-cpp-python. CoreEnrich does not import it. |
| tiktoken | MIT | Tokenizer estimates; the cl100k_base vocabulary is bundled |
| gguf | MIT | GGUF metadata |
| hf_xet | Apache-2.0 | Hugging Face transfer |
| PySide6 | LGPL-3.0 / commercial | GUI |
| psutil | BSD-3-Clause | Resource accounting |
| vulkan | Apache-2.0 | Windows GPU backend probe |
| pyobjc-framework-Metal | MIT | macOS GPU backend probe |
| requests | Apache-2.0 | HTTPS clients |
| certifi | MPL-2.0 | CA bundle |
| jinja2 | BSD-3-Clause | HTML reports |
| markdown2 | MIT | Markdown rendering |
| numexpr | MIT | pandas accelerator |

## Build dependencies

Build extras include setuptools, wheel, PyInstaller, CMake,
scikit-build-core, and related tools.

## External services

When Gene info is `full` or `short`, or a hosted OpenAI model is selected,
CoreEnrich may send scientific identifiers or prompts to MyGene.info or
OpenAI. Those operators are not redistributed with CoreEnrich and are
governed by their own terms. See [PRIVACY.md](PRIVACY.md).
