# Small dependency additions required in the Jupyter terminal

The central `SYSTEM_CONFIGURATION.md` states that library installation is performed in the Jupyter terminal. No package was installed automatically. These additions avoid changing any existing package version; the GPU addition targets a project-local overlay borrowing the existing working runtime read-only.

```bash
/home/swaminathanj/research_artifacts/RepairPrint/env-gpu/bin/python -m pip install --no-deps einops==0.8.1
/home/swaminathanj/research_artifacts/RepairPrint/.venv/bin/python -m pip install --no-deps libclang==18.1.1
```

`einops` is required by the pinned CodeRankEmbed implementation. `libclang` provides an independent C/C++ parser, including its shared library. Official version metadata: https://pypi.org/project/einops/0.8.1/ and https://pypi.org/project/libclang/18.1.1/ . The latter declares Python 3.11 support and bundles the native library; the former supports the PyTorch backend. Runtime imports and actual parsing/model execution still need verification after installation.

CPU experiments, secure repair generation/grading and the near-duplicate studies proceed independently. Missing packages must not release the persistent GPU reservation or be marked completed experiments. The overlay is an interim reuse mechanism, not the final portable clean-room environment.
