# Third-Party Notices

This repository depends on and adapts compatibility patches for the following
open-source projects by YuuLuo:

- **SpireNet** (`https://github.com/YuuLuo/spirenet`, v2.2 commit `192d5c650e8156481db515c67fc5fa182e6c7a13`)
- **SpireAdvisor** (`https://github.com/YuuLuo/spire-advisor`, commit `5ee19efb6a881a64a13aa5c5f99d633559843925`)

Specifically, `port/apply_overlay.py` overlays SpireAdvisor's updated host
encoder and Python model files onto a clean SpireNet v2.2 checkout, and
`port/fixups.patch` applies minimal compatibility fixes to run the published
v2.2 Fool weights (`FOOL-s44fr4-h15-v255133-ema.pt`) inside SpireHost. Neither
upstream repository is vendored here; both are fetched from their official
GitHub repositories at setup time.

Both upstream projects are licensed under the MIT License:

```text
MIT License

Copyright (c) 2026 YuuLuo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Game Assets

Slay the Spire 2 and its binaries/data (`sts2.dll`, localization tables, etc.)
are the property of Mega Crit and are **not** distributed in this repository.
Users wishing to run the simulator must supply their own lawfully acquired
copy of Slay the Spire 2 (`v0.114.0`).
