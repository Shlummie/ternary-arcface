# Third-party notices

`src/ternary_arcface/model/iresnet.py` is the unmodified official InsightFace PyTorch architecture at revision `1480e705287bc5d59f923b46c260ec6e3e4150f6`. InsightFace states that its code is MIT-licensed. Attribution: InsightFace / deepinsight contributors. The legacy adapter and new evaluation implementation retain that upstream architecture attribution.

`docs/upstream/verification.py.txt` contains its original MIT notice, Copyright (c) 2016 David Sandberg. `docs/upstream/fresnet.py.txt` and `symbol_utils.py.txt` contain their original Apache Software Foundation / Apache 2.0 notices. They are reference snapshots, not executed in this project's conversion. Preserve those notices when redistributing source. Exact source URLs and hashes appear in `configs/upstream_sources.json`.

MIT license text for the vendored InsightFace architecture:

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

**Pretrained-weight rights are separate:** all InsightFace pretrained models and training-data annotations described by its model zoo are restricted to non-commercial research. Nothing in this source notice licenses those weights for commercial use. Dataset images retain their applicable dataset/source restrictions and are not redistributed here.
