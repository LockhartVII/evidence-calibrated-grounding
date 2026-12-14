# evidence-calibrated-grounding
AAAI 2027 paper: The Right Candidate, the Wrong Decision: Evidence-Calibrated Grounding


## Abstract

Video temporal grounding aims to localize the temporal moment in an untrimmed video that corresponds to a natural-language query. Existing DETR-based methods commonly operate on frozen vision-language features. For highly similar actions, these static features may not retain the object, interaction, and boundary cues required for proposal decoding; thus, even a high-overlap proposal can be suppressed by a semantically similar but poorly localized candidate. We refer to this phenomenon as candidate quality–confidence mismatch. This limitation motivates end-to-end adaptation, yet directly updating encoders changes candidate representations and may destabilize DETR learning.

We therefore propose THEMIS, a parameter-efficient end-to-end grounding framework. THEMIS introduces dual-modal evidence adapters alongside frozen backbones to supplement localization cues through anchored residual updates. Query-conditioned FiLM enables the adapted evidence to stably participate in candidate learning, while Query-Aware Boundary-Guided Decision Calibration (QBDC) improves backend ranking-confidence estimation. THEMIS achieves state-of-the-art results on Charades-STA and TACoS, while remaining competitive on QVHighlights.

## Installation

Clone the repository:

```bash
git clone https://github.com/LockhartVII/evidence-calibrated-grounding.git
cd evidence-calibrated-grounding
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data and Checkpoints

Experiments are conducted on Charades-STA, TACoS, and QVHighlights. The datasets and pretrained model weights are not included.
