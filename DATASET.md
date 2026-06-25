# Dataset

The raw audio files are not included in this repository. The final training workflow used a local two-class folder structure:

```text
data/
├── horn/
└── not_horn/
```

The working local dataset used for the final training run contained:

| Class | Files |
| --- | ---: |
| horn | 5,500 |
| not-horn | 15,459 |

The positive class contains vehicle horn clips. The negative class contains non-horn audio used as hard negatives so the model does not simply learn "loud sound" as horn.

## Preprocessing

- Audio is loaded as mono.
- Each sample is fixed to 1 second.
- Sample rate is 44.1 kHz.
- Features are 128-bin log-mel spectrograms.
- Normalization is computed from the training split only and saved as `models/norm_stats.npz`.

## Data Release Note

This cleaned GitHub repository includes the trained lightweight artifacts and evaluation outputs, but not the raw audio clips. If the dataset is later published on Kaggle, Zenodo, or Hugging Face, add the citation/link here before using it as a public dataset reference.
