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

## External Dataset Source

Part of the horn/not-horn dataset was based on HornBase:

- Dataset: HornBase - A Car Horns Dataset
- Source: https://data.mendeley.com/datasets/y5stjsnp8s/2
- DOI: https://doi.org/10.17632/y5stjsnp8s.2
- Version: 2
- Published: 6 February 2024
- License: CC BY 4.0

HornBase contains 1080 one-second audio files for car horn classification in traffic environments, balanced into `horn` and `not horn` classes. The local training set used in this repository also includes prepared, augmented, and hard-negative audio collected/organized for the final model workflow.

## Preprocessing

- Audio is loaded as mono.
- Each sample is fixed to 1 second.
- Sample rate is 44.1 kHz.
- Features are 128-bin log-mel spectrograms.
- Normalization is computed from the training split only and saved as `models/norm_stats.npz`.

## Data Release Note

This cleaned GitHub repository includes the trained lightweight artifacts and evaluation outputs, but not the raw audio clips. Keep the external HornBase citation when describing the dataset, and cite any additional local/public dataset release if it is later published on Kaggle, Zenodo, or Hugging Face.
