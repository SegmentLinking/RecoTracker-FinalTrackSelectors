# TrackTorchClassifier

Networks of `TrackTorchClassifierAlpaka`, the final track selection of the Phase-2 HLT. They decide which `hltInitialStepTracks` become `hltGeneralTracks`. Input are the 15 columns of `TrackTorchClassifierFeaturesSoA`, output is the probability that the track is true. Each network has its own cut on this probability, set in `hltInitialStepTrackTorchClassifierOutput_cfi.py`.

| file | cut |
|---|---|
| `model.pt` | 0.377 for \|dxy\| < 0.5 cm, 0.267 above |
| `model_20261226.pt` | 0.26 |

## model_20261226.pt

For the HLT tracking in which LST also builds track candidates from single T3s.

### Training sample

One HLT job per GEN-SIM-DIGI-RAW file writes the ntuple.

| | |
|---|---|
| release | `CMSSW_20_1_X_2026-12-22-1100`, `el9_amd64_gcc14` |
| code on top | T3 track candidates and new T3, T5 and T4 DNNs in LST, new duplicate cleaning in mkFit |
| menu | `HLT:75e33_timing` on a GPU |
| conditions | `auto:phase2_realistic_T35`, which is `201X_mcRun4_realistic_v1` in this release |
| geometry, era | `ExtendedRun4D121`, `Phase2C22I13M9` |
| aging | `customise_aging_1000` |

| dataset | events | tracks used |
|---|---|---|
| `RelValTTbar_14TeV` | 1300 | all |
| `RelValQCD_Pt_1800_2400_14` | 1100 | all |
| `DisplacedMuons_Pt-{2To10,10To30,30To100}_Dxy-0To3000-gun` | 996 | true tracks of the muon |

- The pileup is 200 in all samples.
- The first two are from `/store/relval/CMSSW_20_0_0_pre1`, `PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU-v1`.
- The muons are from `Phase2Fall26DIGI-PU200_200X_mcRun4_realistic_v1-v2`. Only events with a muon that starts at a radius below 60 cm and |z| below 30 cm are used.
- These are 4,899,748 tracks above 0.8 GeV, of which 90,761 are fake. A track is true if more than 75% of its valid hits come from one charged particle of the same bunch crossing.

### Training

| | |
|---|---|
| code | `RecoTracker/FinalTrackSelectors/test/TrackTorchClassifier` in CMSSW, with all commands, file names and event numbers |
| PyTorch | 2.15.0 of the release above, Python 3.14 |
| layers | 256, 128, 64, 32, 32, three residual blocks of 32, one output, 56,097 parameters |
| training | 5000 steps of 4096 tracks, AdamW, random seed 1, the average of the weights over the steps is kept |
| weights | 10 for fake tracks, for true tracks of particles that start at 2.5 to 60 cm (above 0.9 GeV) and for true tracks of particles above 10 GeV, 1 for all others |

The training gives exactly the same weights only from the same ntuples, in the same order and on the same GPU model (NVIDIA L4). New ntuples have the events in another order, because the HLT jobs run on several threads, so a new training gives other weights. Such a training had the same efficiency at the same number of fakes within the errors.
