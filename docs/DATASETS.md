# Source datasets

PsyPhys-Bench redistributes none of these datasets. Request each from its owners, accept their terms, and point
`roots.yaml` at the folder that holds it. "Root" below is that folder; paths in the index are relative to it.

Datasets marked **by content** have file paths that reveal the label (a class folder or a file-name code) or the
participant (SUMS folders are named after people), so the
index identifies their files by a content key (sha256 of the first MiB and the size) instead of a path. Extract their
archives anywhere under the root; the builder finds each file by its key.

## Signal tier

| Dataset | Where to get it | Root must contain | Notes |
|---|---|---|---|
| UBFC-rPPG | https://sites.google.com/view/ybenezeth/ubfcrppg | `DATASET_2/subject*/vid.avi`, `ground_truth.txt` | DATASET_2 only (42 subjects) |
| PURE | TU Ilmenau, "Pulse Rate Detection Dataset PURE" (request by e-mail) | `NN-NN/NN-NN/*.png` and `NN-NN/NN-NN.json` | extract each sequence into a folder of its own name |
| COHFACE | https://zenodo.org/records/4081054 (Idiap EULA) | `<subject>/<session>/data.avi`, `data.hdf5` | the 160 recordings of `protocols/all/all.txt` |
| MMPD | https://github.com/McJackTang/MMPD_rPPG_dataset (release agreement) | `subject*/p*_*.mat` | **by content** (the file index encodes before/after exercise) |
| VitalVideos-Europe | https://vitalvideos.org/ (data transfer agreement) | `vvAllCompressed/<GUID>_<k>.mp4`, `<GUID>.json` | see "VitalVideos subset" below |
| SUMS (Summit Vitals) | https://github.com/thuhci/SUMS (release agreement) | `dataset/<id>/` and `dataset2/<id>/` with `video_RAW_YUV420_face.avi`, `BVP.csv`, `RR.csv`, `SpO2.csv`, `frames_timestamp.csv` | **by content**; the raw face video is used, the sensor files next to it |
| DFEW | https://dfew-dataset.github.io/download.html (application) | `DFEW.zip` (or its contents): `DFEW/clip_244x244_16f/`, `DFEW/EmoLabel_DataSplit/` | official fold 1, single-labeled clips |
| MAFW | https://mafw-database.github.io/MAFW/ (EULA) | `MAFW.zip` (or its contents): `MAFW/MAFW/data/clips/`, `MAFW/MAFW/Train & Test Set/` | official fold 1, single-label, no caption |
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D | `VideoFlash/*.flv` | labels ship with the index (ODbL 1.0) |
| RAVDESS | https://zenodo.org/records/1188976 | `Video_Speech_Actor_NN.zip` (or their contents) | speech, audio-video files; labels ship with the index (CC BY-NC-SA 4.0) |
| Gaze360 | https://github.com/erkil1452/gaze360 | GazeHub's processed Gaze360: `Image_test.tar` and `Label.tar`, or `Image/test/Face/...` and `Label/test.label` | the images are GazeHub's face crops (run GazeHub's Gaze360 script on the original release) |
| MPIIFaceGaze | MPI-INF, "It's Written All Over Your Face" | `pNN.tar` (or `pNN/` folders) | normalized with each image's 3x3 warp from the index; labels ship with the index (CC BY-NC-SA 4.0) |
| Columbia Gaze | https://www.cs.columbia.edu/CAVE/databases/columbia_gaze/ | the extracted `Columbia Gaze Data Set/` | **by content**; normalized with the warp from the index |
| RT-GENE | https://zenodo.org/records/2529036 | `sNNN_glasses.tar` (or its contents) | inpainted face crops; labels ship with the index (CC BY-NC-SA 4.0) |
| CEW | Closed Eyes in the Wild (NUAA) | the extracted `dataset_B_FacialImages/` | **by content** |
| RT-BENE | https://zenodo.org/records/3685316 | RT-GENE's `sNNN_noglasses.tar` (or contents) | the model sees RT-GENE's face crop of each RT-BENE frame; labels ship with the index (CC BY-NC-SA 4.0) |
| ZJU Eyeblink | the eye patches distributed on the CEW page | the extracted `Dataset_A_Eye_Images/` | **by content** |

## State tier

| Dataset | Where to get it | Root must contain | Notes |
|---|---|---|---|
| DMD | https://dmd.vicomtech.org/ (CC BY-NC-ND 4.0) | `gX/N/sN/*_rgb_face.mp4` and `*_rgb_ann_distraction.json` | distraction subset; the index gives 3 s windows only |
| DAiSEE | https://people.iith.ac.in/vineethnb/resources/daisee/index.html | `DataSet/Test/...`, `Labels/TestLabels.csv` | official test split; 176 clips flagged `daisee_balanced` |
| UTA-RLDD | https://sites.google.com/view/utarldd/home | the videos, any layout | **by content** |
| DROZY | https://orbi.uliege.be/handle/2268/191620 (license agreement) | `videos_i8/*.mp4`, `KSS.txt` | |
| MMPD | as above | as above | before / after exercise |

## Known limits of a rebuild

- **VitalVideos subset.** The paper uses the full `vvAll` release (887 subjects). Academic requests are currently
  served a 100-subject subset (`vv100`), whose videos are encoded at much higher quality than `vvAll`'s. All 100 are
  in the test set; frames rebuilt from `vv100` differ from the evaluated ones, so the index lists these items again
  as a separate `vv100` subset (`index/vv100.jsonl`, `--tier vv100`). Reference scores on it will be added.
- **UTA-RLDD.** The paper's copy came from the Kaggle mirror of the five folds. If the official videos differ byte
  for byte, the content keys will not find them; `check` reports which items are missing.
- **Gaze360.** The inputs are GazeHub's face crops of the official images, as most gaze papers use them.
- **Decoders.** Frames were verified with the pinned OpenCV build. Another FFmpeg or libjpeg may decode a video or
  JPEG with small differences; `check` reports any frame whose pixels differ.
