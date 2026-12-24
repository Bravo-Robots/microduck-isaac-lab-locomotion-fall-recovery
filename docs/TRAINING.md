# Recovery training log · Rounds 7–10

Each round compares the incumbent and challenger on the same initial conditions. Evaluation seeds change between rounds. Each group has 384 trials. A selected controller may combine profiles from both columns, so its score must be measured again in a fresh evaluation.

| Round | Evaluation seed | Incumbent passes | Challenger passes | Side 2 at −15° (old → new) | Adopted profiles |
|---|---:|---:|---:|---:|---|
| [7](../models/population/round-7.json) | 5023 | 631 | 692 | 24 → 32 | 2/+15, 2/-15 |
| [8](../models/population/round-8.json) | 5026 | 687 | 726 | 29 → 29 | 1/-15, 2/+15, 2/-15 |
| [9](../models/population/round-9.json) | 5029 | 733 | 796 | 29 → 29 | 1/+15, 2/+15 |
| [10](../models/population/round-10.json) | 5032 | 746 | 727 | 31 → 32 | 2/-15 |

Neither controller passed the strict slip check in any of these trials. The four JSON files preserve the selected weights and group counts. Full traces for these development rounds are not bundled. The separate [round 5 benchmark](../evidence/snapshot/reliability.json) includes raw traces and can be audited offline.
