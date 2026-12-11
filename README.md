# OaK (Options and Knowledge)

Dear Agent Swarms. Please use this repo for the hill climbing of continual learning :) 



![Eight OaK environments playing inside a pink butterfly](butterfly.webp)

![Policy comparison](oak-performance-radar.svg)

[The Alberta Plan for AI Research](https://arxiv.org/abs/2208.11173) — Richard S. Sutton, Michael Bowling, and Patrick M. Pilarski.

<img src="fc-stomp.png" alt="FC-STOMP cycle of discovery: state features define subtasks, learned options define models, and planning and feature use close the feedback loop." width="700">

Cycle of discovery from Richard S. Sutton's [Alberta Plan slides, slide 11](http://incompleteideas.net/Talks/AlbertaPlan.pdf#page=11).

Recorded on a binned M4 Max.

<details>
<summary>For Agents</summary>

### OaK evolution

Normalized score `(agent - random) / (oracle - random)` across all 245 environments (32 seeds x 1M steps, full horizon, current best `d6b01c2`). Categories: `control` (n=34), `navigation` (n=25), `memory` (n=33), `decision` (n=30), `prediction` (n=26), `world` (n=13), `games` (n=71), `puzzles` (n=13).

| Date | Recording | Steps/s | Overall | Control | Navigation | Memory | Decision | Prediction | World | Games | Puzzles |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nov 19, 2026 | OaK · 2e8d380cf | 5,805,297 | 0.4998 | 0.5922 | 0.4611 | 0.5454 | 0.8702 | 0.8008 | 0.2848 | 0.2456 | 0.3629 |
| Nov 19, 2026 | OaK · 832970d21 | 7,205,505 | 0.5106 | 0.5928 | 0.5616 | 0.5395 | 0.8741 | 0.8194 | 0.2839 | 0.2418 | 0.3629 |
| Nov 20, 2026 | OaK · 3715659a6 | 8,636,290 | 0.5158 | 0.5982 | 0.5775 | 0.5667 | 0.8727 | 0.8215 | 0.2843 | 0.2382 | 0.3645 |
| Nov 20, 2026 | OaK · b6cdce306 | 9,744,306 | 0.5178 | 0.6021 | 0.5803 | 0.5678 | 0.8745 | 0.8190 | 0.2865 | 0.2421 | 0.3624 |
| Nov 20, 2026 | OaK · 3f54a8128 | 10,131,723 | 0.5199 | 0.6079 | 0.5817 | 0.5692 | 0.8743 | 0.8213 | 0.2868 | 0.2443 | 0.3626 |
| Nov 20, 2026 | OaK · 74cf6b525 | 9,325,948 | 0.5225 | 0.6161 | 0.5856 | 0.5697 | 0.8759 | 0.8195 | 0.2870 | 0.2478 | 0.3627 |
| Nov 20, 2026 | OaK · b2af91060 | 9,235,454 | 0.5225 | 0.6161 | 0.5856 | 0.5697 | 0.8759 | 0.8195 | 0.2870 | 0.2478 | 0.3627 |
| Nov 20, 2026 | OaK · 8066eb64c | 11,269,389 | 0.5225 | 0.6223 | 0.5856 | 0.5697 | 0.8759 | 0.8197 | 0.2870 | 0.2448 | 0.3627 |
| Nov 20, 2026 | OaK · a8e2e7105 | 11,725,835 | 0.5241 | 0.6306 | 0.5856 | 0.5697 | 0.8759 | 0.8198 | 0.2870 | 0.2463 | 0.3627 |
| Nov 20, 2026 | OaK · 7a09ed7f5 | 11,535,488 | 0.5241 | 0.6306 | 0.5856 | 0.5697 | 0.8759 | 0.8198 | 0.2870 | 0.2463 | 0.3627 |
| Nov 20, 2026 | OaK · 31d9d9a1c | 11,891,894 | 0.5247 | 0.6306 | 0.5899 | 0.5695 | 0.8760 | 0.8217 | 0.2870 | 0.2463 | 0.3618 |
| Nov 21, 2026 | OaK · e72b4a8ea | 12,197,513 | 0.5247 | 0.6306 | 0.5899 | 0.5695 | 0.8760 | 0.8217 | 0.2870 | 0.2463 | 0.3618 |
| Current best | OaK · d6b01c271 | 11,907,345 | 0.5247 | 0.6306 | 0.5899 | 0.5695 | 0.8760 | 0.8217 | 0.2870 | 0.2463 | 0.3618 |
| Baseline | PPO | 4,014,458 | 0.4184 | 0.5977 | 0.2694 | 0.3943 | 0.6673 | 0.7111 | 0.2390 | 0.2498 | 0.2367 |
| Baseline | Oracle | 69,938,847 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Baseline | Random | 253,157,592 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Best recording (`d6b01c2`)

| Environment | Category | OaK | Oracle | Random | PPO | Score |
|---|---|---:|---:|---:|---:|---:|
| AccessControl-cont-v0 | decision | 2.7284 | 2.7476 | 1.6982 | 2.7299 | 0.9817 |
| AccessControl-drift-cont-v0 | decision | 2.0387 | 2.1374 | 1.2692 | 2.0614 | 0.8863 |
| Acrobot-cont-v0 | control | 0.0079 | 0.0110 | 0.0003857 | 0.0087 | 0.7092 |
| Acrobot-slip-cont-v0 | control | 0.0064 | 0.0077 | 0.0003874 | 0.0078 | 0.8210 |
| Acrobot-position-cont-v0 | control | 0.0045 | 0.0110 | 0.0003904 | 0.0009412 | 0.3897 |
| SymbolicAlchemy-fixed-cont-v0 | puzzles | 0.3645 | 0.9924 | 0.0313 | 0.3890 | 0.3466 |
| SymbolicAlchemy-rotation-cont-v0 | puzzles | 0.2948 | 0.8998 | 0.0315 | 0.2287 | 0.3033 |
| AliasedRing-8-cont-v0 | memory | 0.1388 | 0.1861 | -0.0055 | 0.0171 | 0.7531 |
| AliasedRing-32-cont-v0 | memory | 0.0214 | 0.0572 | -0.0386 | -0.0001897 | 0.6265 |
| AliasedRing-128-cont-v0 | memory | 0.0019 | 0.0153 | -0.0472 | -0.0001598 | 0.7857 |
| Ancients-1v1-cont-v0 | games | -0.0001518 | 8.078e-05 | -0.0001519 | -0.0001514 | 0.0005373 |
| Ancients-1v1-fog-cont-v0 | games | -0.0001358 | 5.381e-05 | -0.0001363 | -0.0001336 | 0.0025 |
| Ancients-3v3-cont-v0 | games | -2.769e-05 | 1.391e-05 | -2.578e-05 | -2.478e-05 | -0.0480 |
| Ancients-5v5-cont-v0 | games | -6.469e-06 | 1.341e-05 | -7e-06 | -6.25e-06 | 0.0260 |
| Ancients-5v5-league-cont-v0 | games | -1.053e-05 | 7.719e-06 | -1.069e-05 | -8.406e-06 | 0.0085 |
| Backgammon-random-cont-v0 | games | 6.744e-05 | 0.0011 | 8.888e-05 | 3.375e-05 | -0.0210 |
| Backgammon-pubeval-cont-v0 | games | -0.0001428 | 0.0002141 | -0.0009169 | -6.45e-05 | 0.6844 |
| Backgammon-league-cont-v0 | games | -0.0001435 | 0.0002354 | -0.0009187 | -6.431e-05 | 0.6717 |
| Arm2-reach-cont-v0 | control | 0.0012 | 0.0723 | 6.204e-07 | 0.0007191 | 0.0162 |
| Arm2-payload-cont-v0 | control | 0.0012 | 0.0573 | 3.576e-07 | 0.0007714 | 0.0205 |
| Bandit-3-cont-v0 | decision | 0.8281 | 0.8298 | -0.0858 | 0.8271 | 0.9982 |
| Bandit-6-cont-v0 | decision | 1.1795 | 1.1813 | -0.0173 | 1.1766 | 0.9986 |
| Bandit-3-drift-cont-v0 | decision | 0.9669 | 0.9800 | 0.0172 | 0.9615 | 0.9864 |
| Bandit-6-drift-cont-v0 | decision | 1.5958 | 1.6173 | 0.1037 | 1.5403 | 0.9858 |
| BlockingMaze-cont-v0 | navigation | 0.0513 | 0.0813 | 0.0019 | 0.0473 | 0.6222 |
| ShortcutMaze-cont-v0 | navigation | 0.0626 | 0.0813 | 0.0022 | 0.0611 | 0.7641 |
| Calibration-30-cont-v0 | decision | -0.0004642 | -3.04e-05 | -0.0419 | -0.0001427 | 0.9896 |
| Calibration-80-cont-v0 | decision | -0.0013 | -5.524e-05 | -0.0920 | -0.0422 | 0.9868 |
| CartPoleSwingUp-cont-v0 | control | -0.2497 | 0.9999 | -0.8149 | -0.6090 | 0.3115 |
| CartPoleSwingUp-slip-cont-v0 | control | -0.3266 | 0.9996 | -0.8149 | -0.6708 | 0.2691 |
| Catch-5x10-cont-v0 | control | 0.1079 | 0.1111 | -0.0667 | 0.1061 | 0.9817 |
| Catch-10x20-cont-v0 | control | 0.0491 | 0.0526 | -0.0421 | 0.0440 | 0.9624 |
| Catch-noise-cont-v0 | control | 0.1067 | 0.1112 | -0.0665 | 0.1030 | 0.9748 |
| Catch-scale-cont-v0 | control | 10.8513 | 11.1111 | -6.6707 | 10.6213 | 0.9854 |
| Cellular-cont-v0 | prediction | 0.9962 | 1.0000 | 0.5845 | 0.9946 | 0.9908 |
| Chess-kqk-cont-v0 | games | 6.25e-08 | 0.0213 | 3.125e-08 | 0 | 1.464e-06 |
| Chess-krk-cont-v0 | games | 6.25e-08 | 0.0146 | 6.25e-08 | 0 | 0 |
| Chess-random-cont-v0 | games | -4.375e-07 | 0.0044 | -2.5e-07 | 0 | -4.267e-05 |
| Chess-alphabeta-cont-v0 | games | -1.191e-05 | 1.987e-05 | -1.409e-05 | -8.125e-07 | 0.0644 |
| Chain-cont-v0 | navigation | 0.0659 | 0.0667 | 0.0042 | 0.0664 | 0.9876 |
| DelayedChain-cont-v0 | navigation | 0.0314 | 0.0323 | 0.0010 | 0.0301 | 0.9717 |
| CliffWalk-cont-v0 | navigation | 6.3697 | 6.7692 | -10.1062 | -23.7769 | 0.9763 |
| CliffWalk-slip-cont-v0 | navigation | 4.4504 | 4.0678 | -10.1301 | -24.8588 | 1.0269 |
| CoinSwap-slow-cont-v0 | decision | 0.8816 | 0.9000 | 0.5000 | 0.5929 | 0.9538 |
| CoinSwap-fast-cont-v0 | decision | 0.6993 | 0.9001 | 0.5000 | 0.5016 | 0.4983 |
| TraceConditioning-10-cont-v0 | prediction | 0.0239 | 0.0333 | -0.0075 | -0.0003027 | 0.7702 |
| TraceConditioning-100-cont-v0 | prediction | -0.0002281 | 0.0033 | -0.0233 | -0.0003258 | 0.8658 |
| TracePatterning-cont-v0 | prediction | 0.0016 | 0.0067 | -0.0215 | -0.0010 | 0.8192 |
| ConnectFour-random-cont-v0 | games | 0.0617 | 0.0686 | 0.0102 | 0.0027 | 0.8822 |
| ConnectFour-greedy-cont-v0 | games | -0.000397 | 0.0420 | -0.0227 | -0.0001965 | 0.3447 |
| ConnectFour-search-cont-v0 | games | -0.0001194 | 0.0001493 | -0.0007657 | -0.0002369 | 0.7063 |
| ConnectFour-league-cont-v0 | games | -0.0001653 | 0.0001916 | -0.0007915 | -0.0004083 | 0.6370 |
| Contextual-8-cont-v0 | decision | 0.9638 | 0.9942 | -0.0001254 | 0.9669 | 0.9694 |
| Contextual-16-cont-v0 | decision | 0.9992 | 1.0378 | -0.0003572 | 0.9997 | 0.9628 |
| Contextual-8-drift-cont-v0 | decision | 2.0943 | 2.1767 | -0.0004745 | 2.0897 | 0.9621 |
| Contextual-16-drift-cont-v0 | decision | 2.7611 | 2.8927 | 0.0001746 | 2.7402 | 0.9545 |
| KeyCorridor-1-cont-v0 | navigation | 0.0988 | 0.1115 | 0.0037 | 0.0911 | 0.8816 |
| KeyCorridor-3-cont-v0 | navigation | 0.0355 | 0.0459 | 0.000716 | 0.0174 | 0.7694 |
| CountRecall-8-cont-v0 | memory | 0.0595 | 0.1250 | 0.0312 | 0.0382 | 0.3015 |
| CountRecall-32-cont-v0 | memory | 0.0079 | 0.0312 | 0.0078 | 0.0078 | 0.0056 |
| Covariate-fixed-cont-v0 | prediction | 0.9608 | 1.0000 | 0.5000 | 0.9878 | 0.9215 |
| Covariate-shift-cont-v0 | prediction | 0.9456 | 1.0000 | 0.5002 | 0.9736 | 0.8912 |
| Craftax-Classic-cont-v0 | world | 0.0177 | 0.0295 | 0.0090 | 0.0020 | 0.4254 |
| DarkKeyToDoor-9-cont-v0 | memory | 0.0207 | 0.0400 | 0.0051 | 0.0175 | 0.4468 |
| DeepSea-8-cont-v0 | navigation | 0.1400 | 0.1422 | 0.0004979 | 0.0903 | 0.9845 |
| DeepSea-16-cont-v0 | navigation | 0.0640 | 0.0663 | -0.0003097 | -1.552e-06 | 0.9645 |
| DeepSea-32-cont-v0 | navigation | 0.0220 | 0.0321 | -0.0001562 | -8.467e-07 | 0.6881 |
| DeepSea-16-slip-cont-v0 | navigation | 0.0241 | 0.0306 | -0.0003107 | -3.419e-05 | 0.7893 |
| Eleven-drill-cont-v0 | games | 0 | 0.0029 | 5.25e-06 | 1.722e-05 | -0.0018 |
| Eleven-1v1-cont-v0 | games | -0.0002624 | 0.0009227 | -0.0002902 | -0.0002845 | 0.0229 |
| Eleven-3v3-cont-v0 | games | -0.0002223 | 0.0008021 | -0.0001798 | -0.0002222 | -0.0432 |
| Eleven-11v11-hard-cont-v0 | games | -7.566e-05 | 0.0003266 | -6.072e-05 | -4.688e-05 | -0.0386 |
| Eleven-11v11-league-cont-v0 | games | -8.684e-05 | 0.0003297 | -4.766e-05 | -3.125e-05 | -0.1039 |
| Dungeon-6-lit-cont-v0 | world | 0.0132 | 1.3615 | 0.0070 | 0.0064 | 0.0046 |
| Dungeon-6-dark-cont-v0 | world | 0.0120 | 1.3452 | 0.0072 | 0.0064 | 0.0036 |
| Dungeon-6-shuffle-cont-v0 | world | 0.0117 | 1.3420 | 0.0072 | 0.0067 | 0.0033 |
| Dungeon-9-shuffle-cont-v0 | world | 0.0112 | 1.8076 | 0.0072 | 0.0063 | 0.0022 |
| Forager-16-1-cont-v0 | world | 0.0228 | 0.0290 | -2.197e-05 | 0.0232 | 0.7862 |
| Forager-64-1-cont-v0 | world | 0.0226 | 0.0308 | -1.625e-06 | 0.0222 | 0.7322 |
| Forager-16-2-cont-v0 | world | 0.0249 | 0.0289 | -1.25e-06 | 0.0245 | 0.8617 |
| Forager-16-1-switch-cont-v0 | world | 0.0229 | 0.0292 | -2.853e-05 | 0.0234 | 0.7843 |
| FourRoomsHall-cont-v0 | navigation | 0.1244 | 0.1271 | 0.0027 | 0.1219 | 0.9782 |
| FourRoomsHall-moving-cont-v0 | navigation | 0.0148 | 0.1259 | 0.0027 | 0.0185 | 0.0985 |
| 2048-cont-v0 | puzzles | 9.3021 | 19.6427 | 7.7791 | 7.8209 | 0.1284 |
| FourRooms-cont-v0 | navigation | 0.0880 | 0.1410 | 0.0026 | 0.1011 | 0.6171 |
| FrostHollow-fixed-cont-v0 | prediction | 0.0233 | 0.0490 | 3.125e-08 | 0.0033 | 0.4748 |
| FrostHollow-random-cont-v0 | prediction | 0.0008007 | 0.0421 | 2.813e-07 | 0.0002347 | 0.0190 |
| FrostHollow-drift-cont-v0 | prediction | 0.0013 | 0.0420 | 5.312e-07 | 0.0019 | 0.0320 |
| Garnet-10-2-2-cont-v0 | decision | 0.7949 | 0.7995 | -0.0072 | 0.7267 | 0.9943 |
| Garnet-50-4-3-cont-v0 | decision | 1.1967 | 1.2188 | 0.0127 | 0.8878 | 0.9817 |
| Garnet-10-2-2-resample-cont-v0 | decision | 0.6397 | 0.7693 | 0.0052 | 0.2650 | 0.8304 |
| Garnet-50-4-3-resample-cont-v0 | decision | 0.7503 | 1.1617 | 0.0038 | 0.2868 | 0.6447 |
| Generals-2-12-cont-v0 | games | -7.134e-05 | 0.0005167 | -0.0002062 | -4.438e-05 | 0.1866 |
| Generals-2-23-cont-v0 | games | -1.569e-05 | 0.0003705 | -2e-05 | -1.325e-05 | 0.0110 |
| Generals-4-28-cont-v0 | games | -2.238e-05 | 0.0002602 | -2.922e-05 | -2.056e-05 | 0.0236 |
| Generals-8-32-cont-v0 | games | -4.681e-05 | 0.0001484 | -5.797e-05 | -3.553e-05 | 0.0541 |
| Generals-8-32-league-cont-v0 | games | -3.516e-05 | 0.0001504 | -5.5e-05 | -3.562e-05 | 0.0966 |
| Hanabi-2p-literal-cont-v0 | games | 0.0491 | 0.1043 | 0.0030 | 0.0407 | 0.4553 |
| Hanabi-2p-focus-cont-v0 | games | 0.0130 | 0.0972 | 0.0001631 | 0.0007001 | 0.1325 |
| Hanabi-4p-focus-cont-v0 | games | 0.0328 | 0.0549 | 0.0079 | 0.0308 | 0.5292 |
| Hanoi-4-cont-v0 | puzzles | 0.0625 | 0.0667 | 0.0006134 | 1.481e-05 | 0.9375 |
| Hanoi-8-cont-v0 | puzzles | 2e-06 | 0.0039 | 7.188e-07 | 0 | 0.0003268 |
| Hanoi-8-remap-cont-v0 | puzzles | 1.281e-06 | 0.0039 | 9.375e-07 | 0 | 8.769e-05 |
| HashedMDP-8-local-cont-v0 | decision | 0.9280 | 0.9549 | -0.0006408 | 0.6933 | 0.9718 |
| HashedMDP-16-local-cont-v0 | decision | 0.6569 | 1.8990 | -3.221e-05 | 0.0433 | 0.3459 |
| HashedMDP-8-global-cont-v0 | decision | 0.7438 | 0.7615 | 0.0014 | 0.5077 | 0.9767 |
| HashedMDP-16-global-cont-v0 | decision | 0.0285 | 0.7772 | -7.934e-05 | -0.0029 | 0.0367 |
| HiddenMode-slow-cont-v0 | decision | 0.9468 | 1.0000 | 0.5001 | 0.5178 | 0.8936 |
| HiddenMode-fast-cont-v0 | decision | 0.8670 | 1.0000 | 0.5001 | 0.5013 | 0.7340 |
| Homeostasis-2-cont-v0 | world | 0.0321 | 0.3001 | 0.0007908 | 0.0772 | 0.1046 |
| Homeostasis-2-hidden-cont-v0 | world | 0.0066 | 0.3001 | 0.0008601 | 0.0066 | 0.0191 |
| JellyBeanWorld-cont-v0 | world | 8.269e-05 | 0.0389 | 2e-06 | 6.544e-05 | 0.0021 |
| JellyBeanWorld-8-cont-v0 | world | 6.5e-05 | 0.0385 | -1.937e-06 | 5.972e-05 | 0.0017 |
| KeyDoor-8-cont-v0 | memory | 0.1245 | 0.1250 | 0.0625 | 0.1249 | 0.9922 |
| KeyDoor-64-cont-v0 | memory | 0.0155 | 0.0156 | 0.0078 | 0.0156 | 0.9838 |
| KeyDoor-512-cont-v0 | memory | 0.0016 | 0.0019 | 0.0009741 | 0.0018 | 0.6025 |
| LightCycles-random-cont-v0 | games | 0.0213 | 0.0358 | -0.0924 | 0.0215 | 0.8871 |
| LightCycles-space-cont-v0 | games | -0.0047 | 0.0220 | -0.0967 | -0.0034 | 0.7751 |
| LightCycles-minimax-cont-v0 | games | -0.0020 | 0.0013 | -0.0088 | -0.0020 | 0.6691 |
| LBF-8x8-2p-2f-cont-v0 | games | 0.0148 | 0.0460 | 0.0023 | 0.0177 | 0.2868 |
| LBF-8x8-2p-2f-coop-cont-v0 | games | 0.0112 | 0.0350 | 0.0017 | 0.0142 | 0.2842 |
| LBF-2s-8x8-2p-2f-coop-cont-v0 | games | 0.0071 | 0.0130 | 0.0009587 | 0.0056 | 0.5084 |
| LBF-10x10-3p-3f-pen-cont-v0 | games | 5.344e-06 | 0.0058 | -0.0002947 | 0.0001253 | 0.0494 |
| ProceduralMaze-5-cont-v0 | navigation | 0.0012 | 0.0731 | 0.0007433 | 7.281e-06 | 0.0058 |
| ProceduralMaze-15-cont-v0 | navigation | 4.094e-05 | 0.0101 | 1.153e-05 | 3.125e-08 | 0.0029 |
| POMaze-cont-v0 | navigation | 0.0582 | 0.1067 | 0.0015 | 0.0261 | 0.5381 |
| HighDimMaze-cont-v0 | navigation | 0.0521 | 0.1394 | 0.0020 | 0.0533 | 0.3644 |
| MicroRTS-8-random-cont-v0 | games | -7.534e-05 | 0.0002509 | -7.962e-05 | -7.819e-05 | 0.0130 |
| MicroRTS-8-workerrush-cont-v0 | games | -0.000336 | 5.9e-05 | -0.0003423 | -0.0003383 | 0.0157 |
| MicroRTS-16-lightrush-cont-v0 | games | -0.0001023 | 4.6e-05 | -0.0001068 | -0.0001031 | 0.0297 |
| MicroRTS-16-fog-cont-v0 | games | -3.713e-05 | 4.444e-05 | -4.072e-05 | -3.388e-05 | 0.0422 |
| MicroRTS-16-league-cont-v0 | games | -4.572e-05 | 5.866e-05 | -4.834e-05 | -4.381e-05 | 0.0245 |
| TMaze-4-1-cont-v0 | memory | 0.2474 | 0.2500 | 0.0385 | 0.1071 | 0.9878 |
| TMaze-16-1-cont-v0 | memory | 0.0597 | 0.0625 | 0.0021 | 0.0271 | 0.9534 |
| TMaze-32-1-cont-v0 | memory | 0.0250 | 0.0312 | 0.0005037 | 0.0132 | 0.7953 |
| TMaze-64-1-cont-v0 | memory | 0.0094 | 0.0156 | 0.0001242 | 0.0054 | 0.6015 |
| TMaze-16-2-cont-v0 | memory | 0.0546 | 0.0625 | 0.0010 | 0.0015 | 0.8707 |
| TMaze-64-2-cont-v0 | memory | 0.0054 | 0.0156 | 6.234e-05 | 0.0003328 | 0.3417 |
| MinAtar-Breakout-cont-v0 | control | 0.0858 | 0.0787 | 0.0387 | 0.0823 | 1.1767 |
| MinAtar-SpaceInvaders-cont-v0 | control | 0.1854 | 0.1904 | 0.0693 | 0.1370 | 0.9590 |
| MinAtar-Freeway-cont-v0 | control | 0.0121 | 0.0259 | 0.0001537 | 0.0101 | 0.4630 |
| MinAtar-Asterix-cont-v0 | control | 0.0156 | 0.0801 | 0.0075 | 0.0067 | 0.1117 |
| MinAtar-Seaquest-cont-v0 | control | 0.0105 | 0.0448 | 0.0033 | 0.0106 | 0.1729 |
| Minesweeper-9x9-10-cont-v0 | puzzles | -0.0002225 | 0.0181 | -0.0126 | -9.338e-05 | 0.4032 |
| Minesweeper-16x16-40-cont-v0 | puzzles | -0.0002644 | 0.0045 | -0.0157 | -0.0001414 | 0.7648 |
| Minesweeper-30x16-99-cont-v0 | puzzles | -0.0003187 | 0.0018 | -0.0196 | -0.000166 | 0.8994 |
| MountainCar-cont-v0 | control | 0.0059 | 0.0081 | 2.409e-05 | 0.0037 | 0.7323 |
| MountainCar-slip-cont-v0 | control | 0.0056 | 0.0069 | 2.256e-05 | 0.0040 | 0.8101 |
| MountainCar-position-cont-v0 | control | 0.0022 | 0.0081 | 2.203e-05 | 3.475e-05 | 0.2714 |
| Nexting-1-cont-v0 | prediction | 0.9891 | 1.0000 | 0.5000 | 0.9837 | 0.9782 |
| Nexting-10-cont-v0 | prediction | 0.9873 | 1.0000 | 0.5001 | 0.8936 | 0.9746 |
| Operant-16-cont-v0 | decision | 0.0617 | 0.0626 | -0.0156 | 0.0622 | 0.9883 |
| Operant-64-cont-v0 | decision | 0.0150 | 0.0156 | -0.0414 | 0.0154 | 0.9890 |
| OvercookedAI-cramped-cont-v0 | games | 0.4402 | 0.5330 | 0.3358 | 0.4564 | 0.5294 |
| OvercookedAI-asymmetric-cont-v0 | games | 0.4145 | 0.6889 | 0.3526 | 0.5363 | 0.1843 |
| OvercookedAI-ring-cont-v0 | games | 0.3110 | 0.5470 | 0.1234 | 0.3240 | 0.4429 |
| OvercookedAI-circuit-cont-v0 | games | 0.2319 | 0.4105 | 0.1765 | 0.2426 | 0.2369 |
| Parity-4-cont-v0 | memory | 0.5556 | 1.0000 | 0.5001 | 0.5000 | 0.1111 |
| Parity-64-cont-v0 | memory | 0.5000 | 1.0000 | 0.5000 | 0.5000 | 0.0001322 |
| Password-2-cont-v0 | memory | 0.4964 | 0.5000 | 0.0500 | 0.4982 | 0.9920 |
| Password-4-cont-v0 | memory | 0.2467 | 0.2500 | 0.0029 | 0.2346 | 0.9868 |
| Password-6-cont-v0 | memory | 0.1625 | 0.1667 | 0.0001823 | 0.0421 | 0.9753 |
| Patience-5-cont-v0 | memory | 0.9936 | 1.0000 | 0.1305 | 0.9973 | 0.9926 |
| Patience-50-cont-v0 | memory | 0.9630 | 1.0000 | 0.0500 | 0.5449 | 0.9611 |
| Patience-500-cont-v0 | memory | 0.0988 | 1.0000 | 0.0500 | 0.1609 | 0.0514 |
| Pendulum-cont-v0 | control | -0.0196 | -0.0001831 | -3.8629 | -0.1056 | 0.9950 |
| Pendulum-slip-cont-v0 | control | -0.0173 | -0.0046 | -3.9081 | -0.0149 | 0.9967 |
| Pendulum-position-cont-v0 | control | -0.0314 | -0.0001831 | -3.9180 | -2.6679 | 0.9920 |
| Permuted-fixed-cont-v0 | prediction | 0.9965 | 1.0000 | 0.2500 | 0.9966 | 0.9953 |
| Permuted-recode-cont-v0 | prediction | 0.9637 | 1.0000 | 0.2501 | 0.5111 | 0.9516 |
| HalfCheetah-cont-v0 | control | 3.9074 | 5.7417 | -0.3093 | 3.7371 | 0.6969 |
| HalfCheetah-friction-cont-v0 | control | 3.8606 | 4.5596 | -0.2746 | 3.8906 | 0.8554 |
| Reacher-cont-v0 | control | -0.1860 | -0.0891 | -0.8582 | -0.4429 | 0.8740 |
| InvertedDoublePendulum-cont-v0 | control | 8.4158 | 9.3600 | 7.5126 | 9.2650 | 0.4889 |
| Hopper-cont-v0 | control | 1.8385 | 1.9358 | 0.7867 | 2.7091 | 0.9154 |
| PocketCube-3-cont-v0 | puzzles | 0.3065 | 0.3333 | 0.0007718 | 0.1335 | 0.9192 |
| PocketCube-random-cont-v0 | puzzles | 1.25e-07 | 0.0937 | 2.5e-07 | 1.875e-07 | -1.333e-06 |
| KuhnPoker-random-cont-v0 | games | 0.4520 | 0.4229 | -0.0001467 | 0.4551 | 1.0688 |
| LeducPoker-cfr-cont-v0 | games | -0.0463 | 0.0001388 | -0.3435 | -0.0403 | 0.8648 |
| LeducPoker-fictitious-cont-v0 | games | -0.0137 | 0.6268 | -0.7056 | -0.0728 | 0.5193 |
| Pommerman-1v1-cont-v0 | games | -0.0019 | 0.0040 | -0.0203 | -0.0023 | 0.7542 |
| Pommerman-FFA-cont-v0 | games | -0.0012 | 0.0006683 | -0.0087 | -0.0011 | 0.8044 |
| Pommerman-Team-cont-v0 | games | -0.0005636 | 0.0008713 | -0.0006467 | -0.0006165 | 0.0547 |
| Pommerman-FFA-collapse-cont-v0 | games | -0.0012 | 0.0006825 | -0.0087 | -0.0010 | 0.8024 |
| Pommerman-FFA-league-cont-v0 | games | -0.0008128 | 0.0002792 | -0.0087 | -0.0006664 | 0.8779 |
| PuddleWorld-cont-v0 | control | 0.8575 | 3.7094 | -4.6242 | 2.3334 | 0.6578 |
| Quadrotor2D-hover-cont-v0 | control | -9.4426 | -0.1518 | -16.5871 | -2.8080 | 0.4347 |
| Quadrotor2D-gust-cont-v0 | control | -10.2982 | -0.1551 | -16.6657 | -4.7217 | 0.3857 |
| Recite-4-cont-v0 | memory | 0.2634 | 0.5000 | 0.1251 | 0.1250 | 0.3691 |
| Recite-16-cont-v0 | memory | 0.1552 | 0.5000 | 0.1250 | 0.1251 | 0.0806 |
| Regression-8-cont-v0 | prediction | 0.6392 | 1.0000 | 0.1998 | 0.7629 | 0.5491 |
| Regression-16-cont-v0 | prediction | 0.6682 | 1.0000 | 0.2001 | 0.7903 | 0.5851 |
| RelicFog-scout-cont-v0 | games | 1.153e-05 | 0.0004555 | 5.313e-06 | 7.438e-06 | 0.0138 |
| RelicFog-sapper-cont-v0 | games | 4.594e-06 | 0.0003669 | 1.75e-06 | 4.375e-06 | 0.0078 |
| RelicFog-league-cont-v0 | games | 7e-06 | 0.0003719 | 5.313e-06 | 7.5e-06 | 0.0046 |
| Repeat-4-cont-v0 | memory | 0.4103 | 1.0000 | 0.2500 | 0.2500 | 0.2138 |
| Repeat-32-cont-v0 | memory | 0.2573 | 1.0000 | 0.2501 | 0.2500 | 0.0096 |
| Reversi-6-greedy-cont-v0 | games | -5.294e-05 | 0.0128 | -0.0002002 | -3.594e-06 | 0.0113 |
| Reversi-8-swh-cont-v0 | games | -4.106e-05 | 0.0064 | -0.000228 | -2.187e-06 | 0.0281 |
| Reversi-8-alphabeta-cont-v0 | games | -3.634e-05 | 0.0005894 | -0.0001597 | -2.156e-06 | 0.1646 |
| Reversi-8-league-cont-v0 | games | -4.163e-05 | 0.0061 | -0.0001893 | -2.781e-06 | 0.0234 |
| Ring-2-cont-v0 | prediction | 0.9823 | 1.0000 | 0.5000 | 0.9677 | 0.9646 |
| Ring-8-cont-v0 | prediction | 0.9946 | 1.0000 | 0.5001 | 0.8741 | 0.9892 |
| RiverSwim-6-cont-v0 | navigation | 0.1415 | 0.2001 | 0.0020 | 0.0793 | 0.7041 |
| RiverSwim-24-cont-v0 | navigation | 0.0050 | 0.2000 | 0.0018 | 0.0306 | 0.0158 |
| RockPaperScissors-10-cont-v0 | decision | 0.8950 | 1.0000 | -0.0002243 | 0.6822 | 0.8950 |
| RockPaperScissors-100-cont-v0 | decision | 0.9538 | 1.0000 | -0.0001119 | 0.9583 | 0.9538 |
| RWARE-tiny-2ag-cont-v0 | games | 0.0008004 | 0.0293 | 0.0001361 | 0.0004253 | 0.0228 |
| RWARE-tiny-4ag-cont-v0 | games | 0.0020 | 0.0336 | 0.0002927 | 0.0018 | 0.0512 |
| RWARE-medium-4ag-hard-cont-v0 | games | 5.053e-05 | 0.0147 | 1.981e-05 | 3.331e-05 | 0.0021 |
| ScentPuck-cont-v0 | control | -0.9377 | 3.2895 | -1.1790 | -0.6331 | 0.0540 |
| ScentPuck-competing-cont-v0 | control | -0.9296 | 3.2435 | -1.2239 | -0.6034 | 0.0659 |
| SlimeVolley-evolved-cont-v0 | games | -0.0097 | 0.0036 | -0.0107 | -0.0078 | 0.0736 |
| SlimeVolley-position-cont-v0 | games | -0.0102 | 0.0036 | -0.0107 | -0.0111 | 0.0383 |
| SlimeVolley-league-cont-v0 | games | -0.0087 | 0.0036 | -0.0093 | -0.0076 | 0.0499 |
| Skirmish-5v5-cont-v0 | games | -0.0011 | 0.0015 | -0.0016 | -0.0010 | 0.1630 |
| Skirmish-5v5-random-cont-v0 | games | -0.0008291 | 0.0022 | -0.0015 | -0.0006155 | 0.1922 |
| Skirmish-10v11-cont-v0 | games | -0.0014 | 0.0014 | -0.0021 | -0.0014 | 0.1926 |
| Skirmish-20v23-cont-v0 | games | -0.0009194 | 0.0002582 | -0.0013 | -0.0008822 | 0.2299 |
| Skirmish-10v10-league-cont-v0 | games | -0.0003887 | 0.0014 | -0.0008613 | -0.0003731 | 0.2106 |
| Sokoban-cont-v0 | navigation | 0.0059 | 0.1483 | 0.0007705 | 0.0005507 | 0.0345 |
| Sokoban-7x7-2-cont-v0 | navigation | -0.0867 | 0.9864 | -0.0913 | -0.0971 | 0.0043 |
| Sokoban-10x10-4-cont-v0 | navigation | -0.0928 | 0.3363 | -0.0958 | -0.0978 | 0.0069 |
| SubsetParity-8-1-cont-v0 | prediction | 0.9977 | 1.0000 | 0.5000 | 0.9979 | 0.9954 |
| SubsetParity-16-1-cont-v0 | prediction | 0.9955 | 1.0000 | 0.4999 | 0.9970 | 0.9910 |
| SubsetParity-8-2-cont-v0 | prediction | 0.9867 | 1.0000 | 0.5001 | 0.7704 | 0.9733 |
| SubsetParity-16-2-cont-v0 | prediction | 0.9652 | 1.0000 | 0.5000 | 0.8065 | 0.9305 |
| IDBD-20-5-cont-v0 | prediction | -7.1240 | 0 | -90.3353 | -11.7919 | 0.9211 |
| SlowRegression-20-15-cont-v0 | prediction | -5.2330 | 0 | -195.7455 | -10.4741 | 0.9733 |
| RateTracking-cont-v0 | prediction | -5.3163 | -3.9964 | -13.3271 | -6.3814 | 0.8585 |
| Taxi-cont-v0 | navigation | 0.3495 | 0.5703 | -3.9530 | -1.2789 | 0.9512 |
| Tetris-NES-A0-cont-v0 | puzzles | 0.0100 | 13.1486 | 5.163e-05 | 8.547e-05 | 0.0007529 |
| Tetris-NES-A19-cont-v0 | puzzles | 0.0106 | 15.6099 | 0.0032 | 0.0021 | 0.000475 |
| Tiger-85-cont-v0 | decision | -0.0821 | 0.1083 | -3.0341 | -0.3821 | 0.9394 |
| Tiger-60-cont-v0 | decision | -0.1119 | -0.0813 | -3.0325 | -1.7442 | 0.9896 |
| Tracking-99-cont-v0 | control | -0.2793 | -0.0202 | -3.9971 | -0.4856 | 0.9349 |
| Tracking-999-cont-v0 | control | -0.1860 | -0.0024 | -3.9986 | -1.2711 | 0.9541 |
| Umbrella-4-cont-v0 | memory | 0.2430 | 0.2499 | 1.281e-05 | 0.2486 | 0.9724 |
| Umbrella-16-cont-v0 | memory | 0.0548 | 0.0627 | 0.0001637 | 0.0557 | 0.8741 |
| Umbrella-64-cont-v0 | memory | 0.0008454 | 0.0158 | 0.0002076 | -0.0044 | 0.0408 |
| Umbrella-4-noise-cont-v0 | memory | 0.2338 | 0.2499 | -0.0001922 | 0.2478 | 0.9359 |
| Umbrella-16-noise-cont-v0 | memory | 0.0080 | 0.0625 | -2.619e-05 | 0.0518 | 0.1282 |
| Umbrella-64-noise-cont-v0 | memory | 0.0007125 | 0.0156 | -9.606e-05 | -0.0048 | 0.0516 |
| WalkBet-cont-v0 | prediction | 0.9946 | 1.0000 | 0.4999 | 0.9869 | 0.9892 |
| WalkBet-drift-cont-v0 | prediction | 0.9794 | 1.0000 | 0.5000 | 0.8976 | 0.9588 |

</details>
