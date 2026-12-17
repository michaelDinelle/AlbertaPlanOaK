# OaK (Options and Knowledge)

Dear Agent Swarms. Please use this repo for the hill climbing of continual learning :)

<p align="center">
  <img src="butterfly.webp" alt="Eight OaK environments playing inside a pink butterfly" width="700" height="501">
</p>

https://github.com/user-attachments/assets/be0a8235-20f3-441b-8bb0-f451a4378691

[The Alberta Plan for AI Research](https://arxiv.org/abs/2208.11173) — Richard S. Sutton, Michael Bowling, and Patrick M. Pilarski.

<img src="fc-stomp.png" alt="FC-STOMP cycle of discovery: state features define subtasks, learned options define models, and planning and feature use close the feedback loop." width="700">

Cycle of discovery from Richard S. Sutton's [Alberta Plan slides, slide 11](http://incompleteideas.net/Talks/AlbertaPlan.pdf#page=11).

Recorded on a binned M4 Max.

<details>
<summary>For Agents</summary>

### OaK evolution

Normalized score `(agent - random) / (oracle - random)` across all 245 environments (32 seeds x 1M steps, final 100k aligned to recording windows, current best `676a73a`). Categories: `control` (n=34), `navigation` (n=25), `memory` (n=33), `decision` (n=30), `prediction` (n=26), `world` (n=13), `games` (n=71), `puzzles` (n=13).

| Date | Model | Steps/s | Overall | Control | Navigation | Memory | Decision | Prediction | World | Games | Puzzles |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Apr 8, 2026 | Meta · Muse Spark | 650 | -0.0071 | 0.0011 | -0.0310 | 0.0087 | -0.3250 | 0.0903 | -0.0375 | 0.0736 | 0.1053 |
| Apr 14, 2026 | GPT-5.4 | 1,017 | -0.0579 | -0.2800 | 0.0706 | -0.0711 | -0.3675 | 0.0215 | -0.0460 | 0.0790 | 0.1051 |
| Apr 19, 2026 | Opus 4.7 · Cursor | 1,615 | -0.0275 | -0.0612 | 0.0109 | -0.0325 | -0.2630 | -0.0309 | 0.0281 | 0.0490 | 0.0768 |
| Apr 26, 2026 | Codex · GPT-5.5 | 3,772 | -0.0168 | -0.1451 | 0.0710 | 0.0013 | -0.1728 | -0.0288 | -0.0370 | 0.0569 | 0.1051 |
| Jul 5, 2026 | Claude Fable 5 | 470,000 | 0.0440 | -0.1875 | 0.0320 | -0.0201 | 0.0710 | 0.2322 | -0.0404 | 0.1126 | 0.1060 |
| Sep 14, 2026 | Claude Opus 5 | 917,000 | 0.3585 | 0.3588 | 0.3074 | 0.4835 | 0.7305 | 0.4795 | 0.1845 | 0.1824 | 0.1740 |
| Sep 23, 2026 | Claude Opus 5.5 | 4,464,909 | 0.3618 | 0.4377 | 0.2395 | 0.4731 | 0.7394 | 0.4702 | 0.1807 | 0.1857 | 0.1700 |
| Sep 26, 2026 | Claude Opus 5.5 | 6,324,857 | 0.5252 | 0.6483 | 0.4920 | 0.5750 | 0.8818 | 0.8245 | 0.2958 | 0.2628 | 0.3817 |
| Nov 19, 2026 | Gemini Neon | 7,205,505 | 0.5393 | 0.6465 | 0.5910 | 0.5701 | 0.8886 | 0.8491 | 0.2975 | 0.2670 | 0.3841 |
| Nov 20, 2026 | Gemini Neon | 8,636,290 | 0.5463 | 0.6572 | 0.6179 | 0.6000 | 0.8862 | 0.8514 | 0.2980 | 0.2632 | 0.3817 |
| Nov 20, 2026 | Gemini Neon | 9,325,948 | 0.5524 | 0.6730 | 0.6191 | 0.6071 | 0.8875 | 0.8487 | 0.3025 | 0.2724 | 0.3831 |
| Nov 20, 2026 | Gemini Neon | 11,725,835 | 0.5553 | 0.6928 | 0.6191 | 0.6071 | 0.8875 | 0.8489 | 0.3025 | 0.2731 | 0.3831 |
| Nov 21, 2026 | Gemini Neon | 12,197,513 | 0.5560 | 0.6928 | 0.6244 | 0.6052 | 0.8877 | 0.8519 | 0.3025 | 0.2731 | 0.3831 |
| Dec 11, 2026 | Codex · GPT 6.3 Astra | 12,828,237 | 0.5560 | 0.6928 | 0.6244 | 0.6052 | 0.8877 | 0.8519 | 0.3025 | 0.2731 | 0.3831 |
| Dec 12, 2026 | Claude Fable 5.2 | 14,271,687 | 0.5560 | 0.6928 | 0.6244 | 0.6052 | 0.8877 | 0.8519 | 0.3025 | 0.2731 | 0.3831 |
| Dec 13, 2026 | Claude Opus 5.5 | 16,812,978 | 0.5830 | 0.6814 | 0.6540 | 0.7836 | 0.9018 | 0.8537 | 0.3002 | 0.2721 | 0.3828 |
| Dec 13, 2026 | Gemini Neon | 18,990,581 | 0.5845 | 0.6778 | 0.6644 | 0.7898 | 0.8963 | 0.8587 | 0.3048 | 0.2731 | 0.3783 |
| Current best | Gemini Neon | 33,036,684 | 0.5876 | 0.6818 | 0.6873 | 0.7846 | 0.8968 | 0.8596 | 0.3065 | 0.2735 | 0.3882 |
| Baseline | PPO | 4,014,458 | 0.4417 | 0.6329 | 0.2835 | 0.4162 | 0.6772 | 0.7311 | 0.2447 | 0.2831 | 0.2514 |
| Baseline | Oracle | 69,938,847 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Baseline | Random | 253,157,592 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Best recording (`676a73a`)

| Environment | Category | OaK | Oracle | Random | PPO | Score |
|---|---|---:|---:|---:|---:|---:|
| AccessControl-cont-v0 | decision | 2.7381 | 2.7480 | 1.6985 | 2.7397 | 0.9906 |
| AccessControl-drift-cont-v0 | decision | 1.6780 | 1.7138 | 0.9604 | 1.5938 | 0.9525 |
| Acrobot-cont-v0 | control | 0.0093 | 0.0110 | 0.0003926 | 0.0091 | 0.8388 |
| Acrobot-slip-cont-v0 | control | 0.0078 | 0.0076 | 0.0003889 | 0.0084 | 1.0178 |
| Acrobot-position-cont-v0 | control | 0.0066 | 0.0110 | 0.0003892 | 0.0009187 | 0.5859 |
| SymbolicAlchemy-fixed-cont-v0 | puzzles | 0.4802 | 0.9919 | 0.0311 | 0.4521 | 0.4674 |
| SymbolicAlchemy-rotation-cont-v0 | puzzles | 0.2882 | 0.8997 | 0.0314 | 0.2834 | 0.2957 |
| AliasedRing-8-cont-v0 | memory | 0.1527 | 0.1861 | -0.0056 | 0.0160 | 0.8256 |
| AliasedRing-32-cont-v0 | memory | 0.0404 | 0.0573 | -0.0386 | -2.198e-06 | 0.8246 |
| AliasedRing-128-cont-v0 | memory | 0.0077 | 0.0153 | -0.0471 | -6.533e-06 | 0.8790 |
| Ancients-1v1-cont-v0 | games | -0.0001542 | 7.803e-05 | -0.000153 | -0.0001533 | -0.0054 |
| Ancients-1v1-fog-cont-v0 | games | -0.0001322 | 5.295e-05 | -0.000135 | -0.0001328 | 0.0148 |
| Ancients-3v3-cont-v0 | games | -2.632e-05 | 1.115e-05 | -2.415e-05 | -2.539e-05 | -0.0614 |
| Ancients-5v5-cont-v0 | games | -1.146e-05 | 1.3e-05 | -9.289e-06 | -5.883e-06 | -0.0972 |
| Ancients-5v5-league-cont-v0 | games | -1.517e-05 | 5.573e-06 | -1.362e-05 | -1.208e-05 | -0.0806 |
| Backgammon-random-cont-v0 | games | 4.211e-05 | 0.0011 | 5.573e-05 | 1.889e-05 | -0.0128 |
| Backgammon-pubeval-cont-v0 | games | -2.91e-05 | 0.0002263 | -0.0009221 | -1.858e-06 | 0.7776 |
| Backgammon-league-cont-v0 | games | -2.415e-05 | 0.0002341 | -0.000936 | -2.787e-06 | 0.7793 |
| Arm2-reach-cont-v0 | control | 0.0009406 | 0.0722 | 7.732e-07 | 0.000626 | 0.0130 |
| Arm2-payload-cont-v0 | control | 0.0008722 | 0.0576 | -1.959e-07 | 0.0007045 | 0.0151 |
| Bandit-3-cont-v0 | decision | 0.8299 | 0.8300 | -0.0862 | 0.8298 | 0.9999 |
| Bandit-6-cont-v0 | decision | 1.1809 | 1.1810 | -0.0162 | 1.1802 | 0.9999 |
| Bandit-3-drift-cont-v0 | decision | 1.0050 | 1.0084 | -0.0575 | 0.9926 | 0.9968 |
| Bandit-6-drift-cont-v0 | decision | 1.9341 | 1.9576 | 0.1414 | 1.8299 | 0.9871 |
| BlockingMaze-cont-v0 | navigation | 0.0606 | 0.0628 | 0.0015 | 0.0009211 | 0.9627 |
| ShortcutMaze-cont-v0 | navigation | 0.0688 | 0.0997 | 0.0029 | 0.0636 | 0.6810 |
| Calibration-30-cont-v0 | decision | -0.0007108 | -2.983e-05 | -0.0419 | -2.052e-05 | 0.9837 |
| Calibration-80-cont-v0 | decision | -0.0024 | -4.131e-05 | -0.0920 | -0.0112 | 0.9741 |
| CartPoleSwingUp-cont-v0 | control | -0.2425 | 1.0000 | -0.8162 | -0.6067 | 0.3159 |
| CartPoleSwingUp-slip-cont-v0 | control | -0.2711 | 0.9998 | -0.8160 | -0.6692 | 0.3001 |
| Catch-5x10-cont-v0 | control | 0.1111 | 0.1111 | -0.0666 | 0.1109 | 1.0000 |
| Catch-10x20-cont-v0 | control | 0.0526 | 0.0526 | -0.0422 | 0.0519 | 1.0000 |
| Catch-noise-cont-v0 | control | 0.1112 | 0.1113 | -0.0666 | 0.1103 | 0.9998 |
| Catch-scale-cont-v0 | control | 11.1119 | 11.1119 | -6.6718 | 11.0942 | 1.0000 |
| Cellular-cont-v0 | prediction | 0.9999 | 1.0000 | 0.5851 | 0.9997 | 0.9998 |
| Chess-kqk-cont-v0 | games | 0 | 0.0213 | 0 | 0 | 0 |
| Chess-krk-cont-v0 | games | 0 | 0.0146 | 3.096e-07 | 0 | -2.121e-05 |
| Chess-random-cont-v0 | games | -9.289e-07 | 0.0044 | -9.289e-07 | 0 | 0 |
| Chess-alphabeta-cont-v0 | games | -9.908e-06 | 2.044e-05 | -1.362e-05 | -3.096e-07 | 0.1091 |
| Chain-cont-v0 | navigation | 0.0667 | 0.0667 | 0.0042 | 0.0667 | 1.0001 |
| DelayedChain-cont-v0 | navigation | 0.0323 | 0.0323 | 0.0010 | 0.0312 | 0.9998 |
| CliffWalk-cont-v0 | navigation | 6.7690 | 6.7695 | -10.1181 | -22.1345 | 1.0000 |
| CliffWalk-slip-cont-v0 | navigation | 4.6178 | 4.0655 | -10.1842 | -25.1221 | 1.0388 |
| CoinSwap-slow-cont-v0 | decision | 0.8955 | 0.9001 | 0.5000 | 0.5930 | 0.9886 |
| CoinSwap-fast-cont-v0 | decision | 0.7608 | 0.9000 | 0.5002 | 0.5015 | 0.6517 |
| TraceConditioning-10-cont-v0 | prediction | 0.0275 | 0.0334 | -0.0075 | -0.0002153 | 0.8569 |
| TraceConditioning-100-cont-v0 | prediction | -4.335e-07 | 0.0033 | -0.0232 | -0.0002686 | 0.8743 |
| TracePatterning-cont-v0 | prediction | 0.0028 | 0.0067 | -0.0215 | -0.0009357 | 0.8649 |
| ConnectFour-random-cont-v0 | games | 0.0760 | 0.0686 | 0.0102 | 0.0009314 | 1.1269 |
| ConnectFour-greedy-cont-v0 | games | -1.889e-05 | 0.0419 | -0.0226 | -2.849e-05 | 0.3501 |
| ConnectFour-search-cont-v0 | games | -1.239e-05 | 0.0001477 | -0.0007626 | -7.245e-05 | 0.8241 |
| ConnectFour-league-cont-v0 | games | -1.486e-05 | 0.0001932 | -0.0008016 | -0.0001601 | 0.7908 |
| Contextual-8-cont-v0 | decision | 0.9846 | 0.9947 | -0.0003318 | 0.9823 | 0.9898 |
| Contextual-16-cont-v0 | decision | 1.0249 | 1.0374 | -0.0007356 | 1.0194 | 0.9880 |
| Contextual-8-drift-cont-v0 | decision | 2.9032 | 2.9611 | -0.0011 | 2.8811 | 0.9805 |
| Contextual-16-drift-cont-v0 | decision | 3.9681 | 4.0621 | -0.0006166 | 3.9234 | 0.9769 |
| KeyCorridor-1-cont-v0 | navigation | 0.1092 | 0.1116 | 0.0037 | 0.0876 | 0.9777 |
| KeyCorridor-3-cont-v0 | navigation | 0.0437 | 0.0459 | 0.0007001 | 0.0236 | 0.9514 |
| CountRecall-8-cont-v0 | memory | 0.0630 | 0.1250 | 0.0313 | 0.0384 | 0.3386 |
| CountRecall-32-cont-v0 | memory | 0.0080 | 0.0312 | 0.0078 | 0.0078 | 0.0076 |
| Covariate-fixed-cont-v0 | prediction | 0.9799 | 1.0000 | 0.5002 | 0.9948 | 0.9598 |
| Covariate-shift-cont-v0 | prediction | 0.9619 | 1.0000 | 0.5004 | 0.9955 | 0.9238 |
| Craftax-Classic-cont-v0 | world | 0.0192 | 0.0290 | 0.0089 | 0.0015 | 0.5107 |
| DarkKeyToDoor-9-cont-v0 | memory | 0.0180 | 0.0400 | 0.0051 | 0.0197 | 0.3677 |
| DeepSea-8-cont-v0 | navigation | 0.1422 | 0.1422 | 0.0004853 | 0.0951 | 1.0000 |
| DeepSea-16-cont-v0 | navigation | 0.0663 | 0.0663 | -0.0003098 | -1.964e-07 | 1.0000 |
| DeepSea-32-cont-v0 | navigation | 0.0321 | 0.0321 | -0.0001561 | -1.099e-07 | 1.0000 |
| DeepSea-16-slip-cont-v0 | navigation | 0.0296 | 0.0306 | -0.0003114 | -3.302e-05 | 0.9682 |
| Eleven-drill-cont-v0 | games | 0 | 0.0029 | 3.716e-06 | 2.632e-05 | -0.0013 |
| Eleven-1v1-cont-v0 | games | -0.0002489 | 0.0009245 | -0.0003006 | -0.0002867 | 0.0422 |
| Eleven-3v3-cont-v0 | games | -0.0001904 | 0.0007995 | -0.0001824 | -0.0002378 | -0.0082 |
| Eleven-11v11-hard-cont-v0 | games | -4.675e-05 | 0.0003421 | -5.821e-05 | -4.087e-05 | 0.0286 |
| Eleven-11v11-league-cont-v0 | games | -7.462e-05 | 0.0003409 | -4.737e-05 | -2.88e-05 | -0.0702 |
| Dungeon-6-lit-cont-v0 | world | 0.0153 | 1.3378 | 0.0068 | 0.0041 | 0.0064 |
| Dungeon-6-dark-cont-v0 | world | 0.0159 | 1.3570 | 0.0072 | 0.0039 | 0.0064 |
| Dungeon-6-shuffle-cont-v0 | world | 0.0156 | 1.3311 | 0.0073 | 0.0045 | 0.0063 |
| Dungeon-9-shuffle-cont-v0 | world | 0.0145 | 1.7835 | 0.0070 | 0.0044 | 0.0042 |
| Forager-16-1-cont-v0 | world | 0.0238 | 0.0291 | 1.951e-05 | 0.0237 | 0.8173 |
| Forager-64-1-cont-v0 | world | 0.0232 | 0.0306 | 2.013e-05 | 0.0225 | 0.7555 |
| Forager-16-2-cont-v0 | world | 0.0260 | 0.0289 | -8.05e-06 | 0.0253 | 0.8994 |
| Forager-16-1-switch-cont-v0 | world | 0.0237 | 0.0292 | -0.0002124 | 0.0240 | 0.8107 |
| FourRoomsHall-cont-v0 | navigation | 0.1269 | 0.1270 | 0.0027 | 0.1243 | 0.9999 |
| FourRoomsHall-moving-cont-v0 | navigation | 0.0170 | 0.1266 | 0.0027 | 0.0159 | 0.1153 |
| 2048-cont-v0 | puzzles | 10.0208 | 19.6680 | 7.7888 | 7.2635 | 0.1879 |
| FourRooms-cont-v0 | navigation | 0.1222 | 0.1409 | 0.0027 | 0.1300 | 0.8650 |
| FrostHollow-fixed-cont-v0 | prediction | 0.0335 | 0.0490 | 3.096e-07 | 0.0064 | 0.6837 |
| FrostHollow-random-cont-v0 | prediction | 0.0021 | 0.0421 | 0 | 0.0005143 | 0.0495 |
| FrostHollow-drift-cont-v0 | prediction | 0.0016 | 0.0420 | 1.239e-06 | 0.0037 | 0.0378 |
| Garnet-10-2-2-cont-v0 | decision | 0.7976 | 0.7995 | -0.0068 | 0.7296 | 0.9977 |
| Garnet-50-4-3-cont-v0 | decision | 1.2086 | 1.2191 | 0.0132 | 0.9199 | 0.9913 |
| Garnet-10-2-2-resample-cont-v0 | decision | 0.6053 | 0.7167 | 0.0291 | 0.1733 | 0.8379 |
| Garnet-50-4-3-resample-cont-v0 | decision | 0.7274 | 1.1752 | 0.0099 | 0.2068 | 0.6157 |
| Generals-2-12-cont-v0 | games | -4.49e-05 | 0.0004855 | -0.0001948 | -1.641e-05 | 0.2203 |
| Generals-2-23-cont-v0 | games | -7.431e-06 | 0.0003697 | -1.889e-05 | -9.908e-06 | 0.0295 |
| Generals-4-28-cont-v0 | games | -2.57e-05 | 0.0002604 | -2.136e-05 | -1.672e-05 | -0.0154 |
| Generals-8-32-cont-v0 | games | -2.88e-05 | 0.0001471 | -4.087e-05 | -1.889e-05 | 0.0643 |
| Generals-8-32-league-cont-v0 | games | -3.096e-05 | 0.0001502 | -4.49e-05 | -2.105e-05 | 0.0714 |
| Hanabi-2p-literal-cont-v0 | games | 0.0555 | 0.1041 | 0.0030 | 0.0479 | 0.5193 |
| Hanabi-2p-focus-cont-v0 | games | 0.0180 | 0.0973 | 0.000144 | 1.92e-05 | 0.1838 |
| Hanabi-4p-focus-cont-v0 | games | 0.0364 | 0.0549 | 0.0079 | 0.0300 | 0.6077 |
| Hanoi-4-cont-v0 | puzzles | 0.0667 | 0.0667 | 0.0006087 | 3.096e-07 | 1.0001 |
| Hanoi-8-cont-v0 | puzzles | 1.239e-06 | 0.0039 | 9.289e-07 | 0 | 7.893e-05 |
| Hanoi-8-remap-cont-v0 | puzzles | 6.193e-07 | 0.0039 | 1.548e-06 | 0 | -0.0002368 |
| HashedMDP-8-local-cont-v0 | decision | 0.9263 | 0.9549 | -0.0006109 | 0.7405 | 0.9701 |
| HashedMDP-16-local-cont-v0 | decision | 0.6186 | 1.8991 | -4.737e-05 | 0.1416 | 0.3258 |
| HashedMDP-8-global-cont-v0 | decision | 0.7572 | 0.7615 | 0.0016 | 0.5277 | 0.9944 |
| HashedMDP-16-global-cont-v0 | decision | 0.0475 | 0.7772 | 3.3e-05 | -0.0109 | 0.0610 |
| HiddenMode-slow-cont-v0 | decision | 0.9738 | 1.0000 | 0.5006 | 0.5162 | 0.9475 |
| HiddenMode-fast-cont-v0 | decision | 0.8903 | 1.0000 | 0.4999 | 0.5045 | 0.7807 |
| Homeostasis-2-cont-v0 | world | 0.0417 | 0.3000 | 0.0002062 | 0.0697 | 0.1385 |
| Homeostasis-2-hidden-cont-v0 | world | 0.0092 | 0.3000 | 7.617e-05 | 0.0234 | 0.0304 |
| JellyBeanWorld-cont-v0 | world | -2.105e-05 | 0.0386 | 1.92e-05 | -1.61e-05 | -0.0010 |
| JellyBeanWorld-8-cont-v0 | world | -1.269e-05 | 0.0383 | 7.431e-06 | 5.728e-05 | -0.0005256 |
| KeyDoor-8-cont-v0 | memory | 0.1250 | 0.1250 | 0.0624 | 0.1250 | 0.9999 |
| KeyDoor-64-cont-v0 | memory | 0.0156 | 0.0156 | 0.0079 | 0.0156 | 0.9995 |
| KeyDoor-512-cont-v0 | memory | 0.0017 | 0.0019 | 0.0009639 | 0.0018 | 0.7785 |
| LightCycles-random-cont-v0 | games | 0.0230 | 0.0358 | -0.0925 | 0.0232 | 0.9000 |
| LightCycles-space-cont-v0 | games | -0.0019 | 0.0221 | -0.0967 | -0.0009704 | 0.7981 |
| LightCycles-minimax-cont-v0 | games | -0.0015 | 0.0013 | -0.0087 | -0.0016 | 0.7184 |
| LBF-8x8-2p-2f-cont-v0 | games | 0.0203 | 0.0460 | 0.0023 | 0.0188 | 0.4122 |
| LBF-8x8-2p-2f-coop-cont-v0 | games | 0.0185 | 0.0350 | 0.0017 | 0.0174 | 0.5053 |
| LBF-2s-8x8-2p-2f-coop-cont-v0 | games | 0.0080 | 0.0129 | 0.0009473 | 0.0063 | 0.5876 |
| LBF-10x10-3p-3f-pen-cont-v0 | games | 4.762e-05 | 0.0058 | -0.0002949 | 0.0002257 | 0.0565 |
| ProceduralMaze-5-cont-v0 | navigation | 0.0015 | 0.0731 | 0.0007815 | 3.096e-07 | 0.0102 |
| ProceduralMaze-15-cont-v0 | navigation | 1.889e-05 | 0.0102 | 9.598e-06 | 0 | 0.0009109 |
| POMaze-cont-v0 | navigation | 0.0994 | 0.1066 | 0.0016 | 0.0336 | 0.9312 |
| HighDimMaze-cont-v0 | navigation | 0.0737 | 0.1393 | 0.0021 | 0.0795 | 0.5218 |
| MicroRTS-8-random-cont-v0 | games | -7.957e-05 | 0.0002517 | -8.577e-05 | -7.617e-05 | 0.0183 |
| MicroRTS-8-workerrush-cont-v0 | games | -0.0003409 | 5.945e-05 | -0.000344 | -0.0003387 | 0.0077 |
| MicroRTS-16-lightrush-cont-v0 | games | -0.0001019 | 4.954e-05 | -0.0001074 | -0.0001012 | 0.0355 |
| MicroRTS-16-fog-cont-v0 | games | -3.561e-05 | 4.459e-05 | -4.118e-05 | -3.375e-05 | 0.0650 |
| MicroRTS-16-league-cont-v0 | games | -4.861e-05 | 5.852e-05 | -4.954e-05 | -4.025e-05 | 0.0086 |
| TMaze-4-1-cont-v0 | memory | 0.2500 | 0.2500 | 0.0386 | 0.1120 | 0.9999 |
| TMaze-16-1-cont-v0 | memory | 0.0620 | 0.0625 | 0.0021 | 0.0282 | 0.9919 |
| TMaze-32-1-cont-v0 | memory | 0.0292 | 0.0312 | 0.0005106 | 0.0142 | 0.9344 |
| TMaze-64-1-cont-v0 | memory | 0.0151 | 0.0156 | 0.0001186 | 0.0063 | 0.9676 |
| TMaze-16-2-cont-v0 | memory | 0.0600 | 0.0625 | 0.0010 | 0.0015 | 0.9597 |
| TMaze-64-2-cont-v0 | memory | 0.0122 | 0.0156 | 5.976e-05 | 0.000322 | 0.7817 |
| MinAtar-Breakout-cont-v0 | control | 0.0875 | 0.0784 | 0.0388 | 0.0847 | 1.2298 |
| MinAtar-SpaceInvaders-cont-v0 | control | 0.1932 | 0.1904 | 0.0691 | 0.1393 | 1.0236 |
| MinAtar-Freeway-cont-v0 | control | 0.0155 | 0.0259 | 0.0001455 | 0.0106 | 0.5982 |
| MinAtar-Asterix-cont-v0 | control | 0.0179 | 0.0799 | 0.0076 | 0.0069 | 0.1426 |
| MinAtar-Seaquest-cont-v0 | control | 0.0135 | 0.0445 | 0.0033 | 0.0127 | 0.2473 |
| Minesweeper-9x9-10-cont-v0 | puzzles | -1.177e-05 | 0.0181 | -0.0126 | 0 | 0.4102 |
| Minesweeper-16x16-40-cont-v0 | puzzles | -1.084e-05 | 0.0045 | -0.0157 | -4.644e-06 | 0.7770 |
| Minesweeper-30x16-99-cont-v0 | puzzles | -1.022e-05 | 0.0018 | -0.0196 | -7.431e-06 | 0.9137 |
| MountainCar-cont-v0 | control | 0.0066 | 0.0081 | 2.415e-05 | 0.0047 | 0.8131 |
| MountainCar-slip-cont-v0 | control | 0.0067 | 0.0069 | 1.982e-05 | 0.0046 | 0.9715 |
| MountainCar-position-cont-v0 | control | 0.0030 | 0.0081 | 2.446e-05 | 1.92e-05 | 0.3724 |
| Nexting-1-cont-v0 | prediction | 0.9902 | 1.0000 | 0.5002 | 0.9861 | 0.9804 |
| Nexting-10-cont-v0 | prediction | 0.9885 | 1.0000 | 0.4999 | 0.8955 | 0.9770 |
| Operant-16-cont-v0 | decision | 0.0623 | 0.0624 | -0.0157 | 0.0623 | 0.9990 |
| Operant-64-cont-v0 | decision | 0.0155 | 0.0155 | -0.0415 | 0.0155 | 0.9996 |
| OvercookedAI-cramped-cont-v0 | games | 0.4419 | 0.5336 | 0.3370 | 0.4769 | 0.5336 |
| OvercookedAI-asymmetric-cont-v0 | games | 0.4477 | 0.6884 | 0.3525 | 0.6894 | 0.2834 |
| OvercookedAI-ring-cont-v0 | games | 0.3178 | 0.5478 | 0.1236 | 0.3597 | 0.4578 |
| OvercookedAI-circuit-cont-v0 | games | 0.2365 | 0.4107 | 0.1764 | 0.2448 | 0.2569 |
| Parity-4-cont-v0 | memory | 1.0000 | 1.0000 | 0.5002 | 0.5000 | 1.0000 |
| Parity-64-cont-v0 | memory | 1.0000 | 1.0000 | 0.5003 | 0.5003 | 1.0000 |
| Password-2-cont-v0 | memory | 0.5000 | 0.5000 | 0.0499 | 0.4999 | 0.9999 |
| Password-4-cont-v0 | memory | 0.2500 | 0.2500 | 0.0030 | 0.2493 | 1.0000 |
| Password-6-cont-v0 | memory | 0.1667 | 0.1667 | 0.0001858 | 0.0674 | 1.0000 |
| Patience-5-cont-v0 | memory | 1.0000 | 1.0000 | 0.1306 | 0.9980 | 1.0000 |
| Patience-50-cont-v0 | memory | 0.9999 | 1.0002 | 0.0500 | 0.7982 | 0.9997 |
| Patience-500-cont-v0 | memory | 0.1279 | 1.0007 | 0.0500 | 0.2407 | 0.0819 |
| Pendulum-cont-v0 | control | -0.0450 | 0 | -3.8890 | -0.5678 | 0.9884 |
| Pendulum-slip-cont-v0 | control | -0.0072 | -0.0044 | -3.8906 | -0.0019 | 0.9993 |
| Pendulum-position-cont-v0 | control | -0.0103 | 0 | -3.9155 | -2.7175 | 0.9974 |
| Permuted-fixed-cont-v0 | prediction | 1.0000 | 1.0000 | 0.2500 | 0.9998 | 1.0000 |
| Permuted-recode-cont-v0 | prediction | 0.9902 | 1.0000 | 0.2499 | 0.4462 | 0.9870 |
| HalfCheetah-cont-v0 | control | 4.6522 | 5.7438 | -0.3103 | 4.6826 | 0.8197 |
| HalfCheetah-friction-cont-v0 | control | 4.2458 | 4.1504 | -0.2726 | 4.1929 | 1.0216 |
| Reacher-cont-v0 | control | -0.1875 | -0.0889 | -0.8574 | -0.3129 | 0.8717 |
| InvertedDoublePendulum-cont-v0 | control | 8.6325 | 9.3600 | 7.5127 | 9.2823 | 0.6062 |
| Hopper-cont-v0 | control | 1.7684 | 1.9359 | 0.7865 | 2.8700 | 0.8543 |
| PocketCube-3-cont-v0 | puzzles | 0.3312 | 0.3333 | 0.0007654 | 0.1645 | 0.9937 |
| PocketCube-random-cont-v0 | puzzles | 6.193e-07 | 0.0937 | 3.096e-07 | 0 | 3.303e-06 |
| KuhnPoker-random-cont-v0 | games | 0.4572 | 0.4217 | -0.0014 | 0.4588 | 1.0840 |
| LeducPoker-cfr-cont-v0 | games | -0.0192 | -0.0032 | -0.3451 | -0.0295 | 0.9532 |
| LeducPoker-fictitious-cont-v0 | games | -0.0614 | 0.5672 | -0.7174 | -0.1677 | 0.5106 |
| Pommerman-1v1-cont-v0 | games | -0.0004666 | 0.0040 | -0.0203 | -0.0012 | 0.8157 |
| Pommerman-FFA-cont-v0 | games | -0.0007295 | 0.0006635 | -0.0087 | -0.0007611 | 0.8516 |
| Pommerman-Team-cont-v0 | games | -0.0004836 | 0.0008679 | -0.0006474 | -0.0005858 | 0.1081 |
| Pommerman-FFA-collapse-cont-v0 | games | -0.0006787 | 0.0006688 | -0.0087 | -0.0007443 | 0.8566 |
| Pommerman-FFA-league-cont-v0 | games | -0.0004815 | 0.0002397 | -0.0086 | -0.0005093 | 0.9189 |
| PuddleWorld-cont-v0 | control | 1.5843 | 3.7150 | -4.6625 | 2.5397 | 0.7457 |
| Quadrotor2D-hover-cont-v0 | control | -10.7311 | -0.1508 | -16.5785 | -2.0091 | 0.3559 |
| Quadrotor2D-gust-cont-v0 | control | -10.8366 | -0.1545 | -16.6909 | -3.6021 | 0.3540 |
| Recite-4-cont-v0 | memory | 0.5000 | 0.5000 | 0.1251 | 0.1249 | 1.0000 |
| Recite-16-cont-v0 | memory | 0.4996 | 0.5000 | 0.1249 | 0.1252 | 0.9990 |
| Regression-8-cont-v0 | prediction | 0.7919 | 1.0000 | 0.1994 | 0.8064 | 0.7401 |
| Regression-16-cont-v0 | prediction | 0.8044 | 1.0000 | 0.2001 | 0.8832 | 0.7554 |
| RelicFog-scout-cont-v0 | games | 7.121e-06 | 0.0004555 | 7.121e-06 | 3.096e-06 | 0 |
| RelicFog-sapper-cont-v0 | games | 2.477e-06 | 0.0003669 | 9.289e-07 | 4.954e-06 | 0.0042 |
| RelicFog-league-cont-v0 | games | 8.36e-06 | 0.0003771 | 8.05e-06 | 7.431e-06 | 0.0008389 |
| Repeat-4-cont-v0 | memory | 0.9997 | 1.0000 | 0.2502 | 0.2502 | 0.9995 |
| Repeat-32-cont-v0 | memory | 0.9997 | 1.0000 | 0.2500 | 0.2503 | 0.9996 |
| Reversi-6-greedy-cont-v0 | games | -1.889e-05 | 0.0128 | -0.0002019 | -6.193e-07 | 0.0141 |
| Reversi-8-swh-cont-v0 | games | -8.05e-06 | 0.0064 | -0.000226 | 0 | 0.0327 |
| Reversi-8-alphabeta-cont-v0 | games | -7.431e-06 | 0.0005874 | -0.0001629 | 0 | 0.2072 |
| Reversi-8-league-cont-v0 | games | -6.812e-06 | 0.0061 | -0.0002146 | 0 | 0.0328 |
| Ring-2-cont-v0 | prediction | 1.0000 | 1.0000 | 0.4996 | 0.9687 | 1.0000 |
| Ring-8-cont-v0 | prediction | 1.0000 | 1.0000 | 0.4999 | 0.8750 | 1.0000 |
| RiverSwim-6-cont-v0 | navigation | 0.1942 | 0.2003 | 0.0020 | 0.1149 | 0.9695 |
| RiverSwim-24-cont-v0 | navigation | 0.0172 | 0.2000 | 0.0018 | 0.0540 | 0.0777 |
| RockPaperScissors-10-cont-v0 | decision | 1.0000 | 1.0000 | 0.0003616 | 0.6841 | 1.0000 |
| RockPaperScissors-100-cont-v0 | decision | 0.9610 | 1.0000 | 0.0001718 | 0.9609 | 0.9609 |
| RWARE-tiny-2ag-cont-v0 | games | 0.0017 | 0.0292 | 0.0001365 | 0.0004641 | 0.0538 |
| RWARE-tiny-4ag-cont-v0 | games | 0.0025 | 0.0335 | 0.0002904 | 0.0022 | 0.0651 |
| RWARE-medium-4ag-hard-cont-v0 | games | 0.0002211 | 0.0147 | 1.703e-05 | 3.994e-05 | 0.0139 |
| ScentPuck-cont-v0 | control | -0.8023 | 3.2952 | -1.1647 | -0.5906 | 0.0813 |
| ScentPuck-competing-cont-v0 | control | -0.7531 | 3.2448 | -1.2117 | -0.5196 | 0.1029 |
| SlimeVolley-evolved-cont-v0 | games | -0.0094 | 0.0036 | -0.0107 | -0.0049 | 0.0948 |
| SlimeVolley-position-cont-v0 | games | -0.0102 | 0.0036 | -0.0107 | -0.0112 | 0.0335 |
| SlimeVolley-league-cont-v0 | games | -0.0093 | 0.0037 | -0.0096 | -0.0060 | 0.0210 |
| Skirmish-5v5-cont-v0 | games | -0.0011 | 0.0015 | -0.0016 | -0.0008831 | 0.1436 |
| Skirmish-5v5-random-cont-v0 | games | -0.0010 | 0.0022 | -0.0015 | -0.0003465 | 0.1351 |
| Skirmish-10v11-cont-v0 | games | -0.0014 | 0.0015 | -0.0021 | -0.0013 | 0.1839 |
| Skirmish-20v23-cont-v0 | games | -0.0009146 | 0.0002486 | -0.0013 | -0.0007954 | 0.2364 |
| Skirmish-10v10-league-cont-v0 | games | -0.0003332 | 0.0014 | -0.0007985 | -0.0002951 | 0.2133 |
| Sokoban-cont-v0 | navigation | 0.0195 | 0.1482 | 0.0007614 | 0.0006954 | 0.1269 |
| Sokoban-7x7-2-cont-v0 | navigation | -0.0823 | 0.9871 | -0.0912 | -0.0981 | 0.0082 |
| Sokoban-10x10-4-cont-v0 | navigation | -0.0919 | 0.3368 | -0.0958 | -0.0982 | 0.0092 |
| SubsetParity-8-1-cont-v0 | prediction | 1.0000 | 1.0000 | 0.5000 | 0.9999 | 0.9999 |
| SubsetParity-16-1-cont-v0 | prediction | 1.0000 | 1.0000 | 0.4999 | 0.9999 | 1.0000 |
| SubsetParity-8-2-cont-v0 | prediction | 0.9999 | 1.0000 | 0.5005 | 0.7814 | 0.9997 |
| SubsetParity-16-2-cont-v0 | prediction | 0.9458 | 1.0000 | 0.4998 | 0.8277 | 0.8916 |
| IDBD-20-5-cont-v0 | prediction | -6.9457 | 0 | -90.3129 | -7.7556 | 0.9231 |
| SlowRegression-20-15-cont-v0 | prediction | -5.0141 | 0 | -195.7283 | -1.7308 | 0.9744 |
| RateTracking-cont-v0 | prediction | -4.6257 | -3.5112 | -12.8362 | -5.4200 | 0.8805 |
| Taxi-cont-v0 | navigation | 0.4178 | 0.5714 | -3.9535 | -1.2143 | 0.9660 |
| Tetris-NES-A0-cont-v0 | puzzles | 0.0049 | 11.2609 | 5.48e-05 | 7.803e-05 | 0.0004311 |
| Tetris-NES-A19-cont-v0 | puzzles | 0.0072 | 15.1577 | 0.0025 | 0.0020 | 0.0003098 |
| Tiger-85-cont-v0 | decision | 0.0103 | 0.1078 | -3.0314 | -0.3725 | 0.9690 |
| Tiger-60-cont-v0 | decision | -0.1001 | -0.0815 | -3.0324 | -1.7308 | 0.9937 |
| Tracking-99-cont-v0 | control | -0.2770 | -0.0201 | -3.9838 | -0.4238 | 0.9352 |
| Tracking-999-cont-v0 | control | -0.1539 | -0.0021 | -3.9729 | -1.7777 | 0.9618 |
| Umbrella-4-cont-v0 | memory | 0.2502 | 0.2508 | 0.00067 | 0.2503 | 0.9978 |
| Umbrella-16-cont-v0 | memory | 0.0606 | 0.0622 | -0.0003022 | 0.0572 | 0.9743 |
| Umbrella-64-cont-v0 | memory | -0.0005635 | 0.0149 | -0.0007375 | -0.0065 | 0.0111 |
| Umbrella-4-noise-cont-v0 | memory | 0.2466 | 0.2502 | 0.0002756 | 0.2496 | 0.9855 |
| Umbrella-16-noise-cont-v0 | memory | 0.0089 | 0.0630 | 0.0005028 | 0.0553 | 0.1347 |
| Umbrella-64-noise-cont-v0 | memory | 0.0018 | 0.0167 | 0.0010 | -0.0042 | 0.0519 |
| WalkBet-cont-v0 | prediction | 1.0000 | 1.0000 | 0.5000 | 0.9942 | 1.0000 |
| WalkBet-drift-cont-v0 | prediction | 0.9956 | 1.0000 | 0.4999 | 0.8967 | 0.9912 |

</details>
