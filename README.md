# OaK (Options and Knowledge)

Dear Agent Swarms. Please use this repo for the hill climbing of continual learning :)

<p align="center">
  <img src="butterfly.webp" alt="Eight OaK environments playing inside a pink butterfly" width="700" height="501">
</p>

https://github.com/user-attachments/assets/c4476f8c-25b5-4a38-aae7-72e77816542b

[The Alberta Plan for AI Research](https://arxiv.org/abs/2208.11173) — Richard S. Sutton, Michael Bowling, and Patrick M. Pilarski.

<img src="fc-stomp.png" alt="FC-STOMP cycle of discovery: state features define subtasks, learned options define models, and planning and feature use close the feedback loop." width="700">

Cycle of discovery from Richard S. Sutton's [Alberta Plan slides, slide 11](http://incompleteideas.net/Talks/AlbertaPlan.pdf#page=11).

Recorded on a binned M4 Max.

<details>
<summary>For Agents</summary>

### OaK evolution

Normalized score `(agent - random) / (oracle - random)` across all 246 environments (32 seeds x 1M steps, final 100k aligned to recording windows). The categories are `control` (n=34), `navigation` (n=25), `memory` (n=33), `decision` (n=30), `prediction` (n=27), `world` (n=13), `games` (n=71), `puzzles` (n=13).

The chart and table retain the original milestone rates. Measurement boundaries vary and some are undocumented. The fleet clock uses the published 7.84 billion-step scale. Baseline rates are lane-weighted harmonic means. The radar draws values below −0.25 at the center. The tables retain their numerical scores.

The current best `eaba568` measured 42,402,095 steps/s over 246 environments.

| Date | Model | Steps/s | Overall | Control | Navigation | Memory | Decision | Prediction | World | Games | Puzzles |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Apr 8, 2026 | Meta · Muse Spark | 650 | -0.0072 | 0.0011 | -0.0310 | 0.0087 | -0.3250 | 0.0861 | -0.0375 | 0.0736 | 0.1053 |
| Apr 14, 2026 | GPT-5.4 | 1,017 | -0.0574 | -0.2800 | 0.0706 | -0.0711 | -0.3675 | 0.0229 | -0.0460 | 0.0790 | 0.1051 |
| Apr 19, 2026 | Opus 4.7 · Cursor | 1,615 | -0.0273 | -0.0612 | 0.0109 | -0.0325 | -0.2630 | -0.0293 | 0.0281 | 0.0490 | 0.0768 |
| Apr 26, 2026 | Codex · GPT-5.5 | 3,772 | -0.0167 | -0.1451 | 0.0710 | 0.0013 | -0.1728 | -0.0272 | -0.0370 | 0.0569 | 0.1051 |
| Jul 5, 2026 | Claude Fable 5 | 470,000 | 0.0440 | -0.1875 | 0.0320 | -0.0201 | 0.0710 | 0.2259 | -0.0404 | 0.1126 | 0.1060 |
| Sep 14, 2026 | Claude Opus 5 | 917,000 | 0.3576 | 0.3588 | 0.3074 | 0.4835 | 0.7305 | 0.4664 | 0.1845 | 0.1824 | 0.1740 |
| Sep 23, 2026 | Claude Opus 5.5 | 4,464,909 | 0.3616 | 0.4377 | 0.2395 | 0.4731 | 0.7394 | 0.4644 | 0.1807 | 0.1857 | 0.1700 |
| Sep 26, 2026 | Claude Opus 5.5 | 6,324,857 | 0.5245 | 0.6483 | 0.4920 | 0.5750 | 0.8818 | 0.8070 | 0.2958 | 0.2628 | 0.3817 |
| Nov 19, 2026 | Gemini Neon | 7,205,505 | 0.5385 | 0.6465 | 0.5910 | 0.5701 | 0.8886 | 0.8306 | 0.2975 | 0.2670 | 0.3841 |
| Nov 20, 2026 | Gemini Neon | 8,636,290 | 0.5455 | 0.6572 | 0.6179 | 0.6000 | 0.8862 | 0.8328 | 0.2980 | 0.2632 | 0.3817 |
| Nov 20, 2026 | Gemini Neon | 9,325,948 | 0.5515 | 0.6730 | 0.6191 | 0.6071 | 0.8875 | 0.8299 | 0.3025 | 0.2724 | 0.3831 |
| Nov 20, 2026 | Gemini Neon | 11,725,835 | 0.5545 | 0.6928 | 0.6191 | 0.6071 | 0.8875 | 0.8301 | 0.3025 | 0.2731 | 0.3831 |
| Nov 21, 2026 | Gemini Neon | 12,197,513 | 0.5551 | 0.6928 | 0.6244 | 0.6052 | 0.8877 | 0.8330 | 0.3025 | 0.2731 | 0.3831 |
| Dec 11, 2026 | Codex · GPT 6.3 Astra | 12,828,237 | 0.5551 | 0.6928 | 0.6244 | 0.6052 | 0.8877 | 0.8330 | 0.3025 | 0.2731 | 0.3831 |
| Dec 12, 2026 | Claude Fable 5.2 | 14,271,687 | 0.5551 | 0.6928 | 0.6244 | 0.6052 | 0.8877 | 0.8330 | 0.3025 | 0.2731 | 0.3831 |
| Dec 13, 2026 | Claude Opus 5.5 | 16,812,978 | 0.5820 | 0.6814 | 0.6540 | 0.7836 | 0.9018 | 0.8348 | 0.3002 | 0.2721 | 0.3828 |
| Dec 13, 2026 | Gemini Neon | 18,990,581 | 0.5836 | 0.6778 | 0.6644 | 0.7898 | 0.8963 | 0.8398 | 0.3048 | 0.2731 | 0.3783 |
| Dec 17, 2026 | Gemini Neon | 36,265,068 | 0.5888 | 0.6808 | 0.6893 | 0.7950 | 0.8941 | 0.8462 | 0.3046 | 0.2753 | 0.3895 |
| Dec 21, 2026 | GPT 6.3 Astra Persistent | 38,157,140 | 0.5908 | 0.6840 | 0.6851 | 0.7967 | 0.8984 | 0.8544 | 0.3048 | 0.2762 | 0.3895 |
| Dec 21, 2026 | GPT 6.3 Astra Persistent | 38,692,130 | 0.5905 | 0.6769 | 0.6776 | 0.7983 | 0.9006 | 0.8617 | 0.3048 | 0.2768 | 0.3895 |
| Dec 22, 2026 | GPT 6.3 Astra Persistent | 39,301,263 | 0.5909 | 0.6772 | 0.6820 | 0.7916 | 0.9022 | 0.8685 | 0.3047 | 0.2767 | 0.3878 |
| Dec 22, 2026 | GPT 6.3 Astra Persistent | 40,222,930 | 0.5912 | 0.6772 | 0.6813 | 0.7941 | 0.9015 | 0.8691 | 0.3047 | 0.2768 | 0.3879 |
| Current best | GPT 6.3 Astra Persistent | 42,402,095 | 0.5898 | 0.6770 | 0.6713 | 0.7927 | 0.9005 | 0.8692 | 0.3047 | 0.2766 | 0.3881 |
| Baseline | PPO | 3,915,847 | 0.4407 | 0.6329 | 0.2835 | 0.4162 | 0.6772 | 0.7112 | 0.2447 | 0.2831 | 0.2514 |
| Baseline | Oracle | 70,035,473 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Baseline | Random | 248,779,591 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

### Best recording (`eaba568`)

| Environment | Category | OaK | Oracle | Random | PPO | Score |
|---|---|---:|---:|---:|---:|---:|
| AccessControl-cont-v0 | decision | 2.7377 | 2.7480 | 1.6985 | 2.7397 | 0.9902 |
| AccessControl-drift-cont-v0 | decision | 1.6804 | 1.7138 | 0.9604 | 1.5938 | 0.9557 |
| Acrobot-cont-v0 | control | 0.0092 | 0.0110 | 0.0003926 | 0.0091 | 0.8306 |
| Acrobot-slip-cont-v0 | control | 0.0078 | 0.0076 | 0.0003889 | 0.0084 | 1.0272 |
| Acrobot-position-cont-v0 | control | 0.0065 | 0.0110 | 0.0003892 | 0.0009187 | 0.5751 |
| SymbolicAlchemy-fixed-cont-v0 | puzzles | 0.4782 | 0.9919 | 0.0311 | 0.4521 | 0.4653 |
| SymbolicAlchemy-rotation-cont-v0 | puzzles | 0.2997 | 0.8997 | 0.0314 | 0.2834 | 0.3090 |
| AliasedRing-8-cont-v0 | memory | 0.1563 | 0.1861 | -0.0056 | 0.0160 | 0.8443 |
| AliasedRing-32-cont-v0 | memory | 0.0421 | 0.0573 | -0.0386 | -2.198e-06 | 0.8417 |
| AliasedRing-128-cont-v0 | memory | 0.0077 | 0.0153 | -0.0471 | -6.533e-06 | 0.8786 |
| Ancients-1v1-cont-v0 | games | -0.0001542 | 7.803e-05 | -0.000153 | -0.0001533 | -0.0054 |
| Ancients-1v1-fog-cont-v0 | games | -0.0001353 | 5.295e-05 | -0.000135 | -0.0001328 | -0.0016 |
| Ancients-3v3-cont-v0 | games | -2.477e-05 | 1.115e-05 | -2.415e-05 | -2.539e-05 | -0.0175 |
| Ancients-5v5-cont-v0 | games | -7.741e-06 | 1.3e-05 | -9.289e-06 | -5.883e-06 | 0.0694 |
| Ancients-5v5-league-cont-v0 | games | -1.517e-05 | 5.573e-06 | -1.362e-05 | -1.208e-05 | -0.0806 |
| Backgammon-random-cont-v0 | games | 2.539e-05 | 0.0011 | 5.573e-05 | 1.889e-05 | -0.0285 |
| Backgammon-pubeval-cont-v0 | games | -1.92e-05 | 0.0002263 | -0.0009221 | -1.858e-06 | 0.7862 |
| Backgammon-league-cont-v0 | games | -2.756e-05 | 0.0002341 | -0.000936 | -2.787e-06 | 0.7764 |
| Arm2-reach-cont-v0 | control | 0.0011 | 0.0722 | 7.732e-07 | 0.000626 | 0.0146 |
| Arm2-payload-cont-v0 | control | 0.000756 | 0.0576 | -1.959e-07 | 0.0007045 | 0.0131 |
| Bandit-3-cont-v0 | decision | 0.8298 | 0.8300 | -0.0862 | 0.8298 | 0.9998 |
| Bandit-6-cont-v0 | decision | 1.1809 | 1.1810 | -0.0162 | 1.1802 | 1.0000 |
| Bandit-3-drift-cont-v0 | decision | 1.0056 | 1.0084 | -0.0575 | 0.9926 | 0.9974 |
| Bandit-6-drift-cont-v0 | decision | 1.8729 | 1.9576 | 0.1414 | 1.8299 | 0.9534 |
| BlockingMaze-cont-v0 | navigation | 0.0557 | 0.0628 | 0.0015 | 0.0009211 | 0.8831 |
| ShortcutMaze-cont-v0 | navigation | 0.0657 | 0.0997 | 0.0029 | 0.0636 | 0.6491 |
| Calibration-30-cont-v0 | decision | -0.0020 | -2.983e-05 | -0.0419 | -2.052e-05 | 0.9538 |
| Calibration-80-cont-v0 | decision | -0.0011 | -4.131e-05 | -0.0920 | -0.0112 | 0.9881 |
| CartPoleSwingUp-cont-v0 | control | -0.3976 | 1.0000 | -0.8162 | -0.6067 | 0.2305 |
| CartPoleSwingUp-slip-cont-v0 | control | -0.3302 | 0.9998 | -0.8160 | -0.6692 | 0.2675 |
| Catch-5x10-cont-v0 | control | 0.1111 | 0.1111 | -0.0666 | 0.1109 | 1.0000 |
| Catch-10x20-cont-v0 | control | 0.0526 | 0.0526 | -0.0422 | 0.0519 | 1.0000 |
| Catch-noise-cont-v0 | control | 0.1112 | 0.1113 | -0.0666 | 0.1103 | 0.9998 |
| Catch-scale-cont-v0 | control | 11.1119 | 11.1119 | -6.6718 | 11.0942 | 1.0000 |
| Cellular-cont-v0 | prediction | 0.9999 | 1.0000 | 0.5851 | 0.9997 | 0.9998 |
| Chess-kqk-cont-v0 | games | 0 | 0.0213 | 0 | 0 | 0 |
| Chess-krk-cont-v0 | games | 0 | 0.0146 | 3.096e-07 | 0 | -2.121e-05 |
| Chess-random-cont-v0 | games | -6.193e-07 | 0.0044 | -9.289e-07 | 0 | 7.045e-05 |
| Chess-alphabeta-cont-v0 | games | -7.121e-06 | 2.044e-05 | -1.362e-05 | -3.096e-07 | 0.1909 |
| Chain-cont-v0 | navigation | 0.0667 | 0.0667 | 0.0042 | 0.0667 | 0.9999 |
| DelayedChain-cont-v0 | navigation | 0.0323 | 0.0323 | 0.0010 | 0.0312 | 0.9999 |
| CliffWalk-cont-v0 | navigation | 6.7608 | 6.7695 | -10.1181 | -22.1345 | 0.9995 |
| CliffWalk-slip-cont-v0 | navigation | 4.6525 | 4.0655 | -10.1842 | -25.1221 | 1.0412 |
| CoinSwap-slow-cont-v0 | decision | 0.8939 | 0.9001 | 0.5000 | 0.5930 | 0.9845 |
| CoinSwap-fast-cont-v0 | decision | 0.7769 | 0.9000 | 0.5002 | 0.5015 | 0.6919 |
| TraceConditioning-10-cont-v0 | prediction | 0.0310 | 0.0334 | -0.0075 | -0.0002153 | 0.9413 |
| TraceConditioning-100-cont-v0 | prediction | -3.406e-07 | 0.0033 | -0.0232 | -0.0002686 | 0.8744 |
| TracePatterning-cont-v0 | prediction | 0.0038 | 0.0067 | -0.0215 | -0.0009357 | 0.8977 |
| ConnectFour-random-cont-v0 | games | 0.0771 | 0.0686 | 0.0102 | 0.0009314 | 1.1461 |
| ConnectFour-greedy-cont-v0 | games | -1.889e-05 | 0.0419 | -0.0226 | -2.849e-05 | 0.3501 |
| ConnectFour-search-cont-v0 | games | -1.146e-05 | 0.0001477 | -0.0007626 | -7.245e-05 | 0.8252 |
| ConnectFour-league-cont-v0 | games | -1.084e-05 | 0.0001932 | -0.0008016 | -0.0001601 | 0.7949 |
| Contextual-8-cont-v0 | decision | 0.9876 | 0.9947 | -0.0003318 | 0.9823 | 0.9929 |
| Contextual-16-cont-v0 | decision | 1.0283 | 1.0374 | -0.0007356 | 1.0194 | 0.9912 |
| Contextual-8-drift-cont-v0 | decision | 2.9090 | 2.9611 | -0.0011 | 2.8811 | 0.9824 |
| Contextual-16-drift-cont-v0 | decision | 3.9787 | 4.0621 | -0.0006166 | 3.9234 | 0.9795 |
| KeyCorridor-1-cont-v0 | navigation | 0.1100 | 0.1116 | 0.0037 | 0.0876 | 0.9856 |
| KeyCorridor-3-cont-v0 | navigation | 0.0415 | 0.0459 | 0.0007001 | 0.0236 | 0.9035 |
| CountRecall-8-cont-v0 | memory | 0.0654 | 0.1250 | 0.0313 | 0.0384 | 0.3640 |
| CountRecall-32-cont-v0 | memory | 0.0079 | 0.0312 | 0.0078 | 0.0078 | 0.0060 |
| Covariate-fixed-cont-v0 | prediction | 0.9896 | 1.0000 | 0.5002 | 0.9948 | 0.9793 |
| Covariate-shift-cont-v0 | prediction | 0.9609 | 1.0000 | 0.5004 | 0.9955 | 0.9217 |
| Craftax-Classic-cont-v0 | world | 0.0187 | 0.0290 | 0.0089 | 0.0015 | 0.4867 |
| DarkKeyToDoor-9-cont-v0 | memory | 0.0195 | 0.0400 | 0.0051 | 0.0197 | 0.4116 |
| DeepSea-8-cont-v0 | navigation | 0.1422 | 0.1422 | 0.0004853 | 0.0951 | 1.0000 |
| DeepSea-16-cont-v0 | navigation | 0.0663 | 0.0663 | -0.0003098 | -1.964e-07 | 1.0000 |
| DeepSea-32-cont-v0 | navigation | 0.0321 | 0.0321 | -0.0001561 | -1.099e-07 | 1.0000 |
| DeepSea-16-slip-cont-v0 | navigation | 0.0277 | 0.0306 | -0.0003114 | -3.302e-05 | 0.9050 |
| Eleven-drill-cont-v0 | games | 0 | 0.0029 | 3.716e-06 | 2.632e-05 | -0.0013 |
| Eleven-1v1-cont-v0 | games | -0.0002554 | 0.0009245 | -0.0003006 | -0.0002867 | 0.0369 |
| Eleven-3v3-cont-v0 | games | -0.0002288 | 0.0007995 | -0.0001824 | -0.0002378 | -0.0473 |
| Eleven-11v11-hard-cont-v0 | games | -3.839e-05 | 0.0003421 | -5.821e-05 | -4.087e-05 | 0.0495 |
| Eleven-11v11-league-cont-v0 | games | -8.019e-05 | 0.0003409 | -4.737e-05 | -2.88e-05 | -0.0845 |
| Dungeon-6-lit-cont-v0 | world | 0.0152 | 1.3378 | 0.0068 | 0.0041 | 0.0063 |
| Dungeon-6-dark-cont-v0 | world | 0.0137 | 1.3570 | 0.0072 | 0.0039 | 0.0048 |
| Dungeon-6-shuffle-cont-v0 | world | 0.0155 | 1.3311 | 0.0073 | 0.0045 | 0.0062 |
| Dungeon-9-shuffle-cont-v0 | world | 0.0130 | 1.7835 | 0.0070 | 0.0044 | 0.0034 |
| Forager-16-1-cont-v0 | world | 0.0236 | 0.0291 | 1.951e-05 | 0.0237 | 0.8093 |
| Forager-64-1-cont-v0 | world | 0.0229 | 0.0306 | 2.013e-05 | 0.0225 | 0.7486 |
| Forager-16-2-cont-v0 | world | 0.0262 | 0.0289 | -8.05e-06 | 0.0253 | 0.9067 |
| Forager-16-1-switch-cont-v0 | world | 0.0235 | 0.0292 | -0.0002124 | 0.0240 | 0.8059 |
| FourRoomsHall-cont-v0 | navigation | 0.1270 | 0.1270 | 0.0027 | 0.1243 | 1.0000 |
| FourRoomsHall-moving-cont-v0 | navigation | 0.0217 | 0.1266 | 0.0027 | 0.0159 | 0.1531 |
| 2048-cont-v0 | puzzles | 9.7666 | 19.6680 | 7.7888 | 7.2635 | 0.1665 |
| FourRooms-cont-v0 | navigation | 0.1219 | 0.1409 | 0.0027 | 0.1300 | 0.8626 |
| FrostHollow-fixed-cont-v0 | prediction | 0.0365 | 0.0490 | 3.096e-07 | 0.0064 | 0.7443 |
| FrostHollow-random-cont-v0 | prediction | 0.0005821 | 0.0421 | 0 | 0.0005143 | 0.0138 |
| FrostHollow-drift-cont-v0 | prediction | 0.0046 | 0.0420 | 1.239e-06 | 0.0037 | 0.1104 |
| Garnet-10-2-2-cont-v0 | decision | 0.7952 | 0.7995 | -0.0068 | 0.7296 | 0.9947 |
| Garnet-50-4-3-cont-v0 | decision | 1.2097 | 1.2191 | 0.0132 | 0.9199 | 0.9922 |
| Garnet-10-2-2-resample-cont-v0 | decision | 0.6210 | 0.7167 | 0.0291 | 0.1733 | 0.8607 |
| Garnet-50-4-3-resample-cont-v0 | decision | 0.8406 | 1.1752 | 0.0099 | 0.2068 | 0.7128 |
| Generals-2-12-cont-v0 | games | -1.61e-05 | 0.0004855 | -0.0001948 | -1.641e-05 | 0.2626 |
| Generals-2-23-cont-v0 | games | -2.601e-05 | 0.0003697 | -1.889e-05 | -9.908e-06 | -0.0183 |
| Generals-4-28-cont-v0 | games | -2.167e-05 | 0.0002604 | -2.136e-05 | -1.672e-05 | -0.0011 |
| Generals-8-32-cont-v0 | games | -3.499e-05 | 0.0001471 | -4.087e-05 | -1.889e-05 | 0.0313 |
| Generals-8-32-league-cont-v0 | games | -5.233e-05 | 0.0001502 | -4.49e-05 | -2.105e-05 | -0.0381 |
| Hanabi-2p-literal-cont-v0 | games | 0.0553 | 0.1041 | 0.0030 | 0.0479 | 0.5172 |
| Hanabi-2p-focus-cont-v0 | games | 0.0170 | 0.0973 | 0.000144 | 1.92e-05 | 0.1730 |
| Hanabi-4p-focus-cont-v0 | games | 0.0374 | 0.0549 | 0.0079 | 0.0300 | 0.6279 |
| Hanoi-4-cont-v0 | puzzles | 0.0665 | 0.0667 | 0.0006087 | 3.096e-07 | 0.9981 |
| Hanoi-8-cont-v0 | puzzles | 2.167e-06 | 0.0039 | 9.289e-07 | 0 | 0.0003157 |
| Hanoi-8-remap-cont-v0 | puzzles | 3.096e-07 | 0.0039 | 1.548e-06 | 0 | -0.0003158 |
| HashedMDP-8-local-cont-v0 | decision | 0.9500 | 0.9549 | -0.0006109 | 0.7405 | 0.9949 |
| HashedMDP-16-local-cont-v0 | decision | 0.5538 | 1.8991 | -4.737e-05 | 0.1416 | 0.2916 |
| HashedMDP-8-global-cont-v0 | decision | 0.7522 | 0.7615 | 0.0016 | 0.5277 | 0.9878 |
| HashedMDP-16-global-cont-v0 | decision | 0.0947 | 0.7772 | 3.3e-05 | -0.0109 | 0.1218 |
| HiddenMode-slow-cont-v0 | decision | 0.9712 | 1.0000 | 0.5006 | 0.5162 | 0.9423 |
| HiddenMode-fast-cont-v0 | decision | 0.8665 | 1.0000 | 0.4999 | 0.5045 | 0.7330 |
| Homeostasis-2-cont-v0 | world | 0.0414 | 0.3000 | 0.0002062 | 0.0697 | 0.1376 |
| Homeostasis-2-hidden-cont-v0 | world | 0.0147 | 0.3000 | 7.617e-05 | 0.0234 | 0.0486 |
| JellyBeanWorld-cont-v0 | world | -5.976e-05 | 0.0386 | 1.92e-05 | -1.61e-05 | -0.0020 |
| JellyBeanWorld-8-cont-v0 | world | -5.14e-05 | 0.0383 | 7.431e-06 | 5.728e-05 | -0.0015 |
| KeyDoor-8-cont-v0 | memory | 0.1250 | 0.1250 | 0.0624 | 0.1250 | 1.0000 |
| KeyDoor-64-cont-v0 | memory | 0.0156 | 0.0156 | 0.0079 | 0.0156 | 0.9994 |
| KeyDoor-512-cont-v0 | memory | 0.0017 | 0.0019 | 0.0009639 | 0.0018 | 0.7573 |
| LightCycles-random-cont-v0 | games | 0.0233 | 0.0358 | -0.0925 | 0.0232 | 0.9028 |
| LightCycles-space-cont-v0 | games | -0.0020 | 0.0221 | -0.0967 | -0.0009704 | 0.7973 |
| LightCycles-minimax-cont-v0 | games | -0.0015 | 0.0013 | -0.0087 | -0.0016 | 0.7181 |
| LBF-8x8-2p-2f-cont-v0 | games | 0.0198 | 0.0460 | 0.0023 | 0.0188 | 0.4019 |
| LBF-8x8-2p-2f-coop-cont-v0 | games | 0.0179 | 0.0350 | 0.0017 | 0.0174 | 0.4865 |
| LBF-2s-8x8-2p-2f-coop-cont-v0 | games | 0.0084 | 0.0129 | 0.0009473 | 0.0063 | 0.6178 |
| LBF-10x10-3p-3f-pen-cont-v0 | games | 8.975e-05 | 0.0058 | -0.0002949 | 0.0002257 | 0.0634 |
| ProceduralMaze-5-cont-v0 | navigation | 0.0014 | 0.0731 | 0.0007815 | 3.096e-07 | 0.0089 |
| ProceduralMaze-15-cont-v0 | navigation | 2.136e-05 | 0.0102 | 9.598e-06 | 0 | 0.0012 |
| POMaze-cont-v0 | navigation | 0.0959 | 0.1066 | 0.0016 | 0.0336 | 0.8979 |
| HighDimMaze-cont-v0 | navigation | 0.0806 | 0.1393 | 0.0021 | 0.0795 | 0.5724 |
| MicroRTS-8-random-cont-v0 | games | -8.577e-05 | 0.0002517 | -8.577e-05 | -7.617e-05 | 0 |
| MicroRTS-8-workerrush-cont-v0 | games | -0.0003397 | 5.945e-05 | -0.000344 | -0.0003387 | 0.0107 |
| MicroRTS-16-lightrush-cont-v0 | games | -0.0001034 | 4.954e-05 | -0.0001074 | -0.0001012 | 0.0256 |
| MicroRTS-16-fog-cont-v0 | games | -3.963e-05 | 4.459e-05 | -4.118e-05 | -3.375e-05 | 0.0181 |
| MicroRTS-16-league-cont-v0 | games | -4.056e-05 | 5.852e-05 | -4.954e-05 | -4.025e-05 | 0.0831 |
| TMaze-4-1-cont-v0 | memory | 0.2499 | 0.2500 | 0.0386 | 0.1120 | 0.9997 |
| TMaze-16-1-cont-v0 | memory | 0.0625 | 0.0625 | 0.0021 | 0.0282 | 0.9996 |
| TMaze-32-1-cont-v0 | memory | 0.0306 | 0.0312 | 0.0005106 | 0.0142 | 0.9775 |
| TMaze-64-1-cont-v0 | memory | 0.0149 | 0.0156 | 0.0001186 | 0.0063 | 0.9559 |
| TMaze-16-2-cont-v0 | memory | 0.0607 | 0.0625 | 0.0010 | 0.0015 | 0.9713 |
| TMaze-64-2-cont-v0 | memory | 0.0125 | 0.0156 | 5.976e-05 | 0.000322 | 0.7967 |
| MinAtar-Breakout-cont-v0 | control | 0.0873 | 0.0784 | 0.0388 | 0.0847 | 1.2235 |
| MinAtar-SpaceInvaders-cont-v0 | control | 0.1933 | 0.1904 | 0.0691 | 0.1393 | 1.0245 |
| MinAtar-Freeway-cont-v0 | control | 0.0153 | 0.0259 | 0.0001455 | 0.0106 | 0.5903 |
| MinAtar-Asterix-cont-v0 | control | 0.0183 | 0.0799 | 0.0076 | 0.0069 | 0.1472 |
| MinAtar-Seaquest-cont-v0 | control | 0.0128 | 0.0445 | 0.0033 | 0.0127 | 0.2295 |
| Minesweeper-9x9-10-cont-v0 | puzzles | -1.92e-05 | 0.0181 | -0.0126 | 0 | 0.4100 |
| Minesweeper-16x16-40-cont-v0 | puzzles | -1.331e-05 | 0.0045 | -0.0157 | -4.644e-06 | 0.7769 |
| Minesweeper-30x16-99-cont-v0 | puzzles | -1.548e-06 | 0.0018 | -0.0196 | -7.431e-06 | 0.9141 |
| MountainCar-cont-v0 | control | 0.0066 | 0.0081 | 2.415e-05 | 0.0047 | 0.8168 |
| MountainCar-slip-cont-v0 | control | 0.0066 | 0.0069 | 1.982e-05 | 0.0046 | 0.9625 |
| MountainCar-position-cont-v0 | control | 0.0034 | 0.0081 | 2.446e-05 | 1.92e-05 | 0.4220 |
| Nexting-1-cont-v0 | prediction | 0.9900 | 1.0000 | 0.5002 | 0.9861 | 0.9801 |
| Nexting-10-cont-v0 | prediction | 0.9902 | 1.0000 | 0.4999 | 0.8955 | 0.9805 |
| Operant-16-cont-v0 | decision | 0.0622 | 0.0624 | -0.0157 | 0.0623 | 0.9975 |
| Operant-64-cont-v0 | decision | 0.0152 | 0.0155 | -0.0415 | 0.0155 | 0.9948 |
| OvercookedAI-cramped-cont-v0 | games | 0.4442 | 0.5336 | 0.3370 | 0.4769 | 0.5454 |
| OvercookedAI-asymmetric-cont-v0 | games | 0.4364 | 0.6884 | 0.3525 | 0.6894 | 0.2497 |
| OvercookedAI-ring-cont-v0 | games | 0.3459 | 0.5478 | 0.1236 | 0.3597 | 0.5239 |
| OvercookedAI-circuit-cont-v0 | games | 0.2435 | 0.4107 | 0.1764 | 0.2448 | 0.2867 |
| Parity-4-cont-v0 | memory | 0.9999 | 1.0000 | 0.5002 | 0.5000 | 0.9999 |
| Parity-64-cont-v0 | memory | 0.9999 | 1.0000 | 0.5003 | 0.5003 | 0.9998 |
| Password-2-cont-v0 | memory | 0.4995 | 0.5000 | 0.0499 | 0.4999 | 0.9989 |
| Password-4-cont-v0 | memory | 0.2499 | 0.2500 | 0.0030 | 0.2493 | 0.9995 |
| Password-6-cont-v0 | memory | 0.1666 | 0.1667 | 0.0001858 | 0.0674 | 0.9997 |
| Patience-5-cont-v0 | memory | 0.9996 | 1.0000 | 0.1306 | 0.9980 | 0.9996 |
| Patience-50-cont-v0 | memory | 1.0000 | 1.0002 | 0.0500 | 0.7982 | 0.9997 |
| Patience-500-cont-v0 | memory | 0.1000 | 1.0007 | 0.0500 | 0.2407 | 0.0526 |
| Pendulum-cont-v0 | control | -0.0040 | 0 | -3.8890 | -0.5678 | 0.9990 |
| Pendulum-slip-cont-v0 | control | -0.0038 | -0.0044 | -3.8906 | -0.0019 | 1.0001 |
| Pendulum-position-cont-v0 | control | -0.2309 | 0 | -3.9155 | -2.7175 | 0.9410 |
| Permuted-fixed-cont-v0 | prediction | 1.0000 | 1.0000 | 0.2500 | 0.9998 | 1.0000 |
| Permuted-recode-cont-v0 | prediction | 0.9918 | 1.0000 | 0.2499 | 0.4462 | 0.9890 |
| HalfCheetah-cont-v0 | control | 4.5529 | 5.7438 | -0.3103 | 4.6826 | 0.8033 |
| HalfCheetah-friction-cont-v0 | control | 4.1485 | 4.1504 | -0.2726 | 4.1929 | 0.9996 |
| Reacher-cont-v0 | control | -0.1868 | -0.0889 | -0.8574 | -0.3129 | 0.8725 |
| InvertedDoublePendulum-cont-v0 | control | 8.6354 | 9.3600 | 7.5127 | 9.2823 | 0.6077 |
| Hopper-cont-v0 | control | 1.7682 | 1.9359 | 0.7865 | 2.8700 | 0.8541 |
| PocketCube-3-cont-v0 | puzzles | 0.3330 | 0.3333 | 0.0007654 | 0.1645 | 0.9991 |
| PocketCube-random-cont-v0 | puzzles | 0 | 0.0937 | 3.096e-07 | 0 | -3.303e-06 |
| KuhnPoker-random-cont-v0 | games | 0.4584 | 0.4217 | -0.0014 | 0.4588 | 1.0867 |
| LeducPoker-cfr-cont-v0 | games | -0.0210 | -0.0032 | -0.3451 | -0.0295 | 0.9481 |
| LeducPoker-fictitious-cont-v0 | games | -0.0361 | 0.5672 | -0.7174 | -0.1677 | 0.5304 |
| Pommerman-1v1-cont-v0 | games | -0.0001127 | 0.0040 | -0.0203 | -0.0012 | 0.8303 |
| Pommerman-FFA-cont-v0 | games | -0.0006886 | 0.0006635 | -0.0087 | -0.0007611 | 0.8560 |
| Pommerman-Team-cont-v0 | games | -0.0005028 | 0.0008679 | -0.0006474 | -0.0005858 | 0.0954 |
| Pommerman-FFA-collapse-cont-v0 | games | -0.0007152 | 0.0006688 | -0.0087 | -0.0007443 | 0.8527 |
| Pommerman-FFA-league-cont-v0 | games | -0.0005072 | 0.0002397 | -0.0086 | -0.0005093 | 0.9160 |
| PuddleWorld-cont-v0 | control | 1.4793 | 3.7150 | -4.6625 | 2.5397 | 0.7331 |
| Quadrotor2D-hover-cont-v0 | control | -10.5920 | -0.1508 | -16.5785 | -2.0091 | 0.3644 |
| Quadrotor2D-gust-cont-v0 | control | -11.4861 | -0.1545 | -16.6909 | -3.6021 | 0.3148 |
| Recite-4-cont-v0 | memory | 0.5000 | 0.5000 | 0.1251 | 0.1249 | 1.0000 |
| Recite-16-cont-v0 | memory | 0.4926 | 0.5000 | 0.1249 | 0.1252 | 0.9802 |
| Regression-8-cont-v0 | prediction | 0.8230 | 1.0000 | 0.1994 | 0.8064 | 0.7789 |
| Regression-16-cont-v0 | prediction | 0.8057 | 1.0000 | 0.2001 | 0.8832 | 0.7571 |
| RelicFog-scout-cont-v0 | games | 4.335e-06 | 0.0004555 | 7.121e-06 | 3.096e-06 | -0.0062 |
| RelicFog-sapper-cont-v0 | games | 1.858e-06 | 0.0003669 | 9.289e-07 | 4.954e-06 | 0.0025 |
| RelicFog-league-cont-v0 | games | 1.146e-05 | 0.0003771 | 8.05e-06 | 7.431e-06 | 0.0092 |
| Repeat-4-cont-v0 | memory | 0.9999 | 1.0000 | 0.2502 | 0.2502 | 0.9999 |
| Repeat-32-cont-v0 | memory | 0.9999 | 1.0000 | 0.2500 | 0.2503 | 0.9999 |
| Reversi-6-greedy-cont-v0 | games | -1.672e-05 | 0.0128 | -0.0002019 | -6.193e-07 | 0.0142 |
| Reversi-8-swh-cont-v0 | games | -9.289e-06 | 0.0064 | -0.000226 | 0 | 0.0326 |
| Reversi-8-alphabeta-cont-v0 | games | -1.362e-05 | 0.0005874 | -0.0001629 | 0 | 0.1989 |
| Reversi-8-league-cont-v0 | games | -1.362e-05 | 0.0061 | -0.0002146 | 0 | 0.0318 |
| Ring-2-cont-v0 | prediction | 0.9995 | 1.0000 | 0.4996 | 0.9687 | 0.9990 |
| Ring-8-cont-v0 | prediction | 0.9998 | 1.0000 | 0.4999 | 0.8750 | 0.9996 |
| RiverSwim-6-cont-v0 | navigation | 0.1518 | 0.2003 | 0.0020 | 0.1149 | 0.7554 |
| RiverSwim-24-cont-v0 | navigation | 0.0171 | 0.2000 | 0.0018 | 0.0540 | 0.0774 |
| RockPaperScissors-10-cont-v0 | decision | 0.9964 | 1.0000 | 0.0003616 | 0.6841 | 0.9964 |
| RockPaperScissors-100-cont-v0 | decision | 0.9610 | 1.0000 | 0.0001718 | 0.9609 | 0.9610 |
| RWARE-tiny-2ag-cont-v0 | games | 0.0018 | 0.0292 | 0.0001365 | 0.0004641 | 0.0560 |
| RWARE-tiny-4ag-cont-v0 | games | 0.0023 | 0.0335 | 0.0002904 | 0.0022 | 0.0597 |
| RWARE-medium-4ag-hard-cont-v0 | games | 0.0001867 | 0.0147 | 1.703e-05 | 3.994e-05 | 0.0116 |
| ScentPuck-cont-v0 | control | -0.8184 | 3.2952 | -1.1647 | -0.5906 | 0.0776 |
| ScentPuck-competing-cont-v0 | control | -0.5797 | 3.2448 | -1.2117 | -0.5196 | 0.1418 |
| SlimeVolley-evolved-cont-v0 | games | -0.0095 | 0.0036 | -0.0107 | -0.0049 | 0.0847 |
| SlimeVolley-position-cont-v0 | games | -0.0104 | 0.0036 | -0.0107 | -0.0112 | 0.0246 |
| SlimeVolley-league-cont-v0 | games | -0.0094 | 0.0037 | -0.0096 | -0.0060 | 0.0149 |
| Skirmish-5v5-cont-v0 | games | -0.0011 | 0.0015 | -0.0016 | -0.0008831 | 0.1621 |
| Skirmish-5v5-random-cont-v0 | games | -0.0009793 | 0.0022 | -0.0015 | -0.0003465 | 0.1512 |
| Skirmish-10v11-cont-v0 | games | -0.0015 | 0.0015 | -0.0021 | -0.0013 | 0.1689 |
| Skirmish-20v23-cont-v0 | games | -0.0008688 | 0.0002486 | -0.0013 | -0.0007954 | 0.2665 |
| Skirmish-10v10-league-cont-v0 | games | -0.0003691 | 0.0014 | -0.0007985 | -0.0002951 | 0.1968 |
| Sokoban-cont-v0 | navigation | 0.0106 | 0.1482 | 0.0007614 | 0.0006954 | 0.0670 |
| Sokoban-7x7-2-cont-v0 | navigation | -0.0826 | 0.9871 | -0.0912 | -0.0981 | 0.0080 |
| Sokoban-10x10-4-cont-v0 | navigation | -0.0898 | 0.3368 | -0.0958 | -0.0982 | 0.0140 |
| SubsetParity-8-1-cont-v0 | prediction | 1.0000 | 1.0000 | 0.5000 | 0.9999 | 0.9999 |
| SubsetParity-16-1-cont-v0 | prediction | 1.0000 | 1.0000 | 0.4999 | 0.9999 | 1.0000 |
| SubsetParity-8-2-cont-v0 | prediction | 0.9994 | 1.0000 | 0.5005 | 0.7814 | 0.9987 |
| SubsetParity-16-2-cont-v0 | prediction | 0.9610 | 1.0000 | 0.4998 | 0.8277 | 0.9220 |
| IDBD-20-5-cont-v0 | prediction | -6.9578 | 0 | -90.3129 | -7.7556 | 0.9230 |
| SlowRegression-20-15-cont-v0 | prediction | -4.4283 | 0 | -195.7283 | -1.7308 | 0.9774 |
| RateTracking-cont-v0 | prediction | -4.5994 | -3.5112 | -12.8362 | -5.4200 | 0.8833 |
| Taxi-cont-v0 | navigation | 0.5665 | 0.5714 | -3.9535 | -1.2143 | 0.9989 |
| Tetris-NES-A0-cont-v0 | puzzles | 0.0369 | 11.2609 | 5.48e-05 | 7.803e-05 | 0.0033 |
| Tetris-NES-A19-cont-v0 | puzzles | 0.0494 | 15.1577 | 0.0025 | 0.0020 | 0.0031 |
| Tiger-85-cont-v0 | decision | 0.0386 | 0.1078 | -3.0314 | -0.3725 | 0.9780 |
| Tiger-60-cont-v0 | decision | -0.1000 | -0.0815 | -3.0324 | -1.7308 | 0.9937 |
| Tracking-99-cont-v0 | control | -0.1705 | -0.0201 | -3.9838 | -0.4238 | 0.9621 |
| Tracking-999-cont-v0 | control | -0.1076 | -0.0021 | -3.9729 | -1.7777 | 0.9734 |
| Umbrella-4-cont-v0 | memory | 0.2504 | 0.2508 | 0.00067 | 0.2503 | 0.9983 |
| Umbrella-16-cont-v0 | memory | 0.0610 | 0.0622 | -0.0003022 | 0.0572 | 0.9804 |
| Umbrella-64-cont-v0 | memory | -0.0004706 | 0.0149 | -0.0007375 | -0.0065 | 0.0171 |
| Umbrella-4-noise-cont-v0 | memory | 0.2445 | 0.2502 | 0.0002756 | 0.2496 | 0.9772 |
| Umbrella-16-noise-cont-v0 | memory | 0.0170 | 0.0630 | 0.0005028 | 0.0553 | 0.2638 |
| Umbrella-64-noise-cont-v0 | memory | 0.0025 | 0.0167 | 0.0010 | -0.0042 | 0.0907 |
| WalkBet-cont-v0 | prediction | 1.0000 | 1.0000 | 0.5000 | 0.9942 | 1.0000 |
| WalkBet-drift-cont-v0 | prediction | 0.9967 | 1.0000 | 0.4999 | 0.8967 | 0.9935 |
| Text | prediction | -1.6910 | 0 | -8.6486 | -6.9766 | 0.8045 |

</details>
