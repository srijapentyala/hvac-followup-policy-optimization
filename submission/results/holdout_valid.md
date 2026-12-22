Protocol: train_logs -> valid_logs hold-out (5000 episodes). Value = expected episode return (higher is better).

Old (logged) policy, on-policy: **-13.46** [-14.69, -12.24]

| Policy | WDR | 95% CI | PDWIS | 95% CI | DM (FQE) | WDR gain vs old, 95% CI | paired WDR vs model-only FQI, 95% CI | ESS/fold |
|---|---:|---|---:|---|---:|---|---|---:|
| always_check_in | -25.57 | [-34.0, -17.1] | -19.89 | [-29.6, -10.1] | -25.18 | -12.1 [-20.5, -3.7] | -52.3 [-66.4, -38.2] | 15 |
| always_estimate_nudge | -52.34 | [-57.9, -46.8] | -48.62 | [-56.4, -40.9] | -45.34 | -38.9 [-44.4, -33.3] | -79.1 [-90.8, -67.4] | 67 |
| always_escalate | -19.70 | [-21.0, -18.4] | -19.33 | [-21.2, -17.5] | -18.17 | -6.2 [-7.9, -4.5] | -46.4 [-57.4, -35.5] | 71 |
| simple_rule | -5.96 | [-12.6, 0.7] | -5.33 | [-10.5, -0.1] | -2.81 | +7.5 [+0.8, +14.2] | -32.7 [-44.9, -20.5] | 50 |
| behavior_cloning | -34.10 | [-39.2, -29.0] | -36.67 | [-43.1, -30.2] | -28.92 | -20.6 [-25.7, -15.6] | -60.8 [-72.4, -49.3] | 114 |
| rule_policy (ours, fallback) | 15.82 | [11.2, 20.5] | 13.43 | [10.2, 16.7] | 15.28 | +29.3 [+24.6, +34.0] | -10.9 [-21.7, -0.1] | 7 |
| fqi_policy (ours, model only) | 26.74 | [15.8, 37.6] | 12.02 | [4.4, 19.7] | 23.05 | +40.2 [+29.4, +51.0] | +0.0 [+0.0, +0.0] | 83 |
| fqi_guarded (ours, submitted) | 26.17 | [15.9, 36.5] | 12.08 | [4.4, 19.7] | 23.07 | +39.6 [+29.4, +49.8] | -0.6 [-1.4, +0.2] | 83 |

### Action mix on logged states

| Policy | WAIT | CHECK_IN | ESTIMATE_NUDGE | ASK_OBJECTION | OFFER_SCHEDULING | MEMBERSHIP_TOUCH | PARK_THREAD | ESCALATE_TO_HUMAN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_check_in | 0% | 100% | 0% | 0% | 0% | 0% | 0% | 0% |
| always_estimate_nudge | 0% | 0% | 100% | 0% | 0% | 0% | 0% | 0% |
| always_escalate | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 100% |
| simple_rule | 2% | 19% | 19% | 18% | 9% | 13% | 15% | 4% |
| behavior_cloning | 0% | 28% | 55% | 17% | 1% | 0% | 0% | 0% |
| rule_policy (ours, fallback) | 9% | 19% | 0% | 11% | 17% | 12% | 29% | 4% |
| fqi_policy (ours, model only) | 35% | 5% | 1% | 8% | 24% | 20% | 3% | 5% |
| fqi_guarded (ours, submitted) | 35% | 5% | 1% | 8% | 23% | 20% | 4% | 5% |

### Slice: track_hint (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| deal | 1305 | 3.2 | -3.2 / 8.2 | -21.2 / -22.5 | 45.0 / 40.6 | 54.4 / 53.5 | 54.2 / 53.5 |
| nurture | 1399 | -14.7 | -10.7 / -8.4 | -32.7 / -32.1 | 8.4 / 11.1 | 26.6 / 18.1 | 26.0 / 18.5 |
| relationship | 2296 | -22.2 | -2.3 / -5.6 | -41.5 / -30.6 | 4.9 / 3.4 | 7.0 / 8.7 | 6.6 / 8.6 |

### Slice: topic (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| aging_equipment | 275 | -14.0 | -19.1 / -11.1 | -36.6 / -33.7 | 0.3 / 7.8 | 0.9 / 13.9 | 2.4 / 14.3 |
| competitor_quote | 226 | 14.3 | 40.9 / 15.2 | -26.9 / -16.4 | 53.9 / 47.7 | 59.1 / 59.5 | 59.5 / 59.6 |
| install_warranty | 257 | -28.3 | -8.5 / -6.5 | -25.9 / -31.7 | 1.1 / 1.9 | 6.3 / 5.7 | 6.4 / 5.5 |
| maintenance_checkin | 872 | -24.2 | -3.8 / -5.5 | -40.9 / -32.4 | 0.7 / 1.9 | 1.2 / 5.7 | 1.1 / 5.6 |
| membership_renewal | 630 | -27.6 | -4.2 / -7.4 | -33.9 / -32.7 | 3.8 / 1.3 | 3.5 / 5.1 | 3.1 / 5.0 |
| open_estimate | 1671 | 2.7 | -10.0 / 2.4 | -30.9 / -23.5 | 31.5 / 34.7 | 60.8 / 48.0 | 60.0 / 48.1 |
| plan_visit | 442 | -24.7 | -6.7 / -6.1 | -25.7 / -31.8 | 8.9 / 1.8 | 10.0 / 5.0 | 9.7 / 4.9 |
| repair_vs_replace | 204 | -17.2 | -15.1 / -11.4 | -33.9 / -34.9 | 3.3 / 7.0 | 5.7 / 14.3 | 6.8 / 14.6 |
| service_issue | 129 | -25.4 | -8.9 / -4.1 | -45.2 / -38.3 | 10.4 / 0.4 | 16.4 / 10.4 | 16.7 / 10.7 |
| weather_tip | 294 | -26.6 | -0.5 / -5.9 | -46.3 / -31.3 | 3.6 / 1.2 | 4.8 / 5.7 | 4.6 / 5.6 |

### Slice: initial_signal (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ask_spouse | 432 | -0.9 | -13.3 / -3.1 | -24.8 / -26.6 | 31.0 / 35.3 | 44.9 / 41.6 | 44.6 / 41.8 |
| competitor | 292 | 8.7 | 16.1 / 1.3 | -28.1 / -22.3 | 51.7 / 44.6 | 60.3 / 51.7 | 61.4 / 51.7 |
| none | 2556 | -19.8 | -8.8 / -4.4 | -32.7 / -30.5 | 4.3 / 6.4 | 8.4 / 14.2 | 8.1 / 14.1 |
| positive | 422 | -16.8 | 0.5 / 3.3 | -42.6 / -28.6 | 7.8 / 9.4 | 11.7 / 14.4 | 10.9 / 14.6 |
| price_objection | 540 | 1.2 | 3.7 / -1.8 | -34.3 / -23.5 | 43.6 / 41.7 | 49.5 / 49.2 | 50.2 / 49.3 |
| timing_delay | 509 | -10.5 | -10.6 / -5.7 | -31.2 / -29.1 | 10.1 / 9.3 | 39.5 / 24.9 | 38.3 / 24.9 |
| unhappy | 249 | -28.9 | 18.6 / 2.2 | -53.1 / -37.0 | 18.6 / 2.2 | 18.6 / 2.2 | 18.6 / 2.2 |

### Slice: estimate_value (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| high | 960 | 5.2 | -0.2 / 7.1 | -28.0 / -21.7 | 37.6 / 39.6 | 41.2 / 52.8 | 41.2 / 52.9 |
| low | 1045 | -24.6 | -9.2 / -7.6 | -56.2 / -43.3 | 6.2 / 5.9 | 3.1 / 11.0 | 2.8 / 11.2 |
| medium | 1394 | -7.8 | -4.3 / -3.6 | -32.8 / -28.3 | 24.9 / 21.9 | 47.4 / 32.5 | 46.5 / 32.6 |
| none | 1601 | -22.3 | -6.9 / -5.0 | -24.2 / -24.4 | 4.0 / 1.1 | 0.6 / 4.8 | 0.8 / 4.7 |

### Slice: membership (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| active | 1738 | -15.1 | -12.0 / -6.0 | -36.7 / -29.2 | 10.4 / 12.5 | 27.5 / 20.4 | 26.3 / 20.4 |
| expiring | 813 | -16.0 | 6.7 / 3.8 | -19.6 / -30.6 | 13.4 / 11.2 | 18.9 / 18.5 | 18.7 / 18.3 |
| lapsed | 343 | -17.6 | 9.6 / 0.9 | -44.3 / -31.1 | 12.7 / 10.9 | 13.1 / 17.1 | 13.4 / 17.1 |
| none | 2106 | -10.5 | -6.9 / -3.3 | -34.9 / -27.7 | 20.8 / 19.9 | 29.0 / 28.0 | 29.1 / 28.1 |
