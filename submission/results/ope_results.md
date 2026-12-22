Protocol: 4-fold cross-fit over 29000 episodes. Value = expected episode return (higher is better).

Old (logged) policy, on-policy: **-13.63** [-14.15, -13.11]

| Policy | WDR | 95% CI | PDWIS | 95% CI | DM (FQE) | WDR gain vs old, 95% CI | paired WDR vs model-only FQI, 95% CI | ESS/fold |
|---|---:|---|---:|---|---:|---|---|---:|
| always_check_in | -30.93 | [-34.9, -26.9] | -26.61 | [-32.2, -21.0] | -26.97 | -17.3 [-21.3, -13.3] | -53.7 [-58.8, -48.5] | 18 |
| always_estimate_nudge | -49.60 | [-52.3, -46.9] | -45.50 | [-49.1, -41.9] | -45.57 | -36.0 [-38.7, -33.2] | -72.3 [-76.5, -68.1] | 85 |
| always_escalate | -19.88 | [-20.3, -19.5] | -19.97 | [-20.6, -19.3] | -19.29 | -6.3 [-6.9, -5.6] | -42.6 [-45.8, -39.4] | 123 |
| simple_rule | -5.92 | [-10.7, -1.2] | -6.00 | [-10.8, -1.2] | -1.68 | +7.7 [+3.0, +12.4] | -28.7 [-34.5, -22.8] | 33 |
| behavior_cloning | -31.77 | [-33.4, -30.1] | -31.98 | [-33.8, -30.2] | -29.56 | -18.1 [-19.8, -16.5] | -54.5 [-58.1, -50.9] | 141 |
| rule_policy (ours, fallback) | 15.81 | [13.7, 17.9] | 14.83 | [12.7, 16.9] | 14.51 | +29.4 [+27.4, +31.5] | -6.9 [-10.5, -3.3] | 8 |
| fqi_policy (ours, model only) | 22.73 | [19.5, 25.9] | 19.15 | [15.1, 23.2] | 21.36 | +36.4 [+33.2, +39.5] | +0.0 [+0.0, +0.0] | 32 |
| fqi_guarded (ours, submitted) | 23.16 | [19.9, 26.4] | 19.11 | [15.0, 23.2] | 21.36 | +36.8 [+33.5, +40.0] | +0.4 [-0.2, +1.0] | 33 |

### Action mix on logged states

| Policy | WAIT | CHECK_IN | ESTIMATE_NUDGE | ASK_OBJECTION | OFFER_SCHEDULING | MEMBERSHIP_TOUCH | PARK_THREAD | ESCALATE_TO_HUMAN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_check_in | 0% | 100% | 0% | 0% | 0% | 0% | 0% | 0% |
| always_estimate_nudge | 0% | 0% | 100% | 0% | 0% | 0% | 0% | 0% |
| always_escalate | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 100% |
| simple_rule | 2% | 19% | 19% | 18% | 9% | 13% | 15% | 4% |
| behavior_cloning | 0% | 28% | 56% | 16% | 0% | 0% | 0% | 0% |
| rule_policy (ours, fallback) | 9% | 19% | 0% | 11% | 17% | 12% | 29% | 4% |
| fqi_policy (ours, model only) | 33% | 6% | 2% | 8% | 23% | 21% | 4% | 4% |
| fqi_guarded (ours, submitted) | 33% | 6% | 2% | 8% | 23% | 20% | 4% | 5% |

### Slice: track_hint (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| deal | 7286 | 3.8 | -0.5 / 10.7 | -24.3 / -24.1 | 38.9 / 41.3 | 59.1 / 52.9 | 59.7 / 53.0 |
| nurture | 8338 | -14.5 | -11.7 / -6.7 | -33.3 / -31.2 | 13.2 / 10.7 | 18.5 / 16.7 | 19.3 / 16.6 |
| relationship | 13376 | -22.6 | -5.2 / -5.3 | -35.3 / -31.5 | 4.6 / 2.3 | 7.7 / 7.1 | 7.5 / 7.1 |

### Slice: topic (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| aging_equipment | 1577 | -14.9 | -13.6 / -10.3 | -37.7 / -33.2 | 9.3 / 8.6 | 24.9 / 14.5 | 24.9 / 14.7 |
| competitor_quote | 1266 | 12.6 | 9.6 / 15.6 | -20.2 / -21.0 | 46.4 / 46.3 | 61.0 / 58.7 | 60.7 / 58.7 |
| install_warranty | 1592 | -25.6 | -7.7 / -6.2 | -31.0 / -31.9 | 4.6 / 0.8 | 3.3 / 4.4 | 2.9 / 4.5 |
| maintenance_checkin | 5206 | -25.2 | -13.9 / -6.0 | -35.5 / -32.5 | -0.3 / 0.9 | 4.2 / 5.0 | 4.3 / 5.0 |
| membership_renewal | 3585 | -24.9 | -3.7 / -5.8 | -36.9 / -32.6 | 4.5 / 1.3 | 6.1 / 5.4 | 5.8 / 5.4 |
| open_estimate | 9775 | 1.3 | -1.2 / 4.4 | -25.7 / -24.9 | 33.3 / 32.6 | 48.2 / 43.2 | 49.1 / 43.1 |
| plan_visit | 2474 | -25.4 | -6.9 / -5.3 | -33.0 / -30.9 | 4.3 / 1.3 | 6.6 / 5.1 | 6.6 / 5.1 |
| repair_vs_replace | 1063 | -14.6 | -12.0 / -9.9 | -34.0 / -33.7 | 13.2 / 9.3 | 10.7 / 14.9 | 10.0 / 15.1 |
| service_issue | 812 | -23.0 | -5.2 / -1.3 | -41.8 / -39.3 | 3.6 / 4.1 | 14.6 / 12.8 | 14.7 / 12.8 |
| weather_tip | 1650 | -25.0 | -1.7 / -5.1 | -38.7 / -32.3 | 4.0 / 1.6 | 7.3 / 5.5 | 7.5 / 5.6 |

### Slice: initial_signal (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ask_spouse | 2376 | -3.0 | -14.3 / -2.1 | -26.6 / -27.3 | 34.2 / 30.8 | 38.5 / 36.9 | 38.2 / 36.8 |
| competitor | 1846 | 4.5 | 4.3 / 4.2 | -28.1 / -25.0 | 49.7 / 44.8 | 65.2 / 50.4 | 66.0 / 50.4 |
| none | 14696 | -19.7 | -10.0 / -3.8 | -33.3 / -30.6 | 6.3 / 5.4 | 12.5 / 12.7 | 12.4 / 12.8 |
| positive | 2538 | -17.7 | -1.2 / 2.3 | -35.2 / -29.2 | 10.3 / 7.7 | 9.2 / 12.2 | 8.8 / 12.1 |
| price_objection | 3077 | 3.2 | -2.1 / 1.6 | -24.2 / -25.8 | 35.6 / 42.6 | 56.5 / 48.0 | 56.6 / 47.7 |
| timing_delay | 3000 | -11.9 | -4.4 / -4.5 | -36.2 / -29.5 | 15.0 / 9.0 | 21.3 / 22.0 | 22.4 / 22.0 |
| unhappy | 1467 | -25.0 | 17.6 / 5.2 | -37.1 / -37.6 | 17.6 / 5.2 | 17.6 / 5.2 | 17.6 / 5.2 |

### Slice: estimate_value (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| high | 5608 | 2.5 | 3.9 / 6.4 | -27.0 / -25.4 | 32.6 / 35.9 | 48.1 / 47.9 | 48.1 / 47.8 |
| low | 6232 | -24.8 | -7.4 / -7.3 | -45.0 / -42.2 | 5.2 / 5.9 | 10.7 / 10.7 | 11.1 / 10.7 |
| medium | 7976 | -7.9 | -7.2 / -0.7 | -32.1 / -29.4 | 27.5 / 21.6 | 40.2 / 30.3 | 41.0 / 30.3 |
| none | 9184 | -20.9 | -8.5 / -3.7 | -25.6 / -23.6 | 3.3 / 1.1 | 4.0 / 4.7 | 3.7 / 4.6 |

### Slice: membership (WDR / DM; old policy = on-policy return)

| value | n | old policy | simple_rule | behavior_cloning | rule_policy (ours, fallback) | fqi_policy (ours, model only) | fqi_guarded (ours, submitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| active | 10082 | -15.3 | -7.8 / -5.2 | -33.4 / -30.0 | 11.7 / 11.0 | 21.6 / 18.2 | 22.3 / 18.2 |
| expiring | 4775 | -16.1 | 6.4 / 3.6 | -31.2 / -30.4 | 10.0 / 11.2 | 20.7 / 17.1 | 20.2 / 17.1 |
| lapsed | 2047 | -17.1 | 8.1 / 2.4 | -31.6 / -31.2 | 15.1 / 10.9 | 20.8 / 16.7 | 21.0 / 16.7 |
| none | 12096 | -10.7 | -10.9 / -1.6 | -30.9 / -28.6 | 20.1 / 19.4 | 25.4 / 26.5 | 25.5 / 26.5 |
