# ChromoVision Evaluation Report

- **Total Verified Card Targets:** 28
- **Combined Engine Correct:** 26
- **Combined Engine Incorrect:** 2
- **Overall Accuracy (Combined):** 92.86%
- **Average Processing Time:** 75.54 ms (13.2 FPS)

## Accuracy by Recognition Method

| method   |   total_targets |   correct_count |   incorrect_count |   accuracy_pct |   detection_rate_pct |   avg_ms |   fps |
|:---------|----------------:|----------------:|------------------:|---------------:|---------------------:|---------:|------:|
| combined |              28 |              26 |                 2 |          92.86 |                  100 |    75.54 |  13.2 |
| hsv      |              28 |              26 |                 2 |          92.86 |                  100 |    75.5  |  13.2 |
| lab      |              28 |              27 |                 1 |          96.43 |                  100 |    75.09 |  13.3 |
| rgb      |              28 |              25 |                 3 |          89.29 |                  100 |    74.38 |  13.4 |

## Accuracy by Test Condition (Combined Engine)

| condition             |   targets |   correct |   incorrect |   accuracy_pct |   avg_ms |
|:----------------------|----------:|----------:|------------:|---------------:|---------:|
| Camera Distance       |         2 |         2 |           0 |         100    |    80.14 |
| Lighting Variation    |         3 |         1 |           2 |          33.33 |    81.86 |
| Multiple Cards        |         3 |         3 |           0 |         100    |    28.17 |
| Shadows & Reflections |         2 |         2 |           0 |         100    |    85.65 |
| Similar Shades        |         6 |         6 |           0 |         100    |    81.02 |
| Standard Cards        |        10 |        10 |           0 |         100    |    80.81 |
| Tilted Cards          |         2 |         2 |           0 |         100    |    79.66 |

## Documented Limitations

- 1. Ambient Color Casts: Strong colored lighting (e.g., warm tungsten/neon) shifts raw RGB/LAB coordinates because automatic white-balance constancy is not calibrated against a known white patch.
- 2. Extreme Under/Over-Exposure: Severe darkening or clipping alters lightness (L*) and saturation, potentially shifting dark/light shades into neighboring categories or triggering Unknown / Uncertain.
- 3. Close Shade Ambiguity: Very close reference colors (e.g., Red vs. Scarlet or Royal Blue vs. Cobalt Blue) lie within small Delta E margins and can swap under camera sensor noise.
- 4. Background & Border Contrast: A white or beige card placed directly on a white desk with minimal edge contrast may fail contour detection unless Manual ROI mode is used.
- 5. Specular Glare Saturation: Glossy laminated cards under direct overhead glare can wash out central pixels if glare covers >70% of the card surface.