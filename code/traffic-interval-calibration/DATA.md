# Data card

No real traffic, places, weather or holiday dates are represented. `generate()` produces 32,928 rows: 28 synthetic intersections × 196 days × 6 sampled hours. The counts represent vehicles arriving in the one-hour window starting at the reported hour; the outcome is not a daily sum. Day 0 is an arbitrary Monday in a clock with no time zone or daylight-saving changes. The seven gzip shards each contain four weeks. Seed: 18291.

| Column | Definition and availability |
|---|---|
| `week` | Zero-based synthetic week; equals day // 7 |
| `day` | Zero-based calendar day; weekend if day mod 7 is 5 or 6 |
| `hour` | Target hour: 06, 08, 11, 14, 17, 21 |
| `site` | Arbitrary ID, 0–27; used for splitting and uncertainty, not prediction |
| `lanes` | Pre-known lane count, 2–5 |
| `arterial` | Pre-known arterial flag (0/1) |
| `retail` | Pre-known retail-district flag (0/1) |
| `holiday` | Pre-known flag from a fixed synthetic calendar |
| `rain_forecast` | Simulated prior-day binary forecast, available when forecasting |
| `vehicles` | Nonnegative integer observed traffic count; unavailable when forecasting |

Forecasts are issued at the end of the previous synthetic day for the next day's six windows. No test outcomes, contemporaneous counts, or lagged local counts are inputs. The generator defines a joint distribution of forecast rain and realized rain by flipping the simulated realized flag with 14% probability. This is a stand-in for forecast error, **not** real weather or an operational model; realized rain is not exposed to either predictor. Regional shocks persist from day to day and are shared across sites. Sites share site-day shocks across hours; stable site effects, distinct road metadata, heterogeneous noise, and rush/holiday interactions produce different traffic profiles. Realized rain and holidays make outcomes noisier. A latent intervention starts at week 20: additional demand varies by rush hour and an unobserved site zone. Neither predictor is given intervention timing or zone. The calendar, intervention and site list are fixed in the study design, not selected from observed residuals.
