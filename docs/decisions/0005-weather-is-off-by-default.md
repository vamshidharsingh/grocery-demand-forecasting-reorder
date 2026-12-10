# 5. Weather is off by default

**Status:** accepted, 2026-12-10

`precpt`, `avg_temperature`, `avg_humidity` and `avg_wind_level` are **observed
actuals** for each day. They are not forecasts.

Using them as features for a future day assumes the retailer knows exactly what the
weather will be up to seven days out. A model given that information will look better
than it could ever be in production, and the gain will be largest on exactly the
unusual days that matter most. That is leakage, however tempting the lift.

So the default model does not use weather. Every weather-using variant is reported
alongside its no-weather counterpart, and the gap between them is reported as the
value of a perfect weather oracle rather than as a result.

A production system could legitimately use a weather **forecast** feature. This
dataset does not contain one, and substituting the actual for the forecast is not an
approximation — it is the thing being measured.

`discount` and `activity_flag` are treated the other way, as known in advance, on the
grounds that a retailer plans its own promotions. That is also an assumption and it
is stated as one in the data card.
