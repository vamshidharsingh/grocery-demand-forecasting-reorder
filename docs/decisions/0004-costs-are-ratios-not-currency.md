# 4. Costs are ratios, never currency

**Status:** accepted, 2026-12-10

Sales in this dataset are multiplied by an undisclosed global coefficient. A
"normalized unit" cannot be converted to a kilogram, a tray, or a yuan. Any figure
in money would be invented, and inventing one is the fastest way to make the whole
project untrustworthy.

The newsvendor order quantity does not need currency. It needs the critical ratio
`Cu / (Cu + Co)`, and a ratio survives the normalization: scaling every cost by the
same unknown coefficient leaves the ratio unchanged.

So `configs/supply.yaml` anchors the cost of a stockout at 1.0 and expresses holding
and waste relative to it. The defaults — understock 1.0, overstock 0.05, waste 0.35 —
give a critical ratio of about 0.71, so the policy orders to roughly the 70th
percentile of forecast demand. That matches how fresh grocers actually behave: a lost
sale costs margin plus the goodwill of a shopper who left without what they came for,
while a write-off costs the cost of goods, not the shelf price.

These numbers are assumptions, not findings. The dashboard exposes them as sliders
and the simulator sweeps service levels across a range, so the result is a curve
rather than a single number that depends on a guess.

Reported outcomes are therefore fill rate, waste percentage, lost units and **relative**
total cost. Never a currency figure.
