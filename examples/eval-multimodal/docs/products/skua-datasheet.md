# Skua CTD probe datasheet

The Skua measures conductivity, temperature and pressure as it is lowered through the water
column. Every unit is calibrated at our laboratory in Rotterdam before it ships.

## Specifications

Table 1: Skua specifications

| Parameter | Range | Accuracy |
| --------- | ----- | -------- |
| Conductivity | 0 to 7 S/m | ±0.0003 S/m |
| Temperature | -5 to 35 °C | ±0.002 °C |
| Pressure | 0 to 2,000 dbar | ±0.05% of full scale |
| Weight in air | 3.4 kg | |
| Sampling rate | 16 Hz | |

## Depth from pressure

The firmware converts pressure p (in dbar) to depth z (in metres) with a fixed seawater
density and the local gravity g:

$$
z = \frac{10^{4}\, p}{1025 \cdot g}
$$

## Temperature drift

The temperature sensor drifts slowly between calibrations. Readings are corrected with the
number of days t since the last calibration on day t_0:

$$
T_c = T - 0.0021\,(t - t_0)
$$

## Connector

The Skua connects to a deck unit or a Nimbus buoy through a six-pin wet-mateable connector.
Use only the cable supplied with the probe.

![Figure 1: Pin layout of the Skua's six-pin connector](../../figures/skua-connector.png)
