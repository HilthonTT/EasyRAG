# Data processing

Raw readings from our instruments pass through a fixed series of processing stages before
customers see them in the data portal. The order of the stages is shown in Figure 1.

![Figure 1: Data processing stages](../../figures/processing-pipeline.png)

## Despiking

A reading counts as a spike when it is too far from the median of its neighbours, measured in
median absolute deviations (MAD):

$$
\left| x_i - \tilde{x} \right| > 3.5 \cdot \mathrm{MAD}
$$

Spikes are replaced by the median, and the original value is kept in the raw archive.

## Conductivity ratio

Salinity is computed from the conductivity ratio R, the measured conductivity C (in mS/cm)
divided by the conductivity of standard seawater:

$$
R = \frac{C}{42.914}
$$

## Wave height

Nimbus wave sensors report the significant wave height from the zeroth moment of the wave
spectrum:

$$
H_s = 4.004 \sqrt{m_0}
$$

## Quality flags

Every value carries a quality flag.

Table 1: Quality control flags

| Flag | Meaning |
| ---- | ------- |
| 1 | Good |
| 2 | Not evaluated |
| 3 | Suspect |
| 4 | Bad |
| 9 | Missing |

## Publishing

Processed data are published as NetCDF files, one per instrument and day.
