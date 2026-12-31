from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('single frontal log-attenuation difference image after subtraction of a reference exposure','single frontal reconstruction in log-attenuation difference units')
s=s.replace('No cross-site state or dependence on previous cases is allowed.', '''Only the current call's arguments may determine its result. Memoization by archive contents is allowed. On replay of the first site after all sites, the maximum absolute difference must be at most 0.00001 separately for predicted covariance, M, F and p.''')
s=s.replace('Each site invokes the following in order.', 'Each site invokes forecast once followed by four calls to propose.')
s=s.replace('plus a disjoint paired test cohort.', 'plus the next disjoint packet of paired test studies.')
a=s.index('There is no sequence')
b=s.index('Shapes are',a)
s=s[:a]+'''Each packet is one simultaneous acquisition run. The return is final before the next packet becomes available. No future packets or feedback are supplied.

The archive holds 96 calibration pairs at a site. There are 256 report-only studies and four packets of 64 paired studies per site. The tiny smoke check uses smaller arrays and checks the interface only. '''+s[b:]
a=s.index('Sites have distinct')
b=s.index('## Fixed readout')
s=s[:a]+'''Each site has a fixed smooth spatial misregistration that can differ between lungs, with displacement of several pixels. The phantom inserts are mounted at different depths on an oblique stage. Depth correlates with nominal peak, so even a fixed site has parallax that depends on peak as well as position. Local distortion, magnification, orientation and position-dependent attenuation response also differ between sites. These effects persist across the site's archive and both test cohorts. Individual centres, widths, angles and peaks have additional random errors. Archive images contain the sum from all four rows with weak measurement noise and small descriptor errors. The report-only target is the corresponding noise-free sum for held-out studies, including individual deviations.

### Paired reconstruction

For each report, the prior exposure contains all four opacities in the site's calibration frame. The current exposure contains two to four. A row may have disappeared even when its prior signal is strong. The stored signed image is

    I = g sum_j T_j + b sum_j R_j + N.

Here R is the prior exposure's clean component in each row and T is the current clean component **before** the packet gain g. Report coordinates describe the nominal inserts for both. Only T counts toward support and quantitative targets. It includes the site's own calibrated attenuation response, current position and individual deviations. For an absent row T is identically zero. There is no requirement to output R, g or b.

* Current detector coordinates undergo an additional common in-plane translation of about 4–8 pixels in an unknown direction relative to the site's usual geometry. Centres can saturate near the detector boundary. Prior coordinates have no such translation. The two exposures have separate observation errors. Current errors are larger, typically around a pixel in position and 10–20% in widths and peak.
* The reconstruction combines a current gain g in [0.7,1.3] and a reference weight b of either sign with magnitude in [0.35,0.9]. Subtractive protocols can cancel current signal. Additive temporal blending can preserve a finding that has resolved. Translation, gain and reference weight are shared within one packet and can change abruptly between packets.
* N includes nonuniform subtraction bias, residual ribs and soft tissue, devices, unreported opacities and correlated measurement noise. These signals can overlap both exposures and have no attribution to report rows. No correspondence labels, site parameters, acquisition settings, nuisance parameters or component images are supplied.

'''+s[b:]
s=s.replace('The fifth column of W contributes', '''W must be finite. For every study the sum over sentences of W[j,k] for each of the four real slots k must be at most 1.0001, including numerical tolerance. This prevents allocating more than one copy of a slot's integrated attenuation across the report. The no-support slot has unlimited capacity. The fifth column of W contributes''')
s=s.replace('Stay within 3 GiB combined memory including the harness.', 'The sum of the verifier and worker peak resident sizes (Linux VmHWM) must be at most 3072 MiB.').replace('Each of 12 regimes','Each of six regimes').replace('the 12 regime','the six regime')
p.write_text(s)
