# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.25.2",
#     "numpy>=2.1,<3",
#     "plotly>=6,<8",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Rescue the rover · Noise lab",
)


@app.cell
def _():
    import sys

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    return go, make_subplots, mo, np, sys


@app.cell(hide_code=True)
def _(mo, sys):

    _image_source = mo.notebook_dir() / 'public' / 'rover_greenhouse.png'

    if sys.platform == 'emscripten':
        # Load the binary directly: molab's repository mount can decode images as text.
        _image_source = 'https://raw.githubusercontent.com/manuvazquez/uc3m_communications_theory/master/teaching/noise_in_comm_systems/public/rover_greenhouse.png'

    mo.image(
        src = _image_source,
        alt = 'A sensor rover inside a greenhouse sends a weak diagnostic pulse to a receiver outside. Thermal noise is added inside the receiver electronics.',
        width = '100%',
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 🛰️ Rescue the rover
    ### A tiny signal. A warm receiver. One bandwidth knob.

    A field rover has disappeared into a greenhouse. Its low-power sensor still sends a repeating diagnostic pulse. Your receiver hears that pulse **plus the random electrical agitation inside its electronics**.

    **Your mission:** recover the shape of the pulse. Start with the bandwidth knob: can you make the trace less noisy without erasing its sharp features?

    No equations needed yet. Predict first: **will the narrowest receiver always win?**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bandwidth = mo.ui.slider(
        start = 100, stop = 4000, step = 100, value = 4000,
        label = 'Receiver bandwidth / cutoff (Hz)', show_value = True,
        full_width = True,
    )
    filter_kind = mo.ui.radio(
        options = ['RC low-pass', 'Ideal low-pass'], value = 'RC low-pass',
        label = 'Receiver filter', inline = True,
    )
    new_noise = mo.ui.button(
        value = 0, on_click = lambda value: value + 1,
        label = '🎲 Another noise take',
    )
    temperature = mo.ui.slider(
        start = 200, stop = 400, step = 10, value = 290,
        label = 'Receiver temperature (K)', show_value = True,
    )
    signal_level = mo.ui.slider(
        start = -139, stop = -127, step = 1, value = -133,
        label = 'Received signal power (dBm)', show_value = True,
    )
    gain_db = mo.ui.slider(
        start = 0, stop = 20, step = 2, value = 0,
        label = 'Filter power gain (dB)', show_value = True,
    )
    mo.vstack([
        bandwidth,
        mo.hstack([filter_kind, new_noise], justify = 'space-between'),
        mo.accordion({'Optional: change the weather, link, or gain': mo.vstack([
            temperature, signal_level, gain_db,
            mo.md('Keep these at their defaults for the first mission. Gain is an ideal, noiseless multiplier; real amplifiers also add noise.'),
        ])}),
    ])
    return (
        bandwidth,
        filter_kind,
        gain_db,
        new_noise,
        signal_level,
        temperature,
    )


@app.cell
def _(np):
    def receiver_response(frequency, cutoff, kind):
        '''Return the unit-DC-gain frequency response, excluding amplifier gain.'''

        if kind == 'Ideal low-pass':
            response = (np.abs(frequency) <= cutoff).astype(complex)
        else:
            response = 1 / (1 + 1j * frequency / cutoff)

        return response

    def noise_bandwidth(cutoff, kind):
        '''Return the positive-frequency equivalent noise bandwidth in Hz.'''

        return cutoff if kind == 'Ideal low-pass' else np.pi * cutoff / 2

    def dbm(power):
        '''Convert a strictly positive power in watts into dBm.'''

        return 10 * np.log10(np.maximum(power, 1e-300) / 1e-3)

    def polish(figure, height = 350):
        '''Apply a common, readable style to the interactive figures.'''

        figure.update_layout(
            template = 'plotly_white', height = height,
            margin = dict(l = 55, r = 25, t = 55, b = 50),
            legend = dict(orientation = 'h', y = 1.16, x = 0),
            font = dict(size = 13), hovermode = 'x unified',
        )

        return figure

    # Eight harmonics make a zero-mean, pulse-like analog diagnostic waveform.
    # A uniform random time origin makes the signal ensemble WSS.
    harmonic_hz = 200 * np.arange(1, 9)
    harmonic_weights = np.exp(-0.5 * (np.arange(1, 9) / 3) ** 2)
    harmonic_weights = harmonic_weights / np.linalg.norm(harmonic_weights)
    harmonic_power_fraction = harmonic_weights ** 2
    boltzmann = 1.380649e-23
    sample_rate = 65536
    sample_count = 32768
    time_s = np.arange(sample_count) / sample_rate
    fft_hz = np.fft.rfftfreq(sample_count, 1 / sample_rate)
    return (
        boltzmann,
        dbm,
        fft_hz,
        harmonic_hz,
        harmonic_power_fraction,
        harmonic_weights,
        noise_bandwidth,
        polish,
        receiver_response,
        sample_count,
        sample_rate,
        time_s,
    )


@app.cell
def _(
    bandwidth,
    boltzmann,
    fft_hz,
    filter_kind,
    gain_db,
    harmonic_hz,
    harmonic_power_fraction,
    harmonic_weights,
    new_noise,
    noise_bandwidth,
    np,
    receiver_response,
    sample_count,
    sample_rate,
    signal_level,
    temperature,
    time_s,
):
    cutoff_hz = bandwidth.value
    kind = filter_kind.value
    n0 = boltzmann * temperature.value
    input_power = 1e-3 * 10 ** (signal_level.value / 10)
    power_gain = 10 ** (gain_db.value / 10)
    equivalent_bw = noise_bandwidth(cutoff_hz, kind)
    theoretical_noise_power = n0 * equivalent_bw * power_gain
    signal_response = receiver_response(harmonic_hz, cutoff_hz, kind)
    retained_fraction = np.sum(harmonic_power_fraction * np.abs(signal_response) ** 2)
    output_signal_power = input_power * power_gain * retained_fraction
    distortion_fraction = np.sum(harmonic_power_fraction * np.abs(signal_response - 1) ** 2)
    noise_fraction = theoretical_noise_power / (power_gain * input_power)
    expected_error = np.sqrt(distortion_fraction + noise_fraction)
    output_snr_db = 10 * np.log10(output_signal_power / theoretical_noise_power) if output_signal_power > 0 else -np.inf

    # Keep the signal and the underlying noise fixed while turning other knobs.
    # Never normalize a noise realization to an exact empirical variance.
    rng = np.random.default_rng(2026 + new_noise.value)
    phase_origin = np.random.default_rng(17).uniform(0, 1 / 200)
    harmonic_phases = 2 * np.pi * harmonic_hz[:, None] * (time_s + phase_origin)
    clean_signal = np.sqrt(2 * input_power) * np.sum(
        harmonic_weights[:, None] * np.cos(harmonic_phases), axis = 0,
    )
    filtered_signal = np.sqrt(2 * input_power * power_gain) * np.sum(
        harmonic_weights[:, None] * np.real(signal_response[:, None] * np.exp(1j * harmonic_phases)),
        axis = 0,
    )
    white_samples = rng.normal(size = sample_count)

    if kind == 'Ideal low-pass':
        noise_transfer_power = (fft_hz < cutoff_hz).astype(float)
        # Half weight at the integration boundary gives exactly N0*B in expectation.
        noise_transfer_power[fft_hz == cutoff_hz] = 0.5
        noise_transfer_power *= n0 * sample_rate / 2
    else:
        # Exact sampled RC covariance, including the aliased analog tail.
        # Filtering a periodic Gaussian record avoids startup transients.
        decay = np.exp(-2 * np.pi * cutoff_hz / sample_rate)
        innovation_fraction = -np.expm1(-4 * np.pi * cutoff_hz / sample_rate)
        denominator = (1 - decay) ** 2 + 4 * decay * np.sin(np.pi * fft_hz / sample_rate) ** 2
        noise_transfer_power = n0 * equivalent_bw * innovation_fraction / denominator

    output_noise = np.fft.irfft(
        np.fft.rfft(white_samples) * np.sqrt(power_gain * noise_transfer_power),
        n = sample_count,
    )
    received_signal = filtered_signal + output_noise
    measured_noise_power = np.mean(output_noise ** 2)
    measured_error = np.sqrt(np.mean((received_signal - np.sqrt(power_gain) * clean_signal) ** 2) / (power_gain * input_power))
    return (
        clean_signal,
        cutoff_hz,
        distortion_fraction,
        equivalent_bw,
        expected_error,
        filtered_signal,
        input_power,
        kind,
        measured_error,
        measured_noise_power,
        n0,
        noise_fraction,
        output_noise,
        output_snr_db,
        power_gain,
        received_signal,
        retained_fraction,
        theoretical_noise_power,
    )


@app.cell(hide_code=True)
def _(expected_error, mo, output_snr_db, retained_fraction):
    _status = '🟢 Pulse recovered' if expected_error <= 0.55 else '🟠 Keep tuning'
    mo.vstack([
        mo.md(f'### {_status}'),
        mo.hstack([
            mo.stat(label = 'Expected waveform error · lower is better', value = f'{100 * expected_error:.1f}%'),
            mo.stat(label = 'Signal power retained', value = f'{100 * retained_fraction:.1f}%'),
            mo.stat(label = 'Output signal-to-noise ratio', value = f'{output_snr_db:.1f} dB'),
        ], widths = 'equal'),
        mo.md('Mission target: expected RMS waveform error ≤ 55% of the original signal RMS. This is a teaching target for shape recovery, not a packet-success probability. The score includes both distortion and noise.'),
    ])
    return


@app.cell(hide_code=True)
def _(
    clean_signal,
    filtered_signal,
    go,
    input_power,
    mo,
    np,
    polish,
    power_gain,
    received_signal,
    time_s,
):
    _visible = time_s < 0.020
    _scale = np.sqrt(input_power)
    _fig = go.Figure()
    _fig.add_scatter(x = time_s[_visible] * 1000, y = np.sqrt(power_gain) * clean_signal[_visible] / _scale, name = r'$\text{Wanted pulse}\times\sqrt{G}$', line = dict(color = '#64748b', dash = 'dash', width = 2))
    _fig.add_scatter(x = time_s[_visible] * 1000, y = received_signal[_visible] / _scale, name = 'What the receiver sees', line = dict(color = '#0f766e', width = 1))
    _fig.add_scatter(x = time_s[_visible] * 1000, y = filtered_signal[_visible] / _scale, name = 'Filtered pulse alone (without noise)', line = dict(color = '#ea580c', width = 2), visible = 'legendonly')
    _fig.update_layout(title = 'Can you still recognize the diagnostic pulse?', xaxis_title = 'Time (ms)', yaxis_title = r'$\text{Amplitude}/\sqrt{P_X}$')
    polish(_fig, 450)
    _fig.update_layout(
        legend = dict(y = -0.25, yanchor = 'top'),
        margin = dict(b = 130),
    )
    mo.ui.plotly(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Try this in three minutes**

    1. Start at **4000 Hz**. Then drag down to **100 Hz**. Is a smoother trace necessarily a better pulse?
    2. Find a setting that turns the mission green. Click **Another noise take**: does the score change? Does the trace?
    3. Compare **RC** and **ideal** filtering at the same setting. Click “Filtered pulse alone” in the legend to uncover distortion.

    **One last prediction:** could turning up an ideal amplifier rescue a bad SNR? Try the optional gain control.

    ---
    ## Return here after Chapter 1: open the receiver

    The mission used just one knob. These instruments explain why it worked.
    """)
    return


@app.cell(hide_code=True)
def _(
    cutoff_hz,
    equivalent_bw,
    go,
    kind,
    mo,
    n0,
    np,
    polish,
    power_gain,
    receiver_response,
):
    _frequency = np.linspace(0, 12000, 2401)
    _h = receiver_response(_frequency, cutoff_hz, kind)
    _psd_height = power_gain * n0 / 2 / 1e-18
    _spectrum = go.Figure()
    _spectrum.add_trace(go.Scatter(x = _frequency, y = _psd_height * np.abs(_h) ** 2, name = r'$S_Z(f)$', fill = 'tozeroy', line = dict(color = '#0f766e')))
    _spectrum.add_trace(go.Scatter(x = [0, equivalent_bw, equivalent_bw, 12000], y = [_psd_height, _psd_height, 0, 0], name = 'Equivalent noise bandwidth', line = dict(color = '#9333ea', dash = 'dash')))
    _spectrum.update_layout(
        title = 'Noise: area under the curve determines power',
        xaxis_title = 'Frequency (Hz)',
        yaxis_title = r'$S_Z(f)\;\text{(aW/Hz)}$',
        yaxis_tickformat = '.4~f',
    )
    polish(_spectrum, 450)
    _spectrum.update_layout(
        legend = dict(orientation = 'v', x = 0, xanchor = 'left', y = -0.25, yanchor = 'top'),
        margin = dict(b = 130),
    )
    spectral_panel = mo.vstack([
        mo.ui.plotly(_spectrum),
        mo.md('A narrower receiver admits less noise: the area under the noise spectrum becomes smaller. Compare this with the pulse above: reducing noise too much can also distort the wanted signal.'),
        mo.md(f'Two-sided input noise PSD: **{n0 / 2 / 1e-18:.4f} aW/Hz**. Positive-frequency equivalent noise bandwidth: **{equivalent_bw:.0f} Hz**. The plot shows the actual output noise PSD, including receiver gain. With frequency in Hz, the area is in aW. The negative-frequency noise spectrum mirrors this one: multiply the full positive-frequency area by two to obtain total noise power. The RC tail continues beyond the plot; its full area is used in the score.'),
        mo.md('For the RC filter the knob is the **−3 dB cutoff**, not a hard boundary. Its equivalent noise bandwidth is π/2 times the cutoff. The purple substitute predicts noise power only; it does not reproduce signal distortion or phase.'),
    ])
    return (spectral_panel,)


@app.cell(hide_code=True)
def _(
    cutoff_hz,
    go,
    kind,
    make_subplots,
    mo,
    np,
    output_noise,
    polish,
    sample_count,
    sample_rate,
    theoretical_noise_power,
):
    _sigma = np.sqrt(theoretical_noise_power)
    # Display amplitude in sqrt(aW), a fixed unit rather than a normalization by noise power.
    _amplitude_unit = 1e-9
    _display_sigma = _sigma / _amplitude_unit
    _x = np.linspace(-4 * _display_sigma, 4 * _display_sigma, 301)
    _pdf = np.exp(-_x ** 2 / (2 * _display_sigma ** 2)) / (_display_sigma * np.sqrt(2 * np.pi))
    _lag_samples = np.arange(int(0.008 * sample_rate))
    _lag_s = _lag_samples / sample_rate
    _empirical = np.fft.irfft(np.abs(np.fft.rfft(output_noise)) ** 2, n = sample_count) / sample_count
    _theory = np.sinc(2 * cutoff_hz * _lag_s) if kind == 'Ideal low-pass' else np.exp(-2 * np.pi * cutoff_hz * _lag_s)
    _theory = theoretical_noise_power * _theory
    _stats = make_subplots(rows = 1, cols = 2, subplot_titles = ('Still Gaussian after filtering', 'But neighboring samples are correlated'))
    _stats.add_trace(go.Histogram(x = output_noise[::4] / _amplitude_unit, histnorm = 'probability density', xbins = dict(start = -4 * _display_sigma, end = 4 * _display_sigma, size = 0.2 * _display_sigma), name = 'One record', marker_color = '#99d5c9'), row = 1, col = 1)
    _stats.add_trace(go.Scatter(x = _x, y = _pdf, name = 'Gaussian PDF', line = dict(color = '#0f766e')), row = 1, col = 1)
    _stats.add_trace(go.Scatter(x = _lag_s * 1000, y = _empirical[_lag_samples] / 1e-18, name = r'$\widehat{R}_Z(\tau)$', line = dict(color = '#ea580c')), row = 1, col = 2)
    _stats.add_trace(go.Scatter(x = _lag_s * 1000, y = _theory / 1e-18, name = r'$R_Z(\tau)$', line = dict(color = '#64748b', dash = 'dash')), row = 1, col = 2)
    _stats.update_xaxes(title_text = r'$Z\;\text{(aW}^{1/2}\text{)}$', range = [-4 * _display_sigma, 4 * _display_sigma], tickformat = '.2~f', row = 1, col = 1)
    _stats.update_xaxes(title_text = 'Time separation (ms)', row = 1, col = 2)
    _stats.update_yaxes(title_text = r'$\text{Probability density (aW}^{-1/2}\text{)}$', tickformat = '.3~f', row = 1, col = 1)
    _stats.update_yaxes(title_text = r'$R_Z(\tau)\;\text{(aW)}$', tickformat = '.2~f', row = 1, col = 2)
    statistics_panel = mo.vstack([
        mo.ui.plotly(polish(_stats, 400)),
        mo.md(r'The histogram shows the actual noise amplitude, without dividing by its standard deviation. Amplitude is displayed in $\mathrm{aW}^{1/2}$: squaring its value gives power in attowatts. This is a fixed change of units to keep the axis numbers readable. The Gaussian curve has mean zero and the same noise power as the simulation; both densities have unit area. Changing the noise power changes the width of the distribution.'),
        mo.md(r'Here $Z(t)$ is the noise at the receiver output. The autocorrelation is shown in attowatts: $1\,\mathrm{aW}=10^{-18}\,\mathrm{W}$. At zero time separation, $R_Z(0)=P_Z$: the autocorrelation equals the noise power. As the time separation increases, the curve shows how the correlation between noise samples changes.'),
        mo.md('A bell-shaped histogram does **not** imply white noise. An LTI filter preserves Gaussianity and WSS, but changes the PSD and correlation. Narrow the bandwidth: how far apart must samples be before their correlation becomes small? These are finite-record estimates from correlated samples, so they fluctuate between noise takes.'),
    ])
    return (statistics_panel,)


@app.cell(hide_code=True)
def _(
    cutoff_hz,
    go,
    harmonic_hz,
    harmonic_power_fraction,
    input_power,
    kind,
    make_subplots,
    mo,
    n0,
    noise_bandwidth,
    np,
    polish,
    power_gain,
    receiver_response,
):

    _cutoffs = np.arange(100, 4001, 100)
    _responses = receiver_response(harmonic_hz[None, :], _cutoffs[:, None], kind)
    _signal_powers = power_gain * input_power * np.sum(harmonic_power_fraction * np.abs(_responses) ** 2, axis = 1)
    _noise_powers = power_gain * n0 * noise_bandwidth(_cutoffs, kind)
    _snrs = _signal_powers / _noise_powers
    _best = int(np.argmax(_snrs))
    _current = int(np.flatnonzero(_cutoffs == cutoff_hz)[0])
    _tradeoff = make_subplots(
        rows = 2, cols = 1, shared_xaxes = True, vertical_spacing = 0.16,
        subplot_titles = ('Output signal and noise powers', 'Their ratio: output SNR'),
    )
    _tradeoff.add_trace(go.Scatter(x = _cutoffs, y = _signal_powers / 1e-18, name = r'$P_Y\;\text{(signal)}$', line = dict(color = '#ea580c')), row = 1, col = 1)
    _tradeoff.add_trace(go.Scatter(x = _cutoffs, y = _noise_powers / 1e-18, name = r'$P_Z\;\text{(noise)}$', line = dict(color = '#0f766e')), row = 1, col = 1)
    _tradeoff.add_trace(go.Scatter(x = _cutoffs, y = _snrs, name = r'$\mathrm{SNR}=P_Y/P_Z$', line = dict(color = '#334155', width = 3)), row = 2, col = 1)
    _tradeoff.add_trace(go.Scatter(x = [_cutoffs[_best]], y = [_snrs[_best]], name = 'Maximum SNR', mode = 'markers', marker = dict(size = 13, symbol = 'star', color = '#eab308')), row = 2, col = 1)
    _tradeoff.add_trace(go.Scatter(x = [cutoff_hz], y = [_snrs[_current]], name = 'Your setting', mode = 'markers', marker = dict(size = 10, symbol = 'circle-open', color = '#9333ea', line = dict(width = 2))), row = 2, col = 1)
    _tradeoff.add_vline(x = cutoff_hz, line_dash = 'dot', line_color = '#9333ea')
    _tradeoff.update_yaxes(title_text = 'Power (aW)', tickformat = '.2~f', rangemode = 'tozero', row = 1, col = 1)
    _tradeoff.update_yaxes(title_text = 'SNR (linear)', tickformat = '.2~f', rangemode = 'tozero', row = 2, col = 1)
    _tradeoff.update_xaxes(title_text = 'Bandwidth / cutoff (Hz)', row = 2, col = 1)
    polish(_tradeoff, 750)
    _tradeoff.update_layout(
        legend = dict(orientation = 'v', x = 0, xanchor = 'left', y = -0.18, yanchor = 'top'),
        margin = dict(t = 60, b = 210),
    )
    tradeoff_panel = mo.vstack([
        mo.ui.plotly(_tradeoff),
        mo.md(r'The upper plot compares the output signal power $P_Y$ and noise power $P_Z$, in attowatts. The lower plot shows their ratio, $\mathrm{SNR}=P_Y/P_Z$, on a linear scale: a value of 2 means twice as much signal power as noise power.'),
        mo.md(f'On the **100 Hz grid**, the maximum SNR is **{_snrs[_best]:.2f}** at **{_cutoffs[_best]} Hz** (gold star). Your current setting is **{cutoff_hz} Hz**, with SNR **{_snrs[_current]:.2f}** (purple marker and dotted line).'),
        mo.md('Increasing bandwidth admits more noise and can also admit more signal. Look for the largest ratio, rather than the largest signal power. Then compare the pulse above: maximizing SNR need not preserve its shape.'),
    ])

    return (tradeoff_panel,)

@app.cell(hide_code=True)
def _(mo, spectral_panel, statistics_panel, tradeoff_panel):
    mo.ui.tabs({
        '🔎 Where does the noise go?': spectral_panel,
        '🎲 Random, but not patternless': statistics_panel,
        '🎯 Signal, noise and SNR': tradeoff_panel,
    })
    return


@app.cell(hide_code=True)
def _(dbm, measured_error, measured_noise_power, mo, theoretical_noise_power):
    mo.md(f'''
    **Theory versus one noise take.** Predicted output noise: **{dbm(theoretical_noise_power):.2f} dBm**. Measured over 0.5 s: **{dbm(measured_noise_power):.2f} dBm**. This take's waveform error: **{100 * measured_error:.1f}% RMS**.

    The mission score is an expectation, so a lucky noise take cannot win it. The measured error also includes a finite-record signal–noise cross term and need not equal the prediction.
    ''')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        'Fit the pieces together · Chapter 1 roadmap': mo.md(r'''
            | In the mission | In Chapter 1 |
            | :--- | :--- |
            | Another noise take | A different realization of the same random process |
            | Mean-square amplitude | Power; for a WSS process, $P_Z=R_Z(0)$ (§1.2) |
            | Area under the noise spectrum | PSD and total power (§§1.3–1.4) |
            | Both pulse and noise pass through the receiver | LTI response: $S_Z(f)=S_n(f)|H(f)|^2$ (§1.5) |
            | A bell-shaped histogram with correlated samples | Gaussianity survives LTI filtering; whiteness usually does not (§§1.6–1.7) |
            | A warmer receiver has more noise | Thermal-noise model, $N_0=kT$ (§1.8) |
            | RC and ideal filters differ at the same cutoff | Equivalent noise bandwidth (§1.8.3) |
            | The signal-to-noise dashboard | Output SNR, $P_Y/P_Z$ (§1.9) |

            Stationarity describes an **ensemble**, not a trace that looks unchanging. Here the pulse has a uniformly random time origin over its 5 ms period, so its mean and autocorrelation are time invariant. The screen holds one origin fixed to make comparisons easy. A WSS process is also cyclostationary (§1.1); a fixed-clock random pulse train can instead have periodically varying statistics. Periodic-looking and cyclostationary are not synonyms.
        '''),
        'The equations behind the knobs': mo.md(r'''
            We use $f$ in **Hz**, whereas the notes often use angular frequency $\omega=2\pi f$. Thus $P=\int_{-\infty}^{\infty}S(f)\,df$ corresponds to $P=(1/2\pi)\int S(j\omega)\,d\omega$.

            Following the notes' convention, the **two-sided** thermal-noise PSD is $S_n(f)=N_0/2$, with $N_0=kT$. All gains below are power gains; the DC amplitude gain is $\sqrt{G}$.

            $$
            H_{\mathrm{ideal}}(f)=\sqrt{G}\,\mathbf{1}_{|f|\le B},
            \qquad H_{\mathrm{RC}}(f)=\frac{\sqrt{G}}{1+jf/f_c}.
            $$

            $$
            B_{\mathrm{eq}}=\frac{1}{G}\int_0^\infty |H(f)|^2\,df,
            \qquad P_Z=N_0 G B_{\mathrm{eq}}.
            $$

            Ideal: $B_{\mathrm{eq}}=B$. RC: $f_c=1/(2\pi RC)$ and $B_{\mathrm{eq}}=\pi f_c/2=1/(4RC)$, exactly as in the chapter's RC example. Doubling bandwidth doubles noise power (about +3 dB); doubling temperature does the same.

            $$
            \frac{R_Z(\tau)}{P_Z}=\begin{cases}
            \operatorname{sinc}(2B\tau), & \text{ideal},\\
            e^{-2\pi f_c|\tau|}, & \text{RC},
            \end{cases}
            \qquad \operatorname{sinc}(u)=\frac{\sin(\pi u)}{\pi u}.
            $$

            The pulse has eight harmonics $f_m=200m$ Hz and power fractions $w_m$ that sum to one. Let $h_m=H(f_m)/\sqrt G$. Then

            $$
            P_Y=GP_X\sum_m w_m|h_m|^2,
            \qquad \mathrm{SNR}_{\mathrm{out}}=\frac{P_Y}{P_Z},
            $$

            $$
            \epsilon_{\mathrm{RMS}}=\sqrt{\sum_m w_m|h_m-1|^2+\frac{P_Z}{GP_X}}.
            $$

            This is expected waveform error relative to $\sqrt G X(t)$, normalized by its RMS. Independent, zero-mean noise makes the expected cross term vanish. Raising $G$ scales signal and noise together: neither this error nor SNR improves.
        '''),
        'Model boundaries · what is simulated?': mo.md(r'''
            This is a deliberately simplified **real baseband equivalent** of a receiver, after ideal frequency conversion. The signal is an analog diagnostic pulse, not a bit stream. Received power is specified directly: there is no RF propagation, carrier, interference, fading, noise figure, quantization, or packet decoding model.

            We follow the notes' $N_0=kT$, two-sided $N_0/2$ convention throughout; do not mix it with a different RF/baseband PSD convention. Amplitudes are power-normalized coordinates whose squared values have units of watts, not raw antenna voltages.

            The signal is a sum of eight cosines with amplitudes proportional to $\exp[-(m/3)^2/2]$, normalized to the selected input power. Its random time origin is independent of the noise. Since there are no DC terms, its ensemble mean is zero. Thermal noise is Gaussian, WSS and white **before** the receiver. After filtering it is still Gaussian and WSS, but colored.

            The plots use a 0.5 s periodic Gaussian record sampled at 65,536 samples/s. Ideal-filter noise is generated on FFT bins (2 Hz spacing), with half power at the cutoff bin. RC noise uses the sampled exponential covariance, including the aliased analog spectral tail; it is not truncated white noise passed through a crude digital RC approximation. Circular-record effects are negligible over the displayed lags at these cutoffs. Noise is never rescaled to force the measured power to match theory. Scores and sweeps use analytical continuous-time powers.

            Ideal white noise has infinite unfiltered power, and an ideal brick-wall filter is not causal. They are useful reference models, not components you can build. The RC receiver is causal; we show its steady-state response without startup transients.
        '''),
        'Before you leave · explain it without touching the controls': mo.md('''
            1. Why does a narrow filter produce a smoother noise trace but a worse pulse?
            2. At the same cutoff, why does the RC receiver collect more noise than the ideal receiver?
            3. How can the output noise be Gaussian and still fail to be white?
            4. Why does ideal gain fail to improve SNR? What changes if the amplifier adds its own noise?
            5. If received power falls, how do the signal power, noise power and SNR curves change? Does the bandwidth that maximizes SNR change? Predict, then check the curves.

            Write a short design recommendation: your filter, bandwidth, temperature and received power; the resulting SNR and waveform error; and one modeling assumption that could matter in a real receiver.
        '''),
        'Teaching notes · a three-minute opening and an end-of-topic return': mo.md('''
            **Opening:** leave the optional controls at their defaults. Use RC at 4000 Hz, then 100 Hz, then around 1300 Hz. Ask for a prediction before each move. The first trace is noisy; the second loses the pulse; an intermediate choice reaches the mission target. Request another noise take to distinguish a realization from a statistical prediction. Stop before opening the instruments.

            **After the topic:** let students tune without the SNR curves, justify their choice using the spectrum, then reveal the signal power, noise power and SNR curves. Compare the filters, explain the histogram and correlation together, and test temperature and gain. A higher SNR can coexist with a worse pulse shape.

            **Reference:** Manuel A. Vázquez, *Communication Theory*, Chapter 1, “Noise in communication systems”, pp. 21–46, supplied edition of `notes.pdf` dated January 26, 2026. The supplied PDF is the source used for this activity; it is not needed at runtime.

            **Run locally:** `uvx marimo run --sandbox teaching_materials/notebooks/comm_theory_chapter_1.py`. Use `edit` instead of `run` to inspect or modify the notebook.

            **Run on molab:** import this Python file into a new notebook and include the `public` subfolder beside it (the illustration). Its inline dependency metadata describes the environment; no credentials are needed. The GitHub mirror is [open in molab](https://molab.marimo.io/github/manuvazquez/uc3m_communications_theory/blob/master/teaching/noise_in_comm_systems/comm_theory_chapter_1.py). Append `/wasm` to execute in the browser. In WebAssembly the illustration is loaded directly from the same GitHub branch; local and server execution use the adjacent `public` folder. Use **Share → Run as app** for a controls-first student view. See [molab's guide](https://docs.marimo.io/guides/molab/).
        '''),
    })
    return


if __name__ == "__main__":
    app.run()
