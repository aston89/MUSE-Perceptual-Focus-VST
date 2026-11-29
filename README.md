# MUSE - Perceptual Focus

<p align="center">
  <strong>Make room for the sound that matters.</strong><br>
  <em>A real-time spectral-attention engine - not another equalizer.</em>
</p>

<p align="center">
  <img alt="Windows x64" src="https://img.shields.io/badge/platform-Windows%20x64-4479A1">
  <img alt="VST2" src="https://img.shields.io/badge/plugin-VST2-6A5ACD">
  <img alt="C++17" src="https://img.shields.io/badge/language-C%2B%2B17-00599C">
  <img alt="AVX1" src="https://img.shields.io/badge/SIMD-AVX1-orange">
  <img alt="Resolution" src="https://img.shields.io/badge/analysis-32%E2%80%93512%20regions-2E8B57">
</p>

> **The mix is not short of information. Sometimes too many parts are competing to be heard at once.**
>
> MUSE estimates spectral masking relationships and gently attenuates likely maskers around regions the listener has chosen to preserve. It does not try to make every frequency louder, brighter or more prominent. It tries to make the existing information easier to follow.

## The index

- [At a glance](#at-a-glance)
- [The idea behind the engine](#the-idea-behind-the-engine)
- [What MUSE does - and what it deliberately does not](#what-muse-does---and-what-it-deliberately-does-not)
- [Project lineage](#project-lineage)
- [Inside the engine](#inside-the-engine)
- [Predictive Reconstruction Guard](#predictive-reconstruction-guard)
- [The controls](#the-controls)
- [The presets](#the-presets)
- [Time, tick rate, attack and release](#time-tick-rate-attack-and-release)
- [The parallel engine](#the-parallel-engine)
- [Reconstruction, response and signal integrity](#reconstruction-response-and-signal-integrity)
- [Compatibility and requirements](#compatibility-and-requirements)
- [Installation and use with Equalizer APO](#installation-and-use-with-equalizer-apo)
- [Build from source](#build-from-source)
- [Validation and field notes](#validation-and-field-notes)
- [Known limitations](#known-limitations)
- [A note about listening level](#a-note-about-listening-level)
- [Repository layout](#repository-layout)
- [Scientific context](#scientific-context)

---

## At a glance

| Property | Implementation |
|---|---|
| Project | MUSE - Perceptual Focus |
| Source revision | 1.4.1 |
| Format | Windows x64 VST2 |
| Primary host target | Equalizer APO; other compatible VST2 hosts may work |
| Processing | Stereo, 32-bit floating point |
| Analysis resolution | 32 / 64 / 128 / 256 / 512 ERB-spaced regions |
| Detector update | 250–1500 Hz requested rate |
| Maximum per-region reduction | 0–9 dB |
| Stereo Link | 0–100% |
| SIMD | Optional AVX1, runtime detected; scalar fallback |
| Denormal handling | Scoped FTZ/DAZ on audio and persistent worker threads |
| VST unique ID | `MESA` |
| Parameters | 17 total: 16 existing controls plus one toggle |

MUSE is a real-time, stereo, psychoacoustic-inspired **self-masking processor**. It analyses the signal, estimates relationships between target regions and likely maskers, then allocates smooth, bounded attenuation to the contributing regions.

It is deliberately not a general-purpose mastering chain. It has no loudness target, conventional compressor threshold, exciter, stereo-width control or source-separation stage.

## The idea behind the engine

Imagine a dense mix as a scene with many actors speaking at the same time. The problem is not necessarily that one actor is too quiet or that the entire scene needs more brightness. Several voices may simply occupy overlapping perceptual territory, making the information harder to follow.

A conventional equalizer asks which frequency should be raised or lowered. A compressor asks how much level should be controlled. A loudness processor asks how the programme should approach a target.

MUSE asks a different question:

> Which spectral components are currently contributing to the masking of the regions I want to keep perceptually available - and how much of that competition can be reduced without redesigning the mix?

Its guiding principles are:

1. **Analyse before intervening.** The signal is examined in perceptually motivated regions rather than treated as a single broadband level.
2. **Protect chosen information.** The user defines which broad perceptual regions deserve priority.
3. **Remove competition rather than manufacture presence.** The main intervention is attenuation of likely maskers, not positive EQ.
4. **Keep decisions continuous.** Sigmoid curves and time-based smoothing avoid brittle on/off decisions.
5. **Preserve channel independence unless asked otherwise.** The default detector is independent for left and right.
6. **Make the model inspectable.** MUSE is deterministic DSP built from explicit calculations and heuristics, not a black-box neural model.

## What MUSE does - and what it deliberately does not

### MUSE does

- split incoming stereo audio into perceptually spaced analysis regions;
- estimate each region's evolving energy;
- estimate how energy in other regions may mask preferred target regions;
- attribute masking evidence back to likely contributing regions;
- allocate smooth, bounded attenuation to those likely maskers;
- preserve preferred regions according to user-defined priorities;
- maintain independent channel behaviour by default;
- let the user trade CPU load, spectral resolution and decision cadence;
- optionally constrain the predicted reconstruction response of the current gain profile.

### MUSE does not

- identify, isolate or separate a singer, instrument or sound source;
- recognize speech or understand musical arrangement;
- know which instrument is playing in a given region;
- create positive per-region EQ gains;
- normalize integrated loudness or target LUFS;
- replace a true-peak limiter or final safety limiter;
- repair clipping, distortion, poor recording technique or a bad mix;
- widen the stereo image or synthesize new spatial content;
- model every form of simultaneous, temporal, binaural or level-dependent masking;
- predict the response of an individual listener, headphone, loudspeaker or room.

A preset named **Vocal Center** means that the spectral region associated with vocal fundamentals and nearby formants receives higher priority. It does not mean that MUSE detects or follows a voice.

## Project lineage

MUSE grew out of a longer line of experiments around perceptual comfort and signal stability. Their influence is conceptual and architectural: MUSE does not import their code or chain their processors together.

| Project | Earlier question | What carried forward |
|---|---|---|
| [CALP - Content-Aware Loudness Processor](https://github.com/aston89/CALP-Content-Aware-Loudness-Processor) | How should gain respond to actual programme content? | Content-aware decisions and smooth, bounded gain changes |
| [ASIP - Adaptive Spatial Imaging Processor](https://github.com/aston89/ASIP-Adaptive-Spatial-Imaging-Processor) | Where is spatial intervention locally admissible? | Local evidence, constrained intervention and explicit stereo awareness |
| [DeFatiguer - Adaptive Audio Processor](https://github.com/aston89/DeFatiguer-Adaptive-Audio-Processor) | Which instabilities make audio harder to follow over time? | Listening comfort as a perceptual, time-dependent problem |
| [SpectralGravity Processor](https://github.com/aston89/SpectralGravity-Processor) | How does broad spectral energy move and settle? | Spectral balance as a dynamic rather than static property |

MUSE concentrates those explorations around one narrower mechanism: **within-programme spectral masking**. It does not claim to measure listening fatigue, create a spatial layer or normalize loudness. Its main intervention is to reduce estimated spectral competition around user-selected priority regions.

## Inside the engine

The high-level processing path is:

```text
STEREO INPUT
    │
    ▼
ERB-SPACED IIR ANALYSIS BANK
    │  32 / 64 / 128 / 256 / 512 regions
    ▼
PER-REGION POWER ENVELOPES
    │  sample-by-sample attack / release
    ▼
BARK-DOMAIN SPREADING ESTIMATE
    │  target regions ← likely masker contributions
    ▼
PREFERRED-REGION WEIGHTING
    │  Body / Vocal / Presence / Articulation / Air
    ▼
MASKER ATTRIBUTION + SIGMOID DECISION
    │
    ▼
SUBTRACTIVE GAIN PROFILE
    │
    ▼
OPTIONAL PREDICTIVE RECONSTRUCTION CHECK
    │  complex-response scan + selective gain correction
    ▼
PER-CHANNEL RECONSTRUCTION
    │
    ▼
STEREO OUTPUT
```

### 1. The ERB analysis bank

MUSE uses a cascade of second-order low-pass sections whose cutoff frequencies are distributed along an ERB-rate axis. Adjacent low-pass outputs are differenced to form complementary analysis regions:

- the first region is the lowest low-pass output;
- each middle region is the difference between two neighbouring low-pass outputs;
- the final region is the input minus the last low-pass output.

With all region gains set to unity, these complementary components reconstruct the input to floating-point precision. This is a causal IIR analysis bank; the regions are not generated by an FFT/STFT window.

The selectable modes are 32, 64, 128, 256 and 512 analysis regions. Their centre frequencies are mapped to Bark for the masking model.

**Important terminology:** 512 analysis regions do not mean 512 independent physiological critical bands. They are numerical analysis channels distributed on an ERB scale. More regions provide a finer partition for this engine; they do not imply 512 separate biological filters in the ear.

### 2. The Bark-domain masking estimate

The engine maps each analysis-region centre frequency to Bark and evaluates an asymmetric spreading function:

\[
S(\Delta z)=15.81+7.5x-17.5\sqrt{1+x^2},\qquad x=\Delta z+0.474
\]

Here, \(\Delta z\) is the Bark-distance between a target region and a candidate masker. Contributions below **−55 dB** are omitted from the sparse tables.

For each preferred target region, MUSE estimates weighted energy arriving from other regions through that spreading function. It compares the target's own energy with the estimated masking energy, then passes the relationship through smooth logistic functions. This is a practical engineering approximation inspired by auditory-filter and masking concepts - not a complete physiological model of hearing.

### 3. Preferred perceptual regions

Five broad preference anchors are exposed to the user. Their centres are expressed in Bark:

| Control | Anchor centre | Intended emphasis |
|---|---:|---|
| Body | 4.8 Bark | Weight, body and lower-mid foundation |
| Vocal | 8.6 Bark | Vocal core and nearby formant region |
| Presence | 12.5 Bark | Presence and forward definition |
| Articulation | 16.3 Bark | Consonant/detail articulation |
| Air | 21.0 Bark | Upper-air region |

Each preference is shaped around its anchor with a Gaussian profile. **Focus Width** controls the width of those profiles. Overlapping preference regions combine into a continuous priority map instead of hard frequency borders.

These are spectral preference regions, not source labels. Their purpose is to tell the masking model what the user wants to keep perceptually prioritised.

### 4. Masker attribution and subtractive gain

After target regions have been weighted by preference, audibility and estimated maskedness, the engine attributes each target's masking contribution back to candidate masker regions. A candidate's contribution is normalized within the target's masking estimate, so the decision is based on relative contribution rather than merely on the fact that a region contains energy.

A sigmoid gate turns the resulting evidence into a gain target. The attenuation budget is controlled by Focus Amount and Maximum Reduction, with the latter capped at **9 dB per analysis region**. Energy Preference protects regions the user has marked as important.

The processor does not apply positive per-region gains: each region's gain is bounded at or below unity. This is an important property, but it does not by itself guarantee that the sum of the overlapping filter responses will also remain below unity. That reconstruction issue is what the optional guard addresses.

### 5. Stereo behaviour

MUSE processes the left and right channels independently by default.

- **Stereo Link = 0%:** each channel uses its own masking evidence and gain decisions.
- **Stereo Link = 100%:** the detector uses shared stereo evidence and a common gain curve.
- **Intermediate values:** local and linked attenuation targets are blended in dB.

Stereo Link controls how masking decisions are shared. It is not a stereo-width parameter and does not create a new Side signal.

## Predictive Reconstruction Guard

The v1.4.1 source introduces an optional reconstruction-response constraint, exposed in the editor as **Preemptive Anti-Boost**. It addresses a subtle consequence of MUSE's complementary IIR architecture: although no individual region is ever boosted, the complex responses of overlapping regions can add together constructively at some frequencies.

In other words, *subtractive gains do not automatically imply a subtractive total response*. A sufficiently uneven gain profile can create a small reconstructed-response peak even when every individual band gain is at or below 0 dB.

### What it measures

The guard evaluates the **complex frequency response of the complete reconstruction profile**, using the actual filter coefficients and the current set of per-region gains. It scans 4096 frequency intervals from DC to Nyquist (4097 evaluation points, including both endpoints) and records the largest response magnitude.

The internal prediction ceiling is **0.999 linear**, a small margin below unity. If the measured response is already below that ceiling, the profile is left untouched.

### How it corrects the profile

When the scan finds an overshoot, the correction is not immediately applied as a blanket output reduction. The algorithm first identifies which band responses are contributing positively to the magnitude at the measured peak. It then moves those gains down along a constrained correction direction and measures the reconstructed response again.

Only gains that contribute to the overshoot are reduced in this first stage; gains are never raised. If a selective correction is insufficient, the solver can fall back to a uniform scale of the whole gain profile and re-check the result. The fallback is deliberately secondary: it can reduce the overall level, whereas the first stage tries to preserve as much of the original attenuation shape as possible.

A correction is published only when the resulting profile passes the response check. If the solver cannot validate a candidate, it does not publish that candidate as a new corrected profile.

### Why this is a meaningful improvement

A simpler safeguard could respond to every suspected peak by lowering the entire signal. That would be safe in a crude sense, but it would also spend headroom when the actual response profile did not need it. MUSE instead examines the complex sum that the reconstruction filters will produce, finds the frequency at which the profile is most problematic, and starts by attenuating the bands that contribute to that particular peak.

This makes the intervention **profile-aware rather than merely level-aware**. It is designed to preserve the intended subtractive contour while reducing the risk of reconstruction-induced response overshoot. The global fallback remains available for cases where a local adjustment is not sufficient.

### Real-time scheduling

The dense response scan is computationally heavier than the ordinary masking decision. It therefore runs on a separate persistent correction service rather than being performed directly inside the audio callback.

- The service uses a coordinator and a helper worker to split the frequency scan into two ranges.
- It is enabled only when the system exposes at least **four logical processors** and the correction threads start successfully.
- Candidate submissions are rate-limited to at most one every **50 ms per channel**.
- The audio path polls for completed results without waiting for the correction worker. Until a new result is available, the currently active gain target remains in use.
- Enabling the guard starts from unity gains and crossfades back into the processed signal over approximately 20 ms.

The control is **off by default**. When the required worker service is unavailable, the editor reports that the feature is unavailable and disables the checkbox.

### What it can sound like - and what it cannot promise

The guard does not add saturation, clipping or a waveshaping stage. Its correction is subtractive: it only lowers gains. Nevertheless, an optional constraint can change the audible result, and there are several reasons to listen critically:

1. **Existing distortion can become easier to hear.** If MUSE reduces the material that was masking a clipped transient, a distorted harmonic or a rough recording edge, that defect may become more exposed. The guard has not necessarily created the distortion; it may have reduced the acoustic cover around it.
2. **The spectral balance can move.** Selective correction changes the relative attenuation of neighbouring regions. In difficult profiles this can make the result slightly darker, leaner or otherwise different from the unguarded contour. The uniform fallback can also lower the overall level.
3. **The correction follows an evolving profile asynchronously.** The candidate profile changes with the music, while the expensive reconstruction check is rate-limited and computed off the audio thread. During fast spectral changes, the active corrected target can briefly reflect an earlier candidate. This is a deliberate real-time trade-off, not look-ahead processing.
4. **Time-varying gains can still have audible consequences.** Smoothing reduces abrupt transitions, but fast or highly contrasting material can reveal changes in texture, transient emphasis or spectral motion. A reconstruction-response check does not eliminate every possible modulation artefact.

The most useful way to think about the guard is as a **reconstruction-shape constraint**, not a sound-quality enhancer. It can prevent certain gain profiles from producing a predicted response peak, but it cannot repair distortion already present in the source or guarantee that every output sample or true peak remains below a ceiling.

It is not a true-peak limiter, does not use oversampled waveform peak detection and does not provide a universal mathematical guarantee for every time-varying signal. Its prediction applies to the measured static gain profile on the scanned frequency grid.

## The controls

The plugin exposes **17 parameters**: 16 existing controls (including stepped choices) and one on/off toggle. Factory defaults are conservative starting points; every preset remains editable.

| Control | Range / choices | Factory default | Role |
|---|---|---:|---|
| Focus Amount | 0–100% | 42% | Overall strength of the attenuation allocation |
| Mask Sensitivity | 0–100% | 58% | How readily masking evidence activates reduction |
| Sigmoid Softness | 0–100% | 62% | Smoothness of masking and gain transitions |
| Maximum Reduction | 0–9 dB | 3.5 dB | Upper limit for per-region attenuation |
| Energy Preference | 0–100% | 72% | Strength of protection for preferred regions |
| Body | 0–100% | 22% | Priority around the Body anchor |
| Vocal | 0–100% | 62% | Priority around the Vocal anchor |
| Presence | 0–100% | 42% | Priority around the Presence anchor |
| Articulation | 0–100% | 25% | Priority around the Articulation anchor |
| Air | 0–100% | 8% | Priority around the Air anchor |
| Focus Width | 0.35–4.0 Bark | 1.35 Bark | Width of the preference profiles |
| Responsiveness | 0–100% | 72% | Power-envelope and gain-curve attack/release behaviour |
| Band Resolution | 32 / 64 / 128 / 256 / 512 | 64 | Number of ERB analysis regions |
| Stereo Link | 0–100% | 0% | Blend between independent and linked decisions |
| Detector Update | 250–1500 Hz | 1000 Hz | Requested masking-decision refresh rate |
| Worker Priority | Idle / Below Normal / Normal / Above Normal / Highest / Realtime | Above Normal | Priority control for MUSE worker threads |
| Preemptive Anti-Boost | Off / On | Off | Enables the predictive reconstruction-response constraint |

**Realtime** also raises the priority class of the host process to `REALTIME_PRIORITY_CLASS`, not only the MUSE worker threads. Use with caution.

### How to think about the main controls

- **Focus Amount** is the overall intervention amount. It is not output volume.
- **Mask Sensitivity** changes how readily the masking model treats evidence as actionable.
- **Energy Preference** changes how strongly selected target regions are protected from attenuation.
- **Focus Width** determines whether a preference is concentrated or spread over a broader spectral neighbourhood.
- **Responsiveness** changes the temporal envelope and gain smoothing; it does not set how often the detector runs.
- **Detector Update** controls how often new masking targets are calculated; it does not replace attack/release smoothing.
- **Band Resolution** changes analysis granularity and CPU cost. More regions are not automatically better for every source.
- **Preemptive Anti-Boost** enables the response-profile constraint described above. It is an optional safeguard, not a loudness or true-peak control.

## The presets

Preset names describe starting configurations, not automatic content recognition.

| Preset | Intended starting point | Resolution / detector |
|---|---|---:|
| Factory Default | Neutral, balanced starting point | 64 / 1000 Hz |
| Natural Balance | Gentle broad cleanup with strong energy preservation | 128 / 1250 Hz |
| Vocal Center | Preserve the vocal region and attenuate estimated maskers around it | 256 / 1250 Hz |
| Speech Intelligibility | Give more priority to formants and consonant detail | 256 / 1500 Hz |
| Presence + Air | Prioritise presence and upper articulation without a static high shelf | 256 / 1250 Hz |
| Warm Foundation | Prioritise body and lower-mid continuity | 128 / 1000 Hz |
| Dense Mix | Broad preference map for dense material | 512 / 750 Hz |
| Low CPU | Conservative reduced-cost configuration | 64 / 750 Hz |

A sensible way to explore is to begin with Natural Balance or Factory Default, then increase resolution before increasing Detector Update. The best setting depends on the host, block size, sample rate, processor, material and whether the reconstruction guard is enabled.

## Time, tick rate, attack and release

MUSE contains distinct time domains. They work together, but they are not interchangeable.

### Power-envelope timing

The per-region power envelope is updated on every audio sample. Responsiveness maps approximately between:

- attack: **7.0 ms → 1.5 ms**;
- release: **150 ms → 35 ms**.

These envelope constants are sample-rate based. They do not become faster merely because Detector Update is increased.

### Decision timing

Detector Update requests a target-decision cadence from 250 to 1500 Hz. The requested rate is converted into an integer sample stride:

```text
stride = round(sample_rate / requested_update_hz)
```

The stride is bounded to at least 32 samples and to a maximum corresponding to 250 Hz. Because the interval must be an integer number of samples, the effective rate is quantized.

Examples:

| Sample rate | Requested | Effective interval | Effective rate |
|---:|---:|---:|---:|
| 48 kHz | 1000 Hz | 48 samples | 1000 Hz |
| 48 kHz | 1500 Hz | 32 samples | 1500 Hz |
| 44.1 kHz | 1500 Hz | 32 samples | ≈1378 Hz |
| 192 kHz | 250 Hz | 768 samples | 250 Hz |

The GUI shows the requested value, while the engine uses the quantized interval.

### Gain smoothing

The gain attack cannot settle faster than the interval at which fresh targets are supplied. In simplified form:

```text
gain_attack_ms = max(1.5 ms,
                     0.8 × responsiveness_attack_ms,
                     decision_interval_ms)
```

Gain release remains time-based, with a minimum bound that also respects the decision interval. This avoids a gain curve racing ahead of stale decision data. It does not remove the sample-and-hold nature of the detector: a new change can wait up to one decision interval for the next target refresh.

The reconstruction guard has its own, slower scheduling cadence: it submits a candidate at most once every 50 ms per channel and consumes completed results asynchronously. Its cadence is independent of Detector Update.

## The parallel engine

MUSE uses bounded, persistent workers. It does not create a new thread for each sample, band or detector tick.

### Channel workers

Two persistent workers handle the sample-recursive channel paths:

- one worker owns the left-channel filter/envelope/gain/synthesis state;
- one worker owns the right-channel state.

The filter bank is recursive across time for a given channel, so consecutive samples from that channel remain in order.

### Decision workers

On systems exposing at least four logical processors, the plugin attempts to create four additional persistent decision workers - two associated with each channel worker. They are used for the 256- and 512-region decision calculations. At lower resolutions the decision work remains serial to avoid unnecessary task overhead.

The decision stage is split into independent ranges:

1. target-side statistics are calculated for disjoint target ranges;
2. masker-side evidence and gain assignment are calculated for disjoint masker ranges.

A transposed CSR spreading table makes the second phase masker-centric: each worker owns its own masker range and writes to disjoint evidence/gain positions. No atomic accumulation into shared masker cells is required.

### Reconstruction workers

When enabled and available, the reconstruction guard adds a persistent coordinator and helper thread. They divide the dense response scan into two frequency ranges. The audio path uses non-blocking result access; it does not wait for the full scan to finish.

### Block scheduling

At **Stereo Link = 0%**, the coordinator prepares a bounded control-snapshot schedule for a block segment, submits one whole-channel job to each channel worker, then waits for both. The detector still refreshes at the scheduled tick positions; it is not reduced to one decision per host block. A segment is bounded to at most 32,768 samples.

This removes the old host-callback wake/wait cycle at every decision tick. The decision workers still have internal phase barriers because the masker phase consumes the target phase's results.

At **Stereo Link above 0%**, the coordinated linked-detector path is retained rather than changing the timing semantics of the shared evidence calculation. Local decision work can still use decision workers at 256/512 regions, but the shared linked path remains more tightly coordinated.

### SIMD and denormal handling

The optional AVX1 kernels process eight 32-bit floating-point lanes per 256-bit vector for the filter-bank and power-envelope operations. Runtime dispatch checks CPU AVX support and the operating-system state required to use AVX safely.

There is deliberately no AVX2, FMA or AVX-512 requirement. A baseline scalar x64 path remains available when AVX1 is not usable.

The DSP also establishes **FTZ/DAZ** (Flush-To-Zero / Denormals-Are-Zero) while processing. Persistent workers set the mode for their own thread lifetime; host-owned callback threads use a scoped mode that restores the incoming MXCSR state before returning to the host. This avoids denormal slowdowns without permanently changing the host thread's floating-point environment.

## Reconstruction, response and signal integrity

The analysis bank is complementary: when all region gains are unity, the input is reconstructed to floating-point precision. With different region gains, the output is the complex sum of overlapping filter responses.

That distinction matters. Individual per-region gains are never greater than unity, but this fact alone does **not** prove that every possible combination of overlapping complex responses has a total magnitude at or below 0 dB at every frequency.

With the reconstruction guard disabled, MUSE retains the ordinary subtractive gain path. The regression suite checks representative engine-generated and deliberately varied gain profiles, but those tests are not a universal bound for every possible profile.

With the guard enabled, candidate profiles are measured on a dense 4096-interval frequency grid and selectively corrected toward a predicted peak magnitude no greater than **0.999 linear**. This is a constraint on the measured static reconstruction response, not a limiter on the rendered waveform. Time-varying gain trajectories and inter-sample true peaks remain outside that guarantee.

A resolution change resets the relevant filter state and crossfades back in over approximately 20 ms. This is a transition, not 20 ms of inserted audio latency. The VST reports zero plugin delay and uses a causal IIR processing path without look-ahead.

## Compatibility and requirements

- Windows x64.
- VST2-compatible host.
- Stereo float input/output.
- C++17 source build.
- AVX1 is optional; the scalar fallback is retained.
- The reconstruction guard requires at least four logical processors and successful startup of its worker service.
- Equalizer APO is the primary target host used during development.

The plugin does not expose a double-precision VST processing callback. The build workflow fetches the VST2 interface headers from [Xaymar/vst2sdk](https://github.com/Xaymar/vst2sdk) at tag `v0.4.0`; those headers are fetched during the build and are not copied into this repository.

## Installation and use with Equalizer APO

1. Build the repository through GitHub Actions, or use a compatible Windows x64 build of the plugin.
2. Download the workflow artifact containing `MUSE_Perceptual_Focus.dll`.
3. Place the DLL in the VST2 location used by your Equalizer APO VST host/configuration.
4. Rescan or restart the host so it loads the current DLL.
5. Start with Factory Default or Natural Balance. Set Stereo Link to 0% unless linked behaviour is specifically desired.
6. Increase resolution and Detector Update gradually while monitoring real-time CPU load and listening for dropouts.
7. Treat Preemptive Anti-Boost as an optional quality constraint. First establish a stable baseline, then compare it enabled and disabled at matched listening levels.

A practical high-resolution starting point is 256 regions at 1000–1250 Hz. 512 regions are available as an experimental maximum-resolution mode. The Dense Mix preset intentionally starts at 512 / 750 Hz; on a capable system, higher detector settings can be explored separately.

## Build from source

The repository intentionally stays small:

```text
.github/workflows/build.yml
muse_perceptual.cpp
README.md
```

GitHub Actions performs the Windows x64 build:

1. checks out the repository;
2. configures MSVC for x64;
3. fetches the VST2 interface headers;
4. compiles the optional AVX1 kernel object;
5. compiles and runs the DSP regression suite;
6. builds the VST2 DLL;
7. verifies PE32+ AMD64 and the `VSTPluginMain` export;
8. uploads `MUSE_Perceptual_Focus.dll` as an artifact.

All MSVC compile steps explicitly use `/utf-8`. Preset menu em dashes are represented by C++ universal character escapes (`\u2014`) so the labels do not depend on the Windows machine's active ANSI code page.

To run the core regression suite locally from an x64 Native Tools Command Prompt for Visual Studio:

```powershell
New-Item -ItemType Directory -Force build | Out-Null
cl /nologo /std:c++17 /O2 /W4 /permissive- /EHsc /utf-8 /c /DMUSE_AVX_KERNEL /arch:AVX muse_perceptual.cpp /Fo:build/muse_avx.obj
cl /nologo /std:c++17 /O2 /W4 /permissive- /EHsc /utf-8 /DMUSE_SELF_TEST muse_perceptual.cpp build/muse_avx.obj /Fe:build/muse_tests.exe
.\build\muse_tests.exe
```

The plugin DLL build additionally needs the fetched `vst.h` include directory and the Windows libraries shown in `.github/workflows/build.yml`.

## Validation and field notes

The v1.4.1 source's self-test harness currently reports **96 checks**. A local GCC C++17 build and run of the uploaded source completed with **96/96 checks passed** during this README update.

The suite covers:

- FTZ/DAZ activation and restoration, including worker-thread behaviour;
- all five analysis resolutions and unity reconstruction;
- CSR and transposed-CSR integrity;
- detector-rate quantization and attack/release timing;
- block/sample consistency and irregular host block sizes;
- serial/parallel decision parity and Stereo Link behaviour;
- selected complex-response profiles;
- dense response scanning and correction of alternating, smooth-notch and narrow-notch profiles at every supported resolution.

The portable `MUSE_SELF_TEST` harness validates DSP calculations and the deterministic response-correction routine. It does **not** replace a clean Windows MSVC build, a live VST host test or dedicated validation of the Win32 correction-service lifecycle and its real-time scheduling under load. Those should be checked by the repository's Windows build workflow and field testing.

Maintainer field reports from earlier MUSE revisions are system-specific observations, not universal performance guarantees or published benchmarks. Actual CPU use and scheduling depend on the host, block size, processor topology, background load, sample rate, resolution and whether the reconstruction guard is enabled.

## Known limitations

- This is a single-program self-masking approximation, not a source separator.
- ERB regions are analysis channels, not independent physiological critical bands.
- Bark spreading, target weighting, masker attribution and gain allocation are psychoacoustically motivated engineering heuristics, not a direct implementation of one published auditory model.
- The model does not reproduce all temporal, binaural, level-dependent or listener-specific masking effects.
- No global LUFS target, true-peak limiter, loudness normalizer or final output safety limiter is included.
- The reconstruction guard constrains a static predicted response profile on a finite frequency grid; it does not prove a ceiling for every time-varying waveform or inter-sample peak.
- Asynchronous guard updates can lag rapidly changing candidate profiles; the previous accepted target remains active until a new result is ready.
- 512 regions are computationally expensive and are not automatically the best choice for every source or host.
- Stereo Link above 0% retains the coordinated path; the block-batched independent path is most efficient at 0%.
- A requested Detector Update rate is quantized to integer sample intervals.
- A smoother subjective result is not proof that a signal is objectively safer, quieter or free from hearing risk.

## A note about listening level

MUSE is designed to make some forms of spectral competition less intrusive. A smoother presentation can make it tempting to turn the playback level up. MUSE does not measure sound pressure at the listening position and is **not** a hearing-protection device, loudness monitor or output limiter. Keep playback levels and exposure time under control independently of the plugin.

## Repository layout

```text
MUSE-Perceptual-Focus-VST/
├── .github/
│   └── workflows/
│       └── build.yml
├── muse_perceptual.cpp
└── README.md
```

The C++ source contains the baseline DSP/VST2 implementation, the optional AVX1 kernel and the regression-test harness, selected by compile-time definitions. The workflow builds the AVX1 object separately and links it into the Windows x64 VST2 DLL.

## Scientific context

MUSE uses established psychoacoustic ideas as foundations, then adds its own engineering heuristics for target preference, masker attribution and gain allocation. The references below support the auditory-filter and masking context; they should not be read as claiming that MUSE is a faithful implementation of either paper.

1. **Glasberg, B. R. & Moore, B. C. J. (1990).** “Derivation of auditory filter shapes from notched-noise data.” *Hearing Research*, 47(1–2), 103–138. [doi:10.1016/0378-5955(90)90170-T](https://doi.org/10.1016/0378-5955(90)90170-T). Experimental derivation of auditory-filter shapes and frequency-dependent selectivity.
2. **Schroeder, M. R., Atal, B. S. & Hall, J. L. (1979).** “Optimizing digital speech coders by exploiting masking properties of the human ear.” *Journal of the Acoustical Society of America*, 66, 1647–1652. [doi:10.1121/1.383662](https://doi.org/10.1121/1.383662). A foundational example of using auditory masking properties in signal-processing decisions.

The ERB-spaced filter bank and Bark-domain spreading are psychoacoustically motivated. The exact target curves, preference combination, normalized masker attribution, attenuation budget and reconstruction constraint are MUSE-specific engineering choices.

---

<p align="center">
  <strong>MUSE</strong><br>
  <em>Not every sound needs to be louder. Some sounds need a little more room.</em>
</p>
