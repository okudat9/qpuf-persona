# QPUF-Persona

Quantum-measurement-seeded, evolving AI personality.
**Exploratory research project — please read [Status & Limitations](#status--limitations).**

```cmd
python qpuf_persona.py init --name Aria --gps data/gps/ibm_kingston/gps_ibm_kingston_210153.json
python qpuf_persona.py chat --persona Aria
```

```
  Persona 'Aria' created (v1)
  GPS hash : 3f8a21c0b4d7e19f
  Backend  : ibm_kingston   Points: 32

  You: What's on your mind?
  Aria: There's a kind of beauty in things that resist easy explanation...
```

---

## What is QPUF-Persona?

It takes measurement data (GPS values) from a quantum device, reduces it to a
12-dimensional "personality vector", turns that into a natural-language system
prompt, and runs it on a local LLM (via Ollama). Feeding new quantum data later
**evolves** the persona by fusing the old and new vectors.

```
Quantum device (GPS measurement)
      |
  12-dim personality vector
      |
  natural-language system prompt
      |
  local LLM (Ollama)  ->  persona with character
```

The seed depends on a specific device and calibration state, so a given persona
is not exactly reproducible elsewhere. Whether the *quantum* origin actually
matters (versus any numbers with similar statistics) is an open question — see
Status & Limitations.

## Personality dimensions

GPS(tau) values are mapped to 12 dimensions by simple statistics:

| Dim | Trait | Derivation |
|---|---|---|
| 0 | valence | tanh(mean * 3) |
| 1 | arousal | RMS amplitude |
| 2 | persistence | autocorrelation lag-1 |
| 3 | volatility | standard deviation |
| 4 | curiosity | max absolute value |
| 5 | stability | 1 - std |
| 6 | rhythm | FFT peak ratio |
| 7 | depth | excess kurtosis |
| 8 | openness | histogram entropy |
| 9 | warmth | fraction of positive values |
| 10 | intensity | peak/RMS ratio |
| 11 | uniqueness | \|AC1\| (autocorrelation strength) |

## Setup

**Requirements**
- Python 3.9+
- [Ollama](https://ollama.com) running locally
- A GPS data file (samples included in `data/gps/`)

**Install**
```cmd
pip install numpy requests
ollama pull llama3.2
ollama serve
```

## Usage

**Create a persona from quantum data**
```cmd
python qpuf_persona.py init --name Aria --gps data/gps/ibm_kingston/gps_ibm_kingston_210153.json
```

**Chat**
```cmd
python qpuf_persona.py chat --persona Aria
```
Type `traits` during chat to inspect the current personality vector.

**Evolve with new data**
```cmd
python qpuf_persona.py evolve --persona Aria --gps data/gps/ibm_kingston/<other>.json
```
The old personality decays at `FUSION_DECAY=0.3`. If you pass GPS data that was
already used for this persona, `evolve` warns and asks for confirmation (it would
only re-apply the same fusion and inflate the version count). Pass `--force` to
skip the check.

**List / details**
```cmd
python qpuf_persona.py list
python qpuf_persona.py info --persona Aria
```

## GPS data format

```json
{
  "_gps_values": [-0.453, -0.362, -0.236, ...],
  "_source": "iqbell_pixels_210153",
  "_backend": "ibm_kingston"
}
```
Also accepted: a bare JSON array, or a CSV with one value per line.

## Browser console

`qpuf_persona_console.html` is a standalone browser UI with the same features
(**CHAT / INIT / EVOLVE / INFO / LIST**). Personas are saved in `localStorage`;
a sample "Aria" is loaded on first run; `EVOLVE` shows the same identical-data
warning as the CLI.

**Open it with the launcher** (one command — serves the folder and opens your browser):

```cmd
python serve.py
```
Opening the `.html` via `file://` (double-click) lets the browser block the
connection to Ollama, so CHAT won't work; `serve.py` serves it over
`http://localhost:8742` instead. (Manual equivalent: `python -m http.server 8742`,
then open `http://localhost:8742/qpuf_persona_console.html`.)

For CHAT, keep Ollama running (`ollama serve`). If the model still won't connect,
allow cross-origin requests before starting it:

```cmd
set OLLAMA_ORIGINS=*
ollama serve
```
(INIT / EVOLVE / LIST / INFO work without Ollama.)

## Evolve (fusion) formula

```
fused = (1 - decay) * vec_new + decay * vec_old      # clipped to [-1, 1]
delta = vec_new - vec_old                            # stored as "experience"
```

## Status & Limitations

This is an **exploratory research project, frozen in 2026**, published as-is.

- The central idea — that the **quantum** origin of the seed matters (rather than
  any numbers with similar statistics) — is **not established**.
- Personality results were **self-reported by the LLM**, so they are suggestive,
  not causal evidence.
- What would actually test it: (1) a **classical-surrogate control** (same-statistics
  classical vectors through the same pipeline); (2) a **vector on/off control**
  within one model; (3) **representation-level injection** in an open-weights model
  (prompt-level injection only tests the scalar values, not their origin).

If you can evaluate this — or show it is ordinary LLM variability — that result is
just as valuable. Issues and forks welcome.

## Files

```
qpuf_persona.py            Command-line tool
qpuf_persona_console.html  Browser UI
serve.py                   Launcher (serves the console + opens your browser)
data/gps/                  Sample GPS data (see data/gps/CATALOG.md)
personas/                  Sample personas (Aria, Kingston)
README.md / LICENSE
```

## Related work

Part of the Quantum-6502 series. Published:
- EEDT Protocol: https://doi.org/10.5281/zenodo.19029431
- Quantum-6502 OS: https://doi.org/10.5281/zenodo.19160835
- Bell Decay Clock: https://doi.org/10.5281/zenodo.19367565

## License

Non-commercial use only (research and education). See [LICENSE](LICENSE.txt).

*Takeshi Okuda / Osaka, Japan / GitHub: okudat9 / o93dice@gmail.com*
