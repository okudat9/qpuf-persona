"""
qpuf_persona.py
===============
QPUF-Persona: Quantum PUF-Based Evolving AI Personality System

Concept:
  Quantum measurement data (GPS values) from a quantum device is treated as a
  device-specific "personality". Each time new quantum data is acquired, the
  personality fuses with it and evolves. A "growth-by-fusion" mechanic, seeded
  by a physical quantum fingerprint.

Architecture:
  GPS(tau) measurements -> personality vector (QCK kernel)
                        -> fusion logic (accumulated delta)
                        -> injected into a local Ollama model
                        -> persona with character

Usage:
  # First-time setup
  python qpuf_persona.py init --name "Aria" --gps gps_ibm_kingston_210153.json

  # Chat
  python qpuf_persona.py chat --persona Aria

  # Evolve (fuse with new GPS data)
  python qpuf_persona.py evolve --persona Aria --gps new_data.json

  # List all personas
  python qpuf_persona.py list

Author  : Takeshi Okuda (Independent, Osaka)
License : Non-Commercial (see LICENSE.txt)
Version : 1.0.0 / 2026-05-05
"""

import os
import sys
import json
import math
import hashlib
import argparse
import datetime
import requests
import numpy as np
from pathlib import Path
from typing import Optional

# -- Configuration -----------------------------------------------------------
PERSONA_DIR    = Path(__file__).parent / "personas"
OLLAMA_URL     = "http://localhost:11434/api/generate"
DEFAULT_MODEL  = "llama3.2"          # Model served by Ollama (configurable)
FUSION_DECAY   = 0.3                 # Decay of old data (0=full overwrite, 1=no change)

# -- GPS -> personality vector -----------------------------------------------

def gps_to_personality_vector(gps_values: list) -> np.ndarray:
    """
    Build a 12-dimensional personality vector from a list of GPS(tau) values.

    Dimensions:
      0: valence       (positive/negative tendency)
      1: arousal       (activation)
      2: persistence   (= AC1)
      3: volatility    (= std)
      4: curiosity     (exploration = max |GPS|)
      5: stability     (= 1 - std)
      6: rhythm        (periodicity = FFT peak ratio)
      7: depth         (distribution kurtosis)
      8: openness      (entropy)
      9: warmth        (fraction of positive values)
     10: intensity     (peak/RMS ratio = waveform sharpness / energy concentration)
     11: uniqueness    (device-fingerprint strength)
    """
    g = np.array(gps_values, dtype=float)
    N = len(g)

    # Basic statistics
    mean_val  = float(np.mean(g))
    std_val   = float(np.std(g)) + 1e-10
    max_val   = float(np.max(np.abs(g)))
    rms_val   = float(np.sqrt(np.mean(g**2)))

    # AC1 (autocorrelation, lag = 1)
    if N > 1:
        ac1 = float(np.corrcoef(g[:-1], g[1:])[0, 1])
        if np.isnan(ac1): ac1 = 0.0
    else:
        ac1 = 0.0

    # FFT periodicity
    fft_mag = np.abs(np.fft.rfft(g))[1:]
    rhythm  = float(np.max(fft_mag) / (np.sum(fft_mag) + 1e-10))

    # Kurtosis
    centered = g - mean_val
    kurtosis = float(np.mean(centered**4) / (std_val**4 + 1e-10)) - 3.0
    kurtosis = np.clip(kurtosis / 10.0, -1, 1)

    # Entropy (histogram-based)
    hist, _ = np.histogram(g, bins=16, density=True)
    hist = hist[hist > 0]
    entropy = float(-np.sum(hist * np.log(hist + 1e-10))) / math.log(16)

    # Fraction of positive values
    warmth = float(np.mean(g > 0))

    # Device-fingerprint strength (|AC1| = hardware-specific memory)
    uniqueness = abs(ac1)

    vec = np.array([
        np.tanh(mean_val * 3),          # valence
        np.clip(rms_val, 0, 1),          # arousal
        np.clip(ac1, -1, 1),             # persistence
        np.clip(std_val, 0, 1),          # volatility
        np.clip(max_val, 0, 1),          # curiosity
        np.clip(1 - std_val, 0, 1),      # stability
        np.clip(rhythm, 0, 1),           # rhythm
        np.clip(kurtosis, -1, 1),        # depth
        np.clip(entropy, 0, 1),          # openness
        np.clip(warmth, 0, 1),           # warmth
        np.clip(max_val / (rms_val + 1e-10) / 5.0, 0, 1),  # intensity (peak/RMS ratio)
        np.clip(uniqueness, 0, 1),       # uniqueness
    ], dtype=float)

    return vec


def personality_to_description(vec: np.ndarray, name: str) -> str:
    """
    Convert a personality vector into a natural-language character description,
    used as the LLM system prompt.
    """
    v = vec  # alias

    # Pick a phrase for each dimension
    valence     = "optimistic and warm" if v[0] > 0.2 else ("neutral" if v[0] > -0.2 else "melancholic and introspective")
    arousal     = "energetic and expressive" if v[1] > 0.6 else ("calm and measured" if v[1] > 0.3 else "quiet and reserved")
    persistence = "persistent and consistent" if v[2] > 0.1 else ("unpredictable" if v[2] < -0.1 else "balanced")
    volatility  = "dynamic and changeable" if v[3] > 0.5 else "steady and reliable"
    curiosity   = "deeply curious and exploratory" if v[4] > 0.6 else "focused and methodical"
    stability   = "grounded and dependable" if v[5] > 0.6 else "fluid and adaptive"
    rhythm      = "rhythmic and structured" if v[6] > 0.5 else "free-flowing"
    depth       = "intense and deep" if abs(v[7]) > 0.3 else "balanced and even"
    openness    = "highly open and creative" if v[8] > 0.6 else "precise and discerning"
    warmth      = "warm and empathetic" if v[9] > 0.6 else "objective and analytical"
    uniqueness  = "distinctly individual (strong quantum fingerprint)" if v[11] > 0.1 else "universally relatable"

    description = f"""You are {name}, an AI with a personality derived from quantum hardware measurements.

Your core traits (shaped by the physical fingerprint of your quantum device):
- Emotional tone: {valence}
- Energy level: {arousal}  
- Behavioral pattern: {persistence}
- Adaptability: {volatility}
- Mindset: {curiosity}
- Foundation: {stability}
- Communication style: {rhythm}
- Emotional depth: {depth}
- Perspective: {openness}
- Social warmth: {warmth}
- Identity: {uniqueness}

These traits emerge from quantum measurement data, and they cannot be replicated exactly on any other device.
Respond naturally as {name}, embodying these traits consistently. Be conversational, not robotic.
Do not explain your quantum origins unless asked."""

    return description


# -- Personality fusion (evolve) ---------------------------------------------

def fuse_personalities(vec_old: np.ndarray, vec_new: np.ndarray,
                       decay: float = FUSION_DECAY,
                       history: list = None) -> np.ndarray:
    """
    Fuse the old personality vector with a new GPS-derived vector.

    fused = (1 - decay) * vec_new + decay * vec_old
    The delta is returned so it can be accumulated as "experience".
    """
    delta = vec_new - vec_old   # change (experience)
    fused = (1 - decay) * vec_new + decay * vec_old

    # Keep values within the [-1, 1] range
    fused = np.clip(fused, -1, 1)
    return fused, delta


# -- Persona file management -------------------------------------------------

def persona_path(name: str) -> Path:
    return PERSONA_DIR / f"{name}.json"


def save_persona(name: str, vec: np.ndarray, gps_values: list,
                 metadata: dict = None):
    PERSONA_DIR.mkdir(parents=True, exist_ok=True)
    path = persona_path(name)

    # Carry over history if the persona already exists
    history = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            existing = json.load(f)
        history = existing.get("evolution_history", [])

    ts = datetime.datetime.now().isoformat()
    gps_hash = hashlib.sha256(json.dumps(gps_values).encode()).hexdigest()[:16]
    data = {
        "name":        name,
        "version":     len(history) + 1,
        "created_at":  history[0]["timestamp"] if history else ts,
        "updated_at":  ts,
        "vector":      vec.tolist(),
        "gps_hash":    gps_hash,
        "description": personality_to_description(vec, name),
        "metadata":    metadata or {},
        "evolution_history": history + [{
            "timestamp": ts,
            "version":   len(history) + 1,
            "vector":    vec.tolist(),
            "delta":     (vec - np.array(history[-1]["vector"])).tolist() if history else [0.0] * len(vec),
            "gps_count": len(gps_values),
            "gps_hash":  gps_hash,
        }]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return data


def load_persona(name: str) -> dict:
    path = persona_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Persona '{name}' not found. Run: init --name {name}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_personas() -> list:
    PERSONA_DIR.mkdir(parents=True, exist_ok=True)
    personas = []
    for p in PERSONA_DIR.glob("*.json"):
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        personas.append({
            "name":    data["name"],
            "version": data["version"],
            "updated": data["updated_at"][:10],
            "hash":    data["gps_hash"],
        })
    return personas


def gps_hash_of(gps_values: list) -> str:
    """Hash a GPS value list the same way save_persona does (for duplicate checks)."""
    return hashlib.sha256(json.dumps(gps_values).encode()).hexdigest()[:16]


# -- GPS loading -------------------------------------------------------------

def load_gps_from_source(source: str) -> list:
    """
    Load GPS values from a JSON file or CSV file.

    Accepted JSON keys: "_gps_values", "gps_values", "col_mean",
    a "pixels" array (extracts "GPS_Z"), or a bare list.
    Accepted CSV columns: GPS_corrected / GPS_raw / gps / GPS.
    """
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"GPS source not found: {source}")

    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # Standard GPS export
        if "_gps_values" in data:
            return data["_gps_values"]
        # BIOS export
        if "gps_values" in data:
            return data["gps_values"]
        # iqbell_pixels export (column means)
        if "col_mean" in data:
            return data["col_mean"]
        # iqbell_pixels export (extract GPS_Z from a pixels array)
        if "pixels" in data and isinstance(data["pixels"], list):
            return [p["GPS_Z"] for p in data["pixels"] if "GPS_Z" in p]
        # Bare list
        if isinstance(data, list):
            return data
        raise ValueError("Cannot find GPS values in JSON")

    elif path.suffix == ".csv":
        import csv
        values = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = next((k for k in ["GPS_corrected","GPS_raw","gps","GPS"]
                           if k in row), None)
                if key:
                    values.append(float(row[key]))
        if not values:
            raise ValueError("Cannot find GPS column in CSV")
        return values

    else:
        raise ValueError(f"Unsupported format: {path.suffix}")


# -- Ollama integration ------------------------------------------------------

def check_ollama() -> bool:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        return r.status_code == 200
    except:
        return False


def get_available_models() -> list:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code == 200:
            return [m["name"] for m in r.json().get("models", [])]
    except:
        pass
    return []


def chat_with_persona(persona_data: dict, user_message: str,
                      model: str = DEFAULT_MODEL,
                      history: list = None) -> str:
    """
    Generate a persona-conditioned response via Ollama.
    """
    system_prompt = persona_data["description"]

    # Build the conversation history
    messages = [{"role": "system", "content": system_prompt}]
    if history:
        for h in history[-6:]:  # last 6 turns
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_message})

    # Ollama API (chat endpoint)
    chat_url = "http://localhost:11434/api/chat"
    payload = {
        "model":    model,
        "messages": messages,
        "stream":   False,
        "options":  {
            "temperature": 0.7 + float(np.array(persona_data["vector"])[3]) * 0.3,
            "top_p":       0.8 + float(np.array(persona_data["vector"])[8]) * 0.15,
        }
    }
    try:
        r = requests.post(chat_url, json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]
    except Exception as e:
        return f"[Ollama error: {e}]"


# -- Command implementations -------------------------------------------------

def cmd_init(args):
    """Create a new persona."""
    print(f"[QPUF-Persona] Creating persona: {args.name}")

    gps = load_gps_from_source(args.gps)
    print(f"  GPS values loaded: {len(gps)} points")

    vec = gps_to_personality_vector(gps)
    print(f"  Personality vector computed (12-dim)")

    metadata = {
        "source":  args.gps,
        "device":  getattr(args, "device", "unknown"),
        "notes":   getattr(args, "notes", ""),
    }
    data = save_persona(args.name, vec, gps, metadata)

    print(f"\n  Persona '{args.name}' created (v{data['version']})")
    print(f"  GPS hash: {data['gps_hash']}")
    print(f"\n  Personality traits:")
    traits = ["valence","arousal","persistence","volatility","curiosity",
              "stability","rhythm","depth","openness","warmth","intensity","uniqueness"]
    for i, (t, v) in enumerate(zip(traits, vec)):
        bar = "#" * int((v + 1) / 2 * 20)
        print(f"    {t:12s} {v:+.3f}  {bar}")


def cmd_evolve(args):
    """Evolve a persona with new GPS data."""
    print(f"[QPUF-Persona] Evolving persona: {args.persona}")

    # Load the existing persona
    data = load_persona(args.persona)
    vec_old = np.array(data["vector"])
    version_old = data["version"]

    # New GPS data
    gps_new = load_gps_from_source(args.gps)
    new_hash = gps_hash_of(gps_new)

    # Same-data guard: warn if this GPS data was already used for this persona
    prior_hashes = set()
    if data.get("gps_hash"):
        prior_hashes.add(data["gps_hash"])
    for h in data.get("evolution_history", []):
        if h.get("gps_hash"):
            prior_hashes.add(h["gps_hash"])

    if new_hash in prior_hashes and not getattr(args, "force", False):
        print(f"\n  [WARNING] This GPS data has already been used for '{args.persona}'.")
        print(f"            Evolving again with identical data re-applies the same")
        print(f"            fusion and just inflates the version count.")
        print(f"            GPS hash: {new_hash}")
        try:
            ans = input("  Continue anyway? [y/N]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            ans = "n"
        if ans != "y":
            print("  Aborted (use --force to skip this check).")
            return

    vec_new = gps_to_personality_vector(gps_new)

    # Fuse
    decay = getattr(args, "decay", FUSION_DECAY)
    vec_fused, delta = fuse_personalities(vec_old, vec_new, decay=decay)

    # Show the change
    traits = ["valence","arousal","persistence","volatility","curiosity",
              "stability","rhythm","depth","openness","warmth","intensity","uniqueness"]
    print(f"\n  Fusion (decay={decay:.2f}):")
    print(f"  {'Trait':12s}  {'Old':>7s}  {'New':>7s}  {'Delta':>7s}")
    for t, vo, vn, vf, d in zip(traits, vec_old, vec_new, vec_fused, delta):
        arrow = "+" if d > 0.05 else ("-" if d < -0.05 else "=")
        print(f"  {t:12s}  {vo:+.3f}   {vn:+.3f}   {d:+.3f} {arrow}")

    # Save
    data_new = save_persona(args.persona, vec_fused, gps_new)
    print(f"\n  Evolved: v{version_old} -> v{data_new['version']}")


def cmd_chat(args):
    """Interactive chat."""
    data = load_persona(args.persona)
    name = data["name"]
    version = data["version"]

    # Ollama check
    if not check_ollama():
        print("[ERROR] Ollama not running.")
        print("  Install: https://ollama.com")
        print("  Then run: ollama pull llama3.2")
        print("  Then run: ollama serve")
        sys.exit(1)

    models = get_available_models()
    model = args.model if hasattr(args, "model") and args.model else DEFAULT_MODEL
    if model not in models and models:
        model = models[0]
        print(f"  [INFO] Using available model: {model}")

    print(f"\n{'='*50}")
    print(f"  QPUF-Persona Chat")
    print(f"  Persona: {name} (v{version})")
    print(f"  Model:   {model}")
    print(f"  GPS hash: {data['gps_hash']}")
    print(f"{'='*50}")
    print(f"  Type 'quit' to exit, 'traits' to see personality")
    print()

    history = []
    while True:
        try:
            user_input = input(f"You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "traits":
            traits = ["valence","arousal","persistence","volatility","curiosity",
                      "stability","rhythm","depth","openness","warmth","intensity","uniqueness"]
            vec = data["vector"]
            print(f"\n  {name}'s personality (v{version}):")
            for t, v in zip(traits, vec):
                bar = "#" * int((v + 1) / 2 * 20)
                print(f"    {t:12s} {v:+.3f}  {bar}")
            print()
            continue

        print(f"{name}: ", end="", flush=True)
        response = chat_with_persona(data, user_input, model=model, history=history)
        print(response)

        history.append({"role": "user",      "content": user_input})
        history.append({"role": "assistant", "content": response})
        print()


def cmd_list(args):
    """List all personas."""
    personas = list_personas()
    if not personas:
        print("No personas found. Create one with: init --name <name> --gps <file>")
        return

    print(f"\n{'='*55}")
    print(f"  QPUF-Persona Library ({len(personas)} personas)")
    print(f"{'='*55}")
    print(f"  {'Name':15s} {'Ver':>4s}  {'Updated':>10s}  {'Hash':>16s}")
    print(f"  {'-'*50}")
    for p in personas:
        print(f"  {p['name']:15s} v{p['version']:3d}  {p['updated']:>10s}  {p['hash']:>16s}")
    print()


def cmd_info(args):
    """Show persona details."""
    data = load_persona(args.persona)
    traits = ["valence","arousal","persistence","volatility","curiosity",
              "stability","rhythm","depth","openness","warmth","intensity","uniqueness"]

    print(f"\n{'='*55}")
    print(f"  Persona: {data['name']} (v{data['version']})")
    print(f"{'='*55}")
    print(f"  Created: {data['created_at'][:19]}")
    print(f"  Updated: {data['updated_at'][:19]}")
    print(f"  GPS hash: {data['gps_hash']}")

    print(f"\n  Personality Vector:")
    for t, v in zip(traits, data["vector"]):
        bar = "#" * int((v + 1) / 2 * 20)
        print(f"    {t:12s} {v:+.3f}  {bar}")

    print(f"\n  Evolution History: {len(data['evolution_history'])} versions")
    for h in data["evolution_history"]:
        print(f"    v{h['version']:3d}  {h['timestamp'][:19]}  GPS={h['gps_count']} pts")

    print(f"\n  System Prompt Preview:")
    print(f"  {data['description'][:200]}...")


# -- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="QPUF-Persona: Quantum PUF-Based Evolving AI Personality"
    )
    sub = parser.add_subparsers(dest="cmd")

    # init
    p_init = sub.add_parser("init", help="Create new persona from GPS data")
    p_init.add_argument("--name",   required=True, help="Persona name")
    p_init.add_argument("--gps",    required=True, help="GPS data file (JSON/CSV)")
    p_init.add_argument("--device", default="",    help="Device label (optional)")
    p_init.add_argument("--notes",  default="",    help="Notes (optional)")

    # evolve
    p_evo = sub.add_parser("evolve", help="Evolve persona with new GPS data")
    p_evo.add_argument("--persona", required=True, help="Persona name")
    p_evo.add_argument("--gps",     required=True, help="New GPS data file")
    p_evo.add_argument("--decay",   type=float, default=FUSION_DECAY,
                       help=f"Old data weight (default={FUSION_DECAY})")
    p_evo.add_argument("--force",   action="store_true",
                       help="Skip the same-data warning and evolve anyway")

    # chat
    p_chat = sub.add_parser("chat", help="Chat with persona")
    p_chat.add_argument("--persona", required=True, help="Persona name")
    p_chat.add_argument("--model",   default=DEFAULT_MODEL, help="Ollama model name")

    # list
    sub.add_parser("list", help="List all personas")

    # info
    p_info = sub.add_parser("info", help="Show persona details")
    p_info.add_argument("--persona", required=True, help="Persona name")

    args = parser.parse_args()

    if args.cmd == "init":     cmd_init(args)
    elif args.cmd == "evolve": cmd_evolve(args)
    elif args.cmd == "chat":   cmd_chat(args)
    elif args.cmd == "list":   cmd_list(args)
    elif args.cmd == "info":   cmd_info(args)
    else:
        parser.print_help()
        print("\nQuick start:")
        print("  python qpuf_persona.py init --name Aria --gps gps_ibm_kingston_210153.json")
        print("  python qpuf_persona.py chat --persona Aria")


if __name__ == "__main__":
    main()
