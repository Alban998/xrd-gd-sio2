"""XRD Bruker (TXT) batch analysis for Gd:SiO2.

Ce script charge automatiquement des fichiers XRD Bruker exportés en .txt,
nettoie l'en-tête, extrait Theta depuis le nom de fichier, produit plusieurs
visualisations, détecte les principaux pics (position, hauteur, largeur/FWHM),
calcule un indicateur de rapport signal/bruit (SNR), construit une heatmap 2D
(Theta incident vs 2θ), et exporte les données nettoyées.

Usage (PowerShell / Windows) :
    python xrd_analysis.py --input-dir .

Le script crée :
    - ./cleaned_csv/  (CSVs nettoyés + résumés)
    - ./plots/        (PNGs haute résolution)
    - ./interactive/  (HTML Plotly si --interactive et plotly installé)

Dépendances : numpy, pandas, matplotlib
Optionnelles (fortement conseillées pour l'analyse de pics) : scipy
Optionnelles (interactif) : plotly

Notes SNR (simple & robuste) :
    - On estime le bruit via MAD du résidu (signal - signal_lissé) avec
      un lissage Savitzky-Golay.
    - Le signal est défini comme (max - percentile10) sur la plage.

Auteur : généré par GitHub Copilot (GPT-5.2)
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Configuration de plotting
# -----------------------------
plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams["figure.figsize"] = (12, 8)


# -----------------------------
# Structures de données
# -----------------------------
@dataclass(frozen=True)
class ScanId:
    """Identifiant d'un scan (Theta + étiquette)."""

    label: str  # ex: "1°" ou "T"
    theta_deg: Optional[float]  # None pour les scans non numériques (ex: T)


@dataclass
class XrdScan:
    """Données XRD + métadonnées utiles."""

    scan_id: ScanId
    file_path: Path
    meta: Dict[str, str]
    df: pd.DataFrame  # colonnes: 2Theta, Intensity


# -----------------------------
# Lecture fichiers Bruker
# -----------------------------
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def _safe_open_text(path: Path):
    """Ouvre un fichier texte avec fallback d'encodage.

    Bruker exporte parfois en encodage compatible ASCII/Latin-1.
    On tente UTF-8, puis Latin-1.
    """

    try:
        return open(path, "r", encoding="utf-8")
    except UnicodeDecodeError:
        return open(path, "r", encoding="latin-1")


def parse_theta_from_filename(file_path: Path) -> ScanId:
    """Extrait Theta depuis le nom de fichier.

    Exemples attendus :
        "Gd_SiO2 1_Theta_2-Theta.txt"  -> label "1°", theta_deg 1.0
        "Gd_SiO2 T_Theta_2-Theta.txt"  -> label "T",  theta_deg None

    Si le pattern n'est pas reconnu, on garde le stem comme label.
    """

    name = file_path.name

    # Pattern principal : espace puis (digits ou T) puis _Theta
    # NB: on autorise aussi des variantes comme "... 1_Theta_..." sans espace.
    m = re.search(r"(?:\s|^)(?P<theta>(?:\d+(?:\.\d+)?)|T)_Theta", name)
    if not m:
        return ScanId(label=file_path.stem, theta_deg=None)

    theta_token = m.group("theta")
    if theta_token.upper() == "T":
        return ScanId(label="T", theta_deg=None)

    try:
        theta_val = float(theta_token)
        # format d'étiquette (évite 1.0°)
        if theta_val.is_integer():
            label = f"{int(theta_val)}°"
        else:
            label = f"{theta_val:g}°"
        return ScanId(label=label, theta_deg=theta_val)
    except ValueError:
        return ScanId(label=theta_token, theta_deg=None)


def read_bruker_xrd_txt(file_path: Path) -> XrdScan:
    """Lit un fichier XRD Bruker .txt (en-tête * + lignes #) en DataFrame.

    Format observé :
        - Beaucoup de lignes commençant par '*'
        - Quelques lignes '#key=value'
        - Puis des lignes numériques : "2Theta<TAB>Intensity"

    Retour : XrdScan avec df colonnes ["2Theta", "Intensity"] (float).
    """

    meta: Dict[str, str] = {}
    data_2theta: List[float] = []
    data_intensity: List[float] = []

    scan_id = parse_theta_from_filename(file_path)

    with _safe_open_text(file_path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            # En-tête Bruker
            if line.startswith("*"):
                continue

            # Métadonnées : #key=value
            if line.startswith("#"):
                if "=" in line:
                    key, val = line[1:].split("=", 1)
                    meta[key.strip()] = val.strip()
                continue

            # Données : 2Theta intensity (séparateur whitespace / tab)
            parts = line.split()
            if len(parts) < 2:
                continue

            # Validation légère (évite d'absorber des lignes non numériques)
            if not (_FLOAT_RE.match(parts[0]) and _FLOAT_RE.match(parts[1])):
                continue

            try:
                data_2theta.append(float(parts[0]))
                data_intensity.append(float(parts[1]))
            except ValueError:
                continue

    if not data_2theta:
        raise ValueError(f"Aucune donnée numérique détectée dans {file_path}")

    df = pd.DataFrame({"2Theta": np.array(data_2theta), "Intensity": np.array(data_intensity)})

    # S'assure d'un tri croissant en 2Theta (au cas où)
    df = df.sort_values("2Theta", ignore_index=True)

    return XrdScan(scan_id=scan_id, file_path=file_path, meta=meta, df=df)


def discover_xrd_files(input_dir: Path, pattern: str = "*.txt") -> List[Path]:
    """Liste les fichiers XRD à analyser."""

    files = sorted(input_dir.glob(pattern))
    # Filtre doux : on vise les fichiers contenant "_Theta_2-Theta" (typique Bruker)
    candidates = [p for p in files if "_Theta_2-Theta" in p.name]
    return candidates if candidates else files


# -----------------------------
# Outils analyse (pics / SNR)
# -----------------------------

def robust_mad_sigma(x: np.ndarray) -> float:
    """Estime sigma via MAD (robuste)."""

    x = np.asarray(x)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return float(1.4826 * mad) if mad > 0 else float(np.std(x))


def choose_odd_window(n: int, target: int) -> int:
    """Choisit une taille de fenêtre impaire <= n."""

    w = int(target)
    if w % 2 == 0:
        w += 1
    w = min(w, n if n % 2 == 1 else n - 1)
    return max(w, 5)


def compute_snr(two_theta: np.ndarray, intensity: np.ndarray) -> Tuple[float, float, float]:
    """Calcule un SNR simple : (signal_amplitude / sigma_bruit).

    Retourne : (snr, signal_amp, noise_sigma)
    """

    intensity = np.asarray(intensity, dtype=float)

    # Lissage léger pour estimer le bruit (résidu)
    noise_sigma = np.nan
    try:
        from scipy.signal import savgol_filter

        w = choose_odd_window(len(intensity), target=101)
        smooth = savgol_filter(intensity, window_length=w, polyorder=3)
        resid = intensity - smooth
        noise_sigma = robust_mad_sigma(resid)
    except Exception:
        # Fallback sans scipy
        resid = intensity - pd.Series(intensity).rolling(window=25, center=True).median().to_numpy()
        resid = resid[np.isfinite(resid)]
        noise_sigma = robust_mad_sigma(resid) if resid.size else float(np.std(intensity))

    # Signal : max au-dessus d'un fond estimé par le 10e percentile
    baseline = float(np.percentile(intensity, 10))
    signal_amp = float(np.max(intensity) - baseline)

    snr = float(signal_amp / noise_sigma) if noise_sigma > 0 else float("inf")
    return snr, signal_amp, float(noise_sigma)


def detect_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    *,
    max_peaks: int = 15,
    min_distance_deg: float = 0.20,
    prominence_sigma: float = 5.0,
) -> pd.DataFrame:
    """Détecte les principaux pics (position, hauteur, FWHM).

    Paramètres :
        - max_peaks : nombre de pics max reportés
        - min_distance_deg : distance minimale entre pics (en degrés 2θ)
        - prominence_sigma : seuil de prominence en multiples de sigma_bruit

    Retour : DataFrame avec colonnes
        [peak_index, two_theta, height, prominence, fwhm_deg]

    Note : requiert SciPy pour la largeur (FWHM) ; si SciPy absent, fwhm_deg sera NaN.
    """

    two_theta = np.asarray(two_theta, dtype=float)
    intensity = np.asarray(intensity, dtype=float)

    # Pas en 2Theta (typiquement 0.02°)
    step = float(np.median(np.diff(two_theta)))
    min_distance_pts = max(1, int(round(min_distance_deg / step)))

    # Estimation bruit
    _, _, noise_sigma = compute_snr(two_theta, intensity)
    min_prom = float(prominence_sigma * noise_sigma)

    try:
        from scipy.signal import find_peaks, peak_widths

        peaks, props = find_peaks(intensity, distance=min_distance_pts, prominence=min_prom)
        if peaks.size == 0:
            return pd.DataFrame(columns=["peak_index", "two_theta", "height", "prominence", "fwhm_deg"])

        # Largeur à mi-hauteur (rel_height=0.5 => FWHM)
        widths, width_heights, left_ips, right_ips = peak_widths(intensity, peaks, rel_height=0.5)
        fwhm_deg = widths * step

        out = pd.DataFrame(
            {
                "peak_index": peaks.astype(int),
                "two_theta": two_theta[peaks],
                "height": intensity[peaks],
                "prominence": props.get("prominences", np.full_like(peaks, np.nan, dtype=float)),
                "fwhm_deg": fwhm_deg,
            }
        )

    except Exception:
        # Fallback sans SciPy : détection très simple (pas de FWHM)
        # On garde un comportement raisonnable plutôt que d'échouer.
        y = intensity
        dy = np.diff(y)
        # maxima locaux : dy change de signe + -> -
        peaks = np.where((np.hstack([dy, 0]) < 0) & (np.hstack([0, dy]) > 0))[0]
        if peaks.size == 0:
            return pd.DataFrame(columns=["peak_index", "two_theta", "height", "prominence", "fwhm_deg"])

        out = pd.DataFrame(
            {
                "peak_index": peaks.astype(int),
                "two_theta": two_theta[peaks],
                "height": intensity[peaks],
                "prominence": np.nan,
                "fwhm_deg": np.nan,
            }
        )

    # Tri par prominence (si dispo), sinon par hauteur
    sort_col = "prominence" if out["prominence"].notna().any() else "height"
    out = out.sort_values(sort_col, ascending=False, ignore_index=True)

    if len(out) > max_peaks:
        out = out.iloc[:max_peaks].copy()

    # Tri final croissant en 2θ pour lecture facile
    out = out.sort_values("two_theta", ignore_index=True)
    return out


# -----------------------------
# Exports
# -----------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_scan_csv(scan: XrdScan, out_dir: Path) -> Path:
    """Sauvegarde un CSV nettoyé pour un scan."""

    ensure_dir(out_dir)
    out_name = f"{scan.file_path.stem}__clean.csv"
    out_path = out_dir / out_name

    # Ajoute colonnes utiles
    df = scan.df.copy()
    df["Theta_label"] = scan.scan_id.label
    df["Theta_deg"] = scan.scan_id.theta_deg

    df.to_csv(out_path, index=False)
    return out_path


def build_intensity_matrix(scans: List[XrdScan]) -> Tuple[np.ndarray, np.ndarray, List[ScanId]]:
    """Construit une matrice I[scan, i] alignée sur une grille 2θ commune.

    Hypothèse : tous les scans ont la même grille (5 -> 80, pas 0.02).
    Si ce n'est pas strictement vrai, on interpole sur la grille du premier scan.

    Retour : (two_theta_grid, intensity_matrix, scan_ids_sorted)
    """

    if not scans:
        raise ValueError("Aucun scan fourni")

    # Ordonne : d'abord les Theta numériques, puis les non numériques (ex: T) à la fin
    numeric = [s for s in scans if s.scan_id.theta_deg is not None]
    non_numeric = [s for s in scans if s.scan_id.theta_deg is None]
    numeric_sorted = sorted(numeric, key=lambda s: float(s.scan_id.theta_deg))
    scan_sorted = numeric_sorted + sorted(non_numeric, key=lambda s: s.scan_id.label)

    base = scan_sorted[0].df
    grid = base["2Theta"].to_numpy()

    mat = []
    for scan in scan_sorted:
        x = scan.df["2Theta"].to_numpy()
        y = scan.df["Intensity"].to_numpy()

        if len(x) == len(grid) and np.allclose(x, grid, rtol=0, atol=1e-9):
            yi = y
        else:
            yi = np.interp(grid, x, y)
        mat.append(yi)

    return grid, np.vstack(mat), [s.scan_id for s in scan_sorted]


# -----------------------------
# Visualisations
# -----------------------------

def plot_overlay(scans: List[XrdScan], out_path: Path, *, xlim: Tuple[float, float] = (5, 80), dpi: int = 300) -> None:
    """Toutes les courbes superposées."""

    fig, ax = plt.subplots(figsize=(14, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(scans)))

    # ordonne d'une manière stable
    scans_plot = sorted(scans, key=lambda s: (s.scan_id.theta_deg is None, s.scan_id.theta_deg or 1e9, s.scan_id.label))

    for scan, color in zip(scans_plot, colors):
        df = scan.df
        ax.plot(df["2Theta"], df["Intensity"], label=scan.scan_id.label, linewidth=1, alpha=0.85, color=color)

    ax.set_xlabel("2θ (degrés)")
    ax.set_ylabel("Intensité (counts)")
    ax.set_title("Diffractogrammes XRD superposés — Gd:SiO2")
    ax.set_xlim(*xlim)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_grid(scans: List[XrdScan], out_path: Path, *, ncols: int = 2, xlim: Tuple[float, float] = (5, 80), dpi: int = 300) -> None:
    """Grid de sous-plots (1 par mesure)."""

    n = len(scans)
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.4 * nrows), sharex=True)
    axes_arr = np.array(axes).reshape(-1)

    scans_plot = sorted(scans, key=lambda s: (s.scan_id.theta_deg is None, s.scan_id.theta_deg or 1e9))

    for ax, scan in zip(axes_arr, scans_plot):
        df = scan.df
        ax.plot(df["2Theta"], df["Intensity"], linewidth=0.9)
        ax.set_title(f"Theta = {scan.scan_id.label}")
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel("counts")

    # Cache les axes vides
    for ax in axes_arr[len(scans_plot) :]:
        ax.axis("off")

    for ax in axes_arr[: min(len(scans_plot), len(axes_arr))]:
        ax.set_xlabel("2θ (°)")

    fig.suptitle("XRD — courbes individuelles", y=0.995)
    fig.tight_layout()

    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_zoom(scans: List[XrdScan], out_path: Path, *, xlim: Tuple[float, float] = (15, 35), dpi: int = 300) -> None:
    """Zoom sur la région 15–35° 2θ."""

    fig, ax = plt.subplots(figsize=(14, 8))

    scans_plot = sorted(scans, key=lambda s: (s.scan_id.theta_deg is None, s.scan_id.theta_deg or 1e9))
    colors = plt.cm.plasma(np.linspace(0, 1, len(scans_plot)))

    for scan, color in zip(scans_plot, colors):
        df = scan.df
        mask = (df["2Theta"] >= xlim[0]) & (df["2Theta"] <= xlim[1])
        ax.plot(df.loc[mask, "2Theta"], df.loc[mask, "Intensity"], label=scan.scan_id.label, linewidth=1.3, alpha=0.9, color=color)

    ax.set_xlabel("2θ (degrés)")
    ax.set_ylabel("Intensité (counts)")
    ax.set_title("Zoom 15–35° (2θ)")
    ax.set_xlim(*xlim)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_normalized_overlay(scans: List[XrdScan], out_path: Path, *, xlim: Tuple[float, float] = (5, 80), dpi: int = 300) -> None:
    """Superposition des courbes normalisées (I/Imax)."""

    fig, ax = plt.subplots(figsize=(14, 8))

    scans_plot = sorted(scans, key=lambda s: (s.scan_id.theta_deg is None, s.scan_id.theta_deg or 1e9))
    colors = plt.cm.viridis(np.linspace(0, 1, len(scans_plot)))

    for scan, color in zip(scans_plot, colors):
        df = scan.df
        imax = float(df["Intensity"].max())
        y = df["Intensity"] / imax if imax > 0 else df["Intensity"]
        ax.plot(df["2Theta"], y, label=scan.scan_id.label, linewidth=1, alpha=0.9, color=color)

    ax.set_xlabel("2θ (degrés)")
    ax.set_ylabel("Intensité normalisée (I/Imax)")
    ax.set_title("Courbes normalisées — comparaison des profils")
    ax.set_xlim(*xlim)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_max_intensity(scans: List[XrdScan], out_path: Path, *, dpi: int = 300) -> pd.DataFrame:
    """Barplot : intensité max par Theta + position du max."""

    rows = []
    for scan in scans:
        df = scan.df
        idx = int(df["Intensity"].idxmax())
        rows.append(
            {
                "Theta_label": scan.scan_id.label,
                "Theta_deg": scan.scan_id.theta_deg,
                "Imax": float(df.loc[idx, "Intensity"]),
                "TwoTheta_at_Imax": float(df.loc[idx, "2Theta"]),
            }
        )

    summary = pd.DataFrame(rows)

    # Ordonne
    def _order_key(r):
        t = r["Theta_deg"]
        return (pd.isna(t), float(t) if pd.notna(t) else 1e9, str(r["Theta_label"]))

    summary = summary.sort_values(by=["Theta_deg", "Theta_label"], key=None, ignore_index=True)

    labels = summary["Theta_label"].astype(str).tolist()
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(x, summary["Imax"].to_numpy(), color=plt.cm.viridis(np.linspace(0, 1, len(labels))))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right")
    ax1.set_ylabel("Intensité maximale (counts)")
    ax1.set_title("Imax par angle Theta")

    ax2.bar(x, summary["TwoTheta_at_Imax"].to_numpy(), color=plt.cm.plasma(np.linspace(0, 1, len(labels))))
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha="right")
    ax2.set_ylabel("2θ au maximum (°)")
    ax2.set_title("Position 2θ du maximum")

    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return summary


def plot_heatmap(
    scans: List[XrdScan],
    out_path: Path,
    *,
    xlim: Tuple[float, float] = (5, 80),
    normalize_per_scan: bool = False,
    dpi: int = 300,
) -> None:
    """Heatmap 2D (Theta vs 2θ).

    Si normalize_per_scan=True : chaque ligne est normalisée par son max
    (utile si les intensités varient fortement avec Theta).
    """

    grid, mat, scan_ids = build_intensity_matrix(scans)

    # Coupe la plage
    mask = (grid >= xlim[0]) & (grid <= xlim[1])
    grid2 = grid[mask]
    mat2 = mat[:, mask]

    if normalize_per_scan:
        denom = np.max(mat2, axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        mat2 = mat2 / denom

    y_labels = [sid.label for sid in scan_ids]

    fig, ax = plt.subplots(figsize=(16, 6))

    # imshow attend que l'axe y augmente vers le bas ; on inverse pour convention
    im = ax.imshow(
        mat2,
        aspect="auto",
        origin="lower",
        extent=(grid2.min(), grid2.max(), -0.5, len(y_labels) - 0.5),
        cmap="hot",
    )

    ax.set_xlabel("2θ (°)")
    ax.set_ylabel("Theta incident")
    ax.set_title("Heatmap intensité — Theta vs 2θ")

    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Intensité" + (" (normalisée)" if normalize_per_scan else " (counts)"))

    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Interactif (optionnel)
# -----------------------------

def export_interactive_overlay(scans: List[XrdScan], out_dir: Path) -> None:
    """Exporte des graphes Plotly (hover + toggle via légende).

    Plotly apporte :
      - tooltips au survol
      - zoom/pan
      - clic sur légende pour masquer/afficher une courbe

    Si plotly n'est pas installé, la fonction lève ImportError.
    """

    import plotly.graph_objects as go

    ensure_dir(out_dir)

    scans_plot = sorted(scans, key=lambda s: (s.scan_id.theta_deg is None, s.scan_id.theta_deg or 1e9))

    fig = go.Figure()
    for scan in scans_plot:
        df = scan.df
        fig.add_trace(
            go.Scatter(
                x=df["2Theta"],
                y=df["Intensity"],
                mode="lines",
                name=str(scan.scan_id.label),
            )
        )

    fig.update_layout(
        title="XRD superposé — interactif",
        xaxis_title="2θ (°)",
        yaxis_title="Intensité (counts)",
        template="plotly_white",
        legend_title="Theta",
    )

    fig.write_html(out_dir / "xrd_overlay_interactive.html", include_plotlyjs="cdn")

    # Zoom 15-35 : on crée une 2e figure pour ne pas modifier l'overlay complet.
    fig_zoom = go.Figure(fig)
    fig_zoom.update_xaxes(range=[15, 35])
    fig_zoom.update_layout(title="XRD zoom 15–35° — interactif")
    fig_zoom.write_html(out_dir / "xrd_zoom_interactive.html", include_plotlyjs="cdn")


# -----------------------------
# Pipeline principal
# -----------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse batch de fichiers XRD Bruker (.txt)")
    parser.add_argument("--input-dir", type=Path, default=Path("."), help="Dossier contenant les .txt")
    parser.add_argument("--pattern", type=str, default="*.txt", help="Glob des fichiers à charger")

    parser.add_argument("--dpi", type=int, default=300, help="DPI pour l'export PNG")
    parser.add_argument("--zoom-min", type=float, default=15.0, help="Début zoom 2θ")
    parser.add_argument("--zoom-max", type=float, default=35.0, help="Fin zoom 2θ")

    parser.add_argument("--max-peaks", type=int, default=15, help="Nombre max de pics listés par scan")
    parser.add_argument("--min-peak-distance", type=float, default=0.20, help="Distance min entre pics (° 2θ)")
    parser.add_argument("--prominence-sigma", type=float, default=5.0, help="Seuil prominence (multiples du bruit)")

    parser.add_argument("--interactive", action="store_true", help="Exporte des graphes Plotly interactifs (HTML)")

    args = parser.parse_args(argv)

    input_dir: Path = args.input_dir
    if not input_dir.exists():
        raise SystemExit(f"Dossier introuvable: {input_dir}")

    files = discover_xrd_files(input_dir, pattern=args.pattern)
    if not files:
        raise SystemExit(f"Aucun fichier trouvé dans {input_dir} avec pattern {args.pattern}")

    scans: List[XrdScan] = []
    for p in files:
        try:
            scan = read_bruker_xrd_txt(p)
            scans.append(scan)
            df = scan.df
            print(
                f"Lu {p.name}: {len(df)} points, 2θ={df['2Theta'].min():.2f}→{df['2Theta'].max():.2f}, "
                f"Theta={scan.scan_id.label}"
            )
        except Exception as e:
            print(f"[WARN] Erreur lecture {p.name}: {e}")

    if not scans:
        raise SystemExit("Aucun scan chargé (tous en erreur)")

    out_csv_dir = input_dir / "cleaned_csv"
    out_plot_dir = input_dir / "plots"
    out_interactive_dir = input_dir / "interactive"

    ensure_dir(out_csv_dir)
    ensure_dir(out_plot_dir)

    # 1) Export CSV nettoyés
    for scan in scans:
        save_scan_csv(scan, out_csv_dir)

    # 2) Graphes
    plot_overlay(scans, out_plot_dir / "xrd_all_curves.png", dpi=args.dpi)
    plot_grid(scans, out_plot_dir / "xrd_grid.png", dpi=args.dpi)
    plot_zoom(scans, out_plot_dir / "xrd_zoom.png", xlim=(args.zoom_min, args.zoom_max), dpi=args.dpi)
    plot_normalized_overlay(scans, out_plot_dir / "xrd_normalized.png", dpi=args.dpi)
    summary_max = plot_max_intensity(scans, out_plot_dir / "xrd_max_summary.png", dpi=args.dpi)

    plot_heatmap(scans, out_plot_dir / "xrd_heatmap_raw.png", xlim=(5, 80), normalize_per_scan=False, dpi=args.dpi)
    plot_heatmap(scans, out_plot_dir / "xrd_heatmap_norm.png", xlim=(5, 80), normalize_per_scan=True, dpi=args.dpi)

    # 3) Analyse pics + SNR
    peak_rows = []
    snr_rows = []

    for scan in scans:
        df = scan.df
        tt = df["2Theta"].to_numpy()
        inten = df["Intensity"].to_numpy()

        snr, signal_amp, noise_sigma = compute_snr(tt, inten)
        snr_rows.append(
            {
                "Theta_label": scan.scan_id.label,
                "Theta_deg": scan.scan_id.theta_deg,
                "SNR": snr,
                "Signal_amp": signal_amp,
                "Noise_sigma": noise_sigma,
            }
        )

        peaks_df = detect_peaks(
            tt,
            inten,
            max_peaks=args.max_peaks,
            min_distance_deg=args.min_peak_distance,
            prominence_sigma=args.prominence_sigma,
        )

        if not peaks_df.empty:
            peaks_df.insert(0, "Theta_label", scan.scan_id.label)
            peaks_df.insert(1, "Theta_deg", scan.scan_id.theta_deg)
            peaks_df.insert(2, "File", scan.file_path.name)
            peak_rows.append(peaks_df)

    snr_df = pd.DataFrame(snr_rows)
    snr_df.to_csv(out_csv_dir / "snr_summary.csv", index=False)
    summary_max.to_csv(out_csv_dir / "max_intensity_summary.csv", index=False)

    if peak_rows:
        all_peaks = pd.concat(peak_rows, ignore_index=True)
        all_peaks.to_csv(out_csv_dir / "peaks_summary.csv", index=False)

        # Export d'un graphique de pics sur un scan de référence (T si présent sinon plus petit Theta)
        ref = None
        for scan in scans:
            if scan.scan_id.label.upper() == "T":
                ref = scan
                break
        if ref is None:
            ref = sorted(scans, key=lambda s: (s.scan_id.theta_deg is None, s.scan_id.theta_deg or 1e9))[0]

        ref_peaks = all_peaks[all_peaks["Theta_label"] == ref.scan_id.label].copy()
        if not ref_peaks.empty:
            fig, ax = plt.subplots(figsize=(14, 7))
            ax.plot(ref.df["2Theta"], ref.df["Intensity"], linewidth=0.9, alpha=0.85)
            ax.scatter(ref_peaks["two_theta"], ref_peaks["height"], color="red", s=30, label="Pics")
            for _, r in ref_peaks.iterrows():
                ax.annotate(f"{r['two_theta']:.2f}°", (r["two_theta"], r["height"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
            ax.set_xlabel("2θ (°)")
            ax.set_ylabel("Intensité (counts)")
            ax.set_title(f"Pics détectés — référence Theta={ref.scan_id.label}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_plot_dir / "xrd_peaks_reference.png", dpi=args.dpi, bbox_inches="tight")
            plt.close(fig)

    # 4) Export combiné (long format + matrice)
    # Long : une ligne par point (utile pour seaborn/plotly)
    long_rows = []
    for scan in scans:
        df = scan.df.copy()
        df["Theta_label"] = scan.scan_id.label
        df["Theta_deg"] = scan.scan_id.theta_deg
        imax = float(df["Intensity"].max())
        df["Intensity_norm"] = df["Intensity"] / imax if imax > 0 else df["Intensity"]
        long_rows.append(df)

    df_long = pd.concat(long_rows, ignore_index=True)
    df_long.to_csv(out_csv_dir / "all_scans_long.csv", index=False)

    # Wide matrix (Theta x 2Theta)
    grid, mat, scan_ids = build_intensity_matrix(scans)
    wide = pd.DataFrame(mat, columns=[f"{v:.2f}" for v in grid])
    wide.insert(0, "Theta_label", [sid.label for sid in scan_ids])
    wide.insert(1, "Theta_deg", [sid.theta_deg for sid in scan_ids])
    wide.to_csv(out_csv_dir / "intensity_matrix_wide.csv", index=False)

    # 5) Interactif (optionnel)
    if args.interactive:
        try:
            export_interactive_overlay(scans, out_interactive_dir)
            print(f"Interactif exporté dans: {out_interactive_dir}")
        except Exception as e:
            print(f"[WARN] Interactif non généré (plotly manquant ?) : {e}")

    print("\n--- Résumé ---")
    print(f"Scans chargés: {len(scans)}")
    print(f"CSVs: {out_csv_dir}")
    print(f"PNGs: {out_plot_dir}")

    # Affiche un mini tableau SNR trié
    snr_show = snr_df.sort_values(["Theta_deg", "Theta_label"], na_position="last")
    with pd.option_context("display.max_rows", 50, "display.max_columns", 20):
        print("\nSNR (approx.) par scan:")
        print(snr_show)

    if peak_rows:
        print("\nPics détectés: voir cleaned_csv/peaks_summary.csv")
    else:
        print("\nAucun pic détecté avec les paramètres actuels.")
        print("Conseil: diminuer --prominence-sigma ou augmenter --max-peaks.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
